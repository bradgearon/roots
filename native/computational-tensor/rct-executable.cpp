// Native generation executable for a locally qualified RWM1 hybrid.
// No Python, teacher model, calibration or quantizer is needed at inference.
#include "rct-whole-shared.h"
#include "gguf.h"
#include "native-chat-template.h"
#include <cctype>
#include <bcrypt.h>
#include <cstdlib>
#include <sstream>
#include <limits>
#include <future>
#include <array>
#include <atomic>
#include <thread>
#include <windows.h>
namespace runnable {
static void status(NTSTATUS s){require(s>=0,"package SHA-256 failure");}
struct Sha256{
    BCRYPT_ALG_HANDLE algorithm=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    std::vector<unsigned char> object;
    Sha256(){
        try{
            status(BCryptOpenAlgorithmProvider(&algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0));
            DWORD n=0,received=0;
            status(BCryptGetProperty(algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&n),sizeof(n),&received,0));
            require(n>0&&n<=1024*1024&&received==sizeof(n),"SHA-256 state extent");
            object.resize(n);
            status(BCryptCreateHash(algorithm,&hash,object.data(),n,nullptr,0,0));
        }catch(...){release();throw;}
    }
    void release()noexcept{if(hash)BCryptDestroyHash(hash);if(algorithm)BCryptCloseAlgorithmProvider(algorithm,0);}
    ~Sha256(){release();}
    Sha256(const Sha256&)=delete;Sha256& operator=(const Sha256&)=delete;
};
static std::string digest(const fs::path& path){
    std::ifstream in(path,std::ios::binary);require(bool(in),"package file unavailable");
    Sha256 h;std::vector<unsigned char> bytes(8*1024*1024);
    while(in){
        in.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(bytes.size()));
        auto n=in.gcount();if(n)status(BCryptHashData(h.hash,bytes.data(),ULONG(n),0));
    }
    require(in.eof()&&!in.bad(),"package hash read");
    unsigned char value[32];status(BCryptFinishHash(h.hash,value,sizeof(value),0));
    constexpr char alphabet[]="0123456789abcdef";
    std::string hex;hex.reserve(64);for(auto b:value){hex+=alphabet[b>>4];hex+=alphabet[b&15];}return hex;
}
static void check_digest(const fs::path& p,std::uint64_t n,const std::string& hash){
    require(hash.size()==64&&fs::is_regular_file(p)&&fs::file_size(p)==n&&digest(p)==hash,"package file size/hash mismatch");
}

// Keep the base file open without write/delete sharing until the verified
// data is consumed. File-backed pages are shared with the Windows cache;
// no second full-model heap allocation and no persisted verification bypass.
struct VerifiedMapping {
    HANDLE file=INVALID_HANDLE_VALUE,mapping=nullptr;
    const unsigned char* data=nullptr;
    std::uint64_t bytes=0;
    VerifiedMapping(const fs::path& path,std::uint64_t n):bytes(n){
        try{
            file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL|FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
            require(file!=INVALID_HANDLE_VALUE,"verified base open");
            LARGE_INTEGER actual{};
            require(GetFileSizeEx(file,&actual)&&actual.QuadPart>=0&&std::uint64_t(actual.QuadPart)==n,"verified base size");
            require(n&&n<=SIZE_MAX,"verified base address extent");
            mapping=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
            require(mapping!=nullptr,"verified base mapping");
            data=static_cast<const unsigned char*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
            require(data!=nullptr,"verified base view");
        }catch(...){close();throw;}
    }
    void close()noexcept{
        if(data){UnmapViewOfFile(data);data=nullptr;}
        if(mapping){CloseHandle(mapping);mapping=nullptr;}
        if(file!=INVALID_HANDLE_VALUE){CloseHandle(file);file=INVALID_HANDLE_VALUE;}
    }
    ~VerifiedMapping(){close();}
    VerifiedMapping(const VerifiedMapping&)=delete;VerifiedMapping& operator=(const VerifiedMapping&)=delete;
};
static std::string hash_span(const unsigned char* data,std::size_t n){
    require(data&&n&&n<=ULONG_MAX,"block hash extent");
    Sha256 h;
    status(BCryptHashData(h.hash,const_cast<PUCHAR>(data),ULONG(n),0));
    unsigned char value[32];status(BCryptFinishHash(h.hash,value,sizeof(value),0));
    constexpr char alphabet[]="0123456789abcdef";
    std::string hex;hex.reserve(64);for(auto b:value){hex+=alphabet[b>>4];hex+=alphabet[b&15];}return hex;
}
static unsigned verify_blocks(const VerifiedMapping& m,std::uint64_t block,
                             const std::vector<std::string>& expected){
    require(block>=1024*1024&&block<=32ull*1024*1024&&
        (block&(block-1))==0&&expected.size()==(m.bytes+block-1)/block,"block manifest geometry");
    unsigned lanes=std::min<unsigned>({8u,std::max(1u,std::thread::hardware_concurrency()),unsigned(expected.size())});
    std::atomic<std::size_t> next{0};
    std::atomic<bool> bad{false};
    std::vector<std::future<void>> jobs;
    for(unsigned j=0;j<lanes;++j)jobs.emplace_back(std::async(std::launch::async,[&]{
        try{
            while(!bad.load(std::memory_order_relaxed)){
                auto i=next.fetch_add(1,std::memory_order_relaxed);
                if(i>=expected.size())return;
                auto offset=std::uint64_t(i)*block,n=std::min(block,m.bytes-offset);
                require(hash_span(m.data+std::size_t(offset),std::size_t(n))==expected[i],"base block SHA-256 mismatch");
            }
        }catch(...){bad.store(true,std::memory_order_relaxed);throw;}
    }));
    for(auto& job:jobs)job.get();
    require(!bad.load(),"base block verification failed");
    return lanes;
}

static std::vector<Spec> adapt(std::vector<Spec> list,const fs::path& path){
    gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
    auto file=path.string();
    std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(file.c_str(),params),gguf_free);
    require(bool(g),"package GGUF metadata");
    auto file_bytes=fs::file_size(path);
    for(auto& s:list){
        auto i=gguf_find_tensor(g.get(),s.name.c_str());require(i>=0,"package tensor missing");
        auto ne=gguf_get_tensor_ne(g.get(),i);
        require(ne&&ne[0]==s.cols&&ne[1]==s.rows&&ne[2]==1&&ne[3]==1,"package tensor geometry");
        s.type=unsigned(gguf_get_tensor_type(g.get(),i));s.bytes=gguf_get_tensor_size(g.get(),i);
        s.offset=gguf_get_data_offset(g.get())+gguf_get_tensor_offset(g.get(),i);
        require(s.bytes==std::uint64_t(s.rows)*ggml_row_size(ggml_type(s.type),s.cols)&&
            s.offset<=file_bytes&&s.bytes<=file_bytes-s.offset,"package tensor extent");
    }
    return list;
}
struct Package{
    fs::path dir,base,weights;
    std::string mode;
    std::unique_ptr<VerifiedMapping> verified_base;
    std::vector<Spec> list;
    std::uint64_t file_bytes=0,archive_bytes=0,omitted=0;
    explicit Package(const fs::path& path,bool speed=false,bool legacy_load=false):dir(fs::absolute(path)),base(dir/"base.gguf"),weights(dir/"weights"){
        auto start=Clock::now();
        std::ifstream f(dir/"package.rct",std::ios::binary);
        std::string magic,base_hash,selection_hash;std::uint64_t selection_bytes=0;unsigned count=0;
        require(bool(f>>magic>>mode>>file_bytes>>base_hash>>selection_bytes>>selection_hash>>count)&&
            (magic=="RPK1"||magic=="RPK2")&&(mode=="legacy"||mode=="fused-graph"||mode=="fused-direct")&&
            count>0&&count<=217&&file_bytes>0&&file_bytes<=16ull*1024*1024*1024&&selection_bytes<=1024*1024,
            "invalid RPK1 package manifest");
        check_digest(dir/"selection.txt",selection_bytes,selection_hash);
        list=specs(dir/"selection.txt");require(list.size()==count,"package selection extent");
        struct FileCheck{fs::path path;std::uint64_t size;std::string hash;};
        std::vector<FileCheck> files{{base,file_bytes,base_hash}};
        for(unsigned j=0;j<count;++j){
            unsigned id=0;std::uint64_t n=0;std::string hash;
            require(bool(f>>id>>n>>hash)&&id==list[j].id&&n>0&&n<=256*1024*1024,"package image manifest");
            files.push_back({image_path(weights,id),n,hash});archive_bytes+=n;
        }
        std::uint64_t block_bytes=0,block_count=0;
        std::vector<std::string> block_hashes;
        const bool rpk2=magic=="RPK2";
        if(rpk2){
            require(bool(f>>block_bytes>>block_count)&&block_bytes>=1024*1024&&block_bytes<=32ull*1024*1024&&
                (block_bytes&(block_bytes-1))==0&&block_count==(file_bytes+block_bytes-1)/block_bytes&&block_count<=16384,
                "RPK2 block table extent");
            for(std::uint64_t i=0;i<block_count;++i){
                std::string hash;require(bool(f>>hash)&&hash.size()==64&&hash.find_first_not_of("0123456789abcdef")==std::string::npos,
                    "RPK2 block hash");block_hashes.push_back(std::move(hash));
            }
        }
        require(!(f>>magic),"package trailing data");
        const auto verify_start=Clock::now();
        unsigned lanes=1;
        if(rpk2&&!legacy_load){
            verified_base=std::make_unique<VerifiedMapping>(base,file_bytes);
            // Archive verification is independent of base block verification.
            auto archives=std::async(std::launch::async,[&]{
                for(std::size_t i=1;i<files.size();++i)check_digest(files[i].path,files[i].size,files[i].hash);
            });
            lanes=verify_blocks(*verified_base,block_bytes,block_hashes)+1;
            archives.get();
        }else if(speed){
            lanes=3;
            std::array<std::future<void>,3> jobs;
            for(unsigned lane=0;lane<jobs.size();++lane)jobs[lane]=std::async(std::launch::async,[&,lane]{
                for(std::size_t i=lane;i<files.size();i+=3)check_digest(files[i].path,files[i].size,files[i].hash);
            });
            for(auto& job:jobs)job.get();
        }else for(const auto& item:files)check_digest(item.path,item.size,item.hash);
        const double verify_ms=ms(verify_start);
        std::cerr<<"rct_exec_verify_io=yes lanes="<<lanes<<" bytes="<<file_bytes+archive_bytes
            <<" elapsed_ms="<<verify_ms<<" effective_GBps="<<(verify_ms>0?(file_bytes+archive_bytes)/verify_ms/1e6:0)
            <<" strategy="<<(verified_base?"mapped_block_sha256":"whole_file_sha256")<<" physical_io_measured=no\n";
        list=adapt(std::move(list),base);for(auto& s:list){require(s.ops==1,"package qualified projection operation");omitted+=s.bytes;}
        require(omitted>archive_bytes,"package must save active weight bytes");
        std::cerr<<"rct_exec_package_verified=yes matrices="<<list.size()<<" mode="<<mode
            <<" base_file_bytes="<<file_bytes<<" archive_bytes="<<archive_bytes
            <<" verification_ms="<<ms(start)<<"\n";
    }
};
struct Options{
    fs::path package;
    std::string prompt;
    unsigned limit=128,ctx=512,seed=42;
    float temperature=0;
    bool interactive=false,smoke=false,chat=true,help=false,speed=false,speed_test=false,load_test=false,legacy_load=false;
};
static unsigned number(const char* s,unsigned lo,unsigned hi){
    std::size_t pos=0;auto v=std::stoull(s,&pos);
    require(pos==std::strlen(s)&&v>=lo&&v<=hi,"invalid integer option");return unsigned(v);
}
static Options options(int argc,char** argv){
    Options o;o.package=fs::absolute(argv[0]).parent_path();
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto val=[&](){require(i+1<argc,"missing option value");return argv[++i];};
        if(a=="--package")o.package=val();
        else if(a=="--prompt")o.prompt=val();
        else if(a=="--tokens")o.limit=number(val(),1,2048);
        else if(a=="--ctx")o.ctx=number(val(),512,8192);
        else if(a=="--seed")o.seed=number(val(),0,UINT32_MAX);
        else if(a=="--temperature"){
            std::string v=val();std::size_t n=0;o.temperature=std::stof(v,&n);
            require(n==v.size()&&std::isfinite(o.temperature)&&o.temperature>=0&&o.temperature<=2,"invalid temperature");
        }
        else if(a=="--chat")o.chat=true;
        else if(a=="--raw")o.chat=false;
        else if(a=="--interactive")o.interactive=true;
        else if(a=="--self-test")o.smoke=true;
        else if(a=="--speed")o.speed=true;
        else if(a=="--load-test"){o.load_test=true;o.speed=true;}
        else if(a=="--legacy-load")o.legacy_load=true;
        else if(a=="--speed-test"){o.speed=true;o.speed_test=true;}
        else if(a=="--help"||a=="-h")o.help=true;
        else throw std::invalid_argument("unknown executable option: "+a);
    }
    require(!(o.smoke&&(!o.prompt.empty()||o.interactive||!o.chat))&&!(o.interactive&&!o.prompt.empty()),"conflicting prompt options");
    require(!(o.speed_test&&(o.smoke||o.interactive||!o.prompt.empty())),"conflicting speed test options");
    if(o.smoke){o.limit=64;o.temperature=0;o.ctx=512;o.speed=true;}
    if(o.speed_test){o.prompt="Write a short C++ hello world.";o.limit=96;o.temperature=0;o.ctx=1024;}
    if(o.prompt.empty()&&!o.smoke)o.interactive=true;
    return o;
}
static void help(){
    std::cout<<"roots-rct.exe [--package directory] [--prompt text | --interactive] [--tokens N]\n"
        <<"              [--ctx N] [--temperature T] [--seed N] [--chat | --raw]\n"
        <<"              [--speed] [--speed-test] [--load-test] [--legacy-load] [--self-test] [--help]\n"
        <<"Defaults: package next to executable, model chat template, greedy sampling, 512-token context, 128 generated tokens.\n"
        <<"Interactive prompts are independent. --raw disables chat formatting.\n";
}
static std::vector<Token> prompt_tokens(llama_model* model,const std::string& prompt,bool chat){
    require(!prompt.empty()&&prompt.size()<=65536,"prompt byte extent");
    std::string text=chat?roots::rct::chat::render(model,prompt):prompt;
    if(chat)std::cerr<<"rct_exec_prompt_template=yes renderer=pinned_jinja thinking=no rendered_bytes="<<text.size()<<"\n";
    auto* v=llama_model_get_vocab(model);std::vector<Token> out(text.size()+64);
    int n=llama_tokenize(v,text.data(),int(text.size()),out.data(),int(out.size()),!chat,chat);
    if(n<0){require(n>=-262144,"prompt token count");out.resize(-n);n=llama_tokenize(v,text.data(),int(text.size()),out.data(),int(out.size()),!chat,chat);}
    require(n>0,"prompt tokenization");out.resize(n);return out;
}
struct Generator{
    Package& p;
    roots_rct_omit_state state;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<Whole> native;
    std::unique_ptr<llama_context,decltype(&llama_free)> resident_ctx{nullptr,llama_free};
    unsigned resident_context_size=0;
    std::vector<Token> last_tokens;
    std::string last_text;
    bool last_eog=false;
    double last_tps=0,last_wall_tps=0;
    unsigned last_decoded=0;
    std::uint64_t logical_bytes=0;
    explicit Generator(Package& pkg):p(pkg){
        require(_putenv_s("ROOTS_RCT_MATRIX_MODE",p.mode.c_str())==0,"package runtime selection");
        for(auto& s:p.list)state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
        auto start=Clock::now();auto before=free_gpu();
        const bool mapped=bool(p.verified_base);
        if(mapped){state.verified_base=p.verified_base->data;state.verified_bytes=p.verified_base->bytes;}
        {
            auto prev=roots_rct_omit_set(&state);
            struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
            auto path=p.base.string();model=open_model(path.c_str());
        }
        require(state.allocations==p.list.size()&&state.skipped==p.list.size()&&state.omitted_bytes==p.omitted&&state.skipped_bytes==p.omitted,
            "package original allocation omission");
        if(mapped)require(state.verified_read_bytes>0&&state.verified_read_calls>0,"verified mapping not consumed");
        state.verified_base=nullptr;state.verified_bytes=0;p.verified_base.reset();
        native=std::make_unique<Whole>(p.list,p.weights);
        auto after=free_gpu();
        auto base_bytes=llama_model_size(model.get());require(base_bytes>=p.omitted,"package logical weight accounting");
        logical_bytes=base_bytes-p.omitted+p.archive_bytes;
        const double load_ms=ms(start);
        std::cerr<<"rct_exec_ready=yes mode="<<p.mode<<" matrices="<<p.list.size()<<" logical_weight_bytes="<<logical_bytes
            <<" skipped_original_reads="<<state.skipped_bytes<<" model_vram_delta="<<std::int64_t(before)-std::int64_t(after)
            <<" verified_reused_bytes="<<state.verified_read_bytes<<" verified_read_calls="<<state.verified_read_calls
            <<" gpu_pinned_upload_mib="<<(mapped?8:1)<<" load_ms="<<load_ms<<" logical_load_GBps="<<(load_ms>0?logical_bytes/load_ms/1e6:0)
            <<" target_logical_GBps=12 target_met="<<(load_ms>0&&logical_bytes/load_ms/1e6>=12?"yes":"no")
            <<" physical_io_measured=no original_q8_required=no\n";
    }
    unsigned generate(const Options& opt,const std::string& prompt){
        require(opt.ctx<=unsigned(llama_model_n_ctx_train(model.get())),"requested context exceeds model training context");
        auto input=prompt_tokens(model.get(),prompt,opt.chat);
        require(input.size()+opt.limit<=opt.ctx,"prompt and requested generation exceed context");
        auto cp=llama_context_default_params();cp.n_ctx=opt.ctx;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=20;cp.n_threads_batch=24;
        const auto context_start=Clock::now();
        const bool reused=opt.speed&&resident_ctx&&resident_context_size==opt.ctx;
        std::unique_ptr<llama_context,decltype(&llama_free)> local_ctx(nullptr,llama_free);
        llama_context* ctx=nullptr;
        if(opt.speed){
            if(!reused){resident_ctx.reset();resident_ctx.reset(llama_init_from_model(model.get(),cp));resident_context_size=opt.ctx;}
            ctx=resident_ctx.get();
        }else{local_ctx.reset(llama_init_from_model(model.get(),cp));ctx=local_ctx.get();}
        require(ctx,"generation context");
        // Each request remains independent: retire previous GPU work and
        // clear logical KV state while retaining context allocations.
        if(reused){llama_synchronize(ctx);auto mem=llama_get_memory(ctx);require(mem,"generation decoder memory");llama_memory_clear(mem,false);}
        std::cerr<<"rct_exec_context=yes reused="<<(reused?"yes":"no")<<" context_ms="<<ms(context_start)<<"\n";
        last_tokens.clear();last_text.clear();last_eog=false;last_tps=0;last_wall_tps=0;last_decoded=0;
        auto* v=llama_model_get_vocab(model.get());unsigned nv=llama_vocab_n_tokens(v);
        require(nv>0&&nv<1000000,"generation vocabulary");
        auto turn_stops=roots::rct::chat::turn_stops(model.get(),opt.chat);
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
        require(bool(sampler),"sampler init");
        if(opt.temperature==0)llama_sampler_chain_add(sampler.get(),llama_sampler_init_greedy());
        else{
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(40));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(.95f,1));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(opt.temperature));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(opt.seed));
        }
        const auto begin_requests=native->requests;
        unsigned batches=0;
        auto decode=[&](std::vector<Token>& batch){
            auto before=native->requests;native->decode(ctx,batch);++batches;
            require(native->requests-before==p.list.size(),"generation compressed projection coverage");
            if(native->audit){
                for(auto& e:native->entries)require(e.seen==e.s.ops,"generation native audit coverage");
                native->audit=false;
                std::cerr<<"rct_exec_native_audit=yes relative_l2="<<native->max_rel<<" audit_host_bytes="<<native->audit_bytes<<"\n";
            }
        };
        auto start=Clock::now();
        for(std::size_t i=0;i<input.size();i+=128){
            auto n=std::min<std::size_t>(128,input.size()-i);
            std::vector<Token> batch(input.begin()+i,input.begin()+i+n);decode(batch);
        }
        double prefill=ms(start),decode_ms=0;
        const auto generation_start=Clock::now();
        unsigned generated=0,decoded=0;
        bool eog=false;
        std::size_t text_bytes=0;
        for(unsigned j=0;j<opt.limit;++j){
            auto* logits=llama_get_logits_ith(ctx,-1);require(logits,"generation logits");
            for(unsigned k=0;k<nv;++k)require(std::isfinite(logits[k]),"generation nonfinite logits");
            Token id=llama_sampler_sample(sampler.get(),ctx,-1);
            require(id>=0&&unsigned(id)<nv,"generation token ID");
            last_tokens.push_back(id);
            if(roots::rct::chat::stop(v,id,turn_stops)){eog=true;break;}
            std::vector<char> b(256);int n=llama_token_to_piece(v,id,b.data(),int(b.size()),0,false);
            if(n<0){require(n>=-65536,"token piece extent");b.resize(-n);n=llama_token_to_piece(v,id,b.data(),int(b.size()),0,false);}
            require(n>=0&&std::size_t(n)<=b.size(),"token piece conversion");
            if(n){std::cout.write(b.data(),n);std::cout.flush();text_bytes+=n;last_text.append(b.data(),n);}
            ++generated;
            if(j+1<opt.limit){std::vector<Token> one{id};start=Clock::now();decode(one);decode_ms+=ms(start);++decoded;}
        }
        std::cout<<'\n';std::cout.flush();
        require(native->requests-begin_requests==std::uint64_t(batches)*p.list.size(),"generation final coverage");
        const double wall=ms(generation_start);
        last_tps=decode_ms>0?decoded*1000/decode_ms:0;
        last_wall_tps=wall>0?generated*1000/wall:0;last_decoded=decoded;last_eog=eog;
        std::cerr<<"rct_exec_generation=yes prompt_tokens="<<input.size()<<" generated_tokens="<<generated
            <<" text_bytes="<<text_bytes<<" eog="<<(eog?"yes":"no")<<" prefill_ms="<<prefill
            <<" decode_tps="<<last_tps<<" generation_wall_tps="<<last_wall_tps
            <<" native_matmuls="<<native->requests-begin_requests<<" native_host_activation_bytes_after_audit=0\n";
        if(opt.smoke)require(generated>0&&text_bytes>0,"executable produced no text");
        return generated;
    }
};

static std::string normalized_answer(std::string s){
    for(char& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));
    const auto begin=s.find_first_not_of(" \r\n\t");
    if(begin==std::string::npos)return {};
    auto end=s.find_last_not_of(" \r\n\t");
    return s.substr(begin,end-begin+1);
}
static bool contains_word(const std::string& s,const std::string& word){
    auto boundary=[](char c){return !std::isalnum(static_cast<unsigned char>(c));};
    for(std::size_t i=s.find(word);i!=std::string::npos;i=s.find(word,i+1))
        if((i==0||boundary(s[i-1]))&&(i+word.size()==s.size()||boundary(s[i+word.size()])))return true;
    return false;
}
static bool no_repetition(const std::vector<Token>& ids){
    std::map<std::array<Token,3>,unsigned> counts;
    for(std::size_t i=2;i<ids.size();++i)if(++counts[{ids[i-2],ids[i-1],ids[i]}]>3)return false;
    return true;
}
static void functional_test(Generator& run,Options o){
    struct Case {const char* label;const char* prompt;unsigned limit;};
    const Case tests[]={
        {"arithmetic","What is 7 plus 5? Answer with the number only.",24},
        {"capital","What is the capital of France? Answer with the city name only.",24},
        {"explanation","Explain why trees need sunlight in two simple sentences.",96}
    };
    unsigned passed=0;
    for(unsigned i=0;i<3;++i){
        o.limit=tests[i].limit;
        auto n=run.generate(o,tests[i].prompt);
        auto text=normalized_answer(run.last_text);
        bool answer=false;
        if(i==0)answer=text=="12"||text=="12.";
        else if(i==1)answer=text=="paris"||text=="paris.";
        else answer=n>=8&&(text.find("photosynth")!=std::string::npos||
            (contains_word(text,"energy")&&(contains_word(text,"light")||contains_word(text,"sunlight"))));
        const bool coherent=no_repetition(run.last_tokens);
        bool ok=answer&&coherent&&run.last_eog;
        std::cerr<<"rct_exec_functional_case=yes case="<<tests[i].label<<" answer_correct="<<(answer?"yes":"no")
            <<" nonrepeating="<<(coherent?"yes":"no")<<" turn_terminated="<<(run.last_eog?"yes":"no")
            <<" passed="<<(ok?"yes":"no")<<"\n";
        passed+=ok;
    }
    std::cerr<<"rct_exec_functional_gate=yes passed="<<passed<<" total=3 quality_qualified="<<(passed==3?"yes":"no")<<"\n";
    require(passed==3,"independent chat generation acceptance failed; existing launcher preserved");
}
}
int main(int argc,char** argv)try{
    SetConsoleOutputCP(CP_UTF8);SetConsoleCP(CP_UTF8);
    auto o=runnable::options(argc,argv);
    if(o.help){runnable::help();return 0;}
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    auto startup_start=Clock::now();
    runnable::Package p(o.package,o.speed,o.legacy_load);runnable::Generator run(p);
    const double startup_ms=ms(startup_start);
    std::cerr<<"rct_exec_startup=yes startup_ms="<<startup_ms<<" logical_weight_bytes="<<run.logical_bytes
        <<" effective_GBps="<<(startup_ms>0?run.logical_bytes/startup_ms/1e6:0)
        <<" verified_reused_bytes="<<run.state.verified_read_bytes<<" physical_io_measured=no\n";
    if(o.load_test)return 0;
    if(o.smoke){runnable::functional_test(run,o);}
    else if(o.speed_test){
        // One warmup plus one timed identical request. Keep the normal
        // EOG policy, all numerical checks, and compressed graph coverage.
        run.generate(o,o.prompt);auto reference=run.last_tokens;
        run.generate(o,o.prompt);
        require(run.last_decoded>=8&&reference==run.last_tokens,"speed host repeated token parity or insufficient decode coverage");
        std::cerr<<"rct_exec_speed_test=yes token_parity=yes context_reused=yes decode_tps="<<run.last_tps
            <<" generation_wall_tps="<<run.last_wall_tps<<" target_tps=160 target_met="<<(run.last_tps>=160?"yes":"no")<<"\n";
    }else if(o.interactive){
        std::cerr<<"Enter a prompt (independent generations); /quit exits.\n";
        std::string prompt;
        while(std::cerr<<"> "&&std::getline(std::cin,prompt)){
            if(prompt=="/quit")break;
            if(!prompt.empty())run.generate(o,prompt);
        }
    }else run.generate(o,o.prompt);
    if(o.smoke)std::cerr<<"rct_exec_self_test=yes original_q8_required=no reencoding=no\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"roots-rct: "<<e.what()<<'\n';return 1;}
