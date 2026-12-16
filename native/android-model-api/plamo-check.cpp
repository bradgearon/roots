#include <roots/plamo-resident.hpp>
#include <iostream>
#include <iomanip>
#include <cstdio>
#include <random>
#include <fstream>
namespace rt=roots::runtime;namespace mem=roots::memory;
static void check(bool b,const char* m){if(!b)throw std::runtime_error(m);}
// Small complete architecture fixture: real GGUF metadata and tensor
// layout, byte-fallback vocabulary, GQA with two KV heads, local+global
// attention and tied output. Nonzero deterministic weights.
static void fixture(const std::filesystem::path& path,unsigned window=2){
    using Bytes=std::vector<uint8_t>;
    Bytes meta,table,weights;unsigned kvs=0,tensors=0;
    auto u=[](Bytes& b,uint64_t v,unsigned n){for(unsigned i=0;i<n;++i)b.push_back(uint8_t(v>>(8*i)));};
    auto str=[&](Bytes& b,std::string_view s){u(b,s.size(),8);b.insert(b.end(),s.begin(),s.end());};
    auto key=[&](std::string_view s,unsigned type){++kvs;str(meta,s);u(meta,type,4);};
    auto integer=[&](std::string_view s,unsigned n){key(s,4);u(meta,n,4);};
    auto scalar=[&](std::string_view s,float x){key(s,6);u(meta,std::bit_cast<uint32_t>(x),4);};
    auto string=[&](std::string_view s,std::string_view v){key(s,8);str(meta,v);};
    constexpr unsigned d=32,h=8,nq=4,nk=2,ff=32;
    string("general.architecture","plamo3");integer("plamo3.embedding_length",d);integer("plamo3.block_count",2);
    integer("plamo3.attention.head_count",nq);integer("plamo3.attention.head_count_kv",nk);integer("plamo3.feed_forward_length",ff);
    integer("plamo3.attention.key_length",h);integer("plamo3.context_length",128);integer("plamo3.attention.sliding_window",window);
    integer("plamo3.attention.sliding_window_pattern",2);scalar("plamo3.attention.layer_norm_rms_epsilon",1e-6f);
    scalar("plamo3.rope.freq_base",10000);scalar("plamo3.rope.freq_base_swa",1000);
    string("plamo3.rope.scaling.type","yarn");scalar("plamo3.rope.scaling.factor",2);integer("plamo3.rope.scaling.original_context_length",16);
    std::vector<std::string> pieces{"<|plamo:unk|>","<|plamo:bos|>","<|plamo:eos|>","<|plamo:pad|>","<|plamo:tag|>","<|plamo:msg|>","<|plamo:key|>","<|plamo:val|>","hello","he","llo","日本","語","a","aaaa"," ","  "};
    unsigned ordinary=pieces.size();
    for(unsigned i=0;i<256;++i){char s[7];std::snprintf(s,sizeof(s),"<0x%02X>",i);pieces.emplace_back(s);}
    const unsigned vocab=pieces.size();
    string("tokenizer.ggml.model","plamo3");integer("tokenizer.ggml.bos_token_id",1);integer("tokenizer.ggml.eos_token_id",2);
    key("tokenizer.ggml.tokens",9);u(meta,8,4);u(meta,vocab,8);for(auto& p:pieces)str(meta,p);
    key("tokenizer.ggml.scores",9);u(meta,6,4);u(meta,vocab,8);for(unsigned i=0;i<vocab;++i)u(meta,std::bit_cast<uint32_t>(i==8?-1.f:-2.f),4);
    key("tokenizer.ggml.token_type",9);u(meta,5,4);u(meta,vocab,8);for(unsigned i=0;i<vocab;++i)u(meta,i>=ordinary?6:i==0?2:i<8?3:1,4);
    std::mt19937 rng(53);
    auto tensor=[&](std::string_view name,unsigned rows,unsigned cols,unsigned type,bool norm=false){
        ++tensors;weights.resize((weights.size()+31)/32*32);
        str(table,name);u(table,rows==1?1:2,4);u(table,cols,8);if(rows!=1)u(table,rows,8);
        u(table,type,4);u(table,weights.size(),8);
        if(type==0){
            for(unsigned j=0;j<rows*cols;++j){float x=norm?0.8f+float(j%5)*.1f:float(int(rng()%21)-10)*.025f;u(weights,std::bit_cast<uint32_t>(x),4);}
        }else if(type==2){
            check(cols%32==0,"fixture packed row");
            for(unsigned j=0;j<rows*cols/32;++j){u(weights,0x2800,2);for(unsigned b=0;b<16;++b)weights.push_back(uint8_t(rng()));}
        }else throw std::invalid_argument("fixture tensor type");
    };
    tensor("token_embd.weight",vocab,d,2);
    tensor("output_norm.weight",1,d,0,true);
    for(unsigned i=0;i<2;++i){
        const auto b="blk."+std::to_string(i)+".";
        tensor(b+"attn_norm.weight",1,d,0,true);tensor(b+"attn_qkv.weight",(nq+2*nk)*h,d,2);
        tensor(b+"attn_q_norm.weight",1,h,0,true);tensor(b+"attn_k_norm.weight",1,h,0,true);
        tensor(b+"attn_output.weight",d,nq*h,2);tensor(b+"post_attention_norm",1,d,0,true);
        tensor(b+"ffn_norm.weight",1,d,0,true);tensor(b+"ffn_up.weight",2*ff,d,2);
        tensor(b+"ffn_down.weight",d,ff,2);tensor(b+"post_ffw_norm",1,d,0,true);
    }
    Bytes data{'G','G','U','F'};u(data,3,4);u(data,tensors,8);u(data,kvs,8);
    data.insert(data.end(),meta.begin(),meta.end());data.insert(data.end(),table.begin(),table.end());
    data.resize((data.size()+31)/32*32);data.insert(data.end(),weights.begin(),weights.end());data.resize((data.size()+31)/32*32);
    std::ofstream out(path,std::ios::binary);out.write(reinterpret_cast<char*>(data.data()),std::streamsize(data.size()));check(bool(out),"write fixture");
}
static std::vector<std::vector<float>> inspect(rt::plamo::Session& session){
    auto& tok=session.tokenizer();
    check(tok.encode("hello",false)==std::vector<uint32_t>{8},"unigram score/longest parity");
    check(tok.encode("日本語",false)==std::vector<uint32_t>({11,12}),"UTF8 unigram parity");
    check(tok.encode("aaaa  ",false)==std::vector<uint32_t>({14,16}),"repeated segmentation");
    check(tok.encode("<|plamo:tag|>hello",true)==std::vector<uint32_t>({1,4,8}),"special control tokens");
    check(tok.encode("🙂",false).size()==4,"UTF8 byte fallback");
    auto ids=tok.encode("🙂",false);std::string round;for(auto id:ids)round+=tok.piece(id);check(round=="🙂","byte detokenization");
    auto& model=session.model();std::vector<std::vector<float>> result;
    for(unsigned t:{1,8,11,12,8,13})result.push_back(model.step(t));
    check(model.position()==6&&model.config().local[0]&&!model.config().local[1],"mixed local/global graph");
    model.reset();auto reset=model.step(1);check(reset==result.front(),"KV reset or stale cache");
    // A whole batch and a split batch must reproduce sequential final logits,
    // including positions after the local KV ring has wrapped.
    const std::array<uint32_t,6> prompt{1,8,11,12,8,13};
    auto parity=[&](const std::vector<float>& actual,const std::vector<float>& ref){
        check(actual.size()==ref.size(),"batch logit extent");
        for(size_t j=0;j<ref.size();++j)
            check(std::abs(actual[j]-ref[j])<=0.003+0.003*std::abs(ref[j]),"batch vs sequential logits");
    };
    model.reset();parity(model.advance(prompt),result.back());
    model.reset();model.advance(std::span<const uint32_t>(prompt).first(3),false);
    parity(model.advance(std::span<const uint32_t>(prompt).subspan(3)),result.back());
    model.reset();model.advance(std::span<const uint32_t>(prompt).first(5),false);
    parity(model.step(prompt.back()),result.back());
    // Restore compact ring state across a wrap and verify exactly the
    // same next-token logits, including both mirrored local KV spans.
    model.reset();model.advance(prompt,false);
    std::vector<unsigned char> snapshot(model.checkpoint_bytes(6,false));
    check(model.save_checkpoint(6,snapshot.data(),snapshot.size())==snapshot.size(),"compact KV checkpoint");
    check(!model.checkpoint_possible(5),"overwritten local KV history");
    check(!model.reusable_checkpoint(6,5),"cannot slice checkpoint after ring overwrite");
    auto expected=model.step(8);
    model.reset();model.step(12);
    std::vector<float> terminal;
    check(model.restore_checkpoint(6,snapshot.data(),snapshot.size(),terminal)&&terminal.empty(),"compact KV restore");
    check(model.step(8)==expected,"KV checkpoint continuation");
    check(!model.restore_checkpoint(5,snapshot.data(),snapshot.size(),terminal),"wrong checkpoint position");
    std::cout<<"roots_plamo_batch_parity=yes tokens=6 local_ring_wrap=yes checkpoint_restore=yes"<<std::endl;
    bool tokenizing=false,prefill=false,decode=false,finished=false;unsigned layers=0;
    auto completion=session.complete("hello",2,[&](const rt::plamo::CompletionProgress& p){
        auto phase=std::string_view(p.phase);
        tokenizing|=phase=="tokenizing";
        prefill|=phase=="prefill"&&p.completed==p.total&&p.total==2;
        decode|=phase=="decode";
        finished|=phase=="complete";
        if(p.layers_completed)++layers;
    });
    check(completion.prompt_tokens==std::vector<uint32_t>({1,8})&&completion.tokens.size()<=2,"native completion loop");
    check(tokenizing&&prefill&&decode&&finished&&layers>=2,"native completion progress");
    return result;
}
static std::vector<std::vector<float>> cpu_fixture(const std::filesystem::path& path){
    mem::fabric f;rt::dma::map_ram(f,"ram",32ull*1024*1024);rt::MixedRaxCpuProvider cpu(4);
    rt::plamo::Session session(path,f,"ram",cpu,16);
    auto result=inspect(session);check(cpu.rax_calls()>0,"PLaMo did not dispatch RAX");
    {
        mem::fabric old_f;rt::dma::map_ram(old_f,"ram",32ull*1024*1024);rt::MixedRaxCpuProvider old_cpu(4);
        rt::plamo::Session old(path,old_f,"ram",old_cpu,16,32,{},true);
        auto ref=inspect(old);
        check(result.size()==ref.size(),"fused attention positions");
        for(size_t i=0;i<ref.size();++i){
            check(ref[i].size()==result[i].size(),"fused attention extent");
            for(size_t j=0;j<ref[i].size();++j)
                check(std::abs(ref[i][j]-result[i][j])<=0.0001f+0.0001f*std::abs(ref[i][j]),"fused attention vs assembly");
        }
        std::cout<<"roots_plamo_fused_attention=yes assembly_parity=yes"<<std::endl;
    }
    for(auto& v:result)check(*std::max_element(v.begin(),v.end())>*std::min_element(v.begin(),v.end()),"degenerate logits");
    std::cout<<"roots_plamo_fixture=yes native_graph=yes tokenizer=yes local_global_kv=yes cpu_rax_calls="<<cpu.rax_calls()<<"\n";return result;
}
static void check_logits(const std::vector<std::vector<float>>& a,const std::vector<std::vector<float>>& b){
    check(a.size()==b.size(),"elastic logit positions");
    for(size_t i=0;i<a.size();++i){
        check(a[i].size()==b[i].size(),"elastic logit extent");
        for(size_t j=0;j<a[i].size();++j)
            check(std::isfinite(a[i][j])&&std::abs(a[i][j]-b[i][j])<=0.003+0.003*std::abs(b[i][j]),"elastic logit parity");
    }
}
static void independent_sequence_fixture(rt::plamo::Session& session){
    auto& m=session.model();using Input=rt::plamo::Model::SequenceInput;
    check(m.sequence_capacity()>=2,"independent lane capacity");
    const std::array<uint32_t,6> a{1,8,11,12,8,13};
    const std::array<uint32_t,3> b{1,12,11};
    m.reset();
    auto ref_a=m.advance(a);auto next_a=m.step(8);auto after_a=m.step(12);
    m.reset();auto ref_b=m.advance(b);auto next_b=m.step(13);
    m.reset(0);m.reset(1);
    const std::array<Input,2> prefill{{{0,a,true},{1,b,true}}};
    auto initial=m.advance_many(prefill);
    check_logits(initial,{ref_a,ref_b});
    check(m.position(0)==6&&m.position(1)==3,"isolated prefill positions");
    std::vector<uint8_t> snapshot(m.checkpoint_bytes(3,true));
    check(m.save_checkpoint(3,snapshot.data(),snapshot.size(),&initial[1],1)==snapshot.size(),"lane checkpoint");
    const uint32_t ta=8,tb=13;
    const std::array<Input,2> decode{{{0,std::span<const uint32_t>(&ta,1),true},{1,std::span<const uint32_t>(&tb,1),true}}};
    check_logits(m.advance_many(decode),{next_a,next_b});
    m.reset(1);std::vector<float> restored;
    check(m.restore_checkpoint(3,snapshot.data(),snapshot.size(),restored,1)&&restored==initial[1],"isolated lane checkpoint restore");
    check(m.position(0)==7&&m.position(1)==3,"lane restore did not affect neighbor");
    const uint32_t tc=12;
    const Input one{0,std::span<const uint32_t>(&tc,1),true};
    check_logits(m.advance_many(std::span<const Input>(&one,1)),{after_a});
    std::array<std::string,2> prompts{"hello","日本語"};
    const std::array<unsigned,2> limits{1,3};
    std::array<rt::plamo::Completion,2> serial;
    for(unsigned i=0;i<2;++i)serial[i]=session.complete(prompts[i],limits[i]);
    session.enable_prompt_memo(4*1024*1024);
    std::array<unsigned,2> completions{};std::array<std::string,2> streamed;
    auto results=session.complete_many(prompts,limits,[&](size_t lane,std::string_view prefix){
        check(prefix.starts_with(streamed.at(lane)),"per-lane stream order");streamed[lane]=prefix;
    },[&](size_t lane,const rt::plamo::Completion& out){
        ++completions.at(lane);check(out.tokens==serial.at(lane).tokens,"independent sampled token parity");
    });
    auto warm=session.complete_many(prompts,limits);
    for(unsigned i=0;i<2;++i){
        check(completions[i]==1&&results[i].tokens==serial[i].tokens&&results[i].text==serial[i].text,"per-lane completion parity");
        check(warm[i].prefill_tokens_reused==warm[i].prompt_tokens.size()&&warm[i].tokens==results[i].tokens,"batched prompt memo replay");
    }
    std::cout<<"roots_plamo_independent_sequences=yes local_ring=yes isolated_kv=yes stream_parity=yes prompt_memo=yes"<<std::endl;
}
static void shared_prefix_fixture(const std::filesystem::path& source){
    auto path=source;path+=".prefix.gguf";
    struct Cleanup{std::filesystem::path path;~Cleanup(){std::error_code ec;std::filesystem::remove(path,ec);}} cleanup{path};
    fixture(path,64);
    mem::fabric f;rt::dma::map_ram(f,"ram",32ull*1024*1024);rt::MixedRaxCpuProvider cpu(4);
    rt::plamo::Session session(path,f,"ram",cpu,64,32,{},false,4);
    // Both prompts agree on seven tokens; the first snapshot is longer
    // than their common prefix. No geometric checkpoint is at that boundary.
    const std::array<std::string,2> prompts{"hello hello hello hello","hello hello hello 日本語"};
    const std::array<unsigned,2> limits{1,1};
    auto a=session.tokenizer().encode(prompts[0],true,true);
    auto b=session.tokenizer().encode(prompts[1],true,true);
    size_t common=0;while(common<std::min(a.size(),b.size())&&a[common]==b[common])++common;
    check(common>=4&&common<a.size()&&common<b.size()&&common!=8,"subprefix fixture boundary");
    const auto reference=session.complete(prompts[1],1);
    session.enable_prompt_memo(4*1024*1024);
    auto seed=session.complete(prompts[0],1);
    auto partial=session.complete(prompts[1],1);
    check(partial.prefill_tokens_reused==common&&partial.tokens==reference.tokens,"sliced retained checkpoint reuse");
    const auto revision=session.checkpoint_revision();
    auto exact=session.complete(prompts[1],1);
    check(exact.prefill_tokens_reused==exact.prompt_tokens.size()&&session.checkpoint_revision()==revision,"exact checkpoint unchanged");
    // Start with an empty memo, then let one lane populate it and the
    // other consume a subprefix before making its own projections.
    session.enable_prompt_memo(4*1024*1024);
    auto batch=session.complete_many(prompts,limits);
    check(batch[0].tokens==seed.tokens&&batch[1].tokens==reference.tokens,"shared prefix batch token parity");
    check(batch[0].prefill_tokens_reused+batch[1].prefill_tokens_reused>=common,"reuse freshly computed same-batch prefix");
    // Two identical inputs should require just one full prompt prefill.
    session.enable_prompt_memo(4*1024*1024);
    const std::array<std::string,2> same{prompts[0],prompts[0]};
    auto twins=session.complete_many(same,limits);
    check(twins[0].tokens==twins[1].tokens&&twins[0].prefill_tokens_reused+twins[1].prefill_tokens_reused==a.size(),
          "identical batch prompt prefill deduplication");
    std::cout<<"roots_plamo_shared_prefix=yes sliced_checkpoint=yes same_batch_reuse=yes duplicate_prefill_avoided=yes"<<std::endl;
}
static void sequence_cpu_fixture(const std::filesystem::path& path){
    mem::fabric f;rt::dma::map_ram(f,"ram",32ull*1024*1024);rt::MixedRaxCpuProvider cpu(4);
    rt::plamo::Session session(path,f,"ram",cpu,16,16,{},false,4);
    auto& m=session.model();
    const std::array<uint32_t,3> a{1,8,11},b{1,12,13};
    m.reset();auto start=cpu.rax_calls();m.advance(a);m.reset();m.advance(b);
    const auto serial=cpu.rax_calls()-start;
    m.reset(0);m.reset(1);start=cpu.rax_calls();
    const std::array<rt::plamo::Model::SequenceInput,2> inputs{{{0,a,true},{1,b,true}}};
    m.advance_many(inputs);
    check((cpu.rax_calls()-start)*2==serial,"shared projection submissions");
    independent_sequence_fixture(session);
    {
        mem::fabric streaming_f;rt::dma::map_ram(streaming_f,"ram",32ull*1024*1024);
        rt::MixedRaxCpuProvider streaming_cpu(4);
        rt::plamo::Session streaming(path,streaming_f,"ram",streaming_cpu,64,16,{},false,2);
        std::array<std::string,2> prompts{"hello","hello hello hello hello hello hello hello hello hello hello hello hello"};
        const std::array<unsigned,2> limits{1,2};
        const auto long_size=streaming.tokenizer().encode(prompts[1],true,true).size();
        check(long_size>16,"progressive fixture long prompt");
        auto serial=streaming.complete(prompts[1],limits[1]);
        bool short_finished_before_long_prefill=false;
        auto batch=streaming.complete_many(prompts,limits,{},[&](size_t lane,const rt::plamo::Completion&){
            if(lane==0)short_finished_before_long_prefill=streaming.model().position(1)<long_size;
        });
        check(short_finished_before_long_prefill&&batch[1].tokens==serial.tokens,"progressive prefill/decode scheduling");
        std::cout<<"roots_plamo_progressive_prefill=yes short_lane_before_long_prefill=yes"<<std::endl;
    }
    std::cout<<"roots_plamo_shared_projection=yes serial_calls="<<serial<<" batch_calls="<<serial/2<<std::endl;
}
#ifdef __linux__
static void operation_disk_fixture(const std::filesystem::path& source){
    namespace om=roots::rax2::operation_memo;
    const auto path=source.string()+".operation-disk-fixture";
    struct Cleanup{std::filesystem::path path;~Cleanup(){std::error_code ec;std::filesystem::remove(path,ec);}} cleanup{path};
    std::filesystem::remove(path);
    constexpr uint64_t cap=32ull*1024*1024,route=12345;
    const om::Key key{1,0,2,128,128,1};
    std::array<unsigned char,512> x{},y{},out{};
    auto set=[&](unsigned n){
        std::fill(x.begin(),x.end(),uint8_t(n));
        std::fill(y.begin(),y.end(),uint8_t(n^0x5a));
    };
    {
        om::HostMemo memo;memo.limit(4096);
        check(memo.open_disk(path,cap,false,route),"open operation disk");
        for(unsigned i=0;i<96;++i){set(i);check(memo.save(key,x.data(),x.size(),y.data(),y.size()),"save operation disk fixture");}
        check(memo.evictions()>0&&memo.bytes()<=4096,"operation RAM eviction");
        set(0);check(memo.find(key,x.data(),x.size(),out.data(),out.size())&&out==y&&memo.disk_hits()==1,"read through queued or written record after eviction");
        check(memo.drain_disk()&&memo.disk_entries()==96&&memo.disk_pending_bytes()==0,"asynchronous operation directory drained");
        check(memo.commit_disk(route)&&memo.drain_disk(),"operation disk publication");
        // An uncommitted record must not be restored as durable.
        set(120);check(memo.save(key,x.data(),x.size(),y.data(),y.size()),"uncommitted operation");
    }
    {
        om::HostMemo memo;memo.limit(4096);check(memo.open_disk(path,cap,true,route),"restore operation disk");
        check(memo.disk_entries()==96,"restore complete disk directory");
        for(unsigned i=0;i<96;++i){set(i);check(memo.find(key,x.data(),x.size(),out.data(),out.size())&&out==y,"whole-corpus disk replay");}
        check(memo.disk_hits()==96,"real disk hit counters");
        set(120);check(!memo.find(key,x.data(),x.size(),out.data(),out.size()),"reject unpublished tail");
        set(0);x.back()^=1;check(!memo.find(key,x.data(),x.size(),out.data(),out.size()),"verify every activation byte");
    }
    {
        om::HostMemo memo;memo.limit(4096);check(memo.open_disk(path,cap,true,route+1),"open incompatible numerical profile");
        set(0);check(memo.disk_entries()==0&&!memo.find(key,x.data(),x.size(),out.data(),out.size()),"reject incompatible numerical profile");
    }
    std::cout<<"roots_rax_operation_disk_fixture=yes ram_eviction=yes full_corpus_replay=yes exact_bits=yes unpublished_tail_rejected=yes route_seal=yes"<<std::endl;
}
#endif
static void cpu_token_memo_fixture(const std::filesystem::path& path){
    rt::plamo::ResidentOptions options;options.sequence_lanes=2;options.operation_disk_mib=0;options.memo_decode_only=true;
    rt::plamo::Resident resident(path,"cpu",32ull*1024*1024,2,64,std::cout,options);
    auto& model=resident.session().model();using Input=rt::plamo::Model::SequenceInput;
    const uint32_t a=8,b=11,c=13;
    const std::array<Input,2> original{{{0,{&a,1},true},{1,{&b,1},true}}};
    const auto seed=model.advance_many(original);
    model.reset(0);model.reset(1);
    const auto& exec=resident.execution();
    const auto before=exec.cpu_rows(),hits=exec.operation_memo().hits();
    const std::array<Input,2> swapped{{{1,{&b,1},true},{0,{&a,1},true}}};
    const auto replay=model.advance_many(swapped);
    check(replay[0]==seed[1]&&replay[1]==seed[0]&&exec.cpu_rows()==before&&exec.operation_memo().hits()>hits,"CPU token memo reordered batch bypass");
    model.reset(0);model.reset(1);
    const auto token_rows=exec.cpu_token_rows(),physical_rows=exec.cpu_rows();
    const std::array<Input,2> partial{{{0,{&a,1},true},{1,{&c,1},true}}};
    const auto mixed=model.advance_many(partial);
    const auto computed=exec.cpu_token_rows()-token_rows;
    const auto rows=exec.cpu_rows()-physical_rows;
    check(mixed[0]==seed[0]&&rows>0&&computed==rows,"CPU token memo computes only missing lane");
    model.reset(0);check(model.step(c)==mixed[1],"compacted miss logit bit parity");
    // Mixed tile has three tokens but just two admitted decode lanes.
    // Cache only the leading eligible decode row, including its logits.
    model.reset(0);model.reset(1);
    const uint32_t d=14;const std::array<uint32_t,2> prefill{15,16};
    const std::array<Input,2> interleaved{{{0,{&d,1},true},{1,prefill,true}}};
    const auto interleaved_result=model.advance_many(interleaved,{},1);
    model.reset(0);const auto mixed_rows=exec.cpu_token_rows(),mixed_hits=exec.operation_memo().hits();
    check(model.step(d)==interleaved_result[0]&&exec.cpu_token_rows()==mixed_rows&&
          exec.operation_memo().hits()>mixed_hits,"mixed prefill decode row captured and reused on first replay");
    std::cout<<"roots_rax_cpu_token_memo=yes reordered_batch_bypass=yes partial_miss_compaction=yes mixed_prefill_decode_capture=yes bit_parity=yes"<<std::endl;
}
static void elastic_cpu_fixture(const std::filesystem::path& path,const std::vector<std::vector<float>>& ref){
    namespace ep=roots::rax2::elastic;
    const auto selection=ep::parse("gpu@auto+elastic+workers");
    check(selection.automatic_budget&&selection.elastic&&selection.workers,"desktop selection");
    auto plan=ep::partition(100,18,1800,720,256,1.0);
    uint64_t rows=0,gpu=0;
    for(auto p:plan){check(p.row==rows,"elastic row coverage");rows+=p.rows;if(p.gpu)gpu+=p.rows;}
    check(rows==100&&gpu==40,"largest-fit spill partition");
    rt::plamo::Resident resident(path,"cpu@auto+elastic+workers",32*ep::mib,4,64,std::cout);
    check(resident.session().model().batch_capacity()==64,"largest-fit microbatch");
    auto actual=inspect(resident.session());check_logits(actual,ref);
    check(resident.execution().cpu_rows()>0&&resident.execution().gpu_rows()==0&&resident.memory().ram_used>0,"elastic RAM execution");
    resident.session().model().reset();
    auto cold=resident.session().model().step(1);
    auto before=resident.execution().operation_memo().hits(),rows_before=resident.execution().cpu_rows();
    resident.session().model().reset();auto warm=resident.session().model().step(1);
    check(cold==warm&&resident.execution().operation_memo().hits()>before&&resident.execution().cpu_rows()==rows_before,
          "exact projection memo bypass");
    std::string streamed;
    auto first=resident.complete("hello",2,{},[&](std::string_view prefix){
        check(prefix.starts_with(streamed),"stream prefix order");streamed=prefix;
    });
    check(streamed==first.text,"native streamed text parity");
    auto second=resident.complete("hello",2);
    check(second.prefill_tokens_reused==second.prompt_tokens.size()&&first.tokens==second.tokens,
          "complete prompt checkpoint replay");
    auto extension=resident.complete("hello<|plamo:tag|>he",2);
    check(extension.prefill_tokens_reused>=first.prompt_tokens.size(),"longest exact shared prompt prefix");
    std::cout<<"roots_plamo_elastic_cpu=yes largest_batch=64 row_spill=yes prompt_memo=yes operation_memo=yes"<<std::endl;
}
#if defined(__linux__) && !defined(__ANDROID__)
static void persistent_fixture(const std::filesystem::path& path){
    auto dir=std::filesystem::absolute(path);dir+=".rax-cache";
    struct Cleanup{
        std::filesystem::path dir;
        std::map<std::string,std::optional<std::string>> prior;
        void set(const char* key,const std::string& value){
            const char* old=std::getenv(key);prior[key]=old?std::optional<std::string>(old):std::nullopt;
            if(setenv(key,value.c_str(),1)!=0)throw std::runtime_error("cache fixture environment");
        }
        ~Cleanup(){
            for(auto& [k,v]:prior)if(v)setenv(k.c_str(),v->c_str(),1);else unsetenv(k.c_str());
            std::error_code ec;std::filesystem::remove_all(dir,ec);
        }
    } cleanup{dir};
    std::filesystem::remove_all(dir);
    cleanup.set("ROOTS_RAX_CPU_FP32","0");cleanup.set("ROOTS_RAX_PERSIST","1");cleanup.set("ROOTS_RAX_PERSIST_DIR","");
    cleanup.set("ROOTS_RAX_PROMPT_MEMO_MIB","4");cleanup.set("ROOTS_RAX_OPERATION_MEMO_MIB","4");
    std::vector<uint32_t> generated;std::vector<float> projection;
    {
        rt::plamo::Resident r(path,"cpu",256ull*1024*1024,2,64,std::cout);
        auto first=r.complete("hello",2);generated=first.tokens;
        check(first.prefill_tokens_reused==0,"fresh archive prompt");
        r.session().model().reset();projection=r.session().model().step(1);
    }
    {
        rt::plamo::Resident r(path,"cpu",256ull*1024*1024,2,64,std::cout);
        auto warm=r.complete("hello",2);
        check(warm.prefill_tokens_reused==warm.prompt_tokens.size()&&warm.tokens==generated,"persistent KV replay");
        r.session().model().reset();const auto rows=r.execution().cpu_rows(),hits=r.execution().operation_memo().hits();
        check(r.session().model().step(1)==projection&&r.execution().cpu_rows()==rows&&
              r.execution().operation_memo().hits()>hits,"persistent projection memo");
    }
    std::cout<<"roots_rax_persistent_fixture=yes default_enabled=yes adaptive_cpu=yes kv_restore=yes operation_restore=yes"<<std::endl;
}
#endif
#ifdef ROOTS_MOBILE_VULKAN
static void elastic_gpu_fixture(const std::filesystem::path& path,const std::vector<std::vector<float>>& ref,const rt::dma::VulkanDevice& device){
    namespace er=rt::elastic;
    mem::fabric f;rt::dma::map_ram(f,"ram",16ull*1024*1024);device.map(f,"vk-scratch",1024*1024);
    auto pool=std::make_shared<er::Pool>();pool->gpu=device.weight_provider();
    pool->ram_cap=pool->gpu_cap=pool->total_cap=16ull*1024*1024;
    pool->fraction=.5;pool->gpu_range=1024; // force multiple row chunks
    er::Placement place(f,pool);er::Provider p(f,4,device,"vk-scratch",1024*1024,device.storage_range());
    p.enable_operation_memo(4*1024*1024);
    rt::plamo::Session session(path,f,"ram",p,64,64,[&](auto type,auto cols){return place.endpoint(type,cols);},false,4);
    check_logits(inspect(session),ref);
    check(pool->gpu_used&&pool->ram_used&&p.cpu_rows()&&p.gpu_rows()&&p.overlap_calls(),"actual CPU/GPU overlap");
    session.model().reset();auto cold=session.model().step(1);
    const auto gpu_before=p.gpu_calls(),cpu_before=p.cpu_rows(),memo_before=p.operation_memo().hits();
    session.model().reset();auto warm=session.model().step(1);
    check(cold==warm&&p.gpu_calls()==gpu_before&&p.cpu_rows()==cpu_before&&p.operation_memo().hits()>memo_before,
          "GPU/CPU memo hit bypass");
    std::cout<<"roots_rax_elastic_memo=yes gpu_dispatches_avoided=yes"<<std::endl;
    independent_sequence_fixture(session);
    std::cout<<"roots_plamo_elastic_split=yes overlap_calls="<<p.overlap_calls()
             <<" cpu_rows="<<p.cpu_rows()<<" gpu_rows="<<p.gpu_rows()
             <<" subgroup="<<device.subgroup_size()<<std::endl;
}
static int gpu_fixture(const std::filesystem::path& path,const std::vector<std::vector<float>>& ref){
    std::unique_ptr<rt::dma::VulkanDevice> d;
    try{d=std::make_unique<rt::dma::VulkanDevice>();}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 77;}
    mem::fabric f;d->map(f,"vk",32ull*1024*1024);rt::dma::MixedRaxVulkanProvider gpu(*d,"vk",true);
    rt::plamo::Session s(path,f,"vk",gpu,16);auto actual=inspect(s);
    check(actual.size()==ref.size()&&gpu.gpu_calls()>0,"GPU graph dispatch");
    double peak=0;
    for(size_t i=0;i<ref.size();++i)for(size_t j=0;j<ref[i].size();++j){
        auto e=std::abs(ref[i][j]-actual[i][j]);peak=std::max(peak,double(e));
        check(e<=0.003+0.003*std::abs(ref[i][j]),"PLaMo CPU/GPU logit parity");
    }
    std::cout<<"roots_plamo_vulkan_fixture=yes gpu_dispatches="<<gpu.gpu_calls()<<" peak_logit_error="<<peak<<"\n";
    elastic_gpu_fixture(path,ref,*d);
    return 0;
}
#endif
int main(int argc,char** argv)try{
    if(argc<2)throw std::invalid_argument("usage: roots-mobile-plamo-check fixture FILE [vulkan] | model FILE [gpu@auto+elastic+workers|cpu|vulkan] [--ctx N --threads N --budget-mib N --repeat N --app-profile 0|1 --screen N --sentences N --sentence-offset N --sentence-file UTF8_TSV]");
    std::string mode=argv[1];
    if(mode=="persist-fixture"&&argc>=4&&argc<=5){
        auto path=std::filesystem::absolute(argv[2]);
        auto dir=path;dir+=".rax-cache";
        const std::string action=argv[3],selection=argc==5?argv[4]:"cpu";
        if(action=="cleanup"){
            std::filesystem::remove_all(dir);std::filesystem::remove(path);return 0;
        }
        check(action=="seed"||action=="restore","persistent fixture action");
        if(action=="seed"){std::filesystem::remove_all(dir);fixture(path);}
        rt::plamo::Resident resident(path,selection,256ull*1024*1024,2,64,std::cout);
        auto result=resident.complete("hello",2);
        const auto hits=resident.execution().operation_memo().hits();
        if(action=="seed")check(result.prefill_tokens_reused==0,"fresh process prompt");
        else check(result.prefill_tokens_reused==result.prompt_tokens.size(),"persisted process prompt");
        auto& model=resident.session().model();model.reset();
        auto cpu=resident.execution().cpu_rows(),gpu=resident.execution().gpu_calls();
        auto logits=model.step(1);
        check(!logits.empty(),"persistent process logits");
        if(action=="restore")check(resident.execution().cpu_rows()==cpu&&resident.execution().gpu_calls()==gpu&&
                                  resident.execution().operation_memo().hits()>hits,"persisted process projection bypass");
        std::cout<<"roots_rax_persistent_process="<<action<<" route="<<resident.route()
                 <<" prefill_tokens_reused="<<result.prefill_tokens_reused
                 <<" operation_hits="<<resident.execution().operation_memo().hits()<<std::endl;
        return 0;
    }
    if(mode=="fixture"&&(argc==3||argc==4)){
        auto path=std::filesystem::path(argv[2]);fixture(path);
        struct Delete{std::filesystem::path p;~Delete(){std::error_code ec;auto cache=p;cache+=".rax-cache";std::filesystem::remove_all(cache,ec);std::filesystem::remove(p,ec);}} cleanup{path};
        auto ref=cpu_fixture(path);
        elastic_cpu_fixture(path,ref);
        sequence_cpu_fixture(path);
        shared_prefix_fixture(path);
        cpu_token_memo_fixture(path);
#ifdef __linux__
        operation_disk_fixture(path);
#endif
#if defined(__linux__) && !defined(__ANDROID__)
        if(argc==3)persistent_fixture(path);
#endif
        if(argc==4){
#ifdef ROOTS_MOBILE_VULKAN
            if(std::string(argv[3])=="vulkan")return gpu_fixture(path,ref);
#endif
            return 77;
        }return 0;
    }
    if(mode=="model"&&argc>=3){
        std::string selection="gpu@auto+elastic+workers";unsigned context=512,threads=0,repeat=1,screen=0,sentences=0,sentence_offset=0;uint64_t budget=0;bool app_profile=false;
        std::filesystem::path sentence_file;
        int index=3;
        if(index<argc&&!std::string_view(argv[index]).starts_with("--"))selection=argv[index++];
        for(;index<argc;index+=2){
            check(index+1<argc,"missing RAX option value");
            std::string option=argv[index];
            if(option=="--sentence-file"){sentence_file=argv[index+1];check(!sentence_file.empty(),"sentence file path");continue;}
            size_t end=0;
            auto n=std::stoull(argv[index+1],&end);
            check(end==std::string_view(argv[index+1]).size(),"invalid RAX option");
            if(option=="--ctx"){check(n>=8&&n<=8192,"context bound");context=unsigned(n);}
            else if(option=="--threads"){check(n<=16,"worker bound");threads=unsigned(n);}
            else if(option=="--budget-mib"){check(n<=65536,"memory bound");budget=n*1024*1024;}
            else if(option=="--repeat"){check(n>=1&&n<=20,"repeat bound");repeat=unsigned(n);}
            else if(option=="--app-profile"){check(n<=1,"app profile bound");app_profile=n==1;}
            else if(option=="--screen"){check(n>=2&&n<=4,"screen batch bound");screen=unsigned(n);}
            else if(option=="--sentences"){check(n>=1&&n<=256,"sentence suite bound");sentences=unsigned(n);}
            else if(option=="--sentence-offset"){check(n<=255,"sentence suite offset bound");sentence_offset=unsigned(n);}
            else throw std::invalid_argument("unknown RAX option");
        }
        check((!sentence_offset&&sentence_file.empty())||sentences,"sentence offset/file requires --sentences");
        check(sentence_offset+sentences<=(sentence_file.empty()?30u:256u),"sentence suite range exceeds corpus");
        rt::plamo::ResidentOptions options;
        if(app_profile){options.max_batch=512;options.memo_decode_only=true;options.sequence_lanes=4;options.prompt_memo_mib=64;}
        if(screen)options.sequence_lanes=screen;
        rt::plamo::Resident resident(argv[2],selection,budget,threads,context,std::cout,options);
        auto& s=resident.session();auto& execution=resident.execution();
        std::cout<<"roots_plamo_model_loaded=yes resident_bytes="<<s.model().resident_bytes()<<" kv_bytes="<<s.model().kv_bytes()<<"\n"<<std::flush;
        if(sentences){
            // A whole-corpus pass, rather than repeating one cached input.
            // Fixed distinct inputs make retention across rounds and
            // process restarts measurable; do not assume pass 1 is cold.
            struct Sample{std::string source,reference;};
            std::vector<Sample> samples{
                {"窓を閉めてください。","Please close the window."},
                {"駅前のパン屋は朝七時に開きます。","The bakery in front of the station opens at seven in the morning."},
                {"昨日借りた本を図書館に返しました。","I returned the book I borrowed yesterday to the library."},
                {"この電車は京都まで行きますか？","Does this train go to Kyoto?"},
                {"仕事が終わったら、母に電話するつもりです。","I plan to call my mother after work."},
                {"犬が庭で走り回っている間、猫はソファで眠っていました。","While the dog was running around the garden, the cat was sleeping on the sofa."},
                {"新しい写真を送ってくれてありがとう。海がとてもきれいですね。","Thank you for sending the new photos. The sea is very beautiful."},
                {"財布を家に忘れたことに気づいたので、駅から引き返しました。","I realized I had left my wallet at home, so I turned back from the station."},
                {"雨が強くなる前に買い物を済ませて、夕食の準備を始めましょう。","Let's finish shopping before the rain gets heavier and start preparing dinner."},
                {"明日の会議に参加できない場合は、今日中に資料を確認して意見をメールで送ってください。","If you cannot attend tomorrow's meeting, please review the materials today and email your comments."},
                {"鍵が見つかりません。","I can't find my keys."},
                {"この靴は少し大きすぎます。","These shoes are a little too big."},
                {"日曜日に友達と美術館へ行きます。","I'm going to the art museum with a friend on Sunday."},
                {"冷蔵庫の中に牛乳が残っていますか？","Is there any milk left in the refrigerator?"},
                {"帰り道に新しい喫茶店を見つけました。","I found a new café on my way home."},
                {"山の頂上から見る夕焼けは、想像していたよりも美しかったです。","The sunset from the mountaintop was more beautiful than I had imagined."},
                {"携帯電話の充電が切れそうなので、近くでコンセントを探しています。","My phone is about to run out of battery, so I'm looking for a nearby power outlet."},
                {"弟が作ったスープは少し辛かったけれど、みんなでおいしくいただきました。","The soup my younger brother made was a little spicy, but we all enjoyed it."},
                {"荷物が予定より早く届いたので、午後は安心して散歩に出かけられそうです。","The package arrived earlier than expected, so I should be able to go for a walk this afternoon without worrying."},
                {"予約した部屋の暖房が壊れていたため、受付の方に別の部屋へ変更できるか尋ねました。","Because the heating in the room I booked was broken, I asked the receptionist whether I could change to another room."},
                {"今日は早く起きました。","I woke up early today."},
                {"傘を持っていくのを忘れました。","I forgot to bring an umbrella."},
                {"この曲を聴くと元気になります。","Listening to this song cheers me up."},
                {"週末は家でゆっくり過ごす予定です。","I plan to spend a relaxing weekend at home."},
                {"久しぶりに友達から連絡が来ました。","I heard from a friend for the first time in a while."},
                {"桜が咲き始めたので、カメラを持って公園へ行きました。","The cherry blossoms had started to bloom, so I took my camera to the park."},
                {"電車が遅れているため、約束の時間に間に合わないかもしれません。","The train is delayed, so I might not make it to our appointment on time."},
                {"最近は寝る前にスマートフォンを見ないように気をつけています。","Lately, I've been trying not to look at my smartphone before bed."},
                {"説明書を読んでも使い方がよく分からなかったので、店員さんに聞いてみました。","Even after reading the instructions, I wasn't sure how to use it, so I asked a store clerk."},
                {"せっかく遠くまで来たのだから、帰る前に地元で人気のある料理を食べてみたいです。","Since we've come all this way, I'd like to try some popular local food before going home."}
            };
            // Keep future corpus updates outside the executable so they
            // don't invalidate the existing numerical cache identity.
            // UTF-8, one source per line, optionally followed by a tab
            // and a human reference translation. No reference is inferred.
            if(!sentence_file.empty()){
                check(std::filesystem::is_regular_file(sentence_file)&&
                      std::filesystem::file_size(sentence_file)<=1024*1024,"sentence file size");
                std::ifstream in(sentence_file,std::ios::binary);
                check(bool(in),"open sentence file");
                samples.clear();std::string line;bool first=true;
                while(std::getline(in,line)){
                    if(first&&line.starts_with("\xEF\xBB\xBF"))line.erase(0,3);
                    first=false;
                    if(!line.empty()&&line.back()=='\r')line.pop_back();
                    if(line.empty())continue;
                    const auto tab=line.find('\t');
                    auto source=line.substr(0,tab);
                    auto reference=tab==std::string::npos?std::string{}:line.substr(tab+1);
                    check(!source.empty()&&source.size()<=16384&&reference.size()<=16384&&samples.size()<256,"sentence file row bound");
                    check(std::none_of(samples.begin(),samples.end(),[&](const Sample& item){return item.source==source;}),"duplicate sentence file input");
                    samples.push_back({std::move(source),std::move(reference)});
                }
                check(in.eof()&&!in.bad(),"read sentence file");
            }
            check(sentence_offset+sentences<=samples.size(),"sentence file range");
            using clock=std::chrono::steady_clock;
            const unsigned width=screen?std::min(screen,std::min(s.model().sequence_capacity(),s.model().batch_capacity())):1u;
            check(width>0,"sentence suite workspace");
            std::vector<std::string> prompts;
            std::vector<unsigned> limits;
            for(unsigned i=0;i<sentences;++i){
                prompts.push_back(rt::plamo::translation_prompt(samples[sentence_offset+i].source,"en","ja"));
                const auto count=s.tokenizer().encode(prompts.back(),true,true).size();
                check(count<s.model().config().context,"sentence suite prompt context");
                limits.push_back(unsigned(std::min<size_t>(512,s.model().config().context-count)));
            }
            std::vector<std::vector<uint32_t>> initial_tokens(sentences);
            std::vector<std::string> initial_text(sentences);
            std::cout<<"roots_rax_sentence_suite=yes sentences="<<sentences
                     <<" sentence_offset="<<sentence_offset<<" corpus="<<(sentence_file.empty()?"builtin":"file")<<" passes="<<repeat<<" mode="<<(width==1?"serial":"batch")<<" width="<<width
                     <<" route="<<resident.route()<<" context="<<s.model().config().context
                     <<" app_profile="<<(app_profile?"yes":"no")<<std::endl;
            for(unsigned pass=1;pass<=repeat;++pass){
                const auto pass_start=clock::now();
                const auto pass_cpu=execution.cpu_rows(),pass_gpu=execution.gpu_calls();
                const auto pass_hits=execution.operation_memo().hits(),pass_lookups=execution.operation_memo().lookups();
                const auto pass_disk=execution.operation_memo().disk_hits(),pass_evictions=execution.operation_memo().evictions(),pass_token_rows=execution.cpu_token_rows();
                const auto pass_pending_hits=execution.operation_memo().disk_pending_hits(),pass_writer_stalls=execution.operation_memo().disk_writer_stalls(),pass_i8mm=execution.i8mm_calls();
                size_t generated=0,prompt_count=0,reused=0,exact=0,match=0,stopped=0;
                double total_first=0;
                std::vector<double> latencies;
                for(unsigned base=0;base<sentences;base+=width){
                    const unsigned count=std::min(width,sentences-base);
                    const auto before_cpu=execution.cpu_rows(),before_gpu=execution.gpu_calls();
                    const auto before_hits=execution.operation_memo().hits(),before_lookups=execution.operation_memo().lookups();
                    const auto before_disk=execution.operation_memo().disk_hits(),before_tokens=execution.cpu_token_rows();
                    const auto start=clock::now();
                    std::vector<double> completion_ms(count);
                    for(unsigned i=0;i<count;++i)
                        std::cout<<"suite_input pass="<<pass<<" sentence="<<sentence_offset+base+i+1
                                 <<" source="<<std::quoted(samples[sentence_offset+base+i].source)<<std::endl;
                    auto output=resident.complete_many(std::span<const std::string>(prompts).subspan(base,count),
                        std::span<const unsigned>(limits).subspan(base,count),{},
                        [&](size_t lane,const rt::plamo::Completion&){
                            completion_ms.at(lane)=std::chrono::duration<double,std::milli>(clock::now()-start).count();
                        });
                    const auto elapsed=std::chrono::duration<double,std::milli>(clock::now()-start).count();
                    size_t group_generated=0,group_reused=0,group_prompt=0;
                    for(unsigned j=0;j<count;++j){
                        const auto i=base+j;const auto& result=output.at(j);
                        check(!result.text.empty(),"empty sentence suite translation");
                        if(pass==1){initial_tokens[i]=result.tokens;initial_text[i]=result.text;}
                        const bool same=initial_tokens[i]==result.tokens&&initial_text[i]==result.text;
                        const bool full=result.prefill_tokens_reused==result.prompt_tokens.size();
                        match+=same;exact+=full;stopped+=result.stopped;
                        generated+=result.tokens.size();prompt_count+=result.prompt_tokens.size();reused+=result.prefill_tokens_reused;
                        group_generated+=result.tokens.size();group_prompt+=result.prompt_tokens.size();group_reused+=result.prefill_tokens_reused;
                        total_first+=result.first_token_ms;latencies.push_back(completion_ms[j]);
                        std::cout<<"suite_sentence pass="<<pass<<" sentence="<<sentence_offset+i+1
                                 <<" prompt_tokens="<<result.prompt_tokens.size()
                                 <<" reused="<<result.prefill_tokens_reused
                                 <<" computed_prefill_tokens="<<result.prompt_tokens.size()-result.prefill_tokens_reused
                                 <<" generated_tokens="<<result.tokens.size()
                                 <<" first_token_ms="<<result.first_token_ms
                                 <<" prefill_ms="<<result.prefill_ms<<" decode_ms="<<result.decode_ms
                                 <<" completion_ms="<<completion_ms[j]
                                 <<" stopped="<<(result.stopped?"yes":"no")
                                 <<" replay_match="<<(pass==1?"baseline":same?"yes":"no")
                                 <<" translation="<<std::quoted(result.text)
                                 <<" reference="<<std::quoted(samples[sentence_offset+i].reference)<<std::endl;
                    }
                    // Projection counters are shared by all lanes and must
                    // not be repeated/attributed to individual sequences.
                    std::cout<<"suite_group pass="<<pass<<" first_sentence="<<sentence_offset+base+1<<" sequences="<<count
                             <<" elapsed_ms="<<elapsed<<" generated_tokens="<<group_generated
                             <<" computed_prefill_tokens="<<group_prompt-group_reused
                             <<" cpu_rows="<<execution.cpu_rows()-before_cpu
                             <<" gpu_dispatches="<<execution.gpu_calls()-before_gpu
                             <<" operation_hits="<<execution.operation_memo().hits()-before_hits
                             <<"/"<<execution.operation_memo().lookups()-before_lookups
                             <<" operation_disk_hits="<<execution.operation_memo().disk_hits()-before_disk
                             <<" cpu_token_rows="<<execution.cpu_token_rows()-before_tokens
                             <<" persistence_enqueue_ms="<<output.front().persist_ms<<std::endl;
                }
                const auto elapsed=std::chrono::duration<double,std::milli>(clock::now()-pass_start).count();
                std::sort(latencies.begin(),latencies.end());
                const double median=(latencies[(latencies.size()-1)/2]+latencies[latencies.size()/2])/2;
                std::cout<<"roots_rax_suite_summary=yes pass="<<pass<<" sentences="<<sentences
                         <<" sentence_offset="<<sentence_offset<<" elapsed_ms="<<elapsed<<" sentences_per_second="<<(elapsed>0?1000*sentences/elapsed:0)
                         <<" aggregate_tps="<<(elapsed>0?1000*generated/elapsed:0)
                         <<" mean_first_token_ms="<<total_first/sentences<<" median_completion_ms="<<median
                         <<" generated_tokens="<<generated<<" prompt_tokens="<<prompt_count
                         <<" prefill_tokens_reused="<<reused<<" computed_prefill_tokens="<<prompt_count-reused
                         <<" full_prefill_hits="<<exact<<"/"<<sentences
                         <<" operation_hits="<<execution.operation_memo().hits()-pass_hits
                         <<"/"<<execution.operation_memo().lookups()-pass_lookups
                         <<" operation_disk_hits="<<execution.operation_memo().disk_hits()-pass_disk
                         <<" operation_ram_evictions="<<execution.operation_memo().evictions()-pass_evictions
                         <<" operation_disk_entries="<<execution.operation_memo().disk_entries()
                         <<" operation_disk_capacity="<<execution.operation_memo().disk_capacity()
                         <<" operation_writer_pending_bytes="<<execution.operation_memo().disk_pending_bytes()
                         <<" operation_writer_stalls="<<execution.operation_memo().disk_writer_stalls()-pass_writer_stalls
                         <<" operation_pending_hits="<<execution.operation_memo().disk_pending_hits()-pass_pending_hits
                         <<" i8mm_calls="<<execution.i8mm_calls()-pass_i8mm
                         <<" cpu_token_rows="<<execution.cpu_token_rows()-pass_token_rows
                         <<" cpu_rows="<<execution.cpu_rows()-pass_cpu<<" gpu_dispatches="<<execution.gpu_calls()-pass_gpu
                         <<" stopped="<<stopped<<"/"<<sentences<<" replay_match="<<match<<"/"<<sentences
                         <<" prompt_memo_bytes="<<s.prompt_memo_bytes()
                         <<" operation_memo_bytes="<<execution.operation_memo().bytes()<<std::endl;
            }
            return 0;
        }
        if(screen){
            check(s.model().sequence_capacity()>=screen,"screen benchmark does not fit resident memory");
            const std::array<std::string,4> texts{
                "会議は来週の月曜日に変更されました。",
                "新しい映画を見に行くのが楽しみです。",
                "明日は雨が降るかもしれないので、傘を持っていこう。",
                "今朝は少し寒かったですが、午後から暖かくなりました。"};
            std::vector<std::string> prompts;std::vector<unsigned> limits;
            for(unsigned i=0;i<screen;++i){
                prompts.push_back(rt::plamo::translation_prompt(texts[i],"en","ja"));
                const auto count=s.tokenizer().encode(prompts.back(),true,true).size();
                check(count<context,"screen prompt context");
                limits.push_back(unsigned(std::min<size_t>(128,context-count)));
            }
            using clock=std::chrono::steady_clock;
            for(unsigned run=1;run<=repeat;++run){
                std::vector<rt::plamo::Completion> serial,batch;
                auto measure=[&](bool parallel){
                    auto before=execution.calls(),cpu=execution.cpu_rows(),gpu=execution.gpu_calls(),hits=execution.operation_memo().hits();
                    auto start=clock::now();
                    auto& output=parallel?batch:serial;
                    if(parallel)output=resident.complete_many(prompts,limits);
                    else for(unsigned i=0;i<screen;++i)output.push_back(resident.complete(prompts[i],limits[i]));
                    const auto elapsed=std::chrono::duration<double,std::milli>(clock::now()-start).count();
                    size_t generated=0,reused=0;
                    for(const auto& result:output){generated+=result.tokens.size();reused+=result.prefill_tokens_reused;}
                    std::cout<<"roots_plamo_screen_bench=yes mode="<<(parallel?"batch":"serial")<<" run="<<run
                             <<" sequences="<<screen<<" elapsed_ms="<<elapsed<<" generated_tokens="<<generated
                             <<" aggregate_tps="<<(elapsed>0?1000*generated/elapsed:0)<<" projection_calls="<<execution.calls()-before
                             <<" cpu_rows="<<execution.cpu_rows()-cpu<<" gpu_dispatches="<<execution.gpu_calls()-gpu
                             <<" reused_prompt_tokens="<<reused<<" operation_hits="<<execution.operation_memo().hits()-hits<<std::endl;
                    return elapsed;
                };
                double one,many;
                if(run%2){one=measure(false);many=measure(true);}else{many=measure(true);one=measure(false);}
                unsigned matching=0;
                for(unsigned i=0;i<screen;++i){
                    check(!serial[i].text.empty()&&!batch[i].text.empty(),"empty screen translation");
                    matching+=serial[i].tokens==batch[i].tokens;
                    std::cout<<"lane="<<i<<" serial="<<serial[i].text<<" batch="<<batch[i].text<<std::endl;
                }
                std::cout<<"roots_plamo_screen_compare=yes speedup="<<(many>0?one/many:0)<<" token_match="<<matching<<"/"<<screen<<std::endl;
            }
            return 0;
        }
        auto p=app_profile?rt::plamo::translation_prompt("Bonjour à tous!","en","fr"):
            rt::plamo::translation_prompt("会議は来週の月曜日に変更されました。","en","ja");
        const unsigned output_limit=app_profile?std::min(512u,context>resident.session().tokenizer().encode(p,true,true).size()?context-unsigned(resident.session().tokenizer().encode(p,true,true).size()):0u):48u;
        using clock=std::chrono::steady_clock;
        std::string first_translation;
        for(unsigned run=1;run<=repeat;++run){
        const auto started=clock::now();auto last=started;
        std::string previous;size_t previous_count=0;
        std::cout<<"roots_plamo_test_started=yes selection="<<selection<<" route="<<resident.route()
                 <<" batch_capacity="<<s.model().batch_capacity()<<" max_output_tokens="<<output_limit<<std::endl;
        const auto gpu_before=execution.gpu_calls(),cpu_before=execution.cpu_rows(),lookups_before=execution.operation_memo().lookups(),hits_before=execution.operation_memo().hits();
        std::cout<<"roots_plamo_run="<<run<<"/"<<repeat<<std::endl;
        const auto cpu_ms_before=execution.cpu_ms(),gpu_ms_before=execution.gpu_ms(),attn_ms_before=s.model().attention_ms();
        auto r=resident.complete(p,output_limit,[&](const rt::plamo::CompletionProgress& e){
            const auto now=clock::now();
            const auto phase=std::string_view(e.phase);
            const bool changed=phase!=previous;
            const bool token_done=!e.layers_total&&e.completed!=previous_count;
            if(!changed&&!token_done&&now-last<std::chrono::seconds(1))return;
            previous=phase;previous_count=e.completed;last=now;
            std::cout<<"roots_plamo_progress phase="<<phase;
            if(e.total)std::cout<<" tokens="<<e.completed<<"/"<<e.total;
            if(e.layers_total)std::cout<<" layer="<<e.layers_completed<<"/"<<e.layers_total;
            std::cout<<" elapsed_ms="<<std::chrono::duration_cast<std::chrono::milliseconds>(now-started).count();
            std::cout<<" gpu_dispatches="<<execution.gpu_calls()<<" cpu_rows="<<execution.cpu_rows()
                     <<" gpu_rows="<<execution.gpu_rows()<<" overlap_calls="<<execution.overlap_calls();
            std::cout<<std::endl;
        });
        std::cout<<"translation="<<r.text<<"\nprompt_tokens="<<r.prompt_tokens.size()<<" generated_tokens="<<r.tokens.size()<<" prefill_ms="<<r.prefill_ms<<" decode_ms="<<r.decode_ms<<" prefill_tps="<<(r.prefill_ms>0?1000*r.prompt_tokens.size()/r.prefill_ms:0)<<" tps="<<(r.decode_ms>0?1000*r.decoded/r.decode_ms:0)<<" prefill_tokens_reused="<<r.prefill_tokens_reused<<" cache_restore_ms="<<r.cache_restore_ms<<" cache_save_ms="<<r.cache_save_ms<<"\n";
        std::cout<<"gpu_dispatches="<<execution.gpu_calls()<<" cpu_rows="<<execution.cpu_rows()
                 <<" gpu_rows="<<execution.gpu_rows()<<" overlap_calls="<<execution.overlap_calls()
                 <<" cpu_ms="<<execution.cpu_ms()<<" gpu_ms="<<execution.gpu_ms()
                 <<" residual_calls="<<execution.residual_calls()<<" qualified_cpu_shapes="<<execution.qualified_cpu_shapes()<<std::endl;
        std::cout<<"roots_rax_cache_run=yes gpu_dispatches="<<execution.gpu_calls()-gpu_before
                 <<" cpu_rows="<<execution.cpu_rows()-cpu_before
                 <<" operation_lookups="<<execution.operation_memo().lookups()-lookups_before
                 <<" operation_hits="<<execution.operation_memo().hits()-hits_before
                 <<" operation_memo_bytes="<<execution.operation_memo().bytes()
                 <<" prompt_memo_bytes="<<s.prompt_memo_bytes()<<" prompt_hits="<<s.prompt_hits()<<std::endl;
        std::cout<<"roots_plamo_profile=yes projection_cpu_ms="<<execution.cpu_ms()-cpu_ms_before
                 <<" projection_gpu_ms="<<execution.gpu_ms()-gpu_ms_before<<" attention_ms="<<s.model().attention_ms()-attn_ms_before
                 <<" persistence_enqueue_ms="<<r.persist_ms<<std::endl;
        check(!r.text.empty(),"empty real-model translation");
        if(run==1)first_translation=r.text;else check(first_translation==r.text,"cached translation changed");
        }
        return 0;
    }
    throw std::invalid_argument("invalid PLaMo test invocation");
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
