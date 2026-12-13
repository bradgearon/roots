#include "mapped-model-source.h"
#include <iostream>
#include <iomanip>
#include <limits>

namespace {
using namespace roots::llama_adapter;
using clock_type=std::chrono::steady_clock;
double ms(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
struct options {
    std::string command,map,model,device="CUDA0",prompt;
    int layers=-1,context=2048,tokens=32,repeat=2,threads=8,batch_threads=8;
};
int number(const std::string& s,int low,int high){
    size_t used=0;const auto n=std::stoll(s,&used);
    if(used!=s.size()||n<low||n>high)throw std::invalid_argument("integer option out of range");
    return static_cast<int>(n);
}
void help(){
    std::cout<<"roots-llama inspect --map model.rootsmap\n"
             <<"roots-llama run (--map model.rootsmap | --model original.gguf) --prompt TEXT [options]\n"
             <<"roots-llama verify --map model.rootsmap --model original.gguf --prompt TEXT [options]\n"
             <<"Options: --device CUDA0|CPU --gpu-layers -1..256 --context 256..32768\n"
             <<"         --tokens 1..1024 --repeat 1..20 --threads 1..128 --threads-batch 1..128\n";
}
options parse(int argc,char** argv){
    options o;o.command=argv[1];
    for(int i=2;i<argc;++i){
        std::string k=argv[i];if(i+1>=argc)throw std::invalid_argument("missing value for "+k);
        std::string v=argv[++i];
        if(k=="--map")o.map=v;else if(k=="--model")o.model=v;else if(k=="--device")o.device=v;
        else if(k=="--prompt")o.prompt=v;else if(k=="--gpu-layers")o.layers=number(v,-1,256);
        else if(k=="--context")o.context=number(v,256,32768);else if(k=="--tokens")o.tokens=number(v,1,1024);
        else if(k=="--repeat")o.repeat=number(v,1,20);else if(k=="--threads")o.threads=number(v,1,128);
        else if(k=="--threads-batch")o.batch_threads=number(v,1,128);else throw std::invalid_argument("unknown option "+k);
    }
    if(o.command=="inspect"){
        if(o.map.empty()||!o.model.empty())throw std::invalid_argument("inspect requires --map");
    }else if(o.command=="run"||o.command=="verify"){
        if(o.prompt.empty()||o.prompt.size()>65536||
           (o.command=="run"&&(o.map.empty()==o.model.empty()))||
           (o.command=="verify"&&(o.map.empty()||o.model.empty())))
            throw std::invalid_argument("supply source(s) and nonempty raw prompt");
        if(o.device!="CPU"&&o.device.rfind("CUDA",0)!=0)throw std::invalid_argument("only native CUDA or CPU");
    }else throw std::invalid_argument("unknown command");
    return o;
}
using sequence=std::vector<llama_token>;
sequence tokenize(const llama_vocab* v,const std::string& prompt){
    sequence result(prompt.size()+32);
    int n=llama_tokenize(v,prompt.data(),static_cast<int>(prompt.size()),result.data(),static_cast<int>(result.size()),true,false);
    if(n<0){
        if(n==INT32_MIN||-n>65536)throw std::runtime_error("tokenizer capacity");
        result.resize(-n);n=llama_tokenize(v,prompt.data(),static_cast<int>(prompt.size()),result.data(),static_cast<int>(result.size()),true,false);
    }
    if(n<=0)throw std::runtime_error("tokenization failed");
    result.resize(n);return result;
}
std::string piece(const llama_vocab* v,llama_token t){
    std::string p(128,'\0');
    auto n=llama_token_to_piece(v,t,p.data(),static_cast<int>(p.size()),0,false);
    if(n<0){if(n==INT32_MIN||-n>65536)throw std::runtime_error("token piece capacity");
        p.resize(-n);n=llama_token_to_piece(v,t,p.data(),static_cast<int>(p.size()),0,false);}
    if(n<0)throw std::runtime_error("token piece failed");
    p.resize(n);return p;
}
std::vector<sequence> run(const options& o,bool mapped){
    const char* label=mapped?"rootsmap":"stock";
    ggml_backend_dev_t devices[2]={nullptr,nullptr};
    auto mp=llama_model_default_params();
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.devices=devices;
    mp.n_gpu_layers=o.device=="CPU"?0:o.layers;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts=false;
    if(o.device!="CPU"){
        devices[0]=ggml_backend_dev_by_name(o.device.c_str());
        if(!devices[0]||ggml_backend_dev_type(devices[0])!=GGML_BACKEND_DEVICE_TYPE_GPU)
            throw std::runtime_error("requested native CUDA device unavailable");
    }
    std::unique_ptr<mapped_model_source> source;
    auto start=clock_type::now();
    if(mapped)source=std::make_unique<mapped_model_source>(std::filesystem::u8path(o.map));
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        mapped?source->load(mp):llama_model_load_from_file(o.model.c_str(),mp),llama_model_free);
    if(!model)throw std::runtime_error("model loading failed");
    const auto load_ms=ms(start);
    if(llama_model_has_encoder(model.get())||!llama_model_has_decoder(model.get()))
        throw std::runtime_error("decoder-only generation supported");
    auto cp=llama_context_default_params();
    cp.n_ctx=o.context;cp.n_batch=std::min(256,o.context);cp.n_ubatch=std::min(128,o.context);
    cp.n_threads=o.threads;cp.n_threads_batch=o.batch_threads;
    if(o.device=="CPU"){cp.offload_kqv=false;cp.op_offload=false;}
    start=clock_type::now();
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    if(!ctx)throw std::runtime_error("context initialization failed");
    const auto ctx_ms=ms(start);
    const auto* vocab=llama_model_get_vocab(model.get());
    auto input=tokenize(vocab,o.prompt);
    if(input.size()+static_cast<size_t>(o.tokens)>llama_n_ctx(ctx.get()))
        throw std::runtime_error("prompt plus generation exceeds context");
    auto mem=llama_get_memory(ctx.get());
    if(!mem)throw std::runtime_error("model context has no decoder memory");
    std::cout<<std::fixed<<std::setprecision(3)<<"source="<<label<<" model_load_ms="<<load_ms<<" context_ms="<<ctx_ms;
    if(source)std::cout<<" metadata_read_bytes="<<source->metadata_bytes()<<" weight_read_bytes="<<source->weight_bytes()
                       <<" tensor_callbacks="<<source->tensors();
    std::cout<<"\n";
    const auto baseline=source?source->source_bytes():0;
    std::vector<sequence> outputs;
    for(int req=0;req<o.repeat;++req){
        llama_synchronize(ctx.get());llama_memory_clear(mem,false);
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
        if(!sampler)throw std::runtime_error("sampler initialization failed");
        start=clock_type::now();
        for(size_t at=0;at<input.size();){
            const auto n=std::min<size_t>(llama_n_batch(ctx.get()),input.size()-at);
            if(llama_decode(ctx.get(),llama_batch_get_one(input.data()+at,static_cast<int32_t>(n)))!=0)
                throw std::runtime_error("prompt decode failed");
            at+=n;
        }
        sequence output;double first=0;std::string text;
        for(int i=0;i<o.tokens;++i){
            auto token=llama_sampler_sample(sampler.get(),ctx.get(),-1);
            if(!i)first=ms(start);
            output.push_back(token);
            if(llama_vocab_is_eog(vocab,token))break;
            text+=piece(vocab,token);
            if(i+1<o.tokens&&llama_decode(ctx.get(),llama_batch_get_one(&token,1))!=0)
                throw std::runtime_error("generation decode failed");
        }
        llama_synchronize(ctx.get());const auto elapsed=ms(start);
        if(source&&source->source_bytes()!=baseline)throw std::runtime_error("unexpected RootsMap reload during inference");
        if(!outputs.empty()&&outputs.front()!=output)throw std::runtime_error("resident greedy token mismatch");
        std::cout<<"source="<<label<<" request="<<req+1<<" first_token_ms="<<first<<" total_ms="<<elapsed
                 <<" generated="<<output.size()<<" rootsmap_reload_bytes="<<(source?"0":"n/a")<<" tokens=";
        for(auto t:output)std::cout<<t<<",";
        std::cout<<"\n"<<text<<"\n";outputs.push_back(std::move(output));
    }
    return outputs;
}
}
int main(int argc,char** argv){
    if(argc<2||std::string(argv[1])=="--help"||std::string(argv[1])=="help"){help();return 0;}
    try{
        auto o=parse(argc,argv);
        if(o.command=="inspect"){
            mapped_model_source s(std::filesystem::u8path(o.map));
            std::cout<<"logical_bytes="<<s.size()<<" directory_tensors="<<s.directory_tensors()
                     <<" metadata_read_bytes="<<s.metadata_bytes()<<" validated=yes\n";
            return 0;
        }
        llama_backend_init();
        struct backend_guard{~backend_guard(){llama_backend_free();}} guard;
        // Statically registered backends only. Do not discover arbitrary
        // shared libraries from the current working directory.
        if(o.command=="verify"){
            auto stock=run(o,false);auto mapped=run(o,true);
            if(stock!=mapped)throw std::runtime_error("stock/RootsMap greedy token parity failed");
            std::cout<<"stock_rootsmap_token_parity=yes resident_requests="<<o.repeat<<"\n";
        }else{(void)run(o,!o.map.empty());std::cout<<"resident_requests_validated=yes\n";}
        return 0;
    }catch(const std::exception& e){std::cerr<<"roots-llama: "<<e.what()<<"\n";return 1;}
}
