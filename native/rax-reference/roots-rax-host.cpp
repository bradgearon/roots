// Native process transport for the retained C++ model API.
// No HTTP socket, remote file loading, or raw pointer RPC here.
#include "model-runtime-api.h"

namespace {
using namespace rax_page;
std::string hex(std::string_view bytes){
    constexpr char alphabet[]="0123456789abcdef";std::string out;out.reserve(bytes.size()*2);
    for(unsigned char c:bytes){out+=alphabet[c>>4];out+=alphabet[c&15];}
    return out.empty()?"-":out;
}
unsigned nibble(char c){
    if(c>='0'&&c<='9')return unsigned(c-'0');
    if(c>='a'&&c<='f')return unsigned(c-'a'+10);
    throw RequestError("invalid prompt encoding");
}
std::string unhex(std::string_view h){
    if(h.empty()||h.size()%2||h.size()>131072)throw RequestError("invalid prompt extent");
    std::string out(h.size()/2,'\0');
    for(std::size_t i=0;i<out.size();++i)out[i]=char((nibble(h[2*i])<<4)|nibble(h[2*i+1]));
    return out;
}
void error(const char* code){std::cout<<"rax_api_error code="<<code<<std::endl;}
void reply(const Completion& c){
    std::cout<<"rax_api_result prompt_tokens="<<c.prompt_tokens<<" generated="<<c.tokens.size()
        <<" prefill_ms="<<c.prefill_ms<<" decode_ms="<<c.decode_ms
        <<" decoded_tokens="<<c.decoded_tokens<<" tokens_per_second="<<(c.decode_ms>0?1000*c.decoded_tokens/c.decode_ms:0)
        <<" stopped="<<(c.stopped?"yes":"no")<<" tokens=";
    if(c.tokens.empty())std::cout<<"-";
    for(std::size_t i=0;i<c.tokens.size();++i){if(i)std::cout<<',';std::cout<<c.tokens[i];}
    std::cout<<" content_hex="<<hex(c.content)<<std::endl;
}
}
int main(int argc,char** argv)try{
    need(argc==7,"usage: roots-rax-host model.gguf GPU_LAYERS CONTEXT THREADS BATCH_THREADS FIRST-LAST@auto+workers");
    const auto layers=arg_uint(argv[2],1,256),capacity=arg_uint(argv[3],128,131072);
    const auto threads=arg_uint(argv[4],1,128),batch=arg_uint(argv[5],1,128);
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_ERROR||l==GGML_LOG_LEVEL_WARN)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    ck(cudaSetDevice(0));
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    need(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    auto mp=llama_model_default_params();mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=int(layers);
    ResidentModel model(argv[1],argv[6],mp,capacity,threads,batch);
    bool done=false,announced=false;
    std::optional<std::string> pending;
    unsigned resize_attempts=0;
    while(!done){
        model.with_epoch([&](const Catalog& epoch,MappedExecutor& executor){
            auto next=model.plan(executor.pool_bytes());
            if(!announced){model.status("rax_api_ready",executor,next);announced=true;}
            for(;;){
                // A pending command was preserved across a safe pool
                // resize. Do not re-resize the same command.
                const bool resumed=bool(pending);
                std::string line;
                if(resumed){line=std::move(*pending);pending.reset();}
                else if(!std::getline(std::cin,line)){done=true;return;}
                if(line=="quit"){done=true;return;}
                if(line.size()>512*1024){error("request_extent");continue;}
                if(line!="status"&&!line.starts_with("complete ")&&!line.starts_with("tokens ")){
                    error("unknown_command");continue;
                }
                next=model.plan(executor.pool_bytes());
                if(model.should_resize(executor.pool_bytes(),next)&&(!resumed||next.pool<executor.pool_bytes())){
                    if(++resize_attempts>3)throw std::runtime_error("VRAM policy changed repeatedly during pool admission");
                    pending=std::move(line);
                    std::cout<<"rax_api_resize=yes old_pool_bytes="<<executor.pool_bytes()
                        <<" target_pool_bytes="<<next.pool<<" packed_ram_retained=yes"<<std::endl;
                    return; // retire executor and free pool, not model/RAM
                }
                resize_attempts=0;
                if(line=="status"){
                    model.status("rax_api_status",executor,next);
                    if(free_gpu()>=next.floor)executor.idle_backfill();
                    continue;
                }
                if(free_gpu()<next.floor){error("vram_pressure");continue;}
                try{
                    std::istringstream in(line);std::string op;unsigned n=0;
                    if(!(in>>op>>n)||!n||n>1024)throw RequestError("prediction count");
                    std::vector<Token> tokens;
                    if(op=="complete"){
                        std::string h,extra;
                        if(!(in>>h)||(in>>extra))throw RequestError("prompt encoding");
                        tokens=model.tokenize(unhex(h));
                    }else{
                        long long t=0;
                        while(in>>t){
                            if(t<0||t>=model.vocab_size()||tokens.size()>=model.context_capacity())
                                throw RequestError("token extent");
                            tokens.push_back(Token(t));
                        }
                        if(!in.eof())throw RequestError("invalid token");
                    }
                    reply(model.complete(epoch,executor,tokens,n));
                }catch(const RequestError&){error("invalid_request");}
                // Device/graph/ownership errors terminate the child. No
                // continued decode with unqualified or unbacked weights.
            }
        });
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"roots-rax-host: "<<e.what()<<std::endl;return 1;}
