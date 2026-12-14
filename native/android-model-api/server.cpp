// Standalone native authenticated loopback service, not an Android daemon.
#include "rax-packed.h"
#include "gguf-session.h"
#ifdef ROOTS_MOBILE_ONNX
#include "onnx-json.h"
#endif
#include "httplib.h"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <chrono>
#include <memory>
#include <stdexcept>
using json=nlohmann::json;
using namespace roots::mobile;
static unsigned number(const char* s,unsigned low,unsigned high){
    size_t n=0;auto v=std::stoul(s,&n);
    require(n==std::string(s).size()&&v>=low&&v<=high,"numeric option bounds");return unsigned(v);
}
int main(int argc,char** argv)try{
    if(argc<3)throw std::invalid_argument("usage: roots-mobile-api gguf|onnx|rct|rwm|rct-project|rax-q4k|rax-q4_0 PATH [--id N] [--offset BYTES --rows N --cols N] [--gpu] [--provider auto|cpu|xnnpack] [--ctx N] [--threads N] [--port N] [--packed-budget-mib N] [--verify-base 0|1]");
    const std::string format=argv[1],path=argv[2];
    unsigned port=18083,threads=4,ctx=512,id=2048;bool gpu=false;std::string provider="cpu";
    unsigned rows=0,cols=0;uint64_t offset=0,budget=512ull*1024*1024;bool verify_base=false;
    for(int i=3;i<argc;++i){
        std::string s=argv[i];if(s=="--gpu"){gpu=true;continue;}
        require(i+1<argc,"missing option value");
        if(s=="--port")port=number(argv[++i],1024,65535);
        else if(s=="--threads")threads=number(argv[++i],1,32);
        else if(s=="--ctx")ctx=number(argv[++i],128,32768);
        else if(s=="--id")id=number(argv[++i],0,2047);
        else if(s=="--provider")provider=argv[++i];
        else if(s=="--packed-budget-mib")budget=uint64_t(number(argv[++i],16,2048))*1024*1024;
        else if(s=="--verify-base")verify_base=number(argv[++i],0,1)!=0;
        else if(s=="--rows")rows=number(argv[++i],1,65536);
        else if(s=="--cols")cols=number(argv[++i],256,65536);
        else if(s=="--offset"){std::string v=argv[++i];require(!v.empty()&&v.find_first_not_of("0123456789")==std::string::npos,"offset must be decimal");offset=std::stoull(v);}
        else throw std::invalid_argument("unknown option");
    }
    const char* secret=std::getenv("ROOTS_RESIDENT_API_KEY");
    require(secret&&std::string(secret).size()>=16&&std::string(secret).size()<=256,"set ROOTS_RESIDENT_API_KEY (16-256 bytes)");
    const std::string key=secret;
    struct BackendGuard {bool active=false;~BackendGuard(){if(active)llama_backend_free();}} guard;
    std::unique_ptr<GgufSession> gguf;std::unique_ptr<PackedMatrix> rct;std::unique_ptr<RaxPackedMatrix> rax;
    std::unique_ptr<RowWorkers> packed_workers;PackedWorkspace packed_scratch;
#ifdef ROOTS_MOBILE_ONNX
    std::unique_ptr<OnnxSession> onnx;
#endif
    std::string route;
    if(format=="gguf"){llama_backend_init();guard.active=true;gguf=std::make_unique<GgufSession>(path,gpu,ctx,threads,threads);route=gguf->device();}
    else if(format=="rwm"){require(!gpu,"RCT GPU route unavailable");rct=std::make_unique<PackedMatrix>(path);route="rct-packed-cpu-parallel";packed_workers=std::make_unique<RowWorkers>(std::min(threads,16u));}
    else if(format=="rct-project"){require(!gpu&&id<2048,"RCT package projection requires --id and CPU");rct=std::make_unique<PackedMatrix>(path,id);route="rct-packed-cpu-parallel";packed_workers=std::make_unique<RowWorkers>(std::min(threads,16u));}
    else if(format=="rax-q4k"||format=="rax-q4_0"){
        require(!gpu&&rows&&cols,"RAX packed projection requires explicit geometry and CPU");
        rax=std::make_unique<RaxPackedMatrix>(path,offset,rows,cols,format=="rax-q4k",threads);
        route=format+"-"+RaxPackedMatrix::kernel();
    }
    else if(format=="rct"){
        require(!gpu,"RCT Vulkan route unavailable; choose the packed CPU reference");
        llama_backend_init();guard.active=true;
        gguf=std::make_unique<GgufSession>(path,false,ctx,threads,threads,true,budget,verify_base);route=gguf->device();
    }
    else if(format=="onnx"){
#ifdef ROOTS_MOBILE_ONNX
        require(!gpu,"choose an explicit ONNX provider, not --gpu");
        onnx=std::make_unique<OnnxSession>(path,threads,provider);route="ort-"+onnx->selected_provider();
#else
        throw std::runtime_error("ONNX Runtime not linked; supply ROOTS_MOBILE_ORT_ROOT");
#endif
    }else throw std::invalid_argument("unknown model format");
    const auto model_id=fs::path(path).filename().string();
    httplib::Server server;std::mutex gate;
    server.set_payload_max_length(2*1024*1024);
    server.set_read_timeout(10,0);server.set_write_timeout(30,0);
    auto send=[](httplib::Response& res,const json& j,int status=200){res.status=status;res.set_content(j.dump(-1,' ',false,json::error_handler_t::replace),"application/json");};
    auto authorized=[&](const httplib::Request& req,httplib::Response& res){
        if(req.get_header_value("Authorization")=="Bearer "+key)return true;
        send(res,{{"error","unauthorized"}},401);return false;
    };
    server.Get("/health",[&](const auto& req,auto& res){if(!authorized(req,res))return;send(res,{{"status","ok"},{"backend",route},{"format",format},{"rct_full_generation",format=="rct"},{"package_integrity_verified",format=="rct"&&gguf->base_verified()},{"packed_resident_bytes",gguf?gguf->resident_packed_bytes():0},{"omitted_weight_bytes",gguf?gguf->omitted_bytes():0},{"qualification","unqualified_android_reference"}});});
    server.Get("/v1/models",[&](const auto& req,auto& res){if(!authorized(req,res))return;send(res,{{"object","list"},{"data",json::array({{{"id",model_id},{"object","model"},{"backend",route}}})}});});
    server.Post("/completion",[&](const auto& req,auto& res){
        if(!authorized(req,res))return;
        if(!gguf){send(res,{{"error","selected backend does not generate text"}},400);return;}
        try{
            auto p=json::parse(req.body);auto mode=p.value("prompt_mode",std::string("raw"));
            require(mode=="raw"||mode=="formatted","supply a model-formatted prompt; chat rendering not yet exposed");
            require(p.value("temperature",0.0)==0.0&&!p.value("stream",false),"mobile API currently supports greedy nonstreaming completion");
            std::unique_lock<std::mutex> lock(gate,std::try_to_lock);if(!lock){send(res,{{"error","model busy"}},429);return;}
            auto r=gguf->complete(p.at("prompt").get<std::string>(),p.value("n_predict",128u));
            send(res,{{"content",r.content},{"tokens_predicted",r.generated},{"tokens_evaluated",r.prompt_tokens},{"stop",r.stopped},{"packed_dispatches",r.packed_dispatches},{"packed_calls",r.packed_calls},
                {"timings",{{"prompt_n",r.prompt_tokens},{"prompt_ms",r.prefill_ms},{"predicted_n",r.decoded},{"predicted_ms",r.decode_ms},
                {"predicted_per_second",r.decode_ms>0?1000*r.decoded/r.decode_ms:0}}}});
        }catch(const std::exception& e){std::cerr<<"roots_mobile_completion_failed="<<std::string(e.what()).substr(0,300)<<"\n";send(res,{{"error","completion rejected or native inference failed"}},400);}
    });
    server.Post("/tensor",[&](const auto& req,auto& res){
        if(!authorized(req,res))return;
        try{
            auto p=json::parse(req.body);std::unique_lock<std::mutex> lock(gate,std::try_to_lock);
            if(!lock){send(res,{{"error","model busy"}},429);return;}
            auto start=std::chrono::steady_clock::now();
            json outputs=json::array();
            if(rct){
                auto x=p.at("data").get<std::vector<float>>();
                require(rct->rows()<=262144,"HTTP output limit");
                std::vector<float> y(rct->rows());
                packed_project(rct->program(),x,y,packed_scratch,*packed_workers);
                outputs.push_back({{"name","output"},{"shape",{rct->rows()}},{"data",y}});
            }else if(rax){
                const auto& data=p.at("data");require(data.is_array()&&data.size()==rax->cols(),"RAX activation extent");
                std::vector<int8_t> x; x.reserve(data.size());
                for(const auto& v:data){require(v.is_number_integer(),"RAX activation must be signed int8");auto q=v.get<int64_t>();require(q>=-128&&q<=127,"RAX signed int8 range");x.push_back(int8_t(q));}
                auto y=rax->project(x);outputs.push_back({{"name","output"},{"shape",{rax->rows()}},{"data",y}});
            }
#ifdef ROOTS_MOBILE_ONNX
            else if(onnx){
                std::vector<Tensor> inputs;size_t count=0;
                for(const auto& t:p.at("inputs")){
                    require(inputs.size()<32,"input count");
                    auto v=read_tensor(t);auto n=elements(v.shape);
                    require(n<=262144-count,"HTTP total input extent");count+=n;inputs.push_back(std::move(v));
                }
                size_t n=0;for(auto& t:onnx->run(inputs)){auto count=elements(t.shape);require(count<=262144-n,"HTTP output limit");n+=count;outputs.push_back(write_tensor(t));}
            }
#endif
            else{send(res,{{"error","selected backend does not expose tensor execution"}},400);return;}
            send(res,{{"outputs",outputs},{"execute_ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()},{"backend",route}});
        }catch(const std::exception& e){std::cerr<<"roots_mobile_tensor_failed="<<std::string(e.what()).substr(0,300)<<"\n";send(res,{{"error","tensor request rejected or execution failed"}},400);}
    });
    if(!server.bind_to_port("127.0.0.1",int(port)))throw std::runtime_error("loopback port bind failed");
    std::cout<<"roots_mobile_api_ready=yes port="<<port<<" format="<<format<<" backend="<<route<<" rct_full_generation="<<(format=="rct"?"yes":"no")<<" packed_resident_bytes="<<(gguf?gguf->resident_packed_bytes():0)
        <<" omitted_weight_bytes="<<(gguf?gguf->omitted_bytes():0)<<" qualified=no"<<std::endl;
    return server.listen_after_bind()?0:1;
}catch(const std::exception& e){std::cerr<<"roots-mobile-api: "<<e.what()<<"\n";return 1;}
