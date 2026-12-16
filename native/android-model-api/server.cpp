// Standalone native authenticated loopback service, not an Android daemon.
#include "rax-packed.h"
#include <roots/projection.hpp>
#include <roots/rax.hpp>
#ifdef ROOTS_MOBILE_GGUF
#include <roots/gguf.hpp>
#include <roots/plamo-resident.hpp>
#endif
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
namespace rt=roots::runtime;namespace mem=roots::memory;
#ifdef ROOTS_MOBILE_GGUF
// The API owns a registered model tensor and invokes the existing runtime.
// No llama session, secondary tensor interpreter or dense weight expansion.
class NativePlamo {
    rt::plamo::Resident resident_;
public:
    NativePlamo(const fs::path& path,uint64_t budget,unsigned threads,unsigned ctx,const std::string& selection):
        resident_(path,selection,budget,threads,ctx){}
    const std::string& route()const{return resident_.route();}
    uint64_t resident_bytes(){return resident_.session().model().resident_bytes();}
    uint64_t kv_bytes(){return resident_.session().model().kv_bytes();}
    uint64_t gpu_calls()const{return resident_.execution().gpu_calls();}
    uint64_t qualified_shapes()const{return resident_.execution().qualified_cpu_shapes();}
    uint64_t residual_calls()const{return resident_.execution().residual_calls();}
    uint64_t cpu_rows()const{return resident_.execution().cpu_rows();}
    uint64_t gpu_rows()const{return resident_.execution().gpu_rows();}
    uint64_t overlap_calls()const{return resident_.execution().overlap_calls();}
    unsigned batch_capacity(){return resident_.session().model().batch_capacity();}
    uint64_t ram_weight_bytes()const{return resident_.memory().ram_used;}
    uint64_t gpu_weight_bytes()const{return resident_.memory().gpu_used;}
    rt::plamo::Completion complete(const std::string& p,unsigned n){return resident_.complete(p,n);}
    uint64_t operation_hits()const{return resident_.execution().operation_memo().hits();}
    uint64_t operation_lookups()const{return resident_.execution().operation_memo().lookups();}
    uint64_t operation_memo_bytes()const{return resident_.execution().operation_memo().bytes();}
    uint64_t prompt_memo_bytes(){return resident_.session().prompt_memo_bytes();}
    std::vector<uint32_t> tokenize(const std::string& p){return resident_.session().tokenizer().encode(p);}
};
class NativeProjection {
    rt::GgufDirectory model_;
    rt::GgufDirectory::Tensor spec_;
    rt::Runtime runtime_;
    mem::fabric owner_;
    rt::MixedRaxCpuProvider cpu_;
    rt::mixed::Tensor op_;
    mem::address x_,w_,y_;
    std::vector<rt::mixed::Binding> bindings_;
public:
    NativeProjection(const fs::path& file,const std::string& tensor,uint64_t budget,unsigned threads):
        model_(file),spec_(model_.matrix(tensor)),cpu_(std::min(threads,16u)),op_(rt::projection(spec_.rows,spec_.cols,spec_.type)){
        require(spec_.rows<=262144&&spec_.cols<=65536,"HTTP projection geometry");
        const uint64_t xb=spec_.cols*4,yb=spec_.rows*4;
        require(spec_.bytes<=budget&&xb+yb<=budget-spec_.bytes,"native model budget");
        rt::dma::map_ram(owner_,"ram",budget);
        x_=owner_.allocate("ram",xb);w_=owner_.allocate("ram",spec_.bytes);y_=owner_.allocate("ram",yb);
        model_.load(owner_,w_,tensor);
        bindings_={rt::dma::bind(1,x_,xb,false),rt::dma::bind(2,w_,spec_.bytes,false),rt::dma::bind(3,y_,yb,true)};
    }
    bool uses_rax()const{return cpu_.uses_rax(op_);}
    uint64_t rows()const{return spec_.rows;}
    uint64_t bytes()const{return spec_.bytes;}
    std::string architecture()const{return model_.architecture();}
    std::vector<float> project(const std::vector<float>& x){
        require(x.size()==spec_.cols,"native projection input");
        for(auto v:x)require(std::isfinite(v),"native projection nonfinite input");
        owner_.upload(x_,x.data(),x.size()*4);
        rt::dma::run(runtime_,owner_,{op_},bindings_,cpu_);
        std::vector<float> y(spec_.rows);owner_.download(y_,y.data(),y.size()*4);
        for(auto v:y)require(std::isfinite(v),"native projection nonfinite result");
        return y;
    }
};
#endif
static unsigned number(const char* s,unsigned low,unsigned high){
    size_t n=0;auto v=std::stoul(s,&n);
    require(n==std::string(s).size()&&v>=low&&v<=high,"numeric option bounds");return unsigned(v);
}
int main(int argc,char** argv)try{
    if(argc<3)throw std::invalid_argument("usage: roots-mobile-api gguf|plamo|rax|onnx|rct|rwm|rct-project|rax-q4k|rax-q4_0 PATH [--tensor NAME] [--ctx N] [--selection gpu@auto+elastic+workers|cpu|vulkan] [--id N] [--offset BYTES --rows N --cols N] [--provider auto|cpu|xnnpack] [--threads N] [--port N] [--packed-budget-mib N]");
    const std::string format=argv[1],path=argv[2];
    unsigned port=18083,threads=4,id=2048,ctx=512;bool gpu=false,budget_given=false,threads_given=false;std::string provider="auto",tensor,selection="gpu@auto+elastic+workers";
    unsigned rows=0,cols=0;uint64_t offset=0,budget=512ull*1024*1024;
    for(int i=3;i<argc;++i){
        std::string s=argv[i];if(s=="--gpu"){gpu=true;selection="vulkan";continue;}
        require(i+1<argc,"missing option value");
        if(s=="--port")port=number(argv[++i],1024,65535);
        else if(s=="--threads"){threads=number(argv[++i],1,32);threads_given=true;}
        else if(s=="--tensor")tensor=argv[++i];
        else if(s=="--ctx")ctx=number(argv[++i],8,8192);
        else if(s=="--device"||s=="--selection"){selection=argv[++i];gpu=selection=="vulkan"||selection=="gpu";}
        else if(s=="--id")id=number(argv[++i],0,2047);
        else if(s=="--provider")provider=argv[++i];
        else if(s=="--packed-budget-mib"){budget=uint64_t(number(argv[++i],16,8192))*1024*1024;budget_given=true;}
        else if(s=="--rows")rows=number(argv[++i],1,65536);
        else if(s=="--cols")cols=number(argv[++i],32,65536);
        else if(s=="--offset"){std::string v=argv[++i];require(!v.empty()&&v.find_first_not_of("0123456789")==std::string::npos,"offset must be decimal");offset=std::stoull(v);}
        else throw std::invalid_argument("unknown option");
    }
    const char* secret=std::getenv("ROOTS_RESIDENT_API_KEY");
    require(secret&&std::string(secret).size()>=16&&std::string(secret).size()<=256,"set ROOTS_RESIDENT_API_KEY (16-256 bytes)");
    const std::string key=secret;
    std::unique_ptr<PackedMatrix> rct;std::unique_ptr<RaxPackedMatrix> rax;
#ifdef ROOTS_MOBILE_GGUF
    std::unique_ptr<NativeProjection> gguf;
    std::unique_ptr<NativePlamo> plamo;
#endif
    std::unique_ptr<RowWorkers> packed_workers;PackedWorkspace packed_scratch;
#ifdef ROOTS_MOBILE_ONNX
    std::unique_ptr<OnnxSession> onnx;
#endif
    std::string route;
    if(format=="gguf"||format=="plamo"||format=="rax"){
#ifdef ROOTS_MOBILE_GGUF
        if((format=="gguf"||format=="plamo")&&tensor.empty()){
            plamo=std::make_unique<NativePlamo>(path,budget_given?budget:0,threads_given?threads:0,ctx,selection);route=plamo->route();
        }else if(format=="gguf"){
            require(!gpu&&!tensor.empty(),"single projection requires CPU and --tensor NAME");
            gguf=std::make_unique<NativeProjection>(path,tensor,budget,threads);
            route=gguf->uses_rax()?"roots-rax-cpu-fp32":"roots-assembly-cpu-reference";
        }else{
            require(format=="rax"&&!gpu&&!tensor.empty(),"RAX int8 projection requires CPU and --tensor NAME");
            rt::GgufDirectory directory(path);auto t=directory.matrix(tensor);
            require(t.type==rt::isa::dtype::q4_0||t.type==rt::isa::dtype::q4_k,"RAX named matrix must be Q4_0 or Q4_K");
            require(t.bytes<=budget&&t.rows<=65536&&t.cols<=65536,"RAX named matrix budget");
            rax=std::make_unique<RaxPackedMatrix>(path,t.offset,unsigned(t.rows),unsigned(t.cols),t.type==rt::isa::dtype::q4_k,threads);
            route=std::string("roots-rax-")+RaxPackedMatrix::kernel();
        }
#else
        throw std::runtime_error("GGUF metadata disabled; enable ROOTS_MOBILE_GGUF");
#endif
    }
    else if(format=="rwm"){require(!gpu,"RCT GPU route unavailable");rct=std::make_unique<PackedMatrix>(path);route="rct-packed-cpu-parallel";packed_workers=std::make_unique<RowWorkers>(std::min(threads,16u));}
    else if(format=="rct-project"||format=="rct"){require(!gpu&&id<2048,"RCT package requires --id N; full model generation requires native graph");rct=std::make_unique<PackedMatrix>(path,id);route="rct-packed-cpu-parallel";packed_workers=std::make_unique<RowWorkers>(std::min(threads,16u));}
    else if(format=="rax-q4k"||format=="rax-q4_0"){
        require(!gpu&&rows&&cols,"RAX packed projection requires explicit geometry and CPU");
        rax=std::make_unique<RaxPackedMatrix>(path,offset,rows,cols,format=="rax-q4k",threads);
        route=format+"-"+RaxPackedMatrix::kernel();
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
    server.Get("/health",[&](const httplib::Request& req,httplib::Response& res){
        if(!authorized(req,res))return;
        json result={{"status","ok"},{"backend",route},{"format",format},{"llama",false},{"rct_full_generation",false},{"generation_supported",false},{"package_integrity_verified",false}};
#ifdef ROOTS_MOBILE_GGUF
        if(gguf){result["architecture"]=gguf->architecture();result["packed_resident_bytes"]=gguf->bytes();}
        if(plamo){result["architecture"]="plamo3";result["generation_supported"]=true;result["resident_bytes"]=plamo->resident_bytes();
            result["kv_bytes"]=plamo->kv_bytes();result["batch_capacity"]=plamo->batch_capacity();
            result["ram_weight_bytes"]=plamo->ram_weight_bytes();result["gpu_weight_bytes"]=plamo->gpu_weight_bytes();result["model_quality_qualified"]=false;}
#endif
        send(res,result);
    });
    server.Get("/v1/models",[&](const httplib::Request& req,httplib::Response& res){if(!authorized(req,res))return;send(res,{{"object","list"},{"data",json::array({{{"id",model_id},{"object","model"},{"backend",route}}})}});});
    server.Post("/completion",[&](const httplib::Request& req,httplib::Response& res){
        if(!authorized(req,res))return;
        #ifdef ROOTS_MOBILE_GGUF
        if(plamo){
            try{
                auto p=json::parse(req.body);
                require(p.value("temperature",0.0)==0.0&&!p.value("stream",false),"native PLaMo supports nonstreaming greedy generation");
                auto prompt=p.at("prompt").get<std::string>(),mode=p.value("prompt_mode",std::string("formatted"));
                if(mode=="translation")prompt=rt::plamo::translation_prompt(prompt,p.at("target_lang").get<std::string>(),p.value("source_lang",std::string{}));
                else require(mode=="raw"||mode=="formatted","PLaMo prompt mode raw, formatted or translation");
                unsigned n=p.value("n_predict",128u);
                std::unique_lock<std::mutex> lock(gate,std::try_to_lock);if(!lock){send(res,{{"error","model busy"}},429);return;}
                auto before=plamo->gpu_calls(),cpu_before=plamo->cpu_rows(),gpu_before=plamo->gpu_rows(),overlap_before=plamo->overlap_calls();
                auto hits_before=plamo->operation_hits(),lookups_before=plamo->operation_lookups();auto r=plamo->complete(prompt,n);
                send(res,{{"content",r.text},{"tokens_predicted",r.tokens.size()},{"tokens_evaluated",r.prompt_tokens.size()},
                    {"tokens",r.tokens},{"prompt_tokens",r.prompt_tokens},{"stop",r.stopped},
                    {"gpu_dispatches",plamo->gpu_calls()-before},{"cpu_rows",plamo->cpu_rows()-cpu_before},{"gpu_rows",plamo->gpu_rows()-gpu_before},{"overlap_calls",plamo->overlap_calls()-overlap_before},{"qualified_cpu_shapes",plamo->qualified_shapes()},{"cpu_residual_calls",plamo->residual_calls()},{"prefill_tokens_reused",r.prefill_tokens_reused},{"cache_restore_ms",r.cache_restore_ms},{"cache_save_ms",r.cache_save_ms},{"operation_memo_hits",plamo->operation_hits()-hits_before},{"operation_memo_lookups",plamo->operation_lookups()-lookups_before},{"operation_memo_bytes",plamo->operation_memo_bytes()},{"prompt_memo_bytes",plamo->prompt_memo_bytes()},{"backend",route},
                    {"timings",{{"prompt_n",r.prompt_tokens.size()},{"prompt_ms",r.prefill_ms},{"predicted_n",r.decoded},
                        {"predicted_ms",r.decode_ms},{"predicted_per_second",r.decode_ms>0?1000*r.decoded/r.decode_ms:0}}}});
            }catch(const std::exception& e){std::cerr<<"roots_mobile_completion_failed="<<e.what()<<"\n";send(res,{{"error",e.what()}},400);}
            return;
        }
#endif
        send(res,{{"error","selected native route does not expose generation"}},501);
    });
    server.Post("/tensor",[&](const httplib::Request& req,httplib::Response& res){
        if(!authorized(req,res))return;
        try{
            json p=json::parse(req.body);std::unique_lock<std::mutex> lock(gate,std::try_to_lock);
            if(!lock){send(res,{{"error","model busy"}},429);return;}
            auto start=std::chrono::steady_clock::now();
            json outputs=json::array();
#ifdef ROOTS_MOBILE_GGUF
            if(gguf){
                auto y=gguf->project(p.at("data").get<std::vector<float>>());
                outputs.push_back({{"name","output"},{"shape",{gguf->rows()}},{"data",y}});
            }else
#endif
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
    std::cout<<"roots_mobile_api_ready=yes port="<<port<<" format="<<format<<" backend="<<route
        <<" llama=no generation_supported="
#ifdef ROOTS_MOBILE_GGUF
        <<(plamo?"yes":"no")
#else
        <<"no"
#endif
        <<std::endl;
    return server.listen_after_bind()?0:1;
}catch(const std::exception& e){std::cerr<<"roots-mobile-api: "<<e.what()<<"\n";return 1;}
