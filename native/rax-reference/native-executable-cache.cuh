#pragma once
// Optional, shape-specialized CUDA machine-code cache. No weights, input
// activations, expert IDs or device addresses are persisted.
#include "rax-native-source.h"
#include "native-executable-archive.h"
#include "native-qualification-retry.h"
#include <cuda.h>
#include <nvrtc.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <thread>
#include <unordered_map>
#include <vector>
#include <chrono>

namespace roots::rax2::runtime::native_cache {
constexpr std::size_t entry_limit=256;
struct Shape {
    unsigned type,rows,cols,experts,slots,vectors,route,sm;
    bool indirect,dense;
    std::size_t expert_bytes,stride;
    bool stock_glu_math=false;
    bool operator==(const Shape&)const=default;
};
inline std::string key(const Shape& s){
    return std::string(source_id)+"-sm"+std::to_string(s.sm)+"-"+
        std::to_string(s.type)+"-"+std::to_string(s.rows)+"-"+std::to_string(s.cols)+"-"+
        std::to_string(s.experts)+"-"+std::to_string(s.slots)+"-"+std::to_string(s.vectors)+"-"+
        std::to_string(s.route)+"-"+std::to_string(s.indirect)+"-"+std::to_string(s.dense)+"-"+
        std::to_string(s.expert_bytes)+"-"+std::to_string(s.stride)+"-"+std::to_string(s.stock_glu_math);
}
inline bool enabled(){
    static const bool value=[] { const auto* p=std::getenv("ROOTS_RAX_NATIVE_CACHE");return !p||std::string(p)!="0"; }();
    return value;
}
// Only the dedicated GPU regression test uses a bounded synchronous wait.
inline bool test_wait(){
    static const bool value=[] {const auto* p=std::getenv("ROOTS_RAX_NATIVE_CACHE_TEST_WAIT");return p&&std::string(p)=="1";}();return value;
}
// These switches are deliberately independent from the startup/model audit,
// which can change placement and prefill policy.
inline bool compute_qualify_enabled(){
    static const bool value=[] {const auto* p=std::getenv("ROOTS_COMPUTE_QUALIFY");return p&&std::string_view(p)=="1";}();
    return value;
}
inline bool compute_reuse_test_wait(){
    static const bool value=[] {const auto* p=std::getenv("ROOTS_COMPUTE_REUSE_TEST_WAIT");return p&&std::string_view(p)=="1";}();
    return value;
}
inline bool compute_reuse_enabled(){
    static const bool value=[] {const auto* p=std::getenv("ROOTS_COMPUTE_USE_QUALIFIED");return p&&std::string_view(p)=="1";}();
    return value;
}
inline bool fusion_enabled(){
    static const bool value=[] {const auto* p=std::getenv("ROOTS_RAX_NATIVE_FUSION");return !p||std::string(p)!="0";}();return value;
}
inline fs::path directory(){
    if(const auto* p=std::getenv("ROOTS_RAX_NATIVE_CACHE_DIR"))if(*p)return fs::path(p);
#ifdef _WIN32
    if(const auto* p=std::getenv("LOCALAPPDATA"))return fs::path(p)/"Roots"/"RaxExecutableCache"/"v1";
#else
    if(const auto* p=std::getenv("XDG_CACHE_HOME"))return fs::path(p)/"roots"/"rax-executable"/"v1";
    if(const auto* p=std::getenv("HOME"))return fs::path(p)/".cache"/"roots"/"rax-executable"/"v1";
#endif
    return {};
}
// Qualification belongs to a concrete GPU, driver/runtime API and exact
// generated binary. The machine-code cache itself remains shareable by SM.
inline std::string device_profile(CUdevice device){
    CUuuid uuid{};int driver=0,runtime=0;
    if(cuDeviceGetUuid(&uuid,device)!=CUDA_SUCCESS||
       cuDriverGetVersion(&driver)!=CUDA_SUCCESS||cudaRuntimeGetVersion(&runtime)!=cudaSuccess)return {};
    constexpr char hex[]="0123456789abcdef";
    std::string out;
    for(unsigned char b:uuid.bytes){out+=hex[b>>4];out+=hex[b&15];}
    return out+"-driver"+std::to_string(driver)+"-runtime"+std::to_string(runtime);
}
inline fs::path qualification_path(const fs::path& root,std::string_view name,std::string_view profile){
    if(root.empty()||profile.empty())return {};
    return root/("qual-"+std::to_string(key_checksum(std::string(name)+"|"+std::string(profile)))+".txt");
}
inline std::string qualification_record(std::string_view name,std::string_view profile,const Image& image,unsigned variant){
    return "ROOTS_COMPUTE_QUAL2\n"+std::string(name)+"\n"+std::string(profile)+"\n"+
        std::to_string(checksum(image))+"\n"+std::to_string(variant)+"\n";
}
inline unsigned load_qualification(const fs::path& root,std::string_view name,std::string_view profile,const Image& image){
    const auto path=qualification_path(root,name,profile);
    if(path.empty()||image.empty())return 0;
    std::error_code ec;const auto n=fs::file_size(path,ec);
    if(ec||n>1024||!n)return 0;
    std::ifstream in(path,std::ios::binary);
    std::string record(static_cast<std::size_t>(n),'\0');
    if(!in.read(record.data(),static_cast<std::streamsize>(record.size()))||
       in.peek()!=std::char_traits<char>::eof())return 0;
    for(unsigned variant:{1u,2u,3u,4u})
        if(record==qualification_record(name,profile,image,variant))return variant;
    return 0;
}
inline bool save_qualification(const fs::path& root,std::string_view name,std::string_view profile,
    const Image& image,unsigned variant){
    const auto path=qualification_path(root,name,profile);
    if(path.empty()||image.empty()||(variant<1||variant>4))return false;
    if(load_qualification(root,name,profile,image)==variant)return true;
    std::error_code ec;fs::create_directories(root,ec);if(ec)return false;
    const auto record=qualification_record(name,profile,image,variant);
    auto tmp=path;tmp+=".tmp-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+
        "-"+std::to_string(reinterpret_cast<std::uintptr_t>(&image));
    {std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
     out.write(record.data(),static_cast<std::streamsize>(record.size()));out.flush();
     if(!out){out.close();fs::remove(tmp,ec);return false;}}
    fs::rename(tmp,path,ec);
    if(ec){
        // Windows does not replace an existing destination with rename.
        // A missing record is safe (reference fallback). Never accept a
        // partially published record, even across concurrent processes.
        if(load_qualification(root,name,profile,image)==variant){fs::remove(tmp,ec);return true;}
        fs::remove(path,ec);ec.clear();fs::rename(tmp,path,ec);
        if(ec){fs::remove(tmp,ec);return false;}
    }
    return true;
}
inline std::atomic<std::uint64_t>& revision(){static std::atomic<std::uint64_t> value{1};return value;}
inline Image compile(const Shape& s){
    nvrtcProgram prog{};
    if(nvrtcCreateProgram(&prog,device_source,"rax-native.cu",0,nullptr,nullptr)!=NVRTC_SUCCESS)return {};
    struct Cleanup{nvrtcProgram* p;~Cleanup(){nvrtcDestroyProgram(p);}}cleanup{&prog};
    std::vector<std::string> opts={"--std=c++17","--gpu-architecture=sm_"+std::to_string(s.sm),
        std::string("-I")+toolkit_include,std::string("-I")+toolkit_include+"/cccl",
        "--fmad=true"};
    // Match pinned ggml-cuda's -use_fast_math for GLU only. Never use
    // this module for regular projections or activation preparation.
    if(s.stock_glu_math)opts.push_back("--use_fast_math");
    else{opts.push_back("--ftz=false");opts.push_back("--prec-div=true");opts.push_back("--prec-sqrt=true");}
    auto def=[&](const char* name,auto value){opts.push_back(std::string("-D")+name+"="+std::to_string(value));};
    def("RAX_TYPE",s.type);def("RAX_ROWS",s.rows);def("RAX_COLS",s.cols);
    def("RAX_EXPERTS",s.experts);def("RAX_VECTORS",s.vectors);def("RAX_INDIRECT",s.indirect);
    def("RAX_DENSE",s.dense);def("RAX_SHARED",s.route==unsigned(Route::q8_1_shared)||s.route==unsigned(Route::q8_1_paired));
    def("RAX_PAIRED",s.route==unsigned(Route::q8_1_paired));def("RAX_EXPERT_BYTES",s.expert_bytes);
    def("RAX_SCRATCH_STRIDE",s.stride);def("RAX_GLU_STOCK_MATH",s.stock_glu_math);
    std::vector<const char*> args;for(auto& v:opts)args.push_back(v.c_str());
    if(nvrtcCompileProgram(prog,int(args.size()),args.data())!=NVRTC_SUCCESS){
        std::size_t n=0;nvrtcGetProgramLogSize(prog,&n);
        if(n&&n<65536){std::string log(n,'\0');nvrtcGetProgramLog(prog,log.data());
            std::fprintf(stderr,"rax_native_compile_failed sm=%u detail=%s\n",s.sm,log.c_str());}
        return {};
    }
    std::size_t n=0;if(nvrtcGetCUBINSize(prog,&n)!=NVRTC_SUCCESS||n<64||n>image_limit)return {};
    Image b(n);if(nvrtcGetCUBIN(prog,b.data())!=NVRTC_SUCCESS||!elf(b))return {};
    return b;
}
struct Entry{
    Shape shape;
    std::string name,profile;
    bool qualified_only=false;
    std::atomic<unsigned> admission{0};
    // Published once by the worker; no CUDA objects cross the worker boundary.
    std::atomic<std::shared_ptr<const Image>> image{};
    std::atomic<bool> failed{false};
    Entry(Shape s,std::string device,bool qualified):shape(s),name(key(s)),profile(std::move(device)),qualified_only(qualified){}
};
class Cache{
    std::mutex lock_;
    std::condition_variable cv_;
    std::unordered_map<std::string,std::shared_ptr<Entry>> entries_;
    std::deque<std::shared_ptr<Entry>> pending_;
    bool stop_=false;
    std::thread worker_;
    void work(){
        for(;;){
            std::shared_ptr<Entry> e;
            {std::unique_lock lock(lock_);cv_.wait(lock,[&]{return stop_||!pending_.empty();});
             if(stop_)return;e=std::move(pending_.front());pending_.pop_front();}
            try{
                auto root=directory();auto path=root.empty()?fs::path{}:root/(e->name+".rax");
                auto b=load(path,e->name);const bool disk=!b.empty();
                if(e->qualified_only){
                    const auto mode=disk?load_qualification(root,e->name,e->profile,b):0u;
                    if(!mode){e->failed=true;continue;}
                    e->admission.store(mode,std::memory_order_relaxed);
                }else if(!disk)b=compile(e->shape);
                if(b.empty()){e->failed=true;continue;}
                const bool persisted=disk||save(path,e->name,b);
                std::fprintf(stderr,"rax_native_executable=%s sm=%u rows=%u cols=%u bytes=%zu persisted=%s route=%s type=%u math=%s\n",
                    disk?"disk_hit":"compiled",e->shape.sm,e->shape.rows,e->shape.cols,b.size(),persisted?"yes":"no",e->shape.dense?"dense":"routed",e->shape.type,e->shape.stock_glu_math?"stock_glu":"precise");
                e->image.store(std::make_shared<const Image>(std::move(b)),std::memory_order_release);
                revision().fetch_add(1,std::memory_order_release);
            }catch(...){e->failed=true;}
        }
    }
public:
    Cache():worker_([this]{work();}){}
    ~Cache(){{std::lock_guard lock(lock_);stop_=true;}cv_.notify_one();worker_.join();}
    std::shared_ptr<Entry> request(const Shape& s,const std::string& profile,bool qualified_only){
        auto name=key(s);
        if(qualified_only)name+="|qualified|"+profile;
        std::unique_lock lock(lock_); // only catalog publication; never disk or compile under this lock
        if(auto it=entries_.find(name);it!=entries_.end())return it->second;
        if(entries_.size()>=entry_limit)return {};
        auto e=std::make_shared<Entry>(s,profile,qualified_only);entries_.emplace(name,e);
        pending_.push_back(e);cv_.notify_one();return e;
    }
};
inline Cache& cache(){static Cache c;return c;}
struct Live{
    Shape shape;CUcontext context{};unsigned long long context_id{};
    std::string profile;
    std::shared_ptr<Entry> entry;
    CUmodule module{};CUfunction function{},fused_function{},tiled_function{},glu_function{},glu_reference_function{};
    unsigned glu_exact[2]{},glu_failed[2]{};
    std::uint64_t glu_launches=0;
    bool stock_glu_waited=false;
    bool qualified=false,rejected=false,fused=false,fused_rejected=false,tiled=false,tiled_rejected=false;
    unsigned exact_checks=0,fused_checks=0,fused_wins=0,tiled_checks=0,tiled_wins=0;
    QualificationRetry qualification_retry;
    double split_ms=0,fused_ms=0,tiled_split_ms=0,tiled_ms=0;
    std::uint64_t launches=0,split_launches=0,fused_launches=0,tiled_launches=0;
    std::chrono::steady_clock::time_point direct_until{};
    Live(Shape s,CUcontext c,unsigned long long id,const std::string& device):shape(s),context(c),context_id(id),profile(device){}
};
// Each dispatch thread binds its own modules to its current context.
// Modules live for the owning CUDA context; never unload in-flight code.
struct Local{CUcontext ctx{};unsigned long long id{};unsigned sm=0;std::string profile;std::vector<std::unique_ptr<Live>> entries;};
inline Local& local_state(){static thread_local Local local;return local;}
// Shape shadow checks synchronize the live graph. Keep them in
// dedicated diagnostic launches, never in an ordinary user request.
inline bool verification_enabled()noexcept{
    static const bool value=[] {
        const auto* p=std::getenv("ROOTS_RAX_VERIFY_STARTUP");
        return (p&&std::string_view(p)=="1")||test_wait()||compute_qualify_enabled();
    }();
    return value;
}
inline bool needs_direct()noexcept{
    if(!enabled()||(!verification_enabled()&&!compute_reuse_enabled()))return false;
    CUcontext ctx{};unsigned long long id=0;
    if(cuCtxGetCurrent(&ctx)!=CUDA_SUCCESS||!ctx||cuCtxGetId(ctx,&id)!=CUDA_SUCCESS)return false;
    auto& local=local_state();if(local.ctx!=ctx||local.id!=id)return false;
    const auto now=std::chrono::steady_clock::now();
    bool pending=false;
    for(auto& e:local.entries){
        if(!e->shape.dense||e->shape.stock_glu_math||e->qualified||e->rejected||!e->entry||e->entry->failed||
           !e->entry->image.load(std::memory_order_acquire))continue;
        // Do not leave an unused or always-memoized shape in direct mode forever.
        if(e->direct_until==std::chrono::steady_clock::time_point{})
            e->direct_until=now+std::chrono::seconds(10);
        pending|=now<e->direct_until;
    }
    return pending;
}
inline Live* find(const RoutedPlan& p,bool indirect,cudaStream_t stream,bool dense=false,bool stock_glu_math=false)noexcept{
    // Production opt-in admits ONLY previously qualified binaries.
    // It does not compile, allocate shadow outputs or synchronize.
    const bool qualified_only=!verification_enabled()&&compute_reuse_enabled();
    if(!enabled()||(!verification_enabled()&&!qualified_only))return nullptr;
    if(qualified_only&&stock_glu_math)return nullptr; // GLU group qualification is separate.
    try{
        CUcontext ctx{};if(cuCtxGetCurrent(&ctx)!=CUDA_SUCCESS||!ctx)return nullptr;
        unsigned long long context_id=0;if(cuCtxGetId(ctx,&context_id)!=CUDA_SUCCESS)return nullptr;
        auto& local=local_state();
        if(local.ctx!=ctx||local.id!=context_id){
            // Context replacement invalidates all bound code and pointers.
            local.entries.clear();local.ctx=nullptr;
            CUdevice d{};int major=0,minor=0;
            if(cuCtxGetDevice(&d)!=CUDA_SUCCESS||
                cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,d)!=CUDA_SUCCESS||
                cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,d)!=CUDA_SUCCESS)return nullptr;
            local.ctx=ctx;local.id=context_id;local.sm=unsigned(major*10+minor);
            local.profile=(qualified_only||compute_qualify_enabled())?device_profile(d):std::string{};
        }
        if(qualified_only&&local.profile.empty())return nullptr;
        const auto& m=p.matrix;
        Shape s{m.type,m.rows,m.cols,m.experts,p.slots,p.input_vectors,unsigned(m.route),local.sm,indirect,dense,m.expert_bytes,m.workspace_bytes,stock_glu_math};
        Live* live=nullptr;
        for(auto& e:local.entries)if(e->shape==s){live=e.get();break;}
        if(!live){
            if(local.entries.size()>=entry_limit)return nullptr;
            local.entries.push_back(std::make_unique<Live>(s,ctx,context_id,local.profile));live=local.entries.back().get();
        }
        if(live->rejected)return nullptr;
        if(!live->entry)live->entry=cache().request(s,live->profile,qualified_only);
        if(!live->entry||live->entry->failed)return nullptr;
        if(!live->function){
            cudaStreamCaptureStatus capture{};
            if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)return nullptr;
            auto image=live->entry->image.load(std::memory_order_acquire);
            const bool fixture_wait=test_wait()||(qualified_only&&compute_reuse_test_wait());
            if(!image&&(fixture_wait||(stock_glu_math&&!live->stock_glu_waited))){
                live->stock_glu_waited=true;
                // Bound first startup wait for this optional group image.
                // Other modules retain their existing async policy.
                const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(fixture_wait?60:2);
                while(!image&&!live->entry->failed&&std::chrono::steady_clock::now()<until){
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    image=live->entry->image.load(std::memory_order_acquire);
                }
            }
            if(!image)return nullptr;
            if(cuModuleLoadData(&live->module,image->data())!=CUDA_SUCCESS||
               cuModuleGetFunction(&live->function,live->module,"rax_native_projection")!=CUDA_SUCCESS){
                live->rejected=true;std::fprintf(stderr,"rax_native_load_failed sm=%u\n",s.sm);return nullptr;
            }
            if(!s.stock_glu_math&&fusion_enabled()&&(s.cols<=8192||(s.dense&&s.type==8))&&s.rows>=4)
                (void)cuModuleGetFunction(&live->fused_function,live->module,"rax_native_fused");
            if(!s.dense&&fusion_enabled()&&s.rows>=4&&s.cols<=8192)
                (void)cuModuleGetFunction(&live->tiled_function,live->module,"rax_native_prepared_tile");
            if(!qualified_only&&s.dense&&(s.type==8||s.type==14)){
                (void)cuModuleGetFunction(&live->glu_function,live->module,"rax_native_glu");
                if(s.stock_glu_math)
                    (void)cuModuleGetFunction(&live->glu_reference_function,live->module,"rax_native_glu_reference");
            }
            if(qualified_only){
                const auto mode=live->entry->admission.load(std::memory_order_relaxed);
                if(!mode){live->rejected=true;return nullptr;}
                live->qualified=true;
                live->fused=(mode==2||mode==4)&&live->fused_function;
                live->tiled=(mode==3||mode==4)&&live->tiled_function;
                revision().fetch_add(1,std::memory_order_release);
                std::fprintf(stderr,"roots_compute_admission=restored rows=%u cols=%u variant=%s\n",
                    s.rows,s.cols,live->tiled?(live->fused?"fused+prepared_tile4":"prepared_tile4"):live->fused?"fused":"split");
            }
        }
        return live;
    }catch(...){return nullptr;}
}
inline void persist_admission(const Live& e)noexcept{
    if(!compute_qualify_enabled()||e.shape.stock_glu_math||!e.qualified||!e.entry||e.profile.empty())return;
    try{
        auto image=e.entry->image.load(std::memory_order_acquire);
        if(!image)return;
        const unsigned mode=e.tiled?(e.fused?4u:3u):e.fused?2u:1u;
        const bool ok=save_qualification(directory(),e.entry->name,e.profile,*image,mode);
        std::fprintf(stderr,"roots_compute_admission=%s rows=%u cols=%u variant=%s\n",
            ok?"persisted":"write_failed",e.shape.rows,e.shape.cols,e.tiled?(e.fused?"fused+prepared_tile4":"prepared_tile4"):e.fused?"fused":"split");
    }catch(...){}
}
inline void invalidate_admission(const Live& e)noexcept{
    if(!compute_qualify_enabled()||!e.entry||e.profile.empty())return;
    try{
        const auto path=qualification_path(directory(),e.entry->name,e.profile);
        if(!path.empty()){std::error_code ec;fs::remove(path,ec);}
    }catch(...){}
}
inline CUresult launch(Live& e,const RoutedPlan& p,const std::uint8_t* w,const ExpertRegion* table,
    const float* x,const std::int32_t* ids,float* y,std::uint32_t* status,
    const std::uint8_t* scratch,const std::uint32_t* memo,cudaStream_t stream,bool fused=false,bool tiled=false){
    void* args[]={&w,&table,&x,&ids,&y,&status,&scratch,&memo};
    return cuLaunchKernel(tiled?e.tiled_function:fused?e.fused_function:e.function,(fused||tiled)?(p.matrix.rows+3)/4:p.matrix.rows,p.slots,1,128,1,1,0,
        reinterpret_cast<CUstream>(stream),args,nullptr);
}
inline thread_local const char* last_executable=nullptr;
inline bool execute(Live& e,const RoutedPlan& p,const std::uint8_t* w,const ExpertRegion* table,
    const float* x,const std::int32_t* ids,float* y,std::uint32_t* status,
    const std::uint8_t* scratch,const std::uint32_t* memo,cudaStream_t stream,bool fused=false,bool tiled=false)noexcept{
    if(e.shape.stock_glu_math||!e.qualified||e.rejected||(fused&&!e.fused)||(tiled&&!e.tiled))return false;
    if(launch(e,p,w,table,x,ids,y,status,scratch,memo,stream,fused,tiled)!=CUDA_SUCCESS){
        if(tiled){e.tiled=false;e.tiled_rejected=true;}
        else if(fused){e.fused=false;e.fused_rejected=true;}else e.rejected=true;
        return false;
    }
    last_executable=e.entry?e.entry->name.c_str():nullptr;
    const auto launches=++e.launches;
    if(tiled||(fused&&e.shape.dense&&e.shape.type==8))++e.tiled_launches;
    else if(fused)++e.fused_launches;
    else ++e.split_launches;
    static const bool trace_dispatch=[] {const auto* p=std::getenv("ROOTS_RAX_NATIVE_TRACE_DISPATCH");return p&&std::string_view(p)=="1";}();
    if(launches==1||(trace_dispatch&&launches%1024==0)){
        const bool prepared=tiled||(fused&&e.shape.dense&&e.shape.type==8);
        std::fprintf(stderr,"rax_native_dispatch=yes rows=%u cols=%u launches=%llu fused=%s preparation_launches=%u route=%s type=%u variant=%s\n",
            e.shape.rows,e.shape.cols,static_cast<unsigned long long>(e.launches),fused&&!prepared?"yes":"no",fused&&!prepared?0u:1u,e.shape.dense?"dense":"routed",e.shape.type,
            prepared?"prepared_tile4":fused?"fused":"split");
    }
    return true;
}
// Called only at request retirement. Counts host submissions on this
// thread, not CUDA graph replays or whether a device memo skipped the math.
inline void report()noexcept{
    if(!compute_qualify_enabled()&&!compute_reuse_enabled())return;
    const auto& local=local_state();
    std::size_t loaded=0,qualified=0,failed=0,pending=0;
    std::uint64_t split=0,fused=0,tile=0;
    for(const auto& e:local.entries){
        loaded+=e->function!=nullptr;qualified+=e->qualified&&!e->rejected;
        const bool unavailable=e->rejected||(e->entry&&e->entry->failed.load());
        failed+=unavailable;pending+=!e->qualified&&!unavailable;
        split+=e->split_launches;fused+=e->fused_launches;tile+=e->tiled_launches;
    }
    std::fprintf(stderr,"roots_compute_runtime mode=%s enabled=%s shapes=%zu loaded=%zu qualified=%zu unavailable=%zu pending=%zu split_launches=%llu fused_launches=%llu prepared_tile_launches=%llu scope=cumulative_host_thread_submissions_not_graph_replays_or_memo_misses\n",
        compute_qualify_enabled()?"qualify":"reuse",enabled()?"yes":"no",local.entries.size(),loaded,qualified,failed,pending,
        static_cast<unsigned long long>(split),static_cast<unsigned long long>(fused),static_cast<unsigned long long>(tile));
}
static __global__ void compare(const float* a,const float* b,const std::uint32_t* sa,
    const std::uint32_t* sb,std::size_t n,unsigned slots,const std::uint32_t* memo,unsigned* bad){
    const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(memo&&*memo){if(!i)atomicOr(bad,2u);return;}
    if(i<n&&__float_as_uint(a[i])!=__float_as_uint(b[i]))atomicOr(bad,1u);
    if(i<slots){if(sa[i]!=sb[i])atomicOr(bad,1u);
        else if(sa[i])atomicOr(bad,2u);}
}
// First two real cache misses per shape/context: shadow the already executed
// reference projection, bitwise compare outputs and status, then admit.
// No compilation or disk I/O on this path; one bounded qualification wait.
inline void qualify(Live& e,const RoutedPlan& p,const std::uint8_t* w,const ExpertRegion* table,
    const float* x,const std::int32_t* ids,float* y,std::uint32_t* status,
    const std::uint8_t* scratch,const std::uint32_t* memo,cudaStream_t stream)noexcept{
    if(e.qualified||e.rejected||p.output_bytes>8*1024*1024)return;
    if(!e.qualification_retry.permit(memo!=nullptr))return;
    cudaStreamCaptureStatus capture{};
    if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)return;
    void* tmp=nullptr;
    if(cudaMallocAsync(&tmp,p.output_bytes+p.status_bytes+3*sizeof(unsigned),stream)!=cudaSuccess){
        (void)cudaGetLastError();return;
    }
    auto* yy=static_cast<float*>(tmp);
    auto* ss=reinterpret_cast<std::uint32_t*>(static_cast<char*>(tmp)+p.output_bytes);
    auto* bad=reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ss)+p.status_bytes);
    unsigned result[3]={3,3,3};
    struct Timing{
        cudaEvent_t events[6]{};
        bool init(){for(auto& event:events)if(cudaEventCreate(&event)!=cudaSuccess)return false;return true;}
        ~Timing(){for(auto event:events)if(event)(void)cudaEventDestroy(event);}
    }timing;
    const bool timed=timing.init();
    const bool trials[3]={true,timed&&e.fused_function&&!e.fused_rejected,
        timed&&e.tiled_function&&!e.tiled_rejected};
    bool ran[3]={},measured[3]={};
    bool ok=cudaMemsetAsync(bad,0,3*sizeof(unsigned),stream)==cudaSuccess;
    const auto n=p.output_bytes/sizeof(float);
    auto trial=[&](unsigned variant){
        if(!trials[variant])return;
        const unsigned index=2*variant;
        bool clock=timed&&cudaEventRecord(timing.events[index],stream)==cudaSuccess;
        bool good=launch(e,p,w,table,x,ids,yy,ss,scratch,memo,stream,variant==1,variant==2)==CUDA_SUCCESS;
        if(clock)clock=cudaEventRecord(timing.events[index+1],stream)==cudaSuccess;
        if(good){
            compare<<<unsigned((n+255)/256),256,0,stream>>>(y,yy,status,ss,n,p.slots,memo,bad+variant);
            good=cudaPeekAtLastError()==cudaSuccess;
        }
        ran[variant]=good;measured[variant]=clock&&good;
    };
    // All candidates see the same weights, activation and expert IDs.
    // Reverse the order on alternate samples to reduce cache warm bias.
    // Split and prepared tile both exclude the already executed prep.
    if(ok){
        if(e.exact_checks%2){trial(2);trial(1);trial(0);}
        else{trial(0);trial(1);trial(2);}
        ok=ran[0]&&cudaMemcpyAsync(result,bad,sizeof(result),cudaMemcpyDeviceToHost,stream)==cudaSuccess;
    }
    const bool retired=cudaStreamSynchronize(stream)==cudaSuccess;
    (void)cudaFreeAsync(tmp,stream);
    if(!ok||!retired||(result[0]&1)){
        e.rejected=true;invalidate_admission(e);std::fprintf(stderr,"rax_native_qualification=failed rows=%u cols=%u\n",e.shape.rows,e.shape.cols);return;
    }
    if(result[0]!=0){
        if(memo){
            e.qualification_retry.non_sample();
            if(e.qualification_retry.non_samples==1)
                std::fprintf(stderr,"rax_native_qualification=deferred reason=memo_or_invalid_sample route=routed rows=%u cols=%u retry_after=%u\n",
                    e.shape.rows,e.shape.cols,e.qualification_retry.remaining);
        }
        return;
    }
    e.qualification_retry.sample();
    float split=0;
    const bool split_time=measured[0]&&cudaEventElapsedTime(&split,timing.events[0],timing.events[1])==cudaSuccess&&split>0;
    auto score=[&](unsigned variant,bool& rejected,unsigned& checks,unsigned& wins,double& baseline,double& sum,const char* label){
        if(!trials[variant])return;
        if(!ran[variant]||(result[variant]&1)){
            rejected=true;
            std::fprintf(stderr,"roots_compute_candidate=failed variant=%s rows=%u cols=%u\n",label,e.shape.rows,e.shape.cols);
            if(variant==1)std::fprintf(stderr,"rax_native_fusion=failed rows=%u cols=%u\n",e.shape.rows,e.shape.cols);
            return;
        }
        float ms=0;
        if(result[variant]==0&&split_time&&measured[variant]&&
           cudaEventElapsedTime(&ms,timing.events[2*variant],timing.events[2*variant+1])==cudaSuccess&&ms>0){
            ++checks;wins+=ms<=split*0.90f;baseline+=split;sum+=ms;
        }
    };
    score(1,e.fused_rejected,e.fused_checks,e.fused_wins,e.split_ms,e.fused_ms,"fused");
    score(2,e.tiled_rejected,e.tiled_checks,e.tiled_wins,e.tiled_split_ms,e.tiled_ms,"prepared_tile4");
    if(++e.exact_checks>=2){
        e.qualified=true;
        e.fused=e.fused_checks>=2&&e.fused_wins==e.fused_checks&&!e.fused_rejected;
        e.tiled=e.tiled_checks>=2&&e.tiled_wins==e.tiled_checks&&!e.tiled_rejected;
        persist_admission(e);
        revision().fetch_add(1,std::memory_order_release);
        std::fprintf(stderr,"rax_native_qualification=exact rows=%u cols=%u deferred_checks=%llu non_samples=%llu\n",e.shape.rows,e.shape.cols,
            static_cast<unsigned long long>(e.qualification_retry.skipped),static_cast<unsigned long long>(e.qualification_retry.non_samples));
        std::fprintf(stderr,"rax_native_fusion=%s rows=%u cols=%u exact_checks=%u wins=%u split_projection_ms=%.6f fused_ms=%.6f mean_split_projection_ms=%.6f mean_fused_ms=%.6f\n",
            e.fused?"selected":"split",e.shape.rows,e.shape.cols,e.fused_checks,e.fused_wins,e.split_ms,e.fused_ms,
            e.fused_checks?e.split_ms/e.fused_checks:0.0,e.fused_checks?e.fused_ms/e.fused_checks:0.0);
        std::fprintf(stderr,"roots_compute_candidate=%s variant=prepared_tile4 rows=%u cols=%u exact_checks=%u wins=%u split_ms=%.6f tiled_ms=%.6f\n",
            e.tiled?"selected":"split",e.shape.rows,e.shape.cols,e.tiled_checks,e.tiled_wins,e.tiled_split_ms,e.tiled_ms);
    }
}
// Dense projections have no expert IDs or status. Reuse the shape
// cache, compiler, module loader and executable dispatch ABI.
inline RoutedPlan dense_plan(const Plan& p){
    RoutedPlan out{};out.matrix=p;out.matrix.experts=1;out.matrix.weight_bytes=p.expert_bytes;
    out.slots=1;out.input_vectors=1;out.input_bytes=std::size_t(p.cols)*4;
    out.output_bytes=std::size_t(p.rows)*4;out.workspace_bytes=p.workspace_bytes;return out;
}
inline void qualify_dense(Live& e,const RoutedPlan& p,const std::uint8_t* w,
    const float* x,float* y,const std::uint8_t* scratch,const std::uint32_t* memo,cudaStream_t stream)noexcept{
    if(e.qualified||e.rejected||p.output_bytes>8*1024*1024)return;
    // Do not allocate, launch shadows, or synchronize for every cached
    // projection when previous qualification attempts had no real sample.
    if(!e.qualification_retry.permit(memo!=nullptr))return;
    cudaStreamCaptureStatus capture{};
    if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)return;
    void* tmp=nullptr;
    if(cudaMallocAsync(&tmp,p.output_bytes+2*sizeof(unsigned),stream)!=cudaSuccess){(void)cudaGetLastError();return;}
    auto* yy=static_cast<float*>(tmp);
    auto* bad=reinterpret_cast<unsigned*>(static_cast<char*>(tmp)+p.output_bytes);
    unsigned result[2]={3,3};
    struct Timing {
        cudaEvent_t events[4]{};
        bool init(){for(auto& event:events)if(cudaEventCreate(&event)!=cudaSuccess)return false;return true;}
        ~Timing(){for(auto event:events)if(event)(void)cudaEventDestroy(event);}
    } timing;
    bool try_fused=e.fused_function&&!e.fused_rejected&&timing.init();
    bool fused_ok=try_fused;
    bool ok=cudaMemsetAsync(bad,0,2*sizeof(unsigned),stream)==cudaSuccess;
    auto trial=[&](bool fused){
        const unsigned index=fused?2:0;
        bool timed=try_fused&&cudaEventRecord(timing.events[index],stream)==cudaSuccess;
        bool good=launch(e,p,w,nullptr,x,nullptr,yy,nullptr,scratch,memo,stream,fused)==CUDA_SUCCESS;
        if(timed)timed=cudaEventRecord(timing.events[index+1],stream)==cudaSuccess;
        if(good){
            const auto n=p.output_bytes/sizeof(float);
            compare<<<unsigned((n+255)/256),256,0,stream>>>(y,yy,nullptr,nullptr,n,0,memo,bad+(fused?1:0));
            good=cudaPeekAtLastError()==cudaSuccess;
        }
        if(fused)fused_ok=good&&timed;
        else{ok=ok&&good;if(try_fused&&!timed)try_fused=false;}
    };
    if(ok){
        if(try_fused&&(e.exact_checks%2))trial(true);
        trial(false);
        if(try_fused&&!(e.exact_checks%2))trial(true);
        ok=ok&&cudaMemcpyAsync(result,bad,sizeof(result),cudaMemcpyDeviceToHost,stream)==cudaSuccess;
    }
    const bool retired=cudaStreamSynchronize(stream)==cudaSuccess;
    (void)cudaFreeAsync(tmp,stream);
    if(!ok||!retired||(result[0]&1)){
        e.rejected=true;invalidate_admission(e);std::fprintf(stderr,"rax_native_qualification=failed rows=%u cols=%u route=dense type=%u\n",e.shape.rows,e.shape.cols,e.shape.type);return;
    }
    if(result[0]!=0){
        if(memo){
            e.qualification_retry.non_sample();
            if(e.qualification_retry.non_samples==1)
                std::fprintf(stderr,"rax_native_qualification=deferred reason=memo_or_invalid_sample route=dense rows=%u cols=%u retry_after=%u\n",
                    e.shape.rows,e.shape.cols,e.qualification_retry.remaining);
        }
        return;
    }
    e.qualification_retry.sample();
    if(try_fused){
        float split=0,fused=0;
        if(!fused_ok||(result[1]&1))e.fused_rejected=true;
        else if(result[1]==0&&cudaEventElapsedTime(&split,timing.events[0],timing.events[1])==cudaSuccess&&
                cudaEventElapsedTime(&fused,timing.events[2],timing.events[3])==cudaSuccess&&split>0&&fused>0){
            ++e.fused_checks;e.fused_wins+=fused<=split*0.90f;
            e.split_ms+=split;e.fused_ms+=fused;
        }
    }
    if(++e.exact_checks>=2){
        e.qualified=true;
        e.fused=e.fused_checks>=2&&e.fused_wins==e.fused_checks&&!e.fused_rejected;
        persist_admission(e);
        revision().fetch_add(1,std::memory_order_release);
        std::fprintf(stderr,"rax_native_qualification=exact rows=%u cols=%u route=dense type=%u deferred_checks=%llu non_samples=%llu\n",e.shape.rows,e.shape.cols,e.shape.type,
            static_cast<unsigned long long>(e.qualification_retry.skipped),static_cast<unsigned long long>(e.qualification_retry.non_samples));
        std::fprintf(stderr,"rax_native_fusion=%s route=dense rows=%u cols=%u exact_checks=%u wins=%u split_projection_ms=%.6f fused_ms=%.6f candidate=%s\n",
            e.fused?"selected":"split",e.shape.rows,e.shape.cols,e.fused_checks,e.fused_wins,e.split_ms,e.fused_ms,
            e.shape.type==8?"prepared_tile4":"fused_prepare");
    }
}
} // namespace roots::rax2::runtime::native_cache
