#pragma once
// Demo-local CUDA provider shared by the router and runtime tests.
#include "linux-execution-router.h"
#include "../memory-fabric/fabric-assembly.h"
#include "runtime-matrix-ptx.h"
#include "runtime-address-ptx.h"
#include "runtime-mixed-ptx.h"
#include "runtime-register-graph-ptx.h"
#include <array>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#ifdef ROOTS_EMBEDDED_CUBIN
#include "rfc-embedded-cubin.h"
#endif
using namespace roots::memory;
namespace {
using context=void*; using deviceptr=unsigned long long; using result=int;
void cuda_check(result r){if(r)throw std::runtime_error("CUDA status "+std::to_string(r));}
struct cuda_api {
    void* lib=nullptr; context ctx=nullptr;
    void* increment_module=nullptr; void* increment_kernel=nullptr;
    void* fused_module=nullptr;void* affine_kernel=nullptr;void* sum_kernel=nullptr;
#ifdef ROOTS_EMBEDDED_CUBIN
    std::unordered_map<std::string,void*> specialized_affine;
#endif
    deviceptr scalar_scratch=0;
    struct table_entry {deviceptr pointer;uint32_t words,reserved;bool operator==(const table_entry&)const=default;};
    static_assert(sizeof(table_entry)==16);
    void* address_module=nullptr;void* address_affine=nullptr;void* address_sum=nullptr;
    void* address_reg_affine=nullptr;void* address_reg_add=nullptr;
    deviceptr address_table=0,address_scalar=0;
    void* mixed_module=nullptr;void* mixed_kernel=nullptr;
    deviceptr mixed_table=0,mixed_results=0;
    void* graph_module=nullptr;void* graph_kernel=nullptr;
    void* graph_stream=nullptr;void* graph_event=nullptr;void* graph_host=nullptr;
    deviceptr graph_table=0;
    void* graph_exec=nullptr;
    result(*graph_exec_destroy)(void*)=nullptr;
    std::vector<unsigned char> graph_cached_table;
    std::vector<uint64_t> graph_cached_key;
    void clear_graph_replay() noexcept {
        if(graph_exec&&graph_exec_destroy(graph_exec)!=0)std::abort();
        graph_exec=nullptr;graph_cached_table.clear();graph_cached_key.clear();
    }
    result(*graph_free_host)(void*)=nullptr;
    std::vector<table_entry> address_cached;
    std::vector<std::array<uint64_t,2>> address_identities;
    void* matrix_tensor_module=nullptr;void* matrix_tensor_kernel=nullptr;
    void* matrix_scalar_module=nullptr;void* matrix_scalar_kernel=nullptr;
    int matrix_tensor_error=0;
    int compute_major=0,compute_minor=0;
    result(*push)(context)=nullptr;
    result(*pop)(context*)=nullptr;
    result(*alloc)(deviceptr*,size_t)=nullptr;
    result(*free_mem)(deviceptr)=nullptr;
    result(*upload)(deviceptr,const void*,size_t)=nullptr;
    result(*download)(void*,deviceptr,size_t)=nullptr;
    result(*destroy)(context)=nullptr;
    template<class T> T symbol(const char* name){
#ifdef _WIN32
        auto p=GetProcAddress(static_cast<HMODULE>(lib),name);
#else
        auto p=dlsym(lib,name);
#endif
        if(!p)throw std::runtime_error(name);
        return reinterpret_cast<T>(p);
    }
    result load_module(void** module,const char* ptx){
        auto load=symbol<result(*)(void**,const void*)>("cuModuleLoadData");
#ifdef ROOTS_EMBEDDED_CUBIN
        // Match the first entry name of the same PTX module used by this provider.
        const std::string_view source(ptx);
        constexpr std::string_view marker=".visible .entry ";
        auto first=source.find(marker);
        if(first==std::string_view::npos)throw std::logic_error("missing module entry");
        first+=marker.size();
        auto name=source.substr(first,source.find_first_of("( \t\r\n",first)-first);
        const int sm=compute_major*10+compute_minor;
        if(const auto* image=roots::rfc_images::find(name,sm)){
            auto status=load(module,image->data);
            if(!status){
                std::cout<<"gpu_module="<<name<<" image=cubin arch=sm_"<<sm<<" image_bytes="<<image->size<<'\n';
                return 0;
            }
            std::cerr<<"gpu_module="<<name<<" cubin_load_status="<<status<<'\n';
#if !ROOTS_CUBIN_PORTABLE
            return status;
#endif
        }
#if !ROOTS_CUBIN_PORTABLE
        throw std::runtime_error("no embedded GPU image for "+std::string(name)+" on sm_"+std::to_string(sm));
#else
        std::cout<<"gpu_module="<<name<<" image=ptx arch=sm_"<<sm<<'\n';
#endif
#endif
        return load(module,ptx);
    }
    void close_library() noexcept {
        if(!lib)return;
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(lib));
#else
        dlclose(lib);
#endif
        lib=nullptr;
    }
    cuda_api(){
#ifdef _WIN32
        // Never search the application or current directory for a driver.
        lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
        if(!lib)lib=dlopen("/usr/lib/wsl/lib/libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if(!lib)throw std::runtime_error("CUDA library unavailable");
        try{
            push=symbol<decltype(push)>("cuCtxPushCurrent_v2");
            pop=symbol<decltype(pop)>("cuCtxPopCurrent_v2");
            alloc=symbol<decltype(alloc)>("cuMemAlloc_v2");
            free_mem=symbol<decltype(free_mem)>("cuMemFree_v2");
            upload=symbol<decltype(upload)>("cuMemcpyHtoD_v2");
            download=symbol<decltype(download)>("cuMemcpyDtoH_v2");
            destroy=symbol<decltype(destroy)>("cuCtxDestroy_v2");
            cuda_check(symbol<result(*)(unsigned)>("cuInit")(0));
            int dev=0;cuda_check(symbol<result(*)(int*,int)>("cuDeviceGet")(&dev,0));
            // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75.
            cuda_check(symbol<result(*)(int*,int,int)>("cuDeviceGetAttribute")(&compute_major,75,dev));
            cuda_check(symbol<result(*)(int*,int,int)>("cuDeviceGetAttribute")(&compute_minor,76,dev));
            cuda_check(symbol<result(*)(context*,unsigned,int)>("cuCtxCreate_v2")(&ctx,0,dev));
            context created=nullptr;cuda_check(pop(&created));
            if(created!=ctx)throw std::runtime_error("CUDA context stack mismatch");
        }catch(...){if(ctx)destroy(ctx);close_library();throw;}
    }
    ~cuda_api(){
        if(graph_host){
            context current=nullptr;
            if(push(ctx)!=0)std::abort();
            clear_graph_replay();
            if(graph_free_host(graph_host)!=0||pop(&current)!=0||current!=ctx)std::abort();
        }
        if(ctx)destroy(ctx);
        close_library();
    } // context owns cached device scratch, streams, events and modules
    cuda_api(const cuda_api&)=delete;cuda_api& operator=(const cuda_api&)=delete;
    struct scope{
        cuda_api& a;
        explicit scope(cuda_api& api):a(api){cuda_check(a.push(a.ctx));}
        ~scope(){context current=nullptr;if(a.pop(&current)!=0||current!=a.ctx)std::abort();}
    };
};
class cuda_allocation final:public allocation{
    std::shared_ptr<cuda_api> api_;deviceptr ptr_=0;bytes n_;
public:
    cuda_allocation(std::shared_ptr<cuda_api> api,bytes n):api_(std::move(api)),n_(n){cuda_api::scope s(*api_);cuda_check(api_->alloc(&ptr_,host_size(n)));}
    ~cuda_allocation() override {context current=nullptr;if(api_->push(api_->ctx)!=0||api_->free_mem(ptr_)!=0||api_->pop(&current)!=0||current!=api_->ctx)std::abort();}
    void read(bytes o,void* p,size_t n) override {check_range(n_,o,n);cuda_api::scope s(*api_);cuda_check(api_->download(p,ptr_+o,n));}
    void write(bytes o,const void* p,size_t n) override {check_range(n_,o,n);cuda_api::scope s(*api_);cuda_check(api_->upload(ptr_+o,p,n));}
    // Distinct allocations in one context: synchronous device-to-device copy.
    // Self/overlapping copies use the existing Fabric overlap-safe fallback.
    bool copy_from(allocation& source,bytes src,bytes dst,bytes n) override{
        auto* other=dynamic_cast<cuda_allocation*>(&source);
        if(!other||other==this||other->api_!=api_)return false;
        check_range(other->n_,src,n);check_range(n_,dst,n);
        if(!n)return true;
        cuda_api::scope scope(*api_);
        auto copy=api_->symbol<result(*)(deviceptr,deviceptr,size_t)>("cuMemcpyDtoD_v2");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        cuda_check(copy(ptr_+dst,other->ptr_+src,host_size(n)));
        cuda_check(sync());
        return true;
    }
    // Explicit device-side initialization, with no host payload copy.
    void fill_u32(bytes o,bytes n,uint32_t value){
        check_range(n_,o,n);
        if(!n||o%4||n%4)throw std::invalid_argument("fill geometry");
        cuda_api::scope scope(*api_);
        auto fill=api_->symbol<result(*)(deviceptr,unsigned,size_t)>("cuMemsetD32_v2");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        cuda_check(fill(ptr_+o,value,host_size(n/4)));
        cuda_check(sync());
    }
    struct execution {double setup_ms=0, kernel_ms=0;bool cache_hit=false;};
    struct matrix_execution : execution {bool tensor=false;int tensor_jit_error=0;};
    static matrix_execution gemm(cuda_allocation& a,bytes ao,cuda_allocation& b,bytes bo,
                                 cuda_allocation& c,bytes co,assembly::matrix_shape shape,
                                 assembly::matrix_route route){
        shape.validate();
        check_range(a.n_,ao,shape.a_bytes());check_range(b.n_,bo,shape.b_bytes());check_range(c.n_,co,shape.c_bytes());
        if(&a==&b||&a==&c||&b==&c||a.api_!=b.api_||a.api_!=c.api_||ao%2||bo%2||co%4)
            throw std::invalid_argument("matrix requires separate compatible GPU allocations");
        const bool eligible=shape.tensor_aligned()&&a.api_->compute_major>=7&&ao%32==0&&bo%32==0&&co%32==0;
        if(route==assembly::matrix_route::tensor&&!eligible)
            throw std::invalid_argument("tensor route requires sm70+, aligned offsets and dimensions divisible by 16");
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        auto& api=*a.api_;cuda_api::scope scope(api);
        auto load=[&](void** m,const char* ptx){return api.load_module(m,ptx);};
        auto get=api.symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api.symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api.symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api.symbol<result(*)()>("cuCtxSynchronize");
        auto prepare=[&](void*& module,void*& kernel,const char* ptx,const char* name){
            if(kernel)return 0;
            void* mod=nullptr;void* fn=nullptr;
            auto status=load(&mod,ptx);
            if(status)return status;
            status=get(&fn,mod,name);
            if(status){cuda_check(unload(mod));return status;}
            module=mod;kernel=fn;return 0;
        };
        matrix_execution out;
        auto begin=clock::now();
        if(eligible&&route!=assembly::matrix_route::scalar){
            out.cache_hit=api.matrix_tensor_kernel!=nullptr;
            if(!api.matrix_tensor_error)
                api.matrix_tensor_error=prepare(api.matrix_tensor_module,api.matrix_tensor_kernel,assembly::matrix_tensor_ptx,"matrix_tensor");
            out.tensor_jit_error=api.matrix_tensor_error;
            out.tensor=api.matrix_tensor_kernel!=nullptr;
            if(!out.tensor&&route==assembly::matrix_route::tensor)cuda_check(api.matrix_tensor_error);
        }
        if(!out.tensor){
            out.cache_hit=api.matrix_scalar_kernel!=nullptr;
            cuda_check(prepare(api.matrix_scalar_module,api.matrix_scalar_kernel,assembly::matrix_scalar_ptx,"matrix_scalar"));
        }
        out.setup_ms=ms(begin);
        auto ap=a.ptr_+ao,bp=b.ptr_+bo,cp=c.ptr_+co;
        void* args[]={&ap,&bp,&cp,&shape.m,&shape.n,&shape.k};
        const uint64_t items=out.tensor?uint64_t(shape.m/16)*(shape.n/16):uint64_t(shape.m)*shape.n;
        const unsigned units=out.tensor?4:256,threads=out.tensor?128:256;
        auto kernel=out.tensor?api.matrix_tensor_kernel:api.matrix_scalar_kernel;
        begin=clock::now();
        try{
            cuda_check(launch(kernel,static_cast<unsigned>((items+units-1)/units),1,1,threads,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());out.kernel_ms=ms(begin);
        }catch(...){if(sync()!=0)std::abort();throw;}
        return out;
    }
    execution increment(bytes off,bytes n,unsigned rounds){
        check_range(n_,off,n);
        if(off%4||n%4||!n||n/4>UINT32_MAX||!rounds)throw std::invalid_argument("kernel geometry");
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        cuda_api::scope s(*api_);
        auto load=[&](void** m,const char* ptx){return api_->load_module(m,ptx);};
        auto get=api_->symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api_->symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api_->symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        static const char ptx[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry increment_words(.param .u64 data,.param .u32 count) {
    .reg .pred %p;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1,[data];
    ld.param.u32 %r1,[count];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x;
    mad.lo.u32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p,%r5,%r1;
    @%p bra DONE;
    mul.wide.u32 %rd2,%r5,4;
    add.u64 %rd3,%rd1,%rd2;
    ld.global.u32 %r2,[%rd3];
    add.u32 %r2,%r2,1;
    st.global.u32 [%rd3],%r2;
DONE:
    ret;
}
)PTX";
        auto begin=clock::now();
        execution out;out.cache_hit=api_->increment_module!=nullptr;
        if(!out.cache_hit){
            void* module=nullptr;void* kernel=nullptr;
            cuda_check(load(&module,ptx));
            try{cuda_check(get(&kernel,module,"increment_words"));}
            catch(...){if(unload(module)!=0)std::abort();throw;}
            api_->increment_module=module;api_->increment_kernel=kernel;
        }
        out.setup_ms=ms(begin);
        try {
            deviceptr address=ptr_+off;
            uint32_t count=static_cast<uint32_t>(n/4);
            void* args[]={&address,&count};
            begin=clock::now();
            for(unsigned k=0;k<rounds;++k)
                cuda_check(launch(api_->increment_kernel,static_cast<unsigned>((uint64_t(count)+255)/256),1,1,256,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());out.kernel_ms=ms(begin);
            return out;
        }catch(...){
            // Drain submissions before the Fabric scope is released.
            if(sync()!=0)std::abort();
            throw;
        }
    }
    struct graph_op {size_t binding;uint32_t opcode,mul,add,slot;bool operator==(const graph_op&)const=default;};
    // Only trusted callers may retain this validation object. It stores
    // device address values, not host allocation pointers, and is rechecked
    // against the fabric-resolved bindings before use.
    class graph_prevalidation {
        friend class cuda_allocation;
        struct descriptor {deviceptr pointer;uint32_t words,op,mul,add,slot,reserved;};
        struct dispatch {size_t offset;unsigned regions,blocks;};
        static_assert(sizeof(descriptor)==32);
        bool valid=false,has_bank=false;
        context owner=nullptr;
        std::vector<std::array<uint64_t,6>> identities;
        std::vector<std::vector<graph_op>> stages;
        std::vector<descriptor> table;
        std::vector<dispatch> dispatches;
        std::array<bool,64> zero{},defined{};
    public:
        graph_prevalidation()=default;
    };
    struct graph_execution {
        double setup_ms=0,enqueue_ms=0,wait_ms=0;
        unsigned launches=0,zero_operations=0,completion_waits=0;
        bytes descriptor_upload_bytes=0;
        bool cache_hit=false,descriptor_hit=false,replayed=false,captured=false,host_validation_hit=false;
        unsigned graph_launches=0;
        uint64_t readback_mask=0;
        bytes scalar_readback_bytes=0;
        std::array<uint64_t,64> scalar_values{};
    };
    // One ordered nonblocking stream. All graph bindings, including the
    // private bank, remain under the Fabric lock through the terminal event.
    static graph_execution execute_graph(const std::vector<fabric::native_span>& spans,
            const std::vector<fabric::native_binding>& bindings,
            const std::vector<std::vector<graph_op>>& stages,bool has_bank,bool stable=false,uint64_t readback_mask=0,graph_prevalidation* prepared=nullptr){
        constexpr size_t limit=8192,slots=64;
        if(spans.empty()||spans.size()!=bindings.size()||stages.empty()||stages.size()>limit)
            throw std::invalid_argument("graph bindings");
        using descriptor=graph_prevalidation::descriptor;
        constexpr size_t capacity=limit*sizeof(descriptor);
        auto& api=*dynamic_cast<cuda_allocation&>(*spans.front().data).api_;
        const size_t payload=spans.size()-(has_bank?1:0);
        deviceptr bank=0;
        cuda_allocation* bank_allocation=nullptr;
        if(has_bank){
            const auto& b=spans.back();
            bank_allocation=&dynamic_cast<cuda_allocation&>(*b.data);
            check_range(bank_allocation->n_,b.offset,b.length);
            if(bank_allocation->api_.get()!=&api||b.offset||b.length!=slots*8||
               !bindings.back().writable||bindings.back().base.offset!=0||bindings.back().length!=b.length)
                throw std::invalid_argument("graph register bank");
            bank=bank_allocation->ptr_;
        }
        if(readback_mask&&!has_bank)throw std::invalid_argument("graph result requires bank");
        graph_prevalidation local;
        auto& validation=prepared?*prepared:local;
        auto identity=[&](size_t i){
            const auto& s=spans[i];const auto& b=bindings[i];
            auto& a=dynamic_cast<cuda_allocation&>(*s.data);
            check_range(a.n_,s.offset,s.length);
            if(a.api_.get()!=&api||b.base.offset!=s.offset||b.length!=s.length)
                throw std::invalid_argument("prepared graph binding changed");
            return std::array<uint64_t,6>{a.ptr_,b.base.registration_id,b.base.generation,s.offset,s.length,b.writable?1ull:0ull};
        };
        bool host_hit=prepared&&validation.valid&&validation.owner==api.ctx&&validation.has_bank==has_bank&&
            validation.stages==stages&&validation.identities.size()==spans.size();
        if(host_hit)for(size_t i=0;i<spans.size();++i)if(validation.identities[i]!=identity(i)){host_hit=false;break;}
        auto& table=validation.table;auto& dispatches=validation.dispatches;
        auto& zero=validation.zero;auto& defined=validation.defined;
        if(!host_hit){
        validation.valid=false;table.clear();dispatches.clear();zero.fill(false);defined.fill(false);
        table.reserve(std::min(limit,payload+slots));dispatches.reserve(stages.size());
        uint64_t total=0;
        for(const auto& stage:stages){
            if(stage.empty()||stage.size()>1024||stage.size()>limit-table.size())
                throw std::invalid_argument("graph stage limit");
            const auto first=table.size();
            uint64_t max_words=1;
            std::array<bool,slots> reads{},writes{},reductions{};
            for(const auto& o:stage){
                if(o.opcode>6||(o.opcode>=2&&!has_bank)||
                   (o.opcode>=2&&o.slot>=slots))
                    throw std::invalid_argument("graph opcode or register");
                if(o.opcode==6){
                    if(o.binding!=SIZE_MAX||o.mul>=slots||o.add>=slots||o.slot==o.mul||o.slot==o.add||writes[o.slot])
                        throw std::invalid_argument("graph register addition");
                    reads[o.mul]=reads[o.add]=true;writes[o.slot]=true;
                    table.push_back({0,1,6,o.mul,o.add,o.slot,0});
                    continue;
                }
                if(o.binding>=payload)throw std::invalid_argument("graph payload index");
                const auto& s=spans[o.binding];const auto& b=bindings[o.binding];
                auto& a=dynamic_cast<cuda_allocation&>(*s.data);
                check_range(a.n_,s.offset,s.length);
                const bool write=o.opcode!=2;
                if(&a==bank_allocation||a.api_.get()!=&api||!s.length||s.offset%4||s.length%4||
                   s.length/4>UINT32_MAX-262144ull||b.length!=s.length||b.base.offset!=s.offset||
                   (write&&!b.writable)||s.length>8ull*1024*1024*1024-total)
                    throw std::invalid_argument("graph payload span");
                total+=s.length;
                if(o.opcode==2||o.opcode==3){
                    if(writes[o.slot]&&!reductions[o.slot])throw std::invalid_argument("graph register output collision");
                    writes[o.slot]=reductions[o.slot]=true;
                }else if(o.opcode>=4)reads[o.slot]=true;
                const auto words=static_cast<uint32_t>(s.length/4);
                table.push_back({a.ptr_+s.offset,words,o.opcode,o.mul,o.add,o.slot,0});
                max_words=std::max(max_words,uint64_t(words));
            }
            // A stage has no cross-block dependencies. SSA output slots
            // are distinct across stages; repeated reduction pieces share a slot.
            for(size_t i=0;i<slots;++i)if(writes[i]){
                if(reads[i]||defined[i])throw std::invalid_argument("graph register dependency hazard");
                defined[i]=true;zero[i]=reductions[i];
            }
            auto ordered=std::vector<descriptor>(table.begin()+first,table.end());
            std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.pointer<b.pointer;});
            uint64_t read_end=0,write_end=0;
            for(const auto& d:ordered){
                if(d.op==6)continue;
                const auto end=uint64_t(d.pointer)+uint64_t(d.words)*4;
                if(d.pointer<write_end||(d.op!=2&&d.pointer<read_end))
                    throw std::invalid_argument("graph stage overlapping write");
                if(d.op!=2)write_end=std::max(write_end,end);
                else read_end=std::max(read_end,end);
            }
            const auto blocks=static_cast<unsigned>(std::min<uint64_t>((max_words+255)/256,
                std::max<uint64_t>(1,std::min<uint64_t>(128,2048/stage.size()))));
            dispatches.push_back({first*sizeof(descriptor),static_cast<unsigned>(stage.size()),blocks});
        }
        if(prepared){
            validation.identities.clear();validation.identities.reserve(spans.size());
            for(size_t i=0;i<spans.size();++i)validation.identities.push_back(identity(i));
            validation.stages=stages;validation.owner=api.ctx;validation.has_bank=has_bank;validation.valid=true;
        }
        }
        for(size_t i=0;i<slots;++i)if((readback_mask&(uint64_t(1)<<i))&&!defined[i])
            throw std::invalid_argument("graph result must be defined by this graph");
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        cuda_api::scope scope(api);
        auto load=[&](void** m,const char* ptx){return api.load_module(m,ptx);};
        auto get=api.symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api.symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api.symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto stream_create=api.symbol<result(*)(void**,unsigned)>("cuStreamCreate");
        auto stream_destroy=api.symbol<result(*)(void*)>("cuStreamDestroy_v2");
        auto stream_sync=api.symbol<result(*)(void*)>("cuStreamSynchronize");
        auto event_create=api.symbol<result(*)(void**,unsigned)>("cuEventCreate");
        auto event_destroy=api.symbol<result(*)(void*)>("cuEventDestroy_v2");
        auto event_record=api.symbol<result(*)(void*,void*)>("cuEventRecord");
        auto event_sync=api.symbol<result(*)(void*)>("cuEventSynchronize");
        auto host_alloc=api.symbol<result(*)(void**,size_t,unsigned)>("cuMemHostAlloc");
        auto host_free=api.symbol<result(*)(void*)>("cuMemFreeHost");
        auto upload=api.symbol<result(*)(deviceptr,const void*,size_t,void*)>("cuMemcpyHtoDAsync_v2");
        auto memset=api.symbol<result(*)(deviceptr,unsigned char,size_t,void*)>("cuMemsetD8Async");
        auto download=readback_mask?api.symbol<result(*)(void*,deviceptr,size_t,void*)>("cuMemcpyDtoHAsync_v2"):nullptr;
        graph_execution out;out.host_validation_hit=host_hit;auto begin=clock::now();
        out.cache_hit=api.graph_module!=nullptr;
        if(!api.graph_module){
            void* mod=nullptr;void* fn=nullptr;void* stream=nullptr;void* event=nullptr;void* host=nullptr;
            deviceptr device_table=0;
            cuda_check(load(&mod,roots::memory::register_graph::ptx));
            try{
                cuda_check(get(&fn,mod,"graph_stage"));
                cuda_check(stream_create(&stream,1)); // CU_STREAM_NON_BLOCKING
                cuda_check(event_create(&event,2)); // CU_EVENT_DISABLE_TIMING
                cuda_check(host_alloc(&host,capacity+slots*sizeof(uint64_t),0));
                cuda_check(api.alloc(&device_table,capacity));
            }catch(...){
                if(device_table&&api.free_mem(device_table)!=0)std::abort();
                if(host&&host_free(host)!=0)std::abort();
                if(event&&event_destroy(event)!=0)std::abort();
                if(stream&&stream_destroy(stream)!=0)std::abort();
                if(unload(mod)!=0)std::abort();
                throw;
            }
            api.graph_module=mod;api.graph_kernel=fn;api.graph_stream=stream;api.graph_event=event;
            api.graph_host=host;api.graph_free_host=host_free;api.graph_table=device_table;
        }
        // A single bounded cache per context. Compare the complete descriptor
        // bytes, stage geometry, zero slots and registration identities.
        // Only library-owned parameters and a persistent bank may opt in.
        const size_t table_bytes=table.size()*sizeof(descriptor);
        std::vector<uint64_t> key;
        if(stable){
            key.push_back(bank);key.push_back(dispatches.size());
            for(const auto& b:bindings){key.push_back(b.base.registration_id);key.push_back(b.base.generation);key.push_back(b.base.offset);key.push_back(b.length);key.push_back(b.writable);}
            for(const auto& d:dispatches){key.push_back(d.offset);key.push_back(d.regions);key.push_back(d.blocks);}
            uint64_t mask=0;for(size_t i=0;i<slots;++i)if(zero[i])mask|=uint64_t(1)<<i;
            key.push_back(mask);key.push_back(readback_mask);
        }
        const bool hit=stable&&api.graph_cached_key==key&&api.graph_cached_table.size()==table_bytes&&
            std::memcmp(api.graph_cached_table.data(),table.data(),table_bytes)==0;
        out.descriptor_hit=hit;
        auto stream=api.graph_stream;
        using begin_capture_t=result(*)(void*,int);
        using end_capture_t=result(*)(void*,void**);
        using instantiate_t=result(*)(void**,void*,unsigned long long);
        using graph_destroy_t=result(*)(void*);
        using graph_launch_t=result(*)(void*,void*);
        begin_capture_t begin_capture=nullptr;end_capture_t end_capture=nullptr;
        instantiate_t instantiate=nullptr;graph_destroy_t graph_destroy=nullptr;
        graph_launch_t graph_launch=nullptr;
        const auto* disable_capture=std::getenv("ROOTS_RFC_DISABLE_CAPTURE");
        if(stable&&!(disable_capture&&std::string_view(disable_capture)=="1")){
            try{
                begin_capture=api.symbol<begin_capture_t>("cuStreamBeginCapture_v2");
                end_capture=api.symbol<end_capture_t>("cuStreamEndCapture");
                instantiate=api.symbol<instantiate_t>("cuGraphInstantiateWithFlags");
                graph_destroy=api.symbol<graph_destroy_t>("cuGraphDestroy");
                graph_launch=api.symbol<graph_launch_t>("cuGraphLaunch");
                api.graph_exec_destroy=api.symbol<graph_destroy_t>("cuGraphExecDestroy");
            }catch(const std::exception&){begin_capture=nullptr;}
        }
        auto* host_results=static_cast<unsigned char*>(api.graph_host)+capacity;
        auto enqueue_stages=[&](){
            for(size_t i=0;i<slots;++i)if(zero[i]){
                cuda_check(memset(bank+i*8,0,8,stream));
            }
            for(const auto& d:dispatches){
                auto device_table=api.graph_table+d.offset;
                void* args[]={&device_table,&bank};
                cuda_check(launch(api.graph_kernel,d.blocks,d.regions,1,256,1,1,0,stream,args,nullptr));
            }
            // Copy only requested, graph-defined slots into context-owned
            // pinned storage, on the same stream and before the terminal event.
            for(size_t i=0;i<slots;){
                if(!(readback_mask&(uint64_t(1)<<i))){++i;continue;}
                const auto first=i++;
                while(i<slots&&(readback_mask&(uint64_t(1)<<i)))++i;
                cuda_check(download(host_results+first*8,bank+first*8,(i-first)*8,stream));
            }
        };
        out.launches=static_cast<unsigned>(dispatches.size());
        out.zero_operations=static_cast<unsigned>(std::count(zero.begin(),zero.end(),true));
        try{
            if(!hit){
                api.clear_graph_replay();
                out.descriptor_upload_bytes=table_bytes;
                std::memcpy(api.graph_host,table.data(),table_bytes);
                if(stable){
                    // Synchronous copy before capture: no host pointer is
                    // embedded in the captured graph, and the table is stable.
                    cuda_check(api.upload(api.graph_table,api.graph_host,table_bytes));
                    auto* raw=reinterpret_cast<const unsigned char*>(table.data());
                    api.graph_cached_table.assign(raw,raw+table_bytes);
                    api.graph_cached_key=key;
                }
            }
            if(stable&&begin_capture&&!api.graph_exec){
                // Thread-local capture; resets, kernels and optional pinned DtoH nodes.
                cuda_check(begin_capture(stream,1));
                void* captured=nullptr;
                try{enqueue_stages();}
                catch(...){if(end_capture(stream,&captured)==0&&captured)graph_destroy(captured);throw;}
                cuda_check(end_capture(stream,&captured));
                if(!captured)throw std::runtime_error("empty CUDA graph capture");
                void* exec=nullptr;
                auto status=instantiate(&exec,captured,0);
                auto destroyed=graph_destroy(captured);
                if(status||destroyed){if(exec)api.graph_exec_destroy(exec);cuda_check(status?status:destroyed);}
                api.graph_exec=exec;out.captured=true;
            }
            out.setup_ms=ms(begin);
            begin=clock::now();
            if(api.graph_exec&&stable&&graph_launch){
                cuda_check(graph_launch(api.graph_exec,stream));
                out.graph_launches=1;out.replayed=!out.captured;
            }else{
                if(!stable)cuda_check(upload(api.graph_table,api.graph_host,table_bytes,stream));
                enqueue_stages();
            }
            cuda_check(event_record(api.graph_event,stream));out.enqueue_ms=ms(begin);
            begin=clock::now();
            cuda_check(event_sync(api.graph_event));out.wait_ms=ms(begin);out.completion_waits=1;
            out.readback_mask=readback_mask;
            for(size_t i=0;i<slots;++i)if(readback_mask&(uint64_t(1)<<i)){
                std::memcpy(&out.scalar_values[i],host_results+i*8,8);out.scalar_readback_bytes+=8;
            }
            return out;
        }catch(...){
            if(stream_sync(stream)!=0)std::abort();
            api.clear_graph_replay();
            throw;
        }
    }
    struct mixed_op {uint32_t opcode,mul,add,slot;};
    struct mixed_execution {
        double setup_ms=0,execution_ms=0;
        bool cache_hit=false;
        unsigned launches=0,blocks=0;
        bytes descriptor_upload_bytes=0,scalar_readback_bytes=0;
        std::vector<uint64_t> results;
    };
    static mixed_execution execute_mixed(const std::vector<fabric::native_span>& spans,
            const std::vector<fabric::native_binding>& bindings,const std::vector<mixed_op>& ops,size_t result_count){
        if(spans.empty()||spans.size()>1024||spans.size()!=bindings.size()||
           spans.size()!=ops.size()||result_count>1024)throw std::invalid_argument("mixed table geometry");
        struct descriptor {deviceptr pointer;uint32_t words,op,mul,add,slot,reserved;};
        static_assert(sizeof(descriptor)==32);
        auto& api=*dynamic_cast<cuda_allocation&>(*spans.front().data).api_;
        std::vector<descriptor> table;table.reserve(spans.size());
        uint64_t max_words=0,total=0;
        for(size_t i=0;i<spans.size();++i){
            const auto& s=spans[i];const auto& b=bindings[i];const auto& o=ops[i];
            auto& a=dynamic_cast<cuda_allocation&>(*s.data);
            check_range(a.n_,s.offset,s.length);
            if(a.api_.get()!=&api||!s.length||s.offset%4||s.length%4||s.length/4>UINT32_MAX-262144ull||
               b.length!=s.length||b.base.offset!=s.offset||o.opcode>3||
               (o.opcode<2&&!b.writable)||(o.opcode>=2&&o.slot>=result_count)||
               s.length>8ull*1024*1024*1024-total)throw std::invalid_argument("mixed table span");
            total+=s.length;
            auto words=static_cast<uint32_t>(s.length/4);
            table.push_back({a.ptr_+s.offset,words,o.opcode,o.mul,o.add,o.slot,0});
            max_words=std::max(max_words,uint64_t(words));
        }
        // Physical alias check also covers different local names referring
        // to the same registration. Read/read sharing is allowed.
        auto ordered=table;
        std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.pointer<b.pointer;});
        uint64_t read_end=0,write_end=0;
        for(const auto& d:ordered){
            const auto end=uint64_t(d.pointer)+uint64_t(d.words)*4;
            if(d.pointer<write_end||(d.op<2&&d.pointer<read_end))
                throw std::invalid_argument("mixed table overlapping write");
            if(d.op<2)write_end=std::max(write_end,end);
            else read_end=std::max(read_end,end);
        }
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        mixed_execution out;out.results.resize(result_count);
        cuda_api::scope scope(api);
        auto load=[&](void** m,const char* ptx){return api.load_module(m,ptx);};
        auto get=api.symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api.symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api.symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api.symbol<result(*)()>("cuCtxSynchronize");
        auto begin=clock::now();out.cache_hit=api.mixed_module!=nullptr;
        if(!api.mixed_module){
            void* mod=nullptr;void* fn=nullptr;deviceptr t=0,r=0;
            cuda_check(load(&mod,roots::memory::mixed_batch::ptx));
            try{
                cuda_check(get(&fn,mod,"mixed_table"));
                cuda_check(api.alloc(&t,1024*sizeof(descriptor)));
                cuda_check(api.alloc(&r,1024*sizeof(uint64_t)));
            }catch(...){
                if(t&&api.free_mem(t)!=0)std::abort();
                if(r&&api.free_mem(r)!=0)std::abort();
                if(unload(mod)!=0)std::abort();
                throw;
            }
            api.mixed_module=mod;api.mixed_kernel=fn;api.mixed_table=t;api.mixed_results=r;
        }
        try{
            out.descriptor_upload_bytes=table.size()*sizeof(descriptor);
            cuda_check(api.upload(api.mixed_table,table.data(),host_size(out.descriptor_upload_bytes)));
            if(result_count)cuda_check(api.upload(api.mixed_results,out.results.data(),result_count*sizeof(uint64_t)));
            out.setup_ms=ms(begin);
            const auto blocks=static_cast<unsigned>(std::min<uint64_t>((max_words+255)/256,
                std::max<uint64_t>(1,std::min<uint64_t>(128,2048/spans.size()))));
            out.blocks=blocks*static_cast<unsigned>(spans.size());
            auto t=api.mixed_table,r=api.mixed_results;void* args[]={&t,&r};
            begin=clock::now();
            cuda_check(launch(api.mixed_kernel,blocks,static_cast<unsigned>(spans.size()),1,256,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());
            if(result_count){
                out.scalar_readback_bytes=result_count*sizeof(uint64_t);
                cuda_check(api.download(out.results.data(),r,host_size(out.scalar_readback_bytes)));
            }
            out.execution_ms=ms(begin);out.launches=1;return out;
        }catch(...){if(sync()!=0)std::abort();throw;}
    }
    struct table_execution {
        linux_execution_router::native_result result{};
        bool descriptor_hit=false;
        bytes descriptor_upload_bytes=0,scalar_readback_bytes=0;
        unsigned blocks=0;
    };
    // Only called under Fabric's validated multi-allocation lock.
    // Never accept a raw pointer from the application or retain allocation refs.
    static table_execution fused_table(const std::vector<fabric::native_span>& spans,
            const std::vector<fabric::native_binding>& bindings,const linux_execution_router::request& req,
            cuda_allocation* bank=nullptr,bytes slot_offset=0,unsigned reg_mode=0){
        using router=linux_execution_router;
        if(spans.empty()||spans.size()>1024||spans.size()!=bindings.size()||!req.rounds||
           (req.op!=router::operation::affine_u32&&req.op!=router::operation::sum_u32)||
           (req.op==router::operation::sum_u32&&req.rounds!=1))
            throw std::invalid_argument("address table geometry");
        const bool write=req.op==router::operation::affine_u32;
        auto& api=*dynamic_cast<cuda_allocation&>(*spans.front().data).api_;
        if(bank){
            check_range(bank->n_,slot_offset,8);
            if(bank->api_.get()!=&api||slot_offset%8||(write?(reg_mode<1||reg_mode>2):reg_mode!=0))
                throw std::invalid_argument("register table binding");
        }else if(reg_mode)throw std::invalid_argument("missing register bank");
        std::vector<cuda_api::table_entry> descriptors;descriptors.reserve(spans.size());
        std::vector<std::array<uint64_t,2>> identities;identities.reserve(spans.size());
        uint64_t max_words=0,total=0;
        for(size_t i=0;i<spans.size();++i){
            const auto& s=spans[i];const auto& b=bindings[i];
            auto& a=dynamic_cast<cuda_allocation&>(*s.data);
            check_range(a.n_,s.offset,s.length);
            if(&a==bank||a.api_.get()!=&api||!s.length||s.offset%4||s.length%4||s.length/4>UINT32_MAX-262144ull||
               b.length!=s.length||b.base.offset!=s.offset||(write&&!b.writable)||
               s.length>8ull*1024*1024*1024-total)throw std::invalid_argument("address table span");
            total+=s.length;
            const auto words=static_cast<uint32_t>(s.length/4);
            descriptors.push_back({a.ptr_+s.offset,words,0});
            identities.push_back({b.base.registration_id,b.base.generation});
            max_words=std::max(max_words,uint64_t(words));
        }
        if(write){
            // Reject aliases before any mutation, including partial overlap.
            auto ordered=descriptors;
            std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.pointer<b.pointer;});
            for(size_t i=1;i<ordered.size();++i)
                if(ordered[i].pointer-ordered[i-1].pointer<uint64_t(ordered[i-1].words)*4)
                    throw std::invalid_argument("overlapping writable descriptors");
        }
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        cuda_api::scope scope(api);
        auto load=[&](void** m,const char* ptx){return api.load_module(m,ptx);};
        auto get=api.symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api.symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api.symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api.symbol<result(*)()>("cuCtxSynchronize");
        table_execution out;auto begin=clock::now();
        out.result.cache_hit=api.address_module!=nullptr;
        if(!api.address_module){
            void* mod=nullptr;void* affine=nullptr;void* sum=nullptr;void* reg_affine=nullptr;void* reg_add=nullptr;deviceptr table=0,scalar=0;
            cuda_check(load(&mod,roots::memory::address_batch::ptx));
            try{
                cuda_check(get(&affine,mod,"affine_table"));
                cuda_check(get(&sum,mod,"sum_table"));
                cuda_check(get(&reg_affine,mod,"affine_register"));
                cuda_check(get(&reg_add,mod,"add_register"));
                cuda_check(api.alloc(&table,1024*sizeof(cuda_api::table_entry)));
                cuda_check(api.alloc(&scalar,sizeof(uint64_t)));
            }catch(...){
                if(table&&api.free_mem(table)!=0)std::abort();
                if(scalar&&api.free_mem(scalar)!=0)std::abort();
                if(unload(mod)!=0)std::abort();
                throw;
            }
            api.address_module=mod;api.address_affine=affine;api.address_sum=sum;
            api.address_table=table;api.address_scalar=scalar;
            api.address_reg_affine=reg_affine;api.address_reg_add=reg_add;
        }
        try{
            out.descriptor_hit=api.address_cached==descriptors&&api.address_identities==identities;
            if(!out.descriptor_hit){
                // Invalidate before upload; a failed transfer cannot be reused.
                api.address_cached.clear();api.address_identities.clear();
                out.descriptor_upload_bytes=descriptors.size()*sizeof(cuda_api::table_entry);
                cuda_check(api.upload(api.address_table,descriptors.data(),host_size(out.descriptor_upload_bytes)));
                api.address_cached.swap(descriptors);api.address_identities.swap(identities);
            }
            out.result.setup_ms=ms(begin);
            // Balance occupancy against region count. All blocks stride over
            // their own region. Large uneven regions remain correct.
            const auto blocks=static_cast<unsigned>(std::min<uint64_t>((max_words+255)/256,
                std::max<uint64_t>(1,std::min<uint64_t>(128,2048/spans.size()))));
            out.blocks=blocks*static_cast<unsigned>(spans.size());
            auto table=api.address_table;auto scalar=bank?bank->ptr_+slot_offset:api.address_scalar;
            begin=clock::now();
            if(write&&bank){
                void* args[]={&table,&scalar,&reg_mode};
                cuda_check(launch(api.address_reg_affine,blocks,static_cast<unsigned>(spans.size()),1,256,1,1,0,nullptr,args,nullptr));
                cuda_check(sync());
            }else if(write){
                auto c=router::fused_coefficients(req);
                void* args[]={&table,&c.mul,&c.add};
                cuda_check(launch(api.address_affine,blocks,static_cast<unsigned>(spans.size()),1,256,1,1,0,nullptr,args,nullptr));
                cuda_check(sync());
            }else{
                const uint64_t zero=0;
                cuda_check(api.upload(scalar,&zero,sizeof(zero)));
                void* args[]={&table,&scalar};
                cuda_check(launch(api.address_sum,blocks,static_cast<unsigned>(spans.size()),1,256,1,1,0,nullptr,args,nullptr));
                cuda_check(sync());
                if(!bank){cuda_check(api.download(&out.result.scalar,scalar,sizeof(out.result.scalar)));
                    out.scalar_readback_bytes=sizeof(out.result.scalar);}
            }
            out.result.execution_ms=ms(begin);out.result.launches=1;return out;
        }catch(...){
            api.address_cached.clear();api.address_identities.clear();
            if(sync()!=0)std::abort();
            throw;
        }
    }
    double add_register(bytes dst,bytes lhs,bytes rhs){
        check_range(n_,dst,8);check_range(n_,lhs,8);check_range(n_,rhs,8);
        if(dst%8||lhs%8||rhs%8||dst==lhs||dst==rhs||!api_->address_reg_add)
            throw std::invalid_argument("register addition binding");
        cuda_api::scope scope(*api_);
        auto launch=api_->symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        auto d=ptr_+dst,a=ptr_+lhs,b=ptr_+rhs;void* args[]={&d,&a,&b};
        auto begin=std::chrono::steady_clock::now();
        try{
            cuda_check(launch(api_->address_reg_add,1,1,1,1,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());
            return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        }catch(...){if(sync()!=0)std::abort();throw;}
    }
    linux_execution_router::native_result fused(bytes off,bytes n,const linux_execution_router::request& req){
        using router=linux_execution_router;
        check_range(n_,off,n);
        if(off%4||n%4||!n||n/4>UINT32_MAX-262144ull||!req.rounds||
           (req.op!=router::operation::affine_u32&&req.op!=router::operation::sum_u32)||
           (req.op==router::operation::sum_u32&&req.rounds!=1))
            throw std::invalid_argument("fused kernel geometry");
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        cuda_api::scope s(*api_);
        auto load=[&](void** m,const char* ptx){return api_->load_module(m,ptx);};
        auto get=api_->symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api_->symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api_->symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        static const char ptx[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry affine_words(.param .u64 data,.param .u32 count,.param .u32 mul,.param .u32 add) {
    .reg .pred %p;
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1,[data];
    ld.param.u32 %r1,[count];
    ld.param.u32 %r6,[mul];
    ld.param.u32 %r7,[add];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x;
    mad.lo.u32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p,%r5,%r1;
    @%p bra AFFINE_DONE;
    mul.wide.u32 %rd2,%r5,4;
    add.u64 %rd3,%rd1,%rd2;
    ld.global.u32 %r8,[%rd3];
    mad.lo.u32 %r9,%r8,%r6,%r7;
    st.global.u32 [%rd3],%r9;
AFFINE_DONE:
    ret;
}
.visible .entry sum_words(.param .u64 data,.param .u32 count,.param .u64 output) {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .shared .align 8 .b8 scratch[2048];
    ld.param.u64 %rd1,[data];
    ld.param.u32 %r1,[count];
    ld.param.u64 %rd2,[output];
    mov.u32 %r2,%tid.x;
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x;
    mov.u32 %r5,%nctaid.x;
    mad.lo.u32 %r6,%r3,%r4,%r2;
    mul.lo.u32 %r7,%r5,%r4;
    mov.u64 %rd3,0;
SUM_LOOP:
    setp.ge.u32 %p0,%r6,%r1;
    @%p0 bra SUM_STORE;
    mul.wide.u32 %rd4,%r6,4;
    add.u64 %rd5,%rd1,%rd4;
    ld.global.u32 %r8,[%rd5];
    cvt.u64.u32 %rd6,%r8;
    add.u64 %rd3,%rd3,%rd6;
    add.u32 %r6,%r6,%r7;
    bra SUM_LOOP;
SUM_STORE:
    mov.u64 %rd7,scratch;
    mul.wide.u32 %rd8,%r2,8;
    add.u64 %rd9,%rd7,%rd8;
    st.shared.u64 [%rd9],%rd3;
    bar.sync 0;
    mov.u32 %r9,128;
SUM_REDUCE:
    setp.ge.u32 %p1,%r2,%r9;
    @%p1 bra SUM_BARRIER;
    mul.wide.u32 %rd10,%r9,8;
    add.u64 %rd11,%rd9,%rd10;
    ld.shared.u64 %rd4,[%rd11];
    ld.shared.u64 %rd5,[%rd9];
    add.u64 %rd6,%rd4,%rd5;
    st.shared.u64 [%rd9],%rd6;
SUM_BARRIER:
    bar.sync 0;
    shr.u32 %r9,%r9,1;
    setp.ne.u32 %p2,%r9,0;
    @%p2 bra SUM_REDUCE;
    setp.ne.u32 %p3,%r2,0;
    @%p3 bra SUM_DONE;
    ld.shared.u64 %rd4,[%rd9];
    atom.global.add.u64 %rd5,[%rd2],%rd4;
SUM_DONE:
    ret;
}
)PTX";
        auto begin=clock::now();
        router::native_result out;out.cache_hit=api_->fused_module!=nullptr;
        if(!out.cache_hit){
            void* module=nullptr;void* affine=nullptr;void* sum=nullptr;deviceptr scratch=0;
#ifdef ROOTS_EMBEDDED_CUBIN
            cuda_check(load(&module,roots::rfc_images::specialization_count?roots::rfc_images::affine_ptx:ptx));
#else
            cuda_check(load(&module,ptx));
#endif
            try{
                cuda_check(get(&affine,module,"affine_words"));
                cuda_check(get(&sum,module,"sum_words"));
                cuda_check(api_->alloc(&scratch,sizeof(uint64_t)));
            }catch(...){if(scratch&&api_->free_mem(scratch)!=0)std::abort();if(unload(module)!=0)std::abort();throw;}
            api_->fused_module=module;api_->affine_kernel=affine;api_->sum_kernel=sum;api_->scalar_scratch=scratch;
        }
        out.setup_ms=ms(begin);
        try{
            deviceptr address=ptr_+off;
            uint32_t count=static_cast<uint32_t>(n/4);
            begin=clock::now();
            if(req.op==router::operation::affine_u32){
                auto c=router::fused_coefficients(req);
                void* kernel=api_->affine_kernel;
#ifdef ROOTS_EMBEDDED_CUBIN
                if(const auto* name=roots::rfc_images::specialization(c.mul,c.add)){
                    auto found=api_->specialized_affine.find(name);
                    if(found==api_->specialized_affine.end()){
                        cuda_check(get(&kernel,api_->fused_module,name));
                        api_->specialized_affine.emplace(name,kernel);
                        std::cout<<"gpu_specialization="<<name<<'\n';
                    }else kernel=found->second;
                }
#endif
                void* args[]={&address,&count,&c.mul,&c.add};
                cuda_check(launch(kernel,static_cast<unsigned>((uint64_t(count)+255)/256),1,1,256,1,1,0,nullptr,args,nullptr));
                cuda_check(sync());
            }else{
                const uint64_t zero=0;
                cuda_check(api_->upload(api_->scalar_scratch,&zero,sizeof(zero)));
                auto scratch=api_->scalar_scratch;
                void* args[]={&address,&count,&scratch};
                auto blocks=static_cast<unsigned>(std::min<uint64_t>(1024,(uint64_t(count)+255)/256));
                cuda_check(launch(api_->sum_kernel,blocks,1,1,256,1,1,0,nullptr,args,nullptr));
                cuda_check(sync());
                cuda_check(api_->download(&out.scalar,scratch,sizeof(out.scalar)));
            }
            out.execution_ms=ms(begin);out.launches=1;return out;
        }catch(...){if(sync()!=0)std::abort();throw;}
    }

};
class cuda_provider final:public provider{
    std::shared_ptr<cuda_api> api_=std::make_shared<cuda_api>();
public:
    address_space space() const noexcept override{return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<cuda_allocation>(api_,n);}
};
}



