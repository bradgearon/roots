#pragma once
// Optional native NVIDIA driver provider. No Vulkan, CUDA runtime, nvcc,
// or cuBLAS dependency. Logical addresses remain owned by fabric.
#include "tiered-residency.h"
#include "fabric-assembly.h"
#include "resident-batch-plan.h"
#include <cuda.h>
#include <cstdlib>

namespace roots::memory {
inline void native_cuda_check(CUresult status,const char* action){
    if(status==CUDA_SUCCESS)return;
    const char* name=nullptr;cuGetErrorName(status,&name);
    throw std::runtime_error(std::string(action)+": "+(name?name:std::to_string(int(status))));
}
// The synchronous driver HtoD API can return after pageable staging,
// before the DMA reaches its destination. A nonblocking compute stream
// does not implicitly wait on the default stream. Retire the actual copy
// before the synchronous Fabric provider publishes the range.
// Caller holds the relevant context and allocation lifetime.
inline void native_cuda_upload_retired(CUdeviceptr dst,const void* src,size_t n){
    if(!n)return;
    auto status=cuMemcpyHtoD(dst,src,n);
    auto retired=cuStreamSynchronize(nullptr);
    // As with native execution, never release an allocation if retirement
    // cannot be established. Do not replay a possibly partial write.
    if(retired!=CUDA_SUCCESS)std::abort();
    native_cuda_check(status,"device upload");
}
// Share one retained primary context with all owned buffers and streams.
// Preserve whatever context the calling thread previously had.
class native_cuda_context {
    CUdevice device_{};
    CUcontext ctx_=nullptr;
public:
    explicit native_cuda_context(int ordinal=0){
        native_cuda_check(cuInit(0),"cuInit");
        native_cuda_check(cuDeviceGet(&device_,ordinal),"cuDeviceGet");
        native_cuda_check(cuDevicePrimaryCtxRetain(&ctx_,device_),"retain primary context");
    }
    ~native_cuda_context(){if(ctx_)(void)cuDevicePrimaryCtxRelease(device_);}
    native_cuda_context(const native_cuda_context&)=delete;
    native_cuda_context& operator=(const native_cuda_context&)=delete;
    struct scope {
        explicit scope(const native_cuda_context& c){native_cuda_check(cuCtxPushCurrent(c.ctx_),"push CUDA context");}
        ~scope(){CUcontext old=nullptr;if(cuCtxPopCurrent(&old)!=CUDA_SUCCESS)std::abort();}
        scope(const scope&)=delete;
        scope& operator=(const scope&)=delete;
    };
};
class native_cuda_ram final:public allocation {
    std::shared_ptr<native_cuda_context> ctx_;
    void* ptr_=nullptr;bytes length_;
public:
    native_cuda_ram(std::shared_ptr<native_cuda_context> c,bytes n):ctx_(std::move(c)),length_(n){
        if(!ctx_||!n)throw std::invalid_argument("pinned RAM allocation");
        native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemAllocHost(&ptr_,host_size(n)),"pinned host allocate");
    }
    ~native_cuda_ram()override{
        try{native_cuda_context::scope scope(*ctx_);if(ptr_)(void)cuMemFreeHost(ptr_);}catch(...){std::abort();}
    }
    native_cuda_context* context()const noexcept{return ctx_.get();}
    void* mapped_write(bytes o,bytes n)override{check_range(length_,o,n);return static_cast<unsigned char*>(ptr_)+host_size(o);}
    // Do not opt into unbuffered disk I/O on CUDA-pinned pages.
    void read(bytes o,void* p,size_t n)override{if(n)std::memcpy(p,mapped_write(o,n),n);}
    void write(bytes o,const void* p,size_t n)override{if(n)std::memcpy(mapped_write(o,n),p,n);}
};
class native_cuda_buffer final:public allocation {
    std::shared_ptr<native_cuda_context> ctx_;
    CUdeviceptr ptr_=0;bytes length_;
public:
    native_cuda_buffer(std::shared_ptr<native_cuda_context> c,bytes n):ctx_(std::move(c)),length_(n){
        if(!ctx_||!n)throw std::invalid_argument("CUDA allocation");
        native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemAlloc(&ptr_,host_size(n)),"device allocate");
    }
    ~native_cuda_buffer()override{
        try{native_cuda_context::scope scope(*ctx_);if(ptr_)(void)cuMemFree(ptr_);}catch(...){std::abort();}
    }
    native_cuda_context* context()const noexcept{return ctx_.get();}
    // Trusted adapter only, inside a fabric callback.
    CUdeviceptr native_range(bytes o,bytes n)const{check_range(length_,o,n);return ptr_+o;}
    void read(bytes o,void* p,size_t n)override{
        if(!n)return;native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemcpyDtoH(p,native_range(o,n),n),"device read");
    }
    void write(bytes o,const void* p,size_t n)override{
        if(!n)return;native_cuda_context::scope scope(*ctx_);
        native_cuda_upload_retired(native_range(o,n),p,n);
    }
};
class native_cuda_provider final:public provider {
    std::shared_ptr<native_cuda_context> ctx_;bool host_;
public:
    native_cuda_provider(std::shared_ptr<native_cuda_context> c,bool host):ctx_(std::move(c)),host_(host){
        if(!ctx_)throw std::invalid_argument("native CUDA provider context");
    }
    address_space space()const noexcept override{return host_?address_space::system_memory:address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n)override{
        if(host_)return std::make_unique<native_cuda_ram>(ctx_,n);
        return std::make_unique<native_cuda_buffer>(ctx_,n);
    }
};
// Dedicated nonblocking transfer stream, persistent event and cached PTX
// execution module. Every public operation drains before returning to the
// current synchronous fabric owner. Separate streams are a prerequisite
// for overlap, not evidence of overlap with this owner queue.
class native_cuda_resident_session;
class native_cuda_engine {
public:
    struct metrics {bytes promoted=0,transfers=0,kernels=0;double transfer_ms=0,compute_ms=0;};
private:
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    std::shared_ptr<native_cuda_context> ctx_;
    CUstream transfer_=nullptr,compute_=nullptr;
    CUevent ready_=nullptr;
    CUmodule module_=nullptr;
    CUfunction sum_=nullptr;
    CUdeviceptr scalar_=0;
    mutable std::mutex mutex_;
    metrics m_{};
    bool failed_=false;
    void cleanup()noexcept{
        if(compute_)(void)cuStreamSynchronize(compute_);
        if(transfer_)(void)cuStreamSynchronize(transfer_);
        if(scalar_)(void)cuMemFree(scalar_);
        if(module_)(void)cuModuleUnload(module_);
        if(ready_)(void)cuEventDestroy(ready_);
        if(compute_)(void)cuStreamDestroy(compute_);
        if(transfer_)(void)cuStreamDestroy(transfer_);
    }
    void fail(CUstream stream)noexcept{
        failed_=true;
        // If the driver cannot establish retirement, fail closed rather
        // than permit the owner to release buffers that may still be live.
        if(cuStreamSynchronize(stream)!=CUDA_SUCCESS)std::abort();
    }
    void init_sum(){
        if(sum_)return;
        static const char ptx[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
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
LOOP:
    setp.ge.u32 %p0,%r6,%r1;
    @%p0 bra STORE;
    mul.wide.u32 %rd4,%r6,4;
    add.u64 %rd5,%rd1,%rd4;
    ld.global.u32 %r8,[%rd5];
    cvt.u64.u32 %rd6,%r8;
    add.u64 %rd3,%rd3,%rd6;
    add.u32 %r6,%r6,%r7;
    bra LOOP;
STORE:
    mov.u64 %rd7,scratch;
    mul.wide.u32 %rd8,%r2,8;
    add.u64 %rd9,%rd7,%rd8;
    st.shared.u64 [%rd9],%rd3;
    bar.sync 0;
    mov.u32 %r9,128;
REDUCE:
    setp.ge.u32 %p1,%r2,%r9;
    @%p1 bra BARRIER;
    add.u32 %r10,%r2,%r9;
    mul.wide.u32 %rd10,%r10,8;
    add.u64 %rd11,%rd7,%rd10;
    ld.shared.u64 %rd5,[%rd9];
    ld.shared.u64 %rd6,[%rd11];
    add.u64 %rd5,%rd5,%rd6;
    st.shared.u64 [%rd9],%rd5;
BARRIER:
    bar.sync 0;
    shr.u32 %r9,%r9,1;
    setp.ne.u32 %p2,%r9,0;
    @%p2 bra REDUCE;
    setp.ne.u32 %p3,%r2,0;
    @%p3 bra DONE;
    ld.shared.u64 %rd5,[%rd9];
    atom.global.add.u64 %rd6,[%rd2],%rd5;
DONE:
    ret;
}
)PTX";
        CUmodule module=nullptr;CUfunction kernel=nullptr;CUdeviceptr scalar=0;
        native_cuda_check(cuModuleLoadData(&module,ptx),"load sum PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&kernel,module,"sum_words"),"resolve sum kernel");
            native_cuda_check(cuMemAlloc(&scalar,sizeof(uint64_t)),"allocate scalar");
        }catch(...){if(scalar)(void)cuMemFree(scalar);(void)cuModuleUnload(module);throw;}
        module_=module;sum_=kernel;scalar_=scalar;
    }
public:
    explicit native_cuda_engine(std::shared_ptr<native_cuda_context> c):ctx_(std::move(c)){
        if(!ctx_)throw std::invalid_argument("native CUDA engine");
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&transfer_,CU_STREAM_NON_BLOCKING),"transfer stream");
            native_cuda_check(cuStreamCreate(&compute_,CU_STREAM_NON_BLOCKING),"compute stream");
            native_cuda_check(cuEventCreate(&ready_,CU_EVENT_DISABLE_TIMING),"transfer event");
        }catch(...){cleanup();throw;}
    }
    ~native_cuda_engine(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    native_cuda_engine(const native_cuda_engine&)=delete;
    native_cuda_engine& operator=(const native_cuda_engine&)=delete;
    metrics stats()const{std::lock_guard<std::mutex> lock(mutex_);return m_;}
    transfer_result promote(fabric& f,const address& src,const address& dst,bytes n){
        if(src.space!=address_space::system_memory||dst.space!=address_space::device_memory)
            throw std::invalid_argument("native CUDA promotion route");
        f.with_pair(src,dst,n,[&](allocation& a,bytes so,allocation& b,bytes to,bytes length){
            auto* host=dynamic_cast<native_cuda_ram*>(&a);auto* gpu=dynamic_cast<native_cuda_buffer*>(&b);
            if(!host||!gpu||host->context()!=ctx_.get()||gpu->context()!=ctx_.get())
                throw std::invalid_argument("native CUDA promotion providers");
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("native CUDA engine failed");
            native_cuda_context::scope scope(*ctx_);
            auto begin=clock::now();
            try{
                native_cuda_check(cuMemcpyHtoDAsync(gpu->native_range(to,length),host->mapped_write(so,length),
                    host_size(length),transfer_),"native RAM-to-device copy");
                native_cuda_check(cuEventRecord(ready_,transfer_),"record transfer retirement");
                native_cuda_check(cuEventSynchronize(ready_),"retire transfer");
                m_.promoted+=length;++m_.transfers;m_.transfer_ms+=ms(begin);
            }catch(...){fail(transfer_);throw;}
        });
        return {n,true};
    }
    struct pipeline_result {
        std::vector<uint64_t> sums;
        bytes promoted=0,kernels=0,cache_hits=0;
        double wall_ms=0,copy_ms=0,compute_ms=0,overlap_ms=0,readback_ms=0,plan_ms=0,predicted_ms=0;
    };
    // Batch owns every source and reusable GPU slot until both streams retire.
    // No fabric address or native pointer escapes. Control and pipeline use
    // identical slots, bytes and kernels; only the cross-stream dependency
    // changes. CUDA event intervals describe the GPU timeline, not counters
    // of physical copy-engine occupancy.
    pipeline_result pipeline_sum_u32(fabric& f,const std::vector<address>& sources,
            const std::vector<address>& slots,bytes n,unsigned rounds,bool overlap,bool retain=false,
            std::optional<resident_batch_cost> cost=std::nullopt){
        return pipeline_sum_impl(f,sources,slots,n,rounds,overlap,retain,cost,nullptr);
    }
private:
    friend class native_cuda_resident_session;
    // Only the exclusive session can supply prior slot identities. Public
    // callers cannot assert that an arbitrary GPU allocation is a cache hit.
    pipeline_result pipeline_sum_impl(fabric& f,const std::vector<address>& sources,
            const std::vector<address>& slots,bytes n,unsigned rounds,bool overlap,bool retain,
            std::optional<resident_batch_cost> cost,
            std::vector<std::optional<address>>* warm_slots){
        if(sources.empty()||sources.size()>128||slots.empty()||slots.size()>8||
           !n||n%4||n/4>UINT32_MAX-262144ull||!rounds||rounds>64)
            throw std::invalid_argument("native pipeline geometry");
        std::vector<fabric::native_binding> bindings;
        for(const auto& a:sources){
            if(a.space!=address_space::system_memory||a.offset%4)throw std::invalid_argument("pipeline source");
            bindings.push_back({a,n,false});
        }
        for(size_t i=0;i<slots.size();++i){
            const auto& a=slots[i];
            if(a.space!=address_space::device_memory||a.offset%4)throw std::invalid_argument("pipeline slot");
            for(size_t j=0;j<i;++j)if(a.registration_id==slots[j].registration_id)
                throw std::invalid_argument("pipeline requires distinct slot allocations");
            bindings.push_back({a,n,true});
        }
        if(cost&&!overlap)throw std::invalid_argument("timed scheduling requires overlap");
        const auto plan_start=clock::now();
        if(warm_slots&&(warm_slots->size()!=slots.size()||!overlap||!retain||cost))
            throw std::invalid_argument("warm session policy");
        std::optional<warm_resident_batch> warm;
        if(warm_slots)warm=plan_warm_resident_batch(sources,*warm_slots);
        const auto plan=warm?warm->steps:cost?plan_resident_batch_timed(sources,slots.size(),*cost):
            plan_resident_batch(sources,slots.size(),retain);
        pipeline_result out;out.plan_ms=ms(plan_start);
        if(cost)out.predicted_ms=estimate_resident_batch(sources,slots.size(),plan,*cost).wall_ms;
        out.sums.resize(sources.size());
        f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
            std::vector<const void*> hosts;
            std::vector<CUdeviceptr> gpus;
            for(size_t i=0;i<sources.size();++i){
                auto* a=dynamic_cast<native_cuda_ram*>(spans[i].data);
                if(!a||a->context()!=ctx_.get())throw std::invalid_argument("pipeline pinned source provider");
                hosts.push_back(a->mapped_write(spans[i].offset,n));
            }
            for(size_t i=0;i<slots.size();++i){
                const auto& span=spans[sources.size()+i];
                auto* a=dynamic_cast<native_cuda_buffer*>(span.data);
                if(!a||a->context()!=ctx_.get())throw std::invalid_argument("pipeline device provider");
                gpus.push_back(a->native_range(span.offset,n));
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("native CUDA engine failed");
            native_cuda_context::scope scope(*ctx_);
            init_sum();
            struct events{CUevent copy_begin=nullptr,copy_end=nullptr,compute_begin=nullptr,compute_end=nullptr;};
            std::vector<events> timeline(sources.size());
            CUevent origin=nullptr;CUdeviceptr results=0;
            auto cleanup=[&]{
                for(auto& e:timeline){
                    if(e.copy_begin)(void)cuEventDestroy(e.copy_begin);
                    if(e.copy_end)(void)cuEventDestroy(e.copy_end);
                    if(e.compute_begin)(void)cuEventDestroy(e.compute_begin);
                    if(e.compute_end)(void)cuEventDestroy(e.compute_end);
                }
                if(origin)(void)cuEventDestroy(origin);
                if(results)(void)cuMemFree(results);
            };
            try{
                native_cuda_check(cuMemAlloc(&results,out.sums.size()*sizeof(uint64_t)),"pipeline results");
                native_cuda_check(cuEventCreate(&origin,0),"pipeline origin");
                for(size_t i=0;i<timeline.size();++i){
                    auto& e=timeline[i];
                    if(plan[i].copy){
                        native_cuda_check(cuEventCreate(&e.copy_begin,0),"copy begin");
                        native_cuda_check(cuEventCreate(&e.copy_end,0),"copy end");
                    }
                    native_cuda_check(cuEventCreate(&e.compute_begin,0),"compute begin");
                    native_cuda_check(cuEventCreate(&e.compute_end,0),"compute end");
                }
                const auto begin=clock::now();
                native_cuda_check(cuEventRecord(origin,transfer_),"pipeline origin record");
                native_cuda_check(cuStreamWaitEvent(compute_,origin,0),"pipeline origin wait");
                uint32_t count=static_cast<uint32_t>(n/4);
                const auto blocks=static_cast<unsigned>(std::min<uint64_t>(1024,(uint64_t(count)+255)/256));
                for(size_t i=0;i<sources.size();++i){
                    auto& e=timeline[i];const auto& step=plan[i];auto ptr=gpus[step.slot];
                    if(step.copy){
                        // Recycle only after the last consumer of this exact
                        // slot, including previous cache hits. For the serial
                        // control wait on the immediately preceding consumer.
                        const size_t previous=overlap?step.previous_consumer:(i?i-1:resident_batch_none);
                        if(previous!=resident_batch_none)native_cuda_check(cuStreamWaitEvent(transfer_,timeline[previous].compute_end,0),"slot retirement");
                        native_cuda_check(cuEventRecord(e.copy_begin,transfer_),"copy begin record");
                        native_cuda_check(cuMemcpyHtoDAsync(ptr,hosts[i],host_size(n),transfer_),"pipeline native copy");
                        native_cuda_check(cuEventRecord(e.copy_end,transfer_),"copy end record");
                        native_cuda_check(cuStreamWaitEvent(compute_,e.copy_end,0),"wait on region publication");
                        out.promoted+=n;
                    }else{
                        // Earlier consumer on the same ordered compute
                        // stream already waited on the producer. A later
                        // overwrite must wait for this consumer as well.
                        ++out.cache_hits;
                    }
                    native_cuda_check(cuEventRecord(e.compute_begin,compute_),"compute begin record");
                    auto dst=results+i*sizeof(uint64_t);
                    native_cuda_check(cuMemsetD8Async(dst,0,sizeof(uint64_t),compute_),"clear result");
                    void* args[]={&ptr,&count,&dst};
                    for(unsigned r=0;r<rounds;++r)
                        native_cuda_check(cuLaunchKernel(sum_,blocks,1,1,256,1,1,0,compute_,args,nullptr),"pipeline sum");
                    native_cuda_check(cuEventRecord(e.compute_end,compute_),"compute end record");
                }
                native_cuda_check(cuStreamSynchronize(transfer_),"pipeline transfer drain");
                native_cuda_check(cuStreamSynchronize(compute_),"pipeline compute drain");
                out.wall_ms=ms(begin);
                auto stamp=[&](CUevent event){
                    float value=0;native_cuda_check(cuEventElapsedTime(&value,origin,event),"pipeline timestamp");
                    return double(value);
                };
                struct interval{double start,end;};
                std::vector<interval> copies,computes;
                for(const auto& e:timeline){
                    if(e.copy_begin){
                        copies.push_back({stamp(e.copy_begin),stamp(e.copy_end)});
                        out.copy_ms+=std::max(0.0,copies.back().end-copies.back().start);
                    }
                    computes.push_back({stamp(e.compute_begin),stamp(e.compute_end)});
                    out.compute_ms+=std::max(0.0,computes.back().end-computes.back().start);
                }
                // Intersect two ordered interval lists; no double counting.
                size_t a=0,b=0;
                while(a<copies.size()&&b<computes.size()){
                    out.overlap_ms+=std::max(0.0,std::min(copies[a].end,computes[b].end)-
                        std::max(copies[a].start,computes[b].start));
                    if(copies[a].end<=computes[b].end)++a;else ++b;
                }
                auto read_start=clock::now();
                native_cuda_check(cuMemcpyDtoH(out.sums.data(),results,out.sums.size()*sizeof(uint64_t)),"pipeline scalar results");
                out.readback_ms=ms(read_start);
                out.kernels=bytes(rounds)*sources.size();
            }catch(...){
                // All waits refer to events already recorded by a producer.
                // Do not free a slot or result if retirement cannot be proven.
                fail(transfer_);fail(compute_);cleanup();throw;
            }
            cleanup();
        });
        if(warm_slots)*warm_slots=std::move(warm->final_slots);
        return out;
    }
public:
    // Example of address-based execution: read-only reduction directly
    // on VRAM. Only an eight-byte result comes back, not the weight region.
    uint64_t sum_u32(fabric& f,const address& src,bytes n){
        if(src.space!=address_space::device_memory||src.offset%4||n%4||!n||n/4>UINT32_MAX-262144ull)
            throw std::invalid_argument("native sum geometry");
        uint64_t result=0;
        f.with_allocation(src,n,[&](allocation& a,bytes o,bytes length){
            auto* gpu=dynamic_cast<native_cuda_buffer*>(&a);
            if(!gpu||gpu->context()!=ctx_.get())throw std::invalid_argument("native sum provider");
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("native CUDA engine failed");
            native_cuda_context::scope scope(*ctx_);
            init_sum();
            auto ptr=gpu->native_range(o,length);uint32_t count=static_cast<uint32_t>(length/4);
            void* args[]={&ptr,&count,&scalar_};
            auto blocks=static_cast<unsigned>(std::min<uint64_t>(1024,(uint64_t(count)+255)/256));
            auto start=clock::now();
            try{
                native_cuda_check(cuMemsetD8Async(scalar_,0,sizeof(uint64_t),compute_),"zero reduction");
                native_cuda_check(cuLaunchKernel(sum_,blocks,1,1,256,1,1,0,compute_,args,nullptr),"native sum dispatch");
                native_cuda_check(cuStreamSynchronize(compute_),"retire native sum");
                native_cuda_check(cuMemcpyDtoH(&result,scalar_,sizeof(result)),"read scalar");
                ++m_.kernels;m_.compute_ms+=ms(start);
            }catch(...){fail(compute_);throw;}
        });
        return result;
    }
};
}
