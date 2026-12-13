#pragma once
#include "native-cuda-provider.h"
#include "tensor-cuda-ptx.h"
#include <map>
namespace roots::memory::compute::tensor {
// Only a trusted owner can bind symbolic IDs to Fabric allocations.
struct cuda_binding {uint64_t object;address base;bytes extent;bool writable=true;};
enum class cuda_route { interpreter, compiled, automatic };
struct cuda_stats {
    size_t instructions=0,passes=0,launches=0,interpreted=0,compiled=0,jit_misses=0,jit_hits=0;
    uint64_t work=0,metadata_bytes=0,payload_h2d=0,payload_d2h=0,logical_bytes=0;
    double wall_ms=0,kernel_ms=0,jit_ms=0;
};
class cuda_executor {
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    struct kernel {CUmodule module=nullptr;CUfunction function=nullptr;};
    std::shared_ptr<native_cuda_context> ctx_;
    CUstream stream_=nullptr;CUevent start_=nullptr,stop_=nullptr;
    CUmodule interpreter_=nullptr;CUfunction pointwise_=nullptr,sum_=nullptr;
    CUdeviceptr code_=0;
    std::map<std::string,kernel> cache_;
    std::map<std::string,unsigned> seen_;
    std::mutex mutex_;bool failed_=false;
    static constexpr size_t max_cache=32,max_jit_ops=64,max_seen=64;
    static constexpr uint64_t max_ordered_sum=65536;
    void cleanup() noexcept {
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(auto& e:cache_)if(e.second.module)(void)cuModuleUnload(e.second.module);
        if(interpreter_)(void)cuModuleUnload(interpreter_);
        if(code_)(void)cuMemFree(code_);
        if(start_)(void)cuEventDestroy(start_);
        if(stop_)(void)cuEventDestroy(stop_);
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    void init(){
        if(interpreter_)return;
        CUmodule m=nullptr;CUfunction point=nullptr,sum=nullptr;
        auto ptx=cuda_detail::interpreter_ptx();
        native_cuda_check(cuModuleLoadData(&m,ptx.c_str()),"load tensor interpreter PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&point,m,"pointwise"),"resolve tensor interpreter");
            native_cuda_check(cuModuleGetFunction(&sum,m,"sum_ordered"),"resolve ordered sum");
        }catch(...){(void)cuModuleUnload(m);throw;}
        interpreter_=m;pointwise_=point;sum_=sum;
    }
    CUfunction compiled_kernel(const std::string& ptx,cuda_stats& stats){
        auto found=cache_.find(ptx);
        if(found!=cache_.end()){++stats.jit_hits;return found->second.function;}
        if(cache_.size()>=max_cache)return nullptr;
        auto begin=clock::now();kernel k;
        native_cuda_check(cuModuleLoadData(&k.module,ptx.c_str()),"load specialized tensor PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&k.function,k.module,"pointwise"),"resolve specialized tensor kernel");
            cache_.emplace(ptx,k);
        }catch(...){(void)cuModuleUnload(k.module);throw;}
        ++stats.jit_misses;stats.jit_ms+=ms(begin);return k.function;
    }
public:
    explicit cuda_executor(std::shared_ptr<native_cuda_context> ctx):ctx_(std::move(ctx)){
        if(!ctx_)throw std::invalid_argument("tensor CUDA context");
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"tensor stream");
            native_cuda_check(cuEventCreate(&start_,0),"tensor start event");
            native_cuda_check(cuEventCreate(&stop_,0),"tensor stop event");
            native_cuda_check(cuMemAlloc(&code_,max_instructions*sizeof(cuda_detail::encoded)),"tensor instruction storage");
        }catch(...){cleanup();throw;}
    }
    ~cuda_executor(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    cuda_executor(const cuda_executor&)=delete;cuda_executor& operator=(const cuda_executor&)=delete;
    cuda_stats execute(fabric& f,const program& p,const std::vector<cuda_binding>& bindings,
                       cuda_route route=cuda_route::automatic,bool fuse=true){
        const auto begin=clock::now();
        const auto plan=compile(p,fuse);
        if(route!=cuda_route::interpreter&&route!=cuda_route::compiled&&route!=cuda_route::automatic)
            throw std::invalid_argument("tensor CUDA route");
        if(bindings.empty()||bindings.size()>max_registers)throw std::invalid_argument("tensor CUDA binding count");
        std::vector<bool> writes(p.registers.size(),false);
        std::vector<cuda_detail::encoded> encoded;encoded.reserve(p.code.size());
        for(const auto& i:p.code){
            writes[i.dst]=true;encoded.push_back(cuda_detail::encode(i));
            if(i.code==op::sum&&reg(p,i.a).elements()>max_ordered_sum)
                throw std::invalid_argument("ordered CUDA sum limit; parallel reduction not yet supported");
        }
        for(size_t i=0;i<bindings.size();++i){
            const auto& b=bindings[i];
            if(!b.object||!b.extent||b.base.offset%4||b.extent%4||b.base.space!=address_space::device_memory||
               b.extent>UINT64_MAX-b.base.offset)throw std::invalid_argument("invalid CUDA binding");
            for(size_t j=0;j<i;++j){
                const auto& a=bindings[j];
                // Require one logical ID per physical registration, even for disjoint ranges.
                if(a.object==b.object||a.base.registration_id==b.base.registration_id)
                    throw std::invalid_argument("duplicate CUDA object registration");
            }
        }
        std::vector<fabric::native_binding> native;native.reserve(p.registers.size());
        for(size_t i=0;i<p.registers.size();++i){
            const auto& v=p.registers[i];const cuda_binding* b=nullptr;
            for(const auto& candidate:bindings)if(candidate.object==v.address.object){b=&candidate;break;}
            if(!b||v.address.offset>b->extent||v.address.bytes>b->extent-v.address.offset||(writes[i]&&!b->writable))
                throw std::invalid_argument("CUDA tensor outside authorized binding");
            native.push_back({fabric::offset(b->base,v.address.offset),v.address.bytes,writes[i]});
        }
        cuda_stats out;out.instructions=p.code.size();out.passes=plan.passes.size();out.work=plan.work;
        f.with_allocations(native,[&](const std::vector<fabric::native_span>& spans){
            std::vector<CUdeviceptr> ptr;ptr.reserve(spans.size());
            for(const auto& s:spans){
                auto* b=dynamic_cast<native_cuda_buffer*>(s.data);
                if(!b||b->context()!=ctx_.get())throw std::invalid_argument("CUDA tensor provider/context");
                ptr.push_back(b->native_range(s.offset,s.length));
            }
            // Lock order matches the existing fabric native engine (fabric then engine).
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("CUDA tensor executor failed");
            native_cuda_context::scope scope(*ctx_);
            init();
            std::vector<CUfunction> kernels; kernels.reserve(plan.passes.size());
            bool need_metadata=false;
            // All JIT and selection completes before any destination write.
            for(auto pass:plan.passes){
                const auto& i=p.code[pass.first];CUfunction fn=nullptr;
                if(i.code==op::sum){kernels.push_back(sum_);continue;}
                if(i.code==op::copy&&pass.count==1){kernels.push_back(nullptr);continue;}
                if(route!=cuda_route::interpreter&&pass.count<=max_jit_ops){
                    auto source=cuda_detail::compiled_ptx(encoded,pass.first,pass.count);
                    bool hot=route==cuda_route::compiled||cache_.count(source)>0;
                    if(!hot){
                        auto seen=seen_.find(source);
                        if(seen!=seen_.end()){hot=true;}
                        else if(seen_.size()<max_seen)seen_.emplace(source,1);
                    }
                    if(hot)fn=compiled_kernel(source,out);
                }
                if(!fn&&route==cuda_route::compiled)
                    throw std::invalid_argument("compiled CUDA pass exceeds JIT/cache limit");
                if(fn)++out.compiled;else{fn=pointwise_;++out.interpreted;need_metadata=true;}
                kernels.push_back(fn);
            }
            if(need_metadata){
                out.metadata_bytes=encoded.size()*sizeof(encoded[0]);
                native_cuda_check(cuMemcpyHtoD(code_,encoded.data(),host_size(out.metadata_bytes)),"upload tensor instructions");
            }
            try{
                native_cuda_check(cuEventRecord(start_,stream_),"tensor start");
                for(size_t j=0;j<plan.passes.size();++j){
                    auto pass=plan.passes[j];const auto& i=p.code[pass.first];
                    auto d=ptr[i.dst];CUdeviceptr a=i.a==none?0:ptr[i.a],b=i.b==none?0:ptr[i.b];
                    auto n=static_cast<uint32_t>(reg(p,i.dst).elements());
                    if(i.code==op::sum){
                        n=static_cast<uint32_t>(reg(p,i.a).elements());
                        void* args[]={&d,&a,&n};
                        native_cuda_check(cuLaunchKernel(sum_,1,1,1,1,1,1,0,stream_,args,nullptr),"ordered tensor sum");
                        ++out.launches;out.logical_bytes+=uint64_t(n)*4+4;continue;
                    }
                    if(i.code==op::copy&&pass.count==1){
                        if(d!=a){
                            native_cuda_check(cuMemcpyDtoDAsync(d,a,host_size(uint64_t(n)*4),stream_),"resident tensor copy");
                            out.logical_bytes+=uint64_t(n)*8;
                        }
                        continue;
                    }
                    auto code=code_+pass.first*sizeof(encoded[0]);
                    auto count=static_cast<uint32_t>(pass.count);
                    void* args[]={&d,&a,&b,&n,&code,&count};
                    unsigned blocks=static_cast<unsigned>((uint64_t(n)+255)/256);
                    if(blocks>4096)blocks=4096;
                    native_cuda_check(cuLaunchKernel(kernels[j],blocks,1,1,256,1,1,0,stream_,args,nullptr),"resident tensor pointwise");
                    ++out.launches;out.logical_bytes+=uint64_t(n)*4*(1+(a!=0)+(b!=0));
                }
                native_cuda_check(cuEventRecord(stop_,stream_),"tensor stop");
                native_cuda_check(cuEventSynchronize(stop_),"tensor completion");
                float elapsed=0;native_cuda_check(cuEventElapsedTime(&elapsed,start_,stop_),"tensor elapsed");
                out.kernel_ms=elapsed;
            }catch(...){
                failed_=true;
                if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
                throw;
            }
        });
        out.wall_ms=ms(begin);return out;
    }
};
}
