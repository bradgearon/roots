#pragma once
#include "native-cuda-provider.h"
#include "tensor-aot-loader.h"
#include "tensor-position-ptx.h"
namespace roots::memory::compute::tensor {
struct position_slice {address dest;uint64_t offset,bytes;};
class resident_position_ops {
    struct descriptor{CUdeviceptr dest;uint64_t offset;uint32_t words,pad;};
    static_assert(sizeof(descriptor)==24);
    std::shared_ptr<native_cuda_context> ctx_;
    tensor_module_loader loader_;
    CUstream stream_=nullptr;CUmodule module_=nullptr;CUfunction fn_=nullptr;
    CUdeviceptr descriptors_=0;
    std::vector<descriptor> cached_;
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        if(descriptors_)(void)cuMemFree(descriptors_);
        if(module_)(void)cuModuleUnload(module_);
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    CUdeviceptr pointer(const fabric::native_span& s){
        auto* b=dynamic_cast<native_cuda_buffer*>(s.data);
        if(!b||b->context()!=ctx_.get())throw std::invalid_argument("position CUDA context");
        return b->native_range(s.offset,s.length);
    }
public:
    uint64_t metadata_bytes=0,launches=0,aot_loads=0,ptx_loads=0;
    explicit resident_position_ops(std::shared_ptr<native_cuda_context> ctx):ctx_(std::move(ctx)){
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"position stream");
            native_cuda_check(cuMemAlloc(&descriptors_,1024*sizeof(descriptor)),"position descriptors");
            loader_.load(&module_,cuda_detail::position_gather_ptx);
            native_cuda_check(cuModuleGetFunction(&fn_,module_,"position_gather"),"position kernel");
            aot_loads=loader_.aot_loads;ptx_loads=loader_.ptx_loads;
        }catch(...){cleanup();throw;}
    }
    ~resident_position_ops(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    resident_position_ops(const resident_position_ops&)=delete;
    void apply(fabric& f,const address& table,uint64_t bytes,uint32_t capacity,uint32_t pos,const std::vector<position_slice>& slices){
        if(!capacity||pos>=capacity||slices.empty()||slices.size()>1024)throw std::invalid_argument("position extent");
        std::vector<fabric::native_binding> ranges{{table,bytes,false}};uint32_t max_words=0;
        for(auto s:slices){
            if(!s.bytes||s.bytes%4||s.offset%4||s.offset>bytes||s.bytes>(bytes-s.offset)/capacity||s.bytes/4>UINT32_MAX)
                throw std::invalid_argument("position slice extent");
            ranges.push_back({s.dest,s.bytes,true});max_words=std::max(max_words,uint32_t(s.bytes/4));
        }
        f.with_allocations(ranges,[&](const std::vector<fabric::native_span>& spans){
            native_cuda_context::scope scope(*ctx_);
            auto source=pointer(spans[0]);std::vector<descriptor> desc;desc.reserve(slices.size());
            auto overlap=[](CUdeviceptr a,uint64_t n,CUdeviceptr b,uint64_t m){return a<=b?b-a<n:a-b<m;};
            for(size_t i=0;i<slices.size();++i){
                auto s=slices[i];auto dest=pointer(spans[i+1]);
                if(overlap(source,bytes,dest,s.bytes))throw std::invalid_argument("position table alias");
                for(auto prev:desc)if(overlap(prev.dest,uint64_t(prev.words)*4,dest,s.bytes))throw std::invalid_argument("position output alias");
                desc.push_back({dest,s.offset,uint32_t(s.bytes/4),0});
            }
            if(cached_.size()!=desc.size()||std::memcmp(cached_.data(),desc.data(),desc.size()*sizeof(descriptor))!=0){
                native_cuda_upload_retired(descriptors_,desc.data(),desc.size()*sizeof(descriptor));
                metadata_bytes+=desc.size()*sizeof(descriptor);cached_=std::move(desc);
            }
            void* args[]={&source,&descriptors_,&pos};
            try{
                native_cuda_check(cuLaunchKernel(fn_,(max_words+255)/256,unsigned(slices.size()),1,256,1,1,0,stream_,args,nullptr),"position gather");
                native_cuda_check(cuStreamSynchronize(stream_),"position gather retire");
            }catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
            ++launches;
        });
    }
};
}
