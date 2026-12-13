#pragma once
#include "native-cuda-provider.h"
#include "striped-storage.h"
namespace roots::memory {
// Ordinary aligned file IO -> bounded pinned host double buffer -> CUDA.
// Overlap CPU read/copy of chunk i+1 with device DMA of i, retire every
// submitted copy before publishing the destination or freeing staging.
class gguf_cuda_range_loader {
    static constexpr size_t chunk=8u<<20,pad=65536;
    std::shared_ptr<native_cuda_context> ctx_;
    striped::scratch aligned_{chunk+2*pad};
    void* pinned_[2]{};
    CUevent done_[2]{};
    CUstream stream_=nullptr;
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(int i=0;i<2;++i){if(done_[i])(void)cuEventDestroy(done_[i]);if(pinned_[i])(void)cuMemFreeHost(pinned_[i]);}
        if(stream_)(void)cuStreamDestroy(stream_);
    }
public:
    uint64_t physical_read=0,unbuffered=0,uploaded=0,requests=0;
    explicit gguf_cuda_range_loader(std::shared_ptr<native_cuda_context> c):ctx_(std::move(c)){
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"GGUF upload stream");
            for(int i=0;i<2;++i){
                native_cuda_check(cuMemAllocHost(&pinned_[i],chunk),"GGUF pinned staging");
                native_cuda_check(cuEventCreate(&done_[i],CU_EVENT_DISABLE_TIMING),"GGUF upload event");
            }
        }catch(...){cleanup();throw;}
    }
    ~gguf_cuda_range_loader(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    gguf_cuda_range_loader(const gguf_cuda_range_loader&)=delete;
    void load(fabric& mem,const address& dest,uint64_t length,striped::file& source,uint64_t offset,uint64_t file_size){
        check_range(file_size,offset,length);
        mem.with_allocation(dest,length,[&](allocation& owner,bytes base,bytes n){
            auto* gpu=dynamic_cast<native_cuda_buffer*>(&owner);
            if(!gpu||gpu->context()!=ctx_.get())throw std::invalid_argument("GGUF CUDA destination");
            native_cuda_context::scope scope(*ctx_);
            auto ptr=gpu->native_range(base,n);
            bool busy[2]{};
            try{
                for(uint64_t at=0;at<n;){
                    unsigned slot=unsigned((at/chunk)%2);size_t count=host_size(std::min<uint64_t>(chunk,n-at));
                    uint64_t begin=offset+at,end=begin+count,read_begin=begin,read_end=end;
#ifdef _WIN32
                    auto alignment=source.alignment();
                    if(alignment&&alignment<=pad){
                        auto lo=begin&~uint64_t(alignment-1);
                        auto hi=(end+alignment-1)&~uint64_t(alignment-1);
                        if(hi<=file_size){read_begin=lo;read_end=hi;}
                    }
#endif
                    auto actual=host_size(read_end-read_begin);
                    if(actual>chunk+2*pad)throw std::logic_error("GGUF staging extent");
                    if(source.read(read_begin,aligned_.data(),actual))unbuffered+=actual;
                    physical_read+=actual;++requests;
                    if(busy[slot])native_cuda_check(cuEventSynchronize(done_[slot]),"GGUF staging retirement");
                    std::memcpy(pinned_[slot],aligned_.data()+host_size(begin-read_begin),count);
                    native_cuda_check(cuMemcpyHtoDAsync(ptr+at,pinned_[slot],count,stream_),"GGUF asynchronous upload");
                    native_cuda_check(cuEventRecord(done_[slot],stream_),"GGUF upload record");
                    busy[slot]=true;uploaded+=count;at+=count;
                }
                native_cuda_check(cuStreamSynchronize(stream_),"GGUF upload completion");
            }catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
        });
    }
};
}
