#pragma once
#include "native-cuda-provider.h"
#include "tensor-aot-loader.h"
#include "tensor-token-ptx.h"
#include <map>
namespace roots::memory::compute::tensor {
struct embedding_slice {address dest;uint32_t first,count;float scale;};
struct logit_slice {address source;uint32_t count;};
struct greedy_result {float logit;uint32_t token,bad,pad;};
class resident_token_ops {
    struct module {CUmodule handle=nullptr;CUfunction first=nullptr,second=nullptr;};
    struct gather_desc {CUdeviceptr dest;uint32_t first,count;float scale;uint32_t pad;};
    struct logit_desc {CUdeviceptr ptr;uint32_t count,first;};
    static_assert(sizeof(gather_desc)==24&&sizeof(logit_desc)==16&&sizeof(greedy_result)==16);
    std::shared_ptr<native_cuda_context> ctx_;
    tensor_module_loader loader_;
    std::map<std::pair<int,dtype>,module> gathers_;
    module greedy_;
    CUstream stream_=nullptr;
    CUdeviceptr descriptors_=0,parts_=0,result_=0;
    static constexpr uint32_t limit=256;
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(auto& m:gathers_)if(m.second.handle)(void)cuModuleUnload(m.second.handle);
        if(greedy_.handle)(void)cuModuleUnload(greedy_.handle);
        if(descriptors_)(void)cuMemFree(descriptors_);if(parts_)(void)cuMemFree(parts_);if(result_)(void)cuMemFree(result_);
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    module load(const std::string& source,const char* first,const char* second=nullptr){
        module m;loader_.load(&m.handle,source);
        try{native_cuda_check(cuModuleGetFunction(&m.first,m.handle,first),"token kernel");
            if(second)native_cuda_check(cuModuleGetFunction(&m.second,m.handle,second),"token finish kernel");
        }catch(...){(void)cuModuleUnload(m.handle);throw;}
        return m;
    }
    CUdeviceptr pointer(const fabric::native_span& span){
        auto* b=dynamic_cast<native_cuda_buffer*>(span.data);
        if(!b||b->context()!=ctx_.get())throw std::invalid_argument("token operation context");
        return b->native_range(span.offset,span.length);
    }
    void retire(){native_cuda_check(cuStreamSynchronize(stream_),"token operation retirement");}
public:
    uint64_t metadata_bytes=0,scalar_bytes=0,gather_launches=0,greedy_launches=0;
    explicit resident_token_ops(std::shared_ptr<native_cuda_context> ctx):ctx_(std::move(ctx)){
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"token stream");
            native_cuda_check(cuMemAlloc(&descriptors_,limit*sizeof(gather_desc)),"token descriptors");
            native_cuda_check(cuMemAlloc(&parts_,limit*sizeof(greedy_result)),"token partials");
            native_cuda_check(cuMemAlloc(&result_,sizeof(greedy_result)),"token result");
        }catch(...){cleanup();throw;}
    }
    ~resident_token_ops(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    resident_token_ops(const resident_token_ops&)=delete;
    void gather(fabric& f,const address& row,uint64_t row_bytes,uint32_t width,int type,dtype dt,const std::vector<embedding_slice>& slices){
        if(slices.empty()||slices.size()>limit||!width||row_bytes!=(type==30?uint64_t(width)*2:storage_bytes(dt,width)))throw std::invalid_argument("embedding slice count/extent");
        std::vector<fabric::native_binding> bindings{{row,row_bytes,false}};uint32_t max_count=0;
        for(auto s:slices){
            if(!s.count||s.first>=width||s.count>width-s.first||!std::isfinite(s.scale))throw std::invalid_argument("embedding slice extent");
            bindings.push_back({s.dest,uint64_t(s.count)*4,true});max_count=std::max(max_count,s.count);
        }
        f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
            native_cuda_context::scope scope(*ctx_);
            auto& m=gathers_[{type,dt}];if(!m.handle)m=load(cuda_detail::embedding_gather_ptx(type,dt),"gather_rows");
            auto src=pointer(spans[0]);std::vector<gather_desc> desc;
            for(size_t i=0;i<slices.size();++i){
                auto s=slices[i];auto dest=pointer(spans[i+1]);uint64_t n=uint64_t(s.count)*4;
                auto overlap=[](CUdeviceptr a,uint64_t n,CUdeviceptr b,uint64_t m){return a<=b?b-a<n:a-b<m;};
                if(overlap(dest,n,src,row_bytes))throw std::invalid_argument("embedding output aliases table");
                for(auto prior:desc)if(overlap(dest,n,prior.dest,uint64_t(prior.count)*4))throw std::invalid_argument("embedding output overlap");
                desc.push_back({dest,s.first,s.count,s.scale,0});
            }
            native_cuda_upload_retired(descriptors_,desc.data(),desc.size()*sizeof(desc[0]));
            metadata_bytes+=desc.size()*sizeof(desc[0]);
            void* args[]={&src,&descriptors_};
            try{native_cuda_check(cuLaunchKernel(m.first,(max_count+255)/256,unsigned(slices.size()),1,256,1,1,0,stream_,args,nullptr),"resident embedding gather");retire();}
            catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
            ++gather_launches;
        });
    }
    greedy_result greedy(fabric& f,const std::vector<logit_slice>& slices){
        if(slices.empty()||slices.size()>limit)throw std::invalid_argument("logit slice count");
        std::vector<fabric::native_binding> bindings;uint64_t count=0;
        for(auto s:slices){if(!s.count||s.count>UINT32_MAX-count)throw std::invalid_argument("logit extent");count+=s.count;bindings.push_back({s.source,uint64_t(s.count)*4,false});}
        greedy_result out{};
        f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
            native_cuda_context::scope scope(*ctx_);
            if(!greedy_.handle)greedy_=load(cuda_detail::greedy_ptx,"greedy_parts","greedy_finish");
            std::vector<logit_desc> desc;uint32_t first=0;
            for(size_t i=0;i<slices.size();++i){desc.push_back({pointer(spans[i]),slices[i].count,first});first+=slices[i].count;}
            native_cuda_upload_retired(descriptors_,desc.data(),desc.size()*sizeof(desc[0]));metadata_bytes+=desc.size()*sizeof(desc[0]);
            unsigned n=unsigned(slices.size());
            void* a[]={&descriptors_,&parts_};void* b[]={&parts_,&result_,&n};
            try{
                native_cuda_check(cuLaunchKernel(greedy_.first,n,1,1,256,1,1,0,stream_,a,nullptr),"greedy partials");
                native_cuda_check(cuLaunchKernel(greedy_.second,1,1,1,1,1,1,0,stream_,b,nullptr),"greedy finish");
                retire();native_cuda_check(cuMemcpyDtoH(&out,result_,sizeof(out)),"greedy scalar");
            }catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
            greedy_launches+=2;scalar_bytes+=sizeof(out);
        });
        if(out.bad||out.token>=count||!std::isfinite(out.logit))throw std::runtime_error("nonfinite/invalid greedy result");
        return out;
    }
};
}
