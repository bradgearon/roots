#pragma once
#include "../memory-fabric/rootsmap-reader.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <exception>

namespace roots::llama_adapter {
// Stock b11960 integration. The source owns GGUF metadata and bounded
// staging, NOT llama's model buffers. Each callback completes before
// returning; native asynchronous range batching is a separate extension.
class mapped_model_source {
    using bytes=memory::bytes;
    memory::rootsmap_reader reader_;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta_{nullptr,gguf_free};
    static constexpr size_t page_size=1024*1024;
    size_t chunk_size_;
    std::vector<unsigned char> page_;
    std::unique_ptr<memory::striped::scratch> staging_;
    std::unique_ptr<memory::rootsmap_pipeline> pipeline_;
    bool pipelined_=false;
    bytes ahead_bytes_=0,staging_peak_=0,pipeline_jobs_=0;
    bool persistent_=false;
    double overlap_ms_=0;
    bytes page_offset_=0;
    size_t page_length_=0;
    std::exception_ptr failure_;
    bytes metadata_bytes_=0,weight_bytes_=0,tensors_=0;
    size_t data_offset_=0;
    // The GGUF parser often performs tiny reads. Keep one bounded page
    // instead of issuing an operating-system read for every scalar.
    static size_t read_metadata(void* user,void* output,uint64_t offset,size_t count)noexcept{
        auto& s=*static_cast<mapped_model_source*>(user);
        if(s.failure_)return 0;
        try{
            if(offset>s.reader_.size())return 0;
            const auto n=memory::host_size(std::min<bytes>(count,s.reader_.size()-offset));
            if(!n)return 0;
            auto* out=static_cast<unsigned char*>(output);
            for(size_t done=0;done<n;){
                const auto at=offset+done;
                if(!s.page_length_||at<s.page_offset_||at-s.page_offset_>=s.page_length_){
                    const auto start=at/page_size*page_size;
                    const auto len=memory::host_size(std::min<bytes>(page_size,s.reader_.size()-start));
                    s.reader_.read_at(start,s.page_.data(),len);
                    s.page_offset_=start;s.page_length_=len;
                }
                const auto rel=memory::host_size(at-s.page_offset_);
                const auto len=std::min(n-done,s.page_length_-rel);
                std::memcpy(out+done,s.page_.data()+rel,len);done+=len;
            }
            return n;
        }catch(...){s.failure_=std::current_exception();return 0;}
    }
    static void set_tensor(ggml_tensor* tensor,void* user){
        auto& s=*static_cast<mapped_model_source*>(user);
        try{s.load_tensor(tensor);}
        catch(...){
            s.failure_=std::current_exception();
            // The pinned llama C++ implementation catches std::exception
            // and destroys the partial model. Built into the same static
            // link, so no foreign-language or cross-CRT unwind.
            throw std::runtime_error("RootsMap tensor load failed");
        }
    }
    void load_tensor(ggml_tensor* t){
        if(failure_)std::rethrow_exception(failure_);
        if(!t||!t->buffer||!t->data||!ggml_is_contiguous(t))
            throw std::runtime_error("unsupported tensor destination");
        const auto id=gguf_find_tensor(meta_.get(),ggml_get_name(t));
        if(id<0)throw std::runtime_error(std::string("stock user loader requested absent tensor: ")+ggml_get_name(t));
        if(gguf_get_tensor_type(meta_.get(),id)!=t->type||gguf_get_tensor_size(meta_.get(),id)!=ggml_nbytes(t))
            throw std::runtime_error(std::string("tensor type/size mismatch: ")+ggml_get_name(t));
        const auto* shape=gguf_get_tensor_ne(meta_.get(),id);
        for(int i=0;i<GGML_MAX_DIMS;++i)if(shape[i]!=t->ne[i])
            throw std::runtime_error(std::string("tensor shape mismatch: ")+ggml_get_name(t));
        const auto offset=gguf_get_tensor_offset(meta_.get(),id);
        if(offset>reader_.size()-data_offset_)throw std::runtime_error("tensor offset overflow");
        const auto base=bytes(data_offset_)+offset,n=bytes(ggml_nbytes(t));
        memory::check_range(reader_.size(),base,n);
        if(!n)throw std::runtime_error("empty tensor");
        if(pipelined_){
            if(!pipeline_)pipeline_=std::make_unique<memory::rootsmap_pipeline>(chunk_size_,persistent_);
            pipeline_->read(reader_,base,n,[&](bytes at,const void* data,size_t k){
                ggml_backend_tensor_set(t,data,memory::host_size(at),k);
            });
            ahead_bytes_=pipeline_->read_ahead_bytes();pipeline_jobs_=pipeline_->worker_jobs();
            overlap_ms_=pipeline_->overlap_ms();
            staging_peak_=std::max(staging_peak_,pipeline_->staging_bytes());
        }else{
        if(!staging_)staging_=std::make_unique<memory::striped::scratch>(chunk_size_);
        staging_peak_=std::max(staging_peak_,bytes(chunk_size_));
        for(bytes at=0;at<n;){
            const auto k=memory::host_size(std::min<bytes>(chunk_size_,n-at));
            reader_.read_at(base+at,staging_->data(),k);
            // Selected GGML backend owns placement and upload; never cast
            // a logical Roots address or tensor->data to a CPU pointer.
            ggml_backend_tensor_set(t,staging_->data(),memory::host_size(at),k);
            at+=k;
        }
        }
        if(n>UINT64_MAX-weight_bytes_)throw std::overflow_error("tensor byte accounting");
        weight_bytes_+=n;++tensors_;
    }
public:
    explicit mapped_model_source(const std::filesystem::path& path,size_t chunk_mib=8,bool parallel=false,bool pipelined=false,bool persistent=false,size_t depth=1,size_t io_chunk=4*1024*1024):reader_(path,parallel,persistent,depth,io_chunk),chunk_size_(chunk_mib*1024*1024),page_(page_size),pipelined_(pipelined),persistent_(persistent){
        if(!chunk_mib||chunk_mib>256||(pipelined_&&chunk_mib>128))throw std::invalid_argument("RootsMap staging cap");
        gguf_init_params params{true,nullptr};
        meta_.reset(gguf_init_from_callback(read_metadata,this,page_size,reader_.size(),params));
        if(failure_)std::rethrow_exception(failure_);
        if(!meta_)throw std::runtime_error("RootsMap is not a readable GGUF");
        if(gguf_find_key(meta_.get(),"split.count")>=0)
            throw std::runtime_error("split GGUF is not supported by this adapter");
        data_offset_=gguf_get_data_offset(meta_.get());
        if(data_offset_>reader_.size()||gguf_get_n_tensors(meta_.get())<=0)
            throw std::runtime_error("invalid GGUF tensor directory");
        for(int64_t i=0;i<gguf_get_n_tensors(meta_.get());++i){
            const auto o=gguf_get_tensor_offset(meta_.get(),i),n=gguf_get_tensor_size(meta_.get(),i);
            if(o>reader_.size()-data_offset_)throw std::runtime_error("GGUF offset overflow");
            memory::check_range(reader_.size(),bytes(data_offset_)+o,n);
        }
        metadata_bytes_=reader_.read_bytes();
        std::vector<unsigned char>().swap(page_);
        page_length_=0;
    }
    mapped_model_source(const mapped_model_source&)=delete;
    mapped_model_source& operator=(const mapped_model_source&)=delete;
    llama_model* load(llama_model_params params){
        if(tensors_||failure_)throw std::logic_error("model source is single-load");
        params.load_mode=LLAMA_LOAD_MODE_NONE;
        params.lazy_mode=LLAMA_LAZY_MODE_OFF;
        auto* model=llama_model_init_from_user(meta_.get(),set_tensor,this,params);
        if(failure_){if(model)llama_model_free(model);std::rethrow_exception(failure_);}
        if(!model)throw std::runtime_error("stock llama callback model load failed");
        if(!tensors_){llama_model_free(model);throw std::runtime_error("no tensors supplied");}
        staging_.reset();pipeline_.reset();
        return model;
    }
    bytes size()const noexcept{return reader_.size();}
    bytes metadata_bytes()const noexcept{return metadata_bytes_;}
    bytes weight_bytes()const noexcept{return weight_bytes_;}
    bytes source_bytes()const{return reader_.read_bytes();}
    bytes parallel_reads()const{return reader_.parallel_reads();}
    bytes raw_bytes()const{return reader_.raw_bytes();}
    double source_read_ms()const{return reader_.read_ms();}
    bytes queue_requests()const{return reader_.queue_requests();}
    bytes queue_fallback_bytes()const{return reader_.queue_fallback_bytes();}
    bytes queue_pending()const{return reader_.queue_pending();}
    bytes worker_jobs()const{return reader_.worker_jobs();}
    size_t worker_count()const noexcept{return reader_.worker_count();}
    bytes pipeline_jobs()const noexcept{return pipeline_jobs_;}
    bytes ahead_bytes()const noexcept{return ahead_bytes_;}
    bytes staging_peak()const noexcept{return staging_peak_;}
    double overlap_ms()const noexcept{return overlap_ms_;}
    bytes tensors()const noexcept{return tensors_;}
    int64_t directory_tensors()const{return gguf_get_n_tensors(meta_.get());}
};
}
