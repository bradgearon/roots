#pragma once
// General RCT exact operation cache. Called only for audited isolated
// compressed operations; no GPU graph capture, no approximate key reuse.
#include "../rax-reference/persistent-memo.h"
#include "../rax-reference/residency-policy.h"
#include <unordered_set>
#include <algorithm>

namespace runnable {
class GeneralMemo {
    using Store=roots::rax2::persist::Store;
    using Bytes=roots::rax2::persist::Bytes;
    Whole& owner_;
    roots_live_graph_hook stock_;
    std::unique_ptr<Store> store_;
    Bytes records_,dirty_,x_,y_;
    std::size_t stride_=0,slots_=0;
    static constexpr std::size_t header_=20,max_record_=256*1024;
    std::uint64_t lookups_=0,hits_=0,skipped_=0,copy_bytes_=0;
    bool installed_=false,disabled_=false;
    static std::uint32_t word(const std::uint8_t* p,unsigned i){
        std::uint32_t v;std::memcpy(&v,p+i*4,4);return v;
    }
    static void put(std::uint8_t* p,unsigned i,std::uint32_t v){std::memcpy(p+i*4,&v,4);}
    static std::size_t extent(std::size_t nx,std::size_t ny){
        if(!nx||!ny||nx>max_record_-header_||ny>max_record_-header_-nx)return 0;
        return (header_+nx+ny+3)&~std::size_t(3);
    }
    std::uint8_t* record(std::size_t i){return records_.data()+i*stride_;}
    static void ok(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* n,int count,ggml_tensor* const* in,int ni)noexcept{
        auto& s=*static_cast<GeneralMemo*>(u);return s.stock_.check(s.stock_.user,b,n,count,in,ni);
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<GeneralMemo*>(u);return s.stock_.window(s.stock_.user,b,n,count);
    }
    static bool prepare(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<GeneralMemo*>(u);return s.stock_.prepare(s.stock_.user,b,n,count);
    }
    static bool after_stock(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<GeneralMemo*>(u);return !s.stock_.after_stock||s.stock_.after_stock(s.stock_.user,b,n,count);
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<GeneralMemo*>(u);
        try{return s.execute(b,n,count);}
        catch(...){s.owner_.failure=std::current_exception();return -1;}
    }
    int execute(ggml_backend_t b,ggml_tensor* const* n,int count){
        auto stock=[&]{return stock_.dispatch(stock_.user,b,n,count);};
        if(disabled_||owner_.audit||count!=1)return stock();
        auto* t=n[0];const auto i=owner_.match(t);
        if(i==SIZE_MAX)return stock();
        const auto op=owner_.verify(b,t,i);auto& e=owner_.entries[i];
        auto* x=t->src[1];
        // Same single-vector path on every replay. Batch geometry and
        // GET_ROWS are separate numerical contracts, never conflated.
        if(op!=1||x->ne[1]!=1||!(e.seen&op)){++skipped_;return stock();}
        const auto nx=ggml_nbytes(x),ny=ggml_nbytes(t),need=extent(nx,ny);
        if(!need||need>stride_||!slots_){++skipped_;return stock();}
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        cudaStreamCaptureStatus capturing=cudaStreamCaptureStatusNone;
        if(!stream||cudaStreamIsCapturing(stream,&capturing)!=cudaSuccess||
            capturing!=cudaStreamCaptureStatusNone){++skipped_;return stock();}
        // Baseline portable path: ordered host lookup. GPU-resident
        // predicate kernels can replace this without changing the key.
        x_.resize(nx);y_.resize(ny);
        ok(cudaMemcpyAsync(x_.data(),x->data,nx,cudaMemcpyDeviceToHost,stream));
        ok(cudaStreamSynchronize(stream));copy_bytes_+=nx;
        auto hash=roots::rax2::persist::checksum(x_.data(),nx);
        hash^=std::uint64_t(i+1)*0x9e3779b97f4a7c15ull;
        hash^=std::uint64_t(nx)<<32;hash^=ny;
        auto fp=std::uint32_t(hash^(hash>>32))|1u;
        const auto first=(hash%(1+(slots_-1)/4))*4,width=std::min<std::size_t>(4,slots_-first);
        std::size_t empty=SIZE_MAX;
        ++lookups_;
        for(std::size_t j=0;j<width;++j){
            auto k=first+j;auto* r=record(k);
            if(!word(r,0)&&empty==SIZE_MAX)empty=k;
            if(word(r,0)==fp&&word(r,1)==i&&word(r,2)==op&&word(r,3)==nx&&word(r,4)==ny&&
                !std::memcmp(r+header_,x_.data(),nx)){
                ok(cudaMemcpyAsync(t->data,r+header_+nx,ny,cudaMemcpyHostToDevice,stream));
                ok(cudaStreamSynchronize(stream));copy_bytes_+=ny;
                ++hits_;++owner_.requests;return 1;
            }
        }
        auto result=stock();if(result!=1)return result;
        ok(cudaMemcpyAsync(y_.data(),t->data,ny,cudaMemcpyDeviceToHost,stream));
        ok(cudaStreamSynchronize(stream));copy_bytes_+=ny;
        auto k=empty==SIZE_MAX?first+((hash>>32)%width):empty;auto* r=record(k);
        std::memset(r,0,stride_);
        put(r,1,std::uint32_t(i));put(r,2,op);put(r,3,std::uint32_t(nx));put(r,4,std::uint32_t(ny));
        std::memcpy(r+header_,x_.data(),nx);std::memcpy(r+header_+nx,y_.data(),ny);put(r,0,fp);
        dirty_[k]=1;return result;
    }
public:
    GeneralMemo(Whole& owner,const std::filesystem::path& dir,const std::string& identity,
                std::uint64_t source_bytes,std::uint64_t budget):owner_(owner),stock_(owner.hook){
        for(const auto& e:owner_.entries){
            const auto n=extent(std::size_t(e.s.cols)*4,std::size_t(e.s.rows)*4);
            stride_=std::max(stride_,n);
        }
        if(!stride_||budget<stride_||budget>SIZE_MAX)return;
        slots_=std::min<std::uint64_t>(budget/stride_,UINT32_MAX);
        records_.resize(slots_*stride_);dirty_.resize(slots_);
        if(!dir.empty()){
            try{
                store_=std::make_unique<Store>(dir/identity,slots_,stride_,0,0,identity,source_bytes);
                store_->restore_operations(records_.data());
            }catch(const std::exception& e){store_.reset();std::cerr<<"rct_memo_persistence=no reason="<<e.what()<<"\n";}
        }
        owner_.hook={this,check,window,prepare,dispatch,true,after_stock};installed_=true;
        std::cerr<<"rct_operation_memo=yes slots="<<slots_<<" bytes="<<records_.size()
            <<" restored="<<(store_?store_->op_restored():0)<<" lookup=exact_ordered_host\n";
    }
    ~GeneralMemo(){
        if(installed_)owner_.hook=stock_;
        try{flush(true);}catch(...){}
    }
    void flush(bool drain=false){
        if(!store_)return;
        std::size_t budget=32ull*1024*1024;
        for(std::size_t i=0;i<slots_;++i)if(dirty_[i]){
            if(!drain&&stride_>budget)break;
            if(!store_->operation(i,record(i),drain))break;
            dirty_[i]=0;if(!drain)budget-=stride_;
        }
    }
    std::uint64_t lookups()const{return lookups_;}
    std::uint64_t hits()const{return hits_;}
    std::uint64_t skipped()const{return skipped_;}
    std::uint64_t copy_bytes()const{return copy_bytes_;}
    std::size_t bytes()const{return records_.size();}
    const Store* store()const{return store_.get();}
};
}
