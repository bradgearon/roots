#pragma once
// General RCT/RAX exact operation cache, shared across compatible
// single-vector kernels. CUDA writes mapped RAM; the archive worker
// receives copies only after the whole decode stream retires.
#include "../rax-reference/persistent-memo.h"
#include "../rax-reference/residency-policy.h"
#include "../rax-reference/prompt-memo.h"
#include "../rax-reference/generic-operation-memo.h"
#include <algorithm>
namespace runnable {
class GeneralMemo {
    using Store=roots::rax2::persist::Store;
    using View=roots::rax2::generic_memo::View;
    struct Pinned {
        void* host=nullptr;void* device=nullptr;
        void allocate(std::size_t n){
            if(cudaHostAlloc(&host,n,cudaHostAllocMapped)!=cudaSuccess)throw std::runtime_error("memo pinned RAM allocation");
            if(cudaHostGetDevicePointer(&device,host,0)!=cudaSuccess)throw std::runtime_error("memo mapped RAM alias");
            std::memset(host,0,n);
        }
        ~Pinned(){if(host)cudaFreeHost(host);}
    };
    Whole& owner_;
    roots_live_graph_hook stock_;
    RaxLive* rax_;
    std::unique_ptr<Store> store_;
    std::unique_ptr<roots::rax2::prompt::MultiMemo> kv_;
    Pinned records_,dirty_,counters_;
    std::uint32_t* state_=nullptr;
    View view_{};
    cudaStream_t stream_=nullptr;
    std::size_t stride_=0,slots_=0;
    std::uint64_t skipped_=0;
    bool installed_=false,admitted_=false,kv_qualified_=false,kv_attempted_=false;
    std::uint64_t kv_hits_=0,kv_tokens_=0;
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
        if(owner_.audit||count!=1)return stock();
        auto* t=n[0];const auto i=owner_.match(t);
        if(i==SIZE_MAX)return stock();
        const auto op=owner_.verify(b,t,i);auto& e=owner_.entries[i];auto* x=t->src[1];
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        if(op!=1||x->ne[1]!=1||!(e.seen&op)||!view_.eligible(e.s.cols,e.s.rows)||
           !stream||(stream_&&stream_!=stream)){++skipped_;return stock();}
        // Matmul outputs must not alias their exact input key.
        const auto src=reinterpret_cast<std::uintptr_t>(x->data),dst=reinterpret_cast<std::uintptr_t>(t->data);
        const auto nx=ggml_nbytes(x),ny=ggml_nbytes(t);
        if(src<=dst?dst-src<nx:src-dst<ny){++skipped_;return stock();}
        stream_=stream;
        if(!e.gpu->matmul_memo(static_cast<const float*>(x->data),static_cast<float*>(t->data),stream,view_,unsigned(i))){
            ++skipped_;return stock();
        }
        ++owner_.requests;++owner_.matmuls;return 1;
    }
public:
    GeneralMemo(Whole& owner,RaxLive* rax,const std::map<std::string,unsigned>& identities,
                const std::filesystem::path& dir,const std::string& identity,
                std::uint64_t source_bytes,std::uint64_t budget,std::size_t kv_budget,
                std::size_t context,unsigned vocab):owner_(owner),stock_(owner.hook),rax_(rax){
        for(const auto& e:owner_.entries)
            stride_=std::max(stride_,roots::rax2::generic_memo::extent(e.s.cols,e.s.rows));
        if(rax_)stride_=std::max(stride_,rax_->memo_stride());
        stride_*=4;
        if(stride_&&budget>=stride_&&budget<=SIZE_MAX)slots_=std::min<std::uint64_t>(budget/stride_,UINT32_MAX);
        if(!slots_)stride_=0;
        if(kv_budget)kv_=std::make_unique<roots::rax2::prompt::MultiMemo>(kv_budget);
        try{
            if(slots_){
                records_.allocate(slots_*stride_);dirty_.allocate(slots_*4);counters_.allocate(16);
                if(cudaMalloc(reinterpret_cast<void**>(&state_),8)!=cudaSuccess)throw std::runtime_error("memo device state");
                view_={static_cast<std::uint32_t*>(records_.device),static_cast<std::uint32_t*>(dirty_.device),
                    static_cast<std::uint64_t*>(counters_.device),state_,unsigned(slots_),unsigned(stride_/4)};
            }
            if(!dir.empty()&&(slots_||kv_)){
                try{
                    store_=std::make_unique<Store>(dir/identity,slots_,stride_,kv_budget,0,identity,source_bytes);
                    if(slots_)store_->restore_operations(records_.host);
                    if(kv_)store_->restore_kv(context,vocab,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
                        if(count%128||n>kv_->limit()-kv_->bytes()||count>(kv_->limit()-kv_->bytes()-n)/4)return false;
                        if(!kv_->prepare(input,count,n))return false;
                        std::memcpy(kv_->write_data(),data,n);return kv_->commit(n);
                    });
                }catch(const std::exception& e){store_.reset();std::cerr<<"rct_memo_persistence=no reason="<<e.what()<<"\n";}
            }
            if(slots_){
                owner_.hook={this,check,window,prepare,dispatch,true,after_stock};installed_=true;
                if(rax_)rax_->attach_memo(view_,&stream_,identities);
            }
        }catch(...){if(installed_){owner_.hook=stock_;if(rax_)rax_->detach_memo();}if(state_)cudaFree(state_);state_=nullptr;throw;}
        std::cerr<<"rct_operation_memo=yes slots="<<slots_<<" bytes="<<slots_*stride_
            <<" restored="<<(store_?store_->op_restored():0)<<" lookup=exact_cuda_ordered mapped_ram=yes\n";
    }
    ~GeneralMemo(){
        if(installed_){owner_.hook=stock_;if(rax_)rax_->detach_memo();}
        try{
            flush(true);
            if(admitted_&&kv_qualified_&&kv_&&store_)kv_->visit([&](const auto& entry){
                (void)store_->kv(entry.prefix(),entry.data(),entry.state_size(),true);
            });
        }catch(...){}
        if(state_)cudaFree(state_);
    }
    void flush(bool drain=false){
        if(!store_||store_->failed()||!admitted_||!slots_)return;
        // Caller has synchronized all graph work (Whole::decode).
        auto* dirty=static_cast<std::uint32_t*>(dirty_.host);
        auto* records=static_cast<std::uint8_t*>(records_.host);
        std::size_t budget=32ull*1024*1024;
        for(std::size_t i=0;i<slots_;++i)if(dirty[i]){
            if(!drain&&stride_>budget)break;
            if(!store_->operation(i,records+i*stride_,drain))break;
            dirty[i]=0;if(!drain)budget-=stride_;
        }
    }
    void admit(){admitted_=true;}
    bool kv_enabled()const{return admitted_&&kv_qualified_&&bool(kv_);}
    bool kv_pending()const{return admitted_&&bool(kv_)&&!kv_attempted_;}
    std::size_t kv_bytes()const{return kv_?kv_->bytes():0;}
    std::size_t kv_entries()const{return kv_?kv_->entry_count():0;}
    std::size_t kv_limit()const{return kv_?kv_->limit():0;}
    std::uint64_t kv_hits()const{return kv_hits_;}
    std::uint64_t kv_tokens()const{return kv_tokens_;}
    template<class Decode> void qualify_kv(llama_context* ctx,const std::vector<Token>& seed,unsigned vocab,Decode&& decode){
        if(!kv_pending()||!ctx||seed.size()<=128)return;
        kv_attempted_=true;
        auto reset=[&]{llama_synchronize(ctx);llama_memory_clear(llama_get_memory(ctx),false);};
        try{
            reset();
            std::vector<Token> prefix(seed.begin(),seed.begin()+128);
            std::vector<Token> next{seed[128]};
            decode(prefix);
            const auto n=llama_state_seq_get_size(ctx,0);
            if(n&&n<=kv_->limit()){
                std::vector<std::uint8_t> state(n);
                if(llama_state_seq_get_data(ctx,state.data(),n,0)==n){
                    decode(next);
                    const auto* logits=llama_get_logits_ith(ctx,-1);
                    if(logits){
                        std::vector<float> reference(logits,logits+vocab);
                        reset();
                        auto restored=llama_state_seq_set_data(ctx,state.data(),n,0);
                        llama_synchronize(ctx);
                        if(restored==n&&llama_memory_seq_pos_max(llama_get_memory(ctx),0)==127){
                            decode(next);logits=llama_get_logits_ith(ctx,-1);
                            kv_qualified_=logits&&!std::memcmp(logits,reference.data(),vocab*sizeof(float));
                        }
                    }
                }
            }
            reset();
        }catch(const std::exception& e){
            reset();
            // A native execution failure is not a recoverable cache miss.
            if(owner_.failure)throw;
            kv_qualified_=false;std::cerr<<"rct_prompt_memo_qualification_error="<<e.what()<<"\n";
        }
        if(!kv_qualified_)kv_->clear();
        std::cerr<<"rct_prompt_memo_qualification="<<(kv_qualified_?"exact":"disabled")
            <<" batch_boundary=128 full_sequence_state=yes\n";
    }
    std::size_t restore_prompt(llama_context* ctx,const std::vector<Token>& input){
        if(!kv_enabled())return 0;
        auto n=kv_->match(input);if(!n)return 0;
        const auto bytes=llama_state_seq_set_data(ctx,kv_->data(),kv_->state_size(),0);
        llama_synchronize(ctx);
        if(bytes==kv_->state_size()&&llama_memory_seq_pos_max(llama_get_memory(ctx),0)==llama_pos(n-1)){
            ++kv_hits_;kv_tokens_+=n;return n;
        }
        llama_memory_clear(llama_get_memory(ctx),false);kv_->clear();kv_qualified_=false;
        std::cerr<<"rct_prompt_memo_disabled=yes reason=restore_failed\n";return 0;
    }
    void capture_prompt(llama_context* ctx,const std::vector<Token>& input,std::size_t count){
        if(!kv_enabled()||!count||count%128||count>=input.size())return;
        try{
            if(llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=llama_pos(count-1))return;
            const auto n=llama_state_seq_get_size(ctx,0);
            if(!kv_->prepare(input,count,n))return;
            if(kv_->commit(llama_state_seq_get_data(ctx,kv_->write_data(),n,0))&&store_){
                const auto* e=kv_->selected();if(e)(void)store_->kv(e->prefix(),e->data(),e->state_size());
            }
        }catch(const std::exception& e){kv_->clear();std::cerr<<"rct_prompt_memo_save_error="<<e.what()<<"\n";}
    }
    std::uint64_t lookups()const{return counters_.host?static_cast<const std::uint64_t*>(counters_.host)[0]:0;}
    std::uint64_t hits()const{return counters_.host?static_cast<const std::uint64_t*>(counters_.host)[1]:0;}
    std::uint64_t skipped()const{return skipped_;}
    std::uint64_t copy_bytes()const{return 0;}
    std::size_t bytes()const{return slots_*stride_;}
    const Store* store()const{return store_.get();}
};
}
