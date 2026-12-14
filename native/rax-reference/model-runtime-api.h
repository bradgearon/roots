#pragma once
#include "live-moe-runtime.h"
#include <optional>
#include <sstream>
#include <iomanip>

namespace rax_page {
namespace policy=roots::rax2::policy;
struct RequestError:std::runtime_error{using std::runtime_error::runtime_error;};
struct Completion {
    std::vector<Token> tokens;
    std::string content;
    unsigned prompt_tokens=0,decoded_tokens=0;
    double prefill_ms=0,decode_ms=0;
    bool stopped=false;
};
struct Qualification {
    std::vector<Token> inputs;
    std::vector<std::vector<float>> logits;
};
class ResidentModel {
    Catalog catalog_;
    std::shared_ptr<Source> source_;
    LoadedModel loaded_;
    Context context_{nullptr,llama_free};
    std::unique_ptr<WorkerBacking> backing_;
    const llama_vocab* vocab_=nullptr;
    unsigned capacity_=0,nv_=0;
    unsigned threads_,batch_threads_;
    const std::uint64_t requested_;
    const policy::Limits limits_;
    const std::filesystem::path rule_;
    std::uint64_t epochs_=0,completed_=0,qualification_values_=0;
    bool qualified_=false;
    static constexpr std::uint64_t overhead_=64*policy::mib;
    std::vector<Qualification> teachers_;
    static unsigned top_finite(const float* logits,unsigned nv){
        need(logits&&nv,"native logits");
        unsigned best=0;
        for(unsigned j=0;j<nv;++j){
            need(std::isfinite(logits[j]),"nonfinite native logits");
            if(logits[j]>logits[best])best=j;
        }
        return best;
    }
    void reset(){
        llama_synchronize(context_.get());
        llama_memory_clear(llama_get_memory(context_.get()),false);
    }
    const float* decode(Hook& hook,Token token){
        hook.decode(context_.get(),token);
        auto* result=llama_get_logits_ith(context_.get(),-1);
        need(result!=nullptr,"native logits missing");return result;
    }
    std::string piece(Token token)const{
        std::vector<char> bytes(256);
        auto n=llama_token_to_piece(vocab_,token,bytes.data(),int(bytes.size()),0,false);
        if(n<0){need(n>=-65536,"token piece extent");bytes.resize(-n);
            n=llama_token_to_piece(vocab_,token,bytes.data(),int(bytes.size()),0,false);}
        need(n>=0&&std::size_t(n)<=bytes.size(),"token piece");
        return std::string(bytes.data(),std::size_t(n));
    }
    void build_reference(){
        backing_->with_pool(0,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes){
            StockKernelExecutor oracle(catalog_,context,spans);
            // Two fixed short independent prompts; no request content or
            // routing trace is used as an oracle for future admissions.
            for(const char* prompt:{"Hello world.","Binary search."}){
                Qualification q;q.inputs=tokenize(prompt);
                reset();Hook hook(catalog_,&oracle);
                for(std::size_t i=0;i<q.inputs.size();++i){
                    const auto* logits=decode(hook,q.inputs[i]);
                    (void)top_finite(logits,nv_);
                    q.logits.emplace_back(logits,logits+nv_);
                }
                auto next=Token(top_finite(q.logits.back().data(),nv_));
                q.inputs.push_back(next);
                const auto* logits=decode(hook,next);(void)top_finite(logits,nv_);
                q.logits.emplace_back(logits,logits+nv_);
                teachers_.push_back(std::move(q));
            }
            oracle.report();
        });
    }
    void qualify(const Catalog& epoch,MappedExecutor& executor){
        for(const auto& q:teachers_){
            reset();Hook hook(epoch,&executor);
            for(std::size_t i=0;i<q.inputs.size();++i){
                const auto* logits=decode(hook,q.inputs[i]);(void)top_finite(logits,nv_);
                for(unsigned j=0;j<nv_;++j){
                    need(std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(q.logits[i][j]),
                        "resident API failed independent same-placement stock projection parity");
                    ++qualification_values_;
                }
            }
        }
        need(qualification_values_>0,"empty native qualification");
        reset();teachers_.clear();teachers_.shrink_to_fit();qualified_=true;
        std::cout<<"rax_api_qualification=exact_candidate exact_logits="<<qualification_values_
            <<" independent_stock_cuda_projection=yes full_stock_model_at_candidate_placement=no"
            <<" production_enabled=no"<<std::endl;
    }
public:
    ResidentModel(const char* path,const char* selection,llama_model_params mp,unsigned capacity,unsigned threads,unsigned batch_threads):
        catalog_(inspect_catalog(path,selection)),source_(std::make_shared<Source>(path,catalog_.file_bytes)),
        threads_(threads),batch_threads_(batch_threads),requested_(catalog_.budget),
        limits_(policy::local_limits()),rule_(policy::rule_path()){
        need(catalog_.workers&&!catalog_.reference_layers,"retained API requires +workers and no reference placement override");
        // Validate policy before allocating a model.
        (void)policy::runtime_limits(limits_,rule_);
        auto start=Clock::now();loaded_=load_omitted(path,catalog_,mp);
        guard_stock(loaded_.model.get());
        context_=make_context(loaded_.model.get(),capacity,threads_,batch_threads_);
        capacity_=capacity;vocab_=llama_model_get_vocab(loaded_.model.get());
        nv_=unsigned(llama_vocab_n_tokens(vocab_));need(nv_&&nv_<1000000,"resident vocabulary");
        std::cout<<"rax_api_model_loaded=yes omitted_bytes="<<loaded_.omission.omitted_bytes
            <<" original_reads_skipped="<<loaded_.omission.skipped_bytes
            <<" context_capacity="<<capacity_<<" load_ms="<<elapsed(start)
            <<" packed_format=Q4_K"<<std::endl;
        backing_=std::make_unique<WorkerBacking>(catalog_,source_,path);
        build_reference();
    }
    ResidentModel(const ResidentModel&)=delete;ResidentModel& operator=(const ResidentModel&)=delete;
    unsigned context_capacity()const noexcept{return capacity_;}
    unsigned vocab_size()const noexcept{return nv_;}
    std::uint64_t expert_bytes()const noexcept{return catalog_.specs.front().expert_bytes;}
    std::uint64_t source_bytes()const noexcept{return backing_->source_bytes();}
    std::uint64_t qualification_values()const noexcept{return qualification_values_;}
    std::vector<Token> tokenize(std::string_view prompt)const{
        if(prompt.empty()||prompt.size()>65536||prompt.find('\0')!=std::string_view::npos)
            throw RequestError("prompt extent");
        std::vector<Token> tokens(prompt.size()+64);
        const int n=llama_tokenize(vocab_,prompt.data(),int(prompt.size()),tokens.data(),int(tokens.size()),true,false);
        if(n<=0||std::size_t(n)>capacity_)throw RequestError("prompt exceeds context");
        tokens.resize(n);return tokens;
    }
    void validate(const std::vector<Token>& tokens,unsigned n)const{
        if(!n||n>1024||tokens.empty()||tokens.size()>capacity_||n>capacity_-tokens.size())
            throw RequestError("prompt and prediction count exceed context");
        for(auto t:tokens)if(t<0||unsigned(t)>=nv_)throw RequestError("invalid token ID");
    }
    policy::Plan plan(std::uint64_t current_pool=0)const{
        auto limits=policy::runtime_limits(limits_,rule_);
        return policy::plan(policy::add_saturated(free_gpu(),current_pool),catalog_.weight_bytes,
            catalog_.specs.front().expert_bytes,requested_,limits,current_pool?0:overhead_);
    }

    Completion complete(const Catalog& epoch,MappedExecutor& executor,const std::vector<Token>& input,unsigned n){
        validate(input,n);
        reset();Hook hook(epoch,&executor);Completion out;out.prompt_tokens=unsigned(input.size());
        const float* logits=nullptr;auto start=Clock::now();
        for(auto t:input)logits=decode(hook,t);
        out.prefill_ms=elapsed(start);start=Clock::now();
        for(unsigned i=0;i<n;++i){
            auto next=Token(top_finite(logits,nv_));
            if(llama_vocab_is_eog(vocab_,next)){out.stopped=true;break;}
            out.tokens.push_back(next);out.content+=piece(next);
            if(i+1<n){logits=decode(hook,next);++out.decoded_tokens;}
        }
        out.decode_ms=elapsed(start);++completed_;
        return out;
    }
    // All calls stay on the owning decoder thread. The callback cannot
    // retain a pointer to a fabric allocation beyond this epoch.
    template<class F> void with_epoch(std::uint64_t ceiling,F&& fn){
        const auto next=plan();
        const auto pool=policy::epoch_pool(next,ceiling,catalog_.specs.front().expert_bytes);
        std::cout<<"rax_api_pool_admission=yes requested_ceiling_bytes="<<ceiling
            <<" fresh_plan_bytes="<<next.pool<<" admitted_pool_bytes="<<pool<<std::endl;
        Catalog epoch=catalog_;epoch.budget=pool;
        backing_->with_pool(pool,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
            MappedExecutor executor(epoch,context,spans,capacity);
            ++epochs_;
            if(!qualified_)qualify(epoch,executor);
            fn(epoch,executor);
            if(executor.stats.nodes)executor.report();
            std::cout<<"rax_api_pool_retiring=yes epoch="<<epochs_
                <<" pool_bytes="<<pool<<std::endl;
        });
        std::cout<<"rax_api_pool_released=yes epoch="<<epochs_
            <<" packed_ram_retained=yes"<<std::endl;
    }
    void status(const char* prefix,const MappedExecutor& executor,const policy::Plan& next)const{
        // The free-memory floor applies to the whole GPU, not just this
        // pool. If the core model alone cannot meet it, decline requests.
        const auto free=free_gpu();
        std::cout<<prefix<<" version=1 status="<<(free>=next.floor?"ready":"pressure")
            <<" context_capacity="<<capacity_<<" vocab="<<nv_
            <<" pool_bytes="<<executor.pool_bytes()<<" populated_bytes="<<executor.populated_bytes()
            <<" ram_packed_bytes="<<catalog_.weight_bytes<<" source_read_bytes="<<backing_->source_bytes()
            <<" trial_source_bytes=0 gpu_free_bytes="<<free<<" floor_bytes="<<next.floor
            <<" effective_cap_bytes="<<next.cap<<" requests="<<completed_<<" pool_epochs="<<epochs_
            <<" selected_slots="<<executor.selected_slots()<<" gpu_slots="<<executor.gpu_slots()
            <<" exact_startup_logits="<<qualification_values_
            <<" packed_format=Q4_K workers=4 transfer_queues=2 async_backfill=yes"
            <<" production_enabled=no"<<std::endl;
    }
};
} // namespace rax_page
