#pragma once
#include "live-moe-runtime.h"
#include "rax-command-options.h"
#include "rax-chat-template.h"
#include "prompt-memo.h"
#include "dense-model-owner.h"
#include "stock-projection-memo.h"
#include "../computational-tensor/shared-projection-memo.h"
#include "dense-placement.h"
#include "dense-memory.h"
#include "dense-negative-profile.h"
#include "positive-profile-registry.h"
#include "request-sampling.h"
#include "lotus-action-stop.h"
#include "operation-owner-compaction.h"
#include "llama-context.h"
#include "connectors/dense-worker-connector.h"
#include "cognition-trace.h"
#include "live-knowledge.h"
#include "kv-mesh-memo-archive.h"
#include "mesh-services.h"
#include "kv-native-index.h"
#include "../roots-llama/roots-rax-attention-hook.h"
#include <cstdlib>
#include <optional>
#include <sstream>
#include <iomanip>
#include <functional>
#include <future>
#include <random>
#ifdef ROOTS_RAX_STABLE_MEMO_ID
#include "rax-persistent-build-id.h"
#endif

namespace rax_page {
namespace policy=roots::rax2::policy;
namespace dense_connector=roots::rax2::dense_connector;
struct RequestError:std::runtime_error{using std::runtime_error::runtime_error;};
struct ChatTemplateError:RequestError{using RequestError::RequestError;};
// Sampling is a request-local consumer of logits, never part of the
// projection memo, KV identity, or numerical qualification contract.
inline bool request_sampling_enabled(){
    const auto* mode=std::getenv("ROOTS_RAX_SAMPLING");
    return mode&&(std::string_view(mode)=="sample"||std::string_view(mode)=="anchored");
}
inline bool request_full_sampling(){
    const auto* mode=std::getenv("ROOTS_RAX_SAMPLING");
    return mode&&std::string_view(mode)=="sample";
}
// Keep a small, stable set of continuations instead of injecting entropy
// at every token. A variant selects one branch point, not new math or a
// different memo identity. After a plausible alternative, resume greedy.
class AnchoredSampler{
    unsigned variant_,branch_after_;
    bool diverged_=false;
public:
    explicit AnchoredSampler(std::uint32_t seed,unsigned budget):
        variant_(seed%3),branch_after_(std::min<unsigned>(64u<<variant_,budget/2)){}
    unsigned variant()const noexcept{return variant_;}
    unsigned branch_after()const noexcept{return branch_after_;}
    bool diverged()const noexcept{return diverged_;}
    void restart()noexcept{diverged_=false;}
    template<class Eligible> Token choose(const float* logits,unsigned nv,unsigned position,Token greedy,Eligible&& eligible){
        if(diverged_||position<branch_after_||!eligible(greedy))return greedy;
        unsigned alternative=nv;
        for(unsigned j=0;j<nv;++j){
            if(Token(j)==greedy||logits[unsigned(greedy)]-logits[j]>1.0f||!eligible(Token(j)))continue;
            if(alternative==nv||logits[j]>logits[alternative])alternative=j;
        }
        if(alternative==nv)return greedy;
        diverged_=true;
        return Token(alternative);
    }
};
inline std::uint32_t request_sampling_seed(){
    const auto* value=std::getenv("ROOTS_RAX_SEED");
    if(!value||!*value){
        auto seed=std::uint32_t(std::random_device{}());
        return seed==LLAMA_DEFAULT_SEED?0:seed;
    }
    std::uint64_t seed=0;
    for(const char* p=value;*p;++p){
        if(*p<'0'||*p>'9'||seed>(std::uint64_t(LLAMA_DEFAULT_SEED)-1-unsigned(*p-'0'))/10)
            throw RequestError("invalid ROOTS_RAX_SEED");
        seed=seed*10+unsigned(*p-'0');
    }
    return std::uint32_t(seed);
}
inline roots::rax2::sampling::Config request_sampling_config(){
    namespace s=roots::rax2::sampling;
    s::Config c;
    if(const auto* v=std::getenv("ROOTS_RAX_TEMPERATURE");v&&*v)c.temperature=s::decimal(v,0,100);
    if(const auto* v=std::getenv("ROOTS_RAX_TOP_P");v&&*v)c.top_p=s::decimal(v,0.000001f,1);
    if(const auto* v=std::getenv("ROOTS_RAX_TOP_K");v&&*v)c.top_k=s::integer(v);
    return c;
}
class RequestSampler{
    roots::rax2::sampling::Config config_;
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> chain_{
        llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free};
    std::vector<llama_token_data> candidates_;
public:
    explicit RequestSampler(std::uint32_t seed,roots::rax2::sampling::Config config={}):config_(config){
        need(bool(chain_),"request sampler initialization");
        auto add=[&](llama_sampler* sampler){
            need(sampler!=nullptr,"request sampler component");
            llama_sampler_chain_add(chain_.get(),sampler);
        };
        add(llama_sampler_init_temp(config_.temperature));
        add(llama_sampler_init_top_p(config_.top_p,1));
        add(llama_sampler_init_dist(seed));
    }
    void restart()noexcept{llama_sampler_reset(chain_.get());}
    unsigned candidate_limit(unsigned nv)const noexcept{
        return config_.temperature==0?1:config_.top_k?std::min(config_.top_k,nv):nv;
    }
    Token choose_candidates(bool sorted){
        need(!candidates_.empty(),"native sampling candidates");
        if(config_.temperature==0)return candidates_.front().id;
        llama_token_data_array data{candidates_.data(),candidates_.size(),-1,sorted};
        llama_sampler_apply(chain_.get(),&data);
        need(data.selected>=0&&std::size_t(data.selected)<data.size,"invalid sampled token");
        return Token(data.data[data.selected].id);
    }
    Token sample(const float* logits,unsigned nv){
        need(logits&&nv,"native logits");
        roots::rax2::sampling::select(logits,nv,candidate_limit(nv),candidates_);
        return choose_candidates(candidate_limit(nv)<nv);
    }
    Token sample_backend(llama_context* ctx,unsigned nv){
        // decode() already retired every graph split. Public getters
        // would each synchronize the scheduler again.
        const auto* logits=ctx->get_sampled_logits_ith(-1);
        const auto count=ctx->get_sampled_logits_count(-1);
        const auto* ids=ctx->get_sampled_candidates_ith(-1);
        const auto id_count=ctx->get_sampled_candidates_count(-1);
        // The pinned backend exports the original logits as sampled
        // logits when the top-k op is not admitted. Never consume stale
        // raw-logit buffers while a backend sampler is installed.
        need(logits&&count&&count<=nv,"backend sampling logits missing");
        if(count==nv&&!id_count)return sample(logits,nv);
        need(ids&&id_count==count&&count==candidate_limit(nv),"backend sampling candidate extent");
        candidates_.clear();candidates_.reserve(count);
        for(unsigned j=0;j<count;++j){
            need(ids[j]>=0&&unsigned(ids[j])<nv&&std::isfinite(logits[j]),"backend sampling candidate");
            candidates_.push_back({ids[j],logits[j],0.f});
        }
        std::sort(candidates_.begin(),candidates_.end(),[](const auto& a,const auto& b){
            return a.logit>b.logit||(a.logit==b.logit&&a.id<b.id);
        });
        return choose_candidates(true);
    }
};
// The GPU graph owns top-k only. Entropy is consumed exactly once per
// emitted token by RequestSampler, never by prefill or KV replay.
class BackendTopKOwner{
    llama_context* ctx_=nullptr;
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> chain_{nullptr,llama_sampler_free};
    unsigned k_=0;
public:
    void detach()noexcept{
        if(ctx_){
            llama_synchronize(ctx_);
            (void)llama_set_sampler(ctx_,0,nullptr);
        }
        ctx_=nullptr;k_=0;chain_.reset();
    }
    bool configure(llama_context* ctx,unsigned k){
        const auto* setting=std::getenv("ROOTS_RAX_BACKEND_TOP_K");
        if(setting&&std::string_view(setting)=="0")k=0;
        if(ctx_==ctx&&k_==k&&k)return true;
        // Context replacement must detach before destroying its graph.
        detach();
        if(!k)return false;
        chain_.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        if(!chain_)return false;
        auto* top=llama_sampler_init_top_k(int(k));
        if(!top){chain_.reset();return false;}
        llama_sampler_chain_add(chain_.get(),top);
        if(!llama_set_sampler(ctx,0,chain_.get())){chain_.reset();return false;}
        ctx_=ctx;k_=k;return true;
    }
    bool installed()const noexcept{return ctx_!=nullptr;}
    // Declared before the context so the chain survives graph destruction.
};
inline bool recursive_attention_requested(){
    const auto* setting=roots::rax2::command::get("--attention");
    if(!setting||!*setting||std::string_view(setting)=="stock")return false;
    if(std::string_view(setting)=="recursive"||std::string_view(setting)=="mesh")return true;
    throw std::invalid_argument("ROOTS_RAX_ATTENTION must be stock, recursive or mesh");
}
struct Completion {
    std::vector<Token> tokens;
    std::string content;
    unsigned prompt_tokens=0,decoded_tokens=0,prefill_batch_tokens=0,prefill_batches=0;
    unsigned knowledge_events=0,knowledge_tokens=0,knowledge_rejected=0,knowledge_pending=0,knowledge_reserved=0;
    unsigned meow_thoughts=0,meow_thought_tokens=0,meow_thought_kv=0,meow_observed=0,meow_budget=0,meow_associations=0;
    double meow_thought_ms=0;
    double knowledge_feed_ms=0,knowledge_checkpoint_ms=0;
    unsigned knowledge_batch_tokens=0,knowledge_batches=0;
    bool native_evidence_batch=false;
    std::uint64_t segment_memo_lookups=0,segment_memo_hits=0,segment_memo_stores=0,
        segment_memo_hashed_rows=0,segment_memo_row_digest_hits=0,segment_memo_restored=0,segment_memo_queued=0;
    double segment_memo_checkpoint_ms=0;
    std::uint64_t canonical_pages=0,canonical_rows=0,canonical_rejected=0,canonical_index_hits=0,
        canonical_restored=0,arc_observations=0,arc_restored=0;
    double canonical_index_ms=0,arc_priority=0;
    bool full_memo_scope=false;
    unsigned knowledge_reused_tokens=0,knowledge_checkpoint_saves=0,knowledge_discarded_tokens=0,
        knowledge_replayed_prompt_tokens=0,knowledge_reconsiderations=0;
    struct KnowledgeReceipt {std::uint64_t sequence;std::size_t position,tokens,generated_before;std::string digest;};
    std::vector<KnowledgeReceipt> knowledge_receipts;
    std::string knowledge_request;
    double prefill_ms=0,decode_ms=0;
    bool stopped=false,cache_telemetry=false,action_stopped=false;
    bool dense_worker_telemetry=false,dense_memo_telemetry=false;
    double worker_dma_wait_ms=0;
    std::uint64_t worker_direct_gpu_sources=0,worker_direct_mapped_sources=0,hybrid_calls=0,hybrid_cpu_rows=0;
    std::uint64_t delta_pairs=0,delta_coordinates=0,delta_changed=0,delta_blocks=0,delta_changed_blocks=0,delta_exact_pairs=0,delta_sparse_pairs=0;
    double delta_relative_l2=0;
    std::uint64_t sparse_changed_blocks=0,sparse_reused_blocks=0,sparse_exceptional_blocks=0,sparse_cache_bytes=0;
    std::uint64_t sparse_delta_words=0,sparse_reused_words=0,sparse_recomputed_words=0;
    std::uint64_t dense_memo_lookups=0,dense_memo_hits=0,dense_memo_bytes=0,dense_memo_used_bytes=0;
    bool dense_memo_persistent=false;
    std::uint64_t dense_memo_restored_records=0,dense_memo_queued_records=0,dense_memo_saved_records=0;
    std::uint64_t worker_dma_bytes=0,worker_prefetch_bytes=0,worker_evictions=0,worker_resident_bytes=0,worker_budget_bytes=0;
    std::string execution_route,rax_profile;
    std::uint64_t rax_host_submissions=0;
    std::uint64_t expert_slots=0,expert_gpu_slots=0,expert_upload_bytes=0,expert_evictions=0,expert_pool_bytes=0,expert_populated_bytes=0;
    double backfill_ms=0;
    bool ready_telemetry=false;
    std::uint64_t ready_group_lookups=0,ready_group_hits=0,ready_prefetch_bytes=0;
    unsigned prefill_tokens_reused=0,live_chat_reused=0;
    bool attention_recursive=false,attention_mesh=false;
    roots_rax_attention_stats attention_stats{};
    bool kv_vmm=false;
    roots_kv_vmm_stats kv_stats{};
    roots_kv_vmm_activity_stats kv_activity{};
    roots_kv_vmm_index_stats kv_index{};
    bool prompt_memo_enabled=false;
    std::uint64_t prompt_memo_bytes=0;
    double prompt_memo_restore_ms=0,prompt_memo_save_ms=0;
    std::uint64_t rcp_promotion_bytes=0,rcp_materialized_slots=0;
    std::uint64_t expert_memo_slots=0,operation_memo_lookups=0,operation_memo_hits=0,operation_memo_bypassed_nodes=0,routed_prepared_reuses=0;
    std::uint64_t operation_memo_stores=0,operation_memo_admission_rejected=0,prefill_operation_hits=0,prefill_operation_lookups=0;
    std::uint64_t restored_operation_hits=0,restored_operation_overwrites=0;
    std::uint64_t prior_turn_hits=0,live_operation_records=0,operation_new_slots=0,operation_overwrites=0;
    std::uint64_t operation_submitted=0,operation_written=0,operation_flushed=0,operation_dirty=0;
    bool operation_writer_failed=false;
    double request_setup_ms=0;
    std::uint64_t partial_memo_bytes=0,partial_memo_tensors=0,partial_memo_calls=0,
        partial_unchanged_pairs=0,partial_delta_pairs=0,partial_eligible_pairs=0,partial_reused_experts=0;
};
struct VerificationPass {
    Completion completion;
    std::uint64_t exact_logits=0,compared_logits=0;
    std::size_t compared_positions=0;
    std::size_t first_difference=std::numeric_limits<std::size_t>::max();
    bool same_tokens=false,exact=false;
};
struct CompletionVerification {
    Completion reference;
    std::array<VerificationPass,2> passes;
    std::uint64_t expected_logits=0;
    std::size_t expected_positions=0;
    bool exact=false;
};
struct Qualification {
    std::vector<Token> inputs;
    std::vector<std::vector<float>> logits;
};
class ResidentModel {
    // Numerical route is fixed for the context and all captured graphs.
    // The scope outlives the context, KV owner and projection bindings.
    roots_rax_attention_scope attention_scope_{recursive_attention_requested()};
    Catalog catalog_;
    std::shared_ptr<Source> source_;
    LoadedModel loaded_;
    std::unique_ptr<dense_connector::DensePager> dense_pager_;
    dense_connector::DensePager::binding_guard dense_pager_binding_{dense_pager_};
    std::uint64_t dense_worker_core_charge_=0;
    bool dense_worker_mapped_=false;
    DenseProjectionOwner dense_owner_;
    std::unique_ptr<DenseRax> dense_rax_;
    using DenseMemo=runnable::BasicGeneralMemo<DenseProjectionOwner,DenseRax,false>;
    std::unique_ptr<DenseMemo> dense_memo_;
    std::unique_ptr<roots::rax2::stock_memo::Cache> stock_memo_;
    std::string stock_memo_reason_="not_requested";
    std::filesystem::path dense_persist_directory_;
    bool dense_memo_retire_pending_=false;
    bool dense_exact_cache_requested()const{
        const auto* setting=std::getenv("ROOTS_RAX_DENSE_MEMO_POLICY");
        if(!setting||std::string_view(setting)=="performance")return false;
        need(std::string_view(setting)=="exact","ROOTS_RAX_DENSE_MEMO_POLICY must be performance or exact");
        return true;
    }
    bool dense_audit_=false;
    std::string dense_admission_reason_="not_evaluated";
    std::string dense_profile_="stock";
    std::string cognition_model_;
    unsigned dense_gpu_layers_=0,dense_placement_epoch_=1;
    unsigned paged_gpu_layers_=0,paged_model_layers_=0;
    static constexpr std::uint64_t dense_workspace_=256*policy::mib;
    std::uint64_t dense_gpu_charge_=0,dense_gpu_free_before_=0,dense_gpu_free_loaded_=0,dense_kv_charge_=0;
    // The owner outlives all ggml KV buffer views and physical mappings.
    // The request is immutable for the model lifetime, including context recreation.
    const bool elastic_kv_requested_=[]{
        const auto* setting=roots::rax2::command::get("--elastic-kv");
        return setting&&std::string_view(setting)=="1";
    }();
    std::unique_ptr<roots_kv_vmm_owner,decltype(&roots_kv_vmm_destroy)> kv_owner_{nullptr,roots_kv_vmm_destroy};
    std::unique_ptr<roots::rax2::kv_mesh::memo::Archive> segment_memo_;
    std::size_t segment_row_budget_=0;
    bool segment_explicit_=false;
    std::unique_ptr<roots::rax2::kv::live_cache::NativeIndex> native_index_;
    BackendTopKOwner backend_top_k_;
    Context context_{nullptr,llama_free};
    std::unique_ptr<WorkerBacking> backing_;
    std::unique_ptr<roots::rax2::ready::Groups> ready_;
    std::unique_ptr<roots::rax2::prompt::MultiMemo> memo_;
    std::unique_ptr<roots::rax2::persist::OperationOwner> operation_owner_;
    std::unique_ptr<roots::rax2::persist::Store> persistent_,routing_persistent_,prompt_persistent_;
    bool independent_prompt_memo_=false;
    roots::rax2::persist::Store* routing_store()const noexcept{
        return routing_persistent_?routing_persistent_.get():persistent_.get();
    }
    roots::rax2::persist::OperationOwnerRef operation_owner_ref_;
    std::filesystem::path operation_owner_root_;
    bool operation_owner_explicit_=false,operation_owner_resized_=false;
    std::filesystem::path operation_import_archive_;
    std::string operation_family_identity_;
    unsigned operation_import_slots_=0;
    bool memo_qualified_=false;
    std::uint64_t memo_hits_=0,memo_reused_tokens_=0;
    const llama_vocab* vocab_=nullptr;
    unsigned capacity_=0,nv_=0;
    unsigned threads_,batch_threads_;
    unsigned dense_requested_threads_=0,dense_prefill_width_=1;
    unsigned routed_prefill_width_=1;
    bool routed_prefill_qualified_=false;
    bool dense_prefill_qualified_=false,native_evidence_batch_qualified_=false;
    bool native_evidence_batch_trial_=false;
    const char* dense_startup_phase_="initializing";
    void dense_startup_phase(const char* phase){
        dense_startup_phase_=phase;
        std::cout<<"rax_startup_phase="<<phase<<std::endl;
    }
    const std::uint64_t requested_;
    const policy::Limits limits_;
    const std::filesystem::path rule_;
    std::uint64_t epochs_=0,completed_=0,qualification_values_=0;
    bool qualified_=false,chat_template_ok_=false;
    const bool routed_startup_verification_=[] {
        const auto* setting=std::getenv("ROOTS_RAX_VERIFY_STARTUP");
        return setting&&std::string_view(setting)=="1";
    }();
    static constexpr std::uint64_t overhead_=64*policy::mib;
    std::vector<Qualification> teachers_;
    // Actual decoded sequence in the existing resident context, not a second KV cache.
    std::vector<Token> live_chat_prefix_;
    // Preserve the actual sampled token IDs separately from the decoded
    // prefix (the final sampled token may not have been fed at a limit).
    std::vector<Token> live_chat_all_tokens_;
    std::string live_chat_rendered_,chat_render_candidate_;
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
        live_chat_prefix_.clear();live_chat_all_tokens_.clear();live_chat_rendered_.clear();
        llama_synchronize(context_.get());
        auto memory=llama_get_memory(context_.get());
        llama_memory_clear(memory,false);
        need(llama_memory_seq_pos_max(memory,0)==-1,"resident context reset left sequence positions");
    }
    bool capture_prompt(const std::vector<Token>& input,std::size_t count){
        if(!memo_||!count||count>=input.size())return false;
        auto* ctx=context_.get();
        // Compact backend sampling may leave work pending even when
        // no CPU logits were requested. State capture must be retired.
        llama_synchronize(ctx);
        need(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==llama_pos(count-1),
            "prompt memo save position");
        try{
            // Full sequence state, flags NONE. In particular never
            // use PARTIAL_ONLY for Gemma's mixed attention caches.
            const auto bytes=llama_state_seq_get_size(ctx,0);
            if(roots::rax2::knowledge::checkpoints_enabled()&&memo_->touch_exact(input,count,bytes))return true;
            if(!memo_->prepare(input,count,bytes))return false;
            const bool saved=memo_->commit(llama_state_seq_get_data(ctx,memo_->write_data(),memo_->state_size(),0));
            auto* store=independent_prompt_memo_?prompt_persistent_.get():persistent_.get();
            if(saved&&memo_qualified_&&store){
                const auto* entry=memo_->selected();
                if(entry)try{
                    const bool queued=store->kv(entry->prefix(),entry->data(),entry->state_size());
                    if(independent_prompt_memo_)std::cout<<"rax_prompt_checkpoint_save="<<(queued?"queued":"ram_only")
                        <<" tokens="<<count<<" bytes="<<entry->state_size()<<std::endl;
                }catch(const std::exception&){}
            }
            return saved;
        }catch(const std::bad_alloc&){
            memo_->clear();return false;
        }
    }
    std::size_t restore_prompt(const std::vector<Token>& input,Executor* executor=nullptr){
        if(!memo_)return 0;
        const auto count=memo_->match(input);
        if(!count)return 0;
        // Full sequence snapshots may restore more rows than the current
        // elastic allocation. Publish physical mappings before scatter.
        if(kv_owner_)grow_live_kv(executor,count);
        auto* ctx=context_.get();
        const auto bytes=llama_state_seq_set_data(ctx,memo_->data(),memo_->state_size(),0);
        llama_synchronize(ctx);
        if(bytes==memo_->state_size()&&
            llama_memory_seq_pos_max(llama_get_memory(ctx),0)==llama_pos(count-1)){
            if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
            return count;
        }
        // Failed or partial restores never feed a token. Reset the
        // context and disable optional memoization for this session.
        memo_->clear();memo_qualified_=false;reset();
        std::cout<<"rax_prompt_memo_disabled=yes reason=restore_failed"<<std::endl;
        return 0;
    }
    const float* decode(Hook& hook,Token token,bool compact_logits=false){
        if(!compact_logits&&backend_top_k_.installed())backend_top_k_.detach();
        if(dense_pager_){
            dense_connector::worker_decode(dense_owner_,*dense_pager_,dense_rax_.get(),dense_worker_mapped_&&!dense_audit_,
                [&]{dense_owner_.decode(context_.get(),token,dense_audit_,true);});
        }else if(catalog_.fixed_resident())dense_owner_.decode(context_.get(),token,dense_audit_);
        else hook.decode(context_.get(),token);
        auto* result=compact_logits?nullptr:llama_get_logits_ith(context_.get(),-1);
        need(compact_logits||result!=nullptr,"native logits missing");
        // The logits getter synchronizes the graph. No extra DMA/readback.
        if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
        return result;
    }
    std::string piece(Token token)const{
        std::vector<char> bytes(256);
        auto n=llama_token_to_piece(vocab_,token,bytes.data(),int(bytes.size()),0,false);
        if(n<0){need(n>=-65536,"token piece extent");bytes.resize(-n);
            n=llama_token_to_piece(vocab_,token,bytes.data(),int(bytes.size()),0,false);}
        need(n>=0&&std::size_t(n)<=bytes.size(),"token piece");
        return std::string(bytes.data(),std::size_t(n));
    }
    void probe_chat_template(){
        // Raw CLI execution needs neither a Jinja render nor a synthetic chat
        // prompt at startup. The HTTP chat service retains its capability probe.
        if(const auto* skip=roots::rax2::command::get("--skip-chat-probe");skip&&std::string_view(skip)=="1")return;
        // Advertise the actual embedded template; render the user's real
        // conversation on demand. Synthetic render/tokenization is only
        // useful in the explicitly requested diagnostic run.
        if(!routed_startup_verification_){
            const auto* source=llama_model_chat_template(loaded_.model.get(),nullptr);
            chat_template_ok_=source&&*source;
            std::cout<<"rax_chat_template_probe=skipped reason=use_model_metadata template_present="<<(chat_template_ok_?"yes":"no")<<std::endl;
            return;
        }
        try{
            const auto rendered=roots::rax2::chat::render(loaded_.model.get(),"Hello.");
            const auto ids=tokenize_formatted(rendered);
            chat_template_ok_=!ids.empty();
            std::cout<<"rax_chat_template_probe="<<(chat_template_ok_?"yes":"no")
                <<" renderer=pinned_jinja rendered_bytes="<<rendered.size()
                <<" prompt_tokens="<<ids.size()<<" thinking=no"<<std::endl;
        }catch(const std::exception& ex){
            chat_template_ok_=false;
            std::string detail=ex.what();
            if(detail.size()>512)detail.resize(512);
            // A malformed template may contain control characters.
            for(char& c:detail)if(static_cast<unsigned char>(c)<32||c==127)c=' ';
            std::cerr<<"rax_chat_template_probe=no renderer=pinned_jinja detail="<<detail<<std::endl;
        }
    }
#ifdef _WIN32
    // Resolve the owner before allocating its mapped RAM table. The
    // stable locator uses the immutable source handle identity plus
    // numerical build, ordered tensor geometry and arithmetic policy.
    // Launch mode, context, thread counts, GPU pool and RAM pressure
    // are not owner identity. Existing archive IDs remain unchanged.
    void select_operation_owner(const char* selection,const llama_model_params& mp,unsigned context,
            std::size_t stride,unsigned& slots,std::uint64_t available,bool memory_known,
            bool explicit_budget,std::uint64_t budget,bool adaptive_growth){
#ifdef ROOTS_RAX_STABLE_MEMO_ID
        namespace persist=roots::rax2::persist;
        namespace fs=std::filesystem;
        if(memo_||!slots||!catalog_.ready_memo)return;
        const auto* package=roots::rax2::command::get("--persist-archive");
        if(package&&*package)return;
        const auto identity_start=Clock::now();
        std::uint64_t source_scan_bytes=0;
        const auto* dir=roots::rax2::command::get("--persist-dir");
        if(dir&&(!*dir||std::string_view(dir)=="0"))return;
        if(dir&&*dir)operation_owner_root_=fs::path(dir);
        else if(const auto* local=std::getenv("LOCALAPPDATA"))
            operation_owner_root_=fs::path(local)/"Roots"/"RaxModelCache"/"v1";
        if(operation_owner_root_.empty())return;
        const auto file_key=source_->routing_profile_identity();
        if(file_key.empty())return;
        const std::string_view build=persist::numerical_build_id;
        int driver=0,version=0,device=0;cudaDeviceProp props{};
        ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&version));
        ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
        const auto* prediction=std::getenv("ROOTS_RAX_CROSS_LAYER_PREDICT");
        const bool predictive=catalog_.elastic_workers&&!catalog_.heterogeneous&&prediction&&std::string_view(prediction)=="1";
        std::ostringstream arithmetic;
        for(const auto* env:{"ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION"}){
            const auto* value=std::getenv(env);arithmetic<<'|'<<env<<'='<<(value?value:"default");
        }
        for(const auto& spec:catalog_.specs)arithmetic<<'|'<<spec.name<<':'<<spec.offset<<':'<<spec.weight_bytes;
        arithmetic<<"|resident-sequence-abi=1|ordered-routed-input-abi=1";
        if(roots_rax_attention_mesh_enabled())arithmetic<<"|attention="<<roots_rax_attention_mesh_identity();
        else if(roots_rax_attention_enabled())arithmetic<<"|attention=recursive-v2-parallel";
        const auto suffix=arithmetic.str();
        // Locate the owner independently of build/driver changes. A
        // compatibility mismatch must be explicit, never a cache fork.
        std::ostringstream geometry_key;
        geometry_key<<"RAX-OPERATION-OWNER-V3|"<<predictive<<'|'<<stride;
        for(const auto& spec:catalog_.specs)geometry_key<<'|'<<spec.name<<':'<<spec.offset<<':'<<spec.weight_bytes;
        const auto locator=persist::routing_identity(file_key,geometry_key.str(),"owner-v3");
        const auto schema=persist::routing_identity(file_key,geometry_key.str(),"RAX-INDEXED-OPERATION-RECORDS-V1");
        const auto owner_dir=operation_owner_root_/"operation-owner-v3"/locator;
        fs::create_directories(owner_dir);
        operation_owner_=std::make_unique<persist::OperationOwner>(owner_dir/"owner.raxref");
        auto chosen=operation_owner_->read();
        const bool already_pinned=bool(chosen);
        // Recovery is deliberately explicit: old opaque archive IDs
        // cannot prove model/build compatibility from file size alone.
        // Only a user-selected known-good archive can override the pin.
        if(const auto* reuse=roots::rax2::command::get("--reuse-archive");reuse&&*reuse){
            const fs::path candidate(reuse);
            const auto slot_name=candidate.parent_path().filename().string();
            need(candidate.filename()=="model.rax"&&fs::is_regular_file(candidate),"--reuse-archive requires an existing model.rax");
            if(slot_name.starts_with("slots-")){
                chosen={candidate.parent_path().parent_path().filename().string(),
                    decimal(std::string_view(slot_name).substr(6),1,UINT32_MAX)};
            }else{
                // Pre-capacity-family layout: obtain the slot count from
                // the v1 header, not from the length of the archive.
                persist::IndexedArchive::Header h{};
                std::ifstream f(candidate,std::ios::binary);
                const auto projections=catalog_.specs.size();
                need(bool(f.read(reinterpret_cast<char*>(h.data()),sizeof(h)))&&
                    h[0]==persist::IndexedArchive::magic&&h[1]==1&&
                    h[22]==persist::checksum(h.data(),sizeof(h)-8)&&
                    projections&&h[2]&&h[2]%projections==0&&h[2]/projections<=UINT32_MAX&&
                    h[3]==stride&&h[4]==0&&h[13]==catalog_.file_bytes,
                    "legacy operation archive layout does not match this model");
                chosen={slot_name,unsigned(h[2]/projections)};
            }
            need(fs::is_regular_file(candidate)&&fs::equivalent(candidate,persist::operation_archive_path(operation_owner_root_,chosen)),
                "--reuse-archive must identify an existing archive under the configured cache root");
            operation_owner_explicit_=true;
            std::cout<<"rax_operation_owner_override=yes user_selected_legacy_identity=yes path="<<candidate<<std::endl;
        }
        if(!chosen&&catalog_.heterogeneous){
            // The old capacity-family archives predate this mixed
            // catalog. Its structural owner is already derived from the
            // immutable source identity and ordered tensor directory.
            // Do not reread an entire multi-GB model just to search for
            // a legacy uniform archive that cannot match this catalog.
            chosen={schema,slots};
        }
        if(!chosen){
            const roots::rax2::ready::Groups geometry(catalog_.specs.size(),predictive,catalog_.experts(),catalog_.active_experts());
            chosen=persist::find_operation_owner(operation_owner_root_,schema,slots,catalog_.file_bytes,
                catalog_.specs.size(),stride,geometry.profile_bytes());
            if(!chosen)chosen={schema,slots};
        }
        auto path=persist::operation_archive_path(operation_owner_root_,chosen);
        if((already_pinned||operation_owner_explicit_)&&!fs::is_regular_file(path))
            throw std::runtime_error("pinned RAX archive missing; refusing to create an empty replacement: "+path.string());
        need(stride&&catalog_.specs.size()&&stride<=UINT64_MAX/catalog_.specs.size()/chosen.slots,
            "pinned RAX operation table extent");
        if(!operation_owner_explicit_&&!routed_startup_verification_){
            const auto* compact=std::getenv("ROOTS_RAX_COMPACT_ARCHIVE_MIB");
            const bool override_cap=compact&&*compact;
            // One-time migration only. Retain explicitly budgeted larger
            // owners and never compact diagnostic/package archives.
            // Automatic creation is bounded, but an existing owner is
            // evidence of useful reusable work. Do not silently rehash
            // it to 1 GiB on every return to a previously used catalog.
            // Migrate only on explicit request or real RAM pressure.
            const auto existing_bytes=std::uint64_t(chosen.slots)*stride*catalog_.specs.size();
            auto cap=override_cap?policy::parse_memo_mib(compact):
                (explicit_budget?budget:(memory_known&&existing_bytes>available?available:0));
            if(cap&&memory_known)cap=std::min(cap,available);
            if(cap&&explicit_budget)cap=std::min(cap,budget);
            const auto target=roots::rax2::operation_memo::slots_for(cap,catalog_.specs.size(),stride/4);
            if(override_cap&&cap&&!target)throw RequestError("compact budget cannot hold one record per projection");
            if(target&&target<chosen.slots&&fs::is_regular_file(path)){
                std::vector<std::pair<unsigned,unsigned>> record_geometry;
                for(const auto& spec:catalog_.specs)record_geometry.emplace_back(
                    unsigned(spec.ready_plan.input_bytes/4),unsigned(spec.ready_plan.id_bytes/4));
                const roots::rax2::ready::Groups geometry(catalog_.specs.size(),predictive,catalog_.experts(),catalog_.active_experts());
                try{
                    chosen=persist::compact_operation_owner(operation_owner_root_,chosen,target,catalog_.specs.size(),
                        stride,record_geometry,geometry.profile_bytes(),catalog_.file_bytes);
                    operation_owner_resized_=true;
                    path=persist::operation_archive_path(operation_owner_root_,chosen);
                }catch(const std::exception& ex){
                    // A failed automatic migration must not replace the
                    // live owner or prevent it from running if RAM permits.
                    if(override_cap)throw;
                    std::cerr<<"rax_operation_compact_deferred=yes reason="<<ex.what()<<std::endl;
                }
            }else if(adaptive_growth&&!explicit_budget&&!override_cap&&memory_known&&fs::is_regular_file(path)){
                namespace om=roots::rax2::operation_memo;
                const auto count=std::uint64_t(chosen.slots)*catalog_.specs.size();
                const roots::rax2::ready::Groups geometry(catalog_.specs.size(),predictive,catalog_.experts(),catalog_.active_experts());
                const auto maximum=om::slots_for(available/2,catalog_.specs.size(),stride/4);
                try{
                    // Inventory with the exact same header contract as
                    // Store restore, then release the Windows file handle.
                    const auto inventory=[&]{
                        persist::IndexedArchive archive(path,count,stride,0,geometry.profile_bytes(),
                            chosen.identity,catalog_.file_bytes);
                        if(archive.packaged())throw std::runtime_error("packaged owner");
                        return archive.operation_inventory();
                    }();
                    auto grown=om::growth_slots(chosen.slots,maximum,inventory.indexed,count);
                    std::cout<<"rax_operation_growth_plan=yes current_slots="<<chosen.slots
                        <<" indexed="<<inventory.indexed<<" capacity="<<count<<" readable="<<inventory.readable
                        <<" maximum_slots="<<maximum<<" target_slots="<<grown<<std::endl;
                    // Never overwrite another capacity sibling. Keep the
                    // aligned geometry if a previous migration left one.
                    if(grown>chosen.slots&&grown%chosen.slots==0){
                        while(grown>chosen.slots&&fs::exists(persist::operation_archive_path(
                            operation_owner_root_,{chosen.identity,grown,chosen.compatibility}))){
                            const auto next=std::uint64_t(grown)+chosen.slots;
                            if(next<=maximum)grown=unsigned(next);
                            else{grown=chosen.slots;break;}
                        }
                    }else while(grown>chosen.slots&&fs::exists(persist::operation_archive_path(
                        operation_owner_root_,{chosen.identity,grown,chosen.compatibility})))--grown;
                    if(grown>chosen.slots){
                        std::vector<std::pair<unsigned,unsigned>> record_geometry;
                        for(const auto& spec:catalog_.specs)record_geometry.emplace_back(
                            unsigned(spec.ready_plan.input_bytes/4),unsigned(spec.ready_plan.id_bytes/4));
                        chosen=persist::grow_operation_owner(operation_owner_root_,chosen,grown,catalog_.specs.size(),
                            stride,record_geometry,geometry.profile_bytes(),catalog_.file_bytes);
                        operation_owner_resized_=true;
                        path=persist::operation_archive_path(operation_owner_root_,chosen);
                    }else if(inventory.indexed>=count-count/4){
                        std::cout<<"rax_operation_growth_deferred=yes reason=capacity_or_existing_sibling current_slots="<<chosen.slots
                            <<" maximum_slots="<<maximum<<" indexed="<<inventory.indexed<<std::endl;
                    }
                }catch(const std::exception& ex){
                    // Host stderr is redirected to a temp file, even in
                    // verbose mode. Expose the actual failure on the
                    // startup diagnostic stream. Keep the original owner
                    // and the working adaptive admission path.
                    std::cout<<"rax_operation_growth_deferred=yes reason="<<ex.what()<<std::endl;
                }
            }else{
                std::cout<<"rax_operation_growth_skipped=yes adaptive="<<(adaptive_growth?"yes":"no")
                    <<" explicit_budget="<<(explicit_budget?"yes":"no")
                    <<" compact_override="<<(override_cap?"yes":"no")
                    <<" memory_known="<<(memory_known?"yes":"no")
                    <<" archive_exists="<<(fs::is_regular_file(path)?"yes":"no")<<std::endl;
            }
        }else{
            std::cout<<"rax_operation_growth_skipped=yes explicit_owner="<<(operation_owner_explicit_?"yes":"no")
                <<" qualification="<<(routed_startup_verification_?"yes":"no")<<std::endl;
        }
        const auto bytes=std::uint64_t(chosen.slots)*stride*catalog_.specs.size();
        if((memory_known&&bytes>available)||(explicit_budget&&bytes>budget))
            throw std::runtime_error("existing RAX operation archive requires "+std::to_string(bytes)+
                " bytes of mapped RAM; refusing to create a smaller cache. archive="+path.string()+
                " available_ram_after_reserve="+std::to_string(available)+
                " explicit_budget="+(explicit_budget?std::to_string(budget):std::string("none"))+
                "; free RAM or increase an explicitly configured memo budget.");
        const bool legacy_metadata=already_pinned&&!operation_owner_explicit_&&chosen.compatibility!=schema;
        chosen.compatibility=schema;
        if(legacy_metadata)
            std::cout<<"rax_operation_owner_metadata=legacy_schema_upgrade_pending archive="<<path<<std::endl;
        operation_owner_ref_=chosen;
        const auto planned_slots=slots;
        slots=chosen.slots;
        std::cout<<"rax_operation_owner="<<(already_pinned?"pinned":"bootstrap")
            <<" archive_exists="<<(fs::is_regular_file(path)?"yes":"no")<<" slots_per_tensor="<<slots
            <<" planned_slots_per_tensor="<<planned_slots<<" pinned_capacity_override="<<(slots!=planned_slots?"yes":"no")
            <<" record_bytes="<<stride<<" mapped_bytes="<<bytes
            <<" locator="<<locator<<" owner_ref="<<(owner_dir/"owner.raxref")<<" path="<<path
            <<" source_scan_bytes="<<source_scan_bytes<<" identity_ms="<<elapsed(identity_start)<<std::endl;
#endif
    }
#endif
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
            // Instruct models must also qualify the actual chat boundary and
            // several autoregressive steps, not only raw text and one token.
            if(chat_template_ok_){
                Qualification q;q.inputs=tokenize_chat("Write a simple Python class that records event times.");
                if(q.inputs.size()+8<=capacity_){
                    reset();Hook hook(catalog_,&oracle);
                    for(std::size_t i=0;i<q.inputs.size();++i){
                        const auto* logits=decode(hook,q.inputs[i]);(void)top_finite(logits,nv_);
                        q.logits.emplace_back(logits,logits+nv_);
                    }
                    for(unsigned i=0;i<8;++i){
                        const auto next=Token(top_finite(q.logits.back().data(),nv_));
                        if(llama_vocab_is_eog(vocab_,next))break;
                        q.inputs.push_back(next);
                        const auto* logits=decode(hook,next);(void)top_finite(logits,nv_);
                        q.logits.emplace_back(logits,logits+nv_);
                    }
                    std::cout<<"rax_chat_reference=yes compared_positions="<<q.inputs.size()<<std::endl;
                    teachers_.push_back(std::move(q));
                }
            }
            oracle.report();
        });
    }
    void qualify_prompt_memo(const Catalog& epoch,MappedExecutor& executor){
        if(!memo_||teachers_.empty())return;
        const auto& q=teachers_.front();
        if(q.inputs.size()<3)return;
        // Save a full prefix, then compare both remaining positions
        // with independent stock-projection teacher logits. This is
        // separate from the mandatory full startup qualification.
        const auto count=q.inputs.size()-2;
        reset();Hook hook(epoch,&executor);
        for(std::size_t i=0;i<count;++i)(void)decode(hook,q.inputs[i]);
        const bool saved=capture_prompt(q.inputs,count);
        reset();
        auto restored=saved?restore_prompt(q.inputs):0;
        std::uint64_t exact=0,total=0;
        if(restored==count){
            for(std::size_t i=count;i<q.inputs.size();++i){
                const auto* logits=decode(hook,q.inputs[i]);
                for(unsigned j=0;j<nv_;++j){
                    exact+=std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(q.logits[i][j]);
                    ++total;
                }
            }
        }
        memo_qualified_=restored==count&&total&&exact==total;
        memo_->clear();reset();
        std::cout<<"rax_prompt_memo_qualification="<<(memo_qualified_?"exact":"disabled")
            <<" exact_logits="<<exact<<" compared_logits="<<total
            <<" restored_prefix_tokens="<<restored<<" full_sequence_state=yes"<<std::endl;
    }
    void qualify(const Catalog& epoch,MappedExecutor& executor){
        // First qualify the ordinary execution route without the exact
        // result memo masking any shared-preparation operation.
        const auto* setting=std::getenv("ROOTS_RAX_ROUTED_PREPARED_REUSE");
        const bool candidate=!(setting&&std::string_view(setting)=="0");
        const auto before=executor.prepared_reuses();
        auto compare=[&](bool reuse){
            executor.set_qualification_paths(false,reuse);
            qualification_values_=0;
            for(const auto& q:teachers_){
                reset();Hook hook(epoch,&executor);
                for(std::size_t i=0;i<q.inputs.size();++i){
                    const auto* logits=decode(hook,q.inputs[i]);(void)top_finite(logits,nv_);
                    for(unsigned j=0;j<nv_;++j){
                        if(std::bit_cast<std::uint32_t>(logits[j])!=std::bit_cast<std::uint32_t>(q.logits[i][j]))return false;
                        ++qualification_values_;
                    }
                }
            }
            return qualification_values_>0;
        };
        bool exact=compare(candidate);
        const auto reuses=executor.prepared_reuses()-before;
        const bool admitted=candidate&&exact&&reuses;
        if(!exact&&candidate)exact=compare(false);
        need(exact,"resident API failed independent same-placement stock projection parity");
        executor.set_qualification_paths(true,admitted);
        std::cout<<"rax_routed_prepared_qualification="<<(admitted?"exact":"disabled")
            <<" reused_preparations="<<reuses<<" full_logits=yes"<<std::endl;
        // Tier 3 is separately qualified against the exact ordinary
        // path, with the top-tier whole-projection memo disabled.
        if(executor.allocate_partial_candidates()){
            executor.begin_partial_trial(false);
            const bool baseline=compare(admitted);
            executor.end_partial_trial();
            need(baseline,"hierarchical baseline stock parity");
            executor.begin_partial_trial(true);
            const bool partial_exact=compare(admitted);
            executor.end_partial_trial();
            executor.admit_partial_candidates(partial_exact);
            if(!partial_exact)need(compare(admitted),"hierarchical fallback stock parity");
            executor.set_qualification_paths(true,admitted);
        }
        if(catalog_.operation_memo_slots){
            // A one-token replay guarantees no intervening collision
            // within its layer-local record table. Verify the hit path
            // independently against the already recorded stock logits.
            const auto& q=teachers_.front();
            std::uint64_t exact=0;
            for(unsigned pass=0;pass<2;++pass){
                reset();Hook hook(epoch,&executor);
                const auto before=executor.operation_hits();
                const auto* logits=decode(hook,q.inputs.front());
                for(unsigned j=0;j<nv_;++j){
                    need(std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(q.logits.front()[j]),
                        "operation memo independent stock parity");
                    ++exact;
                }
                if(pass)need(executor.operation_hits()-before==catalog_.specs.size(),"operation memo hit qualification coverage");
            }
            std::cout<<"rax_operation_memo_qualification=exact exact_logits="<<exact
                <<" replayed_nodes="<<catalog_.specs.size()<<" ordered_ids=yes activation_bits=yes"<<std::endl;
        }
        qualify_prompt_memo(epoch,executor);
        reset();teachers_.clear();teachers_.shrink_to_fit();qualified_=true;
        std::cout<<"rax_api_qualification=exact_candidate exact_logits="<<qualification_values_
            <<" independent_stock_cuda_projection=yes full_stock_model_at_candidate_placement=no"
            <<" production_enabled=no"<<std::endl;
    }
public:
    ResidentModel(const char* path,const char* selection,llama_model_params mp,unsigned capacity,unsigned threads,unsigned batch_threads):
        catalog_(inspect_catalog(path,selection,unsigned(mp.n_gpu_layers),true)),source_(catalog_.fixed_resident()?nullptr:std::make_shared<Source>(path,catalog_.file_bytes)),
        threads_(threads),batch_threads_(batch_threads),requested_(catalog_.budget),
        limits_(policy::local_limits()),rule_(policy::rule_path()){
        need(catalog_.workers&&!catalog_.reference_layers,"retained API requires +workers and no reference placement override");
        // Validate policy before allocating a model.
        (void)policy::runtime_limits(limits_,rule_);
        cognition_model_=std::filesystem::u8path(path).filename().string();
        if(catalog_.fixed_resident()){
            need(!roots::rax2::command::enabled("--accept-cache-upgrade")&&!roots::rax2::command::get("--reuse-archive"),
                "cache upgrade/reuse currently applies to pinned routed operation archives only");
#ifdef _WIN32
            // Open the immutable source before loading weights. Exact
            // records use full content identity, never the cheap route hint.
            // Initially opt in: full content hashing and archive restore
            // have not yet passed the dense startup throughput gate.
            if(const auto* enabled=std::getenv("ROOTS_RAX_DENSE_PERSIST");enabled&&std::string_view(enabled)=="1"){
                const auto* dir=roots::rax2::command::get("--persist-dir");
                const auto* budget=roots::rax2::command::get("--operation-memo-mib");
                if((!dir||std::string_view(dir)!="0")&&(!budget||std::string_view(budget)!="0")){
                    try{
                        if(dir&&*dir)dense_persist_directory_=std::filesystem::u8path(dir)/"dense";
                        else if(const auto* local=std::getenv("LOCALAPPDATA"))
                            dense_persist_directory_=std::filesystem::u8path(local)/"Roots"/"RaxModelCache"/"v1"/"dense";
                        if(!dense_persist_directory_.empty())source_=std::make_shared<Source>(path,catalog_.file_bytes);
                    }catch(const std::exception& e){
                        dense_persist_directory_.clear();source_.reset();
                        std::cerr<<"rax_dense_memo_persistence=no reason="<<e.what()<<std::endl;
                    }
                }
            }
#endif
            try{initialize_dense(path,mp,capacity);}
            catch(const std::exception& e){
                if(!dense_pager_)throw;
                std::cerr<<"rax_dense_worker_fallback=yes phase=qualification reason="<<e.what()<<std::endl;
                retire_dense_model();vocab_=nullptr;nv_=0;qualification_values_=0;
                qualified_=false;dense_profile_="stock";dense_admission_reason_="not_evaluated";
                initialize_dense(path,mp,capacity,std::numeric_limits<unsigned>::max(),false);
            }
            return;
        }
        // @auto may use all transformer layers when omission frees enough
        // space. The old 30-layer suffix otherwise leaves ten Laguna blocks
        // on CPU even though their large routed weights can be paged.
        auto original_catalog=catalog_;
        const auto original_mp=mp;
        bool expanded_placement=false;
        const auto* expand=std::getenv("ROOTS_RAX_PAGED_ALL_GPU");
        if(catalog_.auto_budget&&catalog_.elastic_workers&&(!expand||std::string_view(expand)!="0")){
            std::unique_ptr<gguf_context,decltype(&gguf_free)> metadata(
                roots::model_bytes::metadata(path,gguf_init_params{true,nullptr}),gguf_free);
            if(metadata){
                const auto layers=roots::model::describe(metadata.get()).blocks;
                if(layers&&layers<unsigned(INT32_MAX)&&unsigned(mp.n_gpu_layers)<layers+1){
                    auto candidate=inspect_catalog(path,selection,layers+1,true);
                    if(!candidate.fixed_resident()&&candidate.weight_bytes>=catalog_.weight_bytes){
                        std::set<std::string> omitted;
                        for(const auto& spec:candidate.specs)omitted.insert(spec.name);
                        std::uint64_t core=0;
                        for(int64_t i=0;i<gguf_get_n_tensors(metadata.get());++i)
                            if(!omitted.count(gguf_get_tensor_name(metadata.get(),i)))
                                core=policy::add_saturated(core,gguf_get_tensor_size(metadata.get(),i));
                        const auto limits=policy::runtime_limits(limits_,rule_);
                        const auto free=roots::rax2::dense_memory::sample(free_gpu()).available();
                        // Conservative allowance for loader padding, KV and graphs;
                        // preserve a useful expert pool, not merely a loadable model.
                        const auto reserve=policy::add_saturated(limits.floor,512*policy::mib+
                            std::uint64_t(capacity)*256*1024);
                        const auto min_pool=std::max<std::uint64_t>(1024*policy::mib,candidate.weight_bytes/4);
                        const auto required=policy::add_saturated(core,policy::add_saturated(reserve,min_pool));
                        const bool fit=required<=free&&min_pool<=std::min(limits.cap,requested_);
                        std::cout<<"rax_paged_placement_preflight=yes gpu_layers="<<layers
                            <<" core_bytes="<<core<<" reserve_bytes="<<reserve<<" min_pool_bytes="<<min_pool
                            <<" available_bytes="<<free<<" fits="<<(fit?"yes":"no")<<std::endl;
                        if(fit){catalog_=std::move(candidate);mp.n_gpu_layers=int(layers+1);expanded_placement=true;}
                    }
                }
            }
        }
        // On a RootsMap with ample host headroom, begin immutable expert
        // reads before loading core tensors instead of serializing two
        // multi-GiB source passes. The worker owns a geometry snapshot.
        const auto* serial_start=std::getenv("ROOTS_RAX_SERIAL_STARTUP");
        const auto early_memory=roots::rax2::dense_memory::sample(free_gpu());
        // Both core and expert reads traverse the same RootsMap shards.
        // Overlapping the two multi-GiB passes can starve the core loader
        // (and pin RAM while it is still allocating). Until disjoint
        // source lanes are proven, use the context-overlap route for maps.
        const auto* early_override=std::getenv("ROOTS_RAX_EARLY_EXPERT_PRELOAD");
        const bool striped_source=std::filesystem::path(path).extension()==".rootsmap";
        const bool early_io=early_override?std::string_view(early_override)=="1":!striped_source;
        const bool early_allowed=early_io&&!routed_startup_verification_&&!catalog_.compact&&
            !(serial_start&&std::string_view(serial_start)=="1")&&
            early_memory.ram_valid&&
            std::min(early_memory.ram_available,early_memory.commit_available)>=
                // WorkerBacking allocates one immutable pinned slab set,
                // not two. Reserve its full extent plus core/OS headroom.
                policy::add_saturated(catalog_.weight_bytes,8ull*1024*policy::mib);
        std::cout<<"rax_early_expert_admission="<<(early_allowed?"yes":"no")
            <<" io_policy="<<(early_io?"overlap_core":"overlap_context")
            <<" available_ram="<<std::min(early_memory.ram_available,early_memory.commit_available)
            <<" required_ram="<<policy::add_saturated(catalog_.weight_bytes,8ull*1024*policy::mib)<<std::endl;
        std::future<std::unique_ptr<WorkerBacking>> early_backing;
        const auto early_start=Clock::now();
        if(early_allowed){
            Catalog snapshot=catalog_;
            early_backing=std::async(std::launch::async,[snapshot=std::move(snapshot),source=source_,path]{
                return std::make_unique<WorkerBacking>(snapshot,source,path);
            });
        }
        // The actual loader remains authoritative; if expanded placement
        // fails, release it and keep the original suffix.
        auto start=Clock::now();
        try{
            loaded_=load_omitted(path,catalog_,mp);
            if(expanded_placement){
                const auto free=roots::rax2::dense_memory::sample(free_gpu()).available();
                const auto floor=policy::runtime_limits(limits_,rule_).floor;
                need(free>=policy::add_saturated(floor,1024*policy::mib),"expanded paged placement left insufficient pool headroom");
            }
        }catch(const std::exception& e){
            if(!expanded_placement)throw;
            if(early_backing.valid()){
                try{early_backing.get();}catch(const std::exception&){}
            }
            loaded_=LoadedModel{};
            catalog_=std::move(original_catalog);mp=original_mp;
            std::cout<<"rax_paged_placement_retry=yes reason="<<e.what()<<std::endl;
            loaded_=load_omitted(path,catalog_,mp);
        }
        paged_model_layers_=unsigned(llama_model_n_layer(loaded_.model.get()));
        paged_gpu_layers_=std::min(paged_model_layers_,unsigned(mp.n_gpu_layers));
        std::cout<<"rax_paged_placement=yes gpu_layers="<<paged_gpu_layers_
            <<" cpu_layers="<<paged_model_layers_-paged_gpu_layers_<<" loader_gpu_layers="<<mp.n_gpu_layers<<std::endl;
        const double model_load_ms=elapsed(start);
        std::unique_ptr<WorkerBacking> completed_early;
        if(early_backing.valid()&&early_backing.wait_for(std::chrono::milliseconds(0))==std::future_status::ready){
            try{completed_early=early_backing.get();}
            catch(const std::exception& e){std::cerr<<"rax_early_expert_preload=no reason="<<e.what()<<std::endl;}
        }
        if(const char* setting=roots::rax2::command::get("--prompt-memo-mib")){
            const auto limit=policy::parse_memo_mib(setting);
            need(limit<=SIZE_MAX,"prompt memo addressable extent");
            // The separate elastic snapshot owner is opened only after
            // the projection archive has bound its original geometry.
            if(limit&&!elastic_kv_requested_)memo_=std::make_unique<roots::rax2::prompt::MultiMemo>(std::size_t(limit));
        }
        {
            const auto* setting=roots::rax2::command::get("--operation-memo-mib");
            const auto* package=roots::rax2::command::get("--persist-archive");
            const bool automatic=catalog_.ready_memo&&!(package&&*package)&&
                !roots::rax2::cognition::Trace::path()&&!roots::rax2::cognition::bridges::capture_enabled();
            // The default local owner measures headroom and retains a
            // context-sized reference. Explicit budgets and packages keep
            // their original geometry; explicit zero disables the memo.
            const auto* fixed_setting=std::getenv("ROOTS_RAX_OPERATION_MEMO_FIXED");
            const auto* adaptive_setting=std::getenv("ROOTS_RAX_OPERATION_MEMO_ADAPTIVE");
            const bool adaptive=automatic&&!setting&&
                !(fixed_setting&&std::string_view(fixed_setting)=="1")&&
                !(adaptive_setting&&std::string_view(adaptive_setting)=="0");
            const auto limit=setting?policy::parse_memo_mib(setting):(automatic?256*policy::mib:0);
            need(limit<=SIZE_MAX,"operation memo addressable extent");
            if(limit){
                need(catalog_.ready_memo,"operation memo requires retained ready mode");
                const auto stride=catalog_.memo_record_words();
                // Respect the exact user budget; never pin another context's
                // worth of operation results merely because RAM is available.
                // Expert slabs have not been allocated yet. Reserve their
                // full worst-case bytes, plus configurable OS headroom.
                const auto memory=roots::rax2::dense_memory::sample(free_gpu());
                const auto* reserve_setting=std::getenv("ROOTS_RAX_MEMO_RAM_RESERVE_MIB");
                const auto reserve=policy::add_saturated(completed_early?0:catalog_.weight_bytes,
                    reserve_setting?policy::parse_memo_mib(reserve_setting):2048*policy::mib);
                const auto physical=std::min(memory.ram_available,memory.commit_available);
                const auto available=memory.ram_valid&&physical>reserve?physical-reserve:0;
                const bool measured_adaptive=adaptive&&memory.ram_valid;
                // Bound newly sized automatic owners; the existing
                // pinned archive keeps its original geometry.
                const auto allowance=measured_adaptive?std::min<std::uint64_t>(available/4,1024*policy::mib):available;
                const auto seed=measured_adaptive?std::min(limit,allowance):limit;
                const auto fit=roots::rax2::operation_memo::context_capacity(seed,allowance,
                    catalog_.specs.size(),stride,capacity,!measured_adaptive);
                auto slots=fit.slots;
#ifdef _WIN32
                select_operation_owner(selection,mp,capacity,stride*4,slots,available,memory.ram_valid,setting!=nullptr,limit,measured_adaptive);
#endif
                catalog_.operation_memo_target_slots=fit.target_slots;
                catalog_.operation_memo_pressure_limited=slots<fit.target_slots;
                if(!slots){
                    throw std::runtime_error("operation memo budget cannot hold one record per projection; increase memo MiB");
                }else{
                    catalog_.operation_memo_slots=slots;
                    catalog_.operation_memo_bytes=std::uint64_t(slots)*stride*4*catalog_.specs.size();
                    std::cout<<"rax_operation_memo_configured=yes slots_per_tensor="<<slots
                        <<" ram_bytes="<<catalog_.operation_memo_bytes
                        <<" target_slots_per_tensor="<<fit.target_slots
                        <<" context_tokens="<<capacity<<" requested_bytes="<<limit
                        <<" available_ram_after_experts="<<available
                        <<" ram_pressure_limited="<<(catalog_.operation_memo_pressure_limited?"yes":"no")
                        <<" adaptive_allowance_bytes="<<allowance
<<<<<<< HEAD
                        <<" growth_allowance_bytes="<<(measured_adaptive?available/2:0)
                        <<" budget_policy="<<(measured_adaptive?"bootstrap_then_occupancy_growth":"fixed_owner_bytes")
=======
                        <<" record_bytes="<<stride*4<<" projection_count="<<catalog_.specs.size()
                        <<" resident_records_capacity="<<std::uint64_t(slots)*catalog_.specs.size()
                        <<" budget_policy="<<(measured_adaptive?"adaptive_context_headroom":"fixed_owner_bytes")
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                        <<" lookup_policy=all_projections_all_tokens"<<std::endl;
                }
            }else std::cout<<"rax_operation_memo_configured=no reason="<<(setting?"explicit_zero_budget":"not_applicable")<<std::endl;
        }
        if(roots::rax2::command::get("--reuse-archive"))
            need(bool(operation_owner_ref_),"cache upgrade/reuse requires a selected routed operation owner (no prompt memo, disabled persistence or zero operation budget)");
        if(const auto* setting=roots::rax2::command::get("--partial-memo-mib")){
            const auto budget=policy::parse_memo_mib(setting);
            need(budget<=SIZE_MAX,"partial memo addressable extent");
            if(!catalog_.compact&&!catalog_.heterogeneous&&!roots::rax2::cognition::Trace::path()&&
                !roots::rax2::cognition::bridges::capture_enabled())
                catalog_.partial_memo_budget=budget;
        }
        // Archive geometry depends on the model vocabulary/context, not
        // on a constructed llama context. Open the archive once, before
        // the single overlapping expert/context startup below.
        capacity_=capacity;vocab_=llama_model_get_vocab(loaded_.model.get());
        nv_=unsigned(llama_vocab_n_tokens(vocab_));need(nv_&&nv_<1000000,"resident vocabulary");
        if(elastic_kv_requested_){
            need(!memo_,"elastic KV retains device state directly; use --prompt-memo-mib 0");
            kv_owner_.reset(roots_kv_vmm_create());
            need(bool(kv_owner_),"Roots KV owner allocation");
        }
        if(const auto* width=roots::rax2::command::get("--routed-prefill-width");width&&*width)
            routed_prefill_width_=decimal(width,1,32);
        if(catalog_.compact)routed_prefill_width_=1;
        const auto archive_open_start=Clock::now();
        const char* prediction=std::getenv("ROOTS_RAX_CROSS_LAYER_PREDICT");
        const bool predictive=catalog_.elastic_workers&&!catalog_.heterogeneous&&prediction&&std::string_view(prediction)=="1";
        if(catalog_.ready_memo)ready_=std::make_unique<roots::rax2::ready::Groups>(catalog_.specs.size(),predictive,catalog_.experts(),catalog_.active_experts());
#ifdef _WIN32
        const char* dir=roots::rax2::command::get("--persist-dir");
        const char* explicit_archive=roots::rax2::command::get("--persist-archive");
        std::string default_dir;
        if(!dir&&(!explicit_archive||!*explicit_archive)){
            if(const auto* local=std::getenv("LOCALAPPDATA")){
                default_dir=(std::filesystem::path(local)/"Roots"/"RaxModelCache"/"v1").string();
                dir=default_dir.c_str();
            }
        }
        if(dir&&std::string_view(dir)=="0")dir=nullptr;
        const bool explicit_owner=explicit_archive&&*explicit_archive;
        // Routing is an advisory placement profile, not numeric output.
        // Keep its identity independent of the numerical build, memo slots,
        // context, thread count, driver and physical GPU allocation.
        if(ready_&&dir&&*dir&&!explicit_owner)try{
            std::ostringstream geometry;
            geometry<<"RAX_ROUTE_GEOMETRY_V2|"<<catalog_.experts()<<'|'<<catalog_.active_experts()
                <<'|'<<ready_->profile_bytes()<<'|'<<ready_->predictive();
            for(const auto& spec:catalog_.specs)geometry<<'|'<<spec.name<<':'<<spec.offset<<':'<<spec.weight_bytes;
            const auto file_key=source_->routing_profile_identity();
            const auto route_id=file_key.empty()?roots::rax2::persist::identity(*source_,catalog_.file_bytes,geometry.str(),"routing-only-v2"):
                roots::rax2::persist::routing_identity(file_key,geometry.str(),"routing-only-v2");
            const auto route_dir=std::filesystem::path(dir)/"routing-v2"/route_id;
            routing_persistent_=std::make_unique<roots::rax2::persist::Store>(route_dir,0,0,0,
                ready_->profile_bytes(),route_id,catalog_.file_bytes);
            auto profile=routing_persistent_->restore_profile(ready_->profile_bytes());
            bool restored=roots::rax2::persist::has_routing_heat(profile)&&ready_->restore_profile(profile);
            if(!restored){
                // Old archives do not expose the source hash separately.
                // Recover ONLY advisory heat from size/geometry-compatible
                // legacy files; never accept an exact operation or KV record
                // on that weaker identity. Explicit owner selection wins.
                auto legacy=roots::rax2::persist::recover_legacy_routing(
                    std::filesystem::path(dir),catalog_.file_bytes,ready_->profile_bytes(),
                    std::getenv("ROOTS_RAX_ROUTING_IMPORT"));
                if(!legacy.data.empty()){
                    restored=ready_->restore_profile(legacy.data);
                    if(restored){
                        (void)routing_persistent_->profile(ready_->profile(),true);
                        std::cout<<"rax_routing_profile_migrated=yes trust=legacy_geometry_hint numerical_records=no path="<<legacy.path<<std::endl;
                    }
                }
            }
            routing_persistent_->mark_profile_restored(restored);
            std::cout<<"rax_routing_profile_store=yes restored="<<(restored?"yes":"no")
                <<" independent_of_operation_capacity=yes path="<<routing_persistent_->archive_path()<<std::endl;
        }catch(const std::exception& e){
            routing_persistent_.reset();
            std::cerr<<"rax_routing_profile_store=no reason="<<e.what()<<std::endl;
        }
        if((dir&&*dir)||explicit_owner){
            try{
                int driver=0,version=0,device=0;cudaDeviceProp props{};
                ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&version));
                ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
                auto make_key=[&](unsigned slots,unsigned archive_context){
                    std::ostringstream key;key<<"RAXPERSIST1|"<<selection<<'|'<<archive_context<<'|'<<threads_<<'|'<<batch_threads_
                        <<'|'<<mp.n_gpu_layers<<'|'<<slots<<'|'<<driver<<'|'<<version
                        <<'|'<<props.major<<'|'<<props.minor<<'|'<<predictive;
                    key.write(reinterpret_cast<const char*>(&props.uuid),sizeof(props.uuid));
                    for(const auto* env:{"ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION"}){
                        const auto* value=std::getenv(env);key<<'|'<<env<<'='<<(value?value:"default");
                    }
                    for(const auto& spec:catalog_.specs)key<<'|'<<spec.name<<':'<<spec.offset<<':'<<spec.weight_bytes;
                    key<<"|resident-sequence-abi=1|ordered-routed-input-abi=1";
                    if(roots_rax_attention_mesh_enabled())key<<"|attention="<<roots_rax_attention_mesh_identity();
                    else if(roots_rax_attention_enabled())key<<"|attention=recursive-v2-parallel";
                    return key.str();
                };
                std::string_view numerical_build;
#ifdef ROOTS_RAX_STABLE_MEMO_ID
                numerical_build=roots::rax2::persist::numerical_build_id;
#endif
                const auto records=std::uint64_t(catalog_.operation_memo_slots)*catalog_.specs.size();
                // Routing heat affects admission order only, never arithmetic,
                // so it need not force a second full-model read on startup.
                const auto hint_key=(!explicit_owner)?source_->routing_profile_identity():std::string{};
                const bool hint_only=!records&&!memo_&&!hint_key.empty();
                // A capacity family binds the exact same model bytes,
                // numerical ABI, selected projections and execution settings.
                // Capacity alone can change, so sibling archives may be
                // rehashed without importing unqualified arithmetic.
                const bool family=records&&!explicit_owner;
                // An elastic KV context does not serialize a host KV
                // snapshot in this archive. Reuse its existing operation
                // family across context sizes without changing its header
                // or forcing a new full-model archive. The cheap file
                // identity below is ONLY a locator for the original
                // context; exact model/build identity is still computed.
                unsigned archive_context=capacity_;
                std::filesystem::path operation_alias;
                if(family&&!operation_owner_ref_&&!memo_&&!hint_key.empty()&&dir&&*dir){
                    const auto alias_id=roots::rax2::persist::routing_identity(hint_key,
                        make_key(0,0),"operation-context-alias-v1|"+std::string(numerical_build));
                    operation_alias=std::filesystem::path(dir)/"operation-context-v1"/alias_id;
                    std::error_code ec;
                    unsigned found=0;
                    for(std::filesystem::directory_iterator it(operation_alias,ec),end;!ec&&it!=end;it.increment(ec)){
                        const auto name=it->path().filename().string();
                        if(!name.starts_with("context-"))continue;
                        try{
                            const auto n=decimal(std::string_view(name).substr(8),1,UINT32_MAX);
                            if(!found||n<found)found=n;
                        }catch(const std::exception&){}
                    }
                    if(found)archive_context=found;
                }
                const auto key=make_key(catalog_.operation_memo_slots,archive_context);
                const auto family_key=family?make_key(0,archive_context)+"|operation-capacity-family-v1|kv="+
                    std::to_string(memo_?memo_->limit():0):key;
                const auto id=operation_owner_ref_?operation_owner_ref_.identity:
                    hint_only?roots::rax2::persist::routing_identity(hint_key,key,numerical_build):
                    roots::rax2::persist::identity(*source_,catalog_.file_bytes,family_key,numerical_build);
                auto cache_dir=dir&&*dir?std::filesystem::path(dir)/id:std::filesystem::path{};
                if(operation_owner_ref_){
                    cache_dir=roots::rax2::persist::operation_archive_path(operation_owner_root_,operation_owner_ref_).parent_path();
                }else if(family){
                    operation_family_identity_=id;
                    const auto root=cache_dir;
                    cache_dir/="slots-"+std::to_string(catalog_.operation_memo_slots);
                    // Select the most recently written sibling of a
                    // different capacity. The full archive header is
                    // independently checked when actually importing.
                    std::error_code ec;
                    std::filesystem::file_time_type newest{};
                    for(std::filesystem::directory_iterator it(root,ec),end;!ec&&it!=end;it.increment(ec)){
                        const auto name=it->path().filename().string();
                        if(!name.starts_with("slots-"))continue;
                        unsigned old_slots=0;
                        try{old_slots=decimal(std::string_view(name).substr(6),1,UINT32_MAX);}
                        catch(const std::exception&){continue;}
                        if(old_slots==catalog_.operation_memo_slots)continue;
                        const auto candidate=it->path()/"model.rax";
                        std::error_code probe;
                        if(!std::filesystem::is_regular_file(candidate,probe)||probe)continue;
                        const auto time=std::filesystem::last_write_time(candidate,probe);
                        if(!probe&&(operation_import_archive_.empty()||time>newest)){
                            newest=time;operation_import_archive_=candidate;operation_import_slots_=old_slots;
                        }
                    }
                }
                const auto* restore_setting=std::getenv("ROOTS_RAX_OPERATION_RESTORE_MIB");
                // The allocated owner is already RAM-budgeted. Restore every
                // retained record by default; a 1 GiB read cap would hide
                // the extra records after a successful growth migration.
                const auto requested_restore=restore_setting?policy::parse_memo_mib(restore_setting):0;
                const auto restore_budget=records&&!explicit_owner&&!operation_owner_explicit_&&!routed_startup_verification_&&requested_restore?
                    requested_restore:UINT64_MAX;
                persistent_=std::make_unique<roots::rax2::persist::Store>(
                    cache_dir,records,
                    records?catalog_.operation_memo_bytes/records:0,memo_?memo_->limit():0,
                    ready_?ready_->profile_bytes():0,id,catalog_.file_bytes,
                    explicit_owner?std::filesystem::path(explicit_archive):std::filesystem::path{},
                    records?256ull*1024*1024:roots::rax2::persist::IndexedArchive::max_payload,restore_budget);
                if(operation_owner_&&operation_owner_ref_){
<<<<<<< HEAD
                    // Store has opened the existing header and geometry.
                    // Only metadata changes; no replay, extra restore
                    // pass, or build approval.
                    operation_owner_->pin(operation_owner_ref_,operation_owner_explicit_||operation_owner_resized_);
=======
                    operation_owner_->pin(operation_owner_ref_,operation_owner_explicit_);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                    std::cout<<"rax_operation_owner_pinned=yes build_independent=yes archive="<<persistent_->archive_path()<<std::endl;
                }
                if(!operation_alias.empty()){
                    std::error_code alias_error;
                    std::filesystem::create_directories(operation_alias/("context-"+std::to_string(archive_context)),alias_error);
                    std::cout<<"rax_operation_context_alias="<<(alias_error?"unavailable":"yes")
                        <<" archive_context="<<archive_context<<" request_context="<<capacity_<<std::endl;
                }
                if(ready_&&!routing_persistent_){
                    bool restored=ready_->restore_profile(persistent_->restore_profile(ready_->profile_bytes()));
                    // Enabling exact records changes the archive geometry.
                    // Import existing hint-only routing heat when available
                    // rather than throwing away the previous hot set.
                    if(!restored&&records&&dir&&*dir&&!hint_key.empty()&&!explicit_owner){
                        const auto old_id=roots::rax2::persist::routing_identity(hint_key,make_key(0,archive_context),numerical_build);
                        const auto old_path=std::filesystem::path(dir)/old_id/"model.rax";
                        if(std::filesystem::is_regular_file(old_path))try{
                            roots::rax2::persist::IndexedArchive old(old_path,0,0,0,ready_->profile_bytes(),old_id,catalog_.file_bytes);
                            restored=ready_->restore_profile(old.restore_profile(ready_->profile_bytes()));
                            std::cout<<"rax_routing_profile_migrated="<<(restored?"yes":"no")<<std::endl;
                        }catch(const std::exception& e){std::cerr<<"rax_routing_profile_migration_failed="<<e.what()<<std::endl;}
                    }
                    persistent_->mark_profile_restored(restored);
                }
                std::cout<<"rax_persistent_cache=yes model_key="<<id<<" owner_local=yes identity_policy="<<(operation_owner_ref_?"pinned_model_schema":hint_only?"routing_hint_file_identity":numerical_build.empty()?"whole_host":"numerical_build")
                    <<" numerical_build="<<(numerical_build.empty()?std::string_view("whole_host"):numerical_build)
#ifdef ROOTS_RAX_STABLE_MEMO_ID
                    <<" operation_contract="<<roots::rax2::persist::operation_contract_id
#endif
                    <<" memo_slots_per_tensor="<<catalog_.operation_memo_slots<<" loader_gpu_layers="<<mp.n_gpu_layers<<std::endl;
                // Keep the actual filesystem path readable even when it
                // contains spaces. The protocol status uses the hex key.
                std::cout<<"rax_persistent_archive_path "<<persistent_->archive_path()<<std::endl;
                // The mapped routed model owns the same live mesh archive
                // and canonical IGF/Arc service as the dense model.
                if(kv_owner_&&roots_rax_attention_mesh_enabled()&&dir&&*dir)try{
                    const auto root=std::filesystem::path(dir);
                    if(const auto* canonical=roots::rax2::command::get("--kv-canonical");
                        canonical&&std::string_view(canonical)=="1")
                        native_index_=std::make_unique<roots::rax2::kv::live_cache::NativeIndex>(root/"native-kv-index",id);
                    if(const auto* setting=roots::rax2::command::get("--segment-memo-mib");
                        setting&&roots_rax_attention_tma_requested()){
                        const auto bytes=policy::parse_memo_mib(setting);
                        if(bytes&&bytes<=SIZE_MAX)
                            segment_memo_=std::make_unique<roots::rax2::kv_mesh::memo::Archive>(root/"recursive-segments",id,std::size_t(bytes));
                    }
                    std::cout<<"rax_routed_mesh_services=yes canonical_index="<<(native_index_?"yes":"no")
                        <<" segment_memo="<<(segment_memo_?"yes":"no")<<std::endl;
                }catch(const std::exception& e){std::cerr<<"rax_routed_mesh_services=no reason="<<e.what()<<std::endl;}

            }catch(const std::exception& e){
                persistent_.reset();
                if(explicit_owner||operation_owner_ref_)throw; // never silently discard a selected/pinned archive
                std::cerr<<"rax_persistent_cache=no reason=initialization_failed detail="<<e.what()<<std::endl;
            }
        }
#endif
        std::cout<<"rax_startup_archive_open_ms="<<elapsed(archive_open_start)<<std::endl;
         // Model metadata and non-expert tensors must exist before creating
        // a llama context. The independent immutable expert RAM backing
        // can now be populated concurrently with the guard and KV setup.
        // Keep llama graph creation on the owning decode thread; the RAM
        // worker uses its own scoped CUDA primary-context binding.
        const auto* serial_setting=std::getenv("ROOTS_RAX_SERIAL_STARTUP");
        const bool parallel=!(serial_setting&&std::string_view(serial_setting)=="1");
        // Conservative initial routed microbatch; explicit width=1 restores
        // the proven serial graph. Diagnostics retain their one-token oracle.
        unsigned routed_width=8;
        if(const auto* setting=std::getenv("ROOTS_RAX_ROUTED_PREFILL_WIDTH");setting&&*setting){
            routed_width=0;
            for(const char* p=setting;*p;++p){
                need(*p>='0'&&*p<='9'&&routed_width<=32,"invalid routed prefill width");
                routed_width=routed_width*10+unsigned(*p-'0');
            }
            need(routed_width>=1&&routed_width<=32,"routed prefill width must be 1..32");
        }
        catalog_.routed_prefill_width=(!catalog_.mapped||routed_startup_verification_||
            roots::rax2::cognition::Trace::path())?1:std::min(routed_width,capacity);
        const auto overlap_start=Clock::now();
        using BackingResult=std::pair<std::unique_ptr<WorkerBacking>,double>;
        auto preload=[this,path,&early_backing,&completed_early,early_start]()->BackingResult{
            const auto begin=Clock::now();
            std::unique_ptr<WorkerBacking> backing=std::move(completed_early);
            if(!backing&&early_backing.valid()){
                try{backing=early_backing.get();}
                catch(const std::exception& e){std::cerr<<"rax_early_expert_preload=no reason="<<e.what()<<std::endl;}
            }
            if(backing){
                backing->attach_operation_memo(catalog_,nullptr);
                std::cout<<"rax_early_expert_preload=yes overlapped_core_load=yes wall_ms="<<elapsed(early_start)<<std::endl;
            }else backing=std::make_unique<WorkerBacking>(catalog_,source_,path);
            return {std::move(backing),elapsed(begin)};
        };
        // The future is scoped to this constructor: on any failure its
        // destructor joins the worker before the model/catalog unwind.
        std::future<BackingResult> pending;
        if(parallel)pending=std::async(std::launch::async,preload);
        const auto guard_start=Clock::now();
        if(routed_startup_verification_)guard_stock(loaded_.model.get());
        const double guard_ms=routed_startup_verification_?elapsed(guard_start):0.0;
        const auto context_start=Clock::now();
<<<<<<< HEAD
        // Explicit opt-in during GPU validation; leave the proven fixed
        // context path unchanged for ordinary existing deployments.
        if(elastic_kv_requested_){
            need(!memo_,"elastic KV retains device state directly; set ROOTS_RAX_PROMPT_MEMO_MIB=0 to disable host snapshot memo");
            kv_owner_.reset(roots_kv_vmm_create());
            need(bool(kv_owner_),"Roots KV owner allocation");
        }
        context_=make_context(loaded_.model.get(),capacity,threads_,batch_threads_,kv_owner_.get(),
            catalog_.routed_prefill_width);
        std::cout<<"rax_routed_prefill_configured=yes batch_width="<<catalog_.routed_prefill_width
            <<" execution=token_sliced_projection graph_retirement=batch"<<std::endl;
=======
        context_=make_context(loaded_.model.get(),capacity,threads_,batch_threads_,kv_owner_.get(),routed_prefill_width_);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        if(kv_owner_){
            initialize_kv_owner(kv_owner_.get(),"paged_routed");
        }
        const double context_ms=elapsed(context_start);
        const double load_ms=elapsed(start);
        const auto join_start=Clock::now();
        auto prepared=parallel?pending.get():preload();
        const double join_ms=elapsed(join_start);
        backing_=std::move(prepared.first);
        const double overlap_ms=elapsed(overlap_start);
        // Emit complete records on the owner after the worker joins so
        // concurrent diagnostic writes cannot corrupt protocol records.
        std::cout<<"rax_api_model_loaded=yes omitted_bytes="<<loaded_.omission.omitted_bytes
            <<" original_reads_skipped="<<loaded_.omission.skipped_bytes
            <<" context_capacity="<<capacity_<<" load_ms="<<load_ms
            <<" packed_format="<<catalog_.packed_format()<<std::endl;
        std::cout<<"rax_parallel_startup="<<(parallel?"yes":"no")
            <<" model_load_ms="<<model_load_ms<<" guard_ms="<<guard_ms
            <<" context_ms="<<context_ms<<" expert_backing_ms="<<prepared.second
            <<" backing_join_ms="<<join_ms<<" overlapped_phase_ms="<<overlap_ms
            <<" total_before_qualification_ms="<<elapsed(start)<<std::endl;
        configure_segment_memo(path);
        configure_independent_prompt_memo();
        probe_chat_template();
        // Stock-oracle replays are explicit diagnostics, not an admission
        // requirement for an existing exact numerical archive.
        if(routed_startup_verification_)build_reference();
    }
    ResidentModel(const ResidentModel&)=delete;ResidentModel& operator=(const ResidentModel&)=delete;
    unsigned context_capacity()const noexcept{return capacity_;}
    unsigned vocab_size()const noexcept{return nv_;}
    bool dense()const noexcept{return catalog_.dense;}
    bool fixed_resident()const noexcept{return catalog_.fixed_resident();}
    std::uint64_t expert_bytes()const noexcept{return catalog_.fixed_resident()?0:catalog_.pool_slot_bytes();}
    std::uint64_t source_bytes()const noexcept{return backing_?backing_->source_bytes():0;}
    std::uint64_t qualification_values()const noexcept{return qualification_values_;}
    std::vector<Token> tokenize(std::string_view prompt)const{
        if(prompt.empty()||prompt.size()>65536||prompt.find('\0')!=std::string_view::npos)
            throw RequestError("prompt extent");
        std::vector<Token> tokens(prompt.size()+64);
        const int n=llama_tokenize(vocab_,prompt.data(),int(prompt.size()),tokens.data(),int(tokens.size()),true,false);
        if(n<=0||std::size_t(n)>capacity_)throw RequestError("prompt exceeds context");
        tokens.resize(n);return tokens;
    }
    // External evidence is ordinary continuation text, never a new BOS
    // or parsed role/control token sequence.
    std::vector<Token> tokenize_knowledge(std::string_view text)const{
        if(text.empty()||text.size()>131072)return {};
        std::vector<Token> ids(text.size()+64);
        const int n=llama_tokenize(vocab_,text.data(),int(text.size()),ids.data(),int(ids.size()),false,false);
        if(n<=0||std::size_t(n)>ids.size())return {};
        ids.resize(n);return ids;
    }
    // The old /completion path remains literal raw text. Formatted
    // prompts explicitly parse special tokens; avoid double BOS and
    // do not append an automatic EOS at the assistant boundary.
    std::vector<Token> tokenize_formatted(std::string_view prompt)const{
        if(prompt.empty()||prompt.size()>65536||prompt.find('\0')!=std::string_view::npos)
            throw RequestError("formatted prompt extent");
        std::vector<Token> tokens(prompt.size()+64);
        const int n=llama_tokenize(vocab_,prompt.data(),int(prompt.size()),tokens.data(),int(tokens.size()),false,true);
        if(n<=0||std::size_t(n)>tokens.size())throw RequestError("formatted tokenization failed");
        tokens.resize(n);
        const auto bos=llama_vocab_bos(vocab_);
        if(llama_vocab_get_add_bos(vocab_)&&tokens.front()!=bos){
            need(bos>=0&&unsigned(bos)<nv_,"invalid required BOS");
            tokens.insert(tokens.begin(),bos);
        }
        if(tokens.size()>capacity_)throw RequestError("formatted prompt exceeds context");
        return tokens;
    }
    bool chat_template_supported()const noexcept{return chat_template_ok_;}
    std::vector<Token> tokenize_chat(std::string_view prompt)const{
        if(prompt.empty()||prompt.size()>65536||prompt.find('\0')!=std::string_view::npos)
            throw RequestError("chat prompt extent");
        std::string rendered;
        try{
            rendered=roots::rax2::chat::render(loaded_.model.get(),std::string(prompt));
        }catch(const std::exception&){
            // Do not echo template exception text for submitted user
            // messages. Never fall back to raw text or guessed markers.
            throw ChatTemplateError("embedded chat template render failed");
        }
        return tokenize_formatted(rendered);
    }
    // Read-only admission probe for Lotus. Render the exact canonical
    // template without dropping turns, changing live KV, or touching weights.
    unsigned history_probe_tokens(std::string_view json)const{
        if(json.empty()||json.size()>65536||json.find('\0')!=std::string_view::npos)
            throw RequestError("chat history extent");
        std::string rendered;
        try{rendered=roots::rax2::chat::render_history(loaded_.model.get(),std::string(json),0);}
        catch(const std::exception&){throw ChatTemplateError("embedded history render failed");}
        if(rendered.empty())throw RequestError("empty chat history");
        try{return unsigned(tokenize_formatted(rendered).size());}
        catch(const RequestError&){return 0;} // does not fit native extent/context
    }
    std::vector<Token> tokenize_history(std::string_view json,unsigned requested){
        chat_render_candidate_.clear();
        auto history_tokens=[&](const std::string& rendered){
            // A byte-equivalent independently tokenized suffix is not
            // necessarily the canonical sequence for the whole template.
            // Always tokenize the actual rendered conversation once.
            // generate() still reuses the exact live token prefix; a
            // changed BPE/control boundary takes the ordinary cold path.
            auto ids=tokenize_formatted(rendered);
            if(!live_chat_all_tokens_.empty()){
                const auto common=std::size_t(std::mismatch(live_chat_all_tokens_.begin(),
                    live_chat_all_tokens_.end(),ids.begin(),ids.end()).first-live_chat_all_tokens_.begin());
                std::cout<<"rax_chat_suffix_reuse="<<(common==live_chat_all_tokens_.size()&&common<ids.size()?"yes":"no")
                    <<" previous_tokens="<<live_chat_all_tokens_.size()
                    <<" matched_tokens="<<common<<" input_tokens="<<ids.size()
                    <<" boundary=canonical_template_tokens"<<std::endl;
            }
            return ids;
        };
        if(json.empty()||json.size()>65536||json.find('\0')!=std::string_view::npos)
            throw RequestError("chat history extent");
        // Keep complete recent turns and reserve room for the next answer.
        // This is a minimum available budget, not a generation ceiling.
        const unsigned reserve=requested?requested:std::min(512u,capacity_/4);
        for(unsigned dropped=0;;++dropped){
            std::string rendered;
            try{rendered=roots::rax2::chat::render_history(loaded_.model.get(),std::string(json),dropped);}
            catch(const std::exception&){throw ChatTemplateError("embedded history render failed");}
            if(rendered.empty())break;
            try{
                auto ids=history_tokens(rendered);
                if(ids.size()<capacity_&&reserve<=capacity_-ids.size()){
                    chat_render_candidate_=std::move(rendered);return ids;
                }
            }catch(const RequestError&){}
        }
        // If the latest prompt itself is large, do not impose the preferred
        // answer reserve; use whatever context remains in automatic mode.
        if(!requested){
            for(unsigned dropped=0;;++dropped){
                auto rendered=roots::rax2::chat::render_history(loaded_.model.get(),std::string(json),dropped);
                if(rendered.empty())break;
                try{auto ids=history_tokens(rendered);if(ids.size()<capacity_){
                    chat_render_candidate_=std::move(rendered);return ids;
                }}
                catch(const RequestError&){}
            }
        }
        throw RequestError("chat history and prediction budget exceed context");
    }
    std::vector<Token> tokenize_mode(std::string_view prompt,std::string_view mode)const{
        if(mode=="raw")return tokenize(prompt);
        if(mode=="chat")return tokenize_chat(prompt);
        if(mode=="formatted")return tokenize_formatted(prompt);
        throw RequestError("unknown prompt mode");
    }
    void validate(const std::vector<Token>& tokens,unsigned n)const{
        if(!n||tokens.empty()||tokens.size()>capacity_||n>capacity_-tokens.size())
            throw RequestError("prompt and prediction count exceed context");
        for(auto t:tokens)if(t<0||unsigned(t)>=nv_)throw RequestError("invalid token ID");
    }
    policy::Plan plan(std::uint64_t current_pool=0)const{
        auto limits=policy::runtime_limits(limits_,rule_);
        return policy::plan(policy::add_saturated(free_gpu(),current_pool),catalog_.pool_budget_bytes(),
            catalog_.pool_slot_bytes(),requested_,limits,current_pool?0:
                policy::add_saturated(std::max(overhead_,policy::add_saturated(catalog_.mapped_overhead(),16*policy::mib)),
                    segment_row_budget_));
    }

private:
    // One admission service for paged and dense models. The archive key
    // is a namespace, not a substitute for hashing actual Q/K/V bytes.
    // Never scan the entire GGUF again just to open this optional cache.
    void configure_segment_memo(const char* path){
        if(segment_memo_||!roots_rax_attention_mesh_enabled()||
            !roots_rax_attention_tma_requested()||routed_startup_verification_)return;
        try{
            const auto* setting=std::getenv("ROOTS_RAX_SEGMENT_MEMO_MIB");
            segment_explicit_=setting&&*setting;
            const auto requested=segment_explicit_?policy::parse_memo_mib(setting):8ull*policy::mib;
            if(!requested)return;
            const auto* dir=std::getenv("ROOTS_RAX_PERSIST_DIR");
            if(dir&&std::string_view(dir)=="0")return;
            int device=0;cudaDeviceProp props{};
            ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
            if(props.major<9)return;
            const auto available=roots::rax2::dense_memory::sample(free_gpu()).available();
            const auto limits=policy::runtime_limits(limits_,rule_);
            const auto budget=roots::rax2::mesh::services::plan_memo(available,limits.floor,requested);
            if(!budget.segment_bytes){
                std::cout<<"rax_segment_memo_admission=no reason=memory_headroom"<<std::endl;return;
            }
            namespace fs=std::filesystem;
            const auto* local=std::getenv("LOCALAPPDATA");
            const fs::path root=dir&&*dir?fs::u8path(dir):
                (local&&*local?fs::u8path(local):fs::temp_directory_path())/"Roots"/"RaxModelCache"/"v1";
            const auto file=fs::absolute(fs::u8path(path)).lexically_normal();
            std::ostringstream key;key<<"mesh-content-namespace-v1|"<<file.string()<<"|"<<catalog_.file_bytes
                <<"|"<<fs::last_write_time(file).time_since_epoch().count()
                <<"|"<<props.major<<"|"<<props.minor<<"|"<<roots_rax_attention_mesh_identity();
            segment_memo_=std::make_unique<roots::rax2::kv_mesh::memo::Archive>(
                root/"recursive-segments",key.str(),std::size_t(budget.segment_bytes));
            segment_row_budget_=std::size_t(budget.row_bytes);
            roots_kv_vmm_configure_memo(kv_owner_.get(),segment_row_budget_);
            std::cout<<"rax_segment_memo_admission=yes bytes="<<segment_memo_->bytes()
                <<" row_budget_bytes="<<segment_row_budget_<<" policy="<<(segment_explicit_?"explicit_prefill":"adaptive_prefill")
                <<" route="<<(catalog_.fixed_resident()?"dense":"paged")<<std::endl;
        }catch(const std::exception& e){
            segment_memo_.reset();segment_row_budget_=0;
            std::cerr<<"rax_segment_memo_admission=no reason="<<e.what()<<std::endl;
        }
    }
    void configure_independent_prompt_memo(){
#ifdef ROOTS_RAX_STABLE_MEMO_ID
        if(!kv_owner_||memo_||!persistent_||!operation_owner_ref_||operation_owner_explicit_||
            routed_startup_verification_||!source_||roots::rax2::cognition::Trace::path()||
            roots::rax2::cognition::bridges::capture_enabled())return;
        const auto* setting=std::getenv("ROOTS_RAX_PROMPT_MEMO_MIB");
        // Explicit zero is respected. Existing nonelastic snapshot owners
        // are not migrated or resized by this service.
        if(setting&&policy::parse_memo_mib(setting)==0)return;
        try{
            namespace persist=roots::rax2::persist;
            const auto ram=roots::rax2::dense_memory::sample(free_gpu());
            constexpr std::size_t maximum=64ull*1024*1024;
            const auto cap=setting?std::size_t(std::min<std::uint64_t>(maximum,policy::parse_memo_mib(setting))):maximum;
            if(cap<1024*1024||(ram.ram_valid&&std::min(ram.ram_available,ram.commit_available)<8*cap))return;
            const auto file_key=source_->routing_profile_identity();
            if(file_key.empty()||operation_owner_root_.empty())return;
            int driver=0,runtime=0,device=0;cudaDeviceProp props{};
            ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&runtime));
            ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
            std::ostringstream key;
            key<<"elastic-full-sequence-prompt-v1|"<<operation_owner_ref_.identity
                <<"|"<<capacity_<<"|"<<nv_<<"|"<<cap<<"|"<<paged_gpu_layers_<<"|"<<threads_<<"|"<<batch_threads_
                <<"|"<<driver<<"|"<<runtime<<"|"<<props.major<<"|"<<props.minor
                <<"|"<<roots_rax_attention_mesh_identity();
            key.write(reinterpret_cast<const char*>(&props.uuid),sizeof(props.uuid));
            for(const auto* env:{"ROOTS_RAX_ATTENTION","ROOTS_RAX_MESH_TMA","ROOTS_RAX_MESH_TMA_MMA",
                    "ROOTS_RAX_MESH_RESIDENCY","ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION",
                    "ROOTS_RAX_ROUTED_PREPARED_REUSE"}){
                const auto* value=std::getenv(env);key<<"|"<<env<<"="<<(value?value:"default");
            }
            // Bind the immutable model owner's identity, source generation,
            // full numerical build and sequence geometry. No new GGUF scan.
            const auto id=persist::routing_identity(file_key,key.str(),persist::numerical_build_id);
            auto store=std::make_unique<persist::Store>(operation_owner_root_/"prompt-sequences"/id,
                0,0,cap,0,id,catalog_.file_bytes);
            auto cache=std::make_unique<roots::rax2::prompt::MultiMemo>(cap);
            store->restore_kv(capacity_,nv_,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
                if(!cache->prepare(input,count,n))return false;
                std::memcpy(cache->write_data(),data,n);return cache->commit(n);
            });
            memo_=std::move(cache);prompt_persistent_=std::move(store);independent_prompt_memo_=true;
            std::cout<<"rax_prompt_checkpoint_admission=yes bytes="<<cap
                <<" restored="<<prompt_persistent_->kv_restored()
                <<" archive="<<prompt_persistent_->archive_path()<<std::endl;
        }catch(const std::exception& e){
            std::cerr<<"rax_prompt_checkpoint_admission=no reason="<<e.what()<<std::endl;
        }
#endif
    }
    static void initialize_kv_owner(roots_kv_vmm_owner* owner,const char* route){
        const auto initial=roots_kv_vmm_query(owner);
        if(!initial.buffers||initial.fallback_buffers){
            std::cerr<<"rax_kv_owner=vmm_unavailable model_route="<<route
                <<" reason="<<(!initial.buffers?"no_eligible_cuda_kv_buffers":"cuda_virtual_reservation_failed")
                <<" buffers="<<initial.buffers<<" fallback_buffers="<<initial.fallback_buffers<<std::endl;
            throw std::runtime_error("Roots elastic KV unavailable: no qualified CUDA KV backing; see rax_kv_owner diagnostic");
        }
        need(roots_kv_vmm_commit(owner,256),"Roots initial KV physical commitment failed");
        const auto stats=roots_kv_vmm_query(owner);
        std::cout<<"rax_kv_owner=vmm model_route="<<route
            <<" reserved_bytes="<<stats.reserved_bytes<<" committed_bytes="<<stats.committed_bytes
            <<" buffers="<<stats.buffers<<" prepared_cells="<<stats.prepared_cells<<std::endl;
    }
    // Grow only at retired token boundaries, before the next graph can
    // touch its new padded KV rows. Clean expert GPU copies yield first.
    void grow_live_kv(Executor* executor,std::size_t token_count){
        if(!kv_owner_)return;
        const auto before=roots_kv_vmm_query(kv_owner_.get());
        if(token_count<=before.prepared_cells)return;
        const unsigned cells=unsigned((token_count+255)/256*256);
        const auto limits=policy::runtime_limits(limits_,rule_);
        auto* mapped=dynamic_cast<MappedExecutor*>(executor);
        bool committed=false;
        // Windows allocation granularity, driver bookkeeping and free
        // VRAM samples may move during KV page commitment. Reclaim clean
        // expert copies with margin, retry only at a retired token boundary.
        for(unsigned attempt=0;attempt<4;++attempt){
            const auto required=roots_kv_vmm_required(kv_owner_.get(),cells);
            if(required==SIZE_MAX)throw RequestError("KV commitment plan failed");
            // Padded token coverage can advance inside already committed
            // physical pages. Do not sample the memory floor or evict
            // experts for a logical-only advance (required == 0).
            if(!required){
                if(!roots_kv_vmm_commit(kv_owner_.get(),cells))
                    throw RequestError("Roots KV logical page advance failed");
                committed=true;break;
            }
            auto free=roots::rax2::dense_memory::sample(free_gpu()).available();
            const auto margin=(64ull<<20)*(attempt+1);
            const auto target_free=policy::add_saturated(limits.floor,policy::add_saturated(required,margin));
            if(free<target_free&&mapped&&mapped->elastic_pool()){
                const auto one=catalog_.pool_slot_bytes();
                const auto pool=mapped->pool_bytes();
                const auto deficit=target_free-free;
                const auto slots=deficit/one+(deficit%one!=0);
                const auto target=slots>=pool/one?0:pool-slots*one;
                if(target<pool)mapped->resize_pool(target);
                free=roots::rax2::dense_memory::sample(free_gpu()).available();
            }
            if(free<limits.floor||required>free-limits.floor)
                throw RequestError("insufficient VRAM for additional resident KV pages");
            if(roots_kv_vmm_commit(kv_owner_.get(),cells)){committed=true;break;}
            if(!mapped||!mapped->elastic_pool()||!mapped->pool_bytes())break;
        }
        if(!committed)throw RequestError("Roots KV physical page commitment failed");
        const auto after=roots_kv_vmm_query(kv_owner_.get());
        std::cout<<"rax_kv_growth=yes prepared_cells="<<after.prepared_cells
            <<" added_bytes="<<after.committed_bytes-before.committed_bytes
            <<" committed_bytes="<<after.committed_bytes
            <<" reserved_bytes="<<after.reserved_bytes<<std::endl;
    }
    // One generation implementation is shared by HTTP requests and
    // the independent stock/mapped diagnostic. The observer receives
    // logits immediately after each actual decoded input token.
    using Observer=std::function<void(std::size_t,Token,const float*)>;
    using TokenSink=std::function<void(std::string_view)>;
    Completion generate(const Catalog& epoch,Executor* executor,const std::vector<Token>& input,unsigned n,
                        const Observer& observe={},bool use_memo=false,const TokenSink& sink={},bool retain_chat=false,bool batch_prefill=false,
                        roots::rax2::knowledge::Session* knowledge=nullptr,bool sample_request=false,bool stop_on_action_end=false){
        validate(input,n);
        std::optional<RequestSampler> sampler;
        std::optional<AnchoredSampler> anchored;
        if(sample_request&&!observe&&!roots::rax2::cognition::active){
            const auto seed=request_sampling_seed();
            if(request_full_sampling()){
                const auto config=request_sampling_config();
                sampler.emplace(seed,config);
                std::cout<<"rax_sampling mode=sample seed="<<seed<<" temperature="<<config.temperature
                    <<" top_k="<<config.top_k<<" top_p="<<config.top_p<<" exact_top_k=yes"<<std::endl;
            }else{
                anchored.emplace(seed,n);
                std::cout<<"rax_sampling mode=anchored seed="<<seed<<" variant="<<anchored->variant()
                    <<" branch_after="<<anchored->branch_after()<<" max_divergences=1"<<std::endl;
            }
        }
        const auto attention_before=roots_rax_attention_query();
        // Captured decode graphs must never retain a memo-enabled kernel.
        // Bind the segment table only during the direct final prompt step.
        roots_rax_mesh_memo_scope segment_scope(roots::rax2::kv_mesh::memo::Table{});
        // Graph captures retain the same table pointer. A device flag
        // gates hashing, so a stochastic continuation does not rebuild
        // the key tree on every token or require graph recapture.
        const bool segment_window=segment_memo_&&!observe&&!knowledge&&
            !roots::rax2::cognition::active&&
            (segment_explicit_||roots::rax2::mesh::services::memo_prefill(input.size()));
        roots_kv_vmm_configure_memo(kv_owner_.get(),segment_row_budget_);
        roots_kv_vmm_memo_window(kv_owner_.get(),false);
        if(segment_memo_)segment_memo_->set_window(false);
        bool segment_tail_active=false;
        const auto segment_before=segment_window?segment_memo_->stats():roots::rax2::kv_mesh::memo::Stats{};
        const bool live=retain_chat&&!observe&&!roots::rax2::cognition::active;
        auto rendered_candidate=std::move(chat_render_candidate_);
        chat_render_candidate_.clear();
        bool text_identity=live&&!knowledge&&!catalog_.fixed_resident()&&!rendered_candidate.empty();
        // Record the actual fed order, including evidence, for later prefix checks.
        std::vector<Token> knowledge_history;
        if(knowledge)knowledge_history=input;
        std::size_t position=0;
        const float* logits=nullptr;auto start=Clock::now();
        const bool report_startup=epoch.fixed_resident()&&!qualified_;
        auto last_progress=start;
        auto progress=[&](const char* stage,std::size_t done,std::size_t total,bool force=false){
            const bool lotus_prefill=stop_on_action_end&&std::string_view(stage)=="prefill";
            if(!report_startup&&!lotus_prefill)return;
            const auto now=Clock::now();
            if(!force&&std::chrono::duration_cast<std::chrono::milliseconds>(now-last_progress).count()<1500)return;
            last_progress=now;
            if(lotus_prefill){
                std::cout<<"rax_api_progress stage=prefill completed="<<done<<" total="<<total
                    <<" elapsed_ms="<<elapsed(start)<<std::endl;
            }else std::cout<<"rax_startup_progress=yes phase="<<dense_startup_phase_<<" stage="<<stage
                <<" completed="<<done<<" total="<<total<<std::endl;
        };
        // Only reuse an exact, fully decoded prefix. No partial SWA rollback,
        // context copying, or speculative use of stale KV on a template mismatch.
        if(live&&!live_chat_prefix_.empty()){
            const auto cached=live_chat_prefix_.size();
            const auto common=std::size_t(std::mismatch(live_chat_prefix_.begin(),live_chat_prefix_.end(),
                input.begin(),input.end()).first-live_chat_prefix_.begin());
            const auto maxpos=llama_memory_seq_pos_max(llama_get_memory(context_.get()),0);
            if(common==cached&&cached<input.size()&&maxpos==llama_pos(cached-1))position=cached;
            std::cout<<"rax_live_chat_kv="<<(position?"reused":"cold")
                <<" cached_tokens="<<cached<<" matched_tokens="<<common
                <<" input_tokens="<<input.size()<<" gpu_kv_position="<<maxpos
                <<" prefill_tokens="<<input.size()-position
                <<" reason="<<(position?"exact_prefix":common!=cached?"prefix_changed":
                    cached>=input.size()?"no_new_tokens":"kv_position_changed")<<std::endl;
        }
        if(!position)reset();
        live_chat_prefix_.clear();live_chat_all_tokens_.clear();live_chat_rendered_.clear();
        // Publish new identity only on successful generation.
        Hook hook(epoch,executor);Completion out;out.prompt_tokens=unsigned(input.size());
        out.prefill_tokens_reused=unsigned(position);
        out.live_chat_reused=unsigned(position);
        if(!position&&use_memo&&memo_qualified_&&(!independent_prompt_memo_||(!observe&&!knowledge&&
                !roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()))){
            const auto begin=Clock::now();
            position=restore_prompt(input,executor);
            out.prompt_memo_restore_ms=elapsed(begin);
            out.prefill_tokens_reused=unsigned(position);
            if(position){++memo_hits_;memo_reused_tokens_+=position;}
        }
        // Install after any state restore. Observers, cognition and
        // knowledge retain the full-logit path; only ordinary sampling
        // requests can suppress the full vocabulary transfer.
        const bool compact_allowed=sampler&&!observe&&!knowledge&&qualified_&&!dense_audit_&&
            !roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()&&
            sampler->candidate_limit(nv_)>1&&sampler->candidate_limit(nv_)<nv_;
        const std::size_t routed_tail=use_memo&&memo_qualified_?2:1;
        const bool routed_batch=batch_prefill&&executor&&epoch.routed_prefill_width>1&&
            !observe&&!roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()&&
            position+routed_tail+1<input.size();
        // Backend sampling supports one output per sequence. The routed
        // batch materializes every output row to prevent last-layer cropping.
        // Reattach top-k only for the final prompt token and decode.
        bool backend_top_k=backend_top_k_.configure(context_.get(),
            compact_allowed&&!routed_batch?sampler->candidate_limit(nv_):0);
        if(sampler)std::cout<<"rax_sampling_backend="<<(backend_top_k?"graph_top_k":"host_top_k")
            <<" seed_owner=request candidate_limit="<<sampler->candidate_limit(nv_)<<std::endl;
        progress("prefill",position,input.size(),true);
        // Commit the prompt's required pages once rather than repeatedly
        // evicting experts at every 256-token logical boundary.
        if(routed_prefill_qualified_&&executor&&input.size()>position+1)
            grow_live_kv(executor,input.size());
        struct MemoWindowEnd{
            DenseMemo* memo;
            ~MemoWindowEnd(){if(memo)memo->set_window(false);}
        } memo_window_end{dense_memo_.get()};
        struct StockWindowEnd{
            roots::rax2::stock_memo::Cache* memo;
            ~StockWindowEnd(){if(memo)memo->set_window(false);}
        } stock_window_end{stock_memo_.get()};
        if(stock_memo_)stock_memo_->set_window(false);
        if(dense_memo_)dense_memo_->set_window(false);
        const bool full_dense_memo=dense_memo_&&dense_exact_cache_requested();
        const bool full_scope=(qualified_||native_evidence_batch_trial_)&&full_dense_memo&&roots::rax2::knowledge::full_memo_requested();
        out.full_memo_scope=full_scope;
        auto feed=[&](Token token){
            // The final prompt position is most likely to recur across
            // independent samples. Avoid evicting it with a whole prompt's
            // worth of segment results in a small four-way table.
            const bool memo_tail=segment_window&&!segment_tail_active&&position+1==input.size();
            roots_rax_mesh_memo_scope tail_scope(memo_tail?segment_memo_->table():roots::rax2::kv_mesh::memo::Table{});
            if(memo_tail){
                llama_synchronize(context_.get());
                roots_kv_vmm_memo_window(kv_owner_.get(),true);
                segment_memo_->set_window(true);segment_tail_active=true;
            }
            // Retain the answer-producing window, not early prompt work
            // the sequence KV cache skips. Prior token decode is synchronized.
            if(dense_memo_&&dense_memo_->tensor_local())
                dense_memo_->set_window((full_scope||(position>=input.size()-1&&
                    (full_dense_memo||position-(input.size()-1)<dense_memo_->window())))&&
                    !roots::rax2::cognition::active);
            if(stock_memo_)stock_memo_->set_window(position>=input.size()-1&&
                position-(input.size()-1)<stock_memo_->window()&&
                !roots::rax2::cognition::active);
            if(executor)executor->memo_prefill(position<input.size());
             grow_live_kv(executor,position+1);
            if(auto* trace=roots::rax2::cognition::active)trace->step(position);
            const auto* result=decode(hook,token,backend_top_k);
            if(memo_tail){
                // No graph capture on this step. Retire before removing
                // the table binding and switching to normal decode.
                llama_synchronize(context_.get());
                segment_memo_->set_window(false);
                roots_kv_vmm_memo_window(kv_owner_.get(),false);
            }
            if(auto* trace=roots::rax2::cognition::active;
               trace&&trace->intervention.enabled()&&position==input.size()-1){
                // First answer-token distribution, before sampling. Include
                // token text to support model-neutral downstream evaluation.
                (void)top_finite(result,nv_);
                std::vector<unsigned> order(nv_);
                for(unsigned j=0;j<nv_;++j)order[j]=j;
                const auto count=std::min<unsigned>(32,nv_);
                std::partial_sort(order.begin(),order.begin()+count,order.end(),
                    [&](unsigned a,unsigned b){return result[a]!=result[b]?result[a]>result[b]:a<b;});
                for(unsigned j=0;j<count;++j){
                    const auto id=order[j];
                    trace->first_logits.push_back({id,result[id],piece(Token(id))});
                }
            }
            if(observe)observe(position,token,result);
            ++position;
            return result;
        };
        auto feed_native_batch=[&](const std::vector<Token>& ids,unsigned count){
            need(count>1&&count<=dense_prefill_width_&&position+count<=ids.size(),
                "native evidence batch extent");
            grow_live_kv(nullptr,position+count);
            std::vector<Token> batch(ids.begin()+position,ids.begin()+position+count);
            dense_memo_->set_window(true);
            roots_rax_batch_scope scope(true);
            auto previous=roots_live_graph_set(nullptr);
            struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}} restore{previous};
            dense_owner_.failure=nullptr;
            const auto code=llama_decode(context_.get(),llama_batch_get_one(batch.data(),int(batch.size())));
            llama_synchronize(context_.get());
            if(dense_owner_.failure)std::rethrow_exception(dense_owner_.failure);
            need(code==0,"native RAX evidence batch failed");
            if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
            position+=count;
        };
        // Keep the final prompt token on the ordinary single-token graph;
        // only the earlier prompt is evaluated as a matrix batch. Audits,
        // cognition and expert paging still see every original token.
        if(batch_prefill&&full_scope&&native_evidence_batch_trial_){
            while(position+2<input.size()){
                const auto count=unsigned(std::min<std::size_t>(dense_prefill_width_,input.size()-position-1));
                if(count<2)break;
                feed_native_batch(input,count);out.prefill_batch_tokens+=count;++out.prefill_batches;
            }
        }
        if(batch_prefill&&!full_scope&&catalog_.dense&&!dense_pager_&&!dense_audit_&&
            !roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()&&dense_prefill_width_>1){
            // A checkpoint is captured at the penultimate token on the
            // serial graph; leave that token live when storing a prefix.
            const std::size_t tail=use_memo&&memo_qualified_?2:1;
            while(position+tail+1<input.size()){
                const auto count=unsigned(std::min<std::size_t>(dense_prefill_width_,input.size()-position-tail));
                if(count<2)break;
                grow_live_kv(executor,position+count);
                std::vector<Token> batch(input.begin()+position,input.begin()+position+count);
                auto previous=roots_live_graph_set(nullptr);
                struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}} restore{previous};
                const auto code=llama_decode(context_.get(),llama_batch_get_one(batch.data(),int(batch.size())));
                llama_synchronize(context_.get());
                need(code==0,"dense batch prefill failed");
                if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
                position+=count;out.prefill_batch_tokens+=count;++out.prefill_batches;
                progress("prefill",position,input.size());
            }
        }
<<<<<<< HEAD
        if(routed_batch){
            executor->memo_prefill(true);
            const auto batch_start=Clock::now();
            const auto initial=position;
            while(position+routed_tail+1<input.size()){
                const auto count=unsigned(std::min<std::size_t>(epoch.routed_prefill_width,
                    input.size()-position-routed_tail));
                if(count<2)break;
                grow_live_kv(executor,position+count);
                std::vector<Token> batch(input.begin()+position,input.begin()+position+count);
                hook.decode_batch(context_.get(),batch.data(),count);
=======
        if(routed_prefill_qualified_&&executor&&!observe&&(!knowledge||knowledge->steering())&&
            !roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()){
            const std::size_t tail=use_memo&&memo_qualified_?2:1;
            executor->memo_prefill(true);
            // Leave final prompt token (and checkpoint boundary) serial.
            // Every earlier batch is one causal sequence, not independent
            // prompts, with the same omitted expert and attention hooks.
            while(input.size()-position>=tail+routed_prefill_width_){
                const auto count=routed_prefill_width_;
                std::vector<Token> batch(input.begin()+position,input.begin()+position+count);
                try{hook.decode_batch(context_.get(),batch.data(),count);}
                catch(const RoutedBatchRejected& e){
                    // A partly evaluated causal sequence is never replayed
                    // into the same KV. Reset at the request boundary and
                    // permit the next request through the serial route.
                    routed_prefill_qualified_=false;
                    std::cerr<<"rax_routed_prefill_disabled=yes reason="<<e.what()<<std::endl;
                    throw RequestError("routed batch rejected; retry request using serial prefill");
                }
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
                position+=count;out.prefill_batch_tokens+=count;++out.prefill_batches;
                progress("prefill",position,input.size());
            }
<<<<<<< HEAD
            backend_top_k=backend_top_k_.configure(context_.get(),
                compact_allowed?sampler->candidate_limit(nv_):0);
            std::cout<<"rax_routed_prefill_request=yes batch_width="<<epoch.routed_prefill_width
                <<" batched_tokens="<<position-initial<<" batches="<<out.prefill_batches
                <<" elapsed_ms="<<elapsed(batch_start)<<" sampling_backend="
                <<(backend_top_k?"graph_top_k":"host_top_k")<<std::endl;
=======
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        }
        while(position<input.size()){
            logits=feed(input[position]);
            progress("prefill",position,input.size());
            if(use_memo&&memo_qualified_&&position==input.size()-1&&position>out.prefill_tokens_reused&&
                (!independent_prompt_memo_||(!observe&&!knowledge&&!roots::rax2::cognition::active&&
                    !roots::rax2::cognition::bridges::capture_enabled()))){
                const auto begin=Clock::now();
                (void)capture_prompt(input,position);
                out.prompt_memo_save_ms=elapsed(begin);
            }
        }
        out.prompt_memo_enabled=use_memo&&memo_qualified_;
        out.prompt_memo_bytes=use_memo&&memo_?memo_->bytes():0;
        out.prefill_ms=elapsed(start);start=Clock::now();
        progress("decode",0,n,true);
        if(knowledge){out.knowledge_reserved=knowledge->reserve();out.knowledge_request=knowledge->id();}
        namespace meow=roots::rax2::meow;
        const bool autonomous=knowledge&&knowledge->steering()&&roots::rax2::command::enabled("--meow-think");
        out.meow_budget=autonomous?meow::thought_budget(knowledge->reserve()):0;
        const unsigned user_reserve=out.knowledge_reserved-out.meow_budget;
        std::optional<meow::Controller> thinker;
        std::vector<Token> thought_open,thought_close;
        if(autonomous&&out.meow_budget){
            thought_open=tokenize_knowledge("\n[Internal check: next step?]\n");
            thought_close=tokenize_knowledge("\n[Continue without repetition.]\n");
            if(!thought_open.empty()&&!thought_close.empty()&&
                thought_open.size()+thought_close.size()+1<=out.meow_budget)
                thinker.emplace(capacity_);
        }
        auto ingest=[&]{
            if(!knowledge)return;
            // Previous decode has retired. The same model and KV owner
            // encode new evidence; no writes to in-flight GPU readers.
            for(const auto& payload:knowledge->take(unsigned(out.tokens.size()))){
                auto ids=tokenize_knowledge(knowledge->steering()?roots::rax2::knowledge::user_frame(payload):
                    roots::rax2::knowledge::frame(payload,knowledge->reconsider()));
                if(ids.empty()||ids.size()>user_reserve-out.knowledge_tokens){
                    ++out.knowledge_rejected;continue;
                }
                const auto generated_before=out.tokens.size();
                const auto timer=Clock::now();
                const bool checkpoints=!knowledge->steering()&&!executor&&use_memo&&memo_qualified_&&
                    roots::rax2::knowledge::checkpoints_enabled();
                if(knowledge->reconsider()){
                    // No already-streamed output is retracted. This mode is
                    // buffered, single-update and fixed-resident only.
                    out.knowledge_discarded_tokens=out.decoded_tokens;
                    ++out.knowledge_reconsiderations;
                    out.tokens.clear();out.content.clear();out.decoded_tokens=0;
                    if(anchored)anchored->restart();
                    if(sampler)sampler->restart();
                    reset();position=0;knowledge_history=input;
                    if(checkpoints)position=restore_prompt(input);
                    if(!position||!memo_qualified_)
                        throw RequestError("reconsideration requires exact original prompt checkpoint");
                    const auto replay_begin=position;
                    while(position<input.size())logits=feed(input[position]);
                    out.knowledge_replayed_prompt_tokens=unsigned(position-replay_begin);
                }
                const auto begin=position;
                std::vector<Token> extended=knowledge_history;
                extended.insert(extended.end(),ids.begin(),ids.end());
                // A full state encodes the exact causal prefix, positions,
                // SWA and all layers. Leave the last token live for logits.
                // Never attach independently encoded document tensors.
                if(checkpoints&&memo_qualified_){
                    const auto match=memo_->match(extended);
                    if(match>position){
                        const auto t=Clock::now();
                        const auto restored=restore_prompt(extended);
                        out.knowledge_checkpoint_ms+=elapsed(t);
                        if(restored!=match)throw RequestError("knowledge checkpoint restore failed; request discarded");
                        out.knowledge_reused_tokens+=unsigned(restored-position);
                        position=restored;
                    }
                }
                // A compatible checkpoint wins over re-encoding. Cold
                // evidence uses a qualified RAX-aware multi-token graph.
                // Leave the penultimate checkpoint and final logits serial.
                if(full_scope&&native_evidence_batch_qualified_&&position>=begin){
                    while(position+3<extended.size()){
                        const auto count=unsigned(std::min<std::size_t>(dense_prefill_width_,extended.size()-position-2));
                        if(count<2)break;
                        feed_native_batch(extended,count);
                        out.knowledge_batch_tokens+=count;++out.knowledge_batches;
                    }
                }
                out.native_evidence_batch=native_evidence_batch_qualified_;
                while(position<extended.size()){
                    logits=feed(extended[position]);
                    if(checkpoints&&memo_qualified_&&position==extended.size()-1&&position>begin&&
                        out.knowledge_reused_tokens==0){
                        const auto t=Clock::now();
                        if(capture_prompt(extended,position))++out.knowledge_checkpoint_saves;
                        out.knowledge_checkpoint_ms+=elapsed(t);
                    }
                }
                knowledge_history=std::move(extended);
                if(knowledge->steering()){
                    if(thinker)thinker->user(unsigned(out.tokens.size()));
                    // The event is acknowledged only after all its tokens
                    // have been decoded by the owning model thread.
                    std::cout<<"rax_meow_applied sequence="<<payload.sequence
                        <<" revision="<<position<<" origin="<<begin
                        <<" activation="<<unsigned(payload.index.activation)
                        <<" novelty="<<unsigned(payload.index.novelty)
                        <<" priority="<<unsigned(payload.index.priority)<<std::endl;
                }
                out.knowledge_feed_ms+=elapsed(timer);out.knowledge_tokens+=unsigned(ids.size());
                ++out.knowledge_events;
                out.knowledge_receipts.push_back({payload.sequence,begin,ids.size(),generated_before,payload.digest});
                std::cout<<"rax_knowledge_published request="<<knowledge->id()<<" sequence="<<payload.sequence
                    <<" content="<<payload.digest<<" epoch="<<out.knowledge_events
                    <<" position="<<begin<<" tokens="<<ids.size()
                    <<" generated_before="<<generated_before<<std::endl;
            }
        };
        bool thought_boundary=false;
        auto think=[&]{
            if(!thinker||knowledge->pending())return;
            const auto visible=unsigned(out.tokens.size());
            const auto reason=thinker->trigger(visible,thought_boundary);
            if(reason==meow::Trigger::none)return;
            const auto remaining=out.meow_budget-out.meow_thought_kv;
            const auto frame=thought_open.size()+thought_close.size();
            if(remaining<=frame)return;
            const auto count=unsigned(std::min<std::size_t>(12,remaining-frame));
            const auto begin=position;
            const auto started=Clock::now();
            const auto state=thinker->state();
            const auto origin=thinker->region();
            thinker->fired(visible);
            auto hidden=[&](Token token){
                logits=feed(token);knowledge_history.push_back(token);++out.meow_thought_kv;
            };
            // Same model owner; no raw KV mutation. A pending user update
            // interrupts optional sampling at the next retired token.
            for(auto token:thought_open)hidden(token);
            unsigned generated=0;
            for(;generated<count&&!knowledge->pending();++generated){
                const auto token=Token(top_finite(logits,nv_));
                if(llama_vocab_is_eog(vocab_,token))break;
                hidden(token);++out.meow_thought_tokens;
            }
            for(auto token:thought_close)hidden(token);
            ++out.meow_thoughts;out.meow_thought_ms+=elapsed(started);
            std::cout<<"rax_meow_thought event="<<out.meow_thoughts<<" reason="<<meow::trigger_name(reason)
                <<" region="<<origin<<" origin="<<begin<<" revision="<<position
                <<" activation="<<unsigned(state.activation)<<" novelty="<<unsigned(state.novelty)
                <<" uncertainty="<<unsigned(state.uncertainty)<<" priority="<<unsigned(state.priority)
                <<" relevance="<<unsigned(state.relevance)<<" related_region="<<thinker->related_region()
                <<" sampled="<<generated<<" kv_tokens="<<position-begin<<std::endl;
        };
        for(unsigned i=0;i<n;++i){
            ingest();
            i=unsigned(out.tokens.size()); // buffered reconsideration restarts output budget
<<<<<<< HEAD
            auto next=sampler?(backend_top_k?sampler->sample_backend(context_.get(),nv_):sampler->sample(logits,nv_)):
                Token(top_finite(logits,nv_));
            if(anchored){
                const auto greedy=next;
                next=anchored->choose(logits,nv_,i,greedy,[&](Token t){
                    return !llama_vocab_is_eog(vocab_,t)&&!llama_vocab_is_control(vocab_,t);
                });
                if(next!=greedy)std::cout<<"rax_sampling_branch=yes position="<<i
                    <<" variant="<<anchored->variant()<<" greedy="<<greedy<<" selected="<<next<<std::endl;
            }
=======
            if(thinker){think();ingest();}
            auto next=Token(top_finite(logits,nv_));
            const bool sample_uncertainty=thinker&&i%8==0;
            const auto signature=sample_uncertainty?meow::signature(logits,nv_,unsigned(next)):meow::Signature{};
            const auto ambiguity=signature.ambiguity;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            if(llama_vocab_is_eog(vocab_,next)){out.stopped=true;break;}
            out.tokens.push_back(next);
            const auto text=piece(next);out.content+=text;
            if(text.empty())text_identity=false;
            if(sink&&!text.empty())sink(text);
            if(i+1<n){
                logits=feed(next);++out.decoded_tokens;
                if(knowledge)knowledge_history.push_back(next);
                if(thinker){
                    thinker->observe(unsigned(position-1),std::uint32_t(next),ambiguity,sample_uncertainty,
                        sample_uncertainty?&signature:nullptr);
                    thought_boundary=text.find('\n')!=std::string::npos;
                }
            }
            progress("decode",out.tokens.size(),n);
            // Lotus-only, after publishing and feeding the sampled token.
            // No graph, attention, memo or sampling changes for other requests.
            if(stop_on_action_end&&!knowledge&&!observe&&roots::rax2::lotus::action_end(out.content)){
                out.action_stopped=true;out.stopped=true;break;
            }
        }
        if(thinker){out.meow_observed=thinker->observed();out.meow_associations=thinker->associations();}
        if(knowledge){
            const auto retired=knowledge->finish();
            out.knowledge_pending=retired.pending;out.knowledge_rejected+=retired.rejected;
        }
        out.decode_ms=elapsed(start);
        progress(out.action_stopped?"action_end":out.stopped?"eos":"complete",out.tokens.size(),n,true);
        if(live){
            if(knowledge)live_chat_prefix_=std::move(knowledge_history);
            else{
                live_chat_prefix_=input;
                live_chat_prefix_.insert(live_chat_prefix_.end(),out.tokens.begin(),out.tokens.begin()+out.decoded_tokens);
            }
            if(text_identity){
                live_chat_all_tokens_=input;
                live_chat_all_tokens_.insert(live_chat_all_tokens_.end(),out.tokens.begin(),out.tokens.end());
                live_chat_rendered_=std::move(rendered_candidate);
                live_chat_rendered_+=out.content;
            }
        }
        const auto attention_after=roots_rax_attention_query();
        out.attention_recursive=roots_rax_attention_enabled();
        out.attention_mesh=roots_rax_attention_mesh_enabled();
        out.attention_stats={attention_after.submitted_nodes-attention_before.submitted_nodes,
            attention_after.fallback_nodes-attention_before.fallback_nodes,
            attention_after.submitted_pages-attention_before.submitted_pages,
            attention_after.mesh_nodes-attention_before.mesh_nodes,
            attention_after.mesh_segments-attention_before.mesh_segments,
            attention_after.tma_nodes-attention_before.tma_nodes,
            attention_after.tma_fallback_nodes-attention_before.tma_fallback_nodes,
            attention_after.tma_map_hits-attention_before.tma_map_hits,
            attention_after.tma_map_encodes-attention_before.tma_map_encodes,
            attention_after.tma_mma_nodes-attention_before.tma_mma_nodes,
            attention_after.mesh_short_stock-attention_before.mesh_short_stock,
            attention_after.mesh_shape_stock-attention_before.mesh_shape_stock,
            attention_after.mesh_tma_stock-attention_before.mesh_tma_stock};
        if(!observe&&qualified_)
            std::cout<<"rax_attention_request=yes host_submissions="<<out.attention_stats.submitted_nodes
                <<" stock_fallbacks="<<out.attention_stats.fallback_nodes
                <<" mesh_nodes="<<out.attention_stats.mesh_nodes
                <<" tma_nodes="<<out.attention_stats.tma_nodes
                <<" tma_mma_nodes="<<out.attention_stats.tma_mma_nodes
                <<" short_or_batch_stock="<<out.attention_stats.mesh_short_stock
                <<" unsupported_shape_stock="<<out.attention_stats.mesh_shape_stock
                <<" unsupported_tma_stock="<<out.attention_stats.mesh_tma_stock
                <<" scope=host_submissions_not_graph_replays"<<std::endl;
        if(segment_window){
            const auto s=segment_memo_->stats();
            out.segment_memo_lookups=s.lookups-segment_before.lookups;
            out.segment_memo_hits=s.hits-segment_before.hits;
            out.segment_memo_stores=s.stores-segment_before.stores;
            out.segment_memo_hashed_rows=s.hashed_rows-segment_before.hashed_rows;
            out.segment_memo_row_digest_hits=s.row_digest_hits-segment_before.row_digest_hits;
            out.segment_memo_restored=segment_memo_->restored();
            const auto timer=Clock::now();segment_memo_->checkpoint();
            out.segment_memo_checkpoint_ms=elapsed(timer);
            out.segment_memo_queued=segment_memo_->queued();
        }
        if(!observe&&qualified_)std::cout<<"rax_segment_memo_request="<<(segment_tail_active?"prompt_tail":"bypassed")
            <<" lookups="<<out.segment_memo_lookups<<" hits="<<out.segment_memo_hits
            <<" stores="<<out.segment_memo_stores<<" hashed_rows="<<out.segment_memo_hashed_rows
            <<" row_digest_hits="<<out.segment_memo_row_digest_hits
            <<" checkpoint_ms="<<out.segment_memo_checkpoint_ms<<std::endl;
        if(native_index_&&kv_owner_){
            const auto timer=Clock::now();const auto before=native_index_->index_hits();
            native_index_->collect(kv_owner_.get());
            out.canonical_pages=native_index_->pages();out.canonical_rows=native_index_->rows();
            out.canonical_rejected=native_index_->rejected();out.canonical_index_hits=native_index_->index_hits()-before;
            out.canonical_restored=native_index_->restored();out.arc_observations=native_index_->observations();
            out.arc_restored=native_index_->arc_restored();out.arc_priority=native_index_->priority();
            out.canonical_index_ms=elapsed(timer);
        }
        if(kv_owner_&&roots_kv_vmm_index_enabled())out.kv_index=roots_kv_vmm_index_query(kv_owner_.get());
        if(kv_owner_&&roots_rax_attention_tma_requested()&&roots_rax_attention_tma_trace_requested())
            out.kv_activity=roots_kv_vmm_read_activity(kv_owner_.get());
        return out;
    }
    void retire_dense_model(){
        if(context_)llama_synchronize(context_.get());
        backend_top_k_.detach();context_.reset();kv_owner_.reset();segment_memo_.reset();segment_row_budget_=0;native_index_.reset();stock_memo_.reset();dense_memo_.reset();dense_rax_.reset();dense_memo_retire_pending_=false;
        if(dense_pager_)dense_pager_->restore_bindings();
        dense_pager_.reset();loaded_.model.reset();
        dense_worker_core_charge_=0;dense_worker_mapped_=false;
        dense_prefill_width_=1;dense_prefill_qualified_=false;native_evidence_batch_qualified_=false;
        memo_.reset();memo_qualified_=false;live_chat_prefix_.clear();
        dense_owner_.failure=nullptr;dense_audit_=false;
    }
    std::uint64_t dense_charge()const{
        return dense_pager_?policy::add_saturated(dense_worker_core_charge_,dense_pager_->backing()):dense_gpu_charge_;
    }
    std::uint64_t dense_worker_budget(std::uint64_t free,std::uint64_t resident)const{
        const auto limits=policy::runtime_limits(limits_,rule_);
        const auto cap=std::min(limits.cap,requested_);
        return roots::rax2::dense_placement::worker_pool_budget(free,resident,dense_worker_core_charge_,
            cap,limits.floor,dense_workspace_);
    }
    Context make_dense_context(unsigned capacity,bool require_context=true){
        // Every newly created context gets its own VMM owner. The previous
        // context must be retired first; its prepared-cell watermark cannot
        // be reused for a new reservation (including startup audits).
        need(!context_,"retire dense context before recreating its KV owner");
        kv_owner_.reset();
        auto cp=llama_context_default_params();
        cp.n_ctx=capacity;cp.n_batch=dense_prefill_width_;cp.n_ubatch=dense_prefill_width_;
        cp.n_threads=int(threads_);cp.n_threads_batch=int(batch_threads_);
        if(!dense_gpu_layers_)cp.offload_kqv=false;
        std::unique_ptr<roots_kv_vmm_owner,decltype(&roots_kv_vmm_destroy)> owner(nullptr,roots_kv_vmm_destroy);
        if(elastic_kv_requested_){
            owner.reset(roots_kv_vmm_create());
            need(bool(owner),"Roots dense KV owner allocation");
        }
        Context result(nullptr,llama_free);
        {
            roots_kv_vmm_owner_scope scope(owner.get());
            result.reset(llama_init_from_model(loaded_.model.get(),cp));
        }
        if(!result||!llama_get_memory(result.get())){
            if(require_context)throw std::runtime_error("dense context allocation");
            return Context(nullptr,llama_free);
        }
        if(owner)initialize_kv_owner(owner.get(),"fixed_resident");
        kv_owner_=std::move(owner);
        return result;
    }
    std::string rejected_dense_key(const char* path)const noexcept{
        try{
            if(dense_pager_||!catalog_.dense||roots::rax2::cognition::Trace::path()||
                roots::rax2::cognition::bridges::capture_enabled())return {};
            for(const auto* name:{"ROOTS_RAX_REQUALIFY","ROOTS_RAX_FIXED_SEARCH_PROFILES",
                    "ROOTS_RAX_FIXED_SHADOW","ROOTS_RAX_FIXED_VERIFY_PROMPT","ROOTS_RAX_FIXED_VERIFY_TOKENS"})
                if(const auto* v=std::getenv(name);v&&*v&&std::string_view(v)!="0")return {};
            const auto file=std::filesystem::u8path(path);
            const auto canonical=std::filesystem::weakly_canonical(file).u8string();
            cudaDeviceProp gpu{};int driver=0;
            if(cudaGetDeviceProperties(&gpu,0)!=cudaSuccess||cudaDriverGetVersion(&driver)!=cudaSuccess)return {};
            std::ostringstream key;
            key<<"dense-profile-v4-auto-search|"<<__DATE__<<"|"<<__TIME__<<"|";
#ifdef ROOTS_RAX_STABLE_MEMO_ID
            key<<roots::rax2::persist::numerical_build_id<<"|";
#endif
            key.write(reinterpret_cast<const char*>(canonical.data()),canonical.size());
            key<<"|"<<std::filesystem::file_size(file)<<"|"<<std::filesystem::last_write_time(file).time_since_epoch().count()
                <<"|"<<driver<<"|"<<capacity_<<"|"<<dense_gpu_layers_<<"|"<<dense_prefill_width_
                <<"|"<<threads_<<"|"<<batch_threads_<<"|"<<requested_;
            key.write(reinterpret_cast<const char*>(&gpu.uuid),sizeof(gpu.uuid));
            for(const auto* name:{"ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION","ROOTS_RAX_FIXED_NATIVE_PAIRS","ROOTS_RAX_FUSED_QKV",
                    "ROOTS_RAX_FIXED_PREPARED_REUSE","ROOTS_RAX_SPARSE_CACHE_MIB","ROOTS_RAX_OPERATION_MEMO_MIB",
                    "ROOTS_RAX_DENSE_MEMO_STORAGE","ROOTS_RAX_DENSE_MEMO_POLICY",
                    "ROOTS_RAX_DENSE_WORKERS","ROOTS_RAX_DENSE_MAPPED_DIRECT","ROOTS_RAX_DENSE_HYBRID_PERCENT",
                    "ROOTS_RAX_FIXED_PROFILE","ROOTS_RAX_FIXED_THREADS","ROOTS_RAX_DENSE_PREFILL_WIDTH"}){
                const auto* v=std::string_view(name)=="ROOTS_RAX_OPERATION_MEMO_MIB"?roots::rax2::command::get("--operation-memo-mib"):std::getenv(name);key<<"|"<<name<<"="<<(v?v:"default");
            }
            if(roots_rax_attention_mesh_enabled())key<<"|attention="<<roots_rax_attention_mesh_identity();
                    else if(roots_rax_attention_enabled())key<<"|attention=recursive-v2-parallel";
            return key.str();
        }catch(...){return {};}
    }
    void qualify_dense_prefill(){
        if(dense_prefill_width_<=1||dense_pager_||!catalog_.dense||
            roots::rax2::cognition::Trace::path()||roots::rax2::cognition::bridges::capture_enabled())return;
        dense_startup_phase("batched_prefill_qualification");
        const std::array<const char*,2> prompts{
            "Write a short Python class that records timestamped measurements and returns their average.",
            "Explain why a database index can make a query faster, with a concrete example."};
        bool parity=true;double stock_ms=0,batch_ms=0;unsigned batched=0;
        try{
            for(const auto* prompt:prompts){
                const auto ids=chat_template_ok_?tokenize_chat(prompt):tokenize(prompt);
                if(ids.size()+8>capacity_)continue;
                const auto control=generate(catalog_,nullptr,ids,8);
                const auto candidate=generate(catalog_,nullptr,ids,8,{},false,{},false,true);
                parity=parity&&control.tokens==candidate.tokens&&control.stopped==candidate.stopped&&control.decoded_tokens==candidate.decoded_tokens;
                stock_ms+=control.prefill_ms;batch_ms+=candidate.prefill_ms;
                batched+=candidate.prefill_batch_tokens;
                if(!parity)break;
            }
        }catch(const std::exception& e){
            std::cerr<<"rax_dense_prefill_candidate_failed=yes reason="<<e.what()<<std::endl;
            parity=false;
        }
        dense_prefill_qualified_=parity&&batched>0&&batch_ms>0&&batch_ms<stock_ms*0.95;
        std::cout<<"rax_dense_prefill_qualification="<<(dense_prefill_qualified_?"admitted":"disabled")
            <<" batch_width="<<dense_prefill_width_<<" token_parity="<<(parity?"yes":"no")
            <<" batched_tokens="<<batched<<" serial_prefill_ms="<<stock_ms<<" batch_prefill_ms="<<batch_ms<<std::endl;
        if(!dense_prefill_qualified_){
            recreate_dense_context();dense_prefill_width_=1;context_=make_dense_context(capacity_);
        }
    }
    void recreate_dense_context(){
        if(context_)llama_synchronize(context_.get());
        backend_top_k_.detach();context_.reset();
        kv_owner_.reset();
        live_chat_prefix_.clear();live_chat_all_tokens_.clear();live_chat_rendered_.clear();
        if(dense_rax_)dense_rax_->reset_backend_stream();
        if(stock_memo_)stock_memo_->reset_stream();
    }
    // Reuse the same bounded exact sequence-state memo as the routed
    // connector. Saving a full KV prefix avoids both CPU and GPU weights
    // on replay; no answer tokens or logits are cached.
    void qualify_native_evidence_batch(){
        if(!roots::rax2::knowledge::full_memo_requested()||!dense_memo_||!dense_rax_||
            !dense_prefill_qualified_||!catalog_.dense||dense_pager_)return;
        native_evidence_batch_trial_=true;
        try{
            const auto ids=tokenize_chat("Describe an observatory instrument using the verified code VIOLET-7319 and measurement 482 millimeters.");
            std::vector<std::vector<float>> expected;
            const auto cold=generate(catalog_,nullptr,ids,4,[&](std::size_t pos,Token,const float* l){
                if(pos+1>=ids.size())expected.emplace_back(l,l+nv_);
            });
            const auto snapshot=[&](){
                const auto size=llama_state_seq_get_size(context_.get(),0);
                std::vector<std::uint8_t> data(size);
                if(!size||llama_state_seq_get_data(context_.get(),data.data(),size,0)!=size)
                    throw std::runtime_error("native batch sequence snapshot failed");
                return data;
            };
            const auto serial_state=snapshot();
            bool exact=true;std::size_t compared=0;
            const auto before=dense_memo_->lookups();
            const auto replay=generate(catalog_,nullptr,ids,4,[&](std::size_t pos,Token,const float* l){
                if(pos+1<ids.size())return;
                if(compared>=expected.size()||std::memcmp(l,expected[compared].data(),nv_*sizeof(float)))exact=false;
                ++compared;
            },false,{},false,true);
            const auto lookups=dense_memo_->lookups()-before;
            // Batch graph emits only its last output logits. Other
            // admitted matrices must still cover every activation row.
            const auto minimum=(ids.size()+replay.decoded_tokens)*dense_memo_->tensor_count()-replay.prefill_batch_tokens+replay.prefill_batches;
            const bool state_exact=serial_state==snapshot();
            native_evidence_batch_qualified_=state_exact&&exact&&compared==expected.size()&&compared&&
                cold.tokens==replay.tokens&&cold.stopped==replay.stopped&&
                replay.prefill_batch_tokens>0&&lookups>=minimum&&replay.attention_stats.fallback_nodes==0;
            std::cout<<"rax_native_evidence_batch_qualification="<<(native_evidence_batch_qualified_?"exact":"disabled")
                <<" full_logits="<<(exact?"exact":"mismatch")<<" sequence_state="<<(state_exact?"exact":"mismatch")<<" lookups="<<lookups<<" minimum="<<minimum
                <<" batch_tokens="<<replay.prefill_batch_tokens<<std::endl;
        }catch(const std::exception& e){
            native_evidence_batch_qualified_=false;
            std::cerr<<"rax_native_evidence_batch_qualification=disabled reason="<<e.what()<<std::endl;
        }
        native_evidence_batch_trial_=false;
        // Different batch graph captures cannot leak into normal decode.
        recreate_dense_context();context_=make_dense_context(capacity_);
    }
    void qualify_dense_prompt_memo(){
        // Elastic live KV is independent of serialized host prefix snapshots.
        // Keep exact operation/routing memo admission unchanged.
        if((kv_owner_&&!roots::rax2::knowledge::checkpoints_enabled())||dense_pager_||!catalog_.dense||roots::rax2::cognition::Trace::path()||
            roots::rax2::cognition::bridges::capture_enabled())return;
        const auto* setting=roots::rax2::command::get("--prompt-memo-mib");
        const auto cap=setting?policy::parse_memo_mib(setting):64*policy::mib;
        if(!cap||cap>SIZE_MAX)return;
        dense_startup_phase("prompt_kv_cache_qualification");
        const auto ids=chat_template_ok_?tokenize_chat("Write a short description of the purpose of a time series."):
            tokenize("Write a short description of the purpose of a time series.");
        if(ids.size()<4||ids.size()+4>capacity_)return;
        try{
            memo_=std::make_unique<roots::rax2::prompt::MultiMemo>(std::size_t(cap));
            memo_qualified_=true;
            std::vector<std::vector<float>> expected;
            std::vector<Token> tokens;
            const bool batch=dense_prefill_qualified_&&!roots::rax2::knowledge::full_memo_requested();
            const auto cold=generate(catalog_,nullptr,ids,4,[&](std::size_t i,Token t,const float* l){
                if(i+1>=ids.size()){tokens.push_back(t);expected.emplace_back(l,l+nv_);}
            },true,{},false,batch);
            std::size_t compared=0;bool exact=true;
            const auto replay=generate(catalog_,nullptr,ids,4,[&](std::size_t i,Token t,const float* l){
                if(i+1<ids.size())return;
                if(compared>=tokens.size()||tokens[compared]!=t||
                    std::memcmp(l,expected[compared].data(),nv_*sizeof(float)))exact=false;
                ++compared;
            },true,{},false,batch);
            memo_qualified_=memo_qualified_&&exact&&compared==expected.size()&&compared>0&&
                replay.prefill_tokens_reused==ids.size()-1&&cold.tokens==replay.tokens&&cold.stopped==replay.stopped;
            std::cout<<"rax_dense_prompt_memo_qualification="<<(memo_qualified_?"exact":"disabled")
                <<" full_logits="<<(exact?"exact":"mismatch")<<" restored_prefix_tokens="<<replay.prefill_tokens_reused
                <<" compared_logits="<<compared*std::uint64_t(nv_)<<" cap_bytes="<<cap<<std::endl;
        }catch(const std::exception& e){
            memo_qualified_=false;std::cerr<<"rax_dense_prompt_memo_qualification=disabled reason="<<e.what()<<std::endl;
        }
        if(memo_)memo_->clear();
        if(!memo_qualified_)memo_.reset();
        reset();
    }
    void qualify_stock_memo(const char* path){
        const auto* opt=std::getenv("ROOTS_RAX_STOCK_MEMO");
        if(!opt||std::string_view(opt)!="1")return;
        if(dense_rax_||dense_memo_||dense_pager_||!dense_gpu_layers_||
           roots::rax2::cognition::Trace::path()||roots::rax2::cognition::bridges::capture_enabled()){
            stock_memo_reason_="ineligible_route";return;
        }
        const auto* setting=roots::rax2::command::get("--operation-memo-mib");
        const auto budget=setting?policy::parse_memo_mib(setting):64*policy::mib;
        if(!budget){stock_memo_reason_="explicit_zero_budget";return;}
        dense_startup_phase("stock_operation_cache_qualification");
        const auto sample=tokenize("Explain why a clock measures time.");
        const auto n=unsigned(std::min<std::size_t>(32,capacity_>sample.size()?capacity_-sample.size():0));
        if(n<4){stock_memo_reason_="context";return;}
        std::vector<Token> positions;
        std::vector<std::vector<float>> logits;
        (void)generate(catalog_,nullptr,sample,n); // warm the unchanged stock graph
        const auto reference=generate(catalog_,nullptr,sample,n,[&](std::size_t,Token t,const float* l){
            positions.push_back(t);logits.emplace_back(l,l+nv_);
        });
        try{
            recreate_dense_context();
            stock_memo_=std::make_unique<roots::rax2::stock_memo::Cache>(path,budget);
            context_=make_dense_context(capacity_);
            (void)generate(catalog_,nullptr,sample,n); // capture, not timed
            stock_memo_->clear();
            bool exact=true;
            double cold=0,warm=0;std::uint64_t hits=0,lookups=0;
            for(unsigned pass=0;pass<2;++pass){
                std::size_t seen=0;
                const auto before=stock_memo_->stats();
                const auto trial=generate(catalog_,nullptr,sample,n,[&](std::size_t pos,Token t,const float* l){
                    if(pos>=positions.size()||positions[pos]!=t||std::memcmp(l,logits[pos].data(),nv_*sizeof(float)))exact=false;
                    ++seen;
                });
                const auto after=stock_memo_->stats();
                exact=exact&&seen==positions.size()&&trial.tokens==reference.tokens&&
                    trial.stopped==reference.stopped&&trial.decoded_tokens==reference.decoded_tokens;
                if(pass){warm=trial.decode_ms;hits=after.hits-before.hits;lookups=after.lookups-before.lookups;}
                else cold=trial.decode_ms;
            }
            const bool speed=reference.decode_ms>0&&cold>0&&warm>0&&
                cold<=reference.decode_ms*1.05&&warm<=reference.decode_ms*1.01&&warm<cold*0.99;
            stock_memo_reason_=!exact?"logit_mismatch":!hits?"no_replay_hits":!speed?"minimum_cache_throughput":"qualified";
            std::cout<<"rax_stock_memo_qualification="<<(exact&&hits&&speed?"exact":"disabled")
                <<" reason="<<stock_memo_reason_<<" stock_ms="<<reference.decode_ms<<" cold_ms="<<cold
                <<" warm_ms="<<warm<<" replay_hits="<<hits<<" replay_lookups="<<lookups<<std::endl;
            if(exact&&hits&&speed){stock_memo_->clear();return;}
            recreate_dense_context();stock_memo_.reset();context_=make_dense_context(capacity_);
        }catch(const std::exception& e){
            recreate_dense_context();stock_memo_.reset();context_=make_dense_context(capacity_);
            stock_memo_reason_="exception";
            std::cerr<<"rax_stock_memo_qualification=disabled reason="<<e.what()<<std::endl;
        }
    }
    void enable_dense_persistence(){
#ifdef _WIN32
        if(!dense_memo_||!dense_memo_->tensor_local()||dense_memo_->persistent_partitions()||
            !source_||dense_persist_directory_.empty())return;
        try{
            int driver=0,runtime=0,device=0;cudaDeviceProp props{};
            ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&runtime));
            ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
            std::ostringstream key;
            key<<"RAX-DENSE-TENSOR-RECORDS-V1|"<<dense_profile_<<'|'<<capacity_<<'|'<<dense_gpu_layers_
                <<'|'<<threads_<<'|'<<batch_threads_<<'|'<<dense_prefill_width_<<'|'<<driver<<'|'<<runtime
                <<'|'<<props.major<<'|'<<props.minor<<'|'<<(elastic_kv_requested_?1:0)
                <<'|'<<(roots_rax_attention_mesh_enabled()?roots_rax_attention_mesh_identity():roots_rax_attention_enabled()?"recursive-v2-parallel":"stock");
            key.write(reinterpret_cast<const char*>(&props.uuid),sizeof(props.uuid));
            for(const auto* name:{"ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION","ROOTS_RAX_FIXED_PREPARED_REUSE",
                    "ROOTS_RAX_FIXED_NATIVE_PAIRS","ROOTS_RAX_FUSED_QKV","ROOTS_RAX_FIXED_FUSED_GLU","ROOTS_RAX_SPARSE_CACHE_MIB",
                    "ROOTS_RAX_DENSE_MAPPED_DIRECT","ROOTS_RAX_DENSE_HYBRID_PERCENT","ROOTS_RAX_FIXED_PROFILE"}){
                const auto* value=std::string_view(name)=="ROOTS_RAX_ATTENTION"?roots::rax2::command::get("--attention"):std::getenv(name);key<<'|'<<name<<'='<<(value?value:"default");
            }
            std::string_view build;
#ifdef ROOTS_RAX_STABLE_MEMO_ID
            build=roots::rax2::persist::dense_numerical_build_id;
#endif
            // Generated identity covers dense dispatch and linked numerics.
            // Builds without that inventory use the full executable hash.
            key<<"|dense-dispatch-abi=1";
            const auto id=roots::rax2::persist::identity(*source_,catalog_.file_bytes,key.str(),build);
            dense_memo_->configure_partition_archive(dense_persist_directory_,id);
        }catch(const std::exception& e){
            std::cerr<<"rax_dense_memo_persistence=no reason="<<e.what()<<std::endl;
        }
#endif
    }
    bool qualify_dense_memo(const char* path,const std::vector<Token>* replay_input=nullptr,
                            const Completion* stock_control=nullptr){
        if(dense_memo_)return true;
        if(!dense_rax_||!dense_rax_->memo_stride()||roots::rax2::cognition::Trace::path()||
            roots::rax2::cognition::bridges::capture_enabled())return false;
        const auto* setting=roots::rax2::command::get("--operation-memo-mib");
        // Routed-style independent tensor records, bounded initial window.
        // Grow only on real exact reuse.
        const auto budget=setting?policy::parse_memo_mib(setting):256*policy::mib;
        if(!budget){std::cout<<"rax_dense_operation_memo=disabled reason=explicit_zero_budget"<<std::endl;return false;}
        dense_startup_phase("tensor_operation_cache_qualification");
        const auto sample=replay_input?*replay_input:(chat_template_ok_?tokenize_chat("Describe a clock in one sentence."):tokenize("Describe a clock in one sentence."));
        const unsigned requested=stock_control?unsigned(stock_control->tokens.size()):16u;
        const unsigned predictions=unsigned(std::min<std::size_t>(requested,capacity_>sample.size()?capacity_-sample.size():0));
        if(predictions<4)return false;
        std::vector<Token> positions;std::vector<std::vector<float>> logits;
        const auto reference=generate(catalog_,nullptr,sample,predictions,[&](std::size_t,Token t,const float* l){
            positions.push_back(t);logits.emplace_back(l,l+nv_);
        });
        try{
            std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
                roots::model_bytes::metadata(path,gguf_init_params{true,nullptr}),gguf_free);
            need(meta&&gguf_get_n_tensors(meta.get())<0x7fffffffull,"dense memo tensor directory");
            std::map<std::string,unsigned> ids;
            for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i)
                need(ids.emplace(gguf_get_tensor_name(meta.get(),i),0x80000000u+unsigned(i)).second,"dense memo tensor identity");
            // Qualify against an empty table; restore real user records
            // only after the final startup trial, under its full identity.
            recreate_dense_context();
            dense_memo_=std::make_unique<DenseMemo>(dense_owner_,dense_rax_.get(),ids,
                std::filesystem::path{},std::string{},catalog_.file_bytes,budget,0,capacity_,nv_);
            context_=make_dense_context(capacity_);
            bool exact=true;std::uint64_t replay_hits=0;
            double cold_ms=0,warm_ms=0;unsigned replay_decoded=0;
            for(unsigned pass=0;pass<2;++pass){
                std::size_t count=0;const auto before=dense_memo_->hits();
                const auto trial=generate(catalog_,nullptr,sample,predictions,[&](std::size_t pos,Token t,const float* l){
                    if(pos>=positions.size()||positions[pos]!=t||std::memcmp(l,logits[pos].data(),nv_*sizeof(float)))exact=false;
                    ++count;
                });
                exact=exact&&count==positions.size()&&trial.tokens==reference.tokens&&trial.stopped==reference.stopped;
                if(pass){replay_hits=dense_memo_->hits()-before;warm_ms=trial.decode_ms;replay_decoded=trial.decoded_tokens;}
                else cold_ms=trial.decode_ms;
            }
            // Near-neutral native routes may earn admission through real
            // exact cache reuse. Compare the same prompt and decode horizon
            // against stock, and bound cold overhead as well as warm cost.
            const auto& baseline=stock_control?*stock_control:reference;
            const bool cache_win=baseline.tokens==reference.tokens&&
                baseline.decoded_tokens==replay_decoded&&baseline.decode_ms>0&&
                cold_ms>0&&cold_ms<=baseline.decode_ms*1.05&&warm_ms>0&&
                warm_ms<=baseline.decode_ms*1.01&&
                (warm_ms<cold_ms*0.99||warm_ms<=baseline.decode_ms*0.99);
            std::cout<<"rax_dense_memo_timing=yes native_uncached_ms="<<reference.decode_ms
                <<" cold_ms="<<cold_ms<<" warm_ms="<<warm_ms<<" replay_hits="<<replay_hits
                <<" memo_storage="<<(dense_memo_->gpu_resident()?"gpu":"mapped_ram");
            if(stock_control)std::cout<<" stock_ms="<<stock_control->decode_ms<<" cache_admission="<<(cache_win?"yes":"no");
            std::cout<<std::endl;
            if(!exact||!replay_hits||(!cache_win&&!dense_exact_cache_requested())){
                recreate_dense_context();dense_memo_.reset();
                context_=make_dense_context(capacity_);
                std::cout<<"rax_dense_memo_qualification=disabled reason="<<(!exact?"logit_mismatch":!replay_hits?"no_replay_hits":"minimum_cache_throughput")<<std::endl;
                return false;
            }
            std::cout<<"rax_dense_memo_qualification=exact replay_hits="<<replay_hits<<" full_logits=yes"
                <<" performance_qualified="<<(cache_win?"yes":"no")
                <<" predictions="<<predictions<<" records_per_tensor="<<dense_memo_->window()<<std::endl;
            return true;
        }catch(const std::exception& e){
            recreate_dense_context();dense_memo_.reset();
            context_=make_dense_context(capacity_);
            std::cerr<<"rax_dense_memo_qualification=disabled reason="<<e.what()<<std::endl;
            return false;
        }
    }
    void initialize_dense(const char* path,llama_model_params mp,unsigned capacity,unsigned ceiling=std::numeric_limits<unsigned>::max(),bool try_workers=true){
        dense_startup_phase("gpu_placement_and_model_load");
        // Dense weights are used every token: fit a fixed CUDA suffix
        // within local memory policy, keep the other layers in CPU RAM.
        // Do not pretend this is an elastic MoE promotion pool.
        const auto limits=policy::runtime_limits(limits_,rule_);
        const auto count=unsigned(catalog_.dense_layer_bytes.size());
        const auto requested_layers=unsigned(mp.n_gpu_layers);
        // @auto is a placement request, not an upper limit on block count.
        // Fixed @MiB selection still respects the explicit loader layer cap.
        unsigned max_blocks=std::min(ceiling,catalog_.auto_budget?count:std::min(count,requested_layers-1));
        const auto weight_cap=std::min(limits.cap,requested_);
        constexpr auto workspace=dense_workspace_;
        const auto original_mp=mp;
        const auto padded_ctx=(std::uint64_t(capacity)+255)/256*256;
        need(catalog_.dense_kv_token_bytes<=UINT64_MAX/padded_ctx,"dense KV budget overflow");
        const auto kv_per_block=catalog_.dense_kv_token_bytes*padded_ctx;
        dense_gpu_free_before_=free_gpu();
        const auto start=Clock::now();
        mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
        mp.check_tensors=false;mp.use_extra_bufts=false;
        // The pinned llama.cpp allocation simulator reserves graphs and KV
        // with the exact requested context, without reading weight payloads.
        // It is substantially more accurate than estimating weights alone.
        // Search placement in metadata only; perform one real load.
        struct BudgetEstimate {std::uint64_t model=0,kv=0,compute=0;};
        auto estimate=[&](unsigned blocks,unsigned batch_width=1){
            auto probe=original_mp;
            probe.no_alloc=true;probe.load_mode=LLAMA_LOAD_MODE_NONE;
            probe.lazy_mode=LLAMA_LAZY_MODE_OFF;probe.check_tensors=false;probe.use_extra_bufts=false;
            probe.n_gpu_layers=blocks?int(blocks+1):0;
            static ggml_backend_dev_t cpu_only[]={nullptr};
            if(!blocks)probe.devices=cpu_only;
            std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(path,probe),llama_model_free);
            need(bool(model),"metadata-only placement model");
            auto cp=llama_context_default_params();
            cp.n_ctx=capacity;cp.n_batch=batch_width;cp.n_ubatch=batch_width;
            cp.n_threads=int(threads_);cp.n_threads_batch=int(batch_threads_);
            if(!blocks)cp.offload_kqv=false;
            Context ctx(llama_init_from_model(model.get(),cp),llama_free);
            need(bool(ctx),"metadata-only placement context");
            BudgetEstimate out;
            for(const auto& [buft,mb]:ctx->memory_breakdown()){
                if(ggml_backend_buft_is_host(buft))continue;
                auto dev=ggml_backend_buft_get_device(buft);
                if(!dev||dev!=ggml_backend_dev_by_name("CUDA0"))continue;
                out.model=policy::add_saturated(out.model,mb.model);
                out.kv=policy::add_saturated(out.kv,mb.context);
                out.compute=policy::add_saturated(out.compute,mb.compute);
            }
            return out;
        };
        const auto mem_pre=roots::rax2::dense_memory::sample(free_gpu());
        cudaDeviceProp gpu{};ck(cudaGetDeviceProperties(&gpu,0));
        int bus_width=0,clock_khz=0;
        (void)cudaDeviceGetAttribute(&bus_width,cudaDevAttrGlobalMemoryBusWidth,0);
        (void)cudaDeviceGetAttribute(&clock_khz,cudaDevAttrMemoryClockRate,0);
        std::cout<<"rax_gpu_preflight=yes device=0 sm_count="<<gpu.multiProcessorCount<<" warp_width="<<gpu.warpSize
            <<" memory_bus_bits="<<bus_width<<" memory_clock_khz="<<clock_khz<<" total_vram_bytes="<<gpu.totalGlobalMem
            <<" available_vram_bytes="<<mem_pre.available()<<" context="<<capacity<<std::endl;
        const auto overhead=policy::add_saturated(limits.floor,workspace);
        // WDDM allocation granularity and driver bookkeeping are not part
        // of the GGML graph estimator. Reserve a bounded additional margin.
        // Metadata-only GGML buffers exclude CUDA/WDDM driver allocations.
        // A real 28-layer SM120 load consumed ~969 MiB beyond predicted
        // model/KV/graph bytes; reserve that class of overhead before IO.
        // Configurable for hardware with a different driver footprint.
        const auto* margin_setting=std::getenv("ROOTS_RAX_DENSE_DRIVER_MARGIN_MIB");
        const auto driver_margin=margin_setting?policy::parse_memo_mib(margin_setting):
            (mem_pre.local_valid?1152ull:256ull)*policy::mib;
        const auto reserve=policy::add_saturated(overhead,driver_margin);
        auto fits_estimate=[&](const BudgetEstimate& e){
            const auto used=policy::add_saturated(e.model,policy::add_saturated(e.kv,e.compute));
            return e.model<=weight_cap&&used<=mem_pre.available()&&
                reserve<=mem_pre.available()-used;
        };
        if(max_blocks){
            const auto coarse=roots::rax2::dense_placement::fit(catalog_.dense_layer_bytes,catalog_.dense_output_bytes,
                kv_per_block,mem_pre.available(),limits.floor,workspace,weight_cap,max_blocks);
            unsigned lo=0,hi=max_blocks;
            // Start with the existing cheap upper estimate, then solve the
            // exact no-allocation constraint by monotone metadata probes.
            if(coarse.blocks)hi=coarse.blocks;
            BudgetEstimate chosen{};
            if(hi){
                const auto upper=estimate(hi);
                if(fits_estimate(upper)){lo=hi;chosen=upper;}
                else --hi;
            }
            while(lo<hi){
                const unsigned mid=lo+(hi-lo+1)/2;
                const auto e=estimate(mid);
                const bool fit=fits_estimate(e);
                std::cout<<"rax_dense_preflight=yes metadata_only=yes gpu_layers="<<mid<<" context="<<capacity
                    <<" model_bytes="<<e.model<<" kv_bytes="<<e.kv<<" graph_bytes="<<e.compute
                    <<" driver_margin_bytes="<<driver_margin<<" available_bytes="<<mem_pre.available()
                    <<" fits="<<(fit?"yes":"no")<<std::endl;
                if(fit){lo=mid;chosen=e;}else hi=mid-1;
            }
            max_blocks=lo;
            dense_prefill_width_=1;
            const auto* batch_setting=std::getenv("ROOTS_RAX_DENSE_PREFILL_WIDTH");
            const auto desired=batch_setting?arg_uint(batch_setting,1,128):32u;
            if(lo&&catalog_.dense&&!roots::rax2::cognition::Trace::path()&&
                !roots::rax2::cognition::bridges::capture_enabled()){
                // Preserve decode residency. Choose the largest batch that
                // fits at the already-selected GPU placement, never trade
                // off a GPU layer simply to make prompt evaluation faster.
                for(unsigned width=std::min(desired,capacity);width>1;width/=2){
                    const auto trial=estimate(lo,width);
                    if(fits_estimate(trial)){dense_prefill_width_=width;chosen=trial;break;}
                }
            }
            std::cout<<"rax_dense_preflight_selected=yes gpu_layers="<<lo<<" cpu_layers="<<count-lo
                <<" context="<<capacity<<" predicted_model_bytes="<<chosen.model
                <<" predicted_kv_bytes="<<chosen.kv<<" predicted_graph_bytes="<<chosen.compute
                <<" prefill_width="<<dense_prefill_width_<<std::endl;
        }
        unsigned allocation_attempts=0;
        for(;;){
            ++allocation_attempts;
            const auto mem=roots::rax2::dense_memory::sample(free_gpu());
            const auto free=mem.cuda_free;
            const auto fit=roots::rax2::dense_placement::fit(catalog_.dense_layer_bytes,catalog_.dense_output_bytes,
                kv_per_block,mem.available(),limits.floor,workspace,weight_cap,max_blocks);
            need(fit.blocks>0||catalog_.auto_budget,"dense placement cannot fit output and one GPU block with VRAM headroom");
            dense_gpu_layers_=fit.blocks;dense_gpu_charge_=fit.blocks?fit.weights:0;dense_kv_charge_=fit.kv;
            // b11960 counts the output as a layer. Omitting +1 left
            // one transformer block unexpectedly on the CPU.
            mp.n_gpu_layers=dense_gpu_layers_?int(dense_gpu_layers_+1):0;
            // A CPU-only placement must not retain a GPU compute device.
            static ggml_backend_dev_t cpu_devices[]={nullptr};
            if(!dense_gpu_layers_)mp.devices=cpu_devices;
            const auto cpu_file=catalog_.file_bytes>dense_gpu_charge_?catalog_.file_bytes-dense_gpu_charge_:0;
            const auto cpu_blocks=count-dense_gpu_layers_;
            const auto cpu_kv=cpu_blocks&&kv_per_block>UINT64_MAX/cpu_blocks?UINT64_MAX:kv_per_block*cpu_blocks;
            const auto cpu_estimate=policy::add_saturated(cpu_file,cpu_kv);
            const bool ram_tight=mem.ram_valid&&(cpu_estimate>mem.ram_available||cpu_estimate>mem.commit_available);
            // File-backed spill remains possible even when RAM cannot hold
            // all CPU weights at once. Don't force eager copies or page locks.
            if(catalog_.auto_budget&&cpu_blocks&&ram_tight&&!roots::model_bytes::is_map(path)){mp.load_mode=LLAMA_LOAD_MODE_MMAP;}
            std::cout<<"rax_dense_placement=yes requested_gpu_layers="<<requested_layers
                <<" auto_fit="<<(catalog_.auto_budget?"yes":"no")<<" gpu_layers="<<dense_gpu_layers_
                <<" cpu_layers="<<count-dense_gpu_layers_<<" loader_gpu_layers="<<mp.n_gpu_layers
                <<" gpu_output="<<(dense_gpu_layers_?"yes":"no")<<" gpu_weight_charge_bytes="<<dense_gpu_charge_
                <<" estimated_kv_bytes="<<dense_kv_charge_<<" budget_bytes="<<fit.available
                <<" gpu_free_before_bytes="<<free<<" vram_floor_bytes="<<limits.floor
                <<" workspace_reserve_bytes="<<workspace<<" elastic_expert_pool=no"
                <<" placement_epoch="<<dense_placement_epoch_
                <<" gpu_effective_free_bytes="<<mem.available()<<" dxgi_local_valid="<<(mem.local_valid?"yes":"no")
                <<" dxgi_local_budget_bytes="<<mem.local_budget<<" dxgi_local_usage_bytes="<<mem.local_usage
                <<" ram_available_bytes="<<mem.ram_available<<" ram_commit_available_bytes="<<mem.commit_available
                <<" ram_telemetry_valid="<<(mem.ram_valid?"yes":"no")
                <<" estimated_cpu_file_bytes="<<cpu_file<<" estimated_cpu_kv_bytes="<<cpu_kv
                <<" cpu_ram_pressure="<<(mem.ram_valid?(ram_tight?"yes":"no"):"unknown")
                <<" cpu_mmap_requested="<<(mp.load_mode==LLAMA_LOAD_MODE_MMAP?"yes":"no")<<std::endl;
            loaded_.model.reset(llama_model_load_from_file(path,mp));
            if(loaded_.model){
                need(capacity&&capacity<=unsigned(llama_model_n_ctx_train(loaded_.model.get())),"context exceeds model training context");
                context_=make_dense_context(capacity,false);
                if(context_&&llama_get_memory(context_.get())){
                    const auto after=roots::rax2::dense_memory::sample(free_gpu());
                    dense_gpu_free_loaded_=after.cuda_free;
                    // The actual model/context must leave the same runtime
                    // workspace reserved by the metadata planner.
                    if(roots::rax2::dense_placement::runtime_fits(dense_gpu_layers_,dense_gpu_charge_,weight_cap,
                            after.available(),limits.floor,workspace))break;
                    std::cout<<"rax_dense_postload_budget=no effective_free_bytes="<<after.available()
                        <<" required_free_bytes="<<policy::add_saturated(limits.floor,workspace)<<std::endl;
                }
            }
            need(catalog_.auto_budget&&dense_gpu_layers_>0&&allocation_attempts<2,"dense model/context changed after metadata preflight; available GPU capacity no longer fits");
            std::cout<<"rax_dense_placement_retry=yes previous_gpu_layers="<<dense_gpu_layers_
                <<" reason=model_or_context_budget"<<std::endl;
            // Emergency only: another process may consume VRAM after preflight.
            // Back off by the measured deficit rather than loading each layer count.
            const auto observed=roots::rax2::dense_memory::sample(free_gpu());
            const auto deficit=overhead>observed.available()?overhead-observed.available():driver_margin;
            backend_top_k_.detach();context_.reset();kv_owner_.reset();loaded_.model.reset();
            auto reduced=dense_gpu_layers_;std::uint64_t reclaimed=0;
            // Deficit already includes all observed driver overhead. Do
            // not charge the full preflight allowance a second time.
            while(reduced&&reclaimed<policy::add_saturated(deficit,128*policy::mib)){
                reclaimed=policy::add_saturated(reclaimed,catalog_.dense_layer_bytes[count-reduced]);--reduced;
            }
            max_blocks=std::min(reduced,dense_gpu_layers_-1);dense_prefill_width_=1;
            mp=original_mp;mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
            mp.check_tensors=false;mp.use_extra_bufts=false;
        }
        std::cout<<"rax_dense_fit_ready=yes gpu_layers="<<dense_gpu_layers_
            <<" cpu_layers="<<count-dense_gpu_layers_<<" gpu_free_after_load_bytes="<<dense_gpu_free_loaded_
            <<" gpu_memory_delta_bytes="<<(dense_gpu_free_before_>dense_gpu_free_loaded_?dense_gpu_free_before_-dense_gpu_free_loaded_:0)
            <<std::endl;
        capacity_=capacity;vocab_=llama_model_get_vocab(loaded_.model.get());
        nv_=unsigned(llama_vocab_n_tokens(vocab_));need(nv_&&nv_<1000000,"resident vocabulary");
        // Automatic placement is checked again after warm qualification by
        // the host, which can retire and shrink it if WDDM changes its budget.
        if(!catalog_.auto_budget)need(!dense_pressure(),"dense fixed placement exceeds runtime memory budget");
        std::cout<<"rax_api_model_loaded=yes model_route="<<catalog_.model_route()<<" omitted_bytes=0 context_capacity="
            <<capacity_<<" load_ms="<<elapsed(start)<<std::endl;
        probe_chat_template();
        // Dense spill is memory-bandwidth bound. Auto placement also tunes
        // decode threads against the actual resident model, preserving the
        // configured batch thread count and greedy output. Explicit override
        // ROOTS_RAX_FIXED_THREADS=1 retains the requested decode count.
        dense_startup_phase("cpu_thread_qualification");
        if(!dense_requested_threads_)dense_requested_threads_=threads_;
        threads_=dense_requested_threads_;
        llama_set_n_threads(context_.get(),int(threads_),int(batch_threads_));
        const auto* fixed_threads=std::getenv("ROOTS_RAX_FIXED_THREADS");
        if(catalog_.auto_budget&&dense_gpu_layers_<count&&threads_>4&&
                !(fixed_threads&&std::string_view(fixed_threads)=="1")&&
                !roots::rax2::cognition::Trace::path()){
            const auto sample=chat_template_ok_?tokenize_chat("List three uses of a timer."):tokenize("List three uses of a timer.");
            if(sample.size()+12<=capacity_){
                (void)generate(catalog_,nullptr,sample,4); // warm the graph
                const auto baseline=generate(catalog_,nullptr,sample,12);
                double best=baseline.decode_ms;
                unsigned best_threads=threads_;
                const std::array<unsigned,2> alternatives{std::max(2u,threads_/2),std::max(2u,threads_/4)};
                for(const auto candidate:alternatives){
                    llama_set_n_threads(context_.get(),int(candidate),int(batch_threads_));
                    (void)generate(catalog_,nullptr,sample,4);
                    const auto trial=generate(catalog_,nullptr,sample,12);
                    const bool parity=trial.tokens==baseline.tokens&&trial.stopped==baseline.stopped&&trial.decoded_tokens==baseline.decoded_tokens;
                    std::cout<<"rax_dense_cpu_thread_trial=yes threads="<<candidate<<" decode_ms="<<trial.decode_ms
                        <<" baseline_ms="<<baseline.decode_ms<<" token_parity="<<(parity?"yes":"no")<<std::endl;
                    if(parity&&trial.decoded_tokens>=8&&trial.decode_ms>0&&trial.decode_ms<best*0.95){
                        best=trial.decode_ms;best_threads=candidate;
                    }
                }
                threads_=best_threads;
                llama_set_n_threads(context_.get(),int(threads_),int(batch_threads_));
                std::cout<<"rax_dense_cpu_thread_fit=yes requested_threads="<<dense_requested_threads_
                    <<" selected_threads="<<threads_<<" stock_decode_ms="<<baseline.decode_ms<<" selected_decode_ms="<<best<<std::endl;
            }
        }
        std::optional<Completion> dense_worker_reference;
        std::vector<Token> dense_worker_sample;
        // Compare the shared elastic dense connector to the already
        // qualified CPU/GPU placement. Full dense pages are not sparse experts.
        // An explicit diagnostic force still requires greedy parity.
        const auto* worker_mode=std::getenv("ROOTS_RAX_DENSE_WORKERS");
        const std::string_view worker_setting=worker_mode?worker_mode:"auto";
        need(worker_setting=="auto"||worker_setting=="0"||worker_setting=="force","ROOTS_RAX_DENSE_WORKERS must be auto, 0 or force");
        const auto* stock_setting=std::getenv("ROOTS_RAX_FIXED_PROFILE");
        // Dense models require every projection on every token. Unlike
        // the routed executor's eight-of-128 demand, cycling a model-wide
        // undersized VMM pool is guaranteed to repeatedly move weights.
        // Keep the preflight-selected resident GPU suffix and CPU spill by
        // default; an explicitly forced experimental pager still exists.
        if(try_workers&&catalog_.dense&&catalog_.elastic_workers&&catalog_.auto_budget&&dense_gpu_layers_<count&&worker_setting=="auto"){
            std::cout<<"rax_dense_residency_plan=stable_gpu_cpu reason=mandatory_dense_weights"
                <<" gpu_layers="<<dense_gpu_layers_<<" cpu_layers="<<count-dense_gpu_layers_
                <<" repeated_full_model_load=no sparse_projection_candidate=yes"<<std::endl;
        }
        if(try_workers&&catalog_.dense&&catalog_.elastic_workers&&catalog_.auto_budget&&dense_gpu_layers_<count&&
                worker_setting=="force"&&!(stock_setting&&std::string_view(stock_setting)=="stock")&&
                !roots::rax2::cognition::Trace::path()&&!roots::rax2::cognition::bridges::capture_enabled()){
            const auto fixed_layers=dense_gpu_layers_;
            bool retired=false,accepted=false;
            try{
                const auto names=dense_connector::dense_page_catalog(std::filesystem::u8path(path),loaded_.omission);
                const auto sample=chat_template_ok_?tokenize_chat("Write a simple Python class that records event times."):tokenize("Write a simple Python class that records event times.");
                if(sample.size()+16<=capacity_){
                    (void)generate(catalog_,nullptr,sample,4);
                    const auto baseline=generate(catalog_,nullptr,sample,16);
                    if(baseline.decoded_tokens>=4){
                        retire_dense_model();retired=true;
                        const auto before=roots::rax2::dense_memory::sample(free_gpu());
                        dense_gpu_free_before_=before.cuda_free;
                        const auto initial=dense_worker_budget(before.available(),0);
                        need(initial>1024*policy::mib,"dense worker initial budget");
                        dense_pager_=dense_connector::make_pager(names,initial-1024*policy::mib);
                        loaded_.model=dense_connector::open_worker_model(std::filesystem::u8path(path),*dense_pager_,mp);
                        const auto core=roots::rax2::dense_memory::sample(free_gpu());
                        dense_worker_core_charge_=before.cuda_free>core.cuda_free?before.cuda_free-core.cuda_free:1;
                        dense_pager_->resize_rct_budget(dense_worker_budget(core.available(),0));
                        dense_pager_->bind(loaded_.model.get(),256);
                        context_=make_dense_context(capacity);
                        vocab_=llama_model_get_vocab(loaded_.model.get());
                        need(unsigned(llama_vocab_n_tokens(vocab_))==nv_,"dense worker vocabulary changed");
                        const auto ready=roots::rax2::dense_memory::sample(free_gpu());
                        dense_worker_core_charge_=before.cuda_free>ready.cuda_free?before.cuda_free-ready.cuda_free:1;
                        dense_pager_->resize_rct_budget(std::min(dense_pager_->catalog_bytes(),dense_worker_budget(ready.available(),0)));
                        dense_gpu_layers_=count;dense_kv_charge_=kv_per_block*count;
                        dense_gpu_free_loaded_=ready.cuda_free;
                        (void)generate(catalog_,nullptr,sample,4);
                        const auto trial=generate(catalog_,nullptr,sample,16);
                        const bool parity=trial.tokens==baseline.tokens&&trial.stopped==baseline.stopped&&trial.decoded_tokens==baseline.decoded_tokens;
                        const bool faster=roots::rax2::fixed_admission::decode_wins(baseline.decode_ms,trial.decode_ms,baseline.decoded_tokens,trial.decoded_tokens);
                        accepted=parity;
                        if(accepted){dense_worker_reference=baseline;dense_worker_sample=sample;}
                        std::cout<<"rax_dense_worker_trial=yes fixed_layers="<<fixed_layers<<" stock_decode_ms="<<baseline.decode_ms
                            <<" worker_decode_ms="<<trial.decode_ms<<" token_parity="<<(parity?"yes":"no")
                            <<" stock_pager_faster="<<(faster?"yes":"no")<<" parity_candidate="<<(accepted?"yes":"no")
                            <<" forced="<<(worker_setting=="force"?"yes":"no")<<std::endl;
                        if(accepted){
                            const auto* mapped=std::getenv("ROOTS_RAX_DENSE_MAPPED_DIRECT");
                            // Keep stock auditing staged. During native qualification,
                            // test both staged and mapped-direct paths (unless explicitly overridden).
                            dense_worker_mapped_=false;
                            (void)mapped;
                            std::cout<<"rax_dense_worker_candidate=yes catalog_bytes="<<dense_pager_->catalog_bytes()
                                <<" pool_bytes="<<dense_pager_->budget()<<" resident_bytes="<<dense_pager_->backing()
                                <<" mapped_alias_bytes="<<dense_pager_->rct_mapped_alias_bytes()
                                <<" logical_gpu_layers="<<count<<" dma_prefetch=yes next_use=yes"<<std::endl;
                        }
                    }
                }
            }catch(const std::exception& e){
                std::cerr<<"rax_dense_worker_fallback=yes reason="<<e.what()<<std::endl;
            }
            if(retired&&!accepted){
                retire_dense_model();vocab_=nullptr;nv_=0;
                initialize_dense(path,mp,capacity,ceiling,false);return;
            }
        }
        // The same RAX executor used by RCT: audit against stock first,
        // then use a fresh graph context and verify greedy token parity.
        const auto input=tokenize("Explain binary search.");
        const unsigned predictions=4;
        Qualification ref;
        const auto stock=generate(catalog_,nullptr,input,predictions,[&](std::size_t,Token t,const float* logits){
            ref.inputs.push_back(t);ref.logits.emplace_back(logits,logits+nv_);
        });
        const char* requested_profile=std::getenv("ROOTS_RAX_FIXED_PROFILE");
        const std::string_view requested_mode=requested_profile?requested_profile:"auto";
        need(requested_mode=="auto"||requested_mode=="stock","ROOTS_RAX_FIXED_PROFILE must be auto or stock");
        const auto reject_key=rejected_dense_key(path);
        const bool known_slow=requested_mode=="auto"&&roots::rax2::dense_profile::rejected(reject_key);
        if(requested_mode=="stock"||!dense_gpu_layers_||known_slow){
            const auto control=generate(catalog_,nullptr,input,predictions,[&](std::size_t p,Token t,const float* logits){
                need(p<ref.inputs.size()&&t==ref.inputs[p],"stock control position");
                for(unsigned j=0;j<nv_;++j)
                    qualification_values_+=std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(ref.logits[p][j]);
            });
            need(control.tokens==stock.tokens&&control.stopped==stock.stopped&&qualification_values_>0,"stock control repeat qualification");
            dense_admission_reason_=requested_mode=="stock"?"explicit_stock_control":known_slow?"cached_minimum_throughput":"cpu_memory_fallback";
            std::cout<<"rax_dense_admitted=no reason="<<dense_admission_reason_<<" route=stock_projection"<<std::endl;
            qualify_dense_prefill();qualify_dense_prompt_memo();
            qualify_stock_memo(path);reset();qualified_=true;return;
        }
        // The audit only needs three samples per projection. Separately
        // qualify sustained generation without retaining full vocabulary logits.
        const char* verify_prompt=std::getenv("ROOTS_RAX_FIXED_VERIFY_PROMPT");
        const char* verify_mode=std::getenv("ROOTS_RAX_FIXED_VERIFY_MODE");
        const auto long_input=verify_prompt?tokenize_mode(verify_prompt,verify_mode?verify_mode:"chat"):
            tokenize("Explain the nature of love in detail.");
        const char* verify_count=std::getenv("ROOTS_RAX_FIXED_VERIFY_TOKENS");
        const unsigned requested_verify=verify_count?arg_uint(verify_count,4,1024):(catalog_.dense&&!dense_pager_?24u:64u);
        need(long_input.size()<capacity_,"fixed verification prompt exceeds context");
        const unsigned long_predictions=std::min(requested_verify,unsigned(capacity_-long_input.size()));
        dense_startup_phase("stock_throughput_qualification");
        const auto long_stock=generate(catalog_,nullptr,long_input,long_predictions);
        dense_startup_phase("native_projection_audit");
        dense_rax_=std::make_unique<DenseRax>(dense_owner_,4,"all",catalog_.routed_resident);
        dense_audit_=true;
        std::uint64_t exact=0;std::size_t positions=0;
        const auto shadow=generate(catalog_,nullptr,input,predictions,[&](std::size_t p,Token t,const float* logits){
            if(p<ref.inputs.size()&&t==ref.inputs[p]){
                for(unsigned j=0;j<nv_;++j)
                    exact+=std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(ref.logits[p][j]);
            }
            ++positions;
        });
        dense_audit_=false;
        const bool shadow_parity=shadow.tokens==stock.tokens&&shadow.stopped==stock.stopped&&positions==ref.inputs.size();
        qualification_values_=exact;
        auto fresh_context=[&](){
            llama_synchronize(context_.get());backend_top_k_.detach();context_.reset();
            if(dense_rax_)dense_rax_->reset_backend_stream();
            context_=make_dense_context(capacity);
        };
        auto fallback=[&](const char* why){
            if(dense_admission_reason_=="not_evaluated"||dense_admission_reason_=="admitted")dense_admission_reason_=why;
            dense_profile_="stock";
            llama_synchronize(context_.get());backend_top_k_.detach();context_.reset();dense_memo_.reset();dense_rax_.reset();
            context_=make_dense_context(capacity);
            std::cout<<"rax_dense_admitted=no reason="<<why<<" route=stock_projection"<<std::endl;
        };
        if(!shadow_parity)fallback("shadow_token_parity");
        else if(!dense_rax_->has_audit())fallback("no_eligible_projection");
        else{
            namespace admission=roots::rax2::fixed_admission;
            dense_rax_->finish_audit(roots::rax2::cognition::Trace::path()!=nullptr);
            bool admitted=false,activated=false,saw_submission=false,saw_slow_profile=false;
            if(const char* diagnostic=std::getenv("ROOTS_RAX_FIXED_SHADOW");diagnostic&&std::string_view(diagnostic)=="1"){
                fresh_context();
                dense_rax_->set_admission_profile(admission::Profile::all);
                dense_rax_->set_backend_shadow(true);dense_rax_->activate_backend(true);activated=true;
                const auto control=generate(catalog_,nullptr,input,predictions);
                const bool parity=control.tokens==stock.tokens&&control.stopped==stock.stopped;
                std::cout<<"rax_backend_shadow_summary=yes samples="<<dense_rax_->backend_shadow_samples()
                    <<" exact="<<dense_rax_->backend_shadow_exact()<<" stock_token_parity="<<(parity?"yes":"no")<<std::endl;
                fresh_context();dense_rax_->set_backend_shadow(false);
                need(parity,"RAX backend shadow changed stock generation");
            }
            // Qualify complete groups against the pinned stock CUDA fusion
            // on identical real activations; the local JIT oracle alone
            // cannot establish stock activation arithmetic.
            fresh_context();
            dense_rax_->set_admission_profile(admission::Profile::all);
            if(!activated){dense_rax_->activate_backend(true);activated=true;}
            if(dense_rax_->backend_glu_enabled()){
                dense_rax_->set_backend_glu_audit(true);
                const auto control=generate(catalog_,nullptr,input,predictions);
                const bool parity=control.tokens==stock.tokens&&control.stopped==stock.stopped;
                std::cout<<"rax_glu_stock_summary=yes qualified_pairs="<<dense_rax_->backend_glu_qualified()
                    <<" rejected_pairs="<<dense_rax_->backend_glu_rejected()
                    <<" stock_token_parity="<<(parity?"yes":"no")<<std::endl;
                fresh_context();dense_rax_->set_backend_glu_audit(false);
                need(parity,"GLU shadow changed stock generation");
                if(!dense_rax_->backend_glu_qualified())dense_rax_->disable_backend_glu();
            }
            // The stock paging control may be much slower than the CPU/GPU
            // split. Test direct packed aliases before repeating a long trial.
            bool tested_worker_routes=false;
            bool preferred_mapped=false;
            unsigned preferred_hybrid=0;
            bool tested_sparse=false;
            const auto* profile_search=std::getenv("ROOTS_RAX_FIXED_SEARCH_PROFILES");
            // Default to a bounded subset search instead of rejecting a
            // model just because its all-projection profile is slow.
            const bool search_all=!(profile_search&&std::string_view(profile_search)=="0")||dense_pager_||catalog_.routed_resident;
            const auto profile_limit=search_all?admission::profiles.size():std::size_t(1);
            namespace registry=roots::rax2::profile_registry;
            const auto registry_dir=registry::root();
            const auto preferred=search_all?registry::load(registry_dir,reject_key):std::optional<registry::Evidence>{};
            const auto candidates=admission::ordered_profiles(preferred?std::optional<admission::Profile>{preferred->profile}:std::nullopt);
            if(preferred)std::cout<<"rax_dense_profile_hint=hit profile="<<admission::name(preferred->profile)
                <<" stock_ms="<<preferred->stock_ms<<" native_ms="<<preferred->native_ms<<" requalify=yes"<<std::endl;
            for(std::size_t trial=0;trial<profile_limit;){
                const auto profile=candidates[trial++];
                fresh_context(); // retire graphs and stream bindings before changing eligibility
                dense_rax_->clear_sparse();
                dense_rax_->reset_backend_coverage();
                dense_rax_->set_admission_profile(profile);
                auto retry_without_glu=[&](){
                    if(!dense_rax_->backend_pairs_enabled())return;
                    const bool had_glu=dense_rax_->backend_glu_enabled();
                    fresh_context();
                    if(had_glu)dense_rax_->disable_backend_glu();else dense_rax_->disable_backend_pairs();
                    --trial;
                    std::cout<<"rax_dense_group_fallback=yes profile="<<admission::name(profile)
                        <<" route="<<(had_glu?"native_pairs":"individual_reuse")<<std::endl;
                };
                const auto eligible=dense_rax_->admission_count();
                if(!eligible)continue;
                if(!activated){dense_rax_->activate_backend(true);activated=true;}
                if(dense_pager_&&dense_worker_reference&&!tested_worker_routes){
                    tested_worker_routes=true;
                    const auto* setting=std::getenv("ROOTS_RAX_DENSE_MAPPED_DIRECT");
                    const auto* split_setting=std::getenv("ROOTS_RAX_DENSE_HYBRID_PERCENT");
                    const unsigned requested_split=split_setting?arg_uint(split_setting,0,75):0;
                    const bool try_staged=!setting||std::string_view(setting)!="1";
                    const bool try_mapped=!setting||std::string_view(setting)!="0";
                    double best=std::numeric_limits<double>::infinity();
                    // Qualify every alternative against the same stock-paged logits.
                    // A CPU split is experimental and must match ALL output bits.
                    auto evaluate=[&](bool mapped,unsigned split){
                        fresh_context();dense_worker_mapped_=mapped;dense_rax_->set_hybrid_percent(split);
                        dense_pager_->reset_counts();
                        const auto calls=dense_rax_->hybrid_calls();
                        const auto trial=generate(catalog_,nullptr,dense_worker_sample,16);
                        const auto& baseline=*dense_worker_reference;
                        const bool parity=trial.tokens==baseline.tokens&&trial.stopped==baseline.stopped&&trial.decoded_tokens==baseline.decoded_tokens;
                        const auto hybrid=dense_rax_->hybrid_calls()-calls;
                        bool exact=true;std::size_t compared=0;
                        if(split&&hybrid&&parity){
                            // Compare the small full-logit stock qualification
                            // sequence as an independent arithmetic check.
                            const auto check=generate(catalog_,nullptr,input,predictions,[&](std::size_t i,Token token,const float* l){
                                if(i>=ref.inputs.size()||token!=ref.inputs[i]||std::memcmp(l,ref.logits[i].data(),nv_*sizeof(float)))exact=false;
                                ++compared;
                            });
                            exact=exact&&compared==ref.inputs.size()&&check.tokens==stock.tokens&&check.stopped==stock.stopped;
                        }
                        std::cout<<"rax_dense_route_trial=yes source="<<(mapped?"mapped_direct":"staged_dma")
                            <<" hybrid_percent="<<split<<" decode_ms="<<trial.decode_ms<<" fixed_decode_ms="<<baseline.decode_ms
                            <<" token_parity="<<(parity?"yes":"no")<<" full_logit_check="<<(split?(exact&&compared?"exact":"failed"):"not_requested")
                            <<" hybrid_calls="<<hybrid<<" dma_bytes="<<dense_pager_->rct_dma_bytes()
                            <<" dma_wait_ms="<<dense_pager_->rct_dma_wait_ms()
                            <<" direct_gpu_sources="<<dense_pager_->rct_direct_gpu_nodes()
                            <<" direct_mapped_sources="<<dense_pager_->rct_direct_host_nodes()<<std::endl;
                        if(parity&&(!split||(hybrid&&exact&&compared))&&trial.decode_ms>0&&trial.decode_ms<best){
                            best=trial.decode_ms;preferred_mapped=mapped;preferred_hybrid=split;
                        }
                    };
                    if(try_staged)evaluate(false,0);
                    if(try_mapped){
                        evaluate(true,0);
                        // Opt-in row split until CPU/GPU arithmetic is qualified
                        // across the model; do not slow the ordinary route.
                        if(requested_split)evaluate(true,requested_split);
                    }
                    fresh_context();dense_worker_mapped_=preferred_mapped;dense_rax_->set_hybrid_percent(preferred_hybrid);
                    std::cout<<"rax_dense_route_selected="<<(std::isfinite(best)?"yes":"no")
                        <<" source="<<(preferred_mapped?"mapped_direct":"staged_dma")
                        <<" hybrid_percent="<<preferred_hybrid<<" decode_ms="<<(std::isfinite(best)?best:0)<<std::endl;
                    // A clearly losing elastic candidate cannot justify a series
                    // of expensive 64-token profile probes. Restore fixed placement.
                    if(worker_setting!="force"&&(!std::isfinite(best)||best>dense_worker_reference->decode_ms*1.25)){
                        saw_slow_profile=true;break;
                    }
                }
                const auto before=dense_rax_->launches();
                const auto native=generate(catalog_,nullptr,input,predictions);
                const auto submissions=dense_rax_->launches()-before;
                saw_submission|=submissions!=0;
                const bool parity=native.tokens==stock.tokens&&native.stopped==stock.stopped;
                std::size_t first=0;
                while(first<native.tokens.size()&&first<stock.tokens.size()&&native.tokens[first]==stock.tokens[first])++first;
                std::cout<<"rax_dense_profile_trial=yes profile="<<admission::name(profile)
                    <<" eligible_matrices="<<eligible<<" host_submissions="<<submissions
                    <<" token_parity="<<(parity?"yes":"no");
                if(!parity)std::cout<<" first_difference="<<first
                    <<" stock_token="<<(first<stock.tokens.size()?stock.tokens[first]:-1)
                    <<" native_token="<<(first<native.tokens.size()?native.tokens[first]:-1);
                std::cout<<std::endl;
                if(!parity||!submissions){retry_without_glu();continue;}
                // Exact temporal sparsity is a different execution candidate:
                // compare quantized blocks and reuse cached FMA operands.
                // Do not consume VRAM beyond a small reserved scratch slice.
                const auto* sparse_setting=std::getenv("ROOTS_RAX_SPARSE_CACHE_MIB");
                // Exact persistent replay must not change archive identity
                // because a noisy optional sparse timing trial won by 1 ms.
                // Keep sparse experimentation available through explicit opt-in.
                const auto sparse_budget=sparse_setting?policy::parse_memo_mib(sparse_setting):
                    dense_exact_cache_requested()?0:32*policy::mib;
                const auto sparse_reject_key=reject_key.empty()?std::string{}:reject_key+"|sparse-q6";
                if(catalog_.dense&&!tested_sparse&&sparse_budget&&roots::rax2::dense_profile::rejected(sparse_reject_key)){
                    tested_sparse=true;
                    std::cout<<"rax_sparse_q6_qualification=disabled reason=cached_unprofitable_sparse_route"<<std::endl;
                }
                if(catalog_.dense&&!tested_sparse&&sparse_budget&&!dense_rax_->hybrid_percent()&&
                    !roots::rax2::cognition::Trace::path()&&!roots::rax2::cognition::bridges::capture_enabled()){
                    tested_sparse=true;
                    dense_startup_phase("sparse_q6_qualification");
                    const auto short_count=std::min(16u,long_predictions);
                    std::vector<Token> inputs;
                    std::vector<std::vector<float>> expected;
                    const auto control=generate(catalog_,nullptr,long_input,short_count,[&](std::size_t,Token t,const float* l){
                        inputs.push_back(t);expected.emplace_back(l,l+nv_);
                    });
                    fresh_context();
                    const auto budget=std::min<std::uint64_t>(sparse_budget,64*policy::mib);
                    const auto matrices=dense_rax_->prepare_sparse(std::size_t(budget));
                    if(matrices){
                        bool exact=true;std::size_t positions=0;
                        const auto candidate=generate(catalog_,nullptr,long_input,short_count,[&](std::size_t i,Token t,const float* l){
                            if(i>=expected.size()||inputs[i]!=t||std::memcmp(l,expected[i].data(),nv_*sizeof(float)))exact=false;
                            ++positions;
                        });
                        const auto counters=dense_rax_->sparse_stats();
                        exact=exact&&positions==expected.size()&&candidate.tokens==control.tokens&&candidate.stopped==control.stopped;
                        const bool faster=admission::decode_wins(control.decode_ms,candidate.decode_ms,control.decoded_tokens,candidate.decoded_tokens);
                        const bool keep=exact&&faster&&(counters.reused_words||counters.delta_words);
                        std::cout<<"rax_sparse_q6_qualification="<<(keep?"admitted":"disabled")
                            <<" full_logits="<<(exact?"exact":"mismatch")<<" matrices="<<matrices
                            <<" cache_bytes="<<dense_rax_->sparse_bytes()
                            <<" changed_blocks="<<counters.changed<<" reused_blocks="<<counters.reused
                            <<" exceptional_blocks="<<counters.exceptional
                            <<" delta_words="<<counters.delta_words<<" reused_words="<<counters.reused_words
                            <<" recomputed_words="<<counters.recomputed_words
                            <<" control_decode_ms="<<control.decode_ms<<" sparse_decode_ms="<<candidate.decode_ms<<std::endl;
                        if(!keep){
                            roots::rax2::dense_profile::remember(sparse_reject_key);
                            fresh_context();dense_rax_->clear_sparse();
                        }
                    }
                }
                // Exercise real graph replay and late-created JIT shapes
                // before admitting this profile. Keep exact greedy parity.
                dense_startup_phase("native_throughput_qualification");
                const auto sustained=generate(catalog_,nullptr,long_input,long_predictions);
                const bool sustained_parity=sustained.tokens==long_stock.tokens&&sustained.stopped==long_stock.stopped;
                std::size_t long_first=0;
                while(long_first<sustained.tokens.size()&&long_first<long_stock.tokens.size()&&
                      sustained.tokens[long_first]==long_stock.tokens[long_first])++long_first;
                std::cout<<"rax_dense_sustained_trial=yes profile="<<admission::name(profile)
                    <<" requested_tokens="<<long_predictions<<" token_parity="<<(sustained_parity?"yes":"no")
                    <<" stock_decode_ms="<<long_stock.decode_ms<<" native_decode_ms="<<sustained.decode_ms;
                if(!sustained_parity)std::cout<<" first_difference="<<long_first;
                std::cout<<std::endl;
                if(!sustained_parity){retry_without_glu();continue;}
                // A cold-only throughput gate cannot judge a retained
                // operation cache. Test the actual cache-backed route before
                // rejecting a numerically valid, near-neutral dense candidate.
                const bool native_win=admission::decode_wins(long_stock.decode_ms,sustained.decode_ms,long_stock.decoded_tokens,sustained.decoded_tokens);
                const bool cache_candidate=!native_win&&catalog_.dense&&!dense_pager_&&!dense_rax_->hybrid_percent()&&
                    long_stock.decode_ms>0&&sustained.decode_ms>0&&
                    (dense_exact_cache_requested()||sustained.decode_ms<=long_stock.decode_ms*1.10)&&
                    long_stock.decoded_tokens>=4&&long_stock.decoded_tokens==sustained.decoded_tokens;
                const bool cache_win=cache_candidate&&qualify_dense_memo(path,&long_input,&long_stock);
                if(!roots::rax2::cognition::Trace::path()&&!native_win&&!cache_win){
                    saw_slow_profile=true;
                    std::cout<<"rax_dense_profile_rejected=yes profile="<<admission::name(profile)
                        <<" reason=minimum_throughput"<<std::endl;
                    retry_without_glu();continue;
                }
                dense_profile_=admission::name(profile);dense_admission_reason_=cache_win?(dense_exact_cache_requested()?"explicit_exact_cache_trial":"cache_qualified"):"admitted";admitted=true;
                std::cout<<"rax_dense_admitted=yes token_parity=yes profile="<<dense_profile_
                    <<" host_submissions="<<submissions<<" reason="<<dense_admission_reason_<<std::endl;
                // Never persist trace-only or forced cache admission as a
                // measured winner. A hint cannot skip live validation.
                if(native_win&&!roots::rax2::cognition::Trace::path()&&registry::save(registry_dir,reject_key,
                    {profile,long_stock.decode_ms,sustained.decode_ms}))
                    std::cout<<"rax_dense_profile_hint=saved profile="<<admission::name(profile)<<std::endl;
                break;
            }
            if(!admitted)fallback(saw_slow_profile?"minimum_throughput":saw_submission?"native_token_parity":"no_native_submission");
        }
        // Exact shadow logits are diagnostic, not a stronger admission
        // rule than the existing RCT relative-error/greedy parity policy.
        // If none matched, establish exact stock repeatability separately.
        if(!qualification_values_){
            fallback("no_exact_shadow_logits");
            std::size_t repeated=0;
            const auto control=generate(catalog_,nullptr,input,predictions,[&](std::size_t p,Token t,const float* logits){
                need(p<ref.inputs.size()&&t==ref.inputs[p],"dense stock repeat position");
                for(unsigned j=0;j<nv_;++j)
                    qualification_values_+=std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(ref.logits[p][j]);
                ++repeated;
            });
            need(control.tokens==stock.tokens&&repeated==ref.inputs.size()&&qualification_values_>0,"dense stock repeat qualification");
        }
        if(dense_worker_reference){
            bool keep=false;
            try{
                const auto trial=generate(catalog_,nullptr,dense_worker_sample,16);
                const auto& baseline=*dense_worker_reference;
                const bool parity=trial.tokens==baseline.tokens&&trial.stopped==baseline.stopped;
                const bool faster=roots::rax2::fixed_admission::decode_wins(baseline.decode_ms,trial.decode_ms,baseline.decoded_tokens,trial.decoded_tokens);
                keep=parity&&(faster||worker_setting=="force");
                std::cout<<"rax_dense_worker_admission="<<(keep?"yes":"no")<<" fixed_decode_ms="<<baseline.decode_ms
                    <<" worker_decode_ms="<<trial.decode_ms<<" token_parity="<<(parity?"yes":"no")
                    <<" reason="<<(!parity?"token_parity":!faster&&worker_setting!="force"?"minimum_throughput":"qualified")<<std::endl;
            }catch(const std::exception& e){std::cerr<<"rax_dense_worker_fallback=yes reason="<<e.what()<<std::endl;}
            if(!keep){
                retire_dense_model();vocab_=nullptr;nv_=0;qualification_values_=0;
                dense_profile_="stock";dense_admission_reason_="not_evaluated";
                initialize_dense(path,mp,capacity,ceiling,false);return;
            }
        }
        // Memo hits must never replace hybrid arithmetic with a different route.
        const auto* search_override=std::getenv("ROOTS_RAX_FIXED_SEARCH_PROFILES");
        if(!dense_rax_&&dense_admission_reason_=="minimum_throughput"&&
            !(search_override&&std::string_view(search_override)=="0"))
            roots::rax2::dense_profile::remember(reject_key);
        qualify_dense_prefill();qualify_dense_prompt_memo();
        if(!dense_rax_||!dense_rax_->hybrid_percent())qualify_dense_memo(path);
        qualify_native_evidence_batch();
        // Any later startup prefill/KV trial must not occupy user records.
        if(dense_memo_){
            // Model bytes + exact projection/attention route + numerical
            // library inventory, independent of process addresses and RAM
            // versus VRAM placement. Preserve existing routed identities.
            try{
                namespace fs=std::filesystem;
                const auto* dir=roots::rax2::command::get("--persist-dir");
                const auto* local=std::getenv("LOCALAPPDATA");
                fs::path root=dir&&*dir?fs::u8path(dir):
                    (local&&*local?fs::u8path(local):fs::temp_directory_path())/"Roots"/"RaxModelCache"/"v1";
                std::ostringstream key;
                int driver=0,version=0,device=0;cudaDeviceProp props{};
                ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&version));
                ck(cudaGetDevice(&device));ck(cudaGetDeviceProperties(&props,device));
                key<<"dense-tensor-memo-v1|"<<dense_profile_<<"|"<<capacity_<<"|"<<threads_<<"|"<<batch_threads_
                    <<"|"<<dense_gpu_layers_<<"|"<<dense_prefill_width_<<"|"<<driver<<"|"<<version
                    <<"|"<<dense_rax_->backend_pairs_enabled()<<"|"<<dense_rax_->backend_glu_enabled()
                    <<"|"<<dense_rax_->sparse_matrices()<<"|"<<dense_rax_->hybrid_percent();
                key.write(reinterpret_cast<const char*>(&props.uuid),sizeof(props.uuid));
                for(const auto* name:{"ROOTS_RAX_NATIVE_CACHE","ROOTS_RAX_NATIVE_FUSION",
                    "ROOTS_RAX_FIXED_NATIVE_PAIRS","ROOTS_RAX_FUSED_QKV","ROOTS_RAX_FIXED_PREPARED_REUSE","ROOTS_RAX_ATTENTION",
                    "ROOTS_RAX_DENSE_MAPPED_DIRECT","ROOTS_RAX_DENSE_HYBRID_PERCENT"}){
                    const auto* value=std::string_view(name)=="ROOTS_RAX_ATTENTION"?roots::rax2::command::get("--attention"):std::getenv(name);key<<"|"<<name<<"="<<(value?value:"default");
                }
                if(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested())
                    key<<"|attention="<<roots_rax_attention_mesh_identity();
                // Preserve legacy identity for the existing slices; the
                // additional large slice has its own stable GGUF tensor ID
                // and extent filename under the same full model/math key.
                // A changed numerical build still invalidates as before.
                for(const auto& [name,words]:dense_rax_->memo_tensor_extents())key<<"|"<<name<<":"<<words;
                std::string_view numerical_build;
#ifdef ROOTS_RAX_STABLE_MEMO_ID
                numerical_build=roots::rax2::persist::numerical_build_id;
#endif
                Source full_model(path,catalog_.file_bytes);
                const auto id=roots::rax2::persist::identity(full_model,catalog_.file_bytes,key.str(),numerical_build);
                if(!dir||std::string_view(dir)!="0"){
                    dense_memo_->configure_partition_archive(root/"dense",id);
                    if(const auto* canonical=roots::rax2::command::get("--kv-canonical");
                        canonical&&std::string_view(canonical)=="1")
                        native_index_=std::make_unique<roots::rax2::kv::live_cache::NativeIndex>(root/"native-kv-index",id);
<<<<<<< HEAD
                    // Segment cache admission is independent of dense
                    // projection archive admission, below.
=======
                    if(const auto* setting=roots::rax2::command::get("--segment-memo-mib");
                        setting&&roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()){
                        const auto bytes=policy::parse_memo_mib(setting);
                        if(bytes&&bytes<=SIZE_MAX)
                            segment_memo_=std::make_unique<roots::rax2::kv_mesh::memo::Archive>(root/"recursive-segments",id,std::size_t(bytes));
                    }
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                }
                else std::cerr<<"rax_dense_memo_persistence=disabled reason=explicit_directory_opt_out"<<std::endl;
            }catch(const std::exception& e){
                std::cerr<<"rax_dense_memo_persistence=unavailable reason="<<e.what()<<std::endl;
            }
            dense_memo_->admit();
            if(native_index_){recreate_dense_context();context_=make_dense_context(capacity_);}
        }
        if(!dense_rax_)qualify_stock_memo(path);
        configure_segment_memo(path);
        if(segment_memo_){
            // A qualification graph may have captured a null table.
            // Retire it once before real requests bind the stable table.
            recreate_dense_context();context_=make_dense_context(capacity_);
            roots_kv_vmm_configure_memo(kv_owner_.get(),segment_row_budget_);
        }
        reset();qualified_=true;
    }
    Completion generate_mapped(const Catalog& epoch,MappedExecutor& executor,const std::vector<Token>& input,unsigned n,
                               const Observer& observe={},const TokenSink& sink={},bool retain_chat=false,
                               roots::rax2::knowledge::Session* knowledge=nullptr,bool sample_request=false,bool stop_on_action_end=false){
        validate(input,n);
        if(knowledge&&(knowledge->reconsider()||observe||roots::rax2::cognition::Trace::path()||
                roots::rax2::cognition::bridges::capture_enabled()||
                knowledge->reserve()>capacity_-input.size()-n))
            throw RequestError("live knowledge context reserve or incompatible cognition mode");
        const auto slots=executor.selected_slots(),hits=executor.gpu_slots();
        const auto uploads=executor.upload_bytes(),evictions=executor.evictions();
        const auto group_lookups=ready_?ready_->lookups():0,group_hits=ready_?ready_->hits():0;
        const auto prefetched=executor.ready_prefetch_bytes();
        const auto rcp_bytes=executor.rcp_promotion_bytes(),rcp_slots=executor.rcp_materialized_slots();
        const auto memo_slots=executor.memo_slots(),op_lookups=executor.operation_lookups(),op_hits=executor.operation_hits();
        const auto bypassed=executor.memo_bypassed_nodes(),prepared=executor.prepared_reuses();
        const auto partial_calls=executor.partial_calls();
        const auto partial_before=executor.partial_counters();
        const auto stores=executor.operation_stores(),rejected=executor.operation_admission_rejections();
        const auto restored_hits=executor.restored_operation_hits(),restored_overwrites=executor.restored_operation_overwrites();
        const auto prior_hits=executor.prior_turn_hits(),new_slots=executor.new_operation_slots(),overwrites=executor.operation_overwrites();
        const auto prefill_hits=executor.prefill_operation_hits(),prefill_lookups=executor.prefill_operation_lookups();
        const auto setup=Clock::now();executor.begin_request();
        const auto setup_ms=elapsed(setup);
        // Full query trace requires all prefill positions, not a restored KV prefix.
        Completion out;
        try{
            out=generate(epoch,&executor,input,n,observe,roots::rax2::cognition::active==nullptr,sink,retain_chat||knowledge,epoch.routed_prefill_width>1,knowledge,sample_request,stop_on_action_end);
        }catch(const RequestError&){
            // Resource refusal occurs before a token begins. Retire the
            // request so a subsequent smaller request remains possible.
            executor.finish_request();
            reset();
            throw;
        }
        const auto boundary=Clock::now();
        executor.finish_request();
        out.backfill_ms=elapsed(boundary);
        out.cache_telemetry=true;
        if(kv_owner_){out.kv_vmm=true;out.kv_stats=roots_kv_vmm_query(kv_owner_.get());}
        out.expert_slots=executor.selected_slots()-slots;
        out.expert_gpu_slots=executor.gpu_slots()-hits;
        out.expert_upload_bytes=executor.upload_bytes()-uploads;
        out.expert_evictions=executor.evictions()-evictions;
        out.expert_pool_bytes=executor.pool_bytes();
        out.expert_populated_bytes=executor.populated_bytes();
        out.rcp_promotion_bytes=executor.rcp_promotion_bytes()-rcp_bytes;
        out.rcp_materialized_slots=executor.rcp_materialized_slots()-rcp_slots;
        out.expert_memo_slots=executor.memo_slots()-memo_slots;
        out.operation_memo_lookups=executor.operation_lookups()-op_lookups;
        out.operation_memo_hits=executor.operation_hits()-op_hits;
        out.operation_memo_stores=executor.operation_stores()-stores;
        out.restored_operation_hits=executor.restored_operation_hits()-restored_hits;
        out.restored_operation_overwrites=executor.restored_operation_overwrites()-restored_overwrites;
        out.prior_turn_hits=executor.prior_turn_hits()-prior_hits;
        out.live_operation_records=executor.live_operation_records();
        out.operation_new_slots=executor.new_operation_slots()-new_slots;
        out.operation_overwrites=executor.operation_overwrites()-overwrites;
        out.operation_memo_admission_rejected=executor.operation_admission_rejections()-rejected;
        out.prefill_operation_hits=executor.prefill_operation_hits()-prefill_hits;
        out.prefill_operation_lookups=executor.prefill_operation_lookups()-prefill_lookups;
        out.request_setup_ms=setup_ms;
        out.operation_memo_bypassed_nodes=executor.memo_bypassed_nodes()-bypassed;
        out.routed_prepared_reuses=executor.prepared_reuses()-prepared;
        const auto partial_after=executor.partial_counters();
        out.partial_memo_bytes=executor.partial_bytes();out.partial_memo_tensors=executor.partial_tensors();
        out.partial_memo_calls=executor.partial_calls()-partial_calls;
        out.partial_unchanged_pairs=partial_after.unchanged_pairs-partial_before.unchanged_pairs;
        out.partial_delta_pairs=partial_after.delta_pairs-partial_before.delta_pairs;
        out.partial_eligible_pairs=partial_after.eligible_pairs-partial_before.eligible_pairs;
        out.partial_reused_experts=partial_after.reused_experts-partial_before.reused_experts;
        if(ready_){
            out.ready_telemetry=true;
            out.ready_group_lookups=ready_->lookups()-group_lookups;
            out.ready_group_hits=ready_->hits()-group_hits;
            out.ready_prefetch_bytes=executor.ready_prefetch_bytes()-prefetched;
            need(out.ready_group_hits<=out.ready_group_lookups&&out.ready_group_lookups*epoch.active_experts()==out.expert_slots,
                "request ready group accounting");
        }
        need(out.expert_slots==std::uint64_t(out.prompt_tokens-out.prefill_tokens_reused+out.decoded_tokens+out.knowledge_tokens+out.meow_thought_kv)*epoch.specs.size()*epoch.active_experts()&&
            out.expert_memo_slots<=out.expert_slots&&out.expert_gpu_slots<=out.expert_slots-out.expert_memo_slots&&
            out.operation_memo_hits<=out.operation_memo_lookups&&out.expert_memo_slots==out.operation_memo_hits*epoch.active_experts(),
            "request expert accounting");
        if(epoch.operation_memo_slots)
            need(out.operation_memo_bypassed_nodes==0&&
                out.operation_memo_lookups==out.expert_slots/epoch.active_experts()&&
                out.operation_memo_lookups==out.operation_memo_hits+out.operation_memo_stores+out.operation_memo_admission_rejected,
                "enabled operation memo must cover every executed routed projection");
        return out;
    }
public:
    Completion complete_dense(const std::vector<Token>& input,unsigned n,const TokenSink& sink={},
                              roots::rax2::knowledge::Session* knowledge=nullptr,bool stop_on_action_end=false){
        need(catalog_.fixed_resident()&&qualified_,"dense model not ready");
        if(dense_memo_&&dense_memo_retire_pending_){
            // Graphs reference the cache allocations. Retire their owner
            // before detaching and releasing mapped memory.
            recreate_dense_context();dense_memo_.reset();dense_memo_retire_pending_=false;
            live_chat_prefix_.clear();context_=make_dense_context(capacity_);
            std::cout<<"rax_dense_operation_memo=disabled reason=no_real_request_reuse"<<std::endl;
        }
        validate(input,n);
        if(knowledge&&knowledge->reconsider()&&(sink||!memo_qualified_||
                !roots::rax2::knowledge::checkpoints_enabled()))
            throw RequestError("reconsideration requires qualified checkpoints and buffered output");
        if(knowledge&&(roots::rax2::cognition::Trace::path()||
                roots::rax2::cognition::bridges::capture_enabled()||
                knowledge->reserve()>capacity_-input.size()-n))
            throw RequestError("live knowledge context reserve or incompatible cognition mode");
        if(roots::rax2::knowledge::full_memo_requested()&&
                (!dense_rax_||!dense_memo_||!dense_exact_cache_requested()||
                 !dense_memo_->tensor_local()||!dense_memo_->partition_persistent()||
                 dense_profile_!="all"||!memo_qualified_))
            throw RequestError("full RAX knowledge mode requires admitted all-profile persistent operation and KV checkpoint caches");
        if(dense_memo_)dense_memo_->reserve_request(n+(knowledge?knowledge->reserve():0)+
            (roots::rax2::knowledge::full_memo_requested()?unsigned(input.size()):0)+
            (knowledge&&knowledge->reconsider()?n:0));
        if(dense_memo_&&dense_memo_->growth_due()){
            recreate_dense_context();dense_memo_->grow();
            live_chat_prefix_.clear();live_chat_all_tokens_.clear();live_chat_rendered_.clear();
            context_=make_dense_context(capacity_);
        }
        if(dense_memo_)dense_memo_->finish_initial_restore();
        const auto stock_before=stock_memo_?stock_memo_->stats():roots::rax2::stock_memo::Cache::Stats{};
        const auto memo_lookups=dense_memo_?dense_memo_->lookups():0,memo_hits=dense_memo_?dense_memo_->hits():0;
        const auto before=dense_rax_?dense_rax_->launches():0;
        const auto sparse_before=dense_rax_?dense_rax_->sparse_stats():rt::SparseQ6Stats{};
        const auto hybrid_before=dense_rax_?dense_rax_->hybrid_calls():0,rows_before=dense_rax_?dense_rax_->hybrid_cpu_rows():0;
        roots::rax2::projection_delta::Tracker delta;
        const auto* delta_setting=std::getenv("ROOTS_RAX_ACTIVATION_DELTA");
        const bool measure_delta=dense_rax_&&delta_setting&&std::string_view(delta_setting)=="1"&&!roots::rax2::cognition::Trace::path();
        if(knowledge&&measure_delta)throw RequestError("live knowledge incompatible with activation intervention");
        struct ClearDelta{DenseRax* r;~ClearDelta(){if(r)r->set_delta_tracker(nullptr);}} clear{measure_delta?dense_rax_.get():nullptr};
        if(measure_delta){recreate_dense_context();dense_rax_->set_delta_tracker(&delta);context_=make_dense_context(capacity_);}
        if(dense_pager_)dense_pager_->reset_counts();
        auto result=[&]{
            if(!roots::rax2::cognition::Trace::path())return generate(catalog_,nullptr,input,n,{},memo_qualified_&&!measure_delta,sink,!measure_delta,dense_prefill_qualified_&&!measure_delta,knowledge,request_sampling_enabled()&&!measure_delta,stop_on_action_end&&!measure_delta);
            roots::rax2::cognition::Trace trace(input.size());
            try{trace.intervention=roots::rax2::cognition::Intervention::local();}
            catch(const std::exception& e){throw RequestError(e.what());}
            if(trace.intervention.enabled()&&!trace.intervention.scan&&!trace.intervention.input_swap)
                throw RequestError("fixed-resident cognition supports scan and input plans");
            auto out=[&]{roots::rax2::cognition::Scope scope(trace);return generate(catalog_,nullptr,input,n,{},false,sink);}();
            trace.write(cognition_model_,dense_rax_?dense_rax_->launches()-before:0,bool(dense_rax_),dense_admission_reason_);
            return out;
        }();
        if(kv_owner_){result.kv_vmm=true;result.kv_stats=roots_kv_vmm_query(kv_owner_.get());}
        result.execution_route=dense_rax_?"rax_projection":"stock_projection";
        result.rax_profile=dense_profile_;
        result.rax_host_submissions=dense_rax_?dense_rax_->launches()-before:0;
        if(dense_pager_){
            result.dense_worker_telemetry=true;result.worker_dma_bytes=dense_pager_->rct_dma_bytes();
            result.worker_prefetch_bytes=dense_pager_->rct_prefetch_bytes();result.worker_evictions=dense_pager_->rct_evictions();
            result.worker_resident_bytes=dense_pager_->backing();result.worker_budget_bytes=dense_pager_->budget();
            result.worker_dma_wait_ms=dense_pager_->rct_dma_wait_ms();
            result.worker_direct_gpu_sources=dense_pager_->rct_direct_gpu_nodes();result.worker_direct_mapped_sources=dense_pager_->rct_direct_host_nodes();
        }
        if(dense_rax_){result.hybrid_calls=dense_rax_->hybrid_calls()-hybrid_before;result.hybrid_cpu_rows=dense_rax_->hybrid_cpu_rows()-rows_before;}
        if(measure_delta){const auto& d=delta.stats();result.delta_pairs=d.pairs;result.delta_coordinates=d.coordinates;result.delta_changed=d.changed;
            result.delta_blocks=d.blocks;result.delta_changed_blocks=d.changed_blocks;result.delta_exact_pairs=d.exact_pairs;result.delta_sparse_pairs=d.sparse_pairs;
            result.delta_relative_l2=std::sqrt(d.difference_sq/std::max(d.reference_sq,1e-30));}
        if(dense_memo_){
            dense_memo_->note_request();
            result.dense_memo_telemetry=true;
            result.dense_memo_lookups=dense_memo_->lookups()-memo_lookups;result.dense_memo_hits=dense_memo_->hits()-memo_hits;
            result.dense_memo_bytes=dense_memo_->bytes();result.dense_memo_used_bytes=dense_memo_->used_bytes();
            result.dense_memo_persistent=dense_memo_->partition_persistent();
            result.dense_memo_restored_records=dense_memo_->partition_restored();
            result.dense_memo_queued_records=dense_memo_->partition_queued();
            result.dense_memo_saved_records=dense_memo_->partition_saved();
            // Do not abandon on tiny prompts. Retire after a substantial
            // real request if fewer than 0.1% of lookups hit.
            if(catalog_.dense&&!dense_memo_->tensor_local()&&result.dense_memo_lookups>=4096&&result.dense_memo_hits<result.dense_memo_lookups/1000)
                dense_memo_retire_pending_=true;
        }
        if(stock_memo_){
            const auto after=stock_memo_->stats(true);
            result.dense_memo_telemetry=true;
            result.dense_memo_lookups=after.lookups-stock_before.lookups;
            result.dense_memo_hits=after.hits-stock_before.hits;
            result.dense_memo_bytes=stock_memo_->bytes();result.dense_memo_used_bytes=after.used_bytes;
        }
        if(dense_rax_&&dense_rax_->sparse_matrices()){
            const auto d=dense_rax_->sparse_stats();result.sparse_cache_bytes=dense_rax_->sparse_bytes();
            result.sparse_changed_blocks=d.changed-sparse_before.changed;result.sparse_reused_blocks=d.reused-sparse_before.reused;
            result.sparse_exceptional_blocks=d.exceptional-sparse_before.exceptional;
            result.sparse_delta_words=d.delta_words-sparse_before.delta_words;result.sparse_reused_words=d.reused_words-sparse_before.reused_words;
            result.sparse_recomputed_words=d.recomputed_words-sparse_before.recomputed_words;
        }
        ++completed_;return result;
    }
    bool dense_pressure()const{
        const auto limits=policy::runtime_limits(limits_,rule_);
        if(!dense_gpu_layers_)return false;
        const auto mem=roots::rax2::dense_memory::sample(free_gpu());
        return !roots::rax2::dense_placement::runtime_fits(dense_gpu_layers_,dense_charge(),
            std::min(limits.cap,requested_),mem.available(),limits.floor,dense_workspace_);
    }
    // Replan only between independent requests. Retire graphs/hooks before
    // moving weights, requalify the new placement, never increase a cap.
    // A monotonically shrinking ceiling prevents WDDM pressure oscillation.
    bool dense_reconcile(const char* path,llama_model_params mp){
        bool changed=false,worker_failed=false;
        if(dense_pager_){
            try{
                const auto mem=roots::rax2::dense_memory::sample(free_gpu());
                const auto cap=std::min(dense_pager_->catalog_bytes(),dense_worker_budget(mem.available(),dense_pager_->backing()));
                if(cap<dense_pager_->budget()||cap-dense_pager_->budget()>=32*policy::mib){
                    dense_pager_->resize_rct_budget(cap);
                    // Physical pool resize is not a logical placement epoch.
                    // Do not emit a replan record with an unchanged epoch.
                }
                if(!dense_pressure())return changed;
            }catch(const std::exception& e){worker_failed=true;std::cerr<<"rax_dense_worker_fallback=yes reason="<<e.what()<<std::endl;}
        }
        while(catalog_.auto_budget&&(worker_failed||dense_pressure())&&dense_gpu_layers_){
            worker_failed=false;
            const unsigned old=dense_gpu_layers_,ceiling=old-1;
            std::cout<<"rax_dense_replan=yes previous_gpu_layers="<<old
                <<" max_gpu_layers="<<ceiling<<" reason=owner_memory_budget"<<std::endl;
            retire_dense_model();
            dense_owner_.failure=nullptr;dense_audit_=false;qualified_=false;
            dense_profile_="stock";dense_admission_reason_="not_evaluated";qualification_values_=0;
            vocab_=nullptr;nv_=0;++dense_placement_epoch_;
            initialize_dense(path,mp,capacity_,ceiling,false);
            changed=true;
        }
        return changed;
    }
    void dense_status(const char* prefix)const{
        const auto limits=policy::runtime_limits(limits_,rule_);
        const auto mem=roots::rax2::dense_memory::sample(free_gpu());
        const auto free=mem.cuda_free;
        const bool ready=roots::rax2::dense_placement::runtime_fits(dense_gpu_layers_,dense_charge(),
            std::min(limits.cap,requested_),mem.available(),limits.floor,dense_workspace_);
        const auto kv=roots_kv_vmm_query(kv_owner_.get());
        std::cout<<prefix<<" version=1 status="<<(ready?"ready":"pressure")
            <<" rax_attention_policy="<<(roots_rax_attention_mesh_enabled()?"mesh":roots_rax_attention_enabled()?"recursive":"stock")
            <<" rax_kv_tma_requested="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()?"yes":"no")
            <<" rax_kv_tma_mma_requested="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()&&
                (roots_rax_attention_tma_mma_requested()||roots_rax_attention_tma_mma_auto())?"yes":"no")
            <<" rax_kv_tma_mma_mode="<<(roots_rax_attention_tma_mma_auto()?"auto":roots_rax_attention_tma_mma_requested()?"force":"off")
            <<" rax_kv_tma_residency="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()&&
                roots_rax_attention_tma_residency_requested()?"yes":"no")
            <<" kv_owner="<<(kv_owner_?"rax_vmm":"llama")
            <<" kv_reserved_bytes="<<kv.reserved_bytes<<" kv_committed_bytes="<<kv.committed_bytes
            <<" kv_prepared_cells="<<kv.prepared_cells<<" kv_growth_events="<<kv.growth_events
            <<" kv_buffers="<<kv.buffers<<" kv_fallback_buffers="<<kv.fallback_buffers
            <<" model_route="<<catalog_.model_route()<<" context_capacity="<<capacity_<<" vocab="<<nv_
            <<" requests="<<completed_<<" exact_startup_logits="<<qualification_values_
            <<" gpu_layers="<<dense_gpu_layers_<<" cpu_layers="<<catalog_.dense_layer_bytes.size()-dense_gpu_layers_
            <<" gpu_weight_charge_bytes="<<dense_charge()<<" gpu_free_bytes="<<free
            <<" gpu_free_before_bytes="<<dense_gpu_free_before_<<" gpu_free_after_load_bytes="<<dense_gpu_free_loaded_
            <<" estimated_kv_bytes="<<dense_kv_charge_<<" gpu_auto_fit="<<(catalog_.auto_budget?"yes":"no")
            <<" gpu_output="<<(dense_gpu_layers_?"yes":"no")<<" loader_gpu_layers="<<(dense_pager_?256:dense_gpu_layers_?dense_gpu_layers_+1:0)
            <<" placement_epoch="<<dense_placement_epoch_<<" gpu_effective_free_bytes="<<mem.available()
            <<" prompt_memo_enabled="<<(memo_qualified_?"yes":"no")
            <<" prompt_memo_cap_bytes="<<(memo_?memo_->limit():0)
            <<" dense_memo_tensor_count="<<(dense_memo_?dense_memo_->tensor_count():0)
            <<" dense_memo_max_record_words="<<(dense_memo_?dense_memo_->largest_record_words():0)
            <<" native_evidence_batch="<<(native_evidence_batch_qualified_?"yes":"no")
            <<" canonical_index_enabled="<<(native_index_&&native_index_->healthy()?"yes":"no")
            <<" segment_memo_enabled="<<(segment_memo_&&segment_memo_->healthy()?"yes":"no")
            <<" segment_memo_restored="<<(segment_memo_?segment_memo_->restored():0)
            <<" live_full_memo="<<(roots::rax2::knowledge::full_memo_requested()?"yes":"no")
            <<" dense_prefill_width="<<(dense_prefill_qualified_?dense_prefill_width_:1)
            <<" dense_decode_threads="<<threads_<<" dense_requested_threads="<<dense_requested_threads_
            <<" dense_runtime_reserve_bytes="<<dense_workspace_
            <<" dxgi_local_valid="<<(mem.local_valid?"yes":"no")<<" dxgi_local_budget_bytes="<<mem.local_budget
            <<" dxgi_local_usage_bytes="<<mem.local_usage<<" ram_available_bytes="<<mem.ram_available
            <<" ram_commit_available_bytes="<<mem.commit_available
            <<" floor_bytes="<<limits.floor<<" effective_cap_bytes="<<std::min(limits.cap,requested_)<<" rax_admitted="<<(dense_rax_?"yes":"no")
            <<" dense_host_submissions="<<(dense_rax_?dense_rax_->launches():0)
            <<" dense_sparse_matrices="<<(dense_rax_?dense_rax_->sparse_matrices():0)
            <<" dense_sparse_cache_bytes="<<(dense_rax_?dense_rax_->sparse_bytes():0)
            <<" dense_hybrid_percent="<<(dense_rax_?dense_rax_->hybrid_percent():0)
            <<" dense_mapped_direct="<<(dense_pager_&&dense_worker_mapped_?"yes":"no")
            <<" dense_memo_enabled="<<(dense_memo_?"yes":"no")
            <<" dense_memo_storage="<<(!dense_memo_?"none":dense_memo_->gpu_resident()?"gpu":"mapped_ram")
            <<" dense_memo_persistent="<<(dense_memo_&&dense_memo_->partition_persistent()?"yes":"no")
            <<" dense_memo_restored_records="<<(dense_memo_?dense_memo_->partition_restored():0)
            <<" dense_memo_queued_records="<<(dense_memo_?dense_memo_->partition_queued():0)
            <<" dense_memo_saved_records="<<(dense_memo_?dense_memo_->partition_saved():0)
            <<" dense_memo_layout="<<(!dense_memo_?"none":dense_memo_->tensor_local()?"tensor_local_retained":"global")
            <<" dense_memo_records_per_tensor="<<(dense_memo_?dense_memo_->window():0)
            <<" dense_memo_bytes="<<(dense_memo_?dense_memo_->bytes():0)
            <<" dense_memo_used_bytes="<<(dense_memo_?dense_memo_->used_bytes():0)
            <<" dense_memo_persistent="<<(dense_memo_&&dense_memo_->persistent_partitions()?"yes":"no")
            <<" dense_memo_records_restored="<<(dense_memo_?dense_memo_->persistent_restored():0)
            <<" dense_memo_records_saved="<<(dense_memo_?dense_memo_->persistent_saved():0)
            <<" dense_prepared_reuses="<<(dense_rax_?dense_rax_->backend_prepared_reuses():0)
            <<" dense_pair_claims="<<(dense_rax_?dense_rax_->backend_pair_claims():0)
            <<" dense_glu_groups="<<(dense_rax_?dense_rax_->backend_glu_groups():0)
            <<" dense_glu_stock_qualified="<<(dense_rax_?dense_rax_->backend_glu_qualified():0)
            <<" dense_glu_stock_rejected="<<(dense_rax_?dense_rax_->backend_glu_rejected():0)
            <<" dense_used_matrices="<<(dense_rax_?dense_rax_->backend_used_matrices():0)
            <<" dense_counter_scope=host_only"
            <<" rax_profile="<<dense_profile_<<" rax_admission_reason="<<dense_admission_reason_
            <<" routed_host_submissions="<<(dense_rax_?dense_rax_->routed_submissions():0)
            <<" elastic_pool="<<(dense_pager_?"yes":"no")<<" elastic_workers="<<(dense_pager_?"yes":"no")
            <<" residency_mode="<<(dense_pager_?"dense_dma_next_use":"fixed_cpu_gpu")
            <<" worker_catalog_bytes="<<(dense_pager_?dense_pager_->catalog_bytes():0)
            <<" worker_budget_bytes="<<(dense_pager_?dense_pager_->budget():0)
            <<" worker_resident_bytes="<<(dense_pager_?dense_pager_->backing():0)
            <<" routed_kernel="<<(catalog_.routed_resident?(dense_rax_&&dense_rax_->routed_submissions()?"qualified_resident":"stock"):"none")<<" chat_template_supported="<<(chat_template_supported()?"yes":"no")
<<<<<<< HEAD
            <<" chat_template_backend=pinned_jinja token_streaming=yes automatic_prediction_budget=yes chat_history=yes live_chat_kv=yes history_probe=yes lotus_action_stop=yes"
=======
            <<" chat_template_backend=pinned_jinja token_streaming=yes automatic_prediction_budget=yes chat_history=yes live_chat_kv=yes meow_protocol=1 meow_think=1"
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            <<" live_knowledge="<<(roots::rax2::knowledge::enabled()?"yes":"no")<<std::endl;
    }
    Completion complete(const Catalog& epoch,MappedExecutor& executor,const std::vector<Token>& input,unsigned n,const TokenSink& sink={},bool retain_chat=false,
                        roots::rax2::knowledge::Session* knowledge=nullptr,bool stop_on_action_end=false){
        if(knowledge&&roots::rax2::cognition::Trace::path())throw RequestError("live knowledge incompatible with cognition trace");
        auto out=[&]{
            if(!roots::rax2::cognition::Trace::path())return generate_mapped(epoch,executor,input,n,{},sink,retain_chat,knowledge,request_sampling_enabled(),stop_on_action_end);
            if(epoch.active_experts()>8)throw RequestError("cognition diagnostic supports up to eight active experts");
            roots::rax2::cognition::Trace trace(input.size());
            try{trace.intervention=roots::rax2::cognition::Intervention::local();}
            catch(const std::exception& e){throw RequestError(e.what());}
            if(trace.intervention.enabled()){
                // Do not mix an intentionally perturbed experiment with
                // persisted operation state. Ordinary requests unchanged.
                if(catalog_.operation_memo_slots||persistent_)
                    throw RequestError("disable operation memo and persistent cache for cognition intervention");
                if(!trace.intervention.scan){
                    const auto found=std::find_if(epoch.specs.begin(),epoch.specs.end(),[&](const auto& spec){
                        return spec.name==trace.intervention.binding&&
                            (trace.intervention.input_swap?trace.intervention.replacement.size()==spec.cols:
                                trace.intervention.expert<spec.experts);
                    });
                    if(found==epoch.specs.end())throw RequestError("intervention target or input extent not in mapped catalog");
                }
            }
            const auto before=executor.selected_slots();
            auto result=[&]{roots::rax2::cognition::Scope scope(trace);return generate_mapped(epoch,executor,input,n,{},sink);}();
            // Count actual routed projections independently of placement or memo hits.
            const auto calls=(executor.selected_slots()-before)/epoch.active_experts();
            trace.write(cognition_model_,calls,qualified_,qualified_?"mapped_exact_candidate":"not_qualified");
            return result;
        }();
        ++completed_;
        if(persistent_)try{executor.persist_operations();}
        catch(const std::exception&){std::cerr<<"rax_persistent_cache_error=yes action=defer_checkpoint\n";}
        out.operation_dirty=executor.dirty_records();
        if(persistent_){
            out.operation_submitted=persistent_->op_submitted();
            out.operation_written=persistent_->op_saved();
            out.operation_flushed=persistent_->op_flushed();
            out.operation_writer_failed=persistent_->failed();
        }
        if(ready_&&routing_store())try{(void)routing_store()->profile(ready_->profile());}
        catch(const std::exception&){std::cerr<<"rax_routing_profile_error=yes action=defer_checkpoint\n";}
        return out;
    }
    // Local diagnostic, not an HTTP request. Reuse the immutable RAM
    // slabs and one ordinary full-tensor scratch projection oracle.
    // No pool is resident while building the reference. Compare the
    // actual greedy continuation twice with a context reset in between.
    CompletionVerification verify_completion(const std::vector<Token>& input,unsigned n){
        validate(input,n);
        need(n<=64&&input.size()+n<=128,"verification cap: 64 predictions, 128 total positions");
        Qualification ref;
        CompletionVerification result;
        backing_->with_pool(0,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes){
            StockKernelExecutor oracle(catalog_,context,spans);
            result.reference=generate(catalog_,&oracle,input,n,[&](std::size_t pos,Token token,const float* logits){
                need(pos==ref.inputs.size(),"stock diagnostic position");
                (void)top_finite(logits,nv_);
                ref.inputs.push_back(token);ref.logits.emplace_back(logits,logits+nv_);
            });
            oracle.report();
        });
        result.expected_positions=ref.inputs.size();
        result.expected_logits=std::uint64_t(ref.inputs.size())*nv_;
        result.exact=true;
        with_epoch(policy::unlimited,[&](const Catalog& epoch,MappedExecutor& executor){
            if(memo_)memo_->clear(); // first mapped diagnostic pass is cold
            for(auto& pass:result.passes){
                std::size_t position=0;
                bool prefix=true;
                auto difference=[&](std::size_t pos){
                    pass.first_difference=std::min(pass.first_difference,pos);
                };
                pass.completion=generate_mapped(epoch,executor,input,n,[&](std::size_t pos,Token token,const float* logits){
                    position=pos;
                    if(position>=ref.inputs.size()||ref.inputs[position]!=token){
                        prefix=false;difference(position);
                    }
                    // Only compare logits for a still-identical prefix.
                    // After greedy divergence they are different tasks.
                    if(prefix){
                        ++pass.compared_positions;pass.compared_logits+=nv_;
                        for(unsigned j=0;j<nv_;++j){
                            if(std::bit_cast<std::uint32_t>(logits[j])==std::bit_cast<std::uint32_t>(ref.logits[position][j]))
                                ++pass.exact_logits;
                            else difference(position);
                        }
                    }
                    ++position;
                });
                pass.same_tokens=pass.completion.tokens==result.reference.tokens&&
                    pass.completion.stopped==result.reference.stopped;
                if(position!=ref.inputs.size())difference(std::min(position,ref.inputs.size()));
                const auto skipped=std::uint64_t(pass.completion.prefill_tokens_reused)*nv_;
                need(skipped<=result.expected_logits,"diagnostic memo extent");
                const auto expected=result.expected_logits-skipped;
                pass.exact=pass.same_tokens&&expected&&pass.compared_logits==expected&&
                    pass.exact_logits==expected&&pass.completion.content==result.reference.content;
                result.exact=result.exact&&pass.exact;
            }
        });
        return result;
    }
    void qualify_routed_prefill(const Catalog& epoch,MappedExecutor& executor){
        if(routed_prefill_width_<=1||!executor.supports_batch())return;
        bool exact=true;double serial_ms=0,batch_ms=0;
        unsigned tested=0;
        try{
            for(const char* prompt:{"The quick brown fox jumps over the lazy dog. Explain how a computer can use memory, instructions, and arithmetic to perform a task. Describe the steps in simple terms and give a concrete example of each step.",
                "Explain how a binary search finds an item in a sorted array. Start from the middle element and discuss the comparison, the remaining interval, the termination condition, and the reason that the running time is logarithmic."}){
                auto ids=tokenize(prompt);
                if(ids.size()<=routed_prefill_width_||ids.size()+1>=capacity_)continue;
                reset();Hook serial(epoch,&executor);
                auto start=Clock::now();const float* result=nullptr;
                for(auto id:ids)result=decode(serial,id);
                const Token next=Token(top_finite(result,nv_));
                std::vector<float> expected(result,result+nv_);
                const auto* after=decode(serial,next);
                std::vector<float> expected_after(after,after+nv_);
                serial_ms+=elapsed(start);
                reset();Hook batch(epoch,&executor);
                start=Clock::now();
                std::size_t at=0;
                while(ids.size()-at>routed_prefill_width_){
                    const auto count=routed_prefill_width_;
                    batch.decode_batch(context_.get(),ids.data()+at,count);
                    if(kv_owner_&&roots_kv_vmm_index_enabled())roots_kv_vmm_index_retire(kv_owner_.get());
                    at+=count;tested+=count;
                }
                for(;at<ids.size();++at)result=decode(batch,ids[at]);
                for(unsigned j=0;j<nv_;++j)exact&=std::bit_cast<std::uint32_t>(result[j])==std::bit_cast<std::uint32_t>(expected[j]);
                result=decode(batch,next);
                for(unsigned j=0;j<nv_;++j)exact&=std::bit_cast<std::uint32_t>(result[j])==std::bit_cast<std::uint32_t>(expected_after[j]);
                batch_ms+=elapsed(start);
            }
        }catch(const std::exception& e){
            exact=false;std::cerr<<"rax_routed_prefill_trial_failed="<<e.what()<<std::endl;
        }
        reset();
        routed_prefill_qualified_=exact&&tested>=routed_prefill_width_*2&&batch_ms<serial_ms;
        std::cout<<"rax_routed_prefill_qualification="<<(routed_prefill_qualified_?"admitted":"disabled")
            <<" width="<<routed_prefill_width_<<" exact_logits="<<(exact&&tested?"yes":"no")
            <<" tested_tokens="<<tested<<" serial_ms="<<serial_ms<<" batch_ms="<<batch_ms<<std::endl;
    }
    // All calls stay on the owning decoder thread. The callback cannot
    // retain a pointer to a fabric allocation beyond this epoch.
    template<class F> void with_epoch(std::uint64_t ceiling,F&& fn){
        const auto next=plan();
        const auto pool=policy::epoch_pool(next,ceiling,catalog_.pool_slot_bytes());
        std::cout<<"rax_api_pool_admission=yes requested_ceiling_bytes="<<ceiling
            <<" fresh_plan_bytes="<<next.pool<<" admitted_pool_bytes="<<pool<<std::endl;
        Catalog epoch=catalog_;epoch.budget=pool;
        backing_->with_pool(epoch.elastic?0:pool,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
            MappedExecutor executor(epoch,context,spans,epoch.elastic?pool:capacity,ready_.get(),persistent_.get(),routing_store(),false);
            ++epochs_;
            const bool first_epoch=!qualified_;
            if(first_epoch){
                if(routed_startup_verification_){
                    executor.warm_ready_profile();
                    qualify(epoch,executor);
                }else{
<<<<<<< HEAD
                    // Same canonical activation quantization, reused only
                    // for identical gate/up input on the ordered stream.
                    // Partial-dot candidates retain separate qualification.
                    const auto* prepared=std::getenv("ROOTS_RAX_ROUTED_PREPARED_REUSE");
                    executor.set_qualification_paths(true,!(prepared&&std::string_view(prepared)=="0"));
=======
                    // Normal startup has no stock teacher logits. Only the
                    // opt-in batch parity trial is run in ordinary mode.
                    executor.set_qualification_paths(true,false);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                    memo_qualified_=bool(memo_);
                    qualified_=true;
                    std::cout<<"rax_api_qualification=skipped reason=normal_runtime startup_verification=no"<<std::endl;
                }
                if(routed_prefill_width_>1)qualify_routed_prefill(epoch,executor);
                if(routed_startup_verification_||routed_prefill_width_>1)executor.clear_operations();
                if(persistent_)try{
                    const auto* async_setting=roots::rax2::command::get("--async-operation-restore");
                    const bool stream_allowed=!(async_setting&&std::string_view(async_setting)=="0");
                    const bool stream_candidate=stream_allowed&&persistent_->has_operation_payload();
                    if(!stream_candidate)executor.restore_operations();
                    if(!stream_candidate&&!persistent_->op_restored()&&operation_import_slots_&&!operation_import_archive_.empty()){
                        try{
                            roots::rax2::persist::IndexedArchive old(operation_import_archive_,
                                std::uint64_t(operation_import_slots_)*catalog_.specs.size(),
                                catalog_.operation_memo_bytes/(std::uint64_t(catalog_.operation_memo_slots)*catalog_.specs.size()),
                                memo_&&!independent_prompt_memo_?memo_->limit():0,ready_?ready_->profile_bytes():0,
                                operation_family_identity_,catalog_.file_bytes);
                            executor.import_operations(old,operation_import_slots_);
                        }catch(const std::exception& e){
                            std::cerr<<"rax_operation_capacity_import_failed="<<e.what()<<std::endl;
                        }
                    }
<<<<<<< HEAD
                    if(first_epoch&&routed_startup_verification_&&!persistent_->op_restored()&&!executor.imported_operations()&&catalog_.operation_memo_slots&&
                        !(std::getenv("ROOTS_RAX_PERSIST_ARCHIVE")&&*std::getenv("ROOTS_RAX_PERSIST_ARCHIVE"))){
                        try{executor.recover_legacy_operations();}
                        catch(const std::exception& e){std::cerr<<"rax_legacy_operation_recovery_failed="<<e.what()<<std::endl;}
                    }
                    if(first_epoch&&memo_qualified_&&memo_&&!independent_prompt_memo_)persistent_->restore_kv(capacity_,nv_,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
=======
                    // Never discover or replay unrelated old archives on
                    // the production startup path. Explicit reuse opens
                    // the selected archive directly under its own identity.
                    if(!stream_candidate&&!persistent_->op_restored()&&!executor.imported_operations()&&catalog_.operation_memo_slots)
                        std::cout<<"rax_legacy_operation_recovery=skipped reason=normal_runtime_no_replay use=--reuse-archive"<<std::endl;
                    if(first_epoch&&memo_qualified_&&memo_)persistent_->restore_kv(capacity_,nv_,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                        if(n>memo_->limit()-memo_->bytes()||count>(memo_->limit()-memo_->bytes()-n)/4)return false;
                        if(!memo_->prepare(input,count,n))return false;
                        std::memcpy(memo_->write_data(),data,n);return memo_->commit(n);
                    });
                    if(stream_candidate&&!executor.start_operation_restore())executor.restore_operations();
                }catch(const std::exception& e){
                    std::cerr<<"rax_persistent_cache_error=yes action=partial_restore reason="<<e.what()<<std::endl;
                    if(operation_owner_ref_)throw;
                }
            }
            fn(epoch,executor);
            executor.stop_operation_restore();
            if(persistent_)try{
                const auto checkpoint_start=Clock::now();
                const auto pending=executor.dirty_records();
                if(pending)std::cout<<"rax_shutdown_checkpoint=yes phase=enqueue pending_records="<<pending<<std::endl;
                executor.persist_operations(true);
                if(memo_qualified_&&memo_&&!independent_prompt_memo_)memo_->visit([&](const auto& entry){
                    (void)persistent_->kv(entry.prefix(),entry.data(),entry.state_size(),true);
                });
                std::cout<<"rax_shutdown_checkpoint=yes phase=enqueued pending_records="<<executor.dirty_records()
                    <<" enqueue_ms="<<elapsed(checkpoint_start)<<std::endl;
            }catch(const std::exception&){std::cerr<<"rax_persistent_cache_error=yes action=shutdown_checkpoint\n";}
            if(ready_&&routing_store())try{(void)routing_store()->profile(ready_->profile(),true);}
            catch(const std::exception&){std::cerr<<"rax_routing_profile_error=yes action=shutdown_checkpoint\n";}
            if(executor.stats.nodes)executor.report();
            executor.retire_ready();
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
        const auto kv=roots_kv_vmm_query(kv_owner_.get());
        std::cout<<prefix<<" version=1 status="<<(free>=next.floor?"ready":"pressure")
            <<" rax_attention_policy="<<(roots_rax_attention_mesh_enabled()?"mesh":roots_rax_attention_enabled()?"recursive":"stock")
            <<" rax_kv_tma_requested="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()?"yes":"no")
            <<" rax_kv_tma_mma_requested="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()&&
                (roots_rax_attention_tma_mma_requested()||roots_rax_attention_tma_mma_auto())?"yes":"no")
            <<" rax_kv_tma_mma_mode="<<(roots_rax_attention_tma_mma_auto()?"auto":roots_rax_attention_tma_mma_requested()?"force":"off")
            <<" rax_kv_tma_residency="<<(roots_rax_attention_mesh_enabled()&&roots_rax_attention_tma_requested()&&
                roots_rax_attention_tma_residency_requested()?"yes":"no")
            <<" kv_owner="<<(kv_owner_?"rax_vmm":"llama")
            <<" kv_reserved_bytes="<<kv.reserved_bytes<<" kv_committed_bytes="<<kv.committed_bytes
            <<" kv_prepared_cells="<<kv.prepared_cells<<" kv_growth_events="<<kv.growth_events
            <<" kv_buffers="<<kv.buffers<<" kv_fallback_buffers="<<kv.fallback_buffers
            <<" context_capacity="<<capacity_<<" vocab="<<nv_
            <<" routed_prefill_width="<<catalog_.routed_prefill_width
            <<" model_route=paged_routed expert_count="<<catalog_.experts()<<" active_experts="<<catalog_.active_experts()
            <<" gpu_layers="<<paged_gpu_layers_<<" cpu_layers="<<paged_model_layers_-paged_gpu_layers_
            <<" pool_bytes="<<executor.pool_bytes()<<" populated_bytes="<<executor.populated_bytes()
            <<" ram_packed_bytes="<<backing_->stored_bytes()<<" ram_logical_bytes="<<catalog_.weight_bytes
            <<" rcp_compressed_experts="<<backing_->compressed_experts()
            <<" ram_encoding="<<(catalog_.compact?"RCP1_mixed":catalog_.heterogeneous?"raw_mixed":catalog_.specs.front().type==GGML_TYPE_Q4_K?"raw_Q4_K":"raw_Q5_K")
            <<" source_read_bytes="<<backing_->source_bytes()
            <<" trial_source_bytes=0 gpu_free_bytes="<<free<<" floor_bytes="<<next.floor
            <<" effective_cap_bytes="<<next.cap<<" requests="<<completed_<<" pool_epochs="<<epochs_
            <<" selected_slots="<<executor.selected_slots()<<" gpu_slots="<<executor.gpu_slots()
            <<" gpu_evictions="<<executor.evictions()<<" uploaded_weight_bytes="<<executor.upload_bytes()
            <<" adaptive_backfill="<<(executor.adaptive_backfill()?"yes":"no")
            <<" rebalance_batches="<<executor.rebalance_batches()
            <<" ready_group_memo="<<(ready_?"yes":"no")
            <<" ram_ready_bytes="<<backing_->stored_bytes()
            <<" ready_group_entries="<<(ready_?ready_->group_count():0)
            <<" ready_group_lookups="<<(ready_?ready_->lookups():0)
            <<" ready_group_hits="<<(ready_?ready_->hits():0)
            <<" ready_retired_experts="<<(ready_?ready_->retired():0)
            <<" ready_prefetch_bytes="<<executor.ready_prefetch_bytes()
            <<" prepared_projection_plans="<<catalog_.specs.size()
            <<" elastic_pool="<<(executor.elastic_pool()?"yes":"no")
            <<" elastic_workers="<<(executor.elastic_workers()?"yes":"no")
            <<" online_worker_batches="<<executor.worker_batches()
            <<" online_worker_replacements="<<executor.worker_replacements()
            <<" async_demotion_batches="<<executor.async_demotions()
            <<" compute_demotion_event_waits="<<executor.demotion_waits()
            <<" pool_segments="<<executor.pool_segments()
            <<" pool_resizes="<<executor.pool_resizes()
            <<" pool_retired_slots="<<executor.pool_retired_slots()
            <<" pool_preserved_slots="<<executor.pool_preserved_slots()
            <<" operation_memo_bytes="<<catalog_.operation_memo_bytes
            <<" operation_memo_qualified="<<(qualified_&&catalog_.operation_memo_slots?"yes":"no")
            <<" operation_memo_slots_per_tensor="<<catalog_.operation_memo_slots
            <<" operation_memo_target_slots="<<catalog_.operation_memo_target_slots
            <<" operation_memo_pressure_limited="<<(catalog_.operation_memo_pressure_limited?"yes":"no")
            <<" operation_memo_policy="<<(catalog_.operation_memo_slots?"all_projections_all_tokens":"disabled")
            <<" segment_memo_enabled="<<(segment_memo_&&segment_memo_->healthy()?"yes":"no")
            <<" segment_memo_policy="<<(segment_memo_?"adaptive_prefill":"not_admitted")
            <<" segment_memo_bytes="<<(segment_memo_?segment_memo_->bytes():0)
            <<" segment_row_budget_bytes="<<segment_row_budget_
            <<" segment_memo_restored="<<(segment_memo_?segment_memo_->restored():0)
            <<" operation_memo_lookups="<<executor.operation_lookups()
            <<" operation_memo_hits="<<executor.operation_hits()
            <<" operation_memo_bypassed_nodes="<<executor.memo_bypassed_nodes()
            <<" routed_prepared_reuses="<<executor.prepared_reuses()
            <<" partial_memo_bytes="<<executor.partial_bytes()<<" partial_memo_tensors="<<executor.partial_tensors()
            <<" partial_memo_calls="<<executor.partial_calls()
            <<" memo_slots="<<executor.memo_slots()
            <<" prompt_memo_enabled="<<(memo_qualified_?"yes":"no")
            <<" prompt_memo_bytes="<<(memo_?memo_->bytes():0)
            <<" prompt_memo_cap_bytes="<<(memo_?memo_->limit():0)
            <<" prompt_memo_entries="<<(memo_?memo_->entry_count():0)
            <<" independent_prompt_archive="<<(independent_prompt_memo_?"yes":"no")
            <<" prompt_checkpoint_restored="<<(prompt_persistent_?prompt_persistent_->kv_restored():0)
            <<" prompt_memo_evictions="<<(memo_?memo_->evictions():0)
            <<" prompt_memo_hits="<<memo_hits_
            <<" prompt_memo_reused_tokens="<<memo_reused_tokens_
            <<" persistent_cache="<<(persistent_?"yes":"no")
            <<" persistent_write_failed="<<(persistent_&&persistent_->failed()?"yes":"no")
            <<" routed_prefill_width="<<(routed_prefill_qualified_?routed_prefill_width_:1)
            <<" canonical_index_enabled="<<(native_index_&&native_index_->healthy()?"yes":"no")
            <<" segment_memo_enabled="<<(segment_memo_&&segment_memo_->healthy()?"yes":"no")
            <<" operation_restore_active="<<(executor.operation_restore_active()?"yes":"no")
            <<" persistent_operation_records_restored="<<(persistent_?persistent_->op_restored():0)
            <<" persistent_operation_records_imported="<<executor.imported_operations()
            <<" persistent_operation_records_indexed="<<(persistent_?persistent_->operation_restore_report().indexed:0)
            <<" persistent_operation_records_rejected="<<(persistent_?persistent_->operation_restore_report().rejected:0)
            <<" persistent_operation_index_unreadable="<<(persistent_?persistent_->operation_restore_report().unreadable_index_words:0)
            <<" operation_live_records="<<executor.live_operation_records()
            <<" persistent_operation_records_submitted="<<(persistent_?persistent_->op_submitted():0)
            <<" persistent_operation_records_saved="<<(persistent_?persistent_->op_saved():0)
            <<" persistent_archive_bytes="<<(persistent_?persistent_->archive_bytes():0)
            <<" persistent_archive_bound="<<(persistent_?persistent_->archive_bound():0)
            <<" persistent_package="<<(persistent_&&persistent_->packaged()?"yes":"no")
            <<" persistent_package_source_offset="<<(persistent_?persistent_->source_offset():0)
            <<" persistent_archive_flushes="<<(persistent_?persistent_->flushes():0)
            <<" persistent_operation_records_flushed="<<(persistent_?persistent_->op_flushed():0)
            <<" persistent_kv_flushed="<<(persistent_?persistent_->kv_flushed():0)
            <<" persistent_profile_flushed="<<(routing_store()?routing_store()->profile_flushed():0)
            <<" persistent_kv_index_entries="<<(persistent_?persistent_->kv_index_entries():0)
            <<" persistent_operation_records_dirty="<<executor.dirty_records()
            <<" persistent_kv_restored="<<(persistent_?persistent_->kv_restored():0)
            <<" persistent_kv_saved="<<(persistent_?persistent_->kv_saved():0)
            <<" persistent_profile_restored="<<(routing_store()&&routing_store()->profile_restored()?"yes":"no")
            <<" persistent_routing_cache="<<(routing_store()?"yes":"no")
            <<" persistent_profile_saved="<<(routing_store()?routing_store()->profile_saved():0)
            <<" cross_layer_predict="<<(ready_&&ready_->predictive()?"yes":"no")
            <<" predicted_promotions="<<executor.predicted_promotions()
            <<" predicted_useful="<<executor.predicted_useful()
            <<" predicted_late="<<executor.predicted_late()
            <<" exact_startup_logits="<<qualification_values_
            <<" packed_format="<<catalog_.packed_format()<<" workers=4 transfer_queues=2 async_backfill=yes"
            <<" chat_template_supported="<<(chat_template_supported()?"yes":"no")
<<<<<<< HEAD
            <<" chat_template_backend=pinned_jinja token_streaming=yes automatic_prediction_budget=yes chat_history=yes live_chat_kv=yes history_probe=yes lotus_action_stop=yes"
=======
            <<" chat_template_backend=pinned_jinja token_streaming=yes automatic_prediction_budget=yes chat_history=yes live_chat_kv=yes meow_protocol=1 meow_think=1"
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            <<" live_knowledge="<<(roots::rax2::knowledge::enabled()?"yes":"no")
            <<" production_enabled=no"<<std::endl;
    }
};
} // namespace rax_page
