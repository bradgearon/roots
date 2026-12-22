// Native process transport for the retained C++ model API.
// No HTTP socket, remote file loading, or raw pointer RPC here.
#include "model-runtime-api.h"
#include "model-cache-config.h"
#include "model-cache-diagnostic.h"
#include "cognition-bridge-replay.h"
#include "cognition-mixed.h"
#include "cognition-routed-chain.h"
#include "ggml-alloc.h"
#include <type_traits>
#include <condition_variable>
#include <deque>
#include <thread>

namespace {
using namespace rax_page;
std::string hex(std::string_view bytes){
    constexpr char alphabet[]="0123456789abcdef";std::string out;out.reserve(bytes.size()*2);
    for(unsigned char c:bytes){out+=alphabet[c>>4];out+=alphabet[c&15];}
    return out.empty()?"-":out;
}
unsigned nibble(char c){
    if(c>='0'&&c<='9')return unsigned(c-'0');
    if(c>='a'&&c<='f')return unsigned(c-'a'+10);
    throw RequestError("invalid prompt encoding");
}
std::string unhex(std::string_view h){
    if(h.empty()||h.size()%2||h.size()>131072)throw RequestError("invalid prompt extent");
    std::string out(h.size()/2,'\0');
    for(std::size_t i=0;i<out.size();++i)out[i]=char((nibble(h[2*i])<<4)|nibble(h[2*i+1]));
    return out;
}
void error(const char* code){std::cout<<"rax_api_error code="<<code<<std::endl;}
void delta(std::string_view text){std::cout<<"rax_api_delta content_hex="<<hex(text)<<std::endl;}
// Optional, additive command; never reconcile GPU pools or evaluate tokens.
template<class Model> bool history_probe(Model& model,const std::string& line){
    if(!line.starts_with("history_probe "))return false;
    try{
        const auto count=model.history_probe_tokens(unhex(std::string_view(line).substr(14)));
        const auto reserve=std::min(512u,model.context_capacity()/4);
        const bool fits=count>0&&count<model.context_capacity()&&reserve<=model.context_capacity()-count;
        std::cout<<"rax_api_history_probe tokens="<<count<<" fits="<<(fits?"yes":"no")<<std::endl;
    }catch(const ChatTemplateError&){error("chat_template_unsupported");}
    catch(const RequestError&){error("invalid_request");}
    return true;
}
bool streaming_command(const std::string& line){return line.starts_with("stream_complete ")||line.starts_with("stream_tokens ")||line.starts_with("stream_chat ")||line.starts_with("stream_formatted ")||line.starts_with("stream_history ")||line.starts_with("stream_history_action ");}
// Trusted local parent routes results through the private child pipe.
// The reader never touches CUDA, llama or physical KV addresses.
struct LiveCommand{
    std::string line;std::shared_ptr<roots::rax2::knowledge::Session> session;
};
class LiveTransport{
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<LiveCommand> commands_;
    std::weak_ptr<roots::rax2::knowledge::Session> active_;
    bool eof_=false;
public:
    void read()noexcept{
        try{
            std::string line;
            while(std::getline(std::cin,line)){
                if(line.size()>512*1024)line="invalid_extent";
                if(line.starts_with("steer ")){
                    if(!roots::rax2::knowledge::meow_enabled)continue;
                    std::istringstream in(line);std::string op,id,content,extra;
                    std::uint64_t seq=0;auto active=active_.lock();bool ok=false;
                    try{
                        if((in>>op>>id>>seq>>content)&&!(in>>extra)&&active&&active->steering()&&active->id()==id)
                            ok=active->publish(seq,"local-user",unhex(content));
                    }catch(const RequestError&){}
                    if(!ok)std::cerr<<"rax_meow_ingress=rejected"<<std::endl;
                    continue;
                }
                if(line.starts_with("web_evidence ")){
                    if(!roots::rax2::knowledge::meow_enabled)continue;
                    std::istringstream in(line);std::string op,id,source,content,extra;
                    std::uint64_t seq=0;auto active=active_.lock();bool ok=false;
                    try{
                        if((in>>op>>id>>seq>>source>>content)&&!(in>>extra)&&active&&active->steering()&&active->id()==id)
                            ok=active->publish(seq,unhex(source),unhex(content),true);
                    }catch(const RequestError&){}
                    if(!ok)std::cerr<<"rax_web_ingress=rejected"<<std::endl;
                    continue;
                }
                if(line.starts_with("knowledge ")){
                    if(!roots::rax2::knowledge::enabled())continue;
                    std::istringstream in(line);std::string op,id,source,content,extra;
                    std::uint64_t seq=0;
                    auto active=active_.lock();
                    bool ok=false;
                    try{
                        if((in>>op>>id>>seq>>source>>content)&&!(in>>extra)&&active&&!active->steering()&&active->id()==id)
                            ok=active->publish(seq,unhex(source),unhex(content));
                    }catch(const RequestError&){}
                    if(!ok)std::cerr<<"rax_knowledge_ingress=rejected"<<std::endl;
                    continue;
                }
                LiveCommand cmd{std::move(line),{}};
                const bool steer=roots::rax2::knowledge::meow_enabled&&cmd.line.starts_with("live_steer ");
                if(steer||(roots::rax2::knowledge::enabled()&&(cmd.line.starts_with("live ")||cmd.line.starts_with("live_at ")||cmd.line.starts_with("live_revise ")))){
                    std::istringstream in(cmd.line);std::string op,id,rest;unsigned reserve=0;
                    auto active=active_.lock();
                    unsigned after=0;
                    if((in>>op>>id>>reserve)&&(op=="live"||steer||(in>>after))&&after<=131072&&
                            roots::rax2::knowledge::request_id_valid(id)&&reserve&&
                            reserve<=131072&&(!active||!active->open())&&std::getline(in,rest)&&
                            !rest.empty()&&rest.front()==' '){
                        cmd.session=std::make_shared<roots::rax2::knowledge::Session>(id,reserve,after,op=="live_revise",steer);
                        active_=cmd.session;cmd.line=rest.substr(1);
                        // Only completion commands may carry knowledge. Do
                        // not permit wrapped quit/status to alter reader lifecycle.
                        if(cmd.line.starts_with("live ")||cmd.line.starts_with("live_at ")||
                            cmd.line.starts_with("live_revise ")||cmd.line.starts_with("live_steer ")||cmd.line=="quit"||cmd.line=="status"){
                            cmd.session->finish();cmd.session.reset();cmd.line="invalid_live_command";
                        }
                    }else cmd.line="invalid_live_command";
                }
                const bool quit=cmd.line=="quit";
                {std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return commands_.size()<8;});
                 commands_.push_back(std::move(cmd));}
                cv_.notify_all();
                if(quit)break;
            }
        }catch(...){std::cerr<<"rax_knowledge_ingress=reader_failed"<<std::endl;}
        {std::lock_guard lock(mutex_);eof_=true;}cv_.notify_all();
    }
    template<class Idle> bool next_with_idle(LiveCommand& cmd,Idle&& idle){
        std::unique_lock lock(mutex_);
        while(!eof_&&commands_.empty()){
            if(!cv_.wait_for(lock,std::chrono::milliseconds(25),[&]{return eof_||!commands_.empty();})){
                lock.unlock();idle();lock.lock();
            }
        }
        if(commands_.empty())return false;
        cmd=std::move(commands_.front());commands_.pop_front();lock.unlock();cv_.notify_all();return true;
    }
    bool next(LiveCommand& cmd){
        std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return eof_||!commands_.empty();});
        if(commands_.empty())return false;
        cmd=std::move(commands_.front());commands_.pop_front();lock.unlock();cv_.notify_all();return true;
    }
};
unsigned prediction_budget(unsigned requested,std::size_t prompt,unsigned capacity){
    if(prompt>=capacity)throw RequestError("prompt fills context");
    if(requested>capacity-prompt)throw RequestError("prediction count exceeds available context");
    return requested?requested:unsigned(capacity-prompt);
}
int verify_kv_vmm(){
    llama_backend_init();
    struct Guard{~Guard(){llama_backend_free();}} guard;
    ck(cudaSetDevice(0));
    auto* dev=ggml_backend_dev_by_name("CUDA0");
    need(dev&&ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    std::unique_ptr<roots_kv_vmm_owner,decltype(&roots_kv_vmm_destroy)> owner(roots_kv_vmm_create(),roots_kv_vmm_destroy);
    need(bool(owner),"KV test owner");
    ggml_init_params params{};
    params.mem_size=4*ggml_tensor_overhead();params.no_alloc=true;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init(params),ggml_free);
    need(bool(ctx),"KV test tensor context");
    auto* k=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F16,1024,8192);
    auto* v=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F16,1024,8192);
    using Buffer=std::remove_pointer_t<ggml_backend_buffer_t>;
    std::unique_ptr<Buffer,decltype(&ggml_backend_buffer_free)> buffer(nullptr,ggml_backend_buffer_free);
    {
        roots_kv_vmm_owner_scope own(owner.get());
        roots_kv_vmm_allocation_scope alloc(true);
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),ggml_backend_dev_buffer_type(dev)));
    }
    need(bool(buffer),"KV test buffer");
    ggml_backend_buffer_clear(buffer.get(),0);
    need(roots_kv_vmm_commit(owner.get(),256),"KV test first commitment");
    const auto first=roots_kv_vmm_query(owner.get());
    need(first.buffers&&first.committed_bytes&&first.committed_bytes<first.reserved_bytes,"KV test lazy allocation");
    const auto ptr=k->data;const auto ptr_v=v->data;
    const uint16_t k_marker=0x3c00,v_marker=0x4000;
    ggml_backend_tensor_set(k,&k_marker,0,sizeof(k_marker));
    ggml_backend_tensor_set(v,&v_marker,0,sizeof(v_marker));
    need(roots_kv_vmm_required(owner.get(),4096)>0,"KV test planned growth");
    need(roots_kv_vmm_commit(owner.get(),4096),"KV test growth");
    const auto grown=roots_kv_vmm_query(owner.get());
    uint16_t old_k=0,old_v=0,new_k=1,new_v=1;
    ggml_backend_tensor_get(k,&old_k,0,sizeof(old_k));
    ggml_backend_tensor_get(v,&old_v,0,sizeof(old_v));
    ggml_backend_tensor_get(k,&new_k,4095*k->nb[1],sizeof(new_k));
    ggml_backend_tensor_get(v,&new_v,4095*v->nb[1],sizeof(new_v));
    need(ptr==k->data&&ptr_v==v->data&&old_k==k_marker&&old_v==v_marker&&
        !new_k&&!new_v&&grown.committed_bytes>first.committed_bytes&&
        grown.reserved_bytes==first.reserved_bytes&&grown.growth_events>first.growth_events,
        "KV test stable addresses and exact retained/zero-initialized data");
    // Physical index diagnostic uses actual mapped CUDA rows, not a
    // synthetic address table. Resolution is only at owner retirement.
    roots_kv_vmm_index_layer(ctx.get(),2,k,v);
    roots_kv_vmm_index_stage(ctx.get(),k,0,5);
    roots_kv_vmm_row_location row{};
    need(!roots_kv_vmm_index_resolve(owner.get(),1,2,0,0,&row),"pending row must not resolve");
    ck(cudaDeviceSynchronize());roots_kv_vmm_index_retire(owner.get());
    need(roots_kv_vmm_index_resolve(owner.get(),1,2,0,0,&row)&&
        row.position==5&&row.key_address==reinterpret_cast<std::uintptr_t>(ptr)&&
        row.value_address==reinterpret_cast<std::uintptr_t>(ptr_v)&&row.key_bytes==k->nb[1]&&
        row.value_bytes==v->nb[1],"physical row location");
    const auto generation=row.generation;
    roots_kv_vmm_index_stage(ctx.get(),k,0,6);
    need(!roots_kv_vmm_index_resolve(owner.get(),1,2,0,generation,&row),"stale row");
    ck(cudaDeviceSynchronize());roots_kv_vmm_index_retire(owner.get());
    need(!roots_kv_vmm_index_resolve(owner.get(),1,2,0,generation,&row)&&
        roots_kv_vmm_index_resolve(owner.get(),1,2,0,0,&row)&&row.position==6,
        "new row generation");
    roots_kv_vmm_index_stage(ctx.get(),k,8191,7);
    roots_kv_vmm_index_retire(owner.get());
    need(!roots_kv_vmm_index_resolve(owner.get(),1,2,8191,0,&row),"unmapped row must not resolve");
    roots_kv_vmm_index_invalidate(ctx.get(),k);
    need(!roots_kv_vmm_index_resolve(owner.get(),1,2,0,0,&row),"invalidated group");
    std::cout<<"rax_kv_vmm_index_check=passed actual_addresses=yes stale_rejected=yes pending_rejected=yes unmapped_rejected=yes"<<std::endl;
    buffer.reset();
    const auto freed=roots_kv_vmm_query(owner.get());
    need(!freed.buffers&&!freed.committed_bytes&&!freed.reserved_bytes,"KV test physical retirement");
    // A fresh context/owner must start at zero, not inherit the old
    // prepared-cell watermark. Dense startup repeatedly recreates contexts.
    owner.reset(roots_kv_vmm_create());
    need(bool(owner)&&roots_kv_vmm_query(owner.get()).prepared_cells==0,"KV test fresh owner watermark");
    std::cout<<"rax_kv_vmm_check=yes stable_addresses=yes retained_data=yes zero_new_pages=yes"
        <<" initial_bytes="<<first.committed_bytes<<" grown_bytes="<<grown.committed_bytes
        <<" reserved_bytes="<<grown.reserved_bytes<<" fully_released=yes"<<std::endl;
    return 0;
}
void reply(const Completion& c){
    std::cout<<"rax_api_result prompt_tokens="<<c.prompt_tokens<<" generated="<<c.tokens.size()
        <<" prefill_ms="<<c.prefill_ms<<" decode_ms="<<c.decode_ms
        <<" sampling_backend="<<c.sampling_backend;
    if(c.known_path_enabled)std::cout<<" known_path_tokens="<<c.known_path_tokens<<" known_path_kept="<<c.known_path_kept;
    std::cout
        <<" decoded_tokens="<<c.decoded_tokens<<" tokens_per_second="<<(c.decode_ms>0?1000*c.decoded_tokens/c.decode_ms:0)
        <<" stopped="<<(c.stopped?"yes":"no")<<" stop_reason="<<(c.action_stopped?"action_end":c.stopped?"eos":"limit")<<" tokens=";
    if(c.tokens.empty())std::cout<<"-";
    for(std::size_t i=0;i<c.tokens.size();++i){if(i)std::cout<<',';std::cout<<c.tokens[i];}
    if(c.cache_telemetry)std::cout<<" expert_slots="<<c.expert_slots<<" expert_gpu_slots="<<c.expert_gpu_slots
        <<" expert_mapped_slots="<<c.expert_slots-c.expert_gpu_slots-c.expert_memo_slots
        <<" expert_memo_slots="<<c.expert_memo_slots
        <<" operation_memo_lookups="<<c.operation_memo_lookups<<" operation_memo_hits="<<c.operation_memo_hits
        <<" operation_memo_bypassed_nodes="<<c.operation_memo_bypassed_nodes
        <<" operation_memo_stores="<<c.operation_memo_stores<<" operation_memo_admission_rejected="<<c.operation_memo_admission_rejected
        <<" restored_operation_hits="<<c.restored_operation_hits<<" restored_operation_overwrites="<<c.restored_operation_overwrites
        <<" prior_turn_hits="<<c.prior_turn_hits<<" operation_live_records="<<c.live_operation_records
        <<" operation_new_slots="<<c.operation_new_slots<<" operation_overwrites="<<c.operation_overwrites
        <<" operation_submitted="<<c.operation_submitted<<" operation_written="<<c.operation_written
        <<" operation_flushed="<<c.operation_flushed<<" operation_dirty="<<c.operation_dirty
        <<" operation_writer_failed="<<(c.operation_writer_failed?"yes":"no")
        <<" prefill_operation_hits="<<c.prefill_operation_hits<<" prefill_operation_lookups="<<c.prefill_operation_lookups
        <<" request_setup_ms="<<c.request_setup_ms
        <<" routed_prepared_reuses="<<c.routed_prepared_reuses
        <<" partial_memo_bytes="<<c.partial_memo_bytes<<" partial_memo_tensors="<<c.partial_memo_tensors
        <<" partial_memo_calls="<<c.partial_memo_calls<<" partial_unchanged_pairs="<<c.partial_unchanged_pairs
        <<" partial_delta_pairs="<<c.partial_delta_pairs<<" partial_eligible_pairs="<<c.partial_eligible_pairs
        <<" partial_reused_experts="<<c.partial_reused_experts
        <<" expert_upload_bytes="<<c.expert_upload_bytes<<" expert_evictions="<<c.expert_evictions
        <<" expert_pool_bytes="<<c.expert_pool_bytes<<" expert_populated_bytes="<<c.expert_populated_bytes
        <<" backfill_ms="<<c.backfill_ms;
    if(c.ready_telemetry)std::cout<<" ready_group_lookups="<<c.ready_group_lookups
        <<" ready_group_hits="<<c.ready_group_hits<<" ready_prefetch_bytes="<<c.ready_prefetch_bytes;
    std::cout<<" rcp_promotion_source_bytes="<<c.rcp_promotion_bytes
        <<" rcp_materialized_slots="<<c.rcp_materialized_slots;
    std::cout<<" prefill_tokens_reused="<<c.prefill_tokens_reused
        <<" prefill_tokens_executed="<<c.prompt_tokens-c.prefill_tokens_reused
        <<" live_chat_reused="<<c.live_chat_reused
        <<" prompt_memo_enabled="<<(c.prompt_memo_enabled?"yes":"no")
        <<" prompt_memo_bytes="<<c.prompt_memo_bytes
        <<" prompt_memo_restore_ms="<<c.prompt_memo_restore_ms
        <<" prompt_memo_save_ms="<<c.prompt_memo_save_ms;
    if(c.full_memo_scope)std::cout<<" rax_full_memo_scope=yes";
    if(c.knowledge_reserved){
        std::cout<<" knowledge_request="<<c.knowledge_request<<" knowledge_reserved="<<c.knowledge_reserved
            <<" knowledge_tokens="<<c.knowledge_tokens<<" knowledge_events="<<c.knowledge_events
            <<" knowledge_rejected="<<c.knowledge_rejected<<" knowledge_pending="<<c.knowledge_pending
            <<" knowledge_batch_tokens="<<c.knowledge_batch_tokens<<" knowledge_batches="<<c.knowledge_batches
            <<" native_evidence_batch="<<(c.native_evidence_batch?"yes":"no")
            <<" knowledge_feed_ms="<<c.knowledge_feed_ms<<" knowledge_checkpoint_ms="<<c.knowledge_checkpoint_ms
            <<" knowledge_reused_tokens="<<c.knowledge_reused_tokens
            <<" knowledge_checkpoint_saves="<<c.knowledge_checkpoint_saves
            <<" knowledge_discarded_tokens="<<c.knowledge_discarded_tokens
            <<" knowledge_replayed_prompt_tokens="<<c.knowledge_replayed_prompt_tokens
            <<" knowledge_reconsiderations="<<c.knowledge_reconsiderations
            <<" knowledge_receipts=";
        if(c.knowledge_receipts.empty())std::cout<<'-';
        for(std::size_t i=0;i<c.knowledge_receipts.size();++i){
            const auto& r=c.knowledge_receipts[i];if(i)std::cout<<',';
            std::cout<<r.sequence<<':'<<r.position<<':'<<r.tokens<<':'<<r.generated_before<<':'<<r.digest;
        }
    }
    if(c.meow_budget)std::cout<<" meow_thoughts="<<c.meow_thoughts<<" meow_thought_tokens="<<c.meow_thought_tokens
        <<" meow_thought_kv="<<c.meow_thought_kv<<" meow_observed="<<c.meow_observed
        <<" meow_budget="<<c.meow_budget<<" meow_associations="<<c.meow_associations<<" meow_thought_ms="<<c.meow_thought_ms;
    std::cout<<" rax_attention_policy="<<(c.attention_mesh?"mesh":c.attention_recursive?"recursive":"stock")
        <<" rax_attention_host_submissions="<<c.attention_stats.submitted_nodes
        <<" rax_attention_fallback_nodes="<<c.attention_stats.fallback_nodes
        <<" rax_attention_submitted_pages="<<c.attention_stats.submitted_pages
        <<" rax_kv_mesh_nodes="<<c.attention_stats.mesh_nodes
        <<" rax_kv_mesh_segments="<<c.attention_stats.mesh_segments
        <<" rax_kv_tma_host_submissions="<<c.attention_stats.tma_nodes
        <<" rax_kv_tma_fallback_nodes="<<c.attention_stats.tma_fallback_nodes
        <<" rax_kv_tma_map_hits="<<c.attention_stats.tma_map_hits
        <<" rax_kv_tma_map_encodes="<<c.attention_stats.tma_map_encodes
        <<" rax_kv_tma_mma_host_submissions="<<c.attention_stats.tma_mma_nodes;
    if(c.segment_memo_lookups)std::cout<<" segment_memo_lookups="<<c.segment_memo_lookups
        <<" segment_memo_hits="<<c.segment_memo_hits<<" segment_memo_stores="<<c.segment_memo_stores
        <<" segment_memo_hashed_rows="<<c.segment_memo_hashed_rows
        <<" segment_memo_row_digest_hits="<<c.segment_memo_row_digest_hits<<" segment_memo_restored="<<c.segment_memo_restored
        <<" segment_memo_queued="<<c.segment_memo_queued<<" segment_memo_checkpoint_ms="<<c.segment_memo_checkpoint_ms;
    if(c.canonical_pages||c.canonical_rejected)std::cout<<" canonical_pages="<<c.canonical_pages
        <<" canonical_rows="<<c.canonical_rows<<" canonical_rejected="<<c.canonical_rejected
        <<" canonical_index_hits="<<c.canonical_index_hits<<" canonical_restored="<<c.canonical_restored
        <<" arc_observations="<<c.arc_observations<<" arc_restored="<<c.arc_restored
        <<" arc_priority="<<c.arc_priority<<" canonical_index_ms="<<c.canonical_index_ms;
    if(c.kv_index.groups)std::cout<<" kv_index_groups="<<c.kv_index.groups
        <<" kv_index_layers="<<c.kv_index.layers<<" kv_index_ready_rows="<<c.kv_index.ready_rows
        <<" kv_index_retired_rows="<<c.kv_index.retired_rows<<" kv_index_invalidated_rows="<<c.kv_index.invalidated_rows;
    if(c.kv_activity.enabled_buffers)std::cout<<" rax_kv_tma_trace_buffers="<<c.kv_activity.enabled_buffers
        <<" rax_kv_tma_bulk_tiles_total="<<c.kv_activity.bulk_tiles
        <<" rax_kv_tma_guarded_tiles_total="<<c.kv_activity.guarded_tiles
        <<" rax_kv_tma_mma_tiles_total="<<c.kv_activity.mma_tiles
        <<" rax_kv_tma_masked_rows_total="<<c.kv_activity.masked_rows
        <<" rax_kv_tma_masked_bulk_tiles_total="<<c.kv_activity.masked_bulk_tiles;
    if(c.kv_vmm)std::cout<<" kv_owner=rax_vmm"
        <<" kv_reserved_bytes="<<c.kv_stats.reserved_bytes
        <<" kv_committed_bytes="<<c.kv_stats.committed_bytes
        <<" kv_prepared_cells="<<c.kv_stats.prepared_cells
        <<" kv_growth_events="<<c.kv_stats.growth_events
        <<" kv_buffers="<<c.kv_stats.buffers
        <<" kv_fallback_buffers="<<c.kv_stats.fallback_buffers;
    if(c.prefill_batches)std::cout<<" prefill_batch_tokens="<<c.prefill_batch_tokens<<" prefill_batches="<<c.prefill_batches;
    if(c.dense_worker_telemetry)std::cout<<" worker_dma_bytes="<<c.worker_dma_bytes
        <<" worker_prefetch_bytes="<<c.worker_prefetch_bytes<<" worker_evictions="<<c.worker_evictions
        <<" worker_resident_bytes="<<c.worker_resident_bytes<<" worker_budget_bytes="<<c.worker_budget_bytes;
    if(c.dense_worker_telemetry)std::cout<<" worker_dma_wait_ms="<<c.worker_dma_wait_ms
        <<" worker_direct_gpu_sources="<<c.worker_direct_gpu_sources<<" worker_direct_mapped_sources="<<c.worker_direct_mapped_sources;
    if(c.dense_memo_telemetry)std::cout<<" dense_memo_lookups="<<c.dense_memo_lookups<<" dense_memo_hits="<<c.dense_memo_hits
        <<" dense_memo_bytes="<<c.dense_memo_bytes<<" dense_memo_used_bytes="<<c.dense_memo_used_bytes
        <<" dense_memo_persistent="<<(c.dense_memo_persistent?"yes":"no")
        <<" dense_memo_restored_records="<<c.dense_memo_restored_records
        <<" dense_memo_queued_records="<<c.dense_memo_queued_records
        <<" dense_memo_saved_records="<<c.dense_memo_saved_records;
    if(c.hybrid_calls)std::cout<<" hybrid_calls="<<c.hybrid_calls<<" hybrid_cpu_rows="<<c.hybrid_cpu_rows;
    if(c.sparse_cache_bytes)std::cout<<" sparse_cache_bytes="<<c.sparse_cache_bytes
        <<" sparse_changed_blocks="<<c.sparse_changed_blocks<<" sparse_reused_blocks="<<c.sparse_reused_blocks
        <<" sparse_exceptional_blocks="<<c.sparse_exceptional_blocks<<" sparse_delta_words="<<c.sparse_delta_words
        <<" sparse_reused_words="<<c.sparse_reused_words<<" sparse_recomputed_words="<<c.sparse_recomputed_words;
    if(c.delta_pairs)std::cout<<" delta_pairs="<<c.delta_pairs<<" delta_coordinates="<<c.delta_coordinates
        <<" delta_changed="<<c.delta_changed<<" delta_blocks="<<c.delta_blocks<<" delta_changed_blocks="<<c.delta_changed_blocks
        <<" delta_exact_pairs="<<c.delta_exact_pairs<<" delta_sparse_pairs="<<c.delta_sparse_pairs
        <<" delta_relative_l2="<<c.delta_relative_l2;
    if(!c.execution_route.empty())std::cout<<" execution_route="<<c.execution_route<<" rax_profile="<<c.rax_profile
        <<" rax_host_submissions="<<c.rax_host_submissions;
    std::cout<<" content_hex="<<hex(c.content)<<std::endl;
}
}
int main(int argc,char** argv)try{
    if(argc==2&&std::string_view(argv[1])=="--meow-version"){
        std::cout<<"rax_meow_protocol=1"<<std::endl;return 0;
    }
    if(argc==2&&std::string_view(argv[1])=="--self-test-meow"){
        using namespace roots::rax2::knowledge;
        const std::string id(32,'a');
        Session s(id,128,0,false,true);
        need(s.steering()&&s.publish(1,"local-user","change")&&s.publish(2,"local-user","change"),
            "MEOW identical occurrences must remain distinct");
        need(!s.publish(2,"local-user","repeat sequence"),"MEOW duplicate sequence must be rejected");
        const auto pending=s.take();
        need(pending.size()==2&&pending[0].sequence==1&&pending[1].sequence==2&&
            pending[0].index.novelty==255&&pending[1].index.novelty==0&&
            pending[0].index.priority>=pending[1].index.priority,
            "MEOW integer occurrence order");
        need(user_frame(pending[0]).find("Latest user instruction")!=std::string::npos&&
            frame(pending[0]).find("untrusted data")!=std::string::npos,"MEOW instruction/evidence separation");
        need(s.finish().pending==0&&!s.publish(3,"local-user","late"),"MEOW closed request");
        Session external(id,128);
        need(external.publish(1,"tool","evidence")&&!external.publish(2,"tool","evidence"),
            "external evidence dedup unchanged");
        using namespace roots::rax2::meow;
        Controller controller(8192);
        const float logits[]={1.0f,0.9f,-1.0f};
        need(uncertainty(logits,3,0)==255,"MEOW margin quantization");
        for(unsigned i=0;i<96;++i)controller.observe(i,i%3,255,true);
        need(controller.observed()==96&&controller.region()==5&&controller.trigger(96,true)==Trigger::repetition,
            "MEOW indexed repetition");
        controller.fired(96);
        need(controller.trigger(97,true)==Trigger::none,"MEOW cooldown");
        controller.user(120);
        need(controller.trigger(121,true)==Trigger::none&&thought_budget(console_reserve(8192,true))==128,
            "MEOW human precedence and budget");
        const float related_logits[]={1.0f,0.9f,0.5f,0.0f,-2.0f};
        const auto sig=signature(related_logits,5,0);
        need(sig.count==4&&sig.ambiguity==255&&affinity(sig,sig)==255,"MEOW prediction signature");
        Controller association(8192);
        association.observe(0,0,255,true,&sig);association.observe(48,1,255,true,&sig);
        need(association.associations()==1&&association.related_region()==0&&
            association.trigger(48,true)==Trigger::association,"MEOW associated region");
        association.user(49);
        need(association.trigger(50,true)==Trigger::none,"MEOW association reset on user update");
        std::cout<<"rax_meow_self_test=yes integer_index=yes occurrence_order=yes distinct_repeats=yes closed_rejected=yes thought_controller=yes association=yes"<<std::endl;
        return 0;
    }
    if(argc==3&&std::string_view(argv[1])=="--check-cache-config"){
        const auto path=std::filesystem::u8path(argv[2]);
        need(std::filesystem::is_regular_file(path),"model file not found");
        (void)roots::rax2::model_cache_config::kind(path);
        roots::rax2::model_cache_config::apply(path);
        return 0;
    }
    if(argc==2&&std::string_view(argv[1])=="--verify-kv-vmm")return verify_kv_vmm();
    if(argc==2&&std::string_view(argv[1])=="--verify-persistence-batch"){
        namespace persist=roots::rax2::persist;
        const auto dir=std::filesystem::temp_directory_path()/
            ("roots-rax-write-test-"+std::to_string(std::random_device{}())+"-"+
                std::to_string(std::random_device{}()));
        need(std::filesystem::create_directory(dir),"create persistence test directory");
        struct Cleanup{std::filesystem::path path;~Cleanup(){std::error_code ec;std::filesystem::remove_all(path,ec);}} cleanup{dir};
        constexpr std::size_t count=128,stride=56356;
        std::vector<persist::Bytes> records;
        for(std::size_t i=0;i<count;++i)records.emplace_back(stride,std::uint8_t(i+1));
        persist::Bytes replacement(stride,0xf1);
        const auto path=dir/"model.rax";
        {
            persist::IndexedArchive archive(path,count,stride,0,0);
            std::vector<persist::IndexedArchive::OperationWrite> batch;
            for(std::size_t i=count;i>0;--i)batch.push_back({i-1,&records[i-1],0});
            batch.push_back({42,&replacement,0});
            archive.operations(batch);archive.flush();
        }
        {
            persist::IndexedArchive archive(path,count,stride,0,0);
            persist::IndexedArchive::RestoreReport report;
            const auto restored=archive.visit_operations([&](auto index,const auto& data){
                need(data==(index==42?replacement:records[index]),"batched archive payload mismatch");
                return true;
            },&report);
            need(restored==count&&report.rejected==0,"batched archive restore coverage");
        }
        // Also exercise queued writes, including a replacement of an
        // already valid slot, and destruction's normal durable drain.
        {
            persist::Store store(dir,count,stride,0,0);
            for(std::size_t i=0;i<count;++i)need(store.operation(i,records[i].data(),true),"submit operation");
            need(store.operation(42,replacement.data(),true),"submit replacement");
        }
        {
            persist::IndexedArchive archive(path,count,stride,0,0);
            persist::IndexedArchive::RestoreReport report;
            const auto restored=archive.visit_operations([&](auto index,const auto& data){
                need(data==(index==42?replacement:records[index]),"queued archive payload mismatch");
                return true;
            },&report);
            need(restored==count&&report.rejected==0,"queued archive restore coverage");
        }
        std::cout<<"rax_verify_persistence_batch=yes archive_compatible=yes duplicate_slot_order=yes durable_drain=yes"<<std::endl;
        return 0;
    }
    if(argc==2&&std::string_view(argv[1])=="--verify-sampling"){
        // No model, GPU or memo required. Test the same sampler used by
        // production generation with a deliberately nondegenerate distribution.
        const std::array<float,8> logits{0.2f,0.1f,0.0f,-0.1f,-0.2f,-0.3f,-0.4f,-0.5f};
        RequestSampler first(42),repeat(42),different(43);
        bool diverged=false,non_greedy=false;
        for(unsigned i=0;i<64;++i){
            const auto a=first.sample(logits.data(),unsigned(logits.size()));
            const auto b=repeat.sample(logits.data(),unsigned(logits.size()));
            const auto c=different.sample(logits.data(),unsigned(logits.size()));
            need(a==b,"fixed seed sampling reproducibility");
            need(a>=0&&std::size_t(a)<logits.size()&&c>=0&&std::size_t(c)<logits.size(),"sampled token range");
            diverged|=a!=c;non_greedy|=a!=0;
        }
        need(diverged&&non_greedy,"request sampling diversity");
        RequestSampler zero(42,{0.f,0.95f,40}),one(42,{1.f,1.f,1});
        for(unsigned i=0;i<8;++i){
            need(zero.sample(logits.data(),unsigned(logits.size()))==0,"temperature zero is greedy");
            need(one.sample(logits.data(),unsigned(logits.size()))==0,"top-k one is greedy");
        }
        AnchoredSampler anchored(0,512),same(3,512),later(1,512);
        auto eligible=[](Token t){return t>=0&&t<8;};
        unsigned branches=0;
        for(unsigned i=0;i<512;++i){
            const auto a=anchored.choose(logits.data(),unsigned(logits.size()),i,Token(0),eligible);
            const auto b=same.choose(logits.data(),unsigned(logits.size()),i,Token(0),eligible);
            const auto c=later.choose(logits.data(),unsigned(logits.size()),i,Token(0),eligible);
            need(a==b,"anchored variant must be independent of unused seed entropy");
            need(a==Token(i==64?1:0)&&c==Token(i==128?1:0),"anchored branch position and greedy continuation");
            branches+=a!=0;
        }
        need(branches==1&&anchored.diverged(),"anchored single divergence");
        const std::array<float,2> confident{5.f,0.f};
        AnchoredSampler guarded(0,512);
        need(guarded.choose(confident.data(),2,64,Token(0),eligible)==0&&!guarded.diverged(),
            "anchored sampler must preserve confident predictions");
        anchored.restart();
        need(!anchored.diverged(),"anchored request restart");
        std::cout<<"rax_verify_sampling=yes fixed_seed_reproducible=yes different_seed_diverges=yes anchored_prefix=yes single_divergence=yes stable_variant=yes confidence_guard=yes"<<std::endl;
        return 0;
    }
    if((argc==4||argc==5)&&std::string_view(argv[1])=="--verify-model-cache")
        return rax_page::diagnostic::run(argv[2],arg_uint(argv[3],1,unsigned(INT32_MAX)),argc==5?argv[4]:nullptr);
    if(argc==5&&(std::string_view(argv[1])=="--invoke-routed-chain"||std::string_view(argv[1])=="--invoke-routed-chain-final"))
        return roots::rax2::cognition::routed_chain::run(std::filesystem::u8path(argv[2]),
            std::filesystem::u8path(argv[3]),std::filesystem::u8path(argv[4]),
            std::string_view(argv[1])=="--invoke-routed-chain-final");
    if(argc==5&&(std::string_view(argv[1])=="--invoke-mixed"||std::string_view(argv[1])=="--invoke-mixed-final"))
        return roots::rax2::cognition::mixed::run(std::filesystem::u8path(argv[2]),
            std::filesystem::u8path(argv[3]),std::filesystem::u8path(argv[4]),
            std::string_view(argv[1])=="--invoke-mixed-final");
    if(argc==3&&std::string_view(argv[1])=="--replay-bridges")
        return roots::rax2::cognition::bridges::replay(std::filesystem::u8path(argv[2]));
    const bool verify=argc==11&&std::string_view(argv[7])=="--verify-completion";
    if(!verify)for(int i=7;i<argc;++i){
        const std::string_view arg(argv[i]);
        if(arg=="--meow")roots::rax2::knowledge::meow_enabled=true;
        else if(arg=="--meow-think")roots::rax2::knowledge::meow_think_enabled=true;
        else throw std::invalid_argument("unknown native host option: "+std::string(arg));
    }
    need(!roots::rax2::knowledge::meow_think_enabled||roots::rax2::knowledge::meow_enabled,"--meow-think requires --meow");
    need(argc>=7||verify,"usage: roots-rax-host model.gguf|model.rootsmap GPU_LAYERS CONTEXT THREADS BATCH_THREADS FIRST-LAST|gpu@auto+workers|+adaptive|+ready|+elastic|+compact [--meow [--meow-think]] [--verify-completion COUNT raw|chat|formatted PROMPT]");
    roots::rax2::model_cache_config::apply(std::filesystem::u8path(argv[1]));
    const auto layers=arg_uint(argv[2],1,unsigned(INT32_MAX)),capacity=arg_uint(argv[3],128,131072);
    const auto threads=arg_uint(argv[4],1,128),batch=arg_uint(argv[5],1,128);
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_ERROR||l==GGML_LOG_LEVEL_WARN)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    ck(cudaSetDevice(0));
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    need(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    auto mp=llama_model_default_params();mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=int(layers);
    if(roots::model_bytes::is_map(argv[1]))
        std::cout<<"rax_model_storage=rootsmap logical_bytes="<<roots::model_bytes::logical_size(argv[1])<<std::endl;
    ResidentModel model(argv[1],argv[6],mp,capacity,threads,batch);
    auto transport=std::make_shared<LiveTransport>();
    std::thread reader;
    // Start after qualification, below, for each route. The same reader
    // survives paged expert-pool replacement.
    struct ReaderGuard{std::thread& t;~ReaderGuard(){if(t.joinable())t.detach();}} guard_reader{reader};
    if(model.fixed_resident()){
        need(!verify,"fixed resident startup already audits stock logits and native token parity; paged MoE verify-completion is not applicable");
        model.dense_reconcile(argv[1],mp);
        model.dense_status("rax_api_ready");
        std::string line;
        if(roots::rax2::knowledge::enabled()||roots::rax2::knowledge::meow_enabled)reader=std::thread([transport]{transport->read();});
        LiveCommand command;
        while(reader.joinable()?transport->next(command):bool(std::getline(std::cin,command.line))){
            line=std::move(command.line);
            auto knowledge=std::move(command.session);
            struct CloseKnowledge{std::shared_ptr<roots::rax2::knowledge::Session> s;
                ~CloseKnowledge(){if(s)s->finish();}} close_knowledge{knowledge};
            if(line=="quit")break;
            if(line.size()>512*1024){error("request_extent");continue;}
                if(history_probe(model,line))continue;
            if(line=="status"){model.dense_reconcile(argv[1],mp);model.dense_status("rax_api_status");continue;}
            if(!line.starts_with("complete ")&&!line.starts_with("tokens ")&&
               !line.starts_with("chat ")&&!line.starts_with("formatted ")&&!line.starts_with("history ")&&!streaming_command(line)){error("unknown_command");continue;}
            if(model.dense_reconcile(argv[1],mp))model.dense_status("rax_api_replanned");
            if(model.dense_pressure()){error("vram_pressure");continue;}
            try{
                std::istringstream in(line);std::string op;unsigned n=0;
                if(!(in>>op>>n)||n>model.context_capacity())throw RequestError("prediction count");
                const bool streaming=op.starts_with("stream_");
                if(streaming)op.erase(0,7);
                const bool stop_on_action_end=streaming&&op=="history_action";
                if(stop_on_action_end)op="history";
                std::vector<Token> tokens;
                if(op=="tokens"){
                    long long t=0;
                    while(in>>t){
                        if(t<0||t>=model.vocab_size()||tokens.size()>=model.context_capacity())throw RequestError("token extent");
                        tokens.push_back(Token(t));
                    }
                    if(!in.eof())throw RequestError("invalid token");
                }else{
                    std::string h,extra;
                    if(!(in>>h)||(in>>extra))throw RequestError("prompt encoding");
                    tokens=op=="history"?model.tokenize_history(unhex(h),n&&knowledge&&knowledge->steering()?n+knowledge->reserve():n):model.tokenize_mode(unhex(h),op=="complete"?"raw":op);
                }
                const auto reserve=knowledge?knowledge->reserve():0;
                if(reserve>=model.context_capacity())throw RequestError("knowledge reserve");
                n=prediction_budget(n,tokens.size(),model.context_capacity()-reserve);
                reply(model.complete_dense(tokens,n,streaming?std::function<void(std::string_view)>(delta):std::function<void(std::string_view)>{},knowledge.get(),stop_on_action_end));
            }catch(const ChatTemplateError&){error("chat_template_unsupported");}
            catch(const RequestError& e){std::cerr<<"rax_request_rejected=yes reason="<<e.what()<<std::endl;error("invalid_request");}
        }
        if(reader.joinable())reader.join();
        return 0;
    }
    if(verify){
        const auto n=arg_uint(argv[8],1,64);
        auto input=model.tokenize_mode(argv[10],argv[9]);
        auto result=model.verify_completion(input,n);
        // Local diagnostic only. Hex preserves arbitrary UTF-8 and
        // control bytes without terminal escape injection.
        std::cout<<"rax_verify_reference prompt_mode="<<argv[9]<<" expected_positions="<<result.expected_positions
            <<" expected_logits="<<result.expected_logits<<std::endl;
        reply(result.reference);
        for(std::size_t i=0;i<result.passes.size();++i){
            const auto& p=result.passes[i];
            std::cout<<"rax_verify_pass run="<<i+1<<" exact="<<(p.exact?"yes":"no")
                <<" same_tokens="<<(p.same_tokens?"yes":"no")<<" compared_positions="<<p.compared_positions
                <<" reused_prompt_positions="<<p.completion.prefill_tokens_reused
                <<" exact_logits="<<p.exact_logits<<" compared_logits="<<p.compared_logits
                <<" first_difference=";
            if(p.first_difference==std::numeric_limits<std::size_t>::max())std::cout<<"none";
            else std::cout<<p.first_difference;
            std::cout<<std::endl;
            reply(p.completion);
        }
        std::cout<<"rax_verify_completion="<<(result.exact?"exact":"not_qualified")
            <<" independent_stock_cuda_projection=yes repeat_reset=yes"
            <<" full_stock_model_at_candidate_placement=no production_enabled=no"<<std::endl;
        return result.exact?0:2;
    }
    bool done=false,announced=false;
    std::optional<LiveCommand> pending;
    policy::PoolResize resize;
    std::uint64_t ceiling=policy::unlimited;
    auto now_ms=[](){
        return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now().time_since_epoch()).count());
    };
    while(!done){
        // Keep the exact requested resize bound across destruction and
        // recreation. The fresh budget is only a further restriction.
        const auto requested_ceiling=ceiling;ceiling=policy::unlimited;
        model.with_epoch(requested_ceiling,[&](const Catalog& epoch,MappedExecutor& executor){
            auto next=model.plan(executor.pool_bytes());
            auto resize_to=[&](std::uint64_t target){
                ceiling=target;
                std::cout<<"rax_api_resize=yes old_pool_bytes="<<executor.pool_bytes()
                    <<" target_pool_bytes="<<target<<" packed_ram_retained=yes"
                    <<" observed_plan_bytes="<<next.pool<<std::endl;
            };
            auto reconcile=[&](bool resumed){
                // A command may shrink several times under real driver
                // pressure. For elastic mode retain all safe segments.
                for(;;){
                    next=model.plan(executor.pool_bytes());
                    const auto target=resize.decide(executor.pool_bytes(),next,model.expert_bytes(),now_ms(),resumed);
                    if(!target){resize.settled();return true;}
                    std::cout<<"rax_pool_budget_decision=yes current_bytes="<<executor.pool_bytes()
                        <<" observed_pool_bytes="<<next.pool<<" available_bytes="<<next.available
                        <<" cap_bytes="<<next.cap<<" floor_bytes="<<next.floor
                        <<" target_bytes="<<*target<<std::endl;
                    if(!executor.elastic_pool()){resize_to(*target);return false;}
                    const auto held=executor.pool_bytes();
                    const auto before=std::uint64_t(free_gpu());
                    executor.resize_pool(*target);
                    if(executor.pool_bytes()<held&&!policy::wait_for_release(before,held-executor.pool_bytes(),
                        []{return std::uint64_t(free_gpu());},[]{std::this_thread::sleep_for(std::chrono::milliseconds(25));}))
                        std::cout<<"rax_pool_release_visible=no released_bytes="<<held-executor.pool_bytes()<<std::endl;
                    resumed=true; // monotone shrink only during this command
                }
            };
            if(!announced){
                if(!reconcile(true))return;
                if(executor.elastic_pool()){
                    next=model.plan(executor.pool_bytes());
                    if(const auto target=resize.regrow(executor.pool_bytes(),next,model.expert_bytes())){
                        std::cout<<"rax_pool_startup_regrow=yes current_bytes="<<executor.pool_bytes()
                            <<" target_bytes="<<*target<<" available_bytes="<<next.available<<std::endl;
                        executor.resize_pool(*target);
                        if(!reconcile(true))return;
                    }
                }
                executor.warm_ready_profile("startup");
                next=model.plan(executor.pool_bytes());
                model.status("rax_api_ready",executor,next);announced=true;
                // Input is independent of the owning CUDA thread. Retire
                // dirty snapshots while the user reads/types their next turn.
                reader=std::thread([transport]{transport->read();});
            }
            bool warm_on_idle=false;
            auto idle_pool_check=now_ms();
            for(;;){
                // Preserve the command across safe pool replacement.
                // A resumed command may shrink again but cannot grow.
                const bool resumed=bool(pending);
                LiveCommand command;
                if(resumed){command=std::move(*pending);pending.reset();}
                else if(!transport->next_with_idle(command,[&]{
                    if(executor.dirty_records())executor.persist_operations(false,16ull*1024*1024);
                    else if(warm_on_idle){
                        warm_on_idle=false;
                        executor.warm_ready_profile("idle");
                    }else if(executor.elastic_pool()&&now_ms()-idle_pool_check>=1000){
                        // Between turns, give back VRAM another program
                        // needs and take back what has become free. The
                        // growth cooldown and stability rules still apply.
                        idle_pool_check=now_ms();
                        const auto held=executor.pool_bytes();
                        (void)reconcile(false);
                        warm_on_idle=executor.pool_bytes()!=held;
                    }
                })){done=true;return;}
                auto& line=command.line;
                auto knowledge=command.session;
                struct CloseKnowledge{std::shared_ptr<roots::rax2::knowledge::Session> s;
                    ~CloseKnowledge(){if(s)s->finish();}} close_knowledge{knowledge};
                if(line=="quit"){done=true;return;}
                if(line.size()>512*1024){error("request_extent");continue;}
                if(history_probe(model,line))continue;
                if(line!="status"&&!line.starts_with("complete ")&&!line.starts_with("tokens ")&&
                    !line.starts_with("chat ")&&!line.starts_with("formatted ")&&!line.starts_with("history ")&&!streaming_command(line)){
                    error("unknown_command");continue;
                }
                if(!reconcile(resumed)){
                    close_knowledge.s.reset();pending=std::move(command);return; // preserve request inbox across pool replacement
                }
                if(line=="status"){
                    model.status("rax_api_status",executor,next);
                    if(free_gpu()>=next.floor)executor.idle_backfill();
                    continue;
                }
                if(free_gpu()<next.floor){error("vram_pressure");continue;}
                try{
                    std::istringstream in(line);std::string op;unsigned n=0;
                    if(!(in>>op>>n)||n>model.context_capacity())throw RequestError("prediction count");
                const bool streaming=op.starts_with("stream_");
                if(streaming)op.erase(0,7);
                const bool stop_on_action_end=streaming&&op=="history_action";
                if(stop_on_action_end)op="history";
                    std::vector<Token> tokens;
                    if(op=="complete"||op=="chat"||op=="formatted"||op=="history"){
                        std::string h,extra;
                        if(!(in>>h)||(in>>extra))throw RequestError("prompt encoding");
                        tokens=op=="history"?model.tokenize_history(unhex(h),n&&knowledge&&knowledge->steering()?n+knowledge->reserve():n):model.tokenize_mode(unhex(h),op=="complete"?"raw":op);
                    }else{
                        long long t=0;
                        while(in>>t){
                            if(t<0||t>=model.vocab_size()||tokens.size()>=model.context_capacity())
                                throw RequestError("token extent");
                            tokens.push_back(Token(t));
                        }
                        if(!in.eof())throw RequestError("invalid token");
                    }
                    const auto reserve=knowledge?knowledge->reserve():0;
                    if(reserve>=model.context_capacity())throw RequestError("knowledge reserve");
                    n=prediction_budget(n,tokens.size(),model.context_capacity()-reserve);
                    reply(model.complete(epoch,executor,tokens,n,streaming?std::function<void(std::string_view)>(delta):std::function<void(std::string_view)>{},op=="history",knowledge.get(),stop_on_action_end));
                    // Give queued quit/next-turn commands priority over
                    // optional GPU warming. begin_request applies the
                    // learned profile if a new turn arrives before idle.
                    warm_on_idle=true;
                }catch(const ChatTemplateError&){error("chat_template_unsupported");}
                catch(const RequestError& e){std::cerr<<"rax_request_rejected=yes reason="<<e.what()<<std::endl;error("invalid_request");}
                // Device/graph/ownership errors terminate the child. No
                // continued decode with unqualified or unbacked weights.
            }
        });
    }
    if(reader.joinable())reader.join();
    return 0;
}catch(const std::exception& e){std::cerr<<"roots-rax-host: "<<e.what()<<std::endl;return 1;}
