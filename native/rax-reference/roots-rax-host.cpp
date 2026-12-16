// Native process transport for the retained C++ model API.
// No HTTP socket, remote file loading, or raw pointer RPC here.
#include "model-runtime-api.h"
#include "cognition-bridge-replay.h"
#include "cognition-mixed.h"
#include "cognition-routed-chain.h"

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
bool streaming_command(const std::string& line){return line.starts_with("stream_complete ")||line.starts_with("stream_tokens ")||line.starts_with("stream_chat ")||line.starts_with("stream_formatted ")||line.starts_with("stream_history ");}
unsigned prediction_budget(unsigned requested,std::size_t prompt,unsigned capacity){
    if(prompt>=capacity)throw RequestError("prompt fills context");
    if(requested>capacity-prompt)throw RequestError("prediction count exceeds available context");
    return requested?requested:unsigned(capacity-prompt);
}
void reply(const Completion& c){
    std::cout<<"rax_api_result prompt_tokens="<<c.prompt_tokens<<" generated="<<c.tokens.size()
        <<" prefill_ms="<<c.prefill_ms<<" decode_ms="<<c.decode_ms
        <<" decoded_tokens="<<c.decoded_tokens<<" tokens_per_second="<<(c.decode_ms>0?1000*c.decoded_tokens/c.decode_ms:0)
        <<" stopped="<<(c.stopped?"yes":"no")<<" tokens=";
    if(c.tokens.empty())std::cout<<"-";
    for(std::size_t i=0;i<c.tokens.size();++i){if(i)std::cout<<',';std::cout<<c.tokens[i];}
    if(c.cache_telemetry)std::cout<<" expert_slots="<<c.expert_slots<<" expert_gpu_slots="<<c.expert_gpu_slots
        <<" expert_mapped_slots="<<c.expert_slots-c.expert_gpu_slots-c.expert_memo_slots
        <<" expert_memo_slots="<<c.expert_memo_slots
        <<" operation_memo_lookups="<<c.operation_memo_lookups<<" operation_memo_hits="<<c.operation_memo_hits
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
        <<" dense_memo_bytes="<<c.dense_memo_bytes<<" dense_memo_used_bytes="<<c.dense_memo_used_bytes;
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
    need(argc==7||verify,"usage: roots-rax-host model.gguf GPU_LAYERS CONTEXT THREADS BATCH_THREADS FIRST-LAST|gpu@auto+workers|+adaptive|+ready|+elastic|+compact [--verify-completion COUNT raw|chat|formatted PROMPT]");
    const auto layers=arg_uint(argv[2],1,256),capacity=arg_uint(argv[3],128,131072);
    const auto threads=arg_uint(argv[4],1,128),batch=arg_uint(argv[5],1,128);
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_ERROR||l==GGML_LOG_LEVEL_WARN)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    ck(cudaSetDevice(0));
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    need(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    auto mp=llama_model_default_params();mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=int(layers);
    ResidentModel model(argv[1],argv[6],mp,capacity,threads,batch);
    if(model.fixed_resident()){
        need(!verify,"fixed resident startup already audits stock logits and native token parity; paged MoE verify-completion is not applicable");
        model.dense_reconcile(argv[1],mp);
        model.dense_status("rax_api_ready");
        std::string line;
        while(std::getline(std::cin,line)){
            if(line=="quit")break;
            if(line.size()>512*1024){error("request_extent");continue;}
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
                    tokens=op=="history"?model.tokenize_history(unhex(h),n):model.tokenize_mode(unhex(h),op=="complete"?"raw":op);
                }
                n=prediction_budget(n,tokens.size(),model.context_capacity());
                reply(model.complete_dense(tokens,n,streaming?std::function<void(std::string_view)>(delta):std::function<void(std::string_view)>{}));
            }catch(const ChatTemplateError&){error("chat_template_unsupported");}
            catch(const RequestError&){error("invalid_request");}
        }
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
    std::optional<std::string> pending;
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
                    if(!executor.elastic_pool()){resize_to(*target);return false;}
                    executor.resize_pool(*target);
                    resumed=true; // monotone shrink only during this command
                }
            };
            if(!announced){
                if(!reconcile(true))return;
                model.status("rax_api_ready",executor,next);announced=true;
            }
            for(;;){
                // Preserve the command across safe pool replacement.
                // A resumed command may shrink again but cannot grow.
                const bool resumed=bool(pending);
                std::string line;
                if(resumed){line=std::move(*pending);pending.reset();}
                else if(!std::getline(std::cin,line)){done=true;return;}
                if(line=="quit"){done=true;return;}
                if(line.size()>512*1024){error("request_extent");continue;}
                if(line!="status"&&!line.starts_with("complete ")&&!line.starts_with("tokens ")&&
                    !line.starts_with("chat ")&&!line.starts_with("formatted ")&&!line.starts_with("history ")&&!streaming_command(line)){
                    error("unknown_command");continue;
                }
                if(!reconcile(resumed)){
                    pending=std::move(line);return; // legacy whole-pool route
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
                    std::vector<Token> tokens;
                    if(op=="complete"||op=="chat"||op=="formatted"||op=="history"){
                        std::string h,extra;
                        if(!(in>>h)||(in>>extra))throw RequestError("prompt encoding");
                        tokens=op=="history"?model.tokenize_history(unhex(h),n):model.tokenize_mode(unhex(h),op=="complete"?"raw":op);
                    }else{
                        long long t=0;
                        while(in>>t){
                            if(t<0||t>=model.vocab_size()||tokens.size()>=model.context_capacity())
                                throw RequestError("token extent");
                            tokens.push_back(Token(t));
                        }
                        if(!in.eof())throw RequestError("invalid token");
                    }
                    n=prediction_budget(n,tokens.size(),model.context_capacity());
                    reply(model.complete(epoch,executor,tokens,n,streaming?std::function<void(std::string_view)>(delta):std::function<void(std::string_view)>{},op=="history"));
                }catch(const ChatTemplateError&){error("chat_template_unsupported");}
                catch(const RequestError&){error("invalid_request");}
                // Device/graph/ownership errors terminate the child. No
                // continued decode with unqualified or unbacked weights.
            }
        });
    }
    return 0;
}catch(const std::exception& e){std::cerr<<"roots-rax-host: "<<e.what()<<std::endl;return 1;}
