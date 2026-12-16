#pragma once
#include "live-moe-runtime.h"
namespace rax_page {
// Tokenwise prompt processing on ALL controls so the same single-token
// MMVQ route is compared. Include every prompt logit in exact parity.
// The ordinary stock model is released before loading the omitted model.
static Trial trial(llama_model* model,const char* prompt,unsigned steps,const Trial* teacher,Hook* hook){
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=1;cp.n_ubatch=1;
    cp.n_threads=20;cp.n_threads_batch=24;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model,cp),llama_free);
    need(bool(ctx),"paging context");
    auto* vocab=llama_model_get_vocab(model);unsigned nv=llama_vocab_n_tokens(vocab);
    need(nv&&nv<1000000,"paging vocabulary");
    auto tokens=tokenize(vocab,prompt);Trial r;
    auto decode=[&](Token token){
        if(hook)hook->decode(ctx.get(),token);
        else{
            auto st=llama_decode(ctx.get(),llama_batch_get_one(&token,1));llama_synchronize(ctx.get());need(st==0,"paging stock decode");
        }
        auto* logits=llama_get_logits_ith(ctx.get(),-1);need(logits,"paging logits");
        std::vector<float> z(logits,logits+nv);(void)lse(z);r.steps.push_back({token,std::move(z)});
    };
    auto begin=Clock::now();for(auto t:tokens)decode(t);r.prefill_ms=elapsed(begin);
    for(unsigned i=0;i<steps;++i){
        auto next=teacher?teacher->steps.at(r.steps.size()).fed:Token(top(r.steps.back().logits));
        begin=Clock::now();decode(next);
        if(i){r.decode_ms+=elapsed(begin);++r.timed_steps;}
    }
    return r;
}
} // namespace rax_page

static int roots_rax_moe_page(const char* path,llama_model_params mp,unsigned steps,const char* tensor){
    using namespace rax_page;
    auto catalog=inspect_catalog(path,tensor,unsigned(mp.n_gpu_layers));
    need(!catalog.ready_memo,"+ready requires the retained model API and request boundaries");
    auto source=std::make_shared<Source>(path,catalog.file_bytes);
    auto reference_mp=mp;
    if(catalog.reference_layers){
        need(catalog.reference_layers<=unsigned(mp.n_gpu_layers),"reference GPU layers exceed candidate");
        reference_mp.n_gpu_layers=int(catalog.reference_layers);
    }
    const bool placement_change=reference_mp.n_gpu_layers!=mp.n_gpu_layers;
    std::cout<<"rax_moe_page_plan=yes tensors="<<catalog.specs.size()<<" original_bytes="<<catalog.weight_bytes
        <<" gpu_budget_bytes="<<catalog.budget<<" ram_budget_bytes="<<catalog.weight_bytes
        <<" warm_ram="<<(catalog.warm_ram?"yes":"no")<<" mapped_backing="<<(catalog.mapped?"yes":"no")
        <<" async_promotions="<<(catalog.async_promotions?"yes":"no")<<" worker_backing="<<(catalog.workers?"yes":"no")
        <<" reference_gpu_layers="<<reference_mp.n_gpu_layers<<" candidate_gpu_layers="<<mp.n_gpu_layers
        <<" cross_placement="<<(placement_change?"yes":"no")<<" exact_placement_required=yes"<<std::endl;
    const char* prompts[]={"Explain how a river delta forms.","Give an example of binary search."};
    using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
    auto before=free_gpu();Model stock(llama_model_load_from_file(path,reference_mp),llama_model_free);
    need(bool(stock),"paging stock model");auto stock_free=free_gpu();
    std::vector<Trial> teachers;Compare matched,candidate;
    double stock_ms=0,window_ms=0,native_ms=0;unsigned timed=0;
    for(auto prompt:prompts){
        auto t=trial(stock.get(),prompt,steps,nullptr,nullptr);
        if(!placement_change){
            Hook control(catalog,nullptr);auto w=trial(stock.get(),prompt,steps,&t,&control);
            matched.add(t,w);window_ms+=w.decode_ms;
        }
        stock_ms+=t.decode_ms;timed+=t.timed_steps;
        teachers.push_back(std::move(t));
    }
    if(!placement_change)need(matched.total_logits&&matched.exact_logits==matched.total_logits&&matched.matches==matched.steps,"paged matched stock control not exact");
    stock.reset();auto candidate_before=free_gpu();
    auto loaded=load_omitted(path,catalog,mp);
    auto& model=loaded.model;const auto& state=loaded.omission;
    auto candidate_free=free_gpu();
    std::cout<<"rax_moe_page_omission=yes tensors="<<catalog.specs.size()<<" omitted_bytes="<<state.omitted_bytes
        <<" skipped_original_reads="<<state.skipped_bytes<<" unbacked_virtual_bytes="<<state.reserved_bytes
        <<" stock_load_gpu_bytes="<<std::int64_t(before)-std::int64_t(stock_free)
        <<" omitted_load_gpu_bytes="<<std::int64_t(candidate_before)-std::int64_t(candidate_free)
        <<" stock_model_released=yes"<<std::endl;
    guard_stock(model.get());
    if(catalog.workers){
        // The actual retained host keeps this context. The probe uses
        // the same context geometry to estimate its per-trial budget.
        auto sizing=make_context(model.get(),512,20,24);
        const auto limits=roots::rax2::policy::runtime_limits(roots::rax2::policy::local_limits(),roots::rax2::policy::rule_path());
        const auto plan=roots::rax2::policy::plan(free_gpu(),catalog.weight_bytes,catalog.specs.front().expert_bytes,
            catalog.budget,limits,roots::rax2::policy::add_saturated(catalog.mapped_overhead(),16*roots::rax2::policy::mib));
        catalog.budget=plan.pool;
        std::cout<<"rax_moe_budget_resolved=yes gpu_pool_bytes="<<plan.pool<<" available_bytes="<<plan.available
            <<" cap_bytes="<<plan.cap<<" reserve_bytes="<<plan.floor<<" context_accounted=yes"<<std::endl;
    }else need(roots::rax2::policy::add_saturated(catalog.budget,
        roots::rax2::policy::add_saturated(catalog.mapped_overhead(),256ull*1024*1024))<candidate_free,
        "GPU payload budget leaves insufficient context headroom (minimum 256 MiB reserve)");
    std::uint64_t native_nodes=0;
    Compare same_placement,placement_drift;
    std::vector<Trial> placement_teachers;
    double placement_control_ms=0;
    auto run_candidate=[&](Executor& executor){
        for(unsigned i=0;i<2;++i){
            Hook hook(catalog,&executor);auto t=trial(model.get(),prompts[i],steps,&teachers[i],&hook);
            candidate.add(teachers[i],t);native_ms+=t.decode_ms;
            if(placement_change)same_placement.add(placement_teachers.at(i),t);
            std::cout<<"rax_moe_page_prompt prompt="<<i<<" prefill_ms="<<t.prefill_ms
                <<" decode_ms="<<t.decode_ms<<" timed_steps="<<t.timed_steps
                <<" paged_tps="<<(t.decode_ms>0?1000*t.timed_steps/t.decode_ms:0)
                <<" mapped_backing="<<(catalog.mapped?"yes":"no")<<" async_promotions="<<(catalog.async_promotions?"yes":"no")<<std::endl;
        }
    };
    if(catalog.workers){
        WorkerBacking backing(catalog,source,path);
        if(placement_change){
            backing.with_pool(0,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes){
                StockKernelExecutor oracle(catalog,context,spans);
                for(unsigned i=0;i<2;++i){
                    Hook hook(catalog,&oracle);
                    auto t=trial(model.get(),prompts[i],steps,&teachers[i],&hook);
                    placement_drift.add(teachers[i],t);
                    placement_control_ms+=t.decode_ms;placement_teachers.push_back(std::move(t));
                }
                oracle.report();
            });
        }
        backing.with_pool(catalog.budget,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
            MappedExecutor executor(catalog,context,spans,capacity);
            run_candidate(executor);executor.report();native_nodes=executor.stats.nodes;
        });
        backing.report();
    }else{
        Cache cache(catalog,source);cache.preload();
        if(catalog.mapped){
            cache.with_mapped([&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
                MappedExecutor executor(catalog,context,spans,capacity);
                run_candidate(executor);executor.report();native_nodes=executor.stats.nodes;
            });
        }else{
            run_candidate(cache);cache.report(state.omitted_bytes);native_nodes=cache.stats.nodes;
        }
    }
    source->check();
    const bool coverage=native_nodes==std::uint64_t(candidate.steps)*catalog.specs.size();
    const bool placement_exact=!placement_change||(same_placement.total_logits&&same_placement.exact_logits==same_placement.total_logits&&
        same_placement.matches==same_placement.steps);
    const bool pass=candidate.total_logits&&candidate.exact_logits==candidate.total_logits&&
        candidate.matches==candidate.steps&&coverage&&placement_exact;
    need(timed&&stock_ms>0&&native_ms>0&&(placement_change?placement_control_ms>0:window_ms>0),"page timing");
    if(placement_change)std::cout<<"rax_moe_placement_control="<<(placement_exact?"exact":"not_exact")
        <<" control=independent_stock_cuda_projection same_placement_exact_logits="<<same_placement.exact_logits
        <<" same_placement_total_logits="<<same_placement.total_logits
        <<" diagnostic_control_tps="<<1000*timed/placement_control_ms
        <<" reference_gpu_layers="<<reference_mp.n_gpu_layers<<" candidate_gpu_layers="<<mp.n_gpu_layers
        <<" cross_placement_stock_exact="<<(placement_drift.exact_logits==placement_drift.total_logits?"yes":"no")
        <<" cross_placement_stock_mean_kl="<<placement_drift.kl/placement_drift.steps
        <<" cross_placement_stock_top1="<<double(placement_drift.matches)/placement_drift.steps<<std::endl;
    std::cout<<"rax_moe_page_result="<<(pass?"exact_candidate":"not_qualified")
        <<" exact_logits="<<candidate.exact_logits<<" total_logits="<<candidate.total_logits
        <<" matched_stock_exact="<<(placement_change?"not_tested":"yes")<<" native_nodes="<<native_nodes<<" selected_tensors="<<catalog.specs.size()
        <<" mean_kl="<<candidate.kl/candidate.steps<<" top1_agreement="<<double(candidate.matches)/candidate.steps
        <<" stock_tps="<<1000*timed/stock_ms<<" matched_window_tps="<<(placement_change?0:1000*timed/window_ms)
        <<" paged_tps="<<1000*timed/native_ms
        <<" stock_guard=yes prompt_mode=single_token live_decoder=yes"
        <<" mapped_backing="<<(catalog.mapped?"yes":"no")
        <<" promotion_boundary="<<(catalog.mapped?"token":"projection")
        <<" serialized_promotion="<<(catalog.async_promotions?"no":"yes")
        <<" async_promotions="<<(catalog.async_promotions?"yes":"no")
        <<" worker_backing="<<(catalog.workers?"yes":"no")
        <<" cross_placement="<<(placement_change?"yes":"no")
        <<" same_placement_control_exact="<<(placement_change?(placement_exact?"yes":"no"):"not_applicable")
        <<" full_expert_tensor_backed=no pooled_payload_full="<<(catalog.budget==catalog.weight_bytes?"yes":"no")<<" production_enabled=no"<<std::endl;
    return pass?0:2;
}
