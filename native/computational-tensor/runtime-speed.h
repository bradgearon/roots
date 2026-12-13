#pragma once
#include <cstdlib>
namespace runtime_speed {
static void set_mode(const char* mode){
#ifdef _WIN32
    require(_putenv_s("ROOTS_RCT_MATRIX_MODE",mode)==0,"runtime mode");
#else
    require(setenv("ROOTS_RCT_MATRIX_MODE",mode,1)==0,"runtime mode");
#endif
}
struct Compare{
    double max_abs=0,max_rel=0;unsigned exact_top=0,tokens=0;
    void add(const Trial& a,const Trial& b){
        require(a.steps.size()==b.steps.size(),"runtime paired trial extent");
        for(unsigned i=0;i<a.steps.size();++i){
            const auto& x=a.steps[i].logits;const auto& y=b.steps[i].logits;
            require(x.size()==y.size(),"runtime paired logits extent");
            double err=0,norm=0;
            for(unsigned j=0;j<x.size();++j){
                double d=double(x[j])-y[j];require(std::isfinite(d),"runtime finite delta");
                max_abs=std::max(max_abs,std::abs(d));err+=d*d;norm+=double(x[j])*x[j];
            }
            max_rel=std::max(max_rel,std::sqrt(err/std::max(norm,1e-30)));
            exact_top+=top(x)==top(y);++tokens;
        }
    }
};
struct Result{
    std::string mode;
    quality::Score score;Compare paired;
    std::uint64_t bytes=0,scratch=0,replays=0,d2d=0,matmuls=0;
    std::int64_t vram=0;
    double audit=0;
    bool accepted=false;
    double tps()const{return score.decode>0?88000/score.decode:0;}
};
static void test(const char* original,const char* q4,const std::vector<Spec>& all,
                 const fs::path& dir,const fs::path& output){
    require(all.size()==12,"runtime requires qualified 12-matrix profile");
    const char* prompts[]={"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."};
    const char* warm="Describe the parts of a small sailboat.";
    std::vector<Trial> teacher,legacy_logits;
    double q8_ms=0;
    {
        auto m=open_model(original);(void)trial(m.get(),warm,nullptr,nullptr);
        for(auto p:prompts){auto t=trial(m.get(),p,nullptr,nullptr);q8_ms+=t.decode;teacher.push_back(std::move(t));}
    }
    auto list=quality::adapt(all,q4);
    roots_rct_omit_state state;
    std::uint64_t omitted=0,archive=0;
    for(auto& s:list){
        state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
        omitted+=s.bytes;archive+=fs::file_size(image_path(dir,s.id));
    }
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(nullptr,llama_model_free);
    auto free_before=free_gpu();
    {auto prev=roots_rct_omit_set(&state);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        m=open_model(q4);}
    require(state.allocations==all.size()&&state.skipped==all.size()&&state.omitted_bytes==omitted&&state.skipped_bytes==omitted,
        "runtime omitted source coverage");
    auto logical=llama_model_size(m.get())-omitted+archive;
    std::vector<Result> results;
    for(const char* mode:{"legacy","fused-graph","fused-direct"}){
        set_mode(mode);Result r;r.mode=mode;
        {
            Whole native(list,dir);auto ready=free_gpu();
            (void)trial(m.get(),warm,&native,nullptr);
            for(auto& e:native.entries)require(e.seen==e.s.ops,"runtime audit coverage");
            native.audit=false;r.audit=native.max_rel;
            std::uint64_t replay0=0,d2d0=0,mat0=0;
            for(auto& e:native.entries){auto v=e.gpu->metrics();r.bytes+=v.weight_bytes;r.scratch+=v.scratch_bytes;replay0+=v.graph_replays;d2d0+=v.d2d_bytes;mat0+=v.matmul_calls;}
            for(unsigned i=0;i<8;++i){
                auto t=trial(m.get(),prompts[i],&native,&teacher[i]);
                r.score.add(teacher[i],t);
                if(results.empty())legacy_logits.push_back(std::move(t));
                else r.paired.add(legacy_logits[i],t);
            }
            for(auto& e:native.entries){auto v=e.gpu->metrics();r.replays+=v.graph_replays;r.d2d+=v.d2d_bytes;r.matmuls+=v.matmul_calls;}
            r.replays-=replay0;r.d2d-=d2d0;r.matmuls-=mat0;
            require(r.matmuls==all.size()*96&&r.score.count==96,"runtime measured coverage");
            if(r.mode=="fused-direct")require(!r.replays&&!r.d2d,"runtime direct transfer contract");
            else require(r.replays>0&&r.d2d>0,"runtime graph transfer contract");
            r.vram=std::int64_t(free_before)-std::int64_t(ready);
        }
        if(results.empty())r.accepted=r.score.passes();
        else{
            const auto& b=results.front();
            // Same weights, not a new compression scheme. Require paired
            // decoder parity as well as the existing absolute quality gate.
            r.accepted=b.accepted&&r.score.passes()&&r.paired.tokens==96&&r.paired.exact_top==96&&
                r.paired.max_abs<=.02&&r.paired.max_rel<=2e-4&&
                std::abs(r.score.mean_kl()-b.score.mean_kl())<=.005&&
                std::abs(r.score.delta()-b.score.delta())<=.005;
        }
        std::cout<<std::setprecision(10)<<"rct_runtime_variant=yes mode="<<r.mode
            <<" teacher_tokens="<<r.score.count<<" top1_agreement="<<r.score.agreement()
            <<" mean_kl="<<r.score.mean_kl()<<" teacher_nll_delta="<<r.score.delta()
            <<" decode_tps="<<r.tps()<<" prefill_ms="<<r.score.prefill
            <<" native_matmuls="<<r.matmuls<<" graph_replays="<<r.replays<<" native_d2d_bytes="<<r.d2d
            <<" native_scratch_bytes="<<r.scratch<<" native_weight_bytes="<<r.bytes
            <<" model_vram_delta="<<r.vram<<" max_audit_relative_error="<<r.audit
            <<" paired_top1_matches="<<r.paired.exact_top<<" paired_max_logit_abs="<<r.paired.max_abs
            <<" paired_max_logit_relative_l2="<<r.paired.max_rel
            <<" parity_and_quality_pass="<<(r.accepted?"yes":"no")<<std::endl;
        results.push_back(r);
    }
    require(results.size()==3,"runtime variants");
    const auto& baseline=results.front();
    const Result* best=&baseline;
    for(auto& r:results)if(r.accepted&&r.tps()>=baseline.tps()*1.03&&
        r.score.prefill<=baseline.score.prefill*1.15&&r.tps()>best->tps())best=&r;
    // Do not change any qualified archive or existing manifest.
    if(best->accepted){
        std::ofstream f(output,std::ios::trunc);f<<"RQS1 "<<best->mode<<'\n';f.close();require(bool(f),"runtime selection write");
    }
    std::cout<<"rct_runtime_selected=yes mode="<<best->mode<<" optimized="<<(best!=&baseline?"yes":"no")
        <<" quality_qualified="<<(best->accepted?"yes":"no")
        <<" decode_tps="<<best->tps()<<" baseline_tps="<<baseline.tps()
        <<" speedup="<<best->tps()/baseline.tps()<<" original_q8_tps="<<88000/q8_ms
        <<" logical_weight_bytes="<<logical<<" original_archives_unchanged=yes reencoded_matrices=0"<<std::endl;
}
}
