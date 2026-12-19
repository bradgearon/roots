#pragma once
// Included after the generated Whole runtime. Preserve the original RCT
// hook, borrow only CUDA0 stream and resident, non-omitted GGML weights.
// Audit against the actual stock kernel before replacing any projection.
#include "../rax-reference/rax-runtime.h"
#include "../rax-reference/cognition-trace.h"
#include "../rax-reference/cognition-topology.h"
#include "../rax-reference/fixed-admission.h"
#include "../rax-reference/projection-delta.h"
#include "../rax-reference/hybrid-projection.h"
#include "../roots-llama/roots-rax-backend-hook.h"
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <map>
#include <array>
#include <string_view>

// The generated RCT runtime currently defines its execution owner at global
// scope. Forward-declare that actual type, not a second namespaced class.
struct Whole;

namespace runnable {
template<class Owner> class BasicRaxLive {
    using Plan=roots::rax2::runtime::Plan;
    using Route=roots::rax2::runtime::Route;
    struct Record {
        Plan plan{};
        std::string name;
        unsigned audited=0,exact=0,memo_id=0;
        roots::rax2::generic_memo::View local_memo{};
        unsigned live_samples=0;
        double max_rel=0;
        std::uint64_t backend_seen=0,backend_submitted=0;
    };
    struct RoutedRecord {
        roots::rax2::runtime::RoutedPlan plan{};
        Record audit{};
    };
    std::map<const void*,RoutedRecord> routed_records_;
    bool routed_enabled_=false;
    void* routed_work_=nullptr;
    float* routed_shadow_=nullptr;
    std::uint32_t* routed_status_=nullptr;
    RoutedRecord* routed_pending_=nullptr;
    static constexpr std::size_t routed_work_bytes_=512*1024,routed_shadow_bytes_=2*1024*1024;
    std::uint64_t routed_audited_=0,routed_exact_=0,routed_submissions_=0;
    Owner& owner_;
    roots_live_graph_hook stock_;
    std::map<const void*,Record> records_;
    void* work_=nullptr;
    float* shadow_=nullptr;
    static constexpr std::size_t work_bytes_=128*1024,shadow_bytes_=262144*4;
    ggml_tensor* pending_=nullptr;
    Record* pending_record_=nullptr;
    bool auditing_=true;
    unsigned mode_=1; // 1=isolated RAX, 2=isolated stock, 3=grouped, 4=backend
    std::uint64_t jit_revision_=0;
    roots_rax_backend_hook backend_hook_{this,backend_submit,backend_needs_direct,backend_after_shadow,backend_begin_node,backend_claim_pair,backend_after_pair_shadow,backend_claim_qkv};
    bool backend_reuse_=false,backend_pairs_=false,backend_glu_=false,backend_glu_audit_=false,backend_qkv_=false;
    // Local JIT arithmetic qualification is necessary but insufficient.
    // Bind stock-fusion parity to the actual ordered weight pair, not
    // merely to its shape. No device addresses persist to disk.
    struct GluAudit {const void* up=nullptr;unsigned activation=0,samples=0;bool rejected=false;};
    std::map<const void*,GluAudit> glu_audits_;
    GluAudit* pending_glu_=nullptr;
    const ggml_tensor* pending_glu_node_=nullptr;
    static constexpr unsigned glu_stock_samples_=3;
    struct PreparedInput {
        const ggml_tensor* tensor=nullptr;
        const void* data=nullptr;
        Plan plan{};
        cudaStream_t stream=nullptr;
    };
    PreparedInput previous_prepared_{},current_prepared_{};
    const ggml_tensor* prepared_node_=nullptr;
    std::uint64_t backend_prepared_reuses_=0,backend_pair_claims_=0,backend_glu_groups_=0,backend_qkv_groups_=0;
    bool backend_shadow_=false;
    std::uint64_t backend_shadow_samples_=0,backend_shadow_exact_=0;
    roots_rax_backend_hook* previous_backend_=nullptr;
    cudaStream_t backend_stream_=nullptr;
    bool backend_active_=false;
    roots::rax2::generic_memo::View memo_{};
    cudaStream_t* memo_stream_=nullptr;
    roots::rax2::projection_delta::Tracker* delta_tracker_=nullptr;
    unsigned hybrid_percent_=0;
    struct SparseEntry {void* data=nullptr;std::size_t bytes=0;};
    std::map<const void*,SparseEntry> sparse_;
    std::size_t sparse_bytes_=0;
    std::uint64_t hybrid_calls_=0,hybrid_cpu_rows_=0;
    void observe_delta(const Record& record,const float* input,cudaStream_t stream){
        if(!delta_tracker_||!delta_tracker_->wants(record.name))return;
        cudaStreamCaptureStatus capture{};
        cuda_ok(cudaStreamIsCapturing(stream,&capture));
        if(capture!=cudaStreamCaptureStatusNone)return;
        std::vector<float> values(record.plan.cols);
        cuda_ok(cudaMemcpyAsync(values.data(),input,values.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        cuda_ok(cudaStreamSynchronize(stream));
        delta_tracker_->observe(record.name,std::move(values));
    }
    std::string backend_filter_="all";
    roots::rax2::fixed_admission::Profile admission_profile_=roots::rax2::fixed_admission::Profile::all;
    enum class GeometryReason : unsigned { valid,stream,operation,omitted,weight_view,quant,shape,dtype,batch,stride,pointer,extra_source,name,ownership,plan,extent,alias,count };
    static constexpr const char* geometry_reason_names[]={"valid","stream","operation","omitted","weight_view","quant","shape","dtype","batch","stride","pointer","extra_source","name","ownership","plan","extent","alias"};
    std::array<std::uint64_t,unsigned(GeometryReason::count)> geometry_reasons_{},ffn_geometry_reasons_{};
    // 0: nontrivial higher dimensions; 1..128: exact token count;
    // 129: larger batches. Bounded telemetry, no allocation in the graph.
    std::array<std::uint64_t,130> rejected_batch_sizes_{},rejected_ffn_batch_sizes_{};
    std::uint64_t backend_geometry_rejected_=0,backend_unqualified_=0,backend_filtered_=0,backend_stream_rejected_=0;
    void rejected(const ggml_tensor* t,GeometryReason reason)noexcept{
        ++backend_geometry_rejected_;++geometry_reasons_[unsigned(reason)];
        const bool ffn=t&&t->src[0]&&std::string_view(t->src[0]->name).find(".ffn_")!=std::string_view::npos;
        if(ffn)++ffn_geometry_reasons_[unsigned(reason)];
        if(reason==GeometryReason::batch&&t&&t->src[1]){
            const auto* x=t->src[1];
            const auto n=x->ne[1];
            const unsigned bucket=x->ne[2]!=1||x->ne[3]!=1||t->ne[2]!=1||t->ne[3]!=1||t->ne[1]!=n||n<=0
                ?0u:n>128?129u:unsigned(n);
            ++rejected_batch_sizes_[bucket];if(ffn)++rejected_ffn_batch_sizes_[bucket];
        }
    }
    std::uint64_t audited_=0,exact_=0,launched_=0,fallback_=0,prepared_reuses_=0,groups_=0,stock_windows_=0;
    // Different legal FP32 reduction orders can differ by a few ULPs.
    // Backend admission also requires request token parity before replay.
    // Isolated diagnostic modes preserve strict bitwise equality.
    static constexpr double backend_rel_limit_=2e-6;
    bool qualified(const Record& r)const noexcept{
        return r.audited==3&&std::isfinite(r.max_rel)&&
            (r.exact==3||(mode_==4&&r.max_rel<=backend_rel_limit_));
    }
    static void cuda_ok(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
    static bool geometry_owned(ggml_backend_buffer_type_t buft,const ggml_tensor* t,Plan& plan,bool extended=false,GeometryReason* reason=nullptr,bool batch=false){
        const auto fail=[&](GeometryReason r){if(reason)*reason=r;return false;};
        if(!buft)return fail(GeometryReason::ownership);
        if(!t||t->op!=GGML_OP_MUL_MAT||!t->src[0]||!t->src[1])return fail(GeometryReason::operation);
        const auto* w=t->src[0];const auto* x=t->src[1];
        if(roots_rct_omitted(w))return fail(GeometryReason::omitted);
        if(w->view_src||w->op!=GGML_OP_NONE)return fail(GeometryReason::weight_view);
        if(w->type!=GGML_TYPE_Q4_K&&w->type!=GGML_TYPE_Q5_K&&
            (!extended||(w->type!=GGML_TYPE_Q6_K&&w->type!=GGML_TYPE_Q8_0&&w->type!=GGML_TYPE_Q5_0)))return fail(GeometryReason::quant);
        if(w->ne[0]<=0||w->ne[0]>65536||w->ne[1]<=0||w->ne[1]>262144||
           w->ne[2]!=1||w->ne[3]!=1||x->ne[0]!=w->ne[0]||t->ne[0]!=w->ne[1])return fail(GeometryReason::shape);
        if(x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32)return fail(GeometryReason::dtype);
        if(x->ne[1]<1||x->ne[1]>(batch?32:1)||x->ne[2]!=1||x->ne[3]!=1||
            t->ne[1]!=x->ne[1]||t->ne[2]!=1||t->ne[3]!=1)return fail(GeometryReason::batch);
        if(!ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(t))return fail(GeometryReason::stride);
        if(!w->data||!x->data||!t->data||reinterpret_cast<std::uintptr_t>(w->data)%4)return fail(GeometryReason::pointer);
        for(int i=2;i<GGML_MAX_SRC;++i)if(t->src[i])return fail(GeometryReason::extra_source);
        const std::string_view name(w->name);
        if(name!="output.weight"&&name!="token_embd.weight"&&(name.size()<12||name.substr(0,4)!="blk."||name.substr(name.size()-7)!=".weight"))return fail(GeometryReason::name);
        auto owned=[&](const ggml_tensor* a){
            while(a&&!a->buffer)a=a->view_src;
            return a&&a->buffer&&ggml_backend_buffer_get_type(a->buffer)==buft;
        };
        if(!owned(w)||!owned(x)||!owned(t))return fail(GeometryReason::ownership);
        if(!roots::rax2::runtime::prepare(plan,unsigned(w->type),unsigned(w->ne[1]),unsigned(w->ne[0]),1,(w->type==GGML_TYPE_Q4_K||w->type==GGML_TYPE_Q5_K)?Route::q8_1_paired:Route::q8_1_ordered))return fail(GeometryReason::plan);
        if(plan.weight_bytes!=ggml_nbytes(w)||ggml_nbytes(x)!=std::size_t(plan.cols)*4*x->ne[1]||
            ggml_nbytes(t)!=std::size_t(plan.rows)*4*x->ne[1]||plan.workspace_bytes>work_bytes_)return fail(GeometryReason::extent);
        if(reason)*reason=GeometryReason::valid;
        return true;
    }
    static bool routed_geometry(ggml_backend_buffer_type_t buft,const ggml_tensor* t,roots::rax2::runtime::RoutedPlan& p){
        if(!buft||!t||t->op!=GGML_OP_MUL_MAT_ID)return false;
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        if(!w||!x||!ids||roots_rct_omitted(w)||w->view_src||w->op!=GGML_OP_NONE||
           x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||ids->type!=GGML_TYPE_I32)return false;
        if(!roots::rax2::runtime::routed_quant_supported(unsigned(w->type)))return false;
        for(unsigned i=3;i<GGML_MAX_SRC;++i)if(t->src[i])return false;
        if(w->ne[0]<=0||w->ne[0]>65536||w->ne[1]<=0||w->ne[1]>65536||w->ne[2]<=0||w->ne[2]>1024||w->ne[3]!=1||
           x->ne[0]!=w->ne[0]||x->ne[2]!=1||x->ne[3]!=1||
           ids->ne[0]<=0||ids->ne[0]>w->ne[2]||ids->ne[1]!=1||ids->ne[2]!=1||ids->ne[3]!=1||
           (x->ne[1]!=1&&x->ne[1]!=ids->ne[0])||
           t->ne[0]!=w->ne[1]||t->ne[1]!=ids->ne[0]||t->ne[2]!=1||t->ne[3]!=1)return false;
        auto owned=[&](const ggml_tensor* a){
            if(!a->data||!ggml_is_contiguous(a)||reinterpret_cast<std::uintptr_t>(a->data)%4)return false;
            const auto* owner=a;while(owner&&!owner->buffer)owner=owner->view_src;
            if(!owner||!owner->buffer||ggml_backend_buffer_get_type(owner->buffer)!=buft)return false;
            const auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(owner->buffer));
            const auto ptr=reinterpret_cast<std::uintptr_t>(a->data);
            const auto n=ggml_backend_buffer_get_size(owner->buffer);
            return base&&ptr>=base&&ptr-base<=n&&ggml_nbytes(a)<=n-(ptr-base);
        };
        if(!owned(w)||!owned(x)||!owned(ids)||!owned(t))return false;
        const auto route=roots::rax2::runtime::routed_quant_route(unsigned(w->type));
        if(!roots::rax2::runtime::prepare_routed(p,unsigned(w->type),unsigned(w->ne[1]),unsigned(w->ne[0]),
                unsigned(w->ne[2]),unsigned(ids->ne[0]),unsigned(x->ne[1]),route))return false;
        if(p.workspace_bytes>routed_work_bytes_||p.output_bytes>routed_shadow_bytes_||p.slots>1024||
           ggml_nbytes(w)!=p.matrix.weight_bytes||ggml_nbytes(x)!=p.input_bytes||
           ggml_nbytes(ids)!=p.id_bytes||ggml_nbytes(t)!=p.output_bytes)return false;
        for(auto* a:{w,x,ids})if(overlaps(a->data,ggml_nbytes(a),t->data,p.output_bytes))return false;
        return true;
    }
    bool routed_candidate(ggml_backend_t b,const ggml_tensor* t,roots::rax2::runtime::RoutedPlan& p)const{
        if(!routed_enabled_||!auditing_)return false;
        auto dev=ggml_backend_get_device(b);
        if(!dev||std::string_view(ggml_backend_dev_name(dev))!="CUDA0"||
           !routed_geometry(ggml_backend_dev_buffer_type(dev),t,p)||owner_.match(t)!=SIZE_MAX)return false;
        const auto it=routed_records_.find(t->src[0]->data);
        return it==routed_records_.end()||it->second.audit.audited<3;
    }
    void routed_launch(const roots::rax2::runtime::RoutedPlan& p,const ggml_tensor* t,float* output,cudaStream_t stream){
        cuda_ok(roots::rax2::runtime::submit_routed(p,t->src[0]->data,p.matrix.weight_bytes,
            static_cast<const float*>(t->src[1]->data),p.input_bytes,static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,
            output,p.output_bytes,routed_status_,p.status_bytes,routed_work_,p.workspace_bytes,stream));
    }
    static bool geometry(ggml_backend_t b,const ggml_tensor* t,Plan& plan,bool q6=false){
        auto dev=ggml_backend_get_device(b);
        return dev&&std::string_view(ggml_backend_dev_name(dev))=="CUDA0"&&geometry_owned(ggml_backend_dev_buffer_type(dev),t,plan,q6);
    }
    bool profile_accepts(const Record& r)const noexcept{
        return roots::rax2::fixed_admission::includes(admission_profile_,r.name,r.exact,r.audited);
    }
    static bool filter_accepts(std::string_view filter,const Record& r){
        if(filter=="all")return true;
        if(filter=="q4")return r.plan.type==GGML_TYPE_Q4_K;
        if(filter=="q5")return r.plan.type==GGML_TYPE_Q5_K;
        if(filter=="q6")return r.plan.type==GGML_TYPE_Q6_K;
        if(filter=="attn")return r.name.find(".attn_")!=std::string::npos;
        if(filter=="ffn")return r.name.find(".ffn_")!=std::string::npos;
        return false;
    }
    static bool backend_needs_direct(void* u)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        const auto revision=roots::rax2::runtime::native_cache_revision();
        const bool changed=revision!=s.jit_revision_;s.jit_revision_=revision;
        return s.backend_active_&&(s.backend_shadow_||s.backend_glu_audit_||s.delta_tracker_||roots::rax2::cognition::active||changed||roots::rax2::runtime::native_cache_needs_direct());
    }
    static void backend_begin_node(void* u,ggml_tensor* t,bool ordered,bool adjacent)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        if(!s.backend_reuse_)return;
        s.previous_prepared_=ordered&&adjacent?s.current_prepared_:PreparedInput{};
        s.current_prepared_={};
        s.prepared_node_=ordered?t:nullptr;
    }
    static int backend_claim_qkv(void* u,ggml_backend_buffer_type_t buft,
            ggml_tensor* const* nodes,int count,cudaStream_t stream)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        if(!s.backend_qkv_||!s.backend_active_||s.auditing_||s.backend_shadow_||s.backend_glu_audit_||
            s.delta_tracker_||roots::rax2::cognition::active||!stream||
            (s.backend_stream_&&s.backend_stream_!=stream)||count<2)return 0;
        try{
            namespace rt=roots::rax2::runtime;
            std::array<rt::QkvProjection,3> plans{};
            std::array<Record*,3> records{};
            std::string_view layer;const ggml_tensor* input=nullptr;
            unsigned roles=0,n=0;
            for(int i=0;i<count&&i<3;++i){
                auto* t=nodes[i];Plan p{};
                if(!t||t->op!=GGML_OP_MUL_MAT||!t->src[0]||
                    !(t->flags&GGML_TENSOR_FLAG_COMPUTE))break;
                const std::string_view name(t->src[0]->name);
                const auto pos=name.rfind(".attn_");
                if(!name.starts_with("blk.")||pos==std::string_view::npos)break;
                const auto suffix=name.substr(pos);
                const unsigned role=suffix==".attn_q.weight"?1u:suffix==".attn_k.weight"?2u:suffix==".attn_v.weight"?4u:0u;
                if(!role||(roles&role))break;
                // Cheap name/role filter before preparing plans for
                // unrelated matmuls on every direct dispatch.
                if(!geometry_owned(buft,t,p,true)||!rt::prepared_layout(p.route)||
                    !rt::routed_quant_supported(p.type)||s.owner_.match(t)!=SIZE_MAX)break;
                if(!n){layer=name.substr(0,pos);input=t->src[1];}
                if(layer!=name.substr(0,pos)||input!=t->src[1]||
                    (n&&(p.type!=plans[0].plan.type||p.route!=plans[0].plan.route||
                         !rt::prepared_compatible(plans[0].plan,p))))break;
                auto it=s.records_.find(t->src[0]->data);
                if(it==s.records_.end())break;
                auto& r=it->second;
                if(r.plan!=p||r.exact!=3||!s.qualified(r)||r.name!=name||
                    !s.profile_accepts(r)||!filter_accepts(s.backend_filter_,r)||
                    s.sparse_.count(t->src[0]->data)||(r.memo_id&&(r.local_memo.records||s.memo_.records)))break;
                bool alias=overlaps(t->data,ggml_nbytes(t),input->data,ggml_nbytes(input))||
                    overlaps(t->data,ggml_nbytes(t),t->src[0]->data,p.weight_bytes);
                for(unsigned j=0;j<n;++j){
                    const auto* prior=nodes[j];
                    alias|=overlaps(t->data,ggml_nbytes(t),prior->data,ggml_nbytes(prior))||
                        overlaps(t->data,ggml_nbytes(t),prior->src[0]->data,plans[j].plan.weight_bytes)||
                        overlaps(prior->data,ggml_nbytes(prior),t->src[0]->data,p.weight_bytes);
                }
                if(alias)break;
                plans[n]={p,t->src[0]->data,static_cast<float*>(t->data)};
                records[n]=&r;++n;roles|=role;
            }
            if(n<2)return 0;
            cuda_ok(rt::submit_qkv_group(plans.data(),n,static_cast<const float*>(input->data),s.work_,work_bytes_,stream));
            s.backend_stream_=stream;s.launched_+=n;++s.backend_qkv_groups_;
            for(unsigned i=0;i<n;++i){++records[i]->backend_seen;++records[i]->backend_submitted;}
            s.previous_prepared_={};s.current_prepared_={};s.prepared_node_=nullptr;
            return int(n);
        }catch(...){s.owner_.failure=std::current_exception();return -1;}
    }
    static int backend_claim_pair(void* u,ggml_backend_buffer_type_t buft,ggml_tensor* a,ggml_tensor* b,ggml_tensor* glu,cudaStream_t stream)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        if(!s.backend_pairs_||!s.backend_active_||s.auditing_||s.backend_shadow_||s.delta_tracker_||
           roots::rax2::cognition::active||!stream||(s.backend_stream_&&s.backend_stream_!=stream))return false;
        try{
            if(!a||!b||!glu||a->src[1]!=b->src[1]||
               !(b->flags&GGML_TENSOR_FLAG_COMPUTE)||!(glu->flags&GGML_TENSOR_FLAG_COMPUTE)||
               !((glu->src[0]==a&&glu->src[1]==b)||(glu->src[0]==b&&glu->src[1]==a)))return false;
            Plan p{},q{};
            if(!geometry_owned(buft,a,p,true)||!geometry_owned(buft,b,q,true)||
                !roots::rax2::runtime::prepared_compatible(p,q)||q.rows!=p.rows)return false;
            const auto eligible=[&](ggml_tensor* t,const Plan& plan){
                auto it=s.records_.find(t->src[0]->data);
                return it!=s.records_.end()&&it->second.plan==plan&&it->second.exact==3&&
                    s.qualified(it->second)&&it->second.name==t->src[0]->name&&
                    s.profile_accepts(it->second)&&filter_accepts(s.backend_filter_,it->second)&&
                    s.owner_.match(t)==SIZE_MAX;
            };
            if(!eligible(a,p)||!eligible(b,q)||s.sparse_.count(a->src[0]->data)||s.sparse_.count(b->src[0]->data))return false;
            const auto* x=a->src[1];
            for(auto* out:{a,b}){
                if(overlaps(out->data,ggml_nbytes(out),x->data,ggml_nbytes(x))||
                   overlaps(out->data,ggml_nbytes(out),a->src[0]->data,p.weight_bytes)||
                   overlaps(out->data,ggml_nbytes(out),b->src[0]->data,q.weight_bytes))return false;
            }
            if(overlaps(a->data,ggml_nbytes(a),b->data,ggml_nbytes(b)))return false;
            if(s.backend_glu_&&!s.records_.at(a->src[0]->data).local_memo.records&&
                !s.records_.at(b->src[0]->data).local_memo.records&&p==q&&glu->type==GGML_TYPE_F32&&ggml_is_contiguous(glu)&&
               glu->buffer&&ggml_backend_buffer_get_type(glu->buffer)==buft&&ggml_nbytes(glu)==std::size_t(p.rows)*4){
                const auto op=ggml_get_glu_op(glu);
                const unsigned activation=op==GGML_GLU_OP_SWIGLU?1u:op==GGML_GLU_OP_GEGLU?2u:0u;
                if(activation&&ggml_nbytes(glu)<=shadow_bytes_){
                    const auto* gw=glu->src[0]->src[0]->data;
                    const auto* uw=glu->src[1]->src[0]->data;
                    auto found=s.glu_audits_.find(gw);
                    if(s.backend_glu_audit_){
                        if(found==s.glu_audits_.end())
                            found=s.glu_audits_.emplace(gw,GluAudit{uw,activation,0,false}).first;
                        auto& audit=found->second;
                        if(audit.up!=uw||audit.activation!=activation||audit.rejected||audit.samples>=glu_stock_samples_)return 0;
                        cudaStreamCaptureStatus capture{};
                        if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)return 0;
                        require(!s.pending_glu_,"pending stock GLU comparison");
                        if(roots::rax2::runtime::try_submit_glu_pair(p,gw,uw,static_cast<const float*>(x->data),
                                s.shadow_,s.work_,work_bytes_,activation,stream,true)){
                            s.pending_glu_=&audit;s.pending_glu_node_=glu;s.backend_stream_=stream;
                            return 3;
                        }
                        return 0; // original stock fusion during audit
                    }
                    if(found!=s.glu_audits_.end()&&found->second.up==uw&&found->second.activation==activation&&
                       !found->second.rejected&&found->second.samples==glu_stock_samples_&&
                       roots::rax2::runtime::try_submit_glu_pair(p,gw,uw,static_cast<const float*>(x->data),
                            static_cast<float*>(glu->data),s.work_,work_bytes_,activation,stream,true)){
                        for(auto* t:{a,b}){auto& rec=s.records_.at(t->src[0]->data);++rec.backend_seen;++rec.backend_submitted;}
                        s.launched_+=2;++s.backend_glu_groups_;s.backend_stream_=stream;
                        s.previous_prepared_={};s.current_prepared_={};s.prepared_node_=nullptr;
                        return 2;
                    }
                }
            }
            if(s.backend_glu_audit_)return 0;
            ++s.backend_pair_claims_;return 1;
        }catch(...){return false;}
    }
    static void backend_after_pair_shadow(void* u,ggml_tensor* glu,int skipped,cudaStream_t stream)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            require(s.pending_glu_&&s.pending_glu_node_==glu&&stream==s.backend_stream_,"GLU stock shadow binding");
            auto& audit=*s.pending_glu_;
            s.pending_glu_=nullptr;s.pending_glu_node_=nullptr;
            if(skipped!=2){
                audit.rejected=true;
                std::cerr<<"rax_glu_stock_audit=no reason=stock_group_not_fused tensor="<<glu->name<<std::endl;
                return;
            }
            const auto n=ggml_nbytes(glu)/sizeof(float);
            std::vector<float> stock(n),native(n);
            cuda_ok(cudaMemcpyAsync(stock.data(),glu->data,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
            cuda_ok(cudaMemcpyAsync(native.data(),s.shadow_,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
            cuda_ok(cudaStreamSynchronize(stream));
            std::size_t different=0,first=n;double err=0,norm=0;bool finite=true;
            for(std::size_t i=0;i<n;++i){
                if(std::memcmp(&stock[i],&native[i],sizeof(float))){++different;first=std::min(first,i);}
                finite=finite&&std::isfinite(stock[i])&&std::isfinite(native[i]);
                const double d=double(stock[i])-native[i];err+=d*d;norm+=double(stock[i])*stock[i];
            }
            const bool exact=finite&&!different;
            if(exact)++audit.samples;else audit.rejected=true;
            std::cerr<<"rax_glu_stock_audit=yes tensor="<<glu->name
                <<" activation="<<audit.activation<<" sample="<<audit.samples
                <<" exact="<<(exact?"yes":"no")<<" differing_values="<<different
                <<" relative_l2="<<std::sqrt(err/std::max(norm,1e-30));
            if(first<n){
                std::uint32_t sb=0,nb=0;
                std::memcpy(&sb,&stock[first],4);std::memcpy(&nb,&native[first],4);
                std::cerr<<" first_row="<<first<<" stock_bits="<<sb<<" native_bits="<<nb;
            }
            std::cerr<<std::endl;
        }catch(...){s.pending_glu_=nullptr;s.pending_glu_node_=nullptr;s.owner_.failure=std::current_exception();}
    }
    static int backend_submit(void* u,ggml_backend_buffer_type_t buft,ggml_tensor* t,cudaStream_t stream)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            Plan p{};
            if(!s.backend_active_||s.auditing_||s.backend_glu_audit_)return 0;
            if(t&&t->op==GGML_OP_MUL_MAT_ID){
                roots::rax2::runtime::RoutedPlan routed{};
                if(!s.routed_enabled_||s.backend_shadow_||roots::rax2::cognition::active||!stream||
                   (s.backend_stream_&&s.backend_stream_!=stream)||!routed_geometry(buft,t,routed)||s.owner_.match(t)!=SIZE_MAX)return 0;
                auto it=s.routed_records_.find(t->src[0]->data);
                if(it==s.routed_records_.end()||it->second.plan!=routed||it->second.audit.exact!=3||
                   it->second.audit.name!=t->src[0]->name||!s.profile_accepts(it->second.audit)||
                   !filter_accepts(s.backend_filter_,it->second.audit))return 0;
                s.backend_stream_=stream;
                s.routed_launch(routed,t,static_cast<float*>(t->data),stream);
                ++it->second.audit.backend_seen;++it->second.audit.backend_submitted;
                ++s.routed_submissions_;++s.launched_;return 1;
            }
            GeometryReason reason=GeometryReason::stream;
            if(!stream||!geometry_owned(buft,t,p,true,&reason,roots_rax_batch_active())){s.rejected(t,reason);return 0;}
            auto it=s.records_.find(t->src[0]->data);
            if(it==s.records_.end()||it->second.plan!=p||!s.qualified(it->second)||it->second.name!=t->src[0]->name){
                ++s.backend_unqualified_;return 0;
            }
            auto& record=it->second;++record.backend_seen;
            if(!filter_accepts(s.backend_filter_,record)||!s.profile_accepts(record)){++s.backend_filtered_;return 0;}
            if(s.backend_stream_&&s.backend_stream_!=stream){++s.backend_stream_rejected_;return 0;}
            if(s.owner_.match(t)!=SIZE_MAX){++s.backend_unqualified_;return 0;}
            // A native kernel may still read activations after writing another
            // output row (e.g. the fused path). Do not permit input/output alias.
            if(overlaps(t->src[1]->data,ggml_nbytes(t->src[1]),t->data,ggml_nbytes(t))||
               overlaps(t->src[0]->data,p.weight_bytes,t->data,ggml_nbytes(t))){
                s.rejected(t,GeometryReason::alias);return 0;
            }
            if(t->src[1]->ne[1]>1){
                // One batched graph; each activation row retains its own
                // exact tensor-local key and the admitted single-row math.
                // Ordered stream scratch is reused, not shared concurrently.
                const auto v=record.local_memo;
                if(!roots_rax_batch_active()||s.backend_shadow_||roots::rax2::cognition::active||
                    !record.memo_id||!s.memo_stream_||!v.eligible(p.cols,p.rows)||
                    (*s.memo_stream_&&*s.memo_stream_!=stream))return 0;
                s.backend_stream_=stream;*s.memo_stream_=stream;
                const auto* x=static_cast<const float*>(t->src[1]->data);
                auto* y=static_cast<float*>(t->data);
                for(int64_t row=0;row<t->src[1]->ne[1];++row)
                    cuda_ok(roots::rax2::runtime::submit_memo(p,t->src[0]->data,p.weight_bytes,
                        x+row*p.cols,std::size_t(p.cols)*4,y+row*p.rows,std::size_t(p.rows)*4,
                        s.work_,p.workspace_bytes,stream,v,record.memo_id));
                ++s.launched_;++record.backend_submitted;
                s.previous_prepared_={};s.prepared_node_=nullptr;
                return 1;
            }
            if(s.backend_shadow_){
                if(record.live_samples>=3)return 0;
                cudaStreamCaptureStatus capture{};
                if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)
                    return 0;
                require(!s.pending_,"RAX backend shadow pending");
                s.backend_stream_=stream;
                cuda_ok(roots::rax2::runtime::submit(p,0,t->src[0]->data,p.weight_bytes,
                    static_cast<const float*>(t->src[1]->data),ggml_nbytes(t->src[1]),
                    s.shadow_,ggml_nbytes(t),s.work_,p.workspace_bytes,stream));
                s.pending_=t;s.pending_record_=&record;
                return 2;
            }
            // No allocation, sync, host copies or activation caching inside capture.
            s.backend_stream_=stream;
            auto* trace=roots::rax2::cognition::active;
            if(trace)(void)roots::rax2::runtime::native_cache_take_executable();
            // Research plans touch only admitted projections, not stock fallbacks.
            struct ResearchInput {
                float* data=nullptr;
                ~ResearchInput(){if(data)cudaFree(data);}
            } replacement;
            const float* projection_input=static_cast<const float*>(t->src[1]->data);
            const bool boundary=trace&&trace->prompt_tokens&&trace->position==trace->prompt_tokens-1;
            const bool scan=boundary&&trace->intervention.scan;
            const bool swap=boundary&&trace->intervention.input_swap&&trace->intervention_target(record.name);
            if(scan||swap){
                cudaStreamCaptureStatus capture{};
                cuda_ok(cudaStreamIsCapturing(stream,&capture));
                require(capture==cudaStreamCaptureStatusNone,"cognition requires direct dispatch");
                std::vector<float> original(p.cols);
                cuda_ok(cudaMemcpyAsync(original.data(),projection_input,ggml_nbytes(t->src[1]),cudaMemcpyDeviceToHost,stream));
                cuda_ok(cudaStreamSynchronize(stream));
                for(float v:original)require(std::isfinite(v),"nonfinite cognition input");
                ++trace->intervention_visits;
                if(scan){
                    trace->layer_inputs.push_back({record.name,std::move(original)});
                    roots::rax2::cognition::capture_topology(*trace,t);
                }
                else{
                    require(trace->input_applied==0&&trace->intervention.replacement.size()==p.cols,
                        "ambiguous or mismatched cognition input binding");
                    trace->full_input=std::move(original);
                    cuda_ok(cudaMalloc(reinterpret_cast<void**>(&replacement.data),ggml_nbytes(t->src[1])));
                    cuda_ok(cudaMemcpyAsync(replacement.data,trace->intervention.replacement.data(),
                        ggml_nbytes(t->src[1]),cudaMemcpyHostToDevice,stream));
                    projection_input=replacement.data;++trace->input_applied;
                }
            }
            if(!trace)s.observe_delta(record,projection_input,stream);
            const auto memo_view=record.local_memo.records?record.local_memo:s.memo_;
            const bool memo_enabled=!(trace&&trace->intervention.enabled())&&record.memo_id&&s.memo_stream_&&memo_view.eligible(p.cols,p.rows)&&
               (!*s.memo_stream_||*s.memo_stream_==stream);
            const auto sparse=s.sparse_.find(t->src[0]->data);
            if(!trace&&sparse!=s.sparse_.end()){
                if(memo_enabled)*s.memo_stream_=stream;
                cuda_ok(roots::rax2::runtime::submit_sparse_q6(p,t->src[0]->data,p.weight_bytes,
                    projection_input,ggml_nbytes(t->src[1]),static_cast<float*>(t->data),ggml_nbytes(t),
                    s.work_,p.workspace_bytes,sparse->second.data,sparse->second.bytes,stream,
                    memo_enabled?memo_view:roots::rax2::generic_memo::View{},memo_enabled?record.memo_id:0));
                s.current_prepared_={};
            }else if(memo_enabled){
                *s.memo_stream_=stream;
                cuda_ok(roots::rax2::runtime::submit_memo(p,t->src[0]->data,p.weight_bytes,
                    projection_input,ggml_nbytes(t->src[1]),
                    static_cast<float*>(t->data),ggml_nbytes(t),s.work_,p.workspace_bytes,stream,memo_view,record.memo_id));
            }else if(!trace&&s.backend_reuse_&&s.prepared_node_==t&&roots::rax2::runtime::prepared_layout(p.route)){
                const auto* x=t->src[1];const auto prior=s.previous_prepared_;
                const bool reuse=prior.tensor==x&&prior.data==x->data&&prior.stream==stream&&
                    roots::rax2::runtime::prepared_compatible(prior.plan,p);
                auto submit=reuse?roots::rax2::runtime::submit_prepared:roots::rax2::runtime::submit_materialized;
                cuda_ok(submit(p,0,t->src[0]->data,p.weight_bytes,projection_input,ggml_nbytes(x),
                    static_cast<float*>(t->data),ggml_nbytes(t),s.work_,p.workspace_bytes,stream));
                s.current_prepared_={x,x->data,p,stream};
                s.backend_prepared_reuses_+=reuse;
            }else cuda_ok(roots::rax2::runtime::submit(p,0,t->src[0]->data,p.weight_bytes,
                projection_input,ggml_nbytes(t->src[1]),
                static_cast<float*>(t->data),ggml_nbytes(t),s.work_,p.workspace_bytes,stream));
            s.previous_prepared_={};s.prepared_node_=nullptr;
            if(trace){
                // Copy the cache key before another native invocation. In
                // sample mode only, synchronize these diagnostic readbacks.
                const auto* executable=roots::rax2::runtime::native_cache_take_executable();
                roots::rax2::cognition::Sample x{},y{};bool sampled=false;
                if(trace->want_samples()&&p.cols>=x.size()&&p.rows>=y.size()){
                    cudaStreamCaptureStatus status{};
                    if(cudaStreamIsCapturing(stream,&status)==cudaSuccess&&status==cudaStreamCaptureStatusNone){
                        const auto a=cudaMemcpyAsync(x.data(),projection_input,sizeof(x),cudaMemcpyDeviceToHost,stream);
                        const auto b=cudaMemcpyAsync(y.data(),t->data,sizeof(y),cudaMemcpyDeviceToHost,stream);
                        const auto c=cudaStreamSynchronize(stream);
                        sampled=a==cudaSuccess&&b==cudaSuccess&&c==cudaSuccess;
                        for(unsigned i=0;i<x.size()&&sampled;++i)
                            sampled=std::isfinite(x[i])&&std::isfinite(y[i]);
                    }
                }
                trace->add(p.type,p.rows,p.cols,unsigned(p.route),record.name.c_str(),
                    t->src[1]->name,t->name,executable,memo_enabled,sampled,x,y,
                    trace->tensor(t->src[1]),trace->tensor(t));
            }
            if(swap){
                trace->full_output.resize(p.rows);
                cuda_ok(cudaMemcpyAsync(trace->full_output.data(),t->data,ggml_nbytes(t),cudaMemcpyDeviceToHost,stream));
                cuda_ok(cudaStreamSynchronize(stream));
                for(float v:trace->full_output)require(std::isfinite(v),"nonfinite cognition output");
            }
            ++s.launched_;++record.backend_submitted;return 1;
        }catch(...){s.owner_.failure=std::current_exception();return -1;}
    }
    static bool backend_after_shadow(void* u,ggml_tensor* t,cudaStream_t stream)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            require(s.backend_shadow_&&s.pending_==t&&s.pending_record_&&stream==s.backend_stream_,
                "RAX backend shadow identity");
            auto& r=*s.pending_record_;
            std::vector<float> stock(r.plan.rows),native(r.plan.rows);
            cuda_ok(cudaMemcpyAsync(stock.data(),t->data,stock.size()*4,cudaMemcpyDeviceToHost,stream));
            cuda_ok(cudaMemcpyAsync(native.data(),s.shadow_,native.size()*4,cudaMemcpyDeviceToHost,stream));
            cuda_ok(cudaStreamSynchronize(stream));
            double err=0,norm=0,max_abs=0;
            std::size_t changed=0,first=stock.size();bool finite=true;
            for(std::size_t i=0;i<stock.size();++i){
                const bool same=std::memcmp(&stock[i],&native[i],sizeof(float))==0;
                if(!same){++changed;first=std::min(first,i);}
                finite=finite&&std::isfinite(stock[i])&&std::isfinite(native[i]);
                const double d=double(stock[i])-native[i];err+=d*d;norm+=double(stock[i])*stock[i];
                max_abs=std::max(max_abs,std::abs(d));
            }
            const double rel=finite?std::sqrt(err/std::max(norm,1e-30)):std::numeric_limits<double>::infinity();
            ++r.live_samples;++s.backend_shadow_samples_;
            if(finite&&!changed)++s.backend_shadow_exact_;
            std::cerr<<"rax_backend_shadow=yes tensor="<<r.name<<" node="<<t->name
                <<" type="<<r.plan.type<<" rows="<<r.plan.rows<<" cols="<<r.plan.cols
                <<" sample="<<r.live_samples<<" differing_values="<<changed<<" relative_l2="<<rel
                <<" max_abs="<<max_abs;
            if(first<stock.size())std::cerr<<" first_row="<<first<<" stock="<<stock[first]<<" native="<<native[first];
            std::cerr<<" stock_authoritative=yes"<<std::endl;
            s.pending_=nullptr;s.pending_record_=nullptr;
            return true;
        }catch(...){s.owner_.failure=std::current_exception();return false;}
    }
    bool candidate(ggml_backend_t b,const ggml_tensor* t,Plan& plan)const{
        if(!geometry(b,t,plan,mode_==4))return false;
        auto it=records_.find(t->src[0]->data);
        if(auditing_)return it==records_.end()||it->second.audited<3;
        return it!=records_.end()&&it->second.plan==plan&&qualified(it->second);
    }
    // Inputs are reused only inside one contiguous native graph window.
    // No activation cache survives a stock node, split or decode boundary.
    static bool overlaps(const void* a,std::size_t an,const void* b,std::size_t bn){
        const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
        return x<=y?y-x<an:x-y<bn;
    }
    void launch(ggml_backend_t b,ggml_tensor* t,const Plan& plan,float* dest,bool prepared=false){
        auto stream=roots_cuda_backend_compute_stream(b);
        require(stream,"RAX live ordered CUDA stream");
        auto submit=prepared?roots::rax2::runtime::submit_prepared:
            mode_==3?roots::rax2::runtime::submit_materialized:roots::rax2::runtime::submit;
        cuda_ok(submit(plan,0,t->src[0]->data,plan.weight_bytes,
            static_cast<const float*>(t->src[1]->data),ggml_nbytes(t->src[1]),dest,ggml_nbytes(t),
            work_,plan.workspace_bytes,reinterpret_cast<cudaStream_t>(stream)));
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* n,int count,ggml_tensor* const* in,int ni)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);return s.stock_.check(s.stock_.user,b,n,count,in,ni);
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            auto stock_count=s.stock_.window(s.stock_.user,b,n,count);
            if(stock_count<=0||stock_count>count)return stock_count;
            for(int i=0;i<stock_count;++i){
                roots::rax2::runtime::RoutedPlan rp{};
                if(s.routed_candidate(b,n[i],rp))return i?i:1;
                Plan p{};if(!s.candidate(b,n[i],p))continue;
                if(i)return i;
                if(s.auditing_||s.mode_!=3)return 1;
                int group=1;
                for(;group<stock_count;++group){Plan q{};if(!s.candidate(b,n[group],q))break;}
                return group;
            }
            return stock_count;
        }catch(...){s.owner_.failure=std::current_exception();return 0;}
    }
    static bool prepare(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);return s.stock_.prepare(s.stock_.user,b,n,count);
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            require(!s.pending_&&!s.routed_pending_,"RAX live pending stock audit");
            roots::rax2::runtime::RoutedPlan rp{};
            if(count==1&&s.routed_candidate(b,n[0],rp)){
                auto* t=n[0];auto& rec=s.routed_records_[t->src[0]->data];
                if(!rec.audit.audited){rec.plan=rp;rec.audit.plan=rp.matrix;rec.audit.name=t->src[0]->name;}
                if(rec.plan!=rp||rec.audit.name!=t->src[0]->name)return 0;
                auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
                require(stream,"routed audit stream");
                s.routed_launch(rp,t,s.routed_shadow_,stream);
                s.pending_=t;s.routed_pending_=&rec;
                return 0;
            }
            Plan p{};
            if(!s.auditing_&&s.mode_==3&&count>0&&s.candidate(b,n[0],p)){
                // Consecutive native nodes use the same backend stream.
                // Only immediately adjacent, identical source tensors can
                // share prepared activation codes. Reject output aliasing.
                const ggml_tensor* prior=nullptr;unsigned prior_cols=0;
                for(int i=0;i<count;++i){
                    auto* t=n[i];Plan q{};
                    require(s.candidate(b,t,q)&&s.owner_.match(t)==SIZE_MAX,"RAX grouped projection binding");
                    const auto* x=t->src[1];
                    const bool reuse=prior==x&&prior_cols==q.cols;
                    s.launch(b,t,q,static_cast<float*>(t->data),reuse);
                    ++s.launched_;s.prepared_reuses_+=reuse;
                    const bool alias=overlaps(x->data,ggml_nbytes(x),t->data,ggml_nbytes(t));
                    prior=alias?nullptr:x;prior_cols=q.cols;
                }
                ++s.groups_;return 1;
            }
            if(count!=1||!s.candidate(b,n[0],p)){
                if(!s.auditing_&&count==1&&geometry(b,n[0],p))++s.fallback_;
                return s.stock_.dispatch(s.stock_.user,b,n,count);
            }
            auto* t=n[0];
            require(s.owner_.match(t)==SIZE_MAX,"RAX may not replace RCT archive");
            if(s.auditing_){
                auto& rec=s.records_[t->src[0]->data];
                if(!rec.audited){rec.plan=p;rec.name=t->src[0]->name;}
                require(rec.plan==p&&rec.name==t->src[0]->name,"RAX audit weight identity");
                s.launch(b,t,p,s.shadow_);
                s.pending_=t;s.pending_record_=&rec;
                // Stock remains authoritative; compare before the next window.
                return 0;
            }
            if(s.mode_==2){++s.stock_windows_;return 0;}
            s.launch(b,t,p,static_cast<float*>(t->data));++s.launched_;++s.groups_;
            return 1;
        }catch(...){s.owner_.failure=std::current_exception();return -1;}
    }
    static bool after_stock(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicRaxLive*>(u);
        try{
            if(s.routed_pending_){
                require(count==1&&n[0]==s.pending_,"routed audit output identity");
                ggml_backend_synchronize(b);
                auto& rec=*s.routed_pending_;auto& r=rec.audit;
                std::vector<float> a(rec.plan.output_bytes/4),v(a.size());
                std::vector<std::uint32_t> status(rec.plan.slots);
                ggml_backend_tensor_get(n[0],a.data(),0,rec.plan.output_bytes);
                cuda_ok(cudaMemcpy(v.data(),s.routed_shadow_,rec.plan.output_bytes,cudaMemcpyDeviceToHost));
                cuda_ok(cudaMemcpy(status.data(),s.routed_status_,rec.plan.status_bytes,cudaMemcpyDeviceToHost));
                bool finite=true;double err=0,norm=0;
                for(auto x:status)finite=finite&&x==0;
                for(std::size_t i=0;i<a.size();++i){
                    finite=finite&&std::isfinite(a[i])&&std::isfinite(v[i]);
                    const double d=double(a[i])-v[i];err+=d*d;norm+=double(a[i])*a[i];
                }
                const bool exact=finite&&!std::memcmp(a.data(),v.data(),rec.plan.output_bytes);
                ++r.audited;++s.routed_audited_;if(exact){++r.exact;++s.routed_exact_;}
                r.max_rel=finite?std::max(r.max_rel,std::sqrt(err/std::max(norm,1e-30))):std::numeric_limits<double>::infinity();
                s.pending_=nullptr;s.routed_pending_=nullptr;
            }else if(s.pending_){
                require(count==1&&n[0]==s.pending_&&s.pending_record_,"RAX audit output identity");
                ggml_backend_synchronize(b);
                auto& r=*s.pending_record_;
                std::vector<float> a(r.plan.rows),v(r.plan.rows);
                ggml_backend_tensor_get(n[0],a.data(),0,a.size()*4);
                cuda_ok(cudaMemcpy(v.data(),s.shadow_,v.size()*4,cudaMemcpyDeviceToHost));
                double err=0,norm=0;bool finite=true;
                for(std::size_t i=0;i<a.size();++i){
                    if(!std::isfinite(a[i])||!std::isfinite(v[i])){finite=false;break;}
                    double d=double(a[i])-v[i];err+=d*d;norm+=double(a[i])*a[i];
                }
                const bool exact=finite&&!std::memcmp(a.data(),v.data(),a.size()*4);
                ++r.audited;++s.audited_;if(exact){++r.exact;++s.exact_;}
                r.max_rel=finite?std::max(r.max_rel,std::sqrt(err/std::max(norm,1e-30))):std::numeric_limits<double>::infinity();
                s.pending_=nullptr;s.pending_record_=nullptr;
            }
            return !s.stock_.after_stock||s.stock_.after_stock(s.stock_.user,b,n,count);
        }catch(...){s.owner_.failure=std::current_exception();return false;}
    }
public:
    explicit BasicRaxLive(Owner& owner,unsigned mode=1,std::string filter="all",bool routed=false):routed_enabled_(routed&&mode==4),owner_(owner),stock_(owner.hook),mode_(mode),backend_filter_(std::move(filter)){
        require(backend_filter_=="all"||backend_filter_=="attn"||backend_filter_=="ffn"||backend_filter_=="q4"||backend_filter_=="q5"||backend_filter_=="q6","RAX backend filter");
        require(mode==4||backend_filter_=="all","RAX filter requires backend mode 4");
        require(mode>=1&&mode<=4,"RAX live mode");
        require(stock_.ordered_only,"RAX requires ordered live graph");
        try{
            cuda_ok(cudaSetDevice(0));cuda_ok(cudaMalloc(&work_,work_bytes_));
            cuda_ok(cudaMalloc(reinterpret_cast<void**>(&shadow_),shadow_bytes_));
            if(routed_enabled_){
                cuda_ok(cudaMalloc(&routed_work_,routed_work_bytes_));
                cuda_ok(cudaMalloc(reinterpret_cast<void**>(&routed_shadow_),routed_shadow_bytes_));
                cuda_ok(cudaMalloc(reinterpret_cast<void**>(&routed_status_),1024*sizeof(std::uint32_t)));
            }
        }catch(...){if(work_)cudaFree(work_);if(shadow_)cudaFree(shadow_);
            if(routed_work_)cudaFree(routed_work_);if(routed_shadow_)cudaFree(routed_shadow_);if(routed_status_)cudaFree(routed_status_);throw;}
        owner_.hook={this,check,window,prepare,dispatch,true,after_stock};
    }
    ~BasicRaxLive(){
        if(backend_active_)roots_rax_backend_set(previous_backend_);
        owner_.hook=stock_;
        if(work_||shadow_){cudaSetDevice(0);cudaDeviceSynchronize();}
        clear_sparse();
        if(work_)cudaFree(work_);if(shadow_)cudaFree(shadow_);
        if(routed_work_)cudaFree(routed_work_);if(routed_shadow_)cudaFree(routed_shadow_);if(routed_status_)cudaFree(routed_status_);
    }
    BasicRaxLive(const BasicRaxLive&)=delete;BasicRaxLive& operator=(const BasicRaxLive&)=delete;
    void finish_audit(bool verbose=true){
        require(auditing_&&!pending_&&(audited_||routed_audited_),"RAX live audit coverage");
        std::size_t accepted=0;double rel=0;
        for(const auto& pair:records_){
            const auto& r=pair.second;const bool pass=qualified(r);
            accepted+=pass;rel=std::max(rel,r.max_rel);
            if(verbose)std::cerr<<"rax_live_tensor_audit=yes tensor="<<r.name<<" samples="<<r.audited
                <<" bitwise_samples="<<r.exact<<" relative_l2_max="<<r.max_rel<<" selected="<<(pass?"rax":"stock")<<"\n";
        }
        std::cerr<<"rax_live_audit=yes matrices="<<records_.size()<<" accepted="<<accepted
            <<" comparisons="<<audited_<<" exact="<<exact_<<" relative_l2_max="<<rel
            <<" numerical_policy="<<(mode_==4?"relative_l2_and_token_parity":"bitwise")
            <<" relative_l2_limit="<<(mode_==4?backend_rel_limit_:0.0)
            <<" stock_authoritative=yes prefill_unchanged=yes\n";
        if(routed_enabled_){
            std::size_t accepted=0;
            for(const auto& kv:routed_records_){const auto& r=kv.second.audit;accepted+=r.exact==3;
                if(verbose)std::cerr<<"rax_routed_tensor_audit=yes tensor="<<r.name<<" samples="<<r.audited
                    <<" exact="<<r.exact<<" relative_l2="<<r.max_rel<<std::endl;}
            std::cerr<<"rax_routed_audit=yes matrices="<<routed_records_.size()<<" accepted="<<accepted
                <<" comparisons="<<routed_audited_<<" exact="<<routed_exact_<<" stock_authoritative=yes"<<std::endl;
        }
        std::cerr<<"rax_live_mode="<<mode_<<" grouped="<<(mode_==3?"yes":"no")
            <<" stock_control="<<(mode_==2?"yes":"no")<<"\n";
        auditing_=false;
        if(mode_==4)owner_.hook=stock_; // restore original graph windows
    }
    // Caller must destroy all previous CUDA graphs before changing a profile.
    void set_admission_profile(roots::rax2::fixed_admission::Profile profile){
        require(mode_==4&&!auditing_&&!backend_stream_,"RAX admission profile requires fresh context");
        admission_profile_=profile;
    }
    std::size_t admission_count()const{
        std::size_t count=0;
        for(const auto& kv:records_)if(qualified(kv.second)&&filter_accepts(backend_filter_,kv.second)&&profile_accepts(kv.second))++count;
        for(const auto& kv:routed_records_)if(kv.second.audit.exact==3&&filter_accepts(backend_filter_,kv.second.audit)&&profile_accepts(kv.second.audit))++count;
        return count;
    }
    void set_backend_shadow(bool enabled){
        require(mode_==4&&!auditing_&&!pending_&&!backend_stream_,"RAX backend shadow requires fresh context");
        backend_shadow_=enabled;
    }
    std::uint64_t backend_shadow_samples()const{return backend_shadow_samples_;}
    std::uint64_t backend_shadow_exact()const{return backend_shadow_exact_;}
    void activate_backend(bool prefer_reuse=false){
        require(mode_==4&&!auditing_&&!backend_active_,"RAX backend activation state");
        const char* reuse=std::getenv("ROOTS_RAX_FIXED_PREPARED_REUSE");
        const char* pairs=std::getenv("ROOTS_RAX_FIXED_NATIVE_PAIRS");
        const char* glu=std::getenv("ROOTS_RAX_FIXED_FUSED_GLU");
        backend_glu_=glu&&std::string_view(glu)=="1";
        const auto* qkv=std::getenv("ROOTS_RAX_FUSED_QKV");
        backend_qkv_=!qkv||std::string_view(qkv)!="0";
        backend_pairs_=backend_glu_||(pairs?std::string_view(pairs)=="1":prefer_reuse);
        backend_reuse_=backend_pairs_||(reuse?std::string_view(reuse)=="1":prefer_reuse);
        previous_backend_=roots_rax_backend_set(&backend_hook_);
        backend_active_=true;
    }
    // The pager supplies immutable mapped host weights or a published
    // resident address. Only admitted projections may bypass residency.
    bool mapped_eligible(ggml_backend_buffer_type_t buft,const ggml_tensor* t)const{
        Plan p{};
        if(mode_!=4||auditing_||!backend_active_||!geometry_owned(buft,t,p,true))return false;
        auto it=records_.find(t->src[0]->data);
        return it!=records_.end()&&it->second.plan==p&&qualified(it->second)&&
            it->second.name==t->src[0]->name&&filter_accepts(backend_filter_,it->second)&&profile_accepts(it->second)&&
            owner_.match(t)==SIZE_MAX&&
            !overlaps(t->src[1]->data,ggml_nbytes(t->src[1]),t->data,ggml_nbytes(t));
    }
    int mapped_dispatch(ggml_backend_t b,ggml_tensor* t,const void* weights,const void* host_weights=nullptr)noexcept{
        try{
            auto dev=ggml_backend_get_device(b);
            require(dev&&weights&&mapped_eligible(ggml_backend_dev_buffer_type(dev),t),"RCT direct projection contract changed");
            auto& record=records_.at(t->src[0]->data);const auto& p=record.plan;
            auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
            require(stream,"RCT direct projection stream");
            auto* x=static_cast<const float*>(t->src[1]->data);auto* y=static_cast<float*>(t->data);
            observe_delta(record,x,stream);
            const auto sparse=sparse_.find(t->src[0]->data);
            const auto memo_view=record.local_memo.records?record.local_memo:memo_;
            const bool memo_enabled=record.memo_id&&memo_stream_&&memo_view.eligible(p.cols,p.rows)&&
                (!*memo_stream_||*memo_stream_==stream);
            if(!hybrid_percent_&&sparse!=sparse_.end()){
                if(memo_enabled)*memo_stream_=stream;
                cuda_ok(roots::rax2::runtime::submit_sparse_q6(p,weights,p.weight_bytes,x,ggml_nbytes(t->src[1]),
                    y,ggml_nbytes(t),work_,p.workspace_bytes,sparse->second.data,sparse->second.bytes,stream,
                    memo_enabled?memo_view:roots::rax2::generic_memo::View{},memo_enabled?record.memo_id:0));
            }else if(hybrid_percent_&&roots::rax2::hybrid::project(p,weights,host_weights,x,y,work_,p.workspace_bytes,stream,hybrid_percent_)){
                ++hybrid_calls_;hybrid_cpu_rows_+=roots::rax2::hybrid::cpu_rows(p.rows,hybrid_percent_);
            }else if(memo_enabled){
                *memo_stream_=stream;
                cuda_ok(roots::rax2::runtime::submit_memo(p,weights,p.weight_bytes,x,ggml_nbytes(t->src[1]),
                    y,ggml_nbytes(t),work_,p.workspace_bytes,stream,memo_view,record.memo_id));
            }else cuda_ok(roots::rax2::runtime::submit(p,0,weights,p.weight_bytes,x,ggml_nbytes(t->src[1]),
                    y,ggml_nbytes(t),work_,p.workspace_bytes,stream));
            ++launched_;++record.backend_seen;++record.backend_submitted;return 1;
        }catch(...){owner_.failure=std::current_exception();return -1;}
    }
    void set_delta_tracker(roots::rax2::projection_delta::Tracker* tracker){delta_tracker_=tracker;}
    // Called only after retiring graphs, and before creating the next context.
    // Smaller matrices first, deterministic tensor-name tie breaker.
    void clear_sparse()noexcept{
        for(auto& item:sparse_)if(item.second.data)(void)cudaFree(item.second.data);
        sparse_.clear();sparse_bytes_=0;
    }
    std::size_t prepare_sparse(std::size_t budget){
        require(!backend_stream_&&!pending_&&!pending_glu_,"sparse cache needs retired context");
        clear_sparse();
        using Candidate=std::pair<const void*,const Record*>;
        std::vector<Candidate> candidates;
        for(const auto& item:records_){
            const auto& r=item.second;
            if(r.exact==3&&qualified(r)&&profile_accepts(r)&&filter_accepts(backend_filter_,r)&&
                roots::rax2::runtime::sparse_q6_cache_bytes(r.plan))candidates.emplace_back(item.first,&r);
        }
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){
            if(a.second->plan.weight_bytes!=b.second->plan.weight_bytes)return a.second->plan.weight_bytes<b.second->plan.weight_bytes;
            return a.second->name<b.second->name;
        });
        for(const auto& item:candidates){
            const auto n=roots::rax2::runtime::sparse_q6_cache_bytes(item.second->plan);
            if(n>budget-sparse_bytes_)continue;
            auto [where,inserted]=sparse_.emplace(item.first,SparseEntry{});
            if(!inserted)continue;
            auto& slot=where->second;
            if(cudaMalloc(&slot.data,n)!=cudaSuccess){(void)cudaGetLastError();sparse_.erase(where);break;}
            if(cudaMemset(slot.data,0,n)!=cudaSuccess){(void)cudaFree(slot.data);(void)cudaGetLastError();sparse_.erase(where);break;}
            slot.bytes=n;sparse_bytes_+=n;
        }
        if(!sparse_.empty())cuda_ok(cudaDeviceSynchronize());
        return sparse_.size();
    }
    std::size_t sparse_bytes()const noexcept{return sparse_bytes_;}
    std::size_t sparse_matrices()const noexcept{return sparse_.size();}
    roots::rax2::runtime::SparseQ6Stats sparse_stats()const{
        roots::rax2::runtime::SparseQ6Stats out{};
        for(const auto& item:sparse_){
            roots::rax2::runtime::SparseQ6Stats sample{};
            cuda_ok(cudaMemcpy(&sample,item.second.data,sizeof(sample),cudaMemcpyDeviceToHost));
            out.changed+=sample.changed;out.reused+=sample.reused;out.exceptional+=sample.exceptional;
            out.delta_words+=sample.delta_words;out.reused_words+=sample.reused_words;out.recomputed_words+=sample.recomputed_words;
        }
        return out;
    }
    void set_hybrid_percent(unsigned percent){hybrid_percent_=percent;}
    unsigned hybrid_percent()const{return hybrid_percent_;}
    std::uint64_t hybrid_calls()const{return hybrid_calls_;}
    std::uint64_t hybrid_cpu_rows()const{return hybrid_cpu_rows_;}
    std::size_t memo_stride()const{
        std::size_t stride=0;
        if(mode_==4&&!auditing_)for(const auto& kv:records_){
            const auto& r=kv.second;
            if(qualified(r)&&filter_accepts(backend_filter_,r)&&profile_accepts(r))
                stride=std::max(stride,roots::rax2::generic_memo::extent(r.plan.cols,r.plan.rows));
        }
        return stride;
    }
    std::map<std::string,std::size_t> memo_tensor_extents(bool large_records=false)const{
        std::map<std::string,std::size_t> out;
        if(mode_==4&&!auditing_)for(const auto& kv:records_){
            const auto& r=kv.second;
            if(qualified(r)&&filter_accepts(backend_filter_,r)&&profile_accepts(r)){
                const auto n=roots::rax2::generic_memo::extent(r.plan.cols,r.plan.rows,
                    large_records?roots::rax2::generic_memo::max_partition_record_words:
                    roots::rax2::generic_memo::max_record_words);
                if(n)out.emplace(r.name,n);
            }
        }
        return out;
    }
    void attach_tensor_memo(const std::map<std::string,roots::rax2::generic_memo::View>& views,cudaStream_t* stream,
        const std::map<std::string,unsigned>& identities){
        memo_={};memo_stream_=stream;
        for(auto& kv:records_){
            auto& rec=kv.second;const auto i=identities.find(rec.name);const auto v=views.find(rec.name);
            rec.local_memo=v==views.end()?roots::rax2::generic_memo::View{}:v->second;
            rec.memo_id=i==identities.end()||v==views.end()?0:i->second;
        }
    }
    void attach_memo(roots::rax2::generic_memo::View view,cudaStream_t* stream,
        const std::map<std::string,unsigned>& identities){
        memo_=view;memo_stream_=stream;
        for(auto& kv:records_){
            auto& r=kv.second;auto i=identities.find(r.name);
            r.local_memo={};r.memo_id=i==identities.end()?0:i->second;
        }
    }
    void detach_memo(){memo_={};memo_stream_=nullptr;for(auto& kv:records_)kv.second.local_memo={};}
    // Caller has retired and destroyed the previous context/graphs.
    void reset_backend_stream(){backend_stream_=nullptr;if(memo_stream_)*memo_stream_=nullptr;previous_prepared_={};current_prepared_={};prepared_node_=nullptr;}
    bool backend_pairs_enabled()const{return backend_pairs_;}
    bool backend_glu_enabled()const{return backend_glu_;}
    void disable_backend_pairs(){
        require(!backend_stream_&&!pending_&&!pending_glu_,"pair fallback requires fresh context");
        backend_pairs_=false;backend_glu_=false;backend_glu_audit_=false;
    }
    void set_backend_glu_audit(bool enabled){
        require(mode_==4&&backend_active_&&!backend_stream_&&!pending_glu_,"GLU oracle requires fresh context");
        backend_glu_audit_=enabled;
    }
    void disable_backend_glu(){
        require(!backend_stream_&&!pending_glu_,"GLU fallback requires fresh context");
        backend_glu_=false;backend_glu_audit_=false;
    }
    std::size_t backend_glu_qualified()const{
        std::size_t n=0;
        for(const auto& kv:glu_audits_)n+=!kv.second.rejected&&kv.second.samples==glu_stock_samples_;
        return n;
    }
    std::size_t backend_glu_rejected()const{
        std::size_t n=0;for(const auto& kv:glu_audits_)n+=kv.second.rejected;return n;
    }
    // Retired graph/profile only. Audit evidence remains immutable.
    void reset_backend_coverage(){
        require(!backend_stream_&&!pending_&&!pending_glu_,"coverage reset requires fresh context");
        for(auto& kv:records_)kv.second.backend_seen=kv.second.backend_submitted=0;
        for(auto& kv:routed_records_)kv.second.audit.backend_seen=kv.second.audit.backend_submitted=0;
        launched_=routed_submissions_=backend_prepared_reuses_=backend_pair_claims_=backend_glu_groups_=0;
        backend_geometry_rejected_=backend_unqualified_=backend_filtered_=backend_stream_rejected_=0;
        geometry_reasons_.fill(0);ffn_geometry_reasons_.fill(0);
        rejected_batch_sizes_.fill(0);rejected_ffn_batch_sizes_.fill(0);
    }
    std::uint64_t backend_prepared_reuses()const{return backend_prepared_reuses_;}
    std::uint64_t backend_pair_claims()const{return backend_pair_claims_;}
    std::uint64_t backend_glu_groups()const{return backend_glu_groups_;}
    std::uint64_t routed_submissions()const{return routed_submissions_;}
    std::size_t backend_used_matrices()const{
        std::size_t count=0;
        for(const auto& kv:records_)count+=kv.second.backend_submitted!=0;
        for(const auto& kv:routed_records_)count+=kv.second.audit.backend_submitted!=0;
        return count;
    }
    void report_backend()const{
        require(mode_==4&&backend_active_,"RAX coverage report state");
        std::uint64_t qualified_count=0,seen=0,used=0,bytes=0,attn=0,ffn=0,q4=0,q5=0,q6=0,q8=0,q5_0=0,submissions=0;
        for(const auto& kv:records_){
            const auto& r=kv.second;
            if(!qualified(r))continue;
            ++qualified_count;seen+=r.backend_seen!=0;
            if(r.backend_submitted){
                ++used;bytes+=r.plan.weight_bytes;submissions+=r.backend_submitted;
                attn+=filter_accepts("attn",r);ffn+=filter_accepts("ffn",r);
                q4+=filter_accepts("q4",r);q5+=filter_accepts("q5",r);q6+=filter_accepts("q6",r);q8+=r.plan.type==GGML_TYPE_Q8_0;q5_0+=r.plan.type==GGML_TYPE_Q5_0;
            }
            std::cerr<<"rax_backend_tensor=yes tensor="<<r.name<<" type="<<r.plan.type
                <<" rows="<<r.plan.rows<<" cols="<<r.plan.cols<<" weight_bytes="<<r.plan.weight_bytes
                <<" eligible_host_visits="<<r.backend_seen<<" host_submissions="<<r.backend_submitted
                <<" route="<<(r.backend_submitted?"rax":r.backend_seen?"stock":"not_observed")<<"\n";
        }
        for(unsigned i=1;i<unsigned(GeometryReason::count);++i)if(geometry_reasons_[i])
            std::cerr<<"rax_geometry_rejection=yes reason="<<geometry_reason_names[i]
                <<" host_visits="<<geometry_reasons_[i]<<" ffn_host_visits="<<ffn_geometry_reasons_[i]<<"\n";
        for(unsigned i=0;i<rejected_batch_sizes_.size();++i)if(rejected_batch_sizes_[i])
            std::cerr<<"rax_batch_fallback=yes tokens="<<(i==0?"higher_dimensions":i==129?"over_128":std::to_string(i))
                <<" host_visits="<<rejected_batch_sizes_[i]<<" ffn_host_visits="<<rejected_ffn_batch_sizes_[i]
                <<" route=stock count_scope=host_only\n";
        std::cerr<<"rax_projection_groups=yes prepared_reuse_enabled="<<(backend_reuse_?"yes":"no")
            <<" native_pairs_enabled="<<(backend_pairs_?"yes":"no")
            <<" fused_glu_enabled="<<(backend_glu_?"yes":"no")
            <<" prepared_reuses="<<backend_prepared_reuses_<<" pair_claims="<<backend_pair_claims_
            <<" glu_groups="<<backend_glu_groups_<<" fused_qkv_enabled="<<(backend_qkv_?"yes":"no")
            <<" qkv_groups="<<backend_qkv_groups_<<" count_scope=host_only_excludes_graph_replay\n";
        require(submissions+routed_submissions_==launched_,"RAX backend coverage submission accounting");
        std::cerr<<"rax_backend_coverage=yes filter="<<backend_filter_<<" qualified_matrices="<<qualified_count
            <<" observed_matrices="<<seen<<" submitted_matrices="<<used<<" distinct_weight_bytes="<<bytes
            <<" attn_matrices="<<attn<<" ffn_matrices="<<ffn<<" q4_matrices="<<q4<<" q5_matrices="<<q5<<" q6_matrices="<<q6<<" q8_matrices="<<q8<<" q5_0_matrices="<<q5_0
            <<" host_submissions="<<submissions<<" geometry_rejected="<<backend_geometry_rejected_
            <<" unqualified="<<backend_unqualified_<<" filtered="<<backend_filtered_
            <<" stream_rejected="<<backend_stream_rejected_<<" count_scope=host_only_excludes_graph_replay\n";
    }
    bool has_audit()const{return audited_!=0||routed_audited_!=0;}
    std::uint64_t launches()const{return launched_;}
    std::uint64_t fallbacks()const{return fallback_;}
    std::uint64_t prepared_reuses()const{return prepared_reuses_;}
    std::uint64_t groups()const{return groups_;}
    std::uint64_t stock_windows()const{return stock_windows_;}
};
// RCT workers and memoization must refer to the existing execution owner.
using Whole=::Whole;
using RaxLive=BasicRaxLive<Whole>;
}
