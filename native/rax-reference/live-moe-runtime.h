// Shared native model loading and execution API (probe and retained host).
// Experimental shared-budget omitted-weight paging. No changes to the
// qualified RAX CUDA library. All work retires before releasing leases.
#pragma once
#include "live-runtime-common.h"
#include "../roots-llama/roots-kv-vmm.h"
#include "../roots-llama/roots-rax-backend-hook.h"
#include "fixture-source.h"
#include "../roots-llama/roots-model-byte-source.h"
#include "residency-policy.h"
#include "adaptive-backfill.h"
#include "ready-groups.h"
#include "ready-rcp.h"
#include "operation-memo-layout.h"
#include "hierarchical-memo.h"
#include "persistent-memo.h"
#include "cognition-trace.h"
#include "cognition-topology.h"
#include "cognition-bridge.h"
#include "../memory-fabric/native-cuda-provider.h"
#include "gguf.h"
#include "../roots-llama/model-topology.h"
#include "model-adapter.h"
#include "connectors/routed-expert-connector.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <optional>
#include <cstdlib>

namespace rax_page {
namespace mem=roots::memory;
using Source=roots::rax2::fixture::Source;
struct Spec{
    std::string name;
    std::uint64_t offset{},file_bytes{},expert_bytes{},weight_bytes{};
    unsigned type{},rows{},cols{},experts{};
    rt::RoutedPlan ready_plan{};
};
static Spec inspect(const gguf_context* meta,std::uint64_t file_bytes,const char* tensor,bool extended=false){
    Spec s;s.name=tensor;s.file_bytes=file_bytes;
    const auto role=roots::rax2::routed_inventory::role(s.name);
    need(extended?role!=roots::rax2::routed_inventory::Role::other:
        roots::rax2::routed_connector::projection_name(s.name),"select a routed projection");
    auto i=gguf_find_tensor(meta,tensor);need(i>=0,"selected tensor not in GGUF");
    const auto* ne=gguf_get_tensor_ne(meta,i);
    s.type=unsigned(gguf_get_tensor_type(meta,i));
    // Every selected geometry is separately qualified against the stock CUDA kernel.
    need(roots::rax2::routed_connector::accepts(meta,i,extended),
        "unsupported routed gate/up tensor geometry or quantization");
    s.cols=unsigned(ne[0]);s.rows=unsigned(ne[1]);s.experts=unsigned(ne[2]);
    rt::RoutedPlan p;
    const auto slots=roots::rax2::routed_connector::route_slots(meta);
    need(rt::prepare_routed(p,s.type,s.rows,s.cols,s.experts,slots,
        roots::rax2::routed_inventory::vectors(role,slots),rt::routed_quant_route(s.type)),"catalog plan");
    need(p.workspace_bytes&&p.output_bytes&&p.status_bytes,"routed catalog workspace extent");
    s.expert_bytes=p.matrix.expert_bytes;s.weight_bytes=p.matrix.weight_bytes;s.ready_plan=p;
    auto base=gguf_get_data_offset(meta),off=gguf_get_tensor_offset(meta,i);
    need(base<=s.file_bytes&&off<=s.file_bytes-base,"GGUF offset");
    s.offset=base+off;
    need(s.weight_bytes==gguf_get_tensor_size(meta,i),"GGUF extent mismatch");
    mem::check_range(s.file_bytes,s.offset,s.weight_bytes);
    return s;
}
struct Catalog {
    std::vector<Spec> specs;
    std::uint64_t file_bytes{},weight_bytes{},budget=64ull*1024*1024;
    bool warm_ram=false,mapped=false,async_promotions=false,workers=false,auto_budget=false,adaptive_backfill=false,ready_memo=false,elastic=false,compact=false;
    bool elastic_workers=false,heterogeneous=false;
    bool dense=false;
    bool routed_resident=false;
    bool fixed_resident()const noexcept{return dense||routed_resident;}
    const char* model_route()const noexcept{return routed_resident?"routed_resident":dense?"dense":"paged_routed";}
    std::vector<std::uint64_t> dense_layer_bytes;
    std::uint64_t dense_output_bytes=0,dense_kv_token_bytes=0;
    unsigned reference_layers=0,operation_memo_slots=0,operation_memo_target_slots=0;
    unsigned routed_prefill_width=1;
    bool operation_memo_pressure_limited=false;
    std::uint64_t operation_memo_bytes=0,partial_memo_budget=0;
    unsigned experts()const noexcept{return specs.empty()?0:specs.front().experts;}
    unsigned active_experts()const noexcept{return specs.empty()?0:specs.front().ready_plan.slots;}
    std::size_t workspace_bytes()const noexcept{
        std::size_t bytes=0;for(const auto& s:specs)bytes=std::max(bytes,s.ready_plan.workspace_bytes);return bytes;
    }
    std::uint64_t pool_slot_bytes()const noexcept{
        std::uint64_t bytes=0;for(const auto& s:specs)bytes=std::max(bytes,s.expert_bytes);return bytes;
    }
    // The residency planner takes a slot-aligned byte ceiling. Raw
    // tensor bytes are not divisible by the largest slot for mixed catalogs.
    std::uint64_t pool_budget_bytes()const noexcept{
        const auto one=pool_slot_bytes();
        return one?weight_bytes/one*one:0;
    }
    std::size_t memo_record_words()const noexcept{
        std::size_t words=0;
        for(const auto& s:specs){
            const auto& p=s.ready_plan;
            const auto n=roots::rax2::operation_memo::record_words(p.input_bytes/4,p.id_bytes/4,p.output_bytes/4);
            if(!n)return 0;words=std::max(words,n);
        }
        return words;
    }
    std::uint64_t mapped_overhead()const{
        if(specs.empty())return 0;
        // Account for two device address tables, the token audit,
        // and optional materialized weights before admitting the pool.
        const auto entries=std::uint64_t(specs.size())*experts();
        const auto packet=2ull*active_experts()+3;
        need(entries<=UINT64_MAX/(2*sizeof(rt::ExpertRegion))&&
             specs.size()<=UINT64_MAX/packet/sizeof(std::uint32_t),
             "routed device metadata extent");
        auto bytes=roots::rax2::policy::add_saturated(entries*2*sizeof(rt::ExpertRegion),
            std::uint64_t(specs.size())*packet*sizeof(std::uint32_t)*routed_prefill_width);
        bytes=roots::rax2::policy::add_saturated(bytes,workspace_bytes());
        bytes=roots::rax2::policy::add_saturated(bytes,partial_memo_budget);
        // GPU-local retention score and exact-record fingerprint per slot.
        bytes=roots::rax2::policy::add_saturated(bytes,std::uint64_t(operation_memo_slots)*specs.size()*8);
        if(compact){
            bytes=roots::rax2::policy::add_saturated(bytes,std::uint64_t(experts())*sizeof(rt::ExpertRegion));
            bytes=roots::rax2::policy::add_saturated(bytes,std::uint64_t(active_experts())*specs.front().expert_bytes);
        }
        return bytes;
    }
    const char* packed_format()const noexcept{return specs.empty()?"none":heterogeneous?"mixed_routed":
        specs.front().type==GGML_TYPE_Q4_K?"Q4_K":"Q5_K";}
    const Spec* find(const ggml_tensor* w)const{
        if(!w)return nullptr;
        const std::string_view name=ggml_get_name(w);
        for(const auto& s:specs)if(s.name==name)return &s;
        return nullptr;
    }
};
static unsigned decimal(std::string_view v,unsigned lo,unsigned hi){
    need(!v.empty()&&v.size()<=10,"page selection numeric field");
    std::uint64_t n=0;
    for(char ch:v){
        need(ch>='0'&&ch<='9',"page selection requires decimal digits");
        n=n*10+unsigned(ch-'0');need(n<=hi,"page selection numeric bounds");
    }
    need(n>=lo,"page selection numeric bounds");return unsigned(n);
}
static Catalog inspect_catalog(const char* path,std::string_view text,unsigned gpu_layers=0,bool allow_dense=false){
    Catalog out;
    if(text.ends_with("+elastic+workers")||text.ends_with("+workers+elastic")){
        out.elastic_workers=true;out.elastic=true;out.ready_memo=true;out.adaptive_backfill=true;out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;
        text.remove_suffix(16);
    }
    else if(text.ends_with("+compact")){out.compact=true;out.elastic=true;out.ready_memo=true;out.adaptive_backfill=true;out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(8);}
    else if(text.ends_with("+elastic")){out.elastic=true;out.ready_memo=true;out.adaptive_backfill=true;out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(8);}
    else if(text.ends_with("+ready")){out.ready_memo=true;out.adaptive_backfill=true;out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(6);}
    else if(text.ends_with("+adaptive")){out.adaptive_backfill=true;out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(9);}
    else if(text.ends_with("+workers")){out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(8);}
    else if(text.ends_with("+async")){out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(6);}
    else if(text.ends_with("+mapped")){out.mapped=true;out.warm_ram=true;text.remove_suffix(7);}
    else if(text.ends_with("+warm")){out.warm_ram=true;text.remove_suffix(5);}
    const auto tilde=text.find('~');
    if(tilde!=std::string_view::npos){
        need(out.workers,"separate reference placement requires +workers");
        out.reference_layers=decimal(text.substr(tilde+1),1,unsigned(INT32_MAX));text=text.substr(0,tilde);
    }
    const auto at=text.find('@');
    auto selector=text.substr(0,at);
    if(at!=std::string_view::npos){
        const auto cap=text.substr(at+1);
        if(cap=="auto"){out.auto_budget=true;out.budget=UINT64_MAX;}
        else out.budget=std::uint64_t(decimal(cap,1,65536))*1024*1024;
    }
    need(!out.auto_budget||out.workers,"@auto requires +workers");
    std::vector<std::string> names;
    std::optional<std::pair<unsigned,unsigned>> explicit_range;
    if(selector=="gpu"||selector=="resident"){
        need(out.workers&&gpu_layers&&at!=std::string_view::npos,"gpu selector requires GPU placement and worker budget");
        need(selector!="resident"||allow_dense,"resident selector requires the model API");
    }else if(selector.starts_with("blk.")){
        const auto dot=selector.find('.',4);
        need(dot!=std::string_view::npos&&roots::rax2::routed_connector::projection_name(selector),"select exact routed gate/up tensor");
        auto layer=decimal(selector.substr(4,dot-4),0,unsigned(INT32_MAX-1));
        names.push_back("blk."+std::to_string(layer)+std::string(selector.substr(dot)));
        need(names.back()==selector,"noncanonical tensor name");
    }else{
        auto dash=selector.find('-');
        need(dash!=std::string_view::npos&&at!=std::string_view::npos,"use tensor-name or FIRST-LAST@GPU_MiB|auto[~REFERENCE_LAYERS][+warm|+mapped|+async|+workers|+adaptive|+ready|+elastic|+elastic+workers|+compact]");
        auto first=decimal(selector.substr(0,dash),0,unsigned(INT32_MAX-1)),
             last=decimal(selector.substr(dash+1),0,unsigned(INT32_MAX-1));
        need(first<=last,"page layer range bounds");
        explicit_range=std::make_pair(first,last);
    }
    out.file_bytes=roots::model_bytes::logical_size(path);
    ggml_context* raw_tensors=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
        roots::model_bytes::metadata(path,gguf_init_params{true,allow_dense?&raw_tensors:nullptr}),gguf_free);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(raw_tensors,ggml_free);
    need(bool(meta),"open GGUF metadata");
    if(explicit_range){
        const auto structure=roots::model::describe(meta.get());
        const auto [first,last]=*explicit_range;
        need(last<structure.blocks&&std::uint64_t(last)-first+1<=std::uint64_t(gguf_get_n_tensors(meta.get())),
            "explicit projection range exceeds model metadata");
        for(auto i=first;i<=last;++i)names.push_back(roots::rax2::routed_connector::gate_up_name(i));
    }
    if(selector=="gpu"||selector=="resident"){
        // Match the pinned llama suffix placement: select all supported
        // gate/up expert tensors within the requested GPU layer suffix.
        // Actual CUDA graph ownership is still checked by Hook.
        const auto structure=roots::model::describe(meta.get());
        need(!structure.architecture.empty(),"GGUF architecture");
        const auto layers=structure.blocks;
        need(layers&&layers<unsigned(INT32_MAX)&&std::uint64_t(layers)<=std::uint64_t(gguf_get_n_tensors(meta.get())),
            "GGUF layer count exceeds model tensor directory or loader index extent");
        const auto first=layers-std::min(layers,gpu_layers);
        // Group compatible tensors before omitting anything. A mapped pool has
        // uniform slot and operation-memo strides; other groups stay resident.
        // Preserve graph order (up before gate for separate projections).
        using Geometry=std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned,unsigned>;
        std::map<Geometry,std::vector<Spec>> groups;
        const auto* mixed_setting=std::getenv("ROOTS_RAX_HETEROGENEOUS_PAGING");
        const bool force_mixed=mixed_setting&&std::string_view(mixed_setting)=="1";
        const auto* verify=std::getenv("ROOTS_RAX_VERIFY_STARTUP");
        const auto* explicit_archive=std::getenv("ROOTS_RAX_PERSIST_ARCHIVE");
        const auto* reuse_archive=std::getenv("ROOTS_RAX_REUSE_ARCHIVE");
        const bool extended=selector=="gpu"&&out.elastic_workers&&!out.compact&&allow_dense&&
            !(mixed_setting&&std::string_view(mixed_setting)=="0")&&
            !(verify&&std::string_view(verify)=="1")&&
            !(explicit_archive&&*explicit_archive)&&!(reuse_archive&&*reuse_archive)&&
            !roots::rax2::cognition::Trace::path()&&!roots::rax2::cognition::bridges::capture_enabled();
        // P1 discovery only: identify executable plan candidates without
        // omitting weights that the uniform paging owner cannot yet bind.
        // Down projections consume one distinct activation per expert.
        namespace inventory=roots::rax2::routed_inventory;
        std::map<std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned>,std::uint64_t> extra;
        for(unsigned l=first;selector=="gpu"&&l<layers;++l){
            const auto prefix="blk."+std::to_string(l);
            for(const auto* suffix:{".ffn_gate_up_exps.weight",".ffn_up_exps.weight",".ffn_gate_exps.weight",".ffn_down_exps.weight"}){
                const auto name=prefix+suffix;
                const auto index=gguf_find_tensor(meta.get(),name.c_str());
                if(index<0)continue;
                const auto type=unsigned(gguf_get_tensor_type(meta.get(),index));
                const auto role=inventory::role(name);
                if(role!=inventory::Role::down&&(type==GGML_TYPE_Q4_K||type==GGML_TYPE_Q5_K))continue;
                const auto* ne=gguf_get_tensor_ne(meta.get(),index);
                const auto slots=roots::rax2::routed_connector::route_slots(meta.get());
                if(!ne||ne[0]<=0||ne[0]>65536||ne[1]<=0||ne[1]>65536||
                    ne[2]<=0||ne[2]>rt::max_routed_experts||ne[3]!=1)continue;
                const auto vectors=inventory::vectors(role,slots);
                rt::RoutedPlan p{};
                if(!rt::routed_quant_supported(type))continue;
                const auto route=rt::routed_quant_route(type);
                if(!rt::prepare_routed(p,type,unsigned(ne[1]),unsigned(ne[0]),unsigned(ne[2]),slots,vectors,route)||
                    p.matrix.weight_bytes!=gguf_get_tensor_size(meta.get(),index))continue;
                auto& count=extra[{unsigned(role),type,p.matrix.rows,p.matrix.cols,p.matrix.experts,slots,vectors}];
                ++count;
            }
        }
        for(const auto& [geometry,count]:extra){
            const auto [role,type,rows,cols,experts,slots,vectors]=geometry;
            std::cout<<"rax_p1_routed_candidate=yes role="<<inventory::name(inventory::Role(role))
                <<" type="<<type<<" rows="<<rows<<" cols="<<cols<<" experts="<<experts
                <<" active_experts="<<slots<<" input_vectors="<<vectors<<" tensors="<<count
                <<" admission=resident_stock_pending_live_qualification"<<std::endl;
        }
        for(unsigned l=first;selector=="gpu"&&l<layers;++l){
            const auto prefix="blk."+std::to_string(l);
            for(const auto* suffix:{".ffn_gate_up_exps.weight",".ffn_up_exps.weight",".ffn_gate_exps.weight",".ffn_down_exps.weight"}){
                const auto name=prefix+suffix;
                const auto index=gguf_find_tensor(meta.get(),name.c_str());
                if(!roots::rax2::routed_connector::accepts(meta.get(),index,extended))continue;
                // The optional RCP1 codec is a Q4_K codec, not a generic quantizer.
                if(out.compact&&gguf_get_tensor_type(meta.get(),index)!=GGML_TYPE_Q4_K)continue;
                const auto* ne=gguf_get_tensor_ne(meta.get(),index);
                rt::RoutedPlan trial;
                const auto type=unsigned(gguf_get_tensor_type(meta.get(),index));
                const auto slots=roots::rax2::routed_connector::route_slots(meta.get());
                if(!rt::prepare_routed(trial,type,unsigned(ne[1]),unsigned(ne[0]),unsigned(ne[2]),slots,
                        inventory::vectors(inventory::role(name),slots),rt::routed_quant_route(type))||
                    trial.matrix.expert_bytes%4||trial.matrix.expert_bytes>out.budget/trial.slots)continue;
                auto spec=inspect(meta.get(),out.file_bytes,name.c_str(),extended);
                auto& group=groups[{spec.type,spec.rows,spec.cols,spec.experts,spec.ready_plan.slots,spec.ready_plan.input_vectors}];
                group.push_back(std::move(spec));
            }
        }
        std::uint64_t best=0,total_candidate_bytes=0;
        std::size_t selected_group=0,group_index=0,total_candidate_tensors=0;
        std::optional<unsigned> requested_group;
        if(const auto* setting=std::getenv("ROOTS_RAX_ROUTED_GEOMETRY_GROUP");setting&&*setting){
            need(!groups.empty()&&groups.size()<=UINT32_MAX,"routed geometry group unavailable");
            requested_group=decimal(setting,0,unsigned(groups.size()-1));
        }
        for(const auto& [geometry,group]:groups){
            const auto index=group_index++;
            const auto count=group.size();
            need(count&&count<=UINT64_MAX/group.front().weight_bytes,"routed projection group extent");
            const auto bytes=group.front().weight_bytes*count;
            need(bytes<=out.file_bytes-total_candidate_bytes,"routed projection group exceeds model file");
            total_candidate_bytes+=bytes;total_candidate_tensors+=count;
            const auto& spec=group.front();
            std::cout<<"rax_routed_geometry_candidate=yes group="<<index
                <<" tensors="<<count<<" bytes="<<bytes<<" type="<<spec.type
                <<" rows="<<spec.rows<<" cols="<<spec.cols<<" experts="<<spec.experts
                <<" active_experts="<<spec.ready_plan.slots<<" expert_bytes="<<spec.expert_bytes<<std::endl;
            if(requested_group?index!=*requested_group:bytes<=best)continue;
            best=bytes;selected_group=index;names.clear();
            for(const auto& spec:group)names.push_back(spec.name);
        }
        if(extended&&!names.empty()){
            const auto& base=std::next(groups.begin(),selected_group)->second.front();
            // A single extended group may still require the expanded
            // connector (down projections or non-K4/K5 formats).
            out.heterogeneous=base.ready_plan.input_vectors!=1||
                (base.type!=GGML_TYPE_Q4_K&&base.type!=GGML_TYPE_Q5_K)||
                !roots::rax2::routed_connector::projection_name(base.name);
            if(!requested_group){
                std::vector<std::string> mixed;std::uint64_t bytes=0,max_slot=0;
                for(const auto& [geometry,group]:groups)
                    if(group.front().experts==base.experts&&group.front().ready_plan.slots==base.ready_plan.slots)
                        for(const auto& spec:group){mixed.push_back(spec.name);bytes+=spec.weight_bytes;max_slot=std::max(max_slot,spec.expert_bytes);}
                // Avoid a huge max-sized slot for a small projection.
                // Admission is a conservative capacity heuristic, not a
                // measured speed claim. Keep uniform if padding dominates.
                const auto count=std::uint64_t(mixed.size())*base.experts;
                const bool bounded=count&&max_slot<=UINT64_MAX/count;
                const auto padded=bounded?count*max_slot:UINT64_MAX;
                // A shared max-sized pool is only useful if it does not
                // materially displace resident expert weights. In particular
                // Laguna's Q6 down tensors inflate every Q4 slot by 46%.
                // Retain the largest uniform catalog and its existing cache
                // when padding exceeds 12.5% of useful payload.
                const bool efficient=bounded&&padded>=bytes&&padded-bytes<=bytes/8;
                std::cout<<"rax_mixed_admission="<<(efficient||force_mixed?"eligible":"uniform")
                    <<" raw_bytes="<<bytes<<" padded_bytes="<<padded
                    <<" padding_limit_percent=12.5 largest_uniform_bytes="<<best<<std::endl;
                if(mixed.size()>names.size()&&mixed.size()<=256&&(efficient||force_mixed)){
                    out.heterogeneous=true;
                    std::sort(mixed.begin(),mixed.end(),[](const std::string& a,const std::string& b){
                        const auto layer=[](const std::string& s){return std::stoul(s.substr(4,s.find('.',4)-4));};
                        const auto rank=[](const std::string& s){return unsigned(inventory::role(s));};
                        return std::pair{layer(a),rank(a)}<std::pair{layer(b),rank(b)};
                    });
                    names=std::move(mixed);best=bytes;
                }
            }
        }
        std::cout<<"rax_routed_catalog=yes geometry_groups="<<groups.size()
            <<" selected_tensors="<<names.size()<<" selected_bytes="<<best
            <<" candidate_tensors="<<total_candidate_tensors<<" candidate_bytes="<<total_candidate_bytes
            <<" selected_group="<<selected_group<<" remaining_backed_bytes="<<total_candidate_bytes-best
            <<" mixed_geometry_policy="<<(out.heterogeneous?"shared_padded_slots":requested_group?"explicit_uniform_group":"largest_uniform_group")<<std::endl;
        namespace adapters=roots::rax2::model_adapter;
        const auto route=adapters::select(structure.topology!=roots::model::Topology::unknown,
            structure.topology==roots::model::Topology::routed,names.size(),allow_dense);
        if(adapters::fixed(route)){
            // Keep all routed weights backed by the ordinary model owner.
            // The RAX projection hook may replace independently qualified
            // operations; unsupported routed operations retain stock execution.
            out.dense=route==adapters::Route::fixed_dense;
            out.routed_resident=route==adapters::Route::fixed_routed;
            names.clear();
            {
                out.dense_layer_bytes.resize(layers);
                need(bool(tensors),"dense GGUF tensor metadata");
                const auto dev=ggml_backend_dev_by_name("CUDA0");
                need(dev!=nullptr,"dense CUDA device");
                const auto buft=ggml_backend_dev_buffer_type(dev);
                const auto alignment=std::uint64_t(ggml_backend_buft_get_alignment(buft));
                need(alignment!=0,"dense backend alignment");
                auto charge_of=[&](const char* name){
                    const auto* t=ggml_get_tensor(tensors.get(),name);
                    need(t!=nullptr,"dense tensor metadata");
                    const auto bytes=std::uint64_t(ggml_backend_buft_get_alloc_size(buft,t));
                    need(bytes&&bytes<=UINT64_MAX-alignment,"dense tensor extent");
                    return (bytes+alignment-1)/alignment*alignment;
                };
                auto add_charge=[&](std::uint64_t& dst,std::uint64_t n){
                    need(n<=UINT64_MAX-dst,"dense layer extent");dst+=n;
                };
                const bool tied=gguf_find_tensor(meta.get(),"output.weight")<0;
                for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i){
                    const auto* raw_name=gguf_get_tensor_name(meta.get(),i);
                    const std::string_view name=raw_name;
                    if(!name.starts_with("blk.")){
                        // The pinned loader puts output on CUDA with any
                        // nonzero suffix. Account global tensors conservatively,
                        // including a possible duplicated tied embedding.
                        if(name!="token_embd.weight"||tied)add_charge(out.dense_output_bytes,charge_of(raw_name));
                        continue;
                    }
                    const auto end=name.find('.',4);
                    need(end!=std::string_view::npos,"dense block name");
                    const auto l=decimal(name.substr(4,end-4),0,layers-1);
                    add_charge(out.dense_layer_bytes[l],charge_of(raw_name));
                }
                // Buffer grouping uses backend tensor alignment. Reserve a
                // small per-block VMM/buffer margin rather than rounding each
                // tiny norm or bias to a separate 2 MiB allocation.
                constexpr std::uint64_t group_margin=2ull*1024*1024;
                for(auto& bytes:out.dense_layer_bytes){need(bytes!=0,"dense empty block");add_charge(bytes,group_margin);}
                add_charge(out.dense_output_bytes,group_margin);
                const std::string prefix=structure.architecture+".";
                auto u32=[&](const char* field,std::uint32_t fallback){
                    const auto k=gguf_find_key(meta.get(),(prefix+field).c_str());
                    return k>=0&&gguf_get_kv_type(meta.get(),k)==GGUF_TYPE_UINT32?gguf_get_val_u32(meta.get(),k):fallback;
                };
                const auto emb=std::max(1u,u32("embedding_length",8192));
                const auto heads=std::max(1u,u32("attention.head_count",1));
                const auto kv_heads=std::max(1u,u32("attention.head_count_kv",heads));
                const auto key_dim=std::max(1u,u32("attention.key_length",emb/heads));
                const auto value_dim=std::max(1u,u32("attention.value_length",emb/heads));
                // Default context stores FP16 K and V. Pad the estimate for
                // implementation alignment and mixed attention metadata.
                need(kv_heads<=65536&&key_dim<=65536&&value_dim<=65536,"dense KV geometry");
                out.dense_kv_token_bytes=2ull*kv_heads*(std::uint64_t(key_dim)+value_dim);
                for(auto bytes:out.dense_layer_bytes)need(bytes!=0,"dense empty block");
            }
        }
        need(route!=adapters::Route::unsupported,"GPU suffix has no supported model adapter or bounded expert catalog");
        std::cout<<"rax_model_adapter=yes architecture="<<structure.architecture
            <<" model_route="<<out.model_route()<<" connector="<<adapters::connector_name(route)
            <<" expert_paging="<<(out.fixed_resident()?"no":"yes")
            <<" routed_kernel="<<(out.routed_resident?"stock":out.dense?"none":"qualified")<<std::endl;
        std::cout<<"rax_gpu_suffix_selection=yes requested_gpu_layers="<<gpu_layers
            <<" model_layers="<<layers<<" first_layer="<<first<<" selected_tensors="<<names.size()<<std::endl;
    }
    const auto split=gguf_find_key(meta.get(),"split.count");
    need(split<0||(gguf_get_kv_type(meta.get(),split)==GGUF_TYPE_UINT16&&gguf_get_val_u16(meta.get(),split)==1),
        "paging fixture requires single GGUF");
    if(out.fixed_resident())return out;
    std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
    for(const auto& name:names){
        auto spec=inspect(meta.get(),out.file_bytes,name.c_str(),out.heterogeneous);
        need(!out.compact||spec.type==GGML_TYPE_Q4_K,"compact RCP1 requires Q4_K");
        need(spec.file_bytes==out.file_bytes&&spec.expert_bytes<=out.budget/spec.ready_plan.slots&&spec.expert_bytes%4==0,"page source or routed group budget");
        if(!out.specs.empty()){
            const auto& first=out.specs.front();
            need(spec.experts==first.experts&&spec.ready_plan.slots==first.ready_plan.slots&&
                (out.heterogeneous||(spec.type==first.type&&spec.rows==first.rows&&spec.cols==first.cols)),
                "mixed paging requires compatible expert and route counts");
        }
        need(spec.weight_bytes<=UINT64_MAX-out.weight_bytes,"page catalog size");
        out.weight_bytes+=spec.weight_bytes;
        ranges.emplace_back(spec.offset,spec.offset+spec.weight_bytes);
        out.specs.push_back(std::move(spec));
    }
    std::sort(ranges.begin(),ranges.end());
    for(std::size_t i=1;i<ranges.size();++i)need(ranges[i-1].second<=ranges[i].first,"overlapping expert source extents");
    need(!out.specs.empty(),"empty page catalog");
    const auto expert_count=std::size_t(out.experts());
    // All per-expert metadata and pointers must be addressable.
    need(expert_count&&out.specs.size()<=SIZE_MAX/expert_count/sizeof(rt::ExpertRegion)&&
        out.specs.size()<=std::vector<rt::ExpertRegion>().max_size()/expert_count&&
        out.specs.size()<=SIZE_MAX/(2ull*out.active_experts()+3)/sizeof(std::uint32_t),
        "routed catalog exceeds addressable expert table or audit extent");
    (void)out.mapped_overhead();
    std::cout<<"rax_expert_geometry=yes experts="<<out.experts()<<" active_experts="<<out.active_experts()
        <<" rows="<<out.specs.front().rows<<" cols="<<out.specs.front().cols<<" format="<<out.packed_format()<<std::endl;
    if(out.workers)out.budget=std::min(out.budget,out.weight_bytes);
    else need(out.budget<out.weight_bytes,"GPU cache budget must be below omitted payload");
    return out;
}
struct Stats {
    std::uint64_t nodes{},slots{},unique_slots{},id_read_bytes{},metadata_bytes{},status_read_bytes{};
    double router_wait_ms=0,lease_wall_ms=0,consumer_wall_ms=0;
    std::map<std::string,std::uint64_t> by_tensor;
};
// Expert IDs are local to each tensor.
static std::string key(const Spec& s,unsigned id){return s.name+":"+std::to_string(id);}
// The ordinary demand adapter and mapped-session adapter share the
// exact graph validation. Token boundaries are explicit retirement points.
struct Executor {
    virtual ~Executor()=default;
     virtual void memo_prefill(bool){}
     virtual void begin_token(){}
    virtual void begin_batch(unsigned count){need(count==1,"executor does not support routed batches");begin_token();}
    virtual void select_batch_slice(unsigned index){need(index==0,"executor does not support routed batch slices");}
    virtual void execute(const Spec&,ggml_backend_t,ggml_tensor*,const rt::RoutedPlan&)=0;
    virtual void queue_token_audit(){}
    virtual void finish_token(){}
};
class Cache final:public Executor{
    // One cache shared by all selected tensors. No native address escapes a lease.
    const Catalog& catalog_;
    std::shared_ptr<Source> source_;
    std::shared_ptr<mem::native_cuda_context> context_;
    std::shared_ptr<mem::native_cuda_engine> engine_;
    std::unique_ptr<mem::tiered_residency> cache_;
    rt::ExpertRegion* table_=nullptr;
    void* scratch_=nullptr;
    std::uint32_t* status_=nullptr;
    rt::ExpertRegion* host_table_=nullptr;
    std::uint32_t* host_status_=nullptr;
    std::uint64_t preload_bytes_=0;
    double preload_ms_=0;
    void cleanup()noexcept{
        if(status_)(void)cudaFree(status_);
        if(scratch_)(void)cudaFree(scratch_);
        if(table_)(void)cudaFree(table_);
        if(host_table_)(void)cudaFreeHost(host_table_);
        if(host_status_)(void)cudaFreeHost(host_status_);
        status_=nullptr;scratch_=nullptr;table_=nullptr;host_table_=nullptr;host_status_=nullptr;
    }
public:
    Stats stats;
    Cache(const Catalog& catalog,std::shared_ptr<Source> source):catalog_(catalog),source_(std::move(source)),
        context_(std::make_shared<mem::native_cuda_context>()),engine_(std::make_shared<mem::native_cuda_engine>(context_)){
        std::size_t entries=0;for(const auto& s:catalog_.specs)entries+=s.experts;
        cache_=std::make_unique<mem::tiered_residency>("ram",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.weight_bytes,
            "gpu",std::make_shared<mem::native_cuda_provider>(context_,false),catalog_.budget,std::max(std::size_t(1024),entries),
            [engine=engine_](mem::fabric& f,const mem::address& a,const mem::address& b,mem::bytes n){return engine->promote(f,a,b,n);});
        cache_->register_source("live-gguf",catalog_.file_bytes,[source=source_](mem::fabric& f,const std::string& hw,mem::bytes off,mem::bytes n){
            auto addr=f.allocate(hw,n);
            try{
                f.with_allocation(addr,n,[&](mem::allocation& owner,mem::bytes at,mem::bytes len){
                    auto* dst=owner.mapped_write(at,len);need(dst!=nullptr,"live pinned source");
                    source->read(off,dst,len);owner.finish_mapped_write();
                });return addr;
            }catch(...){f.release(addr);throw;}
        }).get();
        for(const auto& spec:catalog_.specs)for(unsigned i=0;i<spec.experts;++i)
            cache_->register_region(key(spec,i),"live-gguf",spec.offset+std::uint64_t(i)*spec.expert_bytes,spec.expert_bytes).get();
        if(catalog_.mapped)return; // mapped session owns its own packets
        mem::native_cuda_context::scope scope(*context_);
        try{
            ck(cudaMalloc(reinterpret_cast<void**>(&table_),catalog_.experts()*sizeof(rt::ExpertRegion)));
            ck(cudaMalloc(&scratch_,catalog_.workspace_bytes()));
            ck(cudaMalloc(reinterpret_cast<void**>(&status_),catalog_.active_experts()*sizeof(std::uint32_t)));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_table_),catalog_.experts()*sizeof(rt::ExpertRegion)));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_status_),catalog_.active_experts()*sizeof(std::uint32_t)));
        }catch(...){cleanup();throw;}
    }
    ~Cache(){try{mem::native_cuda_context::scope scope(*context_);cleanup();}catch(...){std::abort();}}
    Cache(const Cache&)=delete;Cache& operator=(const Cache&)=delete;
    void preload(){
        if(!catalog_.warm_ram)return;
        auto begin=Clock::now();
        for(const auto& spec:catalog_.specs){
            std::vector<std::string> keys;keys.reserve(spec.experts);
            for(unsigned id=0;id<spec.experts;++id)keys.push_back(key(spec,id));
            cache_->use_many(std::move(keys),mem::tiered_residency::tier::ram,
                [](mem::fabric&,const std::vector<mem::tiered_residency::region_view>&){}).get();
        }
        auto m=cache_->stats().get();
        need(m.ram_bytes==catalog_.weight_bytes&&m.source_bytes==catalog_.weight_bytes&&
             !m.device_bytes&&!m.promoted_bytes&&!m.ram_evictions,"warm RAM preload accounting");
        preload_bytes_=m.source_bytes;preload_ms_=elapsed(begin);
        std::cout<<"rax_moe_page_preload=yes source_bytes="<<preload_bytes_
            <<" ram_resident_bytes="<<m.ram_bytes<<" wall_ms="<<preload_ms_<<std::endl;
    }
    void execute(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p) override{
        need(p.matrix.experts==spec.experts&&p.matrix.expert_bytes==spec.expert_bytes&&p.slots==spec.ready_plan.slots,
            "live cache plan geometry");
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        need(stream!=nullptr,"live paged backend stream");
        cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(stream,&capture));
        need(capture==cudaStreamCaptureStatusNone,"live paged stream capturing");
        // Actual current router IDs, never a trace or prediction.
        // This baseline intentionally waits at the routed boundary;
        // independent streams are not proof that future IDs are known.
        auto router_begin=Clock::now();
        ggml_backend_synchronize(b);
        std::vector<std::int32_t> ids(p.slots);
        ggml_backend_tensor_get(t->src[2],ids.data(),0,p.id_bytes);
        stats.router_wait_ms+=elapsed(router_begin);
        std::vector<unsigned> unique;std::vector<std::string> keys;
        for(auto id:ids){
            need(id>=0&&unsigned(id)<spec.experts,"live routed ID");
            if(std::find(unique.begin(),unique.end(),unsigned(id))==unique.end()){
                unique.push_back(unsigned(id));keys.push_back(key(spec,unsigned(id)));
            }
        }
        const auto tb=std::size_t(spec.experts)*sizeof(rt::ExpertRegion);
        const auto lease_begin=Clock::now();double consumer_ms=0;
        cache_->use_many(keys,mem::tiered_residency::tier::device,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
            const auto consumer_begin=Clock::now();
            need(regions.size()==unique.size(),"live expert lease count");
            std::vector<mem::fabric::native_binding> bindings;
            for(const auto& r:regions)bindings.push_back({r.location,r.length,false});
            f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                mem::native_cuda_context::scope scope(*context_);
                CUcontext actual=nullptr,owner=nullptr;
                mem::native_cuda_check(cuCtxGetCurrent(&actual),"live fabric context");
                mem::native_cuda_check(cuStreamGetCtx(reinterpret_cast<CUstream>(stream),&owner),"live backend stream context");
                need(actual&&actual==owner,"live fabric and GGML context mismatch");
                std::fill_n(host_table_,spec.experts,rt::ExpertRegion{});
                try{
                    for(std::size_t i=0;i<spans.size();++i){
                        const auto& r=spans[i];auto* gpu=dynamic_cast<mem::native_cuda_buffer*>(r.data);
                        need(gpu&&gpu->context()==context_.get()&&r.length==spec.expert_bytes,"live expert binding");
                        host_table_[unique.at(i)]={std::uint64_t(gpu->native_range(r.offset,r.length)),r.length};
                    }
                    ck(cudaMemcpyAsync(table_,host_table_,tb,cudaMemcpyHostToDevice,stream));
                    ck(rt::submit_routed_indirect(p,table_,tb,static_cast<const float*>(t->src[1]->data),p.input_bytes,
                        static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
                        status_,p.status_bytes,scratch_,catalog_.workspace_bytes(),stream));
                    ck(cudaMemsetAsync(table_,0,tb,stream));
                    ck(cudaMemcpyAsync(host_status_,status_,p.status_bytes,cudaMemcpyDeviceToHost,stream));
                    ck(cudaStreamSynchronize(stream));
                    for(unsigned slot=0;slot<p.slots;++slot)need(host_status_[slot]==0,"live expert status");
                    std::fill_n(host_table_,spec.experts,rt::ExpertRegion{});
                }catch(...){
                    // Persistent host packets and leases outlive retirement.
                    if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
                    throw;
                }
            });
            consumer_ms=elapsed(consumer_begin);
        }).get();
        stats.lease_wall_ms+=elapsed(lease_begin);stats.consumer_wall_ms+=consumer_ms;
        ++stats.by_tensor[spec.name];++stats.nodes;stats.slots+=p.slots;stats.unique_slots+=unique.size();
        stats.id_read_bytes+=p.id_bytes;stats.metadata_bytes+=tb;stats.status_read_bytes+=p.status_bytes;
    }
    // One exclusive owner callback keeps every mapped source and the
    // bounded device slot pool live through both prompt contexts.
    // No reentrant cache/fabric access is allowed from the consumer.
    // The pool is scratch owned by this session, not adopted entries.
    template<class F> void with_mapped(F&& fn){
        need(catalog_.mapped&&catalog_.warm_ram,"mapped session requires warm backing");
        const auto before=cache_->stats().get();
        need(before.ram_bytes==catalog_.weight_bytes&&before.source_bytes==preload_bytes_&&
            !before.device_bytes&&!before.promotions,"mapped backing state");
        const auto one=catalog_.specs.front().expert_bytes;
        for(const auto& spec:catalog_.specs)need(spec.expert_bytes==one,"mapped slot geometry");
        const auto capacity=catalog_.budget/one*one;
        need(capacity>=catalog_.active_experts()*one&&capacity<catalog_.weight_bytes,"mapped pool capacity");
        std::vector<std::string> keys;
        for(const auto& spec:catalog_.specs)for(unsigned id=0;id<spec.experts;++id)keys.push_back(key(spec,id));
        cache_->use_many(keys,mem::tiered_residency::tier::ram,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
            need(regions.size()==keys.size(),"mapped RAM lease coverage");
            auto pool=f.allocate("gpu",capacity);
            try{
                std::vector<mem::fabric::native_binding> bindings;bindings.reserve(regions.size()+1);
                for(const auto& r:regions){need(r.length==one,"mapped RAM region extent");bindings.push_back({r.location,r.length,false});}
                bindings.push_back({pool,capacity,true});
                f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                    mem::native_cuda_context::scope scope(*context_);
                    fn(*context_,spans,capacity);
                });
            }catch(...){f.release(pool);throw;}
            f.release(pool);
        }).get();
        const auto after=cache_->stats().get();
        need(after.source_bytes==before.source_bytes&&after.ram_bytes==before.ram_bytes&&
            !after.device_bytes&&!after.promotions&&!after.ram_evictions,"mapped cache accounting");
        std::cout<<"rax_moe_mapped_backing=yes source_bytes="<<after.source_bytes
            <<" startup_ram_preload_bytes="<<preload_bytes_<<" trial_source_bytes=0 ram_resident_bytes="<<after.ram_bytes
            <<" preload_ms="<<preload_ms_<<" device_pool_released=yes source_leases_retired=yes"<<std::endl;
    }
    void report(std::uint64_t original_bytes) {
        const auto m=cache_->stats().get();
        need(original_bytes==catalog_.weight_bytes&&m.device_bytes<=catalog_.budget&&m.ram_bytes<=catalog_.weight_bytes&&
             m.provider_copy_bytes==m.promoted_bytes&&m.source_bytes>=preload_bytes_,"live residency accounting");
        const auto e=engine_->stats();
        need(e.promoted==m.promoted_bytes&&e.transfers==m.promotions,"native promotion accounting");
        if(catalog_.warm_ram)need(m.source_bytes==preload_bytes_&&!m.ram_evictions,"warm RAM source miss");
        for(const auto& spec:catalog_.specs){
            auto it=stats.by_tensor.find(spec.name);
            need(it!=stats.by_tensor.end()&&it->second>0,"selected tensor not executed");
            std::cout<<"rax_moe_page_tensor name="<<spec.name<<" nodes="<<it->second
                <<" expert_bytes="<<spec.expert_bytes<<" original_bytes="<<spec.weight_bytes<<'\n';
        }
        std::cout<<"rax_moe_page_cache=yes native_nodes="<<stats.nodes<<" selected_slots="<<stats.slots
            <<" unique_slot_requests="<<stats.unique_slots<<" source_bytes="<<m.source_bytes
            <<" uploaded_weight_bytes="<<m.promoted_bytes<<" provider_copy_bytes="<<m.provider_copy_bytes
            <<" gpu_hits="<<m.device_hits<<" gpu_evictions="<<m.device_evictions
            <<" gpu_resident_bytes="<<m.device_bytes<<" gpu_budget_bytes="<<catalog_.budget
            <<" ram_resident_bytes="<<m.ram_bytes<<" original_omitted_bytes="<<original_bytes
            <<" bounded_payload_saving_bytes="<<original_bytes-catalog_.budget
            <<" id_read_bytes="<<stats.id_read_bytes<<" metadata_upload_bytes="<<stats.metadata_bytes
            <<" status_read_bytes="<<stats.status_read_bytes
            <<" tensor_count="<<catalog_.specs.size()<<" shared_cache=yes"
            <<" startup_ram_preload_bytes="<<preload_bytes_<<" trial_source_bytes="<<m.source_bytes-preload_bytes_
            <<" source_loads="<<m.source_loads<<" promotions="<<m.promotions<<" preload_ms="<<preload_ms_
            <<" router_wait_ms="<<stats.router_wait_ms<<" lease_wall_ms="<<stats.lease_wall_ms
            <<" consumer_wall_ms="<<stats.consumer_wall_ms<<" promotion_wall_ms="<<e.transfer_ms
            <<" pinned_metadata=yes live_router=yes serialized_leases=yes physical_traffic_measured=no"<<std::endl;
    }
};
#include "live-moe-mapped.h"
#include "live-moe-workers.h"
#include "live-moe-stock-oracle.h"
struct RoutedBatchRejected:std::runtime_error{using std::runtime_error::runtime_error;};
class Hook{
    const Catalog& catalog_;
    Executor* cache_;
    std::exception_ptr failure_;
    std::map<std::string,unsigned> seen_,executed_;
<<<<<<< HEAD
    unsigned batch_count_=1;
=======
    unsigned batch_width_=1;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
    roots::rax2::cognition::bridges::Capture bridge_;
    static Hook& self(void* u){return *static_cast<Hook*>(u);}
    bool target(const ggml_tensor* w)const{return catalog_.find(w)!=nullptr;}
    bool node(const ggml_tensor* t)const{return t&&target(t->src[0]);}
    rt::RoutedPlan validate(ggml_backend_t b,ggml_tensor* t)const{
        need(cuda0(b)&&t&&t->op==GGML_OP_MUL_MAT_ID&&node(t),"paged projection placement/op");
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        const auto* selected=catalog_.find(w);need(selected!=nullptr,"paged source identity");const auto& spec=*selected;
        need(w&&x&&ids&&!w->view_src&&w->type==spec.type&&w->ne[0]==spec.cols&&
            w->ne[1]==spec.rows&&w->ne[2]==spec.experts&&w->ne[3]==1,"paged weight geometry");
        if(!cache_){
            rt::RoutedPlan p;need(!moe_eligibility(b,t,p,false),"stock control routed layout");
            need(p==spec.ready_plan,"stock qualified route shape");
            return p;
        }
        need(roots_rct_omitted(w)&&w->buffer&&w->data&&roots_cuda_weight_vmm_backed(w->buffer)==0,
            "paged weight unexpectedly backed");
        auto bt=ggml_backend_dev_buffer_type(ggml_backend_get_device(b));
        need(ggml_backend_buffer_get_type(w->buffer)==bt&&ggml_backend_buffer_get_base(w->buffer)==w->data&&
            ggml_backend_buffer_get_size(w->buffer)>=spec.weight_bytes,"paged virtual binding");
        need(x->type==GGML_TYPE_F32&&ids->type==GGML_TYPE_I32&&t->type==GGML_TYPE_F32&&
<<<<<<< HEAD
            x->ne[0]==spec.cols&&x->ne[1]==spec.ready_plan.input_vectors&&x->ne[2]==1&&x->ne[3]==1&&
            ids->ne[0]==spec.ready_plan.slots&&ids->ne[1]==1&&ids->ne[2]==1&&ids->ne[3]==1&&
            t->ne[0]==spec.rows&&t->ne[1]==spec.ready_plan.slots&&t->ne[2]==1&&t->ne[3]==1,"paged single-token geometry");
=======
            x->ne[0]==spec.cols&&x->ne[1]==1&&x->ne[2]==batch_width_&&x->ne[3]==1&&
            ids->ne[0]==spec.ready_plan.slots&&ids->ne[1]==batch_width_&&ids->ne[2]==1&&ids->ne[3]==1&&
            t->ne[0]==spec.rows&&t->ne[1]==spec.ready_plan.slots&&t->ne[2]==batch_width_&&t->ne[3]==1,"paged token-batch geometry");
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        for(unsigned i=3;i<GGML_MAX_SRC;++i)need(!t->src[i],"extra paged projection source");
        need(ggml_is_contiguous(w)&&owned(x,bt)&&owned(ids,bt)&&owned(t,bt),"paged activation ownership");
        // Model-scoped immutable operation plan, prepared once when the
        // GGUF geometry was inspected. Still check all live bindings
        // and extents. The runtime itself validates canonical geometry.
        const auto& p=spec.ready_plan;
        need(p.matrix.type==spec.type&&p.matrix.rows==spec.rows&&p.matrix.cols==spec.cols&&
            p.matrix.experts==spec.experts&&p.slots==spec.ready_plan.slots&&p.input_vectors==x->ne[1]&&
            p.matrix.route==rt::routed_quant_route(spec.type),"paged ready plan");
        need(w->nb[1]==p.matrix.expert_bytes/p.matrix.rows&&w->nb[2]==p.matrix.expert_bytes&&
            ggml_nbytes(w)==p.matrix.weight_bytes&&p.workspace_bytes<=catalog_.workspace_bytes(),"paged exact weight extents");
        if(batch_width_==1){
            // Preserve the original singleton layout contract; GGML may
            // assign a larger stride to dimensions with extent one.
            need(ggml_is_contiguous(x)&&ggml_is_contiguous(ids)&&ggml_is_contiguous(t)&&
                ggml_nbytes(x)==p.input_bytes&&ggml_nbytes(ids)==p.id_bytes&&ggml_nbytes(t)==p.output_bytes,
                "paged exact single-token extents");
        }else{
            // Router top-k commonly exposes a strided view of a wider
            // argsort tensor. Each row, not the entire view, is contiguous.
            auto rows_fit=[&](const ggml_tensor* a,std::size_t stride,std::size_t bytes){
                const auto extent=ggml_nbytes(a);
                return stride>=bytes&&stride%4==0&&extent>=bytes&&
                    stride<=(extent-bytes)/(batch_width_-1);
            };
            need(x->nb[0]==4&&ids->nb[0]==4&&t->nb[0]==4&&
                t->nb[1]==std::size_t(spec.rows)*4&&
                rows_fit(x,x->nb[2],p.input_bytes)&&rows_fit(ids,ids->nb[1],p.id_bytes)&&
                rows_fit(t,t->nb[2],p.output_bytes),"paged batch row extents");
        }
        need(!tensor_overlap(x,t)&&!tensor_overlap(ids,t),"paged output aliases inputs");
        return p;
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const* inputs,int ni)noexcept{
        auto& h=self(u);
        try{
            for(int i=0;i<ni;++i)need(!h.target(inputs[i])&&!roots_rct_omitted(inputs[i]),"paged cross-backend weight copy");
            for(int i=0;i<n;++i){
                auto* t=nodes[i];need(t&&!h.target(t)&&!roots_rct_omitted(t),"paged weight output");
                for(unsigned j=0;j<GGML_MAX_SRC;++j){
                    auto* w=t->src[j];
                    if(!h.target(w)&&!roots_rct_omitted(w))continue;
                    need(j==0&&h.target(w)&&cuda0(b)&&t->op==GGML_OP_MUL_MAT_ID&&!w->view_src,
                        "unsupported paged weight consumer");
                    need(bool(h.cache_)==roots_rct_omitted(w),"unexpected omission state");
                    ++h.seen_[ggml_get_name(w)];
                }
            }
            return true;
        }catch(...){h.failure_=std::current_exception();return false;}
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);for(int i=0;i<n;++i)if(h.node(nodes[i])){n=i?i:1;break;}
        if(roots::rax2::cognition::bridges::native_capture(true))return n;
        return roots::rax2::cognition::bridges::limit(b,nodes,n);
    }
    static bool prepare(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);try{
            if(!roots::rax2::cognition::bridges::native_capture(true))h.bridge_.before(b,nodes,n);
            return true;}
        catch(...){h.failure_=std::current_exception();return false;}
    }
    static bool after_stock(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);try{
            if(!roots::rax2::cognition::bridges::native_capture(true))h.bridge_.after(b,nodes,n);
            return true;}
        catch(...){h.failure_=std::current_exception();return false;}
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);
        try{
            if(!n||!h.node(nodes[0]))return 0;
            need(n==1,"paged window isolation");
            auto* t=nodes[0];const auto* spec=h.catalog_.find(t->src[0]);
            need(spec!=nullptr,"selected projection identity");++h.executed_[spec->name];
<<<<<<< HEAD
            if(h.batch_count_==1){
                auto p=h.validate(b,t);
                if(!h.cache_)return 0;
                h.cache_->execute(*spec,b,t,p);return 1;
            }
            // A real multi-token graph, with the existing exact routed
            // numerical primitive applied to each token slice of a node.
            // No CPU read of the IDs, omitted weights remain omitted.
            need(h.cache_&&t->src[1]&&t->src[2],"mapped batch projection sources");
            const auto* x=t->src[1];const auto* ids=t->src[2];
            const auto& p=spec->ready_plan;
            const auto count=h.batch_count_;
            need(t->op==GGML_OP_MUL_MAT_ID&&t->ne[2]==count&&t->ne[3]==1&&
                x->ne[2]==count&&x->ne[3]==1&&ids->ne[1]==count&&ids->ne[2]==1&&ids->ne[3]==1,
                "mapped batch token geometry");
            need(x->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&ids->type==GGML_TYPE_I32&&
                x->nb[0]==sizeof(float)&&(x->ne[1]==1||x->nb[1]==std::size_t(spec->cols)*sizeof(float))&&
                t->nb[0]==sizeof(float)&&t->nb[1]==std::size_t(spec->rows)*sizeof(float)&&
                ids->nb[0]==sizeof(std::int32_t)&&x->nb[2]>=p.input_bytes&&
                ids->nb[1]>=p.id_bytes&&t->nb[2]>=p.output_bytes,
                "mapped batch slice strides");
            need(!tensor_overlap(x,t)&&!tensor_overlap(ids,t),"mapped batch output aliases inputs");
            for(unsigned k=0;k<count;++k){
                // Local descriptors are used only synchronously by the
                // host dispatcher; all queued work retains device addresses.
                auto a=*x;auto route=*ids;auto y=*t;
                a.data=static_cast<std::uint8_t*>(x->data)+std::size_t(k)*x->nb[2];
                route.data=static_cast<std::uint8_t*>(ids->data)+std::size_t(k)*ids->nb[1];
                y.data=static_cast<std::uint8_t*>(t->data)+std::size_t(k)*t->nb[2];
                a.ne[2]=1;route.ne[1]=1;y.ne[2]=1;
                // Strided top-k ID views are contiguous within one token.
                // Normalize unused dimensions of the borrowed descriptors.
                auto normalize=[](ggml_tensor& q){
                    for(int j=1;j<4;++j)q.nb[j]=q.nb[j-1]*std::size_t(q.ne[j-1]);
                };
                normalize(a);normalize(route);normalize(y);
                y.src[1]=&a;y.src[2]=&route;
                const auto plan=h.validate(b,&y);
                h.cache_->select_batch_slice(k);
                h.cache_->execute(*spec,b,&y,plan);
            }
=======
            if(!h.cache_)return 0;
            if(h.batch_width_>1){
                auto* mapped=dynamic_cast<MappedExecutor*>(h.cache_);
                need(mapped,"mapped batch executor required");
                mapped->execute_batch(*spec,b,nodes[0],p,h.batch_width_);
            }else h.cache_->execute(*spec,b,nodes[0],p);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            return 1;
        }catch(...){h.failure_=std::current_exception();return -1;}
    }
    roots_live_graph_hook hook_{this,check,window,prepare,dispatch,true,after_stock};
public:
    Hook(const Catalog& c,Executor* cache):catalog_(c),cache_(cache){}
    void decode(llama_context* ctx,Token token){decode_batch(ctx,&token,1);}
    void decode_batch(llama_context* ctx,Token* tokens,unsigned count){
        need(tokens&&count&&count<=catalog_.routed_prefill_width,"mapped decode batch width");
        need(count==1||cache_,"stock control does not support mapped prefill batches");
        batch_count_=count;failure_=nullptr;seen_.clear();executed_.clear();
        if(cache_)cache_->begin_batch(count);
        roots::rax2::cognition::bridges::NativeCaptureScope capture(
            roots::rax2::cognition::bridges::native_capture(true));
        auto prev=roots_live_graph_set(&hook_);
        struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}}restore{prev};
        auto batch=llama_batch_get_one(tokens,int(count));
        // Some MoE graphs crop the final FFN to requested output rows.
        // Keep every routed token represented; no per-token logits getter.
        std::vector<std::int8_t> outputs;
        if(count>1){outputs.assign(count,1);batch.logits=outputs.data();}
        auto status=llama_decode(ctx,batch);
        if(status==0&&!failure_&&cache_)cache_->queue_token_audit();
        llama_synchronize(ctx);
        if(failure_)std::rethrow_exception(failure_);
        capture.check();
        need(status==0&&seen_.size()==catalog_.specs.size()&&executed_.size()==catalog_.specs.size(),
            "paged decode requires complete selected tensor coverage");
        for(const auto& spec:catalog_.specs)need(seen_.at(spec.name)==1&&executed_.at(spec.name)==1,
            "paged decode requires exactly one graph node per selected tensor per batch");
        if(cache_)cache_->finish_token();
    }
    void decode_batch(llama_context* ctx,Token* tokens,unsigned width){
        auto* mapped=dynamic_cast<MappedExecutor*>(cache_);
        need(mapped&&width>1&&width<=32,"mapped causal batch extent");
        seen_.clear();executed_.clear();failure_=nullptr;batch_width_=width;
        const auto saved_stats=mapped->stats;
        try{mapped->begin_batch(width);}
        catch(const std::exception& e){batch_width_=1;throw RoutedBatchRejected(e.what());}
        auto prev=roots_live_graph_set(&hook_);
        struct Restore{roots_live_graph_hook* p;unsigned& width;~Restore(){roots_live_graph_set(p);width=1;}}restore{prev,batch_width_};
        roots_rax_batch_scope batch_scope(true);
        try{
            const auto status=llama_decode(ctx,llama_batch_get_one(tokens,int(width)));
            llama_synchronize(ctx);
            if(failure_)std::rethrow_exception(failure_);
            need(status==0&&seen_.size()==catalog_.specs.size()&&executed_.size()==catalog_.specs.size(),
                "paged batch requires complete selected tensor coverage");
            for(const auto& spec:catalog_.specs)
                need(seen_.at(spec.name)==1&&executed_.at(spec.name)==1,"paged batch projection coverage");
        }catch(const std::exception& e){
            // Fail closed on a shape/graph rejection. If synchronization
            // itself fails, abort_batch throws instead of claiming a safe retry.
            mapped->abort_batch();mapped->stats=saved_stats;failure_=nullptr;
            throw RoutedBatchRejected(e.what());
        }
        mapped->finish_batch();
    }
};
static std::size_t free_gpu(){
    ck(cudaSetDevice(0));ck(cudaDeviceSynchronize());std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));return free;
}
using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
using Context=std::unique_ptr<llama_context,decltype(&llama_free)>;
struct LoadedModel{
    Model model{nullptr,llama_model_free};
    roots_rct_omit_state omission;
};
static LoadedModel load_omitted(const char* path,const Catalog& catalog,llama_model_params mp){
    LoadedModel out;
    for(const auto& spec:catalog.specs)
        out.omission.weights.emplace(spec.name,roots_rct_weight_spec{spec.rows,spec.cols,spec.weight_bytes,int(spec.type),4,spec.experts});
    // The same eager omission path as the qualified probe. No model
    // loader can read or allocate the original omitted payload.
    // b11960 selects mapping/locking through load_mode, not the
    // older use_mmap/use_mlock boolean fields. Keep the eager route.
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
    mp.check_tensors=false;mp.use_extra_bufts=false;
    {
        auto prev=roots_rct_omit_set(&out.omission);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        out.model.reset(llama_model_load_from_file(path,mp));
    }
    const auto& state=out.omission;
    need(bool(out.model)&&state.allocations==catalog.specs.size()&&state.skipped==catalog.specs.size()&&
        state.omitted_bytes==catalog.weight_bytes&&state.skipped_bytes==catalog.weight_bytes,"rank-three omission coverage");
    return out;
}
static Context make_context(llama_model* model,unsigned capacity,unsigned threads,unsigned batch_threads,roots_kv_vmm_owner* kv_owner=nullptr,unsigned batch_width=1){
    need(capacity&&capacity<=unsigned(llama_model_n_ctx_train(model)),"context exceeds model training context");
    auto cp=llama_context_default_params();
<<<<<<< HEAD
    need(batch_width&&batch_width<=capacity,"paged context batch width");
=======
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
    cp.n_ctx=capacity;cp.n_batch=batch_width;cp.n_ubatch=batch_width;
    // The paged RAX route keeps attention KV on the owning layer device.
    // Expert-weight paging is independent; do not stage KV through host RAM.
    cp.offload_kqv=true;
    cp.n_threads=int(threads);cp.n_threads_batch=int(batch_threads);
    roots_kv_vmm_owner_scope kv_scope(kv_owner);
    Context ctx(llama_init_from_model(model,cp),llama_free);
    need(bool(ctx)&&llama_get_memory(ctx.get()),"resident context allocation");
    return ctx;
}
static void guard_stock(llama_model* model){
    auto ctx=make_context(model,512,20,24);
    const char prompt[]="Test.";
    std::array<Token,32> tokens{};
    auto n=llama_tokenize(llama_model_get_vocab(model),prompt,5,tokens.data(),int(tokens.size()),true,false);
    need(n>0,"guard prompt tokenization");
    // This is an intentional negative test, not a failed user decode.
    // Suppress only the pinned scheduler's known negative-test diagnostics.
    struct GuardLog {
        ggml_log_callback previous=nullptr;
        void* user=nullptr;
        GuardLog(){
            llama_log_get(&previous,&user);
            llama_log_set([](ggml_log_level level,const char* message,void* opaque){
                auto& self=*static_cast<GuardLog*>(opaque);
                const std::string_view m=message?message:"";
                if(m.find("graph_compute: ggml_backend_sched_graph_compute_async failed with error -1")!=std::string_view::npos||
                   m.find("process_ubatch: failed to compute graph, compute status: -1")!=std::string_view::npos||
                   m.find("decode: removing memory module entries")!=std::string_view::npos||
                   m.find("llama_decode: failed to decode, ret = -3")!=std::string_view::npos)return;
                if(self.previous)self.previous(level,message,self.user);
            },this);
        }
        ~GuardLog(){llama_log_set(previous,user);}
    };
    int st=0;
    {GuardLog scope;st=llama_decode(ctx.get(),llama_batch_get_one(tokens.data(),1));llama_synchronize(ctx.get());}
    need(st==-3,"omitted routed graph did not return expected guarded failure");
    std::cout<<"rax_omission_guard=passed expected_unbacked_graph_rejection=yes decode_status="<<st<<std::endl;
}
} // namespace rax_page
