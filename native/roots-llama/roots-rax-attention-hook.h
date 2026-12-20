#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "../rax-reference/kv-mesh-memo-record.h"
#include "../rax-reference/mesh-dispatch-policy.h"

// Independent RAX Attention Evaluation policy and dispatch telemetry.
// Set only before creating a model/context, restore after graph retirement.
// Counts are host submissions (captured graphs may execute many times).
struct roots_rax_attention_stats {
    std::uint64_t submitted_nodes=0, fallback_nodes=0, submitted_pages=0;
    std::uint64_t mesh_nodes=0, mesh_segments=0;
    std::uint64_t tma_nodes=0,tma_fallback_nodes=0,tma_map_hits=0,tma_map_encodes=0,tma_mma_nodes=0;
    std::uint64_t mesh_short_stock=0,mesh_shape_stock=0,mesh_tma_stock=0;
};
<<<<<<< HEAD
// Mesh defaults to hardware-aware dispatch; 0 and 1 retain the
// historical scalar and forced-TMA benchmark controls.
inline roots::rax2::mesh_dispatch::Mode roots_rax_attention_mesh_mode() noexcept {
    return roots::rax2::mesh_dispatch::mode(std::getenv("ROOTS_RAX_MESH_TMA"),std::getenv("ROOTS_RAX_ATTENTION"));
}
inline bool roots_rax_attention_tma_auto() noexcept {
    return roots_rax_attention_mesh_mode()==roots::rax2::mesh_dispatch::Mode::automatic;
}
inline bool roots_rax_attention_tma_requested() noexcept {
    return roots_rax_attention_mesh_mode()!=roots::rax2::mesh_dispatch::Mode::scalar;
}
inline bool roots_rax_attention_tma_mma_requested() noexcept {
    const auto* s=std::getenv("ROOTS_RAX_MESH_TMA_MMA");return s&&std::strcmp(s,"1")==0;
}
inline bool roots_rax_attention_tma_mma_auto() noexcept {
    return roots::rax2::mesh_dispatch::auto_mma(std::getenv("ROOTS_RAX_MESH_TMA_MMA"),roots_rax_attention_mesh_mode());
}
inline bool roots_rax_attention_tma_residency_requested() noexcept {
    const auto* s=std::getenv("ROOTS_RAX_MESH_RESIDENCY");return !s||std::strcmp(s,"0")!=0;
}
inline bool roots_rax_attention_tma_trace_requested() noexcept {
    const auto* s=std::getenv("ROOTS_RAX_MESH_TRACE");return s&&std::strcmp(s,"1")==0;
}
// Earlier matrix-value admission is opt-in and restricted to the normal
// automatic resident MMA route. Its numerical prompt identity is distinct.
inline bool roots_rax_attention_value_early() noexcept {
    static const bool enabled=[](){const auto* s=std::getenv("ROOTS_RAX_MESH_VALUE_EARLY");return s&&std::strcmp(s,"1")==0;}();
    return enabled&&roots_rax_attention_tma_auto()&&roots_rax_attention_tma_mma_auto()&&roots_rax_attention_tma_residency_requested();
}
=======
// Plain value ABI across the host and CUDA backend. Set once before model
// creation. No process environment or DLL-local duplicate settings.
struct roots_rax_runtime_policy {
    unsigned attention=0,mma=0;
    bool tma=false,residency=true,trace=false,index=false,canonical=false,segment_memo=false;
};
extern "C" void roots_rax_runtime_policy_set(roots_rax_runtime_policy) noexcept;
extern "C" roots_rax_runtime_policy roots_rax_runtime_policy_get() noexcept;
inline bool roots_rax_attention_tma_requested() noexcept {return roots_rax_runtime_policy_get().tma;}
inline bool roots_rax_attention_tma_mma_requested() noexcept {return roots_rax_runtime_policy_get().mma==1;}
inline bool roots_rax_attention_tma_mma_auto() noexcept {return roots_rax_runtime_policy_get().mma==2;}
inline bool roots_rax_attention_tma_residency_requested() noexcept {return roots_rax_runtime_policy_get().residency;}
inline bool roots_rax_attention_tma_trace_requested() noexcept {return roots_rax_runtime_policy_get().trace;}
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
inline const char* roots_rax_attention_mesh_identity() noexcept {
    if(roots_rax_attention_value_early())return "mesh-hybrid-512-value2048-exp1-resident-auto-v1";
    if(!roots_rax_attention_tma_requested())return "mesh-v1";
    // Hybrid stock/TMA arithmetic must not alias an earlier forced route.
    if(roots_rax_attention_tma_auto()){
        if(roots_rax_attention_tma_residency_requested()){
            if(roots_rax_attention_tma_mma_auto())return "mesh-hybrid-512-value4096-v5-resident-auto-v1";
            return roots_rax_attention_tma_mma_requested()?"mesh-hybrid-512-value4096-v5-resident-mma-v1":"mesh-hybrid-512-value4096-v5-resident-scalar-v1";
        }
        if(roots_rax_attention_tma_mma_auto())return "mesh-hybrid-512-value4096-v5-auto-v1";
        return roots_rax_attention_tma_mma_requested()?"mesh-hybrid-512-value4096-v5-mma-v1":"mesh-hybrid-512-value4096-v5-scalar-v1";
    }
    if(roots_rax_attention_tma_residency_requested()){
        if(roots_rax_attention_tma_mma_auto())return "mesh-tma-value4096-v6-resident-auto-v2";
        return roots_rax_attention_tma_mma_requested()?"mesh-tma-value4096-v6-resident-mma-v2":"mesh-tma-value4096-v6-resident-v2";
    }
    if(roots_rax_attention_tma_mma_auto())return "mesh-tma-value4096-auto-v6";
    return roots_rax_attention_tma_mma_requested()?"mesh-tma-value4096-mma-v6":"mesh-tma-value4096-v6";
}
extern "C" bool roots_rax_attention_set(bool recursive) noexcept;
extern "C" bool roots_rax_attention_enabled() noexcept;
extern "C" bool roots_rax_attention_mesh_enabled() noexcept;
extern "C" roots_rax_attention_stats roots_rax_attention_query() noexcept;

class roots_rax_attention_scope {
    bool previous_;
public:
    explicit roots_rax_attention_scope(bool recursive) noexcept:
        previous_(roots_rax_attention_set(recursive)){}
    ~roots_rax_attention_scope(){roots_rax_attention_set(previous_);}
    roots_rax_attention_scope(const roots_rax_attention_scope&)=delete;
    roots_rax_attention_scope& operator=(const roots_rax_attention_scope&)=delete;
};

extern "C" roots::rax2::kv_mesh::memo::Table roots_rax_mesh_memo_set(roots::rax2::kv_mesh::memo::Table) noexcept;
struct roots_rax_mesh_memo_scope {
    roots::rax2::kv_mesh::memo::Table previous;
    explicit roots_rax_mesh_memo_scope(roots::rax2::kv_mesh::memo::Table table):previous(roots_rax_mesh_memo_set(table)){}
    ~roots_rax_mesh_memo_scope(){roots_rax_mesh_memo_set(previous);}
    roots_rax_mesh_memo_scope(const roots_rax_mesh_memo_scope&)=delete;
};
