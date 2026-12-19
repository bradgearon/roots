#pragma once
// Roots-owned CUDA KV backing. Only the pinned KV constructor opts in;
// model weights, graph scratch and CPU buffers retain their usual owners.
#include "ggml.h"
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>

struct roots_kv_vmm_owner;
struct roots_kv_vmm_stats {
    std::uint64_t reserved_bytes, committed_bytes, buffers, growth_events, fallback_buffers;
    unsigned prepared_cells;
};
struct roots_kv_vmm_index_stats {
    std::uint64_t groups=0,layers=0,ready_rows=0,retired_rows=0,invalidated_rows=0;
};
// Local owner-thread observation only. These are aggregate layer rows,
// not canonical per-head content digests or remotely transferable pointers.
struct roots_kv_vmm_row_location {
    std::uint64_t generation=0,key_address=0,value_address=0,key_bytes=0,value_bytes=0;
    std::int64_t position=-1;
    unsigned key_device=0,value_device=0;
};
// Synchronous owner-retirement callback: packed native F16 rows belong
// to the callback only. Positions/generation come from the actual ledger.
struct roots_kv_vmm_head_sample {
    std::uint64_t owner,group,generation;
    unsigned layer,head,begin,end,count,width;
    unsigned visible[4],digest[8];
    const std::int64_t* positions;
    const std::uint16_t* keys;
    const std::uint16_t* values;
    double mass,retrieval_us;
};
using roots_kv_vmm_sample_visitor=void(*)(void*,const roots_kv_vmm_head_sample&);
struct roots_kv_vmm_activity_stats {
    std::uint64_t bulk_tiles=0,guarded_tiles=0,mma_tiles=0,masked_rows=0,enabled_buffers=0,masked_bulk_tiles=0;
    std::uint64_t value_mma_tiles=0;
};

extern "C" {
roots_kv_vmm_owner* roots_kv_vmm_create();
void roots_kv_vmm_destroy(roots_kv_vmm_owner*);
roots_kv_vmm_owner* roots_kv_vmm_set_owner(roots_kv_vmm_owner*);
bool roots_kv_vmm_set_allocating(bool);
std::size_t roots_kv_vmm_required(roots_kv_vmm_owner*, unsigned cells);
bool roots_kv_vmm_commit(roots_kv_vmm_owner*, unsigned cells);
roots_kv_vmm_stats roots_kv_vmm_query(const roots_kv_vmm_owner*);
// Diagnostic only, cumulative device execution counters read at a retired
// request boundary. No per-token host readback.
roots_kv_vmm_activity_stats roots_kv_vmm_read_activity(const roots_kv_vmm_owner*);
bool roots_kv_vmm_prepare_tensor(const ggml_tensor*, unsigned cells);
bool roots_kv_vmm_index_enabled();
void roots_kv_vmm_configure_memo(roots_kv_vmm_owner*,std::size_t bytes);
void roots_kv_vmm_memo_window(roots_kv_vmm_owner*,bool);
void roots_kv_vmm_index_layer(const void* cache,unsigned layer,const ggml_tensor* k,const ggml_tensor* v,
    unsigned query_heads=0,unsigned key_heads=0);
void roots_kv_vmm_index_publish(const void* cache,const ggml_tensor* k);
void roots_kv_vmm_index_stage(const void* cache,const ggml_tensor* k,unsigned cell,std::int64_t position);
void roots_kv_vmm_index_invalidate(const void* cache,const ggml_tensor* k);
bool roots_kv_vmm_index_recover(const void* cache,const ggml_tensor* k);
void roots_kv_vmm_index_retire(roots_kv_vmm_owner*);
void roots_kv_vmm_visit_head_samples(const roots_kv_vmm_owner*,void*,roots_kv_vmm_sample_visitor);
roots_kv_vmm_index_stats roots_kv_vmm_index_query(const roots_kv_vmm_owner*);
bool roots_kv_vmm_index_resolve(const roots_kv_vmm_owner*,std::uint64_t group,unsigned layer,unsigned cell,
    std::uint64_t expected_generation,roots_kv_vmm_row_location*);
}

struct roots_kv_vmm_owner_scope {
    roots_kv_vmm_owner* previous;
    explicit roots_kv_vmm_owner_scope(roots_kv_vmm_owner* owner):previous(roots_kv_vmm_set_owner(owner)){}
    ~roots_kv_vmm_owner_scope(){roots_kv_vmm_set_owner(previous);}
    roots_kv_vmm_owner_scope(const roots_kv_vmm_owner_scope&)=delete;
};
struct roots_kv_vmm_allocation_scope {
    bool previous;
    explicit roots_kv_vmm_allocation_scope(bool eligible):previous(roots_kv_vmm_set_allocating(eligible)){}
    ~roots_kv_vmm_allocation_scope(){roots_kv_vmm_set_allocating(previous);}
    roots_kv_vmm_allocation_scope(const roots_kv_vmm_allocation_scope&)=delete;
};
