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
struct roots_kv_vmm_activity_stats {
    std::uint64_t bulk_tiles=0,guarded_tiles=0,mma_tiles=0,masked_rows=0,enabled_buffers=0,masked_bulk_tiles=0;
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
