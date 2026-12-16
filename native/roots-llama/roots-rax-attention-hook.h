#pragma once
#include <cstdint>

// Independent RAX Attention Evaluation policy and dispatch telemetry.
// Set only before creating a model/context, restore after graph retirement.
// Counts are host submissions (captured graphs may execute many times).
struct roots_rax_attention_stats {
    std::uint64_t submitted_nodes=0, fallback_nodes=0, submitted_pages=0;
    std::uint64_t mesh_nodes=0, mesh_segments=0;
};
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
