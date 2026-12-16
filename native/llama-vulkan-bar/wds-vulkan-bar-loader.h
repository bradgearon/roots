#pragma once
#include <cstddef>
#include <chrono>
#include <memory>
#include <future>
#include <vector>
#include "ggml-cpp.h"
#include <unordered_map>
struct llama_file;
struct llama_model_loader;
// Read envelope metadata belongs to this load only. Owner is the actual
// GGML buffer, never a cached address from an earlier process.
struct wds_nvme_extent {
    size_t sector=0, file_start=0, reserved=0, valid=0, prefix=0, gpu_start=0;
    ggml_backend_buffer_t owner=nullptr;
};
// Per-load, same-thread index. Do not alter llama_model_loader's layout.
// Scoped around load_tensors, which performs allocation and synchronous IO.
struct wds_sector_scope {
    std::unordered_map<const ggml_tensor *,wds_nvme_extent> extents;
    wds_sector_scope * previous=nullptr;
    std::chrono::steady_clock::time_point started;
    wds_sector_scope();
    ~wds_sector_scope();
    wds_sector_scope(const wds_sector_scope &)=delete;
    wds_sector_scope & operator=(const wds_sector_scope &)=delete;
};
void wds_vulkan_trace(const char * stage);
void wds_roots_startup_stage(const char * stage);
bool wds_vulkan_bar_allocate(llama_model_loader &,ggml_context *,ggml_backend_buffer_type_t,std::vector<ggml_backend_buffer_ptr> &);
bool wds_vulkan_bar_enabled();
std::future<int> wds_startup_prepare_ingress(ggml_backend_dev_t);
void wds_startup_join_ingress(std::future<int>&);
struct wds_rootsmap_host_range { size_t offset; ggml_tensor * tensor; };
// Only plain CPU storage is eligible, not packed/reordered CPU backends.
bool wds_rootsmap_cpu_allocate(ggml_backend_buffer_type_t);
bool wds_rootsmap_host_tensor(const ggml_tensor *);
// Single-file explicitly selected original/map pair, all destinations
// already allocated, synchronous completion before the caller publishes.
bool wds_rootsmap_host_load(const llama_file &,const std::vector<wds_rootsmap_host_range> &);
// Owner-thread scope across all model contexts. Future destruction joins
// on cancellation/exception, before the model or original file is freed.
struct wds_early_layer_spec {
    // wo, ffn_norm, ffn_up, ffn_gate, ffn_down, optional rope_freqs
    std::vector<ggml_tensor*> weights;
    int head_dim=0,heads=0,kv_heads=0,ctx_orig=0;
    float eps=0,base=0,scale=1,ext_factor=0,attn_factor=1,beta_fast=32,beta_slow=1,kq_scale=0;
    float temp_scale=0,temp_offset=0;
    uint32_t temp_length=0;
    bool temp_pow=false;
    // Diagnostic-only Qwen2: weights[5..7] are Q/K/V bias dependencies.
    bool qwen2_biases=false;
};
struct wds_early_chain_spec {
    std::vector<ggml_tensor*> qkv;
    wds_early_layer_spec layer;
};
// Shared ownership keeps the small device-local K/V allocation alive through
// graph construction and request execution, independently of model ingress.
struct wds_early_resident_kv {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor* k=nullptr;
    ggml_tensor* v=nullptr;
    ggml_tensor* activation=nullptr;
};
using wds_early_kv_ptr=std::shared_ptr<wds_early_resident_kv>;
size_t wds_early_activation_elements(const std::vector<float>&,const wds_early_kv_ptr&);
void wds_early_activation_materialize(std::vector<float>&,const wds_early_kv_ptr&);
size_t wds_early_kv_elements(const std::vector<float>&,const wds_early_kv_ptr&);
void wds_early_kv_place(ggml_backend_sched_t,const wds_early_kv_ptr&,ggml_tensor*,ggml_tensor*);
void wds_early_kv_install(size_t,const std::vector<float>&,const wds_early_kv_ptr&,ggml_tensor*,ggml_tensor*);
// Exact, selected final prompt row. KV stays in the ordinary F32 publication format.
struct wds_early_logits_result {
    size_t layer=0;
    wds_early_chain_spec spec;
    ggml_tensor* norm_weight=nullptr;
    ggml_tensor* output_weight=nullptr;
    std::vector<float> embedding,kv,logits;
    wds_early_kv_ptr resident_kv;
};
struct wds_rootsmap_host_scope {
    wds_rootsmap_host_scope * previous=nullptr;
    const llama_file * original=nullptr;
    std::vector<wds_rootsmap_host_range> plan;
    std::future<bool> task;
    bool loaded=false, joined=false, shared_pending=false, shared_used=false;
    std::unordered_map<const ggml_tensor *,bool> publication;
    // Gemma raw QKV ingress diagnostic. No live prefix substitution.
    ggml_tensor* rax_ingress_embedding=nullptr;
    std::vector<ggml_tensor*> rax_ingress_weights;
    std::vector<int32_t> rax_ingress_tokens;
    float rax_ingress_eps=0,rax_ingress_scale=1;
    std::vector<int32_t> early_prompt_tokens;
    std::vector<ggml_tensor*> early_qkv_weights;
    float early_qkv_eps=0;
    wds_early_layer_spec early_layer;
    std::vector<wds_early_chain_spec> early_chain;
    std::vector<std::vector<float>> early_chain_rows;
    std::vector<std::vector<float>> early_prefix_kv;
    std::unordered_map<size_t,wds_early_kv_ptr> early_resident_kv;
    std::vector<float> early_chain_trace_qkv,early_chain_trace_attention,early_chain_trace_rope;
    std::vector<float> early_qkv_rows;
    std::vector<float> early_layer_rows;
    std::vector<float> early_prompt_rows;
    const ggml_tensor* early_prompt_weight=nullptr;
    wds_early_logits_result early_first_logits;
    ggml_backend_ptr early_gpu_backend;
    void prepare_first_logits();
    void publish_early_prompt(const ggml_tensor* weight);
    void require_publication() const;
    std::chrono::steady_clock::time_point started;
    wds_rootsmap_host_scope(llama_model_loader &,const std::vector<ggml_context *> &,bool mlock);
    ~wds_rootsmap_host_scope();
    wds_rootsmap_host_scope(const wds_rootsmap_host_scope &)=delete;
    wds_rootsmap_host_scope & operator=(const wds_rootsmap_host_scope &)=delete;
    bool active()const{return task.valid()||shared_pending;}
    bool join();
};
// Exact model-weight identity and full token sequence; no partial hits.
const ggml_tensor* wds_early_qkv_find_weight(const int32_t*,size_t,const ggml_tensor*,const ggml_tensor*,const ggml_tensor*,const ggml_tensor*);
bool wds_early_qkv_lookup(const ggml_tensor*,const int32_t*,size_t,const ggml_tensor*,const ggml_tensor*,const ggml_tensor*,const ggml_tensor*,std::vector<float>*);
const ggml_tensor* wds_early_layer_find_weight(const int32_t*,size_t,const ggml_tensor*,const ggml_tensor*,const wds_early_layer_spec&);
bool wds_early_chain_trace_lookup(const ggml_tensor*,const int32_t*,size_t,std::vector<float>*,std::vector<float>*,std::vector<float>* rope=nullptr);
// Only true while constructing an actual applied request graph, never reserve graphs.
inline thread_local bool wds_early_prefix_request_graph=false;
bool wds_early_prefix_lookup(const ggml_tensor*,const int32_t*,size_t,size_t,const wds_early_chain_spec&,std::vector<float>*,std::vector<float>*,wds_early_kv_ptr* resident=nullptr);
bool wds_early_first_logits_lookup(const ggml_tensor*,const int32_t*,size_t,size_t,
    const wds_early_chain_spec&,const ggml_tensor*,const ggml_tensor*,wds_early_logits_result*);
void wds_early_first_logits_compare(const ggml_tensor*,const int32_t*,size_t,ggml_tensor*);
bool wds_early_chain_lookup(const ggml_tensor*,const int32_t*,size_t,size_t,std::vector<float>*);
bool wds_early_layer_lookup(const ggml_tensor*,const int32_t*,size_t,std::vector<float>*);
bool wds_early_prompt_lookup(const ggml_tensor*,const int32_t*,size_t,std::vector<float>*);
void wds_early_prompt_forget(const ggml_tensor*) noexcept;
bool wds_rootsmap_host_load_or_join(const llama_file &,const std::vector<wds_rootsmap_host_range> &);
uint64_t wds_vulkan_pool_session();
void wds_vulkan_pool_recycle(uint64_t session,ggml_backend_buffer_ptr & buffer) noexcept;
void wds_vulkan_pool_trim_unused(uint64_t session) noexcept;
class wds_vulkan_bar_loader {
public:
    wds_vulkan_bar_loader();
    ~wds_vulkan_bar_loader();
    wds_vulkan_bar_loader(const wds_vulkan_bar_loader &) = delete;
    wds_vulkan_bar_loader & operator=(const wds_vulkan_bar_loader &) = delete;
    // Schedule only already-owned mapped weights. No IO survives a call
    // to flush(); the caller retains the model buffers and source mappings.
    bool enqueue(const llama_file &, size_t offset, ggml_tensor *, size_t bytes, const void * reference, size_t & completed);
    size_t flush();
    void context(bool mmap,bool mlock,bool check);
    void rejected_by_hook();
private:
    struct impl;
    std::unique_ptr<impl> p;
};
