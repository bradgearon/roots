#pragma once
#include "ggml-cpp.h"
#include <cstdint>
#include <memory>
struct llama_file;
struct llama_model_loader;
struct llama_vocab;
struct LLM_KV;

// Only the exclusive pool lifecycle thread may use this cache. Every
// new load validates the original GGUF header bytes, creates fresh
// metadata tensors, and follows the regular weight load path.
struct wds_metadata_scope {
    struct state;
    std::unique_ptr<state> p;
    wds_metadata_scope * previous=nullptr;
    wds_metadata_scope();
    ~wds_metadata_scope();
    wds_metadata_scope(const wds_metadata_scope &)=delete;
    wds_metadata_scope & operator=(const wds_metadata_scope &)=delete;
    void phase(const char * name) noexcept;
};
bool wds_metadata_active() noexcept;
// True means parsed from the same guarded file or taken from its
// exact-prefix cache. Null metadata then means the real parse failed.
bool wds_metadata_read(const llama_file & file,gguf_context_ptr & meta,ggml_context ** ctx);
uint64_t wds_metadata_load_vocab(llama_vocab & vocab,llama_model_loader & ml,const LLM_KV & kv);
void wds_metadata_publish(llama_model_loader & ml) noexcept;
void wds_metadata_return_vocab(llama_vocab & vocab,uint64_t session,uint64_t generation) noexcept;
void wds_metadata_reset() noexcept;
