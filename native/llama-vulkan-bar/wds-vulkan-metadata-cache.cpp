// Bounded process-local parsed GGUF and tokenizer cache, b11960.
// No persistent file, no cache of weight data or GPU addresses.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <limits>
#include <memory>
#include <vector>
#include "wds-vulkan-metadata-cache.h"
#include "wds-vulkan-bar-loader.h"
#include "llama-model-loader.h"
#include "llama-vocab.h"

namespace {
using clock_type=std::chrono::steady_clock;
constexpr size_t max_prefix=32ull*1024*1024;
constexpr int64_t max_tensors=100000;
constexpr size_t cache_slots=2;
struct close_file {
    void operator()(FILE * f) const noexcept { if(f) std::fclose(f); }
};
using file_ptr=std::unique_ptr<FILE,close_file>;
struct file_key {
    DWORD volume=0, high=0, low=0;
    uint64_t bytes=0;
    FILETIME created{};
};
bool key_of(HANDLE h,file_key & k) noexcept {
    BY_HANDLE_FILE_INFORMATION info{};
    if (!h || h==INVALID_HANDLE_VALUE || GetFileType(h)!=FILE_TYPE_DISK ||
        !GetFileInformationByHandle(h,&info) ||
        (info.dwFileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_OFFLINE|
            FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE))) return false;
    // A local volume GUID is required. No UNC or unknown identities.
    wchar_t volume_path[32768];
    const DWORD len=GetFinalPathNameByHandleW(h,volume_path,DWORD(std::size(volume_path)),VOLUME_NAME_GUID);
    if (!len || len>=std::size(volume_path) || std::wcsncmp(volume_path,L"\\\\?\\Volume{",11)!=0) return false;
    k={info.dwVolumeSerialNumber,info.nFileIndexHigh,info.nFileIndexLow,
        (uint64_t(info.nFileSizeHigh)<<32)|info.nFileSizeLow,info.ftCreationTime};
    return true;
}
bool equal_key(const file_key & a,const file_key & b) noexcept {
    return a.volume==b.volume && a.high==b.high && a.low==b.low &&
        a.bytes==b.bytes && CompareFileTime(&a.created,&b.created)==0;
}
// Open the *same* file object with a share mode denying writes and
// deletion. Keep this read guard through the entire model load. If a
// writer already exists, do not use the cache. The CRT owns the handle.
file_ptr guard_file(const llama_file & source,file_key & key) {
    const int fd=source.file_id();
    if(fd<0) return {};
    auto original=reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if(!key_of(original,key) || key.bytes!=source.size()) return {};
    HANDLE h=ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,0);
    if(h==INVALID_HANDLE_VALUE) return {};
    file_key actual{};
    if(!key_of(h,actual) || !equal_key(key,actual)) {CloseHandle(h);return {};}
    const int crt=_open_osfhandle(reinterpret_cast<intptr_t>(h),_O_RDONLY|_O_BINARY);
    if(crt<0){CloseHandle(h);return {};}
    FILE * f=_fdopen(crt,"rb");
    if(!f){_close(crt);return {};}
    return file_ptr(f);
}
bool read_prefix(FILE * f,size_t bytes,std::vector<unsigned char> & dst) {
    if(!bytes || bytes>max_prefix) return false;
    try {dst.resize(bytes);} catch (...) {return false;}
    return _fseeki64(f,0,SEEK_SET)==0 && std::fread(dst.data(),1,bytes,f)==bytes;
}
struct entry {
    uint64_t generation=0,last_use=0,session=0;
    file_key key{};
    std::vector<unsigned char> prefix;
    gguf_context_ptr metadata;
    std::unique_ptr<llama_vocab> vocab;
};
thread_local std::array<entry,cache_slots> entries;
thread_local uint64_t serial=0;
thread_local wds_metadata_scope * current=nullptr;
bool cache_enabled() noexcept {
    const char * flag=std::getenv("WDS_NVME_METADATA_CACHE");
    return wds_vulkan_bar_enabled() && wds_vulkan_pool_session() &&
        (!flag || std::strcmp(flag,"0")!=0);
}
entry * find_entry(const file_key & key,uint64_t session) {
    for(auto & e:entries) if(e.generation && e.session==session && equal_key(e.key,key)) return &e;
    return nullptr;
}
entry * allocate_entry(const file_key & key,uint64_t session,std::vector<unsigned char> && prefix) {
    auto * e=&*std::min_element(entries.begin(),entries.end(),[](const entry & a,const entry & b){return a.last_use<b.last_use;});
    *e=entry{};
    e->generation=++serial;
    if(!e->generation) { *e=entry{};return nullptr; }
    e->last_use=e->generation;e->session=session;e->key=key;e->prefix=std::move(prefix);
    return e;
}
// gguf_init_from_reader(no_alloc=true) uses the same construction.
// Rebuild metadata-only tensors rather than reusing a mutable ctx or
// pointers to a previous model's tensors. The stock loader revalidates
// every tensor's file offset and size against the newly opened file.
ggml_context_ptr make_tensor_directory(const gguf_context * meta) {
    const int64_t n=gguf_get_n_tensors(meta);
    if(n<=0 || n>max_tensors || uint64_t(n)>SIZE_MAX/ggml_tensor_overhead()) return {};
    ggml_init_params p{};
    p.mem_size=size_t(n)*ggml_tensor_overhead();p.no_alloc=true;
    ggml_context_ptr ctx(ggml_init(p));
    if(!ctx) return {};
    for(int64_t i=0;i<n;++i) {
        auto * t=ggml_new_tensor(ctx.get(),gguf_get_tensor_type(meta,i),GGML_MAX_DIMS,gguf_get_tensor_ne(meta,i));
        if(!t || ggml_nbytes(t)!=gguf_get_tensor_size(meta,i)) return {};
        ggml_set_name(t,gguf_get_tensor_name(meta,i));
    }
    return ctx;
}
double milliseconds(clock_type::duration duration) noexcept {
    return std::chrono::duration<double,std::milli>(duration).count();
}
}
struct wds_metadata_scope::state {
    bool enabled=false,metadata_hit=false,vocab_hit=false,published=false;
    uint64_t session=0;
    size_t prefix_bytes=0,invalidations=0;
    double prefix_ms=0;
    file_ptr guard;
    entry * selected=nullptr;
    clock_type::time_point last=clock_type::now();
};
wds_metadata_scope::wds_metadata_scope():previous(current) {
    current=this;
    if(!previous && wds_vulkan_bar_enabled()) {
        try {
            p=std::make_unique<state>();
            p->enabled=cache_enabled();p->session=wds_vulkan_pool_session();
        } catch (...) {}
    }
}
wds_metadata_scope::~wds_metadata_scope() {
    if(p) {
        std::fprintf(stderr,"WDS Vulkan metadata cache: enabled=%d metadata_hit=%d vocab_hit=%d published=%d prefix_bytes=%zu prefix_ms=%.3f invalidations=%zu\n",
            int(p->enabled),int(p->metadata_hit),int(p->vocab_hit),int(p->published),
            p->prefix_bytes,p->prefix_ms,p->invalidations);
        std::fflush(stderr);
    }
    current=previous;
}
void wds_metadata_scope::phase(const char * name) noexcept {
    if(!p) return;
    const auto now=clock_type::now();
    std::fprintf(stderr,"WDS Vulkan model phase: phase=%s ms=%.3f\n",name,milliseconds(now-p->last));
    p->last=clock_type::now();
}
bool wds_metadata_active() noexcept {
    return current && current->p && current->p->enabled && !current->p->guard;
}
bool wds_metadata_read(const llama_file & file,gguf_context_ptr & meta,ggml_context ** ctx) {
    if(!wds_metadata_active() || !ctx || *ctx || meta) return false;
    auto & s=*current->p;
    file_key key{};
    // No path-based reopen or cached file descriptor. Read from the
    // exact file the stock loader will use for mappings and weights.
    s.guard=guard_file(file,key);
    if(!s.guard) return false;
    auto * e=find_entry(key,s.session);
    if(e) {
        std::vector<unsigned char> actual;
        const auto start=clock_type::now();
        const bool equal=read_prefix(s.guard.get(),e->prefix.size(),actual) && actual==e->prefix;
        s.prefix_ms+=milliseconds(clock_type::now()-start);
        s.prefix_bytes=e->prefix.size();
        if(equal && e->metadata) {
            auto directory=make_tensor_directory(e->metadata.get());
            if(directory) {
                meta=std::move(e->metadata);*ctx=directory.release();
                e->last_use=++serial;s.selected=e;s.metadata_hit=true;
                return true;
            }
        }
        // Any mismatch or interrupted previous load removes its
        // vocabulary too. Do not associate stale tokenizer state with
        // a new parsed header, even if the filename is unchanged.
        *e=entry{};++s.invalidations;
    }
    if(_fseeki64(s.guard.get(),0,SEEK_SET)!=0) return true;
    meta.reset(gguf_init_from_file_ptr(s.guard.get(),{true,ctx}));
    if(!meta) return true;
    // First version caches only single-file models. Split headers still
    // follow all upstream validation and loading; no partial cache hit.
    const auto n=gguf_get_n_tensors(meta.get());
    const auto bytes=gguf_get_data_offset(meta.get());
    if(n<=0 || n>max_tensors || bytes>key.bytes ||
        gguf_find_key(meta.get(),"split.count")>=0) return true;
    std::vector<unsigned char> prefix;
    const auto start=clock_type::now();
    const bool ok=read_prefix(s.guard.get(),bytes,prefix);
    s.prefix_ms+=milliseconds(clock_type::now()-start);
    if(ok) {s.prefix_bytes=bytes;s.selected=allocate_entry(key,s.session,std::move(prefix));}
    return true;
}
uint64_t wds_metadata_load_vocab(llama_vocab & vocab,llama_model_loader & ml,const LLM_KV & kv) {
    auto * s=current&&current->p?current->p.get():nullptr;
    auto * e=s&&s->enabled&&ml.files.size()==1&&ml.kv_overrides.empty()?s->selected:nullptr;
    if(e && s->metadata_hit && e->vocab && vocab.wds_cacheable() && e->vocab->wds_cacheable()) {
        vocab.wds_swap_cached(*e->vocab);
        e->vocab.reset();
        s->vocab_hit=true;
    } else {
        vocab.load(ml,kv);
    }
    return e && vocab.wds_cacheable()?e->generation:0;
}
void wds_metadata_publish(llama_model_loader & ml) noexcept {
    auto * s=current&&current->p?current->p.get():nullptr;
    if(!s || !s->selected || !ml.metadata_ptr || ml.files.size()!=1 ||
       !ml.kv_overrides.empty()) return;
    // The successful model no longer needs the loader's parsed GGUF.
    // Upstream frees it at this point. Leave ml.metadata valid through
    // the rest of its destruction by retaining the actual same object.
    s->selected->metadata=std::move(ml.metadata_ptr);
    s->published=true;
}
void wds_metadata_return_vocab(llama_vocab & vocab,uint64_t session,uint64_t generation) noexcept {
    if(!session || session!=wds_vulkan_pool_session() || !generation || !vocab.wds_cacheable()) return;
    for(auto & e:entries) {
        if(e.session!=session || e.generation!=generation || !e.metadata) continue;
        try {
            auto idle=std::make_unique<llama_vocab>();
            vocab.wds_swap_cached(*idle);
            e.vocab=std::move(idle);
        } catch (...) {}
        return;
    }
}
void wds_metadata_reset() noexcept {
    for(auto & e:entries) e=entry{};
}
