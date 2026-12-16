#pragma once
// This header is included only by the pinned Windows Vulkan server.
// Scope of the real pool owner is the main server instance thread.
#include "wds-server-retention.h"
#include "wds-vulkan-pool-api.h"
#include "common.h"
#include "ggml-backend.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <iterator>
#include <stdexcept>

namespace wds_server {
inline void log_pool(const char * event) noexcept {
    llama_wds_vulkan_pool_stats s{};
    if(!llama_wds_vulkan_pool_get_stats(&s)) return;
    std::fprintf(stderr,"WDS Vulkan server residency: event=%s retained_bytes=%llu hits=%llu misses=%llu reused_bytes=%llu fresh_bytes=%llu evicted_bytes=%llu returned_buffers=%llu\n",
        event,(unsigned long long)s.retained_bytes,(unsigned long long)s.hits,
        (unsigned long long)s.misses,(unsigned long long)s.reused_bytes,
        (unsigned long long)s.fresh_bytes,(unsigned long long)s.evicted_bytes,
        (unsigned long long)s.returned_buffers);
    std::fflush(stderr);
}
inline bool active() noexcept {
    llama_wds_vulkan_pool_stats s{};
    return llama_wds_vulkan_pool_get_stats(&s)!=0;
}
inline void trim(const char * event) noexcept {
    if(!active()) return;
    llama_wds_vulkan_pool_trim();
    log_pool(event);
}
inline bool eligible(const common_params & p,bool router_child,bool embedded) noexcept {
    return !router_child && !embedded && on("WDS_LLAMA_VULKAN_BAR") &&
        p.sleep_idle_seconds>0 && !p.fit_params && !p.embedding &&
        p.devices.size()==2 && p.devices[0] && !p.devices[1] &&
        ggml_backend_dev_type(p.devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU &&
        std::strncmp(ggml_backend_dev_name(p.devices[0]),"Vulkan",6)==0 &&
        p.n_gpu_layers!=0 && p.split_mode==LLAMA_SPLIT_MODE_NONE &&
        p.load_mode==LLAMA_LOAD_MODE_MMAP &&
        p.mmproj.empty() && !p.speculative.has_dft() && !p.speculative.has_synth() &&
        std::all_of(p.speculative.types.begin(),p.speculative.types.end(),
                    [](auto t){return t==COMMON_SPECULATIVE_TYPE_NONE;}) &&
        p.lora_adapters.empty() && p.control_vectors.empty() &&
        p.kv_overrides.empty() &&
        std::all_of(p.tensor_buft_overrides.begin(),p.tensor_buft_overrides.end(),
                    [](const auto & item){return !item.pattern;}) &&
        p.slot_save_path.empty() && p.cache_ram_mib==0 &&
        !flag("ROOTS_KV_PAGE_MODE") && !flag("ROOTS_KV_PAGE_DIR") &&
        !flag("ROOTS_QUEST_PAGES");
}
class owner {
    HANDLE guard=INVALID_HANDLE_VALUE;
    bool started=false;
public:
    owner()=default;
    owner(const owner &)=delete;
    owner & operator=(const owner &)=delete;
    ~owner() {
        // Declaration precedes server_context, so this runs after all
        // inference/slot/model destruction, on the same lifecycle thread.
        if(started && active()) {trim("shutdown_trimmed");llama_wds_vulkan_pool_end();}
        if(guard!=INVALID_HANDLE_VALUE) CloseHandle(guard);
    }
    bool begin(common_params & p,bool router_child,bool embedded) {
        const auto cfg=settings();
        auto reject=[](const char * why){
            std::fprintf(stderr,"WDS Vulkan server residency rejected: reason=%s\n",why);
            std::fflush(stderr);return false;
        };
        if(!cfg.valid) return reject("invalid_budget_or_warm_seconds");
        if(!cfg.enabled()) return true;
        if(!eligible(p,router_child,embedded)) return reject("unsupported_server_configuration");
        // The server caches chat-template/token metadata across stock
        // sleep/wake. Freeze the single original model file's identity
        // for the whole session, not just each individual read.
        try {
            const auto path=std::filesystem::u8path(p.model.path);
            if(!path.is_absolute() || path.empty()) return reject("absolute_local_model_required");
            guard=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(guard==INVALID_HANDLE_VALUE) return reject("model_read_guard_unavailable");
            BY_HANDLE_FILE_INFORMATION info{};
            wchar_t resolved[32768];
            const DWORD n=GetFinalPathNameByHandleW(guard,resolved,DWORD(std::size(resolved)),VOLUME_NAME_GUID);
            if(!n || n>=std::size(resolved) || std::wcsncmp(resolved,L"\\\\?\\Volume{",11)!=0 ||
               GetFileType(guard)!=FILE_TYPE_DISK || !GetFileInformationByHandle(guard,&info) ||
               (info.dwFileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_OFFLINE|FILE_ATTRIBUTE_COMPRESSED|
                   FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE))) return reject("nonlocal_or_unsupported_model");
            // A stable volume-GUID final path avoids drive-letter and
            // junction retargeting between sleep and wake. Alias remains
            // the original configured name. ggml_fopen uses UTF-8 paths.
            const auto utf8=std::filesystem::path(resolved).u8string();
            p.model.path.assign(utf8.begin(),utf8.end());
        } catch (...) {return reject("invalid_model_path");}
        auto * reg=ggml_backend_dev_backend_reg(p.devices[0]);
        if(!reg || !ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_pool_status_v7"))
            return reject("missing_pool_backend_callback");
        if(!llama_wds_vulkan_pool_begin(cfg.budget_bytes())) return reject("pool_begin_failed");
        started=true;
        if(const char* profile=std::getenv("WDS_NVME_PREWARM_BUFFER_BYTES")){
            if(on("WDS_LLAMA_VULKAN_BAR_VERIFY")||
               !llama_wds_vulkan_pool_prepare(ggml_backend_dev_name(p.devices[0]),profile))
                return reject("explicit_startup_prewarm_failed");
        }
        std::fprintf(stderr,"WDS Vulkan server residency: event=begin budget_bytes=%llu warm_seconds=%llu\n",
            (unsigned long long)cfg.budget_bytes(),(unsigned long long)cfg.warm_seconds);
        std::fflush(stderr);return true;
    }
    bool validate(const llama_model * model) const noexcept {
        if(!started) return true;
        char split[64]{};
        const bool ok=model && !llama_model_has_encoder(model) && llama_model_has_decoder(model) &&
            llama_model_meta_val_str(model,"split.count",split,sizeof(split))<0;
        if(!ok) {
            std::fprintf(stderr,"WDS Vulkan server residency rejected: reason=single_file_decoder_required\n");
            std::fflush(stderr);
        }
        return ok;
    }
};
}
