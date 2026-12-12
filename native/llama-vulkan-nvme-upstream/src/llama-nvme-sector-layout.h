#pragma once
// Pure checked arithmetic for a private, sector-rounded GPU weight slot.
// The index is derived from GGUF metadata; no persistent pointer/cache.
// Every slot owns its weight bytes. Neighboring slots may share a sector
// only when its original file bytes map to identical GPU addresses.
#include <cstddef>
#include <cstdint>
#include <limits>
namespace llama_nvme_sector {
inline bool power2(size_t n) noexcept { return n && !(n&(n-1)); }
inline bool add(size_t a,size_t b,size_t & out) noexcept {
    if (b>SIZE_MAX-a) return false;
    out=a+b; return true;
}
inline bool round_up(size_t n,size_t a,size_t & out) noexcept {
    if (!power2(a)) return false;
    const size_t pad=(a-n%a)%a;
    return add(n,pad,out);
}
struct slot {
    size_t file_start=0, prefix=0, reserved=0, valid=0, gpu_start=0, tensor_offset=0, end=0;
};
inline bool plan(size_t file_offset,size_t bytes,size_t file_size,size_t sector,
                 size_t backend_alignment,size_t cursor,size_t capacity,slot & out) noexcept {
    out={};
    if (!power2(sector)||!power2(backend_alignment)||!bytes ||
        file_offset>file_size||bytes>file_size-file_offset) return false;
    const size_t start=file_offset&~(sector-1), prefix=file_offset-start;
    if (prefix%backend_alignment) return false;
    // When backend alignment is stricter than a sector, prefix is zero
    // for compatible offsets. Allocate at the larger alignment.
    size_t need=0,reserved=0,gpu=0,end=0;
    const size_t align=sector>backend_alignment?sector:backend_alignment;
    if (!add(prefix,bytes,need)||!round_up(need,sector,reserved) ||
        !round_up(cursor,align,gpu)||!add(gpu,reserved,end)||end>capacity) return false;
    if ((gpu+prefix)%backend_alignment) return false;
    const size_t available=file_size-start;
    out={start,prefix,reserved,available<reserved?available:reserved,gpu,gpu+prefix,end};
    return true;
}
// Extend the preceding allocation's linear file->GPU mapping. Logical
// weights must be disjoint and ordered. Sector envelopes may overlap
// only because the *same* file bytes land at the same addresses.
// The caller proves common shard, buffer and sector geometry.
inline bool pack_after(const slot & prev,size_t prev_file_offset,size_t prev_bytes,
                       size_t file_offset,size_t bytes,size_t file_size,size_t sector,
                       size_t backend_alignment,size_t cursor,size_t capacity,slot & out) noexcept {
    slot next{};
    size_t previous_weight_end=0,previous_sector_end=0;
    if (!prev.reserved || prev.end!=cursor || !prev_bytes ||
        !add(prev_file_offset,prev_bytes,previous_weight_end) ||
        previous_weight_end>file_offset ||
        !add(prev.file_start,prev.reserved,previous_sector_end) ||
        !plan(file_offset,bytes,file_size,sector,backend_alignment,0,SIZE_MAX,next) ||
        next.file_start<prev.file_start || next.file_start>previous_sector_end) return false;
    size_t gpu=0,end=0,tensor=0;
    if (!add(prev.gpu_start,next.file_start-prev.file_start,gpu) ||
        !add(gpu,next.reserved,end) || end<cursor || end>capacity ||
        !add(gpu,next.prefix,tensor) || tensor%backend_alignment ||
        gpu%sector) return false;
    next.gpu_start=gpu;next.tensor_offset=tensor;next.end=end;
    out=next;
    return true;
}
}
