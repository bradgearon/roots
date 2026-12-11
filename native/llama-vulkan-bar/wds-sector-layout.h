#pragma once
// Pure checked arithmetic for a private, sector-rounded GPU weight slot.
// The index is derived from GGUF metadata; no persistent pointer/cache.
// Every slot owns all bytes it can receive, including file-side padding.
#include <cstddef>
#include <cstdint>
#include <limits>
namespace wds_sector {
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
}
