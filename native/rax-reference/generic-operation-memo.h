#pragma once
#include <cstddef>
#include <cstdint>
namespace roots::rax2::generic_memo {
// Owner-scoped, stream-exclusive mapped host table. No pointers in
// serialized records. Each entry contains immutable tensor ID, op,
// exact dimensions and all activation/result bits.
inline constexpr unsigned header_words=5,max_record_words=65536;
// A tensor-local slice can have its own record width, so it need not
// inflate every other tensor's allocation to the vocabulary dimension.
// Bound only by the existing IndexedArchive maximum individual payload.
inline constexpr unsigned max_partition_record_words=64u*1024u*1024u/sizeof(std::uint32_t);
inline std::size_t extent(std::size_t nx,std::size_t ny,unsigned limit=max_record_words){
    if(limit<header_words||!nx||!ny||nx>limit-header_words||ny>limit-header_words-nx)return 0;
    return header_words+nx+ny;
}
struct View {
    std::uint32_t* records=nullptr;
    std::uint32_t* dirty=nullptr;
    std::uint64_t* counters=nullptr; // lookups,hits
    std::uint32_t* state=nullptr; // hit,record slot
    unsigned slots=0,stride=0; // stride in 32-bit words
    // Optional retained tensor-local window. The owner changes this flag
    // only at a synchronized token boundary, including CUDA graph replay.
    const std::uint32_t* enabled=nullptr;
    bool retain=false;
    // Device-local directory: avoid PCIe reads for ordinary misses.
    std::uint32_t* fingerprints=nullptr;
    // Optional device-local, decaying reuse scores for adaptive tensor tables.
    std::uint32_t* scores=nullptr;
    // Device-only owner: state has three words; word 2 is the lookup hash.
    // Ordered kernels publish to device memory, not a concurrent host reader.
    bool device_local=false;
    bool priority_retention=false;
    bool preserve_on_full=false; // elastic reference mode: never evict a learned key
    bool eligible(std::size_t nx,std::size_t ny)const noexcept{
        const auto limit=retain?max_partition_record_words:max_record_words;
        const auto n=extent(nx,ny,limit);
        return records&&dirty&&counters&&state&&slots&&n&&n<=stride&&stride<=limit;
    }
};
} // namespace roots::rax2::generic_memo
