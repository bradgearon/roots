#pragma once
#include <cstddef>
#include <cstdint>
namespace roots::rax2::generic_memo {
// Owner-scoped, stream-exclusive mapped host table. No pointers in
// serialized records. Each entry contains immutable tensor ID, op,
// exact dimensions and all activation/result bits.
inline constexpr unsigned header_words=5,max_record_words=65536;
inline std::size_t extent(std::size_t nx,std::size_t ny){
    if(!nx||!ny||nx>max_record_words-header_words||ny>max_record_words-header_words-nx)return 0;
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
        const auto n=extent(nx,ny);
        return records&&dirty&&counters&&state&&slots&&n&&n<=stride&&stride<=max_record_words;
    }
};
} // namespace roots::rax2::generic_memo
