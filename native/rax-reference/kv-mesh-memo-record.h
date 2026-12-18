#pragma once
#include <cstdint>
namespace roots::rax2::kv_mesh::memo {
inline constexpr unsigned max_width=512,max_group=4,max_rows=128;
struct Digest {std::uint32_t words[8];};
struct Record {
    unsigned lock,valid,dirty,group,width;
    Digest key,content;
    float state[max_group][max_width+2];
};
// Generation stamps are transient, not persisted numerical keys.
struct CachedRow {std::uint64_t generation;Digest digest;};
inline constexpr unsigned cached_segments=64;
struct CachedSegment {unsigned begin,end;std::uint64_t generations[max_rows];Digest digest;};
struct RowCache {
    const std::uint64_t* generations=nullptr;
    CachedRow* rows=nullptr;
    unsigned cells=0,groups=0;
    CachedSegment* segments=nullptr;
};
struct Stats {unsigned long long lookups,hits,stores,contended,hashed_rows,row_digest_hits,content_digest_hits;};
inline constexpr unsigned ways=4;
struct Table {Record* records=nullptr;unsigned slots=0;Stats* stats=nullptr;};
// Retired last-query observation, not a second KV cache. Fixed trace
// geometry bounds diagnostics only, not the live context or memo extent.
inline constexpr unsigned trace_heads=128,trace_segments=64;
struct Sample {
    unsigned begin,end,valid;
    unsigned visible[4];
    Digest content;
    float maximum,denominator,mass;
};
struct Trace {
    unsigned heads,key_heads,width,segments,tokens;
    Sample samples[trace_heads*trace_segments];
};
}
