#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
namespace roots::rax2::mesh::services {
// This service describes geometry and bounded work; backend adapters own
// descriptors, native barriers, streams and actual device allocations.
struct Geometry {
    unsigned tokens=0,heads=0,key_heads=0,width=0,value_width=0;
};
struct Capabilities {
    unsigned processors=0,subgroup=32,shared_bytes=0;
    bool async_tiles=false,matrix_score=false;
};
struct TilePlan {
    unsigned group=1,rows=0,slots=2,consumer_warps=0,threads=0;
    bool matrix_score=false,matrix_value=false;
};
inline constexpr unsigned query_group(unsigned ratio)noexcept{
    return !ratio?1:ratio<=4?ratio:ratio%4==0?4:ratio%2==0?2:1;
}
inline constexpr unsigned supply_threads(unsigned group,bool fingerprint=true)noexcept{
    const unsigned live=(group+1)*32;
    return fingerprint&&live<128?128:live;
}
// A compact tile directory entry is published with the native copy-ready
// fence. Bits correspond to logical rows, not physical residency.
struct TileVisibility {std::uint32_t rows;};
inline constexpr bool row_visible(std::uint32_t rows,unsigned row)noexcept{
    return row<32&&((rows>>row)&1u)!=0;
}
inline constexpr unsigned row_bytes(unsigned width,bool quant)noexcept{
    return quant?width/32*34:width*2;
}
inline TilePlan plan_tiles(Geometry g,Capabilities c,bool quant,unsigned value_min_tokens=4096)noexcept{
    TilePlan p{};
    if(!g.key_heads||!g.heads||g.heads%g.key_heads||!g.width||!c.async_tiles)return p;
    p.group=query_group(g.heads/g.key_heads);
    p.consumer_warps=p.group; // exactly the consumers with a live head
    p.threads=supply_threads(p.consumer_warps); // retain 128 lanes for fingerprint work
    // Retain the proven MMA tile ABI. Scalar 32-row tiles are bounded
    // by warp width and a conservative 32 KiB K/V double-buffer budget.
    p.matrix_score=c.matrix_score&&!quant;
    p.rows=g.width==512&&!quant?8:16;
    // Four heads share a single value matrix. Bound extra shared
    // memory to the 128-wide first implementation.
    p.matrix_value=p.matrix_score&&p.group==4&&g.width==128&&g.value_width==128&&
        c.shared_bytes>=32768&&g.tokens>=std::max(2048u,value_min_tokens);
    const auto budget=std::min(c.shared_bytes?c.shared_bytes:32768u,32768u);
    if(!p.matrix_score&&!quant&&g.width<=128&&g.tokens>=2048&&
        std::uint64_t(32)*row_bytes(g.width,quant)*2*p.slots<=budget)
        p.rows=32;
    return p;
}
// Model-wide admission, before expert pool sizing. Never reserve a
// second virtual-context-sized cache. Defaults are intentionally small.
struct MemoPlan {std::uint64_t segment_bytes=0,row_bytes=0;};
inline MemoPlan plan_memo(std::uint64_t available,std::uint64_t floor,
        std::uint64_t requested)noexcept{
    constexpr std::uint64_t MiB=1024*1024;
    if(available<=floor||!requested)return {};
    const auto spare=available-floor;
    if(spare<128*MiB)return {};
    const auto segment=std::min(requested,spare/64);
    if(segment<MiB)return {};
    return {segment,std::min(16*MiB,spare/64)};
}
inline constexpr bool memo_prefill(std::size_t tokens)noexcept{
    return tokens>=16;
}
// One visibility directory per query row, not per query-head group.
struct VisibilityRange {int begin=0,end=0;};
inline constexpr bool share_visibility(unsigned tokens,unsigned groups,unsigned segments)noexcept{
    return tokens>=1024&&groups>=4&&segments>0;
}
inline unsigned segments(Geometry g,unsigned groups,unsigned processors,
        unsigned target_rows,unsigned max_rows,unsigned max_segments,
        std::size_t scratch_budget,unsigned override_count=0)noexcept{
    if(!g.tokens||!g.heads||!g.value_width||!groups||!target_rows||!max_segments)return 1;
    const unsigned useful=1+(g.tokens-1)/target_rows;
    const unsigned occupancy=processors?1+(processors-1)/groups:32;
    const unsigned minimum=max_rows?1+(g.tokens-1)/max_rows:1;
    const std::uint64_t state=std::uint64_t(g.heads)*(std::uint64_t(g.value_width)+2)*4;
    const auto budget=state?std::min<std::uint64_t>(scratch_budget/state,max_segments):1;
    const auto target=override_count?override_count:std::min(useful,occupancy);
    return std::max(1u,std::min({g.tokens,max_segments,unsigned(budget),std::max(target,minimum)}));
}
}
