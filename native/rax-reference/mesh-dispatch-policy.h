#pragma once
#include <cstring>
namespace roots::rax2::mesh_dispatch {
// A conservative initial crossover, not a measured stock-vs-TMA result.
// GGML publishes padded KV extents; never read a mask on the host to
// choose a kernel or introduce a graph replay synchronization.
// The independent supply and grouped reduction can serve short decode.
// This is a policy heuristic, not a measured crossover.
inline constexpr int auto_min_extent=512;
enum class Mode { scalar, forced_tma, automatic };
inline Mode mode(const char* setting,const char* attention) noexcept {
    if(setting){
        if(std::strcmp(setting,"1")==0)return Mode::forced_tma;
        if(std::strcmp(setting,"auto")==0)return Mode::automatic;
        return Mode::scalar;
    }
    return attention&&std::strcmp(attention,"mesh")==0?Mode::automatic:Mode::scalar;
}
inline bool prefer_stock(Mode m,int extent,int rows) noexcept {
    return m==Mode::automatic&&(extent<auto_min_extent||rows!=1);
}
inline bool auto_mma(const char* setting,Mode m) noexcept {
    return setting?std::strcmp(setting,"auto")==0:m==Mode::automatic;
}
inline constexpr bool mma_geometry(int dk,int query_heads,int key_heads) noexcept {
    return (dk==128||dk==256)&&key_heads>0&&query_heads/key_heads>=2;
}
}
