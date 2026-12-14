#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace roots::rax2::policy {
inline constexpr std::uint64_t mib=1ull<<20, unlimited=UINT64_MAX;
struct Limits {
    std::uint64_t cap=unlimited;
    std::uint64_t floor=1500*mib; // AstroResidencySettings default
};
inline std::uint64_t parse_mib(std::string_view s,bool allow_auto){
    if(allow_auto&&s=="auto")return unlimited;
    if(s.empty()||s.size()>6)throw std::invalid_argument("invalid VRAM MiB policy");
    std::uint64_t n=0;
    for(char c:s){
        if(c<'0'||c>'9')throw std::invalid_argument("invalid VRAM MiB policy");
        n=n*10+unsigned(c-'0');
        if(n>65536)throw std::invalid_argument("VRAM MiB policy exceeds 65536");
    }
    return n*mib;
}
inline Limits restrict(Limits a,Limits b){
    return {std::min(a.cap,b.cap),std::max(a.floor,b.floor)};
}
inline Limits local_limits(){
    Limits p;
    if(auto* v=std::getenv("ROOTS_RAX_GPU_CAP_MIB"))p.cap=parse_mib(v,true);
    if(auto* v=std::getenv("ROOTS_RAX_VRAM_FLOOR_MIB"))p.floor=parse_mib(v,false);
    // Only the LOCAL owner/supervisor may pass resolved Axon limits.
    // No network request can increase these caps or lower this floor.
    Limits axon{unlimited,0};
    if(auto* v=std::getenv("ROOTS_RAX_AXON_CAP_MIB"))axon.cap=parse_mib(v,true);
    if(auto* v=std::getenv("ROOTS_RAX_AXON_FLOOR_MIB"))axon.floor=parse_mib(v,false);
    return restrict(p,axon);
}
inline Limits runtime_limits(Limits base,const std::filesystem::path& rule){
    if(rule.empty())return base;
    // Owner-managed local file, preferably replaced atomically.
    // If explicitly configured, missing/malformed data fails closed.
    const auto size=std::filesystem::file_size(rule);
    if(!size||size>256)throw std::runtime_error("invalid RAX runtime policy extent");
    std::ifstream in(rule,std::ios::binary);
    std::string magic,cap,floor,extra;
    if(!(in>>magic>>cap>>floor)||magic!="RAXP1"||(in>>extra))
        throw std::runtime_error("invalid RAXP1 runtime policy");
    return restrict(base,{parse_mib(cap,true),parse_mib(floor,false)});
}
struct Plan {
    std::uint64_t pool=0,available=0,cap=0,floor=0;
};
inline Plan plan(std::uint64_t free_bytes,std::uint64_t packed_bytes,std::uint64_t expert_bytes,
        std::uint64_t requested,Limits limits,std::uint64_t overhead=0){
    if(!expert_bytes||!packed_bytes||packed_bytes%expert_bytes)
        throw std::invalid_argument("invalid expert pool geometry");
    const auto reserve=limits.floor>UINT64_MAX-overhead?UINT64_MAX:limits.floor+overhead;
    const auto available=free_bytes>reserve?free_bytes-reserve:0;
    const auto cap=std::min({requested,limits.cap,packed_bytes});
    const auto pool=std::min(available,cap)/expert_bytes*expert_bytes;
    return {pool,available,cap,limits.floor};
}
inline std::uint64_t add_saturated(std::uint64_t a,std::uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;}
inline std::filesystem::path rule_path(){
    if(auto* v=std::getenv("ROOTS_RAX_RUNTIME_RULE"))return std::filesystem::path(v);
    return {};
}
} // namespace roots::rax2::policy
