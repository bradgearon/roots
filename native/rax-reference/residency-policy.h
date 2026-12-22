#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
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
// Memo budgets are local owner configuration, not VRAM policy or HTTP
// input. No arbitrary MiB ceiling; check integer/addressable extent.
inline std::uint64_t parse_memo_mib(std::string_view s){
    if(s.empty())throw std::invalid_argument("empty memo MiB budget");
    constexpr auto max=UINT64_MAX/mib;
    std::uint64_t n=0;
    for(char c:s){
        if(c<'0'||c>'9'||n>(max-unsigned(c-'0'))/10)
            throw std::invalid_argument("invalid or overflowing memo MiB budget");
        n=n*10+unsigned(c-'0');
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
// A resize decision is a binding upper bound for the next epoch.
// A fresh post-release VRAM sample can REDUCE it, never increase it.
inline std::uint64_t epoch_pool(const Plan& fresh,std::uint64_t ceiling,std::uint64_t one){
    if(!one)throw std::invalid_argument("zero expert size");
    return std::min(fresh.pool,ceiling)/one*one;
}
// Whole-pool replacement is expensive and CUDA/WDDM free-memory
// estimates can change across allocation and release. Shrink promptly,
// allow growth only after a cooldown and sustained useful headroom.
// Each pending command has a monotone shrink sequence. Only actual
// budget exhaustion (or segment granularity) selects mapped-only.
class PoolResize {
    std::uint64_t hold_until_=0,stable_since_=0,stable_target_=0;
    unsigned shrink_attempts_=0;
    static constexpr std::uint64_t cooldown_ms_=60000,stable_ms_=5000;
    static constexpr std::uint64_t min_growth_=256*mib,slack_=128*mib;
    void clear_growth(){stable_since_=stable_target_=0;}
    void hold(std::uint64_t now){
        hold_until_=add_saturated(now,cooldown_ms_);clear_growth();
    }
public:
    std::optional<std::uint64_t> decide(std::uint64_t current,const Plan& next,
            std::uint64_t one,std::uint64_t now,bool resumed){
        if(!one||current%one||next.pool%one)throw std::invalid_argument("unaligned resize");
        if(next.pool<current){
            hold(now);
            auto target=next.pool;
            // A cap-only reduction needs no extra margin. If free
            // memory is the binding constraint, leave extra headroom.
            // WDDM may revise the free-memory estimate after releasing
            // a segment. Increase headroom across consecutive pressure
            // samples instead of throwing away the entire safe pool.
            // Preserve at least half the observed budget before rounding;
            // explicit cap-only changes remain exact.
            if(next.available<next.cap){
                const auto margin=slack_<<std::min(shrink_attempts_,2u);
                target=(target-std::min(margin,target/2))/one*one;
                if(shrink_attempts_<3)++shrink_attempts_;
            }
            return target;
        }
        if(resumed||now<hold_until_){clear_growth();return std::nullopt;}
        // Permit small final growth when a newly permitted entire
        // catalog fits, but never chase minor free-memory fluctuations.
        const bool full=next.pool==next.cap/one*one;
        if(next.pool<=current||(!full&&next.pool-current<min_growth_)){
            clear_growth();return std::nullopt;
        }
        auto target=next.pool;
        if(next.available<next.cap)
            target=(target>slack_?target-slack_:0)/one*one;
        if(target<=current||(!full&&target-current<min_growth_)){
            clear_growth();return std::nullopt;
        }
        if(!stable_target_){stable_target_=target;stable_since_=now;return std::nullopt;}
        // Require continuously observed sufficient headroom. Keep the
        // minimum target during the observation interval.
        stable_target_=std::min(stable_target_,target);
        if(now<stable_since_||now-stable_since_<stable_ms_)return std::nullopt;
        target=stable_target_;hold(now);return target;
    }
    void settled(){shrink_attempts_=0;}
    // Startup only, once readings have settled. The first pool often has
    // to shrink a little, but late free-memory reports can carry that
    // much too far, and a short run ends long before the growth cooldown.
    // Recover measured headroom, keeping the usual slack.
    std::optional<std::uint64_t> regrow(std::uint64_t current,const Plan& next,std::uint64_t one)const{
        if(!one||current%one||next.pool%one)throw std::invalid_argument("unaligned resize");
        auto target=next.pool;
        if(next.available<next.cap)target=(target>slack_?target-slack_:0)/one*one;
        const bool full=next.pool==next.cap/one*one;
        if(target<=current||(!full&&target-current<min_growth_))return std::nullopt;
        return target;
    }
};
// Windows reports released VRAM late. Deciding again before it shows up
// looks like continued pressure and releases more, and then more again.
// Returns true when most of the release is visible.
template<class Free,class Pause> bool wait_for_release(std::uint64_t before,std::uint64_t released,
        Free&& free,Pause&& pause,unsigned attempts=40){
    if(!released)return true;
    const auto expected=add_saturated(before,released-released/4);
    for(unsigned i=0;i<attempts;++i){if(free()>=expected)return true;pause();}
    return free()>=expected;
}
inline std::filesystem::path rule_path(){
    if(auto* v=std::getenv("ROOTS_RAX_RUNTIME_RULE"))return std::filesystem::path(v);
    return {};
}
} // namespace roots::rax2::policy
