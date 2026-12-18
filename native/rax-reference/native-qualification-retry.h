#pragma once
#include <cstdint>

namespace roots::rax2::runtime::native_cache {
// Qualification is a synchronous diagnostic, not part of exact memo
// lookup or execution. A memo hit cannot qualify a projection kernel:
// no independent reference arithmetic ran. Repeated non-samples must
// not turn warm replay into a synchronization on every projection.
struct QualificationRetry {
    static constexpr unsigned first_delay=32, max_delay=2048;
    unsigned remaining=0, delay=0;
    std::uint64_t skipped=0, non_samples=0;
    bool permit(bool memo_present) noexcept {
        if(!memo_present)return true; // independent reference always eligible
        if(!remaining)return true;
        --remaining;++skipped;return false;
    }
    void non_sample() noexcept {
        ++non_samples;
        delay=delay==0?first_delay:delay>=max_delay/2?max_delay:delay*2;
        remaining=delay;
    }
    void sample() noexcept {remaining=0;delay=0;}
};
}
