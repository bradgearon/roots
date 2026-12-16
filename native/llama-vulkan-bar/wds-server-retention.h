#pragma once
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace wds_server {
// Absent/zero pool budget preserves upstream behavior. Warm retention
// must be separately requested. All values are strictly parsed, so a
// typo cannot silently retain more memory or retain it indefinitely.
inline bool number(const char * s,uint64_t fallback,uint64_t max,uint64_t & out) noexcept {
    if(!s || !*s) {out=fallback;return true;}
    uint64_t v=0;
    for(;*s;++s) {
        if(*s<'0'||*s>'9') return false;
        const unsigned d=unsigned(*s-'0');
        if(d>max || v>(max-d)/10) return false;
        v=v*10+d;
    }
    out=v;return true;
}
struct retention {
    uint64_t pool_mib=0,warm_seconds=0;
    bool valid=true;
    bool enabled() const noexcept {return valid && pool_mib!=0;}
    uint64_t budget_bytes() const noexcept {return pool_mib*1024ull*1024ull;}
    int64_t timeout_ms() const noexcept {return enabled()?int64_t(warm_seconds*1000):-1;}
};
inline retention parse(const char * mib,const char * seconds) noexcept {
    retention p;
    p.valid=number(mib,0,65536,p.pool_mib) &&
            number(seconds,0,3600,p.warm_seconds) &&
            (!p.warm_seconds || p.pool_mib);
    return p;
}
inline retention settings() noexcept {
    return parse(std::getenv("WDS_NVME_SERVER_POOL_MIB"),std::getenv("WDS_NVME_SERVER_WARM_SECONDS"));
}
inline bool flag(const char * name) noexcept {
    const char * s=std::getenv(name);
    return s&&*s;
}
inline bool on(const char * name) noexcept {
    const char * s=std::getenv(name);
    return s&&s[0]=='1'&&!s[1];
}
}
