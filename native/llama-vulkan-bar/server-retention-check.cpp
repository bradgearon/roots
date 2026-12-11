#include "wds-server-retention.h"
#include <cstdio>
#include <initializer_list>
int main() {
    using wds_server::parse;
    auto p=parse(nullptr,nullptr);
    if(!p.valid || p.enabled() || p.timeout_ms()!=-1) return 1;
    p=parse("4096",nullptr);
    if(!p.enabled() || p.budget_bytes()!=4294967296ull || p.timeout_ms()!=0) return 2;
    p=parse("4096","30");
    if(!p.enabled() || p.timeout_ms()!=30000) return 3;
    p=parse("65536","3600");
    if(!p.enabled() || p.budget_bytes()!=68719476736ull || p.timeout_ms()!=3600000) return 4;
    for(const char * s:{"-1","65537","18446744073709551616"," 4","4x","+1"}) {
        if(parse(s,nullptr).valid) return 5;
    }
    if(parse("0","1").valid || parse("4096","3601").valid || parse("4096","-1").valid) return 6;
    std::puts("Native server pool retention policy bounds passed.");
    return 0;
}
