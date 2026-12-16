#include "roots/policy.hpp"
#include <iostream>
int main() {
    using namespace roots::memory;
    policy p; p.validate();
    if (recommended_transfer_kib(p,1)!=4 || recommended_transfer_kib(p,16)!=64 || recommended_transfer_kib(p,512)!=2048 || recommended_transfer_kib(p,65536)!=2048) return 1;
    p.max_transfer_kib=3;
    try { p.validate(); return 2; } catch (const std::invalid_argument&) {}
    p.max_transfer_kib=64; p.arena_mib=0;
    try { p.validate(); return 3; } catch (const std::invalid_argument&) {}
    std::cout << "policy validation and adaptive size recommendations passed\n";
}
