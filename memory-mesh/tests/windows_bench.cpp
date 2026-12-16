#include "roots/windows_arena.hpp"
#include <chrono>
#include <iostream>
int main() {
    using namespace roots::memory;
    try {
        policy p;
        const auto dir = std::filesystem::temp_directory_path() / L"RootsMemoryMeshBench";
        constexpr std::size_t bytes=64*MiB;
        const auto start=std::chrono::steady_clock::now();
        file_arena a(dir,bytes,p);
        for(std::size_t i=0;i<bytes;i+=4096) a.data()[i]=std::byte((i/4096)%251);
        a.flush();
        for(std::size_t i=0;i<bytes;i+=4096) if(a.data()[i]!=std::byte((i/4096)%251)) return 2;
        std::cout << "file_backed_bytes=" << bytes << " verified=yes elapsed_ms=" << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count() << '\n';
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
