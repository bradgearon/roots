#pragma once
// Use the same read-only DXGI budget inspector as roots memory.
// Query the CUDA device's exact adapter LUID, never a different GPU.
#include "dense-placement.h"
#include <cuda.h>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#include "../memory-fabric/windows-memory-inspector.h"
#elif defined(__linux__)
#include <fstream>
#include <string>
#endif
namespace roots::rax2::dense_memory {
struct Snapshot {
    std::uint64_t cuda_free=0,local_budget=0,local_usage=0,ram_available=0,commit_available=0;
    bool local_valid=false,ram_valid=false;
    std::uint64_t available()const noexcept {
        return dense_placement::effective_free(cuda_free,local_valid,local_budget,local_usage);
    }
};
inline Snapshot sample(std::uint64_t cuda_free) noexcept {
    Snapshot s;s.cuda_free=cuda_free;
#ifdef _WIN32
    MEMORYSTATUSEX ram{};ram.dwLength=sizeof(ram);
    if(GlobalMemoryStatusEx(&ram)){
        s.ram_valid=true;s.ram_available=ram.ullAvailPhys;s.commit_available=ram.ullAvailPageFile;
    }
    try {
        CUdevice dev{};char bytes[8]{};unsigned nodes=0;
        if(cuDeviceGet(&dev,0)==CUDA_SUCCESS&&cuDeviceGetLuid(bytes,&nodes,dev)==CUDA_SUCCESS&&nodes==1){
            LUID id{};static_assert(sizeof(id)==sizeof(bytes));std::memcpy(&id,bytes,sizeof(id));
            for(const auto& a:roots::memory::inspection::adapters()){
                const auto actual=a.description.AdapterLuid;
                if(actual.LowPart!=id.LowPart||actual.HighPart!=id.HighPart)continue;
                const auto b=roots::memory::inspection::current_budget(a,DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
                if(b.valid){s.local_valid=true;s.local_budget=b.limit;s.local_usage=b.usage;}
                break;
            }
        }
    }catch(...){/* CUDA remains the conservative fallback when DXGI is unavailable. */}
#elif defined(__linux__)
    try{
        std::ifstream in("/proc/meminfo");std::string line;
        while(std::getline(in,line)){
            if(line.rfind("MemAvailable:",0)==0){
                const auto kb=std::stoull(line.substr(13));
                s.ram_available=kb*1024;s.commit_available=s.ram_available;s.ram_valid=true;break;
            }
        }
    }catch(...){/* Keep CUDA free-memory fallback. */}
#endif
    return s;
}
}
