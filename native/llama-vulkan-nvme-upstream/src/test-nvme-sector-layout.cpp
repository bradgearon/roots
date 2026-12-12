#include "llama-nvme-sector-layout.h"
#include <cstdio>
#include <cstdint>
#include <vector>
int main() {
    using namespace llama_nvme_sector;
    constexpr size_t sector=4096, file_size=5*1024*1024+137;
    slot s{};
    if(!plan(32,16384,file_size,sector,16,0,SIZE_MAX,s) ||
        s.file_start!=0 || s.prefix!=32 || s.reserved!=20480 ||
        s.valid!=20480 || s.tensor_offset!=32 || s.end!=20480) return 1;
    if(plan(32,16384,file_size,sector,64,0,SIZE_MAX,s)) return 2;
    if(!plan(4096,4096,file_size,sector,8192,1,SIZE_MAX,s) ||
        s.gpu_start!=8192 || s.tensor_offset!=8192) return 3;
    if(!plan(file_size-137,137,file_size,sector,16,0,SIZE_MAX,s) ||
        s.reserved!=4096 || s.valid!=137 || s.prefix!=0) return 4;
    if(plan(file_size-137,138,file_size,sector,16,0,SIZE_MAX,s) ||
        plan(32,4096,file_size,sector,16,SIZE_MAX,SIZE_MAX,s) ||
        plan(32,4096,file_size,sector,16,0,4096,s) ||
        plan(32,4096,file_size,3000,16,0,SIZE_MAX,s) ||
        plan(SIZE_MAX-31,31,SIZE_MAX,sector,16,0,sector-1,s)) return 5;
    // Model-like unsorted tensor sizes, source gaps and shared source
    // sectors. Each independent destination envelope is disjoint.
    const size_t sizes[]={32,128,16384,1<<20,512,8192,4096,96};
    size_t cursor=0,logical=0,offset=32;
    for (size_t i=0;i<719;++i) {
        const size_t bytes=sizes[i%8];
        // Repeated source ranges model duplicated weights; no aliasing
        // is permitted in their independent destination slots.
        offset=(i%17)*4096+32;
        if(!plan(offset,bytes,file_size,sector,16,cursor,SIZE_MAX,s) ||
            s.gpu_start<cursor || s.gpu_start%sector || s.tensor_offset%16 ||
            s.tensor_offset%sector!=offset%sector ||
            s.valid<s.prefix+bytes || s.tensor_offset+bytes>s.end ||
            s.reserved-(s.prefix+bytes)>=sector) return 6;
        cursor=s.end;logical+=bytes;
    }
    if(cursor-logical>=719*2*sector) return 7;
    // A dedicated tensor may exceed GGML's usual grouping target.
    // Planning must not confuse it with the backend allocation limit.
    constexpr size_t giant=1024ull*1024*1024+8192;
    if(plan(32,giant,giant+8192,sector,16,0,1024ull*1024*1024,s) ||
        !plan(32,giant,giant+8192,sector,16,0,SIZE_MAX,s) ||
        s.tensor_offset!=32 || s.reserved<giant+32) return 8;
    slot p{},next{},third{};
    if(!plan(32,128,file_size,sector,16,0,SIZE_MAX,p) ||
       !pack_after(p,32,128,160,128,file_size,sector,16,p.end,SIZE_MAX,next) ||
       next.gpu_start!=p.gpu_start || next.tensor_offset!=160 || next.end!=p.end ||
       !pack_after(next,160,128,288,8192,file_size,sector,16,next.end,SIZE_MAX,third) ||
       third.tensor_offset!=288 || third.end!=12288) return 9;
    // Do not share duplicate logical weights, gaps larger than one
    // envelope, incompatible descriptor offsets or buffer boundaries.
    if(pack_after(p,32,128,96,128,file_size,sector,16,p.end,SIZE_MAX,next) ||
       pack_after(p,32,128,8192,128,file_size,sector,16,p.end,SIZE_MAX,next) ||
       pack_after(p,32,128,161,128,file_size,sector,16,p.end,SIZE_MAX,next) ||
       pack_after(p,32,128,160,128,file_size,sector,16,p.end+sector,SIZE_MAX,next) ||
       pack_after(p,32,128,160,8192,file_size,sector,16,p.end,p.end,next)) return 10;
    std::printf("719 private tensor envelopes plus shared-sector packing verified; logical_bytes=%zu reserved_bytes=%zu\n",logical,cursor);
    return 0;
}
