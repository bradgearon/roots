#pragma once
#include <cstdint>
#include <cstddef>
#include <stdexcept>
namespace roots::memory::gl_preview {
enum class layout {rgba,bgra,nv12};
inline const char* format_name(layout f){return f==layout::rgba?"RGBA":f==layout::bgra?"BGRA":"NV12";}
struct plane {uint64_t offset=0;uint32_t pitch=0;};
struct frame_layout {
    layout format=layout::rgba;
    uint32_t width=0,height=0;
    plane first{},second{};
    uint64_t allocation_bytes=0;
    uint64_t texture_bytes()const{return uint64_t(width)*height*4;}
};
inline uint64_t plane_end(plane p,uint32_t row_bytes,uint32_t rows,uint64_t bound){
    if(!rows||!row_bytes||p.pitch<row_bytes||p.offset>bound)
        throw std::invalid_argument("plane geometry");
    const uint64_t span=uint64_t(rows-1)*p.pitch+row_bytes;
    if(span>bound-p.offset)throw std::invalid_argument("plane outside allocation");
    return p.offset+span;
}
inline void validate(const frame_layout& f){
    if(!f.width||!f.height||f.width>4096||f.height>4096||
       !f.allocation_bytes||f.allocation_bytes>128ull*1024*1024)
        throw std::invalid_argument("frame geometry");
    if(f.format==layout::nv12){
        if(f.width%2||f.height%2||f.second.offset%2||f.second.pitch%2)
            throw std::invalid_argument("NV12 geometry/alignment");
        auto y=plane_end(f.first,f.width,f.height,f.allocation_bytes);
        auto uv=plane_end(f.second,f.width,f.height/2,f.allocation_bytes);
        if(f.first.offset<uv&&f.second.offset<y)throw std::invalid_argument("overlapping NV12 planes");
    }else{
        if(f.format!=layout::rgba&&f.format!=layout::bgra)throw std::invalid_argument("pixel format");
        if(f.first.offset%4||f.first.pitch%4||f.second.offset||f.second.pitch)
            throw std::invalid_argument("packed plane alignment");
        plane_end(f.first,f.width*4,f.height,f.allocation_bytes);
    }
}
// Test layouts deliberately contain row padding, nonzero offsets and
// a disjoint UV plane. Metadata is supplied by the owner, not guessed.
inline frame_layout demo_layout(unsigned channel,bool pitched){
    frame_layout f;
    if(channel==0)f={layout::rgba,512,512,{0,2048},{},1048576};
    else if(channel==1)f={layout::bgra,640,480,{0,2560},{},1228800};
    else if(channel==2)f={layout::nv12,1280,720,{0,1280},{921600,1280},1382400};
    else throw std::invalid_argument("fixture channel");
    if(pitched){
        f.first.offset=256;
        f.first.pitch+=256;
        f.allocation_bytes=f.first.offset+uint64_t(f.first.pitch)*f.height;
        if(f.format==layout::nv12){
            f.second.offset=f.allocation_bytes+4096;
            f.second.pitch=f.width+512;
            f.allocation_bytes=f.second.offset+uint64_t(f.second.pitch)*(f.height/2);
        }
    }
    validate(f);return f;
}
}
