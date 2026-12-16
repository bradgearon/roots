#include "gpu-video-layout.h"
#include <iostream>
using namespace roots::memory::gl_preview;
template<class F> bool rejects(F f){try{f();return false;}catch(const std::invalid_argument&){return true;}}
int main(){
    for(bool pitched:{false,true})for(unsigned i=0;i<3;++i){
        auto f=demo_layout(i,pitched);validate(f);
        if(pitched&&(!f.first.offset||f.first.pitch==(i==2?f.width:f.width*4)))return 1;
        if(f.texture_bytes()!=uint64_t(f.width)*f.height*4)return 2;
    }
    auto f=demo_layout(2,true);
    auto a=f;a.second.offset=a.first.offset;if(!rejects([&]{validate(a);}))return 3;
    a=f;a.second.pitch=f.width-2;if(!rejects([&]{validate(a);}))return 4;
    a=f;a.allocation_bytes=plane_end(f.second,f.width,f.height/2,f.allocation_bytes)-1;if(!rejects([&]{validate(a);}))return 5;
    a=f;a.width=1279;if(!rejects([&]{validate(a);}))return 6;
    a=f;a.first.offset=UINT64_MAX;if(!rejects([&]{validate(a);}))return 7;
    a=demo_layout(0,true);a.first.offset++;if(!rejects([&]{validate(a);}))return 8;
    std::cout<<"gpu_video_layout_validated=yes pitched_rows=yes disjoint_nv12=yes bounds_rejected=yes\n";
}
