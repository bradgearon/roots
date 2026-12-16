#include "desktop-motion.h"
#include <iostream>
using namespace roots::memory::desktop_motion;
int main(){
    constexpr unsigned w=640,h=384;
    std::vector<uint32_t> a(w*h,0xff000000),b=a;
    for(unsigned y=0;y<256;++y)for(unsigned x=0;x<256;++x)b[y*w+x]=0xffffffff;
    for(unsigned y=256;y<384;++y)for(unsigned x=512;x<640;++x)b[y*w+x]=0xffffffff;
    detector d(w,h);
    d.compare(a,b);if(!d.channels().empty())return 1;
    d.compare(b,a);d.compare(a,b);
    auto r=d.channels();
    if(r.size()!=2||r[0].area.x!=0||r[0].area.y!=0||r[0].area.w!=256||r[0].area.h!=256||r[1].area.x!=512)return 2;
    detector masked(w,h);
    masked.compare(a,b,{0,0,256,256});masked.compare(b,a,{0,0,256,256});
    auto m=masked.channels();
    if(m.size()!=1||m[0].area.x!=512)return 3;
    detector still(w,h);still.compare(a,a);still.compare(a,a);
    if(!still.channels().empty())return 4;
    std::cout<<"desktop_motion_validated=yes distinct_regions=yes sustained_motion=yes exclusion=yes\n";
}
