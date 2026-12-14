#pragma once
// Interactive qualification source. All bytes are initialized synthetic
// frames in allocations owned by this process; no arbitrary VA input.
#include "../memory-fabric/owned-cuda-video-scan.h"
#include <memory>
namespace roots::memory::video_preview {
namespace video=video_scan;
class cuda_demo {
    struct channel {
        video::region region;
        unsigned w,h;
        std::unique_ptr<address_scan::owned_cuda_range> gpu;
        std::vector<unsigned char> host;
        uint64_t frame=0;
    };
    std::vector<channel> channels_;
    channel& lookup(const video::region& r){
        for(auto& c:channels_)if(c.region.name==r.name&&c.region.instance==r.instance&&c.region.length==r.length)return c;
        throw std::invalid_argument("unrecognized owned preview channel");
    }
    static void paint(channel& c,unsigned palette){
        for(unsigned y=0;y<c.h;++y)for(unsigned x=0;x<c.w;++x){
            const auto i=(size_t(y)*c.w+x)*4;
            const unsigned band=((x+unsigned(c.frame*9))%c.w)*8/c.w;
            const unsigned grid=((x/32)^(y/32))&1;
            const unsigned cursor=unsigned(c.frame*13)%c.w;
            const bool moving=(x>=cursor&&x-cursor<24);
            c.host[i]=static_cast<unsigned char>(moving?255:(band*28+palette*71+grid*14)%256);
            c.host[i+1]=static_cast<unsigned char>(moving?255:(y*180/c.h+palette*53+grid*15)%256);
            c.host[i+2]=static_cast<unsigned char>(moving?255:(255-band*24+palette*97)%256);
            c.host[i+3]=255;
        }
        c.gpu->initialize(c.host);
        ++c.frame;
        c.region.gen=std::to_string(c.frame);
    }
public:
    explicit cuda_demo(int ordinal){
        const unsigned widths[]={512,640,1280},heights[]={512,480,720};
        for(unsigned i=0;i<3;++i){
            channel c{};c.w=widths[i];c.h=heights[i];c.region.length=size_t(c.w)*c.h*4;
            c.region.name="owned_channel_"+std::to_string(i+1);
            c.region.instance=c.region.name;c.region.hot_length=c.region.length;
            c.gpu=std::make_unique<address_scan::owned_cuda_range>(ordinal,c.region.length);
            c.host.resize(static_cast<size_t>(c.region.length));
            paint(c,i);channels_.push_back(std::move(c));
        }
    }
    std::vector<video::candidate> catalog(){
        std::vector<video::candidate> result;
        for(const auto& c:channels_){
            for(auto f:{video::format::bgra,video::format::rgba})
                result.push_back({c.region,0,static_cast<size_t>(c.region.length),c.w,c.h,f,100});
        }
        return result;
    }
    video::sample next(const video::candidate& candidate){
        auto& c=lookup(candidate.r);
        paint(c,static_cast<unsigned>(&c-channels_.data()));
        auto s=c.gpu->read(candidate.offset,candidate.size);s.gen=c.region.gen;
        return s;
    }
    uint64_t address(const video::candidate& candidate){
        auto& c=lookup(candidate.r);return c.gpu->base()+candidate.offset;
    }
};
}
