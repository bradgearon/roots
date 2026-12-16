#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace roots::memory::desktop_motion {
struct rect {unsigned x=0,y=0,w=0,h=0;};
struct channel {rect area;unsigned hits=0;};
inline bool overlaps(rect a,rect b){
    return a.w&&a.h&&b.w&&b.h&&a.x<b.x+b.w&&b.x<a.x+a.w&&a.y<b.y+b.h&&b.y<a.y+a.h;
}
// Fixed-size cells; count sustained changes, then merge adjoining cells.
// Only scores pixel changes; it does not classify the content as video.
class detector {
    unsigned w_,h_,tile_,cols_,rows_;
    std::vector<unsigned> hits_;
    unsigned samples_=0;
public:
    detector(unsigned w,unsigned h,unsigned tile=128):w_(w),h_(h),tile_(tile),cols_(0),rows_(0){
        if(!w||!h||w>7680||h>4320||tile<32||tile>512)throw std::invalid_argument("motion geometry");
        cols_=(w+tile-1)/tile;rows_=(h+tile-1)/tile;hits_.resize(size_t(cols_)*rows_);
    }
    void compare(const std::vector<uint32_t>& a,const std::vector<uint32_t>& b,rect excluded={}){
        if(a.size()!=size_t(w_)*h_||b.size()!=a.size())throw std::invalid_argument("motion frame size");
        ++samples_;
        for(unsigned ty=0;ty<rows_;++ty)for(unsigned tx=0;tx<cols_;++tx){
            rect r{tx*tile_,ty*tile_,std::min(tile_,w_-tx*tile_),std::min(tile_,h_-ty*tile_)};
            if(overlaps(r,excluded))continue;
            unsigned n=0,changed=0;
            for(unsigned y=r.y;y<r.y+r.h;y+=8)for(unsigned x=r.x;x<r.x+r.w;x+=8){
                auto i=size_t(y)*w_+x;unsigned delta=0;
                for(unsigned shift:{0u,8u,16u}){
                    int d=int((a[i]>>shift)&255)-int((b[i]>>shift)&255);
                    delta+=unsigned(d<0?-d:d);
                }
                changed+=delta>=36;++n;
            }
            if(n&&changed*100>=n*12)++hits_[size_t(ty)*cols_+tx];
        }
    }
    std::vector<channel> channels()const{
        std::vector<channel> out;
        if(samples_<2)return out;
        auto active=[&](size_t i){return hits_[i]>=2&&hits_[i]*3>=samples_;};
        std::vector<bool> seen(hits_.size());
        for(size_t i=0;i<hits_.size();++i){
            if(seen[i]||!active(i))continue;
            std::vector<size_t> queue{i};seen[i]=true;
            unsigned loX=cols_,loY=rows_,hiX=0,hiY=0,score=0;
            for(size_t k=0;k<queue.size();++k){
                auto at=queue[k];unsigned x=unsigned(at%cols_),y=unsigned(at/cols_);
                loX=std::min(loX,x);loY=std::min(loY,y);hiX=std::max(hiX,x);hiY=std::max(hiY,y);score+=hits_[at];
                auto add=[&](size_t j){if(!seen[j]&&active(j)){seen[j]=true;queue.push_back(j);}};
                if(x)add(at-1);if(x+1<cols_)add(at+1);if(y)add(at-cols_);if(y+1<rows_)add(at+cols_);
            }
            rect r{loX*tile_,loY*tile_,std::min(w_,(hiX+1)*tile_)-loX*tile_,
                   std::min(h_,(hiY+1)*tile_)-loY*tile_};
            if(r.w>=128&&r.h>=128)out.push_back({r,score});
        }
        std::sort(out.begin(),out.end(),[](const auto& a,const auto& b){
            if(a.hits!=b.hits)return a.hits>b.hits;
            return a.area.y==b.area.y?a.area.x<b.area.x:a.area.y<b.area.y;
        });
        if(out.size()>32)out.resize(32);return out;
    }
};
}
