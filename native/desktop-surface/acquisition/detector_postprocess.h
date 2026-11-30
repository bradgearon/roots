// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "ocr_pixels.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace roots::surface {
struct DetectedRegion {PixelRect bounds{};float score{};};
// Bounded axis-aligned approximation of DB contour expansion. Preserve
// original-resolution coordinates for OCR and reject low-confidence blobs.
inline std::vector<DetectedRegion> decodeTextMap(const float* map,int w,int h,int sourceW,int sourceH){
    if(!map||w<1||h<1||sourceW<1||sourceH<1||uint64_t(w)*h>16777216)return {};
    std::vector<uint8_t> seen(size_t(w)*h);std::vector<int> queue;
    std::vector<DetectedRegion> result;
    for(int y=0;y<h&&result.size()<3000;++y)for(int x=0;x<w&&result.size()<3000;++x){
        const int start=y*w+x;if(seen[start]||!(map[start]>=.2f))continue;
        seen[start]=1;queue.clear();queue.push_back(start);
        int l=x,r=x+1,t=y,b=y+1;double total=0;
        for(size_t i=0;i<queue.size();++i){
            const int at=queue[i],cx=at%w,cy=at/w;
            total+=std::clamp(map[at],0.f,1.f);
            l=std::min(l,cx);r=std::max(r,cx+1);t=std::min(t,cy);b=std::max(b,cy+1);
            for(int yy=std::max(0,cy-1);yy<=std::min(h-1,cy+1);++yy)
                for(int xx=std::max(0,cx-1);xx<=std::min(w-1,cx+1);++xx){
                    int next=yy*w+xx;if(!seen[next]&&map[next]>=.2f){seen[next]=1;queue.push_back(next);}
                }
        }
        float confidence=float(total/queue.size());
        if(queue.size()<4||r-l<2||b-t<2||confidence<.45f)continue;
        int pad=std::max(2,int(std::ceil(1.4*double(queue.size())/(2.0*((r-l)+(b-t))))));
        PixelRect bounds{std::clamp(int(std::floor(double(l-pad)*sourceW/w)),0,sourceW),
            std::clamp(int(std::floor(double(t-pad)*sourceH/h)),0,sourceH),
            std::clamp(int(std::ceil(double(r+pad)*sourceW/w)),0,sourceW),
            std::clamp(int(std::ceil(double(b+pad)*sourceH/h)),0,sourceH)};
        if(bounds.right-bounds.left>=3&&bounds.bottom-bounds.top>=5)result.push_back({bounds,confidence});
    }
    if(result.size()>256){
        std::partial_sort(result.begin(),result.begin()+256,result.end(),[](auto const& a,auto const& b){return a.score>b.score;});
        result.resize(256);
    }
    std::sort(result.begin(),result.end(),[](auto const& a,auto const& b){
        return a.bounds.top==b.bounds.top?a.bounds.left<b.bounds.left:a.bounds.top<b.bounds.top;
    });
    return result;
}
}
