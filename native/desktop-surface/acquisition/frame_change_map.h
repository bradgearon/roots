// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "ocr_pixels.h"
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace roots::surface {
// GPU emits one bit per tile, plus an opacity flag. Keep tile boundaries
// exactly consistent with the HLSL integer partition, including odd sizes.
struct FrameChangeMap {
    static constexpr int columns=32,rows=18,words=columns*rows/32;
    std::array<uint32_t,words> bits{};
    bool opaque=false;
    bool changed(int x,int y)const noexcept{
        const int i=y*columns+x;
        return (bits[i/32]&(uint32_t(1)<<(i%32)))!=0;
    }
    // Cover a native dirty rectangle with the same exact integer-partitioned
    // tiles used by the shader. Reject malformed/out-of-extent reports;
    // the caller can always compare complete textures instead.
    bool includeRect(PixelRect r,int w,int h)noexcept{
        if(w<columns||h<rows||r.left<0||r.top<0||r.right<=r.left||r.bottom<=r.top||
           r.right>w||r.bottom>h)return false;
        auto tile=[](int pixel,int extent,int count){
            return int(((int64_t(pixel)+1)*count-1)/extent);
        };
        for(int y=tile(r.top,h,rows);y<=tile(r.bottom-1,h,rows);++y)
            for(int x=tile(r.left,w,columns);x<=tile(r.right-1,w,columns);++x){
                const int i=y*columns+x;
                bits[i/32]|=uint32_t(1)<<(i%32);
            }
        return true;
    }
    bool empty()const noexcept{
        for(auto word:bits)if(word)return false;
        return true;
    }
    // Merge adjacent tiles into rectangular horizontal runs, extending a
    // previous run vertically when possible. Large/fragmented changes use
    // the original full-frame path instead of hundreds of tiny copies.
    std::optional<std::vector<PixelRect>> partial(int w,int h,bool requireOpaque=true)const{
        if(w<columns||h<rows||(requireOpaque&&!opaque))return {};
        std::vector<PixelRect> regions;
        uint64_t area=0;
        for(int y=0;y<rows;++y)for(int x=0;x<columns;){
            if(!changed(x,y)){++x;continue;}
            int end=x+1;while(end<columns&&changed(end,y))++end;
            PixelRect r{w*x/columns,h*y/rows,w*end/columns,h*(y+1)/rows};
            area+=uint64_t(r.right-r.left)*(r.bottom-r.top);
            if(area*4>uint64_t(w)*h)return {};
            auto prior=std::find_if(regions.begin(),regions.end(),[&](auto const& p){
                return p.left==r.left&&p.right==r.right&&p.bottom==r.top;
            });
            if(prior!=regions.end())prior->bottom=r.bottom;
            else{
                if(regions.size()>=12)return {};
                regions.push_back(r);
            }
            x=end;
        }
        return regions;
    }
};
}
