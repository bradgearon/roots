// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include "frame_change_map.h"
#include <cstring>
#include <limits>

namespace roots::surface {
inline FrameChangeMap allDiscoveryTiles(){
    FrameChangeMap result;result.bits.fill(UINT32_MAX);return result;
}
inline void mergeDiscoveryTiles(FrameChangeMap& dst,FrameChangeMap const& src){
    for(size_t i=0;i<dst.bits.size();++i)dst.bits[i]|=src.bits[i];
}
inline unsigned discoveryTileCount(FrameChangeMap const& map){
    unsigned n=0;
    for(int y=0;y<map.rows;++y)for(int x=0;x<map.columns;++x)n+=map.changed(x,y);
    return n;
}
inline uint64_t regionArea(PixelRect r){
    return r.right>r.left&&r.bottom>r.top?uint64_t(r.right-r.left)*(r.bottom-r.top):0;
}
inline bool containsRegion(PixelRect outer,PixelRect inner){
    return regionArea(inner)>0&&outer.left<=inner.left&&outer.top<=inner.top&&
        outer.right>=inner.right&&outer.bottom>=inner.bottom;
}
inline bool intersectsRegion(PixelRect a,PixelRect b){
    return a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top;
}
// Detector coordinates are local to the cropped input, never desktop units.
inline std::optional<PixelRect> mapDetectionToSource(PixelRect scope,PixelRect local){
    if(!containsRegion({0,0,scope.right-scope.left,scope.bottom-scope.top},local))return {};
    return PixelRect{scope.left+local.left,scope.top+local.top,scope.left+local.right,scope.top+local.bottom};
}
inline PixelRect uniteRegion(PixelRect a,PixelRect b){
    return {std::min(a.left,b.left),std::min(a.top,b.top),std::max(a.right,b.right),std::max(a.bottom,b.bottom)};
}
// Exact redacted luminance comparison, used only when no reliable hardware
// change map was available. No sampling/hash collision can miss a changed glyph.
inline FrameChangeMap compareDiscoveryGray(const uint8_t* oldPixels,const uint8_t* newPixels,int w,int h){
    FrameChangeMap out;
    if(!oldPixels||!newPixels||w<out.columns||h<out.rows)return allDiscoveryTiles();
    for(int y=0;y<out.rows;++y)for(int x=0;x<out.columns;++x){
        const int l=w*x/out.columns,r=w*(x+1)/out.columns,t=h*y/out.rows,b=h*(y+1)/out.rows;
        for(int row=t;row<b;++row){
            size_t pos=size_t(row)*w+l;
            if(std::memcmp(oldPixels+pos,newPixels+pos,size_t(r-l))!=0){
                out.includeRect({l,t,r,b},w,h);break;
            }
        }
    }
    return out;
}
// Source-local revision stamps: unrelated animation must not invalidate
// a stationary track or an OCR result whose own tiles are still current.
inline bool touchesDirty(FrameChangeMap const& dirty,PixelRect box,int w,int h){
    FrameChangeMap region;
    if(!region.includeRect(box,w,h))return true;
    for(size_t i=0;i<dirty.bits.size();++i)if(region.bits[i]&dirty.bits[i])return true;
    return false;
}
class RegionRevisions {
    std::array<uint64_t,FrameChangeMap::columns*FrameChangeMap::rows> last{};
public:
    void update(FrameChangeMap const& dirty,uint64_t revision){
        for(int y=0;y<dirty.rows;++y)for(int x=0;x<dirty.columns;++x)
            if(dirty.changed(x,y))last[size_t(y)*dirty.columns+x]=revision;
    }
    bool unchangedSince(PixelRect box,int w,int h,uint64_t revision)const{
        FrameChangeMap region;
        if(!region.includeRect(box,w,h))return false;
        for(int y=0;y<region.rows;++y)for(int x=0;x<region.columns;++x)
            if(region.changed(x,y)&&last[size_t(y)*region.columns+x]>revision)return false;
        return true;
    }
};
inline PixelRect padRegion(PixelRect r,int w,int h,int x,int y){
    return {std::max(0,r.left-x),std::max(0,r.top-y),std::min(w,r.right+x),std::min(h,r.bottom+y)};
}
// A dirty piece of an existing title requires the whole title as context.
// Also include adjacent glyph bounds crossing the artificial crop border.
inline void includeKnownText(FrameChangeMap& dirty,std::vector<PixelRect> const& known,int w,int h){
    // Start from the original requested tiles, not a transitive flood
    // through neighboring labels.
    const auto original=dirty;
    for(auto box:known)if(touchesDirty(original,box,w,h)){
        auto context=padRegion(box,w,h,24,12);
        if(!dirty.includeRect(context,w,h))dirty=allDiscoveryTiles();
    }
}
// Detector proposals are padded around glyphs. A known line covers a
// proposal only if nearly all of it lies in that line, not merely if their
// intersection is large relative to the smaller of the two rectangles.
inline bool knownCoversProposal(PixelRect known,PixelRect proposal,int w,int h){
    const int tolerance=std::clamp((known.bottom-known.top)/5,4,16);
    const auto padded=padRegion(known,w,h,tolerance,tolerance);
    if(!regionArea(proposal))return false;
    PixelRect overlap{std::max(padded.left,proposal.left),std::max(padded.top,proposal.top),
        std::min(padded.right,proposal.right),std::min(padded.bottom,proposal.bottom)};
    return regionArea(overlap)*100>=regionArea(proposal)*90;
}
// A DB box abutting an artificial ROI edge can be the first/last half of
// a line. OCR can use the surrounding verified native-resolution snapshot.
// Do not expand against a physical window boundary or through a mask.
inline PixelRect extendClippedText(PixelRect bounds,PixelRect scope,int w,int h){
    constexpr int edge=10;
    const int lineHeight=std::max(1,bounds.bottom-bounds.top);
    const int x=std::clamp(lineHeight*4,96,240),y=std::clamp(lineHeight,24,64);
    if(scope.left>0&&bounds.left-scope.left<=edge)bounds.left=std::max(0,bounds.left-x);
    if(scope.right<w&&scope.right-bounds.right<=edge)bounds.right=std::min(w,bounds.right+x);
    if(scope.top>0&&bounds.top-scope.top<=edge)bounds.top=std::max(0,bounds.top-y);
    if(scope.bottom<h&&scope.bottom-bounds.bottom<=edge)bounds.bottom=std::min(h,bounds.bottom+y);
    return bounds;
}
enum class RegionTrigger {none,initial,localized,settled,deadline,recovery,trackLoss};
inline const char* regionTriggerName(RegionTrigger r){
    switch(r){
        case RegionTrigger::initial:return "initial";
        case RegionTrigger::localized:return "localized-change";
        case RegionTrigger::settled:return "regional-settled";
        case RegionTrigger::deadline:return "regional-deadline";
        case RegionTrigger::recovery:return "periodic-recovery";
        case RegionTrigger::trackLoss:return "regional-track-loss";
        default:return "none";
    }
}
struct RegionDemand {
    FrameChangeMap tiles;
    RegionTrigger reason=RegionTrigger::none;
    bool full=false;
};
// Independently debounce tiles. Animation in one corner never resets a
// different tile's quiet clock. Unsubmitted demand survives the cooldown.
class RegionActivity {
    struct Cell {uint64_t first{},last{},submitted{};bool pending=false,urgent=false,local=false,ever=false;};
    std::array<Cell,FrameChangeMap::columns*FrameChangeMap::rows> cells{};
    bool initialized=false;
    uint64_t lastRecovery{};
public:
    static constexpr uint64_t settleMs=25,deadlineMs=120,minIntervalMs=75,recoveryMs=4000;
    void observe(FrameChangeMap const& dirty,FrameChangeMap const& lost,uint64_t now){
        // A few exact dirty tiles are enough for immediate localized discovery.
        const bool localized=discoveryTileCount(dirty)<=6;
        for(int y=0;y<dirty.rows;++y)for(int x=0;x<dirty.columns;++x){
            if(!dirty.changed(x,y)&&!lost.changed(x,y))continue;
            auto& c=cells[size_t(y)*dirty.columns+x];
            if(!c.pending){c.pending=true;c.first=now;}
            if(dirty.changed(x,y)){c.last=now;c.local|=localized;}
            c.urgent|=lost.changed(x,y);
        }
    }
    bool isSettling()const{
        return std::any_of(cells.begin(),cells.end(),[](auto const& c){return c.pending;});
    }
    unsigned pendingCount()const{
        return static_cast<unsigned>(std::count_if(cells.begin(),cells.end(),[](auto const& c){return c.pending;}));
    }
    unsigned settledFor(uint64_t now)const{
        uint64_t quiet=0;
        for(auto const& c:cells)if(c.pending)quiet=std::max(quiet,now-c.last);
        return unsigned(std::min(quiet,settleMs));
    }
    RegionDemand take(uint64_t now){
        RegionDemand out;
        auto recovery=[&]{
            RegionDemand result;
            result.full=true;result.tiles=allDiscoveryTiles();
            result.reason=initialized?RegionTrigger::recovery:RegionTrigger::initial;
            initialized=true;lastRecovery=now;
            for(auto& c:cells){c=Cell{};c.ever=true;c.submitted=now;}
            return result;
        };
        // A ready popup must not wait for an unrelated recovery pass.
        // A separate hard deadline still prevents perpetual recovery starvation.
        if(!initialized||now-lastRecovery>=2*recoveryMs)return recovery();
        for(size_t i=0;i<cells.size();++i){
            auto& c=cells[i];
            if(!c.pending||(c.ever&&now-c.submitted<minIntervalMs))continue;
            RegionTrigger reason=c.urgent?RegionTrigger::trackLoss:c.local?RegionTrigger::localized:
                now-c.last>=settleMs?RegionTrigger::settled:
                now-c.first>=deadlineMs?RegionTrigger::deadline:RegionTrigger::none;
            if(reason==RegionTrigger::none)continue;
            if(out.reason==RegionTrigger::none||reason==RegionTrigger::trackLoss)out.reason=reason;
            out.tiles.bits[i/32]|=uint32_t(1)<<(i%32);
            c=Cell{};c.ever=true;c.submitted=now;
        }
        if(out.reason==RegionTrigger::none&&now-lastRecovery>=recoveryMs)return recovery();
        return out;
    }
};
struct RegionPlan {bool full=false;std::vector<PixelRect> boxes;};
// Form contiguous runs and add context so text crossing a dirty tile's
// edge is not needlessly chopped. Bound both count and total inference area.
// A genuine broad/fragmented scene is the explicit full-frame exception.
inline RegionPlan planDiscovery(FrameChangeMap const& map,int w,int h,bool forceFull=false){
    RegionPlan out;
    if(w<=0||h<=0)return out;
    auto full=[&]{return RegionPlan{true,{{0,0,w,h}}};};
    if(forceFull)return full();
    if(map.empty())return out;
    if(w<map.columns||h<map.rows)return full();
    for(int y=0;y<map.rows;++y)for(int x=0;x<map.columns;){
        if(!map.changed(x,y)){++x;continue;}
        int end=x+1;while(end<map.columns&&map.changed(end,y))++end;
        PixelRect r{w*x/map.columns,h*y/map.rows,w*end/map.columns,h*(y+1)/map.rows};
        auto prior=std::find_if(out.boxes.begin(),out.boxes.end(),[&](auto const& p){
            return p.left==r.left&&p.right==r.right&&p.bottom==r.top;
        });
        if(prior!=out.boxes.end())prior->bottom=r.bottom;else out.boxes.push_back(r);
        x=end;
    }
    const int px=std::max(128,w/map.columns),py=std::max(48,h/map.rows);
    for(auto& r:out.boxes)r={std::max(0,r.left-px),std::max(0,r.top-py),
        std::min(w,r.right+px),std::min(h,r.bottom+py)};
    // Merge only when the bounding rectangle is cheap. Two far-away labels
    // should not trigger a giant rectangle covering intervening scenery.
    bool merged=true;
    while(merged){
        merged=false;
        for(size_t i=0;i<out.boxes.size()&&!merged;++i)for(size_t j=i+1;j<out.boxes.size();++j){
            auto a=out.boxes[i],b=out.boxes[j],u=uniteRegion(a,b);
            if(intersectsRegion(a,b)&&regionArea(u)*4<=(regionArea(a)+regionArea(b))*5){
                out.boxes[i]=u;out.boxes.erase(out.boxes.begin()+j);merged=true;break;
            }
        }
    }
    uint64_t area=0;for(auto r:out.boxes)area+=regionArea(r);
    if(out.boxes.size()>12||area*5>uint64_t(w)*h*3)return full();
    // Deterministic spatial order; no dependence on worker completion order.
    std::sort(out.boxes.begin(),out.boxes.end(),[](auto a,auto b){
        return a.top==b.top?a.left<b.left:a.top<b.top;
    });
    return out;
}
}
