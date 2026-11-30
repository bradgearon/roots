// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
namespace roots::surface {
struct ScreenStructure {
    static constexpr int columns=32,rows=18,cells=columns*rows;
    struct Tile {uint8_t luminance{},horizontal{},vertical{},density{};};
    std::array<Tile,cells> tiles{};
    int width{},height{};
};
inline ScreenStructure describeScreen(const uint8_t* p,int w,int h,int stride){
    ScreenStructure s;
    if(!p||w<2||h<2||stride<w)return s;
    s.width=w;s.height=h;
    for(int ty=0;ty<s.rows;++ty)for(int tx=0;tx<s.columns;++tx){
        const int l=w*tx/s.columns,r=w*(tx+1)/s.columns,t=h*ty/s.rows,b=h*(ty+1)/s.rows;
        unsigned light=0,dx=0,dy=0,strong=0;
        for(int sy=0;sy<8;++sy)for(int sx=0;sx<8;++sx){
            const int x=std::min(w-1,l+std::max(0,r-l-1)*sx/7);
            const int y=std::min(h-1,t+std::max(0,b-t-1)*sy/7);
            const int v=p[size_t(y)*stride+x];
            const int gx=std::abs(v-int(p[size_t(y)*stride+std::min(w-1,x+2)]));
            const int gy=std::abs(v-int(p[size_t(std::min(h-1,y+2))*stride+x]));
            light+=v;dx+=gx;dy+=gy;strong+=gx+gy>=48;
        }
        s.tiles[ty*s.columns+tx]={uint8_t(light/64),uint8_t(dx/64),uint8_t(dy/64),uint8_t(strong*255/64)};
    }
    return s;
}
struct ScreenDelta {unsigned changed{},structural{},strong{};};
inline ScreenDelta compareScreen(ScreenStructure const& a,ScreenStructure const& b){
    ScreenDelta d;
    if(!a.width||a.width!=b.width||a.height!=b.height){
        d.changed=d.structural=d.strong=ScreenStructure::cells;return d;
    }
    for(size_t i=0;i<a.tiles.size();++i){
        auto x=a.tiles[i],y=b.tiles[i];
        int edges=std::abs(int(x.horizontal)-y.horizontal)+std::abs(int(x.vertical)-y.vertical);
        int density=std::abs(int(x.density)-y.density),tone=std::abs(int(x.luminance)-y.luminance);
        if(edges>=10||density>=18)++d.structural;
        if(edges>=10||density>=18||tone>=30)++d.changed;
        if(edges>=24||density>=42)++d.strong;
    }
    return d;
}
enum class DiscoveryReason {none,initial,settled,deadline,recovery,trackLoss,localized};
inline const char* discoveryReason(DiscoveryReason r){
    switch(r){case DiscoveryReason::initial:return "initial";case DiscoveryReason::settled:return "settled";case DiscoveryReason::deadline:return "motion-deadline";
        case DiscoveryReason::recovery:return "periodic-recovery";case DiscoveryReason::trackLoss:return "track-loss";
        case DiscoveryReason::localized:return "localized-change";default:return "none";}
}
// Debounced activity: compare against both the previous sample and the last
// submitted scene. Start a pending change once, never reset its deadline.
class SceneActivity {
    ScreenStructure previous{},submitted{};
    uint64_t since{},stableSince{},lastSubmit{},lastRecovery{};
    bool initialized=false,waiting=false,submittedOnce=false,urgent=false,localPending=false;
    unsigned motionCells{};
public:
    static constexpr uint64_t settleMs=45,deadlineMs=220,recoveryMs=4000,minIntervalMs=150;
    bool isSettling()const noexcept{return waiting;}
    unsigned changedCells()const noexcept{return motionCells;}
    unsigned settledFor(uint64_t now)const noexcept{return waiting?unsigned(std::min(settleMs,now-stableSince)):0;}
    DiscoveryReason observe(ScreenStructure const& s,uint64_t now,bool lost=false,bool localPixels=false){
        if(!s.width)return DiscoveryReason::none;
        if(!initialized){
            initialized=true;waiting=true;since=stableSince=now;previous=s;return DiscoveryReason::initial;
        }
        auto motion=compareScreen(previous,s);previous=s;motionCells=motion.changed;
        auto change=compareScreen(submitted,s);
        bool moving=motion.changed>=4||motion.strong>=1||motion.structural>=2;
        // A small nameplate can alter just one tile, below the global motion threshold.
        // Exact dirty-pixel evidence also catches changes between sparse structure samples.
        const bool localized=localPixels||(change.structural>=1&&change.changed<=6);
        bool significant=!submittedOnce||lost||localized||change.changed>=4||change.strong>=1||change.structural>=2;
        if(!waiting&&significant){waiting=true;since=stableSince=now;}
        urgent|=lost; // retain the request if the minimum interval has not elapsed
        localPending|=localized;
        if(waiting&&moving)stableSince=now;
        const bool allowed=!submittedOnce||now-lastSubmit>=minIntervalMs;
        // Recovery has its own clock: continuous motion may keep submitting
        // deadline checks but must not starve re-reading existing regions.
        if(submittedOnce&&allowed&&now-lastRecovery>=recoveryMs)return DiscoveryReason::recovery;
        if(waiting&&allowed){
            if(urgent)return DiscoveryReason::trackLoss;
            if(localPending)return DiscoveryReason::localized;
            if(now-stableSince>=settleMs)return DiscoveryReason::settled;
            if(now-since>=deadlineMs)return DiscoveryReason::deadline;
        }
        return DiscoveryReason::none;
    }
    void markSubmitted(ScreenStructure const& s,uint64_t now,DiscoveryReason reason){
        if(!submittedOnce||reason==DiscoveryReason::recovery)lastRecovery=now;
        submitted=s;submittedOnce=true;waiting=false;urgent=false;localPending=false;lastSubmit=now;
    }
};
}
