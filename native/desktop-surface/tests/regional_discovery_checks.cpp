// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "regional_discovery.h"
#include <cstdlib>
#include <iostream>
using namespace roots::surface;
void check(bool ok,const char* what){if(!ok){std::cerr<<what<<'\n';std::exit(1);}}
FrameChangeMap tile(int x,int y){
    FrameChangeMap m;m.includeRect({x*60,y*60,x*60+1,y*60+1},1920,1080);return m;
}
int main(){
    FrameChangeMap empty;
    RegionActivity activity;
    auto initial=activity.take(0);
    check(initial.full&&initial.reason==RegionTrigger::initial,"initial full scan");
    check(activity.take(100).reason==RegionTrigger::none,"no quiet rescan");
    auto a=tile(2,3),b=tile(27,12);
    activity.observe(a,empty,150);
    auto local=activity.take(150);
    check(!local.full&&local.reason==RegionTrigger::localized&&local.tiles.changed(2,3),"localized immediate");
    activity.observe(a,empty,151);
    activity.observe(b,empty,152);
    auto independent=activity.take(152);
    check(independent.tiles.changed(27,12)&&!independent.tiles.changed(2,3),"independent cooldown");
    check(activity.take(299).tiles.empty(),"cooldown not bypassed");
    check(activity.take(300).tiles.changed(2,3),"queued dirt survives cooldown");
    activity.observe(empty,b,302);
    check(activity.take(302).reason==RegionTrigger::trackLoss,"track loss urgent and localized");

    RegionActivity motion;
    motion.take(0);
    auto moving=empty;
    for(int i=0;i<7;++i)mergeDiscoveryTiles(moving,tile(i,16));
    auto both=moving;mergeDiscoveryTiles(both,tile(20,2));
    motion.observe(both,empty,150);
    motion.observe(moving,empty,180);
    check(motion.take(194).tiles.empty(),"settle delay");
    auto settled=motion.take(195);
    check(settled.tiles.changed(20,2)&&discoveryTileCount(settled.tiles)==1,"animation cannot starve stable region");
    for(uint64_t t=200;t<=370;t+=10)motion.observe(moving,empty,t);
    auto deadline=motion.take(370);
    check(deadline.reason==RegionTrigger::deadline&&discoveryTileCount(deadline.tiles)==7,"motion deadline");
    check(motion.take(4000).reason==RegionTrigger::recovery,"full periodic recovery");

    auto unionMap=a;mergeDiscoveryTiles(unionMap,b);
    auto plan=planDiscovery(unionMap,1920,1080);
    check(!plan.full&&plan.boxes.size()==2,"disjoint regions remain independent");
    check(containsRegion(plan.boxes[0],{120,180,180,240})&&containsRegion(plan.boxes[1],{1620,720,1680,780}),"padding contains both pending regions");
    check(plan.boxes[0].left<120&&plan.boxes[0].right>180,"context padding");
    check(!containsRegion(plan.boxes[0],{1620,720,1680,780}),"unrelated crop not invalidated");
    check(planDiscovery(empty,1920,1080).boxes.empty(),"no dirty input");
    check(planDiscovery(allDiscoveryTiles(),1920,1080).full,"broad-change full fallback");
    auto source=mapDetectionToSource({500,200,800,450},{10,20,70,50});
    check(source&&source->left==510&&source->top==220&&source->right==570&&source->bottom==250,"crop coordinates mapped to source");
    check(!mapDetectionToSource({500,200,800,450},{-1,0,30,30}),"invalid crop-local bounds rejected");

    constexpr int w=1919,h=1079;
    std::vector<uint8_t> before(size_t(w)*h,0),after=before;
    check(compareDiscoveryGray(before.data(),after.data(),w,h).empty(),"CPU unchanged");
    after.back()=1;
    auto exact=compareDiscoveryGray(before.data(),after.data(),w,h);
    check(discoveryTileCount(exact)==1&&exact.changed(31,17),"odd-size CPU last pixel");
    auto edge=planDiscovery(exact,w,h);
    check(!edge.full&&edge.boxes.size()==1&&edge.boxes[0].right==w&&edge.boxes[0].bottom==h,"edge context clamped");
    // All selected tiles must be covered, even if fragmentation invokes the full fallback.
    FrameChangeMap sparse;
    for(int y=0;y<18;y+=3)for(int x=0;x<32;x+=5)mergeDiscoveryTiles(sparse,tile(x,y));
    auto bounded=planDiscovery(sparse,w,h);
    check(bounded.boxes.size()<=12,"bounded region count");
    for(int y=0;y<18;++y)for(int x=0;x<32;++x)if(sparse.changed(x,y)){
        PixelRect r{w*x/32,h*y/18,w*(x+1)/32,h*(y+1)/18};
        check(std::any_of(bounded.boxes.begin(),bounded.boxes.end(),[&](auto box){return containsRegion(box,r);}),"coverage");
    }
    std::cout<<"Regional scheduling, dirty-tile coverage, CPU changes and coordinate mapping passed.\n";
}
