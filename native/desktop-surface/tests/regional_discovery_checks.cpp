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
    static_assert(RegionActivity::settleMs==30&&RegionActivity::deadlineMs==30&&RegionActivity::minIntervalMs==30);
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
    check(activity.take(179).tiles.empty(),"cooldown not bypassed");
    check(activity.take(180).tiles.changed(2,3),"queued dirt survives cooldown");
    activity.observe(empty,b,302);
    check(activity.take(302).reason==RegionTrigger::trackLoss,"track loss urgent and localized");

    RegionActivity motion;
    motion.take(0);
    auto moving=empty;
    for(int i=0;i<7;++i)mergeDiscoveryTiles(moving,tile(i,16));
    auto both=moving;mergeDiscoveryTiles(both,tile(20,2));
    motion.observe(both,empty,150);
    motion.observe(moving,empty,170);
    check(motion.take(179).tiles.empty(),"settle and deadline delay");
    // With both limits at 30 ms, a stable tile settles while the animated
    // tiles become eligible at their motion deadline in the same dispatch.
    auto ready=motion.take(180);
    check(ready.tiles.changed(20,2)&&discoveryTileCount(ready.tiles)==8,"stable region and moving regions dispatch at 30 ms");
    motion.observe(moving,empty,181);
    motion.observe(moving,empty,200);
    motion.observe(moving,empty,210);
    check(motion.take(210).tiles.empty(),"new motion has not reached its deadline");
    auto deadline=motion.take(211);
    check(deadline.reason==RegionTrigger::deadline&&discoveryTileCount(deadline.tiles)==7,"30 ms motion deadline");
    check(motion.take(4000).reason==RegionTrigger::recovery,"full periodic recovery");

    RegionActivity recovery;
    recovery.take(0);
    recovery.observe(a,empty,4000);
    auto popup=recovery.take(4000);
    check(!popup.full&&popup.reason==RegionTrigger::localized,"ready popup precedes recovery");
    check(recovery.take(4001).reason==RegionTrigger::recovery,"deferred recovery still runs");
    RegionRevisions revisions;
    revisions.update(allDiscoveryTiles(),1);
    revisions.update(a,2);
    check(!revisions.unchangedSince({120,180,180,240},1920,1080,1),"changed title is not fresh");
    check(revisions.unchangedSince({1620,720,1680,780},1920,1080,1),"unrelated animation does not invalidate OCR");
    check(revisions.unchangedSince({120,180,180,240},1920,1080,2),"new OCR revision accepted");
    auto titleDirty=tile(29,1);
    const PixelRect title{1300,60,1850,110};
    includeKnownText(titleDirty,{title},1920,1080);
    auto titlePlan=planDiscovery(titleDirty,1920,1080);
    check(std::any_of(titlePlan.boxes.begin(),titlePlan.boxes.end(),[&](auto r){return containsRegion(r,title);}),"dirty title part discovers whole title");
    check(!knownCoversProposal({1700,60,1850,110},title,1920,1080),"partial title must not skip wider proposal");
    check(knownCoversProposal(title,{1304,62,1848,109},1920,1080),"unchanged complete title can skip");
    auto clipped=extendClippedText({1652,60,1850,100},{1650,0,1920,180},1920,1080);
    check(clipped.left<1650&&clipped.right==1850,"extend artificial left edge");
    auto physical=extendClippedText({1,60,190,100},{0,0,400,180},1920,1080);
    check(physical.left==1,"do not extend a physical edge");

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
