// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "screen_activity.h"
#include "frame_change_map.h"
#include "detector_postprocess.h"
#include <cstdlib>
#include <iostream>
using namespace roots::surface;
void check(bool ok){if(!ok){std::cerr<<"activity check failed\n";std::exit(1);}}
int main(){
    ScreenStructure a,b,c;a.width=b.width=c.width=1920;a.height=b.height=c.height=1080;
    for(int i=0;i<12;++i){b.tiles[i].horizontal=80;c.tiles[i+20].horizontal=80;}
    SceneActivity gate;
    check(gate.observe(a,0)==DiscoveryReason::initial);gate.markSubmitted(a,0,DiscoveryReason::initial);
    check(gate.observe(a,100)==DiscoveryReason::none);
    check(gate.observe(a,200)==DiscoveryReason::none);
    check(gate.observe(b,500)==DiscoveryReason::none);
    check(gate.observe(c,550)==DiscoveryReason::none);
    check(gate.observe(c,594)==DiscoveryReason::none);
    check(gate.observe(c,595)==DiscoveryReason::settled);gate.markSubmitted(c,595,DiscoveryReason::settled);
    for(uint64_t ms=800;ms<1020;ms+=100)check(gate.observe(ms%200?a:b,ms)==DiscoveryReason::none);
    check(gate.observe(b,1020)==DiscoveryReason::deadline);gate.markSubmitted(b,1020,DiscoveryReason::deadline);
    check(gate.observe(b,4000)==DiscoveryReason::recovery);gate.markSubmitted(b,4000,DiscoveryReason::recovery);
    check(gate.observe(a,4300)==DiscoveryReason::none);
    check(gate.observe(a,4345)==DiscoveryReason::settled);gate.markSubmitted(a,4345,DiscoveryReason::settled);
    // Loss is urgent but must respect the minimum interval, even when
    // the tracker reports the actual loss on only one observation.
    check(gate.observe(a,4355,true)==DiscoveryReason::none);
    check(gate.observe(a,4494)==DiscoveryReason::none);
    check(gate.observe(a,4495)==DiscoveryReason::trackLoss);gate.markSubmitted(a,4495,DiscoveryReason::trackLoss);
    check(gate.observe(a,4505)==DiscoveryReason::none);
    check(gate.observe(b,4700,true)==DiscoveryReason::trackLoss);gate.markSubmitted(b,4700,DiscoveryReason::trackLoss);
    check(gate.observe(b,7900)==DiscoveryReason::none);
    check(gate.observe(b,8000)==DiscoveryReason::recovery);
    // A single small badge is urgent even when its structural change is weak.
    SceneActivity badge;auto name=a;name.tiles[100].horizontal=12;
    check(badge.observe(a,0)==DiscoveryReason::initial);badge.markSubmitted(a,0,DiscoveryReason::initial);
    check(badge.observe(name,10)==DiscoveryReason::none);
    check(badge.observe(name,149)==DiscoveryReason::none);
    check(badge.observe(name,150)==DiscoveryReason::localized);badge.markSubmitted(name,150,DiscoveryReason::localized);
    check(badge.observe(name,151)==DiscoveryReason::none);
    // Exact small dirty rectangles can reveal text missed by the sampled summary.
    check(badge.observe(name,170,false,true)==DiscoveryReason::none);
    check(badge.observe(name,299)==DiscoveryReason::none);
    check(badge.observe(name,300)==DiscoveryReason::localized);badge.markSubmitted(name,300,DiscoveryReason::localized);
    check(badge.observe(name,500)==DiscoveryReason::none);
    FrameChangeMap changeMap;changeMap.opaque=true;
    check(changeMap.empty());
    auto set=[&](int x,int y){int i=y*changeMap.columns+x;changeMap.bits[i/32]|=uint32_t(1)<<(i%32);};
    set(4,3);set(5,3);set(4,4);set(5,4);
    check(!changeMap.empty()&&changeMap.changed(5,4)&&!changeMap.changed(6,4));
    auto patches=changeMap.partial(1921,1081);
    check(patches&&patches->size()==1);
    auto p=patches->front();
    check(p.left==1921*4/32&&p.right==1921*6/32&&p.top==1081*3/18&&p.bottom==1081*5/18);
    changeMap.opaque=false;check(!changeMap.partial(1921,1081));
    changeMap.opaque=true;changeMap.bits.fill(~uint32_t(0));check(!changeMap.partial(1920,1080));
    changeMap.bits.fill(0);for(int i=0;i<13;++i)set(i*2,0);
    check(!changeMap.partial(1920,1080));
    // Native rectangles share the shader's odd-size tile partition.
    FrameChangeMap dirty;
    check(dirty.includeRect({10,10,11,11},321,181));
    check(dirty.changed(1,1)&&!dirty.changed(0,0));
    check(dirty.includeRect({320,180,321,181},321,181));
    check(dirty.changed(31,17));
    check(!dirty.includeRect({0,0,322,181},321,181));
    check(!dirty.includeRect({0,0,0,1},321,181));
    auto dirtyPatches=dirty.partial(321,181,false);
    check(dirtyPatches&&dirtyPatches->size()==2);
    check(!dirty.partial(321,181)); // native metadata does not establish opacity
    check(dirty.includeRect({0,0,321,181},321,181)&&!dirty.partial(321,181,false));
    std::vector<uint8_t> image(64*64,20);
    auto flat=describeScreen(image.data(),64,64,64);check(flat.tiles[0].luminance==20&&flat.tiles[0].horizontal==0);
    std::vector<float> map(32*16,0.f);
    for(int y=3;y<6;++y)for(int x=4;x<14;++x)map[y*32+x]=.9f;
    for(int y=9;y<12;++y)for(int x=20;x<25;++x)map[y*32+x]=.3f;
    auto boxes=decodeTextMap(map.data(),32,16,320,160);
    check(boxes.size()==1&&boxes[0].bounds.left<=40&&boxes[0].bounds.right>=140&&boxes[0].bounds.top<=30);
    std::cout<<"screen activity and detection postprocessing checks passed\n";
}
