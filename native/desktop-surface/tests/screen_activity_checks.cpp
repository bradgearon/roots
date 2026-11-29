// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "screen_activity.h"
#include "detector_postprocess.h"
#include <cstdlib>
#include <iostream>
using namespace roots::surface;
void check(bool ok){if(!ok){std::cerr<<"activity check failed\n";std::exit(1);}}
int main(){
    ScreenStructure a,b,c;a.width=b.width=c.width=1920;a.height=b.height=c.height=1080;
    for(int i=0;i<12;++i){b.tiles[i].horizontal=80;c.tiles[i+20].horizontal=80;}
    SceneActivity gate;
    check(gate.observe(a,0)==DiscoveryReason::none);
    check(gate.observe(a,100)==DiscoveryReason::none);
    check(gate.observe(a,200)==DiscoveryReason::settled);gate.markSubmitted(a,200,DiscoveryReason::settled);
    check(gate.observe(b,500)==DiscoveryReason::none);
    check(gate.observe(c,600)==DiscoveryReason::none);
    check(gate.observe(c,790)==DiscoveryReason::settled);gate.markSubmitted(c,790,DiscoveryReason::settled);
    check(gate.observe(c,1000)==DiscoveryReason::none);
    for(uint64_t ms=1100;ms<2000;ms+=100)check(gate.observe(ms%200?b:a,ms)==DiscoveryReason::none);
    check(gate.observe(b,2000)==DiscoveryReason::deadline);gate.markSubmitted(b,2000,DiscoveryReason::deadline);
    check(gate.observe(b,6000)==DiscoveryReason::recovery);gate.markSubmitted(b,6000,DiscoveryReason::recovery);
    check(gate.observe(a,6300)==DiscoveryReason::none);
    check(gate.observe(a,6500)==DiscoveryReason::settled);gate.markSubmitted(a,6500,DiscoveryReason::settled);
    check(gate.observe(b,7000)==DiscoveryReason::none);
    check(gate.observe(b,7200)==DiscoveryReason::settled);gate.markSubmitted(b,7200,DiscoveryReason::settled);
    check(gate.observe(c,9600)==DiscoveryReason::none);
    check(gate.observe(c,9800)==DiscoveryReason::settled);gate.markSubmitted(c,9800,DiscoveryReason::settled);
    check(gate.observe(c,10100)==DiscoveryReason::recovery);
    std::vector<uint8_t> image(64*64,20);
    auto flat=describeScreen(image.data(),64,64,64);check(flat.tiles[0].luminance==20&&flat.tiles[0].horizontal==0);
    std::vector<float> map(32*16,0.f);
    for(int y=3;y<6;++y)for(int x=4;x<14;++x)map[y*32+x]=.9f;
    for(int y=9;y<12;++y)for(int x=20;x<25;++x)map[y*32+x]=.3f;
    auto boxes=decodeTextMap(map.data(),32,16,320,160);
    check(boxes.size()==1&&boxes[0].bounds.left<=40&&boxes[0].bounds.right>=140&&boxes[0].bounds.top<=30);
    std::cout<<"screen activity and detection postprocessing checks passed\n";
}
