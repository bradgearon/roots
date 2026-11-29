// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "surface_debug.h"
#include <iostream>
#include <cstdlib>
using namespace roots::surface;
static void check(bool ok){if(!ok)std::exit(1);}
int main(){
    DebugFeed feed;feed.reset(7);DebugSnapshot snap;
    feed.change(7,[](auto& d){d.result=1;d.found.push_back({{10,20,30,40},1});});
    check(feed.readIfChanged(7,0,snap)&&snap.result==1&&snap.found.size()==1);
    auto rev=snap.revision;
    check(!feed.readIfChanged(7,rev,snap));
    feed.change(7,[](auto& d){d.active=2;d.phase=DebugPhase::detecting;});
    check(feed.readIfChanged(7,rev,snap)&&snap.active==2&&snap.result==1&&snap.found.size()==1);
    feed.change(7,[](auto& d){d.result=2;d.found.clear();d.phase=DebugPhase::recognizing;});
    check(feed.readIfChanged(7,snap.revision,snap)&&snap.result==2&&snap.found.empty());
    feed.reset(8);
    feed.change(7,[](auto& d){d.result=99;d.found.push_back({{1,2,3,4},1});});
    check(feed.readIfChanged(7,snap.revision,snap)&&snap.found.empty());
    check(feed.readIfChanged(8,0,snap)&&snap.epoch==8&&snap.result==0&&snap.found.empty());
    std::cout<<"retained debug snapshot checks passed\n";
}
