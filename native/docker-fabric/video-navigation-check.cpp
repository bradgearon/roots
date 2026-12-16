#include "video-navigation.h"
#include <iostream>
#include <utility>
using roots::memory::video_navigation::tune;
int main(){
    std::vector<std::pair<int,int>> c={{1,0},{1,0},{2,0},{2,0},{3,0},{3,0},{1,65536}};
    const auto key=[](const auto& x){return x;};
    auto check=[](bool v){if(!v)throw std::runtime_error("navigation contract");};
    check(tune(c,0,2,key)==2);
    check(tune(c,2,2,key)==4);
    check(tune(c,4,2,key)==6);
    check(tune(c,6,2,key)==0);
    check(tune(c,0,1,key)==6);
    check(tune(c,0,4,key)==1);
    check(tune(c,1,3,key)==0);
    check(tune(c,1,2,key)==2);
    check(tune(c,3,1,key)==0);
    check(tune(c,6,4,key)==6);
    check(tune(std::vector<std::pair<int,int>>{},0,2,key)==0);
    size_t i=0;for(int a:{2,2,1,4,2})i=tune(c,i,a,key);check(i==4);
    std::cout<<"video_navigation_validated=yes wraparound=yes queued_sequence=yes\n";
}
