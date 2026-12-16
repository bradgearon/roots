#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace roots::memory::video_navigation {
// Channel identity is independent of pixel interpretation. The first
// candidate in a group is its preferred interpretation.
template<class Channels,class Key>
std::size_t tune(const Channels& channels,std::size_t index,int action,Key key){
    if(channels.empty())return 0;
    if(index>=channels.size()||action<1||action>4)throw std::invalid_argument("tune index/action");
    const auto here=key(channels[index]);
    std::vector<std::size_t> options;
    for(std::size_t i=0;i<channels.size();++i){
        const auto id=key(channels[i]);
        if(action<=2){
            if(std::none_of(options.begin(),options.end(),[&](auto j){return key(channels[j])==id;}))options.push_back(i);
        }else if(id==here)options.push_back(i);
    }
    const auto it=std::find_if(options.begin(),options.end(),[&](auto j){return action<=2?key(channels[j])==here:j==index;});
    if(it==options.end())throw std::logic_error("missing tune channel");
    const auto pos=static_cast<std::size_t>(it-options.begin());
    const auto step=(action==1||action==3)?options.size()-1:1;
    return options[(pos+step)%options.size()];
}
}
