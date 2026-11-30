// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "speaker_regions.hpp"
#include <iostream>
#include <cstdlib>
#include <numeric>

using namespace roots::audio;
void check(bool ok,const char* message){
    if(!ok){std::cerr<<message<<'\n';std::exit(1);}
}
int main(){
    std::array<float,8> p{};
    p[2]=.9f;check(activity(p.data())==3,"speaker slot");
    p[4]=.8f;check(activity(p.data())==-1,"overlap must be unknown");
    p={};p[0]=.40f;check(activity(p.data())==-1,"uncertain activity");
    p={};check(activity(p.data())==0,"silence");
    Decimator a,b;
    std::vector<int16_t> pcm(48000),whole,split;
    for(size_t i=0;i<pcm.size();++i)pcm[i]=int16_t(12000*std::sin(6.28318530718*440*i/48000));
    a.push(pcm.data(),pcm.size(),whole);
    for(size_t i=0;i<pcm.size();){
        size_t n=std::min(size_t(997),pcm.size()-i);
        b.push(pcm.data()+i,n,split);i+=n;
    }
    check(whole.size()==16000&&whole==split,"streaming FIR phase is packet invariant");
    auto texture=voiceTexture(whole);
    auto quieter=whole;for(auto& sample:quieter)sample/=2;
    check(texture.valid&&textureDistance(texture,voiceTexture(quieter))<.01f,"Texture independent of amplitude");
    check(!voiceTexture(std::vector<int16_t>(rate)).valid,"Silence is not a texture profile");
    std::array<int16_t,frame> samples{};samples[0]=10000;
    AcousticChange dirty;check(dirty.changed(samples.data()),"first acoustic frame dirty");
    check(!dirty.changed(samples.data()),"unchanged frame");
    Regions regions;
    std::vector<Region> out;
    auto emit=[&](const Region& r){out.push_back(r);};
    uint64_t first=0;
    auto feed=[&](int slot,int frames){
        for(int i=0;i<frames;++i){regions.push(first,slot,samples.data(),emit);first+=frame;}
    };
    feed(1,30);feed(0,3);feed(1,30); // short internal pause does not split
    feed(2,30);feed(-1,15);feed(1,610);
    regions.finishAll(emit);
    check(out.size()==5,"region split count");
    check(out[0].label==1&&out[0].first==0&&out[0].pcm.size()==63*frame,"same voice, brief silence");
    check(out[1].label==2&&out[1].first==63*frame&&out[1].pcm.size()==30*frame,"speaker transition");
    check(out[2].label==-1&&out[2].pcm.size()==15*frame,"overlapping speech must not forge");
    check(out[3].label==1&&out[3].pcm.size()==6*rate&&out[4].label==1,"bounded long region");
    for(size_t i=1;i<out.size();++i)
        check(out[i].first==out[i-1].first+out[i-1].pcm.size(),"no region gaps or duplicates");
    check(out.back().first+out.back().pcm.size()==first,"all labeled input accounted for");
    Regions uncertain;out.clear();first=0;
    auto u=[&](int slot,int frames){for(int i=0;i<frames;++i){uncertain.push(first,slot,samples.data(),emit);first+=frame;}};
    u(1,20);u(2,5);u(1,20);uncertain.finishAll(emit);
    check(out.size()==3&&out[1].label==-1&&out[1].pcm.size()==5*frame,"short conflicting voice must not be attributed");
    Regions live(rate);out.clear();first=0;
    for(int i=0;i<120;++i){live.push(first,1,samples.data(),emit);first+=frame;}
    check(out.size()==1&&out[0].pcm.size()==rate,"Live speaker evidence emitted after one second");
    live.finishAll(emit);
    check(out.size()==2&&out[1].first==rate&&out[1].pcm.size()==20*frame,"Live evidence keeps source continuity");
    std::cout<<"Acoustic activity, resampling, speaker region continuity and overlap checks passed.\n";
}
