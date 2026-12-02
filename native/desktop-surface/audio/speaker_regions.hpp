// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Model-independent 10ms activity texture and bounded region accumulator.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace roots::audio {
constexpr int rate=16000, frame=160, slots=8;
// 0=silence, -1=ambiguous/overlap, 1..8=anonymous model channels.
inline int activity(const float* p) {
    int active=0, label=0;
    float best=0, second=0;
    for(int i=0;i<slots;++i) {
        if(!std::isfinite(p[i])||p[i]<0||p[i]>1.001f) throw std::runtime_error("bad probability");
        if(p[i]>=.50f){++active;label=i+1;}
        if(p[i]>best){second=best;best=p[i];}else second=std::max(second,p[i]);
    }
    if(active>1||(active==1&&best-second<.15f))return -1;
    return active==1?label:(best>=.35f?-1:0);
}

// CPU acoustic dirty-region hint. Cheap energy + broad-band Goertzel flux.
// A changed phoneme is not a new speaker. This signal never suppresses input
// to the diarizer, changes a track ID or certifies a single-speaker interval.
class AcousticChange {
    std::array<float,8> previous{};
    std::array<float,8> coefficient{};
    float lastEnergy=0;
    bool initialized=false;
public:
    AcousticChange(){
        constexpr float bins[]={125,250,500,1000,2000,3000,4500,6500};
        for(int b=0;b<8;++b)coefficient[b]=2*std::cos(6.28318530718f*bins[b]/rate);
    }
    bool changed(const int16_t* pcm){
        float energy=0;
        std::array<float,8> x{},y{};
        for(int i=0;i<frame;++i){
            float s=pcm[i]/32768.f;energy+=s*s;
            for(int b=0;b<8;++b){float z=s+coefficient[b]*x[b]-y[b];y[b]=x[b];x[b]=z;}
        }
        float flux=0;
        for(int b=0;b<8;++b){
            float e=std::log1p(std::max(0.f,x[b]*x[b]+y[b]*y[b]-coefficient[b]*x[b]*y[b]));
            flux+=std::abs(e-previous[b]);previous[b]=e;
        }
        energy=std::sqrt(energy/frame);
        bool dirty=!initialized||std::abs(energy-lastEnergy)>.015f||flux>2.f;
        initialized=true;lastEnergy=energy;return dirty;
    }
};

// Cheap, amplitude-normalized spectral texture for deciding when a
// diarizer slot needs another embedding. This is not a voiceprint and
// cannot establish a speaker identity by itself.
struct VoiceTexture {
    std::array<float,4> correlation{};
    bool valid=false;
};
inline VoiceTexture voiceTexture(const std::vector<int16_t>& pcm){
    VoiceTexture out;
    if(pcm.size()<size_t(rate/5))return out;
    constexpr std::array<size_t,4> lags{1,4,12,32};
    std::array<double,4> xy{},xx{},yy{};
    double energy=0;
    size_t n=0;
    // One observation per four samples is enough for this coarse check.
    for(size_t i=lags.back();i<pcm.size();i+=4){
        double x=pcm[i]/32768.0;energy+=x*x;++n;
        for(size_t k=0;k<lags.size();++k){
            double y=pcm[i-lags[k]]/32768.0;
            xy[k]+=x*y;xx[k]+=x*x;yy[k]+=y*y;
        }
    }
    if(n==0||energy/n<.000009)return out;
    for(size_t k=0;k<lags.size();++k)
        out.correlation[k]=float(std::clamp(xy[k]/std::sqrt(std::max(1e-12,xx[k]*yy[k])),-1.0,1.0));
    out.valid=true;
    return out;
}
inline float textureDistance(const VoiceTexture& a,const VoiceTexture& b){
    if(!a.valid||!b.valid)return 0.f;
    float d=0;
    for(size_t k=0;k<a.correlation.size();++k)d+=std::abs(a.correlation[k]-b.correlation[k]);
    return d/float(a.correlation.size());
}

// Stateful anti-aliasing decimator from 48 kHz to 16 kHz. Fixed FIR;
// no device transfers or per-frame allocations. Keeps phase across packets.
class Decimator {
    std::array<float,63> taps{},history{};
    unsigned at=0,phase=0;
public:
    Decimator(){
        double sum=0;
        for(int i=0;i<63;++i){
            int d=i-31;constexpr double fc=6800.0/48000.0;
            double sinc=d?std::sin(2*3.141592653589793*fc*d)/(3.141592653589793*d):2*fc;
            taps[i]=float(sinc*(.54-.46*std::cos(2*3.141592653589793*i/62)));
            sum+=taps[i];
        }
        for(float& t:taps)t=float(t/sum);
    }
    void push(const int16_t* pcm,size_t n,std::vector<int16_t>& out){
        for(size_t i=0;i<n;++i){
            history[at]=pcm[i];at=(at+1)%63;
            if(++phase!=3)continue;
            phase=0;float sum=0;
            for(unsigned j=0;j<63;++j)sum+=taps[j]*history[(at+j)%63];
            out.push_back(int16_t(std::clamp(std::lround(sum),-32768l,32767l)));
        }
    }
};

struct Region {
    uint64_t first=0;
    int label=0;
    unsigned dirty=0;
    std::vector<int16_t> pcm;
};

// Commit only after 100ms of a changed label. A short disputed region
// becomes unknown rather than being silently attributed to its neighbor.
// Long regions have a configurable bounded release cadence. The live
// speaker worker uses one second so voice evidence reaches ASR in time.
class Regions {
    Region active,pending;
    bool has=false;
    AcousticChange acoustic;
    static constexpr size_t stable=10*frame;
    size_t limit;
    template<class Emit> void finish(Region& r,Emit& emit){
        if(r.label!=0&&!r.pcm.empty())emit(r);
        r=Region{};
    }
    template<class Emit> void flushPending(Emit& emit){
        if(pending.pcm.empty())return;
        finish(active,emit);
        pending.label=-1;finish(pending,emit);has=false;
    }
    static void add(Region& r,uint64_t first,int label,const int16_t* pcm,bool dirty){
        if(r.pcm.empty()){r.first=first;r.label=label;}
        r.dirty+=dirty;r.pcm.insert(r.pcm.end(),pcm,pcm+frame);
    }
public:
    explicit Regions(size_t maxSamples=6*rate):limit(std::max(size_t(stable),maxSamples)){}
    template<class Emit> void push(uint64_t first,int label,const int16_t* pcm,Emit emit){
        bool dirty=acoustic.changed(pcm);
        if(!has){active.label=label;has=true;}
        if(label==active.label){
            if(!pending.pcm.empty()){
                if(pending.label==0&&active.label>0){
                    // Brief silence within the same voice is not another speaker.
                    if(active.pcm.empty())active.first=pending.first;
                    active.dirty+=pending.dirty;
                    active.pcm.insert(active.pcm.end(),pending.pcm.begin(),pending.pcm.end());
                    pending=Region{};
                }else{flushPending(emit);has=true;active.label=label;}
            }
            add(active,first,label,pcm,dirty);
        }else{
            if(!pending.pcm.empty()&&pending.label!=label){
                flushPending(emit);has=true;active.label=label;
                add(active,first,label,pcm,dirty);
            }else{
                add(pending,first,label,pcm,dirty);
                if(pending.pcm.size()>=stable){
                    finish(active,emit);active=std::move(pending);pending=Region{};has=true;
                }
            }
        }
        if(active.pcm.size()>=limit){
            int keep=active.label;finish(active,emit);active.label=keep;
        }
    }
    template<class Emit> void finishAll(Emit emit){finish(active,emit);if(!pending.pcm.empty()){pending.label=-1;finish(pending,emit);}has=false;}
};
}
