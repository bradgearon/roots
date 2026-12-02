#include "../pcm_meter.h"
#include <cassert>
#include <cstdint>
#include <thread>
#include <iostream>

int main(){
    roots::audio::PcmMeter m;
    const std::int16_t data[]={-32768,0,32767,-10,10};
    m.add(data,5);
    m.add(nullptr,3,true);
    auto stats=m.take();
    assert(stats.samples==8&&stats.peak==32768);
    assert(stats.squareSum==1073741824ull+1073676289ull+200ull);
    stats=m.take();
    assert(stats.samples==0&&stats.squareSum==0&&stats.peak==0);
    const std::int16_t one[]={-100};
    std::thread producer([&]{for(unsigned i=0;i<10000;++i)m.add(one,1);});
    std::uint64_t count=0,square=0;
    for(unsigned i=0;i<1000;++i){auto x=m.take();count+=x.samples;square+=x.squareSum;}
    producer.join();
    stats=m.take();count+=stats.samples;square+=stats.squareSum;
    assert(count==10000&&square==100000000);
    std::cout<<"PCM meter tests passed\n";
}
