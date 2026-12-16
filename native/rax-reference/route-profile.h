#pragma once
// Portable, bounded profile of qualified dense projection implementations.
// No device pointers. The enclosing archive binds model, binary, device,
// memory partition and numerical configuration before restoring any state.
#include <tuple>
#include <map>
#include <vector>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <algorithm>
namespace roots::rax2::route_profile {
using Key=std::tuple<unsigned,unsigned,unsigned,unsigned>;
using Routes=std::map<Key,bool>;
inline constexpr size_t max_routes=4096;
inline constexpr size_t max_bytes=2*max_routes*5*4+32;
inline bool valid(const Key& k){
    auto [type,rows,cols,tokens]=k;
    return type<=14&&rows&&rows<=262144&&cols&&cols<=65536&&tokens&&tokens<=2048;
}
inline std::vector<uint8_t> encode(const Routes& cpu,const Routes& gpu){
    if(cpu.size()>max_routes||gpu.size()>max_routes)throw std::length_error("RAX route profile extent");
    std::vector<uint8_t> out((3+5*(cpu.size()+gpu.size()))*4);
    uint32_t header[]{0x32505252u,uint32_t(cpu.size()),uint32_t(gpu.size())};
    std::memcpy(out.data(),header,sizeof(header));size_t at=sizeof(header);
    for(const auto* routes:{&cpu,&gpu})for(auto& [k,v]:*routes){
        auto [type,rows,cols,tokens]=k;
        uint32_t record[]{type,rows,cols,tokens,v?1u:0u};
        std::memcpy(out.data()+at,record,sizeof(record));at+=sizeof(record);
    }
    return out;
}
inline bool decode(const uint8_t* data,size_t bytes,Routes& cpu,Routes& gpu){
    if(!data||bytes<12||bytes>max_bytes)return false;
    uint32_t h[3];std::memcpy(h,data,12);
    if(h[0]!=0x32505252u||h[1]>max_routes||h[2]>max_routes||bytes!=12+size_t(h[1]+h[2])*20)return false;
    Routes c,g;size_t at=12;
    for(unsigned n=0;n<2;++n)for(unsigned i=0;i<h[n+1];++i){
        uint32_t v[5];std::memcpy(v,data+at,20);at+=20;
        Key key{v[0],v[1],v[2],v[3]};
        if(!valid(key)||v[4]>1||!(n?g:c).emplace(key,v[4]!=0).second)return false;
    }
    cpu.swap(c);gpu.swap(g);return true;
}
}
