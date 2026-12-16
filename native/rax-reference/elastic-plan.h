#pragma once
// Backend-neutral RAX resident placement. Same selection vocabulary as
// the desktop worker-backed runner; dense matrices are divided by rows,
// never by bytes inside a quantization block.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace roots::rax2::elastic {
inline constexpr uint64_t mib=1024ull*1024;
enum class Device{cpu,gpu,automatic};
struct Selection{
    Device device=Device::automatic;
    bool automatic_budget=true,elastic=true,workers=true;
    uint64_t cap=UINT64_MAX;
};
inline Selection parse(std::string_view text){
    Selection s;
    if(text=="auto")return s;
    if(text=="cpu"){s.device=Device::cpu;return s;}
    if(text=="vulkan"||text=="gpu"){s.device=Device::gpu;return s;}
    auto at=text.find('@'),plus=text.find('+');
    if(at==text.npos||plus==text.npos||at>=plus)throw std::invalid_argument("RAX selection: gpu@auto+elastic+workers or cpu");
    auto dev=text.substr(0,at),cap=text.substr(at+1,plus-at-1),flags=text.substr(plus);
    if(dev=="cpu")s.device=Device::cpu;
    else if(dev=="gpu"||dev=="vulkan"||dev=="auto")s.device=Device::automatic;
    else throw std::invalid_argument("RAX selection device");
    if(flags!="+elastic+workers"&&flags!="+workers+elastic"&&flags!="+workers"&&flags!="+elastic")
        throw std::invalid_argument("RAX selection worker/elastic flags");
    s.elastic=flags!="+workers";
    if(cap!="auto"){
        uint64_t n=0;if(cap.empty())throw std::invalid_argument("RAX selection budget");
        for(char c:cap){if(c<'0'||c>'9'||(n=n*10+unsigned(c-'0'))>65536)throw std::invalid_argument("RAX selection budget");}
        if(!n)throw std::invalid_argument("RAX selection budget");
        s.automatic_budget=false;s.cap=n*mib;
    }
    return s;
}
inline uint64_t after_headroom(uint64_t free,uint64_t minimum){
    const auto reserve=std::max(minimum,free/8);
    return free>reserve?free-reserve:0;
}
inline uint64_t padded(uint64_t bytes){if(bytes>UINT64_MAX-3)throw std::length_error("RAX allocation extent");return (bytes+3)/4*4;}
inline uint64_t fitting_rows(uint64_t row_bytes,uint64_t limit){
    if(!row_bytes)return 0;return (limit/4*4)/row_bytes;
}
struct Chunk{uint64_t row,rows;bool gpu;};
inline std::vector<Chunk> partition(uint64_t rows,uint64_t row_bytes,uint64_t ram,uint64_t gpu,uint64_t gpu_range,double fraction){
    if(!rows||!row_bytes||rows>UINT64_MAX/row_bytes||!std::isfinite(fraction)||fraction<0||fraction>1)
        throw std::invalid_argument("RAX row partition");
    const auto cpu_max=fitting_rows(row_bytes,ram),gpu_max=fitting_rows(row_bytes,gpu);
    uint64_t g=std::min<uint64_t>(gpu_max,uint64_t(std::round(double(rows)*fraction)));
    if(rows-g>cpu_max)g=rows-cpu_max;
    if(g>gpu_max||g>rows)throw std::length_error("RAX packed weight memory budget");
    auto one=fitting_rows(row_bytes,gpu_range);
    if(row_bytes%4&&one>1&&one%2)--one;
    if(g&&!one)throw std::length_error("RAX Vulkan row exceeds descriptor range");
    std::vector<Chunk> out;
    for(uint64_t at=0;at<g;){
        const auto count=std::min(g-at,one);const auto charge=padded(count*row_bytes);
        if(charge>gpu)throw std::length_error("RAX Vulkan padding budget");
        out.push_back({at,count,true});gpu-=charge;at+=count;
    }
    if(g<rows)out.push_back({g,rows-g,false});
    return out;
}
inline unsigned batch_capacity(unsigned context,unsigned backend_limit,uint64_t bytes_per_token,uint64_t remaining){
    if(!context||!backend_limit||!bytes_per_token)throw std::invalid_argument("RAX microbatch geometry");
    return unsigned(std::min<uint64_t>({context,backend_limit,remaining/bytes_per_token}));
}
}
