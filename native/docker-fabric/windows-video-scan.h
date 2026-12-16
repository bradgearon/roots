#pragma once
// Read-only video chunk discovery in explicitly published Fabric allocations.
// A publication-relative offset is not a system-wide GPU virtual address.
#include "windows-job-wire.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <set>
#include <sstream>
#include <utility>
namespace roots::memory::video_scan {
namespace job=local_job;
using namespace std::chrono_literals;
constexpr size_t cap=8*1024*1024,probe=64*1024;
struct region{std::string name,gen,instance;uint64_t length=0,segment=0,hot=0,hot_length=0,commits=0;};
enum class format{bgra,rgba,bgr,rgb,nv12,i420,gray,jpeg,png,h264,hevc,mpegts,mp4};
inline const char* label(format f){switch(f){case format::bgra:return "BGRA";case format::rgba:return "RGBA";case format::bgr:return "BGR24";case format::rgb:return "RGB24";case format::nv12:return "NV12";case format::i420:return "I420";case format::gray:return "GRAY";case format::jpeg:return "JPEG";case format::png:return "PNG";case format::h264:return "H264";case format::hevc:return "HEVC";case format::mpegts:return "MPEG-TS";case format::mp4:return "MP4";}return "?";}
struct candidate{region r;uint64_t offset=0;size_t size=0;unsigned w=0,h=0;format f=format::bgra;double score=0;};
struct image{unsigned w=0,h=0;std::vector<uint32_t> pixels;};
struct sample{std::vector<unsigned char> data;std::string gen;};
inline void ack(HANDLE h){job::send(h,"ACK");}
inline std::vector<region> list(std::string_view pipe,unsigned* owner_pid=nullptr){
    auto h=job::open(pipe);
    if(owner_pid){ULONG pid=0;job::check(GetNamedPipeServerProcessId(h.value,&pid)!=0,"pipe owner PID");*owner_pid=pid;}
    job::send(h.value,"RFW1 LIST");auto reply=job::receive(h.value);ack(h.value);
    std::istringstream in(reply);std::string header;std::getline(in,header);
    if(header!="OK WATCH LIST")throw std::runtime_error(header);
    std::vector<region> out;region r;
    while(in>>r.name>>r.gen>>r.length>>r.segment>>r.instance>>r.hot>>r.hot_length>>r.commits){
        if(!r.length||r.hot>r.length||r.hot_length>r.length-r.hot||out.size()>=64)
            throw std::runtime_error("bad publication geometry");
        out.push_back(r);
    }return out;
}
inline sample read(std::string_view pipe,const region& r,uint64_t offset,size_t n){
    if(!n||n>cap||offset>=r.length||n>r.length-offset)throw std::runtime_error("invalid frame range");
    auto h=job::open(pipe);
    job::send(h.value,"RFW1 READ "+r.name+" "+std::to_string(offset)+" "+std::to_string(n));
    std::istringstream in(job::receive(h.value));std::string ok,watch,kind,name,gen,instance;
    uint64_t length=0,at=0,count=0;
    in>>ok>>watch>>kind>>name>>gen>>instance>>length>>at>>count;
    if(ok!="OK"||watch!="WATCH"||kind!="DATA"||name!=r.name||instance!=r.instance||length!=r.length||at!=offset||count!=n)
        throw std::runtime_error("publication unavailable or replaced; rescan");
    sample out;out.gen=gen;out.data.reserve(n);
    const auto end=std::chrono::steady_clock::now()+5s;
    while(out.data.size()<n){
        if(std::chrono::steady_clock::now()>end)throw std::runtime_error("frame deadline");
        auto p=job::receive(h.value);
        if(p.size()>n-out.data.size())throw std::runtime_error("excess frame payload");
        out.data.insert(out.data.end(),p.begin(),p.end());
    }
    ack(h.value);return out;
}
inline size_t frame_size(format f,unsigned w,unsigned h){
    const size_t n=size_t(w)*h;
    switch(f){case format::bgra:case format::rgba:return n*4;
        case format::bgr:case format::rgb:return n*3;
        case format::nv12:case format::i420:return w%2||h%2?0:n*3/2;
        case format::gray:return n;default:return 0;}
}
inline double raw_score(const std::vector<unsigned char>& data,format f,unsigned w,unsigned h){
    const size_t ch=(f==format::bgra||f==format::rgba)?4:(f==format::rgb||f==format::bgr)?3:1;
    const size_t stride=size_t(w)*ch,rows=std::min<size_t>(h,data.size()/stride);
    if(rows<4)return 0;
    double sum=0,squares=0,hd=0,vd=0,alpha=0;size_t n=0,na=0;
    for(size_t y=1;y<rows;++y)for(size_t x=1;x<w;x+=4){
        auto at=y*stride+x*ch;
        for(size_t k=0;k<std::min<size_t>(ch,3);++k){
            const double v=data[at+k];sum+=v;squares+=v*v;
            hd+=std::abs(v-data[at+k-ch]);vd+=std::abs(v-data[at+k-stride]);++n;
        }
        if(ch==4){alpha+=data[at+3]==0||data[at+3]==255;++na;}
    }
    if(!n)return 0;
    const auto sd=std::sqrt(std::max(0.,squares/n-(sum/n)*(sum/n)));
    hd/=n;vd/=n;
    if(sd<3||std::max(hd,vd)>std::max(12.,sd*.75)||std::max(hd,vd)<.1)return 0;
    if(na&&alpha/na<.85)return 0;
    return 35+25*(1-std::min(1.,(hd+vd)/(2*sd)))+(na?10*alpha/na:0);
}
struct signature_hit {size_t offset;format f;};
inline std::vector<signature_hit> encoded_signatures(const std::vector<unsigned char>& data){
    std::vector<signature_hit> hits;
    std::array<size_t,32> avc;avc.fill(SIZE_MAX);
    std::array<size_t,64> hevc;hevc.fill(SIZE_MAX);
    for(size_t i=0;i+5<=data.size();++i){
        if(data[i]!=0||data[i+1]!=0)continue;
        size_t start=0;
        if(data[i+2]==1)start=i+3;
        else if(data[i+2]==0&&data[i+3]==1)start=i+4;
        if(!start||start+1>=data.size()||(data[start]&128))continue;
        auto a=data[start]&31,b=(data[start]>>1)&63;
        if(avc[a]==SIZE_MAX)avc[a]=i;
        if((data[start+1]&7)&&hevc[b]==SIZE_MAX)hevc[b]=i;
        i=start-1;
    }
    if(avc[7]!=SIZE_MAX&&avc[8]!=SIZE_MAX&&avc[5]!=SIZE_MAX)
        hits.push_back({std::min({avc[7],avc[8],avc[5]}),format::h264});
    if(hevc[32]!=SIZE_MAX&&hevc[33]!=SIZE_MAX&&hevc[34]!=SIZE_MAX&&
       (hevc[19]!=SIZE_MAX||hevc[20]!=SIZE_MAX||hevc[21]!=SIZE_MAX))
        hits.push_back({std::min({hevc[32],hevc[33],hevc[34]}),format::hevc});
    for(size_t i=0;i<188&&i+4*188<data.size();++i){
        bool valid=true;
        for(size_t j=0;j<5;++j)valid=valid&&data[i+j*188]==0x47;
        if(valid){hits.push_back({i,format::mpegts});break;}
    }
    for(size_t i=0;i+12<=data.size();++i){
        if(data[i+4]!='f'||data[i+5]!='t'||data[i+6]!='y'||data[i+7]!='p')continue;
        auto n=(uint32_t(data[i])<<24)|(uint32_t(data[i+1])<<16)|(uint32_t(data[i+2])<<8)|data[i+3];
        if(n>=16&&n<=4096&&n<=data.size()-i){hits.push_back({i,format::mp4});break;}
    }
    return hits;
}
struct scan_stats {uint64_t regions=0,logical_bytes=0,probes_attempted=0,probes_read=0,bytes_read=0,read_failures=0,changed_probes=0,next_chunk=0;bool more=false;};
struct scan_options {unsigned max_probes=64;uint64_t start_chunk=0;bool sequential=false;};
inline std::vector<std::string> existing_endpoints(){
    WIN32_FIND_DATAW data{};
    auto h=FindFirstFileW(L"\\\\.\\pipe\\RootsFabric-*",&data);
    if(h==INVALID_HANDLE_VALUE){
        const auto error=GetLastError();
        if(error==ERROR_FILE_NOT_FOUND||error==ERROR_PATH_NOT_FOUND||error==ERROR_NO_MORE_FILES)return {};
        job::check(false,"enumerate Fabric endpoints");
    }
    struct close_find{HANDLE h;~close_find(){FindClose(h);}} guard{h};
    std::vector<std::string> out;
    const std::wstring prefix=L"RootsFabric-";
    do{
        std::wstring full=data.cFileName;
        if(full.compare(0,prefix.size(),prefix)!=0)continue;
        const auto name=full.substr(prefix.size());
        if(name.empty()||name.size()>64||name.find_first_not_of(L"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::wstring::npos)continue;
        std::string ascii;ascii.reserve(name.size());
        for(wchar_t ch:name)ascii.push_back(static_cast<char>(ch)); // alphabet validated above
        out.push_back(std::move(ascii));
        if(out.size()>=32)break;
    }while(FindNextFileW(h,&data));
    std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
}
template<class Reader>
inline std::vector<candidate> scan_ranges(std::vector<region> regions,Reader&& reader,const std::atomic<bool>& stop,
                                   scan_options opt={},scan_stats* report=nullptr){
    if(!opt.max_probes||opt.max_probes>256)throw std::invalid_argument("probe count must be 1..256");
    scan_stats stats;stats.regions=regions.size();
    for(const auto& r:regions){
        if(!r.length||r.hot>r.length||r.hot_length>r.length-r.hot||r.length>UINT64_MAX-stats.logical_bytes)
            throw std::invalid_argument("invalid scanner region geometry");
        stats.logical_bytes+=r.length;
    }
    std::sort(regions.begin(),regions.end(),[&](const auto&a,const auto&b){return opt.sequential?a.name<b.name:(a.commits==b.commits?a.name<b.name:a.commits>b.commits);});
    const std::array<std::pair<unsigned,unsigned>,14> dims={{{1920,1080},{1280,720},{2560,1440},{3840,2160},{1024,768},{800,600},{640,480},{720,480},{720,576},{854,480},{960,540},{1366,768},{512,512},{256,256}}};
    std::vector<candidate> found;unsigned budget=opt.max_probes;
    uint64_t skip=opt.start_chunk,total_chunks=0;
    for(const auto& r:regions)total_chunks+=1+(r.length-1)/probe;
    struct observed {region r;uint64_t at;sample first;};
    std::vector<observed> observations;
    for(const auto& r:regions){
        std::set<uint64_t> visited;
        std::vector<uint64_t> offsets;
        if(opt.sequential){
            const auto chunks=1+(r.length-1)/probe;
            if(skip>=chunks){skip-=chunks;continue;}
            for(uint64_t i=skip;i<chunks&&offsets.size()<budget;++i)offsets.push_back(i*probe);
            skip=0;
        }else offsets={r.hot,r.segment?r.hot/r.segment*r.segment:0,0,r.length/4,r.length/2,r.length*3/4};
        for(auto at:offsets){
            if(stop||!budget)break;
            if(at>=r.length||!visited.insert(at).second)continue;
            --budget;++stats.probes_attempted;
            try{
                const auto wanted=static_cast<size_t>(std::min<uint64_t>(probe,r.length-at));
                auto s=reader(r,at,wanted);
                if(s.data.size()!=wanted)throw std::runtime_error("short or excess scan read");
                ++stats.probes_read;stats.bytes_read+=s.data.size();
                auto sampled=r;sampled.gen=s.gen;
                const auto first_candidate=found.size();
                double bonus=std::min(8.,2*std::log2(1.+r.commits));
                const std::array<unsigned char,3> jpg={255,216,255};
                const std::array<unsigned char,8> png={137,80,78,71,13,10,26,10};
                auto signature=[&](const auto& sig,format f){
                    auto i=std::search(s.data.begin(),s.data.end(),sig.begin(),sig.end());
                    if(i!=s.data.end()){
                        auto off=at+static_cast<uint64_t>(i-s.data.begin());
                        found.push_back({sampled,off,static_cast<size_t>(std::min<uint64_t>(cap,r.length-off)),0,0,f,100+bonus});
                    }
                };
                signature(jpg,format::jpeg);signature(png,format::png);
                for(const auto& hit:encoded_signatures(s.data)){
                    auto off=at+hit.offset;
                    found.push_back({sampled,off,static_cast<size_t>(std::min<uint64_t>(cap,r.length-off)),0,0,hit.f,90+bonus});
                }
                for(auto [w,h]:dims)for(auto f:{format::bgra,format::rgba,format::bgr,format::rgb,format::nv12,format::i420,format::gray}){
                    auto n=frame_size(f,w,h);
                    if(!n||n>cap||n>r.length-at)continue;
                    auto score=raw_score(s.data,f,w,h);
                    if(score>0)found.push_back({sampled,at,n,w,h,f,score+bonus+(n==r.length-at||at==r.hot&&n==r.hot_length?12:0)});
                }
                if(found.size()>first_candidate&&observations.size()<16)observations.push_back({r,at,std::move(s)});
            }catch(const std::exception&){++stats.read_failures;}
        }
        if(stop||!budget)break;
    }
    // Compare actual bytes in promising chunks, not only generation changes.
    for(const auto& o:observations){
        if(stop)break;
        try{
            auto now=reader(o.r,o.at,o.first.data.size());
            if(now.data.size()!=o.first.data.size())throw std::runtime_error("short or excess resample");
            stats.bytes_read+=now.data.size();
            if(now.data!=o.first.data){
                ++stats.changed_probes;
                size_t changed=0;
                for(size_t i=0;i<now.data.size();++i)changed+=now.data[i]!=o.first.data[i];
                const auto bonus=10+20*std::min(1.,4.*changed/now.data.size());
                for(auto& c:found)if(c.r.name==o.r.name&&c.offset>=o.at&&c.offset-o.at<o.first.data.size())c.score+=bonus;
            }
        }catch(const std::exception&){++stats.read_failures;}
    }
    stats.next_chunk=opt.sequential?std::min(total_chunks,opt.start_chunk+stats.probes_attempted):0;
    stats.more=opt.sequential&&stats.next_chunk<total_chunks;
    if(report)*report=stats;
    std::sort(found.begin(),found.end(),[](const auto&a,const auto&b){return a.score>b.score;});
    std::vector<candidate> out;
    for(const auto& c:found){
        size_t count=0;bool duplicate=false;
        for(const auto& d:out)if(d.r.name==c.r.name&&d.offset==c.offset){++count;duplicate|=d.f==c.f&&d.w==c.w&&d.h==c.h;}
        if(!duplicate&&count<6)out.push_back(c);
        if(out.size()==64)break;
    }
    return out;
}
inline std::vector<candidate> scan(std::string_view pipe,const std::atomic<bool>& stop,
                                   scan_options opt={},scan_stats* report=nullptr){
    return scan_ranges(list(pipe),[&](const region& r,uint64_t at,size_t n){return read(pipe,r,at,n);},stop,opt,report);
}
}
