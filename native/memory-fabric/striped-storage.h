#pragma once
// Trusted local cache paths only. No raw disk writes or GPU physical addresses.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "memory-fabric.h"
#include <future>
#include <iomanip>
#include <random>
#include <numeric>
#include <string>
#include <system_error>
namespace roots::memory::striped {
namespace fs=std::filesystem;
constexpr bytes mib=1024ull*1024;
constexpr bytes max_regions=1000000;
struct channel {fs::path directory; uint32_t weight=1;};
struct region {bytes logical,physical,length;uint32_t lane;};
struct layout {bytes size=0,stripe=0;std::vector<fs::path> files;std::vector<region> regions;};
struct io_stats {bytes read=0,written=0,raw_read=0,raw_written=0;double ms=0;};
inline void add(io_stats& a,const io_stats& b){a.read+=b.read;a.written+=b.written;a.raw_read+=b.raw_read;a.raw_written+=b.raw_written;}
inline std::string generation(){
    std::random_device r;
    return "roots-stripe-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+"-"+std::to_string(r());
}
inline std::vector<bytes> validate(const layout& m){
    if(!m.size||m.size>INT64_MAX||!m.stripe||m.stripe>64*mib||m.files.empty()||m.files.size()>16||
       m.regions.empty()||m.regions.size()>max_regions)throw std::runtime_error("invalid stripe map");
    std::vector<bytes> next(m.files.size(),0);
    for(size_t i=0;i<m.files.size();++i){
        if(m.files[i].empty()||!m.files[i].is_absolute())throw std::runtime_error("invalid stripe file path");
        for(size_t j=0;j<i;++j)if(m.files[i]==m.files[j])throw std::runtime_error("duplicate stripe file");
    }
    bytes at=0;
    for(auto r:m.regions){
        if(r.lane>=next.size()||r.logical!=at||r.physical!=next[r.lane]||
           !r.length||r.length!=std::min(m.stripe,m.size-at))throw std::runtime_error("invalid stripe extent");
        at+=r.length;next[r.lane]+=r.length;
    }
    if(at!=m.size)throw std::runtime_error("incomplete stripe map");
    return next;
}
inline layout plan(bytes size,bytes stripe,const std::vector<channel>& channels){
    if(!size||!stripe||stripe>64*mib||1+(size-1)/stripe>max_regions||
       channels.empty()||channels.size()>16)throw std::invalid_argument("stripe plan limits");
    layout m; m.size=size;m.stripe=stripe;
    std::vector<bytes> used(channels.size(),0);
    for(auto& c:channels)if(!c.weight||c.weight>1000000)throw std::invalid_argument("channel weight");
    // Weighted virtual finish time. Bounded stripe size; no floating addresses.
    for(bytes at=0;at<size;){
        bytes n=std::min(stripe,size-at);
        size_t best=0;
        for(size_t i=1;i<channels.size();++i)
            if((static_cast<long double>(used[i])+n)/channels[i].weight<
               (static_cast<long double>(used[best])+n)/channels[best].weight)best=i;
        m.regions.push_back({at,used[best],n,static_cast<uint32_t>(best)});
        used[best]+=n;at+=n;
    }
    return m;
}
// Compact, versioned, human-inspectable map. Paths are UTF-8 quoted strings.
// Only local trusted manifests; no remote paths or credentials.
inline void write_map(const fs::path& path,const layout& m){
    validate(m);
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out<<"ROOTS_STRIPE_1 "<<m.size<<" "<<m.stripe<<" "<<m.files.size()<<" "<<m.regions.size()<<std::endl;
    for(auto& p:m.files){auto u8=p.u8string();out<<std::quoted(std::string(u8.begin(),u8.end()))<<std::endl;}
    for(auto r:m.regions)out<<r.logical<<" "<<r.physical<<" "<<r.length<<" "<<r.lane<<std::endl;
    out.close();if(!out)throw std::runtime_error("manifest write failed");
}
inline layout read_map(const fs::path& path){
    if(!fs::is_regular_file(path)||fs::file_size(path)>128*mib)throw std::runtime_error("manifest size");
    std::ifstream in(path,std::ios::binary);
    std::string magic;size_t lanes=0,count=0;layout m;
    if(!(in>>magic>>m.size>>m.stripe>>lanes>>count)||magic!="ROOTS_STRIPE_1"||
       !lanes||lanes>16||!count||count>max_regions)throw std::runtime_error("manifest header");
    for(size_t i=0;i<lanes;++i){std::string p;if(!(in>>std::quoted(p))||p.size()>32768)throw std::runtime_error("manifest path");m.files.push_back(fs::u8path(p));}
    for(size_t i=0;i<count;++i){region r{};if(!(in>>r.logical>>r.physical>>r.length>>r.lane))throw std::runtime_error("manifest extent");m.regions.push_back(r);}
    in>>std::ws;if(!in.eof())throw std::runtime_error("manifest trailing data");
    validate(m);return m;
}
class scratch {
#ifdef _WIN32
    void* p_=nullptr;
#else
    std::vector<unsigned char> v_;
#endif
public:
    explicit scratch(bytes n)
#ifdef _WIN32
    :p_(VirtualAlloc(nullptr,host_size(n),MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE)){if(!p_)throw std::bad_alloc();}
#else
    :v_(host_size(n)){}
#endif
    scratch(const scratch&)=delete;scratch& operator=(const scratch&)=delete;
    ~scratch(){
#ifdef _WIN32
        VirtualFree(p_,0,MEM_RELEASE);
#endif
    }
    unsigned char* data(){
#ifdef _WIN32
        return static_cast<unsigned char*>(p_);
#else
        return v_.data();
#endif
    }
};
class file {
#ifdef _WIN32
    HANDLE normal_=INVALID_HANDLE_VALUE,raw_=INVALID_HANDLE_VALUE,event_=nullptr;
    size_t align_=0;bool raw_write_=false;
    static void close(HANDLE& h){if(h!=INVALID_HANDLE_VALUE){CloseHandle(h);h=INVALID_HANDLE_VALUE;}}
    void cleanup(){close(raw_);close(normal_);if(event_){CloseHandle(event_);event_=nullptr;}}
    bool operation(HANDLE h,bool write,bytes offset,void* data,size_t n){
        if(h==INVALID_HANDLE_VALUE)return false;
        OVERLAPPED ov{};ov.Offset=DWORD(offset);ov.OffsetHigh=DWORD(offset>>32);ov.hEvent=event_;
        if(!ResetEvent(event_))return false;
        DWORD done=0;
        BOOL ok=write?WriteFile(h,data,DWORD(n),nullptr,&ov):ReadFile(h,data,DWORD(n),nullptr,&ov);
        if(!ok&&GetLastError()!=ERROR_IO_PENDING)return false;
        return GetOverlappedResult(h,&ov,&done,TRUE)&&done==n;
    }
    bool aligned(bytes o,const void* p,size_t n)const{
        return align_&&o%align_==0&&n%align_==0&&reinterpret_cast<uintptr_t>(p)%align_==0;
    }
#else
    std::fstream stream_;
#endif
    bool writing_;
public:
    // For writes, use one mode throughout each shard; no mixing cached
    // and unbuffered writes. A shard is created in our new private directory.
    file(const fs::path& path,bool write,bytes total=0,bytes block=0):writing_(write){
#ifdef _WIN32
        try{
            DWORD access=write?GENERIC_WRITE:GENERIC_READ;
            DWORD share=write?(FILE_SHARE_READ|FILE_SHARE_WRITE):FILE_SHARE_READ;
            normal_=CreateFileW(path.c_str(),access,share,nullptr,write?CREATE_NEW:OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
            if(normal_==INVALID_HANDLE_VALUE||GetFileType(normal_)!=FILE_TYPE_DISK)throw std::runtime_error("open stripe file");
            event_=CreateEventW(nullptr,TRUE,FALSE,nullptr);if(!event_)throw std::runtime_error("create IO event");
            raw_=ReOpenFile(normal_,access,share,FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING);
            FILE_STORAGE_INFO storage{};FILE_ALIGNMENT_INFO info{};
            if(raw_!=INVALID_HANDLE_VALUE&&GetFileInformationByHandleEx(normal_,FileStorageInfo,&storage,sizeof(storage))&&
               GetFileInformationByHandleEx(raw_,FileAlignmentInfo,&info,sizeof(info))){
                align_=std::max({size_t(storage.LogicalBytesPerSector),size_t(storage.PhysicalBytesPerSectorForPerformance),
                    size_t(storage.PhysicalBytesPerSectorForAtomicity),size_t(info.AlignmentRequirement)+1});
                if(!align_||align_>65536||(align_&(align_-1)))align_=0;
            }
            raw_write_=write&&align_&&total%align_==0&&block%align_==0;
            if(write&&!raw_write_)close(raw_);
            if(write&&raw_write_)close(normal_);
        }catch(...){cleanup();throw;}
#else
        (void)total;(void)block;
        stream_.open(path,std::ios::binary|(write?(std::ios::out|std::ios::trunc):std::ios::in));
        if(!stream_)throw std::runtime_error("open stripe file");
#endif
    }
    file(const file&)=delete;file& operator=(const file&)=delete;
    ~file(){
#ifdef _WIN32
        cleanup();
#endif
    }
    bool read(bytes o,void* p,size_t n){
        if(writing_||!n||n>64*mib||o>INT64_MAX||n>INT64_MAX-o)throw std::invalid_argument("read range");
#ifdef _WIN32
        if(aligned(o,p,n)&&operation(raw_,false,o,p,n))return true;
        if(!operation(normal_,false,o,p,n))throw std::runtime_error("short stripe read");
#else
        stream_.seekg(static_cast<std::streamoff>(o));if(!stream_.read(static_cast<char*>(p),static_cast<std::streamsize>(n)))throw std::runtime_error("short stripe read");
#endif
        return false;
    }
    bool write(bytes o,void* p,size_t n){
        if(!writing_||!n||n>64*mib||o>INT64_MAX||n>INT64_MAX-o)throw std::invalid_argument("write range");
#ifdef _WIN32
        if(raw_write_&&!aligned(o,p,n))throw std::runtime_error("unaligned stripe write");
        if(!operation(raw_write_?raw_:normal_,true,o,p,n))throw std::runtime_error("short stripe write");
        return raw_write_;
#else
        stream_.seekp(static_cast<std::streamoff>(o));if(!stream_.write(static_cast<char*>(p),static_cast<std::streamsize>(n)))throw std::runtime_error("short stripe write");
        return false;
#endif
    }
    void finish(){
        if(!writing_)return;
#ifdef _WIN32
        if(!FlushFileBuffers(raw_write_?raw_:normal_))throw std::runtime_error("stripe flush failed");
#else
        stream_.flush();if(!stream_)throw std::runtime_error("stripe flush failed");
#endif
    }
};
inline bytes lane_block(const layout& m,bytes budget){
    if(budget<m.files.size()||budget>1024*mib)throw std::invalid_argument("staging budget");
    const bytes per=budget/m.files.size();
    // Keep large requests aligned even when the budget is not divisible.
    return std::min(m.stripe,per>=65536?per/65536*65536:per);
}
template<class F> io_stats parallel(const layout& m,F fn){
    auto start=std::chrono::steady_clock::now();std::vector<std::future<io_stats>> work;
    // Each lane owns one buffer and one pair of file handles. All futures
    // are joined even on an exception (async future destructor waits).
    for(size_t lane=0;lane<m.files.size();++lane)
        work.push_back(std::async(std::launch::async,[&,lane]{return fn(lane);}));
    io_stats stats;std::exception_ptr failure;
    for(auto& f:work)try{add(stats,f.get());}catch(...){if(!failure)failure=std::current_exception();}
    if(failure)std::rethrow_exception(failure);
    stats.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return stats;
}
inline std::vector<std::vector<region>> by_lane(const layout& m){
    std::vector<std::vector<region>> grouped(m.files.size());for(auto r:m.regions)grouped[r.lane].push_back(r);return grouped;
}
inline io_stats prepare(const fs::path& source,const fs::path& manifest,const std::vector<channel>& channels,
                        bytes stripe=64*mib,bytes budget=256*mib){
    if(!fs::is_regular_file(source))throw std::invalid_argument("source must be a regular file");
    const auto size=fs::file_size(source);const auto stamp=fs::last_write_time(source);
    if(size>INT64_MAX)throw std::length_error("source exceeds file offset limit");
    auto m=plan(size,stripe,channels);
    // A sibling lock prevents two cooperating publishers from replacing a map.
    auto lock=manifest;lock+=L".lock";
    if(!fs::create_directory(lock))throw std::runtime_error("manifest preparation already active");
    struct guard{fs::path p;~guard(){std::error_code ec;fs::remove(p,ec);}} unlock{lock};
    if(fs::exists(manifest))throw std::runtime_error("manifest exists; choose a new name");
    auto temp=manifest;temp+=L".tmp";if(fs::exists(temp))throw std::runtime_error("manifest temporary file exists");
    std::vector<fs::path> made;
    try{
        const auto gen=generation();
        for(auto& c:channels){
            if(!fs::is_directory(c.directory))throw std::runtime_error("storage directory unavailable");
            auto dir=fs::canonical(c.directory)/gen;
            if(!fs::create_directory(dir))throw std::runtime_error("duplicate channel directory or generation collision");
            made.push_back(dir);m.files.push_back(dir/"weights.bin");
        }
        auto lengths=validate(m);auto groups=by_lane(m);const auto block=lane_block(m,budget);
        auto stats=parallel(m,[&](size_t lane){
            io_stats st;file in(source,false);file out(m.files[lane],true,lengths[lane],std::gcd(block,m.stripe));
            scratch buffer(block);
            for(auto r:groups[lane])for(bytes done=0;done<r.length;){
                const auto n=host_size(std::min(block,r.length-done));
                if(in.read(r.logical+done,buffer.data(),n))st.raw_read+=n;
                if(out.write(r.physical+done,buffer.data(),n))st.raw_written+=n;
                st.read+=n;st.written+=n;done+=n;
            }
            out.finish();return st;
        });
        if(stats.written!=size||fs::file_size(source)!=size||fs::last_write_time(source)!=stamp)throw std::runtime_error("source changed or incomplete preparation");
        for(size_t i=0;i<m.files.size();++i)if(fs::file_size(m.files[i])!=lengths[i])throw std::runtime_error("shard length mismatch");
        write_map(temp,m);fs::rename(temp,manifest);return stats;
    }catch(...){
        std::error_code ec;fs::remove(temp,ec);
        for(auto& dir:made)fs::remove_all(dir,ec);
        throw;
    }
}
struct load_result {address location;io_stats io;};
inline load_result load(fabric& f,const std::string& hw,const layout& m,bytes offset,bytes length,bytes budget=256*mib){
    auto lengths=validate(m);check_range(m.size,offset,length);if(!length)throw std::invalid_argument("empty stripe load");
    for(size_t i=0;i<m.files.size();++i)
        if(!fs::is_regular_file(m.files[i])||fs::file_size(m.files[i])!=lengths[i])throw std::runtime_error("stripe missing or wrong length");
    auto groups=by_lane(m);const auto block=lane_block(m,budget);auto dest=f.allocate(hw,length);
    try{
        auto stats=parallel(m,[&](size_t lane){
            io_stats st;file in(m.files[lane],false);scratch buffer(std::min(block,length));
            for(auto r:groups[lane]){
                const auto begin=std::max(offset,r.logical),end=std::min(offset+length,r.logical+r.length);
                for(bytes at=begin;at<end;){
                    auto n=host_size(std::min(block,end-at));
                    if(in.read(r.physical+at-r.logical,buffer.data(),n))st.raw_read+=n;
                    // Fabric serializes provider publication; other lanes
                    // can continue reading while this lane uploads.
                    f.upload(fabric::offset(dest,at-offset),buffer.data(),n);
                    st.read+=n;at+=n;
                }
            }
            return st;
        });
        if(stats.read!=length)throw std::runtime_error("incomplete stripe load");
        return {dest,stats};
    }catch(...){f.release(dest);throw;}
}
}
