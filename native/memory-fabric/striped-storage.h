#pragma once
// Trusted local cache paths only. No raw disk writes or GPU physical addresses.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "../windows-nvme-bar/wds-overlapped-read.h"
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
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
struct io_stats {bytes read=0,written=0,raw_read=0,raw_written=0;double ms=0;bytes direct_ram=0,staged_gpu=0,requests=0,peak_pending_sum=0,staging_capacity=0;double allocation_ms=0;};
inline void add(io_stats& a,const io_stats& b){a.read+=b.read;a.written+=b.written;a.raw_read+=b.raw_read;a.raw_written+=b.raw_written;a.direct_ram+=b.direct_ram;a.staged_gpu+=b.staged_gpu;a.requests+=b.requests;a.peak_pending_sum+=b.peak_pending_sum;a.staging_capacity+=b.staging_capacity;}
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
// Packed map retains the original logical stripe and lane assignment.
// Physical shard addresses are derived from the immutable omission mask,
// never supplied by an unvalidated external offset table.
struct packed_layout {
    layout logical;
    bytes block=0;
    std::vector<unsigned char> zeros;
    std::vector<bytes> offsets,lengths;
};
inline packed_layout bind_packed(layout m,bytes block,std::vector<unsigned char> zeros){
    validate(m);
    if(block<1024*1024||block>m.stripe||m.stripe%block||
       zeros.size()!=(m.size-1)/block+1||zeros.size()>65536)
        throw std::runtime_error("packed map geometry");
    packed_layout p{std::move(m),block,std::move(zeros),{},{}};
    p.offsets.resize(p.zeros.size());p.lengths.resize(p.logical.files.size());
    bytes saved=0;
    for(size_t i=0;i<p.zeros.size();++i){
        const bytes at=bytes(i)*block,n=std::min(block,p.logical.size-at);
        const auto lane=p.logical.regions.at(host_size(at/p.logical.stripe)).lane;
        if(p.zeros[i]>1||(p.zeros[i]&&(n!=block||at<64*mib)))throw std::runtime_error("packed omitted block extent");
        p.offsets[i]=p.lengths[lane];
        if(!p.zeros[i])p.lengths[lane]+=n;else saved+=n;
    }
    if(!saved)throw std::runtime_error("packed map has no omitted blocks");
    return p;
}
inline void write_packed_map(const fs::path& path,const packed_layout& p){
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    const auto& m=p.logical;
    out<<"ROOTS_PACKED_1 "<<m.size<<" "<<m.stripe<<" "<<m.files.size()<<" "<<m.regions.size()<<" "<<p.block<<" "<<p.zeros.size()<<"\n";
    for(auto& f:m.files){auto u=f.u8string();out<<std::quoted(std::string(u.begin(),u.end()))<<"\n";}
    for(auto r:m.regions)out<<r.logical<<" "<<r.physical<<" "<<r.length<<" "<<r.lane<<"\n";
    for(auto z:p.zeros)out<<char('0'+z);
    out<<"\n";out.close();if(!out)throw std::runtime_error("packed map write failed");
}
inline packed_layout read_packed_map(const fs::path& path){
    if(!fs::is_regular_file(path)||fs::file_size(path)>128*mib)throw std::runtime_error("packed map size");
    std::ifstream in(path,std::ios::binary);
    std::string magic,mask;size_t lanes=0,count=0,blocks=0;bytes block=0;layout m;
    if(!(in>>magic>>m.size>>m.stripe>>lanes>>count>>block>>blocks)||magic!="ROOTS_PACKED_1"||
       !lanes||lanes>16||!count||count>max_regions||!blocks||blocks>65536)throw std::runtime_error("packed map header");
    for(size_t i=0;i<lanes;++i){std::string f;if(!(in>>std::quoted(f))||f.size()>32768)throw std::runtime_error("packed map path");m.files.push_back(fs::u8path(f));}
    for(size_t i=0;i<count;++i){region r{};if(!(in>>r.logical>>r.physical>>r.length>>r.lane))throw std::runtime_error("packed map extent");m.regions.push_back(r);}
    if(!(in>>mask)||mask.size()!=blocks||mask.find_first_not_of("01")!=std::string::npos)throw std::runtime_error("packed map mask");
    in>>std::ws;if(!in.eof())throw std::runtime_error("packed map trailing data");
    std::vector<unsigned char> zeros;zeros.reserve(blocks);for(char c:mask)zeros.push_back(static_cast<unsigned char>(c-'0'));
    return bind_packed(std::move(m),block,std::move(zeros));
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
    int fd_=-1;
    struct stat stamp_{};
    static bool same(const struct stat& a,const struct stat& b){
        return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_size==b.st_size&&
            a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec&&
            a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
    }
    void check_read()const{
        struct stat now{};
        if(::fstat(fd_,&now)!=0||!same(now,stamp_))throw std::runtime_error("open RootsMap shard changed");
    }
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
        fd_=::open(path.c_str(),O_CLOEXEC|(write?(O_WRONLY|O_CREAT|O_EXCL):(O_RDONLY|O_NONBLOCK)),0600);
        if(fd_<0)throw std::system_error(errno,std::generic_category(),"open stripe file");
        if(::fstat(fd_,&stamp_)!=0||!S_ISREG(stamp_.st_mode)){::close(fd_);fd_=-1;throw std::runtime_error("stripe is not a regular file");}
#endif
    }
    file(const file&)=delete;file& operator=(const file&)=delete;
#ifdef _WIN32
    HANDLE buffered_handle() const noexcept{return normal_;}
    HANDLE unbuffered_handle() const noexcept{return raw_;}
    size_t alignment() const noexcept{return align_;}
#else
    bytes opened_size()const{check_read();return bytes(stamp_.st_size);}
    std::string storage_generation()const{
        check_read();const auto& i=stamp_;
        return std::to_string(i.st_dev)+":"+std::to_string(i.st_ino)+":"+std::to_string(i.st_size)+":"+
            std::to_string(i.st_mtim.tv_sec)+":"+std::to_string(i.st_mtim.tv_nsec)+":"+
            std::to_string(i.st_ctim.tv_sec)+":"+std::to_string(i.st_ctim.tv_nsec);
    }
#endif
    ~file(){
#ifdef _WIN32
        cleanup();
#else
        if(fd_>=0)::close(fd_);
#endif
    }
    bool read(bytes o,void* p,size_t n){
        if(writing_||!n||n>64*mib||o>INT64_MAX||n>INT64_MAX-o)throw std::invalid_argument("read range");
#ifdef _WIN32
        if(aligned(o,p,n)&&operation(raw_,false,o,p,n))return true;
        if(!operation(normal_,false,o,p,n))throw std::runtime_error("short stripe read");
#else
        check_read();
        auto* dst=static_cast<char*>(p);
        for(size_t at=0;at<n;){
            const auto got=::pread(fd_,dst+at,n-at,static_cast<off_t>(o+at));
            if(got<0&&errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short stripe read");at+=size_t(got);
        }
        check_read();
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
        auto* src=static_cast<const char*>(p);
        for(size_t at=0;at<n;){
            const auto got=::pwrite(fd_,src+at,n-at,static_cast<off_t>(o+at));
            if(got<0&&errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short stripe write");at+=size_t(got);
        }
        return false;
#endif
    }
    void finish(){
        if(!writing_)return;
#ifdef _WIN32
        if(!FlushFileBuffers(raw_write_?raw_:normal_))throw std::runtime_error("stripe flush failed");
#else
        if(::fsync(fd_)!=0)throw std::system_error(errno,std::generic_category(),"stripe flush failed");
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
// Shared array writer: the caller owns the source and its integrity contract.
 // read(lane, logical_offset, destination, count) may run on independent
 // lane workers; true means an unbuffered local read, not physical DMA.
template<class Read,class Finish>
inline io_stats prepare_from(bytes size,const fs::path& manifest,const std::vector<channel>& channels,
                        Read read,Finish finish_source,bytes stripe=64*mib,bytes budget=256*mib){
    if(!size||size>INT64_MAX)throw std::length_error("source exceeds file offset limit");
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
            io_stats st;file out(m.files[lane],true,lengths[lane],std::gcd(block,m.stripe));
            scratch buffer(block);
            for(auto r:groups[lane])for(bytes done=0;done<r.length;){
                const auto n=host_size(std::min(block,r.length-done));
                if(read(lane,r.logical+done,buffer.data(),n))st.raw_read+=n;
                if(out.write(r.physical+done,buffer.data(),n))st.raw_written+=n;
                st.read+=n;st.written+=n;done+=n;
            }
            out.finish();return st;
        });
        if(stats.written!=size)throw std::runtime_error("incomplete array preparation");
        finish_source();
        for(size_t i=0;i<m.files.size();++i)if(fs::file_size(m.files[i])!=lengths[i])throw std::runtime_error("shard length mismatch");
        write_map(temp,m);fs::rename(temp,manifest);return stats;
    }catch(...){
        std::error_code ec;fs::remove(temp,ec);
        for(auto& dir:made)fs::remove_all(dir,ec);
        throw;
    }
}
inline io_stats prepare(const fs::path& source,const fs::path& manifest,const std::vector<channel>& channels,
                        bytes stripe=64*mib,bytes budget=256*mib){
    if(!fs::is_regular_file(source))throw std::invalid_argument("source must be a regular file");
    const auto size=fs::file_size(source);const auto stamp=fs::last_write_time(source);
    std::vector<std::unique_ptr<file>> sources;
    if(channels.empty()||channels.size()>16)throw std::invalid_argument("array channel count");
    for(const auto& c:channels){(void)c;sources.push_back(std::make_unique<file>(source,false));}
    return prepare_from(size,manifest,channels,
        [&](size_t lane,bytes at,void* dst,size_t n){return sources.at(lane)->read(at,dst,n);},
        [&]{if(fs::file_size(source)!=size||fs::last_write_time(source)!=stamp)throw std::runtime_error("source changed");},
        stripe,budget);
}
// Prepare packed shards on the same lanes as an existing immutable map.
// The caller owns and authenticates the mapped source for the whole call.
inline io_stats prepare_packed(const unsigned char* source,packed_layout p,const fs::path& manifest){
    if(!source||!fs::is_directory(fs::absolute(manifest).parent_path()))throw std::invalid_argument("packed map destination");
    auto lock=manifest;lock+=L".lock";
    if(!fs::create_directory(lock))throw std::runtime_error("packed map preparation active");
    struct guard{fs::path p;~guard(){std::error_code ec;fs::remove(p,ec);}} unlock{lock};
    auto temp=manifest;temp+=L".tmp";
    if(fs::exists(manifest)||fs::exists(temp))throw std::runtime_error("packed map destination exists");
    std::vector<fs::path> made;
    try{
        const auto gen=generation()+"-packed";
        for(size_t i=0;i<p.logical.files.size();++i){
            const auto parent=p.logical.files[i].parent_path().parent_path();
            if(!fs::is_directory(parent)||fs::space(parent).available<p.lengths[i])throw std::runtime_error("packed lane disk headroom");
            auto dir=parent/gen;
            // More than one lane can share a physical parent.
            dir+=fs::path("-"+std::to_string(i));
            if(!fs::create_directory(dir))throw std::runtime_error("packed generation collision");
            made.push_back(dir);p.logical.files[i]=fs::absolute(dir/"weights.packed.bin");
        }
        const auto stats=parallel(p.logical,[&](size_t lane){
            io_stats st;file out(p.logical.files[lane],true,p.lengths[lane],p.block);
            scratch buffer(p.block);
            for(size_t i=0;i<p.zeros.size();++i){
                const bytes at=bytes(i)*p.block,n=std::min(p.block,p.logical.size-at);
                if(p.zeros[i]||p.logical.regions.at(host_size(at/p.logical.stripe)).lane!=lane)continue;
                std::memcpy(buffer.data(),source+host_size(at),host_size(n));
                if(out.write(p.offsets[i],buffer.data(),host_size(n)))st.raw_written+=n;
                st.read+=n;st.written+=n;
            }
            out.finish();return st;
        });
        if(stats.written!=std::accumulate(p.lengths.begin(),p.lengths.end(),bytes(0)))throw std::runtime_error("packed write coverage");
        for(size_t i=0;i<p.logical.files.size();++i)if(fs::file_size(p.logical.files[i])!=p.lengths[i])throw std::runtime_error("packed shard length mismatch");
        write_packed_map(temp,p);fs::rename(temp,manifest);return stats;
    }catch(...){std::error_code ec;fs::remove(temp,ec);for(auto& d:made)fs::remove_all(d,ec);throw;}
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

#ifdef _WIN32
// Ordinary Windows RAM, not a GPU mapping or a claim of peer DMA. Reserve
// and commit aligned virtual pages without touching them in a CPU memset.
class aligned_ram_allocation final:public allocation {
    scratch storage_;bytes size_;
public:
    explicit aligned_ram_allocation(bytes n):storage_(n),size_(n){}
    void* direct_host_destination(bytes o,bytes n) override {check_range(size_,o,n);return storage_.data()+host_size(o);}
    void* mapped_write(bytes o,bytes n) override{return direct_host_destination(o,n);}
    void read(bytes o,void* p,size_t n) override{std::memcpy(p,direct_host_destination(o,n),n);}
    void write(bytes o,const void* p,size_t n) override{std::memcpy(direct_host_destination(o,n),p,n);}
};
class aligned_ram_provider final:public provider {
public:
    address_space space()const noexcept override{return address_space::system_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<aligned_ram_allocation>(n);}
};
struct queue_options {size_t depth=8,chunk=8*mib;bytes budget=256*mib;};
// One independent completion queue per lane. Destination spans are held
// under the fabric lock for the entire operation. Workers never reenter
// the fabric. Ordinary host destinations can receive IO directly;
// device mappings ALWAYS use ordinary system RAM staging.
inline load_result load_queued(fabric& f,const std::string& hw,const layout& m,bytes offset,bytes length,queue_options opt={}){
    const auto lengths=validate(m);check_range(m.size,offset,length);
    if(!length||!opt.depth||opt.depth>wds_nvme::max_depth||!opt.chunk||opt.chunk>64*mib||
       opt.budget>1024*mib||opt.budget/m.files.size()<64*mib||opt.chunk>opt.budget/m.files.size())
        throw std::invalid_argument("queued stripe configuration: need >=64 MiB budget per lane");
    for(size_t i=0;i<m.files.size();++i)
        if(!fs::is_regular_file(m.files[i])||fs::file_size(m.files[i])!=lengths[i])throw std::runtime_error("stripe missing or wrong length");
    const auto groups=by_lane(m);
    auto start=std::chrono::steady_clock::now();auto dest=f.allocate(hw,length);
    const auto alloc_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    try{
        io_stats stats;
        f.with_allocation(dest,length,[&](allocation& owner,bytes base,bytes n){
            struct span{bytes start,end;unsigned char* ptr;};
            std::vector<span> spans;bytes at=0;
            const bool gpu=dest.space==address_space::device_memory;
            owner.visit_spans(base,n,[&](allocation& part,bytes local,bytes k){
                if(!k||k>n-at)throw std::runtime_error("invalid queued destination span");
                // Only explicitly opted-in ordinary host pointers qualify
                // for direct storage IO. No fallback to a GPU BAR pointer.
                void* p=gpu?part.mapped_write(local,k):part.direct_host_destination(local,k);
                if(!p)throw std::runtime_error("queued load requires writable mapped GPU or direct host destination");
                spans.push_back({at,at+k,static_cast<unsigned char*>(p)});at+=k;
            });
            if(at!=n)throw std::runtime_error("incomplete destination spans");
            struct publish{allocation& a;~publish(){a.finish_mapped_write();}} fence{owner};
            stats=parallel(m,[&](size_t lane){
                io_stats st;file in(m.files[lane],false);
                std::vector<wds_nvme::range> direct,buffered;
                const auto align=in.alignment();
                for(auto r:groups[lane]){
                    const bytes begin=std::max(offset,r.logical),end=std::min(offset+length,r.logical+r.length);
                    for(bytes p=begin;p<end;){
                        const auto rel=p-offset;
                        auto s=std::lower_bound(spans.begin(),spans.end(),rel,[](const span& x,bytes o){return x.end<=o;});
                        if(s==spans.end()||rel<s->start)throw std::runtime_error("queued span lookup");
                        const bytes k=std::min(end-p,s->end-rel);
                        const bytes src=r.physical+p-r.logical;
                        auto* ptr=s->ptr+host_size(rel-s->start);
                        // Alignment phases must agree for direct host IO.
                        const bool raw=align&&(gpu||src%align==reinterpret_cast<uintptr_t>(ptr)%align);
                        const bytes head=raw?std::min(k,(align-src%align)%align):k;
                        const bytes middle=raw?(k-head)/align*align:0;
                        if(head)buffered.push_back({src,ptr,host_size(head)});
                        if(middle)direct.push_back({src+head,ptr+host_size(head),host_size(middle)});
                        if(k-head-middle)buffered.push_back({src+head+middle,ptr+host_size(head+middle),host_size(k-head-middle)});
                        p+=k;
                    }
                }
                wds_nvme::queue q;
                wds_nvme::settings cfg{opt.depth,opt.chunk,
                    host_size(std::min<bytes>(256*mib,opt.budget/m.files.size())),gpu,gpu,false};
                auto account=[&](const wds_nvme::stats& x){
                    st.requests+=x.requests;st.peak_pending_sum=std::max<bytes>(st.peak_pending_sum,x.peak_pending);
                    st.staging_capacity=std::max<bytes>(st.staging_capacity,x.staging_capacity);
                };
                auto run=[&](const std::vector<wds_nvme::range>& ranges,bool raw){
                    for(size_t i=0;i<ranges.size();){
                        const auto count=std::min(wds_nvme::max_stream_ranges,ranges.size()-i);
                        wds_nvme::stats x{};
                        bool ok=q.run_many(raw?in.unbuffered_handle():in.buffered_handle(),ranges.data()+i,count,raw?align:1,cfg,x);
                        account(x);
                        if(ok&&raw)st.raw_read+=x.completed;
                        if(!ok&&raw){
                            // The reader drains pending IO on failure. Replay
                            // the entire batch, not just its unfinished tail.
                            ok=q.run_many(in.buffered_handle(),ranges.data()+i,count,1,cfg,x);account(x);
                        }
                        if(!ok)throw std::runtime_error("queued stripe read failed: "+std::to_string(x.error));
                        st.read+=x.completed;i+=count;
                    }
                };
                run(direct,true);run(buffered,false);
                if(gpu)st.staged_gpu=st.read;else st.direct_ram=st.read;
                return st;
            });
        });
        if(stats.read!=length)throw std::runtime_error("incomplete queued stripe load");
        stats.allocation_ms=alloc_ms;
        return {dest,stats};
    }catch(...){f.release(dest);throw;}
}
#endif
}
