#pragma once
// Stable read-only backing for the standalone RFX fixture.
// On Windows retain one file handle with read-only sharing; do not
// re-open a pathname for each range. This is buffered file IO, not DMA.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <algorithm>
#include "../memory-fabric/rootsmap-reader.h"
#include <memory>
#include <cctype>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cerrno>
#endif

namespace roots::rax2::fixture {
class Source {
    using bytes=std::uint64_t;
    std::filesystem::path path_;
    bytes length_;
    mutable std::mutex mutex_;
    std::unique_ptr<roots::memory::rootsmap_reader> map_;
#ifdef _WIN32
    HANDLE file_=INVALID_HANDLE_VALUE;
    FILETIME stamp_{};
    static void wincheck(BOOL ok,const char* action){
        if(!ok)throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),action);
    }
    BY_HANDLE_FILE_INFORMATION info()const{
        BY_HANDLE_FILE_INFORMATION i{};
        wincheck(GetFileInformationByHandle(file_,&i),"query open GGUF handle");
        return i;
    }
    static bytes size(const BY_HANDLE_FILE_INFORMATION& i){
        return (bytes(i.nFileSizeHigh)<<32)|i.nFileSizeLow;
    }
#else
    int file_=-1;
    struct stat stamp_{};
    struct stat info()const{
        struct stat i{};
        if(::fstat(file_,&i)!=0)throw std::system_error(errno,std::generic_category(),"query open GGUF");
        return i;
    }
    static bool unchanged(const struct stat& a,const struct stat& b){
        return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_size==b.st_size&&
            a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec&&
            a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
    }
#endif
    void require_size(bytes actual,const char* action)const{
        if(actual!=length_)throw std::runtime_error(std::string(action)+
            ": expected_bytes="+std::to_string(length_)+" actual_bytes="+std::to_string(actual)+
            "; use the original GGUF matching the RFX fixture");
    }
    void check_unlocked()const{
        if(map_)return; // Immutable shard handles retained by the reader.
#ifdef _WIN32
        auto i=info();require_size(size(i),"open GGUF size changed during fixture");
        if(CompareFileTime(&i.ftLastWriteTime,&stamp_)!=0)
            throw std::runtime_error("open GGUF last-write timestamp changed during fixture; stop other writers before retry");
#else
        const auto i=info();require_size(bytes(i.st_size),"GGUF size changed during fixture");
        if(!unchanged(i,stamp_))
            throw std::runtime_error("GGUF last-write timestamp changed during fixture; stop other writers before retry");
#endif
    }
public:
    explicit Source(std::filesystem::path path,bytes expected):path_(std::filesystem::absolute(path)),length_(expected){
        if(!length_)throw std::invalid_argument("empty model extent");
        auto ext=path_.extension().string();
        for(auto& c:ext)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if(ext==".rootsmap"){
#ifdef _WIN32
            map_=std::make_unique<roots::memory::rootsmap_reader>(path_,true,true,4);
#else
            map_=std::make_unique<roots::memory::rootsmap_reader>(path_,true,true);
#endif
            require_size(map_->size(),"RootsMap logical model size mismatch");return;
        }
#ifdef _WIN32
        // Deny new ordinary write/delete opens for the full fixture lifetime.
        // A conflicting existing writer is reported as an OS sharing error,
        // not mistaken for a numerical or CUDA failure.
        file_=CreateFileW(path_.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL|FILE_FLAG_RANDOM_ACCESS,nullptr);
        if(file_==INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(GetLastError()),std::system_category(),
                "open read-only GGUF (write/delete sharing denied)");
        try{
            auto i=info();require_size(size(i),"RFX/model size mismatch");
            stamp_=i.ftLastWriteTime;
        }catch(...){CloseHandle(file_);file_=INVALID_HANDLE_VALUE;throw;}
#else
        file_=::open(path_.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK);
        if(file_<0)throw std::system_error(errno,std::generic_category(),"open read-only GGUF");
        try{stamp_=info();if(!S_ISREG(stamp_.st_mode))throw std::runtime_error("GGUF is not a regular file");
            require_size(bytes(stamp_.st_size),"RFX/model size mismatch");check_unlocked();}
        catch(...){::close(file_);file_=-1;throw;}
#endif
    }
    ~Source(){
#ifdef _WIN32
        if(file_!=INVALID_HANDLE_VALUE)CloseHandle(file_);
#else
        if(file_>=0)::close(file_);
#endif
    }
    Source(const Source&)=delete;Source& operator=(const Source&)=delete;
    void check()const{std::lock_guard<std::mutex> lock(mutex_);check_unlocked();}
    // This cheap identity is suitable ONLY for non-authoritative routing
    // heat. Exact numeric/KV caches must retain the full content hash.
    std::string routing_profile_identity()const{
        std::lock_guard<std::mutex> lock(mutex_);check_unlocked();
#ifdef _WIN32
        if(map_)return map_->storage_generation(); // locate a previously bound numerical owner
        const auto i=info();
        if(!(i.nFileIndexHigh||i.nFileIndexLow))return {};
        return std::to_string(i.dwVolumeSerialNumber)+":"+std::to_string(i.nFileIndexHigh)+":"+
            std::to_string(i.nFileIndexLow)+":"+std::to_string(length_)+":"+
            std::to_string(i.ftCreationTime.dwHighDateTime)+":"+std::to_string(i.ftCreationTime.dwLowDateTime)+":"+
            std::to_string(i.ftLastWriteTime.dwHighDateTime)+":"+std::to_string(i.ftLastWriteTime.dwLowDateTime);
#else
        if(map_)return {}; // use full content digest until POSIX shard identity is available
        const auto i=info();
        return "linux:"+std::to_string(i.st_dev)+":"+std::to_string(i.st_ino)+":"+
            std::to_string(i.st_size)+":"+std::to_string(i.st_mtim.tv_sec)+":"+
            std::to_string(i.st_mtim.tv_nsec)+":"+std::to_string(i.st_ctim.tv_sec)+":"+std::to_string(i.st_ctim.tv_nsec);
#endif
    }
    void read(bytes off,void* dst,bytes n)const{
        if(off>length_||n>length_-off||n>SIZE_MAX||(n&&!dst))
            throw std::out_of_range("fixture GGUF read extent");
        std::lock_guard<std::mutex> lock(mutex_);
        check_unlocked();
        if(!n)return;
        if(map_){map_->read_at(off,dst,static_cast<std::size_t>(n));return;}
        constexpr bytes chunk=8ull*1024*1024;
        auto* out=static_cast<char*>(dst);
#ifdef _WIN32
        if(off>bytes((std::numeric_limits<LONGLONG>::max)()))throw std::out_of_range("fixture GGUF seek");
        LARGE_INTEGER pos{};pos.QuadPart=static_cast<LONGLONG>(off);
        wincheck(SetFilePointerEx(file_,pos,nullptr,FILE_BEGIN),"seek open GGUF");
        for(bytes at=0;at<n;){
            DWORD want=static_cast<DWORD>(std::min(chunk,n-at)),got=0;
            wincheck(ReadFile(file_,out+static_cast<std::size_t>(at),want,&got,nullptr),"read open GGUF");
            if(!got||got>want)throw std::runtime_error("short GGUF range read");
            at+=got;
        }
#else
        if(off>bytes(INT64_MAX)||n>bytes(INT64_MAX)-off)throw std::out_of_range("fixture GGUF seek");
        for(bytes at=0;at<n;){
            auto want=std::min(chunk,n-at);
            auto got=::pread(file_,out+static_cast<std::size_t>(at),static_cast<std::size_t>(want),static_cast<off_t>(off+at));
            if(got<0&&errno==EINTR)continue;
            if(got<=0)throw std::runtime_error("short GGUF range read");
            at+=bytes(got);
        }
#endif
        check_unlocked();
    }
};
} // namespace roots::rax2::fixture
