#pragma once
// Owner-local, opt-in disk cache. No live CUDA pointer crosses the
// worker boundary. Only retired immutable copies enter its queue.
#include "fixture-source.h"
#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <thread>
#include <vector>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <cstdlib>
#ifdef _WIN32
#include <bcrypt.h>
#endif

namespace roots::rax2::persist {
using Bytes=std::vector<std::uint8_t>;
namespace fs=std::filesystem;
inline std::uint64_t checksum(const void* p,std::size_t n){
    const auto* b=static_cast<const std::uint8_t*>(p);
    std::uint64_t h=14695981039346656037ull;
    for(std::size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ull;}
    return h?h:1; // torn-write detector, NOT authentication
}
inline std::string hex(std::uint64_t n){
    std::ostringstream s;s<<std::hex<<std::setw(16)<<std::setfill('0')<<n;return s.str();
}
#ifdef _WIN32
class Sha {
    BCRYPT_ALG_HANDLE alg_=nullptr;
    BCRYPT_HASH_HANDLE hash_=nullptr;
    Bytes object_;
    static void ck(NTSTATUS s){if(s<0)throw std::runtime_error("persistent SHA256");}
public:
    Sha(){
        ck(BCryptOpenAlgorithmProvider(&alg_,BCRYPT_SHA256_ALGORITHM,nullptr,0));
        try{
            DWORD size=0,got=0;
            ck(BCryptGetProperty(alg_,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&size),sizeof(size),&got,0));
            object_.resize(size);
            ck(BCryptCreateHash(alg_,&hash_,object_.data(),size,nullptr,0,0));
        }catch(...){BCryptCloseAlgorithmProvider(alg_,0);throw;}
    }
    ~Sha(){if(hash_)BCryptDestroyHash(hash_);if(alg_)BCryptCloseAlgorithmProvider(alg_,0);}
    Sha(const Sha&)=delete;Sha& operator=(const Sha&)=delete;
    void add(const void* data,std::size_t n){
        const auto* p=static_cast<const std::uint8_t*>(data);
        while(n){const auto chunk=static_cast<ULONG>(std::min<std::size_t>(n,8*1024*1024));
            ck(BCryptHashData(hash_,const_cast<PUCHAR>(p),chunk,0));p+=chunk;n-=chunk;}
    }
    void source(const fixture::Source& source,std::uint64_t size){
        Bytes buf(8*1024*1024);
        for(std::uint64_t off=0;off<size;){auto n=std::min<std::uint64_t>(buf.size(),size-off);
            source.read(off,buf.data(),n);add(buf.data(),std::size_t(n));off+=n;}
    }
    std::string finish(){
        std::array<std::uint8_t,32> digest{};
        ck(BCryptFinishHash(hash_,digest.data(),DWORD(digest.size()),0));
        std::ostringstream s;for(auto b:digest)s<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
        return s.str();
    }
};
inline std::string identity(const fixture::Source& source,std::uint64_t size,const std::string& config,
                            std::string_view numerical_build={}){
    Sha h;h.add(config.data(),config.size());h.source(source,size);
    if(!numerical_build.empty()){
        h.add(numerical_build.data(),numerical_build.size());return h.finish();
    }
    // Conservative fallback for builds without a verified library inventory.
    std::wstring exe(32768,L'\0');
    const auto n=GetModuleFileNameW(nullptr,exe.data(),DWORD(exe.size()));
    if(!n||n>=exe.size())throw std::runtime_error("persistent executable identity");
    exe.resize(n);const auto bytes=fs::file_size(exe);
    fixture::Source binary(fs::path(exe),bytes);h.source(binary,bytes);
    return h.finish();
}
#endif

class Store {
    enum class Kind{operation,kv,profile};
    struct Job{Kind kind;std::uint64_t index;std::string name;Bytes data;};
    static constexpr std::size_t queue_limit=64ull*1024*1024;
    fs::path dir_;
    std::uint64_t records_,record_bytes_,kv_cap_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::size_t queued_=0;
    bool stopping_=false;
    std::atomic<bool> failed_{false};
    std::atomic<std::uint64_t> op_saved_{0},kv_saved_{0},profile_saved_{0};
    std::uint64_t op_restored_=0,kv_restored_=0;
    bool profile_restored_=false;
#ifdef _WIN32
    HANDLE lock_=INVALID_HANDLE_VALUE;
#endif
    std::thread worker_;
    static void write(std::ostream& s,const void* data,std::size_t n){
        if(n&&!s.write(static_cast<const char*>(data),std::streamsize(n)))throw std::runtime_error("persistent write");
    }
    static bool read(std::istream& s,void* data,std::size_t n){
        return !n||bool(s.read(static_cast<char*>(data),std::streamsize(n)));
    }
    void atomic_blob(const fs::path& dest,const Bytes& data){
        auto tmp=dest;tmp+=".tmp";
        {std::ofstream f(tmp,std::ios::binary|std::ios::trunc);if(!f)throw std::runtime_error("persistent blob open");
            const auto hash=checksum(data.data(),data.size());write(f,&hash,sizeof(hash));write(f,data.data(),data.size());
            f.flush();if(!f)throw std::runtime_error("persistent blob flush");}
#ifdef _WIN32
        if(!MoveFileExW(tmp.c_str(),dest.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("persistent blob publish");
#else
        fs::rename(tmp,dest);
#endif
    }
    static Bytes blob(const fs::path& path,std::uint64_t limit){
        const auto size=fs::file_size(path);
        if(size<=8||size-8>limit||size-8>SIZE_MAX)return {};
        Bytes data(std::size_t(size-8));std::uint64_t hash=0;
        std::ifstream f(path,std::ios::binary);
        if(!read(f,&hash,8)||!read(f,data.data(),data.size())||checksum(data.data(),data.size())!=hash)return {};
        return data;
    }
    std::vector<fs::directory_entry> kv_files()const{
        std::vector<fs::directory_entry> files;
        for(const auto& entry:fs::directory_iterator(dir_)){
            const auto name=entry.path().filename().string();
            if(entry.is_regular_file()&&name.starts_with("kv-")&&name.ends_with(".raxkv"))files.push_back(entry);
        }
        std::sort(files.begin(),files.end(),[](const auto& a,const auto& b){
            return a.last_write_time()<b.last_write_time();
        });
        return files;
    }
    void prune_kv(){
        auto files=kv_files();std::uint64_t bytes=0;
        for(auto i=files.rbegin();i!=files.rend();++i){
            const auto n=i->file_size();
            if(n>kv_cap_-bytes)fs::remove(i->path());
            else bytes+=n;
        }
    }
    void run()noexcept{
        try{
            std::fstream op;
            for(;;){
                Job job;
                {std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return stopping_||!jobs_.empty();});
                    if(jobs_.empty())break;
                    job=std::move(jobs_.front());jobs_.pop_front();}
                if(job.kind==Kind::operation){
                    if(!op.is_open()){
                        const auto path=dir_/"operations.raxmemo";
                        {std::ofstream create(path,std::ios::binary|std::ios::app);if(!create)throw std::runtime_error("operation cache open");}
                        op.open(path,std::ios::binary|std::ios::in|std::ios::out);
                        if(!op)throw std::runtime_error("operation cache open");
                    }
                    const auto pos=job.index*(record_bytes_+8);
                    const auto hash=checksum(job.data.data(),job.data.size());
                    op.seekp(std::streamoff(pos));write(op,&hash,8);write(op,job.data.data(),job.data.size());
                    ++op_saved_;
                }else if(job.kind==Kind::kv){
                    atomic_blob(dir_/job.name,job.data);prune_kv();++kv_saved_;
                }else{
                    atomic_blob(dir_/"expert.raxprofile",job.data);++profile_saved_;
                }
                bool idle=false;
                {std::lock_guard lock(mutex_);queued_-=job.data.size();idle=jobs_.empty();}
                cv_.notify_all();
                // Never hold the producer mutex over filesystem I/O.
                if(idle&&op.is_open()){op.flush();if(!op)throw std::runtime_error("operation cache flush");}
            }
            if(op.is_open()){op.flush();if(!op)throw std::runtime_error("operation cache flush");}
        }catch(...){
            {std::lock_guard lock(mutex_);failed_=true;jobs_.clear();queued_=0;}
            cv_.notify_all();std::cerr<<"rax_persistent_cache_error=yes action=disable_writes\n";
        }
    }
    bool submit(Kind kind,std::uint64_t index,std::string name,const void* data,std::size_t n,bool wait){
        if(!n||n>queue_limit)return false;
        std::unique_lock lock(mutex_);
        if(wait)cv_.wait(lock,[&]{return failed_||stopping_||n<=queue_limit-queued_;});
        if(failed_||stopping_||n>queue_limit-queued_)return false;
        Job job{kind,index,std::move(name),Bytes(n)};
        std::memcpy(job.data.data(),data,n);jobs_.push_back(std::move(job));queued_+=n;
        lock.unlock();cv_.notify_one();return true;
    }
public:
    Store(fs::path dir,std::uint64_t records,std::uint64_t record_bytes,std::uint64_t kv_cap):
        dir_(std::move(dir)),records_(records),record_bytes_(record_bytes),kv_cap_(kv_cap){
        if(records_&&(!record_bytes_||record_bytes_>queue_limit||records_>std::uint64_t(INT64_MAX)/(record_bytes_+8)))
            throw std::invalid_argument("persistent operation extent");
        fs::create_directories(dir_);
#ifdef _WIN32
        lock_=CreateFileW((dir_/L"owner.lock").c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(lock_==INVALID_HANDLE_VALUE)throw std::runtime_error("persistent cache in use");
#endif
        try{worker_=std::thread([this]{run();});}
        catch(...){
#ifdef _WIN32
            CloseHandle(lock_);lock_=INVALID_HANDLE_VALUE;
#endif
            throw;
        }
    }
    ~Store(){
        {std::lock_guard lock(mutex_);stopping_=true;}cv_.notify_all();
        if(worker_.joinable())worker_.join();
        std::cout<<"rax_persistent_cache_shutdown="<<(failed_?"failed":"flushed")
            <<" operation_records_saved="<<op_saved_.load()
            <<" kv_saved="<<kv_saved_.load()<<" profile_saved="<<profile_saved_.load()<<std::endl;
#ifdef _WIN32
        if(lock_!=INVALID_HANDLE_VALUE)CloseHandle(lock_);
#endif
    }
    Store(const Store&)=delete;Store& operator=(const Store&)=delete;
    // Startup only, before any submissions. Validate each record before
    // publishing to the live table. Missing/torn slots remain cold.
    void restore_operations(void* dst){
        if(!records_||!dst)return;
        const auto path=dir_/"operations.raxmemo";
        if(!fs::exists(path))return;
        const auto size=fs::file_size(path);
        if(size>records_*(record_bytes_+8))return;
        std::ifstream f(path,std::ios::binary);Bytes data(std::size_t(record_bytes_),0);
        auto* out=static_cast<std::uint8_t*>(dst);
        for(std::uint64_t i=0;i<size/(record_bytes_+8);++i){
            std::uint64_t hash=0;
            if(!read(f,&hash,8)||!read(f,data.data(),data.size()))break;
            if(hash&&data.size()>=4&&checksum(data.data(),data.size())==hash){
                std::uint32_t valid=0;std::memcpy(&valid,data.data(),4);
                if(valid){std::memcpy(out+i*record_bytes_,data.data(),data.size());++op_restored_;}
            }
        }
    }
    bool operation(std::uint64_t index,const void* data,bool wait=false){
        return index<records_&&submit(Kind::operation,index,{},data,std::size_t(record_bytes_),wait);
    }
    bool kv(const std::vector<std::int32_t>& tokens,const std::uint8_t* data,std::size_t n,bool wait=false){
        if(!kv_cap_||tokens.empty()||!n||tokens.size()>UINT32_MAX||n>queue_limit-16||
            tokens.size()>(queue_limit-16-n)/4)return false;
        const std::uint64_t count=tokens.size(),size=n;
        Bytes packed(16+tokens.size()*4+n);
        if(packed.size()+8>kv_cap_)return false;
        std::memcpy(packed.data(),&count,8);std::memcpy(packed.data()+8,&size,8);
        std::memcpy(packed.data()+16,tokens.data(),tokens.size()*4);
        std::memcpy(packed.data()+16+tokens.size()*4,data,n);
        return submit(Kind::kv,0,"kv-"+hex(checksum(tokens.data(),tokens.size()*4))+".raxkv",packed.data(),packed.size(),wait);
    }
    template<class F> void restore_kv(std::size_t capacity,unsigned vocab,F&& load){
        if(!kv_cap_)return;
        const auto files=kv_files();
        // Select newest files within the disk budget, then replay
        // oldest-to-newest to preserve the in-memory LRU order.
        std::uint64_t bytes=0;
        std::vector<fs::directory_entry> selected;
        for(auto i=files.rbegin();i!=files.rend();++i){
            if(i->file_size()>kv_cap_-bytes)continue;
            selected.push_back(*i);bytes+=i->file_size();
        }
        for(auto i=selected.rbegin();i!=selected.rend();++i){
            auto data=blob(i->path(),std::min<std::uint64_t>(kv_cap_,queue_limit));
            if(data.size()<16)continue;
            std::uint64_t count=0,n=0;std::memcpy(&count,data.data(),8);std::memcpy(&n,data.data()+8,8);
            if(!count||count>=capacity||count>(data.size()-16)/4||!n||n!=data.size()-16-count*4)continue;
            std::vector<std::int32_t> tokens(std::size_t(count)+1);
            std::memcpy(tokens.data(),data.data()+16,std::size_t(count)*4);
            if(std::any_of(tokens.begin(),tokens.end(),[&](auto t){return t<0||unsigned(t)>=vocab;}))continue;
            if(load(tokens,std::size_t(count),data.data()+16+count*4,std::size_t(n))){
                ++kv_restored_;
            }
        }
    }
    bool profile(const Bytes& data,bool wait=false){return submit(Kind::profile,0,{},data.data(),data.size(),wait);}
    Bytes restore_profile(std::size_t limit){
        auto path=dir_/"expert.raxprofile";if(!fs::exists(path))return {};
        return blob(path,limit);
    }
    void mark_profile_restored(bool value){profile_restored_=value;}
    std::uint64_t op_restored()const{return op_restored_;}
    std::uint64_t kv_restored()const{return kv_restored_;}
    bool profile_restored()const{return profile_restored_;}
    std::uint64_t op_saved()const{return op_saved_.load();}
    std::uint64_t kv_saved()const{return kv_saved_.load();}
    std::uint64_t profile_saved()const{return profile_saved_.load();}
    bool failed()const{return failed_.load();}
};
} // namespace roots::rax2::persist
