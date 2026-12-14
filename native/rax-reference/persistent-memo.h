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
    bool read(std::uint64_t off,void* data,std::size_t n){
        auto* p=static_cast<std::uint8_t*>(data);
        while(n){
            const auto chunk=std::min<std::size_t>(n,8*1024*1024);
#ifdef _WIN32
            LARGE_INTEGER at{};at.QuadPart=static_cast<LONGLONG>(off);
            DWORD got=0;
            if(!SetFilePointerEx(file_,at,nullptr,FILE_BEGIN))throw std::runtime_error("RAX archive seek");
            if(!ReadFile(file_,p,DWORD(chunk),&got,nullptr)){
                if(GetLastError()==ERROR_HANDLE_EOF)return false;
                throw std::runtime_error("RAX archive read");
            }
#else
            const auto got=::pread(file_,p,chunk,static_cast<off_t>(off));
            if(got<0)throw std::runtime_error("RAX archive read");
#endif
            if(!got)return false;
            off+=got;p+=got;n-=got;
        }
        return true;
    }
    void write(std::uint64_t off,const void* data,std::size_t n){
        const auto* p=static_cast<const std::uint8_t*>(data);
        while(n){
            const auto chunk=std::min<std::size_t>(n,8*1024*1024);
#ifdef _WIN32
            LARGE_INTEGER at{};at.QuadPart=static_cast<LONGLONG>(off);
            DWORD got=0;
            if(!SetFilePointerEx(file_,at,nullptr,FILE_BEGIN)||
                !WriteFile(file_,p,DWORD(chunk),&got,nullptr)||!got)throw std::runtime_error("RAX archive write");
#else
            const auto got=::pwrite(file_,p,chunk,static_cast<off_t>(off));
            if(got<=0)throw std::runtime_error("RAX archive write");
#endif
            off+=got;p+=got;n-=got;
        }
    }
    void flush(){
#ifdef _WIN32
        if(!FlushFileBuffers(file_))throw std::runtime_error("RAX archive flush");
#else
        if(::fsync(file_)!=0)throw std::runtime_error("RAX archive flush");
#endif
    }
};

class IndexedArchive {
public:
    // On-disk layout uses explicit fixed-width little-endian words.
    // v1 is a cache package, not yet a standalone executable image.
    static constexpr std::uint64_t magic=0x3148435241584152ull; // RAXARCH1
    static constexpr std::uint64_t bank_magic=0x314b4e4142584152ull;
    static constexpr std::uint64_t kv_magic=0x31564b584152ull;
    static constexpr std::uint64_t profile_magic=0x31465250584152ull;
    static constexpr std::uint64_t header_bytes=4096;
    static constexpr std::size_t max_payload=64ull*1024*1024;
    // [magic,version,records,stride,kv budget,profile capacity,
    //  operation index,operation payload,profile 0,profile 1,
    //  KV bank 0,KV bank 1,logical bound,source GGUF bytes,
    //  64 ASCII bytes of compatibility SHA256,header checksum]
    using Header=std::array<std::uint64_t,23>;
    // Optional immutable package directory in reserved header space.
    static constexpr std::uint64_t package_magic=0x3130474b50584152ull; // RAXPKG01
    static constexpr std::uint64_t package_directory_offset=256,recipe_offset=512;
    using Package=std::array<std::uint64_t,17>;
    using Bank=std::array<std::uint64_t,3>; // magic,generation,checksum
    using Entry=std::array<std::uint64_t,6>; // magic,generation,key,size,payload checksum,header checksum
private:
    struct Ref{std::uint64_t key,offset,bytes,hash;};
    ArchiveFile file_;
    Header h_{};
    std::vector<Ref> kv_; // oldest first; exact tokens remain in each payload
    unsigned bank_=0;
    std::uint64_t generation_=0,used_=sizeof(Bank);
    bool packaged_=false;
    std::uint64_t source_offset_=0;
    unsigned profile_slot_=0;
    std::uint64_t profile_generation_=0;
    static std::uint64_t add(std::uint64_t a,std::uint64_t b){
        if(b>std::uint64_t(INT64_MAX)-a)throw std::invalid_argument("RAX archive extent");
        return a+b;
    }
    static std::uint64_t mul(std::uint64_t a,std::uint64_t b){
        if(a&&b>std::uint64_t(INT64_MAX)/a)throw std::invalid_argument("RAX archive extent");
        return a*b;
    }
    static std::uint64_t align(std::uint64_t n){return add(n,4095)&~std::uint64_t(4095);}
    template<class T> static std::uint64_t seal(const T& a){return checksum(a.data(),sizeof(a)-8);}
    template<class T> bool get(std::uint64_t at,T& a){return file_.read(at,a.data(),sizeof(a));}
    template<class T> void put(std::uint64_t at,const T& a){file_.write(at,a.data(),sizeof(a));}
    std::uint64_t bank_capacity()const{return h_[4]+sizeof(Bank);}
    std::uint64_t bank_base(unsigned b)const{return h_[10+b];}
    bool read_bank(unsigned b,Bank& x){
        return get(bank_base(b),x)&&x[0]==bank_magic&&x[1]&&x[2]==seal(x);
    }
    void publish_bank(unsigned b,std::uint64_t gen){
        Bank x{bank_magic,gen,0};x[2]=seal(x);put(bank_base(b),x);file_.flush();
    }
    Bytes payload(const Ref& r,std::uint64_t limit){
        if(!r.bytes||r.bytes>limit||r.bytes>max_payload)return {};
        Bytes data(std::size_t(r.bytes),0);
        if(!file_.read(r.offset,data.data(),data.size())||checksum(data.data(),data.size())!=r.hash)return {};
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
    void inspect_package(){
        if(file_.size()<=h_[12])return;
        Package p{};
        if(!get(package_directory_offset,p)||p[0]!=package_magic||p[1]!=1||p[2]!=2||
            p[3]!=align(h_[12])||!p[4]||p[4]!=h_[13]||p[5]!=recipe_offset||
            !p[6]||p[6]>header_bytes-recipe_offset||p[7]||p[16]!=seal(p)||
            add(p[3],p[4])!=file_.size())
            throw std::runtime_error("RAX package section extent");
        std::array<char,4> gguf{};
        if(!get(p[3],gguf)||gguf!=std::array<char,4>{'G','G','U','F'})
            throw std::runtime_error("RAX package GGUF signature");
        // The owner loader verifies the embedded GGUF and recipe before
        // staging; the model key independently checks the actual source.
        packaged_=true;source_offset_=p[3];
    }
    void inspect_package(){
        if(file_.size()<=h_[12])return;
        Package p{};
        if(!get(package_directory_offset,p)||p[0]!=package_magic||p[1]!=1||p[2]!=2||
            p[3]!=align(h_[12])||!p[4]||p[4]!=h_[13]||p[5]!=recipe_offset||
            !p[6]||p[6]>header_bytes-recipe_offset||p[7]||p[16]!=seal(p)||
            add(p[3],p[4])!=file_.size())
            throw std::runtime_error("RAX package section extent");
        std::array<char,4> gguf{};
        if(!get(p[3],gguf)||gguf!=std::array<char,4>{'G','G','U','F'})
            throw std::runtime_error("RAX package GGUF signature");
        // The owner loader verifies the embedded GGUF and recipe before
        // staging; the model key independently checks the actual source.
        packaged_=true;source_offset_=p[3];
    }
    void discover_profile(){
        for(unsigned s=0;s<2;++s){
            Entry e{};if(get(h_[8+s],e)&&e[0]==profile_magic&&e[1]>profile_generation_&&
                e[5]==seal(e)&&e[3]&&e[3]<=h_[5]){
                if(!payload({0,h_[8+s]+sizeof(Entry),e[3],e[4]},h_[5]).empty()){
                    profile_slot_=s;profile_generation_=e[1];
                }
            }
        }
    }
public:
    IndexedArchive(const fs::path& path,std::uint64_t records,std::uint64_t stride,std::uint64_t kv_cap,std::uint64_t profile_cap,
                   std::string_view identity={},std::uint64_t source_bytes=0):
        file_(path){
        if(!identity.empty()&&(identity.size()!=64||
            !std::all_of(identity.begin(),identity.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');})))
            throw std::invalid_argument("RAX archive fingerprint");
        if((records&&(!stride||stride>max_payload))||profile_cap>max_payload)
            throw std::invalid_argument("RAX archive geometry");
        h_={magic,1,records,stride,kv_cap,profile_cap,header_bytes,0,0,0,0,0,0,0};
        h_[7]=align(add(h_[6],mul(records,8)));
        h_[8]=align(add(h_[7],mul(records,stride)));
        h_[9]=align(add(h_[8],add(sizeof(Entry),profile_cap)));
        h_[10]=align(add(h_[9],add(sizeof(Entry),profile_cap)));
        h_[11]=align(add(h_[10],add(sizeof(Bank),kv_cap)));
        h_[12]=add(h_[11],add(sizeof(Bank),kv_cap));
        h_[13]=source_bytes;
        if(!identity.empty())std::memcpy(h_.data()+14,identity.data(),identity.size());
        h_[22]=seal(h_);
        if(file_.size()==0){put(0,h_);file_.flush();}
        else{
            Header actual{};
            if(!get(0,actual)||actual!=h_)
                throw std::runtime_error("RAX archive incompatible header");
            inspect_package();
        }
        Bank a{},b{};const bool va=read_bank(0,a),vb=read_bank(1,b);
        if(va||vb){
            bank_=vb&&(!va||b[1]>a[1])?1:0;generation_=bank_?b[1]:a[1];scan_bank();
        }else if(kv_cap){generation_=1;publish_bank(0,generation_);}
        if(profile_cap)discover_profile();
    }
    std::uint64_t size()const{return file_.size();}
    std::uint64_t bound()const{return h_[12];}
    bool packaged()const noexcept{return packaged_;}
    std::uint64_t source_offset()const noexcept{return source_offset_;}
    std::size_t kv_entries()const{return kv_.size();}
    void flush(){file_.flush();}
    void operation(std::uint64_t i,const Bytes& data){
        if(i>=h_[2]||data.size()!=h_[3])throw std::invalid_argument("RAX operation index");
        const auto hash=checksum(data.data(),data.size());
        file_.write(h_[7]+i*h_[3],data.data(),data.size());
        file_.write(h_[6]+i*8,&hash,8);
    }
    std::uint64_t restore_operations(void* dst){
        if(!dst||!h_[2])return 0;
        constexpr std::size_t block=4096;
        std::array<std::uint64_t,block> index{};
        Bytes data(std::size_t(h_[3]),0);
        std::uint64_t restored=0;
        for(std::uint64_t first=0;first<h_[2];){
            const auto count=std::min<std::uint64_t>(block,h_[2]-first);
            index.fill(0);
            if(!file_.read(h_[6]+first*8,index.data(),std::size_t(count)*8))break;
            for(std::uint64_t i=0;i<count;++i)if(index[i]){
                const auto n=first+i;
                if(file_.read(h_[7]+n*h_[3],data.data(),data.size())&&checksum(data.data(),data.size())==index[i]){
                    std::uint32_t valid=0;if(data.size()>=4)std::memcpy(&valid,data.data(),4);
                    if(valid){std::memcpy(static_cast<std::uint8_t*>(dst)+n*h_[3],data.data(),data.size());++restored;}
                }
            }
            first+=count;
        }
        return restored;
    }
    void kv(std::uint64_t key,const Bytes& data){
        if(!generation_||sizeof(Entry)+data.size()>h_[4])throw std::invalid_argument("RAX KV budget");
        const auto required=sizeof(Entry)+data.size();
        if(required<=bank_capacity()-used_){index(append(bank_,generation_,used_,key,data));return;}
        // Copy only the newest still-live checkpoints to the other bank.
        // Old bank remains authoritative until its successor is flushed.
        if(generation_==UINT64_MAX)throw std::runtime_error("RAX KV generation exhausted");
        const unsigned next=1-bank_;const auto gen=generation_+1;
        std::vector<Ref> keep;
        std::uint64_t remaining=h_[4]-required;
        for(auto i=kv_.rbegin();i!=kv_.rend();++i){
            if(i->key==key||sizeof(Entry)+i->bytes>remaining)continue;
            keep.push_back(*i);remaining-=sizeof(Entry)+i->bytes;
        }
        std::uint64_t used=sizeof(Bank);std::vector<Ref> fresh;
        for(auto i=keep.rbegin();i!=keep.rend();++i){
            auto old=payload(*i,h_[4]);if(!old.empty())fresh.push_back(append(next,gen,used,i->key,old));
        }
        fresh.push_back(append(next,gen,used,key,data));
        file_.flush();publish_bank(next,gen);
        bank_=next;generation_=gen;used_=used;kv_=std::move(fresh);
    }
    template<class F> void visit_kv(F&& fn){
        for(const auto& r:kv_){auto data=payload(r,h_[4]);if(!data.empty())fn(data);}
    }
    void profile(const Bytes& data){
        if(data.empty()||data.size()>h_[5]||profile_generation_==UINT64_MAX)
            throw std::invalid_argument("RAX profile extent");
        const auto slot=1-profile_slot_;const auto gen=profile_generation_+1;
        Entry e{profile_magic,gen,0,data.size(),checksum(data.data(),data.size()),0};e[5]=seal(e);
        file_.write(h_[8+slot]+sizeof(Entry),data.data(),data.size());put(h_[8+slot],e);
        profile_slot_=slot;profile_generation_=gen;
    }
    Bytes restore_profile(std::uint64_t limit){
        if(!profile_generation_)return {};
        Entry e{};if(!get(h_[8+profile_slot_],e)||e[5]!=seal(e))return {};
        return payload({0,h_[8+profile_slot_]+sizeof(Entry),e[3],e[4]},limit);
    }
};

class Store {
    enum class Kind{operation,kv,profile};
    struct Job{Kind kind;std::uint64_t index;Bytes data;};
    static constexpr std::size_t queue_limit=IndexedArchive::max_payload;
    fs::path path_;
    std::uint64_t records_,record_bytes_,kv_cap_,profile_cap_;
    std::unique_ptr<IndexedArchive> archive_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::size_t queued_=0;
    bool stopping_=false;
    std::atomic<bool> failed_{false};
    std::atomic<std::uint64_t> op_saved_{0},kv_saved_{0},profile_saved_{0},
        op_flushed_{0},kv_flushed_{0},profile_flushed_{0},archive_bytes_{0},flushes_{0},kv_index_entries_{0};
    std::uint64_t op_restored_=0,kv_restored_=0;
    bool profile_restored_=false;
    std::thread worker_;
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
    Store(fs::path dir,std::uint64_t records,std::uint64_t record_bytes,std::uint64_t kv_cap,
          std::uint64_t profile_cap=queue_limit,std::string_view identity={},std::uint64_t source_bytes=0,
          const fs::path& explicit_archive={}):
        records_(records),record_bytes_(record_bytes),kv_cap_(kv_cap),profile_cap_(profile_cap){
        static_assert(std::endian::native==std::endian::little,"RAX archive v1 is little endian");
        if(explicit_archive.empty()){
            fs::create_directories(dir);path_=dir/"model.rax";
        }else{
            if(!fs::is_regular_file(explicit_archive))throw std::runtime_error("explicit RAX archive missing");
            path_=explicit_archive;
        }
        archive_=std::make_unique<IndexedArchive>(path_,records_,record_bytes_,kv_cap_,profile_cap_,identity,source_bytes);
        archive_bytes_=archive_->size();kv_index_entries_=archive_->kv_entries();
        worker_=std::thread([this]{run();});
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
    std::uint64_t op_flushed()const{return op_flushed_.load();}
    std::uint64_t kv_flushed()const{return kv_flushed_.load();}
    std::uint64_t profile_flushed()const{return profile_flushed_.load();}
    std::uint64_t archive_bytes()const{return archive_bytes_.load();}
    std::uint64_t archive_bound()const{return archive_->bound();}
    bool packaged()const noexcept{return archive_->packaged();}
    std::uint64_t source_offset()const noexcept{return archive_->source_offset();}
    std::uint64_t flushes()const{return flushes_.load();}
    std::uint64_t kv_index_entries()const{return kv_index_entries_.load();}
    bool failed()const{return failed_.load();}
};
} // namespace roots::rax2::persist
