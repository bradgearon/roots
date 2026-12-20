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
#include <future>
#include <mutex>
#include <vector>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <chrono>
#include <algorithm>
#include <string_view>
#include <system_error>
#include <cerrno>
#ifdef _WIN32
#include <bcrypt.h>
#include <winioctl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/file.h>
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
inline std::string routing_identity(std::string_view file_key,std::string_view config,std::string_view build){
    Sha h;constexpr std::string_view kind="RAX_ROUTING_HINT_ONLY_V1";
    h.add(kind.data(),kind.size());h.add(file_key.data(),file_key.size());
    h.add(config.data(),config.size());h.add(build.data(),build.size());
    return h.finish();
}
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

// One seekable, versioned archive. The Windows handle denies other
// writers, while allowing read-only inspection. No external lock file.
// All persistent mutation is owned by the asynchronous Store worker.
class ArchiveFile {
#ifdef _WIN32
    HANDLE file_=INVALID_HANDLE_VALUE;
    [[noreturn]] static void io_error(const char* action,std::uint64_t offset=0,std::size_t bytes=0){
        const auto code=GetLastError();
        throw std::system_error(static_cast<int>(code),std::system_category(),
            std::string(action)+" offset="+std::to_string(offset)+" bytes="+std::to_string(bytes));
    }
#else
    int file_=-1;
#endif
public:
    explicit ArchiveFile(const fs::path& path){
#ifdef _WIN32
        file_=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ,
            nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL|FILE_FLAG_RANDOM_ACCESS,nullptr);
        if(file_==INVALID_HANDLE_VALUE)io_error("open RAX archive");
        DWORD returned=0;
        if(!DeviceIoControl(file_,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&returned,nullptr)){
            const auto code=GetLastError();
            std::cerr<<"rax_archive_sparse=no win32_error="<<code<<" logical_allocation_may_be_dense=yes\n";
        }
#else
        file_=::open(path.c_str(),O_RDWR|O_CREAT,0600);
        if(file_<0)throw std::runtime_error("open RAX archive");
        if(::flock(file_,LOCK_EX|LOCK_NB)!=0){::close(file_);file_=-1;throw std::runtime_error("RAX archive in use");}
#endif
    }
    ~ArchiveFile(){
#ifdef _WIN32
        if(file_!=INVALID_HANDLE_VALUE)CloseHandle(file_);
#else
        if(file_>=0)::close(file_);
#endif
    }
    ArchiveFile(const ArchiveFile&)=delete;ArchiveFile& operator=(const ArchiveFile&)=delete;
    std::uint64_t size()const{
#ifdef _WIN32
        LARGE_INTEGER n{};
        if(!GetFileSizeEx(file_,&n)||n.QuadPart<0)throw std::runtime_error("RAX archive size");
        return std::uint64_t(n.QuadPart);
#else
        struct stat st{};
        if(::fstat(file_,&st)!=0||st.st_size<0)throw std::runtime_error("RAX archive size");
        return std::uint64_t(st.st_size);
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
    // Restore only: the Store holds its archive mutex for the entire
    // operation. Each reader owns an independent Windows file position.
    // Linux pread already has independent offsets. If a driver rejects
    // ReOpenFile, retain the shared-cursor fallback.
    class RestoreReader {
        ArchiveFile& owner_;
        std::mutex& fallback_;
#ifdef _WIN32
        HANDLE reader_=INVALID_HANDLE_VALUE;
#endif
    public:
        RestoreReader(ArchiveFile& owner,std::mutex& fallback):owner_(owner),fallback_(fallback){
#ifdef _WIN32
            reader_=ReOpenFile(owner.file_,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,
                FILE_FLAG_SEQUENTIAL_SCAN);
#endif
        }
        ~RestoreReader(){
#ifdef _WIN32
            if(reader_!=INVALID_HANDLE_VALUE)CloseHandle(reader_);
#endif
        }
        RestoreReader(const RestoreReader&)=delete;
        RestoreReader& operator=(const RestoreReader&)=delete;
        bool independent()const noexcept{
#ifdef _WIN32
            return reader_!=INVALID_HANDLE_VALUE;
#else
            return true;
#endif
        }
        bool read(std::uint64_t off,void* data,std::size_t n){
#ifdef _WIN32
            if(reader_==INVALID_HANDLE_VALUE){
                std::lock_guard lock(fallback_);return owner_.read(off,data,n);
            }
            auto* p=static_cast<std::uint8_t*>(data);
            LARGE_INTEGER at{};at.QuadPart=static_cast<LONGLONG>(off);
            if(!SetFilePointerEx(reader_,at,nullptr,FILE_BEGIN))io_error("RAX restore seek",off,n);
            while(n){
                DWORD got=0;
                const auto chunk=std::min<std::size_t>(n,8*1024*1024);
                if(!ReadFile(reader_,p,DWORD(chunk),&got,nullptr)){
                    if(GetLastError()==ERROR_HANDLE_EOF)return false;
                    io_error("RAX restore read",off,n);
                }
                if(!got)return false;
                p+=got;off+=got;n-=got;
            }
            return true;
#else
            return owner_.read(off,data,n);
#endif
        }
    };
    void write(std::uint64_t off,const void* data,std::size_t n){
        const auto* p=static_cast<const std::uint8_t*>(data);
        while(n){
            const auto chunk=std::min<std::size_t>(n,8*1024*1024);
#ifdef _WIN32
            LARGE_INTEGER at{};at.QuadPart=static_cast<LONGLONG>(off);
            DWORD got=0;
            if(!SetFilePointerEx(file_,at,nullptr,FILE_BEGIN))io_error("RAX archive write seek",off,chunk);
            if(!WriteFile(file_,p,DWORD(chunk),&got,nullptr))io_error("RAX archive write",off,chunk);
            if(!got)throw std::runtime_error("RAX archive zero-byte write offset="+std::to_string(off));
#else
            const auto got=::pwrite(file_,p,chunk,static_cast<off_t>(off));
            if(got<0)throw std::system_error(errno,std::generic_category(),"RAX archive write offset="+std::to_string(off));
            if(!got)throw std::runtime_error("RAX archive zero-byte write");
#endif
            off+=got;p+=got;n-=got;
        }
    }
    void flush(){
#ifdef _WIN32
        if(!FlushFileBuffers(file_))io_error("RAX archive flush");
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
    void index(Ref r){
        auto i=std::find_if(kv_.begin(),kv_.end(),[&](auto& old){return old.key==r.key;});
        if(i!=kv_.end())kv_.erase(i);
        kv_.push_back(r);
    }
    void scan_bank(){
        kv_.clear();used_=sizeof(Bank);
        while(used_<=bank_capacity()&&bank_capacity()-used_>=sizeof(Entry)){
            Entry e{};const auto off=bank_base(bank_)+used_;
            if(!get(off,e)||e[0]!=kv_magic||e[1]!=generation_||e[5]!=seal(e)||!e[3]||
                e[3]>max_payload||e[3]>bank_capacity()-used_-sizeof(Entry))break;
            // Read only the directory entry, skip the variable payload.
            // Verify payload checksum on restore, before exposing bytes.
            index({e[2],off+sizeof(Entry),e[3],e[4]});used_+=sizeof(Entry)+e[3];
        }
    }
    Ref append(unsigned bank,std::uint64_t gen,std::uint64_t& used,std::uint64_t key,const Bytes& data){
        if(data.empty()||used>bank_capacity()||sizeof(Entry)+data.size()>bank_capacity()-used)
            throw std::runtime_error("RAX KV bank extent");
        const auto off=bank_base(bank)+used;
        Entry e{kv_magic,gen,key,data.size(),checksum(data.data(),data.size()),0};e[5]=seal(e);
        file_.write(off+sizeof(Entry),data.data(),data.size());
        put(off,e); // header publishes payload; invalid/torn data is rejected
        used+=sizeof(Entry)+data.size();
        // Prevent stale tail records after crash/recovery or reuse.
        if(bank_capacity()-used>=sizeof(std::uint64_t)){
            const std::uint64_t zero=0;file_.write(bank_base(bank)+used,&zero,8);
        }
        return {key,off+sizeof(Entry),data.size(),e[4]};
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
    bool read_operation(std::uint64_t i,Bytes& data){
        if(i>=h_[2])return false;
        std::uint64_t hash=0;
        if(!file_.read(h_[6]+i*8,&hash,8)||!hash)return false;
        data.resize(std::size_t(h_[3]));
        if(!file_.read(h_[7]+i*h_[3],data.data(),data.size())||checksum(data.data(),data.size())!=hash)return false;
        std::uint32_t valid=0;if(data.size()>=4)std::memcpy(&valid,data.data(),4);
        return valid!=0;
    }
    // Use the same validated header and file handle as the real restore.
    // A sparse missing index tail is empty; an unreadable present index
    // is an explicit error, never a silently empty inventory.
    struct OperationInventory{std::uint64_t indexed=0,readable=0;};
    OperationInventory operation_inventory(){
        OperationInventory result;
        const auto bytes=file_.size();
        const auto present=bytes>h_[6]?bytes-h_[6]:0;
        const auto available=std::min(h_[2],present/8);
        if(available<h_[2]&&present%8)
            throw std::runtime_error("RAX operation inventory truncated index word");
        std::array<std::uint64_t,4096> block{};
        for(std::uint64_t at=0;at<available;){
            const auto n=std::min<std::uint64_t>(block.size(),available-at);
            if(!file_.read(h_[6]+at*8,block.data(),std::size_t(n)*8))
                throw std::runtime_error("RAX operation inventory unreadable index");
            for(std::uint64_t i=0;i<n;++i)result.indexed+=block[i]!=0;
            result.readable+=n;at+=n;
        }
        return result;
    }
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
    // Batch immutable snapshots without changing the archive format.
    // Keep duplicate-slot writes in submission order. Adjacent payloads
    // and checksum entries are written as runs instead of per-slot seeks.
    struct OperationWrite {std::uint64_t index;const Bytes* data;std::uint64_t hash=0;};
    void operations(std::vector<OperationWrite>& batch){
        if(batch.empty())return;
        for(const auto& e:batch)
            if(e.index>=h_[2]||!e.data||e.data->size()!=h_[3])
                throw std::invalid_argument("RAX operation batch index");
        const auto hash_range=[&](std::size_t first,std::size_t last){
            for(auto i=first;i<last;++i)
                batch[i].hash=checksum(batch[i].data->data(),batch[i].data->size());
        };
        if(batch.size()>=32&&h_[3]*batch.size()>=1024*1024){
            std::array<std::future<void>,3> workers;
            for(std::size_t w=0;w<workers.size();++w)
                workers[w]=std::async(std::launch::async,hash_range,
                    batch.size()*w/4,batch.size()*(w+1)/4);
            hash_range(batch.size()*3/4,batch.size());
            for(auto& worker:workers)worker.get();
        }else hash_range(0,batch.size());
        std::stable_sort(batch.begin(),batch.end(),[](const auto& a,const auto& b){return a.index<b.index;});
        Bytes payload;
        std::vector<std::uint64_t> hashes;
        for(std::size_t first=0;first<batch.size();){
            std::size_t last=first+1;
            while(last<batch.size()&&batch[last].index==batch[last-1].index+1)++last;
            if(last==first+1){
                const auto& e=batch[first];
                file_.write(h_[7]+e.index*h_[3],e.data->data(),e.data->size());
                file_.write(h_[6]+e.index*8,&e.hash,8);
            }else{
                const auto stride=std::size_t(h_[3]);
                payload.resize((last-first)*stride);hashes.resize(last-first);
                for(std::size_t i=first;i<last;++i){
                    std::memcpy(payload.data()+(i-first)*stride,batch[i].data->data(),stride);
                    hashes[i-first]=batch[i].hash;
                }
                file_.write(h_[7]+batch[first].index*h_[3],payload.data(),payload.size());
                file_.write(h_[6]+batch[first].index*8,hashes.data(),hashes.size()*8);
            }
            first=last;
        }
    }
    struct RestoreReport {
        std::uint64_t indexed=0,rejected=0,unreadable_index_words=0;
        std::uint64_t read_calls=0,payload_read_bytes=0,deferred=0;
        double read_ms=0,integrity_ms=0;
    };
    bool has_indexed_operations(){
        const auto bytes=file_.size();
        const auto available=std::min(h_[2],bytes>h_[6]?(bytes-h_[6])/8:0);
        std::array<std::uint64_t,4096> index{};
        for(std::uint64_t first=0;first<available;){
            const auto count=std::min<std::uint64_t>(index.size(),available-first);
            if(!file_.read(h_[6]+first*8,index.data(),std::size_t(count)*8))return false;
            if(std::any_of(index.begin(),index.begin()+count,[](auto x){return x!=0;}))return true;
            first+=count;
        }
        return false;
    }
    struct OperationBlock {
        std::uint64_t first=0,count=0;
        Bytes data,valid;
        RestoreReport report{};
    };
    // Immutable staging only. Never touch the live device-visible table here.
    OperationBlock read_operation_block(std::uint64_t first,std::uint64_t maximum){
        OperationBlock out;out.first=first;
        if(first>=h_[2]||!maximum)return out;
        const auto stride=h_[3];
        out.count=std::min(maximum,h_[2]-first);
        out.data.resize(std::size_t(out.count*stride));
        out.valid.resize(std::size_t(out.count),0);
        const auto bytes=file_.size();
        const auto index_bytes=bytes>h_[6]?bytes-h_[6]:0;
        const auto available=std::min(h_[2],index_bytes/8);
        if(first>=available)return out;
        const auto count=std::min(out.count,available-first);
        std::vector<std::uint64_t> index(std::size_t(count),0);
        if(!file_.read(h_[6]+first*8,index.data(),std::size_t(count)*8)){
            out.report.unreadable_index_words=count;return out;
        }
        const auto complete=bytes>h_[7]?std::min(h_[2],(bytes-h_[7])/stride):0;
        for(std::uint64_t i=0;i<count;){
            if(!index[i]){++i;continue;}
            if(first+i>=complete){++out.report.indexed;++out.report.rejected;++i;continue;}
            const auto begin=i++;
            while(i<count&&index[i]&&first+i<complete)++i;
            const bool read=file_.read(h_[7]+(first+begin)*stride,
                out.data.data()+begin*stride,std::size_t((i-begin)*stride));
            for(auto j=begin;j<i;++j){
                ++out.report.indexed;
                auto* p=out.data.data()+j*stride;std::uint32_t fp=0;
                if(read&&stride>=4)std::memcpy(&fp,p,4);
                if(fp&&checksum(p,std::size_t(stride))==index[j])out.valid[j]=1;
                else ++out.report.rejected;
            }
        }
        return out;
    }
    template<class Visitor> std::uint64_t visit_operations(Visitor&& visitor,RestoreReport* report=nullptr){
        if(report)*report={};
        if(!h_[2])return 0;
        constexpr std::size_t block=4096;
        std::array<std::uint64_t,block> index{};
        Bytes data(std::size_t(h_[3]),0);
        std::uint64_t restored=0;
        // Sparse, unallocated index tail beyond EOF represents empty
        // slots. Do not discard a partially present block or flag a new
        // header-only archive as corrupt.
        const auto file_bytes=file_.size();
        const auto present=file_bytes>h_[6]?file_bytes-h_[6]:0;
        const auto available=std::min(h_[2],present/8);
        if(report&&available<h_[2]&&present%8)report->unreadable_index_words=1;
        for(std::uint64_t first=0;first<available;){
            const auto count=std::min<std::uint64_t>(block,available-first);
            index.fill(0);
            if(!file_.read(h_[6]+first*8,index.data(),std::size_t(count)*8)){
                if(report)report->unreadable_index_words+=available-first;
                break;
            }
            for(std::uint64_t i=0;i<count;++i)if(index[i]){
                if(report)++report->indexed;
                const auto n=first+i;
                if(file_.read(h_[7]+n*h_[3],data.data(),data.size())&&checksum(data.data(),data.size())==index[i]){
                    std::uint32_t valid=0;if(data.size()>=4)std::memcpy(&valid,data.data(),4);
                    if(valid){if(!visitor(n,data))return restored;++restored;continue;}
                }
                if(report)++report->rejected;
            }
            first+=count;
        }
        return restored;
    }
    std::uint64_t restore_operations(void* dst,RestoreReport* report=nullptr,
            std::uint64_t budget=UINT64_MAX,const std::vector<std::uint32_t>* heat=nullptr){
        if(report)*report={};
        if(!dst||!h_[2])return 0;
        // Read the compact slot index once, then schedule independent
        // contiguous payload ranges. The archive stays exclusively owned
        // and GPU consumers cannot see the slab until every reader joins.
        const auto stride=h_[3];
        // Pinned host allocations need not be zero-filled. Explicitly
        // invalidate empty, truncated and deferred slots before publication.
        auto* slab=static_cast<std::uint8_t*>(dst);
        for(std::uint64_t i=0;i<h_[2];++i)std::memset(slab+std::size_t(i*stride),0,4);
        const bool bounded=budget/stride<h_[2];
        const std::uint64_t block_bytes=bounded?1024ull*1024:8ull*1024*1024;
        const auto block=std::min<std::uint64_t>(4096,std::max<std::uint64_t>(1,block_bytes/stride));
        const auto file_bytes=file_.size();
        const auto index_present=file_bytes>h_[6]?file_bytes-h_[6]:0;
        const auto available=std::min(h_[2],index_present/8);
        const auto complete_payloads=file_bytes>h_[7]?std::min(h_[2],(file_bytes-h_[7])/stride):0;
        if(report&&available<h_[2]&&index_present%8)report->unreadable_index_words=1;
        if(!available)return 0;
        std::vector<std::uint64_t> index(std::size_t(available),0);
        // A malformed/truncated index is never used to publish records.
        if(!file_.read(h_[6],index.data(),index.size()*8)){
            if(report)report->unreadable_index_words+=available;
            return 0;
        }
        std::vector<unsigned char> selected;
        if(bounded){
            // Prioritize small contiguous IO blocks by observed reuse.
            // Heat is advisory; it never authorizes a numerical hit.
            struct Rank{std::uint64_t block,records,hot,recent,tie;};
            const auto blocks=1+(available-1)/block;
            selected.resize(std::size_t(blocks),0);
            std::vector<Rank> ranked;ranked.reserve(std::size_t(blocks));
            const bool known=heat&&h_[2]<=SIZE_MAX/2&&heat->size()==std::size_t(h_[2])*2;
            for(std::uint64_t b=0;b<blocks;++b){
                Rank r{b,0,0,0,(b+1)*11400714819323198485ull};
                const auto first=b*block,end=first+std::min(block,available-first);
                for(auto i=first;i<end;++i)if(index[std::size_t(i)]&&i<complete_payloads){
                    ++r.records;
                    if(known&&(*heat)[std::size_t(h_[2]+i)]){
                        const auto score=(*heat)[std::size_t(i)];
                        r.hot+=(score&0x80000000u)!=0;
                        if(score&0x0fffffffu)r.recent+=4-((score>>28)&3u);
                    }
                }
                if(r.records)ranked.push_back(r);
            }
            std::sort(ranked.begin(),ranked.end(),[](const Rank& a,const Rank& b){
                if(a.hot!=b.hot)return a.hot>b.hot;
                if(a.recent!=b.recent)return a.recent>b.recent;
                return a.tie<b.tie;
            });
            auto left=budget/stride;
            for(const auto& r:ranked)if(r.records<=left){selected[std::size_t(r.block)]=1;left-=r.records;}
            if(report)for(std::uint64_t i=0;i<available;++i)
                if(index[std::size_t(i)]&&i<complete_payloads&&!selected[std::size_t(i/block)])
                    ++report->deferred;
        }
        const auto workers=unsigned(std::min<std::uint64_t>({
            4,std::max(1u,std::thread::hardware_concurrency()),
            1+(available-1)/block}));
        std::mutex fallback_io;
        std::atomic<std::uint64_t> next{0};
        std::atomic<unsigned> independent{0};
        struct Result {RestoreReport report{};std::uint64_t restored=0;};
        auto restore=[&]()->Result{
            Result result;
            ArchiveFile::RestoreReader reader(file_,fallback_io);
            if(reader.independent())++independent;
            Bytes readable(std::size_t(block),0);
            auto* destination=static_cast<std::uint8_t*>(dst);
            for(;;){
                const auto first=next.fetch_add(block);
                if(first>=available)break;
                const auto count=std::min(block,available-first);
                if(bounded&&!selected[std::size_t(first/block)]){
                    for(std::uint64_t i=0;i<count;++i)if(index[first+i]){
                        ++result.report.indexed;
                        if(first+i>=complete_payloads)++result.report.rejected;
                    }
                    continue;
                }
                std::fill(readable.begin(),readable.end(),0);
                // Trade small random reads for bounded sequential IO.
                // Charge every additional hole against the real indexed
                // bytes in THIS worker block, not the entire archive.
                std::uint64_t indexed_in_block=0;
                if(!bounded)for(std::uint64_t i=0;i<count&&first+i<complete_payloads;++i)
                    indexed_in_block+=index[first+i]!=0;
                auto hole_budget=indexed_in_block*2; // <=3x useful payload
                for(std::uint64_t i=0;i<count;){
                    if(!index[first+i]||first+i>=complete_payloads){++i;continue;}
                    const auto begin=i++;
                    while(i<count&&index[first+i]&&first+i<complete_payloads)++i;
                    if(!bounded){
                        // Merge short holes in sparse slot tables. Full
                        // restore extent already fits the configured budget.
                        // Limit extra bytes per gap and never cross EOF.
                        const auto gap_limit=std::min<std::uint64_t>({16,512*1024/stride,hole_budget});
                        for(;;){
                            auto end=i;
                            while(end<count&&first+end<complete_payloads&&end-i<gap_limit&&!index[first+end])++end;
                            if(end==i||end>=count||first+end>=complete_payloads||!index[first+end]||end-i>hole_budget)break;
                            hole_budget-=end-i;
                            i=end+1;
                            while(i<count&&index[first+i]&&first+i<complete_payloads)++i;
                        }
                    }
                    auto read_run=[&](std::uint64_t lo,std::uint64_t hi){
                        const auto length=std::size_t((hi-lo)*stride);
                        const auto read_start=std::chrono::steady_clock::now();
                        ++result.report.read_calls;
                        const bool ok=reader.read(h_[7]+(first+lo)*stride,
                            destination+std::size_t((first+lo)*stride),length);
                        if(ok){
                            result.report.payload_read_bytes+=length;
                            std::fill(readable.begin()+lo,readable.begin()+hi,1);
                        }
                        result.report.read_ms+=std::chrono::duration<double,std::milli>(
                            std::chrono::steady_clock::now()-read_start).count();
                        return ok;
                    };
                    // A failed coalesced read must not discard every
                    // good indexed record in the span. Retry actual runs.
                    if(!read_run(begin,i)){
                        for(auto j=begin;j<i;){
                            if(!index[first+j]){++j;continue;}
                            const auto lo=j++;
                            while(j<i&&index[first+j])++j;
                            (void)read_run(lo,j);
                        }
                    }
                }
                const auto integrity_start=std::chrono::steady_clock::now();
                for(std::uint64_t i=0;i<count;++i){
                    auto* record=destination+std::size_t((first+i)*stride);
                    if(!index[first+i]){
                        // Coalesced IO may cover an obsolete payload with
                        // no index entry. Never publish that stale header.
                        std::memset(record,0,std::min<std::size_t>(4,stride));
                        continue;
                    }
                    ++result.report.indexed;
                    std::uint32_t valid=0;
                    if(readable[i]&&stride>=sizeof(valid))std::memcpy(&valid,record,sizeof(valid));
                    if(valid&&checksum(record,std::size_t(stride))==index[first+i])++result.restored;
                    else{
                        std::memset(record,0,std::min<std::size_t>(sizeof(valid),std::size_t(stride)));
                        ++result.report.rejected;
                    }
                }
                result.report.integrity_ms+=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-integrity_start).count();
            }
            return result;
        };
        std::vector<std::future<Result>> jobs;
        jobs.reserve(workers);
        for(unsigned i=0;i<workers;++i)jobs.emplace_back(std::async(std::launch::async,restore));
        std::uint64_t restored=0;
        for(auto& job:jobs){
            const auto result=job.get();restored+=result.restored;
            if(report){
                report->indexed+=result.report.indexed;
                report->rejected+=result.report.rejected;
                report->unreadable_index_words+=result.report.unreadable_index_words;
                report->read_calls+=result.report.read_calls;
                report->payload_read_bytes+=result.report.payload_read_bytes;
                report->read_ms+=result.report.read_ms;
                report->integrity_ms+=result.report.integrity_ms;
            }
        }
        std::cout<<"rax_operation_restore_pipeline=yes workers="<<workers
            <<" block_records="<<block<<" block_bytes="<<block*stride
            <<" checksum_workers="<<workers<<" independent_readers="<<independent.load()
            <<" io_serialized="<<(independent.load()==workers?"no":independent.load()?"fallback_only":"yes")
            <<" restore_budget_bytes="<<budget<<" bounded_working_set="<<(bounded?"yes":"no")<<std::endl;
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

// Read legacy profile payloads without opening them for writing or
// trusting their operation/KV sections. Geometry alone is an advisory
// match, not a proof of model identity; callers must never import results.
inline bool has_routing_heat(const Bytes& data){
    return std::any_of(data.begin(),data.end(),[](auto b){return b!=0;});
}
inline Bytes legacy_routing_profile(const fs::path& path,std::uint64_t source_bytes,std::size_t profile_bytes){
    if(!profile_bytes||profile_bytes>IndexedArchive::max_payload)return {};
    std::ifstream file(path,std::ios::binary);
    if(!file)return {};
    auto read=[&](std::uint64_t offset,void* dst,std::size_t bytes){
        if(offset>std::uint64_t(INT64_MAX)||bytes>std::uint64_t(INT64_MAX)-offset)return false;
        file.clear();file.seekg(std::streamoff(offset));file.read(static_cast<char*>(dst),std::streamsize(bytes));return bool(file);
    };
    IndexedArchive::Header h{};
    if(!read(0,h.data(),sizeof(h))||h[0]!=IndexedArchive::magic||h[1]!=1||
        h[22]!=checksum(h.data(),sizeof(h)-8)||h[13]!=source_bytes||h[5]!=profile_bytes||
        h[6]!=IndexedArchive::header_bytes||h[8]<h[7]||h[9]<=h[8]||h[10]<=h[9]||h[12]<h[10])return {};
    Bytes best;std::uint64_t generation=0;
    for(unsigned i=0;i<2;++i){
        const auto off=h[8+i],end=h[9+i];
        IndexedArchive::Entry e{};
        if(end<off||end-off<sizeof(e)||profile_bytes>end-off-sizeof(e)||
            !read(off,e.data(),sizeof(e))||e[0]!=IndexedArchive::profile_magic||
            e[1]<=generation||e[3]!=profile_bytes||e[5]!=checksum(e.data(),sizeof(e)-8))continue;
        Bytes data(profile_bytes);
        if(read(off+sizeof(e),data.data(),data.size())&&checksum(data.data(),data.size())==e[4]&&has_routing_heat(data)){
            generation=e[1];best=std::move(data);
        }
    }
    return best;
}
struct LegacyRouting {fs::path path;Bytes data;};
inline LegacyRouting recover_legacy_routing(const fs::path& root,std::uint64_t source_bytes,
        std::size_t profile_bytes,const char* explicit_path=nullptr){
    if(explicit_path&&*explicit_path){
        fs::path path(explicit_path);
        return {path,legacy_routing_profile(path,source_bytes,profile_bytes)};
    }
    LegacyRouting result;fs::file_time_type newest{};
    std::error_code ec;
    for(fs::recursive_directory_iterator i(root,fs::directory_options::skip_permission_denied,ec),end;!ec&&i!=end;i.increment(ec)){
        if(i->path().filename()=="routing-v2"&&i->is_directory(ec)){i.disable_recursion_pending();continue;}
        if(i->path().filename()!="model.rax")continue;
        std::error_code probe;
        if(!i->is_regular_file(probe)||probe)continue;
        const auto time=fs::last_write_time(i->path(),probe);
        if(probe||(!result.data.empty()&&time<=newest))continue;
        auto data=legacy_routing_profile(i->path(),source_bytes,profile_bytes);
        if(!data.empty()){newest=time;result={i->path(),std::move(data)};}
    }
    return result;
}

// Legacy operation records are numerical candidates, not trusted
// results. This reader NEVER writes an old archive or returns a hit.
// The caller must independently execute and compare every candidate
// against the current model's immutable projection before publication.
class LegacyOperations {
    std::ifstream file_;
    IndexedArchive::Header h_{};
    std::uint64_t available_=0;
    bool valid_=false;
    bool read(std::uint64_t offset,void* dst,std::size_t bytes){
        if(offset>std::uint64_t(INT64_MAX)||bytes>std::uint64_t(INT64_MAX)-offset)return false;
        file_.clear();file_.seekg(std::streamoff(offset));file_.read(static_cast<char*>(dst),std::streamsize(bytes));return bool(file_);
    }
public:
    LegacyOperations(const fs::path& path,std::uint64_t source_bytes,std::uint64_t records,std::uint64_t stride):
        file_(path,std::ios::binary){
        if(!file_||!records||stride<4||stride>IndexedArchive::max_payload||
            !read(0,h_.data(),sizeof(h_))||h_[0]!=IndexedArchive::magic||h_[1]!=1||
            h_[22]!=checksum(h_.data(),sizeof(h_)-8)||h_[13]!=source_bytes||
            h_[2]!=records||h_[3]!=stride||h_[6]!=IndexedArchive::header_bytes||
            h_[7]<h_[6]||records>(h_[7]-h_[6])/8||h_[8]<h_[7]||
            records>(h_[8]-h_[7])/stride||h_[8]>h_[12])return;
        file_.clear();file_.seekg(0,std::ios::end);const auto end=file_.tellg();
        if(end<0)return;
        const auto bytes=std::uint64_t(end);
        available_=std::min(records,bytes>h_[6]?(bytes-h_[6])/8:0);
        valid_=true;
    }
    explicit operator bool()const noexcept{return valid_&&available_!=0;}
    // Bounded, read-only samples of a single projection. Use the same
    // archive header and payload checks as legacy numerical recovery.
    struct SampleReport {std::uint64_t indexed=0,valid=0,rejected=0;};
    // Count index entries without reading any operation payload.
    // Indexed does not imply checksum-valid or numerically qualified.
    struct IndexReport {std::uint64_t indexed=0,readable=0;};
    IndexReport inventory(std::uint64_t first,std::uint64_t count){
        IndexReport out;
        if(!*this||first>=available_)return out;
        const auto end=first+std::min(count,available_-first);
        std::array<std::uint64_t,4096> index{};
        for(auto at=first;at<end;){
            const auto n=std::min<std::uint64_t>(index.size(),end-at);
            if(!read(h_[6]+at*8,index.data(),std::size_t(n)*8))break;
            out.readable+=n;
            for(std::uint64_t j=0;j<n;++j)out.indexed+=index[j]!=0;
            at+=n;
        }
        return out;
    }
    template<class F> SampleReport sample(std::uint64_t first,std::uint64_t count,unsigned limit,F&& visit){
        SampleReport report;
        if(!*this||first>=available_||!limit)return report;
        const auto end=first+std::min(count,available_-first);
        std::array<std::uint64_t,4096> index{};
        Bytes data(std::size_t(h_[3]),0);
        for(auto at=first;at<end&&report.indexed<limit;){
            const auto n=std::min<std::uint64_t>(index.size(),end-at);
            if(!read(h_[6]+at*8,index.data(),std::size_t(n)*8))break;
            for(std::uint64_t i=0;i<n&&report.indexed<limit;++i)if(index[i]){
                ++report.indexed;
                if(!read(h_[7]+(at+i)*h_[3],data.data(),data.size())||
                    checksum(data.data(),data.size())!=index[i]){++report.rejected;continue;}
                std::uint32_t fp=0;std::memcpy(&fp,data.data(),4);
                if(!fp){++report.rejected;continue;}
                ++report.valid;visit(at+i,data);
            }
            at+=n;
        }
        return report;
    }
    // Read one real KV payload from the current committed bank without
    // opening the production archive for writes or loading model state.
    struct KvSample {Bytes data;std::uint64_t indexed=0,rejected=0,oversize=0;bool bank_valid=false;};
    KvSample sample_kv(std::size_t limit){
        KvSample out;
        if(!*this||!h_[4]||!limit||h_[4]>UINT64_MAX-sizeof(IndexedArchive::Bank))return out;
        const auto cap=h_[4]+sizeof(IndexedArchive::Bank);
        if(h_[10]<h_[8]||h_[11]<h_[10]||h_[12]<h_[11]||
            cap>h_[11]-h_[10]||cap>h_[12]-h_[11]||h_[12]>std::uint64_t(INT64_MAX))return out;
        IndexedArchive::Bank best{};unsigned bank=0;
        for(unsigned b=0;b<2;++b){
            IndexedArchive::Bank value{};
            if(read(h_[10+b],value.data(),sizeof(value))&&value[0]==IndexedArchive::bank_magic&&
                value[1]>best[1]&&value[2]==checksum(value.data(),sizeof(value)-8)){best=value;bank=b;}
        }
        if(!best[1])return out;
        out.bank_valid=true;
        std::uint64_t offset=sizeof(best);
        while(offset<=cap&&cap-offset>=sizeof(IndexedArchive::Entry)){
            IndexedArchive::Entry e{};const auto at=h_[10+bank]+offset;
            if(!read(at,e.data(),sizeof(e))||e[0]!=IndexedArchive::kv_magic||e[1]!=best[1])break;
            if(e[5]!=checksum(e.data(),sizeof(e)-8)||!e[3]||e[3]>IndexedArchive::max_payload||
                e[3]>cap-offset-sizeof(e)){++out.rejected;break;}
            ++out.indexed;
            if(e[3]>limit)++out.oversize;
            else if(out.data.empty()){
                Bytes data(std::size_t(e[3]),0);
                if(read(at+sizeof(e),data.data(),data.size())&&checksum(data.data(),data.size())==e[4]){
                    std::uint64_t count=0,n=0;
                    if(data.size()>=16){std::memcpy(&count,data.data(),8);std::memcpy(&n,data.data()+8,8);}
                    if(data.size()>=16&&count&&count<=(data.size()-16)/4&&n&&n==data.size()-16-count*4&&
                        checksum(data.data()+16,std::size_t(count)*4)==e[2])out.data=std::move(data);
                    else ++out.rejected;
                }else ++out.rejected;
            }
            offset+=sizeof(e)+e[3];
        }
        return out;
    }
    template<class F> std::uint64_t visit(F&& validate){
        if(!*this)return 0;
        std::array<std::uint64_t,4096> index{};
        Bytes data(std::size_t(h_[3]),0);std::uint64_t accepted=0;
        for(std::uint64_t first=0;first<available_;){
            const auto n=std::min<std::uint64_t>(index.size(),available_-first);
            if(!read(h_[6]+first*8,index.data(),std::size_t(n)*8))break;
            for(std::uint64_t i=0;i<n;++i)if(index[i]&&
                read(h_[7]+(first+i)*h_[3],data.data(),data.size())&&
                checksum(data.data(),data.size())==index[i]){
                std::uint32_t valid=0;std::memcpy(&valid,data.data(),4);
                if(valid&&validate(first+i,data))++accepted;
            }
            first+=n;
        }
        return accepted;
    }
};
inline std::vector<fs::path> legacy_operation_archives(const fs::path& current,
        std::uint64_t source_bytes,std::uint64_t records,std::uint64_t stride){
    // v1/<identity>/model.rax or v1/<identity>/slots-N/model.rax.
    // Prefer the older, proven prefix archives over the recent scan-
    // polluted caches. Every record still requires numerical validation.
    auto root=current.parent_path();
    if(root.filename().string().rfind("slots-",0)==0)root=root.parent_path();
    root=root.parent_path();
    std::vector<std::pair<fs::file_time_type,fs::path>> paths;
    std::error_code ec;
    for(fs::recursive_directory_iterator i(root,fs::directory_options::skip_permission_denied,ec),end;!ec&&i!=end;i.increment(ec)){
        if(i->path().filename()=="routing-v2"&&i->is_directory(ec)){i.disable_recursion_pending();continue;}
        if(i->path()==current||i->path().filename()!="model.rax")continue;
        std::error_code probe;if(!i->is_regular_file(probe)||probe)continue;
        LegacyOperations candidate(i->path(),source_bytes,records,stride);
        if(!candidate)continue;
        const auto time=fs::last_write_time(i->path(),probe);
        if(!probe)paths.emplace_back(time,i->path());
    }
    std::sort(paths.begin(),paths.end());
    std::vector<fs::path> result;for(auto& p:paths)result.push_back(std::move(p.second));return result;
}

// Stable owner for an exact operation table. The locator is not the
// numerical identity: it pins the already validated archive identity and
// slot geometry so runtime sizing/placement changes cannot fork the table.
// ArchiveFile supplies an exclusive cross-process lock for its lifetime.
struct OperationOwnerRef {
    std::string identity;
    unsigned slots=0;
    std::string compatibility; // legacy field; current writers store a structural schema ID
    explicit operator bool()const noexcept{return slots!=0;}
};
inline bool valid_operation_identity(std::string_view id){
    return id.size()==64&&std::all_of(id.begin(),id.end(),[](char c){
        return (c>='0'&&c<='9')||(c>='a'&&c<='f');
    });
}
inline fs::path operation_archive_path(const fs::path& root,const OperationOwnerRef& ref){
    if(!ref||!valid_operation_identity(ref.identity))throw std::invalid_argument("RAX operation owner reference");
    const auto family=root/ref.identity;
    const auto nested=family/("slots-"+std::to_string(ref.slots))/"model.rax";
    // Older builds wrote the same v1 archive directly under the identity.
    // Never relocate or rewrite it. Store still checks the complete header.
    const auto flat=family/"model.rax";
    if(!fs::exists(nested)&&fs::is_regular_file(flat))return flat;
    return nested;
}
class OperationOwner {
    static constexpr std::uint64_t magic=0x32524e574f584152ull;
    using Record=std::array<std::uint64_t,19>;
    ArchiveFile file_;
    static std::uint64_t seal(const Record& record){return checksum(record.data(),sizeof(record)-8);}
public:
    explicit OperationOwner(const fs::path& path):file_(path){}
    OperationOwnerRef read(){
        if(!file_.size())return {};
        Record record{};
        if(file_.size()!=sizeof(record)||!file_.read(0,record.data(),sizeof(record))||
            record[0]!=magic||!record[1]||record[1]>UINT32_MAX||record[18]!=seal(record))
            throw std::runtime_error("invalid RAX operation owner; refusing to fork cache");
        std::string id(reinterpret_cast<const char*>(record.data()+2),64);
        std::string compatibility(reinterpret_cast<const char*>(record.data()+10),64);
        if(!valid_operation_identity(id)||!valid_operation_identity(compatibility))
            throw std::runtime_error("invalid RAX operation owner identity");
        return {id,unsigned(record[1]),compatibility};
    }
    void pin(const OperationOwnerRef& ref,bool replace=false){
        if(!ref||!valid_operation_identity(ref.identity)||!valid_operation_identity(ref.compatibility))
            throw std::invalid_argument("RAX operation owner pin");
        if(const auto old=read();old){
            if(old.identity==ref.identity&&old.slots==ref.slots){
                if(old.compatibility==ref.compatibility)return;
                // Same archive and capacity: metadata-only upgrade.
                // The caller opens the archive before updating the pin.
            }else if(!replace)
                throw std::runtime_error("RAX operation owner already pinned; refusing to fork cache");
        }
        Record record{};record[0]=magic;record[1]=ref.slots;
        std::memcpy(record.data()+2,ref.identity.data(),64);
        std::memcpy(record.data()+10,ref.compatibility.data(),64);record[18]=seal(record);
        file_.write(0,record.data(),sizeof(record));file_.flush();
    }
};
// Choose the richest existing compatible capacity sibling, not the
// newest file (which might only contain a header or a handful of records).
// Never treat matching byte length alone as a compatible model identity.
inline OperationOwnerRef find_operation_owner(const fs::path& root,std::string_view id,
        unsigned preferred,std::uint64_t source_bytes,std::size_t projections,std::size_t stride,
        std::uint64_t profile_bytes){
    if(!valid_operation_identity(id)||!projections||!stride)return {};
    OperationOwnerRef best;std::uint64_t best_indexed=0;
    std::error_code ec;
    const auto family=root/std::string(id);
    if(!fs::exists(family,ec)){if(ec)throw std::system_error(ec,"RAX operation family");return {};}
    for(fs::directory_iterator it(family,ec),end;!ec&&it!=end;it.increment(ec)){
        const auto name=it->path().filename().string();
        if(!name.starts_with("slots-"))continue;
        const auto suffix=name.substr(6);
        if(suffix.empty()||suffix.size()>10||!std::all_of(suffix.begin(),suffix.end(),[](char c){return c>='0'&&c<='9';}))continue;
        const auto n=std::stoull(suffix);
        if(!n||n>UINT32_MAX||n>UINT64_MAX/projections)continue;
        const auto path=it->path()/"model.rax";
        if(!fs::is_regular_file(path))continue;
        IndexedArchive::Header h{};
        std::ifstream file(path,std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(h.data()),sizeof(h))||h[0]!=IndexedArchive::magic||h[1]!=1||
            h[22]!=checksum(h.data(),sizeof(h)-8)||h[2]!=n*projections||h[3]!=stride||
            h[4]!=0||h[5]!=profile_bytes||h[13]!=source_bytes||
            std::string_view(reinterpret_cast<const char*>(h.data()+14),64)!=id)continue;
        LegacyOperations records(path,source_bytes,n*projections,stride);
        const auto indexed=records?records.inventory(0,n*projections).indexed:0;
        if(!best||indexed>best_indexed||(indexed==best_indexed&&n==preferred)){
            best={std::string(id),unsigned(n)};best_indexed=indexed;
        }
    }
    if(ec)throw std::system_error(ec,"enumerate RAX operation family");
    return best;
}

class Store {
    enum class Kind{operation,kv,profile};
    struct Job{Kind kind;std::uint64_t index;Bytes data;};
    static constexpr std::size_t queue_limit=IndexedArchive::max_payload;
    static constexpr std::size_t operation_queue_limit=256ull*1024*1024;
    fs::path path_;
    std::uint64_t records_,record_bytes_,kv_cap_,profile_cap_,restore_budget_;
    std::unique_ptr<IndexedArchive> archive_;
    std::mutex mutex_,archive_mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::size_t queued_=0,queue_budget_=queue_limit;
    bool stopping_=false;
    std::atomic<bool> failed_{false};
    std::atomic<std::uint64_t> op_submitted_{0},op_saved_{0},kv_saved_{0},profile_saved_{0},
        op_flushed_{0},kv_flushed_{0},profile_flushed_{0},archive_bytes_{0},flushes_{0},kv_index_entries_{0};
    // ArchiveFile has a shared Windows seek cursor. Serialize background
    // staging with the archive writer, never with inference itself.
    std::mutex archive_io_;
    std::uint64_t op_restored_=0,kv_restored_=0;
    IndexedArchive::RestoreReport op_restore_report_{};
    bool profile_restored_=false;
    std::thread worker_;
    void run()noexcept{
        const char* stage="idle";std::uint64_t index=0;std::size_t bytes=0;
        try{
            std::uint64_t dirty=0;
            auto last=std::chrono::steady_clock::now();
            auto flush=[&]{
                if(!dirty)return;
                stage="flush";std::lock_guard io(archive_io_);archive_->flush();archive_bytes_=archive_->size();
                op_flushed_=op_saved_.load();kv_flushed_=kv_saved_.load();profile_flushed_=profile_saved_.load();
                kv_index_entries_=archive_->kv_entries();++flushes_;dirty=0;last=std::chrono::steady_clock::now();cv_.notify_all();
            };
            for(;;){
                std::vector<Job> batch;
                std::size_t batch_bytes=0;
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait_for(lock,std::chrono::milliseconds(250),[&]{return stopping_||!jobs_.empty();});
                    if(jobs_.empty()){
                        const bool stop=stopping_;lock.unlock();flush();if(stop)break;continue;
                    }
                    // Don't cross profile/KV barriers. Keep outstanding
                    // bytes charged until the actual writes have completed.
                    const auto kind=jobs_.front().kind;
                    do{
                        batch_bytes+=jobs_.front().data.size();
                        batch.push_back(std::move(jobs_.front()));jobs_.pop_front();
                    }while(kind==Kind::operation&&!jobs_.empty()&&jobs_.front().kind==kind&&
                        batch.size()<128&&batch_bytes<8ull*1024*1024&&
                        jobs_.front().data.size()<=8ull*1024*1024-batch_bytes);
                }
<<<<<<< HEAD
                const auto& job=batch.front();
                index=job.index;bytes=batch_bytes;
                stage=job.kind==Kind::operation?"operation_batch":job.kind==Kind::kv?"kv":"profile";
                if(job.kind==Kind::operation){
                    std::vector<IndexedArchive::OperationWrite> writes;
                    writes.reserve(batch.size());
                    for(const auto& item:batch)writes.push_back({item.index,&item.data,0});
                    std::lock_guard lock(archive_mutex_);archive_->operations(writes);op_saved_+=batch.size();
                }else if(job.kind==Kind::kv){
                    // Numerical route profile must be durable before a KV
                    // checkpoint produced using that profile can be published.
                    if(profile_saved_.load()!=profile_flushed_.load())flush();
                    std::lock_guard lock(archive_mutex_);archive_->kv(job.index,job.data);++kv_saved_;
                }
                else{std::lock_guard lock(archive_mutex_);archive_->profile(job.data);++profile_saved_;}
                dirty+=batch_bytes;
                {std::lock_guard lock(mutex_);queued_-=batch_bytes;}
=======
                index=job.index;bytes=job.data.size();
                stage=job.kind==Kind::operation?"operation":job.kind==Kind::kv?"kv":"profile";
                if(job.kind==Kind::kv&&profile_saved_.load()!=profile_flushed_.load())flush();
                {
                    std::lock_guard io(archive_io_);
                    if(job.kind==Kind::operation){archive_->operation(job.index,job.data);++op_saved_;}
                    else if(job.kind==Kind::kv){archive_->kv(job.index,job.data);++kv_saved_;}
                    else{archive_->profile(job.data);++profile_saved_;}
                }
                dirty+=job.data.size();
                {std::lock_guard lock(mutex_);queued_-=job.data.size();}
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
                cv_.notify_all();
                // Preserve the existing durability interval and byte
                // threshold while avoiding per-record queue/seek overhead.
                if(dirty>=32ull*1024*1024||std::chrono::steady_clock::now()-last>=std::chrono::milliseconds(250))flush();
            }
        }catch(const std::exception& e){
            {std::lock_guard lock(mutex_);failed_=true;jobs_.clear();queued_=0;}
            cv_.notify_all();std::cerr<<"rax_persistent_cache_error=yes action=disable_writes stage="<<stage
                <<" index="<<index<<" bytes="<<bytes<<" reason="<<e.what()<<std::endl;
        }catch(...){
            {std::lock_guard lock(mutex_);failed_=true;jobs_.clear();queued_=0;}
            cv_.notify_all();std::cerr<<"rax_persistent_cache_error=yes action=disable_writes stage="<<stage<<" reason=unknown\n";
        }
    }
    bool submit_owned(Kind kind,std::uint64_t index,Bytes data,bool wait){
        const auto n=data.size();
        if(!n||n>queue_budget_)return false;
        std::unique_lock lock(mutex_);
        if(wait)cv_.wait(lock,[&]{return failed_||stopping_||n<=queue_budget_-queued_;});
        if(failed_||stopping_||n>queue_budget_-queued_)return false;
        jobs_.push_back({kind,index,std::move(data)});queued_+=n;
        lock.unlock();cv_.notify_one();return true;
    }
    bool submit(Kind kind,std::uint64_t index,const void* data,std::size_t n,bool wait){
        if(!n||n>queue_budget_)return false;
        std::unique_lock lock(mutex_);
        if(wait)cv_.wait(lock,[&]{return failed_||stopping_||n<=queue_budget_-queued_;});
        if(failed_||stopping_||n>queue_budget_-queued_)return false;
        Bytes owned(n);std::memcpy(owned.data(),data,n);
        jobs_.push_back({kind,index,std::move(owned)});queued_+=n;
        lock.unlock();cv_.notify_one();return true;
    }
public:
    Store(fs::path dir,std::uint64_t records,std::uint64_t record_bytes,std::uint64_t kv_cap,
          std::uint64_t profile_cap=queue_limit,std::string_view identity={},std::uint64_t source_bytes=0,
          const fs::path& explicit_archive={},std::size_t queue_budget=queue_limit,
          std::uint64_t restore_budget=UINT64_MAX):
        records_(records),record_bytes_(record_bytes),kv_cap_(kv_cap),profile_cap_(profile_cap),restore_budget_(restore_budget),
        queue_budget_(std::clamp<std::size_t>(queue_budget,32,records?operation_queue_limit:queue_limit)){
        const std::uint16_t endian_probe=1;
        if(*reinterpret_cast<const std::uint8_t*>(&endian_probe)!=1)
            throw std::runtime_error("RAX archive v1 requires little endian");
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
            <<" operation_records_saved="<<op_saved_.load()<<" operation_records_flushed="<<op_flushed_.load()
            <<" kv_saved="<<kv_saved_.load()<<" profile_saved="<<profile_saved_.load()
            <<" archive_bytes="<<archive_bytes_.load()<<std::endl;
    }
    Store(const Store&)=delete;Store& operator=(const Store&)=delete;
    // Initial restore or a new mapped epoch. No live producers may run
    // until this returns; finish prior epoch jobs before reading its table.
    void restore_operations(void* dst){
<<<<<<< HEAD
        {std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return failed_||queued_==0;});}
        std::lock_guard archive_lock(archive_mutex_);
        std::vector<std::uint32_t> heat;
        if(records_&&record_bytes_&&restore_budget_/record_bytes_<records_)read_operation_heat(heat);
        op_restored_=archive_->restore_operations(dst,&op_restore_report_,restore_budget_,heat.empty()?nullptr:&heat);
=======
        std::lock_guard io(archive_io_);
        op_restored_=archive_->restore_operations(dst,&op_restore_report_);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        std::cout<<"rax_persistent_operation_restore="<<(op_restored_?"restored":op_restore_report_.indexed?"rejected":"empty")
            <<" restored_records="<<op_restored_<<" indexed_records="<<op_restore_report_.indexed
            <<" deferred_cold_records="<<op_restore_report_.deferred
            <<" rejected_records="<<op_restore_report_.rejected
            <<" unreadable_index_words="<<op_restore_report_.unreadable_index_words
            <<" record_capacity="<<records_<<" record_bytes="<<record_bytes_
            <<" archive_bytes="<<archive_->size()
            <<" bulk_read_calls="<<op_restore_report_.read_calls<<" payload_read_bytes="<<op_restore_report_.payload_read_bytes
            <<" read_ms="<<op_restore_report_.read_ms<<" integrity_ms="<<op_restore_report_.integrity_ms
            <<" direct_to_pinned_ram=yes integrity_workers=4"<<std::endl;
    }
    bool has_operation_payload(){
        std::lock_guard io(archive_io_);
        return records_&&record_bytes_&&archive_->has_indexed_operations();
    }
    IndexedArchive::OperationBlock read_operation_block(std::uint64_t first,std::uint64_t count){
        std::lock_guard io(archive_io_);return archive_->read_operation_block(first,count);
    }
    // Only the decoder owner publishes these counters, after GPU metadata.
    void note_operation_block(const IndexedArchive::RestoreReport& report,std::uint64_t published){
        op_restored_+=published;op_restore_report_.indexed+=report.indexed;
        op_restore_report_.rejected+=report.rejected;
        op_restore_report_.unreadable_index_words+=report.unreadable_index_words;
    }
    // A small owner-local sidecar; not part of the numerical archive.
    // Only the existing record's fingerprint can carry its prior heat.
    // Missing/truncated data simply falls back to ordinary admission.
    void read_operation_heat(std::vector<std::uint32_t>& out)const noexcept{
        out.clear();
        try{
            if(!records_||records_>SIZE_MAX/8)return;
            auto path=path_;path+=".heat";
            std::ifstream f(path,std::ios::binary);
            std::array<std::uint64_t,2> header{};
            if(!f.read(reinterpret_cast<char*>(header.data()),sizeof(header))||
                header[0]!=0x3154414548584152ull||header[1]!=records_)return;
            std::vector<std::uint32_t> old(std::size_t(records_)*2);
            if(!f.read(reinterpret_cast<char*>(old.data()),std::streamsize(old.size()*4)))return;
            out.swap(old);
        }catch(...){}
    }
    void load_operation_heat(std::vector<std::uint32_t>& metadata)const noexcept{
        if(!records_||records_>SIZE_MAX/8||metadata.size()!=std::size_t(records_)*2)return;
        std::vector<std::uint32_t> old;read_operation_heat(old);
        if(old.size()!=metadata.size())return;
        const auto n=std::size_t(records_);
        for(std::size_t i=0;i<n;++i)
            if(metadata[n+i]&&metadata[n+i]==old[n+i])
                metadata[i]=old[i]&~0x40000000u;
    }
    void save_operation_heat(const std::vector<std::uint32_t>& metadata)const noexcept{
        try{
            if(!records_||records_>SIZE_MAX/8||metadata.size()!=std::size_t(records_)*2)return;
            auto path=path_;path+=".heat";
            // This advisory file is cheap and disposable. No fsync or
            // blocking archive writer drain at a request boundary.
            // A deferred disk slot can still have useful heat.
            auto merged=metadata;
            std::vector<std::uint32_t> old;read_operation_heat(old);
            if(old.size()==merged.size()){
                const auto n=std::size_t(records_);
                for(std::size_t i=0;i<n;++i)if(!merged[n+i]){
                    merged[i]=old[i]&~0x40000000u;merged[n+i]=old[n+i];
                }
            }
            std::ofstream f(path,std::ios::binary|std::ios::trunc);
            const std::array<std::uint64_t,2> header{0x3154414548584152ull,records_};
            f.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
            f.write(reinterpret_cast<const char*>(merged.data()),std::streamsize(merged.size()*4));
        }catch(...){}
    }
    const fs::path& archive_path()const noexcept{return path_;}
    const IndexedArchive::RestoreReport& operation_restore_report()const noexcept{return op_restore_report_;}
    template<class Visitor> void visit_operations(Visitor&& visitor){
        op_restored_=archive_->visit_operations(visitor);
    }
    bool operation(std::uint64_t index,const void* data,bool wait=false){
        if(index>=records_||!submit(Kind::operation,index,data,std::size_t(record_bytes_),wait))return false;
        ++op_submitted_;return true;
    }
    bool kv(const std::vector<std::int32_t>& tokens,const std::uint8_t* data,std::size_t n,bool wait=false){
        const auto payload_cap=std::min(queue_budget_,IndexedArchive::max_payload);
        if(!kv_cap_||tokens.empty()||!n||tokens.size()>UINT32_MAX||n>payload_cap-16||
            tokens.size()>(payload_cap-16-n)/4)return false;
        const std::uint64_t count=tokens.size(),size=n;
        Bytes packed(16+tokens.size()*4+n);
        if(packed.size()+sizeof(IndexedArchive::Entry)>kv_cap_)return false;
        std::memcpy(packed.data(),&count,8);std::memcpy(packed.data()+8,&size,8);
        std::memcpy(packed.data()+16,tokens.data(),tokens.size()*4);
        std::memcpy(packed.data()+16+tokens.size()*4,data,n);
        return submit_owned(Kind::kv,checksum(tokens.data(),tokens.size()*4),std::move(packed),wait);
    }
    template<class F> void restore_kv(std::size_t capacity,unsigned vocab,F&& load){
        if(!kv_cap_)return;
        std::lock_guard io(archive_io_);
        archive_->visit_kv([&](const Bytes& data){
            if(data.size()<16)return;
            std::uint64_t count=0,n=0;std::memcpy(&count,data.data(),8);std::memcpy(&n,data.data()+8,8);
            if(!count||count>=capacity||count>(data.size()-16)/4||!n||n!=data.size()-16-count*4)return;
            std::vector<std::int32_t> tokens(std::size_t(count)+1);
            std::memcpy(tokens.data(),data.data()+16,std::size_t(count)*4);
            if(std::any_of(tokens.begin(),tokens.end(),[&](auto t){return t<0||unsigned(t)>=vocab;}))return;
            if(load(tokens,std::size_t(count),data.data()+16+count*4,std::size_t(n)))++kv_restored_;
        });
    }
    bool profile(const Bytes& data,bool wait=false){
        return data.size()<=profile_cap_&&submit(Kind::profile,0,data.data(),data.size(),wait);
    }
    bool profile(Bytes&& data,bool wait=false){
        return data.size()<=profile_cap_&&submit_owned(Kind::profile,0,std::move(data),wait);
    }
    Bytes restore_profile(std::size_t limit){
        std::lock_guard io(archive_io_);return archive_->restore_profile(limit);
    }
    void mark_profile_restored(bool value){profile_restored_=value;}
    std::uint64_t op_restored()const{return op_restored_;}
    std::uint64_t kv_restored()const{return kv_restored_;}
    bool profile_restored()const{return profile_restored_;}
    std::uint64_t op_submitted()const{return op_submitted_.load();}
    std::uint64_t op_saved()const{return op_saved_.load();}
    std::uint64_t kv_saved()const{return kv_saved_.load();}
    std::uint64_t profile_saved()const{return profile_saved_.load();}
    std::uint64_t op_flushed()const{return op_flushed_.load();}
    std::uint64_t kv_flushed()const{return kv_flushed_.load();}
    std::uint64_t profile_flushed()const{return profile_flushed_.load();}
    bool wait_profile_flushed(uint64_t target){
        std::unique_lock lock(mutex_);
        while(!failed_&&profile_flushed_.load()<target)
            cv_.wait_for(lock,std::chrono::milliseconds(50));
        return !failed_;
    }
    std::uint64_t archive_bytes()const{return archive_bytes_.load();}
    std::uint64_t archive_bound()const{return archive_->bound();}
    bool packaged()const noexcept{return archive_->packaged();}
    std::uint64_t source_offset()const noexcept{return archive_->source_offset();}
    std::uint64_t flushes()const{return flushes_.load();}
    std::uint64_t kv_index_entries()const{return kv_index_entries_.load();}
    bool failed()const{return failed_.load();}
};
} // namespace roots::rax2::persist
