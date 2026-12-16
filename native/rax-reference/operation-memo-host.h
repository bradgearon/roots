#pragma once
// Variable-sized, lazy host counterpart to the shared desktop generic
// operation memo. Exact immutable tensor/operation identity and every
// activation bit must match. A sampled fingerprint is only an index.
#include "operation-memo-layout.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <limits>
#ifdef __linux__
#include "operation-memo-disk.h"
#endif
namespace roots::rax2::operation_memo {
using Key=std::array<uint64_t,6>; // tensor ordinal, row byte offset, type, rows, cols, tokens
class HostMemo {
    struct Record{Key key;uint64_t hash;std::vector<unsigned char> bits;};
    using List=std::list<Record>;
    List records_;
    std::unordered_multimap<uint64_t,List::iterator> index_;
    size_t limit_=0,used_=0;
    uint64_t lookups_=0,hits_=0,evictions_=0,revision_=0,disk_hits_=0;
#ifdef __linux__
    std::unique_ptr<AsyncDiskMemo> disk_;
    void disable_disk()noexcept{disk_.reset();std::clog<<"roots_rax_operation_disk=disabled reason=io_or_memory_failure"<<std::endl;}
#endif
    static constexpr size_t overhead=256,max_record=2*1024*1024;
    static bool geometry(const Key& k,size_t& nx,size_t& ny){
        if(!k[0]||!k[3]||!k[4]||!k[5]||k[3]>262144||k[4]>65536||k[5]>2048)return false;
        nx=size_t(k[4]*k[5]*4);ny=size_t(k[3]*k[5]*4);
        return nx<=max_record&&ny<=max_record-nx;
    }
    static uint64_t fingerprint_key(const Key& k,const unsigned char* input,size_t nx){
        uint64_t h=14695981039346656037ull;
        for(auto v:k){h^=v;h*=1099511628211ull;}
        for(unsigned i=0;i<8&&i<nx/4;++i){
            size_t at=i*(nx/4/8);uint32_t word;std::memcpy(&word,input+at*4,4);
            h^=mix(word,i);h*=1099511628211ull;
        }
        return h;
    }
    void evict(){
        auto it=std::prev(records_.end());auto [a,z]=index_.equal_range(it->hash);
        for(;a!=z;++a)if(a->second==it){index_.erase(a);break;}
        used_-=it->bits.capacity()+overhead;records_.erase(it);++evictions_;++revision_;
    }
public:
    void limit(size_t bytes){limit_=bytes;while(used_>limit_)evict();}
    size_t bytes()const{return used_;}
    size_t entries()const{return records_.size();}
    uint64_t revision()const{return revision_;}
    uint64_t lookups()const{return lookups_;}uint64_t hits()const{return hits_;}uint64_t evictions()const{return evictions_;}
    bool eligible(const Key& key,size_t nx,size_t ny)const{
        size_t a=0,b=0;return geometry(key,a,b)&&a==nx&&b==ny&&nx+ny+overhead<=limit_;
    }
    uint64_t disk_hits()const{return disk_hits_;}
    size_t disk_entries()const{
#ifdef __linux__
        return disk_?disk_->entries():0;
#else
        return 0;
#endif
    }
    uint64_t disk_capacity()const{
#ifdef __linux__
        return disk_&&disk_->healthy()?disk_->capacity():0;
#else
        return 0;
#endif
    }
#ifdef __linux__
    bool open_disk(const std::filesystem::path& path,uint64_t budget,bool restore,uint64_t route_seal,size_t queue_bytes=16*1024*1024)noexcept{
        try{disk_=std::make_unique<AsyncDiskMemo>(path,budget,restore,route_seal,queue_bytes);return true;}
        catch(...){disable_disk();return false;}
    }
#endif
    bool drain_disk()noexcept{
#ifdef __linux__
        if(disk_)try{return disk_->drain();}catch(...){disable_disk();}
#endif
        return false;
    }
    uint64_t disk_writer_stalls()const{
#ifdef __linux__
        return disk_?disk_->stalls():0;
#else
        return 0;
#endif
    }
    size_t disk_pending_bytes()const{
#ifdef __linux__
        return disk_?disk_->pending_bytes():0;
#else
        return 0;
#endif
    }
    uint64_t disk_pending_hits()const{
#ifdef __linux__
        return disk_?disk_->pending_hits():0;
#else
        return 0;
#endif
    }
    bool commit_disk(uint64_t route_seal)noexcept{
#ifdef __linux__
        if(disk_)try{disk_->commit(route_seal);return true;}catch(...){disable_disk();}
#endif
        return false;
    }
    bool find(const Key& key,const unsigned char* x,size_t nx,unsigned char* y,size_t ny){
        if(!eligible(key,nx,ny))return false;
        ++lookups_;const auto hash=fingerprint_key(key,x,nx);auto [a,z]=index_.equal_range(hash);
        for(;a!=z;++a){
            auto it=a->second;
            if(it->key!=key||std::memcmp(it->bits.data(),x,nx))continue;
            std::memcpy(y,it->bits.data()+nx,ny);
            records_.splice(records_.begin(),records_,it);++hits_;return true;
        }
        #ifdef __linux__
        if(disk_)try{
            if(disk_->find(hash,key,x,nx,y,ny)){
                ++hits_;++disk_hits_;remember(key,x,nx,y,ny);return true;
            }
        }catch(...){disable_disk();}
        #endif
        return false;
    }
private:
    bool remember(const Key& key,const unsigned char* x,size_t nx,const unsigned char* y,size_t ny){
        if(!eligible(key,nx,ny))return false;
        auto hash=fingerprint_key(key,x,nx);
        auto [a,z]=index_.equal_range(hash);
        for(;a!=z;++a)if(a->second->key==key&&!std::memcmp(a->second->bits.data(),x,nx)){
            records_.splice(records_.begin(),records_,a->second);return true;
        }
        const auto charge=nx+ny+overhead;
        while(used_>limit_-charge)evict();
        try{
            Record rec{key,hash,std::vector<unsigned char>(nx+ny)};
            if(rec.bits.capacity()+overhead>limit_-used_)return false;
            std::memcpy(rec.bits.data(),x,nx);std::memcpy(rec.bits.data()+nx,y,ny);
            records_.push_front(std::move(rec));
            try{index_.emplace(hash,records_.begin());}
            catch(...){records_.pop_front();throw;}
            used_+=records_.front().bits.capacity()+overhead;++revision_;return true;
        }catch(const std::bad_alloc&){return false;}
    }
public:
    bool save(const Key& key,const unsigned char* x,size_t nx,const unsigned char* y,size_t ny){
        if(!eligible(key,nx,ny))return false;
#ifdef __linux__
        if(disk_)try{disk_->save(fingerprint_key(key,x,nx),key,x,nx,y,ny);}
        catch(...){disable_disk();}
#endif
        return remember(key,x,nx,y,ny);
    }
    // Same model/profile identity is enforced by the enclosing RAX
    // IndexedArchive. Payloads contain neither device addresses nor text.
    void append_profile(std::vector<uint8_t>& out,size_t cap)const{
        const uint64_t magic=0x31504f584152ull; // RAXOP1
        if(cap<16)return;
        const auto start=out.size();
        out.reserve(start+std::min(cap,used_+16));out.resize(start+16);std::memcpy(out.data()+start,&magic,8);
        uint64_t count=0;
        for(const auto& r:records_){
            auto n=sizeof(Key)+r.bits.size();
            if(n>cap-(out.size()-start))break;
            auto at=out.size();out.resize(at+n);std::memcpy(out.data()+at,r.key.data(),sizeof(Key));
            std::memcpy(out.data()+at+sizeof(Key),r.bits.data(),r.bits.size());++count;
        }
        std::memcpy(out.data()+start+8,&count,8);
    }
    std::vector<uint8_t> profile(size_t cap)const{
        std::vector<uint8_t> out;append_profile(out,cap);return out;
    }
    size_t restore(const std::vector<uint8_t>& in,uint64_t tensors){
        if(in.size()<16)return 0;
        uint64_t magic=0,count=0;std::memcpy(&magic,in.data(),8);std::memcpy(&count,in.data()+8,8);
        if(magic!=0x31504f584152ull||count>(in.size()-16)/(sizeof(Key)+8))return 0;
        size_t at=16;
        struct RecordView{Key key;size_t at,nx,ny;};
        std::vector<RecordView> views;
        for(uint64_t i=0;i<count;++i){
            if(sizeof(Key)>in.size()-at)return 0;
            Key key;std::memcpy(key.data(),in.data()+at,sizeof(Key));at+=sizeof(Key);
            size_t nx=0,ny=0;
            if(key[0]>tensors||!geometry(key,nx,ny)||nx+ny>in.size()-at)return 0;
            views.push_back({key,at,nx,ny});at+=nx+ny;
        }
        if(at!=in.size())return 0;
        // Oldest first, so the hottest records survive a smaller budget.
        size_t restored=0;
        for(auto it=views.rbegin();it!=views.rend();++it)
            restored+=remember(it->key,in.data()+it->at,it->nx,in.data()+it->at+it->nx,it->ny);
        return restored;
    }
};
}
