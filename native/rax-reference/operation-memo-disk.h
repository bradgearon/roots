#pragma once
// Owner-local, bounded variable-record operation backing store for the
// mobile dense runtime. Only exact activation bits can produce a hit.
// This is a cache: interrupted/corrupt entries become misses, not results.
#ifdef __linux__
#include "persistent-memo.h"
#include <unordered_map>
#include <array>
#include <limits>
namespace roots::rax2::operation_memo {
class DiskMemo {
    using Key=std::array<uint64_t,6>;
    static constexpr uint64_t bank_magic=0x32424f584152ull,record_magic=0x324f50584152ull;
    static constexpr uint64_t bank_bytes=32ull*1024*1024;
    static constexpr size_t max_records=4096,max_payload=2*1024*1024;
    using BankHeader=std::array<uint64_t,8>; // magic, bank extent, banks, generation, used, count, route seal, header seal
    using Record=std::array<uint64_t,14>; // magic, generation, fingerprint, key[6], nx,ny,xhash,yhash,seal
    struct Bank{uint64_t generation=0,used=sizeof(BankHeader),count=0;bool dirty=false;};
    struct Ref{unsigned bank;uint64_t offset;Key key;uint64_t nx,ny,xhash,yhash;};
    persist::ArchiveFile file_;
    std::vector<Bank> banks_;
    std::unordered_multimap<uint64_t,Ref> index_;
    std::vector<uint8_t> scratch_;
    unsigned current_=0;
    uint64_t generation_=0,route_seal_=0;
    bool dirty_=false;
    template<class T> static uint64_t seal(const T& a){return persist::checksum(a.data(),sizeof(a)-8);}
    uint64_t base(unsigned b)const{return uint64_t(b)*bank_bytes;}
    void publish(unsigned b){
        auto& x=banks_[b];
        BankHeader h{bank_magic,bank_bytes,banks_.size(),x.generation,x.used,x.count,route_seal_,0};h.back()=seal(h);
        file_.write(base(b),h.data(),sizeof(h));
    }
    void erase_bank(unsigned b){
        for(auto i=index_.begin();i!=index_.end();)
            if(i->second.bank==b)i=index_.erase(i);else ++i;
    }
    void rotate(){
        if(generation_==UINT64_MAX)throw std::runtime_error("operation cache generation exhausted");
        if(generation_)current_=(current_+1)%banks_.size();
        erase_bank(current_);
        banks_[current_]={++generation_,sizeof(BankHeader),0,true};
        dirty_=true;
    }
    void scan(unsigned b){
        BankHeader h{};
        if(!file_.read(base(b),h.data(),sizeof(h))||h[0]!=bank_magic||h[1]!=bank_bytes||
           h[2]!=banks_.size()||!h[3]||h[4]<sizeof(h)||h[4]>bank_bytes||
           h[5]>max_records||h[6]!=route_seal_||h.back()!=seal(h))return;
        auto& bank=banks_[b];bank.generation=h[3];
        for(uint64_t i=0;i<h[5];++i){
            if(bank.used>h[4]||h[4]-bank.used<sizeof(Record))break;
            Record r{};const auto off=base(b)+bank.used;
            if(!file_.read(off,r.data(),sizeof(r))||r[0]!=record_magic||r[1]!=bank.generation||
               r.back()!=seal(r)||!r[9]||!r[10]||r[9]>max_payload||r[10]>max_payload-r[9]||
               r[9]+r[10]>h[4]-bank.used-sizeof(r))break;
            Key key{};std::copy_n(r.begin()+3,key.size(),key.begin());
            index_.emplace(r[2],Ref{b,off+sizeof(r),key,r[9],r[10],r[11],r[12]});
            bank.used+=sizeof(r)+r[9]+r[10];++bank.count;
        }
        if(bank.generation>generation_){generation_=bank.generation;current_=b;}
    }
public:
    DiskMemo(const std::filesystem::path& path,uint64_t budget,bool restore,uint64_t route_seal):file_(path),
        banks_(size_t(std::clamp<uint64_t>(budget/bank_bytes,1,32))),route_seal_(route_seal){
        // Cache identity and numerical route profile are checked by the
        // resident owner before this object is allowed to restore records.
        // Read headers even on reset, so a newly written generation never
        // aliases a previously committed one.
        if(restore)for(unsigned b=0;b<banks_.size();++b)scan(b);
        if(!restore||!generation_){
            index_.clear();for(auto& b:banks_)b={};
            // Invalidate all bank headers; the existing sparse file is
            // reused, and old payloads cannot be rediscovered.
            const BankHeader zero{};
            if(file_.size()){
                for(unsigned b=0;b<banks_.size();++b)file_.write(base(b),zero.data(),sizeof(zero));
                file_.flush();
            }
            current_=0;generation_=0;
        }
        if(!generation_)rotate();
    }
    uint64_t capacity()const{return banks_.size()*bank_bytes;}
    size_t entries()const{return index_.size();}
    bool find(uint64_t fingerprint,const Key& key,const unsigned char* x,size_t nx,unsigned char* y,size_t ny){
        auto [a,z]=index_.equal_range(fingerprint);
        for(;a!=z;++a){
            const auto& r=a->second;
            if(r.key!=key||r.nx!=nx||r.ny!=ny)continue;
            scratch_.resize(nx+ny);
            if(!file_.read(r.offset,scratch_.data(),scratch_.size())||
               persist::checksum(scratch_.data(),nx)!=r.xhash||
               std::memcmp(scratch_.data(),x,nx)||
               persist::checksum(scratch_.data()+nx,ny)!=r.yhash)continue;
            std::memcpy(y,scratch_.data()+nx,ny);return true;
        }
        return false;
    }
    void save(uint64_t fingerprint,const Key& key,const unsigned char* x,size_t nx,const unsigned char* y,size_t ny){
        if(!nx||!ny||nx>max_payload||ny>max_payload-nx)return;
        const auto required=sizeof(Record)+nx+ny;
        if(banks_[current_].count>=max_records||required>bank_bytes-banks_[current_].used)rotate();
        auto& b=banks_[current_];
        Record r{};r[0]=record_magic;r[1]=b.generation;r[2]=fingerprint;
        std::copy(key.begin(),key.end(),r.begin()+3);
        r[9]=nx;r[10]=ny;r[11]=persist::checksum(x,nx);r[12]=persist::checksum(y,ny);r.back()=seal(r);
        const auto off=base(current_)+b.used;
        file_.write(off+sizeof(r),x,nx);file_.write(off+sizeof(r)+nx,y,ny);
        file_.write(off,r.data(),sizeof(r));
        index_.emplace(fingerprint,Ref{current_,off+sizeof(r),key,nx,ny,r[11],r[12]});
        b.used+=required;++b.count;b.dirty=true;dirty_=true;
    }
    // Only call after the corresponding qualified numerical route profile
    // has been flushed. A crash before publication discards the tail.
    void commit(uint64_t route_seal){
        const bool changed=route_seal_!=route_seal;route_seal_=route_seal;
        if(!dirty_&&!changed)return;
        for(unsigned b=0;b<banks_.size();++b)if(banks_[b].generation&&(banks_[b].dirty||changed))publish(b);
        file_.flush();
        for(auto& b:banks_)b.dirty=false;
        dirty_=false;
    }
};
}
#endif
