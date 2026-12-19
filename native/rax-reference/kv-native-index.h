#pragma once
#include "kv-live-cache.h"
#include "kv-mesh-fingerprint.h"
#include "../roots-llama/roots-kv-vmm.h"
#include <map>
#include <tuple>
#include <chrono>
namespace roots::rax2::kv::live_cache {
// Model-owned, retired native index. The temporary packed snapshots
// verify real bytes and positions; no fake immutable VRAM backing lease.
class NativeIndex {
    Service service_;
    using Key=std::tuple<std::uint64_t,std::uint64_t,unsigned,unsigned,unsigned>;
    struct Location {PageId id;std::string content;double priority;};
    std::map<Key,Location> current_;
    std::uint64_t pages_=0,rows_=0,rejected_=0,observations_=0;
    double priority_=0;
    static bool verify(const roots_kv_vmm_head_sample& s){
        namespace memo=roots::rax2::kv_mesh::memo;
        if(!s.owner||!s.group||!s.generation||s.end<=s.begin||s.end-s.begin>128||
            !s.count||s.count>s.end-s.begin||!s.width||s.width>512||!s.keys||!s.values||!s.positions)return false;
        memo::VectorWords content;content.word(0x4b565332u);
        content.word(s.width);content.word(0);content.word(s.head);content.word(s.begin);content.word(s.end);
        unsigned row=0;
        for(unsigned first=s.begin;first<s.end;first+=8){
            memo::VectorWords chunk;chunk.word(0x52434832u);
            const auto end=std::min(s.end,first+8);chunk.word(end-first);
            for(unsigned cell=first;cell<end;++cell){
                const unsigned offset=cell-s.begin;
                const bool visible=s.visible[offset/32]&(1u<<(offset%32));
                if(!visible){chunk.digest(memo::masked_row_fingerprint());continue;}
                if(row>=s.count)return false;
                memo::VectorWords hash;hash.word(0x524f5731u);hash.word(0);
                const auto* k=s.keys+std::size_t(row)*s.width;
                const auto* v=s.values+std::size_t(row)*s.width;
                for(unsigned i=0;i<s.width;i+=2){
                    unsigned x=k[i],y=v[i];
                    if(i+1<s.width){x|=unsigned(k[i+1])<<16;y|=unsigned(v[i+1])<<16;}
                    hash.word(x);hash.word(y);
                }
                ++row;chunk.digest(hash.finish());
            }
            content.digest(chunk.finish());
        }
        memo::Digest expected{};
        for(unsigned i=0;i<8;++i)expected.words[i]=s.digest[i];
        return row==s.count&&memo::fingerprint_equal(content.finish(),expected);
    }
    static double half(unsigned x){
        const unsigned exponent=(x>>10)&31,mantissa=x&1023;
        if(exponent==31)return mantissa?std::numeric_limits<double>::quiet_NaN():
            (x&32768?-index::infinity:index::infinity);
        double result=exponent?std::ldexp(double(1024+mantissa),int(exponent)-25):std::ldexp(double(mantissa),-24);
        return x&32768?-result:result;
    }
    void observe(const roots_kv_vmm_head_sample& s){
        if(!verify(s)){++rejected_;return;}
        std::vector<double> k(std::size_t(s.count)*s.width),v(k.size());
        for(std::size_t i=0;i<k.size();++i){k[i]=half(s.keys[i]);v[i]=half(s.values[i]);}
        const auto page=(s.group<<32)|s.begin;
        PageDescriptor p{{s.owner,page,s.generation,s.layer,s.head,s.head},s.count,s.width,s.width,
            Encoding::f16,Encoding::f16,true,
            {reinterpret_cast<std::uintptr_t>(s.keys),k.size()*sizeof(std::uint16_t)},
            {reinterpret_cast<std::uintptr_t>(s.values),v.size()*sizeof(std::uint16_t)}};
        try{
            auto bound=service_.bind(p,s.positions,k.data(),v.data());
            // Actual post-merge attention mass, measured on the device.
            // Transfer cost is the amortized retirement snapshot cost,
            // not an invented GPU compute latency. Coactivation is the
            // preceding observed segment in the same head/query.
            PageId predecessor{};
            const Key key{s.owner,s.group,s.layer,s.head,s.begin};
            auto before=current_.lower_bound(key);
            if(before!=current_.begin()){
                --before;
                if(std::get<0>(before->first)==s.owner&&std::get<1>(before->first)==s.group&&
                    std::get<2>(before->first)==s.layer&&std::get<3>(before->first)==s.head)
                    predecessor=before->second.id;
            }
            arc::ActivityTrace trace{p.id,predecessor,1,s.digest[0],0,s.mass,s.retrieval_us};
            if(service_.arc.observe(bound,p.id,trace,4096)){
                ++observations_;
                const auto priority=service_.arc.priority(bound,p.id,4096);
                priority_=std::max(priority_,priority);
                current_[key]={p.id,bound.indexed.content,priority};
            }else current_[key]={p.id,bound.indexed.content,0};
            ++pages_;rows_+=s.count;
        }catch(const std::invalid_argument&){++rejected_;}
    }
public:
    NativeIndex(const std::filesystem::path& root,const std::string& model):
        service_(root,index::PageIdentity{model,1,1},512,4096,1,16384){}
    void collect(const roots_kv_vmm_owner* owner){
        // The next request can mutate every row. Retire all previous
        // bindings rather than retain a dangling snapshot pointer.
        current_.clear();pages_=rows_=rejected_=observations_=0;priority_=0;
        roots_kv_vmm_visit_head_samples(owner,this,[](void* u,const roots_kv_vmm_head_sample& s){
            static_cast<NativeIndex*>(u)->observe(s);
        });
        service_.checkpoint(512);
    }
    std::uint64_t pages()const{return pages_;}
    std::uint64_t rows()const{return rows_;}
    std::uint64_t rejected()const{return rejected_;}
    std::uint64_t observations()const{return observations_;}
    std::uint64_t index_hits()const{return service_.index_hits();}
    std::uint64_t restored()const{return service_.index_restored();}
    std::uint64_t arc_restored()const{return service_.arc.restored();}
    double priority()const{return priority_;}
    bool healthy()const{return service_.healthy();}
};
}
