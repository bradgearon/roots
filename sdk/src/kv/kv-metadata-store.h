#pragma once
// Retired-boundary metadata persistence. The live VMM owner is still the
// only authority for addresses, page generations and lifetime leases.
#include "kv-attention-index.h"
#include "kv-activity.h"
#include "../storage/persistent-memo.h"
#include <array>
#include <bit>
#include <map>
#include <limits>

namespace roots::rax2::kv {
using DurablePageKey=std::array<std::uint8_t,32>;
// Caller computes SHA-256 over model/content, layer/head, positions,
// encoding and numerical policy. Never use a pointer or owner generation.
struct MetadataRecord {
    std::uint32_t tokens=0,key_dims=0,value_dims=0;
    std::vector<double> low,high;
    double value_norm=0,mass=0,coactivation=0,retrieval_cost_us=0;
    std::uint64_t observations=0;
};
class MetadataStore {
    using Bytes=persist::Bytes;
    static constexpr std::uint64_t magic=0x314154454d564b52ull;
    static constexpr std::size_t header_bytes=12, fixed_bytes=84;
    std::size_t cap_,used_=header_bytes;
    std::map<DurablePageKey,MetadataRecord> records_;
    bool dirty_=false;
    persist::Store archive_;
    static std::size_t capacity(std::size_t n){
        if(n<header_bytes||n>persist::IndexedArchive::max_payload)throw std::invalid_argument("KV metadata budget");
        return n;
    }
    static std::string checked_identity(const std::string& s){
        if(s.size()!=64||!std::all_of(s.begin(),s.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}))
            throw std::invalid_argument("KV metadata identity required");
        return s;
    }
    static bool valid_key(const DurablePageKey& k){
        return std::any_of(k.begin(),k.end(),[](auto x){return x!=0;});
    }
    static bool valid(const MetadataRecord& r){
        if(!r.tokens||!r.key_dims||!r.value_dims||r.low.size()!=r.key_dims||r.high.size()!=r.key_dims||
            !std::isfinite(r.value_norm)||r.value_norm<0||!std::isfinite(r.mass)||r.mass<0||r.mass>1||
            !std::isfinite(r.coactivation)||r.coactivation<0||r.coactivation>1||
            !std::isfinite(r.retrieval_cost_us)||r.retrieval_cost_us<0)return false;
        for(std::size_t i=0;i<r.low.size();++i)
            if(!std::isfinite(r.low[i])||!std::isfinite(r.high[i])||r.low[i]>r.high[i])return false;
        return true;
    }
    static std::size_t bytes(const MetadataRecord& r){return fixed_bytes+16ull*r.key_dims;}
    static void put(Bytes& b,std::uint64_t x,unsigned n){
        for(unsigned i=0;i<n;++i)b.push_back(std::uint8_t(x>>(8*i)));
    }
    static void put_double(Bytes& b,double v){put(b,std::bit_cast<std::uint64_t>(v),8);}
    struct Reader {
        const Bytes& b;std::size_t at=0;
        std::uint64_t take(unsigned n){
            if(n>b.size()-at)throw std::runtime_error("truncated KV metadata");
            std::uint64_t v=0;for(unsigned i=0;i<n;++i)v|=std::uint64_t(b[at++])<<(8*i);return v;
        }
        double number(){return std::bit_cast<double>(take(8));}
    };
    Bytes encode() const {
        Bytes b;b.reserve(used_);put(b,magic,8);put(b,records_.size(),4);
        for(const auto& [key,r]:records_){
            b.insert(b.end(),key.begin(),key.end());
            put(b,r.tokens,4);put(b,r.key_dims,4);put(b,r.value_dims,4);
            put_double(b,r.value_norm);put_double(b,r.mass);put_double(b,r.coactivation);
            put_double(b,r.retrieval_cost_us);put(b,r.observations,8);
            for(auto v:r.low)put_double(b,v);
            for(auto v:r.high)put_double(b,v);
        }
        if(b.size()!=used_)throw std::logic_error("KV metadata size accounting");
        return b;
    }
    void restore(const Bytes& b){
        if(b.empty())return;
        Reader in{b};if(in.take(8)!=magic)throw std::runtime_error("KV metadata schema");
        const auto count=in.take(4);
        if(count>(b.size()-header_bytes)/fixed_bytes)throw std::runtime_error("KV metadata count");
        for(std::uint64_t i=0;i<count;++i){
            DurablePageKey key{};for(auto& v:key)v=std::uint8_t(in.take(1));
            MetadataRecord r;r.tokens=std::uint32_t(in.take(4));r.key_dims=std::uint32_t(in.take(4));r.value_dims=std::uint32_t(in.take(4));
            r.value_norm=in.number();r.mass=in.number();r.coactivation=in.number();r.retrieval_cost_us=in.number();r.observations=in.take(8);
            if(r.key_dims>(b.size()-in.at)/16)throw std::runtime_error("KV metadata extent");
            r.low.resize(r.key_dims);r.high.resize(r.key_dims);
            for(auto& v:r.low)v=in.number();for(auto& v:r.high)v=in.number();
            if(!valid_key(key)||!valid(r)||bytes(r)>cap_-used_||records_.count(key))
                throw std::runtime_error("invalid KV metadata record");
            used_+=bytes(r);records_.emplace(key,std::move(r));
        }
        if(in.at!=b.size()||used_!=b.size())throw std::runtime_error("KV metadata trailing bytes");
    }
    static bool geometry(const MetadataRecord& r,const PageDescriptor& p){
        return p.sealed&&p.id.valid()&&p.tokens==r.tokens&&p.key_dims==r.key_dims&&p.value_dims==r.value_dims;
    }
public:
    // Dedicated profile within the existing indexed archive machinery.
    // identity is the full model/numerical identity (64 lowercase hex chars).
    MetadataStore(const std::filesystem::path& root,const std::string& identity,std::size_t cap):
        cap_(capacity(cap)),archive_(root/"kv-metadata-v1"/checked_identity(identity),0,0,0,cap_,identity){
        restore(archive_.restore_profile(cap_));
    }
    bool remember(const DurablePageKey& key,const PageDescriptor& p,const index::Bounds& bounds,
                  const arc::Sensitization& heat,std::uint64_t now,double half_life){
        if(!valid_key(key)||!p.sealed||!p.id.valid()||bounds.id!=p.id||heat.page!=p.id||
           bounds.tokens!=p.tokens||now<heat.tick||!std::isfinite(half_life)||half_life<=0)return false;
        const auto decay=std::exp2(-double(now-heat.tick)/half_life);
        MetadataRecord r{p.tokens,p.key_dims,p.value_dims,bounds.low,bounds.high,bounds.value_norm,
            decay*heat.mass,decay*heat.coactivation,decay*heat.retrieval_cost_us,heat.observations};
        if(!valid(r))return false;
        const auto it=records_.find(key);
        const auto old=it==records_.end()?0:bytes(it->second);
        if(bytes(r)>cap_-(used_-old))return false; // caller can retire a cold record
        const auto size=bytes(r);
        records_.insert_or_assign(key,std::move(r));used_=used_-old+size;dirty_=true;return true;
    }
    bool erase(const DurablePageKey& key){
        auto it=records_.find(key);if(it==records_.end())return false;
        used_-=bytes(it->second);records_.erase(it);dirty_=true;return true;
    }
    // The caller must attest the durable key from the actual sealed contents.
    // Persisted numerical bounds are hints, never authority to omit pages.
    const MetadataRecord* find(const DurablePageKey& key,const PageDescriptor& p) const {
        auto it=records_.find(key);
        return it!=records_.end()&&geometry(it->second,p)?&it->second:nullptr;
    }
    bool restore_activity(const DurablePageKey& key,const PageDescriptor& p,std::uint64_t now,
                          arc::Sensitization& out) const {
        const auto* r=find(key,p);if(!r||out.page!=p.id)return false;
        // Rebase monotonic clocks; elapsed downtime is not inferred.
        out.tick=now;out.observations=r->observations;out.mass=r->mass;
        out.coactivation=r->coactivation;out.retrieval_cost_us=r->retrieval_cost_us;return true;
    }
    bool matches_live_bounds(const DurablePageKey& key,const PageDescriptor& p,const index::Bounds& b) const {
        const auto* r=find(key,p);
        return r&&b.id==p.id&&b.tokens==p.tokens&&r->low==b.low&&r->high==b.high&&r->value_norm==b.value_norm;
    }
    // Call only on a retired request or owner maintenance thread; no disk
    // work or waiting for queue capacity on decode. Backpressure retains dirty.
    bool checkpoint(){
        if(archive_.failed())return false;
        if(!dirty_)return true;
        if(!archive_.profile(encode(),false))return false;
        dirty_=false;return true;
    }
    std::size_t size()const noexcept{return records_.size();}
    std::size_t used_bytes()const noexcept{return used_;}
};
}
