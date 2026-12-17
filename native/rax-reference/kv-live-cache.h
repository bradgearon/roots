#pragma once
// Persistent recursive KV state and Arc activity on the existing RAX Store.
// Only sealed pages with a current owner-issued PageId may be bound.
// This service runs at seal/restore/retirement boundaries, not inside CUDA
// kernels. It does not allocate or copy a second KV payload pool.
#include "kv-index-archive.h"
#include "kv-activity.h"
#include <algorithm>
#include <limits>
#include <utility>
#include <map>
#include <tuple>
#include <mutex>

namespace roots::rax2::kv::live_cache {
namespace detail {
using Bytes=persist::Bytes;
inline void put(Bytes& b,std::size_t offset,std::uint64_t value){
    for(unsigned i=0;i<8;++i)b[offset+i]=std::uint8_t(value>>(8*i));
}
inline std::uint64_t get(const Bytes& b,std::size_t offset){
    std::uint64_t value=0;for(unsigned i=0;i<8;++i)value|=std::uint64_t(b[offset+i])<<(8*i);
    return value;
}
inline void real(Bytes& b,std::size_t off,double x){put(b,off,std::bit_cast<std::uint64_t>(x));}
inline double real(const Bytes& b,std::size_t off){return std::bit_cast<double>(get(b,off));}
inline std::string digest(const Bytes& b,std::size_t off){
    return std::string(reinterpret_cast<const char*>(b.data()+off),64);
}
inline std::string identity(const index::PageIdentity& id,std::string_view domain,unsigned dims,unsigned slots){
    if(!id.valid()||!slots)throw std::invalid_argument("KV live cache identity");
    roots::mobile::Sha256 h;h.add(domain.data(),domain.size());h.add(id.model.data(),id.model.size());
    index::hash_word(h,id.position_policy);index::hash_word(h,id.numerical_policy);
    index::hash_word(h,dims);index::hash_word(h,slots);return h.finish();
}
// Fixed byte-budget records backed by the same bounded asynchronous RAX
// writer as projection and routing memo. Read/compute never submits disk I/O.
class Records {
    std::vector<Bytes> entries_;
    std::vector<bool> dirty_;
    std::unique_ptr<persist::Store> store_;
    std::size_t cursor_=0,extent_,key_bytes_;
    std::uint64_t restored_=0;
public:
    Records(const std::filesystem::path& root,const std::string& id,unsigned slots,
            std::size_t extent,std::size_t key_bytes):extent_(extent),key_bytes_(key_bytes){
        if(!slots||!extent||!key_bytes||key_bytes>extent||extent>256ull*1024*1024/slots)
            throw std::invalid_argument("KV live cache budget");
        entries_.resize(slots);dirty_.resize(slots,false);
        store_=std::make_unique<persist::Store>(root/id,slots,extent,0,0,id,0,
            std::filesystem::path{},8ull*1024*1024);
    }
    Records(const Records&)=delete;Records& operator=(const Records&)=delete;
    ~Records(){try{checkpoint(unsigned(entries_.size()),true);}catch(...){}}
    std::size_t slot(const Bytes& key)const noexcept{
        return std::size_t(persist::checksum(key.data(),key_bytes_)%entries_.size());
    }
    template<class Validate,class Restore>
    void restore(Validate&& valid,Restore&& restored){
        store_->visit_operations([&](std::uint64_t at,const Bytes& b){
            if(at<entries_.size()&&b.size()==extent_&&slot(b)==at&&valid(b)){
                entries_[std::size_t(at)]=b;++restored_;restored(b);
            }
            // IndexedArchive expects a continuation flag, not a void
            // visitor. Keep scanning even if a record fails validation.
            return true;
        });
    }
    const Bytes* find(const Bytes& key)const noexcept{
        if(key.size()<key_bytes_)return nullptr;
        const auto& b=entries_[slot(key)];
        return b.size()==extent_&&std::memcmp(b.data(),key.data(),key_bytes_)==0?&b:nullptr;
    }
    void save(Bytes record){
        if(record.size()!=extent_)throw std::invalid_argument("KV live cache record extent");
        const auto at=slot(record);entries_[at]=std::move(record);dirty_[at]=true;
    }
    void checkpoint(unsigned count=32,bool drain=false){
        unsigned submitted=0;
        for(std::size_t visited=0;visited<entries_.size()&&submitted<count;++visited){
            const auto at=cursor_;cursor_=(cursor_+1)%entries_.size();
            if(!dirty_[at])continue;
            if(!store_->operation(at,entries_[at].data(),drain)){cursor_=at;break;}
            dirty_[at]=false;++submitted;
        }
    }
    std::uint64_t restored()const noexcept{return restored_;}
    bool healthy()const noexcept{return !store_->failed();}
};
} // detail

struct BoundPage {
    PageDescriptor page;
    index::IndexedPage indexed;
    bool matches(const PageId& current)const noexcept{
        return page.sealed&&current.valid()&&page.id==current&&indexed.bounds.id==current&&
            indexed.bounds.tokens==page.tokens&&indexed.bounds.low.size()==page.key_dims&&
            indexed.value_dims==page.value_dims;
    }
};

class AttentionMemo {
    static constexpr std::uint64_t magic=0x31414d564bull; // KVMA1
    static constexpr std::size_t header=120;
    unsigned dims_;
    std::size_t key_size_;
    detail::Records records_;
    std::uint64_t hits_=0,misses_=0;
    bool valid_state(const attention::State& s,unsigned dv,unsigned tokens)const noexcept{
        if(s.numerator.size()!=dv||!std::isfinite(s.denominator)||s.denominator<0||
            s.denominator>double(tokens)*(1+1e-10))return false;
        if(s.denominator==0){
            if(s.maximum!=-index::infinity)return false;
            for(double v:s.numerator)if(v!=0)return false;
        }else if(!std::isfinite(s.maximum))return false;
        for(double v:s.numerator)if(!std::isfinite(v))return false;
        return true;
    }
    attention::State read_state(const detail::Bytes& b,unsigned dv)const{
        attention::State s(dv);
        s.maximum=detail::real(b,key_size_);s.denominator=detail::real(b,key_size_+8);
        for(unsigned d=0;d<dv;++d)s.numerator[d]=detail::real(b,key_size_+16+8*d);
        return s;
    }
    bool valid_record(const detail::Bytes& b)const{
        if(detail::get(b,0)!=magic||!index::digest_valid(detail::digest(b,8)))return false;
        const auto n=detail::get(b,80),dk=detail::get(b,88),dv=detail::get(b,96);
        if(!n||n>attention::page_tokens||!dk||dk>dims_||!dv||dv>dims_||
           detail::get(b,72)>UINT32_MAX)return false;
        const double scale=detail::real(b,104),cap=detail::real(b,112);
        if(!std::isfinite(scale)||!std::isfinite(cap)||cap<0)return false;
        for(std::size_t d=0;d<dk;++d)if(!std::isfinite(detail::real(b,header+8*d)))return false;
        for(std::size_t t=0;t<n;++t){
            const double m=detail::real(b,header+8*(dims_+t));
            if(!std::isfinite(m)&&m!=-index::infinity)return false;
        }
        return valid_state(read_state(b,unsigned(dv)),unsigned(dv),unsigned(n));
    }
    detail::Bytes key(const BoundPage& p,const PageId& current,std::uint32_t query_head,
            const double* query,const double* mask,double scale,double cap)const{
        if(!p.matches(current)||!index::digest_valid(p.indexed.content)||!query||
           !p.page.tokens||p.page.tokens>attention::page_tokens||!p.page.key_dims||p.page.key_dims>dims_||
           !p.page.value_dims||p.page.value_dims>dims_||!std::isfinite(scale)||!std::isfinite(cap)||cap<0)
            throw std::invalid_argument("stale or unsupported attention memo page");
        detail::Bytes b(key_size_+8*(dims_+2),0);
        detail::put(b,0,magic);std::memcpy(b.data()+8,p.indexed.content.data(),64);
        detail::put(b,72,query_head);detail::put(b,80,p.page.tokens);detail::put(b,88,p.page.key_dims);
        detail::put(b,96,p.page.value_dims);detail::real(b,104,scale);detail::real(b,112,cap);
        for(unsigned d=0;d<p.page.key_dims;++d){
            if(!std::isfinite(query[d]))throw std::invalid_argument("attention query");
            detail::real(b,header+8*d,query[d]);
        }
        for(unsigned t=0;t<p.page.tokens;++t){
            const double x=mask?mask[t]:0.0;
            if(!std::isfinite(x)&&x!=-index::infinity)throw std::invalid_argument("attention mask");
            detail::real(b,header+8*(dims_+t),x);
        }
        return b;
    }
public:
    AttentionMemo(const std::filesystem::path& root,const index::PageIdentity& id,unsigned dims,unsigned slots):
        dims_(dims),key_size_(header+8*(std::size_t(dims)+attention::page_tokens)),
        records_(root,detail::identity(id,"ROOTS-KV-RECURSIVE-MEMO-V1",dims,slots),slots,
            key_size_+8*(std::size_t(dims)+2),key_size_){
        if(!dims||dims>1024)throw std::invalid_argument("attention memo width");
        records_.restore([&](const auto& b){return valid_record(b);},[](const auto&){});
    }
    // The compute callback must implement the exact route named by the
    // supplied numerical policy. Query/mask bits are compared in full,
    // while page content is bound by the existing SHA-256 index identity.
    template<class Compute>
    attention::State evaluate(const BoundPage& p,const PageId& current,std::uint32_t query_head,
            const double* query,const double* mask,double scale,double cap,Compute&& compute){
        auto b=key(p,current,query_head,query,mask,scale,cap);
        if(const auto* cached=records_.find(b)){++hits_;return read_state(*cached,p.page.value_dims);}
        ++misses_;auto s=compute();
        if(!valid_state(s,p.page.value_dims,p.page.tokens))throw std::invalid_argument("invalid recursive state");
        detail::real(b,key_size_,s.maximum);detail::real(b,key_size_+8,s.denominator);
        for(unsigned d=0;d<p.page.value_dims;++d)detail::real(b,key_size_+16+8*d,s.numerator[d]);
        records_.save(std::move(b));return s;
    }
    void checkpoint(unsigned count=32){records_.checkpoint(count);}
    std::uint64_t hits()const noexcept{return hits_;}
    std::uint64_t misses()const noexcept{return misses_;}
    std::uint64_t restored()const noexcept{return records_.restored();}
    bool healthy()const noexcept{return records_.healthy();}
};

class ActivityArchive {
    static constexpr std::uint64_t magic=0x314352414bull; // KARC1
    static constexpr std::size_t key_bytes=72,extent=112;
    detail::Records records_;
    std::uint64_t tick_=0,observations_=0;
    detail::Bytes key(const BoundPage& p,const PageId& current)const{
        if(!p.matches(current)||!index::digest_valid(p.indexed.content))
            throw std::invalid_argument("stale Arc page");
        detail::Bytes b(extent,0);detail::put(b,0,magic);std::memcpy(b.data()+8,p.indexed.content.data(),64);return b;
    }
    static arc::Sensitization decode(const detail::Bytes& b,PageId id){
        arc::Sensitization a(id);a.tick=detail::get(b,72);a.observations=detail::get(b,80);
        a.mass=detail::real(b,88);a.coactivation=detail::real(b,96);a.retrieval_cost_us=detail::real(b,104);return a;
    }
    static bool valid(const detail::Bytes& b){
        if(detail::get(b,0)!=magic||!index::digest_valid(detail::digest(b,8)))return false;
        auto a=decode(b,PageId{1,0,1,0,0,0});
        return a.tick&&a.observations&&a.observations<=a.tick&&std::isfinite(a.mass)&&a.mass>=0&&a.mass<=1&&
            std::isfinite(a.coactivation)&&a.coactivation>=0&&a.coactivation<=1&&
            std::isfinite(a.retrieval_cost_us)&&a.retrieval_cost_us>=0;
    }
public:
    ActivityArchive(const std::filesystem::path& root,const index::PageIdentity& id,unsigned slots):
        records_(root,detail::identity(id,"ROOTS-KV-ARC-ACTIVITY-V1",0,slots),slots,extent,key_bytes){
        records_.restore([](const auto& b){return valid(b);},[&](const auto& b){tick_=(std::max)(tick_,detail::get(b,72));});
    }
    bool observe(const BoundPage& p,const PageId& current,arc::ActivityTrace trace,double half_life){
        auto b=key(p,current);
        if(trace.page!=current||tick_==UINT64_MAX)return false;
        auto a=arc::Sensitization(current);
        if(const auto* old=records_.find(b))a=decode(*old,current);
        trace.tick=tick_+1;
        if(!a.observe(trace,half_life))return false;
        ++tick_;++observations_;
        detail::put(b,72,a.tick);detail::put(b,80,a.observations);
        detail::real(b,88,a.mass);detail::real(b,96,a.coactivation);detail::real(b,104,a.retrieval_cost_us);
        records_.save(std::move(b));return true;
    }
    double priority(const BoundPage& p,const PageId& current,double half_life)const{
        const auto b=key(p,current);
        if(const auto* old=records_.find(b))return decode(*old,current).priority(tick_,half_life);
        return 0;
    }
    void checkpoint(unsigned count=32){records_.checkpoint(count);}
    std::uint64_t restored()const noexcept{return records_.restored();}
    std::uint64_t observations()const noexcept{return observations_;}
    bool healthy()const noexcept{return records_.healthy();}
};

// Directory of canonical immutable page references. A lease is a shared
// snapshot; the backing owner must keep the actual bytes immutable and
// accessible until its last lease is released after stream retirement.
// Native row observations are NOT accepted here without Service::bind.
class ReferenceDirectory {
public:
    struct Entry {
        BoundPage bound;
        std::uint64_t location_version=0;
        std::shared_ptr<const void> backing;
    };
    using Lease=std::shared_ptr<const Entry>;
private:
    using Key=std::tuple<std::uint64_t,std::uint64_t,std::uint32_t,std::uint32_t,std::uint32_t>;
    struct Slot {std::uint64_t generation=0,location=0;Lease current;};
    mutable std::mutex mutex_;
    std::map<Key,Slot> slots_;
    static Key key(const PageId& id){return {id.owner,id.page,id.layer,id.key_head,id.value_head};}
    static bool valid(const BoundPage& p,const std::shared_ptr<const void>& owner){
        return owner&&p.matches(p.page.id)&&index::digest_valid(p.indexed.content)&&
            p.page.keys.valid()&&p.page.values.valid();
    }
    static bool compatible(const BoundPage& a,const BoundPage& b){
        return a.page.id==b.page.id&&a.indexed.content==b.indexed.content&&
            a.page.tokens==b.page.tokens&&a.page.key_dims==b.page.key_dims&&
            a.page.value_dims==b.page.value_dims&&a.page.key_encoding==b.page.key_encoding&&
            a.page.value_encoding==b.page.value_encoding;
    }
public:
    Lease publish(BoundPage verified,std::shared_ptr<const void> backing){
        if(!valid(verified,backing))throw std::invalid_argument("unverified KV reference");
        std::lock_guard lock(mutex_);
        auto& slot=slots_[key(verified.page.id)];
        if(verified.page.id.generation<=slot.generation||slot.location==UINT64_MAX)
            throw std::invalid_argument("stale KV publication");
        auto entry=std::make_shared<Entry>(Entry{std::move(verified),slot.location+1,std::move(backing)});
        slot.generation=entry->bound.page.id.generation;slot.location=entry->location_version;slot.current=entry;
        return entry;
    }
    // Owner has verified new backing's canonical decoded bytes, positions
    // and policy with the same Service. CAS location version prevents
    // concurrent stale relocation; old storage stays pinned by old leases.
    Lease relocate(const Lease& expected,BoundPage verified,std::shared_ptr<const void> backing){
        if(!expected||!valid(verified,backing)||!compatible(expected->bound,verified))
            throw std::invalid_argument("KV relocation content or identity mismatch");
        std::lock_guard lock(mutex_);
        auto it=slots_.find(key(verified.page.id));
        if(it==slots_.end()||it->second.current!=expected||it->second.location==UINT64_MAX)
            throw std::invalid_argument("stale KV relocation");
        auto& slot=it->second;
        auto entry=std::make_shared<Entry>(Entry{std::move(verified),slot.location+1,std::move(backing)});
        slot.location=entry->location_version;slot.current=entry;return entry;
    }
    Lease acquire(const PageId& id)const{
        std::lock_guard lock(mutex_);
        auto it=slots_.find(key(id));
        return it!=slots_.end()&&it->second.generation==id.generation?it->second.current:Lease{};
    }
    bool detach(const Lease& expected){
        if(!expected)return false;
        std::lock_guard lock(mutex_);
        auto it=slots_.find(key(expected->bound.page.id));
        if(it==slots_.end()||it->second.current!=expected)return false;
        // Keep generation tombstone. Old leases can retire, but cannot
        // resurrect or acquire this logical page after detachment.
        it->second.current.reset();return true;
    }
};

// The owner creates this once, before sealing/restoring the first page.
// Bind from canonical K/V and positions once per generation, not per query.
// A caller must supply the current PageId at each operation and must retire
// outstanding GPU accesses before rebinding or invalidating a page.
class Service {
    index::Archive index_;
public:
    AttentionMemo memo;
    ActivityArchive arc;
    ReferenceDirectory directory;
    Service(const std::filesystem::path& root,const index::PageIdentity& id,unsigned dims,
            unsigned index_slots,unsigned operation_slots,unsigned activity_slots):
        index_(root,id,dims,index_slots),memo(root,id,dims,operation_slots),arc(root,id,activity_slots){}
    BoundPage bind(const PageDescriptor& p,const std::int64_t* positions,const double* k,const double* v){
        return {p,index_.prepare(p,positions,k,v)};
    }
    ReferenceDirectory::Lease publish(const PageDescriptor& p,const std::int64_t* positions,
            const double* k,const double* v,std::shared_ptr<const void> backing){
        return directory.publish(bind(p,positions,k,v),std::move(backing));
    }
    ReferenceDirectory::Lease relocate(const ReferenceDirectory::Lease& expected,const PageDescriptor& p,
            const std::int64_t* positions,const double* k,const double* v,std::shared_ptr<const void> backing){
        return directory.relocate(expected,bind(p,positions,k,v),std::move(backing));
    }
    void checkpoint(unsigned count=32){index_.checkpoint(count);memo.checkpoint(count);arc.checkpoint(count);}
    std::uint64_t index_hits()const noexcept{return index_.hits();}
    std::uint64_t index_restored()const noexcept{return index_.restored();}
    bool healthy()const noexcept{return index_.healthy()&&memo.healthy()&&arc.healthy();}
};
} // namespace roots::rax2::kv::live_cache
