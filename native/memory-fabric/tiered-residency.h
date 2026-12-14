#pragma once
#include "async-fabric.h"
#include <optional>

namespace roots::memory {
// Immutable region working set. One exclusive owner serializes catalog,
// transfers and scoped consumption. Futures are completion boundaries,
// not proof that CPU/GPU operations overlap or that a copy uses DMA.
// Providers and trusted callbacks must finish all native work before
// returning, including on failure. No borrowed handles escape a callback.
class tiered_residency {
public:
    enum class tier { ram, device };
    // The source is an immutable version of a byte-addressable object.
    // On success the loader transfers ownership of exactly one fresh,
    // initialized RAM allocation of length bytes to the controller.
    using loader = std::function<address(fabric&,const std::string&,bytes,bytes)>;
    // Transfer into a fresh destination, complete AND make visible before
    // returning. Backend adapters may use a native transfer queue here.
    // No handle escape; failure must drain outstanding use of either region.
    using promoter = std::function<transfer_result(fabric&,const address&,const address&,bytes)>;
    struct metrics {
        bytes ram_bytes=0,device_bytes=0,source_bytes=0,promoted_bytes=0;
        bytes provider_copy_bytes=0,ram_hits=0,device_hits=0;
        bytes ram_evictions=0,device_evictions=0,prefetches=0,prefetch_hits=0;
        bytes source_loads=0,promotions=0;
    };
private:
    struct source {bytes length;loader read;};
    struct copy {std::optional<address> location;bytes last=0;bool speculative=false;};
    struct entry {
        std::string version;
        bytes offset,length,rank;
        copy ram,device;
        bytes demands=0;
    };
    struct state {
        std::string ram_id,device_id;
        bytes ram_budget,device_budget,tick=0;
        size_t limit;
        promoter move;
        std::unordered_map<std::string,source> sources;
        std::unordered_map<std::string,entry> entries;
        metrics m;
        state(std::string r,std::string d,bytes rb,bytes db,size_t max,promoter p):
            ram_id(std::move(r)),device_id(std::move(d)),ram_budget(rb),device_budget(db),limit(max),move(std::move(p)){
            if(ram_id.empty()||device_id.empty()||ram_id==device_id||!rb||!db||!limit||limit>65536||!move)
                throw std::invalid_argument("tiered residency configuration");
        }
        static void inc(bytes& v,bytes n=1) noexcept {v=n>UINT64_MAX-v?UINT64_MAX:v+n;}
        static copy& at(entry& e,tier t){return t==tier::ram?e.ram:e.device;}
        bytes& used(tier t){return t==tier::ram?m.ram_bytes:m.device_bytes;}
        bytes budget(tier t)const{return t==tier::ram?ram_budget:device_budget;}
        const std::string& hardware(tier t)const{return t==tier::ram?ram_id:device_id;}
        void touch(copy& c){
            if(tick==UINT64_MAX){
                for(auto& item:entries){item.second.ram.last=0;item.second.device.last=0;}
                tick=0;
            }
            c.last=++tick;
        }
        void evict(fabric& f,entry& e,tier t){
            auto& c=at(e,t);
            if(!c.location)return;
            f.release(*c.location);c={};used(t)-=e.length;
            inc(t==tier::ram?m.ram_evictions:m.device_evictions);
        }
        // Speculative prefetch cannot evict demanded data in either tier.
        // Prefer speculative copies, then least recently used, then cold
        // rank/frequency for ties. The current operation protects its region.
        bool room(fabric& f,entry& target,tier t,bool speculative,const std::vector<entry*>& held={}){
            if(target.length>budget(t))return false;
            while(target.length>budget(t)-used(t)){
                entry* victim=nullptr;
                for(auto& pair:entries){
                    auto& e=pair.second;auto& c=at(e,t);
                    if(&e==&target||!c.location||(speculative&&!c.speculative)||std::find(held.begin(),held.end(),&e)!=held.end())continue;
                    if(!victim){victim=&e;continue;}
                    auto& v=at(*victim,t);
                    if(c.speculative!=v.speculative){if(c.speculative)victim=&e;continue;}
                    if(c.last<v.last||(c.last==v.last&&(e.demands<victim->demands||
                        (e.demands==victim->demands&&e.rank>victim->rank))))victim=&e;
                }
                if(!victim)return false;
                evict(f,*victim,t);
            }
            return true;
        }
        // Batch admission sees the complete missing byte count. Prefer
        // speculative victims, then a smallest sufficient region, otherwise
        // the largest available region. Recency breaks size ties. Never
        // evict a requested resident region (including later batch members).
        bool room_batch(fabric& f,bytes missing,tier t,const std::vector<entry*>& requested){
            while(missing>budget(t)-used(t)){
                const bytes deficit=missing-(budget(t)-used(t));
                entry* victim=nullptr;
                for(auto& pair:entries){
                    auto& e=pair.second;auto& c=at(e,t);
                    if(!c.location||std::find(requested.begin(),requested.end(),&e)!=requested.end())continue;
                    if(!victim){victim=&e;continue;}
                    auto& v=at(*victim,t);
                    if(c.speculative!=v.speculative){if(c.speculative)victim=&e;continue;}
                    const bool fits=e.length>=deficit,vfits=victim->length>=deficit;
                    if(fits!=vfits){if(fits)victim=&e;continue;}
                    if(e.length!=victim->length){
                        if(fits?e.length<victim->length:e.length>victim->length)victim=&e;
                    }else if(c.last<v.last)victim=&e;
                }
                if(!victim)return false;
                evict(f,*victim,t);
            }
            return true;
        }
        bool ensure_ram(fabric& f,entry& e,bool speculative,const std::vector<entry*>& held={}){
            if(e.ram.location)return true;
            if(!room(f,e,tier::ram,speculative,held))return false;
            auto a=sources.at(e.version).read(f,ram_id,e.offset,e.length);
            // Loader contract: ownership of a fresh base allocation.
            try{
                if(a.hardware_id!=ram_id||a.space!=address_space::system_memory||a.offset||f.remaining(a)!=e.length)
                    throw std::runtime_error("invalid RAM region returned by source");
            }catch(...){if(a.hardware_id==ram_id&&!a.offset)try{f.release(a);}catch(...){}throw;}
            e.ram.location=std::move(a);e.ram.speculative=speculative;touch(e.ram);
            m.ram_bytes+=e.length;inc(m.source_loads);inc(m.source_bytes,e.length);
            return true;
        }
        bool ensure(fabric& f,entry& e,tier t,bool speculative,const std::vector<entry*>& held={}){
            if(at(e,t).location)return true;
            if(t==tier::ram)return ensure_ram(f,e,speculative,held);
            if(e.length>device_budget)return false;
            // Load missing RAM backing before making room on the device.
            // An evicted device copy is clean; no readback/writeback needed.
            if(!ensure_ram(f,e,speculative)||!room(f,e,tier::device,speculative,held))return false;
            auto dst=f.allocate(device_id,e.length);
            transfer_result result{};
            try{
                if(dst.space!=address_space::device_memory)throw std::runtime_error("device provider returned wrong space");
                result=move(f,*e.ram.location,dst,e.length);
                if(result.moved!=e.length)throw std::runtime_error("incomplete promotion");
            }catch(...){f.release(dst);throw;}
            e.device.location=std::move(dst);e.device.speculative=speculative;touch(e.device);
            m.device_bytes+=e.length;inc(m.promotions);inc(m.promoted_bytes,e.length);
            if(result.provider_copy)inc(m.provider_copy_bytes,e.length);
            return true;
        }
        void demand(fabric& f,entry& e,tier t,const std::vector<entry*>& held={}){
            auto& c=at(e,t);const bool hit=bool(c.location),predicted=c.speculative;
            if(!ensure(f,e,t,false,held))throw std::length_error("region residency budget");
            if(hit){inc(t==tier::ram?m.ram_hits:m.device_hits);if(predicted)inc(m.prefetch_hits);}
            c.speculative=false;touch(c);inc(e.demands);
            // A device demand also protects its retained backing against
            // speculative RAM eviction, when that backing still exists.
            if(t==tier::device&&e.ram.location){e.ram.speculative=false;touch(e.ram);}
        }
    };
    std::shared_ptr<state> s_;
    async_fabric queue_;
public:
    tiered_residency(std::string ram_id,std::shared_ptr<provider> ram,bytes ram_budget,
            std::string device_id,std::shared_ptr<provider> device,bytes device_budget,
            size_t catalog_limit=4096,promoter transfer=[](fabric& f,const address& src,const address& dst,bytes n){
                return f.transfer(src,dst,n);
            },bytes device_scratch_reserve=0):s_(std::make_shared<state>(ram_id,device_id,ram_budget,device_budget,catalog_limit,std::move(transfer))),queue_(){
        if(!ram||ram->space()!=address_space::system_memory||!device||device->space()!=address_space::device_memory)
            throw std::invalid_argument("tiered providers");
        queue_.add_device(std::move(ram_id),std::move(ram),ram_budget).get();
        // Cache admission excludes scratch; the provider budget includes it.
        if(device_scratch_reserve>UINT64_MAX-device_budget)throw std::length_error("device reserve overflow");
        queue_.add_device(std::move(device_id),std::move(device),device_budget+device_scratch_reserve).get();
    }
    tiered_residency(const tiered_residency&)=delete;
    tiered_residency& operator=(const tiered_residency&)=delete;
    auto register_source(std::string version,bytes length,loader load){
        return queue_.submit([s=s_,version=std::move(version),length,load=std::move(load)](fabric&){
            if(version.empty()||version.size()>1024||!length||!load||s->sources.size()>=s->limit||
               !s->sources.emplace(version,source{length,load}).second)
                throw std::invalid_argument("invalid or duplicate immutable source version");
        });
    }
    auto register_region(std::string key,std::string version,bytes offset,bytes length,bytes rank=0){
        return queue_.submit([s=s_,key=std::move(key),version=std::move(version),offset,length,rank](fabric&){
            const auto& src=s->sources.at(version);
            check_range(src.length,offset,length);
            if(key.empty()||key.size()>1024||!length||length>s->ram_budget||s->entries.size()>=s->limit||
               !s->entries.emplace(key,entry{version,offset,length,rank}).second)
                throw std::invalid_argument("invalid or duplicate region");
        });
    }
    // Consume an immutable region in the owner job. The trusted callback
    // may inspect or compute using it but MUST NOT mutate or release it.
    // Native work must be retired on return, even when throwing.
    template<class F> auto use(std::string key,tier t,F&& fn){
        return queue_.submit([s=s_,key=std::move(key),t,fn=std::forward<F>(fn)](fabric& f)mutable{
            auto& e=s->entries.at(key);s->demand(f,e,t);
            fn(f,static_cast<const address&>(*state::at(e,t).location),e.length);
        });
    }
    struct region_view {address location;bytes length;};
    // Entire unique input set is preflighted before residency changes.
    // Already acquired copies cannot be evicted during later promotions.
    // The owner job holds all inputs until the synchronous consumer returns.
    struct region_state {bytes length;bool ram,device;};
    // Placement and admission occur in the SAME owner job. The selector
    // sees immutable availability, never native handles or stale addresses.
    // It must not enqueue/reenter this cache. A selection grants no lease
    // until all demand regions have been acquired and published.
    template<class Select,class F> auto use_planned(std::vector<std::string> keys,Select&& select,F&& fn){
        return queue_.submit([s=s_,keys=std::move(keys),select=std::forward<Select>(select),fn=std::forward<F>(fn)](fabric& f)mutable{
            if(keys.empty()||keys.size()>s->limit)throw std::invalid_argument("region batch size");
            std::vector<entry*> entries;entries.reserve(keys.size());
            std::vector<region_state> state_view;state_view.reserve(keys.size());
            bytes total=0;
            for(const auto& key:keys){
                auto& e=s->entries.at(key);
                if(std::find(entries.begin(),entries.end(),&e)!=entries.end())
                    throw std::invalid_argument("duplicate region in batch");
                if(e.length>UINT64_MAX-total)throw std::length_error("region batch size overflow");
                total+=e.length;entries.push_back(&e);
                state_view.push_back({e.length,bool(e.ram.location),bool(e.device.location)});
            }
            auto t=select(static_cast<const std::vector<region_state>&>(state_view),s->ram_budget,s->device_budget);
            if(t!=tier::ram&&t!=tier::device)throw std::invalid_argument("unknown placement tier");
            if(total>s->budget(t))throw std::length_error("region batch exceeds tier budget");
            bytes missing=0;
            for(auto* e:entries)if(!state::at(*e,t).location)missing+=e->length;
            if(!s->room_batch(f,missing,t,entries))throw std::length_error("region batch admission");
            std::vector<region_view> views;views.reserve(entries.size());
            for(auto* e:entries){
                s->demand(f,*e,t,entries);
                views.push_back({*state::at(*e,t).location,e->length});
            }
            fn(f,t,static_cast<const std::vector<region_view>&>(views));
        });
    }
    template<class F> auto use_many(std::vector<std::string> keys,tier t,F&& fn){
        return use_planned(std::move(keys),[t](const auto&,bytes,bytes){return t;},
            [fn=std::forward<F>(fn)](fabric& f,tier,const std::vector<region_view>& views)mutable{fn(f,views);});
    }
    // Explicit lookahead. Prefetch doesn't evict demand-resident copies;
    // a false result can still leave useful clean RAM backing retained.
    auto prefetch(std::string key,tier t){
        return queue_.submit([s=s_,key=std::move(key),t](fabric& f){
            auto& e=s->entries.at(key);const bool hit=bool(state::at(e,t).location);
            if(!s->ensure(f,e,t,true))return false;
            if(!hit)state::inc(s->m.prefetches);
            return true;
        });
    }
    auto stats(){return queue_.submit([s=s_](fabric&){return s->m;});}
    auto trim(tier t){
        return queue_.submit([s=s_,t](fabric& f){
            for(auto& p:s->entries)s->evict(f,p.second,t);
            return f.trim(s->hardware(t));
        });
    }
    // Invalidation waits in the same owner queue after prior consumers.
    // The caller MUST invalidate before replacing an immutable source.
    auto invalidate(std::string version){
        return queue_.submit([s=s_,version=std::move(version)](fabric& f){
            for(auto i=s->entries.begin();i!=s->entries.end();){
                if(i->second.version!=version){++i;continue;}
                s->evict(f,i->second,tier::device);s->evict(f,i->second,tier::ram);i=s->entries.erase(i);
            }
            s->sources.erase(version);
        });
    }
};
}
