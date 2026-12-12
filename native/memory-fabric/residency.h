#pragma once
#include "async-fabric.h"
#include <optional>
namespace roots::memory {
// A controller owns its worker, device and immutable/versioned catalog.
// Only the worker touches cache entries; native use is scoped to a job.
// No borrowed address may escape a callback. External code must not
// release, rename or mutate a resident allocation or reenter the queue.
class residency_controller {
public:
    using loader=std::function<address(fabric&,const std::string&,const std::filesystem::path&)>;
    struct metrics {bytes resident_bytes=0,loads=0,hits=0,evictions=0,prefetches=0,prefetch_hits=0;};
private:
    struct entry {
        std::filesystem::path path;
        bytes length;
        std::optional<address> resident;
        bytes last=0;
        bool speculative=false;
        std::unordered_map<std::string,bytes> next;
    };
    struct state {
        std::string hw;
        bytes budget;
        std::size_t limit;
        loader load;
        std::unordered_map<std::string,entry> catalog;
        std::string previous;
        bytes tick=0;
        metrics counters;
        state(std::string h,bytes b,std::size_t max,loader l):hw(std::move(h)),budget(b),limit(max),load(std::move(l)){
            if(hw.empty()||!budget||!limit||limit>4096||!load)throw std::invalid_argument("residency configuration");
        }
        void touch(entry& e){
            if(tick==UINT64_MAX){for(auto& p:catalog)p.second.last=0;tick=0;}
            e.last=++tick;
        }
        void evict(fabric& f,entry& e){
            if(!e.resident)return;
            f.release(*e.resident);
            e.resident.reset();e.speculative=false;
            counters.resident_bytes-=e.length;++counters.evictions;
        }
        bool room(fabric& f,bytes n,bool speculative){
            if(n>budget)return false;
            while(n>budget-counters.resident_bytes){
                entry* victim=nullptr;
                for(auto& item:catalog){
                    auto& e=item.second;
                    // Predictions must never displace a demanded resident.
                    if(!e.resident||(speculative&&!e.speculative))continue;
                    if(!victim||(e.speculative&&!victim->speculative)||
                       (e.speculative==victim->speculative&&e.last<victim->last))victim=&e;
                }
                if(!victim)return false;
                evict(f,*victim);
            }
            return true;
        }
        bool ensure(fabric& f,entry& e,bool speculative){
            if(e.resident){
                if(!speculative){++counters.hits;if(e.speculative)++counters.prefetch_hits;e.speculative=false;touch(e);}
                return true;
            }
            if(!room(f,e.length,speculative))return false;
            // Reclaim empty slabs when necessary; do not trim after every
            // eviction, so same-sized allocations can reuse the arenas.
            auto a=load(f,hw,e.path);
            try{
                if(a.hardware_id!=hw||a.offset||f.remaining(a)!=e.length)throw std::runtime_error("resident file version length mismatch");
                e.resident=a;
            }catch(...){f.release(a);throw;}
            e.speculative=speculative;touch(e);
            counters.resident_bytes+=e.length;++counters.loads;
            if(speculative)++counters.prefetches;
            return true;
        }
        void observe(const std::string& key){
            if(!previous.empty()&&previous!=key){
                auto& transitions=catalog.at(previous).next;
                auto i=transitions.find(key);
                if(i!=transitions.end()){if(i->second<UINT64_MAX)++i->second;}
                else if(transitions.size()<16)transitions.emplace(key,1);
                else {
                    // Bounded heavy-hitter counter: decay when full.
                    for(auto j=transitions.begin();j!=transitions.end();){
                        if(--j->second==0)j=transitions.erase(j);else ++j;
                    }
                }
            }
            previous=key;
        }
        std::optional<std::string> predict(const std::string& key){
            const auto& transitions=catalog.at(key).next;
            std::optional<std::string> best;bytes count=0,total=0;
            for(auto& p:transitions){
                total=UINT64_MAX-total<p.second?UINT64_MAX:total+p.second;
                if(p.second>count||(p.second==count&&best&&p.first<*best)){count=p.second;best=p.first;}
            }
            // At least two observed transitions and a strict majority.
            return best&&count>=2&&count>total/2?best:std::nullopt;
        }
    };
    std::shared_ptr<state> state_;
    async_fabric queue_; // drains before state_ is destroyed
public:
    residency_controller(std::string hw,std::shared_ptr<provider> p,bytes budget,
        std::size_t catalog_limit=256,loader load=[](fabric& f,const std::string& h,const std::filesystem::path& path){return f.load_file(h,path);})
        :state_(std::make_shared<state>(hw,budget,catalog_limit,std::move(load))),queue_(){
        queue_.add_device(std::move(hw),std::move(p),budget).get();
    }
    residency_controller(const residency_controller&)=delete;
    residency_controller& operator=(const residency_controller&)=delete;
    auto register_file(std::string versioned_key,std::filesystem::path path,bytes length){
        return queue_.submit([s=state_,key=std::move(versioned_key),path=std::move(path),length](fabric&){
            if(key.empty()||key.size()>1024||path.empty()||!length||length>s->budget||s->catalog.size()>=s->limit||
               !s->catalog.emplace(key,entry{path,length}).second)throw std::invalid_argument("residency catalog entry");
        });
    }
    // A trusted caller uses a resident object within one worker job. GPU
    // submissions must be finished before return; return no native handles.
    template<class F> auto use(std::string key,F&& callback){
        return queue_.submit([s=state_,key=std::move(key),fn=std::forward<F>(callback)](fabric& f) mutable {
            auto& e=s->catalog.at(key);
            if(!s->ensure(f,e,false))throw std::length_error("residency budget");
            fn(f,*e.resident,e.length);
            s->observe(key);
        });
    }
    auto prefetch(std::string key){
        return queue_.submit([s=state_,key=std::move(key)](fabric& f){return s->ensure(f,s->catalog.at(key),true);});
    }
    // Explicit low-priority hint after a demand completes. No speculative
    // eviction of demanded objects and no automatic background I/O.
    auto prefetch_predicted(std::string current){
        return queue_.submit([s=state_,current=std::move(current)](fabric& f){
            auto next=s->predict(current);return next&&s->ensure(f,s->catalog.at(*next),true);
        });
    }
    auto predict(std::string current){return queue_.submit([s=state_,current=std::move(current)](fabric&){return s->predict(current);});}
    auto stats(){return queue_.submit([s=state_](fabric&){return s->counters;});}
    auto clear(){
        return queue_.submit([s=state_](fabric& f){for(auto& p:s->catalog)s->evict(f,p.second);return f.trim(s->hw);});
    }
};
}
