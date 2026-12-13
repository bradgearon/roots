#pragma once
#include "native-cuda-provider.h"

namespace roots::memory {
// Exclusive, process-owned immutable working set. Fixed region geometry
// for this prototype. No public fabric or slot address, and no borrowed
// device handles. The trusted loader must return a fresh initialized
// pinned allocation and retain no access after returning. All requests,
// invalidation and trimming serialize; native work drains before return.
class native_cuda_resident_session {
    struct region_entry {std::string version;address location;};
    std::shared_ptr<native_cuda_context> context_;
    native_cuda_engine engine_;
    fabric memory_;
    const bytes length_;
    const size_t slot_count_,region_limit_;
    std::mutex mutex_;
    std::unordered_map<std::string,region_entry> regions_;
    std::vector<address> slots_;
    std::vector<std::optional<address>> resident_;
    static bytes capacity(bytes n,size_t count){
        if(!n||n%4||n/4>UINT32_MAX-262144ull||!count||count>65536||n>UINT64_MAX/count)
            throw std::invalid_argument("resident session capacity");
        return n*count;
    }
    void clear_tags()noexcept{for(auto& a:resident_)a.reset();}
    void ensure_slots(){
        if(!slots_.empty())return;
        try{
            slots_.reserve(slot_count_);
            for(size_t i=0;i<slot_count_;++i)slots_.push_back(memory_.allocate("gpu",length_));
        }catch(...){for(const auto& a:slots_)memory_.release(a);slots_.clear();throw;}
    }
public:
    native_cuda_resident_session(std::shared_ptr<native_cuda_context> context,
            bytes region_bytes,size_t ram_regions,size_t gpu_slots)
        :context_(std::move(context)),engine_(context_),length_(region_bytes),
         slot_count_(gpu_slots),region_limit_(ram_regions),resident_(gpu_slots<=8?gpu_slots:0){
        if(!gpu_slots||gpu_slots>8)throw std::invalid_argument("resident session GPU slots");
        memory_.add_device("ram",std::make_shared<native_cuda_provider>(context_,true),capacity(length_,ram_regions));
        memory_.add_device("gpu",std::make_shared<native_cuda_provider>(context_,false),capacity(length_,gpu_slots));
    }
    native_cuda_resident_session(const native_cuda_resident_session&)=delete;
    native_cuda_resident_session& operator=(const native_cuda_resident_session&)=delete;
    // Versions are immutable caller-assigned identities. Invalidate before
    // changing source bytes. RAM is bounded and explicit; no silent eviction.
    void register_region(std::string key,std::string version,bytes offset,tiered_residency::loader load){
        std::lock_guard<std::mutex> lock(mutex_);
        if(key.empty()||key.size()>1024||version.empty()||version.size()>1024||!load||
           offset>UINT64_MAX-length_||regions_.size()>=region_limit_||regions_.count(key))
            throw std::invalid_argument("resident session region");
        auto a=load(memory_,"ram",offset,length_);
        try{
            if(a.hardware_id!="ram"||a.space!=address_space::system_memory||a.offset||
               memory_.remaining(a)!=length_)throw std::runtime_error("resident session loader range");
            for(const auto& item:regions_)
                if(same_resident_source(item.second.location,a))
                    throw std::logic_error("resident session loader returned existing region");
            regions_.emplace(std::move(key),region_entry{std::move(version),a});
        }catch(...){
            bool known=false;for(const auto& item:regions_)if(item.second.location.registration_id==a.registration_id)known=true;
            if(!known&&a.hardware_id=="ram"&&!a.offset)try{memory_.release(a);}catch(...){}
            throw;
        }
    }
    native_cuda_engine::pipeline_result sum(const std::vector<std::string>& keys,unsigned rounds=1){
        std::lock_guard<std::mutex> lock(mutex_);
        if(keys.empty()||keys.size()>128||!rounds||rounds>64)throw std::invalid_argument("resident session request");
        std::vector<address> sources;sources.reserve(keys.size());
        for(const auto& key:keys)sources.push_back(regions_.at(key).location);
        ensure_slots();
        try{return engine_.pipeline_sum_impl(memory_,sources,slots_,length_,rounds,true,true,std::nullopt,&resident_);}
        catch(...){clear_tags();throw;}
    }
    void invalidate(const std::string& version){
        std::lock_guard<std::mutex> lock(mutex_);
        for(auto i=regions_.begin();i!=regions_.end();){
            if(i->second.version!=version){++i;continue;}
            for(auto& a:resident_)if(a&&same_resident_source(*a,i->second.location))a.reset();
            memory_.release(i->second.location);i=regions_.erase(i);
        }
    }
    void trim_device(){
        std::lock_guard<std::mutex> lock(mutex_);
        clear_tags();for(const auto& a:slots_)memory_.release(a);slots_.clear();
        memory_.trim("gpu");
    }
    struct usage_snapshot{bytes ram_bytes,device_bytes;size_t resident_slots;};
    usage_snapshot stats(){
        std::lock_guard<std::mutex> lock(mutex_);
        size_t count=0;for(const auto& a:resident_)count+=bool(a);
        return {memory_.stats("ram").allocated,memory_.stats("gpu").allocated,count};
    }
};
}
