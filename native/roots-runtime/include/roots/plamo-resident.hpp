#pragma once
// The same resident owner is used by the API and the command-line runner.
// Roots retains the model graph, tokenization, packed weights and fabric.
#include "roots/plamo3.hpp"
#include "roots/rax-elastic.hpp"
#include "../../../rax-reference/persistent-memo.h"
#include "../../../rax-reference/portable-sha256.h"
#include "../../../rax-reference/resident-cache.h"
#ifdef ROOTS_MOBILE_VULKAN
#include "roots/plamo-device.hpp"
#endif
#include <fstream>
#include <iostream>
#ifdef __linux__
#include <sched.h>
#endif
namespace roots::runtime::plamo {
namespace ep=roots::rax2::elastic;
namespace er=roots::runtime::elastic;
inline uint64_t available_ram(){
#ifdef __linux__
    std::ifstream in("/proc/meminfo");std::string key,unit;uint64_t value=0;
    while(in>>key>>value>>unit)if(key=="MemAvailable:")return value*1024;
#endif
    return 0;
}
inline unsigned worker_count(unsigned requested){
    if(requested)return std::clamp(requested,1u,16u);
    unsigned cores=std::clamp(std::thread::hardware_concurrency(),1u,64u);
    const auto fallback=std::clamp((cores+1)/2,1u,8u);
#ifdef __linux__
    // Prefer the number of fast cores, rather than waking every LITTLE core.
    cpu_set_t allowed;CPU_ZERO(&allowed);const bool affinity=sched_getaffinity(0,sizeof(allowed),&allowed)==0;
    std::vector<uint64_t> capacity;
    const unsigned scan=affinity?CPU_SETSIZE:cores;
    for(unsigned i=0;i<scan;++i){
        if(affinity&&!CPU_ISSET(i,&allowed))continue;
        std::ifstream in("/sys/devices/system/cpu/cpu"+std::to_string(i)+"/cpu_capacity");
        uint64_t c=0;if(in>>c&&c)capacity.push_back(c);
    }
    if(affinity)cores=std::clamp(unsigned(CPU_COUNT(&allowed)),1u,64u);
    if(!capacity.empty()){
        auto peak=*std::max_element(capacity.begin(),capacity.end());
        return std::clamp(unsigned(std::count_if(capacity.begin(),capacity.end(),
            [peak](auto x){return x*4>=peak*3;})),1u,8u);
    }
#endif
    return std::min(fallback,cores);
}
struct MemoryProfile{
    uint64_t weights=0,fixed_ram=0,per_token=0,max_cols=0,max_rows=0,max_elements=0,vocab=0,kv_bytes=0;
    unsigned lanes=1;
    unsigned backend_limit=2048;
    explicit MemoryProfile(const GgufDirectory& dir,const Config& c){
        auto emb=dir.matrix("token_embd.weight");vocab=emb.rows;
        auto output=dir.contains("output.weight")?dir.matrix("output.weight"):emb;
        weights=ep::padded(output.bytes);max_cols=output.cols;
        fixed_ram=(vocab+c.context+c.dim)*4;
        uint64_t maxheads=0,maxff=0,maxqkv=0;
        for(unsigned i=0;i<c.layers;++i){
            auto nq=c.heads[i],nk=c.kv[i],ff=c.ff[i],h=c.head;
            maxheads=std::max<uint64_t>(maxheads,nq);maxff=std::max<uint64_t>(maxff,ff);
            maxqkv=std::max<uint64_t>(maxqkv,uint64_t(nq+2*nk)*h);
            for(auto suffix:{"attn_qkv.weight","attn_output.weight","ffn_up.weight","ffn_down.weight"}){
                auto t=dir.matrix("blk."+std::to_string(i)+"."+suffix);
                weights+=ep::padded(t.bytes);
                max_cols=std::max(max_cols,t.cols);max_rows=std::max(max_rows,t.rows);
                max_elements=std::max(max_elements,t.rows*t.cols);
            }
            fixed_ram+=uint64_t(4*c.dim+2*h)*4;
            auto ring=c.local[i]?std::min(c.window,c.context):c.context;
            auto stride=ring<c.context?2*ring:ring;
            const auto kv=uint64_t(nk)*stride*h*8;
            fixed_ram+=kv;kv_bytes+=kv;
        }
        per_token=(3ull*c.dim+maxqkv+3*maxheads*c.head+3*maxff)*4;
        const uint64_t largest=std::max({uint64_t(c.dim),maxqkv,maxheads*c.head,2*maxff});
        backend_limit=unsigned(std::min<uint64_t>({2048,isa::max_work/largest,
            isa::max_program_work/std::max<uint64_t>(1,max_elements)}));
    }
    void sequence_capacity(unsigned n){
        fixed_ram-=(kv_bytes+vocab*4)*(lanes-1);
        lanes=n;fixed_ram+=(kv_bytes+vocab*4)*(lanes-1);
    }
    uint64_t gpu_scratch(unsigned batch,uint64_t range)const{
        const auto x=std::min(range,max_cols*batch*4);
        const auto y=std::min(range,std::max(max_rows*batch,vocab*lanes)*4);
        return x+y;
    }
    uint64_t cpu_merge(unsigned batch,bool gpu)const{
        // FP32 qualification output, optional I8MM bit comparison, and
        // compacted miss input/output; split placement also needs its
        // contiguous CPU output. All are lazy, but charge worst-case use.
        return std::max(max_rows*batch,vocab*lanes)*4*(gpu?4:3)+max_cols*batch*7;
    }
    unsigned fit(unsigned context,uint64_t budget,bool gpu,uint64_t gpu_free,uint64_t range)const{
        // Reserve scratch and KV before assigning packed weights. Leave a
        // small allowance for alignment, descriptors, and tokenizer metadata.
        const uint64_t fixed=weights+fixed_ram+4*ep::mib;
        if(budget<=fixed)return 0;
        auto n=ep::batch_capacity(context,backend_limit,per_token,budget-fixed);
        while(n){
            const uint64_t scratch=gpu?gpu_scratch(n,range):0,merge=cpu_merge(n,gpu);
            if(scratch<=gpu_free&&per_token*n+scratch+merge<=budget-fixed&&
               (!gpu||max_cols*n*4<=range))return n;
            --n;
        }
        return 0;
    }
};
#ifdef ROOTS_MOBILE_VULKAN
inline double select_fraction(const GgufDirectory& dir,const dma::VulkanDevice& device,
        unsigned workers,uint64_t gpu_budget,uint64_t total_budget,std::ostream& log,
        const std::filesystem::path& native_dir={},roots::rax2::route_profile::Routes* cpu_routes=nullptr){
    try{
        struct Item{GgufDirectory::Tensor spec;unsigned batch;double multiplier;};
        std::vector<Item> items;
        const auto layers=unsigned(gguf_get_val_u32(dir.metadata(),gguf_find_key(dir.metadata(),"plamo3.block_count")));
        for(auto name:{"attn_qkv.weight","attn_output.weight","ffn_up.weight","ffn_down.weight"})
            items.push_back({dir.matrix("blk.0."+std::string(name)),32,double(layers)});
        items.push_back({dir.matrix(dir.contains("output.weight")?"output.weight":"token_embd.weight"),1,1});
        std::vector<ProbeResult> reference;
        auto evaluate=[&](double fraction)->double{
            double total=0;
            for(size_t index=0;index<items.size();++index){
                const auto& item=items[index];const auto& spec=item.spec;
                const auto scratch=uint64_t(item.batch)*(spec.rows+spec.cols)*4;
                const auto weight=ep::padded(spec.bytes)+4096;
                if(weight+scratch>total_budget||(fraction>0&&(scratch>=gpu_budget||scratch>device.storage_range()||
                    uint64_t(weight*fraction)>gpu_budget-scratch)))return 0;
                mem::fabric f;dma::map_ram(f,"ram",scratch);
                auto pool=std::make_shared<er::Pool>();
                pool->ram_cap=pool->total_cap=weight;
                if(fraction>0){
                    pool->gpu=device.weight_provider();pool->gpu_cap=std::min(weight,gpu_budget-scratch);
                    pool->gpu_range=device.storage_range();pool->fraction=fraction;
                    device.map(f,"vk-scratch",scratch);
                }
                er::Placement place(f,pool);
                std::unique_ptr<er::Provider> p;
                if(fraction>0)p=std::make_unique<er::Provider>(f,workers,device,"vk-scratch",scratch,device.storage_range(),native_dir);
                else p=std::make_unique<er::Provider>(f,workers);
                auto result=projection_probe(dir,spec,f,"ram",*p,place.endpoint(spec.type,spec.cols),item.batch);
                if(!fraction){
                    reference.push_back(result);
                    if(cpu_routes){
                        auto encoded=p->qualified_routes();roots::rax2::route_profile::Routes cpu,gpu;
                        if(roots::rax2::route_profile::decode(encoded.data(),encoded.size(),cpu,gpu))
                            cpu_routes->insert(cpu.begin(),cpu.end());
                    }
                }
                else if(!p->gpu_calls()||!probe_parity(reference[index],result)||(fraction==1&&p->cpu_rows())||
                        (fraction<1&&!p->overlap_calls()))return 0;
                // Real resident path, all projection families, vocabulary
                // only at the terminal prompt/decode token. No one-matrix
                // timing can decide the entire model placement.
                total+=item.multiplier*(item.batch==1?9*result.ms[0]:result.ms[1]+8*result.ms[0]);
            }
            return total;
        };
        const double cpu=evaluate(0);
        const double gpu=cpu>0?evaluate(1):0;
        double fraction=0,joint=0;
        // On unified-memory ARM phones require a substantial win before
        // giving up cached SDOT execution. Mixed paths compete for DRAM.
        const double margin=roots::rax2::cpu::has_residual_dot()?.65:.85;
        if(gpu>0&&gpu<margin*cpu)fraction=1;
        if(gpu>0&&cpu>0&&std::max(cpu,gpu)<2*std::min(cpu,gpu)){
            // Fixed split bins are stable across thermal timing noise.
            const double candidate=std::clamp(std::round(4*cpu/(cpu+gpu))/4,.25,.75);
            joint=evaluate(candidate);
            if(joint>0&&joint<margin*cpu&&joint<.9*gpu)fraction=candidate;
        }
        log<<"roots_rax_device_probe=yes projection_families="<<items.size()<<" cpu_estimated_ms="<<cpu
           <<" gpu_estimated_ms="<<gpu<<" mixed_estimated_ms="<<joint<<" gpu_fraction="<<fraction<<std::endl;
        return fraction;
    }catch(const std::exception& e){
        log<<"roots_rax_device_probe_failed="<<e.what()<<" selected=cpu"<<std::endl;return 0;
    }
}
#endif
// Embedded clients supply an app-private storage root and the loaded
// library build identity; executables keep their existing defaults.
struct ResidentOptions {
    std::filesystem::path cache_directory;
    std::string build_identity;
    unsigned max_batch=2048;
    bool memo_decode_only=false;
    unsigned sequence_lanes=1;
    unsigned prompt_memo_mib=32;
    unsigned operation_disk_mib=512;
};
class Resident {
#ifdef ROOTS_MOBILE_VULKAN
    std::unique_ptr<dma::VulkanDevice> device_;
#endif
    mem::fabric owner_;
    std::shared_ptr<er::Pool> pool_;
    std::unique_ptr<er::Placement> placement_;
    std::unique_ptr<er::Provider> provider_;
    std::unique_ptr<Session> session_;
    std::unique_ptr<roots::rax2::persist::Store> persistent_;
    uint64_t prompt_limit_=0,operation_limit_=0,queue_budget_=0,profile_cap_=0;
    uint64_t persisted_op_revision_=0,persisted_prompt_revision_=0,operation_disk_limit_=0,profile_requested_=0,operation_queue_bytes_=0;
    bool disk_profile_only_=false;
    size_t restored_operation_records_=0;
    std::vector<uint8_t> persisted_routes_;
    std::filesystem::path cache_root_,plan_path_;
    std::string model_id_,base_identity_;
    std::string route_="roots-rax-cpu";
    uint64_t budget_=0,ram_free_=0,gpu_free_=0;
    unsigned workers_=0;
    static uint64_t cache_limit(const char* name,uint64_t fallback){
        const auto* v=std::getenv(name);if(!v)return fallback;
        uint64_t n=0;if(!*v)throw std::invalid_argument("empty RAX cache budget");
        for(;*v;++v){if(*v<'0'||*v>'9'||(n=n*10+unsigned(*v-'0'))>65536)
            throw std::invalid_argument("RAX cache budget MiB");}
        return n*ep::mib;
    }
    static constexpr uint32_t profile_magic=0x33505852u;
    void initialize_identity(const std::filesystem::path& path,const GgufDirectory& dir,
                             std::string_view selection,unsigned context,std::ostream& log,const ResidentOptions& options){
#ifdef __linux__
        namespace cache=roots::rax2::resident_cache;
        cache_root_=cache::enabled()&&!options.cache_directory.empty()?options.cache_directory:cache::directory(path);
        if(cache_root_.empty())return;
        try{
            cache::private_directory(cache_root_);dir.check_source();
            model_id_=cache::content_id(path,cache_root_,log);dir.check_source();
            auto binary_id=options.build_identity.empty()?cache::content_id("/proc/self/exe",cache_root_,log):options.build_identity;
            std::ostringstream config;
            config<<"ROOTS-DENSE-RAX-CACHE-8|"<<options.prompt_memo_mib<<'|'<<options.max_batch<<'|'<<options.memo_decode_only<<'|'<<options.sequence_lanes<<'|'<<model_id_<<'|'<<binary_id<<'|'<<selection<<'|'<<context<<'|'<<workers_;
            const char* exact=std::getenv("ROOTS_RAX_CPU_FP32");
            const char* gemm=std::getenv("ROOTS_RAX_VK_GEMM");
            const char* shared=std::getenv("ROOTS_RAX_VK_SHARED_REDUCTION");
            config<<'|'<<(exact?exact:"auto")<<'|'<<(gemm?gemm:"auto")<<'|'<<(shared?shared:"auto")
                  <<'|'<<roots::rax2::cpu::has_residual_dot()<<'|'<<roots::rax2::cpu::has_residual_i8mm();
            struct utsname u{};if(::uname(&u)==0)config<<'|'<<u.machine;
#ifdef ROOTS_MOBILE_VULKAN
            if(device_){
                VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(device_->physical(),&p);
                config<<'|'<<p.vendorID<<'|'<<p.deviceID<<'|'<<p.driverVersion<<'|'<<device_->subgroup_size()
                      <<'|'<<device_->storage_range();
                config.write(reinterpret_cast<const char*>(p.pipelineCacheUUID),VK_UUID_SIZE);
            }
#endif
            base_identity_=cache::digest(config.str());
            plan_path_=cache_root_/(base_identity_+".plan");
        }catch(const std::exception& e){
            log<<"roots_rax_persistent_cache=no reason="<<e.what()<<std::endl;
            cache_root_.clear();plan_path_.clear();base_identity_.clear();
        }
#else
        (void)path;(void)dir;(void)selection;(void)context;(void)log;(void)options;
#endif
    }
    void initialize_archive(const std::filesystem::path& path,unsigned context,unsigned batch,std::ostream& log){
#ifdef __linux__
        if(cache_root_.empty()||(!prompt_limit_&&!operation_limit_)||!queue_budget_)return;
        try{
            namespace persist=roots::rax2::persist;
            namespace rp=roots::rax2::route_profile;
            namespace cache=roots::rax2::resident_cache;
            auto bytes=std::filesystem::file_size(path);
            std::ostringstream config;
            config<<base_identity_<<'|'<<route_<<'|'<<batch<<'|'<<session_->model().sequence_capacity()<<'|'<<prompt_limit_<<'|'<<operation_limit_
                  <<'|'<<profile_cap_<<'|'<<operation_disk_limit_<<'|'<<pool_->gpu_range;
            for(auto part:pool_->layout)config<<'|'<<part;
            auto id=cache::digest(config.str());
            auto directory=cache_root_/id;cache::private_directory(directory);
            persistent_=std::make_unique<persist::Store>(directory,0,0,prompt_limit_,profile_cap_,id,bytes,
                                                         std::filesystem::path{},mem::host_size(queue_budget_));
            auto saved=persistent_->restore_profile(profile_cap_);
            size_t restored=0;bool routes_restored=false;
            if(saved.size()>=12){
                uint32_t h[3];std::memcpy(h,saved.data(),12);
                if(h[0]==profile_magic&&h[1]<=rp::max_bytes&&h[1]<=saved.size()-12&&h[2]==saved.size()-12-h[1]&&
                   provider_->restore_qualified_routes(saved.data()+12,h[1])){
                    routes_restored=true;
                    if(h[2]){
                        std::vector<uint8_t> op(saved.begin()+12+h[1],saved.end());
                        restored=provider_->restore_operation_memo(op,pool_->allocations);
                    }
                }
            }
            // A complete route profile must precede all compatible
            // numerical checkpoints, for CPU, GPU and split execution.
            if(routes_restored&&prompt_limit_)persistent_->restore_kv(context,unsigned(session_->tokenizer().size()),
                [&](const auto& tokens,size_t count,const uint8_t* data,size_t n){
                    return session_->import_checkpoint(tokens,count,data,n);
                });
            if(operation_limit_&&operation_disk_limit_&&provider_->open_operation_disk(directory/"operations.rax",operation_disk_limit_,routes_restored,
                    [&]{const auto route=provider_->qualified_routes();return persist::checksum(route.data(),route.size());}(),mem::host_size(operation_queue_bytes_))){
                log<<"roots_rax_operation_disk=yes capacity_bytes="<<provider_->operation_memo().disk_capacity()
                   <<" indexed_records="<<provider_->operation_memo().disk_entries()<<std::endl;
                restored+=provider_->operation_memo().disk_entries();
                disk_profile_only_=true;
            }
            restored_operation_records_=restored;
            persistent_->mark_profile_restored(routes_restored);
            if(routes_restored){
                persisted_routes_=provider_->qualified_routes();
                persisted_op_revision_=provider_->operation_memo().revision();
            }
            log<<"roots_rax_persistent_cache=yes default_enabled=yes archive="<<(directory/"model.rax").string()
               <<" model_key="<<id<<" qualified_routes_restored="<<(routes_restored?"yes":"no")
               <<" kv_restored="<<persistent_->kv_restored()<<" operation_records_restored="<<restored<<std::endl;
        }catch(const std::exception& e){
            persistent_.reset();log<<"roots_rax_persistent_cache=no reason="<<e.what()<<std::endl;
        }
#else
        (void)path;(void)context;(void)batch;(void)log;
#endif
    }
    void save_memos()noexcept{
        if(!persistent_||persistent_->failed())return;
        try{
            namespace rp=roots::rax2::route_profile;
            auto routes=provider_->qualified_routes();
            auto op_revision=provider_->operation_memo().revision();
            auto prompt_revision=session_->checkpoint_revision();
            bool prompt_dirty=prompt_revision!=persisted_prompt_revision_;
            const bool disk_operations=provider_->operation_memo().disk_capacity()!=0;
            const bool fallback=disk_profile_only_&&!disk_operations;
            if(!disk_operations&&!fallback&&op_revision==persisted_op_revision_&&routes==persisted_routes_&&!prompt_dirty)return;
            if(routes!=persisted_routes_||(!disk_operations&&(fallback||op_revision!=persisted_op_revision_))){
                const auto cap=profile_cap_-12-routes.size();
                std::vector<uint8_t> data(12+routes.size());
                std::memcpy(data.data()+12,routes.data(),routes.size());
                if(!disk_operations)provider_->operation_memo().append_profile(data,mem::host_size(cap));
                uint32_t header[]{profile_magic,uint32_t(routes.size()),uint32_t(data.size()-12-routes.size())};
                std::memcpy(data.data(),header,12);
                // Transfer ownership of one snapshot to the asynchronous
                // writer instead of copying the full profile three times.
                if(!persistent_->profile(std::move(data),true))return;
                ++profile_requested_;
                persisted_routes_=std::move(routes);persisted_op_revision_=op_revision;disk_profile_only_=disk_operations;
            }
            if(disk_operations){
                // Publish variable records only after the numerical profile
                // they were computed under is durable. No large snapshot
                // is copied just because the RAM LRU evicted a record.
                if(!persistent_->wait_profile_flushed(profile_requested_))return;
                if(provider_->commit_operation_disk(roots::rax2::persist::checksum(persisted_routes_.data(),persisted_routes_.size())))persisted_op_revision_=op_revision;
            }
            if(prompt_dirty){
                bool ok=true;
                session_->visit_checkpoints([&](const auto& entry){
                    if(!persistent_->kv(entry.prefix(),entry.data(),entry.state_size(),true))ok=false;
                },persisted_prompt_revision_);
                if(ok)persisted_prompt_revision_=prompt_revision;
            }
            if(op_revision==persisted_op_revision_&&!prompt_dirty&&routes==persisted_routes_&&disk_operations)return;
            std::clog<<"roots_rax_persistent_cache_queued=yes operation_records="<<provider_->operation_memo().entries()
                     <<" prompt_memo_bytes="<<session_->prompt_memo_bytes()<<std::endl;
        }catch(const std::exception& e){std::clog<<"roots_rax_cache_save_failed="<<e.what()<<std::endl;}
    }
public:
    Resident(const std::filesystem::path& path,std::string_view selection,
             uint64_t requested_budget,unsigned threads,unsigned context,std::ostream& log=std::clog,const ResidentOptions& options={}){
        const auto select=ep::parse(selection);
        workers_=worker_count(threads);
        ram_free_=available_ram();
        budget_=ram_free_?ep::after_headroom(ram_free_,256*ep::mib):1536*ep::mib;
        if(requested_budget)budget_=std::min(budget_,requested_budget);
        if(select.device==ep::Device::cpu&&!select.automatic_budget)budget_=std::min(budget_,select.cap);
        GgufDirectory dir(path);Config config(dir,context);MemoryProfile profile(dir,config);
        profile.backend_limit=std::min(profile.backend_limit,std::clamp(options.max_batch,1u,2048u));
        profile.sequence_capacity(std::clamp(options.sequence_lanes,1u,8u));
        while(profile.lanes>1&&profile.fit(context,budget_,false,0,0)<profile.lanes)
            profile.sequence_capacity(profile.lanes-1);
        double fraction=0;uint64_t range=0,scratch=0,merge=0;
        bool save_plan=false;
        roots::rax2::route_profile::Routes probed_cpu_routes;
#ifdef ROOTS_MOBILE_VULKAN
        if(select.device!=ep::Device::cpu){
            try{device_=std::make_unique<dma::VulkanDevice>();}
            catch(const std::exception& e){if(select.device==ep::Device::gpu)throw;log<<"roots_rax_vulkan_unavailable="<<e.what()<<std::endl;}
            if(device_){
                gpu_free_=std::min(budget_,ep::after_headroom(device_->available_bytes(),64*ep::mib));
                if(!select.automatic_budget)gpu_free_=std::min(gpu_free_,select.cap);
                range=device_->storage_range();
            }
        }
#else
        if(select.device==ep::Device::gpu)throw std::runtime_error("Vulkan not built");
#endif
        initialize_identity(path,dir,selection,context,log,options);
#ifdef ROOTS_MOBILE_VULKAN
        if(device_){
            if(select.device==ep::Device::gpu)fraction=1;
            else if(gpu_free_){
                namespace cache=roots::rax2::resident_cache;
                const auto* retune=std::getenv("ROOTS_RAX_RETUNE");
                auto saved=retune&&std::string_view(retune)=="1"?std::optional<double>{}:cache::read_fraction(plan_path_);
                if(saved){
                    auto fit=profile.fit(context,budget_,*saved>0,gpu_free_,range);
                    if(*saved==0||(fit&&gpu_free_>=profile.gpu_scratch(fit,range)&&
                       uint64_t(profile.weights*(*saved))<=gpu_free_-profile.gpu_scratch(fit,range))){
                        fraction=*saved;log<<"roots_rax_device_profile=disk_hit gpu_fraction="<<fraction<<std::endl;
                    }else log<<"roots_rax_device_profile=temporary_cpu_spill reason=memory_headroom"<<std::endl;
                }else{
                    auto native_dir=cache_root_.empty()?std::filesystem::path{}:cache_root_/"native";
                    fraction=select_fraction(dir,*device_,workers_,gpu_free_,budget_,log,native_dir,&probed_cpu_routes);
                    save_plan=!plan_path_.empty();
                }
            }
            if(!fraction)device_.reset();
        }
#endif
        auto batch=profile.fit(context,budget_,fraction>0,gpu_free_,range);
        while(profile.lanes>1&&batch<profile.lanes){
            profile.sequence_capacity(profile.lanes-1);
            batch=profile.fit(context,budget_,fraction>0,gpu_free_,range);
        }
#ifdef ROOTS_MOBILE_VULKAN
        if(!batch&&device_&&select.elastic){
            log<<"roots_rax_elastic_spill=cpu reason=workspace_budget"<<std::endl;
            device_.reset();fraction=0;
            batch=profile.fit(context,budget_,false,0,0);
        }
#endif
        need(batch>0,"PLaMo packed model, KV and one microbatch exceed available memory; reduce context or increase memory budget");
        if(fraction>0)scratch=profile.gpu_scratch(batch,range);
        merge=profile.cpu_merge(batch,fraction>0);
        const auto ram_runtime=profile.fixed_ram+profile.per_token*batch;
        // Give caches only the space left after model, maximum-fit batch,
        // KV and native workspaces. Limits are accounting ceilings, not
        // allocations. No large memo table is zero-filled at startup.
        const auto spare=budget_-profile.weights-ram_runtime-scratch-merge-4*ep::mib;
        const bool disk=!cache_root_.empty();
        constexpr uint64_t route_reserve=roots::rax2::route_profile::max_bytes+12;
        // Queue plus two bounded serialization copies. Scale down instead
        // of refusing persistence just because 128 MiB is unavailable.
        const auto desired=disk?std::min<uint64_t>(192*ep::mib,spare/2):0;
        const auto disk_reserve=desired>=3*(route_reserve+256*1024)?desired:0;
        queue_budget_=disk_reserve/3;
        // Disk storage is a separate bounded tier, not a larger resident
        // allocation. Reserve metadata and read scratch in the RAM plan.
        uint64_t disk_index_reserve=0;
#ifdef __linux__
        if(disk_reserve){
            std::error_code ec;const auto free=std::filesystem::space(cache_root_,ec).available;
            const auto desired_ops=std::min<uint64_t>(1024*ep::mib,cache_limit("ROOTS_RAX_OPERATION_DISK_MIB",uint64_t(options.operation_disk_mib)*ep::mib));
            if(!ec&&free>256*ep::mib&&spare-disk_reserve>32*ep::mib){
                auto banks=std::min({desired_ops/(32*ep::mib),(free-256*ep::mib)/(32*ep::mib),(spare-disk_reserve)/(4*ep::mib)});
                if(banks){
                    // Bound immutable queued records separately from the RAM LRU.
                    const auto remaining=spare-disk_reserve-(banks+2)*ep::mib;
                    operation_queue_bytes_=std::min<uint64_t>(16*ep::mib,remaining/4);
                    if(operation_queue_bytes_>=3*ep::mib){
                        operation_disk_limit_=banks*32*ep::mib;
                        disk_index_reserve=(banks+2)*ep::mib+operation_queue_bytes_;
                    }else operation_queue_bytes_=0;
                }
            }
        }
#endif
        const auto available=spare-disk_reserve-disk_index_reserve;
        prompt_limit_=std::min(cache_limit("ROOTS_RAX_PROMPT_MEMO_MIB",uint64_t(std::clamp(options.prompt_memo_mib,1u,64u))*ep::mib),available/3);
        operation_limit_=std::min(cache_limit("ROOTS_RAX_OPERATION_MEMO_MIB",48*ep::mib),available-prompt_limit_);
        if(queue_budget_){
            prompt_limit_=std::min<uint64_t>(prompt_limit_,queue_budget_-256);
            operation_limit_=std::min<uint64_t>(operation_limit_,queue_budget_-route_reserve);
            profile_cap_=operation_limit_+route_reserve;
        }
        const auto weight_budget=budget_-ram_runtime-scratch-merge-prompt_limit_-operation_limit_-disk_reserve-disk_index_reserve;
        pool_=std::make_shared<er::Pool>();
        pool_->ram_cap=weight_budget;pool_->total_cap=weight_budget;
        pool_->fraction=fraction;pool_->spill=select.elastic;
        dma::map_ram(owner_,"ram",ram_runtime+4*ep::mib);
#ifdef ROOTS_MOBILE_VULKAN
        if(device_&&fraction>0){
            pool_->gpu=device_->weight_provider();
            pool_->gpu_cap=std::min(weight_budget,gpu_free_-scratch);
            pool_->gpu_range=range;
            if(pool_->gpu_cap){
                device_->map(owner_,"vk-scratch",scratch);
                provider_=std::make_unique<er::Provider>(owner_,workers_,*device_,"vk-scratch",scratch,range,
                    cache_root_.empty()?std::filesystem::path{}:cache_root_/"native");
                route_=fraction<1?"roots-rax-elastic-cpu-vulkan":"roots-rax-elastic-vulkan";
            }else{pool_->gpu.reset();pool_->fraction=0;}
        }
#endif
        if(!provider_)provider_=std::make_unique<er::Provider>(owner_,workers_);
        provider_->stable_cpu_routes(true);
        log<<"roots_rax_cpu_route_policy=stable_per_matrix_family i8mm_available="
           <<(roots::rax2::cpu::has_residual_i8mm()?"yes":"no")<<std::endl;
        if(!pool_->gpu&&!probed_cpu_routes.empty()){
            auto qualified=roots::rax2::route_profile::encode(probed_cpu_routes,{});
            if(provider_->restore_qualified_routes(qualified.data(),qualified.size()))
                log<<"roots_rax_probe_routes_reused="<<probed_cpu_routes.size()<<std::endl;
        }
        placement_=std::make_unique<er::Placement>(owner_,pool_);
        log<<"roots_rax_resident_plan=yes selection="<<selection<<" workers="<<workers_
           <<" ram_available="<<ram_free_<<" gpu_available="<<gpu_free_<<" budget="<<budget_
           <<" batch_capacity="<<batch<<" sequence_lanes="<<profile.lanes<<" gpu_weight_cap="<<pool_->gpu_cap
           <<" packed_bytes="<<profile.weights<<" workspace_bytes="<<ram_runtime+scratch+merge<<std::endl;
        session_=std::make_unique<Session>(path,owner_,"ram",*provider_,context,batch,
            [this](isa::dtype type,uint64_t cols){return placement_->endpoint(type,cols);},false,profile.lanes);
        session_->model().projection_memo_hint([this](unsigned total,unsigned decode){provider_->projection_memo_hint(total,decode);});
        if(prompt_limit_)session_->enable_prompt_memo(mem::host_size(prompt_limit_));
        provider_->enable_operation_memo(mem::host_size(operation_limit_),options.memo_decode_only,profile.lanes);
        if(pool_->gpu_used&&pool_->ram_used)route_="roots-rax-elastic-cpu-vulkan";
        if(!pool_->gpu_used)route_="roots-rax-cpu";
        log<<"roots_rax_resident_loaded=yes ram_weight_bytes="<<pool_->ram_used
           <<" gpu_weight_bytes="<<pool_->gpu_used<<" spills="<<pool_->spills<<" route="<<route_<<std::endl;
        log<<"roots_rax_memo_limits=yes prompt_limit_bytes="<<prompt_limit_
           <<" operation_limit_bytes="<<operation_limit_<<" operation_disk_limit_bytes="<<operation_disk_limit_<<" operation_writer_queue_bytes="<<operation_queue_bytes_<<" allocated_bytes=0"<<std::endl;
        if(save_plan&&(!fraction||pool_->gpu_used)&&!pool_->spills)
            log<<"roots_rax_device_profile="<<(roots::rax2::resident_cache::write_fraction(plan_path_,pool_->fraction)?"saved":"write_failed")
               <<" gpu_fraction="<<pool_->fraction<<std::endl;
        if(disk_reserve)initialize_archive(path,context,batch,log);
        else if(disk)log<<"roots_rax_persistent_cache=no reason=memory_headroom"<<std::endl;
    }
    ~Resident(){
        save_memos();
        if(provider_&&!provider_->drain_operation_disk()&&disk_profile_only_)save_memos();
    }
    Completion complete(const std::string& prompt,unsigned limit,const ProgressCallback& progress={},const TextCallback& text_callback={}){
        auto result=session_->complete(prompt,limit,progress,text_callback);
        const auto persist_start=std::chrono::steady_clock::now();
        save_memos();
        result.persist_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-persist_start).count();
        return result;
    }
    std::vector<Completion> complete_many(std::span<const std::string> prompts,std::span<const unsigned> limits,
            const Session::BatchTextCallback& text_callback={},const Session::BatchDoneCallback& done={}){
        auto results=session_->complete_many(prompts,limits,text_callback,done);
        const auto start=std::chrono::steady_clock::now();save_memos();
        const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        for(auto& result:results)result.persist_ms=elapsed;
        return results;
    }
    Session& session(){return *session_;}
    const std::string& route()const{return route_;}
    const er::Pool& memory()const{return *pool_;}
    const er::Provider& execution()const{return *provider_;}
    unsigned workers()const{return workers_;}
    bool persistent_cache_enabled()const{return persistent_&&!persistent_->failed();}
    uint64_t restored_checkpoints()const{return persistent_?persistent_->kv_restored():0;}
    size_t restored_operation_records()const{return restored_operation_records_;}
};
}
