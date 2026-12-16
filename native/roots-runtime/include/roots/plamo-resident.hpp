#pragma once
// The same resident owner is used by the API and the command-line runner.
// Roots retains the model graph, tokenization, packed weights and fabric.
#include "roots/plamo3.hpp"
#include "roots/rax-elastic.hpp"
#ifdef ROOTS_MOBILE_VULKAN
#include "roots/plamo-device.hpp"
#endif
#include <fstream>
#include <iostream>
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
    const unsigned cores=std::clamp(std::thread::hardware_concurrency(),1u,64u);
#ifdef __linux__
    // Prefer the number of fast cores, rather than waking every LITTLE core.
    std::vector<uint64_t> capacity;
    for(unsigned i=0;i<cores;++i){
        std::ifstream in("/sys/devices/system/cpu/cpu"+std::to_string(i)+"/cpu_capacity");
        uint64_t c=0;if(in>>c&&c)capacity.push_back(c);
    }
    if(!capacity.empty()){
        auto peak=*std::max_element(capacity.begin(),capacity.end());
        return std::clamp(unsigned(std::count_if(capacity.begin(),capacity.end(),
            [peak](auto x){return x*4>=peak*3;})),1u,8u);
    }
#endif
    return std::clamp((cores+1)/2,1u,8u);
}
struct MemoryProfile{
    uint64_t weights=0,fixed_ram=0,per_token=0,max_cols=0,max_rows=0,max_elements=0,vocab=0;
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
            fixed_ram+=uint64_t(nk)*stride*h*8;
        }
        per_token=(3ull*c.dim+maxqkv+3*maxheads*c.head+3*maxff)*4;
        const uint64_t largest=std::max({uint64_t(c.dim),maxqkv,maxheads*c.head,2*maxff});
        backend_limit=unsigned(std::min<uint64_t>({2048,isa::max_work/largest,
            isa::max_program_work/std::max<uint64_t>(1,max_elements)}));
    }
    uint64_t gpu_scratch(unsigned batch,uint64_t range)const{
        const auto x=std::min(range,max_cols*batch*4);
        const auto y=std::min(range,std::max(max_rows*batch,vocab)*4);
        return x+y;
    }
    uint64_t cpu_merge(unsigned batch,bool gpu)const{
        // CPU candidate/reference output and two-digit activation workspace;
        // the split path additionally needs a contiguous row-chunk result.
        return std::max(max_rows*batch,vocab)*4*(gpu?2:1)+max_cols*batch*3;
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
        unsigned workers,uint64_t gpu_budget,uint64_t total_budget,std::ostream& log){
    try{
        auto spec=dir.matrix("blk.0.ffn_up.weight");
        constexpr unsigned batch=32;
        auto scratch=uint64_t(batch)*(spec.rows+spec.cols)*4;
        auto bytes=ep::padded(spec.bytes)+scratch;
        if(bytes>gpu_budget||bytes>total_budget||spec.bytes>device.storage_range())return 0;
        ProbeResult cpu,gpu,mixed_result;
        {
            mem::fabric f;dma::map_ram(f,"ram",scratch);
            auto pool=std::make_shared<er::Pool>();pool->ram_cap=pool->total_cap=ep::padded(spec.bytes);
            er::Placement place(f,pool);er::Provider p(f,workers);
            cpu=projection_probe(dir,spec,f,"ram",p,place.endpoint(spec.type,spec.cols));
        }
        {
            mem::fabric f;device.map(f,"vk",bytes);dma::MixedRaxVulkanProvider p(device,"vk",true,workers);
            gpu=projection_probe(dir,spec,f,"vk",p);
            if(p.gpu_calls()!=8||!probe_parity(cpu,gpu))return 0;
        }
        // Approximate interactive request: one microbatch and eight decode
        // steps. A mixed candidate must beat BOTH single-endpoint routes.
        const auto cost=[](const ProbeResult& p){return p.ms[1]+8*p.ms[0];};
        const double c=cost(cpu),g=cost(gpu);
        double fraction=g<c?1:0;
        double joint_ms=0;
        if(c>0&&g>0&&std::max(c,g)<4*std::min(c,g)){
            double candidate=std::clamp(c/(c+g),.15,.85);
            mem::fabric f;dma::map_ram(f,"ram",scratch);device.map(f,"vk-scratch",scratch);
            auto pool=std::make_shared<er::Pool>();pool->gpu=device.weight_provider();
            pool->ram_cap=pool->gpu_cap=ep::padded(spec.bytes)+4096;pool->total_cap=pool->ram_cap;
            pool->gpu_range=device.storage_range();pool->fraction=candidate;
            er::Placement place(f,pool);
            er::Provider p(f,workers,device,"vk-scratch",scratch,device.storage_range());
            mixed_result=projection_probe(dir,spec,f,"ram",p,place.endpoint(spec.type,spec.cols));
            joint_ms=cost(mixed_result);
            if(p.overlap_calls()&&probe_parity(cpu,mixed_result)&&joint_ms<.95*std::min(c,g))fraction=candidate;
        }
        log<<"roots_rax_device_probe=yes cpu_decode_ms="<<cpu.ms[0]<<" gpu_decode_ms="<<gpu.ms[0]
           <<" cpu_prefill32_ms="<<cpu.ms[1]<<" gpu_prefill32_ms="<<gpu.ms[1]
           <<" mixed_estimated_ms="<<joint_ms<<" gpu_fraction="<<fraction<<std::endl;
        return fraction;
    }catch(const std::exception& e){
        log<<"roots_rax_device_probe_failed="<<e.what()<<" selected=cpu"<<std::endl;return 0;
    }
}
#endif
class Resident {
#ifdef ROOTS_MOBILE_VULKAN
    std::unique_ptr<dma::VulkanDevice> device_;
#endif
    mem::fabric owner_;
    std::shared_ptr<er::Pool> pool_;
    std::unique_ptr<er::Placement> placement_;
    std::unique_ptr<er::Provider> provider_;
    std::unique_ptr<Session> session_;
    std::string route_="roots-rax-cpu";
    uint64_t budget_=0,ram_free_=0,gpu_free_=0;
    unsigned workers_=0;
public:
    Resident(const std::filesystem::path& path,std::string_view selection,
             uint64_t requested_budget,unsigned threads,unsigned context,std::ostream& log=std::clog){
        const auto select=ep::parse(selection);
        workers_=worker_count(threads);
        ram_free_=available_ram();
        budget_=ram_free_?ep::after_headroom(ram_free_,256*ep::mib):1536*ep::mib;
        if(requested_budget)budget_=std::min(budget_,requested_budget);
        if(select.device==ep::Device::cpu&&!select.automatic_budget)budget_=std::min(budget_,select.cap);
        GgufDirectory dir(path);Config config(dir,context);MemoryProfile profile(dir,config);
        double fraction=0;uint64_t range=0,scratch=0,merge=0;
#ifdef ROOTS_MOBILE_VULKAN
        if(select.device!=ep::Device::cpu){
            try{device_=std::make_unique<dma::VulkanDevice>();}
            catch(const std::exception& e){if(select.device==ep::Device::gpu)throw;log<<"roots_rax_vulkan_unavailable="<<e.what()<<std::endl;}
            if(device_){
                gpu_free_=std::min(budget_,ep::after_headroom(device_->available_bytes(),64*ep::mib));
                if(!select.automatic_budget)gpu_free_=std::min(gpu_free_,select.cap);
                range=device_->storage_range();
                if(select.device==ep::Device::gpu)fraction=1;
                else if(gpu_free_)fraction=select_fraction(dir,*device_,workers_,gpu_free_,budget_,log);
                if(!fraction)device_.reset();
            }
        }
#else
        if(select.device==ep::Device::gpu)throw std::runtime_error("Vulkan not built");
#endif
        auto batch=profile.fit(context,budget_,fraction>0,gpu_free_,range);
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
        const auto weight_budget=budget_-ram_runtime-scratch-merge;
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
                provider_=std::make_unique<er::Provider>(owner_,workers_,*device_,"vk-scratch",scratch,range);
                route_=fraction<1?"roots-rax-elastic-cpu-vulkan":"roots-rax-elastic-vulkan";
            }else{pool_->gpu.reset();pool_->fraction=0;}
        }
#endif
        if(!provider_)provider_=std::make_unique<er::Provider>(owner_,workers_);
        placement_=std::make_unique<er::Placement>(owner_,pool_);
        log<<"roots_rax_resident_plan=yes selection="<<selection<<" workers="<<workers_
           <<" ram_available="<<ram_free_<<" gpu_available="<<gpu_free_<<" budget="<<budget_
           <<" batch_capacity="<<batch<<" gpu_weight_cap="<<pool_->gpu_cap
           <<" packed_bytes="<<profile.weights<<" workspace_bytes="<<ram_runtime+scratch+merge<<std::endl;
        session_=std::make_unique<Session>(path,owner_,"ram",*provider_,context,batch,
            [this](isa::dtype type,uint64_t cols){return placement_->endpoint(type,cols);});
        if(pool_->gpu_used&&pool_->ram_used)route_="roots-rax-elastic-cpu-vulkan";
        if(!pool_->gpu_used)route_="roots-rax-cpu";
        log<<"roots_rax_resident_loaded=yes ram_weight_bytes="<<pool_->ram_used
           <<" gpu_weight_bytes="<<pool_->gpu_used<<" spills="<<pool_->spills<<" route="<<route_<<std::endl;
    }
    Session& session(){return *session_;}
    const std::string& route()const{return route_;}
    const er::Pool& memory()const{return *pool_;}
    const er::Provider& execution()const{return *provider_;}
    unsigned workers()const{return workers_;}
};
}
