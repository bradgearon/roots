#pragma once
// Optional Vulkan mapping for the same Roots C++ ABI. No ggml or llama.
// Caller owns the VkDevice, its queue and synchronization/lifetime. The
// provider accepts only coherent, device-local, host-visible memory.
#include "roots/dma.hpp"
#include "vulkan-copy.h"
namespace roots::runtime::dma {
inline void map_vulkan(mem::fabric& owner,const std::string& endpoint,
                       VkPhysicalDevice physical,VkDevice device,
                       VkQueue queue,uint32_t family,uint64_t budget){
    auto copy=std::make_shared<mem::vulkan_copy_context>(device,queue,family);
    owner.add_device(endpoint,std::make_shared<mem::vulkan_provider>(
        physical,device,nullptr,false,
        [copy](mem::allocation& src,mem::bytes so,mem::allocation& dst,mem::bytes at,mem::bytes n){
            return copy->copy_allocations(src,so,dst,at,n);
        }),budget);
}
// CPU reference over coherent Vulkan allocations; not GPU compute. Existing
// tensor assembly executes directly on the mapped bytes, without staging.
// All device work and visibility barriers must retire before entry. The
// owner must serialize these spans and every external use of the VkQueue.
class MappedVulkanReference final:public mixed::TensorProvider {
    VkDevice device_;
    std::string endpoint_;
public:
    MappedVulkanReference(VkDevice d,std::string endpoint):device_(d),endpoint_(std::move(endpoint)){
        if(!d||endpoint_.empty())throw std::invalid_argument("Vulkan mapping");
    }
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& bindings)const override{
        (void)isa::validate(t.program);
        return std::all_of(bindings.begin(),bindings.end(),[&](const auto& b){
            return b.base.space==mem::address_space::system_memory||
                (b.base.space==mem::address_space::device_memory&&b.base.hardware_id==endpoint_);
        });
    }
    void execute(mem::fabric& owner,const mixed::Tensor& t,const std::vector<mixed::Binding>& bindings)override{
        if(!supports(t,bindings))throw std::invalid_argument("unmapped Vulkan tensor endpoint");
        std::vector<mem::fabric::native_binding> request;
        for(auto& b:bindings)request.push_back({b.base,b.extent,b.writable});
        owner.with_allocations(request,[&](const auto& spans){
            std::vector<isa::host_binding> host;
            for(size_t i=0;i<spans.size();++i){
                const auto& s=spans[i];void* p=nullptr;
                if(bindings[i].base.space==mem::address_space::system_memory)
                    p=s.data->direct_host_destination(s.offset,s.length);
                else{
                    auto off=s.offset;auto& backing=mem::backing_allocation(*s.data,off);
                    auto* a=dynamic_cast<mem::vulkan_allocation*>(&backing);
                    if(!a||a->device()!=device_)throw std::invalid_argument("Vulkan allocation owner mismatch");
                    p=s.data->mapped_write(s.offset,s.length);
                }
                if(!p)throw std::runtime_error("noncoherent or unmapped tensor allocation");
                host.push_back({bindings[i].object,static_cast<unsigned char*>(p),s.length,bindings[i].writable});
            }
            struct Finish{
                const std::vector<mixed::Binding>& bindings;const std::vector<mem::fabric::native_span>& spans;
                ~Finish(){for(size_t i=0;i<bindings.size();++i)if(bindings[i].writable)spans[i].data->finish_mapped_write();}
            } finish{bindings,spans};
            isa::execute_reference(t.program,host,t.fuse);
        });
    }
};
}
