#pragma once
// Optional adapter. The core does not include or link Vulkan.
#include "memory-fabric.h"
#include <vulkan/vulkan.h>
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace roots::memory {
inline void vk_check(VkResult r) {
    if(r!=VK_SUCCESS) throw std::runtime_error("Vulkan memory fabric: "+std::to_string(static_cast<int>(r)));
}
// Caller owns the physical/logical device and must keep them alive longer
// than the fabric. All use of these buffers is exclusive to the fabric.
// Native callbacks must submit, synchronize, and make GPU writes visible
// to host reads before returning. No external asynchronous use is allowed.
class vulkan_allocation final : public allocation {
    VkDevice device_;
    VkBuffer buffer_=VK_NULL_HANDLE;
    VkDeviceMemory memory_=VK_NULL_HANDLE;
    void* mapping_=nullptr;
    bytes size_;
    void cleanup() noexcept {
        if(mapping_) vkUnmapMemory(device_,memory_);
        if(buffer_) vkDestroyBuffer(device_,buffer_,nullptr);
        if(memory_) vkFreeMemory(device_,memory_,nullptr);
    }
public:
    vulkan_allocation(VkPhysicalDevice physical,VkDevice device,bytes n)
        :device_(device),size_(n) {
        host_size(n);
        if(!physical || !device || !n) throw std::invalid_argument("invalid Vulkan allocation");
        try {
            VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=n;
            b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            vk_check(vkCreateBuffer(device_,&b,nullptr,&buffer_));
            VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,buffer_,&req);
            VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical,&props);
            const auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t type=props.memoryTypeCount;
            for(uint32_t i=0;i<props.memoryTypeCount;++i)
                if((req.memoryTypeBits&(uint32_t(1)<<i)) && (props.memoryTypes[i].propertyFlags&flags)==flags) {type=i;break;}
            if(type==props.memoryTypeCount) throw std::runtime_error("no coherent host-visible device-local Vulkan memory");
            VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;a.allocationSize=req.size;a.memoryTypeIndex=type;
            vk_check(vkAllocateMemory(device_,&a,nullptr,&memory_));
            vk_check(vkBindBufferMemory(device_,buffer_,memory_,0));
            vk_check(vkMapMemory(device_,memory_,0,n,0,&mapping_));
        } catch(...) {cleanup();throw;}
    }
    vulkan_allocation(const vulkan_allocation&)=delete;
    vulkan_allocation& operator=(const vulkan_allocation&)=delete;
    ~vulkan_allocation() override {cleanup();}
    VkBuffer buffer() const noexcept {return buffer_;}
    VkDevice device() const noexcept {return device_;}
    void* mapped_write(bytes o,bytes n) override {check_range(size_,o,n);return static_cast<unsigned char*>(mapping_)+host_size(o);}
    void finish_mapped_write() noexcept override {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_sfence();
#endif
    }
    void read(bytes o,void* p,std::size_t n) override {
        check_range(size_,o,n);if(n)std::memcpy(p,static_cast<const unsigned char*>(mapping_)+host_size(o),n);
    }
    void write(bytes o,const void* p,std::size_t n) override {
        check_range(size_,o,n);if(n)std::memcpy(static_cast<unsigned char*>(mapping_)+host_size(o),p,n);
#if defined(_M_X64) || defined(__x86_64__)
        _mm_sfence();
#endif
    }
};
class vulkan_provider final : public provider {
    VkPhysicalDevice physical_;
    VkDevice device_;
public:
    vulkan_provider(VkPhysicalDevice physical,VkDevice device):physical_(physical),device_(device) {
        if(!physical || !device) throw std::invalid_argument("invalid Vulkan device");
    }
    address_space space() const noexcept override {return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override {return std::make_unique<vulkan_allocation>(physical_,device_,n);}
};
}
