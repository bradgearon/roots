#pragma once
// Optional adapter. The core does not include or link Vulkan.
#include "vulkan-readback.h"
#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#endif

namespace roots::memory {
using vulkan_native_copy = std::function<bool(allocation&,bytes,allocation&,bytes,bytes)>;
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
    vulkan_native_copy copy_;
    std::shared_ptr<vulkan_readback_context> readback_;
    void cleanup() noexcept {
        if(mapping_) vkUnmapMemory(device_,memory_);
        if(buffer_) vkDestroyBuffer(device_,buffer_,nullptr);
        if(memory_) vkFreeMemory(device_,memory_,nullptr);
    }
public:
    vulkan_allocation(VkPhysicalDevice physical,VkDevice device,bytes n,std::shared_ptr<vulkan_readback_context> readback={},bool unmapped_local=false,vulkan_native_copy copy={})
        :device_(device),size_(n),copy_(std::move(copy)),readback_(std::move(readback)) {
        host_size(n);
        if(!physical || !device || !n || (readback_&&readback_->device()!=device)) throw std::invalid_argument("invalid Vulkan allocation");
        try {
            VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=n;
            b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            vk_check(vkCreateBuffer(device_,&b,nullptr,&buffer_));
            VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,buffer_,&req);
            VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical,&props);
            const auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            uint32_t type=props.memoryTypeCount;
            for(uint32_t i=0;i<props.memoryTypeCount;++i) {
                if(!(req.memoryTypeBits&(uint32_t(1)<<i)))continue;
                const auto f=props.memoryTypes[i].propertyFlags;
                if(unmapped_local) {
                    if((f&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&!(f&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&
                       (props.memoryHeaps[props.memoryTypes[i].heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)){type=i;break;}
                } else if((f&flags)==flags){
                    if(type==props.memoryTypeCount)type=i;
                    if(f&VK_MEMORY_PROPERTY_HOST_CACHED_BIT){type=i;break;}
                }
            }
            if(type==props.memoryTypeCount) throw std::runtime_error(unmapped_local?
                "no non-host-visible device-local Vulkan memory":"no coherent host-visible device-local Vulkan memory");
            VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;a.allocationSize=req.size;a.memoryTypeIndex=type;
            vk_check(vkAllocateMemory(device_,&a,nullptr,&memory_));
            vk_check(vkBindBufferMemory(device_,buffer_,memory_,0));
            if(!unmapped_local)vk_check(vkMapMemory(device_,memory_,0,n,0,&mapping_));
        } catch(...) {cleanup();throw;}
    }
    vulkan_allocation(const vulkan_allocation&)=delete;
    vulkan_allocation& operator=(const vulkan_allocation&)=delete;
    ~vulkan_allocation() override {cleanup();}
    bool copy_from(allocation& src,bytes so,bytes dst,bytes n) override {
        check_range(size_,dst,n);return copy_&&copy_(src,so,*this,dst,n);
    }
    bytes size() const noexcept {return size_;}
    VkBuffer buffer() const noexcept {return buffer_;}
    VkDevice device() const noexcept {return device_;}
    void* mapped_write(bytes o,bytes n) override {check_range(size_,o,n);return mapping_?static_cast<unsigned char*>(mapping_)+host_size(o):nullptr;}
    void finish_mapped_write() noexcept override {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_sfence();
#endif
    }
    void read(bytes o,void* p,std::size_t n) override {
        check_range(size_,o,n);if(!n)return;
        if(!mapping_)throw std::runtime_error("native-only Vulkan allocation does not support host reads");
        auto* out=static_cast<unsigned char*>(p);
        const auto* mapped=static_cast<const unsigned char*>(mapping_);
        if(!readback_){std::memcpy(out,mapped+host_size(o),n);return;}
        // Copy the aligned interior using GPU commands. Keep arbitrary byte
        // ranges supported without reading outside the allocation; at most
        // six edge bytes use the original host-visible mapping.
        const auto head=std::min<std::size_t>(n,(4-o%4)%4);
        if(head)std::memcpy(out,mapped+host_size(o),head);
        const auto middle=(n-head)/4*4;
        if(middle){finish_mapped_write();readback_->read(buffer_,o+head,out+head,middle);}
        const auto tail=n-head-middle;
        if(tail)std::memcpy(out+head+middle,mapped+host_size(o)+head+middle,tail);
    }
    void write(bytes o,const void* p,std::size_t n) override {
        check_range(size_,o,n);if(n&&!mapping_)throw std::runtime_error("native-only Vulkan allocation does not support host writes");
        if(n)std::memcpy(static_cast<unsigned char*>(mapping_)+host_size(o),p,n);
#if defined(_M_X64) || defined(__x86_64__)
        _mm_sfence();
#endif
    }
};
class vulkan_provider final : public provider {
    VkPhysicalDevice physical_;
    VkDevice device_;
    std::shared_ptr<vulkan_readback_context> readback_;
    bool unmapped_local_;
    vulkan_native_copy copy_;
public:
    vulkan_provider(VkPhysicalDevice physical,VkDevice device,std::shared_ptr<vulkan_readback_context> readback={},bool unmapped_local=false,vulkan_native_copy copy={}):physical_(physical),device_(device),readback_(std::move(readback)),unmapped_local_(unmapped_local),copy_(std::move(copy)) {
        if(!physical || !device || (readback_&&readback_->device()!=device)) throw std::invalid_argument("invalid Vulkan device");
    }
    address_space space() const noexcept override {return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override {return std::make_unique<vulkan_allocation>(physical_,device_,n,readback_,unmapped_local_,copy_);}
};
}
