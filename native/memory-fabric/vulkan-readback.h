#pragma once
// GPU-executed readback into reusable cached system memory. No BAR reads
// for aligned ranges; no claim of physical peer DMA or copy-engine selection.
#include "memory-fabric.h"
#include <vulkan/vulkan.h>
#include <chrono>
#include <exception>
namespace roots::memory {
inline void vk_check(VkResult r) {
    if(r!=VK_SUCCESS) throw std::runtime_error("Vulkan memory fabric: "+std::to_string(static_cast<int>(r)));
}
// Queue/family must support transfer, and be exclusively synchronized by
// the caller (including other contexts). Source must be owned by that
// family and all prior native GPU use completed. Device outlives context.
// This context serializes its own use, not external queue submissions.
class vulkan_readback_context {
public:
    struct metrics {bytes copied=0,submissions=0;double submit_ms=0,wait_ms=0,memcpy_ms=0;};
private:
    using clock=std::chrono::steady_clock;
    static double elapsed(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    struct slot {
        VkBuffer buffer=VK_NULL_HANDLE;
        VkDeviceMemory memory=VK_NULL_HANDLE;
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        VkFence fence=VK_NULL_HANDLE;
        void* mapping=nullptr;
        bool coherent=false,pending=false;
        bytes offset=0,length=0;
    };
    VkDevice device_;
    VkQueue queue_;
    bytes chunk_;
    VkCommandPool pool_=VK_NULL_HANDLE;
    std::vector<slot> slots_;
    mutable std::mutex mutex_;
    metrics totals_{};
    bool failed_=false;
    void drain() noexcept {
        for(auto& s:slots_)if(s.pending){
            auto r=vkWaitForFences(device_,1,&s.fence,VK_TRUE,UINT64_MAX);
            if(r!=VK_SUCCESS)(void)vkDeviceWaitIdle(device_);
            s.pending=false;
        }
    }
    void cleanup() noexcept {
        drain();
        for(auto& s:slots_){
            if(s.mapping)vkUnmapMemory(device_,s.memory);
            if(s.fence)vkDestroyFence(device_,s.fence,nullptr);
            if(s.buffer)vkDestroyBuffer(device_,s.buffer,nullptr);
            if(s.memory)vkFreeMemory(device_,s.memory,nullptr);
        }
        if(pool_)vkDestroyCommandPool(device_,pool_,nullptr);
    }
    void submit(slot& s,VkBuffer source,bytes source_offset,bytes dest_offset,bytes n) {
        auto start=clock::now();
        vk_check(vkResetFences(device_,1,&s.fence));
        vk_check(vkResetCommandBuffer(s.cmd,0));
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(s.cmd,&begin));
        VkBufferMemoryBarrier ready{};ready.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_MEMORY_WRITE_BIT;ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        ready.srcQueueFamilyIndex=ready.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        ready.buffer=source;ready.offset=source_offset;ready.size=n;
        vkCmdPipelineBarrier(s.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&ready,0,nullptr);
        VkBufferCopy range{source_offset,0,n};vkCmdCopyBuffer(s.cmd,source,s.buffer,1,&range);
        VkBufferMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        done.srcQueueFamilyIndex=done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;done.buffer=s.buffer;done.offset=0;done.size=n;
        vkCmdPipelineBarrier(s.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&done,0,nullptr);
        vk_check(vkEndCommandBuffer(s.cmd));
        VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&s.cmd;
        const auto r=vkQueueSubmit(queue_,1,&si,s.fence);
        if(r!=VK_SUCCESS){(void)vkDeviceWaitIdle(device_);vk_check(r);}
        s.pending=true;s.offset=dest_offset;s.length=n;
        ++totals_.submissions;totals_.submit_ms+=elapsed(start);
    }
    void finish(slot& s,unsigned char* dest){
        auto start=clock::now();
        vk_check(vkWaitForFences(device_,1,&s.fence,VK_TRUE,UINT64_MAX));s.pending=false;
        if(!s.coherent){VkMappedMemoryRange r{};r.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;r.memory=s.memory;r.offset=0;r.size=VK_WHOLE_SIZE;vk_check(vkInvalidateMappedMemoryRanges(device_,1,&r));}
        totals_.wait_ms+=elapsed(start);start=clock::now();
        std::memcpy(dest+host_size(s.offset),s.mapping,host_size(s.length));
        totals_.memcpy_ms+=elapsed(start);totals_.copied+=s.length;
    }
public:
    vulkan_readback_context(VkPhysicalDevice physical,VkDevice d,VkQueue q,uint32_t family,bytes chunk=16ull*1024*1024,unsigned depth=2)
        :device_(d),queue_(q),chunk_(chunk){
        if(!physical||!d||!q||chunk<4096||chunk>64ull*1024*1024||chunk%4||!depth||depth>8||chunk*depth>256ull*1024*1024)
            throw std::invalid_argument("readback chunk/depth: 4 KiB..64 MiB, 1..8 slots, max 256 MiB");
        try{
            slots_.resize(depth);
            VkCommandPoolCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;pi.queueFamilyIndex=family;
            vk_check(vkCreateCommandPool(d,&pi,nullptr,&pool_));
            VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical,&props);
            for(auto& s:slots_){
                VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=chunk_;b.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
                vk_check(vkCreateBuffer(d,&b,nullptr,&s.buffer));
                VkMemoryRequirements req{};vkGetBufferMemoryRequirements(d,s.buffer,&req);
                uint32_t type=UINT32_MAX;int best=-1;
                for(uint32_t i=0;i<props.memoryTypeCount;++i){
                    auto flags=props.memoryTypes[i].propertyFlags;
                    const auto required=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                    if(!(req.memoryTypeBits&(1u<<i))||(flags&required)!=required||(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))continue;
                    int score=(flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)?1:0;
                    if(score>best){best=score;type=i;}
                }
                if(type==UINT32_MAX)throw std::runtime_error("no cached non-device-local Vulkan readback memory");
                s.coherent=(props.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)!=0;
                VkMemoryAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.allocationSize=req.size;ai.memoryTypeIndex=type;
                vk_check(vkAllocateMemory(d,&ai,nullptr,&s.memory));vk_check(vkBindBufferMemory(d,s.buffer,s.memory,0));
                vk_check(vkMapMemory(d,s.memory,0,VK_WHOLE_SIZE,0,&s.mapping));
                VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=pool_;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
                vk_check(vkAllocateCommandBuffers(d,&ca,&s.cmd));
                VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;vk_check(vkCreateFence(d,&fi,nullptr,&s.fence));
            }
        }catch(...){cleanup();throw;}
    }
    ~vulkan_readback_context(){cleanup();}
    vulkan_readback_context(const vulkan_readback_context&)=delete;
    vulkan_readback_context& operator=(const vulkan_readback_context&)=delete;
    VkDevice device() const noexcept{return device_;}
    bytes staging_bytes() const noexcept{return chunk_*slots_.size();}
    metrics stats() const {std::lock_guard<std::mutex> l(mutex_);return totals_;}
    // Caller validates source bounds. All submitted commands finish before
    // return. Submit the next chunk after recycling a completed slot;
    // other queued chunks can execute during the host memcpy.
    void read(VkBuffer source,bytes offset,void* destination,bytes n){
        if(!source||!destination||!n||offset%4||n%4||n>UINT64_MAX-offset)throw std::invalid_argument("aligned readback range required");
        host_size(n);
        std::lock_guard<std::mutex> l(mutex_);
        if(failed_)throw std::runtime_error("readback context failed; recreate it");
        auto* dest=static_cast<unsigned char*>(destination);
        try{
            bytes issued=0;std::size_t head=0,tail=0,pending=0;
            auto enqueue=[&]{auto k=std::min(chunk_,n-issued);submit(slots_[tail],source,offset+issued,issued,k);issued+=k;tail=(tail+1)%slots_.size();++pending;};
            while(issued<n&&pending<slots_.size())enqueue();
            while(pending){
                finish(slots_[head],dest);head=(head+1)%slots_.size();--pending;
                if(issued<n)enqueue();
            }
        }catch(...){failed_=true;drain();throw;}
    }
};
}
