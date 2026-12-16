#pragma once
#include "storage-array-pipe.h"
#include "vulkan-readback.h"
namespace roots::memory::array_pipe {
// Conservative same-family adapter. The destination must be owned by
// the supplied compute-capable queue family, with TRANSFER_DST and the
// consumer's usage flags. The caller shares queue_submission with graph
// submissions. Dedicated transfer-family ownership requires a different
// adapter (the existing native Vulkan ingress ring supports that path).
class vulkan_sink_state {
    VkDevice device_;VkQueue queue_;VkBuffer dest_;
    bytes capacity_,chunk_;
    std::shared_ptr<std::mutex> queue_submission_;
    VkBuffer staging_=VK_NULL_HANDLE;
    VkDeviceMemory memory_=VK_NULL_HANDLE;
    VkCommandPool pool_=VK_NULL_HANDLE;
    VkCommandBuffer cmd_=VK_NULL_HANDLE;
    VkFence fence_=VK_NULL_HANDLE;
    void* mapping_=nullptr;
    bool coherent_=false,failed_=false;
    void cleanup()noexcept{
        if(mapping_)vkUnmapMemory(device_,memory_);
        if(fence_)vkDestroyFence(device_,fence_,nullptr);
        if(pool_)vkDestroyCommandPool(device_,pool_,nullptr);
        if(staging_)vkDestroyBuffer(device_,staging_,nullptr);
        if(memory_)vkFreeMemory(device_,memory_,nullptr);
    }
public:
    vulkan_sink_state(VkPhysicalDevice physical,VkDevice device,VkQueue queue,uint32_t family,
                      VkBuffer dest,bytes capacity,bytes chunk,std::shared_ptr<std::mutex> submission)
        :device_(device),queue_(queue),dest_(dest),capacity_(capacity),chunk_(chunk),queue_submission_(std::move(submission)){
        if(!physical||!device||!queue||!dest||!capacity||capacity%4||!chunk||chunk%4||
           chunk>64*striped::mib||!queue_submission_)throw std::invalid_argument("Vulkan array sink");
        uint32_t families=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,nullptr);
        std::vector<VkQueueFamilyProperties> props(families);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,props.data());
        if(family>=families||!props[family].queueCount||!(props[family].queueFlags&VK_QUEUE_COMPUTE_BIT))
            throw std::invalid_argument("Vulkan array sink requires compute queue family");
        try{
            VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=chunk;
            b.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            vk_check(vkCreateBuffer(device_,&b,nullptr,&staging_));
            VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,staging_,&req);
            VkPhysicalDeviceMemoryProperties mp{};vkGetPhysicalDeviceMemoryProperties(physical,&mp);
            uint32_t type=UINT32_MAX;int best=-1;
            for(uint32_t i=0;i<mp.memoryTypeCount;++i){
                const auto flags=mp.memoryTypes[i].propertyFlags;
                if(!(req.memoryTypeBits&(1u<<i))||!(flags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))continue;
                const int score=(!(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?2:0)+((flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)?1:0);
                if(score>best){best=score;type=i;}
            }
            if(type==UINT32_MAX)throw std::runtime_error("Vulkan array staging memory unavailable");
            coherent_=(mp.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)!=0;
            VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;a.allocationSize=req.size;a.memoryTypeIndex=type;
            vk_check(vkAllocateMemory(device_,&a,nullptr,&memory_));
            vk_check(vkBindBufferMemory(device_,staging_,memory_,0));
            vk_check(vkMapMemory(device_,memory_,0,VK_WHOLE_SIZE,0,&mapping_));
            VkCommandPoolCreateInfo p{};p.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            p.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;p.queueFamilyIndex=family;
            vk_check(vkCreateCommandPool(device_,&p,nullptr,&pool_));
            VkCommandBufferAllocateInfo c{};c.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            c.commandPool=pool_;c.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;c.commandBufferCount=1;
            vk_check(vkAllocateCommandBuffers(device_,&c,&cmd_));
            VkFenceCreateInfo f{};f.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vk_check(vkCreateFence(device_,&f,nullptr,&fence_));
        }catch(...){cleanup();throw;}
    }
    vulkan_sink_state(const vulkan_sink_state&)=delete;
    ~vulkan_sink_state(){cleanup();}
    void write(bytes at,const void* data,size_t n){
        check_range(capacity_,at,n);
        if(failed_||!data||!n||at%4||n%4||n>chunk_)throw std::invalid_argument("Vulkan array write");
        try{
            std::memcpy(mapping_,data,n);
            if(!coherent_){
                VkMappedMemoryRange r{};r.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;r.memory=memory_;r.size=VK_WHOLE_SIZE;
                vk_check(vkFlushMappedMemoryRanges(device_,1,&r));
            }
            vk_check(vkResetFences(device_,1,&fence_));vk_check(vkResetCommandBuffer(cmd_,0));
            VkCommandBufferBeginInfo b{};b.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;b.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_,&b));
            VkBufferCopy copy{0,at,n};vkCmdCopyBuffer(cmd_,staging_,dest_,1,&copy);
            // Exact destination visibility for following compute on this queue.
            VkBufferMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT;
            barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer=dest_;barrier.offset=at;barrier.size=n;
            vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,0,nullptr,1,&barrier,0,nullptr);
            vk_check(vkEndCommandBuffer(cmd_));
            VkSubmitInfo submit{};submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;submit.commandBufferCount=1;submit.pCommandBuffers=&cmd_;
            {
                std::lock_guard<std::mutex> lock(*queue_submission_);
                vk_check(vkQueueSubmit(queue_,1,&submit,fence_));
            }
            vk_check(vkWaitForFences(device_,1,&fence_,VK_TRUE,UINT64_MAX));
        }catch(...){
            failed_=true;
            // Do not free staging while a submission may reference it.
            std::lock_guard<std::mutex> lock(*queue_submission_);
            (void)vkQueueWaitIdle(queue_);throw;
        }
    }
    void acquire(const range& r)const{
        check_range(capacity_,r.destination_offset,r.length);
        if(failed_)throw std::logic_error("Vulkan array sink failed");
        // Each piece already retired with a transfer->compute barrier.
        // Publication applies to this queue only.
    }
};
inline sink to_vulkan(VkPhysicalDevice physical,VkDevice device,VkQueue compute,uint32_t family,
                      VkBuffer dest,bytes capacity,std::shared_ptr<std::mutex> submission,bytes chunk=8*striped::mib){
    auto s=std::make_shared<vulkan_sink_state>(physical,device,compute,family,dest,capacity,chunk,std::move(submission));
    return {false,[s](bytes at,const void* p,size_t n){s->write(at,p,n);},
                  [s](size_t,const range& r){s->acquire(r);}};
}
}
