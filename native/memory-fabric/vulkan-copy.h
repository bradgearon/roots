#pragma once
#include "vulkan-provider.h"
#include "arena-provider.h"
namespace roots::memory {
// Caller provides a queue and family supporting transfer. Exclusive queue
// ownership and prior GPU synchronization are required for each call.
// One context can be reused; device must outlive it. No cross-device DMA.
class vulkan_copy_context {
    VkDevice device_;
    VkQueue queue_;
    VkCommandPool pool_=VK_NULL_HANDLE;
    VkCommandBuffer cmd_=VK_NULL_HANDLE;
    VkFence fence_=VK_NULL_HANDLE;
    std::mutex mutex_;
    struct span{VkBuffer buffer;bytes offset,length;};
    void cleanup() noexcept{
        if(fence_)vkDestroyFence(device_,fence_,nullptr);
        if(pool_)vkDestroyCommandPool(device_,pool_,nullptr);
    }
    bool collect(allocation& a,bytes o,bytes n,std::vector<span>& out){
        bool ok=true;bytes total=0;
        a.visit_spans(o,n,[&](allocation& p,bytes at,bytes k){
            if(!ok)return;
            auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(p,at));
            if(!v||v->device()!=device_||!k||at%4||k%4||k>n-total||out.size()>=65536){ok=false;return;}
            out.push_back({v->buffer(),at,k});total+=k;
        });
        return ok&&total==n;
    }
    static bool overlaps(const std::vector<span>& a,const std::vector<span>& b){
        // Sort combined endpoints by buffer identity and check interval
        // intersections. Conservative O(N*M) only for matching buffers;
        // map grouping keeps unrelated segments cheap.
        std::unordered_map<VkBuffer,std::vector<span>> by;
        for(auto& s:a)by[s.buffer].push_back(s);
        for(auto& d:b){
            auto i=by.find(d.buffer);if(i==by.end())continue;
            for(auto& s:i->second)if(s.offset<d.offset+d.length&&d.offset<s.offset+s.length)return true;
        }
        return false;
    }
public:
    vulkan_copy_context(VkDevice d,VkQueue q,uint32_t family):device_(d),queue_(q){
        if(!d||!q)throw std::invalid_argument("copy context device/queue");
        try{
            VkCommandPoolCreateInfo p{};p.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;p.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;p.queueFamilyIndex=family;
            vk_check(vkCreateCommandPool(d,&p,nullptr,&pool_));
            VkCommandBufferAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;a.commandPool=pool_;a.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;a.commandBufferCount=1;
            vk_check(vkAllocateCommandBuffers(d,&a,&cmd_));
            VkFenceCreateInfo f{};f.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;vk_check(vkCreateFence(d,&f,nullptr,&fence_));
        }catch(...){cleanup();throw;}
    }
    vulkan_copy_context(const vulkan_copy_context&)=delete;
    vulkan_copy_context& operator=(const vulkan_copy_context&)=delete;
    ~vulkan_copy_context(){cleanup();}
    // Returns false without modifying the destination for unsupported or
    // overlapping ranges. On submission failure, throw; do not silently retry.
    // Used by the existing fabric's provider copy path. The caller holds
    // the validated allocation leases, never re-enters the fabric here.
    bool copy_allocations(allocation& s,bytes so,allocation& d,bytes doff,bytes length){
        if(!length)return false;
        std::lock_guard<std::mutex> lock(mutex_);
            std::vector<span> from,to;
            if(!collect(s,so,length,from)||!collect(d,doff,length,to)||overlaps(from,to))return false;
            vk_check(vkResetFences(device_,1,&fence_));vk_check(vkResetCommandBuffer(cmd_,0));
            VkCommandBufferBeginInfo b{};b.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;b.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(cmd_,&b));
            VkMemoryBarrier ready{};ready.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
            ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&ready,0,nullptr,0,nullptr);
            std::size_t i=0,j=0;bytes x=0,y=0,remaining=length;
            while(remaining){
                auto& a=from[i];auto& z=to[j];const auto k=std::min(a.length-x,z.length-y);
                VkBufferCopy region{a.offset+x,z.offset+y,k};
                vkCmdCopyBuffer(cmd_,a.buffer,z.buffer,1,&region);
                remaining-=k;x+=k;y+=k;if(x==a.length){++i;x=0;}if(y==z.length){++j;y=0;}
            }
            VkMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&done,0,nullptr,0,nullptr);
            vk_check(vkEndCommandBuffer(cmd_));
            VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&cmd_;
            vk_check(vkQueueSubmit(queue_,1,&si,fence_));
            const auto status=vkWaitForFences(device_,1,&fence_,VK_TRUE,UINT64_MAX);
            if(status!=VK_SUCCESS){(void)vkDeviceWaitIdle(device_);vk_check(status);}
        return true;
    }
    bool copy(fabric& f,const address& src,const address& dst,bytes n){
        if(!n)return false;
        bool copied=false;
        f.with_pair(src,dst,n,[&](allocation& s,bytes so,allocation& d,bytes at,bytes length){
            copied=copy_allocations(s,so,d,at,length);
        });
        return copied;
    }
};
}
