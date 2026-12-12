#pragma once
// Windows x64, optional Vulkan host-allocation import. Explicitly mapped
// coherent non-device-local memory is the CPU interface. Do not use the
// original VirtualAlloc pointer for CPU access while imported.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "vulkan-provider.h"
#include "arena-provider.h"
namespace roots::memory {
class vulkan_imported_ram_pool final : public provider {
public:
    struct metrics {
        bytes reserved=0,live=0,cached=0,committed=0,imported=0,fresh=0,reused=0,scrubbed=0,gpu_bytes=0,submissions=0;
        double submit_ms=0,wait_ms=0;
    };
private:
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    static bytes round(bytes n,bytes a){
        if(!a||n>UINT64_MAX-(a-1))throw std::length_error("host import size");
        return (n+a-1)/a*a;
    }
    struct block {
        VkDevice device;
        VkBuffer buffer=VK_NULL_HANDLE;
        VkDeviceMemory memory=VK_NULL_HANDLE;
        void* raw=nullptr;
        void* mapped=nullptr;
        bytes size,committed=0,imported=0;
        explicit block(VkDevice d,bytes n):device(d),size(n){}
        ~block(){
            if(mapped)vkUnmapMemory(device,memory);
            if(buffer)vkDestroyBuffer(device,buffer,nullptr);
            if(memory)vkFreeMemory(device,memory,nullptr);
            if(raw)VirtualFree(raw,0,MEM_RELEASE);
        }
        block(const block&)=delete;
        block& operator=(const block&)=delete;
    };
    struct state {
        VkPhysicalDevice physical;
        VkDevice device;
        VkQueue queue;
        bytes budget,cache_budget,alignment;
        VkCommandPool command_pool=VK_NULL_HANDLE;
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        VkFence fence=VK_NULL_HANDLE;
        PFN_vkGetMemoryHostPointerPropertiesEXT query=nullptr;
        VkPhysicalDeviceMemoryProperties props{};
        std::mutex mutex;
        std::vector<std::unique_ptr<block>> cache;
        metrics counts{};
        bool failed=false;
        static constexpr auto handle_type=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        state(VkPhysicalDevice p,VkDevice d,VkQueue q,uint32_t family,bytes max,bytes cached)
            :physical(p),device(d),queue(q),budget(max),cache_budget(cached),alignment(0){
            if(!p||!d||!q||!max||cached>max)throw std::invalid_argument("imported RAM pool configuration");
            query=reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(d,"vkGetMemoryHostPointerPropertiesEXT"));
            if(!query)throw std::runtime_error("VK_EXT_external_memory_host must be enabled");
            VkPhysicalDeviceExternalBufferInfo info{};info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
            info.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;info.handleType=handle_type;
            VkExternalBufferProperties ext{};ext.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
            vkGetPhysicalDeviceExternalBufferProperties(p,&info,&ext);
            auto flags=ext.externalMemoryProperties.externalMemoryFeatures;
            if(!(flags&VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)||(flags&VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
                throw std::runtime_error("host allocation import unsupported for transfer destination");
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};hp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 pp{};pp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;pp.pNext=&hp;
            vkGetPhysicalDeviceProperties2(p,&pp);
            alignment=std::max<bytes>(hp.minImportedHostPointerAlignment,65536);
            if(!hp.minImportedHostPointerAlignment||alignment>16ull*1024*1024||(alignment&(alignment-1)))
                throw std::runtime_error("unsupported host import alignment");
            vkGetPhysicalDeviceMemoryProperties(p,&props);
            try{
                VkCommandPoolCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;pi.queueFamilyIndex=family;
                vk_check(vkCreateCommandPool(d,&pi,nullptr,&command_pool));
                VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=command_pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
                vk_check(vkAllocateCommandBuffers(d,&ca,&cmd));
                VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;vk_check(vkCreateFence(d,&fi,nullptr,&fence));
            }catch(...){cleanup();throw;}
        }
        void cleanup() noexcept {
            cache.clear();
            if(fence)vkDestroyFence(device,fence,nullptr);
            if(command_pool)vkDestroyCommandPool(device,command_pool,nullptr);
        }
        ~state(){cleanup();}
        std::unique_ptr<block> make(bytes n){
            auto b=std::make_unique<block>(device,n);
            VkExternalMemoryBufferCreateInfo external{};external.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;external.handleTypes=handle_type;
            VkBufferCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;ci.pNext=&external;ci.size=n;
            ci.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            vk_check(vkCreateBuffer(device,&ci,nullptr,&b->buffer));
            VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device,b->buffer,&req);
            b->imported=round(req.size,alignment);
            if(b->imported<n||b->imported-n>alignment)throw std::runtime_error("unexpected import padding");
            SYSTEM_INFO sys{};GetSystemInfo(&sys);
            if(b->imported>UINT64_MAX-(alignment-1))throw std::length_error("host import slack");
            b->committed=round(b->imported+alignment-1,sys.dwPageSize);
            b->raw=VirtualAlloc(nullptr,host_size(b->committed),MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
            if(!b->raw)throw std::runtime_error("VirtualAlloc imported destination failed");
            auto ptr=reinterpret_cast<uintptr_t>(b->raw);
            auto* host=static_cast<unsigned char*>(b->raw)+(alignment-ptr%alignment)%alignment;
            VkMemoryHostPointerPropertiesEXT hp{};hp.sType=VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            vk_check(query(device,handle_type,host,&hp));
            uint32_t type=UINT32_MAX;
            const auto required=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            for(uint32_t i=0;i<props.memoryTypeCount;++i){
                auto flags=props.memoryTypes[i].propertyFlags;
                if((req.memoryTypeBits&hp.memoryTypeBits&(1u<<i))&&(flags&required)==required&&
                   !(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&
                   !(props.memoryHeaps[props.memoryTypes[i].heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)){type=i;break;}
            }
            if(type==UINT32_MAX)throw std::runtime_error("no cached coherent nonlocal host import memory type");
            VkImportMemoryHostPointerInfoEXT imp{};imp.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;imp.handleType=handle_type;imp.pHostPointer=host;
            VkMemoryAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.pNext=&imp;ai.allocationSize=b->imported;ai.memoryTypeIndex=type;
            vk_check(vkAllocateMemory(device,&ai,nullptr,&b->memory));
            vk_check(vkBindBufferMemory(device,b->buffer,b->memory,0));
            vk_check(vkMapMemory(device,b->memory,0,VK_WHOLE_SIZE,0,&b->mapped));
            return b;
        }
        void uncharge(const block& b){counts.reserved-=b.size;counts.committed-=b.committed;counts.imported-=b.imported;}
        bytes trim_locked(){
            bytes n=0;for(auto& b:cache){n+=b->size;uncharge(*b);}cache.clear();counts.cached-=n;return n;
        }
        std::unique_ptr<block> acquire(bytes n){
            std::lock_guard<std::mutex> l(mutex);
            if(failed)throw std::runtime_error("imported RAM context failed");
            if(!n||n%4||n>budget)throw std::length_error("imported RAM allocation size");
            for(auto i=cache.begin();i!=cache.end();++i)if((*i)->size==n){
                auto b=std::move(*i);cache.erase(i);counts.cached-=n;counts.live+=n;++counts.reused;return b;
            }
            if(n>budget-counts.reserved)trim_locked();
            if(n>budget-counts.reserved)throw std::length_error("imported RAM payload budget");
            auto b=make(n);
            counts.reserved+=n;counts.live+=n;counts.committed+=b->committed;counts.imported+=b->imported;++counts.fresh;
            return b;
        }
        void put(std::unique_ptr<block> b) noexcept {
            std::lock_guard<std::mutex> l(mutex);
            counts.live-=b->size;
            if(!failed&&b->size<=cache_budget-counts.cached){
                // No outstanding GPU use. Clear payload before reuse.
                SecureZeroMemory(b->mapped,host_size(b->size));counts.scrubbed+=b->size;
                try{cache.push_back(std::move(b));counts.cached+=cache.back()->size;return;}catch(...){}
            }
            if(b)uncharge(*b);
        }
        struct span {VkBuffer buffer;bytes offset,length;};
        bool copy(block& b,allocation& source,bytes so,bytes dst,bytes n){
            if(!n||so%4||dst%4||n%4)return false;
            check_range(b.size,dst,n);
            std::lock_guard<std::mutex> l(mutex);
            if(failed)throw std::runtime_error("imported RAM context failed");
            std::vector<span> spans;bytes total=0;bool ok=true;
            source.visit_spans(so,n,[&](allocation& a,bytes o,bytes k){
                if(!ok)return;
                auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(a,o));
                if(!v||v->device()!=device||!k||o%4||k%4||k>n-total||spans.size()>=65536){ok=false;return;}
                v->finish_mapped_write();spans.push_back({v->buffer(),o,k});total+=k;
            });
            if(!ok||total!=n)return false; // no destination touched
            try{
                auto start=clock::now();
                vk_check(vkResetFences(device,1,&fence));vk_check(vkResetCommandBuffer(cmd,0));
                VkCommandBufferBeginInfo bi{};bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vk_check(vkBeginCommandBuffer(cmd,&bi));
                VkMemoryBarrier ready{};ready.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
                ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&ready,0,nullptr,0,nullptr);
                bytes at=dst;
                for(auto s:spans){VkBufferCopy region{s.offset,at,s.length};vkCmdCopyBuffer(cmd,s.buffer,b.buffer,1,&region);at+=s.length;}
                VkBufferMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_HOST_WRITE_BIT;
                done.srcQueueFamilyIndex=done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
                done.buffer=b.buffer;done.offset=dst;done.size=n;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&done,0,nullptr);
                vk_check(vkEndCommandBuffer(cmd));
                VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&cmd;
                vk_check(vkQueueSubmit(queue,1,&si,fence));++counts.submissions;counts.submit_ms+=ms(start);
                start=clock::now();vk_check(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX));counts.wait_ms+=ms(start);
                counts.gpu_bytes+=n;return true;
            }catch(...){failed=true;(void)vkDeviceWaitIdle(device);throw;}
        }
    };
    class imported_allocation final : public allocation {
        std::shared_ptr<state> owner_;
        std::unique_ptr<block> b_;
        unsigned char* ptr(bytes o){return static_cast<unsigned char*>(b_->mapped)+host_size(o);}
    public:
        imported_allocation(std::shared_ptr<state> s,bytes n):owner_(std::move(s)),b_(owner_->acquire(n)){}
        ~imported_allocation() override{owner_->put(std::move(b_));}
        void read(bytes o,void* dst,std::size_t n) override{check_range(b_->size,o,n);if(n)std::memcpy(dst,ptr(o),n);}
        void write(bytes o,const void* src,std::size_t n) override{check_range(b_->size,o,n);if(n)std::memcpy(ptr(o),src,n);}
        void* mapped_write(bytes o,bytes n) override{check_range(b_->size,o,n);return ptr(o);}
        void finish_mapped_write() noexcept override{MemoryBarrier();}
        bool copy_from(allocation& source,bytes so,bytes dst,bytes n) override{
            if(auto* s=dynamic_cast<imported_allocation*>(&source)){
                check_range(s->b_->size,so,n);check_range(b_->size,dst,n);
                if(n)std::memmove(ptr(dst),s->ptr(so),host_size(n));return true;
            }
            return owner_->copy(*b_,source,so,dst,n);
        }
    };
    std::shared_ptr<state> owner_;
public:
    // Exclusive synchronized transfer-capable queue; all native source use
    // finished and owned by same queue family. Device outlives pool and all
    // allocations. Capacity budget counts payload; committed/imported slack
    // is reported independently. No raw pointer exposed to other processes.
    vulkan_imported_ram_pool(VkPhysicalDevice p,VkDevice d,VkQueue q,uint32_t family,bytes budget,bytes cache_budget)
        :owner_(std::make_shared<state>(p,d,q,family,budget,cache_budget)){}
    address_space space() const noexcept override{return address_space::system_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<imported_allocation>(owner_,n);}
    bytes trim() override{std::lock_guard<std::mutex> l(owner_->mutex);return owner_->trim_locked();}
    metrics stats() const{std::lock_guard<std::mutex> l(owner_->mutex);return owner_->counts;}
};
}
