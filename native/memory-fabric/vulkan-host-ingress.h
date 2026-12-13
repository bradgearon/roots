#pragma once
// Experimental Windows host allocation -> Vulkan transfer path.
// The source is ordinary VirtualAlloc RAM, never a device-local mapping.
// VK_EXT_external_memory_host must be enabled on the caller's device.
// Require x64 coherent, non-device-local imported memory. No peer DMA claim.
#include "windows-ingress.h"
#include "vulkan-provider.h"
#include "arena-provider.h"
#include "striped-read-scheduler.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <condition_variable>
#include <deque>
#include <set>
namespace roots::memory {
using range_retired_callback = std::function<void(std::size_t,bool)>;
struct gpu_ingress_result : file_ingress_result {
    bytes gpu_bytes=0,gpu_submissions=0;
    bytes host_bytes=0,host_unbuffered=0,host_buffered=0,host_requests=0,published_ranges=0;
    double first_host_range_ms=0,last_host_range_ms=0,last_gpu_range_ms=0;
    std::size_t peak_gpu_pending=0,peak_slots_busy=0,peak_io_bytes=0;
    bytes fence_timeouts=0;
    double diagnostic_ms=0,storage_only_ms=0,gpu_only_ms=0;
    bytes storage_only_bytes=0,gpu_only_bytes=0,storage_only_unbuffered=0;
    double gpu_submit_ms=0,gpu_fence_wait_ms=0,ring_reset_ms=0;
    bool gpu_timestamp_enabled=false;
    bytes gpu_timestamp_samples=0;
    double gpu_copy_sum_ms=0,gpu_copy_max_ms=0,gpu_first_copy_ms=0;
    double gpu_submit_to_retire_sum_ms=0,gpu_submit_to_retire_max_ms=0;
    explicit gpu_ingress_result(address a):file_ingress_result{std::move(a)}{}
};
class vulkan_host_ingress {
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    VkPhysicalDevice physical_;
    VkDevice device_;
    VkQueue queue_;
    VkBuffer buffer_=VK_NULL_HANDLE;
    VkDeviceMemory memory_=VK_NULL_HANDLE;
    VkCommandPool pool_=VK_NULL_HANDLE;
    VkQueryPool timestamps_=VK_NULL_HANDLE;
    uint32_t timestamp_bits_=0;
    double timestamp_period_=0;
    void* raw_=nullptr;
    unsigned char* host_=nullptr;
    bytes capacity_,imported_=0,committed_=0,buffer_base_=0;
    bool imported_host_,rolling_;
    void* mapped_=nullptr;
    std::size_t chunk_,lanes_;
    wds_nvme::queue reads_;
    std::mutex mutex_;
    std::function<void(VkCommandBuffer,VkFence)> submit_hook_;
    struct wave {
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        VkFence fence=VK_NULL_HANDLE;
        bool busy=false;
    };
    std::array<wave,2> waves_{};
    enum class slot_state {free,reading,copying,host_copying};
    struct rolling_slot {
        wave gpu;
        HANDLE event=nullptr,file=INVALID_HANDLE_VALUE;
        OVERLAPPED ov{};
        std::size_t piece_index=0;
        clock::time_point submitted{};
        slot_state state=slot_state::free;
    };
    std::array<rolling_slot,wds_nvme::max_depth> rolling_slots_{};
    struct piece {bytes file_offset;VkBuffer dest;bytes dest_offset,length;bool unbuffered;HANDLE source=INVALID_HANDLE_VALUE;size_t lane=SIZE_MAX;unsigned char * host_dest=nullptr;size_t publication_id=SIZE_MAX;bool direct_host=false;uint64_t priority=0;};
    static bytes round_up(bytes n,bytes a){
        if(!a||n>UINT64_MAX-(a-1))throw std::length_error("host import alignment");
        return (n+a-1)/a*a;
    }
    void cleanup() noexcept{
        // Device/queue are caller-owned and must outlive the context.
        // No host allocation is released before the last GPU access.
        if(device_&&(waves_[0].busy||waves_[1].busy))(void)vkDeviceWaitIdle(device_);
        for(auto& w:waves_)if(w.fence)vkDestroyFence(device_,w.fence,nullptr);
        for(auto& s:rolling_slots_){if(s.gpu.fence)vkDestroyFence(device_,s.gpu.fence,nullptr);if(s.event)CloseHandle(s.event);}
        if(timestamps_)vkDestroyQueryPool(device_,timestamps_,nullptr);
        if(pool_)vkDestroyCommandPool(device_,pool_,nullptr);
        if(mapped_)vkUnmapMemory(device_,memory_);
        if(buffer_)vkDestroyBuffer(device_,buffer_,nullptr);
        if(memory_)vkFreeMemory(device_,memory_,nullptr);
        if(raw_)VirtualFree(raw_,0,MEM_RELEASE);
    }
    void wait(wave& w,gpu_ingress_result& r){
        if(!w.busy)return;
        const auto t=clock::now();
        const auto status=vkWaitForFences(device_,1,&w.fence,VK_TRUE,UINT64_MAX);
        r.gpu_fence_wait_ms+=ms(t);
        vk_check(status);w.busy=false;
    }
    void drain() noexcept{
        if(waves_[0].busy||waves_[1].busy){
            // Failure invalidates the destination; no silent CPU fallback.
            (void)vkDeviceWaitIdle(device_);
            for(auto& w:waves_)w.busy=false;
        }
    }
    void initialize_imported(){
        const auto handle=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkPhysicalDeviceExternalBufferInfo info{};info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        info.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;info.handleType=handle;
        VkExternalBufferProperties ext{};ext.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        vkGetPhysicalDeviceExternalBufferProperties(physical_,&info,&ext);
        const auto features=ext.externalMemoryProperties.externalMemoryFeatures;
        if(!(features&VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)||(features&VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
            throw std::runtime_error("host allocation import unsupported for transfer source");
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};hp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 pp{};pp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;pp.pNext=&hp;
        vkGetPhysicalDeviceProperties2(physical_,&pp);
        const bytes align=std::max<bytes>(hp.minImportedHostPointerAlignment,65536);
        if(!hp.minImportedHostPointerAlignment||align>16*wds_nvme::MiB||(align&(align-1)))throw std::runtime_error("unsupported host import alignment");
        VkExternalMemoryBufferCreateInfo external{};external.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;external.handleTypes=handle;
        VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.pNext=&external;b.size=capacity_;
        b.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_,&b,nullptr,&buffer_));
        VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,buffer_,&req);
        imported_=round_up(req.size,align);
        // Payload ring is strictly bounded; allow alignment slack only.
        if(imported_>capacity_+align)throw std::runtime_error("host import exceeds staging budget");
        SYSTEM_INFO sys{};GetSystemInfo(&sys);
        committed_=round_up(imported_+align-1,sys.dwPageSize);
        raw_=VirtualAlloc(nullptr,host_size(committed_),MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
        if(!raw_)throw std::runtime_error("VirtualAlloc imported host RAM");
        const auto ptr=reinterpret_cast<uintptr_t>(raw_);
        host_=static_cast<unsigned char*>(raw_)+(align-ptr%align)%align;
        auto query=reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(device_,"vkGetMemoryHostPointerPropertiesEXT"));
        if(!query)throw std::runtime_error("VK_EXT_external_memory_host not enabled");
        VkMemoryHostPointerPropertiesEXT host_props{};host_props.sType=VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        vk_check(query(device_,handle,host_,&host_props));
        VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical_,&props);
        uint32_t type=UINT32_MAX;
        const auto required=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(uint32_t j=0;j<props.memoryTypeCount;++j){
            auto flags=props.memoryTypes[j].propertyFlags;
            if((req.memoryTypeBits&host_props.memoryTypeBits&(1u<<j))&&
               (flags&required)==required&&!(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&
               !(props.memoryHeaps[props.memoryTypes[j].heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)){
                type=j;if(flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)break;
            }
        }
        if(type==UINT32_MAX)throw std::runtime_error("no coherent nonlocal host import memory type");
        VkImportMemoryHostPointerInfoEXT import{};import.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        import.handleType=handle;import.pHostPointer=host_;
        VkMemoryAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.pNext=&import;ai.allocationSize=imported_;ai.memoryTypeIndex=type;
        vk_check(vkAllocateMemory(device_,&ai,nullptr,&memory_));
        vk_check(vkBindBufferMemory(device_,buffer_,memory_,0));
    }
    // Explicit alternative: Vulkan owns the backing SYSTEM memory.
    // This is not a device-local mapping. No assumed import extension.
    void initialize_mapped(){
        constexpr bytes align=65536;
        VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=capacity_+align-1;
        b.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(device_,&b,nullptr,&buffer_));
        VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,buffer_,&req);
        if(req.size>capacity_+2*align)throw std::runtime_error("mapped host ring exceeds staging budget");
        VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical_,&props);
        uint32_t type=UINT32_MAX;
        const auto required=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(uint32_t j=0;j<props.memoryTypeCount;++j){
            auto flags=props.memoryTypes[j].propertyFlags;
            if((req.memoryTypeBits&(1u<<j))&&(flags&required)==required&&!(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)&&
                !(props.memoryHeaps[props.memoryTypes[j].heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)){
                type=j;if(flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)break;
            }
        }
        if(type==UINT32_MAX)throw std::runtime_error("no coherent nonlocal Vulkan staging memory");
        VkMemoryAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.allocationSize=req.size;ai.memoryTypeIndex=type;
        vk_check(vkAllocateMemory(device_,&ai,nullptr,&memory_));
        vk_check(vkBindBufferMemory(device_,buffer_,memory_,0));
        vk_check(vkMapMemory(device_,memory_,0,VK_WHOLE_SIZE,0,&mapped_));
        const auto ptr=reinterpret_cast<uintptr_t>(mapped_);
        if(ptr%4)throw std::runtime_error("unexpected mapped system RAM pointer alignment");
        buffer_base_=(align-ptr%align)%align;
        host_=static_cast<unsigned char*>(mapped_)+host_size(buffer_base_);
        committed_=req.size;
    }
    enum class pass {combined,storage_only,gpu_only,gpu_fill};
    void rolling_read(HANDLE normal,HANDLE raw,const std::vector<piece>& pieces,gpu_ingress_result& r,pass mode=pass::combined,const range_retired_callback& on_retired={}){
        const auto depth=lanes_*2;
        r.gpu_timestamp_enabled=timestamps_!=VK_NULL_HANDLE;
        std::size_t next=0,reading=0,copying=0;
        bytes direct_host_bytes=0,direct_host_raw_bytes=0,staged_host_bytes=0;
        double host_copy_ms=0;
        size_t host_copying=0,host_copy_peak=0,host_copy_jobs=0;
        bytes host_async_bytes=0;
        double host_copy_wait_ms=0;
        const char* workers_env=std::getenv("WDS_NVME_HOST_COPY_WORKERS");
        size_t worker_count=0;
        if(mode==pass::combined&&workers_env&&*workers_env){
            char* end=nullptr;
            const auto n=std::strtoul(workers_env,&end,10);
            if(*end||n>8)throw std::invalid_argument("host copy worker count");
            worker_count=std::min<size_t>(n,depth);
            if(!std::any_of(pieces.begin(),pieces.end(),[](const piece& p){return p.host_dest&&!p.direct_host;}))
                worker_count=0;
        }
        // Workers copy immutable jobs; the ring owns all publication and slot transitions.
        std::mutex host_mutex;
        std::condition_variable host_cv;
        struct host_job {size_t slot;unsigned char* dest;const unsigned char* source;size_t length;};
        std::deque<host_job> host_jobs;
        struct host_done {bool ready=false;double duration=0;};
        std::array<host_done,wds_nvme::max_depth> host_completed{};
        std::vector<std::thread> host_workers;
        bool host_stop=false;
        auto stop_host_workers=[&](){
            {std::lock_guard<std::mutex> guard(host_mutex);host_stop=true;}
            host_cv.notify_all();
            for(auto& worker:host_workers)if(worker.joinable())worker.join();
        };
        auto run_host_worker=[&](){
            for(;;){
                host_job job{};
                {
                    std::unique_lock<std::mutex> guard(host_mutex);
                    host_cv.wait(guard,[&]{return host_stop||!host_jobs.empty();});
                    if(host_jobs.empty())return;
                    job=host_jobs.front();host_jobs.pop_front();
                }
                const auto start=clock::now();
                std::memcpy(job.dest,job.source,job.length);
                MemoryBarrier();
                const auto elapsed=ms(start);
                {
                    std::lock_guard<std::mutex> guard(host_mutex);
                    host_completed[job.slot]={true,elapsed};
                    // Signal under the completion lock; cannot signal a reused slot.
                    (void)SetEvent(rolling_slots_[job.slot].event);
                }
            }
        };
        const char* policy=std::getenv("WDS_NVME_STRIPED_SCHEDULE");
        size_t lane_count=0;
        bool eligible=mode==pass::combined&&!pieces.empty();
        for(const auto& p:pieces){
            if(p.lane>=16){eligible=false;break;}
            lane_count=std::max(lane_count,p.lane+1);
        }
        std::unique_ptr<striped_read_scheduler> scheduler;
        if(eligible&&lane_count>1&&policy&&!std::strcmp(policy,"adaptive")){
            scheduler=std::make_unique<striped_read_scheduler>(lane_count);
            for(size_t i=0;i<pieces.size();++i)scheduler->add(pieces[i].lane,i,pieces[i].length);
        }
        // Logical reservation inside the existing allocation. Once CPU
        // reads/copies reach the cap, admit GPU pieces even if a lane's
        // next physical read is CPU-bound. Loan unused slots only when
        // no GPU pieces remain unsubmitted.
        size_t gpu_reserved=0,host_active=0,host_active_peak=0;
        size_t reserved_gpu_admissions=0,loaned_host_admissions=0;
        const char* reserve_env=std::getenv("WDS_NVME_GPU_RESERVED_SLOTS");
        if(mode==pass::combined&&reserve_env&&*reserve_env){
            char* end=nullptr;
            auto n=std::strtoul(reserve_env,&end,10);
            if(*end||n>=depth)throw std::invalid_argument("GPU reserved slots must be less than ring depth");
            if(n){
                if(!scheduler||!worker_count)throw std::invalid_argument("GPU reservation requires adaptive shared storage and host workers");
                gpu_reserved=size_t(n);
            }
        }
        const size_t host_limit=depth-gpu_reserved;
        // Bound GPU bypass by the earliest *unsubmitted* CPU dependency.
        // A CPU weight already in flight need not prevent useful GPU I/O.
        // If no GPU request is within the window, admit the earliest CPU
        // rank instead, even above the soft host cap. No slot is stranded.
        size_t reserve_lookahead=0,rank_guard_hosts=0,rank_guard_gpu=0;
        const char* lookahead_env=std::getenv("WDS_NVME_RESERVE_RANK_LOOKAHEAD");
        if(mode==pass::combined&&lookahead_env&&*lookahead_env){
            char* end=nullptr;
            auto n=std::strtoul(lookahead_env,&end,10);
            if(*end||n>64||(n&&!gpu_reserved))throw std::invalid_argument("reservation rank lookahead requires GPU reservation");
            reserve_lookahead=size_t(n);
        }
        std::multiset<uint64_t> unsubmitted_host_ranks;
        if(reserve_lookahead){
            for(const auto& p:pieces)if(p.host_dest)unsubmitted_host_ranks.insert(p.priority);
        }
        // Experimental independent CPU backing. Keep the same total
        // outstanding I/O slots; only the source memory of CPU copies changes.
        // The additional ordinary RAM is bounded by the CPU admission cap.
        const char* pool_env=std::getenv("WDS_NVME_ORDINARY_HOST_STAGING");
        const bool ordinary_requested=mode==pass::combined&&pool_env&&std::strcmp(pool_env,"1")==0&&worker_count;
        if(ordinary_requested&&!gpu_reserved)
            throw std::invalid_argument("ordinary host staging requires GPU slot reservation");
        const size_t ordinary_slots=ordinary_requested?host_limit:0;
        const bytes ordinary_capacity=bytes(ordinary_slots)*chunk_;
        auto free_ordinary=[](unsigned char* p){if(p)VirtualFree(p,0,MEM_RELEASE);};
        const auto ordinary_start=clock::now();
        std::unique_ptr<unsigned char,decltype(free_ordinary)> ordinary(
            ordinary_slots?static_cast<unsigned char*>(VirtualAlloc(nullptr,host_size(ordinary_capacity),
                MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE)):nullptr,free_ordinary);
        if(ordinary_slots&&!ordinary)throw std::runtime_error("VirtualAlloc ordinary CPU staging");
        const double ordinary_alloc_ms=ordinary_slots?ms(ordinary_start):0;
        std::array<bool,wds_nvme::max_depth> ordinary_busy{};
        std::array<size_t,wds_nvme::max_depth> ordinary_index{};
        ordinary_index.fill(SIZE_MAX);
        bytes ordinary_bytes=0,ordinary_fallback_bytes=0;
        size_t ordinary_peak=0,ordinary_active=0;
        double ordinary_copy_ms=0;
        auto staging_source=[&](size_t j)->unsigned char*{
            const auto k=ordinary_index[j];
            return k==SIZE_MAX?host_+host_size(bytes(j)*chunk_):
                ordinary.get()+host_size(bytes(k)*chunk_);
        };
        auto acquire_ordinary=[&](size_t j){
            if(ordinary_index[j]!=SIZE_MAX)throw std::logic_error("stale CPU staging lease");
            for(size_t k=0;k<ordinary_slots;++k)if(!ordinary_busy[k]){
                ordinary_busy[k]=true;ordinary_index[j]=k;
                ordinary_peak=std::max(ordinary_peak,++ordinary_active);return;
            }
            // Reservation may loan slots to CPU after GPU reads finish.
            // Those loans use the existing Vulkan backing without over-allocation.
        };
        auto retire_ordinary=[&](size_t j,bytes length,double copy_ms){
            if(!ordinary_slots)return;
            const auto k=ordinary_index[j];
            if(k==SIZE_MAX){ordinary_fallback_bytes+=length;return;}
            if(!ordinary_busy[k]||!ordinary_active)throw std::logic_error("CPU staging lease accounting");
            ordinary_busy[k]=false;ordinary_index[j]=SIZE_MAX;--ordinary_active;
            ordinary_bytes+=length;ordinary_copy_ms+=copy_ms;
        };
        // Track destination publication, not merely completion of ReadFile.
        // A range can span several shards and several independently retiring slots.
        const auto publication_start=clock::now();
        std::vector<bytes> expected,completed;
        for(const auto& p:pieces)if(p.publication_id!=SIZE_MAX){
            if(p.publication_id>=1048576)throw std::length_error("publication id");
            if(expected.size()<=p.publication_id)expected.resize(p.publication_id+1);
            if(p.length>UINT64_MAX-expected[p.publication_id])throw std::length_error("publication size");
            expected[p.publication_id]+=p.length;
        }
        completed.resize(expected.size());
        auto published=[&](const piece& p){
            if(p.publication_id==SIZE_MAX)return;
            auto& n=completed.at(p.publication_id);
            if(p.length>expected[p.publication_id]-n)throw std::runtime_error("duplicate publication");
            n+=p.length;
            if(n==expected[p.publication_id]){
                ++r.published_ranges;
                const auto elapsed=ms(publication_start);
                if(p.host_dest){
                    if(!r.first_host_range_ms)r.first_host_range_ms=elapsed;
                    r.last_host_range_ms=elapsed;
                }else r.last_gpu_range_ms=elapsed; // transfer retirement; compute acquire follows
                if(on_retired)on_retired(p.publication_id,p.host_dest!=nullptr);
            }
        };
        auto occupancy=[&]{
            r.peak_pending=std::max(r.peak_pending,reading);
            r.peak_gpu_pending=std::max(r.peak_gpu_pending,copying);
            r.peak_slots_busy=std::max(r.peak_slots_busy,reading+copying+host_copying);
            std::size_t io_bytes=0;
            for(std::size_t j=0;j<depth;++j)if(rolling_slots_[j].state==slot_state::reading)
                io_bytes+=host_size(pieces[rolling_slots_[j].piece_index].length);
            r.peak_io_bytes=std::max(r.peak_io_bytes,io_bytes);
        };
        auto submit_copy=[&](std::size_t j){
            auto& s=rolling_slots_[j];const auto& p=pieces[s.piece_index];
            const auto t=clock::now();
            MemoryBarrier();
            vk_check(vkResetFences(device_,1,&s.gpu.fence));
            vk_check(vkResetCommandBuffer(s.gpu.cmd,0));
            VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(s.gpu.cmd,&begin));
            if(timestamps_){
                vkCmdResetQueryPool(s.gpu.cmd,timestamps_,uint32_t(2*j),2);
                vkCmdWriteTimestamp(s.gpu.cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps_,uint32_t(2*j));
            }
            VkBufferMemoryBarrier barriers[2]{};
            for(auto& z:barriers){z.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;z.srcQueueFamilyIndex=z.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;}
            barriers[0].srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;barriers[0].dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            barriers[0].buffer=buffer_;barriers[0].offset=buffer_base_+bytes(j)*chunk_;barriers[0].size=p.length;
            barriers[1].srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;barriers[1].dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[1].buffer=p.dest;barriers[1].offset=p.dest_offset;barriers[1].size=p.length;
            // Prewarm uses the same queue and slot machinery, with an
            // optional device-local fill instead of a full host copy.
            // Include preceding transfer writes for the fill/sample WAW.
            barriers[1].srcAccessMask|=VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(s.gpu.cmd,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,
                mode==pass::gpu_fill?1:2,mode==pass::gpu_fill?&barriers[1]:barriers,0,nullptr);
            if(mode==pass::gpu_fill)vkCmdFillBuffer(s.gpu.cmd,p.dest,p.dest_offset,p.length,0);
            else{
                VkBufferCopy region{barriers[0].offset,p.dest_offset,p.length};
                vkCmdCopyBuffer(s.gpu.cmd,buffer_,p.dest,1,&region);
            }
            VkBufferMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            done.srcQueueFamilyIndex=done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
            done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_HOST_READ_BIT;
            done.buffer=p.dest;done.offset=p.dest_offset;done.size=p.length;
            vkCmdPipelineBarrier(s.gpu.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&done,0,nullptr);
            if(timestamps_)vkCmdWriteTimestamp(s.gpu.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps_,uint32_t(2*j+1));
            vk_check(vkEndCommandBuffer(s.gpu.cmd));VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount=1;si.pCommandBuffers=&s.gpu.cmd;
            s.submitted=clock::now();
            if(submit_hook_)submit_hook_(s.gpu.cmd,s.gpu.fence);
            else vk_check(vkQueueSubmit(queue_,1,&si,s.gpu.fence));
            s.state=slot_state::copying;++copying;++r.gpu_submissions;
            r.gpu_submit_ms+=ms(t);occupancy();
        };
        auto publish_host=[&](const piece& p){
            if(mode==pass::combined){
                if(!host_active)throw std::logic_error("host slot accounting");
                --host_active;
            }
            r.host_bytes+=p.length;++r.host_requests;
            (p.unbuffered?r.host_unbuffered:r.host_buffered)+=p.length;
            published(p);
        };
        auto complete_read=[&](std::size_t j,bool block){
            auto& s=rolling_slots_[j];const auto& p=pieces[s.piece_index];
            DWORD got=0;const auto t=clock::now();
            const BOOL ok=GetOverlappedResult(s.file,&s.ov,&got,block?TRUE:FALSE);
            const DWORD error=ok?ERROR_SUCCESS:GetLastError();
            r.completion_ms+=ms(t);
            if(!ok&&error==ERROR_IO_INCOMPLETE)return false;
            // This operation has completed (success or failure).
            s.state=slot_state::free;--reading;
            if(!ok||got!=p.length)throw std::runtime_error("rolling host read failed: "+std::to_string(ok?ERROR_HANDLE_EOF:error));
            (p.unbuffered?r.unbuffered:r.buffered)+=got;
            if(scheduler)scheduler->complete(p.lane,got);
            if(mode!=pass::storage_only){
                if(p.host_dest){
                    // Same bounded staging slot as GPU reads. CPU publication
                    // finishes before the slot becomes reusable.
                    if(p.direct_host){
                        direct_host_bytes+=got;
                        if(p.unbuffered)direct_host_raw_bytes+=got;
                    }else if(worker_count){
                        if(!ResetEvent(s.event))throw std::runtime_error("reset host copy event");
                        {
                            std::lock_guard<std::mutex> guard(host_mutex);
                            host_jobs.push_back({j,p.host_dest,staging_source(j),size_t(got)});
                            s.state=slot_state::host_copying;++host_copying;++host_copy_jobs;
                            host_copy_peak=std::max(host_copy_peak,host_copying);
                        }
                        host_cv.notify_one();occupancy();
                        return true;
                    }else{
                        const auto copy_start=clock::now();
                        std::memcpy(p.host_dest,host_+host_size(bytes(j)*chunk_),got);
                        host_copy_ms+=ms(copy_start);
                        staged_host_bytes+=got;
                    }
                    MemoryBarrier();
                    publish_host(p);
                }else submit_copy(j);
            }
            return true;
        };
        auto cancel_and_join=[&]() noexcept{
            for(auto& s:rolling_slots_)if(s.state==slot_state::reading)(void)CancelIoEx(s.file,&s.ov);
            for(auto& s:rolling_slots_)if(s.state==slot_state::reading){DWORD n=0;(void)GetOverlappedResult(s.file,&s.ov,&n,TRUE);}
            // Must complete all GPU access before releasing destination or host slots.
            // The rolling ring owns these fences, not the compute queue.
            // Waiting for the device globally would race independent graph submissions.
            if(copying)for(auto& s:rolling_slots_)if(s.state==slot_state::copying)
                (void)vkWaitForFences(device_,1,&s.gpu.fence,VK_TRUE,UINT64_MAX);
            for(auto& s:rolling_slots_)s.state=slot_state::free;
        };
        try{
            host_workers.reserve(worker_count);
            for(size_t i=0;i<worker_count;++i)host_workers.emplace_back(run_host_worker);
            while(next<pieces.size()||reading||copying||host_copying){
                bool progress=false;
                for(size_t j=0;j<depth;++j){
                    auto& s=rolling_slots_[j];
                    if(s.state!=slot_state::host_copying)continue;
                    host_done done{};
                    {
                        std::lock_guard<std::mutex> guard(host_mutex);
                        if(!host_completed[j].ready)continue;
                        done=host_completed[j];host_completed[j]={};
                    }
                    const auto& p=pieces[s.piece_index];
                    host_copy_ms+=done.duration;
                    staged_host_bytes+=p.length;host_async_bytes+=p.length;
                    retire_ordinary(j,p.length,done.duration);
                    publish_host(p);
                    s.state=slot_state::free;--host_copying;progress=true;
                }
                for(std::size_t j=0;j<depth;++j){
                    auto& s=rolling_slots_[j];
                    if(s.state==slot_state::copying){
                        const auto status=vkGetFenceStatus(device_,s.gpu.fence);
                        if(status==VK_SUCCESS){
                            if(timestamps_){
                                uint64_t q[2]{};
                                // Fence is already signaled. Never wait for profiling.
                                const auto query=vkGetQueryPoolResults(device_,timestamps_,uint32_t(2*j),2,sizeof(q),q,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT);
                                if(query==VK_SUCCESS){
                                    const uint64_t mask=timestamp_bits_==64?UINT64_MAX:((uint64_t(1)<<timestamp_bits_)-1);
                                    const double duration=double((q[1]-q[0])&mask)*timestamp_period_/1e6;
                                    if(!r.gpu_timestamp_samples)r.gpu_first_copy_ms=duration;
                                    ++r.gpu_timestamp_samples;r.gpu_copy_sum_ms+=duration;
                                    r.gpu_copy_max_ms=std::max(r.gpu_copy_max_ms,duration);
                                }else if(query!=VK_NOT_READY)vk_check(query);
                                const double age=ms(s.submitted);
                                r.gpu_submit_to_retire_sum_ms+=age;
                                r.gpu_submit_to_retire_max_ms=std::max(r.gpu_submit_to_retire_max_ms,age);
                            }
                            r.gpu_bytes+=pieces[s.piece_index].length;
                            published(pieces[s.piece_index]);
                            s.state=slot_state::free;--copying;progress=true;
                        }else if(status!=VK_NOT_READY)vk_check(status);
                    }
                }
                // Refill all free slots before consuming other completions.
                for(std::size_t j=0;j<depth&&next<pieces.size();++j){
                    auto& s=rolling_slots_[j];if(s.state!=slot_state::free)continue;
                    size_t index=SIZE_MAX;
                    if(gpu_reserved&&host_active>=host_limit){
                        const bool bounded=reserve_lookahead&&!unsubmitted_host_ranks.empty();
                        const auto frontier=bounded?*unsubmitted_host_ranks.begin():UINT64_MAX;
                        index=scheduler->take_if(chunk_,[&](size_t i){
                            return !pieces[i].host_dest&&(!bounded||
                                striped_rank_within_lookahead(frontier,pieces[i].priority,reserve_lookahead));
                        });
                        if(index!=SIZE_MAX){
                            ++reserved_gpu_admissions;
                            if(bounded)++rank_guard_gpu;
                        }else if(bounded){
                            index=scheduler->take_if(chunk_,[&](size_t i){
                                return pieces[i].host_dest&&pieces[i].priority==frontier;
                            });
                            if(index==SIZE_MAX)throw std::logic_error("CPU rank frontier missing");
                            ++rank_guard_hosts;++loaned_host_admissions;
                        }else ++loaned_host_admissions;
                    }
                    if(index==SIZE_MAX)index=scheduler?scheduler->take(chunk_):next;
                    const auto& p=pieces[index];
                    if(mode==pass::gpu_only||mode==pass::gpu_fill){s.piece_index=next++;submit_copy(j);progress=true;continue;}
                    if(!ResetEvent(s.event))throw std::runtime_error("reset rolling read event");
                    s.ov={};s.ov.hEvent=s.event;s.ov.Offset=DWORD(p.file_offset);s.ov.OffsetHigh=DWORD(p.file_offset>>32);
                    s.file=p.source!=INVALID_HANDLE_VALUE?p.source:(p.unbuffered?raw:normal);s.piece_index=index;
                    const auto t=clock::now();
                    // Final host memory remains loader-owned until publication.
                    // Direct reads retain the same slot/event/cancellation lifetime.
                    if(ordinary_slots&&p.host_dest&&!p.direct_host)acquire_ordinary(j);
                    auto* read_dest=mode==pass::combined&&p.direct_host?p.host_dest:
                        staging_source(j);
                    const BOOL ok=ReadFile(s.file,read_dest,DWORD(p.length),nullptr,&s.ov);
                    const DWORD error=ok?ERROR_SUCCESS:GetLastError();r.submit_ms+=ms(t);
                    if(!ok&&error!=ERROR_IO_PENDING)throw std::runtime_error("rolling ReadFile rejected: "+std::to_string(error));
                    s.state=slot_state::reading;++reading;++next;++r.requests;progress=true;
                    if(mode==pass::combined&&p.host_dest){
                        ++host_active;host_active_peak=std::max(host_active_peak,host_active);
                        if(reserve_lookahead){
                            auto it=unsubmitted_host_ranks.find(p.priority);
                            if(it==unsubmitted_host_ranks.end())throw std::logic_error("CPU rank admission accounting");
                            unsubmitted_host_ranks.erase(it);
                        }
                    }
                    occupancy();
                    if(ok){++r.synchronous_requests;complete_read(j,true);}
                    else ++r.pending_requests;
                }
                for(std::size_t j=0;j<depth;++j){
                    auto& s=rolling_slots_[j];if(s.state!=slot_state::reading)continue;
                    const DWORD status=WaitForSingleObject(s.event,0);
                    if(status==WAIT_OBJECT_0){if(complete_read(j,false))progress=true;}
                    else if(status!=WAIT_TIMEOUT)throw std::runtime_error("rolling read event failed");
                }
                if(progress)continue;
                if(copying){
                    // Vulkan fences are not Win32 wait handles. Wait briefly
                    // for ANY GPU slot, then check storage completions again.
                    // This avoids a 1 ms Win32 polling delay while both run.
                    std::array<VkFence,wds_nvme::max_depth> fences{};uint32_t count=0;
                    for(auto& s:rolling_slots_)if(s.state==slot_state::copying)fences[count++]=s.gpu.fence;
                    const auto t=clock::now();
                    const auto status=vkWaitForFences(device_,count,fences.data(),VK_FALSE,(reading||host_copying)?100000ull:UINT64_MAX);
                    r.gpu_fence_wait_ms+=ms(t);
                    if(status==VK_TIMEOUT)++r.fence_timeouts;else vk_check(status);
                }else if(reading||host_copying){
                    std::array<HANDLE,wds_nvme::max_depth> events{};DWORD count=0;
                    for(auto& s:rolling_slots_)if(s.state==slot_state::reading||s.state==slot_state::host_copying)events[count++]=s.event;
                    const auto t=clock::now();
                    const DWORD status=WaitForMultipleObjects(count,events.data(),FALSE,host_copying?1:INFINITE);
                    const auto elapsed=ms(t);
                    if(host_copying)host_copy_wait_ms+=elapsed;else r.wait_ms+=elapsed;
                    if(status!=WAIT_TIMEOUT&&status-WAIT_OBJECT_0>=count)throw std::runtime_error("rolling storage wait failed");
                }
            }
            stop_host_workers();
        }catch(...){
            stop_host_workers();cancel_and_join();throw;
        }
        if(mode==pass::combined && completed!=expected)throw std::runtime_error("incomplete destination publication");
        if(mode==pass::combined&&r.host_bytes){
            if(direct_host_bytes+staged_host_bytes!=r.host_bytes)
                throw std::runtime_error("host ingress accounting mismatch");
            std::fprintf(stderr,"roots host ingress route: direct=%llu raw_direct=%llu staged=%llu copy_ms=%.3f\n",
                (unsigned long long)direct_host_bytes,(unsigned long long)direct_host_raw_bytes,
                (unsigned long long)staged_host_bytes,host_copy_ms);
        }
        if(mode==pass::combined&&host_active)throw std::runtime_error("unretired host slots");
        if(ordinary_slots){
            if(ordinary_active||ordinary_bytes+ordinary_fallback_bytes!=staged_host_bytes)
                throw std::runtime_error("ordinary staging accounting mismatch");
            std::fprintf(stderr,"roots ordinary CPU staging: slots=%zu capacity=%llu bytes=%llu fallback=%llu peak=%zu alloc_ms=%.3f copy_ms=%.3f\n",
                ordinary_slots,(unsigned long long)ordinary_capacity,(unsigned long long)ordinary_bytes,
                (unsigned long long)ordinary_fallback_bytes,ordinary_peak,ordinary_alloc_ms,ordinary_copy_ms);
        }
        if(reserve_lookahead){
            if(!unsubmitted_host_ranks.empty())throw std::logic_error("unsubmitted CPU ranks");
            std::fprintf(stderr,"roots staging rank guard: lookahead=%zu host_admissions=%zu gpu_admissions=%zu\n",
                reserve_lookahead,rank_guard_hosts,rank_guard_gpu);
        }
        if(gpu_reserved){
            std::fprintf(stderr,"roots staging reservation: depth=%zu gpu_reserved=%zu host_limit=%zu host_peak=%zu gpu_admissions=%zu host_loans=%zu\n",
                depth,gpu_reserved,host_limit,host_active_peak,reserved_gpu_admissions,loaned_host_admissions);
        }
        if(worker_count){
            if(host_async_bytes!=staged_host_bytes||host_copying)
                throw std::runtime_error("async host copy accounting mismatch");
            std::fprintf(stderr,"roots async host copy: workers=%zu jobs=%zu bytes=%llu peak=%zu copy_sum_ms=%.3f wait_ms=%.3f\n",
                worker_count,host_copy_jobs,(unsigned long long)host_async_bytes,host_copy_peak,host_copy_ms,host_copy_wait_ms);
        }
        if(scheduler){
            for(size_t i=0;i<scheduler->size();++i){
                if(scheduler->planned(i)!=scheduler->completed(i))
                    throw std::runtime_error("striped scheduler incomplete lane");
                std::fprintf(stderr,"striped scheduler=adaptive lane=%zu planned_bytes=%llu completed_bytes=%llu peak_pending=%zu peak_pending_bytes=%llu\n",
                    i,(unsigned long long)scheduler->planned(i),(unsigned long long)scheduler->completed(i),
                    scheduler->peak(i),(unsigned long long)scheduler->peak_bytes(i));
            }
        }
    }
    void initialize(uint32_t family){
        if(imported_host_)initialize_imported();else initialize_mapped();
        VkCommandPoolCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk_check(vkCreateCommandPool(device_,&pi,nullptr,&pool_));
        const auto count=rolling_?lanes_*2:2;
        const char* profile=std::getenv("WDS_NVME_GPU_TIMESTAMPS");
        if(rolling_&&profile&&!std::strcmp(profile,"1")){
            uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(physical_,&n,nullptr);
            std::vector<VkQueueFamilyProperties> q(n);
            vkGetPhysicalDeviceQueueFamilyProperties(physical_,&n,q.data());
            if(family<n&&q[family].timestampValidBits&&q[family].timestampValidBits<=64){
                timestamp_bits_=q[family].timestampValidBits;
                VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical_,&props);
                timestamp_period_=props.limits.timestampPeriod;
                VkQueryPoolCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=uint32_t(2*count);
                vk_check(vkCreateQueryPool(device_,&qi,nullptr,&timestamps_));
            }
        }
        VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=pool_;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=static_cast<uint32_t>(count);
        std::array<VkCommandBuffer,wds_nvme::max_depth> cmds{};vk_check(vkAllocateCommandBuffers(device_,&ca,cmds.data()));
        for(size_t j=0;j<count;++j){
            auto& w=rolling_?rolling_slots_[j].gpu:waves_[j];
            w.cmd=cmds[j];VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vk_check(vkCreateFence(device_,&fi,nullptr,&w.fence));
            if(rolling_){rolling_slots_[j].event=CreateEventW(nullptr,TRUE,FALSE,nullptr);if(!rolling_slots_[j].event)throw std::runtime_error("create rolling read event");}
        }
    }
public:
    // Exclusive synchronized transfer-capable queue. Native caller owns
    // device lifetime, queue ownership and prior GPU access completion.
    vulkan_host_ingress(VkPhysicalDevice p,VkDevice d,VkQueue q,uint32_t family,std::size_t chunk,std::size_t depth,bytes budget,bool import_host=true,bool rolling=false,
        std::function<void(VkCommandBuffer,VkFence)> submit_hook={})
        :physical_(p),device_(d),queue_(q),capacity_(0),imported_host_(import_host),rolling_(rolling),chunk_(chunk),lanes_(depth/2),submit_hook_(std::move(submit_hook)){
        if(!p||!d||!q||!chunk||chunk>wds_nvme::max_model_request||chunk%65536||
           depth<2||depth>wds_nvme::max_depth||depth%2||budget<64*wds_nvme::MiB||budget>wds_nvme::max_experimental_inflight||
           depth>budget/chunk)throw std::invalid_argument("GPU ingress requires even depth 2..32 and aligned bounded chunks");
        capacity_=bytes(chunk)*depth;
        try{initialize(family);}catch(...){cleanup();throw;}
    }
    vulkan_host_ingress(const vulkan_host_ingress&)=delete;
    vulkan_host_ingress& operator=(const vulkan_host_ingress&)=delete;
    ~vulkan_host_ingress(){cleanup();}
    bytes imported_bytes() const noexcept{return imported_;}
    bytes host_committed_bytes() const noexcept{return committed_;}
    // Trusted backend-owned destination ranges. Caller holds all buffer
    // references, validates allocation bounds/ownership, and supplies an
    // exclusive model-load synchronization scope. This does not allocate
    // destination memory or perform the cross-family compute handoff.
    struct native_range {bytes file_offset;VkBuffer buffer;bytes buffer_offset,length;unsigned char * host_dest=nullptr;uint64_t priority=0;size_t publication_id=SIZE_MAX;};
    // Synthetic publication into caller-owned, unused allocations.
    // No file read, no readback, no retained model contents. Every
    // destination byte will be replaced by the actual loader.
    gpu_ingress_result prewarm_native_ranges(const std::vector<native_range>& ranges,bool device_fill=false){
        std::lock_guard<std::mutex> lock(mutex_);
        if(!rolling_||ranges.empty())throw std::invalid_argument("native prewarm configuration");
        std::vector<piece> pieces;bytes total=0;
        for(const auto& r:ranges){
            if(!r.buffer||!r.length||r.buffer_offset%4||r.length%4||
               r.length>UINT64_MAX-r.buffer_offset||r.length>UINT64_MAX-total)
                throw std::invalid_argument("native prewarm range");
            total+=r.length;
            for(bytes at=0;at<r.length;){
                const auto k=std::min<bytes>(chunk_,r.length-at);
                if(pieces.size()>=1048576)throw std::length_error("native prewarm plan too large");
                pieces.push_back({0,r.buffer,r.buffer_offset+at,k,false});at+=k;
            }
        }
        gpu_ingress_result result(address{});result.staging_capacity=capacity_;result.retained_staging_bytes=committed_;
        const auto start=clock::now();
        std::memset(host_,0,host_size(capacity_));
        rolling_read(INVALID_HANDLE_VALUE,INVALID_HANDLE_VALUE,pieces,result,device_fill?pass::gpu_fill:pass::gpu_only);
        if(result.gpu_bytes!=total||result.requests)throw std::runtime_error("native prewarm incomplete");
        if(device_fill){
            // After full-device fill, exercise the real host->GPU copy
            // path once per slot where capacity permits. No extra arena.
            // The small copy is counted separately from filled bytes.
            const auto depth=lanes_*2;
            const auto sample=std::min<bytes>(64*1024,(ranges.front().length/depth)&~bytes(3));
            if(!sample)throw std::runtime_error("prewarm sample range too small");
            std::vector<piece> samples;
            for(std::size_t j=0;j<depth;++j)
                samples.push_back({0,ranges.front().buffer,ranges.front().buffer_offset+sample*j,sample,false});
            gpu_ingress_result copy(address{});
            rolling_read(INVALID_HANDLE_VALUE,INVALID_HANDLE_VALUE,samples,copy,pass::gpu_only);
            if(copy.gpu_bytes!=sample*depth||copy.requests)throw std::runtime_error("prewarm sample copy incomplete");
            result.gpu_submissions+=copy.gpu_submissions;
            result.gpu_submit_ms+=copy.gpu_submit_ms;
            result.gpu_fence_wait_ms+=copy.gpu_fence_wait_ms;
            result.fence_timeouts+=copy.fence_timeouts;
        }
        result.ingress_ms=ms(start);
        return result;
    }
    gpu_ingress_result load_native_ranges(HANDLE file,std::size_t alignment,const std::vector<native_range>& ranges){
        std::lock_guard<std::mutex> lock(mutex_);
        if(!rolling_||!alignment||alignment>chunk_||chunk_%alignment||reinterpret_cast<uintptr_t>(host_)%alignment||
            !file||file==INVALID_HANDLE_VALUE||ranges.empty())throw std::invalid_argument("native GPU ingress configuration");
        LARGE_INTEGER size{};
        if(!GetFileSizeEx(file,&size)||size.QuadPart<=0)throw std::runtime_error("native ingress file length");
        std::vector<piece> pieces;bytes total=0;
        for(const auto& r:ranges){
            if(!r.buffer||!r.length||r.file_offset%alignment||r.length%alignment||r.buffer_offset%4||r.length%4||
                r.file_offset>bytes(size.QuadPart)||r.length>bytes(size.QuadPart)-r.file_offset||r.length>UINT64_MAX-r.buffer_offset||r.length>UINT64_MAX-total)
                throw std::invalid_argument("native GPU ingress range");
            total+=r.length;
            for(bytes at=0;at<r.length;){
                auto k=std::min<bytes>(chunk_,r.length-at);
                if(pieces.size()>=1048576)throw std::length_error("native ingress plan too large");
                pieces.push_back({r.file_offset+at,r.buffer,r.buffer_offset+at,k,alignment>1});at+=k;
            }
        }
        gpu_ingress_result result(address{});result.staging_capacity=capacity_;result.retained_staging_bytes=committed_;
        auto start=clock::now();rolling_read(file,file,pieces,result);result.ingress_ms=ms(start);
        if(result.gpu_bytes!=total||result.unbuffered+result.buffered!=total)throw std::runtime_error("native GPU ingress incomplete");
        return result;
    }

    // Multiple independently opened shard handles share the same rolling
    // staging slots. Order is supplied by the caller (normally round robin).
    // All handles and destination allocations outlive this synchronous call.
    struct native_source_range {HANDLE file;size_t alignment;native_range range;size_t lane=SIZE_MAX;};
    gpu_ingress_result load_native_sources(const std::vector<native_source_range>& ranges,
            const range_retired_callback& on_retired={}){
        std::lock_guard<std::mutex> lock(mutex_);
        if(!rolling_||ranges.empty())throw std::invalid_argument("multi-source rolling ingress configuration");
        std::vector<piece> pieces;bytes total=0,host_total=0;
        const char* direct_env=std::getenv("WDS_NVME_DIRECT_HOST_INGRESS");
        const bool direct_requested=direct_env&&std::strcmp(direct_env,"1")==0;
        std::vector<std::pair<HANDLE,bytes>> sizes;
        for(const auto& entry:ranges){
            const auto& r=entry.range;const auto alignment=entry.alignment;const auto file=entry.file;
            if(!file||file==INVALID_HANDLE_VALUE||!alignment||alignment>chunk_||chunk_%alignment||
               reinterpret_cast<uintptr_t>(host_)%alignment||(!r.buffer&&!r.host_dest)||(r.buffer&&r.host_dest)||!r.length||
               r.file_offset%alignment||r.length%alignment||(!r.host_dest&&(r.buffer_offset%4||r.length%4))||
               (r.host_dest&&r.length>UINTPTR_MAX-reinterpret_cast<uintptr_t>(r.host_dest))||
               r.length>UINT64_MAX-r.buffer_offset||r.length>UINT64_MAX-total)
                throw std::invalid_argument("multi-source GPU ingress range");
            auto found=std::find_if(sizes.begin(),sizes.end(),[&](const auto& p){return p.first==file;});
            if(found==sizes.end()){
                LARGE_INTEGER size{};
                if(!GetFileSizeEx(file,&size)||size.QuadPart<=0)throw std::runtime_error("multi-source file length");
                sizes.push_back({file,bytes(size.QuadPart)});found=std::prev(sizes.end());
            }
            if(r.file_offset>found->second||r.length>found->second-r.file_offset)
                throw std::invalid_argument("multi-source file bounds");
            total+=r.length;if(r.host_dest)host_total+=r.length;
            for(bytes at=0;at<r.length;){
                auto k=std::min<bytes>(chunk_,r.length-at);
                if(pieces.size()>=1048576)throw std::length_error("multi-source plan too large");
                auto* host_dest=r.host_dest?r.host_dest+at:nullptr;
                // Raw offset/length already validated; also require an aligned
                // final address. Buffered edge reads permit byte alignment.
                const bool direct=direct_requested&&host_dest&&
                    reinterpret_cast<uintptr_t>(host_dest)%alignment==0;
                pieces.push_back({r.file_offset+at,r.buffer,r.buffer_offset+at,k,alignment>1,file,entry.lane,
                    host_dest,r.publication_id,direct,r.priority});at+=k;
            }
        }
        gpu_ingress_result result(address{});
        result.staging_capacity=capacity_;result.retained_staging_bytes=committed_;
        const auto start=clock::now();
        rolling_read(INVALID_HANDLE_VALUE,INVALID_HANDLE_VALUE,pieces,result,pass::combined,on_retired);
        result.ingress_ms=ms(start);
        if(result.gpu_bytes!=total-host_total||result.host_bytes!=host_total||result.unbuffered+result.buffered!=total)
            throw std::runtime_error("multi-source destination ingress incomplete");
        return result;
    }
    gpu_ingress_result load(fabric& f,const std::string& hw,const std::filesystem::path& path,const ingress_initializer& init={},bool diagnose=false){
        std::lock_guard<std::mutex> lock(mutex_);
        if(diagnose&&(!rolling_||!init))throw std::invalid_argument("isolated diagnostics require rolling mode and destination initialization");
        if(!std::filesystem::is_regular_file(path))throw std::invalid_argument("regular file required");
        file_detail::handle normal,raw;
        normal.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
        LARGE_INTEGER size{};
        if(normal.value==INVALID_HANDLE_VALUE||GetFileType(normal.value)!=FILE_TYPE_DISK||!GetFileSizeEx(normal.value,&size)||size.QuadPart<=0)
            throw std::runtime_error("open GPU ingress file");
        const bytes n=static_cast<bytes>(size.QuadPart);
        if(n%4)throw std::runtime_error("GPU ingress requires four-byte aligned length");
        raw.value=ReOpenFile(normal.value,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING);
        FILE_STORAGE_INFO storage{};FILE_ALIGNMENT_INFO alignment{};std::size_t sector=0;
        if(raw.value!=INVALID_HANDLE_VALUE&&GetFileInformationByHandleEx(normal.value,FileStorageInfo,&storage,sizeof(storage))&&
           GetFileInformationByHandleEx(raw.value,FileAlignmentInfo,&alignment,sizeof(alignment))){
            sector=std::max({size_t(storage.LogicalBytesPerSector),size_t(storage.PhysicalBytesPerSectorForPerformance),
                size_t(storage.PhysicalBytesPerSectorForAtomicity),size_t(alignment.AlignmentRequirement)+1});
            if(!sector||sector<4||sector>chunk_||chunk_%sector||reinterpret_cast<uintptr_t>(host_)%sector||(sector&(sector-1)))sector=0;
        }
        auto t=clock::now();auto a=f.allocate(hw,n);gpu_ingress_result r(a);r.allocation_ms=ms(t);
        r.staging_capacity=capacity_;r.retained_staging_bytes=committed_;
        auto make_plan=[&](allocation& dest,bytes offset,bytes length){
                std::vector<piece> pieces;bytes file_at=0;
                auto add=[&](VkBuffer buf,bytes at,bytes count,bool unbuffered){
                    while(count){
                        const bytes k=std::min<bytes>(chunk_,count);
                        if(pieces.size()>=1048576)throw std::length_error("GPU ingress plan too large");
                        pieces.push_back({file_at,buf,at,k,unbuffered});file_at+=k;at+=k;count-=k;
                    }
                };
                dest.visit_spans(offset,length,[&](allocation& p,bytes at,bytes count){
                    auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(p,at));
                    if(!v||v->device()!=device_||!count||count%4||at%4||count>length-file_at)
                        throw std::runtime_error("GPU ingress destination incompatible");
                    const bytes head=sector?std::min(count,(sector-file_at%sector)%sector):count;
                    const bytes mid=sector?(count-head)/sector*sector:0;
                    add(v->buffer(),at,head,false);add(v->buffer(),at+head,mid,true);
                    add(v->buffer(),at+head+mid,count-head-mid,false);
                });
                if(file_at!=length)throw std::runtime_error("incomplete GPU ingress spans");
            return pieces;
        };
        try{
            if(diagnose){
                // Component microbenchmarks deliberately precede the real
                // destination canary. The GPU-only pass copies synthetic
                // repeated ring contents, never qualified model bytes.
                const auto begin=clock::now();
                f.with_allocation(a,n,[&](allocation& dest,bytes offset,bytes length){
                    const auto pieces=make_plan(dest,offset,length);
                    gpu_ingress_result storage(a),gpu(a);
                    auto t0=clock::now();
                    rolling_read(normal.value,raw.value,pieces,storage,pass::storage_only);
                    r.storage_only_ms=ms(t0);r.storage_only_bytes=storage.unbuffered+storage.buffered;
                    r.storage_only_unbuffered=storage.unbuffered;
                    if(r.storage_only_bytes!=length||storage.gpu_bytes)throw std::runtime_error("storage diagnostic accounting");
                    // Initialize all slots; do not rely on undefined data
                    // in slots that did not participate in the read pass.
                    std::memset(host_,0x69,host_size(capacity_));MemoryBarrier();
                    t0=clock::now();
                    rolling_read(normal.value,raw.value,pieces,gpu,pass::gpu_only);
                    r.gpu_only_ms=ms(t0);r.gpu_only_bytes=gpu.gpu_bytes;
                    if(r.gpu_only_bytes!=length||gpu.requests)throw std::runtime_error("GPU diagnostic accounting");
                });
                r.diagnostic_ms=ms(begin);
            }
            // Reset the ring and inverse-source destination canary AFTER
            // diagnostics, so neither pass can conceal a failed actual load.
            if(init){const auto reset=clock::now();std::memset(host_,0xa5,host_size(capacity_));r.ring_reset_ms=ms(reset);}
            if(init)f.with_allocation(a,n,init);
            const auto start=clock::now();
            f.with_allocation(a,n,[&](allocation& dest,bytes offset,bytes length){
                auto pieces=make_plan(dest,offset,length);
                if(rolling_){
                    rolling_read(normal.value,raw.value,pieces,r);
                    if(r.gpu_bytes!=length||r.unbuffered+r.buffered!=length)throw std::runtime_error("incomplete rolling GPU ingress");
                    return;
                }
                const wds_nvme::settings io{lanes_,chunk_,host_size(std::max<bytes>(64*wds_nvme::MiB,capacity_)),false,false,false};
                for(std::size_t pos=0,batch=0;pos<pieces.size();++batch){
                    const auto half=batch%2;auto& w=waves_[half];
                    wait(w,r);
                    const auto count=std::min(lanes_,pieces.size()-pos);
                    const bytes base=bytes(half)*lanes_*chunk_;
                    std::vector<wds_nvme::range> direct,buffered;
                    for(size_t j=0;j<count;++j){
                        auto& p=pieces[pos+j];wds_nvme::range range{p.file_offset,host_+host_size(base+j*chunk_),host_size(p.length)};
                        (p.unbuffered?direct:buffered).push_back(range);
                    }
                    auto read=[&](HANDLE file,const std::vector<wds_nvme::range>& ranges,size_t align,bytes& total){
                        if(ranges.empty())return;
                        wds_nvme::stats s{};
                        if(!reads_.run_many(file,ranges.data(),ranges.size(),align,io,s))
                            throw std::runtime_error("imported host RAM ReadFile failed: "+std::to_string(s.error));
                        total+=s.completed;r.requests+=s.requests;r.peak_pending=std::max(r.peak_pending,s.peak_pending);
                        r.submit_ms+=s.submit_ms;r.wait_ms+=s.wait_ms;r.completion_ms+=s.completion_ms;
                        r.synchronous_requests+=s.synchronous_requests;r.pending_requests+=s.pending_requests;
                    };
                    read(raw.value,direct,sector,r.unbuffered);read(normal.value,buffered,1,r.buffered);
                    // Windows I/O completion establishes host data availability.
                    // Coherent imported system RAM on x64, no CPU payload copy.
                    // The original host pointer is not vkMapMemory; platform
                    // synchronization is required for this external access.
                    MemoryBarrier();
                    auto submit_start=clock::now();
                    vk_check(vkResetFences(device_,1,&w.fence));vk_check(vkResetCommandBuffer(w.cmd,0));
                    VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vk_check(vkBeginCommandBuffer(w.cmd,&begin));
                    VkMemoryBarrier ready{};ready.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
                    vkCmdPipelineBarrier(w.cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&ready,0,nullptr,0,nullptr);
                    bytes moved=0;
                    for(size_t j=0;j<count;++j){
                        auto& p=pieces[pos+j];VkBufferCopy copy{buffer_base_+base+j*chunk_,p.dest_offset,p.length};
                        vkCmdCopyBuffer(w.cmd,buffer_,p.dest,1,&copy);moved+=p.length;
                    }
                    VkMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(w.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&done,0,nullptr,0,nullptr);
                    vk_check(vkEndCommandBuffer(w.cmd));VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&w.cmd;
                    vk_check(vkQueueSubmit(queue_,1,&si,w.fence));w.busy=true;
                    r.gpu_submit_ms+=ms(submit_start);r.gpu_bytes+=moved;++r.gpu_submissions;pos+=count;
                }
                for(auto& w:waves_)wait(w,r);
                if(r.gpu_bytes!=length||r.unbuffered+r.buffered!=length)throw std::runtime_error("incomplete GPU ingress");
            });
            r.ingress_ms=ms(start);
        }catch(...){drain();f.release(a);throw;}
        return r;
    }
};
}
