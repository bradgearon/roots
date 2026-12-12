#pragma once
// Experimental Windows host allocation -> Vulkan transfer path.
// The source is ordinary VirtualAlloc RAM, never a device-local mapping.
// VK_EXT_external_memory_host must be enabled on the caller's device.
// Require x64 coherent, non-device-local imported memory. No peer DMA claim.
#include "windows-ingress.h"
#include "vulkan-provider.h"
#include "arena-provider.h"
namespace roots::memory {
struct gpu_ingress_result : file_ingress_result {
    bytes gpu_bytes=0,gpu_submissions=0;
    double gpu_submit_ms=0,gpu_fence_wait_ms=0,ring_reset_ms=0;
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
    void* raw_=nullptr;
    unsigned char* host_=nullptr;
    bytes capacity_,imported_=0,committed_=0,buffer_base_=0;
    bool imported_host_;
    void* mapped_=nullptr;
    std::size_t chunk_,lanes_;
    wds_nvme::queue reads_;
    std::mutex mutex_;
    struct wave {
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        VkFence fence=VK_NULL_HANDLE;
        bool busy=false;
    };
    std::array<wave,2> waves_{};
    struct piece {bytes file_offset;VkBuffer dest;bytes dest_offset,length;bool unbuffered;};
    static bytes round_up(bytes n,bytes a){
        if(!a||n>UINT64_MAX-(a-1))throw std::length_error("host import alignment");
        return (n+a-1)/a*a;
    }
    void cleanup() noexcept{
        // Device/queue are caller-owned and must outlive the context.
        // No host allocation is released before the last GPU access.
        if(device_&&(waves_[0].busy||waves_[1].busy))(void)vkDeviceWaitIdle(device_);
        for(auto& w:waves_)if(w.fence)vkDestroyFence(device_,w.fence,nullptr);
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
    void initialize(uint32_t family){
        if(imported_host_)initialize_imported();else initialize_mapped();
        VkCommandPoolCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk_check(vkCreateCommandPool(device_,&pi,nullptr,&pool_));
        VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=pool_;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=2;
        VkCommandBuffer cmds[2]{};vk_check(vkAllocateCommandBuffers(device_,&ca,cmds));
        for(size_t j=0;j<2;++j){
            waves_[j].cmd=cmds[j];VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            vk_check(vkCreateFence(device_,&fi,nullptr,&waves_[j].fence));
        }
    }
public:
    // Exclusive synchronized transfer-capable queue. Native caller owns
    // device lifetime, queue ownership and prior GPU access completion.
    vulkan_host_ingress(VkPhysicalDevice p,VkDevice d,VkQueue q,uint32_t family,std::size_t chunk,std::size_t depth,bytes budget,bool import_host=true)
        :physical_(p),device_(d),queue_(q),capacity_(0),imported_host_(import_host),chunk_(chunk),lanes_(depth/2){
        if(!p||!d||!q||!chunk||chunk>wds_nvme::max_model_request||chunk%65536||
           depth<2||depth>wds_nvme::max_depth||depth%2||budget<64*wds_nvme::MiB||budget>256*wds_nvme::MiB||
           depth>budget/chunk)throw std::invalid_argument("GPU ingress requires even depth 2..32 and aligned bounded chunks");
        capacity_=bytes(chunk)*depth;
        try{initialize(family);}catch(...){cleanup();throw;}
    }
    vulkan_host_ingress(const vulkan_host_ingress&)=delete;
    vulkan_host_ingress& operator=(const vulkan_host_ingress&)=delete;
    ~vulkan_host_ingress(){cleanup();}
    bytes imported_bytes() const noexcept{return imported_;}
    bytes host_committed_bytes() const noexcept{return committed_;}
    gpu_ingress_result load(fabric& f,const std::string& hw,const std::filesystem::path& path,const ingress_initializer& init={}){
        std::lock_guard<std::mutex> lock(mutex_);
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
        // Do not let the previous trial's ring contents mask missing I/O.
        // This is qualification-only preparation outside ingress timing.
        if(init){const auto reset=clock::now();std::memset(host_,0xa5,host_size(capacity_));r.ring_reset_ms=ms(reset);}
        try{
            if(init)f.with_allocation(a,n,init);
            const auto start=clock::now();
            f.with_allocation(a,n,[&](allocation& dest,bytes offset,bytes length){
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
                const wds_nvme::settings io{lanes_,chunk_,256*wds_nvme::MiB,false,false,false};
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
