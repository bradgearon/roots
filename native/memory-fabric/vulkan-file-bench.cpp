// Explicit physical Windows/Vulkan file-to-segmented-memory acceptance.
// Read-only source, bounded host staging and independent GPU copy.
// No external DMA qualification, no unsafe direct ReadFile into VRAM.
#include "windows-ingress.h"
#include "arena-provider.h"
#include "segmented-provider.h"
#include "vulkan-provider.h"
#include "vulkan-host-ingress.h"
#include "vulkan-transfer-queue.h"
#include <cstdio>
#include <cwchar>
#include <limits>
using namespace roots::memory;
namespace {
constexpr bytes MiB=1024ull*1024, GiB=1024*MiB, window=16*MiB;
using clock_type=std::chrono::steady_clock;
double elapsed(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
struct cpu_sample {bool valid=false;uint64_t kernel=0,user=0;};
cpu_sample sample_cpu(){
    FILETIME created{},exited{},kernel{},user{};
    if(!GetProcessTimes(GetCurrentProcess(),&created,&exited,&kernel,&user))return {};
    auto ticks=[](FILETIME t){return (uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime;};
    return {true,ticks(kernel),ticks(user)};
}
bytes number(const wchar_t* s){
    bytes n=0;if(!*s)throw std::invalid_argument("empty argument");
    for(;*s;++s){if(*s<L'0'||*s>L'9'||n>(UINT64_MAX-bytes(*s-L'0'))/10)throw std::invalid_argument("invalid integer");n=n*10+bytes(*s-L'0');}
    return n;
}
struct gpu {
    VkInstance instance=VK_NULL_HANDLE;VkPhysicalDevice physical=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;VkQueue queue=VK_NULL_HANDLE;uint32_t family=UINT32_MAX;
    bool budget_supported=false,host_import_supported=false;
    ~gpu(){if(device){vkDeviceWaitIdle(device);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
    void open(bytes index,bool want_host_import,transfer_queue_policy policy=transfer_queue_policy::graphics){
        VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
        vk_check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t n=0;vk_check(vkEnumeratePhysicalDevices(instance,&n,nullptr));if(!n||index>=n)throw std::runtime_error("Vulkan device index");
        std::vector<VkPhysicalDevice> devices(n);vk_check(vkEnumeratePhysicalDevices(instance,&n,devices.data()));
        if(index>=n)throw std::runtime_error("Vulkan enumeration changed");
        physical=devices[host_size(index)];VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);
        if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)throw std::runtime_error("select a discrete GPU");
        std::printf("gpu=%s index=%llu\n",props.deviceName,(unsigned long long)index);
        uint32_t extension_count=0;
        if(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extension_count,nullptr)==VK_SUCCESS){
            std::vector<VkExtensionProperties> extensions(extension_count);
            if(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extension_count,extensions.data())==VK_SUCCESS){
                for(uint32_t i=0;i<extension_count;++i){
                    if(std::strcmp(extensions[i].extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)==0)budget_supported=true;
                    if(std::strcmp(extensions[i].extensionName,VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)==0)host_import_supported=true;
                }
            }
        }
        std::printf("memory_budget_supported=%d external_host_memory_supported=%d pid=%lu\n",int(budget_supported),int(host_import_supported),(unsigned long)GetCurrentProcessId());
        if(want_host_import&&!host_import_supported)throw std::runtime_error("VK_EXT_external_memory_host unavailable; GPU ingress not supported");
        uint32_t nf=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&nf,nullptr);std::vector<VkQueueFamilyProperties> q(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&nf,q.data());
        for(uint32_t i=0;i<nf;++i)
            std::printf("queue_family=%u flags=0x%x queues=%u\n",i,unsigned(q[i].queueFlags),q[i].queueCount);
        family=select_transfer_family(q,policy);
        if(family==UINT32_MAX)throw std::runtime_error("no compatible Vulkan queue family");
        std::printf("selected_queue_family=%u transfer_only=%d queue_policy=%s\n",family,int(dedicated_transfer(q[family])),
            policy==transfer_queue_policy::automatic?"auto":policy==transfer_queue_policy::transfer?"transfer":"graphics");
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        std::vector<const char*> extensions;
        if(budget_supported)extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if(want_host_import)extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        di.enabledExtensionCount=static_cast<uint32_t>(extensions.size());di.ppEnabledExtensionNames=extensions.data();
        vk_check(vkCreateDevice(physical,&di,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
    }
    // Timestamp in the same local time basis as nvidia-smi. Estimates,
    // not physical residency or process-specific framebuffer counters.
    void phase(bytes trial,const char* name){
        SYSTEMTIME t{};GetLocalTime(&t);
        VkPhysicalDeviceMemoryProperties2 props{};props.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};budget.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        if(budget_supported)props.pNext=&budget;
        vkGetPhysicalDeviceMemoryProperties2(physical,&props);
        MEMORYSTATUSEX host{};host.dwLength=sizeof(host);const bool host_ok=GlobalMemoryStatusEx(&host)!=FALSE;
        std::printf("phase trial=%llu name=%s local_time=%04u-%02u-%02uT%02u:%02u:%02u.%03u memory_budget_supported=%d",(unsigned long long)trial,name,
            unsigned(t.wYear),unsigned(t.wMonth),unsigned(t.wDay),unsigned(t.wHour),unsigned(t.wMinute),unsigned(t.wSecond),unsigned(t.wMilliseconds),int(budget_supported));
        if(host_ok)std::printf(" host_available_bytes=%llu host_memory_load_pct=%lu",(unsigned long long)host.ullAvailPhys,(unsigned long)host.dwMemoryLoad);
        for(uint32_t h=0;h<props.memoryProperties.memoryHeapCount;++h){
            const auto& heap=props.memoryProperties.memoryHeaps[h];
            std::printf(" heap%u_local=%d heap%u_size_bytes=%llu",h,int((heap.flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)!=0),h,(unsigned long long)heap.size);
            if(budget_supported)std::printf(" heap%u_usage_bytes=%llu heap%u_budget_bytes=%llu",h,(unsigned long long)budget.heapUsage[h],h,(unsigned long long)budget.heapBudget[h]);
        }
        std::puts("");std::fflush(stdout);
    }
};
// One reusable, explicitly non-device-local host readback buffer.
// GPU reads every byte; CPU compares against an independently read file.
struct readback {
    gpu& g;VkBuffer buffer=VK_NULL_HANDLE;VkDeviceMemory memory=VK_NULL_HANDLE;VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd=VK_NULL_HANDLE;VkFence fence=VK_NULL_HANDLE;void* mapping=nullptr;bool coherent=false;
    explicit readback(gpu& state):g(state){}
    ~readback(){
        if(g.device)vkDeviceWaitIdle(g.device);
        if(mapping)vkUnmapMemory(g.device,memory);
        if(fence)vkDestroyFence(g.device,fence,nullptr);
        if(pool)vkDestroyCommandPool(g.device,pool,nullptr);
        if(buffer)vkDestroyBuffer(g.device,buffer,nullptr);
        if(memory)vkFreeMemory(g.device,memory,nullptr);
    }
    void init(){
        VkBufferCreateInfo b{};b.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;b.size=window;b.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(g.device,&b,nullptr,&buffer));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(g.device,buffer,&req);
        VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(g.physical,&props);
        uint32_t type=UINT32_MAX;int best=-1;
        for(uint32_t i=0;i<props.memoryTypeCount;++i){
            auto flags=props.memoryTypes[i].propertyFlags;
            if(!(req.memoryTypeBits&(1u<<i))||!(flags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)||(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))continue;
            const int score=(flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT?2:0)+(flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT?1:0);
            if(score>best){best=score;type=i;}
        }
        if(type==UINT32_MAX)throw std::runtime_error("no independent system-RAM readback memory");
        coherent=(props.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)!=0;
        VkMemoryAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;ai.allocationSize=req.size;ai.memoryTypeIndex=type;
        vk_check(vkAllocateMemory(g.device,&ai,nullptr,&memory));vk_check(vkBindBufferMemory(g.device,buffer,memory,0));
        vk_check(vkMapMemory(g.device,memory,0,VK_WHOLE_SIZE,0,&mapping));
        VkCommandPoolCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;pi.queueFamilyIndex=g.family;
        vk_check(vkCreateCommandPool(g.device,&pi,nullptr,&pool));
        VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
        vk_check(vkAllocateCommandBuffers(g.device,&ca,&cmd));
        VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;vk_check(vkCreateFence(g.device,&fi,nullptr,&fence));
    }
    void copy(VkBuffer source,bytes offset,bytes n){
        if(!n||n>window||offset%4||n%4)throw std::invalid_argument("GPU copy range");
        vk_check(vkResetFences(g.device,1,&fence));vk_check(vkResetCommandBuffer(cmd,0));
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cmd,&begin));
        VkBufferMemoryBarrier ready{};ready.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        ready.srcQueueFamilyIndex=ready.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;ready.buffer=source;ready.offset=offset;ready.size=n;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&ready,0,nullptr);
        VkBufferCopy range{offset,0,n};vkCmdCopyBuffer(cmd,source,buffer,1,&range);
        VkBufferMemoryBarrier done{};done.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;done.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        done.srcQueueFamilyIndex=done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;done.buffer=buffer;done.size=n;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&done,0,nullptr);
        vk_check(vkEndCommandBuffer(cmd));VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&cmd;
        vk_check(vkQueueSubmit(g.queue,1,&si,fence));
        auto status=vkWaitForFences(g.device,1,&fence,VK_TRUE,UINT64_MAX);
        if(status!=VK_SUCCESS){(void)vkDeviceWaitIdle(g.device);vk_check(status);}
        if(!coherent){VkMappedMemoryRange r{};r.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;r.memory=memory;r.size=VK_WHOLE_SIZE;vk_check(vkInvalidateMappedMemoryRanges(g.device,1,&r));}
    }
};
}
int wmain(int argc,wchar_t** argv){
    try{
        if(argc<2||argc>12)throw std::invalid_argument("usage: roots-memory-fabric-bench FILE [device-index=0] [segment-MiB=1024] [repeats=2] [copy=normal|streaming|compare] [chunk-MiB=64] [queue-depth=4] [budget-MiB=256] [publication=inline|worker|compare|gpu|gpu-mapped|gpu-rolling|gpu-mapped-rolling] [diagnostics=none|diagnose] [queue=auto|graphics|transfer]");
        const auto index=argc>2?number(argv[2]):0, seg=argc>3?number(argv[3]):1024, repeats=argc>4?number(argv[4]):2;
        const std::wstring mode=argc>5?argv[5]:L"normal";
        if(mode!=L"normal"&&mode!=L"streaming"&&mode!=L"compare")throw std::invalid_argument("copy mode");
        const auto chunk=argc>6?number(argv[6]):64,depth=argc>7?number(argv[7]):4,io_budget=argc>8?number(argv[8]):256;
        if(!chunk||chunk>64||!depth||depth>32||io_budget<64||io_budget>256||chunk*depth>io_budget)
            throw std::invalid_argument("chunk MiB 1..64, depth 1..32, budget MiB 64..256; chunk*depth must fit budget");
        const std::wstring publication=argc>9?argv[9]:L"inline";
        if(publication!=L"inline"&&publication!=L"worker"&&publication!=L"compare"&&publication!=L"gpu"&&publication!=L"gpu-mapped"&&publication!=L"gpu-rolling"&&publication!=L"gpu-mapped-rolling")throw std::invalid_argument("publication mode");
        const bool rolling=publication==L"gpu-rolling"||publication==L"gpu-mapped-rolling";
        const bool imported_route=publication==L"gpu"||publication==L"gpu-rolling";
        const bool gpu_route=imported_route||publication==L"gpu-mapped"||publication==L"gpu-mapped-rolling";
        const std::wstring diagnostics=argc>10?argv[10]:L"none",queue_mode=argc>11?argv[11]:(rolling?L"auto":L"graphics");
        if(diagnostics!=L"none"&&diagnostics!=L"diagnose")throw std::invalid_argument("diagnostics mode");
        if(queue_mode!=L"graphics"&&queue_mode!=L"transfer"&&queue_mode!=L"auto")throw std::invalid_argument("queue mode");
        const bool diagnose=diagnostics==L"diagnose";
        const auto policy=queue_mode==L"auto"?transfer_queue_policy::automatic:
            queue_mode==L"transfer"?transfer_queue_policy::transfer:transfer_queue_policy::graphics;
        if((diagnose||policy!=transfer_queue_policy::graphics)&&!rolling)throw std::invalid_argument("diagnostics and transfer queue require rolling GPU route");
        if(gpu_route&&(mode!=L"normal"||depth<2||depth%2))throw std::invalid_argument("GPU route requires normal mode and even queue depth");
        if(publication==L"compare"&&mode==L"compare")throw std::invalid_argument("compare one variable at a time");
        if(seg<16||seg>3072||!repeats||repeats>10)throw std::invalid_argument("segment MiB 16..3072, repeats 1..10");
        std::filesystem::path path(argv[1]);
        if(!std::filesystem::is_regular_file(path))throw std::runtime_error("regular file required");
        // Keep read-only handle open throughout every load and verification:
        // denies file modifications by new conflicting handles.
        file_detail::handle reference;
        reference.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
        LARGE_INTEGER size{};
        if(reference.value==INVALID_HANDLE_VALUE||GetFileType(reference.value)!=FILE_TYPE_DISK||!GetFileSizeEx(reference.value,&size)||size.QuadPart<=0)
            throw std::runtime_error("open reference file");
        const bytes n=static_cast<bytes>(size.QuadPart),segment=seg*MiB;
        // Test copies use 4-byte Vulkan buffer ranges. No implicit padding
        // of source bytes. Keep this explicit acceptance test bounded.
        if(n%4||n>12*GiB)throw std::runtime_error("benchmark requires file length divisible by 4 and at most 12 GiB");
        const bytes count=1+(n-1)/segment,budget=count*segment;
        gpu g;g.open(index,imported_route,policy);
        readback reader(g);reader.init();
        fabric f;auto pool=std::make_shared<arena_provider>(std::make_shared<vulkan_provider>(g.physical,g.device),segment,budget);
        f.add_device("gpu0",std::make_shared<segmented_provider>(pool,segment),budget);
        std::vector<unsigned char> expected(host_size(window));
        std::printf("file_bytes=%llu segment_bytes=%llu segments=%llu arena_budget_bytes=%llu native_p2p_qualified=false\n",
            (unsigned long long)n,(unsigned long long)segment,(unsigned long long)count,(unsigned long long)budget);
        std::printf("chunk_mib=%llu queue_depth=%llu staging_budget_mib=%llu\n",(unsigned long long)chunk,(unsigned long long)depth,(unsigned long long)io_budget);
        windows_ingress_context ring;
        std::unique_ptr<vulkan_host_ingress> gpu_ring;
        if(gpu_route){
            auto start=clock_type::now();gpu_ring=std::make_unique<vulkan_host_ingress>(g.physical,g.device,g.queue,g.family,host_size(chunk*MiB),host_size(depth),io_budget*MiB,imported_route,rolling);
            std::printf("gpu_ring_setup_ms=%.3f imported_bytes=%llu host_committed_bytes=%llu scheduler=%s io_slot_limit=%llu\n",elapsed(start),(unsigned long long)gpu_ring->imported_bytes(),(unsigned long long)gpu_ring->host_committed_bytes(),rolling?"rolling":"wave",(unsigned long long)(rolling?depth:depth/2));
        }
        g.phase(0,"before_trials");
        const bytes trials=mode==L"compare"||publication==L"compare"?2*repeats:repeats;
        for(bytes trial=1;trial<=trials;++trial){
            const bool streaming=mode==L"streaming"||(mode==L"compare"&&((trial-1)%4==1||(trial-1)%4==2));
            const bool split=publication==L"worker"||(publication==L"compare"&&((trial-1)%4==1||(trial-1)%4==2));
            wds_nvme::settings cfg{host_size(depth),host_size(chunk*MiB),host_size(io_budget*MiB),true,streaming,split};
            double poison_ms=0;cpu_sample cpu_start{};
            g.phase(trial,"before_allocation");
            auto initialize=[&](allocation& object,bytes offset,bytes length){
                g.phase(trial,"before_canary");
                const auto start=clock_type::now();
                LARGE_INTEGER zero{};if(!SetFilePointerEx(reference.value,zero,nullptr,FILE_BEGIN))throw std::runtime_error("rewind canary reference");
                for(bytes at=0;at<length;){
                    const auto k=std::min(window,length-at);DWORD got=0;
                    if(!ReadFile(reference.value,expected.data(),DWORD(k),&got,nullptr)||got!=k)throw std::runtime_error("canary reference short read");
                    for(bytes i=0;i<k;++i)expected[host_size(i)]^=0xff;
                    object.write(offset+at,expected.data(),host_size(k));at+=k;
                }
                poison_ms=elapsed(start);
                g.phase(trial,"before_ingress");
                poison_ms=elapsed(start); // exclude diagnostic query from adjusted load time
                cpu_start=sample_cpu();
            };
            auto start=clock_type::now();
            file_ingress_result loaded{};bytes gpu_bytes=0,gpu_submissions=0;double gpu_submit_ms=0,gpu_wait_ms=0,gpu_reset_ms=0;std::size_t peak_gpu=0,peak_slots=0;bytes fence_timeouts=0;
            double diagnostic_ms=0,storage_only_ms=0,gpu_only_ms=0;bytes storage_only_bytes=0,gpu_only_bytes=0,storage_only_unbuffered=0;
            if(gpu_route){auto r=gpu_ring->load(f,"gpu0",path,initialize,diagnose);loaded=r;gpu_bytes=r.gpu_bytes;gpu_submissions=r.gpu_submissions;gpu_submit_ms=r.gpu_submit_ms;gpu_wait_ms=r.gpu_fence_wait_ms;gpu_reset_ms=r.ring_reset_ms;peak_gpu=r.peak_gpu_pending;peak_slots=r.peak_slots_busy;fence_timeouts=r.fence_timeouts;diagnostic_ms=r.diagnostic_ms;storage_only_ms=r.storage_only_ms;gpu_only_ms=r.gpu_only_ms;storage_only_bytes=r.storage_only_bytes;gpu_only_bytes=r.gpu_only_bytes;storage_only_unbuffered=r.storage_only_unbuffered;}
            else loaded=load_windows_file(f,"gpu0",path,cfg,&ring,initialize);
            const auto cpu_end=sample_cpu();
            const auto load_ms=elapsed(start)-poison_ms-gpu_reset_ms-diagnostic_ms;const auto stats=pool->stats();
            g.phase(trial,"after_ingress");
            std::printf("trial=%llu allocation_ms=%.3f ingress_ms=%.3f load_ms=%.3f throughput_gb_s=%.3f unbuffered_bytes=%llu buffered_bytes=%llu requests=%llu copy_ms=%.3f peak_pending=%zu staging_capacity_bytes=%llu reserved_bytes=%llu\n",
                (unsigned long long)trial,loaded.allocation_ms,loaded.ingress_ms,load_ms,double(n)/loaded.ingress_ms/1e6,
                (unsigned long long)loaded.unbuffered,(unsigned long long)loaded.buffered,(unsigned long long)loaded.requests,loaded.copy_ms,loaded.peak_pending,
                (unsigned long long)loaded.staging_capacity,(unsigned long long)stats.reserved);
            std::printf("trial=%llu copy_mode=%s streamed_bytes=%llu staging_allocations=%llu retained_staging_bytes=%llu poison_ms=%.3f\n",
                (unsigned long long)trial,streaming?"streaming":"normal",(unsigned long long)loaded.streamed_bytes,
                (unsigned long long)loaded.staging_allocations,(unsigned long long)loaded.retained_staging_bytes,poison_ms);
            std::printf("trial=%llu submit_ms=%.3f wait_ms=%.3f completion_ms=%.3f synchronous_requests=%llu pending_requests=%llu\n",
                (unsigned long long)trial,loaded.submit_ms,loaded.wait_ms,loaded.completion_ms,(unsigned long long)loaded.synchronous_requests,(unsigned long long)loaded.pending_requests);
            std::printf("trial=%llu publication_mode=%s worker_copies=%llu peak_publishing=%zu publication_wait_ms=%.3f\n",
                (unsigned long long)trial,gpu_route?(rolling?(imported_route?"gpu-rolling":"gpu-mapped-rolling"):(imported_route?"gpu":"gpu-mapped")):split?"worker":"inline",(unsigned long long)loaded.worker_copies,loaded.peak_publishing,loaded.publication_wait_ms);
            if(gpu_route){
                std::printf("trial=%llu gpu_copy_bytes=%llu gpu_submissions=%llu gpu_submit_ms=%.3f gpu_fence_wait_ms=%.3f ring_reset_ms=%.3f cpu_payload_copy_bytes=0 native_p2p_qualified=false\n",(unsigned long long)trial,(unsigned long long)gpu_bytes,(unsigned long long)gpu_submissions,gpu_submit_ms,gpu_wait_ms,gpu_reset_ms);
                if(rolling)std::printf("trial=%llu peak_gpu_pending=%zu peak_slots_busy=%zu gpu_fence_timeouts=%llu\n",(unsigned long long)trial,peak_gpu,peak_slots,(unsigned long long)fence_timeouts);
                if(diagnose)std::printf("trial=%llu diagnostic_ms=%.3f storage_only_ms=%.3f storage_only_bytes=%llu storage_only_unbuffered_bytes=%llu storage_only_gb_s=%.3f gpu_only_ms=%.3f gpu_only_bytes=%llu gpu_only_gb_s=%.3f diagnostic_payload_verified=false\n",(unsigned long long)trial,diagnostic_ms,storage_only_ms,(unsigned long long)storage_only_bytes,(unsigned long long)storage_only_unbuffered,double(storage_only_bytes)/storage_only_ms/1e6,gpu_only_ms,(unsigned long long)gpu_only_bytes,double(gpu_only_bytes)/gpu_only_ms/1e6);
                if(gpu_bytes!=n||loaded.copy_ms!=0||!gpu_submissions)throw std::runtime_error("GPU path accounting");
            }
            if(cpu_start.valid&&cpu_end.valid&&cpu_end.kernel>=cpu_start.kernel&&cpu_end.user>=cpu_start.user){
                const double kernel_ms=double(cpu_end.kernel-cpu_start.kernel)/10000.0,user_ms=double(cpu_end.user-cpu_start.user)/10000.0;
                std::printf("trial=%llu ingress_process_cpu_ms=%.3f ingress_process_kernel_ms=%.3f ingress_process_user_ms=%.3f\n",(unsigned long long)trial,kernel_ms+user_ms,kernel_ms,user_ms);
            }
            if(split&&!loaded.worker_copies)throw std::runtime_error("publication worker not exercised");
            if(!split&&loaded.worker_copies)throw std::runtime_error("unexpected publication worker");
            if(streaming&&!loaded.streamed_bytes)throw std::runtime_error("streaming copy was not exercised");
            if(!streaming&&loaded.streamed_bytes)throw std::runtime_error("unexpected streaming copy");
            std::fflush(stdout);
            LARGE_INTEGER zero{};if(!SetFilePointerEx(reference.value,zero,nullptr,FILE_BEGIN))throw std::runtime_error("rewind reference");
            g.phase(trial,"before_verify");
            bytes verified=0;std::size_t spans=0;double gpu_readback_ms=0,reference_read_ms=0,compare_ms=0;
            const auto verify_start=clock_type::now();
            f.with_allocation(loaded.location,n,[&](allocation& object,bytes offset,bytes length){
                object.visit_spans(offset,length,[&](allocation& part,bytes local,bytes len){
                    auto& backing=dynamic_cast<vulkan_allocation&>(backing_allocation(part,local));++spans;
                    for(bytes done=0;done<len;){
                        auto k=std::min(window,len-done);auto stamp=clock_type::now();reader.copy(backing.buffer(),local+done,k);
                        gpu_readback_ms+=elapsed(stamp);stamp=clock_type::now();
                        DWORD got=0;if(!ReadFile(reference.value,expected.data(),DWORD(k),&got,nullptr)||got!=k)throw std::runtime_error("reference short read");
                        reference_read_ms+=elapsed(stamp);stamp=clock_type::now();
                        const int mismatch=std::memcmp(reader.mapping,expected.data(),host_size(k));compare_ms+=elapsed(stamp);
                        if(mismatch){
                            auto* actual=static_cast<const unsigned char*>(reader.mapping);
                            std::size_t at=0;while(at<k&&actual[at]==expected[at])++at;
                            std::fprintf(stderr,"first_mismatch_offset=%llu\n",(unsigned long long)(verified+at));
                            throw std::runtime_error("GPU byte mismatch");
                        }
                        verified+=k;done+=k;
                    }
                });
            });
            if(verified!=n||spans!=count||loaded.unbuffered+loaded.buffered!=n)throw std::runtime_error("incomplete qualification");
            std::printf("trial=%llu verified_bytes=%llu native_spans=%zu verify_ms=%.3f gpu_copy_verified=true\n",
                (unsigned long long)trial,(unsigned long long)verified,spans,elapsed(verify_start));
            std::printf("trial=%llu verify_gpu_readback_ms=%.3f verify_reference_read_ms=%.3f verify_compare_ms=%.3f\n",(unsigned long long)trial,gpu_readback_ms,reference_read_ms,compare_ms);
            g.phase(trial,"after_verify");
            // Retain the empty arena for the next load. No model bytes are
            // considered valid after release. Final trial physically trims.
            if(trial<trials)f.release(loaded.location);
            else{
                const auto released=f.release_and_trim(loaded.location);
                if(released.logical_released!=n||pool->stats().reserved||f.stats("gpu0").allocated)throw std::runtime_error("release accounting");
                std::printf("logical_released_bytes=%llu cached_capacity_trimmed_bytes=%llu\n",
                    (unsigned long long)released.logical_released,(unsigned long long)released.cached_capacity_trimmed);
            }
            g.phase(trial,trial<trials?"after_release_cached":"after_trim");
        }
        gpu_ring.reset();ring.trim();
        std::puts("segmented_file_benchmark=passed native_p2p_qualified=false");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"segmented_file_benchmark=failed error=%s\n",e.what());return 1;}
}
