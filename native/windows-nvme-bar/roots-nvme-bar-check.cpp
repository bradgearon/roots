// Isolated Windows local NVMe / PCIe BAR experiment. No kernel patches,
// raw disk reads, DirectStorage or host staging in the measured read.
// A successful ReadFile is NOT proof that Storport used peer DMA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <climits>
#include <cstddef>
#include <immintrin.h>
#include "wds-overlapped-read.h"
#include "wds-overlapped-read-v4-reference.h"
#include <stdexcept>
#include <string>
#include <vector>
#include <random>

namespace {
constexpr uint64_t MiB = 1024ull * 1024;
struct handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~handle() { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    handle() = default;
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
    bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
};
[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error(msg); }
void win(bool ok, const char * stage) {
    if (!ok) { auto error = GetLastError(); fail(std::string(stage) + ": Win32 " + std::to_string(error)); }
}
void vk(VkResult r, const char * stage) {
    if (r != VK_SUCCESS) fail(std::string(stage) + ": Vulkan " + std::to_string(r));
}
void seek(HANDLE h, uint64_t offset) {
    LARGE_INTEGER p{};
    p.QuadPart = static_cast<LONGLONG>(offset);
    win(SetFilePointerEx(h, p, nullptr, FILE_BEGIN) != FALSE, "file seek");
}
uint64_t number(const wchar_t * s) {
    if (!*s) fail("empty number");
    uint64_t n = 0;
    for (; *s; ++s) {
        if (*s < L'0' || *s > L'9' || n > (UINT64_MAX - uint64_t(*s-L'0')) / 10)
            fail("invalid decimal number");
        n = n * 10 + uint64_t(*s-L'0');
    }
    return n;
}
bool equal_file(const BY_HANDLE_FILE_INFORMATION & a, const BY_HANDLE_FILE_INFORMATION & b) {
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
        a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow &&
        a.nFileSizeHigh == b.nFileSizeHigh && a.nFileSizeLow == b.nFileSizeLow &&
        CompareFileTime(&a.ftLastWriteTime, &b.ftLastWriteTime) == 0;
}
void require_nvme(HANDLE file) {
    std::vector<wchar_t> path(32768);
    auto n = GetFinalPathNameByHandleW(file, path.data(), DWORD(path.size()), VOLUME_NAME_GUID);
    if (!n || n >= path.size() || std::wcsncmp(path.data(), L"\\\\?\\Volume{", 11) != 0)
        fail("not a resolvable local volume");
    auto end = std::wcschr(path.data(), L'}');
    if (!end) fail("volume GUID malformed");
    end[1] = 0;
    handle volume;
    volume.h = CreateFileW(path.data(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, 0, nullptr);
    win(volume.valid(), "open volume for metadata");
    // Only a single extent is admitted. Never read raw blocks.
    VOLUME_DISK_EXTENTS extents{};
    DWORD got = 0;
    win(DeviceIoControl(volume.h, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, nullptr, 0,
        &extents, sizeof(extents), &got, nullptr) != FALSE, "query volume extents");
    if (got < sizeof(extents) || extents.NumberOfDiskExtents != 1)
        fail("requires a single local disk extent");
    std::wstring disk_name = L"\\\\.\\PhysicalDrive" + std::to_wstring(extents.Extents[0].DiskNumber);
    handle disk;
    disk.h = CreateFileW(disk_name.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, 0, nullptr);
    win(disk.valid(), "open physical disk for metadata");
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceProperty;
    q.QueryType = PropertyStandardQuery;
    alignas(STORAGE_DEVICE_DESCRIPTOR) std::array<unsigned char, 4096> descriptor{};
    win(DeviceIoControl(disk.h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q),
        descriptor.data(), DWORD(descriptor.size()), &got, nullptr) != FALSE, "query NVMe bus");
    if (got < offsetof(STORAGE_DEVICE_DESCRIPTOR, BusType) + sizeof(STORAGE_BUS_TYPE) ||
        reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(descriptor.data())->BusType != BusTypeNvme)
        fail("source is not confirmed NVMe");
    std::printf("source_disk=%lu confirmed_nvme=1\n", extents.Extents[0].DiskNumber);
}
// Diagnostics only: compare each byte, rather than relying on the first
// mismatch (which cannot distinguish a partial write from an untouched buffer).
bool inspect(const char * stage,const void * address,const std::vector<unsigned char> & expected,
             const std::vector<unsigned char> * previous=nullptr) {
    const auto * data=static_cast<const unsigned char *>(address);
    size_t matching=0, zeros=0, retained=0, first=expected.size();
    for (size_t i=0;i<expected.size();++i) {
        const auto value=data[i];
        if (value==expected[i]) ++matching;
        else if (first==expected.size()) first=i;
        if (!value) ++zeros;
        if (previous && value==(*previous)[i]) ++retained;
    }
    std::printf("stage=%s matching_bytes=%zu total_bytes=%zu zero_bytes=%zu previous_pattern_bytes=%zu match=%d\n",
        stage,matching,expected.size(),zeros,retained,int(matching==expected.size()));
    if (first<expected.size())
        std::printf("stage=%s first_mismatch_offset=%zu expected=0x%02x actual=0x%02x\n",
            stage,first,unsigned(expected[first]),unsigned(data[first]));
    return matching==expected.size();
}
struct gpu_state {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE, readback = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE, readback_memory = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t family = UINT32_MAX;
    void * host = nullptr, * result = nullptr;
    VkMemoryPropertyFlags readback_flags = 0;
    ~gpu_state() {
        if (device) {
            (void)vkDeviceWaitIdle(device);
            if (result) vkUnmapMemory(device, readback_memory);
            if (host) vkUnmapMemory(device, memory);
            if (fence) vkDestroyFence(device, fence, nullptr);
            if (pool) vkDestroyCommandPool(device, pool, nullptr);
            if (readback) vkDestroyBuffer(device, readback, nullptr);
            if (readback_memory) vkFreeMemory(device, readback_memory, nullptr);
            if (buffer) vkDestroyBuffer(device, buffer, nullptr);
            if (memory) vkFreeMemory(device, memory, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }
    void init(uint32_t selected, VkDeviceSize bytes) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Roots native Vulkan NVMe experiment";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vk(vkCreateInstance(&ici, nullptr, &instance), "create Vulkan instance");
        uint32_t count = 0;
        vk(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate GPUs");
        if (!count) fail("no Vulkan GPUs");
        std::vector<VkPhysicalDevice> devices(count);
        vk(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate GPUs");
        uint32_t first_discrete = UINT32_MAX, first_integrated = UINT32_MAX;
        for (uint32_t i=0; i<count; ++i) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(devices[i], &props);
            std::printf("vulkan_candidate=%u name=%s type=%d vendor=0x%x\n",i,props.deviceName,int(props.deviceType),props.vendorID);
            if (props.apiVersion < VK_API_VERSION_1_1) continue;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && first_discrete == UINT32_MAX)
                first_discrete = i;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && first_integrated == UINT32_MAX)
                first_integrated = i;
        }
        if (selected == UINT32_MAX) selected = first_discrete != UINT32_MAX ? first_discrete : first_integrated;
        if (selected >= count) fail("no eligible Vulkan GPU or invalid device index");
        physical = devices[selected];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical,&props);
        if (props.apiVersion < VK_API_VERSION_1_1 ||
            (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU))
            fail("requires a physical discrete or integrated Vulkan 1.1 GPU");
        std::printf("gpu=%s vulkan_device=%u vulkan_driver=0x%x shared_memory_gpu=%d\n",
            props.deviceName,selected,props.driverVersion,int(props.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
        uint32_t ext_count=0;
        vk(vkEnumerateDeviceExtensionProperties(physical,nullptr,&ext_count,nullptr),"enumerate device extensions");
        std::vector<VkExtensionProperties> extensions(ext_count);
        if (ext_count) vk(vkEnumerateDeviceExtensionProperties(physical,nullptr,&ext_count,extensions.data()),"enumerate device extensions");
        bool rdma_ext=false;
        for (uint32_t i=0;i<ext_count;++i)
            if (std::strcmp(extensions[i].extensionName,"VK_NV_external_memory_rdma")==0) rdma_ext=true;
        int rdma_feature=-1;
#ifdef VK_NV_external_memory_rdma
        if (rdma_ext) {
            VkPhysicalDeviceExternalMemoryRDMAFeaturesNV rdma{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_RDMA_FEATURES_NV};
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext=&rdma;
            vkGetPhysicalDeviceFeatures2(physical,&features);
            rdma_feature=rdma.externalMemoryRDMA?1:0;
        }
#endif
        std::printf("external_memory_rdma_extension=%d external_memory_rdma_feature=%d\n",int(rdma_ext),rdma_feature);
        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&nf,nullptr);
        std::vector<VkQueueFamilyProperties> fp(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&nf,fp.data());
        for (uint32_t i=0;i<nf;++i)
            if (fp[i].queueCount && (fp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT))) { family=i; break; }
        if (family==UINT32_MAX) fail("no compute/graphics queue");
        const float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
        vk(vkCreateDevice(physical,&di,nullptr,&device),"create Vulkan device");
        vkGetDeviceQueue(device,family,0,&queue);
        // The same ordinary coherent, mapped device-local memory type used
        // by the new llama.cpp Vulkan path. No external sharing extensions.
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size=bytes;
        bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        VkPhysicalDeviceMaintenance3Properties maintenance{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceProperties2 limits{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        limits.pNext=&maintenance;
        vkGetPhysicalDeviceProperties2(physical,&limits);
        std::printf("route_allocation_limits requested_bytes=%llu max_memory_allocation_bytes=%llu max_storage_buffer_range=%u\n",
            (unsigned long long)bytes,(unsigned long long)maintenance.maxMemoryAllocationSize,props.limits.maxStorageBufferRange);
        std::puts("route_phase=create_buffer");std::fflush(stdout);
        vk(vkCreateBuffer(device,&bi,nullptr,&buffer),"create Vulkan weight buffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device,buffer,&req);
        std::puts("route_phase=select_memory_type");
        std::printf("route_memory_compatibility memory_type_bits=0x%08x required_bytes=%llu alignment=%llu\n",req.memoryTypeBits,(unsigned long long)req.size,(unsigned long long)req.alignment);
        std::fflush(stdout);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical,&mp);
        for (uint32_t i=0;i<mp.memoryTypeCount;++i)
            std::printf("available_memory_type=%u flags=0x%x heap=%u\n",i,mp.memoryTypes[i].propertyFlags,mp.memoryTypes[i].heapIndex);
        constexpr VkMemoryPropertyFlags required=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type=UINT32_MAX;
        for (uint32_t i=0;i<mp.memoryTypeCount;++i)
            if ((req.memoryTypeBits&(1u<<i)) && (mp.memoryTypes[i].propertyFlags&required)==required &&
                (mp.memoryHeaps[mp.memoryTypes[i].heapIndex].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) { type=i; break; }
        if (type==UINT32_MAX) fail("no coherent host-visible device-local Vulkan memory type");
        std::printf("memory_type=%u memory_flags=0x%x heap=%u heap_bytes=%llu\n",type,
            mp.memoryTypes[type].propertyFlags,mp.memoryTypes[type].heapIndex,
            static_cast<unsigned long long>(mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size));
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize=req.size; ai.memoryTypeIndex=type;
        std::printf("route_allocation_requirements bytes=%llu alignment=%llu memory_type=%u\n",
            (unsigned long long)req.size,(unsigned long long)req.alignment,type);
        std::puts("route_phase=allocate_memory");std::fflush(stdout);
        if(maintenance.maxMemoryAllocationSize && req.size>maintenance.maxMemoryAllocationSize)
            fail("requested Vulkan allocation exceeds maxMemoryAllocationSize; use smaller slabs");
        vk(vkAllocateMemory(device,&ai,nullptr,&memory),"allocate device-local BAR memory");
        std::puts("route_phase=bind_memory");std::fflush(stdout);
        vk(vkBindBufferMemory(device,buffer,memory,0),"bind weight buffer");
        std::puts("route_phase=map_memory");std::fflush(stdout);
        vk(vkMapMemory(device,memory,0,VK_WHOLE_SIZE,0,&host),"map device-local BAR memory");
        std::puts("vulkan_weight_mapping=ok cuda_dependency=none");
    }
    // Test-only verification allocations and submissions are fenced
    // before destruction; never included in the IO measurement.
    void flush_host() {
        // Covers host write-combining/non-temporal stores, not SSD DMA.
        _mm_sfence();
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory=memory; range.size=VK_WHOLE_SIZE;
        vk(vkFlushMappedMemoryRanges(device,1,&range),"explicit source publication");
    }
    void reset_verification() {
        if (result) { vkUnmapMemory(device,readback_memory); result=nullptr; }
        if (fence) { vkDestroyFence(device,fence,nullptr); fence=VK_NULL_HANDLE; }
        if (pool) { vkDestroyCommandPool(device,pool,nullptr); pool=VK_NULL_HANDLE; }
        if (readback) { vkDestroyBuffer(device,readback,nullptr); readback=VK_NULL_HANDLE; }
        if (readback_memory) { vkFreeMemory(device,readback_memory,nullptr); readback_memory=VK_NULL_HANDLE; }
    }
    bool verify(const char * stage,const std::vector<unsigned char> & expected,
                const std::vector<unsigned char> * previous=nullptr,VkDeviceSize source_offset=0) {
        reset_verification();
        const VkDeviceSize bytes=expected.size();
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size=bytes; bi.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        vk(vkCreateBuffer(device,&bi,nullptr,&readback),"create verification buffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device,readback,&req);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical,&mp);
        uint32_t type=UINT32_MAX;
        int best=-1;
        for (uint32_t i=0;i<mp.memoryTypeCount;++i) {
            const auto flags=mp.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits&(1u<<i)) || !(flags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const int score=(!(flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?4:0)+
                ((flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)?2:0)+((flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)?1:0);
            if (score>best) { best=score; type=i; }
        }
        if (type==UINT32_MAX) fail("no host-readable verification memory");
        readback_flags=mp.memoryTypes[type].propertyFlags;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize=req.size; ai.memoryTypeIndex=type;
        vk(vkAllocateMemory(device,&ai,nullptr,&readback_memory),"allocate verification memory");
        vk(vkBindBufferMemory(device,readback,readback_memory,0),"bind verification buffer");
        vk(vkMapMemory(device,readback_memory,0,VK_WHOLE_SIZE,0,&result),"map verification memory");
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex=family;
        vk(vkCreateCommandPool(device,&pc,nullptr,&pool),"create verification command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=pool; ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount=1;
        VkCommandBuffer cmd=VK_NULL_HANDLE;
        vk(vkAllocateCommandBuffers(device,&ca,&cmd),"allocate verification command");
        VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cb.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk(vkBeginCommandBuffer(cmd,&cb),"begin verification");
        VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        ready.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT; ready.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        ready.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; ready.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        ready.buffer=buffer; ready.size=VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&ready,0,nullptr);
        VkBufferCopy region{source_offset,0,bytes};
        vkCmdCopyBuffer(cmd,buffer,readback,1,&region);
        VkBufferMemoryBarrier done{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        done.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; done.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        done.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; done.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
        done.buffer=readback; done.size=VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&done,0,nullptr);
        vk(vkEndCommandBuffer(cmd),"end verification");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk(vkCreateFence(device,&fi,nullptr,&fence),"create verification fence");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1; si.pCommandBuffers=&cmd;
        vk(vkQueueSubmit(queue,1,&si,fence),"submit GPU verification copy");
        vk(vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX),"wait GPU verification copy");
        if (!(readback_flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            range.memory=readback_memory; range.size=VK_WHOLE_SIZE;
            vk(vkInvalidateMappedMemoryRanges(device,1,&range),"invalidate verification memory");
        }
        return inspect(stage,result,expected,previous);
    }
};
// v6: large, isolated route qualification with bounded verification RAM.
// GPU allocation is the full requested size; reference/canary/readback
// allocations are bounded to a 16 MiB window. No model data is published.
enum class transfer_route { none, mapped_cpu, queued_staged, direct_experimental };
const char* route_name(transfer_route r) {
    switch(r) {
        case transfer_route::mapped_cpu:return "mapped_cpu";
        case transfer_route::queued_staged:return "queued_staged";
        case transfer_route::direct_experimental:return "direct_experimental";
        default:return "none";
    }
}
double elapsed(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
}
uint64_t cpu_ticks() {
    FILETIME creation{},exit{},kernel{},user{};
    win(GetProcessTimes(GetCurrentProcess(),&creation,&exit,&kernel,&user)!=FALSE,"process CPU time");
    auto ticks=[](FILETIME t){return (uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime;};
    return ticks(kernel)+ticks(user);
}
void exact_read(HANDLE file,uint64_t at,std::vector<unsigned char>& b) {
    seek(file,at);DWORD got=0;
    win(ReadFile(file,b.data(),DWORD(b.size()),&got,nullptr)!=FALSE,"buffered reference read");
    if(got!=b.size())fail("short buffered reference read");
}
void fill_canary(std::vector<unsigned char>& b,uint64_t at) {
    for(size_t i=0;i<b.size();++i) b[i]=static_cast<unsigned char>(1+((at+i)*131ull+(at+i)/4096)%255);
}
int run_route(gpu_state& gpu,HANDLE reference,HANDLE input,uint64_t offset,uint64_t length,
              size_t alignment,wds_nvme::settings cfg,transfer_route route) {
    constexpr size_t window=16*MiB;
    auto* dst=static_cast<unsigned char*>(gpu.host);
    std::vector<unsigned char> b,pattern;
    b.reserve(window);pattern.reserve(window);
    // Every byte starts with a verified canary, including distant pages.
    std::puts("route_phase=canary_write");std::fflush(stdout);
    const auto canary_start=std::chrono::steady_clock::now();
    for(uint64_t at=0;at<length;){
        auto k=size_t(std::min<uint64_t>(window,length-at));
        pattern.resize(k);fill_canary(pattern,at);
        std::memcpy(dst+size_t(at),pattern.data(),k);at+=k;
    }
    gpu.flush_host();
    std::puts("route_phase=canary_readback");std::fflush(stdout);
    for(uint64_t at=0;at<length;){
        auto k=size_t(std::min<uint64_t>(window,length-at));
        pattern.resize(k);fill_canary(pattern,at);
        if(!gpu.verify("route_canary_gpu",pattern,nullptr,at))fail("canary GPU copy failed");
        at+=k;
    }
    gpu.reset_verification();
    std::printf("route_canary_ms=%.3f route=%s allocation_bytes=%llu verification_window_bytes=%zu\n",
        elapsed(canary_start),route_name(route),(unsigned long long)length,window);
    std::puts("route_phase=transfer");
    std::puts("route_transfer_attempted=true");
    std::fflush(stdout);
    wds_nvme::stats io{};
    const auto cpu=cpu_ticks();
    const auto begin=std::chrono::steady_clock::now();
    bool ok=true;
    double copy_ms=0;
    if(route==transfer_route::mapped_cpu){
        for(uint64_t at=0;at<length;){
            const auto k=size_t(std::min<uint64_t>(window,length-at));
            b.resize(k);exact_read(reference,offset+at,b);
            auto start=std::chrono::steady_clock::now();
            std::memcpy(dst+size_t(at),b.data(),k);
            copy_ms+=elapsed(start);
            at+=k;io.completed+=k;++io.requests;
        }
        gpu.flush_host();
    } else {
        cfg.stage_to_destination=route==transfer_route::queued_staged;
        cfg.streaming_copy=false;
        wds_nvme::queue queue;
        ok=queue.run(input,offset,dst,size_t(length),alignment,cfg,io);
        copy_ms=io.copy_ms;
        // queue has joined all requests before releasing any staging.
    }
    const double ms=elapsed(begin),cpu_ms=double(cpu_ticks()-cpu)/10000.0;
    std::printf("route_result=%s requested_bytes=%llu completed_bytes=%llu transfer_ms=%.3f cpu_ms=%.3f copy_ms=%.3f requests=%llu peak_pending=%zu peak_pending_bytes=%zu staging_capacity_bytes=%zu staged_io_bytes=%llu win32_error=%lu native_p2p_qualified=false\n",
        route_name(route),(unsigned long long)length,(unsigned long long)io.completed,ms,cpu_ms,copy_ms,
        (unsigned long long)io.requests,io.peak_pending,io.peak_pending_bytes,
        route==transfer_route::mapped_cpu?window:io.staging_capacity,(unsigned long long)io.staged_bytes,io.error);
    if(!ok||io.completed!=length)fail("route read rejected or incomplete");
    // Independent GPU queue readback of every byte. No CPU BAR scan.
    // A flush after failure is diagnostic only; never upgrade a mismatch.
    std::puts("route_phase=verify");std::fflush(stdout);
    const auto verify_start=std::chrono::steady_clock::now();
    uint64_t verified=0;
    for(uint64_t at=0;at<length;){
        const auto k=size_t(std::min<uint64_t>(window,length-at));
        b.resize(k);pattern.resize(k);exact_read(reference,offset+at,b);fill_canary(pattern,at);
        if(!gpu.verify("route_gpu_readback",b,&pattern,at)){
            std::printf("route_mismatch_window_offset=%llu\n",(unsigned long long)at);
            break;
        }
        verified+=k;at+=k;
    }
    std::printf("route_verification=%s verified_bytes=%llu verification_ms=%.3f gpu_copy_verified=%s native_p2p_qualified=false\n",
        route_name(route),(unsigned long long)verified,elapsed(verify_start),verified==length?"true":"false");
    return verified==length?0:1;
}
}

int wmain(int argc, wchar_t ** argv) {
    std::puts("Roots NVMe BAR Vulkan-only experiment v6: native_p2p_qualified=false");
    try {
        if (argc<2) fail("usage: roots-nvme-bar-check MODEL.gguf [device] [offset] [bytes] [--qd N] [--chunk-kib N] [--sync] [--buffered] [--host-staged] [--cpu-check] [--compare-queues] [--repeats N] [--tensor-kib N] [--route mapped-cpu|queued-staged|direct-experimental] [--budget-mib N]");
        bool buffered=false, synchronous=false, staged=false, compare=false, cpu_check=false;
        transfer_route route=transfer_route::none;
        size_t repeats=5, tensor_kib=1024;
        auto config=wds_nvme::from_environment();
        uint64_t positional[]={UINT32_MAX,4*MiB,4*MiB};
        size_t npos=0;
        for (int i=2;i<argc;++i) {
            if (!std::wcscmp(argv[i],L"--route")) {
                if(++i>=argc||route!=transfer_route::none)fail("specify one route");
                if(!std::wcscmp(argv[i],L"mapped-cpu"))route=transfer_route::mapped_cpu;
                else if(!std::wcscmp(argv[i],L"queued-staged"))route=transfer_route::queued_staged;
                else if(!std::wcscmp(argv[i],L"direct-experimental"))route=transfer_route::direct_experimental;
                else fail("unknown route");
            } else if (!std::wcscmp(argv[i],L"--budget-mib")) {
                if(++i>=argc)fail("missing budget");
                auto n=number(argv[i]);if(n<64||n>256)fail("budget must be 64..256 MiB");
                config.budget=size_t(n)*MiB;
            } else if (!std::wcscmp(argv[i],L"--buffered")) buffered=true;
            else if (!std::wcscmp(argv[i],L"--sync")) synchronous=true;
            else if (!std::wcscmp(argv[i],L"--host-staged")) staged=true;
            else if (!std::wcscmp(argv[i],L"--cpu-check")) cpu_check=true;
            else if (!std::wcscmp(argv[i],L"--compare-queues")) compare=true;
            else if (!std::wcscmp(argv[i],L"--repeats")) {
                if (++i>=argc) fail("missing repeats");
                const auto n=number(argv[i]);
                if (!n||n>30) fail("repeats must be 1..30");
                repeats=size_t(n);
            } else if (!std::wcscmp(argv[i],L"--tensor-kib")) {
                if (++i>=argc) fail("missing tensor range size");
                const auto n=number(argv[i]);
                if (n<4||n>16*1024) fail("tensor range size must be 4..16384 KiB");
                tensor_kib=size_t(n);
            } else if (!std::wcscmp(argv[i],L"--qd")) {
                if (++i>=argc) fail("missing queue depth");
                const auto n=number(argv[i]);
                if (!n||n>wds_nvme::max_depth) fail("queue depth must be 1..32");
                config.depth=size_t(n);
            } else if (!std::wcscmp(argv[i],L"--chunk-kib")) {
                if (++i>=argc) fail("missing chunk size");
                const auto n=number(argv[i]);
                if (n<4||n>64*1024) fail("chunk size must be 4..65536 KiB");
                config.chunk=size_t(n)*1024;
            } else {
                if (npos==3) fail("too many positional arguments");
                positional[npos++]=number(argv[i]);
            }
        }
        if (compare&&(synchronous||buffered||staged||cpu_check)) fail("compare-queues requires unbuffered mapped-GPU mode without CPU inspection");
        const auto device=positional[0],offset=positional[1],length=positional[2];
        if(route!=transfer_route::none && (compare||synchronous||buffered||staged||cpu_check))
            fail("--route is exclusive with legacy mode flags");
        if(route==transfer_route::none && (config.chunk>16*MiB||config.budget!=64*MiB))
            fail("legacy modes retain 16 MiB chunk / 64 MiB budget limits");
        const uint64_t limit=route==transfer_route::none?128*MiB:4096*MiB;
        if (device>UINT32_MAX || length<4096 || length>limit || length%4 || offset>INT64_MAX)
            fail("device/range out of bounds (legacy max 128 MiB, route max 4096 MiB)");
        // Legacy single-read path uses DWORD; large routes return before it.
        DWORD bytes = length<=MAXDWORD?static_cast<DWORD>(length):0;
        handle reference, input;
        reference.h = CreateFileW(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        win(reference.valid(), "open read-only GGUF");
        if (GetFileType(reference.h) != FILE_TYPE_DISK) fail("not a disk file");
        BY_HANDLE_FILE_INFORMATION info{}, direct_info{};
        win(GetFileInformationByHandle(reference.h, &info) != FALSE, "file identity");
        if (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE))
            fail("requires regular uncompressed, non-sparse, unencrypted file");
        uint64_t file_size = (uint64_t(info.nFileSizeHigh)<<32) | info.nFileSizeLow;
        if (offset > file_size || length > file_size-offset) fail("read exceeds file size");
        std::array<char, 4> magic{};
        DWORD got = 0;
        win(ReadFile(reference.h, magic.data(), DWORD(magic.size()), &got, nullptr) != FALSE, "GGUF magic");
        if (got != magic.size() || std::memcmp(magic.data(), "GGUF", 4)) fail("not GGUF");
        require_nvme(reference.h);
        if(route==transfer_route::mapped_cpu)buffered=true;
        input.h = ReOpenFile(reference.h, GENERIC_READ, FILE_SHARE_READ,
            (buffered?0:FILE_FLAG_NO_BUFFERING)|(synchronous?0:FILE_FLAG_OVERLAPPED));
        win(input.valid(), buffered ? "open buffered GGUF" : "open unbuffered GGUF");
        win(GetFileInformationByHandle(input.h, &direct_info) != FALSE, "read handle identity");
        if (!equal_file(info, direct_info)) fail("source handles refer to different files");
        FILE_STORAGE_INFO sectors{};
        FILE_ALIGNMENT_INFO alignment{};
        win(GetFileInformationByHandleEx(input.h, FileStorageInfo, &sectors, sizeof(sectors)) != FALSE, "sector sizes");
        win(GetFileInformationByHandleEx(input.h, FileAlignmentInfo, &alignment, sizeof(alignment)) != FALSE, "file alignment");
        uint64_t sector = std::max({sectors.LogicalBytesPerSector, sectors.PhysicalBytesPerSectorForAtomicity,
            sectors.PhysicalBytesPerSectorForPerformance, sectors.FileSystemEffectivePhysicalBytesPerSectorForAtomicity});
        uint64_t pointer_alignment = std::max(sector, uint64_t(alignment.AlignmentRequirement)+1);
        if (!buffered && (!sectors.LogicalBytesPerSector || !sector || offset % sector || length % sector))
            fail("read offset and size must be sector aligned");
        std::puts("route_phase=gpu_init");std::fflush(stdout);
        gpu_state gpu;
        gpu.init(static_cast<uint32_t>(device), length);
        auto residue=reinterpret_cast<uintptr_t>(gpu.host)%pointer_alignment;
        std::printf("read_mode=%s sector_bytes=%llu pointer_alignment=%llu pointer_residue=%llu\n",
            buffered?"buffered":"unbuffered",static_cast<unsigned long long>(sector),
            static_cast<unsigned long long>(pointer_alignment),static_cast<unsigned long long>(residue));
        if (!buffered && residue && route!=transfer_route::queued_staged) fail("BAR mapping not aligned for direct I/O");
        if(route!=transfer_route::none)
            return run_route(gpu,reference.h,input.h,offset,length,size_t(pointer_alignment),config,route);
        // Initialize every byte to a nonzero varying canary. Confirm CPU
        // stores and GPU copy are correct BEFORE attempting external I/O.
        // No expected GGUF bytes are copied to the destination here.
        const auto prepare_start=std::chrono::steady_clock::now();
        std::vector<unsigned char> pattern(bytes);
        for (size_t i=0;i<pattern.size();++i) pattern[i]=static_cast<unsigned char>(1+(i*131ull+i/4096)%255);
        std::memcpy(gpu.host,pattern.data(),pattern.size());
        gpu.flush_host();
        if (!gpu.verify("host_write_control_gpu",pattern))
            fail("ordinary CPU write/GPU verification control failed; no storage read attempted");
        std::printf("canary_control_ms=%.3f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prepare_start).count());
        struct virtual_buffer {
            void * p=nullptr;
            ~virtual_buffer(){if(p) VirtualFree(p,0,MEM_RELEASE);}
        } ram;
        void * destination=gpu.host;
        if (staged) {
            ram.p=VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
            win(ram.p!=nullptr,"allocate comparison host buffer");
            destination=ram.p;
            // Commit/touch comparison pages outside measured IO.
            std::memset(ram.p,0,bytes);
            if (!buffered && reinterpret_cast<uintptr_t>(destination)%pointer_alignment)
                fail("host comparison buffer alignment");
        }
        wds_nvme::queue queue;
        DWORD setup_error=0;
        if (!synchronous && !queue.prepare(config.depth,setup_error))
            fail("overlapped event allocation: "+std::to_string(setup_error));
        if (compare) {
            // Compare exactly the same bytes, file handle and physical
            // GPU allocation. No logs, allocation or verification in the
            // timed interval. Range boundaries model tensor slices but
            // are not an actual GGUF tensor layout.
            const size_t tensor_bytes=tensor_kib*1024;
            if (tensor_bytes%pointer_alignment || length%pointer_alignment)
                fail("comparison ranges must satisfy direct IO alignment");
            std::vector<wds_nvme::range> ranges;
            for (size_t at=0;at<bytes;) {
                const size_t count=std::min(tensor_bytes,size_t(bytes)-at);
                ranges.push_back({offset+at,static_cast<unsigned char *>(gpu.host)+at,count});
                if (ranges.size()>wds_nvme::max_ranges)
                    fail("too many comparison ranges; increase --tensor-kib (maximum 64 ranges)");
                at+=count;
            }
            wds_nvme_v4::queue old_queue;
            if (!old_queue.prepare(config.depth,setup_error))
                fail("reference queue setup failed: "+std::to_string(setup_error));
            std::vector<unsigned char> expected(bytes);
            seek(reference.h,offset);
            win(ReadFile(reference.h,expected.data(),bytes,&got,nullptr)!=FALSE,"comparison reference read");
            if (got!=bytes || expected==pattern) fail("invalid comparison reference/canary");
            const char * names[]={"pre_batch_queue","current_contiguous","current_multi_range"};
            std::array<std::vector<double>,3> times;
            std::mt19937 random(42);
            std::printf("comparison_begin repeats=%zu total_bytes=%lu tensor_ranges=%zu tensor_kib=%zu requested_depth=%zu configured_chunk_bytes=%zu cache_state=uncontrolled\n",
                repeats,bytes,ranges.size(),tensor_kib,config.depth,config.chunk);
            for (size_t repeat=0;repeat<repeats;++repeat) {
                std::array<size_t,3> order{0,1,2};
                std::shuffle(order.begin(),order.end(),random);
                for (size_t mode:order) {
                    // Verify reset before every trial; stale model bytes
                    // from a previous successful read cannot pass.
                    std::memcpy(gpu.host,pattern.data(),pattern.size());
                    gpu.flush_host();
                    if (!gpu.verify("comparison_canary_gpu",pattern)) fail("comparison canary failed");
                    wds_nvme_v4::stats before{};
                    wds_nvme::stats current{};
                    bool ok=false;
                    const auto start=std::chrono::steady_clock::now();
                    if (mode==0)
                        ok=old_queue.run(input.h,offset,gpu.host,bytes,size_t(pointer_alignment),{config.depth,config.chunk},before);
                    else if (mode==1)
                        ok=queue.run(input.h,offset,gpu.host,bytes,size_t(pointer_alignment),config,current);
                    else
                        ok=queue.run_many(input.h,ranges.data(),ranges.size(),size_t(pointer_alignment),config,current);
                    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    const auto completed=mode==0?before.completed:current.completed;
                    const auto requests=mode==0?before.requests:current.requests;
                    const auto peak=mode==0?before.peak_pending:current.peak_pending;
                    const auto error=mode==0?before.error:current.error;
                    if (!ok || completed!=bytes)
                        fail(std::string(names[mode])+" comparison read failed: "+std::to_string(error));
                    if (!gpu.verify("comparison_gpu_readback",expected,&pattern))
                        fail(std::string(names[mode])+" comparison bytes mismatched");
                    times[mode].push_back(ms);
                    std::printf("comparison_trial=%zu mode=%s read_ms=%.3f throughput_mib_s=%.3f requests=%llu peak_pending=%zu peak_ranges=%zu verified_bytes=%lu\n",
                        repeat+1,names[mode],ms,double(bytes)/MiB*1000.0/ms,
                        (unsigned long long)requests,peak,mode==0?size_t(0):current.peak_ranges,bytes);
                }
            }
            for (size_t mode=0;mode<3;++mode) {
                auto & t=times[mode]; std::sort(t.begin(),t.end());
                const double median=(t[(t.size()-1)/2]+t[t.size()/2])*0.5;
                std::printf("comparison_summary mode=%s trials=%zu median_ms=%.3f median_mib_s=%.3f min_ms=%.3f max_ms=%.3f all_verified=true\n",
                    names[mode],t.size(),median,double(bytes)/MiB*1000.0/median,t.front(),t.back());
            }
            std::puts("comparison_complete=true native_p2p_qualified=false");
            return 0;
        }
        if (synchronous) seek(input.h,offset);
        // The destination is the actual Vulkan mapped weight allocation.
        // No application bounce buffer. No raw physical addresses.
        got=0;
        std::puts("readfile_attempted=true");
        std::fflush(stdout);
        wds_nvme::stats io{};
        bool ok=false;
        const auto start = std::chrono::steady_clock::now();
        if (synchronous) {
            ok=ReadFile(input.h,destination,bytes,&got,nullptr)!=FALSE;
            io.error=ok?ERROR_SUCCESS:GetLastError();
            io.completed=got; io.requests=1; io.effective_depth=1; io.chunk_bytes=bytes;
        } else {
            ok=queue.run(input.h,offset,destination,bytes,buffered?1:size_t(pointer_alignment),config,io);
            got=DWORD(io.completed);
        }
        const double read_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (!ok || got!=bytes) {
            std::fprintf(stderr,"readfile_rejected mode=%s win32_error=%lu reported_bytes=%lu\n",
                buffered?"buffered":"unbuffered",io.error,got);
            fail("file read failed or was incomplete; all outstanding I/O drained");
        }
        double upload_ms=0;
        if (staged) {
            const auto upload_start=std::chrono::steady_clock::now();
            std::memcpy(gpu.host,ram.p,bytes);
            gpu.flush_host();
            upload_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-upload_start).count();
        }
        const double transfer_ms=read_ms+upload_ms;
        std::printf("readfile_completed_bytes=%lu read_ms=%.3f application_staging_bytes=%lu\n",
            got,read_ms,staged?bytes:0ul);
        std::printf("queue_mode=%s destination=%s requested_depth=%zu effective_depth=%zu chunk_bytes=%zu requests=%llu peak_pending=%zu read_ms=%.3f upload_ms=%.3f transfer_ms=%.3f throughput_mib_s=%.3f\n",
            synchronous?"sync":"overlapped",staged?"host_staged":"vulkan_mapping",config.depth,io.effective_depth,io.chunk_bytes,
            (unsigned long long)io.requests,io.peak_pending,read_ms,upload_ms,transfer_ms,double(bytes)/MiB*1000.0/transfer_ms);
        // Test-only CPU reference and independent Vulkan GPU copy, both
        // outside the measured file read. No CUDA or shared NT handle.
        std::vector<unsigned char> expected(bytes);
        seek(reference.h, offset);
        win(ReadFile(reference.h, expected.data(), bytes, &got, nullptr) != FALSE, "independent reference read");
        if (got != bytes) fail("short independent reference read");
        // GPU readback is exhaustive and uses a separate host-readable
        // buffer. Do NOT scan every byte of uncached PCIe BAR memory with
        // CPU loads: that can dominate the runtime by orders of magnitude.
        const auto verify_start=std::chrono::steady_clock::now();
        const bool gpu_before=gpu.verify("readfile_gpu_before_flush",expected,&pattern);
        bool gpu_after=false;
        if (!gpu_before) {
            gpu.flush_host();
            gpu_after=gpu.verify("readfile_gpu_after_flush",expected,&pattern);
        }
        const bool gpu_ok=gpu_before||gpu_after;
        std::printf("gpu_verify_ms=%.3f post_read_flush_required=%d\n",
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-verify_start).count(),
            int(!gpu_before&&gpu_after));
        bool cpu_ok=true;
        if (cpu_check) {
            // Optional, bounded diagnostic only: at most 64 volatile
            // byte loads. Full correctness is established by GPU copy.
            const auto sample_start=std::chrono::steady_clock::now();
            const auto * ptr=static_cast<const volatile unsigned char *>(gpu.host);
            constexpr size_t samples=64;
            size_t matching=0;
            for (size_t i=0;i<samples;++i) {
                const size_t at=size_t(bytes-1)*i/(samples-1);
                if (ptr[at]==expected[at]) ++matching;
            }
            cpu_ok=matching==samples;
            std::printf("cpu_mapping_check=sampled matching_bytes=%zu samples=%zu sample_ms=%.3f\n",
                matching,samples,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-sample_start).count());
        } else {
            std::puts("cpu_mapping_check=skipped reason=uncached_pcie_bar_scan_not_required");
        }
        std::printf("readfile_visibility gpu_before=%d gpu_after=%d cpu_sample_passed=%d\n",
            int(gpu_before),gpu_before?-1:int(gpu_after),cpu_check?int(cpu_ok):-1);
        if (gpu_ok && cpu_ok) {
            std::printf("vulkan_verified_bytes=%lu gpu_copy_verified=true unbuffered_bytes=%lu buffered_bytes=%lu native_p2p_qualified=false\n",
                bytes,(!buffered&&!staged)?bytes:0ul,(buffered&&!staged)?bytes:0ul);
            std::puts(staged?"Host-staged comparison verified.":"Read accepted and Vulkan GPU-visible bytes matched. Actual SSD DMA destination and physical residency remain unverified.");
            return 0;
        }
        // This control deliberately writes the reference using the CPU.
        // It can never turn a failed storage transfer into a pass.
        std::memcpy(gpu.host,expected.data(),expected.size());
        gpu.flush_host();
        const bool control=gpu.verify("cpu_reference_copy_control",expected);
        std::printf("diagnostic_result readfile_verified=false cpu_copy_control=%d native_p2p_qualified=false\n",int(control));
        if (!buffered) std::puts("Repeat with --buffered to distinguish ordinary host-copy I/O from unbuffered destination restrictions.");
        fail("ReadFile bytes did not reach the expected GPU-visible mapping");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Experiment failed/unsupported: %s\nnative_p2p_qualified=false\n", e.what());
        return 1;
    }
}
