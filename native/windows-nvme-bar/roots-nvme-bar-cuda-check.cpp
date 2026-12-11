// Isolated Windows local NVMe / PCIe BAR experiment. No kernel patches,
// raw disk reads, DirectStorage or host staging in the measured read.
// A successful ReadFile is NOT proof that Storport used peer DMA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#include <winioctl.h>
#include <vulkan/vulkan.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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
void cu(cudaError_t r, const char * stage) {
    if (r != cudaSuccess) fail(std::string(stage) + ": " + cudaGetErrorString(r));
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
struct gpu_state {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkDeviceSize allocation_size = 0;
    uint32_t family = UINT32_MAX;
    void * host = nullptr;
    cudaExternalMemory_t cuda_memory = nullptr;
    cudaExternalSemaphore_t cuda_semaphore = nullptr;
    cudaStream_t stream = nullptr;
    void * cuda_ptr = nullptr;
    ~gpu_state() {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (device) (void)vkDeviceWaitIdle(device);
        if (cuda_semaphore) (void)cudaDestroyExternalSemaphore(cuda_semaphore);
        if (cuda_ptr) (void)cudaFree(cuda_ptr);
        if (cuda_memory) (void)cudaDestroyExternalMemory(cuda_memory);
        if (stream) (void)cudaStreamDestroy(stream);
        if (device) {
            if (host) vkUnmapMemory(device, memory);
            if (pool) vkDestroyCommandPool(device, pool, nullptr);
            if (semaphore) vkDestroySemaphore(device, semaphore, nullptr);
            if (buffer) vkDestroyBuffer(device, buffer, nullptr);
            if (memory) vkFreeMemory(device, memory, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }
    void init(int cuda_device, DWORD bytes) {
        cu(cudaSetDevice(cuda_device), "select CUDA GPU");
        cudaDeviceProp cp{};
        cu(cudaGetDeviceProperties(&cp, cuda_device), "CUDA properties");
        if (cp.luidDeviceNodeMask != 1) fail("requires one physical CUDA node");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Roots local NVMe BAR experiment";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vk(vkCreateInstance(&ici, nullptr, &instance), "create Vulkan instance");
        uint32_t count = 0;
        vk(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate GPUs");
        if (!count) fail("no Vulkan GPUs");
        std::vector<VkPhysicalDevice> devices(count);
        vk(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate GPUs");
        for (uint32_t i=0; i<count; ++i) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            vkGetPhysicalDeviceProperties2(devices[i], &p);
            if (p.properties.apiVersion < VK_API_VERSION_1_1 || p.properties.vendorID != 0x10de ||
                p.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                !id.deviceLUIDValid || id.deviceNodeMask != cp.luidDeviceNodeMask ||
                std::memcmp(id.deviceLUID, cp.luid, VK_LUID_SIZE) ||
                std::memcmp(id.deviceUUID, cp.uuid.bytes, VK_UUID_SIZE)) continue;
            physical = devices[i];
            std::printf("gpu=%s cuda_device=%d vulkan_driver=0x%x\n", p.properties.deviceName,
                cuda_device, p.properties.driverVersion);
            break;
        }
        if (!physical) fail("no matching NVIDIA Vulkan/CUDA discrete GPU");
        constexpr auto memory_handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        constexpr auto semaphore_handle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.handleType = memory_handle;
        bi.usage = usage;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(physical, &bi, &bp);
        if (!(bp.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ||
            !(bp.externalMemoryProperties.compatibleHandleTypes & memory_handle))
            fail("exportable Win32 Vulkan buffer unavailable");
        VkPhysicalDeviceExternalSemaphoreInfo si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        si.handleType = semaphore_handle;
        VkExternalSemaphoreProperties sp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &si, &sp);
        if (!(sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) ||
            !(sp.compatibleHandleTypes & semaphore_handle))
            fail("exportable Win32 Vulkan semaphore unavailable");
        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> fp(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, fp.data());
        for (uint32_t i=0; i<nf; ++i)
            if (fp[i].queueCount && (fp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) { family = i; break; }
        if (family == UINT32_MAX) fail("no compute/graphics queue");
        const float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family; qi.queueCount = 1; qi.pQueuePriorities = &priority;
        const char * extensions[] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = 2; di.ppEnabledExtensionNames = extensions;
        vk(vkCreateDevice(physical, &di, nullptr, &device), "create Vulkan device");
        vkGetDeviceQueue(device, family, 0, &queue);
        VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        eb.handleTypes = memory_handle;
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb};
        b.size = bytes; b.usage = usage; b.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk(vkCreateBuffer(device, &b, nullptr, &buffer), "create exportable buffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(physical, &mp);
        uint32_t type = UINT32_MAX;
        constexpr VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i=0; i<mp.memoryTypeCount; ++i) {
            auto flags = mp.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u<<i)) || (flags & required) != required ||
                !(mp.memoryHeaps[mp.memoryTypes[i].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            if (type == UINT32_MAX || (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) type = i;
            if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) break;
        }
        if (type == UINT32_MAX) fail("no exportable host-visible device-local memory type");
        std::printf("memory_type=%u memory_flags=0x%x heap=%u heap_bytes=%llu\n", type,
            mp.memoryTypes[type].propertyFlags, mp.memoryTypes[type].heapIndex,
            static_cast<unsigned long long>(mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size));
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer = buffer;
        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
        exp.handleTypes = memory_handle;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exp};
        ai.allocationSize = req.size; ai.memoryTypeIndex = type;
        allocation_size = req.size;
        vk(vkAllocateMemory(device, &ai, nullptr, &memory), "allocate exportable BAR memory");
        vk(vkBindBufferMemory(device, buffer, memory, 0), "bind BAR memory");
        auto export_memory = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR"));
        auto export_semaphore = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(device, "vkGetSemaphoreWin32HandleKHR"));
        if (!export_memory || !export_semaphore) fail("Win32 export functions unavailable");
        VkMemoryGetWin32HandleInfoKHR mi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
        mi.memory = memory; mi.handleType = memory_handle;
        handle mh;
        vk(export_memory(device, &mi, &mh.h), "export BAR memory NT handle");
        cudaExternalMemoryHandleDesc em{};
        em.type = cudaExternalMemoryHandleTypeOpaqueWin32;
        em.handle.win32.handle = mh.h; em.size = allocation_size; em.flags = cudaExternalMemoryDedicated;
        cu(cudaImportExternalMemory(&cuda_memory, &em), "CUDA import BAR memory");
        cudaExternalMemoryBufferDesc bd{};
        bd.size = bytes;
        cu(cudaExternalMemoryGetMappedBuffer(&cuda_ptr, cuda_memory, &bd), "CUDA map BAR allocation");
        cudaPointerAttributes attr{};
        cu(cudaPointerGetAttributes(&attr, cuda_ptr), "CUDA pointer properties");
        std::printf("cuda_pointer_type=%d expected_type=%d cuda_pointer_device=%d expected_device=%d host_alias_present=%d device_alias_present=%d\n",
            int(attr.type),int(cudaMemoryTypeDevice),attr.device,cuda_device,attr.hostPointer!=nullptr,attr.devicePointer!=nullptr);
        if (attr.type != cudaMemoryTypeDevice || attr.device != cuda_device)
            fail("CUDA destination is not matching device memory");
        VkExportSemaphoreCreateInfo se{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        se.handleTypes = semaphore_handle;
        VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &se};
        vk(vkCreateSemaphore(device, &sc, nullptr, &semaphore), "create exportable semaphore");
        VkSemaphoreGetWin32HandleInfoKHR sm{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
        sm.semaphore = semaphore; sm.handleType = semaphore_handle;
        handle sh;
        vk(export_semaphore(device, &sm, &sh.h), "export semaphore");
        cudaExternalSemaphoreHandleDesc es{};
        es.type = cudaExternalSemaphoreHandleTypeOpaqueWin32; es.handle.win32.handle = sh.h;
        cu(cudaImportExternalSemaphore(&cuda_semaphore, &es), "CUDA import semaphore");
        cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "CUDA stream");
        // CPU virtual address in the GPU allocation, not an invented bus address.
        vk(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &host), "map host-visible GPU allocation");
    }
    void publish_to_cuda() {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = memory; range.size = VK_WHOLE_SIZE;
        vk(vkFlushMappedMemoryRanges(device, 1, &range), "flush mapped memory");
        vkUnmapMemory(device, memory);
        host = nullptr;
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex = family;
        vk(vkCreateCommandPool(device, &pc, nullptr, &pool), "create command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vk(vkAllocateCommandBuffers(device, &ca, &cmd), "allocate release command");
        VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk(vkBeginCommandBuffer(cmd, &cb), "begin release");
        // Publish host writes and release exclusive ownership to CUDA.
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier.srcQueueFamilyIndex = family;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        barrier.buffer = buffer; barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr);
        vk(vkEndCommandBuffer(cmd), "end release");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
        submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &semaphore;
        vk(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "submit release");
        vk(vkQueueWaitIdle(queue), "Vulkan release complete");
        cudaExternalSemaphoreWaitParams wait{};
        cu(cudaWaitExternalSemaphoresAsync(&cuda_semaphore, &wait, 1, stream), "CUDA acquire");
        cu(cudaStreamSynchronize(stream), "CUDA acquire complete");
    }
};
}

int wmain(int argc, wchar_t ** argv) {
    std::puts("Roots NVMe BAR experiment: native_p2p_qualified=false");
    try {
        if (argc < 2 || argc > 5)
            fail("usage: roots-nvme-bar-cuda-check.exe MODEL.gguf [cuda-device=0] [offset-bytes=4194304] [size-bytes=4194304]");
        auto device = argc >= 3 ? number(argv[2]) : 0;
        auto offset = argc >= 4 ? number(argv[3]) : 4*MiB;
        auto length = argc >= 5 ? number(argv[4]) : 4*MiB;
        if (device > INT_MAX || length < 4096 || length > 16*MiB || offset > INT64_MAX)
            fail("device/range out of bounds; maximum read is 16 MiB");
        DWORD bytes = static_cast<DWORD>(length);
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
        input.h = CreateFileW(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        win(input.valid(), "open unbuffered GGUF");
        win(GetFileInformationByHandle(input.h, &direct_info) != FALSE, "unbuffered file identity");
        if (!equal_file(info, direct_info)) fail("source handles refer to different files");
        FILE_STORAGE_INFO sectors{};
        FILE_ALIGNMENT_INFO alignment{};
        win(GetFileInformationByHandleEx(input.h, FileStorageInfo, &sectors, sizeof(sectors)) != FALSE, "sector sizes");
        win(GetFileInformationByHandleEx(input.h, FileAlignmentInfo, &alignment, sizeof(alignment)) != FALSE, "file alignment");
        uint64_t sector = std::max({sectors.LogicalBytesPerSector, sectors.PhysicalBytesPerSectorForAtomicity,
            sectors.PhysicalBytesPerSectorForPerformance, sectors.FileSystemEffectivePhysicalBytesPerSectorForAtomicity});
        uint64_t pointer_alignment = std::max(sector, uint64_t(alignment.AlignmentRequirement)+1);
        if (!sector || offset % sector || length % sector) fail("read offset and size must be sector aligned");
        gpu_state gpu;
        gpu.init(static_cast<int>(device), bytes);
        if (reinterpret_cast<uintptr_t>(gpu.host) % pointer_alignment) fail("BAR mapping not aligned for direct I/O");
        seek(input.h, offset);
        const auto start = std::chrono::steady_clock::now();
        // The only destination of the unbuffered read is the mapped shared GPU
        // allocation. Windows may reject this address or internally stage it.
        // No application bounce buffer, no raw physical addresses.
        win(ReadFile(input.h, gpu.host, bytes, &got, nullptr) != FALSE, "unbuffered ReadFile into BAR allocation");
        if (got != bytes) fail("short unbuffered read");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("readfile_completed_bytes=%lu read_ms=%.3f application_staging_bytes=0\n", got, ms);
        gpu.publish_to_cuda();
        // Qualification only: read from the CUDA alias, not the mapped CPU
        // address. Independent buffered file comparison occurs after timing.
        std::vector<unsigned char> actual(bytes), expected(bytes);
        cu(cudaMemcpy(actual.data(), gpu.cuda_ptr, bytes, cudaMemcpyDeviceToHost), "CUDA verification readback");
        seek(reference.h, offset);
        win(ReadFile(reference.h, expected.data(), bytes, &got, nullptr) != FALSE, "independent reference read");
        if (got != bytes || actual != expected) fail("CUDA data does not match the GGUF");
        std::printf("cuda_verified_bytes=%lu cuda_shared_allocation_read=true native_p2p_qualified=false\n", bytes);
        std::puts("Read accepted and CUDA-visible bytes matched. Actual SSD DMA destination and physical residency remain unverified.");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Experiment failed/unsupported: %s\nnative_p2p_qualified=false\n", e.what());
        return 1;
    }
}
