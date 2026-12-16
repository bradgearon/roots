#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <dstorage.h>
#include <wrl/client.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <io.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <cstdint>
#include <winioctl.h>
#include <stdexcept>
#include <string>
#include <set>
#include <tuple>
#include <vector>
#include "wds-directstorage-loader.h"
#include "llama-mmap.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

using Microsoft::WRL::ComPtr;
namespace {
constexpr size_t chunk = 16ull << 20;
constexpr size_t staging_size = 4 * chunk;
constexpr size_t minimum_tensor = 1ull << 20;
struct handle {
    HANDLE value = nullptr;
    ~handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    handle() = default;
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
    bool valid() const { return value && value != INVALID_HANDLE_VALUE; }
};
struct device_scope {
    int previous = -1;
    bool valid = false;
    explicit device_scope(int device) {
        valid = cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess;
    }
    ~device_scope() { if (previous >= 0) (void)cudaSetDevice(previous); }
};
bool equal_file(const BY_HANDLE_FILE_INFORMATION & a, const BY_HANDLE_FILE_INFORMATION & b) {
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
        a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow &&
        a.nFileSizeHigh == b.nFileSizeHigh && a.nFileSizeLow == b.nFileSizeLow &&
        CompareFileTime(&a.ftLastWriteTime, &b.ftLastWriteTime) == 0;
}
bool confirmed_ssd(HANDLE file, bool nvme_only = false) {
    std::vector<wchar_t> volume(32768);
    DWORD n = GetFinalPathNameByHandleW(file, volume.data(), DWORD(volume.size()), VOLUME_NAME_GUID);
    if (!n || n >= volume.size() || std::wcsncmp(volume.data(), L"\\\\?\\Volume{", 11) != 0) return false;
    auto end = std::wcschr(volume.data(), L'}');
    if (!end) return false;
    end[1] = 0;
    handle vol;
    vol.value = CreateFileW(volume.data(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, 0, nullptr);
    if (!vol.valid()) return false;
    struct extents_buffer {
        DWORD count;
        DISK_EXTENT extents[128];
    } extents{};
    static_assert(offsetof(extents_buffer, extents) == offsetof(VOLUME_DISK_EXTENTS, Extents), "volume layout");
    DWORD returned = 0;
    if (!DeviceIoControl(vol.value, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, nullptr, 0,
        &extents, sizeof(extents), &returned, nullptr) || !extents.count || extents.count > 128 ||
        returned < offsetof(extents_buffer, extents) + extents.count * sizeof(DISK_EXTENT)) return false;
    for (DWORD i = 0; i < extents.count; ++i) {
        std::wstring path = L"\\\\.\\PhysicalDrive" + std::to_wstring(extents.extents[i].DiskNumber);
        handle disk;
        disk.value = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, 0, nullptr);
        if (!disk.valid()) return false;
        STORAGE_PROPERTY_QUERY query{};
        query.PropertyId = StorageDeviceProperty;
        query.QueryType = PropertyStandardQuery;
        alignas(STORAGE_DEVICE_DESCRIPTOR) std::array<unsigned char, 4096> descriptor{};
        if (!DeviceIoControl(disk.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), descriptor.data(),
            DWORD(descriptor.size()), &returned, nullptr) ||
            returned < offsetof(STORAGE_DEVICE_DESCRIPTOR, BusType) + sizeof(STORAGE_BUS_TYPE)) return false;
        const auto bus = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(descriptor.data())->BusType;
        if (bus == BusTypeNvme) continue;
        if (nvme_only) return false;
        if (bus == BusTypeUnknown || bus == BusTypeVirtual || bus == BusTypeFileBackedVirtual || bus == BusTypeSpaces) return false;
        query.PropertyId = StorageDeviceSeekPenaltyProperty;
        DEVICE_SEEK_PENALTY_DESCRIPTOR penalty{};
        if (!DeviceIoControl(disk.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), &penalty,
            sizeof(penalty), &returned, nullptr) || returned < sizeof(penalty) || penalty.IncursSeekPenalty) return false;
    }
    return true;
}
bool enabled() {
    const char * v = std::getenv("WDS_LLAMA_DIRECTSTORAGE");
    return v && std::strcmp(v, "1") == 0;
}
bool gds_probe_enabled() {
    const char * v = std::getenv("WDS_LLAMA_GDS_PROBE");
    return v && std::strcmp(v, "1") == 0;
}

// Read-only CUDA Driver API interrogation, not an NVMe peer mapping.
// The Windows kernel peer-memory interface required by nvidia-fs has no
// documented storage-provider equivalent. No physical addresses are guessed.
struct gds_driver_probe {
    int version = -1, context_device = -1, tcc = -1;
    int rdma = -1, vmm_rdma = -1, dmabuf = -1, flush = -1, ordering = -1;
    int pointer_rdma = -1;
    char pci[32] = "unknown";
};
gds_driver_probe query_gds_driver(int id, const void * ptr) {
    gds_driver_probe out;
    device_scope scope(id);
    if (!scope.valid) return out;
    // Use the installed NVIDIA user-mode driver, not a new CUDA context,
    // not an undocumented IOCTL, and not a GPU virtual address as a bus address.
    static HMODULE driver = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!driver) return out;
    auto get_version = reinterpret_cast<decltype(&cuDriverGetVersion)>(GetProcAddress(driver, "cuDriverGetVersion"));
    auto get_device = reinterpret_cast<decltype(&cuCtxGetDevice)>(GetProcAddress(driver, "cuCtxGetDevice"));
    auto get_attr = reinterpret_cast<decltype(&cuDeviceGetAttribute)>(GetProcAddress(driver, "cuDeviceGetAttribute"));
    auto get_pointer = reinterpret_cast<decltype(&cuPointerGetAttribute)>(GetProcAddress(driver, "cuPointerGetAttribute"));
    auto get_pci = reinterpret_cast<decltype(&cuDeviceGetPCIBusId)>(GetProcAddress(driver, "cuDeviceGetPCIBusId"));
    if (get_version) {
        int v = 0;
        if (get_version(&v) == CUDA_SUCCESS) out.version = v;
    }
    CUdevice device{};
    if (!get_device || get_device(&device) != CUDA_SUCCESS) return out;
    out.context_device = device;
    if (device != id) return out;
    auto attr = [&](CUdevice_attribute key) {
        int v = 0;
        return get_attr && get_attr(&v, key, device) == CUDA_SUCCESS ? v : -1;
    };
    out.tcc = attr(CU_DEVICE_ATTRIBUTE_TCC_DRIVER);
    out.rdma = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED);
    out.vmm_rdma = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED);
    out.dmabuf = attr(CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED);
    out.flush = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS);
    out.ordering = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING);
    unsigned int capable = 0;
    if (get_pointer && get_pointer(&capable, CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE,
            reinterpret_cast<CUdeviceptr>(ptr)) == CUDA_SUCCESS) out.pointer_rdma = capable ? 1 : 0;
    if (get_pci) {
        char bus[32]{};
        if (get_pci(bus, sizeof(bus), device) == CUDA_SUCCESS)
            std::memcpy(out.pci, bus, sizeof(out.pci));
    }
    return out;
}

using factory_function = decltype(&DStorageGetFactory);
factory_function runtime_factory() {
    // Keep the redistributable loaded for the lifetime of its worker threads.
    static HMODULE library = LoadLibraryExW(L"dstorage.dll", nullptr,
        LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    return library ? reinterpret_cast<factory_function>(GetProcAddress(library, "DStorageGetFactory")) : nullptr;
}
bool final_enabled() {
    // Kept for a separate qualification build. Never enable the unverified
    // backing allocator in this production engine, even via inherited env.
#ifdef WDS_QUALIFY_FINAL_ALLOCATOR
    const char * v = std::getenv("WDS_LLAMA_DIRECTSTORAGE_FINAL");
    return enabled() && v && std::strcmp(v, "1") == 0;
#else
    return false;
#endif
}
ID3D12Resource * final_resource(ggml_tensor * tensor) {
    auto * dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
    if (!dev) return nullptr;
    auto * reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return nullptr;
    using getter = void * (*)(ggml_backend_buffer_t);
    auto get = reinterpret_cast<getter>(ggml_backend_reg_get_proc_address(reg, "wds_cuda_shared_weight_resource_v1"));
    return get ? static_cast<ID3D12Resource *>(get(tensor->buffer)) : nullptr;
}
bool cuda_target(ggml_tensor * tensor, size_t bytes, int & device) {
    if (!tensor || !tensor->data || !tensor->buffer || tensor->view_src ||
        ggml_backend_buffer_is_host(tensor->buffer) || bytes != ggml_nbytes(tensor)) return false;
    auto * type = ggml_backend_buffer_get_type(tensor->buffer);
    auto * dev = ggml_backend_buft_get_device(type);
    if (!dev || type != ggml_backend_dev_buffer_type(dev)) return false;
    const char * name = ggml_backend_dev_name(dev);
    if (!name || std::strncmp(name, "CUDA", 4) != 0 || !name[4]) return false;
    char * end = nullptr;
    long n = std::strtol(name + 4, &end, 10);
    if (!end || *end || n < 0 || n > 255) return false;
    auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
    auto addr = reinterpret_cast<uintptr_t>(tensor->data);
    auto size = ggml_backend_buffer_get_size(tensor->buffer);
    if (!base || addr < base || addr - base > size || bytes > size - (addr - base)) return false;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, tensor->data) != cudaSuccess) {
        (void)cudaGetLastError(); return false;
    }
    if (attr.type != cudaMemoryTypeDevice || attr.device != n) return false;
    device = attr.device; return true;
}
}

struct wds_directstorage_loader::impl {
    int device_id = -1;
    bool disabled = false;
    const bool directstorage_requested = enabled();
    const bool probe_requested = gds_probe_enabled();
    std::set<std::tuple<int, uintptr_t, int>> probed;
    bool initialized = false;
    bool direct = false;
    ComPtr<IDStorageFactory> factory;
    ComPtr<IDStorageQueue> queue;
    ComPtr<IDStorageStatusArray> status;
    ComPtr<ID3D12Device> d3d;
    ComPtr<ID3D12Resource> resource;
    ComPtr<ID3D12Fence> fence;
    handle event;
    cudaExternalMemory_t external = nullptr;
    cudaExternalSemaphore_t completion = nullptr;
    void * mapped = nullptr;
    cudaStream_t stream = nullptr;
    uint64_t signal = 0;
    uint64_t loaded_bytes = 0, loaded_tensors = 0, final_bytes = 0, verified_bytes = 0;
    bool in_flight = false;
    std::chrono::steady_clock::duration elapsed{};
    int source_fd = -1;
    handle source_guard;
    ComPtr<IDStorageFile> source;

    void drain_close() {
        if (queue) {
            // Close cancels outstanding work; it is NOT a completion fence.
            // Never unwind GPU resources when the ownership state is unknown.
            if (in_flight) {
                LLAMA_LOG_ERROR("WDS DirectStorage: outstanding GPU read at teardown; exiting owned engine\n");
                TerminateProcess(GetCurrentProcess(), 0xE0000001u);
                std::abort();
            }
            queue->Close();
            queue.Reset();
        }
    }
    ~impl() {
        drain_close();
        if (device_id >= 0) {
            device_scope scope(device_id);
            if (scope.valid) {
                if (stream) { (void)cudaStreamSynchronize(stream); (void)cudaStreamDestroy(stream); }
                if (completion) (void)cudaDestroyExternalSemaphore(completion);
                if (mapped) (void)cudaFree(mapped);
                if (external) (void)cudaDestroyExternalMemory(external);
            }
        }
        source.Reset(); status.Reset(); resource.Reset(); fence.Reset(); d3d.Reset(); factory.Reset();
        if (loaded_tensors) {
            double ms = std::chrono::duration<double, std::milli>(elapsed).count();
            LLAMA_LOG_INFO("WDS DirectStorage: completed %llu tensor(s), %llu bytes, %.2f ms transfer wall time\n",
                (unsigned long long)loaded_tensors, (unsigned long long)loaded_bytes, ms);
            LLAMA_LOG_INFO("WDS DirectStorage: final allocation bytes=%llu; staged bytes=%llu\n",
                (unsigned long long)final_bytes, (unsigned long long)(loaded_bytes-final_bytes));
            LLAMA_LOG_INFO("WDS DirectStorage: verified GPU bytes=%llu\n", (unsigned long long)verified_bytes);
        }
    }
    bool fail(const char * stage) {
        LLAMA_LOG_WARN("WDS DirectStorage: %s unavailable; using normal GGUF loader\n", stage);
        disabled = true;
        drain_close();
        return false;
    }
    bool init(int id, ID3D12Resource * destination) {
        device_id = id;
        device_scope scope(id);
        if (!scope.valid) return fail("CUDA device");
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, id) != cudaSuccess || prop.luidDeviceNodeMask != 1)
            return fail("CUDA adapter identity");
        LUID luid{};
        static_assert(sizeof(luid) == sizeof(prop.luid), "adapter LUID size");
        std::memcpy(&luid, prop.luid, sizeof(luid));
        direct = destination != nullptr;
        if (direct) {
            if (FAILED(destination->GetDevice(IID_PPV_ARGS(&d3d)))) return fail("final resource device");
            const LUID actual = d3d->GetAdapterLuid();
            if (std::memcmp(&actual, &luid, sizeof(luid)) != 0) return fail("final resource LUID");
        } else {
            ComPtr<IDXGIFactory4> dxgi;
            ComPtr<IDXGIAdapter1> adapter;
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi))) ||
                FAILED(dxgi->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) ||
                FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d))))
                return fail("matching D3D12 device");
        }
        if (d3d->GetNodeCount() != 1) return fail("multi-node D3D12 device");
        auto get_factory = runtime_factory();
        if (!get_factory || FAILED(get_factory(IID_PPV_ARGS(&factory)))) return fail("DirectStorage factory");
        DSTORAGE_QUEUE_DESC q{};
        q.Capacity = 64;
        q.Priority = DSTORAGE_PRIORITY_NORMAL;
        q.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        q.Device = d3d.Get();
        if (FAILED(factory->CreateQueue(&q, IID_PPV_ARGS(&queue)))) return fail("DirectStorage queue");
        if (FAILED(factory->CreateStatusArray(1, "WDS tensor status", IID_PPV_ARGS(&status)))) return fail("DirectStorage status array");
        if (!direct) {
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            heap.CreationNodeMask = heap.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = staging_size;
            desc.Height = 1;
            desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.Format = DXGI_FORMAT_UNKNOWN;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&resource)))) return fail("shared GPU staging");
            auto allocation = d3d->GetResourceAllocationInfo(1, 1, &desc);
            if (allocation.SizeInBytes < staging_size || allocation.SizeInBytes == UINT64_MAX)
                return fail("GPU allocation size");
            handle shared;
            if (FAILED(d3d->CreateSharedHandle(resource.Get(), nullptr, GENERIC_ALL, nullptr, &shared.value)))
                return fail("D3D12 shared handle");
            cudaExternalMemoryHandleDesc imported{};
            imported.type = cudaExternalMemoryHandleTypeD3D12Resource;
            imported.handle.win32.handle = shared.value;
            imported.size = allocation.SizeInBytes;
            imported.flags = cudaExternalMemoryDedicated;
            if (cudaImportExternalMemory(&external, &imported) != cudaSuccess) return fail("CUDA external memory import");
            cudaExternalMemoryBufferDesc buffer{};
            buffer.size = staging_size;
            if (cudaExternalMemoryGetMappedBuffer(&mapped, external, &buffer) != cudaSuccess) return fail("CUDA staging mapping");
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail("CUDA stream");
        if (FAILED(d3d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence))))
            return fail("DirectStorage fence");
        handle fence_handle;
        if (FAILED(d3d->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &fence_handle.value)))
            return fail("shared fence");
        cudaExternalSemaphoreHandleDesc semaphore{};
        semaphore.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
        semaphore.handle.win32.handle = fence_handle.value;
        if (cudaImportExternalSemaphore(&completion, &semaphore) != cudaSuccess)
            return fail("CUDA fence import");
        // Tensor padding was initialized by GGML on CUDA before loading.
        // Retire all earlier CUDA writes before D3D12 starts writing the same resource.
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("WDS DirectStorage initial CUDA synchronization failed");
        event.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event.valid()) return fail("fence event");
        initialized = true;
        LLAMA_LOG_INFO("WDS DirectStorage: CUDA%d matched by LUID; %s\n",
            id, direct ? "final shared weight allocation" : "64 MiB shared GPU staging");
        return true;
    }

    // Publish CUDA ownership back to D3D12 before another API overwrites a shared
    // allocation. Host waiting alone is not the interop synchronization contract.
    void publish_cuda() {
        cudaExternalSemaphoreSignalParams params{};
        params.params.fence.value = ++signal;
        if (cudaSignalExternalSemaphoresAsync(&completion, &params, 1, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess ||
            fence->GetCompletedValue() == UINT64_MAX || fence->GetCompletedValue() < signal)
            throw std::runtime_error("WDS DirectStorage CUDA ownership handoff failed; restart mapped");
    }

    void probe(const llama_file & file, ggml_tensor * tensor, int id) {
        if (!probe_requested || !ggml_is_contiguous(tensor) ||
            ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return;
        const int fd = file.file_id();
        if (fd < 0) return;
        auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
        if (!probed.emplace(id, base, fd).second) return;
        HANDLE original = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        const bool nvme = original && original != INVALID_HANDLE_VALUE && confirmed_ssd(original, true);
        const auto gpu = query_gds_driver(id, tensor->data);
        // -1 = unknown/unsupported query, not a negative hardware determination.
        // A positive pointer capability does not authorize third-party DMA.
        LLAMA_LOG_INFO("WDS GDS probe: cuda=%d context=%d driver=%d tcc=%d pci=%s rdma=%d vmm_rdma=%d dmabuf=%d pointer_rdma=%d flush=%d ordering=%d confirmed_nvme=%d provider=absent native_peer_bytes=0\n",
            id, gpu.context_device, gpu.version, gpu.tcc, gpu.pci, gpu.rdma, gpu.vmm_rdma, gpu.dmabuf,
            gpu.pointer_rdma, gpu.flush, gpu.ordering, nvme ? 1 : 0);
    }
    bool load(const llama_file & file, size_t offset, ggml_tensor * tensor, size_t bytes, const void * reference) {
        if ((!probe_requested && (disabled || bytes < minimum_tensor)) ||
            !bytes || offset > file.size() || bytes > file.size() - offset) return false;
        int id = -1;
        if (!cuda_target(tensor, bytes, id)) return false;
        // Observe the actual engine-owned GGUF allocation; do not modify it.
        probe(file, tensor, id);
        if (!directstorage_requested || disabled || bytes < minimum_tensor) return false;
        if (initialized && device_id != id) return false; // one GPU context per loader call
        ID3D12Resource * destination = final_enabled() ? final_resource(tensor) : nullptr;
        // The staged route is deliberately restricted to mapped input, with
        // no native async upload backend competing for destination ownership.
        if (!destination && !reference) return false;
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_is_contiguous(tensor)) return false;
        if (initialized && direct && !destination) return false;
        if (initialized && direct) {
            ComPtr<ID3D12Device> actual;
            if (FAILED(destination->GetDevice(IID_PPV_ARGS(&actual))) || actual.Get() != d3d.Get()) return false;
        }
        const size_t destination_offset = reinterpret_cast<uintptr_t>(tensor->data) -
            reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
        if (destination) {
            const auto desc = destination->GetDesc();
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
                destination_offset > desc.Width || bytes > desc.Width - destination_offset) return false;
        }
        const int fd = file.file_id();
        if (fd != source_fd || !source) {
            if (fd < 0) return false;
            HANDLE original = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
            if (!original || original == INVALID_HANDLE_VALUE) return false;
            if (!confirmed_ssd(original)) return fail("local SSD detection");
            if (!initialized && !init(id, destination)) return false;
            std::vector<wchar_t> path(32768);
            DWORD len = GetFinalPathNameByHandleW(original, path.data(), DWORD(path.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
            if (!len || len >= path.size()) return false;
            // Only local drive paths. Remote or unresolvable handles go through the ordinary loader.
            if (len < 7 || std::wcsncmp(path.data(), L"\\\\?\\", 4) != 0 ||
                path[5] != L':' || path[6] != L'\\' || GetDriveTypeW(std::wstring(path.data()+4,3).c_str()) != DRIVE_FIXED)
                return false;
            source.Reset();
            if (source_guard.valid()) CloseHandle(source_guard.value);
            source_guard.value = nullptr;
            source_fd = -1;
            source_guard.value = CreateFileW(path.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (!source_guard.valid()) return false;
            BY_HANDLE_FILE_INFORMATION before{}, pinned{}, dsinfo{};
            if (!GetFileInformationByHandle(original, &before) ||
                !GetFileInformationByHandle(source_guard.value, &pinned) || !equal_file(before, pinned)) return false;
            if (FAILED(factory->OpenFile(path.data(), IID_PPV_ARGS(&source))) ||
                FAILED(source->GetFileInformation(&dsinfo)) || !equal_file(before, dsinfo)) return fail("GGUF file identity");
            source_fd = fd;

        }

        device_scope scope(id);
        if (!scope.valid) return fail("CUDA device switch");
        auto start = std::chrono::steady_clock::now();
        // The stock loader may have written small tensors/padding between
        // direct reads. Those writes have completed in the backend setter;
        // publish the interop fence before this tensor's first storage read.
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("WDS DirectStorage pre-transfer CUDA synchronization failed");
        publish_cuda();
        // Hardware qualification only. Normal loading never reads weights
        // back to the CPU or touches mapped source pages for comparison.
        const char * verify_env = std::getenv("WDS_LLAMA_DIRECTSTORAGE_VERIFY");
        const bool verify = verify_env && std::strcmp(verify_env, "1") == 0;
        constexpr size_t verify_chunk = 4ull << 20;
        std::vector<unsigned char> actual;
        if (verify && reference) actual.resize(std::min(verify_chunk, bytes));
        if (verify && !reference) return false; // final allocation qualification needs an independent mapped source
        LLAMA_LOG_DEBUG("WDS DirectStorage: tensor=%s offset=%zu bytes=%zu device=%d path=%s\n",
            tensor->name, offset, bytes, id, direct ? "final" : "staged");
        for (size_t copied = 0; copied < bytes;) {
            // Direct final destinations need no staging reuse; submit up to 32 chunks per batch.
            size_t batch = std::min(direct ? 32 * chunk : staging_size, bytes - copied);
            // Set the completion event before submission. No CUDA reads until the fence and status succeed.
            const uint64_t next = ++signal;
            if (FAILED(fence->SetEventOnCompletion(next, event.value))) return fail("fence setup");
            for (size_t at = 0; at < batch; at += chunk) {
                const UINT32 count = UINT32(std::min(chunk, batch - at));
                DSTORAGE_REQUEST req{};
                req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                req.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                req.Source.File.Source = source.Get();
                req.Source.File.Offset = offset + copied + at;
                req.Source.File.Size = count;
                req.UncompressedSize = count;
                req.Destination.Buffer.Resource = direct ? destination : resource.Get();
                req.Destination.Buffer.Offset = direct ? destination_offset + copied + at : at;
                req.Destination.Buffer.Size = count;
                queue->EnqueueRequest(&req);
            }
            queue->EnqueueStatus(status.Get(), 0);
            queue->EnqueueSignal(fence.Get(), next);
            in_flight = true;
            queue->Submit();
            DWORD wait = WaitForSingleObject(event.value, 30000);
            // Drain the queue before releasing the file/resource even on a timeout.
            // A hung driver is ultimately handled by the owning launcher's process deadline.
            if (wait != WAIT_OBJECT_0 || fence->GetCompletedValue() == UINT64_MAX ||
                fence->GetCompletedValue() < next) {
                LLAMA_LOG_ERROR("WDS DirectStorage: GPU read completion indeterminate, tensor=%s offset=%zu batch=%zu\n",
                    tensor->name, offset + copied, batch);
                // No fence means no proof the storage engine stopped writing.
                // The managed owner restarts mapped; never free live resources.
                drain_close();
                std::abort();
            }
            in_flight = false;
            DSTORAGE_ERROR_RECORD errors{};
            queue->RetrieveErrorRecord(&errors);
            // Explicit D3D12 -> CUDA external semaphore establishes interop visibility.
            cudaExternalSemaphoreWaitParams wait_params{};
            wait_params.params.fence.value = next;
            if (cudaWaitExternalSemaphoresAsync(&completion, &wait_params, 1, stream) != cudaSuccess)
                throw std::runtime_error("WDS DirectStorage CUDA fence wait failed; restart mapped");
            if (!status->IsComplete(0) || FAILED(status->GetHResult(0)) ||
                errors.FailureCount || FAILED(errors.FirstFailure.HResult)) {
                if (cudaStreamSynchronize(stream) != cudaSuccess)
                    throw std::runtime_error("WDS DirectStorage CUDA synchronization failed");
                // Final allocations have been written by another API. Restart the whole
                // model in the ordinary allocator rather than guessing partial contents.
                if (direct) { drain_close(); throw std::runtime_error("WDS DirectStorage final read failed; restart mapped"); }
                return fail("GPU read status");
            }
            if (direct) {
                if (cudaStreamSynchronize(stream) != cudaSuccess)
                    throw std::runtime_error("WDS DirectStorage final visibility failed; restart mapped");
            } else {
                if (cudaMemcpyAsync(static_cast<char *>(tensor->data) + copied, mapped, batch,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    throw std::runtime_error("WDS DirectStorage CUDA copy failed; restart mapped");
                // Signal after the copy in the same stream, before reusing the staging bytes.
                publish_cuda();
            }
            if (verify && reference) {
                for (size_t at = 0; at < batch; at += verify_chunk) {
                    const size_t count = std::min(verify_chunk, batch - at);
                    if (cudaMemcpy(actual.data(), static_cast<const char *>(tensor->data) + copied + at,
                            count, cudaMemcpyDeviceToHost) != cudaSuccess ||
                        std::memcmp(actual.data(), static_cast<const char *>(reference) + copied + at, count) != 0) {
                        LLAMA_LOG_ERROR("WDS DirectStorage: byte verification failed tensor=%s offset=%zu size=%zu\n",
                            tensor->name, copied + at, count);
                        throw std::runtime_error("WDS DirectStorage tensor bytes differ from GGUF; restart mapped");
                    }
                }
            }
            copied += batch;
        }
        if (verify && reference) verified_bytes += bytes;
        loaded_bytes += bytes; ++loaded_tensors;
        if (direct) final_bytes += bytes;
        elapsed += std::chrono::steady_clock::now() - start;
        return true;
    }
};

wds_directstorage_loader::wds_directstorage_loader() {
    if (enabled() || gds_probe_enabled()) p = std::make_unique<impl>();
}
wds_directstorage_loader::~wds_directstorage_loader() = default;
bool wds_directstorage_loader::load(const llama_file & file, size_t offset, ggml_tensor * tensor, size_t bytes, const void * reference) {
    return p && p->load(file, offset, tensor, bytes, reference);
}

wds_directstorage_weight_scope::wds_directstorage_weight_scope(ggml_backend_dev_t device,
    ggml_backend_buffer_type_t type, const std::vector<std::unique_ptr<llama_file>> & files, bool eligible) {
    if (!eligible || !final_enabled() || !device || type != ggml_backend_dev_buffer_type(device) || files.empty()) return;
    auto get_factory = runtime_factory();
    ComPtr<IDStorageFactory> factory;
    if (!get_factory || FAILED(get_factory(IID_PPV_ARGS(&factory)))) return;
    const char * name = ggml_backend_dev_name(device);
    if (!name || std::strncmp(name, "CUDA", 4) != 0) return;
    auto * reg = ggml_backend_dev_backend_reg(device);
    if (!reg) return;
    auto candidate = reinterpret_cast<setter>(ggml_backend_reg_get_proc_address(reg, "wds_cuda_weight_allocation_scope_v1"));
    if (!candidate) return;
    // Check the actual opened shards before allocating interop resources.
    for (const auto & file : files) {
        const int fd = file->file_id();
        if (fd < 0) return;
        auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (!handle || handle == INVALID_HANDLE_VALUE || !confirmed_ssd(handle)) return;
    }
    set = candidate;
    previous = set(true);
}
wds_directstorage_weight_scope::~wds_directstorage_weight_scope() {
    if (set) set(previous);
}
