#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include "wds-shared-weight.h"

using Microsoft::WRL::ComPtr;
namespace {
struct handle {
    HANDLE value = nullptr;
    ~handle() { if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};
struct device_scope {
    int previous = -1;
    bool valid;
    explicit device_scope(int id) : valid(cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(id) == cudaSuccess) {}
    ~device_scope() { if (previous >= 0) (void)cudaSetDevice(previous); }
};
}
struct wds_shared_weight {
    int device = -1;
    ComPtr<ID3D12Resource> resource;
    cudaExternalMemory_t external = nullptr;
    void * mapped = nullptr;
    ~wds_shared_weight() {
        if (device < 0) return;
        device_scope scope(device);
        if (!scope.valid) return;
        // The ordinary GGML weight owner outlives the loading queue. As with
        // cudaFree, ensure queued inference work has retired before freeing.
        if (mapped) {
            (void)cudaDeviceSynchronize();
            (void)cudaFree(mapped);
        }
        if (external) (void)cudaDestroyExternalMemory(external);
    }
};

wds_shared_weight * wds_shared_weight_create(int device, size_t bytes, void ** pointer) noexcept {
    if (!pointer || bytes < (1ull << 20)) return nullptr;
    *pointer = nullptr;
    try {
        device_scope scope(device);
        if (!scope.valid) return nullptr;
        auto owner = std::make_unique<wds_shared_weight>();
        owner->device = device;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.luidDeviceNodeMask != 1) return nullptr;
        LUID luid{};
        static_assert(sizeof(luid) == sizeof(prop.luid), "adapter LUID size");
        std::memcpy(&luid, prop.luid, sizeof(luid));
        ComPtr<IDXGIFactory4> dxgi;
        ComPtr<IDXGIAdapter1> adapter;
        ComPtr<ID3D12Device> d3d;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi))) ||
            FAILED(dxgi->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) ||
            FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d3d))) ||
            d3d->GetNodeCount() != 1) return nullptr;
        // Never allocate an additional full-size CUDA buffer. This resource
        // is the actual backing store for the existing GGML buffer.
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = 1;
        desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        auto allocation = d3d->GetResourceAllocationInfo(1, 1, &desc);
        if (allocation.SizeInBytes < bytes || allocation.SizeInBytes == UINT64_MAX) return nullptr;
        if (FAILED(d3d->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&owner->resource)))) return nullptr;
        handle shared;
        if (FAILED(d3d->CreateSharedHandle(owner->resource.Get(), nullptr, GENERIC_ALL, nullptr, &shared.value))) return nullptr;
        cudaExternalMemoryHandleDesc imported{};
        imported.type = cudaExternalMemoryHandleTypeD3D12Resource;
        imported.handle.win32.handle = shared.value;
        imported.size = allocation.SizeInBytes;
        imported.flags = cudaExternalMemoryDedicated;
        if (cudaImportExternalMemory(&owner->external, &imported) != cudaSuccess) return nullptr;
        cudaExternalMemoryBufferDesc view{};
        view.size = bytes;
        if (cudaExternalMemoryGetMappedBuffer(&owner->mapped, owner->external, &view) != cudaSuccess) return nullptr;
        if (!owner->mapped || reinterpret_cast<uintptr_t>(owner->mapped) % 128 != 0) return nullptr;
        *pointer = owner->mapped;
        return owner.release();
    } catch (...) { return nullptr; }
}
void wds_shared_weight_destroy(wds_shared_weight * owner) noexcept { delete owner; }
void * wds_shared_weight_resource(wds_shared_weight * owner) noexcept {
    return owner ? owner->resource.Get() : nullptr; // borrowed while GGML buffer is alive
}
