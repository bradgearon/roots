// CUDA -> D3D12 shared buffer proof. No browser or texture integration yet.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
using Microsoft::WRL::ComPtr;
static void hr(HRESULT h,const char* what) {
    if(FAILED(h)) throw std::runtime_error(std::string(what)+" HRESULT="+std::to_string(static_cast<unsigned>(h)));
}
static void cu(cudaError_t e,const char* what) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
#define HR(x) hr((x),#x)
#define CU(x) cu((x),#x)
struct Handle {
    HANDLE h=nullptr;
    ~Handle(){if(h) CloseHandle(h);}
};
struct Stream {
    cudaStream_t stream=nullptr;
    ~Stream(){if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
};
constexpr unsigned records=1u<<20;
constexpr UINT64 bytes=UINT64(records)*sizeof(uint32_t);
__host__ __device__ static uint32_t value(unsigned i,unsigned frame){
    return (i*2654435761u) ^ (frame*2246822519u);
}
__global__ void produce(uint32_t* data,unsigned frame) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<records) data[i]=value(i,frame);
}
static D3D12_RESOURCE_DESC buffer_desc() {
    D3D12_RESOURCE_DESC d{};
    d.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width=bytes; d.Height=1; d.DepthOrArraySize=1; d.MipLevels=1;
    d.Format=DXGI_FORMAT_UNKNOWN; d.SampleDesc.Count=1;
    d.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}
static D3D12_HEAP_PROPERTIES heap(D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES h{}; h.Type=type;
    h.CreationNodeMask=1; h.VisibleNodeMask=1; return h;
}
struct Slot {
    ComPtr<ID3D12Resource> shared,readback;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    cudaExternalMemory_t memory=nullptr;
    cudaExternalSemaphore_t semaphore=nullptr;
    uint32_t* gpu=nullptr;
    uint64_t cycle=0;
    unsigned last=0;
    ~Slot(){
        if(gpu) cudaFree(gpu);
        if(memory) cudaDestroyExternalMemory(memory);
        if(semaphore) cudaDestroyExternalSemaphore(semaphore);
    }
    void init(ID3D12Device* dev) {
        auto desc=buffer_desc();
        auto gpuheap=heap(D3D12_HEAP_TYPE_DEFAULT);
        auto cpuheap=heap(D3D12_HEAP_TYPE_READBACK);
        HR(dev->CreateCommittedResource(&gpuheap,D3D12_HEAP_FLAG_SHARED,&desc,
            D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&shared)));
        HR(dev->CreateCommittedResource(&cpuheap,D3D12_HEAP_FLAG_NONE,&desc,
            D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&readback)));
        Handle memhandle, fencehandle;
        HR(dev->CreateSharedHandle(shared.Get(),nullptr,GENERIC_ALL,nullptr,&memhandle.h));
        auto info=dev->GetResourceAllocationInfo(0,1,&desc);
        cudaExternalMemoryHandleDesc m{};
        m.type=cudaExternalMemoryHandleTypeD3D12Resource;
        m.handle.win32.handle=memhandle.h;
        m.size=info.SizeInBytes; m.flags=cudaExternalMemoryDedicated;
        CU(cudaImportExternalMemory(&memory,&m));
        cudaExternalMemoryBufferDesc mapped{};
        mapped.size=bytes;
        CU(cudaExternalMemoryGetMappedBuffer(reinterpret_cast<void**>(&gpu),memory,&mapped));
        HR(dev->CreateFence(0,D3D12_FENCE_FLAG_SHARED,IID_PPV_ARGS(&fence)));
        HR(dev->CreateSharedHandle(fence.Get(),nullptr,GENERIC_ALL,nullptr,&fencehandle.h));
        cudaExternalSemaphoreHandleDesc sem{};
        sem.type=cudaExternalSemaphoreHandleTypeD3D12Fence;
        sem.handle.win32.handle=fencehandle.h;
        CU(cudaImportExternalSemaphore(&semaphore,&sem));
        HR(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&allocator)));
        HR(dev->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,allocator.Get(),nullptr,IID_PPV_ARGS(&list)));
        D3D12_RESOURCE_BARRIER b{};
        b.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource=shared.Get();
        b.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore=D3D12_RESOURCE_STATE_COMMON;
        b.Transition.StateAfter=D3D12_RESOURCE_STATE_COPY_SOURCE;
        list->ResourceBarrier(1,&b);
        list->CopyBufferRegion(readback.Get(),0,shared.Get(),0,bytes);
        std::swap(b.Transition.StateBefore,b.Transition.StateAfter);
        list->ResourceBarrier(1,&b);
        HR(list->Close());
    }
    void await_done(HANDLE event) {
        if(cycle && fence->GetCompletedValue()<cycle*2) {
            HR(fence->SetEventOnCompletion(cycle*2,event));
            if(WaitForSingleObject(event,30000)!=WAIT_OBJECT_0)
                throw std::runtime_error("D3D12 fence timed out");
        }
    }
    void submit(ID3D12CommandQueue* q,cudaStream_t stream,unsigned frame,HANDLE event) {
        // Bounded three-slot reuse. CPU waits only if this slot is still owned.
        // Command-list reuse must wait for its previous GPU execution.
        await_done(event);
        auto previous=cycle*2;
        ++cycle; last=frame;
        if(previous) {
            cudaExternalSemaphoreWaitParams w{}; w.params.fence.value=previous;
            CU(cudaWaitExternalSemaphoresAsync(&semaphore,&w,1,stream));
        }
        produce<<<(records+255)/256,256,0,stream>>>(gpu,frame);
        CU(cudaGetLastError());
        cudaExternalSemaphoreSignalParams s{}; s.params.fence.value=cycle*2-1;
        CU(cudaSignalExternalSemaphoresAsync(&semaphore,&s,1,stream));
        HR(q->Wait(fence.Get(),cycle*2-1));
        ID3D12CommandList* commands[]={list.Get()};
        q->ExecuteCommandLists(1,commands);
        HR(q->Signal(fence.Get(),cycle*2));
    }
    uint64_t verify() {
        if(!cycle) return 0;
        void* data=nullptr; D3D12_RANGE range{0,static_cast<SIZE_T>(bytes)};
        HR(readback->Map(0,&range,&data));
        uint64_t bad=0;
        auto p=static_cast<const uint32_t*>(data);
        for(unsigned i=0;i<records;++i) bad+=p[i]!=value(i,last);
        D3D12_RANGE written{0,0};readback->Unmap(0,&written);
        return bad;
    }
};
int main(int argc,char** argv) {
    try {
        unsigned frames=argc>1?static_cast<unsigned>(std::stoul(argv[1])):120;
        if(frames<1||frames>100000) throw std::runtime_error("frames must be 1..100000");
        int count=0; CU(cudaGetDeviceCount(&count));
        if(!count) throw std::runtime_error("No CUDA device");
        // Respect CUDA_VISIBLE_DEVICES; select CUDA device 0 and match its LUID.
        CU(cudaSetDevice(0));
        char luid[8]{}; unsigned mask=0;
        CU(cudaDeviceGetLuid(luid,&mask,0));
        ComPtr<IDXGIFactory4> factory;
        HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        LUID adapter_luid{}; std::memcpy(&adapter_luid,luid,sizeof(luid));
        ComPtr<IDXGIAdapter1> adapter;
        HR(factory->EnumAdapterByLuid(adapter_luid,IID_PPV_ARGS(&adapter)));
        ComPtr<ID3D12Device> device;
        HR(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device)));
        if(mask!=1||device->GetNodeCount()!=1) throw std::runtime_error("Single-node adapter required");
        D3D12_COMMAND_QUEUE_DESC qd{};qd.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;
        ComPtr<ID3D12CommandQueue> queue;
        HR(device->CreateCommandQueue(&qd,IID_PPV_ARGS(&queue)));
        Handle event;event.h=CreateEventW(nullptr,FALSE,FALSE,nullptr);
        if(!event.h) throw std::runtime_error("CreateEvent failed");
        std::array<Slot,3> slots;
        for(auto& slot:slots) slot.init(device.Get());
        Stream stream; CU(cudaStreamCreateWithFlags(&stream.stream,cudaStreamNonBlocking));
        auto start=std::chrono::steady_clock::now();
        for(unsigned i=1;i<=frames;++i) slots[(i-1)%slots.size()].submit(queue.Get(),stream.stream,i,event.h);
        for(auto& slot:slots) slot.await_done(event.h);
        CU(cudaStreamSynchronize(stream.stream));
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        uint64_t bad=0; unsigned verified=0;
        for(auto& slot:slots){bad+=slot.verify();verified+=slot.cycle!=0;}
        std::cout<<"frames="<<frames<<" records_per_frame="<<records
          <<" shared_bytes_per_slot="<<bytes<<" slots=3"
          <<" elapsed_s="<<seconds<<" frames_per_s="<<frames/seconds
          <<" verified_final_slots="<<verified<<" mismatches="<<bad
          <<" producer_readback_upload=0 verification_copy=1\n";
        return bad?1:0;
    } catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}
