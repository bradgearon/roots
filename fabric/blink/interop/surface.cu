// Native CUDA -> shared D3D12 RGBA texture -> swap chain.
// This is a standalone Windows surface, not a Chromium SharedImage.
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
using Microsoft::WRL::ComPtr;
static void hr(HRESULT h,const char* what){if(FAILED(h))throw std::runtime_error(std::string(what)+" HRESULT="+std::to_string(static_cast<unsigned>(h)));}
static void cu(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
#define HR(x) hr((x),#x)
#define CU(x) cu((x),#x)
constexpr unsigned W=1280,H=720,N=3;
constexpr DXGI_FORMAT format=DXGI_FORMAT_R8G8B8A8_UNORM;
struct Handle{HANDLE h=nullptr;~Handle(){if(h)CloseHandle(h);}};
static LRESULT CALLBACK window_proc(HWND hwnd,UINT msg,WPARAM w,LPARAM l){
    if(msg==WM_CLOSE){DestroyWindow(hwnd);return 0;}
    if(msg==WM_DESTROY){PostQuitMessage(0);return 0;}
    return DefWindowProcW(hwnd,msg,w,l);
}
__global__ void render(cudaSurfaceObject_t surface,unsigned frame){
    unsigned x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=W||y>=H)return;
    unsigned cell=(y/4)*(W/4)+x/4;
    unsigned a=(cell*2654435761u) ^ ((frame/2)*2246822519u);
    a^=a>>16;a*=0x7feb352du;a^=a>>15;
    unsigned bar=1+(a&3u);
    uchar4 c=make_uchar4(12,24,33,255);
    if((x&3)<bar&&(y&3)!=3){
        switch((a>>8)%3){
            case 0:c=make_uchar4(50,192,174,255);break;
            case 1:c=make_uchar4(244,188,99,255);break;
            default:c=make_uchar4(115,137,220,255);break;
        }
    }
    surf2Dwrite(c,surface,x*sizeof(uchar4),y);
}
struct Slot {
    ComPtr<ID3D12Resource> texture,backbuffer;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    cudaExternalMemory_t memory=nullptr;
    cudaExternalSemaphore_t semaphore=nullptr;
    cudaMipmappedArray_t mip=nullptr;
    cudaSurfaceObject_t surface=0;
    uint64_t cycle=0;
    ~Slot(){
        if(surface)cudaDestroySurfaceObject(surface);
        if(mip)cudaFreeMipmappedArray(mip);
        if(memory)cudaDestroyExternalMemory(memory);
        if(semaphore)cudaDestroyExternalSemaphore(semaphore);
    }
    void init(ID3D12Device* dev,IDXGISwapChain3* swap,unsigned i){
        HR(swap->GetBuffer(i,IID_PPV_ARGS(&backbuffer)));
        D3D12_RESOURCE_DESC d=backbuffer->GetDesc();
        d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES hp{};hp.Type=D3D12_HEAP_TYPE_DEFAULT;hp.CreationNodeMask=1;hp.VisibleNodeMask=1;
        HR(dev->CreateCommittedResource(&hp,D3D12_HEAP_FLAG_SHARED,&d,D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&texture)));
        Handle mh,fh;
        HR(dev->CreateSharedHandle(texture.Get(),nullptr,GENERIC_ALL,nullptr,&mh.h));
        auto info=dev->GetResourceAllocationInfo(0,1,&d);
        cudaExternalMemoryHandleDesc m{};
        m.type=cudaExternalMemoryHandleTypeD3D12Resource;m.handle.win32.handle=mh.h;
        m.size=info.SizeInBytes;m.flags=cudaExternalMemoryDedicated;
        CU(cudaImportExternalMemory(&memory,&m));
        cudaExternalMemoryMipmappedArrayDesc md{};
        md.extent=make_cudaExtent(W,H,0);
        md.formatDesc=cudaCreateChannelDesc<uchar4>();
        md.flags=cudaArraySurfaceLoadStore;md.numLevels=1;
        CU(cudaExternalMemoryGetMappedMipmappedArray(&mip,memory,&md));
        cudaArray_t level=nullptr;CU(cudaGetMipmappedArrayLevel(&level,mip,0));
        cudaResourceDesc rd{};rd.resType=cudaResourceTypeArray;rd.res.array.array=level;
        CU(cudaCreateSurfaceObject(&surface,&rd));
        HR(dev->CreateFence(0,D3D12_FENCE_FLAG_SHARED,IID_PPV_ARGS(&fence)));
        HR(dev->CreateSharedHandle(fence.Get(),nullptr,GENERIC_ALL,nullptr,&fh.h));
        cudaExternalSemaphoreHandleDesc sd{};
        sd.type=cudaExternalSemaphoreHandleTypeD3D12Fence;sd.handle.win32.handle=fh.h;
        CU(cudaImportExternalSemaphore(&semaphore,&sd));
        HR(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,IID_PPV_ARGS(&allocator)));
        HR(dev->CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,allocator.Get(),nullptr,IID_PPV_ARGS(&list)));
        D3D12_RESOURCE_BARRIER b[2]{};
        for(auto& x:b){x.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;x.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;}
        b[0].Transition.pResource=texture.Get();
        b[0].Transition.StateBefore=D3D12_RESOURCE_STATE_COMMON;b[0].Transition.StateAfter=D3D12_RESOURCE_STATE_COPY_SOURCE;
        b[1].Transition.pResource=backbuffer.Get();
        b[1].Transition.StateBefore=D3D12_RESOURCE_STATE_PRESENT;b[1].Transition.StateAfter=D3D12_RESOURCE_STATE_COPY_DEST;
        list->ResourceBarrier(2,b);
        list->CopyResource(backbuffer.Get(),texture.Get());
        b[0].Transition.StateBefore=D3D12_RESOURCE_STATE_COPY_SOURCE;b[0].Transition.StateAfter=D3D12_RESOURCE_STATE_COMMON;
        b[1].Transition.StateBefore=D3D12_RESOURCE_STATE_COPY_DEST;b[1].Transition.StateAfter=D3D12_RESOURCE_STATE_PRESENT;
        list->ResourceBarrier(2,b);HR(list->Close());
    }
    void drain(HANDLE event){
        if(cycle&&fence->GetCompletedValue()<2*cycle){
            HR(fence->SetEventOnCompletion(2*cycle,event));
            if(WaitForSingleObject(event,30000)!=WAIT_OBJECT_0)throw std::runtime_error("Surface fence timed out");
        }
    }
    void submit(ID3D12CommandQueue* q,cudaStream_t stream,unsigned frame,HANDLE event){
        drain(event);
        uint64_t previous=cycle*2;++cycle;
        if(previous){cudaExternalSemaphoreWaitParams p{};p.params.fence.value=previous;
            CU(cudaWaitExternalSemaphoresAsync(&semaphore,&p,1,stream));}
        render<<<dim3((W+15)/16,(H+15)/16),dim3(16,16),0,stream>>>(surface,frame);
        CU(cudaGetLastError());
        cudaExternalSemaphoreSignalParams p{};p.params.fence.value=cycle*2-1;
        CU(cudaSignalExternalSemaphoresAsync(&semaphore,&p,1,stream));
        HR(q->Wait(fence.Get(),cycle*2-1));
        ID3D12CommandList* lists[]={list.Get()};q->ExecuteCommandLists(1,lists);
        HR(q->Signal(fence.Get(),cycle*2));
    }
};
struct Stream{cudaStream_t s=nullptr;~Stream(){if(s){cudaStreamSynchronize(s);cudaStreamDestroy(s);}}};
int main(){
    try{
        CU(cudaSetDevice(0));char luid[8]{};unsigned mask=0;CU(cudaDeviceGetLuid(luid,&mask,0));
        LUID id{};std::memcpy(&id,luid,sizeof(id));
        ComPtr<IDXGIFactory4> factory;HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        ComPtr<IDXGIAdapter1> adapter;HR(factory->EnumAdapterByLuid(id,IID_PPV_ARGS(&adapter)));
        ComPtr<ID3D12Device> dev;HR(D3D12CreateDevice(adapter.Get(),D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&dev)));
        if(mask!=1||dev->GetNodeCount()!=1)throw std::runtime_error("Single-node adapter required");
        D3D12_COMMAND_QUEUE_DESC qd{};qd.Type=D3D12_COMMAND_LIST_TYPE_DIRECT;
        ComPtr<ID3D12CommandQueue> queue;HR(dev->CreateCommandQueue(&qd,IID_PPV_ARGS(&queue)));
        HINSTANCE instance=GetModuleHandleW(nullptr);
        WNDCLASSW wc{};wc.lpfnWndProc=window_proc;wc.hInstance=instance;wc.lpszClassName=L"RootsFabricSurface";wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));
        if(!RegisterClassW(&wc))throw std::runtime_error("RegisterClass failed");
        DWORD style=WS_OVERLAPPED|WS_CAPTION|WS_SYSMENU|WS_MINIMIZEBOX;
        RECT r{0,0,W,H};AdjustWindowRect(&r,style,FALSE);
        HWND hwnd=CreateWindowExW(0,wc.lpszClassName,L"Roots Fabric - CUDA / D3D12 surface",style,
            CW_USEDEFAULT,CW_USEDEFAULT,r.right-r.left,r.bottom-r.top,nullptr,nullptr,instance,nullptr);
        if(!hwnd)throw std::runtime_error("CreateWindow failed");
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width=W;desc.Height=H;desc.Format=format;desc.SampleDesc.Count=1;
        desc.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;desc.BufferCount=N;desc.SwapEffect=DXGI_SWAP_EFFECT_FLIP_DISCARD;
        ComPtr<IDXGISwapChain1> swap1;HR(factory->CreateSwapChainForHwnd(queue.Get(),hwnd,&desc,nullptr,nullptr,&swap1));
        HR(factory->MakeWindowAssociation(hwnd,DXGI_MWA_NO_ALT_ENTER));
        ComPtr<IDXGISwapChain3> swap;HR(swap1.As(&swap));
        Handle event;event.h=CreateEventW(nullptr,FALSE,FALSE,nullptr);if(!event.h)throw std::runtime_error("CreateEvent failed");
        std::array<Slot,N> slots;
        for(unsigned i=0;i<N;++i)slots[i].init(dev.Get(),swap.Get(),i);
        Stream stream;CU(cudaStreamCreateWithFlags(&stream.s,cudaStreamNonBlocking));
        ShowWindow(hwnd,SW_SHOW);
        bool running=true;unsigned frame=0,sample=0;
        auto start=std::chrono::steady_clock::now();
        while(running){
            MSG msg{};while(PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)){
                if(msg.message==WM_QUIT){running=false;break;}
                TranslateMessage(&msg);DispatchMessageW(&msg);
            }
            if(!running)break;
            if(IsIconic(hwnd)){Sleep(50);continue;}
            auto index=swap->GetCurrentBackBufferIndex();
            slots[index].submit(queue.Get(),stream.s,++frame,event.h);
            HRESULT presented=swap->Present(1,0);HR(presented);
            if(presented==DXGI_STATUS_OCCLUDED){Sleep(50);continue;}
            ++sample;
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if(elapsed>=1.0){std::cout<<"present_calls_per_s="<<sample/elapsed<<" frame="<<frame<<" shared_rgba_bytes="<<W*H*4<<" cpu_pixel_upload=0\n";
                start=std::chrono::steady_clock::now();sample=0;}
        }
        for(auto& s:slots)s.drain(event.h);
        CU(cudaStreamSynchronize(stream.s));
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}
