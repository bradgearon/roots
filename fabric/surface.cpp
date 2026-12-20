#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include "publication.h"
#include <chrono>
#include <iostream>
#include <thread>
#include <utility>
using Microsoft::WRL::ComPtr;
namespace fabric {
bool gpu_draw_publication(cudaSurfaceObject_t,PublicationTotals*,cudaStream_t,unsigned,unsigned);
namespace {
constexpr unsigned width=1024,height=512;
LRESULT CALLBACK window_proc(HWND hwnd,UINT msg,WPARAM wp,LPARAM lp) {
    if(msg==WM_CLOSE) { DestroyWindow(hwnd); return 0; }
    if(msg==WM_DESTROY) { PostQuitMessage(0); return 0; }
    return DefWindowProcW(hwnd,msg,wp,lp);
}
struct Surface {
    HWND window=nullptr;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGISwapChain> swap;
    ComPtr<ID3D11Texture2D> texture,back;
    cudaGraphicsResource_t resource=nullptr;
    cudaStream_t stream=nullptr;
    PublicationTotals* scratch=nullptr;
    bool init() {
        HINSTANCE instance=GetModuleHandleW(nullptr);
        WNDCLASSW wc{}; wc.lpfnWndProc=window_proc; wc.hInstance=instance;
        wc.lpszClassName=L"RootsFabricSurface"; wc.hCursor=LoadCursor(nullptr,IDC_ARROW);
        if(!RegisterClassW(&wc) && GetLastError()!=ERROR_CLASS_ALREADY_EXISTS) return false;
        RECT rect{0,0,LONG(width),LONG(height)};
        DWORD style=WS_OVERLAPPED|WS_CAPTION|WS_SYSMENU|WS_MINIMIZEBOX;
        if(!AdjustWindowRect(&rect,style,FALSE)) return false;
        window=CreateWindowExW(0,wc.lpszClassName,
          L"Roots Current | BLUE: scored | GREEN: matched | AMBER: resumed | Histogram: scores 0-7+",
          style,CW_USEDEFAULT,CW_USEDEFAULT,rect.right-rect.left,rect.bottom-rect.top,
          nullptr,nullptr,instance,nullptr);
        if(!window) return false;
        ComPtr<IDXGIFactory1> factory;
        if(FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) return false;
        int cuda_device=0;
        if(cudaGetDevice(&cuda_device)!=cudaSuccess) return false;
        ComPtr<IDXGIAdapter1> adapter;
        bool matched=false;
        for(UINT i=0;factory->EnumAdapters1(i,adapter.ReleaseAndGetAddressOf())==S_OK;i++) {
            int ordinal=-1;
            if(cudaD3D11GetDevice(&ordinal,adapter.Get())==cudaSuccess && ordinal==cuda_device) {
                matched=true; break;
            }
        }
        if(!matched || cudaSetDevice(cuda_device)!=cudaSuccess) {
            std::cerr<<"surface: no DXGI adapter matching CUDA device "<<cuda_device<<"\n"; return false;
        }
        DXGI_SWAP_CHAIN_DESC sc{};
        sc.BufferDesc.Width=width; sc.BufferDesc.Height=height;
        sc.BufferDesc.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
        sc.SampleDesc.Count=1; sc.BufferUsage=DXGI_USAGE_RENDER_TARGET_OUTPUT;
        sc.BufferCount=2; sc.OutputWindow=window; sc.Windowed=TRUE;
        sc.SwapEffect=DXGI_SWAP_EFFECT_DISCARD;
        if(FAILED(D3D11CreateDeviceAndSwapChain(adapter.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,
            0,nullptr,0,D3D11_SDK_VERSION,&sc,swap.GetAddressOf(),device.GetAddressOf(),nullptr,context.GetAddressOf()))) return false;
        if(FAILED(swap->GetBuffer(0,IID_PPV_ARGS(back.GetAddressOf())))) return false;
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width=width; desc.Height=height; desc.MipLevels=1; desc.ArraySize=1;
        desc.Format=DXGI_FORMAT_R8G8B8A8_UNORM; desc.SampleDesc.Count=1;
        desc.Usage=D3D11_USAGE_DEFAULT; desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        if(FAILED(device->CreateTexture2D(&desc,nullptr,texture.GetAddressOf()))) return false;
        auto err=cudaGraphicsD3D11RegisterResource(&resource,texture.Get(),cudaGraphicsRegisterFlagsSurfaceLoadStore);
        if(err!=cudaSuccess) {std::cerr<<"surface interop: "<<cudaGetErrorString(err)<<"\n"; return false;}
        if(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&scratch),sizeof(PublicationTotals))!=cudaSuccess) return false;
        ShowWindow(window,SW_SHOW); return true;
    }
    bool frame() {
        if(cudaGraphicsMapResources(1,&resource,stream)!=cudaSuccess) return false;
        cudaArray_t array=nullptr;
        cudaSurfaceObject_t surface=0;
        bool ok=cudaGraphicsSubResourceGetMappedArray(&array,resource,0,0)==cudaSuccess;
        if(ok) {
            cudaResourceDesc desc{}; desc.resType=cudaResourceTypeArray; desc.res.array.array=array;
            ok=cudaCreateSurfaceObject(&surface,&desc)==cudaSuccess;
        }
        if(ok) ok=gpu_draw_publication(surface,scratch,stream,width,height);
        // Ensure surface writes finish before destroying the object or transferring graphics ownership.
        if(cudaStreamSynchronize(stream)!=cudaSuccess) ok=false;
        if(surface && cudaDestroySurfaceObject(surface)!=cudaSuccess) ok=false;
        if(cudaGraphicsUnmapResources(1,&resource,stream)!=cudaSuccess) ok=false;
        if(cudaStreamSynchronize(stream)!=cudaSuccess) ok=false;
        if(!ok) return false;
        context->CopyResource(back.Get(),texture.Get());
        return SUCCEEDED(swap->Present(1,0));
    }
    ~Surface() {
        if(stream) cudaStreamSynchronize(stream);
        if(resource) cudaGraphicsUnregisterResource(resource);
        if(scratch) cudaFree(scratch);
        if(stream) cudaStreamDestroy(stream);
        if(window && IsWindow(window)) DestroyWindow(window);
    }
};
}
void run_surface(std::atomic<bool>& finished,unsigned hold_ms,std::promise<bool> ready,SurfaceMetrics& metrics) {
    Surface s;
    if(!s.init()) {++metrics.errors; ready.set_value(false); return;}
    ready.set_value(true);
    using Clock=std::chrono::steady_clock;
    auto end=Clock::time_point::max();
    for(;;) {
        MSG msg{};
        while(PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)) {
            if(msg.message==WM_QUIT) return;
            TranslateMessage(&msg); DispatchMessageW(&msg);
        }
        if(finished.load() && end==Clock::time_point::max())
            end=Clock::now()+std::chrono::milliseconds(hold_ms);
        if(Clock::now()>=end) break;
        auto begin=Clock::now();
        if(!s.frame()) {++metrics.errors; std::cerr<<"surface: rendering failed\n"; return;}
        ++metrics.frames;
        metrics.frame_ms_total+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        // Prevent busy rendering if presentation is occluded or returns without waiting for vblank.
        std::this_thread::sleep_until(begin+std::chrono::milliseconds(16));
    }
}
}
