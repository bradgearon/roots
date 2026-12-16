#pragma once
// Explicit desktop-capture mode, not access to private GPU allocations.
// Capture only the current interactive desktop through DXGI, no saving.
#include "windows-video-scan.h"
#include "desktop-motion.h"
#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <cstring>
#include <thread>
namespace roots::memory::desktop_preview {
namespace motion=desktop_motion;
using Microsoft::WRL::ComPtr;
using video_scan::image;
inline void require(HRESULT hr,const char* what){
    if(FAILED(hr))throw std::runtime_error(std::string(what)+" HRESULT="+std::to_string(static_cast<unsigned long>(hr)));
}
class source {
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<IDXGIOutputDuplication> duplicate_;
    ComPtr<ID3D11Texture2D> staging_;
    RECT desktop_{};
    image current_;
    uint64_t frames_=0;
    bool protected_=false;
public:
    explicit source(unsigned selected){
        ComPtr<IDXGIFactory1> factory;require(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"DXGI factory");
        unsigned index=0;
        for(UINT a=0;;++a){
            ComPtr<IDXGIAdapter1> adapter;
            auto hr=factory->EnumAdapters1(a,&adapter);
            if(hr==DXGI_ERROR_NOT_FOUND)break;
            require(hr,"enumerate adapter");
            for(UINT o=0;;++o){
                ComPtr<IDXGIOutput> output;
                hr=adapter->EnumOutputs(o,&output);
                if(hr==DXGI_ERROR_NOT_FOUND)break;
                require(hr,"enumerate output");
                DXGI_OUTPUT_DESC desc{};require(output->GetDesc(&desc),"output description");
                if(!desc.AttachedToDesktop)continue;
                if(index++!=selected)continue;
                if(desc.Rotation!=DXGI_MODE_ROTATION_IDENTITY&&desc.Rotation!=DXGI_MODE_ROTATION_UNSPECIFIED)
                    throw std::runtime_error("rotated output not supported by preview");
                desktop_=desc.DesktopCoordinates;
                require(D3D11CreateDevice(adapter.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    nullptr,0,D3D11_SDK_VERSION,&device_,nullptr,&context_),"D3D11 device");
                ComPtr<IDXGIOutput1> output1;require(output.As(&output1),"DXGI output1");
                require(output1->DuplicateOutput(device_.Get(),&duplicate_),"DuplicateOutput");
                return;
            }
        }
        throw std::runtime_error("desktop output index not found");
    }
    bool capture(unsigned timeout=80){
        DXGI_OUTDUPL_FRAME_INFO info{};ComPtr<IDXGIResource> resource;
        auto hr=duplicate_->AcquireNextFrame(timeout,&info,&resource);
        if(hr==DXGI_ERROR_WAIT_TIMEOUT)return false;
        require(hr,"AcquireNextFrame (press R to reconnect)");
        struct release{IDXGIOutputDuplication* p;~release(){p->ReleaseFrame();}} guard{duplicate_.Get()};
        protected_=info.ProtectedContentMaskedOut!=FALSE;
        ComPtr<ID3D11Texture2D> texture;require(resource.As(&texture),"desktop texture");
        D3D11_TEXTURE2D_DESC d{};texture->GetDesc(&d);
        if(d.Format!=DXGI_FORMAT_B8G8R8A8_UNORM||!d.Width||!d.Height||d.Width>7680||d.Height>4320)
            throw std::runtime_error("unsupported desktop frame layout");
        if(!staging_||current_.w!=d.Width||current_.h!=d.Height){
            auto s=d;s.Usage=D3D11_USAGE_STAGING;s.BindFlags=0;s.CPUAccessFlags=D3D11_CPU_ACCESS_READ;s.MiscFlags=0;
            staging_.Reset();require(device_->CreateTexture2D(&s,nullptr,&staging_),"desktop staging");
            current_.pixels.resize(size_t(d.Width)*d.Height);current_.w=d.Width;current_.h=d.Height;
        }
        context_->CopyResource(staging_.Get(),texture.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        require(context_->Map(staging_.Get(),0,D3D11_MAP_READ,0,&mapped),"desktop staging map");
        struct unmap{ID3D11DeviceContext* c;ID3D11Texture2D* t;~unmap(){c->Unmap(t,0);}} map_guard{context_.Get(),staging_.Get()};
        if(mapped.RowPitch<size_t(d.Width)*4)throw std::runtime_error("desktop row pitch");
        for(unsigned y=0;y<d.Height;++y)
            std::memcpy(current_.pixels.data()+size_t(y)*d.Width,static_cast<const unsigned char*>(mapped.pData)+size_t(y)*mapped.RowPitch,size_t(d.Width)*4);
        ++frames_;return true;
    }
    const image& frame()const{return current_;}
    uint64_t frames()const{return frames_;}
    bool masked()const{return protected_;}
    motion::rect exclusion(HWND window)const{
        RECT bounds{},intersection{};
        if(!GetWindowRect(window,&bounds)||!IntersectRect(&intersection,&bounds,&desktop_))return {};
        return {unsigned(intersection.left-desktop_.left),unsigned(intersection.top-desktop_.top),
            unsigned(intersection.right-intersection.left),unsigned(intersection.bottom-intersection.top)};
    }
    image crop(motion::rect r,HWND preview)const{
        image out;
        if(!r.w||!r.h||r.x>=current_.w||r.y>=current_.h||r.w>current_.w-r.x||r.h>current_.h-r.y)return out;
        out.w=r.w;out.h=r.h;out.pixels.resize(size_t(r.w)*r.h);
        for(unsigned y=0;y<r.h;++y)
            std::memcpy(out.pixels.data()+size_t(y)*r.w,current_.pixels.data()+size_t(y+r.y)*current_.w+r.x,size_t(r.w)*4);
        // Avoid self-feedback even if capture exclusion is unavailable.
        const auto e=exclusion(preview);
        if(motion::overlaps(r,e)){
            unsigned x0=std::max(r.x,e.x),x1=std::min(r.x+r.w,e.x+e.w);
            unsigned y0=std::max(r.y,e.y),y1=std::min(r.y+r.h,e.y+e.h);
            for(unsigned y=y0;y<y1;++y)
                std::fill_n(out.pixels.data()+size_t(y-r.y)*r.w+x0-r.x,x1-x0,uint32_t(0xff000000));
        }
        return out;
    }
    std::vector<motion::channel> discover(HWND preview,const std::atomic<bool>& stop){
        for(unsigned i=0;i<12&&!stop&&!current_.w;++i)capture(100);
        if(stop||!current_.w)return {};
        auto previous=current_.pixels;
        const auto width=current_.w,height=current_.h;
        motion::detector detector(width,height);
        for(unsigned i=0;i<8&&!stop;++i){
            std::this_thread::sleep_for(std::chrono::milliseconds(65));
            if(!capture(50))continue;
            if(width!=current_.w||height!=current_.h||previous.size()!=current_.pixels.size())throw std::runtime_error("output resized; rescan");
            detector.compare(previous,current_.pixels,exclusion(preview));
            previous=current_.pixels;
        }
        auto regions=detector.channels();
        if(regions.empty())regions.push_back({{0,0,current_.w,current_.h},0});
        return regions;
    }
};
}
