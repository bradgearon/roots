// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "retained_overlay.h"
#include <d3d11.h>
#include <dxgi.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <wrl/client.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

using Microsoft::WRL::ComPtr;
using Clock=std::chrono::steady_clock;
namespace {
LRESULT CALLBACK overlayWindow(HWND hwnd,UINT m,WPARAM w,LPARAM l){
    if(m==WM_NCHITTEST)return HTTRANSPARENT;
    if(m==WM_MOUSEACTIVATE)return MA_NOACTIVATE;
    if(m==WM_ERASEBKGND)return 1;
    if(m==WM_PAINT){PAINTSTRUCT ps{};BeginPaint(hwnd,&ps);EndPaint(hwnd,&ps);return 0;}
    return DefWindowProcW(hwnd,m,w,l);
}
D2D1_COLOR_F rgba(uint32_t c){
    return D2D1::ColorF(((c>>16)&255)/255.f,((c>>8)&255)/255.f,(c&255)/255.f,((c>>24)&255)/255.f);
}
bool sourceValid(OverlayScene const& s){
    if(!s.source||GetForegroundWindow()!=s.source||!IsWindowVisible(s.source)||IsIconic(s.source))return false;
    DWORD affinity=0;if(GetWindowDisplayAffinity(s.source,&affinity)&&affinity!=WDA_NONE)return false;
    DWORD pid=0;GetWindowThreadProcessId(s.source,&pid);
    RECT r{};if(pid!=s.pid||!GetWindowRect(s.source,&r)||!EqualRect(&r,&s.sourceBounds))return false;
    HDESK desktop=OpenInputDesktop(0,FALSE,DESKTOP_READOBJECTS);
    if(!desktop)return false;
    wchar_t name[64]{};DWORD needed=0;
    const bool active=GetUserObjectInformationW(desktop,UOI_NAME,name,sizeof(name),&needed)&&_wcsicmp(name,L"Default")==0;
    CloseDesktop(desktop);return active;
}
struct DrawReport {
    unsigned translated{},drawn{},layoutRejected{},geometryRejected{};
    bool probe=false,alpha=false,presented=false;
    const char* failure="none";
    unsigned long error{};
};
bool aboveSource(HWND window,HWND source){
    HWND p=GetWindow(source,GW_HWNDPREV);
    for(unsigned i=0;p&&i<2048;++i,p=GetWindow(p,GW_HWNDPREV)){
        if(p==window)return true;
    }
    return false;
}
bool showAbove(HWND window,HWND source){
    if(!source||GetForegroundWindow()!=source)return false;
    if(!SetWindowPos(window,HWND_TOPMOST,0,0,0,0,
        SWP_NOMOVE|SWP_NOSIZE|SWP_NOACTIVATE|SWP_NOOWNERZORDER|SWP_SHOWWINDOW))return false;
    return IsWindowVisible(window)!=FALSE;
}
struct Layout {
    std::wstring text;
    uint16_t font16{};
    LONG width{},height{};
    ComPtr<IDWriteTextLayout> layout;
    float offsetX{},offsetY{};
};
class Graphics {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> immediate;
    ComPtr<ID2D1DeviceContext> canvas;
    ComPtr<IDWriteFactory> fonts;
    ComPtr<ID3D11Texture2D> texture, staging;
    ComPtr<ID2D1Bitmap1> target;
    HDC dc{};
    HBITMAP dib{};
    HGDIOBJ old{};
    void* pixels{};
    UINT width{},height{};
    std::unordered_map<uint64_t,Layout> layouts;
    void releaseFrame(){
        if(canvas)canvas->SetTarget(nullptr);
        target.Reset();texture.Reset();staging.Reset();
        if(dc&&old)SelectObject(dc,old);
        if(dib)DeleteObject(dib);
        if(dc)DeleteDC(dc);
        dc=nullptr;dib=nullptr;old=nullptr;pixels=nullptr;width=height=0;
    }
    bool resize(UINT w,UINT h){
        if(width==w&&height==h)return true;
        releaseFrame();
        if(!w||!h||w>8192||h>8192||uint64_t(w)*h>16777216)return false;
        D3D11_TEXTURE2D_DESC td{};td.Width=w;td.Height=h;td.MipLevels=1;td.ArraySize=1;
        td.Format=DXGI_FORMAT_B8G8R8A8_UNORM;td.SampleDesc.Count=1;
        td.Usage=D3D11_USAGE_DEFAULT;td.BindFlags=D3D11_BIND_RENDER_TARGET|D3D11_BIND_SHADER_RESOURCE;
        if(FAILED(device->CreateTexture2D(&td,nullptr,&texture)))return false;
        td.Usage=D3D11_USAGE_STAGING;td.BindFlags=0;td.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        if(FAILED(device->CreateTexture2D(&td,nullptr,&staging)))return false;
        ComPtr<IDXGISurface> surface;
        if(FAILED(texture.As(&surface)))return false;
        D2D1_BITMAP_PROPERTIES1 bp{};
        bp.pixelFormat={DXGI_FORMAT_B8G8R8A8_UNORM,D2D1_ALPHA_MODE_PREMULTIPLIED};
        bp.dpiX=bp.dpiY=96.f;bp.bitmapOptions=D2D1_BITMAP_OPTIONS_TARGET|D2D1_BITMAP_OPTIONS_CANNOT_DRAW;
        if(FAILED(canvas->CreateBitmapFromDxgiSurface(surface.Get(),&bp,&target)))return false;
        canvas->SetTarget(target.Get());canvas->SetDpi(96.f,96.f);
        canvas->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        // Layered windows provide reliable cross-process mouse passthrough.
        // Read back only when a dirty frame is presented, not on idle ticks.
        BITMAPINFO info{};info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth=static_cast<LONG>(w);info.bmiHeader.biHeight=-static_cast<LONG>(h);
        info.bmiHeader.biPlanes=1;info.bmiHeader.biBitCount=32;info.bmiHeader.biCompression=BI_RGB;
        dc=CreateCompatibleDC(nullptr);
        if(!dc)return false;
        dib=CreateDIBSection(dc,&info,DIB_RGB_COLORS,&pixels,nullptr,0);
        if(!dib||!pixels)return false;
        old=SelectObject(dc,dib);if(!old||old==HGDI_ERROR){old=nullptr;return false;}
        width=w;height=h;return true;
    }
    Layout* layout(OverlayElement const& e,std::wstring const& text){
        const LONG w=std::max(e.bounds.right,e.layoutRight)-e.bounds.left,h=e.bounds.bottom-e.bounds.top;
        if(w<2||h<2)return nullptr;
        auto& entry=layouts[e.id];
        if(entry.layout&&entry.text==text&&entry.font16==e.font16&&entry.width==w&&entry.height==h)
            return &entry;
        entry={text,e.font16,w,h,{},0,0};
        float size=std::max(4.f,e.font16/16.f);
        const bool multiline=e.original.find_first_of(L"\r\n")!=std::wstring::npos;
        // Fit ink, not the font's line-height box. A normal line includes
        // ascender/descender/leading that need not occupy any painted pixels.
        for(int attempt=0;attempt<10;++attempt){
            ComPtr<IDWriteTextFormat> format;
            if(FAILED(fonts->CreateTextFormat(L"Segoe UI",nullptr,DWRITE_FONT_WEIGHT_MEDIUM,
                DWRITE_FONT_STYLE_NORMAL,DWRITE_FONT_STRETCH_NORMAL,size,L"en-us",&format)))return nullptr;
            format->SetWordWrapping(multiline?DWRITE_WORD_WRAPPING_WRAP:DWRITE_WORD_WRAPPING_NO_WRAP);
            format->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
            ComPtr<IDWriteTextLayout> result;
            const float lw=multiline?float(w):8192.f,lh=2048.f;
            if(FAILED(fonts->CreateTextLayout(text.data(),static_cast<UINT32>(text.size()),format.Get(),lw,lh,&result)))return nullptr;
            DWRITE_TEXT_METRICS metrics{};DWRITE_OVERHANG_METRICS over{};
            if(FAILED(result->GetMetrics(&metrics))||FAILED(result->GetOverhangMetrics(&over)))return nullptr;
            const float inkW=lw+over.left+over.right,inkH=lh+over.top+over.bottom;
            if(!std::isfinite(inkW)||!std::isfinite(inkH)||inkW<=0||inkH<=0)return nullptr;
            if(inkW<=w+0.5f&&inkH<=h+0.5f){
                entry.offsetX=over.left+std::min(1.f,std::max(0.f,(w-inkW)/2.f));
                entry.offsetY=over.top+std::max(0.f,(h-inkH)/2.f);
                entry.layout=result;return &entry;
            }
            const float ratio=std::min(float(w)/inkW,float(h)/inkH);
            const float next=size*std::clamp(ratio*.99f,.5f,.97f);
            if(next<4.f)break;
            size=next;
        }
        return nullptr; // retain original if the translation cannot fit
    }
public:
    ~Graphics(){releaseFrame();}
    bool init(bool software){
        releaseFrame();layouts.clear();device.Reset();immediate.Reset();canvas.Reset();fonts.Reset();
        HRESULT hr=D3D11CreateDevice(nullptr,software?D3D_DRIVER_TYPE_WARP:D3D_DRIVER_TYPE_HARDWARE,
            nullptr,D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,&device,nullptr,&immediate);
        if(FAILED(hr))return false;
        ComPtr<IDXGIDevice> dxgi;ComPtr<ID2D1Factory1> factory;ComPtr<ID2D1Device> d2d;
        D2D1_FACTORY_OPTIONS opts{};
        return SUCCEEDED(device.As(&dxgi))&&SUCCEEDED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED,
            __uuidof(ID2D1Factory1),&opts,reinterpret_cast<void**>(factory.GetAddressOf())))&&
            SUCCEEDED(factory->CreateDevice(dxgi.Get(),&d2d))&&
            SUCCEEDED(d2d->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE,&canvas))&&
            SUCCEEDED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED,__uuidof(IDWriteFactory),
                reinterpret_cast<IUnknown**>(fonts.GetAddressOf())));
    }
    // Return false for a device/presentation failure, true for a successfully
    // committed transparent or populated frame.
    bool draw(HWND window,OverlayScene const& scene,std::unordered_map<uint64_t,std::wstring> const& translations,
              bool probe,DrawReport& report){
        report={};
        auto fail=[&](const char* stage,unsigned long error=0){
            report.failure=stage;report.error=error;return false;
        };
        const RECT r=scene.sourceBounds;
        const LONG w=r.right-r.left,h=r.bottom-r.top;
        if(w<=0||h<=0||!resize(static_cast<UINT>(w),static_cast<UINT>(h)))return fail("frame-target");
        for(auto it=layouts.begin();it!=layouts.end();){
            if(std::none_of(scene.elements.begin(),scene.elements.end(),[&](auto const& e){return e.id==it->first;}))
                it=layouts.erase(it);else ++it;
        }
        canvas->BeginDraw();canvas->Clear(D2D1::ColorF(0,0.f));
        for(auto const& e:scene.elements){
            auto found=translations.find(e.id);if(found==translations.end()||found->second.empty())continue;
            ++report.translated;
            auto* text=layout(e,found->second);if(!text){++report.layoutRejected;continue;}
            RECT clip{};if(!IntersectRect(&clip,&e.bounds,&r)||!EqualRect(&clip,&e.bounds)){++report.geometryRejected;continue;}
            D2D1_RECT_F box=D2D1::RectF(float(e.bounds.left-r.left),float(e.bounds.top-r.top),
                float(e.bounds.right-r.left),float(e.bounds.bottom-r.top));
            ComPtr<ID2D1SolidColorBrush> fg,bg;
            if(FAILED(canvas->CreateSolidColorBrush(rgba(e.foreground),&fg))||
                FAILED(canvas->CreateSolidColorBrush(rgba(e.background),&bg)))continue;
            D2D1_RECT_F layoutBox=box;
            layoutBox.right=float(std::min(r.right,std::max(e.bounds.right,e.layoutRight))-r.left);
            canvas->PushAxisAlignedClip(layoutBox,D2D1_ANTIALIAS_MODE_ALIASED);
            canvas->FillRectangle(box,bg.Get());
            canvas->DrawTextLayout(D2D1::Point2F(box.left+text->offsetX,box.top+text->offsetY),
                text->layout.Get(),fg.Get(),D2D1_DRAW_TEXT_OPTIONS_NONE);
            canvas->PopAxisAlignedClip();++report.drawn;
        }
        if(probe&&w>=80&&h>=30){
            ComPtr<ID2D1SolidColorBrush> brush;
            if(SUCCEEDED(canvas->CreateSolidColorBrush(D2D1::ColorF(0.05f,0.8f,0.35f,1.f),&brush))){
                const auto rect=D2D1::RectF(8.f,8.f,std::min(170.f,float(w)-8.f),28.f);
                canvas->FillRectangle(rect,brush.Get());report.probe=true;
                ComPtr<ID2D1SolidColorBrush> dark;ComPtr<IDWriteTextFormat> format;
                ComPtr<IDWriteTextLayout> label;
                constexpr wchar_t msg[]=L"ROOTS OVERLAY OK";
                if(SUCCEEDED(canvas->CreateSolidColorBrush(D2D1::ColorF(0.02f,0.08f,0.03f,1.f),&dark))&&
                   SUCCEEDED(fonts->CreateTextFormat(L"Segoe UI",nullptr,DWRITE_FONT_WEIGHT_BOLD,
                    DWRITE_FONT_STYLE_NORMAL,DWRITE_FONT_STRETCH_NORMAL,11.f,L"en-us",&format))&&
                   SUCCEEDED(fonts->CreateTextLayout(msg,static_cast<UINT32>((sizeof(msg)/sizeof(msg[0]))-1),format.Get(),
                    rect.right-rect.left,20.f,&label)))
                    canvas->DrawTextLayout(D2D1::Point2F(12.f,10.f),label.Get(),dark.Get());
            }
        }
        HRESULT ended=canvas->EndDraw();
        if(FAILED(ended))return fail("end-draw",static_cast<unsigned long>(ended));
        if(!report.drawn&&!report.probe)return true;
        immediate->CopyResource(staging.Get(),texture.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        HRESULT mappedResult=immediate->Map(staging.Get(),0,D3D11_MAP_READ,0,&mapped);
        if(FAILED(mappedResult))return fail("readback",static_cast<unsigned long>(mappedResult));
        for(UINT y=0;y<height;++y){
            auto* source=static_cast<uint8_t*>(mapped.pData)+size_t(y)*mapped.RowPitch;
            std::memcpy(static_cast<uint8_t*>(pixels)+size_t(y)*width*4,source,size_t(width)*4);
            if(!report.alpha)for(UINT x=0;x<width;++x)if(source[size_t(x)*4+3]){
                report.alpha=true;break;
            }
        }
        immediate->Unmap(staging.Get(),0);
        if(!report.alpha)return fail("transparent-frame");
        if(!sourceValid(scene)){report.failure="source-changed";return true;}
        POINT dest{r.left,r.top},src{};SIZE extent{w,h};BLENDFUNCTION blend{AC_SRC_OVER,0,255,AC_SRC_ALPHA};
        if(!UpdateLayeredWindow(window,nullptr,&dest,&extent,dc,&src,0,&blend,ULW_ALPHA))
            return fail("layered-window",GetLastError());
        report.presented=true;return true;
    }
};
}

struct RetainedOverlay::Impl {
    std::mutex mutex;
    OverlayScene scene;
    std::unordered_map<uint64_t,std::wstring> translations;
    uint64_t revision=1, observation=0;
    Clock::time_point refreshed{};
    bool stopping=false,software=false,probe=false;
    HANDLE wake=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    std::thread render;
    explicit Impl(bool sw,bool test):software(sw),probe(test){
        if(wake)render=std::thread([this]{run();});
    }
    ~Impl(){
        {std::lock_guard lock(mutex);stopping=true;}
        if(wake)SetEvent(wake);
        if(render.joinable())render.join();
        if(wake)CloseHandle(wake);
    }
    void run(){
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        WNDCLASSW wc{};wc.lpfnWndProc=overlayWindow;wc.hInstance=GetModuleHandleW(nullptr);
        wc.lpszClassName=L"RootsRetainedOverlay";
        if(!RegisterClassW(&wc)&&GetLastError()!=ERROR_CLASS_ALREADY_EXISTS)return;
        HWND window=CreateWindowExW(WS_EX_LAYERED|WS_EX_TRANSPARENT|WS_EX_NOACTIVATE|WS_EX_TOOLWINDOW|WS_EX_TOPMOST,
            wc.lpszClassName,L"Roots visual translation",WS_POPUP,0,0,1,1,nullptr,nullptr,wc.hInstance,nullptr);
        if(!window){std::cerr<<"Surface: overlay window creation failed Win32="<<GetLastError()<<"\n";return;}
        if(!SetWindowDisplayAffinity(window,WDA_EXCLUDEFROMCAPTURE))
            std::cerr<<"Surface: overlay capture-exclusion unavailable Win32="<<GetLastError()<<"\n";
        Graphics graphics;
        bool warp=software;
        if(!graphics.init(warp)){
            warp=true;if(!graphics.init(true)){std::cerr<<"Surface: overlay GPU and WARP initialization failed\n";DestroyWindow(window);return;}
        }
        std::cerr<<"Surface: overlay renderer "<<(warp?"WARP software":"Direct2D hardware")<<"\n";
        uint64_t rendered=0,rejectedObservation=0,frames=0;
        bool visible=false;
        auto lastReport=Clock::time_point{},lastRaise=Clock::time_point{};
        DWORD reportedPid=0;
        std::string reportedState;
        auto report=[&](DWORD pid,const DrawReport& d,const char* state){
            auto now=Clock::now();
            if(pid==reportedPid&&reportedState==state&&now-lastReport<std::chrono::seconds(2))return;
            lastReport=now;reportedPid=pid;reportedState=state;
            std::ostringstream line;
            line<<"Surface: overlay frame pid "<<pid<<"; "<<state<<"; replies "<<d.translated
                <<"; painted "<<d.drawn<<"; layout rejected "<<d.layoutRejected<<"; geometry rejected "<<d.geometryRejected
                <<"; probe "<<(d.probe?1:0)<<"; alpha "<<(d.alpha?1:0)<<"; committed "<<frames
                <<"; visible "<<(IsWindowVisible(window)?1:0);
            if(d.error)line<<"; error "<<d.error;
            std::cerr<<line.str()<<'\n';
        };
        while(true){
            // Retain the last dirty frame. The independent loop only checks
            // source lifetime and topmost ordering between commits.
            MsgWaitForMultipleObjectsEx(1,&wake,visible?33:100,QS_ALLINPUT,MWMO_INPUTAVAILABLE);
            MSG message{};while(PeekMessageW(&message,nullptr,0,0,PM_REMOVE)){TranslateMessage(&message);DispatchMessageW(&message);}
            OverlayScene next;
            std::unordered_map<uint64_t,std::wstring> text;
            uint64_t version=0,seen=0;Clock::time_point latest;
            {
                std::lock_guard lock(mutex);if(stopping)break;
                version=revision;seen=observation;latest=refreshed;
                next.source=scene.source;next.pid=scene.pid;next.sourceBounds=scene.sourceBounds;
                if(version!=rendered){next.elements=scene.elements;text=translations;}
            }
            bool valid=seen!=rejectedObservation&&sourceValid(next)&&Clock::now()-latest<std::chrono::seconds(8);
            if(!valid){
                if(visible){ShowWindow(window,SW_HIDE);visible=false;report(next.pid,{},"hidden-source-invalid-or-expired");}
                rejectedObservation=seen;rendered=0;continue;
            }
            if(version==rendered){
                if(visible&&Clock::now()-lastRaise>=std::chrono::milliseconds(250)){
                    lastRaise=Clock::now();
                    if((!IsWindowVisible(window)||!aboveSource(window,next.source))&&!showAbove(window,next.source)){
                        ShowWindow(window,SW_HIDE);visible=false;rendered=0;
                        report(next.pid,{},"topmost-reassert-failed");
                    }
                }
                continue;
            }
            if(text.empty()&&!probe){
                if(visible)ShowWindow(window,SW_HIDE);
                visible=false;rendered=version;report(next.pid,{},"awaiting-translations");continue;
            }
            DrawReport d;
            if(!graphics.draw(window,next,text,probe,d)){
                ShowWindow(window,SW_HIDE);visible=false;rendered=0;
                report(next.pid,d,d.failure);
                if(!warp){warp=true;if(graphics.init(true))continue;}
                rejectedObservation=seen;continue;
            }
            if(d.presented&&sourceValid(next)){
                if(!visible||!IsWindowVisible(window)||!aboveSource(window,next.source)){
                    visible=showAbove(window,next.source);
                    lastRaise=Clock::now();
                    if(!visible){d.error=GetLastError();report(next.pid,d,"show-topmost-failed");rendered=0;rejectedObservation=seen;continue;}
                }
                if(visible){++frames;report(next.pid,d,"presented");}
            }else{
                if(visible)ShowWindow(window,SW_HIDE);visible=false;
                report(next.pid,d,d.drawn||d.probe?d.failure:"no-fitting-glyphs");
            }
            rendered=version;
        }
        ShowWindow(window,SW_HIDE);DestroyWindow(window);
    }
};
RetainedOverlay::RetainedOverlay(bool software,bool probe):impl(std::make_unique<Impl>(software,probe)){}
RetainedOverlay::~RetainedOverlay()=default;
void RetainedOverlay::publish(OverlayScene next){
    std::lock_guard lock(impl->mutex);
    bool same=next.source==impl->scene.source&&next.pid==impl->scene.pid&&
        EqualRect(&next.sourceBounds,&impl->scene.sourceBounds)&&next.elements.size()==impl->scene.elements.size();
    if(same)for(size_t i=0;i<next.elements.size();++i)
        if(next.elements[i].id!=impl->scene.elements[i].id||!next.elements[i].same(impl->scene.elements[i])){same=false;break;}
    ++impl->observation;impl->refreshed=Clock::now();
    if(!same){
        for(auto it=impl->translations.begin();it!=impl->translations.end();){
            if(std::none_of(next.elements.begin(),next.elements.end(),[&](auto const& e){return e.id==it->first;}))
                it=impl->translations.erase(it);else ++it;
        }
        impl->scene=std::move(next);++impl->revision;
    }
    if(impl->wake)SetEvent(impl->wake);
}
void RetainedOverlay::translate(uint64_t id,std::wstring text){
    if(text.empty()||text.size()>8192||text.find(L'\0')!=std::wstring::npos)return;
    std::lock_guard lock(impl->mutex);
    if(std::none_of(impl->scene.elements.begin(),impl->scene.elements.end(),[&](auto const& e){return e.id==id;}))return;
    auto it=impl->translations.find(id);
    if(it!=impl->translations.end()&&it->second==text)return;
    impl->translations[id]=std::move(text);++impl->revision;
    if(impl->wake)SetEvent(impl->wake);
}
void RetainedOverlay::clear(){publish({});}
