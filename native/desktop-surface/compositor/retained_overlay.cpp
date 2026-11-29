// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#include "retained_overlay.h"
#include "translation_content_cache.h"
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
#include <unordered_set>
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
    bool probe=false,debug=false,alpha=false,presented=false;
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
    float offsetX{},offsetY{},inkWidth{},inkHeight{};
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
                entry.inkWidth=inkW;entry.inkHeight=inkH;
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
    void debugDraw(OverlayScene const& scene,roots::surface::DebugSnapshot const& d,
            std::unordered_map<uint64_t,std::wstring> const& translations,
            std::unordered_set<uint64_t> const& originals,
            std::unordered_set<uint64_t> const& painted,DrawReport& report){
        const RECT r=scene.sourceBounds;const float w=float(r.right-r.left),h=float(r.bottom-r.top);
        if(w<8||h<8)return;
        ComPtr<ID2D1SolidColorBrush> brush;
        if(FAILED(canvas->CreateSolidColorBrush(D2D1::ColorF(0xffffff),&brush)))return;
        ComPtr<IDWriteTextFormat> format;
        if(FAILED(fonts->CreateTextFormat(L"Segoe UI",nullptr,DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,DWRITE_FONT_STRETCH_NORMAL,12.f,L"en-us",&format)))return;
        format->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
        auto color=[&](uint32_t argb){brush->SetColor(rgba(argb));};
        auto label=[&](std::wstring const& text,float x,float y,float maxWidth,uint32_t argb){
            if(maxWidth<=0||y>=h)return;
            color(argb);
            canvas->DrawText(text.c_str(),static_cast<UINT32>(text.size()),format.Get(),
                D2D1::RectF(x,y,std::min(w,x+maxWidth),std::min(h,y+18.f)),brush.Get(),D2D1_DRAW_TEXT_OPTIONS_CLIP);
        };
        auto outline=[&](RECT bounds,uint32_t argb,std::wstring const& text,bool detection){
            RECT clip{};
            if(!IntersectRect(&clip,&bounds,&r))return;
            D2D1_RECT_F b=D2D1::RectF(float(clip.left-r.left),float(clip.top-r.top),float(clip.right-r.left),float(clip.bottom-r.top));
            // Keep detector brackets slightly outside the live element
            // outline so coincident geometry is still distinguishable.
            if(detection){b.left=std::max(0.f,b.left-3);b.top=std::max(0.f,b.top-3);
                b.right=std::min(w,b.right+3);b.bottom=std::min(h,b.bottom+3);}
            // Thin outlines leave source pixels and replacement text readable.
            color(0xe0182028);canvas->DrawRectangle(b,brush.Get(),3.f);
            color(argb);
            if(detection){
                // Corner brackets for the retained detector snapshot. The
                // continuous outline belongs to current tracked/rendered text.
                float dx=std::min(9.f,(b.right-b.left)/2),dy=std::min(9.f,(b.bottom-b.top)/2);
                for(float x:{b.left,b.right})for(float y:{b.top,b.bottom}){
                    canvas->DrawLine(D2D1::Point2F(x,y),D2D1::Point2F(x==b.left?x+dx:x-dx,y),brush.Get(),2.f);
                    canvas->DrawLine(D2D1::Point2F(x,y),D2D1::Point2F(x,y==b.top?y+dy:y-dy),brush.Get(),2.f);
                }
            }else canvas->DrawRectangle(b,brush.Get(),1.4f);
            float y=b.top>=15?b.top-15:b.top;
            float x=std::max(0.f,b.left);
            float tw=std::min(w-x,std::max(28.f,float(text.size())*7.f+6.f));
            color(0xe0182028);canvas->FillRectangle(D2D1::RectF(x,y,x+tw,std::min(h,y+15.f)),brush.Get());
            label(text,x+2,y,tw-2,argb);
        };
        constexpr uint32_t cyan=0xff4ed9ff,amber=0xffffc65b,green=0xff66ee9c,violet=0xffcc9aff,gray=0xffa6b3c1;
        if(d.epoch==scene.debugEpoch&&!IsRectEmpty(&scene.captureBounds)){
            for(auto const& box:d.found){
                RECT b=box.bounds;OffsetRect(&b,scene.captureBounds.left,scene.captureBounds.top);
                outline(b,d.fallback?gray:cyan,(d.fallback?L"O":L"D")+std::to_wstring(box.id),true);
            }
        }
        // Use the real render list, not a guess derived from the detector.
        std::unordered_set<uint64_t> eligible;
        for(auto const& e:scene.elements){
            eligible.insert(e.id);
            bool hasReply=translations.contains(e.id),didDraw=painted.contains(e.id);
            outline(e.bounds,didDraw?green:hasReply?violet:originals.contains(e.id)?gray:amber,L"E"+std::to_wstring(e.id),false);
        }
        for(auto const& t:scene.tracks)if(!eligible.contains(t.id))
            outline(t.bounds,violet,L"T"+std::to_wstring(t.id),false);
        std::wstring phase;
        using roots::surface::DebugPhase;
        switch(d.phase){
            case DebugPhase::detecting:phase=L"DETECTING";break;
            case DebugPhase::recognizing:phase=L"RECOGNIZING "+std::to_wstring(d.crops)+L"/"+std::to_wstring(d.total);break;
            case DebugPhase::fullOcr:phase=L"FULL OCR / RECOVERY";break;
            case DebugPhase::failed:phase=L"DISCOVERY FAILED";break;
            default:phase=d.cropActive||d.cropQueued?L"RECOGNIZING (PARALLEL)":d.queued?L"QUEUED":d.settling?L"SETTLING":d.result?L"TRACKING":L"WAITING FOR FRAME";break;
        }
        uint32_t status=d.phase==DebugPhase::failed?0xffff7777:d.phase==DebugPhase::detecting?cyan:
            (d.active||d.queued||d.settling)?amber:green;
        std::wstring first=L"Roots debug | "+phase;
        if(d.active)first+=L" #"+std::to_wstring(d.active);
        if(d.result&&GetTickCount64()-d.resultTick<600){first+=L" | BOXES UPDATED";if(d.phase!=DebugPhase::failed)status=cyan;}
        if(d.queued)first+=L" | queued #"+std::to_wstring(d.queued);
        first+=L" | OCR "+std::to_wstring(d.cropActive)+L" active / "+std::to_wstring(d.cropQueued)+L" queued";
        std::wstring second=L"Last boxes #"+std::to_wstring(d.result)+L": "+std::to_wstring(d.found.size())+
            (d.fallback?L" OCR":L" detector")+L" | "+std::to_wstring(d.detectorMs)+L" ms | live "+std::to_wstring(scene.elements.size())+
            L" | drawn "+std::to_wstring(report.drawn);
        std::wstring third=(d.gpu?L"GPU activity ":L"CPU activity ")+std::to_wstring(d.motion)+L"/576";
        if(d.settling)third+=L" | stable "+std::to_wstring(d.stableMs)+L"/180 ms";
        if(d.queued&&!d.queuedReason.empty())third+=L" | "+d.queuedReason;
        else if(!d.reason.empty())third+=L" | "+d.reason;
        if(!scene.captureStatus.empty())third+=L" | "+scene.captureStatus;
        const float panel=std::min(640.f,w-4),ph=std::min(h-2,76.f);
        color(0xe0182028);canvas->FillRectangle(D2D1::RectF(2,2,2+panel,2+ph),brush.Get());
        color(status);canvas->FillRectangle(D2D1::RectF(2,2,5,2+ph),brush.Get());
        label(first,9,4,panel-10,status);
        label(second,9,21,panel-10,0xffeef5fa);
        label(third,9,38,panel-10,gray);
        label(L"D cyan: last detect   O gray: fallback   E amber: pending   green: drawn   gray: original   violet: not drawn",9,55,panel-10,0xffeef5fa);
        report.debug=true;
    }
    // Return false for a device/presentation failure, true for a successfully
    // committed transparent or populated frame.
    bool draw(HWND window,OverlayScene const& scene,std::unordered_map<uint64_t,std::wstring> const& translations,
              bool probe,roots::surface::DebugSnapshot const& debug,std::unordered_set<uint64_t> const& originals,DrawReport& report){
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
        std::unordered_set<uint64_t> painted;
        canvas->BeginDraw();canvas->Clear(D2D1::ColorF(0,0.f));
        for(auto const& e:scene.elements){
            auto found=translations.find(e.id);if(found==translations.end()||found->second.empty())continue;
            ++report.translated;
            RECT clip{};if(!IntersectRect(&clip,&e.bounds,&r)||!EqualRect(&clip,&e.bounds)){++report.geometryRejected;continue;}
            // The translucent backing denotes a failed uniform-background
            // sample. For a large logo/title, preserve the original artwork:
            // fit a small readable caption inside the verified region instead
            // of obscuring the entire region with a colored rectangle.
            const bool titleCaption=(e.background>>24)!=255&&e.bounds.bottom-e.bounds.top>=64;
            OverlayElement presentation=e;
            if(titleCaption){
                const LONG height=std::clamp<LONG>((e.bounds.bottom-e.bounds.top)/4,22,48);
                presentation.bounds.top=e.bounds.bottom-height;
                presentation.layoutRight=e.bounds.right;
                presentation.font16=std::min<uint16_t>(e.font16,static_cast<uint16_t>(32*16));
                presentation.foreground=0xfff9f5e9u;
                presentation.background=0xb0182028u;
            }
            auto* text=layout(presentation,found->second);if(!text){++report.layoutRejected;continue;}
            D2D1_RECT_F box=D2D1::RectF(float(presentation.bounds.left-r.left),float(presentation.bounds.top-r.top),
                float(presentation.bounds.right-r.left),float(presentation.bounds.bottom-r.top));
            ComPtr<ID2D1SolidColorBrush> fg,bg;
            if(FAILED(canvas->CreateSolidColorBrush(rgba(presentation.foreground),&fg))||
                FAILED(canvas->CreateSolidColorBrush(rgba(presentation.background),&bg)))continue;
            D2D1_RECT_F layoutBox=box;
            layoutBox.right=float(std::min(r.right,std::max(presentation.bounds.right,presentation.layoutRight))-r.left);
            canvas->PushAxisAlignedClip(layoutBox,D2D1_ANTIALIAS_MODE_ALIASED);
            float shift=0;
            if(titleCaption){
                const float center=std::max(0.f,(box.right-box.left-text->inkWidth)/2.f);
                shift=center-std::min(1.f,center);
                const float pad=4.f;
                const auto back=D2D1::RectF(std::max(box.left,box.left+center-pad),box.top,
                    std::min(box.right,box.left+center+text->inkWidth+pad),box.bottom);
                canvas->FillRoundedRectangle(D2D1::RoundedRect(back,3.f,3.f),bg.Get());
            }else canvas->FillRectangle(box,bg.Get());
            canvas->DrawTextLayout(D2D1::Point2F(box.left+text->offsetX+shift,box.top+text->offsetY),
                text->layout.Get(),fg.Get(),D2D1_DRAW_TEXT_OPTIONS_NONE);
            canvas->PopAxisAlignedClip();++report.drawn;
            if(scene.debug)painted.insert(e.id);
        }
        if(scene.debug)debugDraw(scene,debug,translations,originals,painted,report);
        if(probe&&!scene.debug&&w>=80&&h>=30){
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
        if(!report.drawn&&!report.probe&&!report.debug)return true;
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
    std::unordered_set<uint64_t> originals;
    roots::surface::TranslationContentCache content;
    uint64_t cacheRebinds=0;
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
    // Caller holds mutex. Only bind content to presently admitted elements.
    // A cache entry cannot create geometry, revive an invalid track, or paint
    // over unrelated text. A new element gets its current style and bounds.
    bool bindResult(OverlayElement const& e,std::wstring const& value){
        if(value.empty()){
            bool changed=translations.erase(e.id)!=0;
            return originals.insert(e.id).second||changed;
        }
        auto it=translations.find(e.id);
        bool changed=it==translations.end()||it->second!=value;
        originals.erase(e.id);
        if(changed)translations[e.id]=value;
        return changed;
    }
    void rememberLocked(std::wstring const& source,std::wstring const& replacement){
        content.put(source,replacement);
        bool changed=false;
        for(auto const& e:scene.elements)if(e.original==source)
            changed=bindResult(e,replacement)||changed;
        if(changed){++revision;if(wake)SetEvent(wake);}
    }
    void run(){
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        WNDCLASSW wc{};wc.lpfnWndProc=overlayWindow;wc.hInstance=GetModuleHandleW(nullptr);
        wc.lpszClassName=L"RootsRetainedOverlay";
        if(!RegisterClassW(&wc)&&GetLastError()!=ERROR_CLASS_ALREADY_EXISTS)return;
        HWND window=CreateWindowExW(WS_EX_LAYERED|WS_EX_TRANSPARENT|WS_EX_NOACTIVATE|WS_EX_TOOLWINDOW|WS_EX_TOPMOST,
            wc.lpszClassName,L"Roots visual translation",WS_POPUP,0,0,1,1,nullptr,nullptr,wc.hInstance,nullptr);
        if(!window){std::cerr<<"Surface: overlay window creation failed Win32="<<GetLastError()<<"\n";return;}
        // Never hide Roots' own overlay from display capture. WGC still
        // reads the separate original source HWND and respects its affinity.
        if(!SetWindowDisplayAffinity(window,WDA_NONE))
            std::cerr<<"Surface: overlay capture affinity unavailable Win32="<<GetLastError()<<"\n";
        else std::cerr<<"Surface: overlay capture enabled (recordable)\n";
        Graphics graphics;
        bool warp=software;
        if(!graphics.init(warp)){
            warp=true;if(!graphics.init(true)){std::cerr<<"Surface: overlay GPU and WARP initialization failed\n";DestroyWindow(window);return;}
        }
        std::cerr<<"Surface: overlay renderer "<<(warp?"WARP software":"Direct2D hardware")<<"\n";
        uint64_t rendered=0,rejectedObservation=0,frames=0;
        roots::surface::DebugSnapshot debug;
        std::shared_ptr<roots::surface::DebugFeed> priorFeed;
        uint64_t priorEpoch=0;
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
            {
                std::lock_guard lock(mutex);
                line<<"; text cache "<<content.size()<<"; cache rebinds "<<cacheRebinds;
            }
            std::cerr<<line.str()<<'\n';
        };
        while(true){
            // Retain the last dirty frame. The independent loop only checks
            // source lifetime and topmost ordering between commits.
            MsgWaitForMultipleObjectsEx(1,&wake,visible?33:100,QS_ALLINPUT,MWMO_INPUTAVAILABLE);
            MSG message{};while(PeekMessageW(&message,nullptr,0,0,PM_REMOVE)){TranslateMessage(&message);DispatchMessageW(&message);}
            OverlayScene next;
            std::unordered_map<uint64_t,std::wstring> text;
            std::unordered_set<uint64_t> originalIds;
            uint64_t version=0,seen=0;Clock::time_point latest;
            {
                std::lock_guard lock(mutex);if(stopping)break;
                version=revision;seen=observation;latest=refreshed;
                next.source=scene.source;next.pid=scene.pid;next.sourceBounds=scene.sourceBounds;
                next.debug=scene.debug;next.feed=scene.feed;next.debugEpoch=scene.debugEpoch;
                if(version!=rendered){next=scene;text=translations;originalIds=originals;}
            }
            bool valid=seen!=rejectedObservation&&sourceValid(next)&&Clock::now()-latest<std::chrono::seconds(8);
            if(!valid){
                if(visible){ShowWindow(window,SW_HIDE);visible=false;report(next.pid,{},"hidden-source-invalid-or-expired");}
                rejectedObservation=seen;rendered=0;continue;
            }
            bool debugChanged=false;
            if(next.feed!=priorFeed||next.debugEpoch!=priorEpoch){debug={};priorFeed=next.feed;priorEpoch=next.debugEpoch;debugChanged=true;}
            if(next.debug&&next.feed)debugChanged=next.feed->readIfChanged(next.debugEpoch,debug.revision,debug)||debugChanged;
            if(debugChanged&&version==rendered){
                std::lock_guard lock(mutex);
                // The worker mailbox may advance even while the acquisition
                // loop is blocked in UIA. Use the latest matching scene.
                if(scene.source!=next.source||scene.debugEpoch!=next.debugEpoch||scene.feed!=next.feed)continue;
                next=scene;text=translations;originalIds=originals;version=revision;
            }
            if(version==rendered&&!debugChanged){
                if(visible&&Clock::now()-lastRaise>=std::chrono::milliseconds(250)){
                    lastRaise=Clock::now();
                    if((!IsWindowVisible(window)||!aboveSource(window,next.source))&&!showAbove(window,next.source)){
                        ShowWindow(window,SW_HIDE);visible=false;rendered=0;
                        report(next.pid,{},"topmost-reassert-failed");
                    }
                }
                continue;
            }
            if(text.empty()&&!probe&&!next.debug){
                if(visible)ShowWindow(window,SW_HIDE);
                visible=false;rendered=version;report(next.pid,{},"awaiting-translations");continue;
            }
            DrawReport d;
            if(!graphics.draw(window,next,text,probe,debug,originalIds,d)){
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
                report(next.pid,d,d.drawn||d.probe||d.debug?d.failure:"no-fitting-glyphs");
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
        EqualRect(&next.sourceBounds,&impl->scene.sourceBounds)&&next.elements.size()==impl->scene.elements.size()&&
        next.debug==impl->scene.debug&&next.feed==impl->scene.feed&&next.debugEpoch==impl->scene.debugEpoch&&
        EqualRect(&next.captureBounds,&impl->scene.captureBounds)&&next.tracks==impl->scene.tracks&&next.captureStatus==impl->scene.captureStatus;
    if(same)for(size_t i=0;i<next.elements.size();++i)
        if(next.elements[i].id!=impl->scene.elements[i].id||!next.elements[i].same(impl->scene.elements[i])){same=false;break;}
    ++impl->observation;impl->refreshed=Clock::now();
    if(!same){
        // Keep an ID binding only when its exact source text still agrees.
        // Content remains cached even when the corresponding ID disappears.
        std::unordered_map<uint64_t,std::wstring const*> oldSources,newSources;
        for(auto const& e:impl->scene.elements)oldSources.emplace(e.id,&e.original);
        for(auto const& e:next.elements)newSources.emplace(e.id,&e.original);
        auto sameBinding=[&](uint64_t id){
            auto old=oldSources.find(id),now=newSources.find(id);
            return old!=oldSources.end()&&now!=newSources.end()&&*old->second==*now->second;
        };
        std::erase_if(impl->translations,[&](auto const& item){return !sameBinding(item.first);});
        std::erase_if(impl->originals,[&](uint64_t id){return !sameBinding(id);});
        for(auto const& e:next.elements){
            // Hash lookup is independent of ID, appearance and position.
            if(auto value=impl->content.find(e.original)){
                if(impl->bindResult(e,*value))++impl->cacheRebinds;
            }
        }
        impl->scene=std::move(next);++impl->revision;
    }
    if(impl->wake)SetEvent(impl->wake);
}
void RetainedOverlay::translate(uint64_t id,std::wstring text){
    if(text.empty()||text.size()>8192||text.find(L'\0')!=std::wstring::npos)return;
    std::lock_guard lock(impl->mutex);
    auto e=std::find_if(impl->scene.elements.begin(),impl->scene.elements.end(),[&](auto const& e){return e.id==id;});
    if(e!=impl->scene.elements.end())impl->rememberLocked(e->original,text);
}
void RetainedOverlay::original(uint64_t id){
    std::lock_guard lock(impl->mutex);
    auto e=std::find_if(impl->scene.elements.begin(),impl->scene.elements.end(),[&](auto const& e){return e.id==id;});
    if(e!=impl->scene.elements.end()&&!impl->translations.contains(id))impl->rememberLocked(e->original,L"");
}
void RetainedOverlay::remember(std::wstring source,std::wstring replacement){
    if(source.empty()||source.size()>8192||replacement.size()>8192||
       source.find(L'\0')!=std::wstring::npos||replacement.find(L'\0')!=std::wstring::npos)return;
    std::lock_guard lock(impl->mutex);
    impl->rememberLocked(source,replacement);
}
void RetainedOverlay::rememberMany(std::vector<std::pair<std::wstring,std::wstring>> results){
    if(results.empty()||results.size()>256)return;
    for(auto const& [source,replacement]:results)
        if(source.empty()||source.size()>8192||replacement.size()>8192||
           source.find(L'\0')!=std::wstring::npos||replacement.find(L'\0')!=std::wstring::npos)return;
    std::lock_guard lock(impl->mutex);
    for(auto& [source,replacement]:results)impl->content.put(source,std::move(replacement));
    // One traversal, one retained-scene revision and one renderer wake for
    // all newly ready content, rather than repainting every menu item.
    bool changed=false;
    for(auto const& e:impl->scene.elements)
        if(auto value=impl->content.find(e.original))changed=impl->bindResult(e,*value)||changed;
    if(changed){++impl->revision;if(impl->wake)SetEvent(impl->wake);}
}
void RetainedOverlay::clear(){publish({});}
