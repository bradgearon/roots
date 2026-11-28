#include "ocr.h"
#include "ocr_language.h"
#include "tesseract.h"
#include "ocr_pixels.h"
#include "ocr_quality.h"
#include <d3d11.h>
#include <dxgi.h>
#include <dwmapi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Globalization.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Media.Ocr.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace winrt;
using namespace winrt::Windows::Graphics::Capture;
using namespace winrt::Windows::Graphics::DirectX;
using namespace winrt::Windows::Graphics::DirectX::Direct3D11;
using namespace winrt::Windows::Graphics::Imaging;
using namespace winrt::Windows::Media::Ocr;

namespace {
// Documented WinRT byte-access COM interface for IMemoryBufferReference.
// Access a bitmap plane only while the exclusive BitmapBuffer lock is held.
struct __declspec(uuid("5B0D3235-4DBA-4D44-865E-8F1D0E4FD04D")) MemoryBytes : ::IUnknown {
    virtual HRESULT __stdcall GetBuffer(uint8_t** value,uint32_t* capacity)=0;
};
template<class F> void withGray(SoftwareBitmap const& image,BitmapBufferAccessMode access,F&& fn) {
    auto lock=image.LockBuffer(access);
    auto reference=lock.CreateReference();
    auto bytes=reference.as<MemoryBytes>();
    uint8_t* data=nullptr;uint32_t capacity=0;
    check_hresult(bytes->GetBuffer(&data,&capacity));
    const auto plane=lock.GetPlaneDescription(0);
    const int w=image.PixelWidth(),h=image.PixelHeight();
    if(!data||w<=0||h<=0||plane.StartIndex<0||plane.Stride<w||
       plane.Width<w||plane.Height<h||
       static_cast<uint64_t>(plane.StartIndex)+static_cast<uint64_t>(plane.Stride)*(h-1)+w>capacity)
        throw std::runtime_error("Invalid grayscale plane");
    fn(data+plane.StartIndex,w,h,plane.Stride);
}
// Styles are derived only from verified, visible, unmasked text rectangles.
// The source bitmap remains in memory for this reading pass only.
bool fullyOnMonitor(RECT r){
    HMONITOR monitor=MonitorFromRect(&r,MONITOR_DEFAULTTONULL);
    MONITORINFO info{sizeof(info)};RECT clip{};
    return monitor&&GetMonitorInfoW(monitor,&info)&&
        IntersectRect(&clip,&r,&info.rcMonitor)&&EqualRect(&clip,&r);
}
void styles(SoftwareBitmap const& image,std::vector<SurfaceText>& optical,
        std::vector<SurfaceText>* semantic,RECT desktop,std::vector<RECT> const& masks) {
    auto color=SoftwareBitmap::Convert(image,BitmapPixelFormat::Bgra8,BitmapAlphaMode::Ignore);
    {
        auto lock=color.LockBuffer(BitmapBufferAccessMode::Read);
        auto reference=lock.CreateReference();auto bytes=reference.as<MemoryBytes>();
        uint8_t* data=nullptr;uint32_t capacity=0;check_hresult(bytes->GetBuffer(&data,&capacity));
        const auto p=lock.GetPlaneDescription(0);
        int w=color.PixelWidth(),h=color.PixelHeight();
        if(!data||w<=0||h<=0||p.StartIndex<0||p.Stride<w*4||
           static_cast<uint64_t>(p.StartIndex)+static_cast<uint64_t>(p.Stride)*(h-1)+uint64_t(w)*4>capacity)
            throw std::runtime_error("Invalid color plane");
        auto sample=[&](SurfaceText& row,bool screen){
            RECT box=row.bounds,shown=box;
            if(screen)OffsetRect(&box,-desktop.left,-desktop.top);
            else OffsetRect(&shown,desktop.left,desktop.top);
            if(!fullyOnMonitor(shown))return;
            auto blocked=[&](RECT const& r){
                for(auto const& mask:masks){RECT hit{};if(IntersectRect(&hit,&mask,&r))return true;}
                return false;
            };
            if(blocked(box))return;
            RECT expanded=box;
            const int ring=std::clamp<int>((box.bottom-box.top)/8,2,4);
            InflateRect(&expanded,ring,ring);
            RECT ringScreen=expanded;OffsetRect(&ringScreen,desktop.left,desktop.top);
            const bool safeRing=expanded.left>=0&&expanded.top>=0&&expanded.right<=w&&expanded.bottom<=h&&
                fullyOnMonitor(ringScreen)&&!blocked(expanded);
            row.style=roots::surface::sampleStyle(data+p.StartIndex,w,h,p.Stride,
                box.left,box.top,box.right,box.bottom,row.text,safeRing?ring:0);
            if(!row.style.valid&&safeRing)
                row.style=roots::surface::sampleStyle(data+p.StartIndex,w,h,p.Stride,
                    box.left,box.top,box.right,box.bottom,row.text);
            if(row.style.valid){
                // Find unused, near-uniform pixels to the right of the ink.
                // This is only layout space; the compositor still masks the
                // original glyph rectangle, not the full expanded width.
                auto& st=row.style;
                const int start=st.inkRight;
                int limit=std::min(w,start+std::min(180,std::max(12,(st.inkRight-st.inkLeft)*3/4)));
                auto fence=[&](RECT r){
                    if(r.bottom>st.inkTop&&r.top<st.inkBottom&&r.left>=start)
                        limit=std::min(limit,std::max(start,int(r.left)-2));
                    else if(r.bottom>st.inkTop&&r.top<st.inkBottom&&r.left<start&&r.right>start)
                        limit=start;
                };
                for(auto const& mask:masks)fence(mask);
                auto neighbors=[&](std::vector<SurfaceText> const& rows,bool desktopSpace){
                    for(auto const& other:rows){
                        if(&other==&row)continue;
                        RECT r=other.bounds;
                        if(desktopSpace)OffsetRect(&r,-desktop.left,-desktop.top);
                        RECT intersection{};
                        // Duplicate semantic/optical observations of this
                        // same label are not separate neighboring controls.
                        if(IntersectRect(&intersection,&box,&r)){
                            const auto area=[](RECT const& q){return double(q.right-q.left)*(q.bottom-q.top);};
                            const double smaller=std::min(area(box),area(r));
                            if(smaller>0&&area(intersection)/smaller>=0.7&&other.text==row.text)continue;
                        }
                        fence(r);
                    }
                };
                neighbors(optical,false);
                if(semantic)neighbors(*semantic,true);
                RECT spare{start,st.inkTop,limit,st.inkBottom};
                RECT spareScreen=spare;OffsetRect(&spareScreen,desktop.left,desktop.top);
                if(limit>start&&fullyOnMonitor(spareScreen)&&!blocked(spare)){
                    const int br=(st.background>>16)&255,bg=(st.background>>8)&255,bb=st.background&255;
                    for(int x=start;x<limit;++x){
                        unsigned matching=0,tested=0;bool obstacle=false;
                        for(int y=st.inkTop;y<st.inkBottom;++y){
                            const auto* px=data+p.StartIndex+size_t(y)*p.Stride+size_t(x)*4;
                            int delta=std::abs(int(px[2])-br)+std::abs(int(px[1])-bg)+std::abs(int(px[0])-bb);
                            ++tested;if(delta<=54)++matching;
                            if(delta>100){obstacle=true;break;}
                        }
                        if(obstacle||!tested||matching*10<tested*9)break;
                        st.fitRight=x+1;
                    }
                }
                if(screen){
                    st.inkLeft+=desktop.left;st.inkRight+=desktop.left;
                    st.inkTop+=desktop.top;st.inkBottom+=desktop.top;
                    st.fitRight+=desktop.left;
                }
            }
        };
        for(auto& row:optical){row.style={};sample(row,false);}
        if(semantic)for(auto& row:*semantic){row.style={};sample(row,true);}
    }
    color.Close();
}
struct Pixels {
    int width{},height{};
    std::vector<uint8_t> data;
    explicit Pixels(SoftwareBitmap const& image) {
        withGray(image,BitmapBufferAccessMode::Read,[&](uint8_t* p,int w,int h,int stride){
            width=w;height=h;
            if(static_cast<uint64_t>(w)*h>16777216)throw std::runtime_error("Frame exceeds pixel budget");
            data.resize(static_cast<size_t>(w)*h);
            for(int y=0;y<h;++y)std::memcpy(data.data()+static_cast<size_t>(y)*w,p+static_cast<size_t>(y)*stride,w);
        });
    }
    void fill(RECT r){
        roots::surface::redact(data,width,height,{r.left,r.top,r.right,r.bottom});
    }
};
BOOL CALLBACK collectMonitor(HMONITOR,HDC,LPRECT rect,LPARAM user){
    if(rect)reinterpret_cast<std::vector<RECT>*>(user)->push_back(*rect);
    return TRUE;
}
// Only pixels actually on a display are eligible; do not read the offscreen
// portion of a partially moved window or the holes in a multi-monitor layout.
bool clipToDisplays(Pixels& pixels,RECT const& desktop){
    std::vector<RECT> monitors;
    RECT query=desktop;
    if(!EnumDisplayMonitors(nullptr,&query,collectMonitor,reinterpret_cast<LPARAM>(&monitors))||monitors.empty())return false;
    for(auto& r:monitors)OffsetRect(&r,-desktop.left,-desktop.top);
    for(int y=0;y<pixels.height;++y){
        std::vector<std::pair<int,int>> intervals;
        for(const auto& r:monitors){
            if(y>=r.top&&y<r.bottom){
                int l=std::clamp<int>(r.left,0,pixels.width),right=std::clamp<int>(r.right,0,pixels.width);
                if(l<right)intervals.emplace_back(l,right);
            }
        }
        std::sort(intervals.begin(),intervals.end());
        auto* row=pixels.data.data()+static_cast<size_t>(y)*pixels.width;
        int at=0;
        for(const auto& [left,right]:intervals){
            if(left>at)std::fill(row+at,row+left,uint8_t{255});
            at=std::max(at,right);
        }
        if(at<pixels.width)std::fill(row+at,row+pixels.width,uint8_t{255});
    }
    return true;
}
uint64_t fingerprint(Pixels const& image){
    uint64_t value=14695981039346656037ull;
    for(auto byte:image.data){value^=byte;value*=1099511628211ull;}
    value^=static_cast<uint64_t>(image.width)<<32|static_cast<uint32_t>(image.height);
    return value;
}
bool overlaps(RECT const& a,RECT const& b){RECT out{};return IntersectRect(&out,&a,&b)!=FALSE;}
bool duplicate(SurfaceText const& a,SurfaceText const& b){
    if(a.text!=b.text)return false;
    RECT overlap{};
    if(!IntersectRect(&overlap,&a.bounds,&b.bounds))return false;
    auto area=[](RECT const& r){return static_cast<double>(r.right-r.left)*(r.bottom-r.top);};
    const auto smallerArea=std::min(area(a.bounds),area(b.bounds));
    return smallerArea>0&&area(overlap)>=0.55*smallerArea;
}
}

struct OcrLane::Impl {
    IDirect3DDevice device{nullptr};
    OcrEngine engine{nullptr};
    TesseractOcr portable;
    GraphicsCaptureItem item{nullptr};
    Direct3D11CaptureFramePool pool{nullptr};
    GraphicsCaptureSession session{nullptr};
    winrt::Windows::Graphics::SizeInt32 size{};
    HWND window{};
    const char* state="initializing";
    bool haveFingerprint=false;
    uint64_t lastFingerprint=0;
    std::vector<SurfaceText> lastOptical,lastSemantic;
    std::vector<RECT> lastMasks;
    RECT lastDesktop{};
    bool havePresentation=false;
    unsigned staleFrames=0;
    struct TrackedLine {
        SurfaceText row;
        roots::surface::RegionSignature pixels;
        std::chrono::steady_clock::time_point recognized;
    };
    std::vector<TrackedLine> tracked;
    std::chrono::steady_clock::time_point lastDetail{};
    unsigned detailRegion=0,filtered=0,carried=0,recovered=0;

    Impl() {
        // Windows.Media.Ocr is best-effort for an unpackaged Win32 app.
        // Tesseract is a supported, resident, optional native fallback.
        const auto requested=roots::surface::ocrLanguages();
        try{
            if(requested.empty())engine=OcrEngine::TryCreateFromUserProfileLanguages();
            else {
                auto tag=roots::surface::windowsOcrLanguage(requested);
                if(!tag.empty()){
                    winrt::Windows::Globalization::Language language{winrt::hstring(tag)};
                    if(OcrEngine::IsLanguageSupported(language))engine=OcrEngine::TryCreateFromLanguage(language);
                }
                if(!engine)std::cerr<<"Surface: requested Windows OCR language unavailable; not falling back to unrelated languages\n";
            }
        }catch(...){engine=nullptr;}
        if(engine){
            std::cerr<<"Surface: Windows OCR language "<<winrt::to_string(engine.RecognizerLanguage().LanguageTag())<<"\n";
        }
        if(!portable.available()&&!engine){
            state="no-ocr-engine";
            std::cerr<<"Surface: no OCR engine available; install local Tesseract 5 or a supported Windows OCR language. UIA remains active.\n";
            return;
        }
        std::cerr<<"Surface: OCR backend "<<(portable.nativeAvailable()?"Tesseract 5 native":engine?"Windows OCR (matching language)":"Tesseract executable fallback")<<"\n";
        try{
            if (!GraphicsCaptureSession::IsSupported()){state="wgc-unavailable";return;}
            com_ptr<ID3D11Device> d3d;
            HRESULT hr=D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,d3d.put(),nullptr,nullptr);
            if(FAILED(hr)){d3d=nullptr;hr=D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,d3d.put(),nullptr,nullptr);}
            check_hresult(hr);
            auto dxgi=d3d.as<IDXGIDevice>();
            com_ptr<::IInspectable> inspectable;
            check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgi.get(),inspectable.put()));
            device=inspectable.as<IDirect3DDevice>();
            state="ready";
        }catch(...){state="wgc-device-failed";}
    }
    bool fits(winrt::Windows::Graphics::SizeInt32 s) const {
        return s.Width>0&&s.Height>0&&s.Width<=7680&&s.Height<=4320&&
            static_cast<uint64_t>(s.Width)*s.Height<=16777216;
    }
    void reset() noexcept {
        try { if(session)session.Close(); }catch(...){}
        try { if(pool)pool.Close(); }catch(...){}
        session=nullptr;pool=nullptr;item=nullptr;window=nullptr;
        haveFingerprint=false;lastOptical.clear();lastSemantic.clear();lastMasks.clear();
        lastDesktop={};havePresentation=false;staleFrames=0;
        tracked.clear();lastDetail={};detailRegion=0;filtered=carried=recovered=0;
    }
    bool begin(HWND hwnd) {
        reset();
        if(!engine&&!portable.available()){state="no-ocr-engine";return false;}
        if(!device){state="wgc-unavailable";return false;}
        auto factory=get_activation_factory<GraphicsCaptureItem,IGraphicsCaptureItemInterop>();
        check_hresult(factory->CreateForWindow(hwnd,guid_of<IGraphicsCaptureItem>(),put_abi(item)));
        size=item.Size();
        if(!fits(size)){state="window-over-pixel-budget";reset();return false;}
        pool=Direct3D11CaptureFramePool::CreateFreeThreaded(device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size);
        session=pool.CreateCaptureSession(item);
        // Keep the OS capture indicator and normal capture restrictions.
        session.IsCursorCaptureEnabled(false);
        session.StartCapture();window=hwnd;state="waiting-for-frame";
        return true;
    }
    RECT screenBounds(HWND hwnd) const {
        RECT rect{};
        auto fitsFrame=[&](){return rect.right-rect.left==size.Width&&rect.bottom-rect.top==size.Height;};
        if(SUCCEEDED(DwmGetWindowAttribute(hwnd,DWMWA_EXTENDED_FRAME_BOUNDS,&rect,sizeof(rect)))&&fitsFrame())return rect;
        if(GetWindowRect(hwnd,&rect)&&fitsFrame())return rect;
        return {};
    }
    bool windowsRecognize(const uint8_t* p,int width,int height,int stride,std::vector<SurfaceText>& out){
        if(!engine)return false;
        auto tile=SoftwareBitmap(BitmapPixelFormat::Gray8,width,height,BitmapAlphaMode::Ignore);
        withGray(tile,BitmapBufferAccessMode::Write,[&](uint8_t* dest,int w,int h,int step){
            for(int y=0;y<h;++y)std::memcpy(dest+static_cast<size_t>(y)*step,p+static_cast<size_t>(y)*stride,w);
        });
        auto result=engine.RecognizeAsync(tile).get();
        tile.Close();
        for(const auto& line:result.Lines()){
            if(out.size()>=512)break;
            auto words=line.Words();
            if(words.Size()==0)continue;
            float l=static_cast<float>(width),t=static_cast<float>(height),r=0,b=0;
            for(const auto& word:words){
                auto box=word.BoundingRect();
                l=std::min(l,box.X);t=std::min(t,box.Y);r=std::max(r,box.X+box.Width);b=std::max(b,box.Y+box.Height);
            }
            std::wstring text=line.Text().c_str();
            RECT bounds{static_cast<LONG>(std::floor(l)),static_cast<LONG>(std::floor(t)),
                static_cast<LONG>(std::ceil(r)),static_cast<LONG>(std::ceil(b))};
            if(!text.empty()&&text.size()<=2000&&bounds.left>=0&&bounds.top>=0&&bounds.right<=width&&bounds.bottom<=height&&!IsRectEmpty(&bounds))
                out.push_back({std::move(text),bounds});
        }
        return true;
    }
    bool sameMasks(const std::vector<RECT>& masks)const {
        if(masks.size()!=lastMasks.size())return false;
        for(auto const& m:masks)
            if(std::none_of(lastMasks.begin(),lastMasks.end(),[&](auto const& old){return EqualRect(&m,&old)!=FALSE;}))return false;
        return true;
    }
    static double overlapFraction(const RECT& a,const RECT& b){
        RECT overlap{};
        if(!IntersectRect(&overlap,&a,&b))return 0;
        auto area=[](RECT const& r){return double(r.right-r.left)*(r.bottom-r.top);};
        const double smaller=std::min(area(a),area(b));
        return smaller>0?area(overlap)/smaller:0;
    }
    bool accept(const SurfaceText& row){
        return roots::surface::plausibleOcr(row.text,row.confidence,
            row.bounds.right-row.bounds.left,row.bounds.bottom-row.bounds.top);
    }
    void mergeLine(std::vector<SurfaceText>& output,SurfaceText row,bool detail,
                   std::vector<RECT> const& masks){
        row.optical=true;
        if(!accept(row)){++filtered;return;}
        if(std::any_of(masks.begin(),masks.end(),[&](const RECT& m){return overlaps(m,row.bounds);}))return;
        for(auto& prior:output){
            if(duplicate(prior,row)){
                if(row.confidence>prior.confidence+8.f)prior=std::move(row);
                return;
            }
            // A detail pass must not paint a second, conflicting translation
            // over the same line. Prefer a materially stronger recognition.
            if(overlapFraction(prior.bounds,row.bounds)>=0.82){
                const auto old=roots::surface::textEvidence(prior.text);
                const auto next=roots::surface::textEvidence(row.text);
                if((row.confidence>=prior.confidence+12.f&&next.letters>=old.letters)||
                   (detail&&next.cjk>old.cjk&&row.confidence>=prior.confidence-5.f&&
                    next.letters>=old.letters&&row.confidence>=65.f)){
                    prior=std::move(row);if(detail)++recovered;
                }
                return;
            }
        }
        if(output.size()<512){output.push_back(std::move(row));if(detail)++recovered;}
    }
    // A single bounded crop at a higher effective resolution recovers small
    // menu/HUD text missed by the full-screen sparse pass. Rotate through
    // center and four quadrants; no full-frame second pass every tick.
    void recoverDetail(const Pixels& pixels,std::vector<SurfaceText>& output,
            std::vector<RECT> const& masks){
        using Clock=std::chrono::steady_clock;
        const auto now=Clock::now();
        if(!portable.nativeAvailable()||now-lastDetail<std::chrono::seconds(3))return;
        lastDetail=now;
        const unsigned region=detailRegion++%5;
        const int cw=std::min(1050,std::max(1,pixels.width*3/5));
        const int ch=std::min(800,std::max(1,pixels.height*3/4));
        const int x=region==0?(pixels.width-cw)/2:((region-1)%2?pixels.width-cw:0);
        const int y=region==0?(pixels.height-ch)/2:((region-1)/2?pixels.height-ch:0);
        if(cw<40||ch<24)return;
        const int ww=cw*3/2,hh=ch*3/2;
        if(ww<=0||hh<=0||uint64_t(ww)*hh>2200000)return;
        std::vector<uint8_t> detail(size_t(ww)*hh);
        for(int iy=0;iy<hh;++iy){
            const int sy=iy*ch/hh,sy2=std::min(ch-1,sy+1);
            const unsigned wy=unsigned((iy*ch)%hh)*256u/unsigned(hh);
            for(int ix=0;ix<ww;++ix){
                const int sx=ix*cw/ww,sx2=std::min(cw-1,sx+1);
                const unsigned wx=unsigned((ix*cw)%ww)*256u/unsigned(ww);
                auto at=[&](int px,int py){return unsigned(pixels.data[size_t(y+py)*pixels.width+x+px]);};
                const unsigned top=at(sx,sy)*(256-wx)+at(sx2,sy)*wx;
                const unsigned bottom=at(sx,sy2)*(256-wx)+at(sx2,sy2)*wx;
                detail[size_t(iy)*ww+ix]=uint8_t((top*(256-wy)+bottom*wy+32768)/65536);
            }
        }
        std::vector<SurfaceText> rows;
        if(!portable.recognize(detail.data(),ww,hh,ww,rows,11))return;
        for(auto& row:rows){
            if(row.confidence>=0&&row.confidence<55.f)continue;
            auto& r=row.bounds;
            r={x+LONG(int64_t(r.left)*cw/ww),y+LONG(int64_t(r.top)*ch/hh),
               x+LONG((int64_t(r.right)*cw+ww-1)/ww),y+LONG((int64_t(r.bottom)*ch+hh-1)/hh)};
            mergeLine(output,std::move(row),true,masks);
        }
    }
    void retainVerified(const Pixels& pixels,std::vector<SurfaceText>& output,
            std::vector<RECT> const& masks){
        using Clock=std::chrono::steady_clock;
        const auto now=Clock::now();
        auto sig=[&](const RECT& r){
            return roots::surface::signature(pixels.data.data(),pixels.width,pixels.height,pixels.width,
                r.left,r.top,r.right,r.bottom);
        };
        std::vector<TrackedLine> next;
        next.reserve(std::min<size_t>(512,output.size()+tracked.size()));
        // Prefer fresh, credible OCR. Retain a missing line only when its
        // same-position pixels still verify; never resurrect a disappeared
        // label just because it was seen recently.
        for(auto& row:output){
            if(!roots::surface::translationCandidate(row.text,row.confidence,true))continue;
            auto pixelsNow=sig(row.bounds);
            if(!pixelsNow.valid)continue;
            if(row.retained){
                auto prior=std::find_if(tracked.begin(),tracked.end(),[&](auto const& old){
                    return old.row==row;
                });
                if(prior!=tracked.end())next.push_back(*prior);
            }else next.push_back({row,pixelsNow,now});
        }
        for(auto const& old:tracked){
            if(output.size()>=512||next.size()>=512||now-old.recognized>std::chrono::seconds(10))continue;
            if(std::any_of(masks.begin(),masks.end(),[&](const RECT& m){return overlaps(m,old.row.bounds);}))continue;
            if(std::any_of(output.begin(),output.end(),[&](const SurfaceText& row){
                return duplicate(row,old.row)||overlapFraction(row.bounds,old.row.bounds)>=0.75;
            }))continue;
            if(!roots::surface::sameSignature(old.pixels,sig(old.row.bounds)))continue;
            auto row=old.row;row.retained=true;
            output.push_back(std::move(row));next.push_back(old);++carried;
        }
        tracked=std::move(next);
    }
    bool restoreQuiet(HWND hwnd,std::vector<SurfaceText>& output,RECT& desktopBounds,
            const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic){
        if(!semantic||!havePresentation||GetForegroundWindow()!=hwnd||!sameMasks(masks))return false;
        RECT bounds=screenBounds(hwnd);
        if(IsRectEmpty(&bounds)||!EqualRect(&bounds,&lastDesktop))return false;
        // A quiet WGC source does not emit frames every second. Only reuse
        // text/style, never pixels, and only if current semantic geometry and
        // safety masks agree with the last successful capture.
        if(semantic->size()!=lastSemantic.size())return false;
        for(auto const& row:*semantic)
            if(std::none_of(lastSemantic.begin(),lastSemantic.end(),[&](auto const& old){return old==row;}))return false;
        for(auto& row:*semantic){
            auto it=std::find_if(lastSemantic.begin(),lastSemantic.end(),[&](auto const& old){return old==row;});
            if(it!=lastSemantic.end())row.style=it->style;
        }
        output=lastOptical;desktopBounds=bounds;state="quiet-retained";return true;
    }
    void rememberPresentation(std::vector<SurfaceText> const& output,RECT bounds,
            std::vector<RECT> const& masks,std::vector<SurfaceText>* semantic){
        if(!semantic)return;
        lastOptical=output;lastSemantic=*semantic;lastMasks=masks;lastDesktop=bounds;havePresentation=true;
    }
    bool read(HWND hwnd,std::vector<SurfaceText>& output,RECT& desktopBounds,const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic) {
        desktopBounds={};output.clear();
        if(window!=hwnd&&!begin(hwnd))return false;
        // Consume the newest available capture; drain both buffers and wait
        // briefly for a fresh frame if they contain old images. Never reuse
        // an old screenshot with newly measured sensitive-control bounds.
        Direct3D11CaptureFrame frame{nullptr};bool sawStale=false;
        for(int attempt=0;attempt<17;++attempt){
            for(int i=0;i<2;++i){
                auto next=pool.TryGetNextFrame();
                if(!next)break;
                if(frame)frame.Close();
                frame=next;
            }
            if(frame){
                LARGE_INTEGER now{},frequency{};
                if(QueryPerformanceCounter(&now)&&QueryPerformanceFrequency(&frequency)&&frequency.QuadPart>0){
                    const double age=static_cast<double>(now.QuadPart)/frequency.QuadPart-
                        static_cast<double>(frame.SystemRelativeTime().count())/10000000.0;
                    if(age>=-0.05&&age<=0.35)break;
                }
                sawStale=true;frame.Close();frame=nullptr;
            }
            // Give a newly attached source time to produce an initial frame.
            // For a known quiet source, avoid 250ms of pointless waiting.
            if(!sawStale&&attempt>=2&&restoreQuiet(hwnd,output,desktopBounds,masks,semantic))return true;
            if(attempt<16)Sleep(15);
        }
        if(!frame){
            if(!sawStale&&restoreQuiet(hwnd,output,desktopBounds,masks,semantic))return true;
            // Changed semantics/masks with no fresh pixels: drop the old
            // presentation and reattach, rather than keep showing stale text.
            if(sawStale||havePresentation||++staleFrames>=3){reset();state="recapture-pending";}
            else state="waiting-for-fresh-frame";
            return false;
        }
        staleFrames=0;
        const auto actual=frame.ContentSize();
        if(actual.Width!=size.Width||actual.Height!=size.Height){
            frame.Close();
            if(!fits(actual)){state="window-over-pixel-budget";reset();return false;}
            size=actual;pool.Recreate(device,DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size);
            haveFingerprint=false;havePresentation=false;lastOptical.clear();lastSemantic.clear();tracked.clear();lastDetail={};detailRegion=0;state="resized";return false;
        }
        RECT before=screenBounds(hwnd);
        if(IsRectEmpty(&before)){frame.Close();state="unverified-window-geometry";return false;}
        if(GetForegroundWindow()!=hwnd){frame.Close();state="source-changed";return false;}
        auto bitmap=SoftwareBitmap::CreateCopyFromSurfaceAsync(frame.Surface()).get();
        frame.Close();
        auto gray=SoftwareBitmap::Convert(bitmap,BitmapPixelFormat::Gray8);
        Pixels pixels(gray);gray.Close();
        const RECT afterCopy=screenBounds(hwnd);
        if(!EqualRect(&before,&afterCopy)||pixels.width!=size.Width||pixels.height!=size.Height||GetForegroundWindow()!=hwnd){
            state="geometry-changed";return false;
        }
        if(!clipToDisplays(pixels,before)){state="not-on-visible-display";return false;}
        // Redact identified sensitive rectangles in the pixel buffer before
        // either OCR backend receives it. No image or raw pixel file exists.
        std::vector<RECT> frameMasks;
        for(RECT mask:masks){
            OffsetRect(&mask,-before.left,-before.top);
            InflateRect(&mask,8,8);
            frameMasks.push_back(mask);pixels.fill(mask);
        }
        const auto hash=fingerprint(pixels);
        const bool identical=haveFingerprint&&hash==lastFingerprint;
        filtered=carried=recovered=0;
        if(identical){
            state="unchanged";
            if(!semantic){bitmap.Close();return false;}
            output=lastOptical;
            // Fresh pixels with an identical fingerprint permit one scheduled
            // detail crop without repeating the full-screen OCR pass.
            recoverDetail(pixels,output,frameMasks);
            styles(bitmap,output,semantic,before,frameMasks);
            bitmap.Close();
            const RECT verified=screenBounds(hwnd);
            if(!EqualRect(&before,&verified)||GetForegroundWindow()!=hwnd){output.clear();return false;}
            rememberPresentation(output,before,masks,semantic);
            desktopBounds=before;return true;
        }
        int limit=2200;
        if(engine){
            const auto maximum=OcrEngine::MaxImageDimension();
            if(maximum>0)limit=std::min(limit,static_cast<int>(maximum));
        }
        if(limit<256){state="unsupported-ocr-dimension";return false;}
        const auto primaryStarted=std::chrono::steady_clock::now();
        bool anyBackend=false,allTiles=true,usedPortable=false,usedWindows=false,usedCli=false;
        // Full-resolution overlapping tiles keep 4K/ultrawide windows
        // readable instead of silently rejecting them at the OCR size limit.
        for(int y:roots::surface::tileStarts(pixels.height,limit))for(int x:roots::surface::tileStarts(pixels.width,limit)){
            if(GetForegroundWindow()!=hwnd){output.clear();state="source-changed";return false;}
            const int width=std::min(limit,pixels.width-x),height=std::min(limit,pixels.height-y);
            std::vector<uint8_t> tilePixels(static_cast<size_t>(width)*height);
            for(int row=0;row<height;++row)
                std::memcpy(tilePixels.data()+static_cast<size_t>(row)*width,
                    pixels.data.data()+static_cast<size_t>(y+row)*pixels.width+x,width);
            const auto* src=tilePixels.data();
            std::vector<SurfaceText> rows;
            bool ok=portable.nativeAvailable()&&portable.recognize(src,width,height,width,rows);
            if(ok)usedPortable=true;
            if(!ok&&engine){
                rows.clear();
                try{ok=windowsRecognize(src,width,height,width,rows);if(ok)usedWindows=true;}
                catch(...){engine=nullptr;rows.clear();}
            }
            if(!ok&&portable.cliAvailable()){
                rows.clear();ok=portable.recognizeCli(src,width,height,width,rows);
                if(ok)usedCli=true;
            }
            if(!ok){allTiles=false;continue;}
            anyBackend=true;
            for(auto& row:rows){
                OffsetRect(&row.bounds,x,y);
                mergeLine(output,std::move(row),false,frameMasks);
                if(output.size()>=512)break;
            }
            if(output.size()>=512)break;
        }
        const RECT after=screenBounds(hwnd);
        if(!EqualRect(&before,&after)||GetForegroundWindow()!=hwnd){output.clear();state="source-changed";return false;}
        if(!anyBackend){state="ocr-engine-failed";return false;}
        if(semantic){
            // The supplementary crop is optional when the primary scan is
            // already expensive. Keep the foreground/render loop responsive.
            if(std::chrono::steady_clock::now()-primaryStarted<std::chrono::milliseconds(1800))
                recoverDetail(pixels,output,frameMasks);
            retainVerified(pixels,output,frameMasks);
            styles(bitmap,output,semantic,before,frameMasks);
        }
        bitmap.Close();
        const RECT verified=screenBounds(hwnd);
        if(!EqualRect(&before,&verified)||GetForegroundWindow()!=hwnd){output.clear();state="source-changed";return false;}
        if(allTiles){haveFingerprint=true;lastFingerprint=hash;lastOptical=output;}
        else haveFingerprint=false;
        rememberPresentation(output,before,masks,semantic);
        desktopBounds=before;
        if(semantic&&(filtered||carried||recovered)){
            static auto reported=std::chrono::steady_clock::time_point{};
            const auto now=std::chrono::steady_clock::now();
            if(now-reported>=std::chrono::seconds(5)){
                reported=now;
                std::cerr<<"Surface: OCR quality filtered "<<filtered<<"; pixel-retained "<<carried<<"; detail-recovered "<<recovered<<"\n";
            }
        }
        state=allTiles?(usedCli?"tesseract-cli":usedPortable?(usedWindows?"mixed-ocr":"tesseract"):"windows-ocr"):"partial-ocr";
        return true;
    }
};
OcrLane::OcrLane():impl(std::make_unique<Impl>()){}
OcrLane::~OcrLane(){reset();}
void OcrLane::reset()noexcept{impl->reset();}
const char* OcrLane::status()const noexcept{return impl->state;}
bool OcrLane::read(HWND window,std::vector<SurfaceText>& output,RECT& desktopBounds,const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic){
    try{return impl->read(window,output,desktopBounds,masks,semantic);}
    catch(...){impl->reset();impl->state="capture-or-ocr-error";output.clear();desktopBounds={};return false;}
}
