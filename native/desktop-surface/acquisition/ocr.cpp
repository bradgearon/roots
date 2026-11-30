#include "ocr.h"
#include "ocr_language.h"
#include "tesseract.h"
#include "ocr_pixels.h"
#include "ocr_quality.h"
#include "element_tracking.h"
#include "regional_discovery.h"
#include "texture_change_map.h"
#include "wgc_dirty_regions.h"
#include <atomic>
#include "text_detector.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <roapi.h>
#include <d3d11.h>
#include <d3d11_4.h>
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
    const bool converted=image.BitmapPixelFormat()!=BitmapPixelFormat::Bgra8;
    auto color=converted?SoftwareBitmap::Convert(image,BitmapPixelFormat::Bgra8,BitmapAlphaMode::Ignore):image;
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
            if(!row.style.valid&&row.optical&&
               roots::surface::translationCandidate(row.text,row.confidence,true,row.detectorScore)&&
               box.left>=0&&box.top>=0&&box.right<=w&&box.bottom<=h)
                row.style=roots::surface::detectedTextStyle(box.left,box.top,box.right,box.bottom,row.text);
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
    if(converted)color.Close();
}
// Build the detector input only when discovery is queued. This is a
// reduced BGR copy of the already redacted source texture; OCR keeps
// its native-resolution luminance snapshot.
roots::surface::DetectorImage detectorImage(SoftwareBitmap const& image,roots::surface::PixelRect box){
    roots::surface::DetectorImage out;
    auto lock=image.LockBuffer(BitmapBufferAccessMode::Read);
    auto ref=lock.CreateReference();auto bytes=ref.as<MemoryBytes>();
    uint8_t* data=nullptr;uint32_t capacity=0;check_hresult(bytes->GetBuffer(&data,&capacity));
    const auto p=lock.GetPlaneDescription(0);
    const int fullW=image.PixelWidth(),fullH=image.PixelHeight();
    if(!data||fullW<=0||fullH<=0||p.StartIndex<0||p.Stride<fullW*4||
        uint64_t(p.StartIndex)+uint64_t(p.Stride)*(fullH-1)+uint64_t(fullW)*4>capacity||
        !roots::surface::containsRegion({0,0,fullW,fullH},box))return out;
    const int w=box.right-box.left,h=box.bottom-box.top;
    const double scale=std::min(1.0,1280.0/std::max(w,h));
    auto multiple=[&](int n){return std::max(32,int(std::round(n*scale/32.0))*32);};
    out.sourceWidth=w;out.sourceHeight=h;out.width=multiple(w);out.height=multiple(h);
    out.bgr.resize(size_t(out.width)*out.height*3);data+=p.StartIndex+size_t(box.top)*p.Stride+size_t(box.left)*4;
    for(int y=0;y<out.height;++y){
        double sy=std::clamp((y+.5)*h/out.height-.5,0.0,double(h-1));
        int y0=int(sy),y1=std::min(h-1,y0+1);double fy=sy-y0;
        for(int x=0;x<out.width;++x){
            double sx=std::clamp((x+.5)*w/out.width-.5,0.0,double(w-1));
            int x0=int(sx),x1=std::min(w-1,x0+1);double fx=sx-x0;
            const auto* a=data+size_t(y0)*p.Stride+size_t(x0)*4;
            const auto* b=data+size_t(y0)*p.Stride+size_t(x1)*4;
            const auto* d=data+size_t(y1)*p.Stride+size_t(x0)*4;
            const auto* e=data+size_t(y1)*p.Stride+size_t(x1)*4;
            for(int ch=0;ch<3;++ch)out.bgr[(size_t(y)*out.width+x)*3+ch]=uint8_t(std::lround(
                (a[ch]*(1-fx)+b[ch]*fx)*(1-fy)+(d[ch]*(1-fx)+e[ch]*fx)*fy));
        }
    }
    return out;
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
// Partial GPU readback is enabled only for opaque, fully visible,
// unmasked frames. Convert each changed crop through the existing WinRT
// grayscale conversion so the OCR/tracker uses its original pixel format.
template<class F> void withColorWrite(SoftwareBitmap const& image,F&& fn){
    auto lock=image.LockBuffer(BitmapBufferAccessMode::Write);
    auto reference=lock.CreateReference();auto bytes=reference.as<MemoryBytes>();
    uint8_t* data=nullptr;uint32_t capacity=0;check_hresult(bytes->GetBuffer(&data,&capacity));
    auto p=lock.GetPlaneDescription(0);const int w=image.PixelWidth(),h=image.PixelHeight();
    if(!data||w<=0||h<=0||p.StartIndex<0||p.Stride<w*4||
       uint64_t(p.StartIndex)+uint64_t(p.Stride)*(h-1)+uint64_t(w)*4>capacity)
        throw std::runtime_error("Invalid partial color plane");
    fn(data+p.StartIndex,w,h,p.Stride);
}
void applyColorPatches(SoftwareBitmap const& color,Pixels& pixels,
                       std::vector<roots::surface::ColorPatch> const& patches){
    for(auto const& patch:patches){
        auto const& r=patch.bounds;const int w=r.right-r.left,h=r.bottom-r.top;
        SoftwareBitmap crop(BitmapPixelFormat::Bgra8,w,h,BitmapAlphaMode::Ignore);
        withColorWrite(crop,[&](uint8_t* data,int,int,int stride){
            for(int y=0;y<h;++y)std::memcpy(data+size_t(y)*stride,patch.bgra.data()+size_t(y)*w*4,size_t(w)*4);
        });
        auto gray=SoftwareBitmap::Convert(crop,BitmapPixelFormat::Gray8);
        withGray(gray,BitmapBufferAccessMode::Read,[&](uint8_t* data,int,int,int stride){
            for(int y=0;y<h;++y)std::memcpy(pixels.data.data()+size_t(r.top+y)*pixels.width+r.left,
                data+size_t(y)*stride,size_t(w));
        });
        gray.Close();crop.Close();
    }
    withColorWrite(color,[&](uint8_t* data,int,int,int stride){
        for(auto const& patch:patches){
            auto const& r=patch.bounds;const size_t row=size_t(r.right-r.left)*4;
            for(int y=r.top;y<r.bottom;++y)std::memcpy(data+size_t(y)*stride+size_t(r.left)*4,
                patch.bgra.data()+size_t(y-r.top)*row,row);
        }
    });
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


namespace {
struct RecognitionEngine {
    OcrEngine engine{nullptr};
    TesseractOcr portable;
    std::chrono::steady_clock::time_point lastDetail{};
    unsigned detailRegion=0,filtered=0,recovered=0;
    RecognitionEngine() {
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
            std::cerr<<"Surface: no OCR engine available; install local Tesseract 5 or a supported Windows OCR language. UIA remains active.\n";
            return;
        }
        std::cerr<<"Surface: OCR backend "<<(portable.nativeAvailable()?"Tesseract 5 native":engine?"Windows OCR (matching language)":"Tesseract executable fallback")<<"\n";
    }
    bool available() const {return engine||portable.available();}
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
    static double overlapFraction(const RECT& a,const RECT& b){
        RECT overlap{};
        if(!IntersectRect(&overlap,&a,&b))return 0;
        auto area=[](RECT const& r){return double(r.right-r.left)*(r.bottom-r.top);};
        const double smaller=std::min(area(a),area(b));
        return smaller>0?area(overlap)/smaller:0;
    }
    bool accept(const SurfaceText& row){
        return roots::surface::plausibleOcr(row.text,row.confidence,
            row.bounds.right-row.bounds.left,row.bounds.bottom-row.bounds.top,row.detectorScore);
    }
    void mergeLine(std::vector<SurfaceText>& output,SurfaceText row,bool detail,
                   std::vector<RECT> const& masks){
        row.optical=true;row.text=roots::surface::canonicalOcrText(row.text);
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

    struct Outcome {bool any=false,complete=false;const char* state="ocr-engine-failed";};
    Outcome scan(HWND hwnd,const Pixels& pixels,std::vector<SurfaceText>& output,
                 std::vector<RECT> const& frameMasks,bool detail,std::optional<RECT> scope={}){
        filtered=recovered=0;
        const RECT bounds=scope.value_or(RECT{0,0,pixels.width,pixels.height});
        if(bounds.left<0||bounds.top<0||bounds.right>pixels.width||bounds.bottom>pixels.height||IsRectEmpty(&bounds))
            return {false,false,"invalid-ocr-region"};
        const int scopeW=bounds.right-bounds.left,scopeH=bounds.bottom-bounds.top;
        if(!available())return {false,false,"no-ocr-engine"};
        int limit=2200;
        if(engine){
            const auto maximum=OcrEngine::MaxImageDimension();
            if(maximum>0)limit=std::min(limit,static_cast<int>(maximum));
        }
        if(limit<256)return {false,false,"unsupported-ocr-dimension"};
        const auto primaryStarted=std::chrono::steady_clock::now();
        bool anyBackend=false,allTiles=true,usedPortable=false,usedWindows=false,usedCli=false;
        // Full-resolution overlapping tiles keep 4K/ultrawide windows
        // readable instead of silently rejecting them at the OCR size limit.
        for(int ry:roots::surface::tileStarts(scopeH,limit))for(int rx:roots::surface::tileStarts(scopeW,limit)){
            if(GetForegroundWindow()!=hwnd){output.clear();return {false,false,"source-changed"};}
            const int x=bounds.left+rx,y=bounds.top+ry;
            const int width=std::min(limit,scopeW-rx),height=std::min(limit,scopeH-ry);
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
        if(anyBackend&&detail&&!scope&&std::chrono::steady_clock::now()-primaryStarted<std::chrono::milliseconds(1800))
            recoverDetail(pixels,output,frameMasks);
        return {anyBackend,allTiles,allTiles?(usedCli?"tesseract-cli":usedPortable?(usedWindows?"mixed-ocr":"tesseract"):"windows-ocr"):"partial-ocr"};
    }
};

using TrackClock=std::chrono::steady_clock;
using roots::surface::TrackingPattern;
using roots::surface::PixelRect;
PixelRect pixelRect(RECT r){return {int(r.left),int(r.top),int(r.right),int(r.bottom)};}
RECT winRect(PixelRect r){return {r.left,r.top,r.right,r.bottom};}

// The only color image retained between live capture ticks is redacted in
// memory. The discovery worker receives only immutable, redacted luminance.
SoftwareBitmap safeColor(SoftwareBitmap const& image,RECT desktop,std::vector<RECT> const& masks){
    auto color=SoftwareBitmap::Convert(image,BitmapPixelFormat::Bgra8,BitmapAlphaMode::Ignore);
    std::vector<RECT> monitors;RECT query=desktop;
    if(!EnumDisplayMonitors(nullptr,&query,collectMonitor,reinterpret_cast<LPARAM>(&monitors))||monitors.empty())
        throw std::runtime_error("No visible display for color capture");
    for(auto& r:monitors)OffsetRect(&r,-desktop.left,-desktop.top);
    {
        auto lock=color.LockBuffer(BitmapBufferAccessMode::Write);
        auto reference=lock.CreateReference();auto bytes=reference.as<MemoryBytes>();
        uint8_t* data=nullptr;uint32_t capacity=0;check_hresult(bytes->GetBuffer(&data,&capacity));
        const auto p=lock.GetPlaneDescription(0);const int w=color.PixelWidth(),h=color.PixelHeight();
        if(!data||w<=0||h<=0||p.StartIndex<0||p.Stride<w*4||
           uint64_t(p.StartIndex)+uint64_t(p.Stride)*(h-1)+uint64_t(w)*4>capacity)
            throw std::runtime_error("Invalid retained color plane");
        data+=p.StartIndex;
        for(int y=0;y<h;++y){
            std::vector<std::pair<int,int>> intervals;
            for(auto const& r:monitors)if(y>=r.top&&y<r.bottom){
                int l=std::clamp<int>(r.left,0,w),right=std::clamp<int>(r.right,0,w);
                if(l<right)intervals.emplace_back(l,right);
            }
            std::sort(intervals.begin(),intervals.end());
            auto* row=data+size_t(y)*p.Stride;int at=0;
            for(auto const& [l,r]:intervals){if(l>at)std::memset(row+size_t(at)*4,255,size_t(l-at)*4);at=std::max(at,r);}
            if(at<w)std::memset(row+size_t(at)*4,255,size_t(w-at)*4);
        }
        for(auto const& r:masks){
            int l=std::clamp<int>(r.left,0,w),right=std::clamp<int>(r.right,0,w);
            int t=std::clamp<int>(r.top,0,h),b=std::clamp<int>(r.bottom,0,h);
            if(l>=right||t>=b)continue;
            for(int y=t;y<b;++y)std::memset(data+size_t(y)*p.Stride+size_t(l)*4,255,size_t(right-l)*4);
        }
    }
    return color;
}
}

struct OcrLane::Impl {
    IDirect3DDevice device{nullptr};
    const bool live;
    void(*const wakeOwner)();
    void(*const wakeResults)();
    std::unique_ptr<RecognitionEngine> recognizer;
    GraphicsCaptureItem item{nullptr};
    Direct3D11CaptureFramePool pool{nullptr};
    winrt::event_token frameArrival{};
    bool frameSubscribed=false,nativeDirtySupported=false,nativeReferenceValid=false;
    std::shared_ptr<std::atomic<uint64_t>> frameNotices;
    uint64_t lastNativeNotice=0;
    int64_t lastNativeTime=0;
    std::chrono::steady_clock::time_point lastExactChangeCheck{};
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
    unsigned carried=0;

    explicit Impl(bool dynamic,bool diagnostics,void(*wake)(),void(*results)()):live(dynamic),wakeOwner(wake),wakeResults(results),debug(diagnostics?std::make_shared<roots::surface::DebugFeed>():nullptr) {
        if(!live)recognizer=std::make_unique<RecognitionEngine>();
        try{
            if (!GraphicsCaptureSession::IsSupported()){state="wgc-unavailable";return;}
            com_ptr<ID3D11Device> d3d;
            HRESULT hr=D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,d3d.put(),nullptr,nullptr);
            if(FAILED(hr)){d3d=nullptr;hr=D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,d3d.put(),nullptr,nullptr);}
            check_hresult(hr);
            // WGC and the activity shader share this capture device. Protect
            // its immediate context before any free-threaded frame pool starts.
            com_ptr<ID3D11DeviceContext> context;d3d->GetImmediateContext(context.put());
            if(context)if(auto mt=context.try_as<ID3D11Multithread>())mt->SetMultithreadProtected(TRUE);
            auto dxgi=d3d.as<IDXGIDevice>();
            com_ptr<::IInspectable> inspectable;
            check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgi.get(),inspectable.put()));
            device=inspectable.as<IDirect3DDevice>();
            state="ready";
        }catch(...){state="wgc-device-failed";}
        if(live&&device){
            if(!GetEnvironmentVariableW(L"OMP_THREAD_LIMIT",nullptr,0))SetEnvironmentVariableW(L"OMP_THREAD_LIMIT",L"1");
            try{
                for(unsigned i=0;i<4;++i)cropWorkers.emplace_back([this]{cropLoop();});
                worker=std::thread([this]{discoveryLoop();});
            }catch(...){
                {std::lock_guard lock(workerGate);stopping=true;}
                cropWake.notify_all();workerWake.notify_all();
                for(auto& t:cropWorkers)if(t.joinable())t.join();
                throw;
            }
        }
    }
    ~Impl(){
        {std::lock_guard lock(workerGate);stopping=true;pending.reset();cropQueue.clear();}
        workerWake.notify_all();cropWake.notify_all();if(worker.joinable())worker.join();
        for(auto& t:cropWorkers)if(t.joinable())t.join();
        reset();
    }
    bool fits(winrt::Windows::Graphics::SizeInt32 s) const {
        return s.Width>0&&s.Height>0&&s.Width<=7680&&s.Height<=4320&&
            static_cast<uint64_t>(s.Width)*s.Height<=16777216;
    }
    void reset() noexcept {
        if(frameSubscribed){
            try{if(pool)pool.FrameArrived(frameArrival);}catch(...){}
            frameSubscribed=false;
        }
        try { if(session)session.Close(); }catch(...){}
        try { if(pool)pool.Close(); }catch(...){}
        session=nullptr;pool=nullptr;item=nullptr;window=nullptr;
        frameNotices.reset();nativeDirtySupported=false;
        haveFingerprint=false;lastOptical.clear();lastSemantic.clear();lastMasks.clear();
        lastDesktop={};havePresentation=false;staleFrames=0;
        tracked.clear();carried=0;
        if(recognizer){recognizer->lastDetail={};recognizer->detailRegion=0;}
        invalidateDynamic();
    }
    bool begin(HWND hwnd) {
        reset();
        if(!live&&(!recognizer||!recognizer->available())){state="no-ocr-engine";return false;}
        if(!device){state="wgc-unavailable";return false;}
        auto factory=get_activation_factory<GraphicsCaptureItem,IGraphicsCaptureItemInterop>();
        check_hresult(factory->CreateForWindow(hwnd,guid_of<IGraphicsCaptureItem>(),put_abi(item)));
        size=item.Size();
        if(!fits(size)){state="window-over-pixel-budget";reset();return false;}
        pool=Direct3D11CaptureFramePool::CreateFreeThreaded(device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size);
        if(live&&wakeOwner){
            try{
                // Callback captures only the process-lifetime notifier.
                // No capture resources, UIA, OCR or blocking work on WGC's thread.
                // Keep a per-session counter separate from the owner's
                // coalesced wakeups. Its lifetime survives late callbacks.
                frameNotices=std::make_shared<std::atomic<uint64_t>>(0);
                frameArrival=pool.FrameArrived([notify=wakeOwner,notices=frameNotices](auto const&,auto const&) noexcept {
                    notices->fetch_add(1,std::memory_order_release);notify();
                });
                frameSubscribed=true;
            }catch(...){
                std::cerr<<"Surface: WGC frame notification unavailable; using safety timer\n";
            }
        }
        session=pool.CreateCaptureSession(item);
        nativeDirtySupported=live&&frameSubscribed&&
            roots::surface::enableNativeDirtyRegions<GraphicsCaptureSession,Direct3D11CaptureFrame>(session);
        if(live)std::cerr<<"Surface: native WGC dirty regions "<<(nativeDirtySupported?"ReportOnly available":"unavailable; using GPU comparison when supported")<<"\n";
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
    bool sameMasks(const std::vector<RECT>& masks)const {
        if(masks.size()!=lastMasks.size())return false;
        for(auto const& m:masks)
            if(std::none_of(lastMasks.begin(),lastMasks.end(),[&](auto const& old){return EqualRect(&m,&old)!=FALSE;}))return false;
        return true;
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
            if(!roots::surface::translationCandidate(row.text,row.confidence,true,row.detectorScore))continue;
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
                return duplicate(row,old.row)||RecognitionEngine::overlapFraction(row.bounds,old.row.bounds)>=0.75;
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

    // Acquisition/scene state belongs to the native owner thread. Only the
    // latest discovery job/result cross the worker mailbox. A source epoch
    // invalidates outstanding work even when Windows reuses an HWND.
    struct Candidate {SurfaceText row;TrackingPattern pattern;};
    struct DetectorInput {PixelRect bounds;roots::surface::DetectorImage image;};
    struct Job {
        HWND source{};uint64_t epoch{},hash{},serial{};
        std::shared_ptr<const Pixels> pixels;
        std::vector<RECT> masks;
        std::vector<DetectorInput> inputs;
        roots::surface::FrameChangeMap tiles;
        bool full=false;
        std::vector<RECT> known;
        roots::surface::RegionTrigger reason=roots::surface::RegionTrigger::none;
    };
    struct Discovery {uint64_t epoch{},hash{},serial{};std::vector<Candidate> candidates;};
    struct Track {
        SurfaceText row;TrackingPattern pattern;
        TrackClock::time_point lastVerified{};
        bool visible=false;
        uint64_t recognizedRevision{},recognizedSerial{};
    };
    std::mutex workerGate;
    std::condition_variable workerWake;
    std::optional<Job> pending;
    struct CropTask {
        std::shared_ptr<const Job> job;RECT bounds{};float score{};bool full=false,neural=false;uint64_t id{};
        TrackingPattern pattern{};
    };
    std::deque<Discovery> completed;
    std::deque<CropTask> cropQueue;
    std::vector<CropTask> activeCrops;
    std::condition_variable cropWake;
    std::vector<std::thread> cropWorkers;
    uint64_t cropSerial=0;
    bool stopping=false;
    std::thread worker;
    uint64_t captureEpoch=0,nextTrack=0;
    std::shared_ptr<roots::surface::DebugFeed> debug;
    using DebugPhase=roots::surface::DebugPhase;
    using DebugSnapshot=roots::surface::DebugSnapshot;
    static std::wstring reasonName(roots::surface::RegionTrigger reason){
        auto s=roots::surface::regionTriggerName(reason);return std::wstring(s,s+std::strlen(s));
    }
    template<class F> void debugJob(Job const& job,F&& fn){
        if(debug)debug->change(job.epoch,std::forward<F>(fn));
    }
    std::shared_ptr<const Pixels> dynamicPixels;
    SoftwareBitmap dynamicColor{nullptr};
    RECT dynamicDesktop{};
    std::vector<RECT> dynamicMasks;
    std::vector<Track> tracks;
    uint64_t dynamicHash=0;
    roots::surface::TextureChangeMap frameChanges;
    uint64_t nativeQuietFrames=0,nativePartialFrames=0,nativeFallbackFrames=0;
    uint64_t gpuQuietFrames=0,gpuPartialFrames=0,fullFrameReads=0,patchBytes=0;
    roots::surface::RegionActivity activity;
    roots::surface::RegionRevisions regionRevisions;
    bool hardwareChangeMap=false;
    uint64_t regionalJobs=0,fullJobs=0,detectorInputs=0,detectorInputPixels=0;
    TrackClock::time_point lastTrackingReport{};
    uint64_t framesTracked=0,discoveryQueued=0,discoveryReceived=0,moves=0,misses=0;
    uint64_t recognizedRows=0,admittedRows=0,unmatchedRows=0,staleFrameCount=0,recaptures=0;
    uint64_t cropAttempts=0,cropEmpty=0,cropWeak=0,cropCredible=0;
    uint64_t settledChecks=0,deadlineChecks=0,recoveryChecks=0,lossChecks=0,localizedChecks=0;

    void invalidateDynamic() noexcept {
        try{if(dynamicColor)dynamicColor.Close();}catch(...){}
        dynamicColor=nullptr;dynamicPixels.reset();dynamicDesktop={};dynamicMasks.clear();tracks.clear();
        dynamicHash=0;frameChanges.resetReference();nativeReferenceValid=false;
        lastNativeNotice=0;lastNativeTime=0;lastExactChangeCheck={};activity={};regionRevisions={};hardwareChangeMap=false;
        std::lock_guard lock(workerGate);++captureEpoch;pending.reset();completed.clear();cropQueue.clear();
        if(debug)debug->reset(captureEpoch);
    }
    bool currentJob(Job const& job){
        if(GetForegroundWindow()!=job.source)return false;
        std::lock_guard lock(workerGate);return !stopping&&job.epoch==captureEpoch;
    }
    bool recognizeCrop(RecognitionEngine& recognition,Job const& job,RECT region,float score,std::vector<SurfaceText>& rows){
        auto const& pixels=*job.pixels;
        if(region.left<0||region.top<0||region.right>pixels.width||region.bottom>pixels.height||IsRectEmpty(&region))return false;
        if(std::any_of(job.masks.begin(),job.masks.end(),[&](auto const& m){return overlaps(m,region);}))return false;
        int w=region.right-region.left,h=region.bottom-region.top;
        if(w<3||h<5||uint64_t(w)*h>2097152)return false;
        double factor=std::min(h<24?2.0:h>96?64.0/h:1.0,1600.0/w);
        constexpr int border=8;
        int cw=std::max(3,int(std::lround(w*factor))),ch=std::max(5,int(std::lround(h*factor)));
        int ww=cw+border*2,hh=ch+border*2;
        std::vector<uint8_t> crop(size_t(ww)*hh,255);
        std::array<unsigned,256> histogram{};
        unsigned edgeSum=0,edgeCount=0;
        for(int y=0;y<ch;++y)for(int x=0;x<cw;++x){
            int sy=std::min(h-1,y*h/ch),sx=std::min(w-1,x*w/cw);
            auto v=pixels.data[size_t(region.top+sy)*pixels.width+region.left+sx];
            crop[size_t(y+border)*ww+x+border]=v;++histogram[v];
            if(x==0||y==0||x==cw-1||y==ch-1){edgeSum+=v;++edgeCount;}
        }
        bool invert=edgeCount&&edgeSum/edgeCount<110;
        if(invert)for(int y=0;y<ch;++y)for(int x=0;x<cw;++x){
            auto& v=crop[size_t(y+border)*ww+x+border];v=255-v;
        }
        auto run=[&](std::vector<uint8_t> const& image,int mode,std::vector<SurfaceText>& out){
            std::vector<SurfaceText> found;
            bool ok=recognition.portable.nativeAvailable()&&recognition.portable.recognize(image.data(),ww,hh,ww,found,mode);
            if((!ok||found.empty())&&recognition.engine){
                try{std::vector<SurfaceText> alt;if(recognition.windowsRecognize(image.data(),ww,hh,ww,alt)&&!alt.empty()){
                    found=std::move(alt);ok=true;}}catch(...){recognition.engine=nullptr;}
            }
            if(!ok&&recognition.portable.cliAvailable()){found.clear();ok=recognition.portable.recognizeCli(image.data(),ww,hh,ww,found);}
            for(auto& row:found){
                auto mx=[&](LONG v,bool end){double n=double(v-border)*w/cw;return std::clamp<LONG>(region.left+LONG(end?std::ceil(n):std::floor(n)),region.left,region.right);};
                auto my=[&](LONG v,bool end){double n=double(v-border)*h/ch;return std::clamp<LONG>(region.top+LONG(end?std::ceil(n):std::floor(n)),region.top,region.bottom);};
                row.bounds={mx(row.bounds.left,false),my(row.bounds.top,false),mx(row.bounds.right,true),my(row.bounds.bottom,true)};
                row.detectorScore=score;recognition.mergeLine(out,std::move(row),false,job.masks);
            }
            return ok;
        };
        auto credible=[](auto const& row){return roots::surface::translationCandidate(row.text,row.confidence,true,row.detectorScore);};
        auto merit=[&](std::vector<SurfaceText> const& result){
            double value=0;
            for(auto const& row:result){
                if(!credible(row))continue;
                auto e=roots::surface::textEvidence(row.text);
                value+=std::min<unsigned>(e.letters,24)*(1.+std::max(0.f,row.confidence)/100.)
                    +std::min<unsigned>(e.cjk,24)*.5;
            }
            return value;
        };
        const bool largeTitle=score>=.60f&&h>=64;
        const int mode=w>=h*1.5?7:11;
        // A bright title on animated scenery often needs the opposite
        // polarity from the average border. Try isolated light ink first
        // on large detector boxes; never assume the border is uniform.
        bool ok=false;
        if(!largeTitle){
            ok=run(crop,mode,rows);
            if(std::any_of(rows.begin(),rows.end(),credible))return true;
        }
        if(!currentJob(job))return ok;
        double total=0;for(int i=0;i<256;++i)total+=double(i)*histogram[i];
        unsigned n=unsigned(cw*ch),lo=0;double sum=0,best=-1;int threshold=128;
        for(int i=0;i<255;++i){lo+=histogram[i];sum+=double(i)*histogram[i];if(!lo||lo==n)continue;
            double d=sum/lo-(total-sum)/(n-lo),variance=double(lo)*(n-lo)*d*d;
            if(variance>best){best=variance;threshold=i;}}
        auto thresholdPass=[&](bool light,int cut,int segmentation){
            if(!currentJob(job))return;
            std::vector<uint8_t> binary(size_t(ww)*hh,255);
            for(int y=0;y<ch;++y)for(int x=0;x<cw;++x){
                auto at=size_t(y+border)*ww+x+border;
                int original=invert?255-crop[at]:crop[at];
                binary[at]=(light?original>=cut:original<=cut)?0:255;
            }
            std::vector<SurfaceText> found;
            ok=run(binary,segmentation,found)||ok;
            if(merit(found)>merit(rows)||(rows.empty()&&!found.empty()))rows=std::move(found);
        };
        // Isolate the cream/white strokes of title logos against scenery.
        // Use both polarities for weak crops, not just the border's polarity.
        unsigned p=0;int upper=255;
        for(int i=255;i>=0;--i){p+=histogram[i];if(p>=n/4){upper=i;break;}}
        if(largeTitle){
            thresholdPass(true,std::clamp(std::max(threshold+12,upper-12),120,248),mode);
            if(currentJob(job)){
                std::vector<SurfaceText> raw;ok=run(crop,mode,raw)||ok;
                if(merit(raw)>merit(rows)||(rows.empty()&&!raw.empty()))rows=std::move(raw);
            }
        }
        if(merit(rows)==0)thresholdPass(invert,threshold,mode);
        if(merit(rows)==0)thresholdPass(!invert,threshold,mode);
        if(merit(rows)==0&&largeTitle)thresholdPass(true,std::clamp(std::max(threshold+12,upper-12),120,248),13);
        return ok;
    }
    void publishCrop(Job const& job,std::vector<SurfaceText> const& rows){
        if(rows.empty()||GetForegroundWindow()!=job.source)return;
        Discovery result;result.epoch=job.epoch;result.hash=job.hash;result.serial=job.serial;
        for(auto const& row:rows){
            auto pattern=roots::surface::makePattern(job.pixels->data.data(),job.pixels->width,
                job.pixels->height,job.pixels->width,pixelRect(row.bounds));
            result.candidates.push_back({row,pattern});
        }
        {
            std::lock_guard lock(workerGate);
            if(stopping||job.epoch!=captureEpoch)return;
            if(completed.size()>=256)completed.pop_front();
            completed.push_back(std::move(result)); // do not overwrite another worker's results
            debugJob(job,[&](DebugSnapshot& d){if(d.result==job.serial)d.lines+=static_cast<unsigned>(rows.size());});
        }
        // A quiet source may not publish another frame after OCR finishes.
        // Prompt the owner to admit completed results without waiting for a timer.
        if(wakeResults)wakeResults();else if(wakeOwner)wakeOwner();
    }
    void cropStatsLocked(uint64_t epoch){
        if(debug)debug->change(epoch,[&](DebugSnapshot& d){
            d.cropQueued=static_cast<unsigned>(std::count_if(cropQueue.begin(),cropQueue.end(),[&](auto const& x){return x.job->epoch==epoch;}));
            d.cropActive=static_cast<unsigned>(std::count_if(activeCrops.begin(),activeCrops.end(),[&](auto const& x){return x.job->epoch==epoch;}));
        });
    }
    void cropLoop(){
        const auto hr=RoInitialize(RO_INIT_MULTITHREADED);
        if(FAILED(hr))return;
        try{
            RecognitionEngine recognition;
            for(;;){
                CropTask task;
                {
                    std::unique_lock lock(workerGate);
                    cropWake.wait(lock,[&]{return stopping||!cropQueue.empty();});
                    if(stopping)break;
                    task=std::move(cropQueue.front());cropQueue.pop_front();activeCrops.push_back(task);
                    cropStatsLocked(task.job->epoch);
                }
                auto const& job=*task.job;
                std::vector<SurfaceText> rows;
                try{
                    if(currentJob(job)){
                        if(task.full){
                            // A regional detector failure must not turn into
                            // unrestricted OCR of the rest of the screen.
                            recognition.scan(job.source,*job.pixels,rows,job.masks,false,task.bounds);
                            if(!task.neural&&currentJob(job))debugJob(job,[&](DebugSnapshot& d){
                                if(d.result>job.serial)return;
                                if(d.result!=job.serial){d.result=job.serial;d.found.clear();d.detectorMs=0;d.crops=d.lines=0;}
                                d.resultTick=GetTickCount64();d.fallback=true;
                                for(auto const& row:rows)if(d.found.size()<256)d.found.push_back({row.bounds,uint64_t(d.found.size()+1)});
                                d.total=static_cast<unsigned>(d.found.size());
                            });
                        }else recognizeCrop(recognition,job,task.bounds,task.score,rows);
                        if(currentJob(job))publishCrop(job,rows);
                    }
                }catch(...){std::cerr<<"Surface: discovery crop failed\n";}
                {
                    std::lock_guard lock(workerGate);
                    activeCrops.erase(std::remove_if(activeCrops.begin(),activeCrops.end(),[&](auto const& t){return t.id==task.id;}),activeCrops.end());
                    if(job.epoch==captureEpoch){
                        if(!task.full){
                            ++cropAttempts;
                            const bool usable=std::any_of(rows.begin(),rows.end(),[](auto const& row){
                                return roots::surface::translationCandidate(row.text,row.confidence,true,row.detectorScore);
                            });
                            if(rows.empty())++cropEmpty;else if(!usable)++cropWeak;else ++cropCredible;
                        }
                        cropStatsLocked(job.epoch);
                        debugJob(job,[&](DebugSnapshot& d){if(d.result==job.serial&&!task.full)++d.crops;});
                    }
                }
            }
        }catch(...){std::cerr<<"Surface: crop worker unavailable\n";}
        RoUninitialize();
    }
    void discoveryLoop(){
        const auto hr=RoInitialize(RO_INIT_MULTITHREADED);
        if(FAILED(hr)){std::cerr<<"Surface: discovery worker WinRT unavailable\n";return;}
        try{
            roots::surface::TextDetector detector;
            for(;;){
                Job job;
                {
                    std::unique_lock lock(workerGate);
                    workerWake.wait(lock,[&]{return stopping||pending.has_value();});
                    if(stopping)break;
                    job=std::move(*pending);pending.reset();
                    debugJob(job,[&](DebugSnapshot& d){d.active=job.serial;d.queued=0;
                        d.phase=detector.available()?DebugPhase::detecting:DebugPhase::fullOcr;
                        d.reason=reasonName(job.reason);d.backend=detector.available()?L"PP-OCRv6 Medium":L"OCR fallback";});
                }
                struct Finish {Impl* self;Job const& job;bool failed=false;~Finish(){
                    self->debugJob(job,[&](DebugSnapshot& d){if(d.active==job.serial){d.active=0;d.phase=failed?DebugPhase::failed:DebugPhase::idle;}});
                }} finish{this,job};
                try{
                    if(!currentJob(job))continue;
                    // Release reduced BGR inputs from the shared OCR snapshot;
                    // all crop workers reuse the same immutable luminance.
                    auto inputs=std::move(job.inputs);job.inputs.clear();
                    auto shared=std::make_shared<const Job>(job);
                    unsigned skipped=0,queued=0,failedRegions=0;
                    auto priority=[](CropTask const& task){
                        if(task.full)return 0;
                        const int tier=task.score>=.80f?3:task.score>=.65f?2:1;
                        const bool quick=task.bounds.bottom-task.bounds.top<64&&
                            uint64_t(task.bounds.right-task.bounds.left)*(task.bounds.bottom-task.bounds.top)<65536;
                        // Reserve the front of the crop queue for newly
                        // appearing text, not periodic full-scene recovery.
                        const bool recovery=task.job->reason==roots::surface::RegionTrigger::recovery;
                        const bool local=!task.job->full;
                        return tier*2+int(quick)+(recovery?0:local?12:8);
                    };
                    auto earlier=[&](CropTask const& a,CropTask const& b){return priority(a)>priority(b);};
                    for(auto& input:inputs){
                        if(!currentJob(job))break;
                        auto started=TrackClock::now();
                        std::vector<roots::surface::DetectedRegion> regions;
                        const bool detected=detector.available()&&detector.detect(input.image,regions);
                        input.image={};
                        if(!currentJob(job))break;
                        const RECT scope=winRect(input.bounds);
                        std::vector<roots::surface::DetectedRegion> safe;
                        for(auto candidate:regions){
                            // The model returns crop-local physical pixels.
                            // Validate before converting to retained source space.
                            auto source=roots::surface::mapDetectionToSource(input.bounds,candidate.bounds);
                            if(!source)continue;
                            // Recover text clipped by an artificial detector ROI
                            // edge using the retained safe, native-resolution image.
                            const RECT original=winRect(*source);
                            if(std::any_of(job.masks.begin(),job.masks.end(),[&](auto const& m){return overlaps(m,original);}))continue;
                            auto expanded=roots::surface::extendClippedText(*source,input.bounds,
                                job.pixels->width,job.pixels->height);
                            const RECT context=winRect(expanded);
                            candidate.bounds=std::any_of(job.masks.begin(),job.masks.end(),
                                [&](auto const& m){return overlaps(m,context);})?*source:expanded;
                            safe.push_back(candidate);
                        }
                        if(detected)debugJob(job,[&](DebugSnapshot& d){
                            if(d.result!=job.serial){
                                d.result=job.serial;d.fallback=false;d.found.clear();d.crops=d.lines=0;d.detectorMs=0;
                            }
                            d.resultTick=GetTickCount64();
                            d.detectorMs+=static_cast<unsigned>(std::chrono::duration_cast<std::chrono::milliseconds>(TrackClock::now()-started).count());
                            for(auto const& candidate:safe)if(d.found.size()<256)
                                d.found.push_back({winRect(candidate.bounds),uint64_t(d.found.size()+1)});
                            d.total=static_cast<unsigned>(d.found.size());
                        });
                        else ++failedRegions;
                        // Publish the OCR tasks for each finished detector ROI
                        // immediately, while the next ROI is still inferring.
                        std::vector<CropTask> incoming;
                        for(auto const& candidate:safe){RECT r=winRect(candidate.bounds);
                            auto const& p=*shared->pixels;
                            incoming.push_back({shared,r,candidate.score,false,true,0,
                                roots::surface::makePattern(p.data.data(),p.width,p.height,p.width,candidate.bounds)});
                        }
                        std::stable_sort(incoming.begin(),incoming.end(),earlier);
                        {
                            std::lock_guard lock(workerGate);
                            if(stopping||shared->epoch!=captureEpoch)break;
                            auto equivalent=[&](CropTask const& old,CropTask const& next){
                                if(old.full||old.job->epoch!=shared->epoch||RecognitionEngine::overlapFraction(old.bounds,next.bounds)<.82)return false;
                                if(old.job->hash==shared->hash)return true;
                                auto const& p=*shared->pixels;
                                return roots::surface::shapeScore(old.pattern,p.data.data(),p.width,p.height,p.width,pixelRect(old.bounds))>=.85;
                            };
                            // Only a region actually searched by this model
                            // pass may invalidate an older pending crop. Never
                            // delete work from a different part of the window.
                            if(detected)cropQueue.erase(std::remove_if(cropQueue.begin(),cropQueue.end(),[&](auto const& t){
                                return !t.full&&t.job->epoch==shared->epoch&&t.job->serial<shared->serial&&
                                    roots::surface::containsRegion(input.bounds,pixelRect(t.bounds))&&
                                    std::none_of(incoming.begin(),incoming.end(),[&](auto const& r){return equivalent(t,r);});
                            }),cropQueue.end());
                            for(auto& task:incoming){RECT r=task.bounds;
                                if(std::any_of(shared->known.begin(),shared->known.end(),[&](auto const& old){
                                       return roots::surface::knownCoversProposal(pixelRect(old),pixelRect(r),
                                           shared->pixels->width,shared->pixels->height);
                                   })){++skipped;continue;}
                                auto waiting=std::find_if(cropQueue.begin(),cropQueue.end(),[&](auto const& t){return equivalent(t,task);});
                                if(waiting!=cropQueue.end()){
                                    task.id=waiting->id;*waiting=std::move(task);continue;
                                }
                                if(std::any_of(activeCrops.begin(),activeCrops.end(),[&](auto const& t){return equivalent(t,task);})){++skipped;continue;}
                                if(cropQueue.size()>=256)break;
                                task.id=++cropSerial;cropQueue.push_back(std::move(task));++queued;
                            }
                            // Empty successful model output is not an OCR
                            // fallback signal. Runtime failure uses only ROI.
                            if(!detected&&cropQueue.size()<256){
                                auto sameScope=[&](auto const& t){return t.full&&t.job->epoch==shared->epoch&&
                                    EqualRect(&t.bounds,&scope)!=FALSE;};
                                auto waiting=std::find_if(cropQueue.begin(),cropQueue.end(),sameScope);
                                if(waiting!=cropQueue.end()){
                                    auto id=waiting->id;*waiting={shared,scope,0.f,true,false,id};
                                }else if(std::none_of(activeCrops.begin(),activeCrops.end(),[&](auto const& t){
                                    return sameScope(t)&&t.job->hash==shared->hash;
                                }))cropQueue.push_back({shared,scope,0.f,true,false,++cropSerial});
                            }
                            std::stable_sort(cropQueue.begin(),cropQueue.end(),earlier);
                            cropStatsLocked(shared->epoch);cropWake.notify_all();
                        }
                    }
                    std::cerr<<"Surface: detector "<<(job.full?"full":"regional")<<" inputs "<<inputs.size()
                        <<"; queued "<<queued<<"; retained/skipped "<<skipped<<"; failed regions "<<failedRegions<<"; pool 4\n";
                }catch(...){finish.failed=true;std::cerr<<"Surface: discovery pass failed\n";}
            }
        }catch(...){std::cerr<<"Surface: discovery worker unavailable\n";}
        RoUninitialize();
    }
    void scheduleDiscovery(HWND hwnd,TrackClock::time_point now,roots::surface::FrameChangeMap const& dirty,
            roots::surface::FrameChangeMap const& lost){
        if(!dynamicPixels||!worker.joinable())return;
        const auto tick=uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count());
        activity.observe(dirty,lost,tick);
        if(debug)debug->change(captureEpoch,[&](DebugSnapshot& d){
            d.gpu=hardwareChangeMap;d.settling=activity.isSettling();d.motion=activity.pendingCount();d.stableMs=activity.settledFor(tick);
        });
        auto demand=activity.take(tick);
        if(demand.reason==roots::surface::RegionTrigger::none)return;
        Job job;job.source=hwnd;job.epoch=captureEpoch;job.hash=dynamicHash;job.serial=discoveryQueued+1;
        job.pixels=dynamicPixels;job.masks=dynamicMasks;job.reason=demand.reason;
        job.tiles=demand.tiles;job.full=demand.full;
        // Latest-frame mailbox, with spatial union. Do not discard pending
        // work for unrelated dirty tiles if inference is still busy.
        {
            std::lock_guard lock(workerGate);
            if(stopping)return;
            if(pending&&pending->epoch==job.epoch){
                roots::surface::mergeDiscoveryTiles(job.tiles,pending->tiles);
                job.full|=pending->full;
                if(pending->reason==roots::surface::RegionTrigger::recovery||
                   pending->reason==roots::surface::RegionTrigger::initial)job.reason=pending->reason;
                pending.reset();
            }
        }
        // If part of a known title or line changes, discover the whole line.
        // Hidden but recently verified bounds also supply context after a fade.
        std::vector<PixelRect> knownBounds;
        knownBounds.reserve(tracks.size());
        for(auto const& t:tracks)if(now-t.lastVerified<=std::chrono::seconds(2))
            knownBounds.push_back(pixelRect(t.row.bounds));
        roots::surface::includeKnownText(job.tiles,knownBounds,dynamicPixels->width,dynamicPixels->height);
        auto plan=roots::surface::planDiscovery(job.tiles,dynamicPixels->width,dynamicPixels->height,job.full);
        job.full=plan.full;
        if(plan.boxes.empty())return;
        for(auto box:plan.boxes){
            DetectorInput input;input.bounds=box;
            try{input.image=detectorImage(dynamicColor,box);}catch(...){}
            detectorInputPixels+=uint64_t(input.image.width)*input.image.height;
            job.inputs.push_back(std::move(input));++detectorInputs;
        }
        for(auto const& t:tracks)if(t.visible&&job.reason!=roots::surface::RegionTrigger::recovery&&
            regionRevisions.unchangedSince(pixelRect(t.row.bounds),dynamicPixels->width,dynamicPixels->height,t.recognizedRevision))
            job.known.push_back(t.row.bounds);
        // Skip only a locally unchanged OCR reading; a matching smaller
        // track never suppresses a wider detector proposal.
        const bool full=job.full;const auto reason=job.reason;
        {
            std::lock_guard lock(workerGate);
            if(stopping)return;
            if(debug)debug->change(captureEpoch,[&](DebugSnapshot& d){
                d.queued=job.serial;d.queuedReason=reasonName(reason);d.settling=activity.isSettling();
            });
            pending=std::move(job);
        }
        if(full)++fullJobs;else ++regionalJobs;
        switch(reason){
            case roots::surface::RegionTrigger::initial:
            case roots::surface::RegionTrigger::settled:++settledChecks;break;
            case roots::surface::RegionTrigger::trackLoss:++lossChecks;break;
            case roots::surface::RegionTrigger::deadline:++deadlineChecks;break;
            case roots::surface::RegionTrigger::recovery:++recoveryChecks;break;
            case roots::surface::RegionTrigger::localized:++localizedChecks;break;
            default:break;
        }
        ++discoveryQueued;workerWake.notify_one();
    }
    bool eligible(PixelRect rect)const{
        RECT r=winRect(rect);
        if(std::any_of(dynamicMasks.begin(),dynamicMasks.end(),[&](auto const& m){return overlaps(m,r);}))return false;
        OffsetRect(&r,dynamicDesktop.left,dynamicDesktop.top);return fullyOnMonitor(r);
    }
    std::optional<RECT> find(const TrackingPattern& pattern,RECT origin,
            std::vector<RECT> const* claimed=nullptr)const{
        auto const& p=*dynamicPixels;
        auto hit=roots::surface::locate(pattern,p.data.data(),p.width,p.height,p.width,pixelRect(origin),
            [&](PixelRect r){
                if(!eligible(r))return false;
                return !claimed||std::none_of(claimed->begin(),claimed->end(),[&](auto const& used){
                    return RecognitionEngine::overlapFraction(used,winRect(r))>=0.75;
                });
            });
        if(hit)return winRect(*hit);
        return {};
    }
    bool advanceTracks(bool fresh,bool sameFrame,TrackClock::time_point now,
            roots::surface::FrameChangeMap const& dirty,roots::surface::FrameChangeMap& lostTiles){
        bool changed=false;
        if(fresh){
            ++framesTracked;
            std::vector<RECT> claimed;
            std::vector<bool> wasVisible;
            auto const& p=*dynamicPixels;
            auto assign=[&](Track& t,RECT bounds){
                if(!EqualRect(&t.row.bounds,&bounds)){++moves;changed=true;}
                t.visible=true;t.row.bounds=bounds;t.row.retained=true;t.lastVerified=now;
                claimed.push_back(bounds);
            };
            // Stationary matches have priority. Two old identical labels must
            // never both bind to one surviving region after a scroll/deletion.
            for(auto& t:tracks){
                wasVisible.push_back(t.visible);t.visible=false;
                auto r=pixelRect(t.row.bounds);
                const bool locallyUnchanged=wasVisible.back()&&
                    (sameFrame||!roots::surface::touchesDirty(dirty,r,p.width,p.height));
                if(eligible(r)&&(locallyUnchanged||
                   roots::surface::shapeScore(t.pattern,p.data.data(),p.width,p.height,p.width,r)>=(t.row.detectorScore>=.65f?.80:.90))&&
                   std::none_of(claimed.begin(),claimed.end(),[&](auto const& used){
                       return RecognitionEngine::overlapFraction(used,t.row.bounds)>=0.75;
                   }))assign(t,t.row.bounds);
            }
            for(size_t i=0;i<tracks.size();++i){
                auto& t=tracks[i];
                if(!t.visible){if(auto match=find(t.pattern,t.row.bounds,&claimed))assign(t,*match);}
                if(wasVisible[i]!=t.visible){changed=true;if(!t.visible){
                    ++misses;
                    if(!lostTiles.includeRect(pixelRect(t.row.bounds),p.width,p.height))lostTiles=roots::surface::allDiscoveryTiles();
                }}
            }
        }else for(auto& t:tracks)if(t.visible)t.lastVerified=now;
        tracks.erase(std::remove_if(tracks.begin(),tracks.end(),[&](auto const& t){
            return !t.visible&&now-t.lastVerified>std::chrono::seconds(5);
        }),tracks.end());
        std::deque<Discovery> results;
        {std::lock_guard lock(workerGate);results.swap(completed);}
        for(auto& value:results){
        auto* result=&value;
        if(result->epoch!=captureEpoch)continue;
        ++discoveryReceived;recognizedRows+=result->candidates.size();
        for(auto& item:result->candidates){
            // If the source has not changed since OCR, its own bounds are
            // authoritative. For delayed discovery use approximate shape motion.
            std::optional<RECT> match;
            const bool localFresh=result->hash==dynamicHash||
                regionRevisions.unchangedSince(pixelRect(item.row.bounds),dynamicPixels->width,dynamicPixels->height,result->hash);
            if(localFresh&&eligible(pixelRect(item.row.bounds)))match=item.row.bounds;
            else{
                auto const& p=*dynamicPixels;
                if(item.row.detectorScore>=.65f&&eligible(pixelRect(item.row.bounds))&&
                   roots::surface::shapeScore(item.pattern,p.data.data(),p.width,p.height,p.width,pixelRect(item.row.bounds))>=.76)
                    match=item.row.bounds;
                else match=find(item.pattern,item.row.bounds);
            }
            if(!match){++unmatchedRows;continue;}
            item.row.bounds=*match;
            // Revive an existing identity after a momentary shape miss,
            // but only when new OCR has independently confirmed its content
            // and current geometry. Hidden tracks never paint stale pixels.
            auto same=std::find_if(tracks.begin(),tracks.end(),[&](auto const& t){
                return t.row.text==item.row.text&&RecognitionEngine::overlapFraction(t.row.bounds,*match)>=.65;
            });
            auto prior=std::find_if(tracks.begin(),tracks.end(),[&](auto const& t){
                return t.visible&&RecognitionEngine::overlapFraction(t.row.bounds,*match)>=0.75;
            });
            if(same!=tracks.end()&&(prior==tracks.end()||prior==same)){
                if(result->serial<same->recognizedSerial)continue;
                auto id=same->row.trackingId;
                bool moved=!EqualRect(&same->row.bounds,&*match);
                if(moved)++moves;
                changed|=moved||!same->visible;
                item.row.confidence=std::max(same->row.confidence,item.row.confidence);
                item.row.detectorScore=std::max(same->row.detectorScore,item.row.detectorScore);
                same->row=std::move(item.row);same->row.trackingId=id;same->row.retained=false;
                same->visible=true;same->lastVerified=now;
                same->recognizedRevision=localFresh?dynamicHash:result->hash;
                same->recognizedSerial=result->serial;
                auto const& p=*dynamicPixels;
                same->pattern=roots::surface::makePattern(p.data.data(),p.width,p.height,p.width,pixelRect(same->row.bounds));
                continue;
            }
            if(prior!=tracks.end()){
                // A late crop must never overwrite a more recent reading.
                if(result->serial<prior->recognizedSerial)continue;
                const bool priorUnchanged=regionRevisions.unchangedSince(pixelRect(prior->row.bounds),
                    dynamicPixels->width,dynamicPixels->height,prior->recognizedRevision);
                // Preserve the full unchanged title if a small rediscovery
                // reads only a substring. Changed titles can be replaced,
                // including by shorter new names, without the old confidence gate.
                if(priorUnchanged&&prior->row.text.size()>item.row.text.size()&&
                   prior->row.text.find(item.row.text)!=std::wstring::npos&&
                   roots::surface::containsRegion(pixelRect(prior->row.bounds),pixelRect(*match)))continue;
                if(priorUnchanged&&!localFresh&&(item.row.confidence<0||item.row.confidence<prior->row.confidence+12.f))continue;
                if(same!=tracks.end()){
                    auto id=same->row.trackingId;
                    if(prior!=same)prior->visible=false;
                    same->row=std::move(item.row);same->row.trackingId=id;same->row.retained=false;
                    same->visible=true;same->lastVerified=now;
                    same->recognizedRevision=localFresh?dynamicHash:result->hash;
                    same->recognizedSerial=result->serial;
                    auto const& p=*dynamicPixels;
                    same->pattern=roots::surface::makePattern(p.data.data(),p.width,p.height,p.width,pixelRect(same->row.bounds));
                    changed=true;continue;
                }
                tracks.erase(prior);
            }
            if(tracks.size()>=512)continue;
            item.row.trackingId=++nextTrack;item.row.retained=false;
            tracks.push_back({std::move(item.row),item.pattern,now,true,
                localFresh?dynamicHash:result->hash,result->serial});++admittedRows;changed=true;
        }
        }
        return changed;
    }
    bool readDynamic(HWND hwnd,std::vector<SurfaceText>& output,RECT& desktopBounds,
            const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic){
        desktopBounds={};output.clear();
        if(!semantic){state="dynamic-safety-query-unavailable";return false;}
        DWORD affinity=0;
        if(GetWindowDisplayAffinity(hwnd,&affinity)&&affinity!=WDA_NONE){reset();state="source-protected";return false;}
        if(window!=hwnd&&!begin(hwnd))return false;
        Direct3D11CaptureFrame frame{nullptr};
        bool sawStale=false;
        roots::surface::FrameChangeMap nativeDirty;
        unsigned dirtyCount=0,acquired=0;
        bool nativeReportsValid=nativeDirtySupported;
        bool drained=false;
        int64_t latestFrameTime=lastNativeTime;
        uint64_t noticeSnapshot=lastNativeNotice;
        // A free-threaded WGC pool can contain old buffered frames when UIA
        // takes longer than expected. Drain them and wait briefly for a
        // replacement, rather than invalidating discovery on every old frame.
        auto takeFresh=[&](int attempts){
            for(int attempt=0;attempt<attempts;++attempt){
                if(GetForegroundWindow()!=hwnd)break;
                drained=false;
                for(int i=0;i<2;++i){
                    auto next=pool.TryGetNextFrame();if(!next){drained=true;break;}
                    ++acquired;
                    if(nativeReportsValid){
                        const int64_t stamp=next.SystemRelativeTime().count();
                        if(stamp<=latestFrameTime||
                           !roots::surface::accumulateNativeDirtyRegions(next,size.Width,size.Height,nativeDirty,dirtyCount))
                            nativeReportsValid=false;
                        latestFrameTime=stamp;
                    }
                    if(frame)frame.Close();frame=next;
                }
                if(frameNotices)noticeSnapshot=frameNotices->load(std::memory_order_acquire);
                if(frame){
                    LARGE_INTEGER q{},frequency{};bool timely=false;
                    if(QueryPerformanceCounter(&q)&&QueryPerformanceFrequency(&frequency)&&frequency.QuadPart>0){
                        const double age=double(q.QuadPart)/frequency.QuadPart-double(frame.SystemRelativeTime().count())/10000000.0;
                        timely=age>=-0.05&&age<=0.35;
                    }
                    if(timely)return;
                    ++staleFrameCount;sawStale=true;frame.Close();frame=nullptr;
                }
                // Quiet, already verified sources need no polling wait.
                if(!sawStale&&dynamicPixels)break;
                if(attempt+1<attempts)Sleep(15);
            }
        };
        takeFresh(dynamicPixels?5:12);
        if(!frame&&(sawStale||(!dynamicPixels&&++staleFrames>=3))){
            // A stale or starved pool can stay quiet indefinitely. Reattach
            // once and obtain a new frame under the current safety inspection.
            ++recaptures;
            if(!begin(hwnd))return false;
            sawStale=false;nativeReportsValid=false;acquired=0;takeFresh(12);
            if(!frame){state="dynamic-recapture-pending";return false;}
        }
        bool fresh=false,reprojected=false,sameFrame=false;
        roots::surface::FrameChangeMap dirtyForDiscovery;
        if(frame){
            staleFrames=0;
            const auto actual=frame.ContentSize();
            if(actual.Width!=size.Width||actual.Height!=size.Height){
                frame.Close();invalidateDynamic();havePresentation=false;
                if(!fits(actual)){reset();state="window-over-pixel-budget";return false;}
                size=actual;pool.Recreate(device,DirectXPixelFormat::B8G8R8A8UIntNormalized,2,size);
                state="resized";return false;
            }
            const RECT before=screenBounds(hwnd);
            if(IsRectEmpty(&before)||GetForegroundWindow()!=hwnd){frame.Close();invalidateDynamic();state="source-changed";return false;}
            std::vector<RECT> frameMasks;
            for(RECT mask:masks){OffsetRect(&mask,-before.left,-before.top);InflateRect(&mask,8,8);frameMasks.push_back(mask);}
            bool handled=false,partialMutation=false;
            std::optional<roots::surface::FrameChangeMap> exactDelta;
            const bool fullMonitor=fullyOnMonitor(before);
            // The GPU baseline contains raw source texture pixels, so use it
            // only for completely visible frames with no sensitive masks.
            // A changed mask invalidates the old snapshot and all OCR work.
            bool masksSame=frameMasks.size()==dynamicMasks.size();
            if(masksSame)for(auto const& m:frameMasks)if(std::none_of(dynamicMasks.begin(),dynamicMasks.end(),
                [&](auto const& old){return EqualRect(&m,&old)!=FALSE;})){masksSame=false;break;}
            if(dynamicPixels&&!masksSame)invalidateDynamic();
            const bool gpuEligible=fullMonitor&&frameMasks.empty();
            com_ptr<ID3D11Texture2D> native;
            if(fullMonitor){
                try{
                    auto access=frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
                    check_hresult(access->GetInterface(__uuidof(ID3D11Texture2D),native.put_void()));
                }catch(...){native=nullptr;}
            }
            if(!gpuEligible||!native){frameChanges.resetReference();nativeReferenceValid=false;}
            const auto comparisonTime=TrackClock::now();
            // Native metadata is preferred only when its delivery history
            // agrees with the admitted baseline. Coalesced/dropped or racing
            // notifications, stale frames and periodic exact audits use the
            // independent GPU reference comparison instead.
            const bool nativeContinuity=nativeDirtySupported&&nativeReportsValid&&nativeReferenceValid&&
                drained&&!sawStale&&acquired>0&&noticeSnapshot>=lastNativeNotice&&
                noticeSnapshot-lastNativeNotice==acquired&&lastNativeTime>0&&latestFrameTime>lastNativeTime&&
                lastExactChangeCheck!=TrackClock::time_point{}&&
                comparisonTime-lastExactChangeCheck<std::chrono::seconds(1);
            bool nativeUsed=false;
            bool exactCompared=false;
            if(gpuEligible&&native&&dynamicPixels&&dynamicColor&&EqualRect(&before,&dynamicDesktop)){
                auto reuseQuiet=[&]{
                    const bool semanticSame=semantic->size()==lastSemantic.size()&&
                        std::all_of(semantic->begin(),semantic->end(),[&](auto const& row){
                            return std::any_of(lastSemantic.begin(),lastSemantic.end(),[&](auto const& old){return row==old;});
                        });
                    fresh=!havePresentation||!semanticSame;sameFrame=true;handled=true;hardwareChangeMap=true;
                };
                auto updateRegions=[&](std::vector<roots::surface::PixelRect> const& regions,bool metadata){
                    std::vector<roots::surface::ColorPatch> patches;
                    if(!frameChanges.readPatches(native.get(),regions,patches))return false;
                    if(metadata){
                        // Native reports do not provide opacity information.
                        // Preserve the existing grayscale conversion contract
                        // by accepting only fully opaque changed patches.
                        for(auto const& patch:patches)for(size_t i=3;i<patch.bgra.size();i+=4)
                            if(patch.bgra[i]!=255)return false;
                    }
                    const RECT verified=screenBounds(hwnd);
                    if(GetForegroundWindow()!=hwnd||!EqualRect(&verified,&before))return false;
                    auto pixels=dynamicPixels.use_count()==1?std::const_pointer_cast<Pixels>(dynamicPixels):
                        std::make_shared<Pixels>(*dynamicPixels);
                    partialMutation=true;
                    applyColorPatches(dynamicColor,*pixels,patches);
                    // Partial metadata updates must not replace unreported
                    // pixels in the GPU reference, or a later exact audit
                    // could not detect missed changes.
                    nativeReferenceValid=metadata?frameChanges.commitPatches(native.get(),regions):frameChanges.commit(native.get());
                    if(!nativeReferenceValid)return false;
                    dynamicPixels=std::move(pixels);++dynamicHash;
                    hardwareChangeMap=true;fresh=true;sameFrame=false;
                    handled=true;
                    for(auto const& region:regions)
                        if(!dirtyForDiscovery.includeRect(region,actual.Width,actual.Height))
                            dirtyForDiscovery=roots::surface::allDiscoveryTiles();
                    for(auto const& patch:patches)patchBytes+=patch.bgra.size();
                    return true;
                };
                if(nativeContinuity){
                    if(nativeDirty.empty()){
                        reuseQuiet();nativeUsed=true;++nativeQuietFrames;
                    }else if(auto regions=nativeDirty.partial(actual.Width,actual.Height,false);regions&&!regions->empty()){
                        try{
                            if(updateRegions(*regions,true)){nativeUsed=true;++nativePartialFrames;}
                        }catch(...){frameChanges.resetReference();nativeReferenceValid=false;}
                    }
                }
                if(!handled){
                    if(nativeDirtySupported)++nativeFallbackFrames;
                    roots::surface::FrameChangeMap delta;
                    bool compared=false;
                    try{compared=frameChanges.compare(native.get(),delta);}catch(...){frameChanges.resetReference();nativeReferenceValid=false;}
                    if(compared){
                        exactCompared=true;exactDelta=delta;
                        if(delta.empty()&&!partialMutation){
                            reuseQuiet();++gpuQuietFrames;
                        }else if(auto regions=delta.partial(actual.Width,actual.Height);!partialMutation&&regions&&!regions->empty()){
                            try{if(updateRegions(*regions,false))++gpuPartialFrames;}
                            catch(...){frameChanges.resetReference();nativeReferenceValid=false;}
                        }
                    }
                }
            }
            if(!handled){
                // Unsupported adapter/format, protected masks, geometry
                // change, large changes or any failure: original read path.
                auto bitmap=SoftwareBitmap::CreateCopyFromSurfaceAsync(frame.Surface()).get();
                auto gray=SoftwareBitmap::Convert(bitmap,BitmapPixelFormat::Gray8);
                auto pixels=std::make_shared<Pixels>(gray);gray.Close();
                const RECT after=screenBounds(hwnd);
                if(!EqualRect(&before,&after)||pixels->width!=size.Width||pixels->height!=size.Height||
                   GetForegroundWindow()!=hwnd||!clipToDisplays(*pixels,before)){
                    bitmap.Close();frame.Close();invalidateDynamic();state="geometry-changed";return false;
                }
                for(auto const& mask:frameMasks)pixels->fill(mask);
                auto color=safeColor(bitmap,before,frameMasks);bitmap.Close();
                const RECT verified=screenBounds(hwnd);
                if(!EqualRect(&before,&verified)||GetForegroundWindow()!=hwnd){
                    color.Close();frame.Close();invalidateDynamic();state="geometry-changed";return false;
                }
                bool gpuReference=false;
                if(gpuEligible&&native){
                    try{gpuReference=frameChanges.commit(native.get());}catch(...){frameChanges.resetReference();}
                }
                nativeReferenceValid=gpuReference;
                exactCompared=true;
                // Even when the GPU partial-read budget is exceeded, retain
                // its exact tile mask for regional discovery. With no reliable
                // map, compare the old and new *redacted* luminance tiles.
                if(!dynamicPixels||dynamicPixels->width!=pixels->width||dynamicPixels->height!=pixels->height||partialMutation){
                    dirtyForDiscovery=roots::surface::allDiscoveryTiles();hardwareChangeMap=false;
                }else if(exactDelta){
                    dirtyForDiscovery=*exactDelta;hardwareChangeMap=true;
                }else{
                    dirtyForDiscovery=roots::surface::compareDiscoveryGray(dynamicPixels->data.data(),
                        pixels->data.data(),pixels->width,pixels->height);hardwareChangeMap=false;
                }
                if(!gpuReference)frameChanges.resetReference();
                sameFrame=dynamicPixels&&dirtyForDiscovery.empty();
                if(!sameFrame)++dynamicHash;
                if(dynamicColor)dynamicColor.Close();
                dynamicColor=color;dynamicPixels=std::move(pixels);dynamicDesktop=before;dynamicMasks=std::move(frameMasks);
                fresh=true;++fullFrameReads;
            }
            // Every admitted frame establishes the next notice/time
            // boundary. A metadata failure is never treated as no change.
            if(frameNotices)lastNativeNotice=noticeSnapshot;
            lastNativeTime=frame.SystemRelativeTime().count();
            if(exactCompared&&!nativeUsed)lastExactChangeCheck=comparisonTime;
            frame.Close();
        }else{
            const RECT nowBounds=screenBounds(hwnd);
            if(!dynamicPixels){state="waiting-for-fresh-frame";return false;}
            bool safe=GetForegroundWindow()==hwnd&&!IsRectEmpty(&nowBounds)&&
                nowBounds.right-nowBounds.left==dynamicDesktop.right-dynamicDesktop.left&&
                nowBounds.bottom-nowBounds.top==dynamicDesktop.bottom-dynamicDesktop.top&&
                masks.size()==lastMasks.size()&&semantic->size()==lastSemantic.size();
            const LONG dx=nowBounds.left-dynamicDesktop.left,dy=nowBounds.top-dynamicDesktop.top;
            if(safe&&(dx||dy)){
                // A quiet WGC window can move without publishing new pixels.
                // Reproject only fully visible windows of the same size/DPI
                // with the exact same relative safety and semantic geometry.
                safe=fullyOnMonitor(dynamicDesktop)&&fullyOnMonitor(nowBounds)&&
                    MonitorFromRect(&dynamicDesktop,MONITOR_DEFAULTTONULL)==MonitorFromRect(&nowBounds,MONITOR_DEFAULTTONULL);
            }
            if(safe)for(auto const& m:masks)if(std::none_of(lastMasks.begin(),lastMasks.end(),[&](RECT old){
                OffsetRect(&old,dx,dy);return EqualRect(&old,&m)!=FALSE;
            })){safe=false;break;}
            if(safe)for(auto const& row:*semantic)if(std::none_of(lastSemantic.begin(),lastSemantic.end(),
                [&](auto const& old){RECT r=old.bounds;OffsetRect(&r,dx,dy);
                    return old.text==row.text&&EqualRect(&r,&row.bounds)!=FALSE;})){safe=false;break;}
            if(!safe){reset();state="dynamic-safety-invalidated";return false;}
            if(dx||dy){dynamicDesktop=nowBounds;reprojected=true;}
        }
        auto now=TrackClock::now();
        roots::surface::FrameChangeMap lostTiles;
        regionRevisions.update(dirtyForDiscovery,dynamicHash);
        const bool changed=advanceTracks(fresh,sameFrame,now,dirtyForDiscovery,lostTiles);
        scheduleDiscovery(hwnd,now,dirtyForDiscovery,lostTiles);
        if(fresh||changed||reprojected||!havePresentation){
            for(auto const& t:tracks)if(t.visible)output.push_back(t.row);
            styles(dynamicColor,output,semantic,dynamicDesktop,dynamicMasks);
        }else{
            // No frame change: keep the existing styled scene rather than
            // rebuild its glyph layouts or resample the color bitmap.
            output=lastOptical;
            for(auto& row:output)row.retained=true;
            for(auto& row:*semantic){
                auto prior=std::find_if(lastSemantic.begin(),lastSemantic.end(),[&](auto const& old){return old==row;});
                if(prior!=lastSemantic.end())row.style=prior->style;
            }
        }
        const RECT verified=screenBounds(hwnd);
        if(GetForegroundWindow()!=hwnd||!EqualRect(&verified,&dynamicDesktop)){
            invalidateDynamic();output.clear();state="geometry-changed";return false;
        }
        rememberPresentation(output,dynamicDesktop,masks,semantic);desktopBounds=dynamicDesktop;
        state=fresh?"dynamic-tracked":"quiet-retained";
        if(now-lastTrackingReport>=std::chrono::seconds(5)){
            lastTrackingReport=now;
            std::cerr<<"Surface: tracking frames "<<framesTracked<<"; visible "<<output.size()
                <<"; registry "<<tracks.size()<<"; moved "<<moves<<"; lost "<<misses
                <<"; discovery queued "<<discoveryQueued<<"; completed "<<discoveryReceived
                <<"; OCR rows "<<recognizedRows<<"; admitted "<<admittedRows<<"; shape unmatched "<<unmatchedRows
                <<"; stale frames "<<staleFrameCount<<"; recaptures "<<recaptures
                <<"; activity "<<(hardwareChangeMap?"native/GPU":"CPU")<<"; settled "<<settledChecks
                <<"; motion deadlines "<<deadlineChecks<<"; recovery "<<recoveryChecks<<"; urgent track loss "<<lossChecks
                <<"; localized checks "<<localizedChecks
                <<"; regional jobs "<<regionalJobs<<"; full jobs "<<fullJobs
                <<"; detector inputs prepared "<<detectorInputs<<"; detector input pixels prepared "<<detectorInputPixels
                <<"; native unchanged "<<nativeQuietFrames<<"; native partial "<<nativePartialFrames
                <<"; native fallback "<<nativeFallbackFrames<<"; GPU unchanged "<<gpuQuietFrames<<"; GPU partial "<<gpuPartialFrames
                <<"; full frame reads "<<fullFrameReads<<"; patch bytes "<<patchBytes<<"\n";
            {std::lock_guard lock(workerGate);std::cerr<<"Surface: OCR crop outcomes "<<cropAttempts<<"; empty "<<cropEmpty<<"; weak "<<cropWeak<<"; credible "<<cropCredible<<"\n";}
        }
        return true;
    }
    bool read(HWND hwnd,std::vector<SurfaceText>& output,RECT& desktopBounds,const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic) {
        if(live)return readDynamic(hwnd,output,desktopBounds,masks,semantic);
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
            haveFingerprint=false;havePresentation=false;lastOptical.clear();lastSemantic.clear();tracked.clear();if(recognizer){recognizer->lastDetail={};recognizer->detailRegion=0;}state="resized";return false;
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
        recognizer->filtered=recognizer->recovered=carried=0;
        if(identical){
            state="unchanged";
            if(!semantic){bitmap.Close();return false;}
            output=lastOptical;
            // Fresh pixels with an identical fingerprint permit one scheduled
            // detail crop without repeating the full-screen OCR pass.
            recognizer->recoverDetail(pixels,output,frameMasks);
            styles(bitmap,output,semantic,before,frameMasks);
            bitmap.Close();
            const RECT verified=screenBounds(hwnd);
            if(!EqualRect(&before,&verified)||GetForegroundWindow()!=hwnd){output.clear();return false;}
            rememberPresentation(output,before,masks,semantic);
            desktopBounds=before;return true;
        }
        auto outcome=recognizer->scan(hwnd,pixels,output,frameMasks,semantic!=nullptr);
        const RECT after=screenBounds(hwnd);
        if(!EqualRect(&before,&after)||GetForegroundWindow()!=hwnd){output.clear();state="source-changed";return false;}
        if(!outcome.any){state=outcome.state;return false;}
        if(semantic){
            retainVerified(pixels,output,frameMasks);
            styles(bitmap,output,semantic,before,frameMasks);
        }
        bitmap.Close();
        const RECT verified=screenBounds(hwnd);
        if(!EqualRect(&before,&verified)||GetForegroundWindow()!=hwnd){output.clear();state="source-changed";return false;}
        if(outcome.complete){haveFingerprint=true;lastFingerprint=hash;lastOptical=output;}
        else haveFingerprint=false;
        rememberPresentation(output,before,masks,semantic);
        desktopBounds=before;
        if(semantic&&(recognizer->filtered||carried||recognizer->recovered)){
            static auto reported=std::chrono::steady_clock::time_point{};
            const auto now=std::chrono::steady_clock::now();
            if(now-reported>=std::chrono::seconds(5)){
                reported=now;
                std::cerr<<"Surface: OCR quality filtered "<<recognizer->filtered<<"; pixel-retained "<<carried<<"; detail-recovered "<<recognizer->recovered<<"\n";
            }
        }
        state=outcome.state;
        return true;
    }
};
OcrLane::OcrLane(bool dynamic,bool debug,void(*wakeOwner)(),void(*wakeResults)()):impl(std::make_unique<Impl>(dynamic,debug,wakeOwner,wakeResults)){}
OcrLane::~OcrLane(){reset();}
void OcrLane::reset()noexcept{impl->reset();}
const char* OcrLane::status()const noexcept{return impl->state;}
std::shared_ptr<roots::surface::DebugFeed> OcrLane::debugFeed()const noexcept{return impl->debug;}
uint64_t OcrLane::debugEpoch()const noexcept{return impl->captureEpoch;}
bool OcrLane::read(HWND window,std::vector<SurfaceText>& output,RECT& desktopBounds,const std::vector<RECT>& masks,std::vector<SurfaceText>* semantic){
    try{return impl->read(window,output,desktopBounds,masks,semantic);}
    catch(...){impl->reset();impl->state="capture-or-ocr-error";output.clear();desktopBounds={};return false;}
}
