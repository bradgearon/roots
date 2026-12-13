// Native Win32 video tuner. No Python, OpenCV or external GUI toolkit.
#include "windows-job-wire.h"
#include <wincodec.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
using namespace std::chrono_literals;
namespace job=roots::memory::local_job;
using Microsoft::WRL::ComPtr;
constexpr size_t cap=8*1024*1024,probe=64*1024;
struct region{std::string name,gen,instance;uint64_t length=0,segment=0,hot=0,hot_length=0,commits=0;};
enum class format{bgra,rgba,bgr,rgb,nv12,i420,gray,jpeg,png};
const char* label(format f){switch(f){case format::bgra:return "BGRA";case format::rgba:return "RGBA";case format::bgr:return "BGR24";case format::rgb:return "RGB24";case format::nv12:return "NV12";case format::i420:return "I420";case format::gray:return "GRAY";case format::jpeg:return "JPEG";case format::png:return "PNG";}return "?";}
struct candidate{region r;uint64_t offset=0;size_t size=0;unsigned w=0,h=0;format f=format::bgra;double score=0;};
struct image{unsigned w=0,h=0;std::vector<uint32_t> pixels;};
struct sample{std::vector<unsigned char> data;std::string gen;};
static void ack(HANDLE h){job::send(h,"ACK");}
static std::vector<region> list(std::string_view pipe){
    auto h=job::open(pipe);job::send(h.value,"RFW1 LIST");auto reply=job::receive(h.value);ack(h.value);
    std::istringstream in(reply);std::string header;std::getline(in,header);
    if(header!="OK WATCH LIST")throw std::runtime_error(header);
    std::vector<region> out;region r;
    while(in>>r.name>>r.gen>>r.length>>r.segment>>r.instance>>r.hot>>r.hot_length>>r.commits){
        if(!r.length||r.hot>r.length||r.hot_length>r.length-r.hot||out.size()>=64)
            throw std::runtime_error("bad publication geometry");
        out.push_back(r);
    }return out;
}
static sample read(std::string_view pipe,const region& r,uint64_t offset,size_t n){
    if(!n||n>cap||offset>=r.length||n>r.length-offset)throw std::runtime_error("invalid frame range");
    auto h=job::open(pipe);
    job::send(h.value,"RFW1 READ "+r.name+" "+std::to_string(offset)+" "+std::to_string(n));
    std::istringstream in(job::receive(h.value));std::string ok,watch,kind,name,gen,instance;
    uint64_t length=0,at=0,count=0;
    in>>ok>>watch>>kind>>name>>gen>>instance>>length>>at>>count;
    if(ok!="OK"||watch!="WATCH"||kind!="DATA"||name!=r.name||instance!=r.instance||length!=r.length||at!=offset||count!=n)
        throw std::runtime_error("publication unavailable or replaced; rescan");
    sample out;out.gen=gen;out.data.reserve(n);
    const auto end=std::chrono::steady_clock::now()+5s;
    while(out.data.size()<n){
        if(std::chrono::steady_clock::now()>end)throw std::runtime_error("frame deadline");
        auto p=job::receive(h.value);
        if(p.size()>n-out.data.size())throw std::runtime_error("excess frame payload");
        out.data.insert(out.data.end(),p.begin(),p.end());
    }
    ack(h.value);return out;
}
static size_t frame_size(format f,unsigned w,unsigned h){
    const size_t n=size_t(w)*h;
    switch(f){case format::bgra:case format::rgba:return n*4;
        case format::bgr:case format::rgb:return n*3;
        case format::nv12:case format::i420:return w%2||h%2?0:n*3/2;
        case format::gray:return n;default:return 0;}
}
static double raw_score(const std::vector<unsigned char>& data,format f,unsigned w,unsigned h){
    const size_t ch=(f==format::bgra||f==format::rgba)?4:(f==format::rgb||f==format::bgr)?3:1;
    const size_t stride=size_t(w)*ch,rows=std::min<size_t>(h,data.size()/stride);
    if(rows<4)return 0;
    double sum=0,squares=0,hd=0,vd=0,alpha=0;size_t n=0,na=0;
    for(size_t y=1;y<rows;++y)for(size_t x=1;x<w;x+=4){
        auto at=y*stride+x*ch;
        for(size_t k=0;k<std::min<size_t>(ch,3);++k){
            const double v=data[at+k];sum+=v;squares+=v*v;
            hd+=std::abs(v-data[at+k-ch]);vd+=std::abs(v-data[at+k-stride]);++n;
        }
        if(ch==4){alpha+=data[at+3]==0||data[at+3]==255;++na;}
    }
    if(!n)return 0;
    const auto sd=std::sqrt(std::max(0.,squares/n-(sum/n)*(sum/n)));
    hd/=n;vd/=n;
    if(sd<3||std::max(hd,vd)>std::max(12.,sd*.75)||std::max(hd,vd)<.1)return 0;
    if(na&&alpha/na<.85)return 0;
    return 35+25*(1-std::min(1.,(hd+vd)/(2*sd)))+(na?10*alpha/na:0);
}
static std::vector<candidate> scan(std::string_view pipe,const std::atomic<bool>& stop){
    auto regions=list(pipe);
    std::sort(regions.begin(),regions.end(),[](const auto&a,const auto&b){return a.commits>b.commits;});
    const std::array<std::pair<unsigned,unsigned>,14> dims={{{1920,1080},{1280,720},{2560,1440},{3840,2160},{1024,768},{800,600},{640,480},{720,480},{720,576},{854,480},{960,540},{1366,768},{512,512},{256,256}}};
    std::vector<candidate> found;unsigned budget=64;
    for(const auto& r:regions){
        std::set<uint64_t> visited;
        const std::array<uint64_t,6> offsets={r.hot,r.segment?r.hot/r.segment*r.segment:0,0,r.length/4,r.length/2,r.length*3/4};
        for(auto at:offsets){
            if(stop||!budget)break;
            if(at>=r.length||!visited.insert(at).second)continue;
            --budget;
            try{
                auto s=read(pipe,r,at,static_cast<size_t>(std::min<uint64_t>(probe,r.length-at)));
                double bonus=std::min(8.,2*std::log2(1.+r.commits));
                const std::array<unsigned char,3> jpg={255,216,255};
                const std::array<unsigned char,8> png={137,80,78,71,13,10,26,10};
                auto signature=[&](const auto& sig,format f){
                    auto i=std::search(s.data.begin(),s.data.end(),sig.begin(),sig.end());
                    if(i!=s.data.end()){
                        auto off=at+static_cast<uint64_t>(i-s.data.begin());
                        found.push_back({r,off,static_cast<size_t>(std::min<uint64_t>(cap,r.length-off)),0,0,f,100+bonus});
                    }
                };
                signature(jpg,format::jpeg);signature(png,format::png);
                for(auto [w,h]:dims)for(auto f:{format::bgra,format::rgba,format::bgr,format::rgb,format::nv12,format::i420,format::gray}){
                    auto n=frame_size(f,w,h);
                    if(!n||n>cap||n>r.length-at)continue;
                    auto score=raw_score(s.data,f,w,h);
                    if(score>0)found.push_back({r,at,n,w,h,f,score+bonus+(n==r.length-at||at==r.hot&&n==r.hot_length?12:0)});
                }
            }catch(const std::exception&){}
        }
    }
    std::sort(found.begin(),found.end(),[](const auto&a,const auto&b){return a.score>b.score;});
    std::vector<candidate> out;
    for(const auto& c:found){
        size_t count=0;bool duplicate=false;
        for(const auto& d:out)if(d.r.name==c.r.name&&d.offset==c.offset){++count;duplicate|=d.f==c.f&&d.w==c.w&&d.h==c.h;}
        if(!duplicate&&count<6)out.push_back(c);
        if(out.size()==64)break;
    }
    return out;
}
static image decode(const std::vector<unsigned char>& data,const candidate& c,IWICImagingFactory* factory){
    image out;
    if(c.f==format::jpeg||c.f==format::png){
        if(!factory)return out;
        ComPtr<IWICStream> stream;ComPtr<IWICBitmapDecoder> decoder;ComPtr<IWICBitmapFrameDecode> frame;ComPtr<IWICFormatConverter> conv;
        if(FAILED(factory->CreateStream(&stream))||
           FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(data.data()),static_cast<DWORD>(data.size())))||
           FAILED(factory->CreateDecoderFromStream(stream.Get(),nullptr,WICDecodeMetadataCacheOnDemand,&decoder))||
           FAILED(decoder->GetFrame(0,&frame))||FAILED(frame->GetSize(&out.w,&out.h))||
           !out.w||!out.h||out.w>4096||out.h>4096||size_t(out.w)*out.h>9'000'000||
           FAILED(factory->CreateFormatConverter(&conv))||
           FAILED(conv->Initialize(frame.Get(),GUID_WICPixelFormat32bppBGRA,WICBitmapDitherTypeNone,nullptr,0,WICBitmapPaletteTypeCustom)))return {};
        out.pixels.resize(size_t(out.w)*out.h);
        if(FAILED(conv->CopyPixels(nullptr,out.w*4,static_cast<UINT>(out.pixels.size()*4),reinterpret_cast<BYTE*>(out.pixels.data()))))return {};
        return out;
    }
    out.w=c.w;out.h=c.h;
    if(data.size()!=frame_size(c.f,c.w,c.h))return {};
    const size_t n=size_t(c.w)*c.h;out.pixels.resize(n);
    auto clamp=[](int v){return static_cast<uint32_t>(std::clamp(v,0,255));};
    for(size_t i=0;i<n;++i){
        uint32_t b=0,g=0,r=0;
        if(c.f==format::bgra||c.f==format::rgba||c.f==format::bgr||c.f==format::rgb){
            const auto ch=c.f==format::bgra||c.f==format::rgba?4:3;auto at=i*ch;
            bool rgb=c.f==format::rgba||c.f==format::rgb;
            b=data[at+(rgb?2:0)];g=data[at+1];r=data[at+(rgb?0:2)];
        }else if(c.f==format::gray)b=g=r=data[i];
        else{
            size_t y=i/c.w,x=i%c.w,k=(y/2)*(c.w/2)+x/2;
            int yy=std::max(0,int(data[i])-16),u=0,v=0;
            if(c.f==format::nv12){u=data[n+2*k]-128;v=data[n+2*k+1]-128;}
            else{u=data[n+k]-128;v=data[n+n/4+k]-128;}
            r=clamp((298*yy+409*v+128)>>8);
            g=clamp((298*yy-100*u-208*v+128)>>8);
            b=clamp((298*yy+516*u+128)>>8);
        }
        out.pixels[i]=b|(g<<8)|(r<<16)|0xff000000;
    }return out;
}
struct app{
    std::string pipe;
    std::atomic<bool> stop{false};
    std::atomic<int> action{0};
    std::atomic<bool> paused{false};
    std::mutex lock;
    image frame;
    std::string status="Scanning published memory...";
    HWND hwnd=nullptr;
    std::thread worker;
    void show(image&& im,std::string text){
        {std::lock_guard guard(lock);frame=std::move(im);status=std::move(text);}
        PostMessageW(hwnd,WM_APP+1,0,0);
    }
    void run(){
        auto hr=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
        ComPtr<IWICImagingFactory> factory;
        if(SUCCEEDED(hr))CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory));
        std::vector<candidate> channels;size_t index=0;std::string last_gen;
        auto next_scan=std::chrono::steady_clock::now();bool rescan=true;
        while(!stop){
            try{
                int a=action.exchange(0);
                if(a==5)rescan=true;
                if(a)paused=false;
                if(rescan||(channels.empty()&&std::chrono::steady_clock::now()>=next_scan)){
                    show({},"Scanning for video candidates...");
                    channels=scan(pipe,stop);index=0;last_gen.clear();rescan=false;
                    next_scan=std::chrono::steady_clock::now()+2s;
                    if(channels.empty())show({},"No video candidates. R to rescan; only published buffers are visible.");
                }
                if(!channels.empty()&&a&&a!=5){
                    const auto key=[](const candidate& c){return std::pair(c.r.name,c.offset);};
                    std::vector<size_t> options;
                    if(a==1||a==2){
                        std::set<std::pair<std::string,uint64_t>> seen;
                        for(size_t i=0;i<channels.size();++i)if(seen.insert(key(channels[i])).second)options.push_back(i);
                        auto it=std::find_if(options.begin(),options.end(),[&](auto i){return key(channels[i])==key(channels[index]);});
                        auto k=static_cast<size_t>(it-options.begin());
                        index=options[(k+options.size()+(a==1?options.size()-1:1))%options.size()];
                    }else{
                        for(size_t i=0;i<channels.size();++i)if(key(channels[i])==key(channels[index]))options.push_back(i);
                        auto k=static_cast<size_t>(std::find(options.begin(),options.end(),index)-options.begin());
                        index=options[(k+(a==3?options.size()-1:1))%options.size()];
                    }
                    last_gen.clear();
                }
                if(!channels.empty()&&!paused&&!stop){
                    auto& c=channels[index];
                    auto current=list(pipe);
                    auto i=std::find_if(current.begin(),current.end(),[&](const auto& r){return r.name==c.r.name&&r.instance==c.r.instance;});
                    if(i==current.end())throw std::runtime_error("publication replaced; R to rescan");
                    if(last_gen!=i->gen){
                        auto s=read(pipe,*i,c.offset,c.size);auto im=decode(s.data,c,factory.Get());last_gen=s.gen;
                        std::ostringstream text;text<<index+1<<"/"<<channels.size()<<"  "<<c.r.name<<" +0x"<<std::hex<<c.offset<<std::dec<<"  "<<label(c.f)<<" "<<im.w<<"x"<<im.h;
                        if(c.w)text<<" (inferred layout)";
                        if(im.pixels.empty())text<<" - no decoded frame";
                        show(std::move(im),text.str());
                    }
                }
            }catch(const std::exception& e){show({},e.what());last_gen.clear();next_scan=std::chrono::steady_clock::now()+2s;std::this_thread::sleep_for(500ms);}
            std::this_thread::sleep_for(100ms);
        }
        factory.Reset();if(SUCCEEDED(hr))CoUninitialize();
    }
};
static LRESULT CALLBACK wndproc(HWND hwnd,UINT msg,WPARAM w,LPARAM l){
    auto* a=reinterpret_cast<app*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
    if(msg==WM_NCCREATE){a=static_cast<app*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(a));}
    if(!a)return DefWindowProcW(hwnd,msg,w,l);
    switch(msg){
    case WM_KEYDOWN:
        if(w==VK_LEFT)a->action=1;else if(w==VK_RIGHT)a->action=2;else if(w==VK_UP)a->action=3;else if(w==VK_DOWN)a->action=4;
        else if(w=='R')a->action=5;else if(w==VK_SPACE)a->paused=!a->paused;
        else if(w==VK_ESCAPE||w=='Q')DestroyWindow(hwnd);
        InvalidateRect(hwnd,nullptr,FALSE);return 0;
    case WM_APP+1:case WM_SIZE:InvalidateRect(hwnd,nullptr,FALSE);return 0;
    case WM_ERASEBKGND:return 1;
    case WM_PAINT:{
        PAINTSTRUCT ps{};auto dc=BeginPaint(hwnd,&ps);RECT rc{};GetClientRect(hwnd,&rc);
        FillRect(dc,&rc,static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        std::lock_guard guard(a->lock);
        auto& im=a->frame;
        if(!im.pixels.empty()&&rc.right>0&&rc.bottom>48){
            double scale=std::min(double(rc.right)/im.w,double(rc.bottom-48)/im.h);
            int width=static_cast<int>(im.w*scale),height=static_cast<int>(im.h*scale);
            BITMAPINFO info{};info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);info.bmiHeader.biWidth=static_cast<LONG>(im.w);
            info.bmiHeader.biHeight=-static_cast<LONG>(im.h);info.bmiHeader.biPlanes=1;info.bmiHeader.biBitCount=32;info.bmiHeader.biCompression=BI_RGB;
            SetStretchBltMode(dc,COLORONCOLOR);
            StretchDIBits(dc,(rc.right-width)/2,24+(rc.bottom-48-height)/2,width,height,0,0,im.w,im.h,im.pixels.data(),&info,DIB_RGB_COLORS,SRCCOPY);
        }
        SetTextColor(dc,RGB(230,230,230));SetBkMode(dc,TRANSPARENT);
        auto line=(a->paused?"PAUSED | ":"")+a->status;
        TextOutA(dc,8,6,line.c_str(),static_cast<int>(line.size()));
        const char* help="Left/Right: tune   Up/Down: format   R: rescan   Space: pause   Q: quit";
        TextOutA(dc,8,std::max<LONG>(24,rc.bottom-20),help,static_cast<int>(std::strlen(help)));
        EndPaint(hwnd,&ps);return 0;
    }
    case WM_DESTROY:a->stop=true;PostQuitMessage(0);return 0;
    }
    return DefWindowProcW(hwnd,msg,w,l);
}
int main(int argc,char** argv){
    try{
        if(argc>3||(argc==3&&std::string_view(argv[2])!="--scan-only"))throw std::invalid_argument("usage: fabric-video [PIPE_NAME] [--scan-only]");
        app a;a.pipe=argc>=2?argv[1]:"video";(void)job::pipe_name(a.pipe);
        if(argc==3){for(const auto& c:scan(a.pipe,a.stop))std::cout<<c.r.name<<" offset="<<c.offset<<" format="<<label(c.f)<<" width="<<c.w<<" height="<<c.h<<" score="<<c.score<<'\n';return 0;}
        WNDCLASSW wc{};wc.lpfnWndProc=wndproc;wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=L"RootsFabricVideo";wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));
        job::check(RegisterClassW(&wc)!=0,"register window");
        a.hwnd=CreateWindowExW(0,wc.lpszClassName,L"Roots Video Tuner",WS_OVERLAPPEDWINDOW|WS_VISIBLE,CW_USEDEFAULT,CW_USEDEFAULT,1000,650,nullptr,nullptr,wc.hInstance,&a);
        job::check(a.hwnd!=nullptr,"create window");
        a.worker=std::thread([&]{a.run();});
        MSG msg{};while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
        a.stop=true;a.worker.join();return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
