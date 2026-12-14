// Native Win32 video tuner. No Python, OpenCV or external GUI toolkit.
#include "windows-video-scan.h"
#include "video-navigation.h"
#include "desktop-preview.h"
#include "vlc-preview.h"
#ifdef ROOTS_VIDEO_CUDA_PREVIEW
#include "cuda-preview-demo.h"
#endif
#include <deque>
#include <memory>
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
using namespace roots::memory::video_scan;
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
    const auto expected=frame_size(c.f,c.w,c.h);
    if(!expected||data.size()!=expected)return {};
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
    bool cuda_test=false,desktop=false,stream=false;int cuda_device=0;unsigned output=0;
    std::vector<std::string> inputs;std::filesystem::path vlc_dir;
    HWND stream_host=nullptr,previous_button=nullptr,next_button=nullptr;
    std::mutex action_lock;std::deque<int> actions;
    void enqueue(int code){std::lock_guard guard(action_lock);if(actions.size()<128)actions.push_back(code);}
    std::deque<int> take_actions(){std::lock_guard guard(action_lock);std::deque<int> out;out.swap(actions);return out;}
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
    void run_desktop(){
        namespace dp=roots::memory::desktop_preview;
        std::unique_ptr<dp::source> source;
        std::vector<roots::memory::desktop_motion::channel> regions;
        size_t index=0;bool rescan=true,needs_paint=true;
        auto retry=std::chrono::steady_clock::now();
        while(!stop){
            try{
                auto pending=take_actions();
                if(std::find(pending.begin(),pending.end(),5)!=pending.end()){
                    rescan=true;paused=false;retry=std::chrono::steady_clock::now();
                }
                if(rescan&&std::chrono::steady_clock::now()>=retry){
                    show({},"DESKTOP | Sampling visible motion; keep the video playing...");
                    source.reset();regions.clear();
                    source=std::make_unique<dp::source>(output);
                    regions=source->discover(hwnd,stop);index=0;rescan=false;needs_paint=true;
                    if(regions.empty()&&!stop){rescan=true;retry=std::chrono::steady_clock::now()+1s;}
                }
                bool tuned=false;
                for(int action:pending)if(!regions.empty()&&(action==1||action==2)){
                    index=(index+(action==1?regions.size()-1:1))%regions.size();
                    paused=false;tuned=true;
                }
                if(source&&!regions.empty()&&!paused&&!stop){
                    auto w=source->frame().w,h=source->frame().h;
                    const bool fresh=source->capture(50);
                    if(w!=source->frame().w||h!=source->frame().h){rescan=true;continue;}
                    if(!fresh&&!tuned&&!needs_paint){std::this_thread::sleep_for(30ms);continue;}
                    const auto& r=regions[index];
                    auto im=source->crop(r.area,hwnd);
                    std::ostringstream text;
                    text<<"DESKTOP | Output "<<output<<" | "<<index+1<<"/"<<regions.size()
                        <<" | x="<<r.area.x<<" y="<<r.area.y<<" "<<r.area.w<<"x"<<r.area.h
                        <<" BGRA | "<<(r.hits?"motion candidate":"whole output fallback");
                    if(source->masked())text<<" | protected pixels masked";
                    show(std::move(im),text.str());
                    needs_paint=false;
                }
            }catch(const std::exception& e){
                source.reset();regions.clear();rescan=true;
                retry=std::chrono::steady_clock::now()+2s;
                show({},std::string("DESKTOP | ")+e.what());
            }
            std::this_thread::sleep_for(30ms);
        }
    }
    void run_stream(){
        namespace vlc=roots::memory::vlc_preview;
        try{
            vlc::source player(vlc_dir.empty()?vlc::default_directory():vlc_dir,stream_host);
            size_t index=0;bool reconnect=true,was_paused=false;
            std::string last;
            while(!stop){
                auto pending=take_actions();
                for(int a:pending){
                    if(a==1||a==2){index=(index+(a==1?inputs.size()-1:1))%inputs.size();reconnect=true;paused=false;}
                    else if(a==5){reconnect=true;paused=false;}
                }
                try{
                    if(reconnect&&!stop){
                        show({},"VLC | Opening source "+std::to_string(index+1)+"/"+std::to_string(inputs.size()));
                        reconnect=false;player.tune(inputs[index]);was_paused=false;last.clear();
                    }
                    if(paused!=was_paused){was_paused=paused;player.pause(was_paused);}
                    auto status="VLC | Channel "+std::to_string(index+1)+"/"+std::to_string(inputs.size())+
                        (vlc::stream_location(inputs[index])?" | network stream | ":" | local media | ")+player.state();
                    if(status!=last){show({},status);last=status;}
                }catch(const std::exception& e){
                    show({},std::string("VLC | ")+e.what()+" | R to retry");
                    // Wait for a deliberate retry or channel change rather than spin.
                    while(!stop){
                        auto commands=take_actions();bool retry=false;
                        for(int a:commands){if(a==1||a==2){index=(index+(a==1?inputs.size()-1:1))%inputs.size();retry=true;}else if(a==5)retry=true;}
                        if(retry){reconnect=true;paused=false;break;}
                        std::this_thread::sleep_for(50ms);
                    }
                }
                std::this_thread::sleep_for(50ms);
            }
        }catch(const std::exception& e){
            show({},std::string("VLC | ")+e.what());
            while(!stop)std::this_thread::sleep_for(50ms);
        }
    }
    void run(){
        if(stream){run_stream();return;}
        if(desktop){run_desktop();return;}
        auto hr=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
        ComPtr<IWICImagingFactory> factory;
        if(SUCCEEDED(hr))CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory));
        std::vector<candidate> channels;size_t index=0;std::string last_gen;
#ifdef ROOTS_VIDEO_CUDA_PREVIEW
        std::unique_ptr<roots::memory::video_preview::cuda_demo> demo;
#endif
        auto next_scan=std::chrono::steady_clock::now();bool rescan=true;
        while(!stop){
            try{
                const auto pending=take_actions();
                if(std::find(pending.begin(),pending.end(),5)!=pending.end())rescan=true;
                if(!pending.empty())paused=false;
                if(rescan||(channels.empty()&&std::chrono::steady_clock::now()>=next_scan)){
                    show({},cuda_test?"Initializing owned CUDA preview channels...":"Scanning for video candidates...");
                    if(cuda_test){
#ifdef ROOTS_VIDEO_CUDA_PREVIEW
                        if(!demo)demo=std::make_unique<roots::memory::video_preview::cuda_demo>(cuda_device);
                        channels=demo->catalog();
#else
                        throw std::runtime_error("CUDA preview not enabled in this build");
#endif
                    }else channels=scan(pipe,stop);
                    index=0;last_gen.clear();rescan=false;
                    next_scan=std::chrono::steady_clock::now()+2s;
                    if(channels.empty())show({},"No video candidates. R to rescan; only published buffers are visible.");
                }
                for(int action:pending)if(!channels.empty()&&action>=1&&action<=4){
                    index=roots::memory::video_navigation::tune(channels,index,action,
                        [](const candidate& c){return std::make_pair(c.r.name,c.offset);});
                    last_gen.clear();
                }
                if(!channels.empty()&&!paused&&!stop){
                    auto& c=channels[index];
#ifdef ROOTS_VIDEO_CUDA_PREVIEW
                    if(demo){
                        auto data=demo->next(c);auto im=decode(data.data,c,factory.Get());
                        std::ostringstream text;
                        text<<"SYNTHETIC CUDA | Channel "<<(index/2+1)<<"/"<<(channels.size()/2)<<" | "<<c.r.name<<" | VA 0x"<<std::hex<<demo->address(c)<<std::dec
                            <<" | "<<label(c.f)<<" "<<im.w<<"x"<<im.h<<" | frame "<<data.gen;
                        show(std::move(im),text.str());
                        std::this_thread::sleep_for(50ms);
                        continue;
                    }
#endif
                    auto current=list(pipe);
                    auto i=std::find_if(current.begin(),current.end(),[&](const auto& r){return r.name==c.r.name&&r.instance==c.r.instance;});
                    if(i==current.end())throw std::runtime_error("publication replaced; R to rescan");
                    if(last_gen!=i->gen){
                        auto s=read(pipe,*i,c.offset,c.size);auto im=decode(s.data,c,factory.Get());last_gen=s.gen;
                        std::ostringstream text;text<<index+1<<"/"<<channels.size()<<"  "<<c.r.name<<" +0x"<<std::hex<<c.offset<<std::dec<<"  "<<label(c.f)<<" "<<im.w<<"x"<<im.h;
                        if(c.w)text<<" (inferred layout)";
                        if(im.pixels.empty())text<<(c.f==format::h264||c.f==format::hevc||c.f==format::mpegts||c.f==format::mp4?" - encoded candidate; decoder not implemented":" - no decoded frame");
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
        if(w==VK_LEFT)a->enqueue(1);else if(w==VK_RIGHT)a->enqueue(2);else if(w==VK_UP)a->enqueue(3);else if(w==VK_DOWN)a->enqueue(4);
        else if(w=='R')a->enqueue(5);else if(w==VK_SPACE)a->paused=!a->paused;
        else if(w==VK_ESCAPE||w=='Q')SendMessageW(hwnd,WM_CLOSE,0,0);
        InvalidateRect(hwnd,nullptr,FALSE);return 0;
    case WM_COMMAND:
        if(a->stream&&(LOWORD(w)==101||LOWORD(w)==102)){
            a->enqueue(LOWORD(w)==101?1:2);SetFocus(hwnd);return 0;
        }break;
    case WM_CLOSE:
        if(a->stream){
            a->stop=true;
            // The decoder must stop before its HWND is destroyed.
            SetWindowTextW(hwnd,L"Roots Video Tuner - closing stream");
            return 0;
        }
        DestroyWindow(hwnd);return 0;
    case WM_APP+2:DestroyWindow(hwnd);return 0;
    case WM_SIZE:
        if(a->stream_host){
            RECT rc{};GetClientRect(hwnd,&rc);
            MoveWindow(a->stream_host,0,28,std::max<LONG>(1,rc.right),std::max<LONG>(1,rc.bottom-70),TRUE);
            MoveWindow(a->previous_button,8,std::max<LONG>(28,rc.bottom-36),85,28,TRUE);
            MoveWindow(a->next_button,100,std::max<LONG>(28,rc.bottom-36),85,28,TRUE);
        }
        InvalidateRect(hwnd,nullptr,FALSE);return 0;
    case WM_APP+1:InvalidateRect(hwnd,nullptr,FALSE);return 0;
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
        const char* help=a->stream?"Left/Right: tune   R: reconnect   Space: pause   Q: quit":a->desktop?"Left/Right: motion region   R: rescan   Space: pause   Q: quit":"Left/Right: tune   Up/Down: format   R: rescan   Space: pause   Q: quit";
        TextOutA(dc,a->stream?195:8,std::max<LONG>(24,rc.bottom-20),help,static_cast<int>(std::strlen(help)));
        EndPaint(hwnd,&ps);return 0;
    }
    case WM_DESTROY:a->stop=true;PostQuitMessage(0);return 0;
    }
    return DefWindowProcW(hwnd,msg,w,l);
}
int main(int argc,char** argv){
    try{
        app a;
        if(argc>=2&&std::string_view(argv[1])=="--vlc-check"){
            if(argc!=2&&argc!=4)throw std::invalid_argument("usage: fabric-video --vlc-check [--vlc-dir DIR]");
            if(argc==4&&std::string_view(argv[2])!="--vlc-dir")throw std::invalid_argument("expected --vlc-dir");
            namespace vlc=roots::memory::vlc_preview;
            vlc::source check(argc==4?std::filesystem::path(argv[3]):vlc::default_directory(),nullptr);
            std::cout<<"vlc_abi=3 runtime_loaded=yes player_created=yes\n";return 0;
        }else if(argc>=2&&std::string_view(argv[1])=="--stream"){
            a.stream=true;
            for(int i=1;i<argc;++i){
                const std::string_view arg=argv[i];
                if(arg=="--stream"){
                    if(++i>=argc||a.inputs.size()>=32||!argv[i][0])throw std::invalid_argument("supply 1..32 explicit --stream sources");
                    a.inputs.emplace_back(argv[i]);
                }else if(arg=="--vlc-dir"){
                    if(++i>=argc||!a.vlc_dir.empty())throw std::invalid_argument("--vlc-dir requires one directory");
                    a.vlc_dir=argv[i];
                }else throw std::invalid_argument("usage: fabric-video --stream FILE_OR_URL [--stream FILE_OR_URL] [--vlc-dir DIR]");
            }
            if(a.inputs.empty())throw std::invalid_argument("no stream source");
        }else if(argc>=2&&std::string_view(argv[1])=="--desktop"){
            if(argc!=2&&argc!=4)throw std::invalid_argument("usage: fabric-video --desktop [--output N]");
            a.desktop=true;
            if(argc==4){
                if(std::string_view(argv[2])!="--output")throw std::invalid_argument("expected --output");
                size_t consumed=0;auto n=std::stoul(argv[3],&consumed);
                if(consumed!=std::strlen(argv[3])||n>255)throw std::invalid_argument("output index");
                a.output=static_cast<unsigned>(n);
            }
        }else if(argc>=2&&std::string_view(argv[1])=="--cuda-test"){
            if(argc!=2&&argc!=4)throw std::invalid_argument("usage: fabric-video --cuda-test [--cuda-device N]");
            a.cuda_test=true;
            if(argc==4){
                if(std::string_view(argv[2])!="--cuda-device")throw std::invalid_argument("expected --cuda-device");
                size_t consumed=0;auto ordinal=std::stoul(argv[3],&consumed);
                if(consumed!=std::strlen(argv[3])||ordinal>255)throw std::invalid_argument("CUDA ordinal");
                a.cuda_device=static_cast<int>(ordinal);
            }
#ifndef ROOTS_VIDEO_CUDA_PREVIEW
            throw std::runtime_error("build with ROOTS_VIDEO_CUDA_PREVIEW=ON");
#endif
        }else{
            if(argc>3||(argc==3&&std::string_view(argv[2])!="--scan-only"))throw std::invalid_argument("usage: fabric-video [PIPE_NAME] [--scan-only]");
            a.pipe=argc>=2?argv[1]:"video";(void)job::pipe_name(a.pipe);
        }
        if(!a.cuda_test&&!a.desktop&&!a.stream&&argc==3){for(const auto& c:scan(a.pipe,a.stop))std::cout<<c.r.name<<" offset="<<c.offset<<" format="<<label(c.f)<<" width="<<c.w<<" height="<<c.h<<" score="<<c.score<<'\n';return 0;}
        if(a.desktop)SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        WNDCLASSW wc{};wc.lpfnWndProc=wndproc;wc.hInstance=GetModuleHandleW(nullptr);wc.lpszClassName=L"RootsFabricVideo";wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));
        job::check(RegisterClassW(&wc)!=0,"register window");
        a.hwnd=CreateWindowExW(0,wc.lpszClassName,L"Roots Video Tuner",WS_OVERLAPPEDWINDOW|WS_VISIBLE|(a.stream?WS_CLIPCHILDREN:0),CW_USEDEFAULT,CW_USEDEFAULT,1000,650,nullptr,nullptr,wc.hInstance,&a);
        job::check(a.hwnd!=nullptr,"create window");
        if(a.desktop)(void)SetWindowDisplayAffinity(a.hwnd,0x11); // WDA_EXCLUDEFROMCAPTURE on supported Windows
        if(a.stream){
            a.stream_host=CreateWindowExW(0,L"STATIC",nullptr,WS_CHILD|WS_VISIBLE|WS_CLIPCHILDREN|SS_BLACKRECT,0,28,1,1,a.hwnd,nullptr,wc.hInstance,nullptr);
            a.previous_button=CreateWindowExW(0,L"BUTTON",L"Previous",WS_CHILD|WS_VISIBLE,0,0,85,28,a.hwnd,reinterpret_cast<HMENU>(static_cast<INT_PTR>(101)),wc.hInstance,nullptr);
            a.next_button=CreateWindowExW(0,L"BUTTON",L"Next",WS_CHILD|WS_VISIBLE,0,0,85,28,a.hwnd,reinterpret_cast<HMENU>(static_cast<INT_PTR>(102)),wc.hInstance,nullptr);
            job::check(a.stream_host&&a.previous_button&&a.next_button,"create VLC video host");
            SendMessageW(a.hwnd,WM_SIZE,0,0);
            SetFocus(a.hwnd);
        }
        a.worker=std::thread([&]{a.run();if(a.stream)PostMessageW(a.hwnd,WM_APP+2,0,0);});
        MSG msg{};while(GetMessageW(&msg,nullptr,0,0)>0){TranslateMessage(&msg);DispatchMessageW(&msg);}
        a.stop=true;a.worker.join();return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
