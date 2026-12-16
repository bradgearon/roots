// Owned GPU ranges -> CUDA graphics interop -> persistent OpenGL textures.
// No DirectX, VLC, desktop capture, host frame upload/readback or foreign VA.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <GL/gl.h>
#include <cuda.h>
#include <cudaGL.h>
#include "../memory-fabric/native-cuda-provider.h"
#include "cuda-gl-preview-ptx.h"
#include "gpu-video-layout.h"
#include "cuda-shared-video-frame.h"
#include "video-source-registry.h"
#include <set>
#include <vector>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <array>
#include <memory>
#include <chrono>
#include <thread>
#include <cstring>
#include <string_view>
#include <algorithm>
using namespace roots::memory;
namespace gp=roots::memory::gl_preview;
using clock_type=std::chrono::steady_clock;
using namespace std::chrono_literals;

struct ui {
    bool quit=false,paused=false,dirty=true,rescan=false;
    unsigned selected=0;
    unsigned count=3;
};
static LRESULT CALLBACK window_proc(HWND hwnd,UINT msg,WPARAM w,LPARAM l){
    auto* u=reinterpret_cast<ui*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
    if(msg==WM_NCCREATE){
        u=static_cast<ui*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
        SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(u));
    }
    if(!u)return DefWindowProcW(hwnd,msg,w,l);
    switch(msg){
    case WM_CLOSE:u->quit=true;return 0;
    case WM_DESTROY:u->quit=true;PostQuitMessage(0);return 0;
    case WM_SIZE:u->dirty=true;return 0;
    case WM_ERASEBKGND:return 1;
    case WM_PAINT:{PAINTSTRUCT ps{};BeginPaint(hwnd,&ps);EndPaint(hwnd,&ps);u->dirty=true;return 0;}
    case WM_KEYDOWN:
        if(w==VK_LEFT||w==VK_RIGHT){
            if(u->count){u->selected=(u->selected+(w==VK_LEFT?u->count-1:1))%u->count;u->dirty=true;}
        }else if(w=='R'){u->rescan=true;}
        else if(w==VK_SPACE){u->paused=!u->paused;u->dirty=true;}
        else if(w==VK_ESCAPE||w=='Q')u->quit=true;
        return 0;
    }
    return DefWindowProcW(hwnd,msg,w,l);
}
static void win_check(bool ok,const char* what){if(!ok)throw std::runtime_error(std::string(what)+" Win32="+std::to_string(GetLastError()));}
static void gl_check(const char* what){auto e=glGetError();if(e!=GL_NO_ERROR)throw std::runtime_error(std::string(what)+" GL="+std::to_string(e));}

struct window {
    HWND hwnd=nullptr;HDC dc=nullptr;HGLRC rc=nullptr;
    explicit window(ui& u){
        try{
            WNDCLASSW wc{};wc.style=CS_OWNDC;wc.lpfnWndProc=window_proc;wc.hInstance=GetModuleHandleW(nullptr);
            wc.hCursor=LoadCursorW(nullptr,MAKEINTRESOURCEW(32512));wc.lpszClassName=L"RootsCudaGLPreview";
            win_check(RegisterClassW(&wc)!=0,"RegisterClass");
            hwnd=CreateWindowExW(0,wc.lpszClassName,L"Roots CUDA GL | Initializing",WS_OVERLAPPEDWINDOW|WS_VISIBLE,
                CW_USEDEFAULT,CW_USEDEFAULT,1100,720,nullptr,nullptr,wc.hInstance,&u);
            win_check(hwnd!=nullptr,"CreateWindow");
            dc=GetDC(hwnd);win_check(dc!=nullptr,"GetDC");
            PIXELFORMATDESCRIPTOR p{};p.nSize=sizeof(p);p.nVersion=1;p.dwFlags=PFD_DRAW_TO_WINDOW|PFD_SUPPORT_OPENGL|PFD_DOUBLEBUFFER;
            p.iPixelType=PFD_TYPE_RGBA;p.cColorBits=32;p.cAlphaBits=8;p.iLayerType=PFD_MAIN_PLANE;
            const int f=ChoosePixelFormat(dc,&p);win_check(f!=0,"ChoosePixelFormat");
            win_check(SetPixelFormat(dc,f,&p)!=0,"SetPixelFormat");
            rc=wglCreateContext(dc);win_check(rc!=nullptr,"wglCreateContext");
            win_check(wglMakeCurrent(dc,rc)!=0,"wglMakeCurrent");
        }catch(...){cleanup();throw;}
    }
    void cleanup()noexcept{
        if(rc){wglMakeCurrent(nullptr,nullptr);wglDeleteContext(rc);rc=nullptr;}
        if(dc&&hwnd){ReleaseDC(hwnd,dc);dc=nullptr;}
        if(hwnd){DestroyWindow(hwnd);hwnd=nullptr;}
    }
    ~window(){cleanup();}
    window(const window&)=delete;
};

using gp::layout;
using gp::format_name;
struct texture_channel {
    std::shared_ptr<native_cuda_context> context;
    const gp::frame_layout descriptor;
    const unsigned w,h;
    const layout format;
    const unsigned palette;
    const size_t length,texture_bytes;
    std::unique_ptr<native_cuda_buffer> source;
    std::unique_ptr<gp::shared_frame> shared;
    std::unique_ptr<native_cuda_buffer> rgba;
    struct slot {GLuint texture=0;CUgraphicsResource resource=nullptr;};
    std::array<slot,2> slots{};
    const unsigned slot_count;
    unsigned front=0;
    CUdeviceptr base=0;
    bool initialized=false;
    static gp::frame_layout checked(gp::frame_layout d){gp::validate(d);return d;}
    texture_channel(std::shared_ptr<native_cuda_context> c,gp::frame_layout desc,unsigned color,unsigned count,std::unique_ptr<gp::shared_frame> external={})
        :context(std::move(c)),descriptor(checked(desc)),w(desc.width),h(desc.height),format(desc.format),palette(color),
         length(static_cast<size_t>(desc.allocation_bytes)),texture_bytes(static_cast<size_t>(desc.texture_bytes())),shared(std::move(external)),slot_count(count){
        try{
            if(shared)base=shared->base();
            else{
                source=std::make_unique<native_cuda_buffer>(context,length);
                size_t actual=0;auto p=source->native_range(0,length);
                native_cuda_check(cuMemGetAddressRange(&base,&actual,p),"owned VA extent");
                if(base!=p||actual<length)throw std::runtime_error("owned VA mismatch");
            }
            gp::validate(descriptor);
            if(!slot_count||slot_count>slots.size())throw std::invalid_argument("texture slot count");
            if(format!=layout::rgba)rgba=std::make_unique<native_cuda_buffer>(context,texture_bytes);
            for(unsigned i=0;i<slot_count;++i){
            auto& slot=slots[i];
            glGenTextures(1,&slot.texture);glBindTexture(GL_TEXTURE_2D,slot.texture);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);gl_check("allocate GL texture");
            native_cuda_check(cuGraphicsGLRegisterImage(&slot.resource,slot.texture,GL_TEXTURE_2D,CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD),"register GL texture");
            }
        }catch(...){cleanup();throw;}
    }
    void cleanup()noexcept{
        for(auto& slot:slots){
            if(slot.resource){if(cuGraphicsUnregisterResource(slot.resource)!=CUDA_SUCCESS)std::abort();slot.resource=nullptr;}
            if(slot.texture){glDeleteTextures(1,&slot.texture);slot.texture=0;}
        }
    }
    ~texture_channel(){cleanup();}
    texture_channel(const texture_channel&)=delete;
    CUdeviceptr validated_source(){
        if(shared){if(base!=shared->base())throw std::runtime_error("shared mapping changed");return base;}
        auto p=source->native_range(0,length);CUdeviceptr start=0;size_t actual=0;
        native_cuda_check(cuMemGetAddressRange(&start,&actual,p),"revalidate owned VA");
        if(start!=base||p!=base||actual<length)throw std::runtime_error("owned source range invalid");
        return p;
    }
};

struct timing {double generate=0,convert=0,copy=0,map_host=0,unmap_host=0,wait_host=0,update_host=0,present_host=0;};
static double since(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
class transfer_engine {
    CUmodule module_=nullptr;CUfunction generate_=nullptr,swap_=nullptr,nv12_generate_=nullptr,nv12_convert_=nullptr;CUstream stream_=nullptr;
    CUevent begin_=nullptr,end_=nullptr,generate_begin_=nullptr,generate_end_=nullptr,convert_end_=nullptr;
public:
    transfer_engine(){
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"create transfer stream");
            native_cuda_check(cuEventCreate(&begin_,0),"copy start event");
            native_cuda_check(cuEventCreate(&end_,0),"copy end event");
            native_cuda_check(cuEventCreate(&generate_begin_,0),"generate begin event");
            native_cuda_check(cuEventCreate(&generate_end_,0),"generate end event");
            native_cuda_check(cuEventCreate(&convert_end_,0),"convert end event");
            native_cuda_check(cuModuleLoadData(&module_,gp::kernels),"load test and conversion PTX");
            native_cuda_check(cuModuleGetFunction(&generate_,module_,"test_card"),"resolve test_card");
            native_cuda_check(cuModuleGetFunction(&swap_,module_,"swap_rb"),"resolve swap_rb");
            native_cuda_check(cuModuleGetFunction(&nv12_generate_,module_,"nv12_card"),"resolve nv12_card");
            native_cuda_check(cuModuleGetFunction(&nv12_convert_,module_,"nv12_rgba"),"resolve nv12_rgba");
        }catch(...){cleanup();throw;}
    }
    ~transfer_engine(){cleanup();}
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        if(module_)cuModuleUnload(module_);
        if(begin_)cuEventDestroy(begin_);
        if(end_)cuEventDestroy(end_);
        if(generate_begin_)cuEventDestroy(generate_begin_);
        if(generate_end_)cuEventDestroy(generate_end_);
        if(convert_end_)cuEventDestroy(convert_end_);
        if(stream_)cuStreamDestroy(stream_);
    }
    // Retire a published frame without reading its pixels. Inactive
    // channels and a paused display must not block cooperative producers.
    void discard(gp::shared_frame& frame){
        frame.wait_ready(stream_);
        frame.signal_done(stream_);
        native_cuda_check(cuStreamSynchronize(stream_),"retire undisplayed shared frame");
        frame.retired();
    }
    timing update(texture_channel& c,unsigned frame){
        timing t;const auto update_start=clock_type::now();
        auto base=c.validated_source();auto src=base+c.descriptor.first.offset;
        auto uv=base+c.descriptor.second.offset;
        unsigned pitch=c.descriptor.first.pitch,uvpitch=c.descriptor.second.pitch;
        unsigned w=c.w,h=c.h,palette=c.palette,bgra=c.format==layout::bgra?1u:0u,n=w*h;
        unsigned back=c.initialized?(c.front+1)%c.slot_count:0;
        auto& target=c.slots[back];
        void* args[]={&src,&w,&h,&frame,&palette,&bgra,&pitch};bool mapped=false;
        try{
            if(c.shared)c.shared->wait_ready(stream_);
            native_cuda_check(cuEventRecord(generate_begin_,stream_),"generate start");
            if(!c.shared&&c.format==layout::nv12){
                void* gen[]={&src,&uv,&w,&h,&frame,&pitch,&uvpitch};
                native_cuda_check(cuLaunchKernel(nv12_generate_,(n+255)/256,1,1,256,1,1,0,stream_,gen,nullptr),"generate NV12 on GPU");
            }else if(!c.shared)native_cuda_check(cuLaunchKernel(generate_,(n+255)/256,1,1,256,1,1,0,stream_,args,nullptr),"generate owned frame on GPU");
            native_cuda_check(cuEventRecord(generate_end_,stream_),"generate end");
            auto pixels=src;size_t copy_pitch=pitch;
            if(c.format==layout::bgra){
                pixels=c.rgba->native_range(0,c.texture_bytes);copy_pitch=size_t(w)*4;void* convert[]={&src,&pixels,&n,&w,&pitch};
                native_cuda_check(cuLaunchKernel(swap_,(n+255)/256,1,1,256,1,1,0,stream_,convert,nullptr),"BGRA to RGBA on GPU");
            }else if(c.format==layout::nv12){
                pixels=c.rgba->native_range(0,c.texture_bytes);copy_pitch=size_t(w)*4;void* convert[]={&src,&uv,&pixels,&w,&h,&pitch,&uvpitch};
                native_cuda_check(cuLaunchKernel(nv12_convert_,(n+255)/256,1,1,256,1,1,0,stream_,convert,nullptr),"NV12 BT.601 limited to RGBA on GPU");
            }
            // Map/unmap provide ordered ownership transitions with OpenGL.
            native_cuda_check(cuEventRecord(convert_end_,stream_),"convert end");
            auto host=clock_type::now();
            native_cuda_check(cuGraphicsMapResources(1,&target.resource,stream_),"map texture");mapped=true;t.map_host=since(host);
            CUarray array=nullptr;
            native_cuda_check(cuGraphicsSubResourceGetMappedArray(&array,target.resource,0,0),"mapped texture array");
            CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_DEVICE;copy.srcDevice=pixels;copy.srcPitch=copy_pitch;
            copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=array;copy.WidthInBytes=size_t(w)*4;copy.Height=h;
            native_cuda_check(cuEventRecord(begin_,stream_),"record copy start");
            native_cuda_check(cuMemcpy2DAsync(&copy,stream_),"GPU range to texture");
            native_cuda_check(cuEventRecord(end_,stream_),"record copy end");
            host=clock_type::now();
            auto unmap=cuGraphicsUnmapResources(1,&target.resource,stream_);
            if(unmap!=CUDA_SUCCESS)std::abort();mapped=false;t.unmap_host=since(host);
            if(c.shared)c.shared->signal_done(stream_);
            host=clock_type::now();
            native_cuda_check(cuStreamSynchronize(stream_),"retire texture transfer");t.wait_host=since(host);
            if(c.shared)c.shared->retired();
            auto interval=[](CUevent a,CUevent b){float ms=0;native_cuda_check(cuEventElapsedTime(&ms,a,b),"GPU event interval");return double(ms);};
            t.generate=interval(generate_begin_,generate_end_);t.convert=interval(generate_end_,convert_end_);t.copy=interval(begin_,end_);
            c.front=back;c.initialized=true;t.update_host=since(update_start);return t;
        }catch(...){
            if(mapped&&cuGraphicsUnmapResources(1,&target.resource,stream_)!=CUDA_SUCCESS)std::abort();
            if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
            throw;
        }
    }
};
static void draw(const window& win,const texture_channel& c){
    RECT r{};GetClientRect(win.hwnd,&r);auto w=r.right,h=r.bottom;
    if(w<=0||h<=0)return;
    glViewport(0,0,w,h);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
    if(c.initialized){
        const double scale=std::min(double(w)/c.w,double(h)/c.h);
        const float x=static_cast<float>(c.w*scale/w),y=static_cast<float>(c.h*scale/h);
        glMatrixMode(GL_PROJECTION);glLoadIdentity();glMatrixMode(GL_MODELVIEW);glLoadIdentity();
        glEnable(GL_TEXTURE_2D);glBindTexture(GL_TEXTURE_2D,c.slots[c.front].texture);glColor4f(1,1,1,1);
        glBegin(GL_QUADS);
        glTexCoord2f(0,0);glVertex2f(-x,y);glTexCoord2f(1,0);glVertex2f(x,y);
        glTexCoord2f(1,1);glVertex2f(x,-y);glTexCoord2f(0,1);glVertex2f(-x,-y);
        glEnd();glDisable(GL_TEXTURE_2D);
    }
    gl_check("draw texture");win_check(SwapBuffers(win.dc)!=0,"SwapBuffers");
}

static void clear_preview(const window& win){
    RECT rect{};GetClientRect(win.hwnd,&rect);
    if(rect.right<=0||rect.bottom<=0)return;
    glViewport(0,0,rect.right,rect.bottom);glClearColor(0,0,0,1);glClear(GL_COLOR_BUFFER_BIT);
    gl_check("clear preview");win_check(SwapBuffers(win.dc)!=0,"SwapBuffers");
}
struct discovered_channel {
    gp::registered_source registration;
    std::unique_ptr<texture_channel> texture;
    uint64_t received=0,rendered=0,dropped=0;
    clock_type::time_point last_frame{};
};
static int run_discovery(const window& win,ui& u,const std::shared_ptr<native_cuda_context>& ctx,CUdevice device,unsigned slot_count,bool uncapped){
    constexpr size_t max_channels=8;
    CUuuid uuid{};native_cuda_check(cuDeviceGetUuid(&uuid,device),"CUDA device UUID");
    const auto gpu_uuid=gp::uuid_hex(uuid.bytes);
    std::vector<discovered_channel> channels;
    transfer_engine engine;
    std::set<std::string> reported;
    u.count=0;u.selected=0;
    auto next_scan=clock_type::now(),next_present=next_scan,last_title=next_scan-1s;
    std::string last_selected;
    uint64_t total_rendered=0,total_dropped=0,texture_bytes=0;double copy_ms=0;
    std::cout<<"source=automatic_registered_gpu_frames registry="<<gp::video_registry_directory().string()
             <<" gpu_uuid="<<gpu_uuid<<" max_channels="<<max_channels<<"\n";
    auto refresh=[&]{
        const auto selected=channels.empty()?std::string{}:channels[u.selected].registration.id();
        const auto discovered=gp::discover_video_sources();
        std::set<std::string> live;
        for(const auto& entry:discovered)if(entry.share.uuid==gpu_uuid)live.insert(entry.id());
        for(auto it=channels.begin();it!=channels.end();){
            if(!live.count(it->registration.id())||it->texture->shared->closed()){
                std::cout<<"source_removed="<<it->registration.share.name<<" received="<<it->received
                         <<" rendered="<<it->rendered<<" dropped="<<it->dropped<<"\n";
                it=channels.erase(it);u.dirty=true;
            }else ++it;
        }
        for(auto it=reported.begin();it!=reported.end();){
            if(!live.count(*it))it=reported.erase(it);else ++it;
        }
        for(const auto& entry:discovered){
            if(channels.size()>=max_channels)break;
            if(entry.share.uuid!=gpu_uuid||std::any_of(channels.begin(),channels.end(),[&](const auto& c){return c.registration.id()==entry.id();}))continue;
            try{
                auto input=std::make_unique<gp::shared_frame>(entry.share,device);
                if(input->closed()||!gp::registration_live(entry))continue;
                auto texture=std::make_unique<texture_channel>(ctx,entry.share.frame,0,slot_count,std::move(input));
                std::cout<<"source_discovered="<<entry.share.name<<" producer_pid="<<entry.pid
                         <<" gpu_va=0x"<<std::hex<<texture->base<<std::dec<<" format="<<format_name(texture->format)
                         <<" resolution="<<texture->w<<"x"<<texture->h<<" allocation_bytes="<<texture->length<<"\n";
                channels.push_back({entry,std::move(texture)});reported.erase(entry.id());u.dirty=true;
            }catch(const std::exception& e){
                if(reported.insert(entry.id()).second)std::cerr<<"source_unavailable="<<entry.share.name<<" reason="<<e.what()<<"\n";
            }
        }
        u.count=static_cast<unsigned>(channels.size());
        u.selected=0;
        for(unsigned i=0;i<u.count;++i)if(channels[i].registration.id()==selected){u.selected=i;break;}
    };
    while(!u.quit){
        MSG m{};
        while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){if(m.message==WM_QUIT)u.quit=true;TranslateMessage(&m);DispatchMessageW(&m);}
        if(u.quit)break;
        auto now=clock_type::now();
        if(u.rescan||now>=next_scan){refresh();u.rescan=false;next_scan=now+750ms;}
        if(channels.empty()){
            if(u.dirty||!last_selected.empty()){clear_preview(win);u.dirty=false;last_selected.clear();}
            if(now-last_title>=250ms){
                SetWindowTextW(win.hwnd,L"Roots CUDA GL | No registered GPU video sources | R refresh | Q quit");
                last_title=now;
            }
            std::this_thread::sleep_for(10ms);continue;
        }
        auto& selected=channels[u.selected];
        const bool tuned=last_selected!=selected.registration.id();
        bool work=false,presented=false;
        // Release unselected/paused frames using the GPU semaphore handoff;
        // these channels continue running without extra texture copies.
        for(size_t i=0;i<channels.size();++i){
            auto& ch=channels[i];auto& c=*ch.texture;
            const bool visible=i==u.selected&&!u.paused;
            if(visible&&!uncapped&&!tuned&&now<next_present&&c.initialized)continue;
            if(!c.shared->try_claim())continue;
            ++ch.received;ch.last_frame=clock_type::now();work=true;
            if(visible){
                const auto t=engine.update(c,0);
                ++ch.rendered;++total_rendered;texture_bytes+=c.texture_bytes;copy_ms+=t.copy;
                draw(win,c);presented=true;u.dirty=false;next_present=clock_type::now()+16ms;
            }else{
                engine.discard(*c.shared);++ch.dropped;++total_dropped;
            }
        }
        if(!presented&&(u.dirty||tuned)){draw(win,*selected.texture);u.dirty=false;}
        if(tuned||now-last_title>=250ms){
            auto& c=*selected.texture;
            const bool recent=selected.received&&clock_type::now()-selected.last_frame<2s;
            std::ostringstream title;
            title<<"Roots CUDA GL | "<<u.selected+1<<"/"<<u.count<<" | "<<selected.registration.share.name
                 <<" | "<<c.w<<"x"<<c.h<<" "<<format_name(c.format)<<" | VA 0x"<<std::hex<<c.base<<std::dec
                 <<" | "<<(u.paused?"PAUSED":recent?"LIVE":c.initialized?"IDLE":"WAITING")
                 <<" | RX "<<selected.received<<" | Left/Right, R";
            SetWindowTextA(win.hwnd,title.str().c_str());last_title=now;
        }
        last_selected=selected.registration.id();
        if(!work||!uncapped)std::this_thread::sleep_for(1ms);
    }
    std::cout<<"gpu_video_discovery rendered="<<total_rendered<<" dropped_inactive="<<total_dropped
             <<" texture_copy_bytes="<<texture_bytes<<" copy_event_ms="<<copy_ms
             <<" host_frame_upload_bytes=0 host_frame_readback_bytes=0 external_allocations_read=authorized_registered_only\n";
    return 0;
}

int main(int argc,char** argv){
    try{
        unsigned limit=0,slot_count=2;bool pitched=true,uncapped=false,discover=false,demo=false,list_sources=false;
        std::vector<gp::shared_descriptor> shares;
        for(int i=1;i<argc;++i){
            const std::string_view arg=argv[i];
            if(arg=="--discover")discover=true;
            else if(arg=="--demo")demo=true;
            else if(arg=="--list-sources")list_sources=true;
            else if(arg=="--shared"&&i+1<argc){
                if(shares.size()>=8)throw std::invalid_argument("maximum eight shared sources");
                auto d=gp::read_share(argv[++i]);
                if(std::any_of(shares.begin(),shares.end(),[&](const auto& s){return s.name==d.name;}))throw std::invalid_argument("duplicate shared source");
                shares.push_back(std::move(d));
            }else if(arg=="--single-buffer")slot_count=1;
            else if(arg=="--tight")pitched=false;
            else if(arg=="--uncapped")uncapped=true;
            else if(arg=="--frames"&&i+1<argc){
                const auto* value=argv[++i];size_t used=0;auto n=std::stoul(value,&used);
                if(used!=std::strlen(value)||!n||n>10000)throw std::invalid_argument("frames 1..10000");
                limit=static_cast<unsigned>(n);
            }else throw std::invalid_argument("usage: fabric-video-gl [--discover | --list-sources | --shared MANIFEST ... | --demo | --frames N] [--single-buffer] [--tight] [--uncapped]");
        }
        if((discover||list_sources)&&(!shares.empty()||limit||demo))throw std::invalid_argument("select only one source mode");
        if(!shares.empty()&&(limit||demo))throw std::invalid_argument("--frames/--demo are synthetic modes");
        if(list_sources){
            for(const auto& r:gp::discover_video_sources())
                std::cout<<"source="<<r.share.name<<" pid="<<r.pid<<" gpu_uuid="<<r.share.uuid
                         <<" resolution="<<r.share.frame.width<<"x"<<r.share.frame.height<<" format="<<format_name(r.share.frame.format)<<"\n";
            return 0;
        }
        discover=discover||(shares.empty()&&!limit&&!demo);
        ui u;if(discover)u.count=0;else if(!shares.empty())u.count=static_cast<unsigned>(shares.size());window win(u);
        native_cuda_check(cuInit(0),"cuInit");
        unsigned count=0;CUdevice devices[16]{};
        native_cuda_check(cuGLGetDevices(&count,devices,16,CU_GL_DEVICE_LIST_ALL),"CUDA device for WGL context (select NVIDIA high-performance GPU)");
        if(!count)throw std::runtime_error("No CUDA device associated with current OpenGL context");
        std::cout<<"GL renderer="<<reinterpret_cast<const char*>(glGetString(GL_RENDERER))<<" cuda_device="<<devices[0]<<'\n';
        auto ctx=std::make_shared<native_cuda_context>(devices[0]);native_cuda_context::scope scope(*ctx);
        if(discover)return run_discovery(win,u,ctx,devices[0],slot_count,uncapped);
        std::vector<std::unique_ptr<texture_channel>> channels;
        if(shares.empty()){
            for(unsigned i=0;i<u.count;++i)channels.push_back(std::make_unique<texture_channel>(ctx,gp::demo_layout(i,pitched),i,slot_count));
        }else for(auto& d:shares){
            auto imported=std::make_unique<gp::shared_frame>(d,devices[0]);
            channels.push_back(std::make_unique<texture_channel>(ctx,d.frame,0,slot_count,std::move(imported)));
        }
        // Engine dies before channels; CUDA and GL contexts outlive both.
        transfer_engine engine;
        uint64_t bytes=0;double copy_ms=0;unsigned frames=0;std::vector<unsigned> presented(channels.size());
        std::vector<timing> stage(channels.size());double redraw_ms=0;
        auto start=clock_type::now(),next=start,last_title=start-1s;
        unsigned last=u.count;
        std::cout<<"source="<<(shares.empty()?"owned_gpu_test_cards":"authorized_shared_gpu_frames")<<" texture_slots="<<slot_count<<" pitched="<<(shares.empty()?(pitched?"yes":"no"):"source_metadata")<<" uncapped="<<(uncapped?"yes":"no")<<" host_frame_upload_bytes=0 host_frame_readback_bytes=0\n";
        for(unsigned i=0;i<channels.size();++i){const auto& c=*channels[i];
            std::cout<<"channel="<<i+1<<" gpu_va=0x"<<std::hex<<c.base<<" plane0_va=0x"<<(c.base+c.descriptor.first.offset)<<std::dec<<" bytes="<<c.length<<" format="<<format_name(c.format)<<" resolution="<<c.w<<"x"<<c.h<<" plane0_offset="<<c.descriptor.first.offset<<" plane0_pitch="<<c.descriptor.first.pitch<<" plane1_offset="<<c.descriptor.second.offset<<" plane1_pitch="<<c.descriptor.second.pitch<<'\n';}
        while(!u.quit){
            MSG m{};while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){if(m.message==WM_QUIT)u.quit=true;TranslateMessage(&m);DispatchMessageW(&m);}
            if(u.quit)break;
            if(limit&&frames>=limit)break;
            if(limit)u.selected=(frames/30)%u.count;
            auto now=clock_type::now();auto& c=*channels[u.selected];bool tuned=last!=u.selected;
            const bool wants_frame=(!u.paused&&(uncapped||now>=next))||tuned||!c.initialized;
            const bool ready=wants_frame&&(!c.shared||c.shared->try_claim());
            if(ready){
                auto t=engine.update(c,frames);
                bytes+=c.texture_bytes;copy_ms+=t.copy;++frames;++presented[u.selected];
                auto begin=clock_type::now();draw(win,c);t.present_host=since(begin);
                auto& sum=stage[u.selected];sum.generate+=t.generate;sum.convert+=t.convert;sum.copy+=t.copy;sum.map_host+=t.map_host;sum.unmap_host+=t.unmap_host;sum.wait_host+=t.wait_host;sum.update_host+=t.update_host;sum.present_host+=t.present_host;
                last=u.selected;u.dirty=false;next=now+16ms;
            }else if(u.dirty||tuned){auto begin=clock_type::now();draw(win,c);redraw_ms+=since(begin);u.dirty=false;last=u.selected;}
            if(tuned||now-last_title>=250ms){
                std::ostringstream title;title<<"Roots CUDA GL | "<<(c.shared?"SHARED ":"SYNTHETIC ")<<u.selected+1<<"/"<<u.count<<(c.shared?" | "+c.shared->descriptor().name:"")<<" | VA 0x"<<std::hex<<c.base<<std::dec
                    <<" | "<<c.w<<"x"<<c.h<<" "<<format_name(c.format)<<" -> RGBA"<<" | copy "<<std::fixed<<std::setprecision(2)
                    <<(copy_ms?bytes/copy_ms/1e6:0)<<" GB/s | "<<(c.shared?(c.shared->closed()?"Producer closed | ":!c.initialized?"Waiting for frame | ":""):"")<<(u.paused?"Paused | ":"")<<"Left/Right";
                SetWindowTextA(win.hwnd,title.str().c_str());last_title=now;
            }
            if(!uncapped||u.paused||!ready)std::this_thread::sleep_for(1ms);
        }
        const auto elapsed=std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
        std::cout<<"cuda_gl_preview frames="<<frames<<" channels_presented=";
        for(size_t i=0;i<presented.size();++i)std::cout<<(i?",":"")<<presented[i];
        std::cout<<" texture_copy_bytes="<<bytes<<" copy_event_ms="<<copy_ms<<" copy_event_GBps="<<(copy_ms?bytes/copy_ms/1e6:0)
            <<" elapsed_ms="<<elapsed<<" host_frame_upload_bytes=0 host_frame_readback_bytes=0 external_allocations_read="<<(shares.empty()?"no":"authorized_shared_only")<<"\n";
        for(unsigned i=0;i<channels.size();++i)if(presented[i]){
            const auto& t=stage[i];const auto n=presented[i];
            std::cout<<"channel_timing="<<i+1<<" frames="<<n
                <<" gpu_generate_ms="<<t.generate<<" gpu_convert_ms="<<t.convert<<" gpu_copy_ms="<<t.copy
                <<" host_map_ms="<<t.map_host<<" host_unmap_ms="<<t.unmap_host<<" host_wait_ms="<<t.wait_host
                <<" host_update_ms="<<t.update_host<<" host_present_ms="<<t.present_host
                <<" avg_update_ms="<<t.update_host/n<<" avg_present_ms="<<t.present_host/n<<'\n';
        }
        std::cout<<"redraw_host_ms="<<redraw_ms<<" texture_slots="<<slot_count<<" async_overlap_claimed=no\n";
        return limit&&frames!=limit?1:0;
    }catch(const std::exception& e){std::cerr<<"CUDA GL preview: "<<e.what()<<'\n';return 1;}
}
