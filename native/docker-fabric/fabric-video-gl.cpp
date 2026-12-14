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
    bool quit=false,paused=false,dirty=true;
    unsigned selected=0;
    static constexpr unsigned count=3;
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
            u->selected=(u->selected+(w==VK_LEFT?ui::count-1:1))%ui::count;u->dirty=true;
        }else if(w==VK_SPACE){u->paused=!u->paused;u->dirty=true;}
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

enum class layout {rgba,bgra,nv12};
static const char* format_name(layout f){return f==layout::rgba?"RGBA":f==layout::bgra?"BGRA":"NV12";}
struct texture_channel {
    std::shared_ptr<native_cuda_context> context;
    const unsigned w,h;
    const layout format;
    const unsigned palette;
    const size_t length,texture_bytes;
    native_cuda_buffer source;
    std::unique_ptr<native_cuda_buffer> rgba;
    GLuint texture=0;
    CUgraphicsResource resource=nullptr;
    CUdeviceptr base=0;
    bool initialized=false;
    texture_channel(std::shared_ptr<native_cuda_context> c,unsigned width,unsigned height,layout f,unsigned color)
        :context(std::move(c)),w(width),h(height),format(f),palette(color),
         length(f==layout::nv12?size_t(w)*h*3/2:size_t(w)*h*4),texture_bytes(size_t(w)*h*4),source(context,length){
        try{
            size_t actual=0;auto p=source.native_range(0,length);
            native_cuda_check(cuMemGetAddressRange(&base,&actual,p),"owned VA extent");
            if(base!=p||actual<length)throw std::runtime_error("owned VA mismatch");
            if(!w||!h||w>4096||h>4096||(format==layout::nv12&&(w%2||h%2)))throw std::invalid_argument("source geometry");
            if(format!=layout::rgba)rgba=std::make_unique<native_cuda_buffer>(context,texture_bytes);
            glGenTextures(1,&texture);glBindTexture(GL_TEXTURE_2D,texture);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP);glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,w,h,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);gl_check("allocate GL texture");
            native_cuda_check(cuGraphicsGLRegisterImage(&resource,texture,GL_TEXTURE_2D,CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD),"register GL texture");
        }catch(...){cleanup();throw;}
    }
    void cleanup()noexcept{
        if(resource){
            if(cuGraphicsUnregisterResource(resource)!=CUDA_SUCCESS)std::abort();
            resource=nullptr;
        }
        if(texture){glDeleteTextures(1,&texture);texture=0;}
    }
    ~texture_channel(){cleanup();}
    texture_channel(const texture_channel&)=delete;
    CUdeviceptr validated_source(){
        auto p=source.native_range(0,length);CUdeviceptr start=0;size_t actual=0;
        native_cuda_check(cuMemGetAddressRange(&start,&actual,p),"revalidate owned VA");
        if(start!=base||p!=base||actual<length)throw std::runtime_error("owned source range invalid");
        return p;
    }
};

class transfer_engine {
    CUmodule module_=nullptr;CUfunction generate_=nullptr,swap_=nullptr,nv12_generate_=nullptr,nv12_convert_=nullptr;CUstream stream_=nullptr;
    CUevent begin_=nullptr,end_=nullptr;
public:
    transfer_engine(){
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"create transfer stream");
            native_cuda_check(cuEventCreate(&begin_,0),"copy start event");
            native_cuda_check(cuEventCreate(&end_,0),"copy end event");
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
        if(stream_)cuStreamDestroy(stream_);
    }
    float update(texture_channel& c,unsigned frame){
        auto src=c.validated_source();unsigned w=c.w,h=c.h,palette=c.palette,bgra=c.format==layout::bgra?1u:0u,n=w*h;
        void* args[]={&src,&w,&h,&frame,&palette,&bgra};bool mapped=false;
        try{
            if(c.format==layout::nv12){
                void* gen[]={&src,&w,&h,&frame};
                native_cuda_check(cuLaunchKernel(nv12_generate_,(n+255)/256,1,1,256,1,1,0,stream_,gen,nullptr),"generate NV12 on GPU");
            }else native_cuda_check(cuLaunchKernel(generate_,(n+255)/256,1,1,256,1,1,0,stream_,args,nullptr),"generate owned frame on GPU");
            auto pixels=src;
            if(c.format==layout::bgra){
                pixels=c.rgba->native_range(0,c.texture_bytes);void* convert[]={&src,&pixels,&n};
                native_cuda_check(cuLaunchKernel(swap_,(n+255)/256,1,1,256,1,1,0,stream_,convert,nullptr),"BGRA to RGBA on GPU");
            }else if(c.format==layout::nv12){
                pixels=c.rgba->native_range(0,c.texture_bytes);void* convert[]={&src,&pixels,&w,&h};
                native_cuda_check(cuLaunchKernel(nv12_convert_,(n+255)/256,1,1,256,1,1,0,stream_,convert,nullptr),"NV12 BT.601 limited to RGBA on GPU");
            }
            // Map/unmap provide ordered ownership transitions with OpenGL.
            native_cuda_check(cuGraphicsMapResources(1,&c.resource,stream_),"map texture");mapped=true;
            CUarray array=nullptr;
            native_cuda_check(cuGraphicsSubResourceGetMappedArray(&array,c.resource,0,0),"mapped texture array");
            CUDA_MEMCPY2D copy{};copy.srcMemoryType=CU_MEMORYTYPE_DEVICE;copy.srcDevice=pixels;copy.srcPitch=size_t(w)*4;
            copy.dstMemoryType=CU_MEMORYTYPE_ARRAY;copy.dstArray=array;copy.WidthInBytes=size_t(w)*4;copy.Height=h;
            native_cuda_check(cuEventRecord(begin_,stream_),"record copy start");
            native_cuda_check(cuMemcpy2DAsync(&copy,stream_),"GPU range to texture");
            native_cuda_check(cuEventRecord(end_,stream_),"record copy end");
            auto unmap=cuGraphicsUnmapResources(1,&c.resource,stream_);
            if(unmap!=CUDA_SUCCESS)std::abort();mapped=false;
            native_cuda_check(cuStreamSynchronize(stream_),"retire texture transfer");
            float ms=0;native_cuda_check(cuEventElapsedTime(&ms,begin_,end_),"texture copy interval");
            c.initialized=true;return ms;
        }catch(...){
            if(mapped&&cuGraphicsUnmapResources(1,&c.resource,stream_)!=CUDA_SUCCESS)std::abort();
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
        glEnable(GL_TEXTURE_2D);glBindTexture(GL_TEXTURE_2D,c.texture);glColor4f(1,1,1,1);
        glBegin(GL_QUADS);
        glTexCoord2f(0,0);glVertex2f(-x,y);glTexCoord2f(1,0);glVertex2f(x,y);
        glTexCoord2f(1,1);glVertex2f(x,-y);glTexCoord2f(0,1);glVertex2f(-x,-y);
        glEnd();glDisable(GL_TEXTURE_2D);
    }
    gl_check("draw texture");win_check(SwapBuffers(win.dc)!=0,"SwapBuffers");
}
int main(int argc,char** argv){
    try{
        unsigned limit=0;
        if(argc!=1){
            if(argc!=3||std::string_view(argv[1])!="--frames")throw std::invalid_argument("usage: fabric-video-gl [--frames N]");
            size_t used=0;auto n=std::stoul(argv[2],&used);
            if(used!=std::strlen(argv[2])||!n||n>10000)throw std::invalid_argument("frames 1..10000");
            limit=static_cast<unsigned>(n);
        }
        ui u;window win(u);
        native_cuda_check(cuInit(0),"cuInit");
        unsigned count=0;CUdevice devices[16]{};
        native_cuda_check(cuGLGetDevices(&count,devices,16,CU_GL_DEVICE_LIST_ALL),"CUDA device for WGL context (select NVIDIA high-performance GPU)");
        if(!count)throw std::runtime_error("No CUDA device associated with current OpenGL context");
        std::cout<<"GL renderer="<<reinterpret_cast<const char*>(glGetString(GL_RENDERER))<<" cuda_device="<<devices[0]<<'\n';
        auto ctx=std::make_shared<native_cuda_context>(devices[0]);native_cuda_context::scope scope(*ctx);
        std::array<std::unique_ptr<texture_channel>,3> channels;
        channels[0]=std::make_unique<texture_channel>(ctx,512,512,layout::rgba,0);
        channels[1]=std::make_unique<texture_channel>(ctx,640,480,layout::bgra,1);
        channels[2]=std::make_unique<texture_channel>(ctx,1280,720,layout::nv12,2);
        // Engine dies before channels; CUDA and GL contexts outlive both.
        transfer_engine engine;
        uint64_t bytes=0;double copy_ms=0;unsigned frames=0;std::array<unsigned,3> presented{};
        auto start=clock_type::now(),next=start,last_title=start-1s;
        unsigned last=ui::count;
        std::cout<<"source=owned_gpu_test_cards host_frame_upload_bytes=0 host_frame_readback_bytes=0\n";
        for(unsigned i=0;i<channels.size();++i){const auto& c=*channels[i];
            std::cout<<"channel="<<i+1<<" gpu_va=0x"<<std::hex<<c.base<<std::dec<<" bytes="<<c.length<<" format="<<format_name(c.format)<<" resolution="<<c.w<<"x"<<c.h<<'\n';}
        while(!u.quit){
            MSG m{};while(PeekMessageW(&m,nullptr,0,0,PM_REMOVE)){if(m.message==WM_QUIT)u.quit=true;TranslateMessage(&m);DispatchMessageW(&m);}
            if(u.quit)break;
            if(limit&&frames>=limit)break;
            if(limit)u.selected=(frames/30)%ui::count;
            auto now=clock_type::now();auto& c=*channels[u.selected];bool tuned=last!=u.selected;
            if((!u.paused&&now>=next)||tuned||!c.initialized){
                const auto ms=engine.update(c,frames);
                bytes+=c.texture_bytes;copy_ms+=ms;++frames;++presented[u.selected];
                draw(win,c);last=u.selected;u.dirty=false;next=now+16ms;
            }else if(u.dirty){draw(win,c);u.dirty=false;}
            if(tuned||now-last_title>=250ms){
                std::ostringstream title;title<<"Roots CUDA GL | SYNTHETIC "<<u.selected+1<<"/3 | VA 0x"<<std::hex<<c.base<<std::dec
                    <<" | "<<c.w<<"x"<<c.h<<" "<<format_name(c.format)<<" -> RGBA"<<" | copy "<<std::fixed<<std::setprecision(2)
                    <<(copy_ms?bytes/copy_ms/1e6:0)<<" GB/s | "<<(u.paused?"Paused | ":"")<<"Left/Right";
                SetWindowTextA(win.hwnd,title.str().c_str());last_title=now;
            }
            std::this_thread::sleep_for(1ms);
        }
        const auto elapsed=std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
        std::cout<<"cuda_gl_preview frames="<<frames<<" channels_presented="<<presented[0]<<","<<presented[1]<<","<<presented[2]
            <<" texture_copy_bytes="<<bytes<<" copy_event_ms="<<copy_ms<<" copy_event_GBps="<<(copy_ms?bytes/copy_ms/1e6:0)
            <<" elapsed_ms="<<elapsed<<" host_frame_upload_bytes=0 host_frame_readback_bytes=0 external_allocations_read=no\n";
        return limit&&frames!=limit?1:0;
    }catch(const std::exception& e){std::cerr<<"CUDA GL preview: "<<e.what()<<'\n';return 1;}
}
