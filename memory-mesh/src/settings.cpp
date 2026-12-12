#include "roots/windows_arena.hpp"
#include <shlobj.h>
#include <dxgi1_4.h>
#include <string>
#include <array>
#include <memory>
using namespace roots::memory;
namespace {
constexpr int save_id=101, test_id=102;
std::array<HWND,5> edits{};
HWND status{}, telemetry{};
std::filesystem::path config;
std::wstring default_dir;
const wchar_t* keys[]={L"RamMiB",L"GpuMiB",L"ArenaMiB",L"TransferKiB",L"Directory"};
const wchar_t* defaults[]={L"1024",L"2048",L"4096",L"2048",L""};
std::wstring text(HWND h) {
    const int n=GetWindowTextLengthW(h); std::wstring s(n+1,L'\0');
    const int read=GetWindowTextW(h,s.data(),n+1); s.resize(read); return s;
}
std::uint64_t number(HWND h) {
    auto s=text(h); if(s.empty() || s.find_first_not_of(L"0123456789")!=std::wstring::npos) throw std::invalid_argument("Enter whole positive numbers");
    return std::stoull(s);
}
policy read_policy() {
    policy p{number(edits[0]),number(edits[1]),number(edits[2]),number(edits[3])}; p.validate(); return p;
}
std::filesystem::path directory() {
    const auto s=text(edits[4]); if(s.empty() || s.find_first_of(L"\r\n\"")!=std::wstring::npos) throw std::invalid_argument("Enter a valid local absolute directory");
    std::filesystem::path p(s); if(!p.is_absolute() || p.root_name().native().size()!=2 || p.root_name().native()[1]!=L':') throw std::invalid_argument("Use a local drive path");
    const auto type=GetDriveTypeW(p.root_path().c_str()); if(type!=DRIVE_FIXED) throw std::invalid_argument("Use a fixed local drive"); return p;
}
void child(HWND parent,const wchar_t* cls,const wchar_t* value,DWORD style,int x,int y,int w,int h,int id=0) {
    CreateWindowExW(0,cls,value,WS_CHILD|WS_VISIBLE|style,x,y,w,h,parent,reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),GetModuleHandleW(nullptr),nullptr);
}
void refresh_telemetry() {
    MEMORYSTATUSEX ram{};ram.dwLength=sizeof(ram);
    std::wstring s=L"RAM available: ";
    if(GlobalMemoryStatusEx(&ram))s+=std::to_wstring(ram.ullAvailPhys/MiB)+L" / "+std::to_wstring(ram.ullTotalPhys/MiB)+L" MiB";else s+=L"unavailable";
    s+=L"\r\nBacking volume free: ";
    try {ULARGE_INTEGER free{};auto root=directory().root_path();
        if(GetDiskFreeSpaceExW(root.c_str(),&free,nullptr,nullptr))s+=std::to_wstring(free.QuadPart/MiB)+L" MiB";else s+=L"unavailable";
    } catch(...) {s+=L"unavailable";}
    IDXGIFactory1* factory=nullptr;
    if(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))){
        for(UINT i=0;;++i){
            IDXGIAdapter1* adapter=nullptr;
            if(factory->EnumAdapters1(i,&adapter)!=S_OK)break;
            DXGI_ADAPTER_DESC1 desc{};IDXGIAdapter3* budget=nullptr;
            if(SUCCEEDED(adapter->GetDesc1(&desc))&&!(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)&&SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&budget)))){
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if(SUCCEEDED(budget->QueryVideoMemoryInfo(0,DXGI_MEMORY_SEGMENT_GROUP_LOCAL,&info))){
                    s+=L"\r\n";s+=desc.Description;s+=L": "+std::to_wstring(info.CurrentUsage/MiB)+L" / "+std::to_wstring(info.Budget/MiB)+L" MiB";
                }
                budget->Release();
            }
            adapter->Release();
        }
        factory->Release();
    }
    SetWindowTextW(telemetry,s.c_str());
}
LRESULT CALLBACK wndproc(HWND h,UINT msg,WPARAM w,LPARAM l) {
    switch(msg) {
    case WM_CREATE: {
        const wchar_t* labels[]={L"RAM target (MiB, planned)",L"GPU target (MiB, planned)",L"Per-arena cap (MiB)",L"Max transfer (KiB, planned)",L"Backing directory"};
        child(h,L"STATIC",L"Roots Memory Mesh | Experimental runtime",0,18,15,525,24);
        for(int i=0;i<5;++i) {
            const int y=52+i*35;
            child(h,L"STATIC",labels[i],0,18,y+4,225,25);
            wchar_t value[32768]{};
            GetPrivateProfileStringW(L"Memory",keys[i],i==4?default_dir.c_str():defaults[i],value,32768,config.c_str());
            edits[i]=CreateWindowExW(WS_EX_CLIENTEDGE,L"EDIT",value,WS_CHILD|WS_VISIBLE|WS_TABSTOP|ES_AUTOHSCROLL,250,y,290,27,h,nullptr,GetModuleHandleW(nullptr),nullptr);
            SendMessageW(edits[i],EM_SETLIMITTEXT,i==4?32760:12,0);
        }
        child(h,L"BUTTON",L"Save settings",WS_TABSTOP,18,235,130,32,save_id);
        child(h,L"BUTTON",L"Test 1 MiB arena",WS_TABSTOP,160,235,155,32,test_id);
        child(h,L"STATIC",L"File-backed paging active. Fabric migration available in benchmark; no driver.",0,18,280,520,40);
        status=CreateWindowW(L"STATIC",L"Ready",WS_CHILD|WS_VISIBLE,18,327,525,48,h,nullptr,GetModuleHandleW(nullptr),nullptr);
        child(h,L"STATIC",L"Live hardware — GPU values scoped to this settings process",0,18,380,525,25);
        telemetry=CreateWindowW(L"STATIC",L"",WS_CHILD|WS_VISIBLE,18,407,525,115,h,nullptr,GetModuleHandleW(nullptr),nullptr);
        refresh_telemetry();SetTimer(h,1,2000,nullptr);
        return 0;
    }
    case WM_TIMER: if(w==1){refresh_telemetry();return 0;}break;
    case WM_COMMAND: if(HIWORD(w)==BN_CLICKED && (LOWORD(w)==save_id || LOWORD(w)==test_id)) {
        try {
            const auto p=read_policy(); const auto dir=directory();
            if(LOWORD(w)==save_id) {
                for(int i=0;i<5;++i) if(!WritePrivateProfileStringW(L"Memory",keys[i],text(edits[i]).c_str(),config.c_str())) throw std::runtime_error("Could not save settings; file may be partially updated");
                SetWindowTextW(status,L"Settings saved. Arena cap enforced by runtime; other targets are advisory.");
            } else {
                file_arena a(dir,MiB,p); a.data()[0]=std::byte{42}; a.data()[MiB-1]=std::byte{17}; a.flush();
                if(a.data()[0]!=std::byte{42} || a.data()[MiB-1]!=std::byte{17}) throw std::runtime_error("Arena test failed");
                SetWindowTextW(status,L"PASS: created, wrote, flushed and read a 1 MiB mapped arena.");
            }
        } catch(const std::exception& e) { MessageBoxA(h,e.what(),"Roots Memory Mesh",MB_OK|MB_ICONERROR); }
        return 0;
    } break;
    case WM_DESTROY: KillTimer(h,1); PostQuitMessage(0); return 0;
    }
    return DefWindowProcW(h,msg,w,l);
}
}
int WINAPI wWinMain(HINSTANCE instance,HINSTANCE,PWSTR,int show) {
    PWSTR appdata=nullptr;
    if(FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData,0,nullptr,&appdata))) return 1;
    std::filesystem::path home(appdata); CoTaskMemFree(appdata);
    try { home/=L"RootsMemoryMesh"; std::filesystem::create_directories(home); config=home/L"settings.ini"; default_dir=(home/L"arenas").native(); }
    catch(const std::exception& e) { MessageBoxA(nullptr,e.what(),"Roots Memory Mesh",MB_OK|MB_ICONERROR); return 1; }
    WNDCLASSW wc{}; wc.lpfnWndProc=wndproc; wc.hInstance=instance; wc.lpszClassName=L"RootsMemorySettings"; wc.hCursor=LoadCursor(nullptr,IDC_ARROW); wc.hbrBackground=reinterpret_cast<HBRUSH>(COLOR_WINDOW+1);
    if(!RegisterClassW(&wc)) return 1;
    HWND h=CreateWindowW(wc.lpszClassName,L"Roots Memory Mesh Settings",WS_OVERLAPPED|WS_CAPTION|WS_SYSMENU|WS_MINIMIZEBOX,CW_USEDEFAULT,CW_USEDEFAULT,580,580,nullptr,nullptr,instance,nullptr);
    if(!h) return 1; ShowWindow(h,show); MSG m{}; int r; while((r=GetMessageW(&m,nullptr,0,0))>0) { if(!IsDialogMessageW(h,&m)) { TranslateMessage(&m); DispatchMessageW(&m); } } return r<0?1:static_cast<int>(m.wParam);
}
