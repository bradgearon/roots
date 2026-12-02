// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Explicitly initiated, local manual-call qualification worker.
// No call recording, automated dialing, background microphone or network API.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2bth.h>
#include <windows.h>
#include <winsvc.h>
#include <winioctl.h>
#include <bluetoothapis.h>
#include <bthdef.h>
#include <setupapi.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <endpointvolume.h>
#include <audiopolicy.h>
#include <functiondiscoverykeys_devpkey.h>
#include <wrl/client.h>
#include <cstdio>
#include <cwchar>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <array>
#include <thread>
#include <mutex>
#include <chrono>
#include <atomic>
#include <algorithm>
#include <charconv>
#include <optional>
#include <memory>
#include <cstddef>
#include <cmath>
#include "pcm_meter.h"
#include "protocol.h"
#include "pcm_queue.h"
#include "hfp_sdp.h"
#include "hfp_session.h"

using Microsoft::WRL::ComPtr;
using namespace std::chrono_literals;
static HANDLE stopEvent = nullptr;
static bool stopped() {return WaitForSingleObject(stopEvent,0)==WAIT_OBJECT_0;}
static BOOL WINAPI ConsoleStop(DWORD code) {
    if(code==CTRL_C_EVENT||code==CTRL_BREAK_EVENT||code==CTRL_CLOSE_EVENT) {
        if(stopEvent) SetEvent(stopEvent);
        return TRUE;
    }
    return FALSE;
}
struct Handle {
    HANDLE h=INVALID_HANDLE_VALUE;
    Handle()=default;
    explicit Handle(HANDLE value):h(value){}
    Handle(const Handle&)=delete; Handle& operator=(const Handle&)=delete;
    ~Handle(){if(h&&h!=INVALID_HANDLE_VALUE)CloseHandle(h);}
    bool valid() const {return h&&h!=INVALID_HANDLE_VALUE;}
};
static std::runtime_error err(const char* where,DWORD code) {
    char buf[256]{};
    std::snprintf(buf,sizeof(buf),"%s: 0x%08lX (%lu)",where,code,code);
    return std::runtime_error(buf);
}
static void check(HRESULT result,const char* where) {
    if(FAILED(result))throw err(where,static_cast<DWORD>(result));
}
struct Com {
    Com(){check(CoInitializeEx(nullptr,COINIT_MULTITHREADED),"CoInitializeEx");}
    ~Com(){CoUninitialize();}
};
struct Winsock {
    Winsock(){WSADATA data{}; int e=WSAStartup(MAKEWORD(2,2),&data);if(e)throw err("WSAStartup",e);}
    ~Winsock(){WSACleanup();}
};
struct Socket {
    SOCKET s=INVALID_SOCKET;
    ~Socket(){if(s!=INVALID_SOCKET)closesocket(s);}
};
struct DeviceList {
    HDEVINFO h;
    explicit DeviceList(HDEVINFO x):h(x){}
    ~DeviceList(){if(h!=INVALID_HANDLE_VALUE)SetupDiDestroyDeviceInfoList(h);}
};
struct ControlEvent {
    ControlEvent(){
        stopEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if(!stopEvent)throw err("Create stop event",GetLastError());
        if(!SetConsoleCtrlHandler(ConsoleStop,TRUE)){
            DWORD e=GetLastError();CloseHandle(stopEvent);stopEvent=nullptr;
            throw err("SetConsoleCtrlHandler",e);
        }
    }
    ~ControlEvent(){SetConsoleCtrlHandler(ConsoleStop,FALSE);CloseHandle(stopEvent);stopEvent=nullptr;}
};

static ULONGLONG parseAddress(const wchar_t* text) {
    std::wstring digits;
    for(wchar_t c:std::wstring_view(text)){
        if(c==L':'||c==L'-')continue;
        if(!((c>=L'0'&&c<=L'9')||(c>=L'a'&&c<=L'f')||(c>=L'A'&&c<=L'F')))
            throw std::runtime_error("Bluetooth address must contain 12 hexadecimal digits.");
        digits.push_back(c);
    }
    if(digits.size()!=12)throw std::runtime_error("Bluetooth address must contain 12 hexadecimal digits.");
    auto address=std::wcstoull(digits.c_str(),nullptr,16);
    if(!address)throw std::runtime_error("Zero Bluetooth address.");
    return address;
}
static bool phones(ULONGLONG wanted,bool list,bool discover=false) {
    // Cached diagnostics include remembered and connected devices even if
    // they have not completed bonding. Discovery is explicitly requested,
    // never implicit when checking whether a selected phone may be used.
    BLUETOOTH_DEVICE_SEARCH_PARAMS search{};
    search.dwSize=sizeof(search);
    search.fReturnAuthenticated=TRUE;
    search.fReturnRemembered=TRUE;
    search.fReturnConnected=TRUE;
    search.fReturnUnknown=list?TRUE:FALSE;
    search.fIssueInquiry=discover?TRUE:FALSE;
    search.cTimeoutMultiplier=discover?8:0; // ~10.24 seconds
    search.hRadio=nullptr; // all local radios
    if(list) {
        std::wprintf(L"%ls Bluetooth Classic devices (not restricted to phones).\n",
            discover?L"Searching for nearby and cached":L"Cached");
        if(discover) std::wprintf(L"Keep the phone unlocked with its Bluetooth settings open.\n");
        std::fflush(stdout);
    }
    BLUETOOTH_DEVICE_INFO info{}; info.dwSize=sizeof(info);
    HBLUETOOTH_DEVICE_FIND find=BluetoothFindFirstDevice(&search,&info);
    if(!find){
        DWORD e=GetLastError();
        if(e==ERROR_NO_MORE_ITEMS){
            if(list)std::wprintf(L"No Bluetooth Classic devices found.\n");
            return false;
        }
        throw err("Enumerate Bluetooth Classic devices",e);
    }
    bool matched=false;
    unsigned count=0,paired=0;
    DWORD end=ERROR_SUCCESS;
    do {
        // Discovery does not grant permission to start an audio session.
        // Always require a completed pairing when opening the bridge.
        if(info.fAuthenticated){
            ++paired;
            if(info.Address.ullLong==wanted)matched=true;
        }
        ++count;
        if(list){
            const ULONG major=(info.ulClassofDevice>>8)&0x1f;
            std::wprintf(L"%012llX  %ls  [paired=%ls remembered=%ls connected=%ls class=0x%06lX%ls]\n",
                static_cast<unsigned long long>(info.Address.ullLong),
                info.szName[0]?info.szName:L"(unnamed)",
                info.fAuthenticated?L"yes":L"no",
                info.fRemembered?L"yes":L"no",
                info.fConnected?L"yes":L"no",
                info.ulClassofDevice,
                major==0x02?L" phone-class":L"");
        }
        info.dwSize=sizeof(info);
        if(!BluetoothFindNextDevice(find,&info)){end=GetLastError();break;}
    }while(true);
    BluetoothFindDeviceClose(find);
    if(end!=ERROR_NO_MORE_ITEMS)throw err("Enumerate next Bluetooth device",end);
    if(list){
        std::wprintf(L"%u device(s), %u paired. A phone must be paired before opening HFP.\n",count,paired);
        std::wprintf(L"Phone-class is a hint, not proof of HFP Audio Gateway support.\n");
        if(!discover)std::wprintf(L"If your phone is missing, run --discover-phones.\n");
    }
    return matched;
}
static ComPtr<IMMDeviceEnumerator> enumerator(){
    ComPtr<IMMDeviceEnumerator> e;
    check(CoCreateInstance(__uuidof(MMDeviceEnumerator),nullptr,CLSCTX_ALL,IID_PPV_ARGS(e.GetAddressOf())),
        "Create audio endpoint enumerator");return e;
}
static const wchar_t* roleName(ERole role){
    switch(role){
    case eConsole:return L"console";
    case eMultimedia:return L"multimedia";
    case eCommunications:return L"communications";
    default:return L"unknown";
    }
}
static std::wstring endpointId(IMMDevice* device){
    LPWSTR value=nullptr;check(device->GetId(&value),"Get endpoint ID");
    std::unique_ptr<wchar_t,decltype(&CoTaskMemFree)> owned(value,&CoTaskMemFree);
    return value?std::wstring(value):std::wstring();
}
static std::wstring endpointName(IMMDevice* device){
    ComPtr<IPropertyStore> props;PROPVARIANT name;PropVariantInit(&name);
    std::wstring result=L"(unnamed)";
    if(SUCCEEDED(device->OpenPropertyStore(STGM_READ,props.GetAddressOf()))&&
        SUCCEEDED(props->GetValue(PKEY_Device_FriendlyName,&name))&&name.vt==VT_LPWSTR&&name.pwszVal)
        result=name.pwszVal;
    PropVariantClear(&name);return result;
}
static void listAudio() {
    Com com;auto e=enumerator();
    const ERole roles[]={eConsole,eMultimedia,eCommunications};
    for(auto flow:{eCapture,eRender}){
        std::wprintf(L"%ls endpoints:\n",flow==eCapture?L"Capture":L"Render");
        std::array<std::wstring,3> defaults;
        for(std::size_t i=0;i<defaults.size();++i){
            ComPtr<IMMDevice> device;
            if(SUCCEEDED(e->GetDefaultAudioEndpoint(flow,roles[i],device.GetAddressOf())))
                defaults[i]=endpointId(device.Get());
        }
        ComPtr<IMMDeviceCollection> devices;
        check(e->EnumAudioEndpoints(flow,DEVICE_STATE_ACTIVE,devices.GetAddressOf()),"EnumAudioEndpoints");
        UINT count=0;check(devices->GetCount(&count),"Get endpoint count");
        for(UINT i=0;i<count;++i){
            ComPtr<IMMDevice> device;check(devices->Item(i,device.GetAddressOf()),"Get endpoint");
            const auto id=endpointId(device.Get()),name=endpointName(device.Get());
            std::wstring labels;
            for(std::size_t j=0;j<defaults.size();++j)if(defaults[j]==id){
                if(!labels.empty())labels+=L", ";
                labels+=roleName(roles[j]);
            }
            if(labels.empty())labels=L"not default";
            std::wprintf(L"  %ls [%ls]\n    %ls\n",name.c_str(),labels.c_str(),id.c_str());
        }
    }
}
struct Endpoint {
    ComPtr<IAudioClient> audio;
    UINT32 frames=0;
    explicit Endpoint(EDataFlow flow,const std::wstring& id,ERole role) {
        auto e=enumerator();ComPtr<IMMDevice> d;
        if(id.empty())check(e->GetDefaultAudioEndpoint(flow,role,d.GetAddressOf()),"Default audio endpoint");
        else check(e->GetDevice(id.c_str(),d.GetAddressOf()),"Selected audio endpoint");
        ComPtr<IMMEndpoint> endpoint;check(d.As(&endpoint),"Query endpoint direction");
        EDataFlow actual;check(endpoint->GetDataFlow(&actual),"Get endpoint direction");
        if(actual!=flow)throw std::runtime_error("Selected endpoint has the wrong audio direction.");
        DWORD state=0;check(d->GetState(&state),"Get endpoint state");
        if(state!=DEVICE_STATE_ACTIVE)throw std::runtime_error("Selected audio endpoint is not active.");
        const auto name=endpointName(d.Get()),selectedId=endpointId(d.Get());
        const wchar_t* direction=flow==eCapture?L"Microphone":L"Speaker";
        std::wprintf(L"%ls: %ls [%ls]\n  Endpoint ID: %ls\n",
            direction,name.c_str(),id.empty()?roleName(role):L"explicit ID",selectedId.c_str());
        ComPtr<IAudioEndpointVolume> volume;
        if(SUCCEEDED(d->Activate(__uuidof(IAudioEndpointVolume),CLSCTX_ALL,nullptr,
            reinterpret_cast<void**>(volume.GetAddressOf())))){
            float scalar=0;BOOL muted=FALSE;
            if(SUCCEEDED(volume->GetMasterVolumeLevelScalar(&scalar))&&SUCCEEDED(volume->GetMute(&muted)))
                std::wprintf(L"  %ls endpoint volume=%.0f%% mute=%ls\n",direction,
                    static_cast<double>(scalar)*100.0,muted?L"yes":L"no");
        }
        check(d->Activate(__uuidof(IAudioClient),CLSCTX_ALL,nullptr,reinterpret_cast<void**>(audio.GetAddressOf())),
            "Activate WASAPI");
        WAVEFORMATEX* mix=nullptr;
        if(SUCCEEDED(audio->GetMixFormat(&mix))&&mix){
            std::wprintf(L"  %ls mix format: %lu Hz, %u channel(s), %u bits\n",
                direction,mix->nSamplesPerSec,static_cast<unsigned>(mix->nChannels),static_cast<unsigned>(mix->wBitsPerSample));
            CoTaskMemFree(mix);
        }
        WAVEFORMATEX format{};
        format.wFormatTag=WAVE_FORMAT_PCM;format.nChannels=1;format.nSamplesPerSec=ROOTS_SCO_PCM_RATE;
        format.wBitsPerSample=16;format.nBlockAlign=2;format.nAvgBytesPerSec=ROOTS_SCO_PCM_RATE*2;
        check(audio->Initialize(AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM|AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY|
            AUDCLNT_STREAMFLAGS_NOPERSIST,300000,0,&format,nullptr),"Initialize 8 kHz shared WASAPI");
        check(audio->GetBufferSize(&frames),"Get audio buffer size");
        if(!frames||frames>ROOTS_SCO_PCM_RATE*2)throw std::runtime_error("Unexpected WASAPI buffer size.");
        if(flow==eRender){
            ComPtr<ISimpleAudioVolume> sessionVolume;
            if(SUCCEEDED(audio->GetService(IID_PPV_ARGS(sessionVolume.GetAddressOf())))){
                float scalar=0;BOOL muted=FALSE;
                if(SUCCEEDED(sessionVolume->GetMasterVolume(&scalar))&&SUCCEEDED(sessionVolume->GetMute(&muted)))
                    std::wprintf(L"  Roots playback session volume=%.0f%% mute=%ls\n",
                        static_cast<double>(scalar)*100.0,muted?L"yes":L"no");
            }
        }
        std::fflush(stdout);
    }
    ~Endpoint(){if(audio)audio->Stop();}
};

// Deliberately local and quiet: exercise exactly the same 8-kHz WASAPI
// render path without pairing, driver access, calls or microphone capture.
static int testSpeaker(const std::wstring& id,ERole role){
    Com com;Endpoint device(eRender,id,role);
    ComPtr<IAudioRenderClient> client;
    check(device.audio->GetService(IID_PPV_ARGS(client.GetAddressOf())),"WASAPI test render service");
    constexpr unsigned total=ROOTS_SCO_PCM_RATE*2;
    unsigned sent=0;
    std::wprintf(L"Playing a quiet two-second test tone on the selected speaker. Ctrl+C stops.\n");
    check(device.audio->Start(),"Start speaker test");
    const auto deadline=std::chrono::steady_clock::now()+5s;
    while(!stopped()&&std::chrono::steady_clock::now()<deadline){
        UINT32 padding=0;check(device.audio->GetCurrentPadding(&padding),"Test speaker padding");
        if(padding>device.frames)throw std::runtime_error("Invalid test speaker padding.");
        if(sent==total&&padding==0)return 0;
        UINT32 available=std::min<UINT32>(device.frames-padding,total-sent);
        if(available){
            BYTE* data=nullptr;check(client->GetBuffer(available,&data),"Get test speaker buffer");
            auto* pcm=reinterpret_cast<std::int16_t*>(data);
            for(UINT32 i=0;i<available;++i){
                unsigned n=sent+i;
                double fade=std::min({1.0,static_cast<double>(n)/400.0,static_cast<double>(total-1-n)/400.0});
                pcm[i]=static_cast<std::int16_t>(1800.0*fade*std::sin(6.283185307179586*440.0*n/ROOTS_SCO_PCM_RATE));
            }
            check(client->ReleaseBuffer(available,0),"Release test speaker buffer");
            sent+=available;
        }
        WaitForSingleObject(stopEvent,5);
    }
    if(stopped())return 0;
    throw std::runtime_error("Speaker test did not drain within five seconds.");
}

// A single OVERLAPPED owns its event and never releases buffers while a
// lower request is pending. Driver timeout is still required if an IRP is
// already delivered to a non-cancelable synchronous kernel operation.
class Io {
    HANDLE device_;
    Handle event_{CreateEventW(nullptr,TRUE,FALSE,nullptr)};
    OVERLAPPED ov_{};
    bool active_=false;
public:
    explicit Io(HANDLE device):device_(device) {
        if(!event_.valid())throw err("Create IO event",GetLastError());
    }
    ~Io(){cancel();}
    Io(const Io&)=delete;Io& operator=(const Io&)=delete;
    void begin(DWORD code,void* in,DWORD inSize,void* out,DWORD outSize) {
        if(active_)throw std::runtime_error("IO operation already pending.");
        ResetEvent(event_.h);ov_={};ov_.hEvent=event_.h;
        DWORD immediate=0;
        BOOL ok=DeviceIoControl(device_,code,in,inSize,out,outSize,&immediate,&ov_);
        if(!ok){
            DWORD error=GetLastError();
            if(error!=ERROR_IO_PENDING)throw err("Bluetooth DeviceIoControl",error);
        }
        active_=true;
    }
    DWORD finish(bool interruptible=true) {
        if(!active_)throw std::runtime_error("No pending IO.");
        if(interruptible){
            HANDLE events[]={stopEvent,event_.h};
            DWORD which=WaitForMultipleObjects(2,events,FALSE,INFINITE);
            if(which==WAIT_OBJECT_0){cancel();throw std::runtime_error("Stopped.");}
            if(which!=WAIT_OBJECT_0+1){cancel();throw err("Wait for Bluetooth IO",GetLastError());}
        }
        DWORD bytes=0;
        BOOL ok=GetOverlappedResult(device_,&ov_,&bytes,TRUE);
        DWORD error=ok?ERROR_SUCCESS:GetLastError();
        active_=false;
        if(!ok)throw err("Bluetooth IO completion",error);
        return bytes;
    }
    void cancel() noexcept {
        if(!active_)return;
        CancelIoEx(device_,&ov_);
        DWORD bytes=0;GetOverlappedResult(device_,&ov_,&bytes,TRUE);
        active_=false;
    }
};
static std::wstring driverPath() {
    DeviceList devices(SetupDiGetClassDevsW(&ROOTS_BT_INTERFACE,nullptr,nullptr,DIGCF_DEVICEINTERFACE|DIGCF_PRESENT));
    if(devices.h==INVALID_HANDLE_VALUE)throw err("Enumerate Roots driver",GetLastError());
    std::wstring path;
    for(DWORD i=0;;++i){
        SP_DEVICE_INTERFACE_DATA iface{};iface.cbSize=sizeof(iface);
        if(!SetupDiEnumDeviceInterfaces(devices.h,nullptr,&ROOTS_BT_INTERFACE,i,&iface)){
            DWORD e=GetLastError();if(e!=ERROR_NO_MORE_ITEMS)throw err("Enumerate driver interface",e);break;
        }
        if(!path.empty())throw std::runtime_error("Multiple Roots radios; choose a single test radio.");
        DWORD bytes=0;SetupDiGetDeviceInterfaceDetailW(devices.h,&iface,nullptr,0,&bytes,nullptr);
        if(bytes<sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)||bytes>65536)
            throw std::runtime_error("Invalid driver interface length.");
        std::vector<BYTE> buffer(bytes);
        auto detail=reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(buffer.data());
        detail->cbSize=sizeof(*detail);
        if(!SetupDiGetDeviceInterfaceDetailW(devices.h,&iface,detail,bytes,nullptr,nullptr))
            throw err("Resolve driver interface",GetLastError());
        path=detail->DevicePath;
    }
    if(path.empty())throw std::runtime_error("No installed Roots Bluetooth profile driver.");
    return path;
}
// Explicit, scoped handoff of the Windows Audio Gateway service. This is
// not a foreign BRB unregister: only the original owner can unregister its
// handle. Do not alter startup type, kill svchost, or stop dependencies.
class WindowsHfpLease {
    struct ScHandle {
        SC_HANDLE h=nullptr;
        ~ScHandle(){if(h)CloseServiceHandle(h);}
        ScHandle()=default;
        ScHandle(const ScHandle&)=delete;
        ScHandle& operator=(const ScHandle&)=delete;
    };
    ScHandle manager_,service_;
    bool restore_=false;
    SERVICE_STATUS_PROCESS query() const {
        SERVICE_STATUS_PROCESS status{};DWORD bytes=0;
        if(!QueryServiceStatusEx(service_.h,SC_STATUS_PROCESS_INFO,
            reinterpret_cast<BYTE*>(&status),sizeof(status),&bytes))
            throw err("Query BTAGService",GetLastError());
        return status;
    }
    bool waitFor(DWORD target,std::chrono::milliseconds timeout,bool interruptible) const {
        auto deadline=std::chrono::steady_clock::now()+timeout;
        do {
            auto state=query().dwCurrentState;
            if(state==target)return true;
            if(interruptible&&stopped())return false;
            // Do not send further controls during an SCM pending transition.
            if(state!=SERVICE_STOP_PENDING&&state!=SERVICE_START_PENDING)return false;
            Sleep(100);
        }while(std::chrono::steady_clock::now()<deadline);
        return false;
    }
public:
    WindowsHfpLease()=default;
    WindowsHfpLease(const WindowsHfpLease&)=delete;
    WindowsHfpLease& operator=(const WindowsHfpLease&)=delete;
    void releaseForSession(){
        manager_.h=OpenSCManagerW(nullptr,nullptr,SC_MANAGER_CONNECT);
        if(!manager_.h)throw err("Open Service Control Manager",GetLastError());
        service_.h=OpenServiceW(manager_.h,L"BTAGService",SERVICE_QUERY_STATUS|SERVICE_STOP|SERVICE_START);
        if(!service_.h)throw err("Open Bluetooth Audio Gateway Service (administrator required)",GetLastError());
        auto status=query();
        std::fprintf(stderr,"[HFP handoff] BTAGService state=%lu; startup configuration will not be changed.\n",status.dwCurrentState);
        if(status.dwCurrentState==SERVICE_STOPPED){
            std::fprintf(stderr,"[HFP handoff] BTAGService is already stopped; retrying registration once without changing services.\n");
            return;
        }
        if(status.dwCurrentState!=SERVICE_RUNNING)
            throw std::runtime_error("BTAGService is not in a stable running/stopped state. Check sc query BTAGService and retry when stable.");
        if(!(status.dwControlsAccepted&SERVICE_ACCEPT_STOP))
            throw std::runtime_error("BTAGService does not currently accept stop controls.");
        if(stopped())throw std::runtime_error("Stopped.");
        std::fprintf(stderr,"[HFP handoff] Temporarily stopping Windows HFP (may interrupt other Bluetooth headset microphones).\n");
        SERVICE_STATUS result{};
        if(!ControlService(service_.h,SERVICE_CONTROL_STOP,&result)){
            DWORD code=GetLastError();
            if(code==ERROR_SERVICE_NOT_ACTIVE){
                std::fprintf(stderr,"[HFP handoff] Service stopped independently; not taking ownership of restoration.\n");
                return;
            }
            throw err("Stop BTAGService (no dependent-service shutdown)",code);
        }
        restore_=true; // only restore a running service we actually stopped
        if(!waitFor(SERVICE_STOPPED,10s,true))
            throw std::runtime_error("BTAGService did not finish stopping within the handoff interval.");
        std::fprintf(stderr,"[HFP handoff] BTAGService stopped; retrying Roots SCO registration once.\n");
    }
    ~WindowsHfpLease(){
        if(!restore_)return;
        // The HFP socket and Roots driver must already have been destroyed.
        // Restore even on normal exceptions or Ctrl+C. Forced termination
        // cannot run destructors; no persistent startup change was made.
        try{
            auto state=query().dwCurrentState;
            if(state==SERVICE_STOP_PENDING){
                if(!waitFor(SERVICE_STOPPED,10s,false))
                    throw std::runtime_error("BTAGService still stopping");
                state=query().dwCurrentState;
            }
            if(state==SERVICE_STOPPED){
                if(!StartServiceW(service_.h,0,nullptr)){
                    DWORD code=GetLastError();
                    if(code!=ERROR_SERVICE_ALREADY_RUNNING)throw err("Restart BTAGService",code);
                }
            }
            if(query().dwCurrentState!=SERVICE_RUNNING&&!waitFor(SERVICE_RUNNING,10s,false))
                throw std::runtime_error("BTAGService did not return to running");
            std::fprintf(stderr,"[HFP handoff] Windows Bluetooth Audio Gateway Service restored.\n");
        }catch(const std::exception& e){
            std::fprintf(stderr,"[HFP handoff] Restore incomplete: %s. In an elevated CMD run sc query BTAGService and sc start BTAGService if stopped.\n",e.what());
        }
    }
};

// A same-machine duplex pipe owned by the managed Lotus process. The
// random name is passed on the command line, the server restricts its ACL
// to the current Windows user. No network, file audio or local microphone.
// All overlapped buffers are drained before destruction.
class LotusPcmPipe {
    Handle pipe_;
    std::mutex writeGate_;
    static std::wstring path(const std::wstring& name){
        constexpr std::wstring_view prefix=L"Roots.Telephone.";
        if(!name.starts_with(prefix)||name.size()!=prefix.size()+32||
           !std::all_of(name.begin()+prefix.size(),name.end(),[](wchar_t c){
               return (c>=L'0'&&c<=L'9')||(c>=L'a'&&c<=L'f');}))
            throw std::runtime_error("Invalid local Lotus pipe name.");
        return L"\\\\.\\pipe\\"+name;
    }
    void exact(void* data,DWORD size,bool write){
        auto* at=static_cast<BYTE*>(data);
        while(size){
            Handle event(CreateEventW(nullptr,TRUE,FALSE,nullptr));
            if(!event.valid())throw err("Create Lotus IO event",GetLastError());
            OVERLAPPED ov{};ov.hEvent=event.h;
            DWORD n=0;
            BOOL ok=write?WriteFile(pipe_.h,at,size,&n,&ov):ReadFile(pipe_.h,at,size,&n,&ov);
            if(!ok){
                DWORD code=GetLastError();
                if(code!=ERROR_IO_PENDING)throw err("Lotus PCM pipe IO",code);
                HANDLE events[]={stopEvent,event.h};
                DWORD wait=WaitForMultipleObjects(2,events,FALSE,5000);
                if(wait!=WAIT_OBJECT_0+1){
                    CancelIoEx(pipe_.h,&ov);GetOverlappedResult(pipe_.h,&ov,&n,TRUE);
                    throw std::runtime_error("Lotus PCM pipe stopped or timed out.");
                }
                if(!GetOverlappedResult(pipe_.h,&ov,&n,FALSE))throw err("Complete Lotus PCM IO",GetLastError());
            }
            if(!n||n>size)throw std::runtime_error("Lotus PCM pipe disconnected.");
            at+=n;size-=n;
        }
    }
public:
    enum : std::uint32_t { Ready=1,Rx=2,Tx=3,Marker=4,Ack=5 };
    explicit LotusPcmPipe(const std::wstring& name):pipe_(CreateFileW(path(name).c_str(),GENERIC_READ|GENERIC_WRITE,
        0,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED|SECURITY_SQOS_PRESENT|SECURITY_IDENTIFICATION,nullptr)){
        if(!pipe_.valid())throw err("Connect local Lotus PCM pipe",GetLastError());
        DWORD mode=PIPE_READMODE_BYTE;
        if(!SetNamedPipeHandleState(pipe_.h,&mode,nullptr,nullptr))throw err("Set Lotus pipe byte mode",GetLastError());
    }
    void send(std::uint32_t kind,const void* data,DWORD size){
        if(!size||size>ROOTS_SCO_MAX_PCM_BYTES)throw std::runtime_error("Invalid Lotus PCM output.");
        std::vector<BYTE> frame(8+size);
        std::memcpy(frame.data(),&kind,4);std::memcpy(frame.data()+4,&size,4);
        std::memcpy(frame.data()+8,data,size);
        std::lock_guard lock(writeGate_);exact(frame.data(),static_cast<DWORD>(frame.size()),true);
    }
    void checkConnected(){
        DWORD available=0;
        if(!PeekNamedPipe(pipe_.h,nullptr,0,nullptr,&available,nullptr))
            throw err("Lotus controller disconnected",GetLastError());
    }
    // Only read full bounded frames. While the actor is listening or
    // thinking, the radio receives silence, never the local microphone.
    void next(std::int16_t* pcm,ULONG samples){
        std::fill_n(pcm,samples,0);
        std::uint32_t header[2]{};DWORD read=0,available=0;
        if(!PeekNamedPipe(pipe_.h,header,sizeof(header),&read,&available,nullptr))
            throw err("Read Lotus PCM availability",GetLastError());
        if(read<sizeof(header))return;
        if(!((header[0]==Tx&&header[1]==samples*2)||(header[0]==Marker&&header[1]==4)))
            throw std::runtime_error("Invalid Lotus PCM frame.");
        if(available<sizeof(header)+header[1])return;
        exact(header,sizeof(header),false);
        if(header[0]==Tx)exact(pcm,samples*2,false);
        else{
            std::uint32_t marker=0;exact(&marker,4,false);
            // All preceding SCO writes finished before this marker.
            // This is local driver delivery, not proof of remote playback.
            send(Ack,&marker,4);
        }
    }
};

class Driver {
    Handle handle_;
    bool needsClose_=false;
    static const char* stage(ULONG stage) {
        switch(stage){
        case ROOTS_SCO_STAGE_QUERY: return "radio capability query";
        case ROOTS_SCO_STAGE_OUTGOING: return "outgoing SCO OPEN";
        case ROOTS_SCO_STAGE_CHANNEL_INFO: return "negotiated channel query";
        case ROOTS_SCO_STAGE_READY: return "audio channel ready";
        case ROOTS_SCO_STAGE_REGISTER: return "incoming SCO server registration/cleanup";
        case ROOTS_SCO_STAGE_WAITING: return "waiting for incoming SCO";
        case ROOTS_SCO_STAGE_INCOMING: return "incoming SCO OPEN_CHANNEL_RESPONSE";
        default:return "driver preflight";
        }
    }
    void validate(const ROOTS_SCO_CHANNEL_INFO& out,DWORD bytes) {
        if(bytes!=sizeof(out)||out.Version!=ROOTS_SCO_ABI||out.Size!=sizeof(out))
            throw std::runtime_error("Driver channel ABI mismatch; install the newly built signed Roots driver.");
    }
    static void report(const ROOTS_SCO_CHANNEL_INFO& out) {
        std::fprintf(stderr,"[SCO] stage=%lu (%s) NTSTATUS=0x%08lX submitted=%lu",
            out.Stage,stage(out.Stage),static_cast<ULONG>(out.Status),out.LowerStatusValid);
        if(out.LowerStatusValid)std::fprintf(stderr," submit=0x%08lX BRB=0x%08lX BT=0x%lX",
            static_cast<ULONG>(out.SubmissionStatus),static_cast<ULONG>(out.BrbStatus),out.BluetoothStatus);
        std::fprintf(stderr," requested_packets=0x%lX requested_format=0x%lX indications=%lu incoming_type=%lu\n",
            out.RequestedPackets,out.RequestedFormat,out.Indications,out.IncomingLinkType);
        if(out.Status==static_cast<LONG>(0xc0000018u))
            std::fprintf(stderr,"[SCO] conflicting address: Windows reports another SCO server already registered for this phone.\n");
        if(out.Status==static_cast<LONG>(0xc000009au))
            std::fprintf(stderr,"[SCO] insufficient resources: radio/stack allocation or profile ownership; not necessarily system RAM.\n");
        if(out.Stage==ROOTS_SCO_STAGE_READY)
            std::fprintf(stderr,"[SCO] link=%lu packet=0x%lX format=0x%lX tx=%lu rx=%lu transfer_unit_ms=%lu latency=%lu\n",
                out.LinkType,out.PacketType,out.ContentFormat,out.TransmitBandwidth,out.ReceiveBandwidth,
                out.TransferUnitMs,out.MaxLatency);
        std::fflush(stderr);
    }
    ROOTS_SCO_CHANNEL_INFO request(DWORD code,ULONGLONG address,ULONG mode){
        ROOTS_SCO_OPEN_REQUEST in{address,ROOTS_SCO_ABI,mode};
        ROOTS_SCO_CHANNEL_INFO out{};
        needsClose_=true;
        Io io(handle());
        io.begin(code,&in,sizeof(in),&out,sizeof(out));
        validate(out,io.finish());report(out);
        return out;
    }
public:
    Driver():handle_(CreateFileW(driverPath().c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,
        OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr)) {
        if(!handle_.valid())throw err("Open exclusive Roots driver (administrator required)",GetLastError());
        ROOTS_SCO_INFO info{};Io io(handle());
        io.begin(IOCTL_ROOTS_SCO_QUERY,nullptr,0,&info,sizeof(info));
        auto bytes=io.finish();
        if(bytes!=sizeof(info)||info.Version!=ROOTS_SCO_ABI||info.Size!=sizeof(info))
            throw std::runtime_error("Roots driver ABI mismatch; install version 0.2.0.0 of the signed package.");
        std::fprintf(stderr,"[SCO] radio: submit=0x%08lX BRB=0x%08lX BT=0x%lX SCO=%lu eSCO=%lu features=0x%lX max_channels=%lu transfer_unit_ms=%lu packet_types=0x%lX formats=0x%lX\n",
            static_cast<ULONG>(info.SubmissionStatus),static_cast<ULONG>(info.BrbStatus),info.BluetoothStatus,
            info.SupportsSco,info.SupportsEsco,info.Features,info.MaxChannels,info.TransferUnitMs,info.PacketTypes,info.DataFormats);
        std::fflush(stderr);
        if(info.SubmissionStatus<0||info.BrbStatus<0||info.BluetoothStatus||(!info.SupportsSco&&!info.SupportsEsco))
            throw std::runtime_error("Radio SCO capability query failed or SCO is unsupported.");
    }
    HANDLE handle() const{return handle_.h;}
    // Only the documented address conflict is eligible for a fresh handle
    // and service handoff. Never retry ambiguous kernel failures/timeouts.
    bool arm(ULONGLONG address,ULONG mode){
        auto out=request(IOCTL_ROOTS_SCO_ARM,address,mode);
        if(out.Stage==ROOTS_SCO_STAGE_REGISTER&&out.LowerStatusValid&&
           out.Status==static_cast<LONG>(0xc0000018u))return false;
        if(out.Status!=0||out.Stage!=ROOTS_SCO_STAGE_WAITING)
            throw std::runtime_error("SCO server registration failed; no automatic profile takeover or outbound retry.");
        std::fprintf(stderr,"[SCO] selected-peer incoming server armed before HFP negotiation.\n");
        return true;
    }
    std::optional<ROOTS_SCO_CHANNEL_INFO> poll(){
        ROOTS_SCO_CHANNEL_INFO out{};Io io(handle());
        io.begin(IOCTL_ROOTS_SCO_POLL,nullptr,0,&out,sizeof(out));
        validate(out,io.finish());
        if(out.Status==0&&out.Stage==ROOTS_SCO_STAGE_WAITING)return {};
        report(out);
        if(out.Status!=0||out.Stage!=ROOTS_SCO_STAGE_READY)
            throw std::runtime_error("Incoming SCO response/qualification failed.");
        return out;
    }
    ROOTS_SCO_CHANNEL_INFO open(ULONGLONG address,ULONG mode){
        auto out=request(IOCTL_ROOTS_SCO_OPEN,address,mode);
        if(out.Status!=0||out.Stage!=ROOTS_SCO_STAGE_READY)
            throw std::runtime_error("Outgoing SCO open/negotiation failed.");
        return out;
    }
    void close(){
        if(!needsClose_)return;
        Io io(handle());io.begin(IOCTL_ROOTS_SCO_CLOSE,nullptr,0,nullptr,0);
        io.finish(false);needsClose_=false;
    }
    // Failed registration/open still requires explicit close and file cleanup.
    ~Driver(){try{close();}catch(const std::exception& e){std::fprintf(stderr,"SCO close: %s\n",e.what());}}
};


// Phone is the HFP Audio Gateway. We are the Hands-Free role. This is a
// client-initiated RFCOMM service-level connection, not a custom SDP server.
// Deliberately advertise zero optional features: mandatory basic CVSD only.
// Standard HF SDP service, distinct from the private kernel profile GUID.
// Only published on explicit request; no changes to the system HFP driver.
// The authenticated/encrypted listener accepts only the selected paired AG.
class HfpAdvertisement {
    Socket listener_;
    ULONG version_=BTH_SDP_VERSION;
    HANDLE recordHandle_=nullptr;
    bool published_=false;
    ULONG channel_=0;
    static void requireSecurity(SOCKET socket){
        ULONG yes=1;
        if(setsockopt(socket,SOL_RFCOMM,SO_BTH_AUTHENTICATE,reinterpret_cast<const char*>(&yes),sizeof(yes))||
           setsockopt(socket,SOL_RFCOMM,SO_BTH_ENCRYPT,reinterpret_cast<const char*>(&yes),sizeof(yes)))
            throw err("Require authenticated encrypted HF listener",WSAGetLastError());
    }
    int service(BTH_SET_SERVICE* record,ULONG size,WSAESETSERVICEOP operation){
        BLOB blob{};blob.cbSize=size;blob.pBlobData=reinterpret_cast<BYTE*>(record);
        WSAQUERYSETW query{};query.dwSize=sizeof(query);query.dwNameSpace=NS_BTH;query.lpBlob=&blob;
        return WSASetServiceW(&query,operation,0);
    }
public:
    HfpAdvertisement()=default;
    HfpAdvertisement(const HfpAdvertisement&)=delete;
    HfpAdvertisement& operator=(const HfpAdvertisement&)=delete;
    ~HfpAdvertisement(){
        if(published_){
            BTH_SET_SERVICE record{};
            record.pSdpVersion=&version_;record.pRecordHandle=&recordHandle_;
            if(service(&record,sizeof(record),RNRSERVICE_DELETE)==SOCKET_ERROR)
                std::fprintf(stderr,"[HF SDP] deregistration failed: %d (record expires with process)\n",WSAGetLastError());
            else std::fprintf(stderr,"[HF SDP] local service removed\n");
        }
    }
    void publish(const roots::hfp::Config& config){
        listener_.s=socket(AF_BTH,SOCK_STREAM,BTHPROTO_RFCOMM);
        if(listener_.s==INVALID_SOCKET)throw err("Create HF listener",WSAGetLastError());
        requireSecurity(listener_.s);
        u_long nonblock=1;
        if(ioctlsocket(listener_.s,FIONBIO,&nonblock))throw err("Set HF listener nonblocking",WSAGetLastError());
        SOCKADDR_BTH local{};local.addressFamily=AF_BTH;local.port=BT_PORT_ANY;
        if(bind(listener_.s,reinterpret_cast<sockaddr*>(&local),sizeof(local))==SOCKET_ERROR)
            throw err("Bind HF RFCOMM listener",WSAGetLastError());
        int length=sizeof(local);
        if(getsockname(listener_.s,reinterpret_cast<sockaddr*>(&local),&length)==SOCKET_ERROR)
            throw err("Get HF listener RFCOMM channel",WSAGetLastError());
        if(local.port<1||local.port>30)throw std::runtime_error("Invalid local RFCOMM server channel.");
        channel_=local.port;
        if(listen(listener_.s,2)==SOCKET_ERROR)throw err("Listen on HF RFCOMM channel",WSAGetLastError());
        auto bytes=roots::hfp::serviceRecord(static_cast<std::uint8_t>(channel_),config.profileVersion(),config.sdpFeatures());
        // Windows expects the inline SDP payload and pointers to caller-owned
        // version and record handle. No global service/class policy is changed.
        std::vector<BYTE> buffer(sizeof(BTH_SET_SERVICE)+bytes.size()-1,0);
        auto* record=reinterpret_cast<BTH_SET_SERVICE*>(buffer.data());
        record->pSdpVersion=&version_;record->pRecordHandle=&recordHandle_;
        // The HF role requires the Audio service-class bit. Windows adds
        // this bit for the lifetime of this SDP record, not globally forever.
        record->fCodService=COD_SERVICE_AUDIO;
        record->ulRecordLength=static_cast<ULONG>(bytes.size());
        std::memcpy(record->pRecord,bytes.data(),bytes.size());
        if(service(record,static_cast<ULONG>(buffer.size()),RNRSERVICE_REGISTER)==SOCKET_ERROR)
            throw err("Register standard HF SDP UUID 0x111E via WSASetService",WSAGetLastError());
        published_=true;
        std::fprintf(stderr,"[HF SDP] registered UUID=0x111E profile=0x%04X features=0x%04X CoD Audio RFCOMM=%lu\n",
            static_cast<unsigned>(config.profileVersion()),static_cast<unsigned>(config.sdpFeatures()),channel_);
        std::fflush(stderr);
    }
    SOCKET listener() const{return listener_.s;}
    // Returns a live socket only for the explicitly selected, still bonded
    // peer. All rejected sockets are closed without processing AT commands.
    SOCKET acceptSelected(ULONGLONG selected){
        SOCKADDR_BTH peer{};int length=sizeof(peer);
        Socket accepted;
        accepted.s=accept(listener_.s,reinterpret_cast<sockaddr*>(&peer),&length);
        if(accepted.s==INVALID_SOCKET){
            const int e=WSAGetLastError();
            if(e==WSAEWOULDBLOCK)return INVALID_SOCKET;
            throw err("Accept HF RFCOMM connection",e);
        }
        if(length<static_cast<int>(sizeof(peer))||peer.addressFamily!=AF_BTH||
            peer.btAddr!=selected||!phones(selected,false)){
            std::fprintf(stderr,"[HF SDP] rejected RFCOMM from non-selected/unpaired peer\n");
            return INVALID_SOCKET;
        }
        u_long nonblock=1;
        if(ioctlsocket(accepted.s,FIONBIO,&nonblock))throw err("Set accepted HF socket nonblocking",WSAGetLastError());
        SOCKET result=accepted.s;accepted.s=INVALID_SOCKET;
        std::fprintf(stderr,"[HF SDP] accepted encrypted/authenticated connection from selected phone\n");
        std::fflush(stderr);
        return result;
    }
    SOCKET waitForPhone(ULONGLONG selected){
        const auto deadline=std::chrono::steady_clock::now()+120s;
        std::fprintf(stderr,"[HF SDP] waiting up to 120 seconds for phone-initiated RFCOMM; select the PC on the phone\n");
        std::fflush(stderr);
        while(!stopped()&&std::chrono::steady_clock::now()<deadline){
            fd_set read;FD_ZERO(&read);FD_SET(listener_.s,&read);timeval t{0,250000};
            const int n=select(0,&read,nullptr,nullptr,&t);
            if(n==SOCKET_ERROR)throw err("Wait for phone-initiated HF RFCOMM",WSAGetLastError());
            if(n>0){
                auto accepted=acceptSelected(selected);
                if(accepted!=INVALID_SOCKET)return accepted;
            }
        }
        throw std::runtime_error("Phone-initiated RFCOMM stopped or timed out.");
    }
};

enum class HfpDirection { Client, AdvertiseClient, Listen };

class HfpLink {
    using Clock=std::chrono::steady_clock;
    Winsock ws_;
    std::unique_ptr<HfpAdvertisement> advertisement_;
    Socket socket_;
    ULONGLONG selected_=0;
    std::string pending_;
    roots::hfp::Session protocol_;
    bool trace_=false;
    Clock::time_point start_=Clock::now();
    Clock::time_point nextHeartbeat_=start_+5s;
    const char* phase_="connect";
    static constexpr GUID AG={0x0000111f,0x0000,0x1000,{0x80,0x00,0x00,0x80,0x5f,0x9b,0x34,0xfb}};
    void log(const char* kind,std::string_view message) const {
        auto elapsed=std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now()-start_).count();
        std::fprintf(stderr,"[HFP +%lld ms] %s %.*s\n",
            static_cast<long long>(elapsed),kind,static_cast<int>(message.size()),message.data());
        std::fflush(stderr);
    }
    // Log only protocol/indicator lines that do not normally contain
    // subscriber numbers or caller identities. Unknown lines are redacted.
    void received(std::string_view line) const {
        if(line=="OK"||line=="ERROR"||line=="RING"||line=="NO CARRIER"||
           roots::hfp::starts(line,"+BRSF:")||roots::hfp::starts(line,"+CIND:")||roots::hfp::starts(line,"+CIEV:")||
           roots::hfp::starts(line,"+VGS:")||roots::hfp::starts(line,"+VGM:")||roots::hfp::starts(line,"+BCS:")||
           roots::hfp::starts(line,"+CME ERROR:")){
            std::string safe;
            for(char c:line) safe.push_back(c>=32&&c<=126?c:'?');
            log("RX",safe);
        } else if(trace_) {
            log("RX","[other AT line redacted; "+std::to_string(line.size())+" bytes]");
        }
    }
    [[noreturn]] void socketFailure(const char* operation,int code){
        // Query SO_ERROR only after the failure, because querying can clear it.
        int soError=0,length=sizeof(soError);
        int result=getsockopt(socket_.s,SOL_SOCKET,SO_ERROR,reinterpret_cast<char*>(&soError),&length);
        log("socket",std::string("phase=")+phase_+" operation="+operation+
            " WSA="+std::to_string(code)+" SO_ERROR="+
            (result==0?std::to_string(soError):"unavailable")+
            (code==WSAECONNABORTED?" (connection aborted by local stack)":
             code==WSAECONNRESET?" (connection reset by peer/transport)":""));
        throw err(operation,static_cast<DWORD>(code));
    }
    bool ready(bool write,Clock::time_point deadline){
        // Do not use SO_RCVTIMEO/SO_SNDTIMEO: an idle interval is normal.
        // Keep the socket nonblocking and wait for readiness without
        // introducing a socket error on every idle interval.
        while(!stopped()){
            auto remaining=std::chrono::duration_cast<std::chrono::microseconds>(deadline-Clock::now()).count();
            if(remaining<=0)return false;
            const auto slice=std::min<long long>(remaining,250000);
            fd_set reads,writes;FD_ZERO(&reads);FD_ZERO(&writes);
            if(write)FD_SET(socket_.s,&writes);else FD_SET(socket_.s,&reads);
            if(advertisement_)FD_SET(advertisement_->listener(),&reads);
            timeval t{static_cast<long>(slice/1000000),static_cast<long>(slice%1000000)};
            int n=select(0,&reads,write?&writes:nullptr,nullptr,&t);
            if(n==SOCKET_ERROR)socketFailure(write?"HFP select write":"HFP select read",WSAGetLastError());
            if(n>0){
                if(advertisement_&&FD_ISSET(advertisement_->listener(),&reads)){
                    Socket duplicate;
                    duplicate.s=advertisement_->acceptSelected(selected_);
                    if(duplicate.s!=INVALID_SOCKET)
                        log("collision","additional inbound RFCOMM closed; use --listen-hfp to test phone-initiated mode");
                }
                if(FD_ISSET(socket_.s,write?&writes:&reads))return true;
            }
        }
        return false;
    }
    void sendAll(std::string_view s,Clock::time_point deadline){
        while(!s.empty()){
            if(!ready(true,deadline))throw std::runtime_error("HFP send stopped or timed out.");
            int n=send(socket_.s,s.data(),static_cast<int>(s.size()),0);
            if(n==SOCKET_ERROR){
                int e=WSAGetLastError();
                if(e==WSAEWOULDBLOCK)continue;
                socketFailure("HFP send",e);
            }
            if(n==0)throw std::runtime_error("HFP send returned zero.");
            s.remove_prefix(static_cast<std::size_t>(n));
        }
    }
    std::optional<std::string> line(Clock::time_point deadline){
        while(!stopped()){
            auto end=pending_.find_first_of("\r\n");
            if(end!=std::string::npos){
                std::string result=pending_.substr(0,end);pending_.erase(0,end+1);
                auto value=roots::hfp::trim(result);
                if(value.empty())continue;
                std::string clean(value);
                received(clean);
                return clean;
            }
            if(!ready(false,deadline))return {};
            char data[512];int n=recv(socket_.s,data,sizeof(data),0);
            if(n>0){
                if(trace_)log("socket","read "+std::to_string(n)+" bytes");
                pending_.append(data,static_cast<std::size_t>(n));
                if(pending_.size()>8192)throw std::runtime_error("HFP response too large.");
            } else if(n==0){
                log("disconnect",std::string("phase=")+phase_+" RFCOMM recv returned EOF");
                throw std::runtime_error("HFP signaling closed (EOF).");
            } else {
                int e=WSAGetLastError();
                if(e==WSAEWOULDBLOCK)continue;
                socketFailure("HFP recv",e);
            }
        }
        return {};
    }
    void consume(std::string_view text){
        bool previous=protocol_.activeCall(),slc=protocol_.slcComplete();
        auto message=protocol_.consume(text);
        if(!message.empty())log("protocol",message);
        if(previous!=protocol_.activeCall())log("call",protocol_.activeCall()?"active=1":"active=0");
        if(!slc&&protocol_.slcComplete()){
            log("stage","CMER acknowledged; entering post-SLC setup");
            phase_="post-SLC setup";
        }
    }
    // The pure state machine owns command ordering and response correlation.
    // Socket code only transports one complete CR-terminated AT transaction.
    bool drive(){
        auto cmd=protocol_.nextCommand();
        if(!cmd)return false;
        if(stopped())throw std::runtime_error("Stopped.");
        log("TX",*cmd);
        auto deadline=Clock::now()+4s;
        auto wire=*cmd+"\r";
        sendAll(wire,deadline);
        for(unsigned count=0;count<128&&Clock::now()<deadline&&protocol_.waiting();++count){
            auto value=line(deadline);
            if(!value)break;
            consume(*value);
        }
        if(protocol_.waiting())throw std::runtime_error("HFP command timed out/stopped or exceeded reply limit: "+*cmd);
        return true;
    }
public:
    explicit HfpLink(ULONGLONG address,bool trace,HfpDirection direction,const roots::hfp::Config& config)
        :selected_(address),protocol_(config),trace_(trace){
        if(direction!=HfpDirection::Client){
            phase_="HF SDP registration";
            advertisement_=std::make_unique<HfpAdvertisement>();
            advertisement_->publish(config);
        }
        if(direction==HfpDirection::Listen){
            phase_="waiting for incoming RFCOMM";
            socket_.s=advertisement_->waitForPhone(address);
        }else{
            phase_="outbound RFCOMM";
            log("stage","connect to paired phone Audio Gateway (RFCOMM UUID 0x111F)");
            socket_.s=socket(AF_BTH,SOCK_STREAM,BTHPROTO_RFCOMM);
            if(socket_.s==INVALID_SOCKET)throw err("Create HFP RFCOMM socket",WSAGetLastError());
            ULONG yes=1;
            if(setsockopt(socket_.s,SOL_RFCOMM,SO_BTH_AUTHENTICATE,reinterpret_cast<const char*>(&yes),sizeof(yes))||
               setsockopt(socket_.s,SOL_RFCOMM,SO_BTH_ENCRYPT,reinterpret_cast<const char*>(&yes),sizeof(yes)))
                socketFailure("Require authenticated encrypted RFCOMM",WSAGetLastError());
            u_long nonblock=1;
            if(ioctlsocket(socket_.s,FIONBIO,&nonblock))socketFailure("RFCOMM nonblocking",WSAGetLastError());
            SOCKADDR_BTH remote{};remote.addressFamily=AF_BTH;remote.btAddr=address;remote.serviceClassId=AG;remote.port=0;
            if(connect(socket_.s,reinterpret_cast<sockaddr*>(&remote),sizeof(remote))==SOCKET_ERROR){
                int e=WSAGetLastError();
                if(e!=WSAEWOULDBLOCK&&e!=WSAEINPROGRESS)socketFailure("Connect phone HFP AG",e);
                auto deadline=Clock::now()+15s;
                bool connected=false;
                while(!stopped()&&Clock::now()<deadline){
                    fd_set write,except;FD_ZERO(&write);FD_ZERO(&except);FD_SET(socket_.s,&write);FD_SET(socket_.s,&except);
                    timeval t{0,250000};int n=select(0,nullptr,&write,&except,&t);
                    if(n==SOCKET_ERROR)socketFailure("Wait HFP connection",WSAGetLastError());
                    if(n>0){
                        int result=0,size=sizeof(result);
                        if(getsockopt(socket_.s,SOL_SOCKET,SO_ERROR,reinterpret_cast<char*>(&result),&size))
                            socketFailure("Get HFP connection result",WSAGetLastError());
                        if(result)socketFailure("Connect phone HFP AG",result);
                        if(!FD_ISSET(socket_.s,&write))throw std::runtime_error("HFP connection rejected.");
                        connected=true;break;
                    }
                }
                if(!connected)throw std::runtime_error("HFP connection stopped or timed out.");
            }
        }
        log("stage","RFCOMM connected; nonblocking socket, authenticated/encrypted link requested");
        phase_="service-level negotiation";
        log("features","HF="+std::to_string(config.features())+" (CVSD only)");
        while(!protocol_.ready()){
            if(!drive())throw std::runtime_error("HFP negotiation made no progress.");
        }
        // Handle an offer interleaved with the last setup response, if any.
        while(drive()){}
        phase_="awaiting call events";
        nextHeartbeat_=Clock::now()+5s;
        log("stage","HFP setup complete; "+protocol_.summary());
        log("audio","codec="+(protocol_.codec()?std::to_string(*protocol_.codec()):std::string("awaiting selection"))+
            " mic gain="+std::to_string(protocol_.micGain())+" speaker gain="+std::to_string(protocol_.speakerGain()));
        std::wprintf(L"HFP signaling ready (CVSD only). Make/answer the test call manually on your phone.\n");
        std::fflush(stdout);
    }
    void audioPhase(){phase_="audio session";log("stage","audio channel opening/active");}
    bool activeCall() const{return protocol_.activeCall();}
    unsigned micGain() const{return protocol_.micGain();}
    unsigned speakerGain() const{return protocol_.speakerGain();}
    void pump(std::chrono::milliseconds interval){
        auto deadline=Clock::now()+interval;
        for(unsigned i=0;i<64&&!stopped()&&Clock::now()<deadline;++i){
            auto value=line(deadline);
            if(!value)break;
            consume(*value);
            while(drive()){}
        }
        if(trace_&&!stopped()&&Clock::now()>=nextHeartbeat_){
            log("idle",std::string("RFCOMM open; phase=")+phase_+
                " "+protocol_.summary());
            nextHeartbeat_=Clock::now()+5s;
        }
    }
};
struct Options {
    ULONGLONG phone=0;
    ULONG mode=ROOTS_SCO_MODE_AUTO;
    ULONG chunkMs=0;
    bool traceHfp=false,traceAudio=false,signalOnly=false,scoOutgoing=false,releaseWindowsHfp=false,testSpeaker=false;
    ERole audioRole=eCommunications;
    HfpDirection hfpDirection=HfpDirection::AdvertiseClient;
    roots::hfp::Config hfp;
    std::wstring mic,speaker,lotusPipe;
};
static Options options(int argc,wchar_t** argv){
    Options o;bool directionSet=false;
    for(int i=1;i<argc;++i){
        std::wstring_view k=argv[i];
        if(k==L"--trace-hfp"){o.traceHfp=true;continue;}
        if(k==L"--trace-audio"){o.traceAudio=true;continue;}
        if(k==L"--test-speaker"){o.testSpeaker=true;continue;}
        if(k==L"--signal-only"){o.signalOnly=true;continue;}
        if(k==L"--sco-outgoing"){o.scoOutgoing=true;continue;}
        if(k==L"--release-windows-hfp"){o.releaseWindowsHfp=true;continue;}
        if(k==L"--minimal-hfp"){o.hfp.minimal=true;continue;}
        if(k==L"--negotiate-cvsd"){o.hfp.negotiateCvsd=true;continue;}
        if(k==L"--advertise-hfp"||k==L"--listen-hfp"||k==L"--client-only"){
            if(directionSet)throw std::runtime_error("Choose only one HFP connection mode.");
            directionSet=true;
            o.hfpDirection=k==L"--listen-hfp"?HfpDirection::Listen:
                k==L"--client-only"?HfpDirection::Client:HfpDirection::AdvertiseClient;
            continue;
        }
        if(i+1>=argc)throw std::runtime_error("Missing argument value.");
        const wchar_t* v=argv[++i];
        if(k==L"--phone")o.phone=parseAddress(v);
        else if(k==L"--mode"){
            if(!wcscmp(v,L"sco"))o.mode=ROOTS_SCO_MODE_SCO;
            else if(!wcscmp(v,L"esco"))o.mode=ROOTS_SCO_MODE_ESCO;
            else if(!wcscmp(v,L"auto"))o.mode=ROOTS_SCO_MODE_AUTO;
            else throw std::runtime_error("Mode must be auto, sco or esco.");
        }else if(k==L"--mic-gain"||k==L"--speaker-gain"){
            wchar_t* end=nullptr;auto gain=std::wcstoul(v,&end,10);
            if(!*v||*end||gain>roots::hfp::MaxGain)throw std::runtime_error("HFP gain must be 0..15.");
            if(k==L"--mic-gain")o.hfp.micGain=static_cast<unsigned>(gain);
            else o.hfp.speakerGain=static_cast<unsigned>(gain);
        }else if(k==L"--audio-role"){
            if(!wcscmp(v,L"communications"))o.audioRole=eCommunications;
            else if(!wcscmp(v,L"multimedia"))o.audioRole=eMultimedia;
            else if(!wcscmp(v,L"console"))o.audioRole=eConsole;
            else throw std::runtime_error("Audio role must be communications, multimedia or console.");
        }else if(k==L"--lotus-pipe")o.lotusPipe=v;
        else if(k==L"--mic-id")o.mic=v;
        else if(k==L"--speaker-id")o.speaker=v;
        else if(k==L"--chunk-ms"){
            wchar_t* end=nullptr;auto n=std::wcstoul(v,&end,10);
            if(!*v||*end||n<5||n>80)throw std::runtime_error("chunk-ms must be 5..80.");
            o.chunkMs=static_cast<ULONG>(n);
        }else throw std::runtime_error("Unknown option.");
    }
    if(!o.lotusPipe.empty()&&(o.testSpeaker||o.signalOnly||!o.mic.empty()||!o.speaker.empty()))
        throw std::runtime_error("Lotus PCM cannot be combined with local endpoint or signaling tests.");
    if(o.testSpeaker){
        if(o.phone||o.signalOnly||o.scoOutgoing||o.releaseWindowsHfp||!o.mic.empty())
            throw std::runtime_error("--test-speaker is a standalone local playback test; no phone or microphone options.");
        return o;
    }
    if(!o.phone)throw std::runtime_error("Select a phone with --phone.");
    if(o.releaseWindowsHfp&&(o.signalOnly||o.scoOutgoing))
        throw std::runtime_error("--release-windows-hfp requires the incoming SCO full bridge.");
    if(o.hfp.negotiateCvsd&&(!o.signalOnly||o.hfp.minimal))
        throw std::runtime_error("--negotiate-cvsd requires --signal-only and cannot use --minimal-hfp.");
    return o;
}

struct Session {
    PcmQueue incoming{1600},outgoing{1600};
    std::mutex errors;
    std::atomic<bool> failed{false};
    std::atomic<unsigned> micGain{15},speakerGain{8};
    std::atomic<std::uint64_t> rxSamples{0},txSamples{0},underruns{0};
    bool traceAudio=false;
    roots::audio::PcmMeter rxMeter,micMeter,speakerMeter,txMeter;
    void reportAudio(){
        auto rx=rxMeter.take(),mic=micMeter.take(),sp=speakerMeter.take(),tx=txMeter.take();
        const auto rms=[](const roots::audio::PcmStats& p){return p.samples?std::sqrt(static_cast<double>(p.squareSum)/static_cast<double>(p.samples)):0.0;};
        std::fprintf(stderr,"[Audio] RX radio rms=%.0f peak=%u (%llu samples); speaker rms=%.0f peak=%u; mic rms=%.0f peak=%u; TX radio rms=%.0f peak=%u (%llu samples); gains mic=%u speaker=%u; drops RX=%llu TX=%llu; underruns=%llu\n",
            rms(rx),rx.peak,static_cast<unsigned long long>(rx.samples),rms(sp),sp.peak,
            rms(mic),mic.peak,rms(tx),tx.peak,static_cast<unsigned long long>(tx.samples),
            micGain.load(),speakerGain.load(),static_cast<unsigned long long>(incoming.dropped()),
            static_cast<unsigned long long>(outgoing.dropped()),static_cast<unsigned long long>(underruns.load()));
        std::fflush(stderr);
    }
    void fail(const std::exception& e){
        if(!stopped()){
            std::lock_guard lock(errors);
            if(!failed.exchange(true))std::fprintf(stderr,"Audio bridge: %s\n",e.what());
        }
        SetEvent(stopEvent);
    }
    void stop(){SetEvent(stopEvent);incoming.stop();outgoing.stop();}
};
static void capture(Session& s,const std::wstring& id,ERole role){
    Com com;Endpoint device(eCapture,id,role);
    ComPtr<IAudioCaptureClient> client;
    check(device.audio->GetService(IID_PPV_ARGS(client.GetAddressOf())),"WASAPI capture service");
    check(device.audio->Start(),"Start microphone capture");
    while(!stopped()){
        UINT32 n=0;check(client->GetNextPacketSize(&n),"Get capture packet size");
        while(n&&!stopped()){
            BYTE* data=nullptr;UINT32 frames=0;DWORD flags=0;
            check(client->GetBuffer(&data,&frames,&flags,nullptr,nullptr),"Get microphone samples");
            // No echo cancellation in this qualification build. Use headphones.
            try{
                bool silent=(flags&AUDCLNT_BUFFERFLAGS_SILENT)!=0;
                auto pcm=reinterpret_cast<const std::int16_t*>(data);
                if(s.traceAudio)s.micMeter.add(pcm,frames,silent);
                s.outgoing.push(pcm,frames,silent);
            }
            catch(...){client->ReleaseBuffer(frames);throw;}
            check(client->ReleaseBuffer(frames),"Release microphone packet");
            check(client->GetNextPacketSize(&n),"Get capture packet size");
        }
        WaitForSingleObject(stopEvent,5);
    }
}
static void render(Session& s,const std::wstring& id,ERole role){
    Com com;Endpoint device(eRender,id,role);
    ComPtr<IAudioRenderClient> client;
    check(device.audio->GetService(IID_PPV_ARGS(client.GetAddressOf())),"WASAPI render service");
    BYTE* data=nullptr;check(client->GetBuffer(device.frames,&data),"Prime speaker");
    check(client->ReleaseBuffer(device.frames,AUDCLNT_BUFFERFLAGS_SILENT),"Prime speaker release");
    check(device.audio->Start(),"Start speaker playback");
    while(!stopped()){
        UINT32 padding=0;check(device.audio->GetCurrentPadding(&padding),"Speaker padding");
        if(padding>device.frames)throw std::runtime_error("Invalid audio padding.");
        UINT32 available=device.frames-padding;
        if(available){
            check(client->GetBuffer(available,&data),"Get speaker buffer");
            std::size_t n=s.incoming.pop(reinterpret_cast<std::int16_t*>(data),available);
            if(n<available)s.underruns+=available-n;
            unsigned gain=s.speakerGain.load();
            auto pcm=reinterpret_cast<std::int16_t*>(data);
            if(gain!=roots::hfp::MaxGain)for(std::size_t i=0;i<n;++i)pcm[i]=roots::hfp::applyGain(pcm[i],gain);
            if(s.traceAudio)s.speakerMeter.add(pcm,available);
            check(client->ReleaseBuffer(available,n&&gain?0:AUDCLNT_BUFFERFLAGS_SILENT),"Release speaker buffer");
        }
        WaitForSingleObject(stopEvent,5);
    }
}
static void receive(Session& s,HANDLE h,ULONG samples,LotusPcmPipe* pipe=nullptr){
    // Keep two independent, bounded read requests in flight. Retire in
    // submission order. Verify lower-stack ordering/jitter on real hardware.
    std::array<std::int16_t,ROOTS_SCO_MAX_PCM_BYTES/2> a{},b{};
    Io first(h),second(h);
    Io* operations[]={&first,&second};
    std::int16_t* buffers[]={a.data(),b.data()};
    DWORD bytes=samples*2;
    for(unsigned i=0;i<2;++i)operations[i]->begin(IOCTL_ROOTS_SCO_READ,nullptr,0,buffers[i],bytes);
    for(unsigned i=0;!stopped();i^=1){
        DWORD n=operations[i]->finish();
        if(!n||n>bytes||(n&1))throw std::runtime_error("Invalid Bluetooth PCM read length.");
        if(stopped())break;
        if(s.traceAudio)s.rxMeter.add(buffers[i],n/2);
        if(pipe)pipe->send(LotusPcmPipe::Rx,buffers[i],n);
        else s.incoming.push(buffers[i],n/2);
        s.rxSamples+=n/2;
        operations[i]->begin(IOCTL_ROOTS_SCO_READ,nullptr,0,buffers[i],bytes);
    }
}
static void transmit(Session& s,HANDLE h,ULONG samples){
    std::array<std::int16_t,ROOTS_SCO_MAX_PCM_BYTES/2> buffer{};
    Io io(h);
    while(!stopped()){
        if(!s.outgoing.wait_for_block(samples,500ms)){
            if(stopped())break;
            throw std::runtime_error("Microphone PCM stalled.");
        }
        s.outgoing.pop(buffer.data(),samples);
        unsigned gain=s.micGain.load();
        if(gain!=roots::hfp::MaxGain)for(ULONG i=0;i<samples;++i)buffer[i]=roots::hfp::applyGain(buffer[i],gain);
        if(stopped())break;
        io.begin(IOCTL_ROOTS_SCO_WRITE,buffer.data(),samples*2,nullptr,0);
        io.finish();s.txSamples+=samples;
        if(s.traceAudio)s.txMeter.add(buffer.data(),samples);
    }
}

static void transmitLotus(Session& s,HANDLE h,ULONG samples,LotusPcmPipe& pipe){
    std::array<std::int16_t,ROOTS_SCO_MAX_PCM_BYTES/2> buffer{};
    Io io(h);
    while(!stopped()){
        pipe.next(buffer.data(),samples);
        const auto gain=s.micGain.load();
        if(gain!=roots::hfp::MaxGain)for(ULONG i=0;i<samples;++i)buffer[i]=roots::hfp::applyGain(buffer[i],gain);
        if(stopped())break;
        io.begin(IOCTL_ROOTS_SCO_WRITE,buffer.data(),samples*2,nullptr,0);
        io.finish();s.txSamples+=samples;
        if(s.traceAudio)s.txMeter.add(buffer.data(),samples);
    }
}

static int bridge(const Options& o){
    if(!phones(o.phone,false)){
        // Publish before manual pairing to allow Android to discover the HF
        // UUID during its initial service discovery. acceptSelected still
        // requires a completed bond and the exact selected address.
        if(o.signalOnly&&o.hfpDirection==HfpDirection::Listen)
            std::wprintf(L"Selected phone is not paired yet; advertising for manual pairing. Only a bonded selected peer will be accepted.\n");
        else throw std::runtime_error("Phone is not an authenticated Bluetooth Classic device. Run --discover-phones, then pair it in Windows Bluetooth settings.");
    }
    if(o.signalOnly){
        std::wprintf(L"Signaling-only test: no kernel driver, microphone or speaker. Ctrl+C stops.\n");
        HfpLink hfp(o.phone,o.traceHfp,o.hfpDirection,o.hfp);
        while(!stopped())hfp.pump(500ms);
        return 0;
    }
    // Declaration order: destroy HFP, then the Roots device handle, then
    // restore Windows HFP. The failed file context is one-shot, so a retry
    // after conflict must use a fresh handle after confirmed local cleanup.
    std::unique_ptr<LotusPcmPipe> lotus;
    if(!o.lotusPipe.empty())lotus=std::make_unique<LotusPcmPipe>(o.lotusPipe);
    WindowsHfpLease windowsHfp;
    auto ownedDriver=std::make_unique<Driver>();
    if(!o.scoOutgoing){
        if(!ownedDriver->arm(o.phone,o.mode)){
            if(!o.releaseWindowsHfp)
                throw std::runtime_error("Another SCO server owns this phone. Retry with --release-windows-hfp to explicitly permit a temporary Windows HFP service stop.");
            ownedDriver->close();
            ownedDriver.reset();
            windowsHfp.releaseForSession();
            if(stopped())return 0;
            ownedDriver=std::make_unique<Driver>();
            if(!ownedDriver->arm(o.phone,o.mode))
                throw std::runtime_error("SCO conflict persists after BTAGService stop. Another owner or kernel registration remains; no further services will be stopped.");
        }
    }else std::fprintf(stderr,"[SCO] explicit outgoing qualification mode; incoming server not armed.\n");
    Driver& driver=*ownedDriver;
    std::wprintf(L"Roots driver interface opened. Establishing RFCOMM signaling.\n");
    HfpLink hfp(o.phone,o.traceHfp,o.hfpDirection,o.hfp);
    auto deadline=std::chrono::steady_clock::now()+120s;
    std::optional<ROOTS_SCO_CHANNEL_INFO> incoming;
    std::optional<std::chrono::steady_clock::time_point> audioDeadline;
    // Android can initiate SCO while a call is still ringing. Respond to
    // the registered indication promptly but do not open WASAPI or transfer
    // any microphone samples until the active-call indicator is true.
    while(!stopped()){
        if(lotus)lotus->checkConnected();
        if(!o.scoOutgoing&&!incoming){
            incoming=driver.poll();
            if(incoming)std::fprintf(stderr,"[SCO] phone-initiated channel accepted; waiting for active call if needed.\n");
        }
        auto now=std::chrono::steady_clock::now();
        if(hfp.activeCall()){
            if(o.scoOutgoing||incoming)break;
            if(!audioDeadline){
                audioDeadline=now+20s;
                std::fprintf(stderr,"[SCO] active call; waiting for phone's audio request. Select the desktop in the call's Bluetooth audio chooser.\n");
            }
            if(now>=*audioDeadline)
                throw std::runtime_error("No incoming SCO request within 20 seconds of active call; verify the phone selected this PC and no competing call profile owns SCO.");
        }else{
            if(audioDeadline)throw std::runtime_error("Call ended before an incoming audio channel was established.");
            if(now>=deadline)throw std::runtime_error("No active call within two minutes.");
        }
        hfp.pump(50ms);
    }
    if(stopped())return 0;
    hfp.audioPhase();
    auto channel=o.scoOutgoing?driver.open(o.phone,o.mode):*incoming;
    // Apply any events queued while the driver negotiated SCO.
    hfp.pump(100ms);
    if(stopped()||!hfp.activeCall()){
        driver.close();
        std::wprintf(L"Call ended before audio started.\n");
        return 0;
    }
    ULONG unit=channel.TransferUnitMs;
    ULONG ms=o.chunkMs?o.chunkMs:30;
    if(unit&&unit!=0xffff&&unit!=0xffffffff){
        if(unit>80)throw std::runtime_error("Radio transfer unit exceeds supported latency budget.");
        if(!o.chunkMs)ms=((20+unit-1)/unit)*unit;
        if(ms%unit)throw std::runtime_error("Requested chunk must be a multiple of the radio transfer unit.");
    }
    if(ms>80||ms*16>ROOTS_SCO_MAX_PCM_BYTES)throw std::runtime_error("Unsupported PCM chunk duration.");
    ULONG samples=ms*8;
    if(lotus){
        std::wprintf(L"Telephone Lotus PCM16 8 kHz, %lu ms chunks. No local microphone or speaker.\n",ms);
        const std::uint32_t chunkSamples=samples;lotus->send(LotusPcmPipe::Ready,&chunkSamples,4);
    }else std::wprintf(L"Experimental duplex PCM16 8 kHz, %lu ms chunks. Microphone active during the call. Ctrl+C stops. Use headphones.\n",ms);
    Session s;s.micGain=hfp.micGain();s.speakerGain=hfp.speakerGain();
    s.traceAudio=o.traceAudio||o.traceHfp;
    std::vector<std::thread> workers;workers.reserve(4);
    auto start=[&](auto fn){
        workers.emplace_back([&,fn]{try{fn();}catch(const std::exception& e){s.fail(e);}
            catch(...){s.fail(std::runtime_error("Unknown audio worker failure."));}});
    };
    try{
        if(lotus){
            start([&]{receive(s,driver.handle(),samples,lotus.get());});
            start([&]{transmitLotus(s,driver.handle(),samples,*lotus);});
        }else{
            start([&]{capture(s,o.mic,o.audioRole);});
            start([&]{render(s,o.speaker,o.audioRole);});
            start([&]{receive(s,driver.handle(),samples);});
            start([&]{transmit(s,driver.handle(),samples);});
        }
        auto nextReport=std::chrono::steady_clock::now()+2s;
        while(!stopped()){
            hfp.pump(250ms);
            s.micGain=hfp.micGain();s.speakerGain=hfp.speakerGain();
            if(s.traceAudio&&std::chrono::steady_clock::now()>=nextReport){
                s.reportAudio();nextReport=std::chrono::steady_clock::now()+2s;
            }
            if(!hfp.activeCall()){std::wprintf(L"Call ended.\n");break;}
        }
    }catch(const std::exception& e){s.fail(e);}
    s.stop();
    // All OVERLAPPED buffers survive cancellation until the driver completes.
    for(auto& worker:workers)if(worker.joinable())worker.join();
    if(s.traceAudio)s.reportAudio();
    driver.close();
    std::wprintf(L"Audio stopped. RX=%llu TX=%llu samples; RX drop=%llu TX drop=%llu speaker silence=%llu samples.\n",
        static_cast<unsigned long long>(s.rxSamples.load()),static_cast<unsigned long long>(s.txSamples.load()),
        static_cast<unsigned long long>(s.incoming.dropped()),static_cast<unsigned long long>(s.outgoing.dropped()),
        static_cast<unsigned long long>(s.underruns.load()));
    return s.failed?1:0;
}
int wmain(int argc,wchar_t** argv){
    try{
        if(argc==1||(argc==2&&!wcscmp(argv[1],L"--help"))){
            std::wprintf(L"roots-bt-telephone --list-phones | --discover-phones | --list-audio\n"
                L"roots-bt-telephone --test-speaker [--speaker-id ID] [--audio-role communications|multimedia|console]\n"
                L"roots-bt-telephone --phone AABBCCDDEEFF [--mode auto|sco|esco] [--mic-id ID] [--speaker-id ID] [--chunk-ms 5..80] [--trace-hfp] [--trace-audio] [--audio-role communications|multimedia|console] [--signal-only] [--sco-outgoing] [--release-windows-hfp] [--advertise-hfp | --listen-hfp | --client-only]\n"
                L"Experimental local manual-call bridge; admin + signed test driver + paired phone. No recording or dialing. Ctrl+C stops.\n"
                L"--signal-only tests RFCOMM without the driver or audio; --trace-hfp adds socket/indicator diagnostics and PCM meters.\n"
                L"--trace-audio prints aggregate signal levels; --audio-role selects Windows default endpoints unless explicitly overridden.\n"
                L"--lotus-pipe NAME: private local managed Telephone Lotus PCM mode (no local endpoints).\n"
                L"Full bridge defaults to phone-initiated SCO; --sco-outgoing uses the old outgoing test path.\n"
                L"--release-windows-hfp: on SCO address conflict, temporarily stop BTAGService, retry once, then restore it. May interrupt other headset calls.\n"
                L"--advertise-hfp (default) publishes HF SDP; --client-only skips advertisement.\n"
                L"--listen-hfp waits for phone-initiated RFCOMM; signal-only can advertise before manual pairing.\n"
                L"--mic-gain / --speaker-gain 0..15 set initial local PCM gains (15/8 defaults).\n"
                L"--minimal-hfp restores BRSF=0/four-field CMER; --negotiate-cvsd tests CVSD-only codec exchange in signal-only mode.\n");
            return 0;
        }
        if(argc==2&&!wcscmp(argv[1],L"--list-phones")){phones(0,true);return 0;}
        if(argc==2&&!wcscmp(argv[1],L"--discover-phones")){phones(0,true,true);return 0;}
        if(argc==2&&!wcscmp(argv[1],L"--list-audio")){listAudio();return 0;}
        auto o=options(argc,argv);
        ControlEvent control;
        try{return o.testSpeaker?testSpeaker(o.speaker,o.audioRole):bridge(o);}catch(const std::exception& e){
            if(stopped())return 0;
            std::fprintf(stderr,"Roots telephone: %s\n",e.what());return 1;
        }
    }catch(const std::exception& e){
        if(stopEvent&&stopped())return 0;
        std::fprintf(stderr,"Roots telephone: %s\n",e.what());return 1;
    }
}
