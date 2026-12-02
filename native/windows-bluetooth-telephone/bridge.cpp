// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Explicitly initiated, local manual-call qualification worker.
// No call recording, automated dialing, background microphone or network API.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2bth.h>
#include <windows.h>
#include <winioctl.h>
#include <bluetoothapis.h>
#include <setupapi.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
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
#include "protocol.h"
#include "pcm_queue.h"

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
static void listAudio() {
    Com com;auto e=enumerator();
    for(auto flow:{eCapture,eRender}){
        std::wprintf(L"%ls endpoints:\n",flow==eCapture?L"Capture":L"Render");
        ComPtr<IMMDeviceCollection> devices;
        check(e->EnumAudioEndpoints(flow,DEVICE_STATE_ACTIVE,devices.GetAddressOf()),"EnumAudioEndpoints");
        UINT count=0;check(devices->GetCount(&count),"Get endpoint count");
        for(UINT i=0;i<count;++i){
            ComPtr<IMMDevice> d;check(devices->Item(i,d.GetAddressOf()),"Get endpoint");
            LPWSTR id=nullptr;check(d->GetId(&id),"Get endpoint ID");
            ComPtr<IPropertyStore> props;PROPVARIANT name;PropVariantInit(&name);
            if(SUCCEEDED(d->OpenPropertyStore(STGM_READ,props.GetAddressOf())))
                props->GetValue(PKEY_Device_FriendlyName,&name);
            std::wprintf(L"  %ls\n    %ls\n",
                name.vt==VT_LPWSTR?name.pwszVal:L"(unnamed)",id);
            PropVariantClear(&name);CoTaskMemFree(id);
        }
    }
}
struct Endpoint {
    ComPtr<IAudioClient> audio;
    UINT32 frames=0;
    explicit Endpoint(EDataFlow flow,const std::wstring& id) {
        auto e=enumerator();ComPtr<IMMDevice> d;
        if(id.empty())check(e->GetDefaultAudioEndpoint(flow,eCommunications,d.GetAddressOf()),"Default communications endpoint");
        else check(e->GetDevice(id.c_str(),d.GetAddressOf()),"Selected audio endpoint");
        ComPtr<IMMEndpoint> endpoint;check(d.As(&endpoint),"Query endpoint direction");
        EDataFlow actual;check(endpoint->GetDataFlow(&actual),"Get endpoint direction");
        if(actual!=flow)throw std::runtime_error("Selected endpoint has the wrong audio direction.");
        LPWSTR name=nullptr;check(d->GetId(&name),"Get selected endpoint ID");
        std::wprintf(L"%ls endpoint: %ls\n",flow==eCapture?L"Microphone":L"Speaker",name);CoTaskMemFree(name);
        check(d->Activate(__uuidof(IAudioClient),CLSCTX_ALL,nullptr,reinterpret_cast<void**>(audio.GetAddressOf())),
            "Activate WASAPI");
        WAVEFORMATEX format{};
        format.wFormatTag=WAVE_FORMAT_PCM;format.nChannels=1;format.nSamplesPerSec=ROOTS_SCO_PCM_RATE;
        format.wBitsPerSample=16;format.nBlockAlign=2;format.nAvgBytesPerSec=ROOTS_SCO_PCM_RATE*2;
        check(audio->Initialize(AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM|AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY|
            AUDCLNT_STREAMFLAGS_NOPERSIST,300000,0,&format,nullptr),"Initialize 8 kHz shared WASAPI");
        check(audio->GetBufferSize(&frames),"Get audio buffer size");
        if(!frames||frames>ROOTS_SCO_PCM_RATE*2)throw std::runtime_error("Unexpected WASAPI buffer size.");
    }
    ~Endpoint(){if(audio)audio->Stop();}
};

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
class Driver {
    Handle handle_;
    bool opened_=false;
public:
    Driver():handle_(CreateFileW(driverPath().c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,
        OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr)) {
        if(!handle_.valid())throw err("Open exclusive Roots driver (administrator required)",GetLastError());
    }
    HANDLE handle() const{return handle_.h;}
    ROOTS_SCO_CHANNEL_INFO open(ULONGLONG address,ULONG mode){
        ROOTS_SCO_OPEN_REQUEST in{address,ROOTS_SCO_ABI,mode};
        ROOTS_SCO_CHANNEL_INFO out{};
        Io io(handle());
        io.begin(IOCTL_ROOTS_SCO_OPEN,&in,sizeof(in),&out,sizeof(out));
        auto bytes=io.finish();
        if(bytes!=sizeof(out)||out.Version!=ROOTS_SCO_ABI||out.Size!=sizeof(out))
            throw std::runtime_error("Driver channel ABI mismatch.");
        std::wprintf(L"Open stage=%lu NTSTATUS=0x%08lX BT=0x%lX\n",
            out.Stage,static_cast<ULONG>(out.Status),out.BluetoothStatus);
        if(out.Status!=0||out.Stage!=4)throw std::runtime_error("SCO open/negotiation failed.");
        opened_=true;
        std::wprintf(L"Link=%lu packet=0x%lX format=0x%lX tx=%lu rx=%lu transfer_unit_ms=%lu latency=%lu\n",
            out.LinkType,out.PacketType,out.ContentFormat,out.TransmitBandwidth,out.ReceiveBandwidth,
            out.TransferUnitMs,out.MaxLatency);
        return out;
    }
    void close(){
        if(!opened_)return;
        Io io(handle());io.begin(IOCTL_ROOTS_SCO_CLOSE,nullptr,0,nullptr,0);
        io.finish(false);opened_=false;
    }
    // If close fails or the process is terminated, driver file cleanup owns
    // the last-resort channel close. Do not throw from the destructor.
    ~Driver(){try{close();}catch(const std::exception& e){std::fprintf(stderr,"SCO close: %s\n",e.what());}}
};

// Phone is the HFP Audio Gateway. We are the Hands-Free role. This is a
// client-initiated RFCOMM service-level connection, not a custom SDP server.
// Deliberately advertise zero optional features: mandatory basic CVSD only.
class HfpLink {
    Winsock ws_;
    Socket socket_;
    std::string pending_;
    std::size_t callIndex_=0;
    static constexpr GUID AG={0x0000111f,0x0000,0x1000,{0x80,0x00,0x00,0x80,0x5f,0x9b,0x34,0xfb}};
    void sendAll(std::string_view s){
        while(!s.empty()){
            int n=send(socket_.s,s.data(),static_cast<int>(s.size()),0);
            if(n<=0)throw err("HFP send",WSAGetLastError());
            s.remove_prefix(n);
        }
    }
    std::string line(std::chrono::steady_clock::time_point deadline){
        while(!stopped()&&std::chrono::steady_clock::now()<deadline){
            auto end=pending_.find_first_of("\r\n");
            if(end!=std::string::npos){
                std::string result=pending_.substr(0,end);pending_.erase(0,end+1);
                if(!result.empty())return result;
                continue;
            }
            char data[512];int n=recv(socket_.s,data,sizeof(data),0);
            if(n>0){pending_.append(data,n);if(pending_.size()>8192)throw std::runtime_error("HFP response too large.");}
            else if(n==0)throw std::runtime_error("HFP signaling disconnected.");
            else {
                int e=WSAGetLastError();
                if(e!=WSAETIMEDOUT&&e!=WSAEWOULDBLOCK)throw err("HFP recv",e);
            }
        }
        throw std::runtime_error("HFP response stopped or timed out.");
    }
    std::vector<std::string> command(std::string_view cmd){
        if(stopped())throw std::runtime_error("Stopped.");
        sendAll(cmd);sendAll("\r");
        std::vector<std::string> result;
        auto deadline=std::chrono::steady_clock::now()+4s;
        while(result.size()<64){
            auto text=line(deadline);
            if(text=="OK")return result;
            if(text=="ERROR"||text.rfind("+CME ERROR",0)==0)
                throw std::runtime_error("HFP command refused: "+std::string(cmd));
            result.push_back(std::move(text));
        }
        throw std::runtime_error("HFP reply line limit exceeded.");
    }
    static std::string prefix(const std::vector<std::string>& lines,std::string_view key){
        for(auto& l:lines)if(l.rfind(key,0)==0)return l.substr(key.size());
        throw std::runtime_error("Missing mandatory HFP indicator response.");
    }
public:
    explicit HfpLink(ULONGLONG address){
        socket_.s=socket(AF_BTH,SOCK_STREAM,BTHPROTO_RFCOMM);
        if(socket_.s==INVALID_SOCKET)throw err("Create HFP RFCOMM socket",WSAGetLastError());
        ULONG yes=1;
        if(setsockopt(socket_.s,SOL_RFCOMM,SO_BTH_AUTHENTICATE,reinterpret_cast<const char*>(&yes),sizeof(yes))||
           setsockopt(socket_.s,SOL_RFCOMM,SO_BTH_ENCRYPT,reinterpret_cast<const char*>(&yes),sizeof(yes)))
            throw err("Require authenticated encrypted RFCOMM",WSAGetLastError());
        u_long nonblock=1;
        if(ioctlsocket(socket_.s,FIONBIO,&nonblock))throw err("RFCOMM nonblocking",WSAGetLastError());
        SOCKADDR_BTH remote{};remote.addressFamily=AF_BTH;remote.btAddr=address;remote.serviceClassId=AG;remote.port=0;
        if(connect(socket_.s,reinterpret_cast<sockaddr*>(&remote),sizeof(remote))==SOCKET_ERROR){
            int e=WSAGetLastError();
            if(e!=WSAEWOULDBLOCK&&e!=WSAEINPROGRESS)throw err("Connect phone HFP AG",e);
            auto deadline=std::chrono::steady_clock::now()+15s;
            bool connected=false;
            while(!stopped()&&std::chrono::steady_clock::now()<deadline){
                fd_set write,except;FD_ZERO(&write);FD_ZERO(&except);FD_SET(socket_.s,&write);FD_SET(socket_.s,&except);
                timeval t{0,250000};int ready=select(0,nullptr,&write,&except,&t);
                if(ready==SOCKET_ERROR)throw err("Wait HFP connection",WSAGetLastError());
                if(ready>0){
                    int result=0,size=sizeof(result);
                    if(getsockopt(socket_.s,SOL_SOCKET,SO_ERROR,reinterpret_cast<char*>(&result),&size))
                        throw err("Get HFP connection result",WSAGetLastError());
                    if(result)throw err("Connect phone HFP AG",result);
                    if(!FD_ISSET(socket_.s,&write))throw std::runtime_error("HFP connection rejected.");
                    connected=true;break;
                }
            }
            if(!connected)throw std::runtime_error("HFP connection stopped or timed out.");
        }
        nonblock=0;if(ioctlsocket(socket_.s,FIONBIO,&nonblock))throw err("RFCOMM blocking mode",WSAGetLastError());
        DWORD timeout=500;
        if(setsockopt(socket_.s,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout))||
           setsockopt(socket_.s,SOL_SOCKET,SO_SNDTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout)))
            throw err("Set RFCOMM timeouts",WSAGetLastError());
        (void)prefix(command("AT+BRSF=0"),"+BRSF:");
        auto indicators=prefix(command("AT+CIND=?"),"+CIND:");
        std::size_t pos=0,index=0;
        bool found=false;
        while((pos=indicators.find('"',pos))!=std::string::npos){
            auto end=indicators.find('"',pos+1);if(end==std::string::npos)break;
            if(indicators.substr(pos+1,end-pos-1)=="call"){callIndex_=index;found=true;break;}
            ++index;pos=end+1;
        }
        if(!found)throw std::runtime_error("Phone did not expose the HFP call indicator.");
        (void)prefix(command("AT+CIND?"),"+CIND:");
        (void)command("AT+CMER=3,0,0,1");
        std::wprintf(L"HFP signaling ready (CVSD only). Make/answer the test call manually on your phone.\n");
    }
    bool activeCall(){
        std::string values=prefix(command("AT+CIND?"),"+CIND:");
        std::size_t start=0;
        for(std::size_t i=0;i<=callIndex_;++i){
            auto end=values.find(',',start);
            std::string token=values.substr(start,end==std::string::npos?end:end-start);
            auto a=token.find_first_not_of(" \t"),b=token.find_last_not_of(" \t");
            if(a==std::string::npos)throw std::runtime_error("Empty HFP indicator.");
            token=token.substr(a,b-a+1);
            if(i==callIndex_){
                if(token=="1")return true;
                if(token=="0")return false;
                throw std::runtime_error("Invalid HFP call indicator.");
            }
            if(end==std::string::npos)break;
            start=end+1;
        }
        throw std::runtime_error("Missing HFP call indicator value.");
    }
};
struct Options {
    ULONGLONG phone=0;
    ULONG mode=ROOTS_SCO_MODE_AUTO;
    ULONG chunkMs=0;
    std::wstring mic,speaker;
};
static Options options(int argc,wchar_t** argv){
    Options o;
    for(int i=1;i<argc;++i){
        std::wstring_view k=argv[i];
        if(i+1>=argc)throw std::runtime_error("Missing argument value.");
        const wchar_t* v=argv[++i];
        if(k==L"--phone")o.phone=parseAddress(v);
        else if(k==L"--mode"){
            if(!wcscmp(v,L"sco"))o.mode=ROOTS_SCO_MODE_SCO;
            else if(!wcscmp(v,L"esco"))o.mode=ROOTS_SCO_MODE_ESCO;
            else if(!wcscmp(v,L"auto"))o.mode=ROOTS_SCO_MODE_AUTO;
            else throw std::runtime_error("Mode must be auto, sco or esco.");
        }else if(k==L"--mic-id")o.mic=v;
        else if(k==L"--speaker-id")o.speaker=v;
        else if(k==L"--chunk-ms"){
            wchar_t* end=nullptr;auto n=std::wcstoul(v,&end,10);
            if(!*v||*end||n<5||n>80)throw std::runtime_error("chunk-ms must be 5..80.");
            o.chunkMs=static_cast<ULONG>(n);
        }else throw std::runtime_error("Unknown option.");
    }
    if(!o.phone)throw std::runtime_error("Select an explicitly paired phone with --phone.");
    return o;
}

struct Session {
    PcmQueue incoming{1600},outgoing{1600};
    std::mutex errors;
    std::atomic<bool> failed{false};
    std::atomic<std::uint64_t> rxSamples{0},txSamples{0},underruns{0};
    void fail(const std::exception& e){
        if(!stopped()){
            std::lock_guard lock(errors);
            if(!failed.exchange(true))std::fprintf(stderr,"Audio bridge: %s\n",e.what());
        }
        SetEvent(stopEvent);
    }
    void stop(){SetEvent(stopEvent);incoming.stop();outgoing.stop();}
};
static void capture(Session& s,const std::wstring& id){
    Com com;Endpoint device(eCapture,id);
    ComPtr<IAudioCaptureClient> client;
    check(device.audio->GetService(IID_PPV_ARGS(client.GetAddressOf())),"WASAPI capture service");
    check(device.audio->Start(),"Start microphone capture");
    while(!stopped()){
        UINT32 n=0;check(client->GetNextPacketSize(&n),"Get capture packet size");
        while(n&&!stopped()){
            BYTE* data=nullptr;UINT32 frames=0;DWORD flags=0;
            check(client->GetBuffer(&data,&frames,&flags,nullptr,nullptr),"Get microphone samples");
            // No echo cancellation in this qualification build. Use headphones.
            try{s.outgoing.push(reinterpret_cast<const std::int16_t*>(data),frames,
                (flags&AUDCLNT_BUFFERFLAGS_SILENT)!=0);}
            catch(...){client->ReleaseBuffer(frames);throw;}
            check(client->ReleaseBuffer(frames),"Release microphone packet");
            check(client->GetNextPacketSize(&n),"Get capture packet size");
        }
        WaitForSingleObject(stopEvent,5);
    }
}
static void render(Session& s,const std::wstring& id){
    Com com;Endpoint device(eRender,id);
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
            check(client->ReleaseBuffer(available,n?0:AUDCLNT_BUFFERFLAGS_SILENT),"Release speaker buffer");
        }
        WaitForSingleObject(stopEvent,5);
    }
}
static void receive(Session& s,HANDLE h,ULONG samples){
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
        s.incoming.push(buffers[i],n/2);s.rxSamples+=n/2;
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
        if(stopped())break;
        io.begin(IOCTL_ROOTS_SCO_WRITE,buffer.data(),samples*2,nullptr,0);
        io.finish();s.txSamples+=samples;
    }
}

static int bridge(const Options& o){
    if(!phones(o.phone,false))throw std::runtime_error("Phone is not an authenticated Bluetooth Classic device. Run --discover-phones, then pair it in Windows Bluetooth settings.");
    Driver driver;
    HfpLink hfp(o.phone);
    auto deadline=std::chrono::steady_clock::now()+120s;
    while(!stopped()&&!hfp.activeCall()){
        if(std::chrono::steady_clock::now()>=deadline)throw std::runtime_error("No active call within two minutes.");
        WaitForSingleObject(stopEvent,500);
    }
    if(stopped())return 0;
    auto channel=driver.open(o.phone,o.mode);
    ULONG unit=channel.TransferUnitMs;
    ULONG ms=o.chunkMs?o.chunkMs:30;
    if(unit&&unit!=0xffff&&unit!=0xffffffff){
        if(unit>80)throw std::runtime_error("Radio transfer unit exceeds supported latency budget.");
        if(!o.chunkMs)ms=((20+unit-1)/unit)*unit;
        if(ms%unit)throw std::runtime_error("Requested chunk must be a multiple of the radio transfer unit.");
    }
    if(ms>80||ms*16>ROOTS_SCO_MAX_PCM_BYTES)throw std::runtime_error("Unsupported PCM chunk duration.");
    ULONG samples=ms*8;
    std::wprintf(L"Experimental duplex PCM16 8 kHz, %lu ms chunks. Microphone active during the call. Ctrl+C stops. Use headphones.\n",ms);
    Session s;std::vector<std::thread> workers;workers.reserve(4);
    auto start=[&](auto fn){
        workers.emplace_back([&,fn]{try{fn();}catch(const std::exception& e){s.fail(e);}
            catch(...){s.fail(std::runtime_error("Unknown audio worker failure."));}});
    };
    try{
        start([&]{capture(s,o.mic);});
        start([&]{render(s,o.speaker);});
        start([&]{receive(s,driver.handle(),samples);});
        start([&]{transmit(s,driver.handle(),samples);});
        while(WaitForSingleObject(stopEvent,500)==WAIT_TIMEOUT){
            if(!hfp.activeCall()){std::wprintf(L"Call ended.\n");break;}
        }
    }catch(const std::exception& e){s.fail(e);}
    s.stop();
    // All OVERLAPPED buffers survive cancellation until the driver completes.
    for(auto& worker:workers)if(worker.joinable())worker.join();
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
                L"roots-bt-telephone --phone AABBCCDDEEFF [--mode auto|sco|esco] [--mic-id ID] [--speaker-id ID] [--chunk-ms 5..80]\n"
                L"Experimental local manual-call bridge; admin + signed test driver + paired phone. No recording or dialing. Ctrl+C stops.\n");
            return 0;
        }
        if(argc==2&&!wcscmp(argv[1],L"--list-phones")){phones(0,true);return 0;}
        if(argc==2&&!wcscmp(argv[1],L"--discover-phones")){phones(0,true,true);return 0;}
        if(argc==2&&!wcscmp(argv[1],L"--list-audio")){listAudio();return 0;}
        ControlEvent control;return bridge(options(argc,argv));
    }catch(const std::exception& e){
        if(stopEvent&&stopped())return 0;
        std::fprintf(stderr,"Roots telephone: %s\n",e.what());return 1;
    }
}
