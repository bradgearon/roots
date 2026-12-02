// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// WASAPI playback capture: whole mix excluding Roots, or explicit legacy process mode.
// Never opens a microphone.
// Binary stdout is a private parent pipe, not an audio file.
#include <windows.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <mmdeviceapi.h>
#include <wrl.h>
#include <wrl/implements.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::RuntimeClass;
using Microsoft::WRL::RuntimeClassFlags;
using Microsoft::WRL::ClassicCom;
using Microsoft::WRL::FtmBase;
namespace {
struct Handle {
    HANDLE value{};
    explicit Handle(HANDLE h=nullptr):value(h){}
    ~Handle(){ if(value && value!=INVALID_HANDLE_VALUE) CloseHandle(value); }
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
};
class Activation final : public RuntimeClass<RuntimeClassFlags<ClassicCom>,
    IActivateAudioInterfaceCompletionHandler,FtmBase> {
public:
    Handle done{CreateEventW(nullptr,TRUE,FALSE,nullptr)};
    HRESULT result=E_FAIL;
    ComPtr<IAudioClient> client;
    STDMETHODIMP ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override {
        ComPtr<IUnknown> object;
        HRESULT hr=E_FAIL;
        result=op->GetActivateResult(&hr,object.GetAddressOf());
        if(SUCCEEDED(result)) result=hr;
        if(SUCCEEDED(result)) result=object.As(&client);
        SetEvent(done.value);
        return S_OK;
    }
};
bool write_bytes(const void* data,DWORD bytes) {
    auto p=static_cast<const BYTE*>(data);
    while(bytes) {
        DWORD count=0;
        if(!WriteFile(GetStdHandle(STD_OUTPUT_HANDLE),p,bytes,&count,nullptr)||!count) return false;
        p+=count;bytes-=count;
    }
    return true;
}
bool desktop_safe() {
    // Do not collect on the lock/secure desktop, in either capture mode.
    HDESK desk=OpenInputDesktop(0,FALSE,DESKTOP_READOBJECTS);
    if(!desk) return false;
    wchar_t name[64]{}; DWORD used=0;
    bool ok=GetUserObjectInformationW(desk,UOI_NAME,name,sizeof(name),&used)!=FALSE &&
        lstrcmpiW(name,L"Default")==0;
    CloseDesktop(desk);
    return ok;
}
bool capture_safe(DWORD pid,HANDLE target,bool exclude) {
    if(WaitForSingleObject(target,0)!=WAIT_TIMEOUT||!desktop_safe())return false;
    // In mix mode the anchor is our parent renderer, not an audio source.
    // Do not require it (or any particular application) to be foreground.
    if(exclude)return true;
    HWND hwnd=GetForegroundWindow();DWORD owner=0;
    if(!hwnd||!GetWindowThreadProcessId(hwnd,&owner)||owner!=pid||!IsWindowVisible(hwnd)) return false;
    DWORD affinity=0;
    // An explicitly protected top-level window must not be captured.
    if(GetWindowDisplayAffinity(hwnd,&affinity)&&affinity!=WDA_NONE) return false;
    return true;
}
struct Header { uint32_t frames, flags; uint64_t qpc100ns; };
static_assert(sizeof(Header)==16);
int capture(DWORD pid,uint64_t creation,bool exclude) {
    DWORD session=0, own=0;
    if(!pid||pid==GetCurrentProcessId()||!ProcessIdToSessionId(pid,&session)||
        !ProcessIdToSessionId(GetCurrentProcessId(),&own)||session!=own||session==0) return 2;
    Handle target{OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION|SYNCHRONIZE,FALSE,pid)};
    FILETIME created{},exited{},kernel{},user{};
    if(!target.value||!GetProcessTimes(target.value,&created,&exited,&kernel,&user)) return 2;
    ULARGE_INTEGER actual{};actual.LowPart=created.dwLowDateTime;actual.HighPart=created.dwHighDateTime;
    if(actual.QuadPart!=creation) return 2;
    // A second Roots speech renderer could otherwise be heard by the first.
    HANDLE lease=CreateMutexW(nullptr,FALSE,L"Local\\RootsSpeechCapture-v1");
    const DWORD leaseError=GetLastError();Handle singleCapture{lease};
    if(!lease||leaseError==ERROR_ALREADY_EXISTS)return 9;
    if(exclude&&!capture_safe(pid,target.value,true))return 3;
    const auto until=GetTickCount64()+15000;
    while(!capture_safe(pid,target.value,exclude)) {
        if(GetTickCount64()>=until||WaitForSingleObject(target.value,50)!=WAIT_TIMEOUT) return 3;
    }
    auto callback=Microsoft::WRL::Make<Activation>();
    if(!callback||!callback->done.value) return 4;
    AUDIOCLIENT_ACTIVATION_PARAMS config{};
    config.ActivationType=AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    config.ProcessLoopbackParams.TargetProcessId=pid;
    config.ProcessLoopbackParams.ProcessLoopbackMode=exclude?
        PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE:PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;
    PROPVARIANT parameters{};
    parameters.vt=VT_BLOB;parameters.blob.cbSize=sizeof(config);
    parameters.blob.pBlobData=reinterpret_cast<BYTE*>(&config);
    ComPtr<IActivateAudioInterfaceAsyncOperation> operation;
    HRESULT hr=ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,__uuidof(IAudioClient),
        &parameters,callback.Get(),operation.GetAddressOf());
    if(FAILED(hr)||WaitForSingleObject(callback->done.value,5000)!=WAIT_OBJECT_0||
        FAILED(callback->result)||!callback->client) return 4;
    auto client=callback->client;
    WAVEFORMATEX format{};
    format.wFormatTag=WAVE_FORMAT_PCM;format.nChannels=2;format.nSamplesPerSec=48000;
    format.wBitsPerSample=16;format.nBlockAlign=4;format.nAvgBytesPerSec=192000;
    hr=client->Initialize(AUDCLNT_SHAREMODE_SHARED,AUDCLNT_STREAMFLAGS_LOOPBACK|
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK|AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM|
        AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,0,0,&format,nullptr);
    if(FAILED(hr)) return 5;
    Handle ready{CreateEventW(nullptr,FALSE,FALSE,nullptr)};
    ComPtr<IAudioCaptureClient> source;
    if(!ready.value||FAILED(client->SetEventHandle(ready.value))||
       FAILED(client->GetService(IID_PPV_ARGS(source.GetAddressOf())))) return 5;
    if(!capture_safe(pid,target.value,exclude)||FAILED(client->Start())) return 5;
    const char magic[4]={'R','A','C','1'};
    int rc=0;
    bool first=true;
    std::vector<BYTE> silence(4800*4);
    if(!write_bytes(magic,4)) rc=6;
    while(!rc&&capture_safe(pid,target.value,exclude)) {
        DWORD wait=WaitForSingleObject(ready.value,100);
        if(wait==WAIT_TIMEOUT) continue; // lifetime/lock safety watchdog only
        if(wait!=WAIT_OBJECT_0){rc=7;break;}
        UINT32 available=0;
        while(!rc&&capture_safe(pid,target.value,exclude)) {
            if(FAILED(hr=source->GetNextPacketSize(&available))){std::fprintf(stderr,"WASAPI GetNextPacketSize HRESULT 0x%08lX\n",static_cast<unsigned long>(hr));rc=7;break;}
            if(!available)break;
            BYTE* data=nullptr;UINT32 frames=0;DWORD flags=0;UINT64 pos=0,qpc=0;
            if(FAILED(hr=source->GetBuffer(&data,&frames,&flags,&pos,&qpc))){std::fprintf(stderr,"WASAPI GetBuffer HRESULT 0x%08lX\n",static_cast<unsigned long>(hr));rc=7;break;}
            // Startup can report an invalid timestamp before the first valid
            // packet. Drop only unanchored samples; never fabricate a clock.
            if((flags&AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR)||!qpc){
                if(!first)rc=10;
                else {if(FAILED(source->ReleaseBuffer(frames)))rc=7;continue;}
            }
            if(frames>48000)rc=11;
            // Forward the discontinuity marker with valid QPC timestamps.
            const uint32_t coverage=(!first&&(flags&AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY))?1u:0u;
            if(!rc&&capture_safe(pid,target.value,exclude)) {
                for(UINT32 offset=0;offset<frames;) {
                    UINT32 count=(frames-offset<4800)?frames-offset:4800;
                    Header h{count,offset==0?coverage:0u,qpc+static_cast<uint64_t>(offset)*10000000/48000};
                    const BYTE* bytes=(flags&AUDCLNT_BUFFERFLAGS_SILENT)?silence.data():data+offset*4;
                    if(!capture_safe(pid,target.value,exclude)||!write_bytes(&h,sizeof(h))||
                        !write_bytes(bytes,count*4)){rc=6;break;}
                    offset+=count;
                }
            }
            first=false;
            if(FAILED(hr=source->ReleaseBuffer(frames))){std::fprintf(stderr,"WASAPI ReleaseBuffer HRESULT 0x%08lX\n",static_cast<unsigned long>(hr));rc=7;}
        }
    }
    client->Stop();
    return rc;
}
}
int wmain(int argc,wchar_t** argv) {
    // Legacy two-argument invocation still includes a selected process tree.
    const bool exclude=argc==4&&lstrcmpW(argv[3],L"--exclude-tree")==0;
    if(argc!=3&&!exclude) return 2;
    wchar_t *end=nullptr;
    unsigned long pid=wcstoul(argv[1],&end,10);
    if(!end||*end||!pid) return 2;
    unsigned long long creation=_wcstoui64(argv[2],&end,10);
    if(!end||*end||!creation) return 2;
    if(FAILED(CoInitializeEx(nullptr,COINIT_MULTITHREADED))) return 4;
    int rc=capture(static_cast<DWORD>(pid),creation,exclude);
    CoUninitialize();
    if(rc)std::fprintf(stderr,"Roots audio capture stopped (%d).\n",rc);
    return rc;
}
