#include <algorithm>
#include "windows-memory-inspector.h"
#include <iostream>
#include <chrono>
#include <thread>
#include <atomic>
#include <limits>
using namespace roots::memory::inspection;
namespace {
std::atomic<bool> running{true};
BOOL WINAPI stop(DWORD event){
    if(event==CTRL_C_EVENT||event==CTRL_BREAK_EVENT){running.store(false);return TRUE;}
    return FALSE;
}
void usage(){
    std::wcout<<L"hardware memory [--device gpuN|LUID] [--segments|--allocations|--process PID|--residency|--watch]\n"
      L"                [--interval-ms N] [--count N]\n"
      L"hardware memory --list\nAll sizes in bytes. gpuN uses DXGI high-performance order, not Vulkan order.\n";
}
unsigned number(const std::wstring& text,unsigned min,unsigned max){
    if(text.empty()||text.find_first_not_of(L"0123456789")!=std::wstring::npos)
        throw std::invalid_argument("invalid integer");
    unsigned long long n=std::stoull(text);
    if(n<min||n>max)throw std::invalid_argument("integer out of range");
    return static_cast<unsigned>(n);
}
void print_budget(const wchar_t* name,const budget& b){
    std::wcout<<name;
    if(!b.valid){std::wcout<<L" unavailable status="<<b.status<<L"\n";return;}
    std::wcout<<L" usage="<<b.usage<<L" budget="<<b.limit
      <<L" reservation="<<b.reservation<<L" available_for_reservation="<<b.available_for_reservation<<L"\n";
}
void print_adapter(const adapter& a,unsigned i){
    const auto& d=a.description;
    std::wcout<<L"gpu"<<i<<L" "<<d.Description<<L" LUID="<<luid_string(d.AdapterLuid)
      <<L" vendor=0x"<<std::hex<<d.VendorId<<L" device=0x"<<d.DeviceId<<std::dec
      <<L" dedicated_video="<<d.DedicatedVideoMemory<<L" dedicated_system="<<d.DedicatedSystemMemory
      <<L" shared_system="<<d.SharedSystemMemory<<L"\n";
}
bool print_segments(const snapshot& s,const std::wstring& mode){
    if(!s.segments_available){
        std::wcout<<L"VidMm segments unavailable status="<<s.segment_status
          <<L" (requires matching d3dkmthk.h and driver support)\n";return false;
    }
    bool ok=true;
    std::wcout<<L"VidMm segment statistics (experimental; not a deduplicated process inventory)\n";
    if(mode==L"--allocations")std::wcout<<L"Aggregate allocation counts only; individual resource IDs unavailable.\n";
    for(const auto& x:s.segments){
        std::wcout<<L"segment="<<x.id;
        if(!x.valid){std::wcout<<L" unavailable status="<<x.status<<L"\n";ok=false;continue;}
        std::wcout<<L" aperture="<<x.aperture<<L" resident="<<x.resident<<L" committed="<<x.committed
          <<L" commit_limit="<<x.commit_limit<<L" evicted_total="<<x.evicted_total
          <<L" allocations_committed="<<x.allocations_committed<<L" allocations_resident="<<x.allocations_resident<<L"\n";
    }
    return ok&&!s.segments.empty();
}
}
int wmain(int argc,wchar_t** argv){
    try{
        if(argc==2&&(std::wstring(argv[1])==L"--help"||std::wstring(argv[1])==L"-h")){usage();return 0;}
        if(argc<2||std::wstring(argv[1])!=L"memory"){usage();return 2;}
        std::wstring mode,device=L"gpu0";unsigned pid=0,interval=1000,count=0;
        bool list=false,interval_set=false,count_set=false,device_set=false;
        for(int i=2;i<argc;++i){
            const std::wstring arg=argv[i];
            auto next=[&](){if(++i>=argc)throw std::invalid_argument("missing option value");return std::wstring(argv[i]);};
            if(arg==L"--help"){usage();return 0;}
            if(arg==L"--device"){if(device_set)throw std::invalid_argument("duplicate device");device_set=true;device=next();}
            else if(arg==L"--list"){list=true;}
            else if(arg==L"--interval-ms"){interval_set=true;interval=number(next(),100,60000);}
            else if(arg==L"--count"){count_set=true;count=number(next(),1,1000000);}
            else if(arg==L"--segments"||arg==L"--allocations"||arg==L"--process"||arg==L"--watch"||arg==L"--residency"){
                if(!mode.empty())throw std::invalid_argument("select one inspection mode");
                mode=arg;if(arg==L"--process")pid=number(next(),1,std::numeric_limits<unsigned>::max());
            }else throw std::invalid_argument("unknown option");
        }
        if((interval_set||count_set)&&mode!=L"--watch")throw std::invalid_argument("watch options require --watch");
        if(list&&(!mode.empty()||device_set))throw std::invalid_argument("--list is standalone");
        const auto devices=adapters();
        if(list){for(unsigned i=0;i<devices.size();++i)print_adapter(devices[i],i);return devices.empty()?1:0;}
        unsigned index=static_cast<unsigned>(devices.size());
        if(device.rfind(L"gpu",0)==0)index=number(device.substr(3),0,65535);
        else for(unsigned i=0;i<devices.size();++i)
            if(_wcsicmp(device.c_str(),luid_string(devices[i].description.AdapterLuid).c_str())==0){index=i;break;}
        if(index>=devices.size())throw std::invalid_argument("adapter not found; use --list");
        const auto& a=devices[index];print_adapter(a,index);
        if(mode==L"--process"){
            const auto s=inspect_process(a,pid);
            std::wcout<<L"PID="<<pid<<L" physical_adapter_index=0\n";
            if(!s.opened){std::wcout<<L"OpenProcess failed Win32="<<s.open_error<<L"\n";return 1;}
            if(s.budget_backend){
                print_budget(L"process local",s.local);print_budget(L"process nonlocal",s.nonlocal);
            }else std::wcout<<L"process budget unavailable adapter_status="<<s.adapter_status<<L"\n";
            if(!s.segments_available)std::wcout<<L"process segments unavailable status="<<s.segment_status<<L"\n";
            bool any=s.local.valid||s.nonlocal.valid;
            for(const auto& x:s.segments){
                std::wcout<<L"segment="<<x.id;
                if(x.valid){
                    any=true;std::wcout<<L" process_committed="<<x.committed<<L" allocations_committed="<<x.allocations_committed
                     <<L" evicted_preparation_total="<<x.evicted_preparation<<L"\n";
                }else std::wcout<<L" unavailable status="<<x.status<<L"\n";
            }
            std::wcout<<L"Process usage/commitment is attributed, not unique physical ownership.\n";
            return any?0:1;
        }
        if(mode==L"--watch"){
            if(!SetConsoleCtrlHandler(stop,TRUE))throw std::runtime_error("console handler failed");
            const auto start=std::chrono::steady_clock::now();
            bool any=false;
            for(unsigned i=0;running.load()&&(!count||i<count);++i){
                const auto s=inspect(a);
                std::wcout<<L"sample="<<i<<L" elapsed_ms="
                  <<std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count()<<L"\n";
                print_budget(L"inspector local",s.local);
                any=print_segments(s,mode)||any;
                std::wcout.flush();
                if(count&&i+1>=count)break;
                for(unsigned ms=0;running.load()&&ms<interval;ms+=100)
                    std::this_thread::sleep_for(std::chrono::milliseconds((std::min)(100u,interval-ms)));
            }
            SetConsoleCtrlHandler(stop,FALSE);return any?0:1;
        }
        const auto s=inspect(a);
        if(mode.empty()){
            print_budget(L"inspector local",s.local);print_budget(L"inspector nonlocal",s.nonlocal);
            print_segments(s,mode);return (s.local.valid||s.nonlocal.valid||s.segments_available)?0:1;
        }
        return print_segments(s,mode)?0:1;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
}
