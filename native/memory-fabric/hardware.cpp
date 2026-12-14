#include "windows-memory-telemetry.h"
#include "../docker-fabric/windows-video-scan.h"
#ifdef ROOTS_HARDWARE_CUDA_SCAN
#include "owned-cuda-video-scan.h"
#endif
#include <iostream>
#include <chrono>
#include <thread>
#include <atomic>
#include <cmath>
#include <cwctype>
using namespace roots::memory::inspection;
namespace {
std::atomic<bool> running{true};
bool json=false, raw=false;
BOOL WINAPI stop(DWORD e){if(e==CTRL_C_EVENT||e==CTRL_BREAK_EVENT){running.store(false);return TRUE;}return FALSE;}
void usage(){
    std::wcout<<L"hardware memory [--device gpuN|LUID] [--segments|--allocations|--process PID|--processes|--residency|--watch|--activity|--pressure|--physical|--topology]\n"
      L"                [--interval-ms N] [--count N] [--delta] [--json|--bytes]\n"
      L"hardware memory --list [--json]\n"
      L"hardware memory --processes [--details] [--name TEXT] [--min-mib N] [--limit N]\n"
      L"                 [--sort local|committed|dedicated|shared|pid] [--addressing] [--dma]\n"
      L"hardware memory --process PID [--addressing] [--dma] [--json]\n"
      L"hardware memory --addressing [--dma] [--device gpuN] [--json]\n"
      L"hardware memory --dma [--device gpuN] [--json]\n"
      L"hardware memory --scan-video [--pipe NAME] [--start-chunk N] [--probe-count N] [--hot]\n"
      L"  Video scan: existing opt-in Fabric publications only; offsets are publication-relative.\n"
      L"hardware memory --scan-video --cuda-test [--cuda-device N] [--probe-count N]\n"
      L"  CUDA test: initialized synthetic image in an owned allocation (optional build).\n"
      L"gpuN = DXGI high-performance order. JSON watch is one object per line; all JSON sizes are bytes.\n";
}
unsigned number(const std::wstring& t,unsigned min,unsigned max){
    if(t.empty()||t.find_first_not_of(L"0123456789")!=std::wstring::npos)throw std::invalid_argument("invalid integer");
    auto n=std::stoull(t);if(n<min||n>max)throw std::invalid_argument("integer out of range");return static_cast<unsigned>(n);
}
std::wstring quote(const std::wstring& text){
    std::wostringstream s;s<<L'"';
    for(wchar_t c:text){
        if(c==L'"'||c==L'\\')s<<L'\\'<<c;
        else if(c<32||c>126)s<<L"\\u"<<std::hex<<std::setw(4)<<std::setfill(L'0')<<static_cast<unsigned>(c)<<std::dec;
        else s<<c;
    }
    s<<L'"';return s.str();
}
std::wstring size(u64 n){
    if(raw||json)return std::to_wstring(n);
    if(n==std::numeric_limits<u64>::max())return L"UINT64_MAX";
    const wchar_t* units[]={L"B",L"KiB",L"MiB",L"GiB",L"TiB",L"PiB",L"EiB"};
    double v=double(n);unsigned i=0;
    while(v>=1024&&i<6){v/=1024;++i;}
    std::wostringstream s;s<<std::fixed<<std::setprecision(i?2:0)<<v<<L' '<<units[i];return s.str();
}
std::wstring numeric(double n){std::wostringstream s;s<<std::fixed<<std::setprecision(3)<<n;return s.str();}
std::wstring value(const counter_value& v){return v.valid?size(v.bytes):(json?L"null":L"unavailable");}
void budget_out(const budget& b){
    if(json){
        std::wcout<<L"{\"status\":"<<b.status<<L",\"usage\":"<<(b.valid?size(b.usage):L"null")
          <<L",\"budget\":"<<(b.valid?size(b.limit):L"null")
          <<L",\"reservation\":"<<(b.valid?size(b.reservation):L"null")
          <<L",\"available_for_reservation\":"<<(b.valid?size(b.available_for_reservation):L"null")<<L'}';
    }else if(!b.valid)std::wcout<<L"unavailable status="<<b.status;
    else std::wcout<<L"usage="<<size(b.usage)<<L" budget="<<size(b.limit)<<L" reservation="<<size(b.reservation)
      <<L" available_for_reservation="<<size(b.available_for_reservation);
}
void adapter_out(const adapter& a,unsigned i){
    const auto& d=a.description;
    if(json)std::wcout<<L"{\"index\":"<<i<<L",\"name\":"<<quote(d.Description)<<L",\"luid\":"<<quote(luid_string(d.AdapterLuid))
      <<L",\"vendor\":"<<d.VendorId<<L",\"device\":"<<d.DeviceId<<L",\"dedicated_video\":"<<d.DedicatedVideoMemory
      <<L",\"dedicated_system\":"<<d.DedicatedSystemMemory<<L",\"shared_system\":"<<d.SharedSystemMemory<<L'}';
    else std::wcout<<L"gpu"<<i<<L' '<<d.Description<<L" LUID="<<luid_string(d.AdapterLuid)<<L" vendor=0x"<<std::hex<<d.VendorId
      <<L" device=0x"<<d.DeviceId<<std::dec<<L" dedicated_video="<<size(d.DedicatedVideoMemory)<<L" shared_system="<<size(d.SharedSystemMemory)<<L'\n';
}
bool segments_out(const snapshot& s,const snapshot* previous=nullptr,double elapsed=0){
    bool any=false;
    if(json)std::wcout<<L",\"segment_status\":"<<s.segment_status<<L",\"segments\":[";
    else if(!s.segments_available)std::wcout<<L"VidMm segments unavailable status="<<s.segment_status<<L'\n';
    else std::wcout<<L"VidMm experimental segment statistics; not unique process ownership\n";
    bool first=true;
    for(const auto& x:s.segments){
        if(json){if(!first)std::wcout<<L',';std::wcout<<L"{\"id\":"<<x.id<<L",\"status\":"<<x.status<<L",\"valid\":"<<(x.valid?L"true":L"false");}
        else std::wcout<<L"segment="<<x.id;
        first=false;
        if(x.valid){
            any=true;
            if(json)std::wcout<<L",\"aperture\":"<<(x.aperture?L"true":L"false")<<L",\"resident\":"<<x.resident
              <<L",\"committed\":"<<x.committed<<L",\"commit_limit\":"<<x.commit_limit<<L",\"evicted_total\":"<<x.evicted_total
              <<L",\"allocations_committed\":"<<x.allocations_committed<<L",\"allocations_resident\":"<<x.allocations_resident;
            else std::wcout<<L" aperture="<<x.aperture<<L" resident="<<size(x.resident)<<L" committed="<<size(x.committed)
              <<L" commit_limit="<<size(x.commit_limit)<<L" evicted_total="<<size(x.evicted_total)
              <<L" allocations_committed="<<x.allocations_committed<<L" allocations_resident="<<x.allocations_resident;
            if(previous){
                segment_delta d;
                for(const auto& old:previous->segments)if(old.id==x.id){d=difference(old,x,elapsed);break;}
                if(json)std::wcout<<L",\"resident_delta\":"<<(d.valid?numeric(d.resident_change):L"null")
                  <<L",\"committed_delta\":"<<(d.valid?numeric(d.committed_change):L"null")
                  <<L",\"eviction_delta\":"<<(d.eviction_valid?std::to_wstring(d.eviction_bytes):L"null")
                  <<L",\"eviction_bytes_per_second\":"<<(d.eviction_valid?numeric(d.eviction_per_second):L"null");
                else if(d.valid)std::wcout<<L" resident_delta_MiB="<<numeric(d.resident_change/1048576)
                  <<L" committed_delta_MiB="<<numeric(d.committed_change/1048576)
                  <<L" eviction_MiB/s="<<(d.eviction_valid?numeric(d.eviction_per_second/1048576):L"reset/unavailable");
            }
        }else if(!json)std::wcout<<L" unavailable status="<<x.status;
        std::wcout<<(json?L"}":L"\n");
    }
    if(json)std::wcout<<L']';
    return any;
}
void attributed_out(const attributed_process& p){
    if(json){
        std::wcout<<L"{\"pid\":"<<p.pid<<L",\"name\":"<<quote(p.name);
        const wchar_t* keys[]={L"local",L"nonlocal",L"committed",L"dedicated",L"shared"};
        for(unsigned i=0;i<5;++i)std::wcout<<L",\""<<keys[i]<<L"\":"<<value(p.values[i]);
        std::wcout<<L'}';
    }else{
        std::wcout<<L"PID="<<p.pid<<L' '<<p.name;
        for(unsigned i=0;i<5;++i)std::wcout<<L" "<<process_counter_names[i]<<L"="<<value(p.values[i]);
        std::wcout<<L'\n';
    }
}
bool native_process_out(const process_snapshot& s){
    bool any=s.local.valid||s.nonlocal.valid;
    if(json){
        std::wcout<<L",\"native_process\":{\"pid\":"<<s.pid<<L",\"opened\":"<<(s.opened?L"true":L"false")
          <<L",\"limited_access\":"<<(s.limited_access?L"true":L"false")<<L",\"open_error\":"<<s.open_error
          <<L",\"full_access_error\":"<<s.full_access_error<<L",\"adapter_status\":"<<s.adapter_status
          <<L",\"segment_status\":"<<s.segment_status<<L",\"local\":";
        budget_out(s.local);std::wcout<<L",\"nonlocal\":";budget_out(s.nonlocal);std::wcout<<L",\"segments\":[";
    }else{
        std::wcout<<L"Native PID="<<s.pid<<L" opened="<<s.opened<<L" limited_access="<<s.limited_access
          <<L" full_access_error="<<s.full_access_error<<L" open_error="<<s.open_error<<L'\n';
        if(s.opened){std::wcout<<L"local ";budget_out(s.local);std::wcout<<L"\nnonlocal ";budget_out(s.nonlocal);std::wcout<<L'\n';}
    }
    bool first=true;
    for(const auto& x:s.segments){
        if(json){if(!first)std::wcout<<L',';std::wcout<<L"{\"id\":"<<x.id<<L",\"status\":"<<x.status;}
        else std::wcout<<L"segment="<<x.id;
        first=false;
        if(x.valid){
            any=true;
            if(json)std::wcout<<L",\"committed\":"<<x.committed<<L",\"allocations_committed\":"<<x.allocations_committed
              <<L",\"evicted_preparation_total\":"<<x.evicted_preparation;
            else std::wcout<<L" process_committed="<<size(x.committed)<<L" allocations_committed="<<x.allocations_committed
              <<L" evicted_preparation_total="<<size(x.evicted_preparation);
        }else if(!json)std::wcout<<L" unavailable status="<<x.status;
        std::wcout<<(json?L"}":L"\n");
    }
    if(json)std::wcout<<L"]}";
    return any;
}
struct process_filter {
    std::wstring name,sort=L"local";
    unsigned limit=0,min_mib=0;
};
void filter_inventory(attributed_inventory& p,const process_filter& f,unsigned pid){
    auto lower=[](std::wstring x){for(auto& c:x)c=static_cast<wchar_t>(std::towlower(c));return x;};
    const auto needle=lower(f.name);
    p.processes.erase(std::remove_if(p.processes.begin(),p.processes.end(),[&](const auto& row){
        return (pid&&row.pid!=pid)||(!needle.empty()&&lower(row.name).find(needle)==std::wstring::npos)||
            (f.min_mib&&(!row.values[0].valid||row.values[0].bytes<uint64_t(f.min_mib)*1048576));
    }),p.processes.end());
    const unsigned key=f.sort==L"committed"?2:f.sort==L"dedicated"?3:f.sort==L"shared"?4:0;
    std::sort(p.processes.begin(),p.processes.end(),[&](const auto& a,const auto& b){
        if(f.sort!=L"pid"){
            if(a.values[key].valid!=b.values[key].valid)return a.values[key].valid;
            if(a.values[key].valid&&a.values[key].bytes!=b.values[key].bytes)return a.values[key].bytes>b.values[key].bytes;
        }
        return a.pid<b.pid;
    });
    if(f.limit&&p.processes.size()>f.limit)p.processes.resize(f.limit);
}
bool inventory_out(const attributed_inventory& p,unsigned pid){
    bool first=true,any=false;
    if(json){
        std::wcout<<L",\"pdh_process_status\":"<<p.status<<L",\"pdh_counter_status\":[";
        for(unsigned i=0;i<5;++i)std::wcout<<(i?L",":L"")<<p.counter_status[i];
        std::wcout<<L"],\"attributed_processes\":[";
    }else{
        std::wcout<<L"PDH GPU process attribution (not unique physical residency), status="<<p.status<<L'\n';
        for(unsigned i=0;i<5;++i)if(p.counter_status[i])std::wcout<<process_counter_names[i]<<L" status="<<p.counter_status[i]<<L'\n';
    }
    for(const auto& row:p.processes){
        if(pid&&row.pid!=pid)continue;
        if(json&&!first)std::wcout<<L',';
        attributed_out(row);first=false;any=true;
    }
    if(json)std::wcout<<L']';
    else if(!any)std::wcout<<L"No matching process counter samples\n";
    return any;
}
bool physical_out(const adapter_counters& p){
    if(json)std::wcout<<L",\"pdh_adapter\":{\"status\":"<<p.status;
    else std::wcout<<L"PDH adapter-wide accounting status="<<p.status<<L'\n';
    bool any=false;
    const wchar_t* keys[]={L"dedicated",L"shared",L"committed"};
    for(unsigned i=0;i<3;++i){
        if(json)std::wcout<<L",\""<<keys[i]<<L"\":"<<value(p.values[i])<<L",\""<<keys[i]<<L"_status\":"<<p.counter_status[i];
        else std::wcout<<adapter_counter_names[i]<<L"="<<value(p.values[i])<<L" status="<<p.counter_status[i]<<L'\n';
        any=any||p.values[i].valid;
    }
    if(json)std::wcout<<L'}';
    return any;
}
bool topology_out(const pci_location& p){
    if(json){std::wcout<<L",\"pci\":{\"status\":"<<p.status<<L",\"valid\":"<<(p.valid?L"true":L"false");
      if(p.valid)std::wcout<<L",\"bus\":"<<p.bus<<L",\"device\":"<<p.device<<L",\"function\":"<<p.function;
      std::wcout<<L'}';
    }else if(p.valid)std::wcout<<L"PCI bus="<<p.bus<<L" device="<<p.device<<L" function="<<p.function<<L" (domain not queried)\n";
    else std::wcout<<L"PCI location unavailable status="<<p.status<<L'\n';
    return p.valid;
}
void begin(const adapter& a,unsigned i,const std::wstring& mode){
    if(json){std::wcout<<L"{\"schema\":2,\"mode\":"<<quote(mode)<<L",\"adapter\":";adapter_out(a,i);}
    else adapter_out(a,i);
}
void finish(){if(json)std::wcout<<L"}\n";std::wcout.flush();}
// Address metadata and authorized logical ranges are deliberately separated
// from VidMm segment accounting. No adapter address or PID implies DMA access.
void addressing_out(const adapter& a,bool dma,unsigned pid,const attributed_inventory* selected=nullptr){
    namespace video=roots::memory::video_scan;
    auto pci=locate_pci(a);
    if(json){
        std::wcout<<L",\"addressing\":{\"adapter_luid\":"<<quote(luid_string(a.description.AdapterLuid))
          <<L",\"gpu_virtual_addresses\":null,\"physical_vram_addresses\":null,\"allocation_handles\":null,"
            L"\"arbitrary_dma_read\":false,\"address_scope\":\"publication_relative\",\"adapter_attribution_of_publications\":\"unknown\"";
        if(dma)std::wcout<<L",\"dma\":{\"registered_readback\":\"owner_snapshot\",\"peer_dma_verified\":false,\"physical_dma_verified\":false}";
        std::wcout<<L"}";
    }else{
        std::wcout<<L"Addressing: adapter LUID="<<luid_string(a.description.AdapterLuid)<<L'\n'
          <<L"GPU virtual addresses=unavailable physical VRAM addresses=unavailable allocation handles=unavailable\n"
          <<L"Address spaces: local video memory; nonlocal system memory; explicitly exported publication-relative ranges\n";
        if(dma)std::wcout<<L"DMA/readback: registered owner snapshots only; peer DMA and physical DMA not verified; arbitrary DMA read=no\n";
    }
    topology_out(pci);
    bool first=true;unsigned readable=0;std::vector<std::string> endpoints;
    try{endpoints=video::existing_endpoints();}
    catch(const std::exception& e){
        if(!json)std::wcout<<L"Endpoint inventory unavailable: "<<e.what()<<L'\n';
    }
    if(json)std::wcout<<L",\"readable_publications\":[";
    else std::wcout<<L"Existing authorized publications (GPU adapter attribution unknown):\n";
    for(const auto& endpoint:endpoints){
        try{
            unsigned owner=0;auto regions=video::list(endpoint,&owner);
            if(pid&&pid!=owner)continue;
            if(selected&&!pid&&std::none_of(selected->processes.begin(),selected->processes.end(),[&](const auto& row){return row.pid==owner;}))continue;
            ++readable;
            for(const auto& r:regions){
                const std::wstring pipe(endpoint.begin(),endpoint.end()),name(r.name.begin(),r.name.end()),gen(r.gen.begin(),r.gen.end()),instance(r.instance.begin(),r.instance.end());
                if(json){
                    if(!first)std::wcout<<L',';
                    std::wcout<<L"{\"owner_pid\":"<<owner<<L",\"pipe\":"<<quote(pipe)<<L",\"name\":"<<quote(name)
                        <<L",\"instance\":"<<quote(instance)<<L",\"generation\":"<<quote(gen)
                        <<L",\"offset\":0,\"length\":"<<r.length<<L",\"segment_bytes\":"<<r.segment
                        <<L",\"last_write_offset\":"<<r.hot<<L",\"last_write_length\":"<<r.hot_length
                        <<L",\"commits\":"<<r.commits<<L",\"readback\":\"owner_snapshot\"}";
                }else std::wcout<<L"  PID="<<owner<<L" pipe="<<pipe<<L" region="<<name<<L" generation="<<gen
                    <<L" offset=0 length="<<size(r.length)<<L" segment="<<size(r.segment)
                    <<L" last_write_offset="<<r.hot<<L" last_write_length="<<r.hot_length<<L" commits="<<r.commits<<L'\n';
                first=false;
            }
        }catch(const std::exception&){}
    }
    if(json)std::wcout<<L"],\"readable_endpoints\":"<<readable;
    else if(first)std::wcout<<L"No matching readable publications. Process usage alone does not authorize readback.\n";
}
int scan_video(int argc,wchar_t** argv){
    namespace video=roots::memory::video_scan;
    video::scan_options options;options.sequential=true;
    std::vector<std::string> pipes;bool hot=false,start=false,cuda_test=false,cuda_device_set=false;unsigned cuda_device=0;
    for(int i=3;i<argc;++i){
        std::wstring arg=argv[i];
        auto next=[&](){if(++i>=argc)throw std::invalid_argument("missing video option");return std::wstring(argv[i]);};
        if(arg==L"--pipe"){
            if(!pipes.empty())throw std::invalid_argument("duplicate pipe");
            auto name=next();
            if(name.empty()||name.size()>64||name.find_first_not_of(L"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::wstring::npos)
                throw std::invalid_argument("invalid Fabric pipe name");
            pipes.emplace_back(name.begin(),name.end());
        }else if(arg==L"--cuda-test")cuda_test=true;
        else if(arg==L"--cuda-device"){cuda_device_set=true;cuda_device=number(next(),0,255);}
        else if(arg==L"--probe-count")options.max_probes=number(next(),1,256);
        else if(arg==L"--start-chunk"){options.start_chunk=number(next(),0,1000000000);start=true;}
        else if(arg==L"--hot"){options.sequential=false;hot=true;}
        else throw std::invalid_argument("unknown video scan option");
    }
    if(hot&&start)throw std::invalid_argument("--hot and --start-chunk are mutually exclusive");
    if(cuda_device_set&&!cuda_test)throw std::invalid_argument("--cuda-device requires --cuda-test");
    if(cuda_test){
        if(!pipes.empty()||start)throw std::invalid_argument("CUDA fixture does not accept --pipe or --start-chunk");
#ifdef ROOTS_HARDWARE_CUDA_SCAN
        return roots::memory::address_scan::fixture(static_cast<int>(cuda_device),options);
#else
        throw std::runtime_error("configure ROOTS_MEMORY_FABRIC_CUDA_DRIVER=ON to enable owned CUDA fixture");
#endif
    }
    if(pipes.empty())pipes=video::existing_endpoints();
    std::cout<<"video_scan source=existing_fabric_publications raw_gpu_address_access=no chunk_bytes="<<video::probe
             <<" endpoints="<<pipes.size()<<" mode="<<(hot?"hot":"sequential")<<"\n";
    if(pipes.empty()){
        std::cout<<"No existing RootsFabric endpoints found. GPU telemetry does not expose readable native addresses.\n";
        return 1;
    }
    if(!SetConsoleCtrlHandler(stop,TRUE))throw std::runtime_error("console handler failed");
    struct handler_guard{~handler_guard(){SetConsoleCtrlHandler(stop,FALSE);}} guard;
    std::atomic<bool> cancelled{false};
    // Scanner accepts stop=true, while the existing Ctrl-C handler records
    // running=false. Mirror that flag on a small bounded polling thread.
    std::atomic<bool> finished{false};
    std::thread watcher([&]{while(!finished){if(!running){cancelled=true;break;}std::this_thread::sleep_for(std::chrono::milliseconds(20));}});
    struct join_guard{std::atomic<bool>& done;std::thread& t;~join_guard(){done=true;t.join();}} join{finished,watcher};
    unsigned readable=0,total=0;
    for(const auto& pipe:pipes){
        if(cancelled)break;
        try{
            video::scan_stats stats;
            auto found=video::scan(pipe,cancelled,options,&stats);
            ++readable;total+=static_cast<unsigned>(found.size());
            std::cout<<"pipe="<<pipe<<" regions="<<stats.regions<<" logical_bytes="<<stats.logical_bytes
                     <<" probes_attempted="<<stats.probes_attempted<<" probes_read="<<stats.probes_read
                     <<" bytes_read="<<stats.bytes_read<<" read_failures="<<stats.read_failures
                     <<" changed_probes="<<stats.changed_probes<<" candidates="<<found.size()
                     <<" next_chunk="<<stats.next_chunk<<" more="<<(stats.more?"yes":"no")<<"\n";
            for(const auto& c:found){
                std::cout<<"  region="<<c.r.name<<" instance="<<c.r.instance<<" generation="<<c.r.gen
                         <<" offset="<<c.offset<<" offset_hex=0x"<<std::hex<<c.offset<<std::dec
                         <<" bytes="<<c.size<<" format="<<video::label(c.f)<<" width="<<c.w<<" height="<<c.h
                         <<" evidence="<<(c.w?"raw_layout_guess":"encoded_signature")
                         <<" score="<<std::fixed<<std::setprecision(1)<<c.score<<" confirmed_video=no\n";
            }
        }catch(const std::exception& e){std::cout<<"pipe="<<pipe<<" readable=no reason="<<e.what()<<'\n';}
        std::cout.flush();
    }
    std::cout<<"scan_complete="<<(cancelled?"no":"yes")<<" readable_endpoints="<<readable<<" candidates="<<total<<"\n";
    return readable?0:1;
}
bool self_test(){
    namespace video=roots::memory::video_scan;
    if(video::frame_size(video::format::bgra,1920,1080)!=8294400||
       video::frame_size(video::format::nv12,1280,720)!=1382400||
       video::frame_size(video::format::nv12,3,3)!=0)return false;
    std::vector<unsigned char> avc={0,0,1,0x67,1,0,0,1,0x68,1,0,0,1,0x65,1};
    auto signatures=video::encoded_signatures(avc);
    if(signatures.empty()||signatures.front().f!=video::format::h264||signatures.front().offset!=0||
       !video::encoded_signatures(std::vector<unsigned char>(4096)).empty())return false;
    attributed_inventory rows;
    attributed_process x,y,z;
    x.pid=10;x.name=L"Chrome.exe";x.values[0]={true,8*1048576};x.values[2]={true,64*1048576};
    y.pid=20;y.name=L"chrome.exe";y.values[0]={true,16*1048576};y.values[2]={true,32*1048576};
    z.pid=30;z.name=L"other.exe";z.values[0]={true,128*1048576};
    rows.processes={x,y,z};
    process_filter filter;filter.name=L"CHROME";filter.min_mib=4;filter.sort=L"committed";filter.limit=1;
    filter_inventory(rows,filter,0);
    if(rows.processes.size()!=1||rows.processes[0].pid!=10)return false;
    const std::wstring luid=L"0x00000000_0x00019c2a";
    auto id=match_process_instance(L"pid_2864_luid_"+luid+L"_phys_0",luid);
    if(!id||*id!=2864||match_process_instance(L"pid_2864_luid_"+luid+L"_phys_1",luid)
       ||match_process_instance(L"pid_2864_luid_0x00000000_0x00000000_phys_0",luid))return false;
    segment a,b;a.valid=b.valid=true;a.id=b.id=1;a.resident=100;b.resident=50;a.evicted_total=100;b.evicted_total=300;
    auto d=difference(a,b,2);if(!d.valid||!d.eviction_valid||d.resident_change!=-50||d.eviction_per_second!=100)return false;
    b.evicted_total=1;if(difference(a,b,2).eviction_valid||difference(a,b,0).valid)return false;
    return quote(L"a\"\\\n")==L"\"a\\\"\\\\\\u000a\"";
}
}
int wmain(int argc,wchar_t** argv){
    try{
        if(argc==2&&std::wstring(argv[1])==L"--self-test")return self_test()?0:1;
        if(argc==2&&(std::wstring(argv[1])==L"--help"||std::wstring(argv[1])==L"-h")){usage();return 0;}
        if(argc<2||std::wstring(argv[1])!=L"memory"){usage();return 2;}
        if(argc>=3&&std::wstring(argv[2])==L"--scan-video")return scan_video(argc,argv);
        std::wstring mode,device=L"gpu0";unsigned pid=0,interval=1000,count=0;
        process_filter filter;bool details=false,addressing=false,dma=false,filter_set=false;
        bool list=false,interval_set=false,count_set=false,device_set=false,delta=false;
        for(int i=2;i<argc;++i){
            std::wstring arg=argv[i];
            auto next=[&](){if(++i>=argc)throw std::invalid_argument("missing option value");return std::wstring(argv[i]);};
            if(arg==L"--help"||arg==L"--?"||arg==L"-?"){usage();return 0;}
            if(arg==L"--device"){if(device_set)throw std::invalid_argument("duplicate device");device_set=true;device=next();}
            else if(arg==L"--list")list=true;
            else if(arg==L"--json")json=true;
            else if(arg==L"--bytes")raw=true;
            else if(arg==L"--delta")delta=true;
            else if(arg==L"--details")details=true;
            else if(arg==L"--addressing")addressing=true;
            else if(arg==L"--dma")dma=true;
            else if(arg==L"--name"){filter.name=next();filter_set=true;}
            else if(arg==L"--limit"){filter.limit=number(next(),1,1024);filter_set=true;}
            else if(arg==L"--min-mib"){filter.min_mib=number(next(),0,1048576);filter_set=true;}
            else if(arg==L"--sort"){
                filter.sort=next();filter_set=true;
                if(filter.sort!=L"local"&&filter.sort!=L"committed"&&filter.sort!=L"dedicated"&&filter.sort!=L"shared"&&filter.sort!=L"pid")
                    throw std::invalid_argument("sort: local, committed, dedicated, shared or pid");
            }
            else if(arg==L"--interval-ms"){interval_set=true;interval=number(next(),100,60000);}
            else if(arg==L"--count"){count_set=true;count=number(next(),1,1000000);}
            else if(arg==L"--segments"||arg==L"--allocations"||arg==L"--process"||arg==L"--processes"||arg==L"--watch"||arg==L"--residency"||arg==L"--activity"||arg==L"--pressure"||arg==L"--physical"||arg==L"--topology"){
                if(!mode.empty())throw std::invalid_argument("select one inspection mode");
                mode=arg;if(arg==L"--process")pid=number(next(),1,std::numeric_limits<unsigned>::max());
            }else throw std::invalid_argument("unknown option");
        }
        const bool process_mode=mode==L"--process"||mode==L"--processes";
        if((details||filter_set)&&!process_mode)throw std::invalid_argument("process options require --processes or --process");
        if((addressing||dma)&&!process_mode&&!mode.empty())throw std::invalid_argument("addressing and DMA are standalone or process modifiers");
        const bool watch=mode==L"--watch"||mode==L"--activity";
        if((interval_set||count_set||delta)&&!watch)throw std::invalid_argument("sampling options require watch or activity");
        if(list&&(!mode.empty()||device_set||addressing||dma))throw std::invalid_argument("--list is standalone");
        const auto devices=adapters();
        if(list){
            if(json)std::wcout<<L"{\"schema\":2,\"adapters\":[";
            for(unsigned i=0;i<devices.size();++i){if(json&&i)std::wcout<<L',';adapter_out(devices[i],i);}
            if(json)std::wcout<<L"]}\n";return devices.empty()?1:0;
        }
        unsigned i=static_cast<unsigned>(devices.size());
        if(device.rfind(L"gpu",0)==0)i=number(device.substr(3),0,65535);
        else for(unsigned n=0;n<devices.size();++n)if(_wcsicmp(device.c_str(),luid_string(devices[n].description.AdapterLuid).c_str())==0){i=n;break;}
        if(i>=devices.size())throw std::invalid_argument("adapter not found; use --list");
        const auto& a=devices[i];
        if(mode==L"--process"||mode==L"--processes"){
            auto p=attributed_processes(a);filter_inventory(p,filter,pid);
            begin(a,i,mode);bool any=inventory_out(p,pid);
            if(pid)any=native_process_out(inspect_process(a,pid))||any;
            else if(details){
                if(json)std::wcout<<L",\"process_details\":[";
                bool first=true;
                for(const auto& row:p.processes){
                    if(json){if(!first)std::wcout<<L',';std::wcout<<L"{\"pid\":"<<row.pid;}
                    any=native_process_out(inspect_process(a,row.pid))||any;
                    if(json)std::wcout<<L'}';
                    first=false;
                }
                if(json)std::wcout<<L']';
            }
            if(addressing||dma)addressing_out(a,dma,pid,&p);
            finish();return any?0:1;
        }
        if(watch){
            if(!SetConsoleCtrlHandler(stop,TRUE))throw std::runtime_error("console handler failed");
            struct handler_guard{~handler_guard(){SetConsoleCtrlHandler(stop,FALSE);}} guard;
            const auto start=std::chrono::steady_clock::now();auto last=start;
            std::optional<snapshot> previous;bool any=false;
            for(unsigned n=0;running.load()&&(!count||n<count);++n){
                auto s=inspect(a);const auto now=std::chrono::steady_clock::now();
                begin(a,i,mode);
                const double elapsed=std::chrono::duration<double>(now-last).count();
                if(json)std::wcout<<L",\"sample\":"<<n<<L",\"elapsed_ms\":"<<std::chrono::duration_cast<std::chrono::milliseconds>(now-start).count()<<L",\"sample_interval_seconds\":"<<numeric(elapsed);
                else std::wcout<<L"sample="<<n<<L" elapsed_ms="<<std::chrono::duration_cast<std::chrono::milliseconds>(now-start).count()<<L'\n';
                any=segments_out(s,(delta||mode==L"--activity")&&previous?&*previous:nullptr,elapsed)||any;
                finish();previous=std::move(s);last=now;
                if(count&&n+1>=count)break;
                for(unsigned ms=0;running.load()&&ms<interval;ms+=100)
                    std::this_thread::sleep_for(std::chrono::milliseconds((std::min)(100u,interval-ms)));
            }
            return any?0:1;
        }
        if(addressing||dma){
            begin(a,i,dma?L"--dma":L"--addressing");segments_out(inspect(a));addressing_out(a,dma,0);finish();return 0;
        }
        auto s=inspect(a);begin(a,i,mode.empty()?L"summary":mode);
        bool any=segments_out(s);
        if(mode==L"--allocations"&&!json)std::wcout<<L"Aggregate counts only; individual allocation handles not enumerated.\n";
        if(mode.empty()||mode==L"--pressure"){
            if(json)std::wcout<<L",\"inspector_local\":";else std::wcout<<L"inspector local ";
            budget_out(s.local);if(json)std::wcout<<L",\"inspector_nonlocal\":";else std::wcout<<L"\ninspector nonlocal ";
            budget_out(s.nonlocal);if(!json)std::wcout<<L"\nBudgets belong to this inspector process, not global free VRAM.\n";
            any=s.local.valid||s.nonlocal.valid||any;
        }
        if(mode==L"--physical"||mode==L"--pressure")any=physical_out(attributed_adapter(a))||any;
        if(mode==L"--topology")any=topology_out(locate_pci(a))||any;
        finish();return any?0:1;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
