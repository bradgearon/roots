#pragma once
#include "windows-memory-inspector.h"
#include <cstddef>
#include <pdh.h>
#include <pdhmsg.h>
#include <tlhelp32.h>
#include <map>
#include <array>
#include <optional>
#include <algorithm>
#include <cwchar>
#include <limits>
#include <chrono>
namespace roots::memory::inspection {
struct counter_value {
    bool valid=false;
    u64 bytes=0;
};
struct attributed_process {
    unsigned pid=0;
    std::wstring name;
    std::array<counter_value,5> values{};
};
struct attributed_inventory {
    long status=0;
    std::array<long,5> counter_status{};
    std::vector<attributed_process> processes;
};
struct adapter_counters {
    long status=0;
    std::array<long,3> counter_status{};
    std::array<counter_value,3> values{};
};
inline constexpr const wchar_t* process_counter_names[]={
    L"Local Usage",L"Non Local Usage",L"Total Committed",L"Dedicated Usage",L"Shared Usage"};
inline constexpr const wchar_t* adapter_counter_names[]={
    L"Dedicated Usage",L"Shared Usage",L"Total Committed"};
inline std::optional<unsigned> match_process_instance(const std::wstring& name,const std::wstring& luid){
    const auto end=name.find(L"_luid_");
    if(name.rfind(L"pid_",0)!=0||end==std::wstring::npos||end<=4)return {};
    const auto digits=name.substr(4,end-4);
    if(digits.find_first_not_of(L"0123456789")!=std::wstring::npos||digits.size()>10)return {};
    if(_wcsicmp(name.substr(end+6).c_str(),(luid+L"_phys_0").c_str())!=0)return {};
    const auto n=std::stoull(digits);
    if(n>std::numeric_limits<unsigned>::max())return {};
    return static_cast<unsigned>(n);
}
inline std::map<unsigned,std::wstring> process_names(){
    std::map<unsigned,std::wstring> names;
    HANDLE handle=CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS,0);
    if(handle==INVALID_HANDLE_VALUE)return names;
    struct guard{HANDLE h;~guard(){CloseHandle(h);}} close{handle};
    PROCESSENTRY32W e{};e.dwSize=sizeof(e);
    if(Process32FirstW(handle,&e))do{names[e.th32ProcessID]=e.szExeFile;}while(Process32NextW(handle,&e));
    return names;
}
class pdh_query {
    PDH_HQUERY query_=nullptr;
public:
    long status=PdhOpenQueryW(nullptr,0,&query_);
    pdh_query()=default;
    pdh_query(const pdh_query&)=delete;
    ~pdh_query(){if(query_)PdhCloseQuery(query_);}
    long add(const std::wstring& path,PDH_HCOUNTER& counter){
        return status?status:PdhAddEnglishCounterW(query_,path.c_str(),0,&counter);
    }
    long collect(){return status?status:PdhCollectQueryData(query_);}
    template<class F> static long read(PDH_HCOUNTER c,F&& callback){
        DWORD bytes=0,count=0;
        constexpr DWORD format=PDH_FMT_LARGE|PDH_FMT_NOSCALE|PDH_FMT_NOCAP100;
        auto rc=PdhGetFormattedCounterArrayW(c,format,&bytes,&count,nullptr);
        if(rc!=PDH_MORE_DATA)return rc;
        for(unsigned retry=0;retry<3;++retry){
            if(bytes>64u*1024u*1024u)return PDH_MEMORY_ALLOCATION_FAILURE;
            std::vector<std::max_align_t> storage((bytes+sizeof(std::max_align_t)-1)/sizeof(std::max_align_t));
            auto* items=reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(storage.data());
            rc=PdhGetFormattedCounterArrayW(c,format,&bytes,&count,items);
            if(rc==PDH_MORE_DATA)continue;
            if(rc)return rc;
            for(DWORD i=0;i<count;++i){
                const auto& v=items[i].FmtValue;
                if(items[i].szName&&(v.CStatus==PDH_CSTATUS_VALID_DATA||v.CStatus==PDH_CSTATUS_NEW_DATA)&&v.largeValue>=0)
                    callback(std::wstring(items[i].szName),static_cast<u64>(v.largeValue));
            }
            return 0;
        }
        return rc;
    }
};
inline attributed_inventory attributed_processes(const adapter& a){
    attributed_inventory result;
    pdh_query q;
    std::array<PDH_HCOUNTER,5> counters{};
    for(unsigned i=0;i<counters.size();++i)
        result.counter_status[i]=q.add(std::wstring(L"\\GPU Process Memory(*)\\")+process_counter_names[i],counters[i]);
    result.status=q.collect();
    if(result.status)return result;
    std::map<unsigned,attributed_process> rows;
    const auto luid=luid_string(a.description.AdapterLuid);
    const auto names=process_names();
    for(unsigned i=0;i<counters.size();++i){
        if(result.counter_status[i])continue;
        result.counter_status[i]=pdh_query::read(counters[i],[&](const std::wstring& instance,u64 bytes){
            auto pid=match_process_instance(instance,luid);
            if(!pid)return;
            auto& row=rows[*pid];row.pid=*pid;
            // Exact LUID and phys_0. Do not add duplicate instances.
            row.values[i]={true,bytes};
        });
    }
    for(auto& entry:rows){
        auto& row=entry.second;
        auto name=names.find(row.pid);if(name!=names.end())row.name=name->second;
        result.processes.push_back(std::move(row));
    }
    std::sort(result.processes.begin(),result.processes.end(),[](const auto& a,const auto& b){
        if(a.values[0].valid!=b.values[0].valid)return a.values[0].valid;
        if(a.values[0].bytes!=b.values[0].bytes)return a.values[0].bytes>b.values[0].bytes;
        return a.pid<b.pid;
    });
    return result;
}
inline adapter_counters attributed_adapter(const adapter& a){
    adapter_counters result;
    pdh_query q;std::array<PDH_HCOUNTER,3> counters{};
    const auto expected=L"luid_"+luid_string(a.description.AdapterLuid)+L"_phys_0";
    for(unsigned i=0;i<counters.size();++i)
        result.counter_status[i]=q.add(std::wstring(L"\\GPU Adapter Memory(*)\\")+adapter_counter_names[i],counters[i]);
    result.status=q.collect();if(result.status)return result;
    for(unsigned i=0;i<counters.size();++i)if(!result.counter_status[i]){
        result.counter_status[i]=pdh_query::read(counters[i],[&](const std::wstring& name,u64 bytes){
            if(_wcsicmp(name.c_str(),expected.c_str())==0)result.values[i]={true,bytes};
        });
    }
    return result;
}
struct pci_location {
    bool valid=false;
    long status=ERROR_NOT_SUPPORTED;
    unsigned bus=0,device=0,function=0;
};
inline pci_location locate_pci(const adapter& a){
    pci_location r;
#if ROOTS_MEMORY_INSPECTOR_KMT
    kmt_backend k;
    using query_fn=NTSTATUS (APIENTRY*)(D3DKMT_QUERYADAPTERINFO*);
    auto query=k.load<query_fn>("D3DKMTQueryAdapterInfo");
    if(!k.open||!k.close||!query){r.status=ERROR_PROC_NOT_FOUND;return r;}
    D3DKMT_OPENADAPTERFROMLUID o{};o.AdapterLuid=a.description.AdapterLuid;
    r.status=k.open(&o);if(r.status<0)return r;
    struct guard{ kmt_backend::close_fn fn; D3DKMT_HANDLE h;
      ~guard(){D3DKMT_CLOSEADAPTER c{};c.hAdapter=h;fn(&c);} } close{k.close,o.hAdapter};
    D3DKMT_ADAPTERADDRESS address{};
    D3DKMT_QUERYADAPTERINFO q{};q.hAdapter=o.hAdapter;q.Type=KMTQAITYPE_ADAPTERADDRESS;
    q.pPrivateDriverData=&address;q.PrivateDriverDataSize=sizeof(address);
    r.status=query(&q);
    if(r.status>=0){r.valid=true;r.bus=address.BusNumber;r.device=address.DeviceNumber;r.function=address.FunctionNumber;}
#else
    (void)a;
#endif
    return r;
}
// Derived values never interpret a counter reset/wrap as traffic.
struct segment_delta {
    bool valid=false, eviction_valid=false;
    double resident_change=0, committed_change=0, eviction_per_second=0;
    u64 eviction_bytes=0;
};
inline segment_delta difference(const segment& before,const segment& after,double seconds){
    segment_delta d;
    if(!before.valid||!after.valid||before.id!=after.id||before.aperture!=after.aperture||seconds<=0)return d;
    d.valid=true;d.resident_change=double(after.resident)-double(before.resident);
    d.committed_change=double(after.committed)-double(before.committed);
    if(after.evicted_total>=before.evicted_total){
        d.eviction_valid=true;d.eviction_bytes=after.evicted_total-before.evicted_total;
        d.eviction_per_second=double(d.eviction_bytes)/seconds;
    }
    return d;
}
}
