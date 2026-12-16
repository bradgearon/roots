#pragma once
// Read-only Windows GPU diagnostics. No allocation, eviction or DMA authority.
#if !defined(_WIN32)
#error Windows GPU inspection requires Windows
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#if defined(ROOTS_MEMORY_INSPECTOR_DISABLE_KMT)
#define ROOTS_MEMORY_INSPECTOR_KMT 0
#elif __has_include(<d3dkmthk.h>)
#include <d3dkmthk.h>
#define ROOTS_MEMORY_INSPECTOR_KMT 1
#else
#define ROOTS_MEMORY_INSPECTOR_KMT 0
#endif
namespace roots::memory::inspection {
using Microsoft::WRL::ComPtr;
using u64 = std::uint64_t;
struct adapter {
    DXGI_ADAPTER_DESC1 description{};
    ComPtr<IDXGIAdapter1> native;
};
struct budget {
    bool valid=false;
    long status=0;
    u64 usage=0, limit=0, reservation=0, available_for_reservation=0;
};
struct segment {
    unsigned id=0;
    bool valid=false, aperture=false;
    long status=0;
    u64 committed=0, resident=0, commit_limit=0, evicted_total=0;
    u64 allocations_committed=0, allocations_resident=0;
};
struct process_segment {
    unsigned id=0;
    bool valid=false;
    long status=0;
    u64 committed=0, allocations_committed=0, evicted_preparation=0;
};
struct snapshot {
    bool segments_available=false;
    long segment_status=0;
    budget local, nonlocal; // current inspector process only
    std::vector<segment> segments;
};
struct process_snapshot {
    unsigned pid=0;
    bool opened=false, budget_backend=false, segments_available=false;
    unsigned open_error=0, full_access_error=0;
    bool limited_access=false;
    long segment_status=0, adapter_status=0;
    budget local, nonlocal;
    std::vector<process_segment> segments;
};
inline std::wstring luid_string(LUID id) {
    std::wostringstream s;
    s<<L"0x"<<std::hex<<std::setfill(L'0')<<std::setw(8)
     <<static_cast<unsigned>(id.HighPart)<<L"_0x"<<std::setw(8)<<id.LowPart;
    return s.str();
}
inline std::vector<adapter> adapters() {
    ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))))
        throw std::runtime_error("DXGI 1.6 factory unavailable");
    std::vector<adapter> result;
    for(UINT i=0;;++i) {
        adapter a;
        const auto hr=factory->EnumAdapterByGpuPreference(i,DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            IID_PPV_ARGS(a.native.GetAddressOf()));
        if(hr==DXGI_ERROR_NOT_FOUND) break;
        if(FAILED(hr)||FAILED(a.native->GetDesc1(&a.description)))
            throw std::runtime_error("DXGI adapter enumeration failed");
        if(!(a.description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) result.push_back(a);
    }
    return result;
}
inline budget current_budget(const adapter& a, DXGI_MEMORY_SEGMENT_GROUP group) {
    budget result;
    ComPtr<IDXGIAdapter3> a3;
    auto hr=a.native.As(&a3);
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if(SUCCEEDED(hr)) hr=a3->QueryVideoMemoryInfo(0,group,&info);
    result.status=hr;
    if(SUCCEEDED(hr)) {
        result.valid=true;result.usage=info.CurrentUsage;result.limit=info.Budget;
        result.reservation=info.CurrentReservation;
        result.available_for_reservation=info.AvailableForReservation;
    }
    return result;
}
#if ROOTS_MEMORY_INSPECTOR_KMT
// These statistics are reserved for system use by Microsoft. Isolate the
// SDK ABI here; dynamic resolution and NTSTATUS checks, no guessed layouts.
class kmt_backend {
    HMODULE module_=LoadLibraryExW(L"gdi32.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
public:
    using statistics_fn=NTSTATUS (APIENTRY*)(D3DKMT_QUERYSTATISTICS*);
    using open_fn=NTSTATUS (APIENTRY*)(D3DKMT_OPENADAPTERFROMLUID*);
    using close_fn=NTSTATUS (APIENTRY*)(const D3DKMT_CLOSEADAPTER*);
    using budget_fn=NTSTATUS (APIENTRY*)(D3DKMT_QUERYVIDEOMEMORYINFO*);
    template<class T> T load(const char* name) const {
        return module_?reinterpret_cast<T>(GetProcAddress(module_,name)):nullptr;
    }
    statistics_fn statistics=load<statistics_fn>("D3DKMTQueryStatistics");
    open_fn open=load<open_fn>("D3DKMTOpenAdapterFromLuid");
    close_fn close=load<close_fn>("D3DKMTCloseAdapter");
    budget_fn video_budget=load<budget_fn>("D3DKMTQueryVideoMemoryInfo");
    kmt_backend()=default;
    kmt_backend(const kmt_backend&)=delete;
    kmt_backend& operator=(const kmt_backend&)=delete;
    ~kmt_backend(){if(module_)FreeLibrary(module_);}
    bool segment_count(LUID id, unsigned& count, long& status) const {
        if(!statistics) {status=ERROR_PROC_NOT_FOUND;return false;}
        D3DKMT_QUERYSTATISTICS q{};
        q.Type=D3DKMT_QUERYSTATISTICS_ADAPTER;q.AdapterLuid=id;
        status=statistics(&q);
        if(status<0)return false;
        count=q.QueryResult.AdapterInformation.NbSegments;
        if(count>4096){status=ERROR_INVALID_DATA;return false;}
        return true;
    }
    budget query_budget(HANDLE process,D3DKMT_HANDLE handle,D3DKMT_MEMORY_SEGMENT_GROUP group) const {
        budget b;
        D3DKMT_QUERYVIDEOMEMORYINFO q{};
        q.hProcess=process;q.hAdapter=handle;q.MemorySegmentGroup=group;
        q.PhysicalAdapterIndex=0;
        b.status=video_budget(&q);
        if(b.status>=0){
            b.valid=true;b.usage=q.CurrentUsage;b.limit=q.Budget;
            b.reservation=q.CurrentReservation;b.available_for_reservation=q.AvailableForReservation;
        }
        return b;
    }
};
#endif
inline snapshot inspect(const adapter& a) {
    snapshot s;
    s.local=current_budget(a,DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
    s.nonlocal=current_budget(a,DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
#if ROOTS_MEMORY_INSPECTOR_KMT
    kmt_backend k; unsigned count=0;
    s.segments_available=k.segment_count(a.description.AdapterLuid,count,s.segment_status);
    if(s.segments_available) for(unsigned i=0;i<count;++i) {
        segment row;row.id=i;
        D3DKMT_QUERYSTATISTICS q{};
        q.Type=D3DKMT_QUERYSTATISTICS_SEGMENT;q.AdapterLuid=a.description.AdapterLuid;
        q.QuerySegment.SegmentId=i;
        row.status=k.statistics(&q);
        if(row.status>=0) {
            const auto& x=q.QueryResult.SegmentInformation;
            row.valid=true;row.aperture=x.Aperture!=0;
            row.committed=x.BytesCommitted;row.resident=x.BytesResident;
            row.commit_limit=x.CommitLimit;row.evicted_total=x.Memory.TotalBytesEvicted;
            row.allocations_committed=x.Memory.AllocsCommitted;
            row.allocations_resident=x.Memory.AllocsResident;
        }
        s.segments.push_back(row);
    }
#else
    s.segment_status=ERROR_NOT_SUPPORTED;
#endif
    return s;
}
inline process_snapshot inspect_process(const adapter& a,unsigned pid) {
    process_snapshot s;s.pid=pid;
    struct process_handle{HANDLE h;~process_handle(){if(h)CloseHandle(h);}};
    process_handle p{OpenProcess(PROCESS_QUERY_INFORMATION,FALSE,pid)};
    if(!p.h){
        s.full_access_error=GetLastError();
        p.h=OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION,FALSE,pid);
        if(!p.h){s.open_error=GetLastError();return s;}
        s.limited_access=true;
    }
    s.opened=true;
#if ROOTS_MEMORY_INSPECTOR_KMT
    kmt_backend k;
    if(k.open&&k.close&&k.video_budget) {
        D3DKMT_OPENADAPTERFROMLUID o{};o.AdapterLuid=a.description.AdapterLuid;
        s.adapter_status=k.open(&o);
        if(s.adapter_status>=0) {
            struct adapter_guard {
                kmt_backend::close_fn fn;D3DKMT_HANDLE handle;
                ~adapter_guard(){D3DKMT_CLOSEADAPTER c{};c.hAdapter=handle;fn(&c);}
            } guard{k.close,o.hAdapter};
            s.budget_backend=true;
            s.local=k.query_budget(p.h,o.hAdapter,D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL);
            s.nonlocal=k.query_budget(p.h,o.hAdapter,D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL);
        }
    }
    unsigned count=0;
    s.segments_available=k.segment_count(a.description.AdapterLuid,count,s.segment_status);
    if(s.segments_available)for(unsigned i=0;i<count;++i){
        process_segment row;row.id=i;
        D3DKMT_QUERYSTATISTICS q{};
        q.Type=D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT;
        q.AdapterLuid=a.description.AdapterLuid;q.hProcess=p.h;
        q.QueryProcessSegment.SegmentId=i;row.status=k.statistics(&q);
        if(row.status>=0){
            const auto& x=q.QueryResult.ProcessSegmentInformation;
            row.valid=true;row.committed=x.BytesCommitted;
            row.allocations_committed=x.VideoMemory.AllocsCommitted;
            row.evicted_preparation=x.VideoMemory.TotalBytesEvictedDueToPreparation;
        }
        s.segments.push_back(row);
    }
#else
    (void)a;s.segment_status=ERROR_NOT_SUPPORTED;
#endif
    return s;
}
} // namespace roots::memory::inspection
