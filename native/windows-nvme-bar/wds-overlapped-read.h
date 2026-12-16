#pragma once
// Bounded, completion-driven Windows file reader. The caller owns the
// actual file handle (FILE_FLAG_OVERLAPPED), destination, alignment and
// lifetime. Never publish or release destination memory until run returns.
// Optional bounded ordinary-RAM staging for device destinations. No raw disk IO or DirectStorage dependency.
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <vector>
#include <utility>
#include <cstring>
#include <chrono>
#include <atomic>
#include <thread>
#include <immintrin.h>

namespace wds_nvme {
constexpr size_t MiB=1024ull*1024;
constexpr size_t max_depth=32;
constexpr size_t max_ranges=64; // historical small-batch limit/default
constexpr size_t max_stream_ranges=8192; // bounded metadata; not IO depth
constexpr size_t max_inflight=64*MiB; // historical/default budget
constexpr size_t max_model_request=64*MiB;
// Explicit opt-in budget bounded by the physical slot array and request size.
constexpr size_t max_experimental_inflight=max_depth*max_model_request;
struct settings {
    size_t depth=8;
    size_t chunk=MiB;
    size_t budget=max_inflight;
    bool stage_to_destination=false; // ordinary RAM callers may read directly
    bool streaming_copy=false; // experimental x64 non-temporal publication
    bool split_publication=false; // experimental: one separate CPU copy worker
};
inline size_t env_uint(const char * name,size_t fallback,size_t lo,size_t hi) {
    const char * p=std::getenv(name);
    if (!p || !*p) return fallback;
    size_t n=0;
    for (;*p;++p) {
        if (*p<'0'||*p>'9'||n>(hi/10+1)) return fallback;
        n=n*10+size_t(*p-'0');
        if (n>hi) return fallback;
    }
    return n>=lo?n:fallback;
}
inline settings from_environment(size_t default_depth=8) {
    return {env_uint("WDS_NVME_QUEUE_DEPTH",default_depth,1,max_depth),
        env_uint("WDS_NVME_CHUNK_KIB",1024,4,16*1024)*1024};
}
// The standalone probe and private-sector A/B baseline retain their
// historical defaults. Only packed model streaming gets tuned defaults.
// Explicit user settings take precedence; if only chunk size is set,
// derive a depth that fits the chosen in-flight safety budget. The
// stand-alone probe keeps its historical 64 MiB configuration.
inline settings model_settings(bool packed) {
    const size_t budget=env_uint("WDS_NVME_INFLIGHT_MIB",64,64,max_experimental_inflight/MiB)*MiB;
    const size_t chunk=env_uint("WDS_NVME_CHUNK_KIB",packed?8192:1024,4,max_model_request/1024)*1024;
    const size_t depth=packed?std::min(max_depth,budget/chunk):32;
    return {env_uint("WDS_NVME_QUEUE_DEPTH",depth,1,max_depth),chunk,budget,true,
        env_uint("WDS_NVME_STREAMING_COPY",0,0,1)==1};
}
inline size_t bounded_depth(size_t requested,size_t chunk,size_t needed,size_t budget=max_inflight) noexcept {
    return chunk && budget>=max_inflight && budget<=max_experimental_inflight
        ?std::min({requested,max_depth,budget/chunk,needed}):0;
}
struct stats {
    uint64_t completed=0, requests=0;
    size_t peak_pending=0, effective_depth=0, chunk_bytes=0, peak_ranges=0, peak_pending_bytes=0;
    DWORD error=ERROR_SUCCESS;
    uint64_t staged_bytes=0,streamed_bytes=0;
    size_t staging_capacity=0;
    double copy_ms=0;
    double submit_ms=0,wait_ms=0,completion_ms=0;
    uint64_t synchronous_requests=0,pending_requests=0;
    size_t peak_publishing=0;
    uint64_t worker_copies=0;
    double publication_wait_ms=0;
};
// Each entry has its own file offset and actual destination. No merged
// reads may spill over tensor boundaries or into neighboring allocations.
struct range {
    uint64_t offset;
    void * destination;
    size_t bytes;
    // Only for a caller-validated final physical sector at EOF. Requests
    // remain sector aligned; the final completion must equal this exact
    // shorter length. Zero means the entire requested range is required.
    size_t valid_bytes=0;
};
// A storage span can be joined only when BOTH addresses are adjacent
// and the caller proves the common allocation. No rounding across gaps.
inline bool adjacent(const range & a,const range & b,const void * owner_a,const void * owner_b) noexcept {
    const auto p=reinterpret_cast<uintptr_t>(a.destination);
    const auto r=reinterpret_cast<uintptr_t>(b.destination);
    return owner_a && owner_a==owner_b && p && r && a.bytes && b.bytes && !a.valid_bytes && !b.valid_bytes &&
        a.bytes<=UINT64_MAX-a.offset && a.bytes<=UINTPTR_MAX-p &&
        a.offset+a.bytes==b.offset && p+a.bytes==r &&
        b.bytes<=SIZE_MAX-a.bytes;
}
// Returns the intersection of a member range with its group's aligned
// middle. All coordinates are relative to the group start.
inline size_t covered_middle(size_t member_start,size_t member_size,size_t head,size_t middle) noexcept {
    if (!middle || member_size>SIZE_MAX-member_start || middle>SIZE_MAX-head) return 0;
    const size_t begin=std::max(member_start,head);
    const size_t end=std::min(member_start+member_size,head+middle);
    return end>begin?end-begin:0;
}
// Union two sector envelopes only if the same allocation has the same
// linear file->destination translation. Both ends have already been
// range-checked by the caller. Never union conflicting logical bytes.
inline bool merge_mapped(range & a,const range & b,const void * owner_a,const void * owner_b) noexcept {
    const auto p=reinterpret_cast<uintptr_t>(a.destination),r=reinterpret_cast<uintptr_t>(b.destination);
    if (!owner_a || owner_a!=owner_b || !p || !r || !a.bytes || !b.bytes ||
        a.valid_bytes || b.valid_bytes || b.offset<a.offset || r<p ||
        a.bytes>UINT64_MAX-a.offset || b.bytes>UINT64_MAX-b.offset ||
        a.bytes>UINTPTR_MAX-p || b.bytes>UINTPTR_MAX-r ||
        b.offset-a.offset!=r-p || b.offset-a.offset>a.bytes) return false;
    const size_t delta=size_t(b.offset-a.offset);
    if (b.bytes>SIZE_MAX-delta) return false;
    a.bytes=std::max(a.bytes,delta+b.bytes);
    return true;
}
// SSE2 is baseline on Windows x64. Use whole destination cache lines
// for non-temporal stores; small, unaligned edges retain normal memcpy.
// Return the exact byte count published by streaming stores.
inline size_t copy_completed(void * destination,const void * source,size_t bytes,bool streaming) noexcept {
    if (!bytes) return 0;
    auto * dst=static_cast<unsigned char *>(destination);
    const auto * src=static_cast<const unsigned char *>(source);
#if defined(_M_X64) || defined(__x86_64__)
    if (streaming && bytes>=256*1024) {
        constexpr size_t line=64;
        const size_t prefix=(line-reinterpret_cast<uintptr_t>(dst)%line)%line;
        if (prefix) std::memcpy(dst,src,prefix);
        dst+=prefix;src+=prefix;
        const size_t bulk=(bytes-prefix)&~(line-1);
        for (size_t i=0;i<bulk;i+=line) {
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst+i),_mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i)));
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst+i+16),_mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i+16)));
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst+i+32),_mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i+32)));
            _mm_stream_si128(reinterpret_cast<__m128i *>(dst+i+48),_mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i+48)));
        }
        _mm_sfence();
        const size_t tail=bytes-prefix-bulk;
        if (tail) std::memcpy(dst+bulk,src+bulk,tail);
        return bulk;
    }
#else
    (void)streaming;
#endif
    std::memcpy(dst,src,bytes);
    return 0;
}
// Optional exact-completion observer for direct ordinary-host reads only.
// Callbacks must not throw, modify the data, or retain queue metadata.
using completion_observer=bool (*)(void*,const unsigned char*,size_t) noexcept;
class queue {
    struct slot {
        OVERLAPPED ov{};
        HANDLE event=nullptr;
        DWORD size=0, expected=0;
        size_t region=0;
        unsigned char * destination=nullptr;
        unsigned char * staging=nullptr;
        bool active=false;
    };
    std::array<slot,max_depth> slots{};
    // Each slot has a single owner: IO thread -> publication worker -> IO
    // thread. The worker never calls ReadFile or reuses a slot. Its release
    // store follows the CPU store fence, and the IO thread acquires it.
    struct publisher {
        std::array<slot,max_depth>& slots;
        std::array<std::atomic<unsigned>,max_depth> states;
        std::atomic<bool> stopping{false};
        HANDLE work=nullptr,done=nullptr;
        std::thread thread;
        uint64_t streamed=0,staged=0,copies=0;
        double ms=0;
        explicit publisher(std::array<slot,max_depth>& s):slots(s){
            for(auto& v:states)v.store(0,std::memory_order_relaxed);
        }
        publisher(const publisher&)=delete;
        ~publisher(){join();if(work)CloseHandle(work);if(done)CloseHandle(done);}
        bool start(size_t depth,bool streaming,DWORD& error) noexcept{
            work=CreateEventW(nullptr,FALSE,FALSE,nullptr);
            if(!work){error=GetLastError();return false;}
            done=CreateEventW(nullptr,FALSE,FALSE,nullptr);
            if(!done){error=GetLastError();return false;}
            try {
                thread=std::thread([this,depth,streaming]{
                    for(;;){
                        // Observe stop before scanning: all jobs were queued
                        // before the owner's release-store of stop.
                        const bool stop=stopping.load(std::memory_order_acquire);
                        for(size_t j=0;j<depth;++j){
                            if(states[j].load(std::memory_order_acquire)!=1)continue;
                            auto& s=slots[j];
                            auto t=std::chrono::steady_clock::now();
                            streamed+=copy_completed(s.destination,s.staging,s.expected,streaming);
                            _mm_sfence(); // fence on the actual writer core
                            ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
                            staged+=s.expected;++copies;
                            states[j].store(2,std::memory_order_release);
                            SetEvent(done);
                        }
                        if(stop)return;
                        WaitForSingleObject(work,INFINITE);
                    }
                });
            }catch(...){error=ERROR_NOT_ENOUGH_MEMORY;return false;}
            return true;
        }
        void submit(size_t j) noexcept{
            states[j].store(1,std::memory_order_release);SetEvent(work);
        }
        bool busy(size_t j) const noexcept{return states[j].load(std::memory_order_acquire)!=0;}
        bool reap(size_t j) noexcept{
            if(states[j].load(std::memory_order_acquire)!=2)return false;
            states[j].store(0,std::memory_order_relaxed);return true;
        }
        void join() noexcept{
            if(thread.joinable()){stopping.store(true,std::memory_order_release);SetEvent(work);thread.join();}
        }
        void account(stats& out) noexcept{
            join();out.streamed_bytes+=streamed;out.staged_bytes+=staged;
            out.completed+=staged;out.copy_ms+=ms;out.worker_copies+=copies;
            streamed=staged=copies=0;ms=0;
        }
    };
    void * scratch=nullptr;
    size_t scratch_size=0;
    uint64_t scratch_allocations_=0;
    // Use normal pageable system RAM (the Windows I/O manager pins pages
    // for each unbuffered request). Do not pass a VkDeviceMemory mapping
    // to ReadFile: successful completion did not guarantee its contents.
    unsigned char * prepare_staging(size_t bytes,size_t alignment) noexcept {
        if (bytes>SIZE_MAX-(alignment-1)) return nullptr;
        const size_t required=bytes+alignment-1;
        if (scratch_size<required) {
            if (scratch) VirtualFree(scratch,0,MEM_RELEASE);
            scratch=VirtualAlloc(nullptr,required,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
            scratch_size=scratch?required:0;
            if(scratch)++scratch_allocations_;
        }
        if (!scratch) return nullptr;
        const auto addr=reinterpret_cast<uintptr_t>(scratch);
        return static_cast<unsigned char *>(scratch)+(alignment-addr%alignment)%alignment;
    }
    // A ReadFile failure can leave other operations outstanding. Cancel
    // and join EVERY issued operation before returning, including on EOF.
    void drain(HANDLE file) noexcept {
        for (auto & s:slots) if (s.active) (void)CancelIoEx(file,&s.ov);
        for (auto & s:slots) if (s.active) {
            DWORD got=0;
            (void)GetOverlappedResult(file,&s.ov,&got,TRUE);
            s.active=false;
        }
    }
public:
    queue()=default;
    uint64_t staging_allocations() const noexcept{return scratch_allocations_;}
    size_t retained_staging_bytes() const noexcept{return scratch_size;}
    // Only valid between completed runs, when the caller owns the queue.
    void trim_staging() noexcept {if(scratch)VirtualFree(scratch,0,MEM_RELEASE);scratch=nullptr;scratch_size=0;}
    queue(const queue &)=delete;
    queue & operator=(const queue &)=delete;
    ~queue() {
        // run() drains before every return; only event handles remain.
        for (auto & s:slots) if (s.event) CloseHandle(s.event);
        if (scratch) VirtualFree(scratch,0,MEM_RELEASE);
    }
    bool prepare(size_t depth,DWORD & error) noexcept {
        if (!depth || depth>max_depth) { error=ERROR_INVALID_PARAMETER; return false; }
        for (size_t i=0;i<depth;++i) if (!slots[i].event) {
            slots[i].event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
            if (!slots[i].event) { error=GetLastError(); return false; }
        }
        return true;
    }
    bool run_many(HANDLE file,const range * regions,size_t count,
                  size_t alignment,settings cfg,stats & out,completion_observer observer=nullptr,void* user=nullptr) noexcept {
        out={};
        if (!count) return true;
        if (!regions || count>max_stream_ranges || !file || file==INVALID_HANDLE_VALUE ||
            !alignment || alignment>16*MiB || !cfg.depth || cfg.depth>max_depth ||
            !cfg.chunk || cfg.chunk>max_model_request || cfg.budget<max_inflight ||
            cfg.budget>max_experimental_inflight || cfg.chunk>cfg.budget || (observer&&cfg.stage_to_destination)) {
            out.error=ERROR_INVALID_PARAMETER; return false;
        }
        const size_t chunk=std::max(alignment,(cfg.chunk/alignment)*alignment);
        uint64_t expected=0;
        size_t needed=0, largest_request=0;
        // Validate all destination intervals before submitting any IO.
        // O(n log n) instead of comparing every pair for a model-sized
        // plan. Allocate bookkeeping before issuing requests.
        std::vector<std::pair<uintptr_t,uintptr_t>> intervals;
        std::vector<size_t> outstanding;
        try {
            intervals.reserve(count);
            outstanding.resize(count);
        } catch (...) {
            out.error=ERROR_NOT_ENOUGH_MEMORY; return false;
        }
        for (size_t i=0;i<count;++i) {
            const auto & r=regions[i];
            const uintptr_t ptr=reinterpret_cast<uintptr_t>(r.destination);
            const size_t valid=r.valid_bytes?r.valid_bytes:r.bytes;
            if (!ptr || !r.bytes || valid>r.bytes ||
                (r.valid_bytes && (alignment==1 || r.bytes-valid>=alignment)) ||
                r.offset>uint64_t(INT64_MAX) ||
                r.bytes>uint64_t(INT64_MAX)-r.offset || r.bytes>UINTPTR_MAX-ptr ||
                r.bytes%alignment || r.offset%alignment || (!cfg.stage_to_destination && ptr%alignment) ||
                valid>UINT64_MAX-expected) {
                out.error=ERROR_INVALID_PARAMETER; return false;
            }
            // Source bytes may be shared; submitted destinations cannot overlap.
            intervals.emplace_back(ptr,ptr+r.bytes);
            expected+=valid;
            largest_request=std::max(largest_request,std::min(chunk,r.bytes));
            needed=std::min(max_depth,needed+std::min(max_depth,(r.bytes-1)/chunk+1));
        }
        std::sort(intervals.begin(),intervals.end());
        for (size_t i=1;i<intervals.size();++i) if (intervals[i].first<intervals[i-1].second) {
            out.error=ERROR_INVALID_PARAMETER; return false;
        }
        const size_t depth=bounded_depth(cfg.depth,chunk,needed,cfg.budget);
        out.effective_depth=depth; out.chunk_bytes=chunk;
        if (!prepare(depth,out.error)) return false;
        if (cfg.stage_to_destination) {
            // Keep configured chunk/depth telemetry unchanged, but do not
            // reserve a full chunk for a smaller request (including EOF).
            const size_t capacity=depth*largest_request;
            auto * base=prepare_staging(capacity,alignment);
            if (!base) { out.error=ERROR_NOT_ENOUGH_MEMORY; return false; }
            out.staging_capacity=capacity;
            for (size_t i=0;i<depth;++i) slots[i].staging=base+i*largest_request;
        }
        const bool split=cfg.stage_to_destination&&cfg.split_publication;
        publisher worker(slots);
        if(split&&!worker.start(depth,cfg.streaming_copy,out.error))return false;
        size_t next=0, within=0, pending=0, active_regions=0, pending_bytes=0,publishing=0;
        auto finish=[&](slot & s)->bool {
            DWORD got=0;
            const auto completed_start=std::chrono::steady_clock::now();
            const BOOL ok=GetOverlappedResult(file,&s.ov,&got,TRUE);
            const DWORD completion_error=ok?ERROR_SUCCESS:GetLastError();
            out.completion_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-completed_start).count();
            s.active=false; --pending; pending_bytes-=s.size;
            if (--outstanding[s.region]==0) --active_regions;
            if (!ok) { out.error=completion_error; return false; }
            if (got!=s.expected) { out.error=ERROR_HANDLE_EOF; return false; }
            if(split){
                ++publishing;out.peak_publishing=std::max(out.peak_publishing,publishing);
                worker.submit(static_cast<size_t>(&s-slots.data()));return true;
            }
            if (cfg.stage_to_destination) {
                // Only copy bytes from a completed request with an exact
                // length. The slot is not resubmitted until this copy ends.
                const auto start=std::chrono::steady_clock::now();
                out.streamed_bytes+=copy_completed(s.destination,s.staging,got,cfg.streaming_copy);
                out.copy_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                out.staged_bytes+=got;
            }
            out.completed+=got;
            if(observer&&!observer(user,s.destination,got)){out.error=ERROR_INVALID_DATA;return false;}
            return true;
        };
        auto abort=[&]()->bool { drain(file); if(split)worker.account(out); if (cfg.stage_to_destination) _mm_sfence(); return false; };
        while (next<count || pending || publishing) {
            if(split)for(size_t j=0;j<depth;++j)if(worker.reap(j))--publishing;
            for (size_t i=0;i<depth && next<count;++i) {
                auto & s=slots[i];
                if (s.active || (split&&worker.busy(i))) continue;
                while (!s.active && !(split&&worker.busy(i)) && next<count) {
                    if (!ResetEvent(s.event)) { out.error=GetLastError(); return abort(); }
                    const auto & r=regions[next];
                    s.ov={}; s.ov.hEvent=s.event;
                    const uint64_t pos=r.offset+within;
                    s.ov.Offset=DWORD(pos); s.ov.OffsetHigh=DWORD(pos>>32);
                    s.size=DWORD(std::min(chunk,r.bytes-within));
                    s.expected=s.size;
                    if (r.valid_bytes && within+s.size==r.bytes)
                        s.expected-=DWORD(r.bytes-r.valid_bytes);
                    s.region=next;
                    if (s.size>cfg.budget-pending_bytes) { out.error=ERROR_INVALID_PARAMETER;return abort(); }
                    s.destination=static_cast<unsigned char *>(r.destination)+within;
                    void * target=cfg.stage_to_destination?s.staging:s.destination;
                    const auto submit_start=std::chrono::steady_clock::now();
                    const BOOL ok=ReadFile(file,target,s.size,nullptr,&s.ov);
                    const DWORD err=ok?ERROR_SUCCESS:GetLastError();
                    out.submit_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-submit_start).count();
                    if (!ok) {
                        if (err!=ERROR_IO_PENDING) { out.error=err; return abort(); }
                    }
                    s.active=true; ++pending; ++out.requests; pending_bytes+=s.size;
                    if (outstanding[s.region]++==0) ++active_regions;
                    within+=s.size;
                    if (within==r.bytes) { ++next; within=0; }
                    if (ok) {
                        ++out.synchronous_requests;
                        if (!finish(s)) return abort();
                    } else {
                        ++out.pending_requests;
                        out.peak_pending=std::max(out.peak_pending,pending);
                        out.peak_pending_bytes=std::max(out.peak_pending_bytes,pending_bytes);
                        out.peak_ranges=std::max(out.peak_ranges,active_regions);
                    }
                }
            }
            if (!pending&&!publishing) continue;
            std::array<HANDLE,max_depth+1> events{};
            std::array<size_t,max_depth> index{};
            DWORD ready=0;
            for (size_t i=0;i<depth;++i) if (slots[i].active) {
                events[ready]=slots[i].event; index[ready]=i; ++ready;
            }
            const DWORD io_events=ready;
            if(split&&publishing)events[ready++]=worker.done;
            const auto wait_start=std::chrono::steady_clock::now();
            const DWORD waited=WaitForMultipleObjects(ready,events.data(),FALSE,INFINITE);
            const DWORD wait_error=waited==WAIT_FAILED?GetLastError():ERROR_GEN_FAILURE;
            const auto waited_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wait_start).count();
            out.wait_ms+=waited_ms;
            if(waited-WAIT_OBJECT_0==io_events&&io_events<ready)out.publication_wait_ms+=waited_ms;
            if (waited-WAIT_OBJECT_0>=ready) {
                out.error=wait_error;
                return abort();
            }
            if(waited-WAIT_OBJECT_0<io_events){if (!finish(slots[index[waited-WAIT_OBJECT_0]])) return abort();}
            // A publication event only wakes the owner; reap at loop top.
        }
        if(split)worker.account(out);
        // Publish all CPU stores to write-combined mappings before return.
        if (cfg.stage_to_destination) _mm_sfence();
        if (out.completed!=expected) { out.error=ERROR_HANDLE_EOF; return false; }
        return true;
    }
    bool run(HANDLE file,uint64_t offset,void * destination,size_t bytes,
             size_t alignment,settings cfg,stats & out) noexcept {
        const range r{offset,destination,bytes};
        return run_many(file,&r,bytes?1:0,alignment,cfg,out);
    }
};
}
