#pragma once
// Optional Windows x64 local file ingress; not direct peer DMA.
#ifndef _WIN32
#error "Windows file ingress requires Windows"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "async-fabric.h"
#include "../windows-nvme-bar/wds-overlapped-read.h"
namespace roots::memory {
struct file_ingress_result {address location;bytes unbuffered=0,buffered=0;bytes requests=0;double copy_ms=0;double allocation_ms=0,ingress_ms=0;bytes staging_capacity=0;std::size_t peak_pending=0;bytes streamed_bytes=0,staging_allocations=0,retained_staging_bytes=0;double submit_ms=0,wait_ms=0,completion_ms=0;bytes synchronous_requests=0,pending_requests=0;std::size_t peak_publishing=0;bytes worker_copies=0;double publication_wait_ms=0;};
// One explicitly owned ring, reused across imports.
class windows_ingress_context {
public:
    std::mutex mutex;
    wds_nvme::queue queue;
    void trim(){std::lock_guard<std::mutex> lock(mutex);queue.trim_staging();}
};
using ingress_initializer=std::function<void(allocation&,bytes,bytes)>;
namespace file_detail {
struct handle{HANDLE value=INVALID_HANDLE_VALUE;~handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}};
}
// Trusted local paths only. Read-only regular files; write sharing denied.
// Open once, reopen same file for unbuffered operations. A separate
// buffered tail never spills beyond the object. No direct ReadFile into VRAM.
inline file_ingress_result load_windows_file(fabric& f,const std::string& hw,const std::filesystem::path& path,
    wds_nvme::settings cfg={4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,false},
    windows_ingress_context* context=nullptr,const ingress_initializer& initialize={}) {
    if(!std::filesystem::is_regular_file(path))throw std::invalid_argument("not a regular file");
    file_detail::handle normal;
    normal.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
    if(normal.value==INVALID_HANDLE_VALUE||GetFileType(normal.value)!=FILE_TYPE_DISK)throw std::runtime_error("open file");
    LARGE_INTEGER size{};if(!GetFileSizeEx(normal.value,&size)||size.QuadPart<=0)throw std::runtime_error("file size");
    const bytes n=static_cast<bytes>(size.QuadPart);
    file_detail::handle raw;
    raw.value=ReOpenFile(normal.value,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING);
    FILE_STORAGE_INFO storage{};FILE_ALIGNMENT_INFO alignment{};
    std::size_t sector=0;
    if(raw.value!=INVALID_HANDLE_VALUE &&
       GetFileInformationByHandleEx(normal.value,FileStorageInfo,&storage,sizeof(storage)) &&
       GetFileInformationByHandleEx(raw.value,FileAlignmentInfo,&alignment,sizeof(alignment))){
        sector=std::max({std::size_t(storage.LogicalBytesPerSector),std::size_t(storage.PhysicalBytesPerSectorForPerformance),
                         std::size_t(storage.PhysicalBytesPerSectorForAtomicity),std::size_t(alignment.AlignmentRequirement)+1});
        if(!sector||sector>16*wds_nvme::MiB||(sector&(sector-1)))sector=0;
    }
    cfg.stage_to_destination=true;
    windows_ingress_context temporary;
    auto& state=context?*context:temporary;
    std::lock_guard<std::mutex> ring_lock(state.mutex);
    const auto ring_before=state.queue.staging_allocations();
    const auto allocation_start=std::chrono::steady_clock::now();
    auto a=f.allocate(hw,n);file_ingress_result result{a};
    result.allocation_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-allocation_start).count();
    try {
        if(initialize)f.with_allocation(a,n,initialize);
        const auto ingress_start=std::chrono::steady_clock::now();
        f.with_allocation(a,n,[&](allocation& dest,bytes offset,bytes length){
            // A logical object can span many independently mapped allocations.
            // Collect the spans before issuing any I/O and keep the fabric
            // lock until all requests have completed and stores are fenced.
            std::vector<wds_nvme::range> direct_ranges,buffered_ranges;
            struct fence {allocation& a;~fence(){a.finish_mapped_write();}} publish{dest};
            bytes at=0;
            dest.visit_spans(offset,length,[&](allocation& part,bytes local,bytes count){
                if(!count||count>length-at)throw std::runtime_error("invalid mapped span");
                auto* ptr=static_cast<unsigned char*>(part.mapped_write(local,count));
                if(!ptr)throw std::runtime_error("provider has no mapped ingress; use ordinary load_file");
                // Only aligned file portions use unbuffered I/O. Head/tail
                // bytes at segment boundaries never spill into neighbors.
                const bytes head=sector?std::min(count,(sector-at%sector)%sector):count;
                const bytes middle=sector?(count-head)/sector*sector:0;
                if(head)buffered_ranges.push_back({at,ptr,host_size(head)});
                if(middle)direct_ranges.push_back({at+head,ptr+host_size(head),host_size(middle)});
                const bytes tail=count-head-middle;
                if(tail)buffered_ranges.push_back({at+head+middle,ptr+host_size(head+middle),host_size(tail)});
                at+=count;
            });
            if(at!=length)throw std::runtime_error("incomplete mapped spans");
            auto& q=state.queue;wds_nvme::stats st{};
            auto run=[&](HANDLE file,const std::vector<wds_nvme::range>& ranges,std::size_t align,bytes& completed,bool fallback){
                for(std::size_t i=0;i<ranges.size();){
                    const auto count=std::min(wds_nvme::max_stream_ranges,ranges.size()-i);
                    const bool ok=q.run_many(file,ranges.data()+i,count,align,cfg,st);
                    auto account=[&]{result.requests+=st.requests;result.copy_ms+=st.copy_ms;result.streamed_bytes+=st.streamed_bytes;
                        result.staging_capacity=std::max<bytes>(result.staging_capacity,st.staging_capacity);
                        result.peak_pending=std::max(result.peak_pending,st.peak_pending);
                        result.submit_ms+=st.submit_ms;result.wait_ms+=st.wait_ms;result.completion_ms+=st.completion_ms;
                        result.synchronous_requests+=st.synchronous_requests;result.pending_requests+=st.pending_requests;
                        result.peak_publishing=std::max(result.peak_publishing,st.peak_publishing);result.worker_copies+=st.worker_copies;
                        result.publication_wait_ms+=st.publication_wait_ms;};
                    account();
                    if(ok)completed+=st.completed;
                    else if(fallback){
                        // Overwrite every byte of this failed batch, including
                        // ranges which completed before cancellation.
                        if(!q.run_many(normal.value,ranges.data()+i,count,1,cfg,st))
                            throw std::runtime_error("buffered recovery failed");
                        account();result.buffered+=st.completed;
                    }else throw std::runtime_error("buffered file ingress failed");
                    i+=count;
                }
            };
            run(raw.value,direct_ranges,sector?sector:1,result.unbuffered,true);
            run(normal.value,buffered_ranges,1,result.buffered,false);
            if(result.unbuffered+result.buffered!=length)throw std::runtime_error("incomplete file ingress");
        });
        result.ingress_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ingress_start).count();
    }catch(...){f.release(a);throw;}
    result.staging_allocations=state.queue.staging_allocations()-ring_before;
    result.retained_staging_bytes=state.queue.retained_staging_bytes();
    return result;
}
inline auto prefetch_windows(async_fabric& f,std::string hw,std::filesystem::path path,wds_nvme::settings cfg={4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,false},
    std::shared_ptr<windows_ingress_context> context={}) {
    return f.submit([hw=std::move(hw),path=std::move(path),cfg,context=std::move(context)](fabric& core){return load_windows_file(core,hw,path,cfg,context.get());});
}
}
