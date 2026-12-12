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
struct file_ingress_result {address location;bytes unbuffered=0,buffered=0;bytes requests=0;double copy_ms=0;};
namespace file_detail {
struct handle{HANDLE value=INVALID_HANDLE_VALUE;~handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}};
}
// Trusted local paths only. Read-only regular files; write sharing denied.
// Open once, reopen same file for unbuffered operations. A separate
// buffered tail never spills beyond the object. No direct ReadFile into VRAM.
inline file_ingress_result load_windows_file(fabric& f,const std::string& hw,const std::filesystem::path& path,
    wds_nvme::settings cfg={4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,false}) {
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
    auto a=f.allocate(hw,n);file_ingress_result result{a};
    try {
        f.with_allocation(a,n,[&](allocation& dest,bytes offset,bytes length){
            auto* ptr=static_cast<unsigned char*>(dest.mapped_write(offset,length));
            if(!ptr)throw std::runtime_error("provider has no mapped ingress; use ordinary load_file");
            struct fence {allocation& a;~fence(){a.finish_mapped_write();}} publish{dest};
            wds_nvme::queue q;wds_nvme::stats st{};
            // Only the staging slot, not the final mapped destination, is an I/O buffer.
            const bytes bulk=sector?n/sector*sector:0;
            auto account=[&]{result.requests+=st.requests;result.copy_ms+=st.copy_ms;};
            if(bulk) {
                if(q.run(raw.value,0,ptr,host_size(bulk),sector,cfg,st)){result.unbuffered=bulk;account();}
                else {account();result.unbuffered=0;}
            }
            // On failed unbuffered transfer overwrite the entire object.
            const bytes tail=n-result.unbuffered;
            if(tail){
                if(!q.run(normal.value,result.unbuffered,ptr+host_size(result.unbuffered),host_size(tail),1,cfg,st))
                    throw std::runtime_error("buffered file ingress failed");
                result.buffered=tail;account();
            }
        });
    }catch(...){f.release(a);throw;}
    return result;
}
inline auto prefetch_windows(async_fabric& f,std::string hw,std::filesystem::path path,wds_nvme::settings cfg={4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,false}) {
    return f.submit([hw=std::move(hw),path=std::move(path),cfg](fabric& core){return load_windows_file(core,hw,path,cfg);});
}
}
