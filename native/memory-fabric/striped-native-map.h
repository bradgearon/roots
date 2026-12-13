#pragma once
#include "striped-storage.h"
#include "vulkan-host-ingress.h"
namespace roots::memory::striped {
// Trusted original/map pair. The v1 map has no content identity; caller
// must select a cache created from the exact unchanged GGUF.
inline bool same_windows_file(HANDLE a,HANDLE b){
    BY_HANDLE_FILE_INFORMATION x{},y{};
    return GetFileInformationByHandle(a,&x)&&GetFileInformationByHandle(b,&y)&&
        x.dwVolumeSerialNumber==y.dwVolumeSerialNumber&&x.nFileIndexHigh==y.nFileIndexHigh&&x.nFileIndexLow==y.nFileIndexLow;
}
inline gpu_ingress_result publish_map(vulkan_host_ingress& ring,const fs::path& manifest,HANDLE original,
        const std::vector<vulkan_host_ingress::native_range>& ranges,size_t chunk,
        const range_retired_callback& on_retired={}){
    auto m=read_map(manifest);auto sizes=validate(m);
    LARGE_INTEGER size{};
    if(!GetFileSizeEx(original,&size)||size.QuadPart<=0||bytes(size.QuadPart)!=m.size)
        throw std::runtime_error("RootsMap original size mismatch");
    std::vector<std::unique_ptr<file>> files;
    for(size_t i=0;i<m.files.size();++i){
        files.push_back(std::make_unique<file>(m.files[i],false));
        LARGE_INTEGER n{};
        if(!GetFileSizeEx(files.back()->buffered_handle(),&n)||n.QuadPart<0||bytes(n.QuadPart)!=sizes[i])
            throw std::runtime_error("RootsMap shard size mismatch");
    }
    using request=vulkan_host_ingress::native_source_range;
    std::vector<std::vector<request>> lanes(files.size());size_t count=0;
    for(size_t range_id=0;range_id<ranges.size();++range_id){
        const auto& r=ranges[range_id];
        check_range(m.size,r.file_offset,r.length);
        auto it=std::lower_bound(m.regions.begin(),m.regions.end(),r.file_offset,
            [](const region& x,bytes v){return x.logical+x.length<=v;});
        bytes at=r.file_offset,end=r.file_offset+r.length;
        while(at<end){
            if(it==m.regions.end()||at<it->logical||at>=it->logical+it->length)
                throw std::runtime_error("RootsMap extent");
            auto& source=*files[it->lane];
            const bytes k=std::min(end-at,it->logical+it->length-at);
            const bytes src=it->physical+at-it->logical,dst=r.buffer_offset+at-r.file_offset;
            if(!r.host_dest&&(dst%4||k%4))throw std::runtime_error("RootsMap extent alignment");
            const auto align=source.alignment();
            const bool raw=align>=4&&align<=65536&&chunk%align==0&&src%4==0;
            const bytes head=raw?std::min(k,(align-src%align)%align):k;
            const bytes middle=raw?(k-head)/align*align:0;
            auto append=[&](bytes s,bytes d,bytes n,bool unbuffered){
                while(n){
                    auto len=std::min<bytes>(chunk,n);
                    if(++count>1048576)throw std::length_error("RootsMap request limit");
                    lanes[it->lane].push_back({unbuffered?source.unbuffered_handle():source.buffered_handle(),
                        unbuffered?align:size_t(1),{s,r.buffer,d,len,
                            r.host_dest?r.host_dest+(d-r.buffer_offset):nullptr,r.priority,range_id},it->lane});
                    s+=len;d+=len;n-=len;
                }
            };
            append(src,dst,head,false);append(src+head,dst+head,middle,true);
            append(src+head+middle,dst+head+middle,k-head-middle,false);
            at+=k;++it;
        }
    }
    const char* locality=std::getenv("WDS_NVME_STORAGE_RANK_WINDOW");
    if(locality&&*locality&&std::strcmp(locality,"0")!=0){
        char* end=nullptr;
        const auto width=std::strtoul(locality,&end,10);
        if(*end||!width||width>64)throw std::invalid_argument("invalid storage rank window");
        size_t moved=0;
        for(auto& lane:lanes)moved+=striped_locality_order(lane,width,
            [](const request& x){return x.range.priority;},
            [](const request& x){return x.range.file_offset;});
        std::fprintf(stderr,"roots storage locality: window=%lu requests=%zu moved=%zu\n",width,count,moved);
    }
    std::vector<request> ordered;ordered.reserve(count);
    for(size_t i=0;ordered.size()<count;++i)
        for(auto& lane:lanes)if(i<lane.size())ordered.push_back(lane[i]);
    return ring.load_native_sources(ordered,on_retired);
}
}
