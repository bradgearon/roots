#pragma once
#include "adaptive-execution.h"
#include "rootsmap-reader.h"
namespace roots::memory {
// Persistent shared filesystem-array reader for the existing tiered
// cache. Ordinary aligned staging, then publish into owned RAM (which
// may be pinned CUDA RAM). Never issue raw disk I/O into CUDA pages.
// Identity and immutability of the map generation remain owner duties.
inline tiered_residency::loader adaptive_rootsmap_loader(
        std::shared_ptr<rootsmap_reader> reader,size_t window=8*striped::mib){
    if(!reader||!window||window>128*striped::mib)
        throw std::invalid_argument("adaptive RootsMap configuration");
    return [reader=std::move(reader),window](fabric& f,const std::string& hw,bytes offset,bytes length){
        check_range(reader->size(),offset,length);
        if(!length)throw std::invalid_argument("empty adaptive RootsMap region");
        auto dest=f.allocate(hw,length);
        try{
            if(dest.space!=address_space::system_memory)throw std::invalid_argument("adaptive RootsMap RAM provider");
            rootsmap_pipeline pipeline(window,true);
            pipeline.read(*reader,offset,length,[&](bytes relative,const void* data,size_t n){
                f.upload(fabric::offset(dest,relative),data,n);
            });
            return dest;
        }catch(...){f.release(dest);throw;}
    };
}
}
