#pragma once
// Platform mapping only. The caller owns the existing fabric, runtime,
// addresses and execution provider. No second allocator, ISA or model cache.
#include "roots/runtime.hpp"
#include "arena-provider.h"
namespace roots::runtime {
namespace dma {
namespace mem=roots::memory;
inline void map_ram(mem::fabric& owner,const std::string& endpoint,uint64_t budget){
    owner.add_device(endpoint,std::make_shared<mem::ram_provider>(),budget);
}
// Bind the same existing allocation to a symbolic assembly register.
inline mixed::Binding bind(uint64_t object,mem::address base,uint64_t bytes,bool writable){
    if(!object||!bytes)throw std::invalid_argument("DMA binding extent");
    return {object,std::move(base),bytes,writable};
}
// Borrow a trusted reader and write into an existing registration. Ordinary
// RAM is read directly; unmapped/device destinations use bounded staging.
// Never hand an arbitrary device mapping to OS file IO. No physical DMA claim.
template<class Read> void read_range(mem::fabric& owner,const mem::address& destination,
                                     uint64_t bytes,Read&& read){
    if(!bytes)throw std::invalid_argument("DMA read extent");
    owner.with_allocation(destination,bytes,[&](mem::allocation& a,mem::bytes offset,mem::bytes n){
        if(auto* p=a.direct_host_destination(offset,n)){
            read(0,p,n);a.finish_mapped_write();return;
        }
        std::vector<unsigned char> scratch(mem::host_size(std::min<uint64_t>(n,1u<<20)));
        for(uint64_t at=0;at<n;){
            const auto k=mem::host_size(std::min<uint64_t>(n-at,scratch.size()));
            read(at,scratch.data(),k);a.write(offset+at,scratch.data(),k);at+=k;
        }
    });
}
inline mem::transfer_result move(mem::fabric& owner,const mem::address& src,
                                 const mem::address& dst,uint64_t bytes){
    return owner.transfer(src,dst,bytes);
}
// Existing mixed program owns dependency analysis, range validation and
// execution. A platform selects the existing qualified TensorProvider.
inline mixed::Stats run(Runtime& runtime,mem::fabric& owner,const mixed::Program& program,
                        const std::vector<mixed::Binding>& bindings,mixed::TensorProvider& provider,
                        const std::vector<std::shared_ptr<mem::rootsmap_reader>>& readers={}){
    return runtime.execute_mixed(owner,program,bindings,readers,&provider);
}
}
}
