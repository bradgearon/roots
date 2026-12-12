#pragma once
// Hardware-neutral in-process transfer planning. No vendor SDK, physical
// addresses, driver programming or network credentials in this contract.
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
namespace roots::peer_dma {
enum class address_space : uint8_t { storage_extent, network_stream, system_memory, device_memory };
enum class route : uint8_t { unavailable, staged, qualified_peer_dma };
// A hardware ID identifies the endpoint, not the current PCI bus number.
// A registration ID and generation identify a live authorized region.
// offset is a logical byte address relative to that region, never an
// unchecked CPU pointer, PRP/SGL entry, IOVA, BAR address or remote key.
struct address {
    std::string hardware_id;
    address_space space=address_space::system_memory;
    uint64_t registration_id=0;
    uint64_t generation=0;
    uint64_t offset=0;
};
struct region {
    std::string hardware_id;
    address_space space=address_space::system_memory;
    uint64_t registration_id=0;
    uint64_t generation=0;
    uint64_t length=0;
    bool readable=false;
    bool writable=false;
};
struct transfer {
    address source;
    address destination;
    uint64_t length=0;
};
inline bool contains(const region& r,const address& a,uint64_t n,bool write) noexcept {
    return !r.hardware_id.empty() && r.hardware_id==a.hardware_id &&
        r.space==a.space && r.registration_id!=0 && r.registration_id==a.registration_id &&
        r.generation!=0 && r.generation==a.generation && (write?r.writable:r.readable) &&
        n!=0 && a.offset<=r.length && n<=r.length-a.offset;
}
inline bool validate(const transfer& t,const region& source,const region& destination) noexcept {
    return contains(source,t.source,t.length,false) && contains(destination,t.destination,t.length,true);
}
// The provider owns live registration, physical translation, pin/unpin,
// access credentials and completion fences. It must revalidate at submit
// and retain both regions through completion. Planning does not grant DMA.
struct capabilities {
    bool source_registered=false;
    bool destination_registered=false;
    bool peer_mapping_established=false;
    bool topology_supported=false;
    bool physical_transfer_qualified=false;
    bool staged_available=false;
};
inline route select_route(const capabilities& c) noexcept {
    if(c.source_registered && c.destination_registered && c.peer_mapping_established &&
       c.topology_supported && c.physical_transfer_qualified) return route::qualified_peer_dma;
    return c.staged_available?route::staged:route::unavailable;
}
}
