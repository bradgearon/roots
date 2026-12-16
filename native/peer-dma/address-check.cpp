#include "transfer-address.h"
using namespace roots::peer_dma;
int main() {
    const region disk{"nvme-A",address_space::storage_extent,1,1,4096,true,false};
    const region nic{"nic-A",address_space::network_stream,2,1,4096,true,false};
    const region gpu{"gpu-A",address_space::device_memory,3,9,8192,false,true};
    transfer t{{"nvme-A",address_space::storage_extent,1,1,1024},
               {"gpu-A",address_space::device_memory,3,9,4096},3072};
    if(!validate(t,disk,gpu)) return 1;
    t.length=3073;if(validate(t,disk,gpu)) return 2;
    t.length=3072;t.destination.generation=8;if(validate(t,disk,gpu)) return 3;
    t.destination.generation=9;t.destination.offset=UINT64_MAX;if(validate(t,disk,gpu)) return 4;
    t.destination.offset=4096;t.source={"nic-A",address_space::network_stream,2,1,0};
    if(!validate(t,nic,gpu)) return 5;
    t.length=0;if(validate(t,nic,gpu)) return 6;
    t.length=1024;t.destination.hardware_id="gpu-B";if(validate(t,nic,gpu)) return 7;
    t.destination.hardware_id="gpu-A";t.destination.registration_id=0;if(validate(t,nic,gpu)) return 8;
    capabilities c{true,true,true,true,false,true};
    if(select_route(c)!=route::staged) return 9;
    c.physical_transfer_qualified=true;if(select_route(c)!=route::qualified_peer_dma) return 10;
    c.topology_supported=false;c.staged_available=false;if(select_route(c)!=route::unavailable) return 11;
    return 0;
}
