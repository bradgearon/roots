#include "shared-video-frame.h"
#include <iostream>
using namespace roots::memory::gl_preview;
int main(){
    shared_descriptor d;d.name="video-test";d.uuid="00112233445566778899aabbccddeeff";d.frame=demo_layout(2,true);d.memory_bytes=d.frame.allocation_bytes+4096;
    std::stringstream stream;write_share(stream,d);const auto good=stream.str();auto parsed=parse_share(stream);
    if(parsed.name!=d.name||parsed.uuid!=d.uuid||parsed.memory_bytes!=d.memory_bytes||parsed.frame.second.pitch!=d.frame.second.pitch||parsed.frame.second.offset!=d.frame.second.offset)return 1;
    auto rejected=[](const std::string& value){try{std::istringstream s(value);(void)parse_share(s);return false;}catch(const std::invalid_argument&){return true;}};
    if(!rejected(good+" extra")||!rejected("RGV1 invalid")||!rejected("RGV1 bad/name 00112233445566778899aabbccddeeff RGBA 512 512 1048576 0 2048 0 0 1048576 1"))return 2;
    if(!rejected("RGV1 sample 00112233445566778899aabbccddeeff RGBA 512 512 1048576 0 2048 0 0 1000 1"))return 3;
    if(!rejected("RGV1 sample 00112233445566778899aabbccddeeff NV12 512 512 393216 0 512 0 512 393216 1"))return 4;
    std::cout<<"shared_video_manifest_validated=yes pitches_preserved=yes bad_extent_rejected=yes overlap_rejected=yes\n";
}
