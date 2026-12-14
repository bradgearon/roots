#include "video-source-registry.h"
#include <iostream>
using namespace roots::memory::gl_preview;
int main(){
    try{
        const auto pid=GetCurrentProcessId();
        const auto birth=process_birth(GetCurrentProcess());
        const auto dir=fs::temp_directory_path()/("roots-video-registry-check-"+std::to_string(pid)+"-"+std::to_string(birth));
        if(!fs::create_directory(dir))throw std::runtime_error("test directory already exists");
        struct cleanup{fs::path dir;~cleanup(){std::error_code ec;fs::remove_all(dir,ec);}} clean{dir};
        shared_descriptor d;d.name="registry-test";d.uuid="00112233445566778899aabbccddeeff";
        d.frame=demo_layout(2,true);d.memory_bytes=d.frame.allocation_bytes+4096;
        if(!discover_video_sources(dir).empty())return 1;
        {
            video_registration reg(d,dir);
            auto entries=discover_video_sources(dir);
            if(entries.size()!=1||entries[0].pid!=pid||entries[0].birth!=birth||
               entries[0].share.frame.second.pitch!=d.frame.second.pitch||
               !registration_live(entries[0]))return 2;
            auto stale=entries[0];++stale.birth;
            if(registration_live(stale))return 3;
            {std::ofstream out(dir/(stale.id()+".rgd"));write_registration(out,stale);}
            {std::ofstream out(dir/"invalid.rgd");out<<"RGD1 malformed";}
            {std::ofstream out(dir/"unfinished.rgd.tmp");write_registration(out,entries[0]);}
            {std::ofstream out(dir/"wrong-name.rgd");write_registration(out,entries[0]);}
            if(discover_video_sources(dir).size()!=1)return 4;
        }
        if(!discover_video_sources(dir).empty())return 5;
        std::cout<<"video_registry_validated=yes live_registration=yes stale_rejected=yes malformed_rejected=yes removed_on_exit=yes\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
