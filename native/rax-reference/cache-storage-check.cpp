#include "native-executable-archive.h"
#include "host-operation-memo.h"
#include <iostream>
#include <source_location>
namespace fs=std::filesystem;
namespace native=roots::rax2::runtime::native_cache;
using roots::rax2::projection::HostOperationMemo;
static void need(bool ok,const char* what,const std::source_location& at=std::source_location::current()){
    if(!ok)throw std::runtime_error(std::string(what)+" at line "+std::to_string(at.line()));
}
int main()try{
    const auto root=fs::temp_directory_path()/("rax-storage-check-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path path;~Cleanup(){std::error_code ec;fs::remove_all(path,ec);}} cleanup{root};
    // Real native executable archive functions; intentionally not an
    // executable CUDA image, no compiler/driver/module load involved.
    const auto file=root/"native"/"image.rax";
    native::Image image(64,42);image[0]=0x7f;image[1]='E';image[2]='L';image[3]='F';
    need(native::load(file,"shape-a").empty(),"empty native archive");
    need(native::save(file,"shape-a",image),"native save");
    need(native::load(file,"shape-a")==image,"native exact restore");
    need(native::load(file,"shape-b").empty(),"native key isolation");
    {
        std::fstream out(file,std::ios::binary|std::ios::in|std::ios::out);
        out.seekp(40);out.put(0);need(bool(out),"native corrupt fixture");
    }
    need(native::load(file,"shape-a").empty(),"native checksum rejection");
    fs::resize_file(file,20);
    need(native::load(file,"shape-a").empty(),"native truncated image rejection");
    std::cout<<"rax_native_archive=validated restore=yes key_isolation=yes corrupt_rejected=yes truncated_rejected=yes\n";
    // Host projection / audio shared memo, including growth and restart.
    const std::string identity(64,'a');
    const auto dir=root/"host";
    constexpr std::size_t budget=4096;
    std::vector<std::uint32_t> output;
    auto input=[](unsigned k){return std::vector<std::uint32_t>{k,0x80000000u,0x3f800000u};};
    auto result=[](unsigned k){return std::vector<std::uint32_t>{k^0x12345678u,k};};
    {
        HostOperationMemo memo(dir,identity,budget);
        for(unsigned k=0;k<16;++k){
            need(!memo.lookup(input(k),2,output),"cold host miss");
            memo.save(input(k),result(k));
            need(memo.lookup(input(k),2,output)&&output==result(k),"live host exact hit");
        }
        auto other=input(0);other[1]=0;
        need(!memo.lookup(other,2,output),"host signed zero collision");
        memo.save(other,{7,8});
        need(!memo.lookup(input(0),1,output),"host output shape isolation");
        memo.save(input(0),{9});
        const auto stats=memo.stats();
        need(stats[0]==34&&stats[1]==16&&stats[3]==18&&stats[2]<=budget,"host counters/budget");
    }
    {
        HostOperationMemo memo(dir,identity,budget);
        for(unsigned k=0;k<16;++k)
            need(memo.lookup(input(k),2,output)&&output==result(k),"restored host exact hit");
        auto other=input(0);other[1]=0;
        need(memo.lookup(other,2,output)&&output==std::vector<std::uint32_t>{7,8},"restored signed zero key");
        need(memo.lookup(input(0),1,output)&&output==std::vector<std::uint32_t>{9},"restored shape key");
        const auto stats=memo.stats();
        need(stats[0]==18&&stats[1]==18&&stats[4]==18&&stats[2]<=budget,"host restore counters");
        std::cout<<"rax_host_operation=validated restored="<<stats[4]<<" hits="<<stats[1]<<"/"<<stats[0]
                 <<" bytes="<<stats[2]<<" budget="<<stats[7]<<'\n';
    }
    // Exercise admission under a deliberately tiny budget.
    {
        HostOperationMemo memo(root/"bounded",identity,120);
        for(unsigned k=0;k<3;++k)memo.save(input(k),result(k));
        for(unsigned i=0;i<5;++i)need(memo.lookup(input(0),2,output),"host hot key");
        memo.save(input(3),result(3));
        need(memo.lookup(input(0),2,output)&&output==result(0),"host frequency retention");
        need(memo.lookup(input(3),2,output)&&output==result(3),"host replacement");
        need(memo.stats()[2]<=120&&memo.stats()[3]==3,"host fixed budget");
    }
    std::cout<<"rax_host_pressure=validated hot_retained=yes bounded=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
