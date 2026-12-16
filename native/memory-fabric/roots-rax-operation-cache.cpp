// Generic RAX exact operation memo service. Only deterministic operation
// inputs/results cross this binary pipe; no inference engine dependency.
#include "../rax-reference/host-operation-memo.h"
#include <iostream>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
namespace p=roots::rax2::projection;
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
static void read(void* data,std::size_t bytes){
    require(bool(std::cin.read(static_cast<char*>(data),std::streamsize(bytes))),"truncated operation cache command");
}
static void write(const void* data,std::size_t bytes){
    std::cout.write(static_cast<const char*>(data),std::streamsize(bytes));
}
int main(int argc,char** argv){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    try{
        require(argc==4,"usage: roots-rax-operation-cache DIRECTORY IDENTITY BUDGET_MIB");
        const std::string budget_arg(argv[3]);std::size_t used=0;
        const auto budget=std::stoull(budget_arg,&used);
        require(used==budget_arg.size()&&budget&&budget<=SIZE_MAX/(1024ull*1024),"operation cache budget");
        const std::uint16_t endian=1;require(*reinterpret_cast<const char*>(&endian)==1,"little endian operation protocol");
        p::HostOperationMemo memo(std::filesystem::u8path(argv[1]),argv[2],std::size_t(budget)*1024*1024);
        write("ROM1",4);std::cout.flush();
        std::vector<std::uint32_t> input,output;unsigned expected=0;bool pending=false;
        for(char command;std::cin.get(command)&&command!='Q';){
            if(command=='I'){
                auto stats=memo.stats();std::cout.put('K');write(stats.data(),sizeof(stats));std::cout.flush();continue;
            }
            if(command=='L'){
                std::uint32_t nx=0,ny=0;read(&nx,4);read(&ny,4);
                require(nx&&ny&&std::uint64_t(nx)+ny+5<=roots::rax2::persist::IndexedArchive::max_payload/4,
                        "operation cache shape");
                input.resize(nx);read(input.data(),std::size_t(nx)*4);output.clear();expected=ny;
                pending=!memo.lookup(input,ny,output);
                std::cout.put(pending?'M':'H');if(!pending)write(output.data(),output.size()*4);
                std::cout.flush();continue;
            }
            if(command=='S'){
                require(pending,"operation save without miss");
                output.resize(expected);read(output.data(),std::size_t(expected)*4);
                memo.save(input,output);pending=false;std::cout.put('K').flush();continue;
            }
            throw std::runtime_error("unknown operation cache command");
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"roots-rax-operation-cache: "<<e.what()<<"\n";return 1;}
}
