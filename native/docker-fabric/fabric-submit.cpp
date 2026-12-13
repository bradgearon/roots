#ifdef _WIN32
#include "windows-job-wire.h"
#else
#include "local-job-wire.h"
#endif
#include <iostream>
int main(int argc,char** argv){try{
    namespace job=roots::memory::local_job;
    if(argc!=3)throw std::invalid_argument("usage: fabric-submit SOCKET FILE");
    auto response=job::submit(argv[1],job::read_source(argv[2],job::packet_limit-job::magic.size()));
    std::cout<<response<<'\n';return response.starts_with("OK ")?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
