#include "fabric-runtime-client.h"
#include <iostream>
int main(int argc,char** argv){try{
    roots::memory::fabric_runtime_client c(argc>1?argv[1]:"dev");
    auto a=c.allocate_mib(64);
    try{
        std::cout<<"allocated_id="<<a.id<<" session="<<a.session<<std::endl;
        std::cout<<c.increment(a,16)<<std::endl;
        std::cout<<c.increment(a,16)<<std::endl;
        c.verify(a,32);
        c.poke(a,0,100);
        std::cout<<c.increment(a)<<std::endl;
        const bool valid=c.peek(a,0)==101&&c.peek(a,1)==33;
        c.release(a);
        std::cout<<"validated="<<(valid?"yes":"no")<<std::endl;
        return valid?0:1;
    }catch(...){
        // Best-effort cleanup; never retry the mutation itself.
        try{c.release(a);}catch(...){}
        throw;
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
