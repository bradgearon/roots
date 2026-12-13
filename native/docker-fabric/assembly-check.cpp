#include "execution-graph.h"
#include <iostream>
using namespace roots::memory::container_assembly;
void require(bool b){if(!b)throw std::runtime_error("contract check failed");}
template<class F>void rejects(F f){try{f();}catch(const std::exception&){return;}throw std::runtime_error("invalid plan accepted");}
int main(){
    const auto p=compile("alloc x 64\nfill x 0\nrepeat x 5000 mad:3:7\nsum x 69233527144579072\ncheck x 4126639792\nfree x\n",64*mib);
    require(p.peak_bytes==64*mib&&p.expanded==5000&&p.commands.size()==6);
    require(a::compile(p.commands[2].instructions).apply(0)==4126639792u);
    const auto matrix=compile("alloc a 1\nalloc b 1\nalloc c 1\nfill a 0x3c003c00\nfill b 0x40004000\nfill c 0\ngemm a b c 512 512 64 tensor\ncheck c 0x43000000\nfree a\nfree b\nfree c\n",3*mib);
    require(matrix.peak_bytes==3*mib&&matrix.commands[6].shape.c_bytes()==mib);
    rejects([]{compile("alloc x 1\nexec x add:1\nfree x",mib);});
    rejects([]{compile("alloc x 2\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\nrepeat x 8193 add:1\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfree x\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\ngemm x x x 16 16 16 tensor\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0",mib);});
    rejects([]{compile("alloc x 1\nfill x 4294967296\nfree x",mib);});
    rejects([]{compile("alloc x 1\nalloc x 1\nfree x",2*mib);});
    const auto sliced=compile("alloc x 1\nfill x 0\nexec.range x 4 8 add:1\nsum.range x 4 8 2\ncheck.range x 0 4 0\nfree x",mib);
    require(sliced.commands[2].offset==4&&sliced.commands[2].size==8&&sliced.commands[3].value==2);
    rejects([]{compile("alloc x 1\nfill x 0\nexec.range x 3 4 add:1\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\nsum.range x 1048576 4 0\nfree x",mib);});
    rejects([]{compile("alloc x 1\nfill x 0\ncheck.range x 0 0 0\nfree x",mib);});
    const auto parallel=compile("alloc x 1\nfill x 0\nexec.range x 0 4 add:1\nexec.range x 4 4 add:2\nsum.range x 0 8 3\nfree x\nalloc y 1\nfree y",mib);
    const auto g=graph(parallel);
    require(g.wave[2]==g.wave[3]&&g.wave[4]>g.wave[2]&&g.wave[5]>g.wave[4]&&g.wave[6]>g.wave[5]&&g.max_width>=2);
    require(!conflicts({"x",0,4,true},{"x",4,4,true}));
    require(conflicts({"x",0,8,true},{"x",4,4,false}));
    require(!conflicts({"x",0,8,false},{"x",4,4,false}));
    require(!conflicts({"x",0,8,true},{"y",0,8,true}));
    std::cout<<"container assembly and dependency graph contract passed\n";
}
