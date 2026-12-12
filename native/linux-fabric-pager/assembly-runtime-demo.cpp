#include "fabric-runtime-client.h"
#include <cstring>
#include <iostream>
using namespace roots::memory;
using namespace roots::memory::assembly;
void require(bool x,const char* why){if(!x)throw std::runtime_error(why);}
int main(int argc,char** argv){try{
    fabric_runtime_client client(argc>1?argv[1]:"dev");
    bool require_tensor=argc>2&&std::string_view(argv[2])=="--require-tensor";
    std::vector<fabric_runtime_client::handle> objects;
    objects.reserve(4);
    struct cleanup {fabric_runtime_client& c;std::vector<fabric_runtime_client::handle>& o;
        ~cleanup(){for(auto& h:o)try{c.release(h);}catch(const std::exception& e){std::cerr<<"cleanup: "<<e.what()<<'\n';}}
    } guard{client,objects};
    auto allocate=[&](unsigned mib){auto h=client.allocate_mib(mib);objects.push_back(h);return h;};
    auto x=allocate(64);
    std::vector<instruction> program;program.reserve(5000);
    for(unsigned i=0;i<5000;++i)program.push_back({opcode::mad,3,7});
    const auto plan=compile(program);uint32_t expected=0;
    for(int i=0;i<3;++i){
        auto report=client.execute(x,program);std::cout<<report<<'\n';
        require(report.find("kernel_launches=1")!=std::string::npos&&report.find("instructions=5000")!=std::string::npos&&
                report.find("host_cache_bytes=0")!=std::string::npos&&report.find("writeback_bytes=0")!=std::string::npos,"native batch metrics");
        expected=plan.apply(expected);client.verify(x,expected);
    }
    auto a=allocate(1),b=allocate(1),c=allocate(1);
    // FP16 pair 1.0, 1.0 and FP16 pair 2.0, 2.0.
    client.execute(a,{{opcode::mad,0,0x3c003c00u}});
    client.execute(b,{{opcode::mad,0,0x40004000u}});
    auto verify_matrix=[&]{
        float value=128.0f;uint32_t bits;std::memcpy(&bits,&value,4);client.verify(c,bits);
    };
    auto check_report=[&](const std::string& report){
        std::cout<<report<<'\n';
        require(report.find("kernel_launches=1")!=std::string::npos&&
                report.find("host_cache_bytes=0")!=std::string::npos&&
                report.find("writeback_bytes=0")!=std::string::npos,"matrix residency metrics");
    };
    const matrix_shape shape{512,512,64};
    check_report(client.gemm(a,b,c,shape,matrix_route::scalar));verify_matrix();
    auto selected=client.gemm(a,b,c,shape,require_tensor?matrix_route::tensor:matrix_route::automatic);
    check_report(selected);verify_matrix();
    if(require_tensor)require(selected.find("route=tensor")!=std::string::npos,"tensor route required");
    auto warm=client.gemm(a,b,c,shape,require_tensor?matrix_route::tensor:matrix_route::automatic);
    check_report(warm);verify_matrix();require(warm.find("cache_hit=yes")!=std::string::npos,"matrix module cache");
    // Nonuniform inputs detect tile/row indexing errors on both routes.
    // Use distinct changes on A row 0, k=0 and B k=0, column 0.
    client.poke(a,0,0x3c004000u); // first two elements are 2,1
    client.poke(b,0,0x40004200u); // first two elements are 3,2
    auto check_word=[&](uint64_t word,float value){uint32_t bits;std::memcpy(&bits,&value,4);
        require(client.peek(c,word)==bits,"matrix value");};
    for(auto route:{matrix_route::scalar,require_tensor?matrix_route::tensor:matrix_route::automatic}){
        auto report=client.gemm(a,b,c,shape,route);
        std::cout<<report<<'\n';
        check_word(0,132.0f);check_word(1,130.0f);
        check_word(512,129.0f);check_word(513,128.0f);check_word(512*512-1,128.0f);
    }
    // Restore B; irregular shapes must select the scalar path.
    client.poke(b,0,0x40004000u);
    auto tail=client.gemm(a,b,c,{17,19,18});
    std::cout<<tail<<'\n';require(tail.find("route=scalar")!=std::string::npos,"untiled matrix fallback");
    check_word(0,38.0f);check_word(18,38.0f);check_word(19,36.0f);check_word(17*19-1,36.0f);
    bool rejected=false;try{client.gemm(a,b,a,shape);}catch(const std::exception&){rejected=true;}
    require(rejected,"aliased output accepted");
    std::cout<<"validated=yes tensor_required="<<(require_tensor?"yes":"no")<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
