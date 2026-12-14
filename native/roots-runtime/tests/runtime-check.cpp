#include <roots/roots.hpp>
#include "tensor-source-id.h"
#include "tensor-cuda-ptx.h"
#include <iostream>
#include <fstream>
namespace rt=roots::runtime;
namespace t=rt::isa;
static void check(bool b) {if(!b) throw std::runtime_error("runtime contract failed");}
template<class F> static void rejects(F f) {bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
int main(int argc,char** argv) {
    try {
        check(argc==2);
        rt::Runtime runtime;
        rt::ProgramBuilder builder;
        auto a=builder.bind({{1,0,16},t::dtype::f32,1,{4,0,0,0}});
        auto b=builder.bind({{2,0,16},t::dtype::f32,1,{4,0,0,0}});
        builder.emit({t::op::scale,b,a,t::none,2}).emit({t::op::relu,b,b});
        auto program=runtime.compiler().compile(builder.build());
        check(program.plan().passes.size()==1);
        auto dependencies=runtime.planner().dependencies(program);
        check(dependencies.nodes.size()==1 && dependencies.waves.size()==1);
        auto independent=builder.build();
        independent.code.push_back({t::op::sum,2,b});
        independent.registers.push_back({{3,0,4},t::dtype::f32,1,{1,0,0,0}});
        auto dependent=runtime.compiler().compile(independent);
        auto dag=runtime.planner().dependencies(dependent);
        check(dag.nodes.size()==2 && dag.nodes[1].predecessors==std::vector<size_t>{0});
        check(runtime.planner().schedule(dependent).code.size()==3);
        float src[]={1,-2,3,-4},dst[4]={};
        auto s=runtime.execute_reference(program,{{1,reinterpret_cast<unsigned char*>(src),sizeof(src),false},
                                                  {2,reinterpret_cast<unsigned char*>(dst),sizeof(dst),true}});
        check(s.instructions==2 && dst[0]==2 && dst[1]==0 && dst[2]==6 && dst[3]==0);
        auto dir=std::filesystem::u8path(argv[1]);
        runtime.compiler().emit_aot(program,dir);
        std::vector<t::cuda_detail::encoded> words;
        for(auto i:program.assembly().code)words.push_back(t::cuda_detail::encode(i));
        auto ptx=t::cuda_detail::compiled_ptx(words,0,2);
        std::ifstream in(dir/(t::tensor_source_id(ptx)+".ptx"),std::ios::binary);
        check(std::string((std::istreambuf_iterator<char>(in)),{})==ptx);
        auto jit=runtime.compiler().compile(builder.build(),{rt::CompilationMode::jit,true});
        rejects([&]{runtime.compiler().emit_aot(jit,dir);});
        auto invalid=builder.build();invalid.code[0].a=99;
        rejects([&]{runtime.compiler().compile(invalid);});
        std::vector<rt::rcp::word> repeated(512,42);
        check(!runtime.compression().rcp_auto(repeated).image);
        rt::CompressionPolicy capacity;capacity.objective=rt::Objective::capacity;
        auto compressed=runtime.compression().rcp_auto(repeated,capacity);
        check(compressed.image.has_value() && compressed.packed_bytes<compressed.source_bytes);
        check(rt::rcp::execute(rt::rcp::unpack_u32{0,2},*compressed.image)==repeated);
        rt::CompressionPolicy speed;speed.transfer_bytes_per_us=100;speed.decode_us=1;
        check(runtime.compression().rcp_auto(repeated,speed).image.has_value());
        speed.decode_us=1000;check(!runtime.compression().rcp_auto(repeated,speed).image);
        std::vector<rt::rcp::word> wide(256,0);
        wide.back()=UINT32_MAX;check(!runtime.compression().rcp_auto(wide,capacity).image);
        std::vector<float> exact(256,1);
        check(!runtime.compression().rct_auto(exact).block);
        rt::RctPolicy rp;rp.packed_dot_supported=true;
        auto packed=runtime.compression().rct_auto(exact,rp);
        check(packed.block.has_value() && packed.exact && packed.max_absolute_error==0);
        check(rt::rct::at(packed.block->get(),0)>0);
        exact[0]=0.1234567f;
        check(!runtime.compression().rct_auto(exact,rp).block);
        rp.allow_approximate=true;rp.max_absolute_error=0.2;
        auto approximate=runtime.compression().rct_auto(exact,rp);
        check(approximate.block.has_value() && !approximate.exact && approximate.max_absolute_error<=0.2);
        // Compressed instructions reuse the packed arithmetic and page oracle.
        std::vector<rt::rct::I> w={-2,3,1},x={4,-1,2};
        auto wb=rt::rct::pack(w,1,4),xb=rt::rct::pack(x,-1,4);
        auto dot=runtime.execute(rt::compressed_isa::dot_instruction{4},wb.get(),xb.get());
        check(dot.coefficient==-9 && dot.exponent==0);
        rejects([&]{runtime.execute(rt::compressed_isa::dot_instruction{5},wb.get(),xb.get());});
        auto image=runtime.execute(rt::compressed_isa::pack{512},repeated);
        check(runtime.execute(rt::compressed_isa::unpack{1,1},image)==std::vector<rt::rcp::word>(256,42));
        rejects([&]{runtime.execute(rt::compressed_isa::unpack{2,1},image);});
        rejects([&]{builder.budget(10,1);});
        std::cout<<"runtime assembly, AOT inventory and conservative RCT/RCP contracts passed\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
