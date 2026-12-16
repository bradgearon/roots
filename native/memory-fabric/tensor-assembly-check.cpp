#include "tensor-assembly.h"
#include <iostream>
#include <limits>
namespace t=roots::memory::compute::tensor;
static void require(bool ok){if(!ok)throw std::runtime_error("tensor check failed");}
template<class F> static void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught);}
static t::view v(uint64_t id,uint64_t n,uint64_t off=0,t::dtype type=t::dtype::f32){
    return {{id,off,n*4},type,1,{n,0,0,0}};
}
template<class T,size_t N> static t::host_binding bind(uint64_t id,T (&a)[N],bool write=true){
    return {id,reinterpret_cast<unsigned char*>(a),sizeof(a),write};
}
int main(){
    using t::op;
    float a[]={1,2,3,4},b[]={3,2,1,0},d[4]={},s[1]={};
    t::program p{{v(1,4),v(2,4),v(3,4),v(4,1)},
        {{op::add,2,0,1},{op::scale,2,2,t::none,0.5f},{op::exp,2,2},{op::sum,3,2}}};
    auto bindings=std::vector<t::host_binding>{bind(1,a,false),bind(2,b,false),bind(3,d),bind(4,s)};
    auto plain=t::execute_reference(p,bindings,false);float expected=s[0],before[4];std::memcpy(before,d,sizeof(d));
    auto fused=t::execute_reference(p,bindings,true);
    require(plain.passes==4&&fused.passes==2&&fused.instructions==4&&fused.work==16);
    require(std::memcmp(before,d,sizeof(d))==0&&s[0]==expected&&std::abs(s[0]-4*std::exp(2.0f))<0.0001f);
    require(t::accesses(p,p.code[0]).size()==3);
    // 5000+ operations collapse to a single pass, without algebraic reassociation.
    t::program chain{{v(3,4)},{{op::fill,0,t::none,t::none,1}}};
    for(int i=0;i<5000;++i)chain.code.push_back({op::scale,0,0,t::none,1});
    auto result=t::execute_reference(chain,{bind(3,d)});
    require(result.instructions==5001&&result.passes==1&&d[0]==1&&d[3]==1);
    // Copy preserves u32 bit patterns; arbitrary arithmetic on integer views rejects.
    uint32_t u[]={0xdeadbeef,0xffffffff},w[2]={};
    t::program cp{{v(5,2,0,t::dtype::u32),v(6,2,0,t::dtype::u32)},{{op::copy,1,0}}};
    t::execute_reference(cp,{bind(5,u,false),bind(6,w)});require(w[0]==u[0]&&w[1]==u[1]);
    cp.code={{op::add,1,0,0}};rejects([&]{t::compile(cp);});
    auto invalid=p;invalid.registers[2]=v(1,4,4);rejects([&]{t::compile(invalid);});
    invalid=p;invalid.code.push_back({op::add,2,0,99});rejects([&]{t::compile(invalid);});
    invalid=p;invalid.registers[1].shape={2,2,0,0};invalid.registers[1].rank=2;rejects([&]{t::compile(invalid);});
    invalid=p;invalid.code[3]={op::sum,0,0};rejects([&]{t::compile(invalid);});
    invalid=p;invalid.code[0].imm=1;rejects([&]{t::compile(invalid);});
    invalid=p;invalid.registers[0].address.offset=UINT64_MAX-3;rejects([&]{t::compile(invalid);});
    invalid=p;invalid.code.assign(t::max_instructions+1,p.code[0]);rejects([&]{t::compile(invalid);});
    // All bindings preflight before any writes, including a later destination.
    d[0]=99;bindings[3].writable=false;rejects([&]{t::execute_reference(p,bindings);});require(d[0]==99);
    bindings[3].writable=true;bindings[3].bytes=0;rejects([&]{t::execute_reference(p,bindings);});require(d[0]==99);
    bindings[3]=bind(4,s);bindings[1]=bind(2,a);rejects([&]{t::execute_reference(p,bindings);});require(d[0]==99);
    // Remaining primitive operations and exact in-place alias.
    t::program math{{v(3,4)},{{op::fill,0,t::none,t::none,4},{op::rsqrt,0,0},
        {op::mul,0,0,0},{op::div,0,0,0},{op::sub,0,0,0},{op::relu,0,0}}};
    t::execute_reference(math,{bind(3,d)});require(d[0]==0&&d[3]==0);
    math.code={{op::fill,0,t::none,t::none,1},{op::log,0,0}};
    t::execute_reference(math,{bind(3,d)});require(d[0]==0);
    // Matrix reference, explicit parallel reduction and binary fusion.
    uint16_t ma[6]={0x3c00,0x4000,0x4200,0x3c00,0x4000,0x4200};
    uint16_t mb[6]={0x3c00,0x3c00,0x3c00,0x3c00,0x3c00,0x3c00};
    float mc[4]={},sum[1]={};
    t::program m{{{{7,0,12},t::dtype::f16,2,{2,3,0,0}},{{8,0,12},t::dtype::f16,2,{3,2,0,0}},
        {{9,0,16},t::dtype::f32,2,{2,2,0,0}},v(10,1)},
        {{op::matmul,2,0,1},{op::scale,2,2,t::none,0.5f},{op::mul,2,2,2},{op::sum_parallel,3,2}}};
    auto mr=t::execute_reference(m,{bind(7,ma,false),bind(8,mb,false),bind(9,mc),bind(10,sum)});
    require(mr.passes==3&&mc[0]==9&&mc[3]==9&&sum[0]==36);
    m.code[0].matrix=roots::memory::assembly::matrix_route::tensor;rejects([&]{t::compile(m);});
    t::program reuse{{v(1,4),v(2,4),v(3,4)},{{op::add,2,0,1},{op::mul,2,2,1},{op::add,2,2,2}}};
    require(t::compile(reuse).passes.size()==1);
    auto rb=std::vector<t::host_binding>{bind(1,a,false),bind(2,b,false),bind(3,d)};
    t::execute_reference(reuse,rb,false);std::memcpy(before,d,sizeof(d));t::execute_reference(reuse,rb,true);
    require(std::memcmp(before,d,sizeof(d))==0);
    std::cout<<"typed registers, 5001 operations, fused/reference parity and fail-closed validation passed\n";
}
