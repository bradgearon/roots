#include "affine-assembly.h"
#include "../../computational-tensor/resident-graph.h"
#include <iostream>
namespace a=roots::memory::affine;
namespace r=roots::rct::assembly;
namespace c=roots::memory::compression;
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
int main()try{
    constexpr unsigned rows=256,k=256;
    rvq::Shape s{rows,k,4,0};
    std::vector<rvq::I8> dict(s.entries()*4,0),residual(64,0);
    const std::int32_t pattern[4]={-3,1,2,5};
    for(unsigned i=0;i<4;++i)dict[4+i]=rvq::I8(pattern[i]);
    std::vector<rvq::U16> scales(rows*s.tiles(),rvq::U16(256u<<7));
    std::vector<rvq::U8> codes(rows*s.tiles()*s.base_bytes(),0x11),extra;
    auto rv=r::bind(s,dict,residual,scales,codes,extra);
    require(rv.codes.compressed,"merged RCP RVQ path");
    std::vector<std::int32_t> weights(rows*k),activation(k);
    std::vector<double> x(k);
    for(unsigned j=0;j<k;++j){activation[j]=int(j%17)-8;x[j]=activation[j];}
    for(unsigned i=0;i<weights.size();++i)weights[i]=pattern[i%4];
    auto w=a::image::pack(weights,0,0,true),ax=a::image::pack(activation,0,0,true);
    const auto rv_out=r::project_float(rv,x,false);
    const auto rac_out=a::matvec(w,rows,k,ax);
    for(unsigned i=0;i<rows;++i)require(rv_out[i]==rac_out[i].real(),"RVQ/RAC exact dyadic projection");
    auto wrapped=c::execute(c::pack_u32{c::word(w.payload().size())},w.payload());
    auto restored=c::execute(c::unpack_u32{0,c::page_count(wrapped.words)},wrapped);
    auto reloaded=a::image::from_packed(w.count(),0,0,w.descriptors(),std::move(restored));
    auto result=a::matvec(reloaded,rows,k,ax);
    for(unsigned i=0;i<rows;++i)require(result[i].grid==rac_out[i].grid,"RCP/RAC transport parity");
    std::vector<std::int32_t> h(rows);
    for(unsigned i=0;i<rows;++i)h[i]=std::int32_t(rv_out[i]);
    auto hidden=a::image::pack(h,0,0,true);
    const auto next=a::matvec(w,rows,k,hidden);
    const auto ref=r::project_float(rv,rv_out,false);
    for(unsigned i=0;i<rows;++i)require(ref[i]==next[i].real(),"cross-codec CPU stage parity");
    std::cout<<"merged_codec_contract=yes rcp_rvq_bytes="<<rv.bytes()
             <<" rac_bytes="<<w.resident_bytes()<<" transport_payload_bytes="<<wrapped.bytes()
             <<" cpu_cross_codec_chain=yes validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
