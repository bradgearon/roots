#include "tensor-subgraph.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
#include "tensor-cuda-executor.h"
#endif
namespace t=roots::memory::compute::tensor;
using t::op;
static void check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
template<class F>static void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
struct object {std::vector<unsigned char> data;bool writable;};
struct fixture {
    t::program p;
    std::vector<object> objects;
    uint16_t add(t::dtype type,uint64_t rows,uint64_t width,bool writable){
        uint64_t n=rows*width;
        uint64_t bytes=type==t::dtype::q4_k?n/256*144:n*t::element_bytes(type);
        uint16_t idx=static_cast<uint16_t>(objects.size());
        p.registers.push_back({{uint64_t(idx)+1,0,bytes},type,2,{rows,width,0,0}});
        objects.push_back({std::vector<unsigned char>(size_t(bytes),0),writable});return idx;
    }
    void f32(uint16_t id,uint64_t k,float x){t::write_f32(objects.at(id).data.data(),k,x);}
    void q4_block(uint16_t id,uint64_t block,uint16_t d,uint16_t dm,const std::array<unsigned,8>& sc,
                  const std::array<unsigned,8>& mn,unsigned seed){
        auto* b=objects.at(id).data.data()+block*144;
        std::memcpy(b,&d,2);std::memcpy(b+2,&dm,2);
        for(unsigned j=0;j<4;++j){
            b[4+j]=static_cast<unsigned char>((sc[j]&63)|((sc[j+4]>>4)<<6));
            b[8+j]=static_cast<unsigned char>((mn[j]&63)|((mn[j+4]>>4)<<6));
            b[12+j]=static_cast<unsigned char>((sc[j+4]&15)|((mn[j+4]&15)<<4));
        }
        for(unsigned j=0;j<128;++j){
            unsigned k=(j/32)*64+j%32;
            b[16+j]=static_cast<unsigned char>(((k+seed)%16)|(((k+32+seed+1)%16)<<4));
        }
    }
    std::vector<t::host_binding> bindings(std::vector<object>& data)const{
        std::vector<t::host_binding> result;
        for(size_t k=0;k<data.size();++k)result.push_back({uint64_t(k)+1,data[k].data.data(),data[k].data.size(),data[k].writable});
        return result;
    }
    float value(const std::vector<object>& data,uint16_t id,uint64_t k)const{return t::read_f32(data[id].data.data(),k);}
};
static void near(float a,float b,const char* message,float tol=0.0005f){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol*(1+std::abs(b))){
        std::cerr<<message<<" actual="<<a<<" expected="<<b<<std::endl;throw std::runtime_error(message);
    }
}
static std::vector<object> run(fixture& f,const char* label){
    auto graph=t::plan_subgraph(f.p);auto scheduled=t::schedule_subgraph(f.p);
    auto ref=f.objects,linear=f.objects;
    t::execute_reference(f.p,f.bindings(linear),false);
    t::execute_reference(scheduled,f.bindings(ref),true);
    for(size_t r=0;r<ref.size();++r)check(ref[r].data==linear[r].data,"scheduled CPU parity");
    std::cout<<label<<" instructions="<<f.p.code.size()<<" passes="<<graph.nodes.size()<<" waves="<<graph.waves.size()
        <<" work="<<graph.work<<" cpu_validated=yes"<<std::endl;
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
    using namespace roots::memory;
    auto ctx=std::make_shared<native_cuda_context>();
    fabric mem;mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),64ull*1024*1024);
    std::vector<address> addresses;std::vector<t::cuda_binding> bindings;
    for(size_t r=0;r<f.objects.size();++r){
        const auto& o=f.objects[r];auto a=mem.allocate("gpu",o.data.size());addresses.push_back(a);
        mem.upload(a,o.data.data(),o.data.size());bindings.push_back({uint64_t(r)+1,a,o.data.size(),o.writable});
    }
    t::cuda_executor exec(ctx);
    for(auto route:{t::cuda_route::interpreter,t::cuda_route::compiled}){
        for(size_t r=0;r<f.objects.size();++r)if(f.objects[r].writable)
            mem.upload(addresses[r],f.objects[r].data.data(),f.objects[r].data.size());
        auto stats=exec.execute(mem,scheduled,bindings,route,true);
        check(stats.payload_h2d==0&&stats.payload_d2h==0,"resident compute transfers");
        for(size_t r=0;r<ref.size();++r){
            std::vector<unsigned char> actual(ref[r].data.size());mem.download(addresses[r],actual.data(),actual.size());
            if(!ref[r].writable){check(actual==ref[r].data,"immutable input changed");continue;}
            for(uint64_t k=0;k<f.p.registers[r].elements();++k)
                near(t::read_f32(actual.data(),k),t::read_f32(ref[r].data.data(),k),label);
        }
        std::cout<<label<<" route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
            <<" launches="<<stats.launches<<" quantized_projections="<<stats.quantized_projections
            <<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
            <<" payload_h2d=0 payload_d2h=0 gpu_validated=yes"<<std::endl;
    }
    for(auto a:addresses)mem.release(a);
#endif
    return ref;
}
int main(){
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
#endif
    try{
        // Independent fixture covers high scale/min bits, all 8 groups,
        // both nibble halves, block and row boundaries, multi-token projection.
        fixture q;
        auto w=q.add(t::dtype::q4_k,2,512,false),a=q.add(t::dtype::f32,2,512,false);
        auto d=q.add(t::dtype::f32,2,512,true),y=q.add(t::dtype::f32,2,2,true);
        const std::array<unsigned,8> sc{1,8,15,22,29,36,43,50},mn{2,7,12,17,22,27,32,37};
        for(unsigned b=0;b<4;++b)q.q4_block(w,b,0x3800,0x3400,sc,mn,b);
        for(uint64_t k=0;k<1024;++k)q.f32(a,k,float(int(k%13)-6)/64);
        q.p.code={{op::dequant_q4_k,d,w},{op::matmul_q4_k,y,a,w}};
        auto qr=run(q,"q4_k");
        for(unsigned k=0;k<1024;++k){
            unsigned j=k%256,g=j/32,block=k/256;
            unsigned nib=(j+block+((j&32)?1:0))%16;
            float expected=0.5f*float(sc[g]*nib)-0.25f*float(mn[g]);
            check(q.value(qr,d,k)==expected,"packed Q4_K decoder");
        }
        for(unsigned row=0;row<2;++row)for(unsigned col=0;col<2;++col){
            float expected=0;for(unsigned k=0;k<512;++k)
                expected=std::fma(q.value(q.objects,a,row*512+k),q.value(qr,d,col*512+k),expected);
            check(q.value(qr,y,row*2+col)==expected,"direct Q4_K projection");
        }
        auto invalid=q.p;invalid.registers[w].address.bytes-=2;rejects([&]{t::validate(invalid);});
        invalid=q.p;invalid.registers[w].shape[1]=511;rejects([&]{t::validate(invalid);});
        // Actual normalized gated MLP with independent projections.
        fixture f;
        auto input=f.add(t::dtype::f32,2,256,false),norm=f.add(t::dtype::f32,2,256,true);
        auto gw=f.add(t::dtype::q4_k,256,256,false),uw=f.add(t::dtype::q4_k,256,256,false),dw=f.add(t::dtype::q4_k,256,256,false);
        auto gate=f.add(t::dtype::f32,2,256,true),up=f.add(t::dtype::f32,2,256,true),
            projected=f.add(t::dtype::f32,2,256,true),out=f.add(t::dtype::f32,2,256,true);
        auto nw=f.add(t::dtype::f32,1,256,false);f.p.registers[nw].rank=1;f.p.registers[nw].shape={256,0,0,0};
        for(uint64_t k=0;k<512;++k)f.f32(input,k,float(int(k%31)-15)/32);
        for(uint64_t k=0;k<256;++k)f.f32(nw,k,0.5f+float(k%7)/16);
        std::array<unsigned,8> one{1,1,1,1,1,1,1,1},zero{};
        for(unsigned k=0;k<256;++k){f.q4_block(gw,k,0x1c00,0,one,zero,k);
            f.q4_block(uw,k,0x1c00,0,one,zero,k+3);f.q4_block(dw,k,0x1c00,0,one,zero,k+5);}
        t::append_feed_forward(f.p,{input,norm,gw,uw,dw,gate,up,projected,out,nw});
        auto g=t::plan_subgraph(f.p);
        check(g.nodes.size()==7&&g.nodes[1].wave==g.nodes[2].wave,"independent projection waves");
        auto fr=run(f,"feed_forward");
        for(uint64_t k=0;k<512;++k)near(f.value(fr,out,k),f.value(f.objects,input,k)+f.value(fr,projected,k),"residual");
        auto bad=f.p;bad.code.clear();rejects([&]{t::append_feed_forward(bad,{input,norm,gw,uw,dw,gate,gate,projected,out,nw});});
        // Interleaved RoPE, explicit causal additive mask, stable softmax,
        // and rectangular Q*K^T / P*V attention. Two queries, three keys.
        fixture att;
        auto raw=att.add(t::dtype::f32,2,4,false),table=att.add(t::dtype::f32,2,4,false),qq=att.add(t::dtype::f32,2,4,true);
        auto kk=att.add(t::dtype::f32,3,4,false),vv=att.add(t::dtype::f32,3,2,false);
        auto scores=att.add(t::dtype::f32,2,3,true),mask=att.add(t::dtype::f32,2,3,false),output=att.add(t::dtype::f32,2,2,true);
        for(unsigned i=0;i<8;++i){att.f32(raw,i,float(i+1)/8);att.f32(table,i,i%2?1.0f:0.0f);}
        for(unsigned i=0;i<12;++i)att.f32(kk,i,float(int(i%5)-2)/4);
        for(unsigned i=0;i<6;++i)att.f32(vv,i,float(i+1)/4);
        att.f32(mask,2,-std::numeric_limits<float>::infinity());
        att.p.code={{op::rope,qq,raw,table}};
        t::append_attention(att.p,{qq,kk,vv,scores,output,mask});
        auto ar=run(att,"attention");
        for(unsigned i=0;i<8;i+=2){near(att.value(ar,qq,i),-att.value(att.objects,raw,i+1),"RoPE x");
            near(att.value(ar,qq,i+1),att.value(att.objects,raw,i),"RoPE y");}
        for(unsigned row=0;row<2;++row){
            float total=0;for(unsigned k=0;k<3;++k)total+=att.value(ar,scores,row*3+k);
            near(total,1,"softmax row sum");
        }
        check(att.value(ar,scores,2)==0,"masked probability");
        // Range hazards include distinct register IDs sharing a physical object.
        t::program hazard{{{{1,0,16},t::dtype::f32,1,{4,0,0,0}},{{1,8,16},t::dtype::f32,1,{4,0,0,0}}},
            {{op::fill,0,t::none,t::none,1},{op::fill,1,t::none,t::none,2}}};
        auto hg=t::plan_subgraph(hazard);
        check(hg.nodes[1].wave==1&&hg.nodes[1].predecessors==std::vector<size_t>{0},"WAW overlapping views");
        std::cout<<"transformer ISA and subgraph validation passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
