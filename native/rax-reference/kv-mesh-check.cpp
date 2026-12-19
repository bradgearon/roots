#include "kv-attention-index.h"
#include "kv-activity.h"
#include "kv-retrieval.h"
#include "kv-quantized-page.h"
#include "mesh-services.h"
#include <iostream>
#include <random>
#include <stdexcept>

namespace kv=roots::rax2::kv;
namespace att=roots::rax2::attention;
namespace ix=kv::index;
namespace q8=kv::quantized;
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static void near(double x,double y,double tolerance){require(std::abs(x-y)<=tolerance,"numeric mismatch");}
static double decoded(const q8::Block* row,std::size_t d){return double(row[d/q8::block_width].scale)*row[d/q8::block_width].codes[d%q8::block_width];}
int main()try{
    namespace svc=roots::rax2::mesh::services;
    const svc::Capabilities caps{84,32,32768,true,true};
    require(!svc::plan_tiles({2048,16,4,128,128},caps,false).matrix_value,"baseline value threshold changed");
    require(svc::plan_tiles({2048,16,4,128,128},caps,false,2048).matrix_value,"early matrix value not admitted");
    require(!svc::plan_tiles({2047,16,4,128,128},caps,false,2048).matrix_value,"early threshold underflow");
    require(!svc::plan_tiles({4096,16,4,128,128},caps,true,2048).matrix_value,"quantized value admitted");
    require(!svc::plan_tiles({4096,16,4,256,256},caps,false,2048).matrix_value,"unsupported width admitted");
    require(!svc::plan_tiles({4096,16,8,128,128},caps,false,2048).matrix_value,"unsupported grouping admitted");
    kv::PageId id{1,7,2,4,0,0};auto changed=id;++changed.generation;
    kv::PageDescriptor page{id,4,32,32,kv::Encoding::f16,kv::Encoding::f16,true,{100,256},{1000,256}},resolved;
    require(kv::retrieval::resolve(page,id,resolved),"sealed page resolution");
    require(!kv::retrieval::resolve(page,changed,resolved),"stale page resolved");
    page.keys.address=10000;require(kv::retrieval::resolve(page,id,resolved),"relocation changed identity");
    page.sealed=false;require(!kv::retrieval::resolve(page,id,resolved),"mutable page admitted");
    kv::arc::Sensitization heat(id);kv::arc::ActivityTrace trace{id,{},1,100,1,0.75,20};
    require(heat.observe(trace,16)&&heat.priority(1,16)>heat.priority(17,16),"decaying activity");
    require(!heat.observe(trace,16),"duplicate event admitted");trace.page=changed;++trace.tick;
    require(!heat.observe(trace,16),"stale activity admitted");
    // A cold but important page must still be evaluated; activity alone
    // never grants permission to omit. Test both exact and bounded routes.
    auto cold=id;auto hot=id;++hot.page;auto masked=id;masked.page+=2;
    double one[1]={1},minus[1]={-1};att::State important(1),irrelevant(1);
    important.add(0,one);irrelevant.add(-20,minus);
    std::vector<kv::retrieval::Candidate> candidates{{hot,-20,1e12},{cold,0,0},{masked,-ix::infinity,1e15}};
    auto fetch=[&](const kv::PageId& key){if(key==cold)return important;if(key==hot)return irrelevant;throw std::runtime_error("masked payload fetched");};
    auto exact=kv::retrieval::evaluate(candidates,1,1,0,0,fetch);
    auto bounded=kv::retrieval::evaluate(candidates,1,1,1e-7,0,fetch);
    require(exact.evaluated.size()==2&&bounded.evaluated.size()==1&&bounded.evaluated.front()==cold,"bound versus activity priority");
    require(std::abs(exact.state.finish()[0]-bounded.state.finish()[0])<=1e-7,"selection tolerance");
    near(ix::log_add(0,0),std::log(2.0),1e-12);
    std::mt19937 rng(37);std::uniform_real_distribution<double> random(-1,1);
    unsigned index_cases=0,q8_cases=0;
    for(int n:{1,17,128})for(int width:{1,33,64,129})for(double scale:{-0.5,0.0,0.5})for(double cap:{0.0,2.0}){
        ix::Bounds bounds(id,width);std::vector<double> query(width),key(width),value(3);att::State omitted(3),kept(3);
        for(auto& x:query)x=random(rng);
        for(int i=0;i<n;++i){
            for(auto& x:key)x=random(rng);
            for(auto& x:value)x=random(rng);
            bounds.add(key.data(),value.data(),value.size());double score=0;
            for(int d=0;d<width;++d)score+=scale*query[d]*key[d];
            if(cap>0)score=cap*std::tanh(score/cap);
            omitted.add(score-0.25,value.data());
        }
        const auto upper=bounds.log_mass_upper(id,query.data(),width,scale,cap,n,-0.25,1e-12);
        const auto actual=omitted.maximum+std::log(omitted.denominator);
        require(upper>=actual,"page bound violated");
        require(bounds.log_mass_upper(changed,query.data(),width,scale,cap,n,0)==ix::infinity,"stale bound admitted");
        double zeros[3]={0,0,0};kept.add(actual+4,zeros);
        const auto mass=ix::omitted_mass(kept,upper);require(mass>=1/(1+std::exp(4.0))-1e-12,"omitted mass underestimated");
        require(!ix::may_omit(kept,upper,bounds.value_norm,0,0),"exact path skipped live keys");
        require(!ix::may_omit(kept,ix::infinity,bounds.value_norm,100,0),"unknown bound skipped");
        require(ix::may_omit(kept,-ix::infinity,bounds.value_norm,0,0),"masked page not skipped");
        auto full=kept;full.merge(omitted);const auto o=full.finish();double error=0;for(double x:o)error=std::hypot(error,x);
        require(error<=2*bounds.value_norm*mass+1e-12,"local output bound violated");++index_cases;
        const int vd=width/2+1;const auto kb=q8::blocks(width),vb=q8::blocks(vd);
        std::vector<float> q(width),k(width),v(vd);std::vector<q8::Block> qp(kb),kp(n*kb),vp(n*vb);
        for(auto& x:q)x=float(random(rng));
        q8::prepare(q.data(),width,qp.data());
        std::vector<double> mask(n);att::State dense(vd);std::vector<double> expanded(vd);
        for(int i=0;i<n;++i){
            for(auto& x:k)x=float(random(rng));
            for(auto& x:v)x=float(random(rng));
            q8::prepare(k.data(),width,kp.data()+i*kb);q8::prepare(v.data(),vd,vp.data()+i*vb);
            mask[i]=(i%5==0&&i+1<n)?-ix::infinity:-0.125;
            double s=0;for(int d=0;d<width;++d)s+=decoded(qp.data(),d)*decoded(kp.data()+i*kb,d);
            near(s,q8::dot(qp.data(),kp.data()+i*kb,width),1e-10);
            s*=scale;if(cap>0)s=cap*std::tanh(s/cap);
            for(int d=0;d<vd;++d)expanded[d]=decoded(vp.data()+i*vb,d);
            dense.add(s+mask[i],expanded.data());
        }
        auto result=q8::evaluate(qp.data(),kp.data(),vp.data(),n,width,vd,mask.data(),scale,cap).finish();auto expected=dense.finish();
        for(int d=0;d<vd;++d)near(result[d],expected[d],1e-10);
        ++q8_cases;
    }
    std::cout<<"rax_kv_mesh_reference=pass index_cases="<<index_cases<<" quantized_cases="<<q8_cases<<" versioned_retrieval=yes activity_decay=yes bounded_selection=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
