#include "adaptive-rootsmap.h"
#include "tensor-projection-group.h"
#include "tensor-residency-plan.h"
#include "adaptive-device-plan.h"
#include <iostream>
#include <array>
using namespace roots::memory;
namespace ad=adaptive;
namespace t=compute::tensor;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
class fake_gpu final:public provider{
public:
    address_space space()const noexcept override{return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n)override{return std::make_unique<ram_allocation>(n);}
};
static void grouping(){
    t::program p;
    p.registers={
        {{1,0,128},t::dtype::f32,2,{1,32,0,0}},
        {{2,0,34},t::dtype::q8_0,2,{1,32,0,0}},
        {{3,0,4},t::dtype::f32,2,{1,1,0,0}},
        {{2,34,68},t::dtype::q8_0,2,{2,32,0,0}},
        {{3,4,8},t::dtype::f32,2,{1,2,0,0}},
        {{3,12,4},t::dtype::f32,2,{1,1,0,0}},
        {{2,102,34},t::dtype::q8_0,2,{1,32,0,0}}};
    p.code={{t::op::matmul_quantized,2,0,1},{t::op::matmul_quantized,4,0,3},{t::op::matmul_quantized,5,0,6}};
    auto g=t::lower_contiguous_q8_groups(p);
    CHECK(g.groups==1&&g.removed==2&&g.graph.code.size()==1);
    CHECK(t::validate(g.graph)==t::validate(p));
    auto resident=t::compile_residency(p,{{2,"weight",136}});
    auto hints=t::residency_lookahead(resident,0,3,136);
    CHECK(hints.size()==1&&hints[0].key=="weight"&&hints[0].first==0&&hints[0].last==2);
    CHECK(t::residency_lookahead(resident,0,3,135).empty());

    std::array<float,32> x{};for(size_t i=0;i<x.size();++i)x[i]=float(i+1)/32;
    std::array<unsigned char,136> w{};for(size_t i=0;i<4;++i){
        w[i*34]=0;w[i*34+1]=0x3c;
        for(size_t j=0;j<32;++j)w[i*34+2+j]=static_cast<unsigned char>(i+j);
    }
    std::array<float,4> a{},b{};
    auto bindings=[&](auto& out){return std::vector<t::host_binding>{
        {1,reinterpret_cast<unsigned char*>(x.data()),128,false},
        {2,w.data(),136,false},{3,reinterpret_cast<unsigned char*>(out.data()),16,true}};};
    t::execute_reference(p,bindings(a));t::execute_reference(g.graph,bindings(b));CHECK(a==b);
    // A gap or distinct source object is never silently repacked by lowering.
    auto gap=p;gap.registers[3].address.offset=36;
    CHECK(t::lower_contiguous_q8_groups(gap).groups==0);
    auto separate=p;separate.registers[3].address.object=4;
    CHECK(t::lower_contiguous_q8_groups(separate).groups==0);
    auto hazard=p;hazard.code.insert(hazard.code.begin()+1,{t::op::scale,2,2,t::none,2.f});
    CHECK(t::lower_contiguous_q8_groups(hazard).removed==1);
}
int main(int argc,char** argv)try{
    CHECK(argc==2);grouping();
    namespace fs=std::filesystem;auto dir=fs::absolute(fs::u8path(argv[1]));fs::create_directories(dir);
    striped::layout map;map.size=128;map.stripe=64;
    map.files={dir/"a.bin",dir/"b.bin"};map.regions={{0,0,64,0},{64,0,64,1}};
    for(unsigned i=0;i<2;++i){std::array<unsigned char,64> a{};a.fill(static_cast<unsigned char>(i+1));std::ofstream f(map.files[i],std::ios::binary|std::ios::trunc);f.write(reinterpret_cast<char*>(a.data()),a.size());CHECK(bool(f));}
    auto reader=std::make_shared<rootsmap_reader>(map,true,true);
    tiered_residency cache("ram",std::make_shared<ram_provider>(),128,"gpu",std::make_shared<fake_gpu>(),64);
    cache.register_source("immutable:v1",128,adaptive_rootsmap_loader(reader,64)).get();
    cache.register_region("a","immutable:v1",0,64).get();
    cache.register_region("b","immutable:v1",64,64).get();
    const ad::costs c{{1,1},{1,1}};
    auto choose=[&](double cpu,double gpu,bool qualified=true){
        auto check=[](fabric& f,const ad::views& v){CHECK(v.size()==1);std::array<unsigned char,64> a{};f.download(v[0].location,a.data(),a.size());CHECK(a[0]==1&&a[63]==1);};
        return std::vector<ad::route>{{"cpu",ad::tier::ram,cpu,0,0,true,check},{"gpu",ad::tier::device,gpu,0,0,qualified,check}};
    };
    std::string selected;
    auto run=[&](auto routes){
        ad::execute(cache,{"a"},std::move(routes),c,[&](const auto& r,const auto&){selected=r.name;}).get();
    };
    run(choose(10,1));CHECK(selected=="cpu");CHECK(reader->read_bytes()==64);
    run(choose(100,1));CHECK(selected=="gpu");CHECK(reader->read_bytes()==64);
    run(choose(10,1));CHECK(selected=="gpu");
    run(choose(10,1,false));CHECK(selected=="cpu");
    CHECK(!ad::prefetch(cache,"b",ad::tier::device).get());
    cache.trim(ad::tier::device).get();run(choose(100,1));
    CHECK(selected=="gpu"&&reader->read_bytes()==128);
    cache.invalidate("immutable:v1").get();
    CHECK(cache.stats().get().ram_bytes==0&&cache.stats().get().device_bytes==0);
    // Independently exercise two endpoints on the same owner fabric.
    fabric f;
    f.add_device("ram",std::make_shared<ram_provider>(),128);
    f.add_device("gpu0",std::make_shared<fake_gpu>(),128);
    f.add_device("gpu1",std::make_shared<fake_gpu>(),128);
    auto source=f.allocate("gpu1",64);std::array<unsigned char,64> data{};data.fill(7);
    f.upload(source,data.data(),data.size());
    std::vector<ad::device_input> inputs{{"immutable",64,{source}}};
    auto consume=[](fabric& m,const std::vector<address>& v){
        std::array<unsigned char,64> bytes{};m.download(v.at(0),bytes.data(),bytes.size());CHECK(bytes[0]==7&&bytes.back()==7);
    };
    std::vector<ad::device_link> links{{"gpu1","gpu0",{1,1},{}}};
    std::vector<ad::device_route> routes{{"gpu0","fast",1,0,0,0,true,0,consume},{"gpu1","resident",10,0,0,0,true,0,consume}};
    auto result=ad::execute_device(f,inputs,routes,links);CHECK(result.route_index==1&&result.move_bytes==0);
    routes[1].compute_us=100;
    result=ad::execute_device(f,inputs,routes,links);CHECK(result.route_index==0&&result.move_bytes==64);
    CHECK(f.stats("gpu0").allocated==0&&f.stats("gpu1").allocated==64);
    // An incomplete copy must never invoke the consumer or leak its destination.
    links[0].transfer=[](fabric&,const address&,const address&,bytes){return transfer_result{0,false};};
    bool failed=false;try{ad::execute_device(f,inputs,routes,links);}catch(const std::runtime_error&){failed=true;}
    CHECK(failed&&f.stats("gpu0").allocated==0);
    f.release(source);
    std::cout<<"adaptive_device_contract=yes residency_compiler=yes simulated_endpoints=yes\n";
    std::cout<<"adaptive_execution_contract=yes grouping_reference_parity=yes rootsmap_ram_reuse=yes qualified_route_selection=yes simulated_device=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
