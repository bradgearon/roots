#include "compute-operations.h"
#include "vulkan-operation-catalog.h"
#include <iostream>
#include <set>
using namespace roots::memory;
namespace c=compute;
static void require(bool ok){if(!ok)throw std::runtime_error("compute contract check failed");}
template<class F> static void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught);}
struct test_backend final:c::backend{
    bool scalar=true,matrix=false,fail=false;unsigned calls=0;
    std::string_view name() const noexcept override{return "test";}
    bool supports(const c::request&,c::acceleration a) const override{return a==c::acceleration::matrix?matrix:scalar;}
    void execute(const c::request&,c::acceleration) override{++calls;if(fail)throw std::runtime_error("submitted failure");}
};
int main(){
    std::set<std::string_view> unique;
    for(auto s:c::vulkan_sources)require(unique.insert(s.name).second);
    require(unique.size()==155&&c::find_vulkan_source("flash_attn_cm2.comp")->group==c::family::attention);
    require(!c::find_vulkan_source("unknown.comp"));
    auto a=c::lower({1,0,64},{{assembly::opcode::add,5},{assembly::opcode::mul,3}});
    require(std::get<c::affine_u32>(a.work).transform.apply(7)==36);
    require(c::validate(a).front().mode==c::access::read_write);
    test_backend scalar,tensor;tensor.matrix=true;tensor.scalar=false;
    std::vector<c::backend*> backends{&scalar,&tensor};
    require(c::execute(a,backends).provider==&scalar);
    auto m=c::lower({1,0,512},{2,0,512},{3,0,1024},{16,16,16},assembly::matrix_route::automatic);
    require(c::validate(m).size()==3);
    require(c::execute(m,backends).provider==&tensor);
    require(c::select(m,{&scalar}).provider==&scalar);
    m.route=c::preference::matrix;rejects([&]{c::select(m,{&scalar});});
    m.route=c::preference::automatic;tensor.fail=true;
    rejects([&]{c::execute(m,backends);});require(scalar.calls==1&&tensor.calls==2);
    auto bad=m;std::get<c::gemm_f16_f32>(bad.work).c={1,0,1024};
    rejects([&]{c::validate(bad);});
    bad=m;std::get<c::gemm_f16_f32>(bad.work).a.bytes=510;
    rejects([&]{c::validate(bad);});
    rejects([&]{c::validate(c::lower({1,UINT64_MAX-3,8},{{assembly::opcode::add,1}}));});
    std::cout<<"155 shader sources, portable lowering, range and route checks passed\n";
}
