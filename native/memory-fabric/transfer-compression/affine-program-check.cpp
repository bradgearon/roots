#include "affine-program-fixture.h"
#include <iostream>
namespace p=roots::memory::affine::program;
namespace a=roots::memory::affine;
namespace f=a::bounded_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::invalid_argument&){ok=true;}require(ok,"expected RAG1 rejection");}
int main()try{
    auto plan=p::fixture::compiled();
    auto blob=p::serialize(plan);
    require(blob.size()==88&&p::serialize(p::deserialize(blob))==blob,"RAG1 canonical schedule");
    auto damaged=blob;damaged.pop_back();reject([&]{(void)p::deserialize(damaged);});
    damaged=blob;damaged[40]=255;reject([&]{(void)p::deserialize(damaged);});
    auto a0=f::matrix(),x=f::activation(),b=f::second();
    std::vector<const a::image*> weights{&a0,&b};
    auto result=p::execute_cpu(plan,weights,x);
    require(result.stages.size()==2&&result.output.count()==1,"RAG1 compiled graph output");
    require(std::fabs(result.output.at(0).real()-f::reference())<=result.output.transform().error_bound(),"RAG1 compiled reference bound");
    reject([&]{(void)p::execute_cpu(plan,{&b,&a0},x);});
    auto spec=plan.stages();spec[1].k=128;reject([&]{(void)p::plan(plan.input(),spec);});
    spec=plan.stages();spec[0].budget=0.00001;reject([&]{(void)p::execute_cpu(p::plan(plan.input(),spec),weights,x);});
    // Fixed bias must not change its real value across exponent choices.
    auto options=p::candidates(plan.stages()[0],-20,0.001);
    for(auto op:options)require(std::ldexp(double(op.bias),op.exponent)==std::ldexp(1.0,-6),"RAG1 real bias invariant");
    std::cout<<"rag_cpu_stages="<<result.stages.size()<<" schedule_bytes="<<blob.size()
             <<" first_exponent="<<result.stages[0].exponent<<" final_exponent="<<result.stages[1].exponent
             <<" error="<<result.output.transform().error_bound()<<" validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
