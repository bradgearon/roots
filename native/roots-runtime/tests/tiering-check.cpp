#include <roots/roots.hpp>
#include <iostream>
namespace rt=roots::runtime;namespace m=rt::mixed;namespace t=rt::isa;namespace mem=roots::memory;
static void check(bool ok){if(!ok)throw std::runtime_error("tier contract");}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
struct Observed final:m::TensorProvider {
    m::MappedRamProvider ram;size_t calls=0;bool fail=false;
    bool supports(const m::Tensor& t,const std::vector<m::Binding>& b)const override{return ram.supports(t,b);}
    void execute(mem::fabric& f,const m::Tensor& t,const std::vector<m::Binding>& b)override{
        ++calls;if(fail)throw std::runtime_error("injected launch failure");ram.execute(f,t,b);
    }
};
int main()try{
    mem::fabric f;f.add_device("ram",std::make_shared<mem::ram_provider>(),1024);
    auto a=f.allocate("ram",16),b=f.allocate("ram",16);
    float input[]={1,2,3,4};f.upload(a,input,16);
    std::vector<m::Binding> bindings{{1,a,16,false},{2,b,16,true}};
    m::Tensor method{{{{{1,0,16},t::dtype::f32,1,{4,0,0,0}},{{2,0,16},t::dtype::f32,1,{4,0,0,0}}},{{t::op::scale,1,0,t::none,2}}}};
    std::vector<rt::MethodBinding> sig{{1,16,"ram",false},{2,16,"ram",true}};
    auto ref=std::make_shared<Observed>(),aot=std::make_shared<Observed>(),jit=std::make_shared<Observed>(),bad=std::make_shared<Observed>();
    // These are simulated tier costs and native labels, NOT GPU qualification.
    std::vector<rt::TierRoute> routes{{rt::Tier::reference,"ref",ref,10,0,true,true},
        {rt::Tier::native_aot,"ready",aot,5,0,true,true},
        {rt::Tier::native_jit,"hot",jit,1,20,true,false},
        {rt::Tier::native_jit,"unqualified",bad,0,0,false,true}};
    auto tier=std::make_shared<rt::TieredMethod>(rt::MethodIdentity{"weights:v1","f32:v1","ram:test"},
        method,sig,routes,rt::TierPolicy{rt::CompilationMode::hybrid,2,16});
    rt::TieredProvider provider({tier});rt::Runtime runtime;
    auto invoke=[&]{return runtime.execute_mixed(f,{method},bindings,{},&provider);};
    invoke();check(tier->last()->tier==rt::Tier::native_aot);
    invoke();check(tier->last()->tier==rt::Tier::native_aot);
    invoke();check(tier->last()->tier==rt::Tier::native_jit&&tier->last()->cold);
    invoke();check(!tier->last()->cold&&tier->successful_calls()==4&&bad->calls==0);
    float result[4];f.download(b,result,16);for(size_t i=0;i<4;++i)check(result[i]==2*input[i]);
    auto changed=method;changed.program.code[0].imm=3;
    check(!provider.supports(changed,bindings));
    jit->fail=true;rejects(invoke);check(tier->successful_calls()==4&&!tier->last()&&aot->calls==2);
    rt::TieredMethod strict({"v1","f32","ram"},method,sig,routes,{rt::CompilationMode::aot,0,16});
    strict.execute(f,method,bindings);check(strict.last()->tier==rt::Tier::native_aot);
    routes[1].ready=false;
    rt::TieredMethod unavailable({"v1","f32","ram"},method,sig,routes,{rt::CompilationMode::aot,0,16});
    check(!unavailable.supports(method,bindings));
    f.release(a);f.release(b);
    std::cout<<"roots_tiering=yes hot_promotion=yes strict_policy=yes no_retry=yes simulated_native_routes=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
