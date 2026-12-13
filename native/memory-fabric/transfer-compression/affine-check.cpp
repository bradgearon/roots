#include "affine-assembly.h"
#include <iostream>
using namespace roots::memory::affine;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F f){bool ok=false;try{f();}catch(const std::exception&){ok=true;}require(ok,"expected rejection");}
int main()try{
    const std::vector<float> f{1.25f,1.5f,1.75f,2.0f};
    auto a=image::exact_floats(f);
    require(a.transform().get().exponent==-2&&a.descriptors()[0].base==5&&a.descriptors()[0].stride==1,"exact floating grid");
    require(a.descriptors()[0].bits==4&&a.transform().error_bound()==0,"exact nibble");
    const auto payload=a.payload();
    a.mul_dyadic(-3,-1);a.add_float(0.25f);
    require(a.payload()==payload,"metadata only");
    for(word i=0;i<f.size();++i)require(a.at(i).real()==-1.5*double(f[i])+0.25,"floating restore");
    const auto b=image::exact_floats(f);
    double oracle=0,s=0;
    for(word i=0;i<f.size();++i){oracle+=a.at(i).real()*double(f[i]);s+=a.at(i).real();}
    require(dot(a,b).real()==oracle&&a.sum().real()==s,"affine dot/sum offset correction");
    auto g=image::pack({-20,-10,0,10,20});
    require(g.descriptors()[0].stride==10&&g.at(4).grid==20,"GCD stride");
    auto constant=image::pack({-5,-5,-5});
    require(constant.payload().empty()&&constant.sum().grid==-15,"constant");
    require(dot(constant,constant).grid==75,"constant dot");
    g.mul_grid(0);g.add_grid(-7);require(g.sum().grid==-35,"zero multiplier");
    std::vector<std::int32_t> wide(257);
    for(word i=0;i<wide.size();++i)wide[i]=std::int32_t(i%256)-120;
    auto w=image::pack(wide);require(w.descriptors()[0].bits==8,"byte packing");
    integer expected=0;for(auto x:wide)expected+=integer(x)*x;
    require(dot(w,w).grid==expected&&w.at(256).grid==wide[256],"byte tail dot");
    auto q=image::floats({0.1f,-0.2f,0.9f},-3,false);
    auto q2=image::floats({0.31f,0.7f,-0.4f},-3,false);
    const double ref=double(0.1f)*double(0.31f)+double(-0.2f)*double(0.7f)+double(0.9f)*double(-0.4f);
    require(std::fabs(dot(q,q2).real()-ref)<=dot_error_bound(q,q2),"quantized dot error bound");
    q.mul_dyadic(-3,-1);require(q.transform().error_bound()==0.09375,"error propagation");
    auto tiny=image::exact_floats({0,std::ldexp(1.0f,-149),std::ldexp(1.0f,-148)});
    require(tiny.transform().get().exponent==-149&&tiny.at(2).real()==std::ldexp(1.0,-148),"subnormal exact shift");
    reject([]{(void)image::floats({0.1f},-2,true);});
    reject([]{(void)image::exact_floats({(std::numeric_limits<float>::infinity)()});});
    reject([]{(void)image::pack({0,1,256});});
    reject([]{auto t=image::pack({2147483647,2147483647,2147483647});(void)dot(t,t);});
    auto t=image::pack({1,2,3});
    reject([&]{t.mul_dyadic(2,1000);});require(t.at(2).grid==3,"failed transform atomic");
    std::cout<<"RAC1 CPU exact integer and floating affine algebra validated\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
