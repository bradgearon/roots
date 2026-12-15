#include "cognition-trace.h"
#include <iostream>
#include <iterator>
using namespace roots::rax2::cognition;
static void need(bool ok){if(!ok)throw std::runtime_error("cognition trace contract");}
int main(int argc,char** argv)try{
    need(argc==2&&Trace::path(),"trace fixture path");
    const auto output=std::filesystem::path(argv[1]);
    std::error_code ec;std::filesystem::remove(output,ec);
    Trace t(4);Sample x{},y{};x.fill(1);y.fill(-1);
    int a=0,b=0;
    {Scope scope(t);need(active==&t);
        for(std::size_t i=0;i<7;++i){
            t.step(i);need(t.want_samples()==(i>=3&&i<=5));
            const auto ai=t.tensor(&a),bi=t.tensor(&b);
            need(ai==1&&bi==2&&t.tensor(&a)==ai);
            t.add(12,256,256,6,"weight\"","input","output","key",false,t.want_samples(),x,y,ai,bi);
        }
    }
    need(!active&&t.steps==7&&t.events.size()==7&&!t.dropped&&!t.sample_failures);
    t.write("fixture",7,true);
    std::ifstream in(output,std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)),{});
    need(raw.find("\"submissions\":7")!=std::string::npos&&raw.find("\"input_slot\":1,\"output_slot\":2")!=std::string::npos);
    need(raw.find("weight\\\"")!=std::string::npos&&raw.find("\"x\":[1,1")!=std::string::npos);
    std::cout<<"rax_cognition_trace_contract=yes steps=7\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
