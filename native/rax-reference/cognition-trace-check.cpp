#include "cognition-trace.h"
#include <iostream>
#include <iterator>
using namespace roots::rax2::cognition;
static void need(bool ok){if(!ok)throw std::runtime_error("cognition trace contract");}
int main(int argc,char** argv)try{
    need(argc==2&&Trace::path());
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
    Trace routed(1);routed.step(0);
    routed.add(12,256,256,5,"expert","input","output","key",true,true,x,y,1,2);
    routed.events[0].experts=128;routed.events[0].route_slots=8;
    const std::uint32_t ids[8]={9,2,5,2,8,1,4,3};
    routed.finish_routed(0,ids,8,true);
    need(routed.events[0].routing_ready&&routed.events[0].memo_hit&&routed.events[0].executable.empty());
    need(routed.events[0].expert_ids[0]==9&&routed.events[0].expert_ids[3]==2);
    routed.write("routed_fixture",1,true);
    routed.finish_routed(0,ids,8,false);need(routed.routing_failures==1);
    std::ifstream in(output,std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(in)),{});
    need(raw.find("\"submissions\":7")!=std::string::npos&&raw.find("\"input_slot\":1,\"output_slot\":2")!=std::string::npos);
    need(raw.find("weight\\\"")!=std::string::npos&&raw.find("\"x\":[1,1")!=std::string::npos);
    need(raw.find("\"expert_ids\":[9,2,5,2,8,1,4,3]")!=std::string::npos);
    need(raw.find("\"memo_hit\":true")!=std::string::npos);
    std::cout<<"rax_cognition_trace_contract=yes steps=7 routed=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
