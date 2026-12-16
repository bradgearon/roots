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
    std::istringstream spec("zero blk.19.ffn_gate_up_exps.weight 118");
    auto intervention=Intervention::parse(spec);
    need(intervention.enabled()&&intervention.zero&&intervention.expert==118);
    Trace research(2);research.intervention=intervention;
    research.step(0);need(!research.intervention_target(intervention.binding));
    research.step(1);need(research.intervention_target(intervention.binding));
    need(!research.intervention_target("other"));
    bool rejected=false;
    try{std::istringstream invalid("zero binding -1");(void)Intervention::parse(invalid);}
    catch(const std::exception&){rejected=true;}
    need(rejected);
    research.intervention_visits=1;research.intervention_slots={4};
    research.intervention_zeroed=1;research.full_input={1,2};research.full_output={3,4};
    research.first_logits.push_back({1,2.5f,"A"});
    research.write("research_fixture",0,true);
    std::istringstream scan_plan("scan");
    auto scan=Intervention::parse(scan_plan);need(scan.enabled()&&scan.scan&&!scan.input_swap);
    std::istringstream input_plan("input blk.19.ffn_gate_up_exps.weight 3 1 -2 0.25");
    auto patch=Intervention::parse(input_plan);
    need(patch.enabled()&&patch.input_swap&&patch.replacement.size()==3&&patch.replacement[1]==-2);
    for(const auto* bad:{"scan extra","input b 2 1","input b 2 1 2 3","input b 0","input b 2 1 nan"}){
        bool invalid=false;
        try{std::istringstream line(bad);(void)Intervention::parse(line);}
        catch(const std::exception&){invalid=true;}
        need(invalid);
    }
    std::istringstream bridge_plan("bridge");
    auto bridge=Intervention::parse(bridge_plan);
    need(bridge.enabled()&&bridge.scan&&bridge.bridges&&!bridge.input_swap);
    Trace bridges(1);bridges.intervention=bridge;bridges.step(0);
    bridges.bridge_file="fixture.rxb";bridges.bridge_records=1;bridges.bridge_bytes=128;
    bridges.write("bridge_fixture",0,true);
    Trace layers(1);layers.intervention=scan;layers.step(0);
    layers.layer_inputs.push_back({"layer",{1,2,3}});
    layers.write("scan_fixture",0,true);
    std::cout<<"rax_cognition_trace_contract=yes steps=7 routed=yes intervention=yes scan=yes input_swap=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
