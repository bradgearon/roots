#pragma once
#include <roots/roots.hpp>
#include <iostream>
namespace roots::runtime::demo {
// Small explicit catalog, not a real model loader. Accept a bounded text
// program from the user; all it can address is this fixture.
inline int intent(std::string_view text,bool describe_only=false,const std::filesystem::path& aot={},bool plan_only=false){
    namespace l=language;namespace m=mixed;namespace mem=roots::memory;namespace t=isa;
    Runtime runtime;
    const l::Port a{l::Role::activation,"shared.embedding.v1",16},
        w1{l::Role::weight,"modelA.group1.v1",16},w2{l::Role::weight,"modelB.group2.v1",16},
        scalar{l::Role::scalar,"score.f32.v1",4};
    t::program stage{{{{1,0,16},t::dtype::f32,1,{4,0,0,0}},{{2,0,16},t::dtype::f32,1,{4,0,0,0}},
        {{3,0,16},t::dtype::f32,1,{4,0,0,0}}},{{t::op::mul,2,0,1}}};
    l::Catalog catalog{{{"input",1,a,"ram",true,false},{"weightA",2,w1,"ram",false,true,true},
        {"hidden",3,a,"ram",false,true},{"coldB",4,w2,"cold",true,false},
        {"weightB",5,w2,"ram",false,true},{"output",6,a,"ram",false,true}},
        {{"peerA",0,w1,"peerA"}},{{"modelA.group1",a,w1,a,stage},{"modelB.group2",a,w2,a,stage}},
        {{"peerA","ram",1000,2,true},{"cold","ram",2000,1,true}}};
    (void)scalar; // scalar contracts are available to registered scalar stages
    if(describe_only){std::cout<<l::describe(catalog);return 0;}
    auto prepared=runtime.prepare_intent(text,catalog);
    const auto& graph=prepared.plan;
    if(!aot.empty())runtime.emit_mixed_aot(prepared.lowered.program,aot);
    for(auto& d:prepared.lowered.decisions)std::cout<<"roots_intent_decision="<<d<<"\n";
    if(plan_only){
        std::cout<<"roots_intent_plan=yes nodes="<<graph.dependencies.nodes.size()
            <<" waves="<<graph.dependencies.waves.size()<<" tensor_work="<<graph.dependencies.work
            <<" transfer_bytes="<<prepared.transfer_bytes<<" outputs="<<prepared.lowered.outputs.size()<<"\n";return 0;
    }
    mem::fabric local,peer;
    local.add_device("ram",std::make_shared<mem::ram_provider>(),1024);
    local.add_device("cold",std::make_shared<mem::ram_provider>(),1024);
    peer.add_device("peer",std::make_shared<mem::ram_provider>(),1024);
    auto source=peer.allocate("peer",16);float two[]={2,2,2,2};peer.upload(source,two,16);
    mem::rpc::service service(peer);
    auto lease=service.grant("demo",source,16,std::chrono::seconds(30));
    std::vector<m::PeerSource> peers{{lease,16,[&](const std::vector<mem::rpc::packet>& requests){
        std::vector<mem::rpc::packet> replies;
        for(auto& p:requests)replies.push_back(service.handle("demo",p));return replies;
    },8,2}};
    std::vector<m::Binding> bindings;
    for(auto& b:catalog.buffers)bindings.push_back({b.object,local.allocate(b.endpoint,b.port.bytes),b.port.bytes,b.writable});
    float in[]={1,2,3,4},three[]={3,3,3,3};
    local.upload(bindings[0].base,in,16);local.upload(bindings[3].base,three,16);
    m::MappedRamProvider provider;
    auto invocation=runtime.execute_intent(local,prepared,bindings,&provider,peers);
    auto stats=invocation.stats;
    std::cout<<"roots_intent=yes nodes="<<stats.completed<<" waves="<<graph.dependencies.waves.size()
        <<" peer_bytes="<<stats.peer_bytes<<" moved_bytes="<<stats.moved_bytes<<" backend=ram_reference transport=in_process_rpc";
    // The user-provided program may not have written the output. Print
    // only when a full write to that object occurred.
    bool written=false;
    for(auto& n:graph.dependencies.nodes)for(auto& r:n.ranges)
        if(r.address.object==6&&r.mode!=m::access::read&&r.address.offset==0&&r.address.bytes==16)written=true;
    if(written&&(invocation.outputs.empty()||std::find(invocation.outputs.begin(),invocation.outputs.end(),6)!=invocation.outputs.end())){float out[4];local.download(bindings[5].base,out,16);
        std::cout<<" output="<<out[0]<<","<<out[1]<<","<<out[2]<<","<<out[3];}
    std::cout<<"\n";
    for(auto& b:bindings)local.release(b.base);peer.release(source);return 0;
}
inline constexpr std::string_view default_intent=
    "method chain src dst\ninvoke modelA.group1 src hidden\n"
    "invoke modelB.group2 hidden dst\nend\ncall chain input output\npublish output\n";
}
