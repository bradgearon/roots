#include <roots/roots.hpp>
#include <iostream>
namespace rt=roots::runtime;namespace l=rt::language;namespace m=rt::mixed;namespace t=rt::isa;namespace mem=roots::memory;
static void check(bool ok){if(!ok)throw std::runtime_error("intent contract");}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
int main(int argc,char** argv)try{
    check(argc==2);
    rt::Runtime runtime;
    const l::Port a{l::Role::activation,"shared.embedding.v1",16},w1{l::Role::weight,"modelA.group1.v1",16},w2{l::Role::weight,"modelB.group2.v1",16};
    t::program stage{{{{1,0,16},t::dtype::f32,1,{4,0,0,0}},{{2,0,16},t::dtype::f32,1,{4,0,0,0}},{{3,0,16},t::dtype::f32,1,{4,0,0,0}}},{{t::op::mul,2,0,1}}};
    l::Catalog catalog{{{"input",1,a,"ram",true,false},{"remote_weight",2,w1,"ram",false,true,true},
        {"hidden",3,a,"ram",false,true},{"local_weight",4,w2,"cold",true,false},
        {"second_weight",5,w2,"ram",false,true},{"output",6,a,"ram",false,true}},
        {{"peer_A",0,w1,"peerA"}},{{"modelA.group1",a,w1,a,stage},{"modelB.group2",a,w2,a,stage}},
        {{"peerA","ram",1000,2,true},{"cold","ram",2000,1,true}}};
    auto text="ensure remote_weight\nrun modelA.group1 input remote_weight hidden\nensure second_weight\nrun modelB.group2 hidden second_weight output";
    auto compiled=runtime.compile_intent(text,catalog);
    check(compiled.program.size()==4&&std::holds_alternative<m::PeerRead>(compiled.program[0])&&std::holds_alternative<m::Move>(compiled.program[2]));
    rejects([&]{runtime.compile_intent("run modelA.group1 input remote_weight output",catalog);});
    rejects([&]{runtime.compile_intent("move local_weight remote_weight",catalog);});
    rejects([&]{runtime.compile_intent("fetch evil remote_weight",catalog);});
    auto incompatible=catalog;incompatible.stages[1].input.contract="different.space";
    rejects([&]{runtime.compile_intent(text,incompatible);});
    auto bad=catalog;bad.stages[0].program.code[0].dst=0;
    rejects([&]{runtime.compile_intent(text,bad);});
    auto no_route=catalog;no_route.links[0].qualified=false;
    rejects([&]{runtime.compile_intent(text,no_route);});
    auto staged=catalog;
    staged.buffers[1].endpoint="gpu";staged.buffers[1].peer_ingress=false;
    staged.buffers.push_back({"stage_ram",7,w1,"ram",false,true,true});
    staged.links.push_back({"ram","gpu",12000,2,true});
    auto two_hop=runtime.compile_intent("ensure remote_weight",staged);
    check(two_hop.program.size()==2&&std::get<m::PeerRead>(two_hop.program[0]).destination.object==7&&
        std::get<m::Move>(two_hop.program[1]).destination.object==2);
    auto high="method chain src dst\ninvoke modelA.group1 src hidden\ninvoke modelB.group2 hidden dst\nend\ncall chain input output\npublish output";
    auto prepared=runtime.prepare_intent(high,catalog);
    check(prepared.lowered.program.size()==4&&prepared.transfer_bytes==32&&prepared.lowered.outputs==std::vector<uint64_t>{6});
    check(l::describe(catalog).find("stage modelA.group1")!=std::string::npos);
    rejects([&]{runtime.prepare_intent(high,catalog,{1,32,8});});
    rejects([&]{runtime.prepare_intent(high,catalog,{1000,31,8});});
    rejects([&]{runtime.prepare_intent("method loop x\ncall loop x\nend\ncall loop input",catalog);});
    rejects([&]{runtime.prepare_intent("invoke modelA.group1 input hidden\npublish output",catalog);});
    auto disk=catalog;
    disk.storage.push_back({"diskA",0,16,w1,"nvme"});
    disk.links.push_back({"nvme","ram",2000,0.1,true});
    auto storage_plan=runtime.prepare_intent(high,disk);
    check(std::holds_alternative<m::Read>(storage_plan.lowered.program[0])&&
        std::get<m::Read>(storage_plan.lowered.program[0]).offset==16);
    rejects([&]{runtime.prepare_intent("load unknown remote_weight",disk);});
    mem::fabric peer,local;
    peer.add_device("peer",std::make_shared<mem::ram_provider>(),1024);
    local.add_device("ram",std::make_shared<mem::ram_provider>(),1024);
    local.add_device("cold",std::make_shared<mem::ram_provider>(),1024);
    auto source=peer.allocate("peer",16);float two[]={2,2,2,2};peer.upload(source,two,16);
    mem::rpc::service service(peer);auto lease=service.grant("authorized",source,16,std::chrono::seconds(30));
    std::vector<m::PeerSource> peers{{lease,16,[&](const std::vector<mem::rpc::packet>& req){
        std::vector<mem::rpc::packet> out;for(auto& p:req)out.push_back(service.handle("authorized",p));return out;
    },8,2}};
    std::vector<m::Binding> bindings;
    for(auto& b:catalog.buffers)bindings.push_back({b.object,local.allocate(b.endpoint,b.port.bytes),b.port.bytes,b.writable});
    float input[]={1,2,3,4},three[]={3,3,3,3};local.upload(bindings[0].base,input,16);local.upload(bindings[3].base,three,16);
    m::MappedRamProvider cpu;
    auto wrong=bindings;wrong[1].base=bindings[3].base;
    rejects([&]{runtime.execute_intent(local,prepared,wrong,&cpu,peers);});
    auto invocation=runtime.execute_intent(local,prepared,bindings,&cpu,peers);
    check(invocation.outputs==std::vector<uint64_t>{6});auto stats=invocation.stats;
    check(stats.completed==4&&stats.peer_bytes==16&&stats.moved_bytes==16);
    float output[4];local.download(bindings[5].base,output,16);
    for(size_t i=0;i<4;++i)check(output[i]==6*input[i]);
    rejects([&]{runtime.execute_mixed(local,compiled.program,bindings,{},&cpu,peers);}); // one-use lease
    // Actual RootsMap path wins against the peer route. Immutable fixture
    // starts at a nonzero logical offset; no new lease is needed.
    auto dir=std::filesystem::absolute(std::filesystem::u8path(argv[1]));std::filesystem::create_directories(dir);
    mem::striped::layout map;map.size=32;map.stripe=32;
    map.files={dir/"weights.bin"};map.regions={{0,0,32,0}};
    float stored[]={0,0,0,0,2,2,2,2};
    {std::ofstream file(map.files[0],std::ios::binary|std::ios::trunc);file.write(reinterpret_cast<const char*>(stored),sizeof(stored));check(bool(file));}
    auto reader=std::make_shared<mem::rootsmap_reader>(map);
    auto disk_invocation=runtime.execute_intent(local,storage_plan,bindings,&cpu,{}, {reader});
    check(disk_invocation.stats.read_bytes==16&&disk_invocation.stats.peer_bytes==0&&reader->read_bytes()==16);
    local.download(bindings[5].base,output,16);for(size_t i=0;i<4;++i)check(output[i]==6*input[i]);
    for(auto& b:bindings)local.release(b.base);peer.release(source);
    std::cout<<"roots_intent=yes stages=2 peer_bytes=16 moved_bytes=16 parity=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
