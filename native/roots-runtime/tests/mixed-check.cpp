#include <roots/roots.hpp>
#include <iostream>
namespace rt=roots::runtime;namespace m=rt::mixed;namespace mem=roots::memory;namespace t=rt::isa;
static void check(bool ok){if(!ok)throw std::runtime_error("mixed check");}
template<class F> static void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
struct Cpu final:m::TensorProvider {
    bool supports(const m::Tensor&,const std::vector<m::Binding>& b)const override{
        return std::all_of(b.begin(),b.end(),[](auto& x){return x.base.space==mem::address_space::system_memory;});
    }
    void execute(mem::fabric& f,const m::Tensor& t,const std::vector<m::Binding>& b)override{
        std::vector<mem::fabric::native_binding> req;
        for(auto x:b)req.push_back({x.base,x.extent,x.writable});
        f.with_allocations(req,[&](auto& spans){
            std::vector<rt::isa::host_binding> host;
            for(size_t i=0;i<b.size();++i){
                auto* ptr=spans[i].data->direct_host_destination(spans[i].offset,spans[i].length);
                if(!ptr)throw std::runtime_error("missing mapped RAM");
                host.push_back({b[i].object,static_cast<unsigned char*>(ptr),b[i].extent,b[i].writable});
            }
            rt::isa::execute_reference(t.program,host,t.fuse);
            for(size_t i=0;i<b.size();++i)if(b[i].writable)spans[i].data->finish_mapped_write();
        });
    }
};
int main(int argc,char** argv)try{
    check(argc==2);
    auto dir=std::filesystem::u8path(argv[1]);std::filesystem::create_directories(dir);
    // A constant RCP page representing f32 2.0, already compressed on disk.
    uint32_t raw[]={std::bit_cast<uint32_t>(2.f),0,0,0};
    mem::striped::layout map;map.size=16;map.stripe=16;
    map.files={dir/"one.bin"};map.regions={{0,0,16,0}};
    {std::ofstream out(map.files[0],std::ios::binary|std::ios::trunc);out.write(reinterpret_cast<char*>(raw),sizeof(raw));check(bool(out));}
    auto reader=std::make_shared<mem::rootsmap_reader>(map);
    mem::fabric owner;owner.add_device("ram",std::make_shared<mem::ram_provider>(),65536);
    std::vector<m::Binding> bindings;
    auto alloc=[&](uint64_t id,uint64_t size){auto a=owner.allocate("ram",size);bindings.push_back({id,a,size,true});return a;};
    alloc(1,16);alloc(2,16);alloc(3,16);auto result=alloc(4,16);
    auto w=rt::rct::pack(std::vector<rt::rct::I>{-2,3,1},1,4),x=rt::rct::pack(std::vector<rt::rct::I>{4,-1,2},-1,4);
    auto wa=alloc(5,w.data.size()*8),xa=alloc(6,x.data.size()*8),da=alloc(7,16);
    owner.upload(wa,w.data.data(),w.data.size()*8);owner.upload(xa,x.data.data(),x.data.size()*8);
    t::program tp{{{{3,0,16},t::dtype::f32,1,{4,0,0,0}},{{4,0,16},t::dtype::f32,1,{4,0,0,0}}},{{t::op::scale,1,0,t::none,3}}};
    m::Program prog={m::Read{0,0,{1,0,16}},m::Unpack{4,{0,1},{1,0,8},{1,8,8},std::nullopt,{2,0,16}},
        m::Move{{2,0,16},{3,0,16}},m::Tensor{tp},m::Dot{{4},w.d,x.d,{5,0,w.data.size()*8},{6,0,x.data.size()*8},{7,0,16}}};
    auto plan=m::compile(prog);check(plan.dependencies.waves.size()==4&&plan.dependencies.waves[0].size()==2);
    check(plan.dependencies.nodes[1].predecessors==std::vector<size_t>{0});
    Cpu cpu;auto stats=m::execute(owner,prog,bindings,{reader},&cpu);
    check(stats.completed==5&&stats.read_bytes==16&&stats.moved_bytes==16);
    float out[4];owner.download(result,out,sizeof(out));for(float v:out)check(v==6);
    int64_t dot[2];owner.download(da,dot,sizeof(dot));check(dot[0]==-9&&dot[1]==0);
    auto before=reader->read_bytes();auto bad=bindings;bad[3].writable=false;
    rejects([&]{m::execute(owner,prog,bad,{reader},&cpu);});check(reader->read_bytes()==before);
    bad=bindings;bad[3].base=bad[2].base;
    rejects([&]{m::execute(owner,prog,bad,{reader},&cpu);});check(reader->read_bytes()==before);
    rejects([&]{m::execute(owner,prog,bindings,{reader});});check(reader->read_bytes()==before);
    for(auto b:bindings)owner.release(b.base);
    std::cout<<"mixed RootsMap/RCP/transfer/tensor/RCT parity passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
