#include "../src/kv/kv-metadata-store.h"
#include <chrono>
#include <iostream>
namespace kv=roots::rax2::kv;
static void need(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main()try{
    namespace fs=std::filesystem;
    auto dir=fs::temp_directory_path()/("roots-kv-metadata-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup{fs::path p;~Cleanup(){std::error_code e;fs::remove_all(p,e);}} cleanup{dir};
    std::string model(64,'a');
    kv::DurablePageKey key{},unknown{};key[0]=1;unknown[0]=2;
    kv::PageId id{1,7,2,4,0,0};
    kv::PageDescriptor p{id,1,2,2,kv::Encoding::f16,kv::Encoding::f16,true,{100,16},{200,16}};
    kv::index::Bounds b(id,2);double k[]={-1,2},v[]={3,4};b.add(k,v,2);
    kv::arc::Sensitization h(id);
    need(h.observe({id,{},1,9,1,0.75,20},16),"activity");
    {
        kv::MetadataStore m(dir,model,4096);
        need(m.remember(key,p,b,h,1,16),"remember");
        auto changed=p;++changed.id.generation;
        need(!m.remember(key,changed,b,h,1,16),"stale bounds accepted");
        need(m.checkpoint(),"checkpoint queue");
    }
    {
        kv::MetadataStore m(dir,model,4096);
        need(m.size()==1,"restore count");
        auto moved=p;moved.id.owner=2;++moved.id.generation;moved.keys.address=999;
        kv::arc::Sensitization restored(moved.id);
        need(m.restore_activity(key,moved,100,restored),"restore activity");
        need(restored.observations==1&&restored.mass==0.75&&restored.tick==100,"restore fields");
        need(!m.find(unknown,moved),"wrong content identity");
        need(!m.matches_live_bounds(key,moved,b),"old generation accepted");
        kv::index::Bounds actual(moved.id,2);actual.add(k,v,2);
        need(m.matches_live_bounds(key,moved,actual),"validated bounds");
        need(m.erase(key)&&m.checkpoint(),"retire");
    }
    {kv::MetadataStore m(dir,model,4096);need(m.size()==0,"durable retirement");}
    std::cout<<"roots_kv_metadata_persistence=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
