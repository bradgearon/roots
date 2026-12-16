#include "kv-index-archive.h"
#include <chrono>
#include <iostream>
namespace kv=roots::rax2::kv;
namespace ix=kv::index;
namespace fs=std::filesystem;
static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
struct Temporary {
    fs::path path;
    ~Temporary(){std::error_code ec;fs::remove_all(path,ec);}
};
int main()try{
    Temporary dir{fs::temp_directory_path()/("roots-kv-index-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()))};
    const ix::PageIdentity identity{std::string(64,'a'),1,1};
    kv::PageDescriptor p{{1,3,1,2,0,0},2,3,2,kv::Encoding::f16,kv::Encoding::f16,true,{100,12},{200,8}};
    std::int64_t pos[]{5,6};
    double k[]{-1,2,4,3,-2,0},v[]{1,0,0,2};
    double q[]{1,-1,0.25};
    std::string digest;
    {
        ix::Archive a(dir.path,identity,8,32);
        auto first=a.prepare(p,pos,k,v);digest=first.content;
        require(a.misses()==1&&a.hits()==0,"cold index");
        require(first.bounds.low[0]==-1&&first.bounds.high[1]==2&&first.bounds.value_norm>=2,"metadata values");
        const auto expected=first.bounds.log_mass_upper(p.id,q,3,1,0,2,0,1e-12);
        q[0]=2;
        require(first.bounds.log_mass_upper(p.id,q,3,1,0,2,0,1e-12)!=expected,"query-independent metadata");
        a.checkpoint();require(a.healthy(),"archive health");
    }
    {
        ix::Archive a(dir.path,identity,8,32);
        require(a.restored()==1,"restart restore");
        p.id.owner=42;p.id.generation=9;p.keys.address=900;p.values.address=1000;
        auto restored=a.prepare(p,pos,k,v);
        require(a.hits()==1&&restored.content==digest&&restored.bounds.id==p.id,"relocation/restart rebind");
        auto old=p.id;--old.generation;
        require(restored.bounds.log_mass_upper(old,q,3,1,0,2,0)==ix::infinity,"stale generation");
        ++pos[1];require(a.prepare(p,pos,k,v).content!=digest,"position change");
        --pos[1];k[0]=8;require(a.prepare(p,pos,k,v).content!=digest,"key mutation");k[0]=-1;
        v[0]=9;require(a.prepare(p,pos,k,v).content!=digest,"value mutation");v[0]=1;
        p.sealed=false;
        bool rejected=false;try{(void)a.prepare(p,pos,k,v);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"mutable page admitted");p.sealed=true;
    }
    {
        ix::Archive a(dir.path,ix::PageIdentity{identity.model,2,1},8,32);
        require(a.restored()==0&&a.prepare(p,pos,k,v).content!=digest,"position policy isolation");
    }
    {
        ix::Archive a(dir.path,ix::PageIdentity{std::string(64,'b'),1,1},8,32);
        require(a.restored()==0&&a.prepare(p,pos,k,v).content!=digest,"model isolation");
    }
    std::cout<<"rax_kv_index_archive=pass restart=yes generation=yes content=yes policy=yes query_independent=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
