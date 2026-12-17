#include "kv-index-archive.h"
#include "kv-live-cache.h"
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
    // The sealed-page service uses the same RAX archive writer for exact
    // query-dependent states and independent Arc activity. Restore must
    // rebind content to the current owner generation, not a saved pointer.
    namespace live=kv::live_cache;
    namespace att=roots::rax2::attention;
    const auto root=dir.path/"live";
    double mask[]{0,-0.25};
    auto compute=[&](){
        att::State state(p.value_dims);
        for(unsigned t=0;t<p.tokens;++t){
            double score=0;
            for(unsigned d=0;d<p.key_dims;++d)score+=q[d]*k[t*p.key_dims+d];
            state.add(score+mask[t],v+t*p.value_dims);
        }
        return state;
    };
    auto unexpected=[]()->att::State{throw std::runtime_error("exact memo missed");};
    std::vector<double> expected;
    {
        live::Service cache(root,identity,8,32,128,32);
        auto page=cache.bind(p,pos,k,v);
        expected=cache.memo.evaluate(page,p.id,3,q,mask,1,0,compute).finish();
        require(cache.memo.evaluate(page,p.id,3,q,mask,1,0,unexpected).finish()==expected,
            "recursive memo hit");
        require(cache.memo.hits()==1&&cache.memo.misses()==1,"cold/warm operation counts");
        kv::arc::ActivityTrace trace{p.id,{},1,100,1,0.75,20};
        require(cache.arc.observe(page,p.id,trace,16)&&cache.arc.priority(page,p.id,16)>0,"Arc observation");
        cache.checkpoint();require(cache.healthy(),"live cache writer");
    }
    {
        live::Service cache(root,identity,8,32,128,32);
        require(cache.index_restored()==1&&cache.memo.restored()==1&&cache.arc.restored()==1,
            "persistent index, attention memo and Arc restore");
        auto previous=p.id;
        p.id.owner=73;++p.id.generation;p.keys.address=1600;p.values.address=2400;
        auto page=cache.bind(p,pos,k,v);
        require(cache.index_hits()==1&&cache.memo.evaluate(page,p.id,3,q,mask,1,0,unexpected).finish()==expected,
            "cross-process recursive memo hit");
        require(cache.arc.priority(page,p.id,16)>0,"restored Arc priority");
        bool rejected=false;
        try{(void)cache.memo.evaluate(page,previous,3,q,mask,1,0,compute);}
        catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"old generation operation accepted");
        q[0]+=1;(void)cache.memo.evaluate(page,p.id,3,q,mask,1,0,compute);q[0]-=1;
        mask[1]=-0.5;(void)cache.memo.evaluate(page,p.id,3,q,mask,1,0,compute);mask[1]=-0.25;
        (void)cache.memo.evaluate(page,p.id,4,q,mask,1,0,compute);
        require(cache.memo.misses()==3,"query/mask/head changes did not miss");
        ++p.id.generation;k[0]+=1;
        auto changed=cache.bind(p,pos,k,v);
        require(changed.indexed.content!=page.indexed.content,"changed page identity");
        (void)cache.memo.evaluate(changed,p.id,3,q,mask,1,0,compute);
        require(cache.memo.misses()==4&&cache.arc.priority(changed,p.id,16)==0,
            "changed content reused exact state or Arc identity");k[0]-=1;
    }
    {
        live::Service cache(root,ix::PageIdentity{identity.model,1,2},8,32,128,32);
        require(!cache.index_restored()&&!cache.memo.restored()&&!cache.arc.restored(),
            "different numerical policy reused archive");
    }
    {
        live::Service cache(dir.path/"relocation",identity,8,32,128,32);
        auto allocation=std::make_shared<int>(1);
        std::weak_ptr<int> original=allocation;
        auto first=cache.publish(p,pos,k,v,allocation);
        allocation.reset();
        require(cache.directory.acquire(p.id)==first&&!original.expired(),"reference lease");
        auto moved=p;moved.keys.address+=4096;moved.values.address+=8192;
        auto next=cache.relocate(first,moved,pos,k,v,std::make_shared<int>(2));
        require(next->location_version==first->location_version+1&&next->bound.page.id==p.id&&
            next->bound.indexed.content==first->bound.indexed.content&&
            cache.directory.acquire(p.id)==next&&!original.expired(),"relocation and old allocation lease");
        bool rejected=false;
        try{(void)cache.relocate(first,moved,pos,k,v,std::make_shared<int>(3));}
        catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"stale relocation");
        k[0]+=1;rejected=false;
        try{(void)cache.relocate(next,moved,pos,k,v,std::make_shared<int>(3));}
        catch(const std::invalid_argument&){rejected=true;}
        k[0]-=1;require(rejected,"changed bytes relocated");
        first.reset();require(original.expired(),"old allocation not released");
        require(cache.directory.detach(next)&&!cache.directory.acquire(p.id),"detach");
        rejected=false;try{(void)cache.publish(p,pos,k,v,std::make_shared<int>(3));}
        catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"generation resurrection");
        ++p.id.generation;
        require(bool(cache.publish(p,pos,k,v,std::make_shared<int>(4))),"new generation publish");
        std::cout<<"rax_kv_reference_directory=passed relocation=yes leases=yes stale_rejected=yes\n";
    }
    std::cout<<"rax_kv_live_cache=pass exact_query=yes restart=yes arc=yes stale_generation_rejected=yes\n";
    std::cout<<"rax_kv_index_archive=pass restart=yes generation=yes content=yes policy=yes query_independent=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
