#include "tiered-residency.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
// Fake device address space backed by RAM: deterministic ownership and
// failure qualification, not physical GPU or DMA performance.
class fake_device final:public provider {
public:
    address_space space()const noexcept override{return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n)override{return std::make_unique<ram_allocation>(n);}
};
int main(){
    try{
        auto fail=std::make_shared<bool>(false);
        tiered_residency cache("ram",std::make_shared<ram_provider>(),192,
            "gpu",std::make_shared<fake_device>(),128,16,
            [fail](fabric& f,const address& src,const address& dst,bytes n){
                if(*fail){unsigned char wrong=0;f.upload(dst,&wrong,1);throw std::runtime_error("injected transfer failure");}
                return f.transfer(src,dst,n);
            });
        auto loader=[](fabric& f,const std::string& hw,bytes off,bytes n){
            auto a=f.allocate(hw,n);
            try{
                std::vector<unsigned char> b(host_size(n),static_cast<unsigned char>(off/64+1));
                f.upload(a,b.data(),b.size());return a;
            }catch(...){f.release(a);throw;}
        };
        cache.register_source("model:v1",192,loader).get();
        cache.register_region("a","model:v1",0,64,0).get();
        cache.register_region("b","model:v1",64,64,1).get();
        cache.register_region("c","model:v1",128,64,2).get();
        auto use=[&](const char* key,unsigned char value,tiered_residency::tier t=tiered_residency::tier::device){
            cache.use(key,t,[value](fabric& f,const address& a,bytes n){
                std::vector<unsigned char> b(host_size(n));f.download(a,b.data(),b.size());
                CHECK(std::all_of(b.begin(),b.end(),[value](auto v){return v==value;}));
            }).get();
        };
        using tier=tiered_residency::tier;
        CHECK(cache.prefetch("a",tier::device).get());
        use("a",1);use("a",1);use("b",2);
        auto m=cache.stats().get();
        CHECK(m.source_bytes==128&&m.promoted_bytes==128&&m.device_hits==2&&m.prefetch_hits==1);
        CHECK(!cache.prefetch("c",tier::device).get()); // can't evict demanded GPU data
        use("c",3);m=cache.stats().get();
        CHECK(m.source_bytes==192&&m.device_bytes==128&&m.ram_bytes==192&&m.device_evictions==1);
        use("a",1);m=cache.stats().get();
        CHECK(m.source_bytes==192&&m.promoted_bytes==256); // RAM promotion, no storage
        cache.trim(tier::device).get();
        CHECK(cache.stats().get().device_bytes==0&&cache.stats().get().ram_bytes==192);
        *fail=true;
        bool failed=false;try{use("b",2);}catch(const std::runtime_error&){failed=true;}
        CHECK(failed&&cache.stats().get().device_bytes==0);
        *fail=false;use("b",2);
        CHECK(cache.stats().get().source_bytes==192);
        cache.trim(tier::ram).get();
        use("b",2); // retained GPU hit works without RAM backing
        CHECK(cache.stats().get().ram_bytes==0);
        use("a",1,tier::ram);CHECK(cache.stats().get().source_bytes==256);
        cache.invalidate("model:v1").get();
        m=cache.stats().get();CHECK(m.ram_bytes==0&&m.device_bytes==0);
        failed=false;try{use("a",1);}catch(const std::out_of_range&){failed=true;}
        CHECK(failed);
        cache.register_source("model:v2",192,loader).get();
        cache.register_region("a","model:v2",0,64).get();
        cache.register_region("b","model:v2",64,64).get();
        cache.register_region("c","model:v2",128,64).get();
        use("a",1);use("b",2);
        auto batch=[&](std::vector<std::string> keys,std::vector<unsigned char> expected){
            cache.use_many(std::move(keys),tier::device,[expected](fabric& f,const std::vector<tiered_residency::region_view>& v){
                CHECK(v.size()==expected.size());
                for(size_t i=0;i<v.size();++i){
                    std::vector<unsigned char> b(host_size(v[i].length));f.download(v[i].location,b.data(),b.size());
                    CHECK(std::all_of(b.begin(),b.end(),[&](auto x){return x==expected[i];}));
                }
            }).get();
        };
        batch({"a","c"},{1,3});batch({"c","a"},{3,1});
        auto before=cache.stats().get();
        failed=false;try{batch({"a","b","c"},{1,2,3});}catch(const std::length_error&){failed=true;}
        CHECK(failed&&cache.stats().get().promotions==before.promotions);
        failed=false;try{batch({"a","a"},{1,1});}catch(const std::invalid_argument&){failed=true;}
        CHECK(failed&&cache.stats().get().promotions==before.promotions);
        cache.trim(tier::device).get();*fail=true;
        failed=false;try{batch({"a","c"},{1,3});}catch(const std::runtime_error&){failed=true;}
        CHECK(failed&&cache.stats().get().device_bytes==0);
        *fail=false;batch({"a","c"},{1,3});
        CHECK(cache.stats().get().source_bytes==before.source_bytes);
        // A reserved scratch range is usable without displacing cached inputs.
        tiered_residency reserved("ram",std::make_shared<ram_provider>(),128,
            "gpu",std::make_shared<fake_device>(),64,16,
            [](fabric& f,const address& src,const address& dst,bytes n){return f.transfer(src,dst,n);},64);
        reserved.register_source("reserved:v1",128,loader).get();
        reserved.register_region("a","reserved:v1",0,64).get();
        reserved.register_region("b","reserved:v1",64,64).get();
        for(const char* key:{"a","b","a"}){
            reserved.use(key,tier::device,[](fabric& f,const address&,bytes n){
                auto scratch=f.allocate("gpu",n);f.release(scratch);
            }).get();
        }
        auto rm=reserved.stats().get();
        CHECK(rm.device_bytes==64&&rm.device_evictions==2&&rm.source_bytes==128&&rm.promoted_bytes==192);
        // Uneven working sets: A fills the cache with tiny + large regions.
        // B needs exactly the large region's bytes. Retain A's tiny region,
        // even though it is the oldest. Then exercise a hit late in a batch.
        tiered_residency uneven("ram",std::make_shared<ram_provider>(),256,
            "gpu",std::make_shared<fake_device>(),128,16);
        uneven.register_source("uneven:v1",256,loader).get();
        uneven.register_region("tiny","uneven:v1",0,16).get();
        uneven.register_region("large","uneven:v1",64,112).get();
        uneven.register_region("other","uneven:v1",128,112).get();
        auto acquire=[&](std::vector<std::string> keys){
            uneven.use_many(std::move(keys),tier::device,[](fabric& f,const std::vector<tiered_residency::region_view>& views){
                for(auto& v:views)CHECK(f.remaining(v.location)==v.length);
            }).get();
        };
        acquire({"tiny","large"});acquire({"other"});
        auto um=uneven.stats().get();
        CHECK(um.device_bytes==128&&um.device_evictions==1&&um.promoted_bytes==240);
        acquire({"large","tiny"});um=uneven.stats().get();
        CHECK(um.device_bytes==128&&um.device_evictions==2&&um.device_hits==1&&
              um.promoted_bytes==352&&um.source_bytes==240&&um.ram_evictions==0);
        std::cout<<"tiered immutable residency contract passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
