#include "residency.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
int main(int argc,char** argv){
    if(argc!=2)return 1;
    const std::filesystem::path base(argv[1]);auto a=base;a+=".a";auto b=base;b+=".b";auto c=base;c+=".c";
    for(const auto& item:std::vector<std::pair<std::filesystem::path,unsigned char>>{{a,11},{b,22},{c,33}}){
        std::vector<unsigned char> data(64,item.second);std::ofstream out(item.first,std::ios::binary);out.write(reinterpret_cast<const char*>(data.data()),data.size());
    }
    try{
        residency_controller r("ram",std::make_shared<ram_provider>(),128);
        r.register_file("a:v1",a,64).get();r.register_file("b:v1",b,64).get();r.register_file("c:v1",c,64).get();
        auto use=[&](const std::string& key,unsigned char value){r.use(key,[value](fabric& f,const address& x,bytes n){
            std::vector<unsigned char> data(host_size(n));f.download(x,data.data(),data.size());
            CHECK(std::all_of(data.begin(),data.end(),[&](auto v){return v==value;}));
        }).get();};
        use("a:v1",11);use("b:v1",22);use("a:v1",11);use("b:v1",22);
        CHECK(r.predict("a:v1").get()==std::optional<std::string>("b:v1"));
        CHECK(!r.prefetch("c:v1").get()); // no demanded eviction
        use("c:v1",33);CHECK(r.stats().get().resident_bytes==128);
        r.clear().get();CHECK(r.stats().get().resident_bytes==0);
        CHECK(r.prefetch_predicted("a:v1").get());use("b:v1",22);
        auto m=r.stats().get();CHECK(m.prefetches==1&&m.prefetch_hits==1&&m.resident_bytes==64);
        r.clear().get();
        std::filesystem::remove(a);std::filesystem::remove(b);std::filesystem::remove(c);
        std::cout<<"residency prediction and eviction passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";std::filesystem::remove(a);std::filesystem::remove(b);std::filesystem::remove(c);return 2;}
}
