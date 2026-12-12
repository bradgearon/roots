#include "arena-provider.h"
#include "async-fabric.h"
#include "memory-rpc.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
template<class F> void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}CHECK(caught);}
int main(int argc,char** argv){
    fabric f(37);auto pool=std::make_shared<arena_provider>(std::make_shared<ram_provider>(),4096,8192,64);
    f.add_device("arena",pool,8192);
    auto a=f.allocate("arena",101),b=f.allocate("arena",101);
    CHECK(pool->stats().reserved==4096&&pool->stats().live==256);
    std::vector<unsigned char> data(101,42),out(101);f.upload(a,data.data(),data.size());
    CHECK(f.transfer(a,b,data.size()).provider_copy);f.download(b,out.data(),out.size());CHECK(data==out);
    f.release(a);auto c=f.allocate("arena",101);CHECK(c.registration_id!=a.registration_id);
    rejects([&]{f.download(a,out.data(),1);});CHECK(pool->stats().slabs==1);f.release(c);CHECK(pool->trim()==0);
    rpc::service server(f);const auto lease=server.grant("peer-A",b,101,std::chrono::seconds(60));
    auto deny=server.handle("peer-B",rpc::request(rpc::op::read,lease,0,1));CHECK(deny[3]==static_cast<unsigned char>(rpc::status::denied));
    auto wrong=server.handle("peer-A",rpc::request(rpc::op::read,lease,100,2));CHECK(wrong[3]!=0);
    CHECK(server.handle("peer-A",rpc::packet{1})[3]!=0);
    fabric local;local.add_device("target",std::make_shared<ram_provider>(),4096);
    const auto remote=rpc::pull(local,"target",lease,[&](const rpc::packet& p){return server.handle("peer-A",p);},1024,17);
    local.download(remote,out.data(),out.size());CHECK(data==out);
    CHECK(server.handle("peer-A",rpc::request(rpc::op::describe,lease))[3]!=0);
    const auto bad=server.grant("peer-A",b,101,std::chrono::seconds(60));
    rejects([&]{rpc::pull(local,"target",bad,[&](const rpc::packet& p){auto r=server.handle("peer-A",p);if(p[3]==2)r.pop_back();return r;},1024,17);});
    CHECK(local.stats("target").allocated==101);server.revoke_peer("peer-A");CHECK(server.handle("peer-A",rpc::request(rpc::op::describe,bad))[3]!=0);
    f.publish("last",b);
    rejects([&]{f.release_and_trim(fabric::offset(b,1));});
    CHECK(f.stats("arena").allocated==101);
    const auto released=f.release_and_trim(b);
    CHECK(released.logical_released==101&&released.cached_capacity_trimmed==4096);
    CHECK(pool->stats().reserved==0&&f.stats("arena").allocated==0);
    rejects([&]{f.release_and_trim(b);});rejects([&]{f.resolve("last");});
    auto x=f.allocate("arena",101),y=f.allocate("arena",101);
    CHECK(f.release_and_trim(x).cached_capacity_trimmed==0);
    f.upload(y,data.data(),data.size());f.download(y,out.data(),out.size());CHECK(data==out);
    f.release(y);CHECK(f.trim("arena")==4096);
    auto path=std::filesystem::path(argc>1?argv[1]:"fabric-extended.bin");
    {std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(data.data()),data.size());}
    {async_fabric queue;queue.add_device("ram",std::make_shared<ram_provider>(),4096).get();
     auto future=queue.prefetch("ram",path);auto loaded=future.get();
     CHECK(queue.download(loaded,data.size()).get()==data);
     const auto freed=queue.release_and_trim(loaded).get();CHECK(freed.logical_released==data.size()&&freed.cached_capacity_trimmed==0);
     CHECK(queue.trim("ram").get()==0);
     rejects([&]{queue.download(loaded,1).get();});}
    std::filesystem::remove(path);
    std::cout<<"arena, async and authenticated RPC contract checks passed\n";
}
