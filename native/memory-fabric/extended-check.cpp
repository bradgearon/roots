#include "arena-provider.h"
#include "segmented-provider.h"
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
    {
        fabric segments(37);
        auto arena=std::make_shared<arena_provider>(std::make_shared<ram_provider>(),256,4096,16);
        auto segmented=std::make_shared<segmented_provider>(arena,128);
        segments.add_device("seg",segmented,4096);
        auto obj=segments.allocate("seg",389);
        std::vector<unsigned char> input(389),actual(389);
        for(std::size_t i=0;i<input.size();++i)input[i]=static_cast<unsigned char>(i%251);
        segments.upload(obj,input.data(),input.size());
        segments.with_allocation(obj,input.size(),[&](allocation& a,bytes o,bytes n){
            CHECK(dynamic_cast<segmented_allocation&>(a).segment_count()==4);
            CHECK(a.mapped_write(120,16)==nullptr);
            bytes count=0,total=0;
            a.visit_spans(o,n,[&](allocation&,bytes,bytes k){++count;total+=k;});
            CHECK(count==4&&total==n);
        });
        std::memmove(input.data()+19,input.data(),350);
        segments.transfer(obj,fabric::offset(obj,19),350);
        segments.download(obj,actual.data(),actual.size());CHECK(input==actual);
        std::memmove(input.data(),input.data()+19,350);
        segments.transfer(fabric::offset(obj,19),obj,350);
        segments.download(obj,actual.data(),actual.size());CHECK(input==actual);
        auto replica=segments.replicate(obj,"seg",input.size());
        segments.download(replica,actual.data(),actual.size());CHECK(input==actual);
        auto exported=rpc::service(segments);
        auto token=exported.grant("peer-A",replica,input.size(),std::chrono::seconds(60));
        auto received=rpc::pull(segments,"seg",token,[&](const rpc::packet& p){return exported.handle("peer-A",p);},1024,79);
        segments.download(received,actual.data(),actual.size());CHECK(input==actual);
        auto lease=exported.grant("peer-A",replica,input.size(),std::chrono::seconds(60));
        std::size_t max_seen=0;
        auto exchange=[&](const std::vector<rpc::packet>& requests){
            max_seen=std::max(max_seen,requests.size());std::vector<rpc::packet> replies;
            for(auto& p:requests)replies.push_back(exported.handle("peer-A",p));return replies;
        };
        auto piped=rpc::pull_windowed(segments,"seg",lease,exchange,1024,31,4);
        segments.download(piped,actual.data(),actual.size());CHECK(input==actual&&max_seen==4);
        segments.release(piped);
        auto malformed=exported.grant("peer-A",replica,input.size(),std::chrono::seconds(60));
        auto before=segments.stats("seg").allocated;
        rejects([&]{rpc::pull_windowed(segments,"seg",malformed,[&](const std::vector<rpc::packet>& requests){
            auto replies=exchange(requests);if(requests.size()>1)replies.pop_back();return replies;
        },1024,31,4);});
        CHECK(segments.stats("seg").allocated==before);
        exported.revoke(malformed);
        segments.release(obj);segments.release(replica);
        CHECK(segments.release_and_trim(received).cached_capacity_trimmed>0);
        CHECK(arena->stats().reserved==0);
        auto loaded=segments.load_file("seg",path);segments.download(loaded,out.data(),out.size());CHECK(out==data);
        segments.release_and_trim(loaded);
    }
    std::filesystem::remove(path);
    std::cout<<"arena, async and authenticated RPC contract checks passed\n";
}
