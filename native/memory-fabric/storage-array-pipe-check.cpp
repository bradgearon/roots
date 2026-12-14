#include "storage-array-pipe.h"
#include <iostream>
using namespace roots::memory;
namespace ap=roots::memory::array_pipe;
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
int main(int argc,char** argv){
    if(argc!=2)return 1;
    const auto root=std::filesystem::absolute(argv[1])/striped::generation();
    try{
        std::filesystem::create_directories(root/"lane0");
        std::filesystem::create_directories(root/"lane1");
        constexpr bytes total=32*1024,half=total/2;
        std::vector<unsigned char> expected(host_size(total)),actual(expected.size());
        for(size_t i=0;i<expected.size();++i)expected[i]=static_cast<unsigned char>((i*13+i/4096)%251);
        fabric f;f.add_device("ram",std::make_shared<ram_provider>(),4*total);
        auto origin=f.allocate("ram",total);
        auto destination=f.allocate("ram",total);
        f.upload(origin,expected.data(),expected.size());
        rpc::service remote(f);
        const auto lease=remote.grant("local-test-peer",origin,total,std::chrono::minutes(1));
        rpc::exchange exchange=[&](const rpc::packet& request){return remote.handle("local-test-peer",request);};
        const auto verify=[&](bytes at,const void* p,size_t n){
            check_range(total,at,n);
            require(!std::memcmp(expected.data()+host_size(at),p,n),"fixture verification");
        };
        auto peer=ap::from_peer(lease,exchange,total);
        auto map=root/"test.rootsmap";
        const auto stats=ap::store(peer,map,{{root/"lane0",1},{root/"lane1",2}},verify,4096,64*1024);
        require(stats.written==total&&rpc::checked_response(exchange(rpc::request(rpc::op::close,lease)),0)==0,"peer storage coverage");
        {
            auto array=ap::from_array(map,1,4096);
            std::promise<void> later;auto allowed=later.get_future().share();
            ap::source delayed{total,[&](bytes at,void* p,size_t n){
                if(at<half)allowed.wait();array.read(at,p,n);
            }};
            // Reverse admission at runtime without changing logical IDs.
            ap::pipe pipe(std::move(delayed),ap::to_fabric(f,destination,total),verify,
                {{0,0,half,0},{half,half,half,1}},4096);
            auto producer=std::async(std::launch::async,[&]{pipe.run([](size_t id,const ap::range&){return id?0:1;});});
            bool released=false;
            try{
                require(pipe.wait_for({1},std::chrono::seconds(30))&&!pipe.ready({0}),"dynamic layer priority");
                f.download(fabric::offset(destination,half),actual.data()+host_size(half),host_size(half));
                require(std::equal(expected.begin()+host_size(half),expected.end(),actual.begin()+host_size(half)),"early range parity");
                later.set_value();released=true;producer.get();
                require(pipe.ready({0,1}),"full range admission");
                f.download(destination,actual.data(),actual.size());require(actual==expected,"array round trip");
            }catch(...){pipe.cancel();if(!released)later.set_value();if(producer.valid())try{producer.get();}catch(...){}throw;}
        }
        {
            ap::source bad{total,[&](bytes at,void* p,size_t n){std::memcpy(p,expected.data()+host_size(at),n);}};
            ap::pipe pipe(std::move(bad),ap::to_fabric(f,destination,total),[](bytes,const void*,size_t){throw std::runtime_error("rejected");},
                {{0,0,half,0}},4096);
            bool rejected=false;try{pipe.run();}catch(const std::runtime_error&){rejected=true;}
            require(rejected&&!pipe.ready({0})&&!pipe.wait({0}),"failure must not publish");
        }
        f.release(destination);f.release(origin);
        std::filesystem::remove_all(root);
        std::cout<<"array_pipe=yes peer_to_weighted_storage=yes early_consumer=yes dynamic_priority=yes byte_parity=yes failure_closed=yes\n";
        return 0;
    }catch(const std::exception& e){std::error_code ec;std::filesystem::remove_all(root,ec);std::cerr<<e.what()<<"\n";return 1;}
}
