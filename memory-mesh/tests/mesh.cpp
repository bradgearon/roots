#include "roots/mesh.hpp"
#include <iostream>
using namespace roots::memory;
class failing_allocation final : public allocation {
public:
    void read(bytes,void*,std::size_t) override {throw std::runtime_error("read");}
    void write(bytes,const void*,std::size_t) override {throw std::runtime_error("injected write failure");}
};
class failing_provider final : public provider {
public:
    address_space space() const noexcept override {return address_space::system_memory;}
    std::unique_ptr<allocation> allocate(bytes) override {return std::make_unique<failing_allocation>();}
};
// In-memory test double for the device-memory address domain; no GPU
// hardware claim. This tests selection of the new direct host route.
class device_test_allocation final : public allocation {
    std::vector<unsigned char> data_;
public:
    explicit device_test_allocation(bytes n):data_(host_size(n)){}
    void read(bytes o,void* p,std::size_t n) override {check_range(data_.size(),o,n);std::memcpy(p,data_.data()+host_size(o),n);}
    void write(bytes o,const void* p,std::size_t n) override {check_range(data_.size(),o,n);std::memcpy(data_.data()+host_size(o),p,n);}
};
class direct_test_provider final : public provider {
public:
    address_space space() const noexcept override {return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override {return std::make_unique<device_test_allocation>(n);}
};
int main(){
    try {
        mesh m(4096);m.add_device("ram",std::make_shared<ram_provider>(),65536);
        m.add_device("other",std::make_shared<ram_provider>(),65536);
        m.add_device("small",std::make_shared<ram_provider>(),1024);
        m.add_device("fail",std::make_shared<failing_provider>(),65536);
        auto h=m.allocate("ram",16384);
        std::vector<unsigned char> in(16384),out(in.size());
        for(std::size_t i=0;i<in.size();++i)in[i]=static_cast<unsigned char>((i*17+i/4096)%251);
        m.upload(h,0,in.data(),in.size());
        for(auto name:{"small","fail"}){
            bool failed=false;try{m.migrate(h,name);}catch(const std::exception&){failed=true;}
            if(!failed||m.where(h).device!="ram"||m.device_stats(name).allocated!=0)return 1;
            m.download(h,0,out.data(),out.size());if(out!=in)return 2;
        }
        m.migrate(h,"other");m.download(h,0,out.data(),out.size());
        if(out!=in||m.where(h).device!="other"||m.device_stats("ram").allocated!=0)return 3;
        m.migrate(h,"other");if(m.metrics().migrations!=1||m.metrics().moved!=in.size())return 4;
        bool bounds=false;try{m.download(h,in.size()-1,out.data(),2);}catch(const std::out_of_range&){bounds=true;}
        if(!bounds)return 5;
        m.release(h);if(m.device_stats("other").allocated)return 6;
        bool stale=false;try{m.where(h);}catch(const std::out_of_range&){stale=true;}
        if(!stale)return 7;
        auto imported=m.import([](fabric& f){auto a=f.allocate("ram",4);unsigned x=123;try{f.upload(a,&x,4);}catch(...){f.release(a);throw;}return a;});
        unsigned x=0;m.download(imported,0,&x,4);if(x!=123)return 8;m.release(imported);
        m.add_device("mock-gpu",std::make_shared<direct_test_provider>(),65536);
        auto d=m.allocate("mock-gpu",in.size());m.upload(d,0,in.data(),in.size());
        mesh::migration_metrics metrics{};m.migrate(d,"ram",&metrics);
        if(metrics.replication.direct_host_bytes!=in.size()||metrics.replication.staged_bytes||metrics.replication.provider_copy)return 10;
        m.download(d,0,out.data(),out.size());if(out!=in)return 11;m.release(d);
        std::cout<<"mesh migration, direct host route, rollback, budgets, range checks, stale handles and import passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 9;}
}
