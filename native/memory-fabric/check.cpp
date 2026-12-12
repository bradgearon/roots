#include "memory-fabric.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x); } while(false)
template<class F> void rejects(F f) { bool caught=false;try {f();}catch(const std::exception&){caught=true;}CHECK(caught); }
// Emulate a non-host provider, with no direct copy capability.
struct mock_gpu final : provider {
    address_space space() const noexcept override {return address_space::device_memory;}
    struct block final : allocation { ram_allocation ram; explicit block(bytes n):ram(n){} void read(bytes a,void* p,std::size_t n)override{ram.read(a,p,n);} void write(bytes a,const void* p,std::size_t n)override{ram.write(a,p,n);} };
    std::unique_ptr<allocation> allocate(bytes n)override{return std::make_unique<block>(n);}
};
int main(int argc,char** argv) {
    fabric f(17); f.add_device("ram",std::make_shared<ram_provider>(),4096); f.add_device("gpu",std::make_shared<mock_gpu>(),4096);
    auto a=f.allocate("ram",256);std::vector<unsigned char> input(256),out(256);for(size_t i=0;i<input.size();++i)input[i]=static_cast<unsigned char>(i);
    f.upload(a,input.data(),input.size()); auto b=f.replicate(a,"gpu",256);f.download(b,out.data(),out.size());CHECK(out==input);
    CHECK(!f.transfer(a,b,256).provider_copy); auto c=f.allocate("ram",256);CHECK(f.transfer(a,c,256).provider_copy);
    std::memmove(input.data()+3,input.data(),211);f.transfer(b,f.offset(b,3),211);f.download(b,out.data(),out.size());CHECK(out==input);
    std::memmove(input.data(),input.data()+3,211);f.transfer(f.offset(b,3),b,211);f.download(b,out.data(),out.size());CHECK(out==input);
    f.publish("object",b);CHECK(f.resolve("object").registration_id==b.registration_id);rejects([&]{f.publish("object",a);});
    rejects([&]{f.transfer(a,f.offset(b,255),2);});rejects([&]{f.allocate("gpu",4096);});
    auto bad=b;bad.hardware_id="ram";rejects([&]{f.download(bad,out.data(),1);});bad=b;bad.generation++;rejects([&]{f.download(bad,out.data(),1);});
    rejects([&]{f.release(f.offset(b,1));});f.release(b);rejects([&]{f.resolve("object");});rejects([&]{f.download(b,out.data(),1);});CHECK(f.stats("gpu").allocated==0);
    auto file=std::filesystem::path(argc>1?argv[1]:"fabric-test.bin");{std::ofstream stream(file,std::ios::binary);stream.write(reinterpret_cast<const char*>(input.data()),input.size());}
    auto loaded=f.load_file("gpu",file);std::filesystem::remove(file);f.download(loaded,out.data(),out.size());CHECK(out==input);f.release(loaded);
    rejects([&]{f.load_file("gpu",file);});CHECK(f.stats("gpu").allocated==0);
    f.release(a);f.release(c);CHECK(f.stats("ram").allocated==0);std::cout<<"memory fabric checks passed\n";
}
