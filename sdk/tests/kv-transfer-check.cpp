#include "../src/kv/kv-transfer.cuh"
#include <array>
#include <iostream>
namespace kv=roots::rax2::kv;
namespace tx=kv::transfer;
struct DeviceBuffer {
    int device;void* ptr=nullptr;
    explicit DeviceBuffer(int d):device(d){tx::DeviceScope scope(d);tx::check(cudaMalloc(&ptr,4096),"allocate");}
    ~DeviceBuffer(){try{tx::DeviceScope scope(device);(void)cudaFree(ptr);}catch(...){std::terminate();}}
    kv::Region region()const{return {reinterpret_cast<std::uint64_t>(ptr),4096,kv::Tier::local_gpu,static_cast<unsigned>(device)};}
};
struct Stream {
    int device;cudaStream_t stream=nullptr;
    explicit Stream(int d):device(d){tx::DeviceScope scope(d);tx::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");}
    ~Stream(){try{tx::DeviceScope scope(device);(void)cudaStreamDestroy(stream);}catch(...){std::terminate();}}
};
struct Event {
    int device;cudaEvent_t event=nullptr;
    explicit Event(int d):device(d){tx::DeviceScope scope(d);tx::check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"event");}
    ~Event(){try{tx::DeviceScope scope(device);(void)cudaEventDestroy(event);}catch(...){std::terminate();}}
};
static void test(int src,int dst){
    auto a=std::make_shared<DeviceBuffer>(src),b=std::make_shared<DeviceBuffer>(dst);
    Stream producer(src),consumer(dst);Event ready(src);
    std::array<unsigned char,4096> expected{},out{};
    for(unsigned i=0;i<expected.size();++i)expected[i]=static_cast<unsigned char>(i*17);
    {tx::DeviceScope scope(src);
     tx::check(cudaMemcpyAsync(a->ptr,expected.data(),expected.size(),cudaMemcpyHostToDevice,producer.stream),"producer");
     tx::check(cudaEventRecord(ready.event,producer.stream),"ready");}
    auto ticket=tx::Ticket::enqueue({a->region(),a},{b->region(),b},ready.event,consumer.stream,src!=dst);
    {tx::DeviceScope scope(dst);
     tx::check(cudaMemcpyAsync(out.data(),b->ptr,out.size(),cudaMemcpyDeviceToHost,consumer.stream),"consumer");}
    ticket.retire();
    if(out!=expected)throw std::runtime_error("KV transfer byte mismatch");
}
int main()try{
    int count=0;auto status=cudaGetDeviceCount(&count);
    if(status!=cudaSuccess||!count){std::cout<<"KV transfer skipped: no CUDA device\n";return 77;}
    test(0,0);std::cout<<"kv_local_copy=yes\n";
    int peer=0;
    if(count<2||cudaDeviceCanAccessPeer(&peer,0,1)!=cudaSuccess||!peer){
        std::cout<<"KV peer copy skipped: no supported peer pair\n";return 77;
    }
    {tx::DeviceScope scope(0);auto e=cudaDeviceEnablePeerAccess(1,0);
     if(e!=cudaSuccess&&e!=cudaErrorPeerAccessAlreadyEnabled)tx::check(e,"enable peer");
     if(e==cudaErrorPeerAccessAlreadyEnabled)(void)cudaGetLastError();}
    test(1,0);std::cout<<"kv_peer_copy_api=yes bytes=4096\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
