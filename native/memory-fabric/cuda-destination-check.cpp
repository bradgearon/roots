#include "cuda-destination.h"
#include "publication-gate.h"
#include "storage-array-cuda.h"
#include <iostream>
#include <stdexcept>
using namespace roots::memory;
static void require(bool value){if(!value)throw std::runtime_error("CUDA destination contract");}
int main(){
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0)return 77;
    int *src=nullptr,*dst=nullptr,*out=nullptr;
    cudaStream_t transfer=nullptr,compute=nullptr;
    auto cleanup=[&]{
        if(compute){(void)cudaStreamSynchronize(compute);(void)cudaStreamDestroy(compute);}
        if(transfer){(void)cudaStreamSynchronize(transfer);(void)cudaStreamDestroy(transfer);}
        if(dst)(void)cudaFree(dst);
        if(src)(void)cudaFreeHost(src);
        if(out)(void)cudaFreeHost(out);
    };
    try{
        cuda_destination_check(cudaMallocHost(reinterpret_cast<void**>(&src),4*sizeof(int)),"source");
        cuda_destination_check(cudaMallocHost(reinterpret_cast<void**>(&out),2*sizeof(int)),"result");
        cuda_destination_check(cudaMalloc(reinterpret_cast<void**>(&dst),4*sizeof(int)),"device");
        cuda_destination_check(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking),"transfer stream");
        cuda_destination_check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking),"consumer stream");
        src[0]=21;src[1]=42;src[2]=63;src[3]=84;
        publication_gate gate({false,false});
        {
            cuda_destination first(dst,2*sizeof(int),transfer);
            cuda_destination second(dst+2,2*sizeof(int),transfer);
            bool rejected=false;
            try{first.seal();}catch(const std::logic_error&){rejected=true;}
            require(rejected);
            first.append(src,0,sizeof(int));
            first.append(src+1,sizeof(int),sizeof(int));
            first.seal();
            first.wait_on(compute);
            // Readback is only a tiny synthetic test, not a model-load step.
            cuda_destination_check(cudaMemcpyAsync(out,dst,2*sizeof(int),cudaMemcpyDeviceToHost,compute),"test consumer");
            cuda_destination_check(cudaStreamSynchronize(compute),"test consumer synchronize");
            require(first.retired() && out[0]==21 && out[1]==42);
            gate.retire(0,false);gate.acquire(0);
            require(gate.ready({0}) && !gate.ready({1}));
            second.append(src+2,0,2*sizeof(int));second.seal();second.synchronize();
            gate.retire(1,false);gate.acquire(1);
            require(gate.ready({0,1}));
        }
        {
            namespace ap=roots::memory::array_pipe;
            const int expected[]={21,42,63,84};
            std::promise<void> later;auto allowed=later.get_future().share();
            auto submission=std::make_shared<std::mutex>();
            ap::source source{sizeof(expected),[&](bytes at,void* p,size_t n){
                if(at>=2*sizeof(int))allowed.wait();
                std::memcpy(p,reinterpret_cast<const unsigned char*>(expected)+host_size(at),n);
            }};
            auto sink=ap::to_cuda(dst,sizeof(expected),transfer,compute,0,submission,sizeof(int));
            ap::pipe pipe(std::move(source),std::move(sink),[&](bytes at,const void* p,size_t n){
                require(std::memcmp(p,reinterpret_cast<const unsigned char*>(expected)+host_size(at),n)==0);
            },{{0,0,2*sizeof(int),0},{2*sizeof(int),2*sizeof(int),2*sizeof(int),1}},sizeof(int));
            auto producer=std::async(std::launch::async,[&]{pipe.run();});
            bool released=false;
            try{
                require(pipe.wait_for({0},std::chrono::seconds(30))&&!pipe.ready({1}));
                {
                    std::lock_guard<std::mutex> lock(*submission);
                    cuda_destination_check(cudaMemcpyAsync(out,dst,2*sizeof(int),cudaMemcpyDeviceToHost,compute),"array consumer read");
                    cuda_destination_check(cudaStreamSynchronize(compute),"array consumer synchronize");
                }
                require(out[0]==21&&out[1]==42&&!pipe.ready({1}));
                later.set_value();released=true;producer.get();
                require(pipe.ready({0,1}));
                {
                    std::lock_guard<std::mutex> lock(*submission);
                    cuda_destination_check(cudaMemcpyAsync(out,dst+2,2*sizeof(int),cudaMemcpyDeviceToHost,compute),"array final consumer read");
                    cuda_destination_check(cudaStreamSynchronize(compute),"array final consumer synchronize");
                }
                require(out[0]==63&&out[1]==84);
                std::cout<<"cuda_array_pipe=yes first_range_consumed_while_later_pending=yes byte_parity=yes compute_stream_event=yes\n";
            }catch(...){pipe.cancel();if(!released)later.set_value();if(producer.valid())try{producer.get();}catch(...){}throw;}
        }
        cleanup();
        std::cout<<"CUDA destination: range copy, event dependency and independent admission passed\n";
        return 0;
    }catch(const std::exception& e){
        cleanup();std::cerr<<e.what()<<"\n";return 1;
    }
}
