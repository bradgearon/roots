#include "cuda-destination.h"
#include "publication-gate.h"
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
        cleanup();
        std::cout<<"CUDA destination: range copy, event dependency and independent admission passed\n";
        return 0;
    }catch(const std::exception& e){
        cleanup();std::cerr<<e.what()<<"\n";return 1;
    }
}
