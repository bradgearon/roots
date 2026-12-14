// Actual GGML CUDA graph consumer on the borrowed backend stream. This is
// a two-layer graph qualification, not a complete llama prompt or KV cache.
#include "../memory-fabric/storage-array-cuda.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"
#include <cuda.h>
#include <iostream>
using namespace roots::memory;
extern "C" CUstream roots_cuda_backend_compute_stream(ggml_backend_t);
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
int main(){
    int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    try{
        cuda_destination_check(cudaSetDevice(0),"select CUDA0");
        llama_backend_init();
        struct guard{~guard(){llama_backend_free();}} lifetime;
        auto dev=ggml_backend_dev_by_name("CUDA0");require(dev,"CUDA0 backend");
        std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
        require(bool(backend),"CUDA backend");
        auto compute=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(backend.get()));
        require(compute,"borrowed CUDA backend compute stream");
        struct transfer_owner{cudaStream_t p=nullptr;~transfer_owner(){if(p){(void)cudaStreamSynchronize(p);(void)cudaStreamDestroy(p);}}} transfer;
        cuda_destination_check(cudaStreamCreateWithFlags(&transfer.p,cudaStreamNonBlocking),"array graph transfer");
        constexpr int dim=256;
        constexpr bytes layer_bytes=bytes(dim)*dim*sizeof(float);
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({4*1024*1024,nullptr,true}),ggml_free);
        require(bool(ctx),"GGML graph context");
        auto* weights=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,dim,dim,2);
        auto* w0=ggml_view_2d(ctx.get(),weights,dim,dim,weights->nb[1],0);
        auto* w1=ggml_view_2d(ctx.get(),weights,dim,dim,weights->nb[1],layer_bytes);
        auto* x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,dim,1);
        auto* h=ggml_mul_mat(ctx.get(),w0,x);
        auto* next=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,dim,1);
        auto* y=ggml_mul_mat(ctx.get(),w1,next);
        auto* first=ggml_new_graph_custom(ctx.get(),64,false);
        auto* second=ggml_new_graph_custom(ctx.get(),64,false);
        ggml_build_forward_expand(first,h);ggml_build_forward_expand(second,y);
        std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()),ggml_backend_buffer_free);
        require(bool(buffer)&&weights->data&&ggml_nbytes(weights)==2*layer_bytes,"GGML tensor allocation");
        std::vector<float> input(dim),actual(dim),image(2*dim*dim,0);
        for(int i=0;i<dim;++i){input[i]=float(i+1);image[i*dim+i]=2;image[dim*dim+i*dim+i]=3;}
        ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
        ggml_backend_synchronize(backend.get());
        std::promise<void> later;auto allow=later.get_future().share();
        auto submission=std::make_shared<std::mutex>();
        namespace ap=roots::memory::array_pipe;
        ap::source source{2*layer_bytes,[&](bytes at,void* dst,size_t n){
            if(at>=layer_bytes)allow.wait();
            std::memcpy(dst,reinterpret_cast<const unsigned char*>(image.data())+host_size(at),n);
        }};
        auto sink=ap::to_cuda(weights->data,2*layer_bytes,transfer.p,compute,0,submission,64*1024);
        ap::pipe pipe(std::move(source),std::move(sink),[&](bytes at,const void* p,size_t n){
            require(!std::memcmp(p,reinterpret_cast<const unsigned char*>(image.data())+host_size(at),n),"graph source parity");
        },{{0,0,layer_bytes,0},{layer_bytes,layer_bytes,layer_bytes,1}},64*1024);
        auto producer=std::async(std::launch::async,[&]{pipe.run();});
        bool released=false;
        try{
            require(pipe.wait_for({0},std::chrono::seconds(30))&&!pipe.ready({1}),"first graph admission");
            {
                std::lock_guard<std::mutex> lock(*submission);
                require(ggml_backend_graph_compute(backend.get(),first)==GGML_STATUS_SUCCESS,"first GGML CUDA layer");
                ggml_backend_tensor_get(h,actual.data(),0,actual.size()*sizeof(float));
                ggml_backend_tensor_copy(h,next);
                ggml_backend_synchronize(backend.get());
            }
            for(int i=0;i<dim;++i)require(actual[i]==2*input[i],"first graph parity");
            require(!pipe.ready({1}),"later layer must still be pending");
            std::cout<<"cuda_array_graph_first=yes layers_completed=1 later_range_pending=yes numerical_parity=yes\n";
            later.set_value();released=true;producer.get();
            require(pipe.ready({0,1}),"second graph admission");
            {
                std::lock_guard<std::mutex> lock(*submission);
                require(ggml_backend_graph_compute(backend.get(),second)==GGML_STATUS_SUCCESS,"second GGML CUDA layer");
                ggml_backend_tensor_get(y,actual.data(),0,actual.size()*sizeof(float));
            }
            for(int i=0;i<dim;++i)require(actual[i]==6*input[i],"second graph parity");
            std::cout<<"cuda_array_graph=yes layers_completed=2 numerical_parity=yes backend=CUDA0 live_llama_prompt=no\n";
        }catch(...){pipe.cancel();if(!released)later.set_value();if(producer.valid())try{producer.get();}catch(...){}ggml_backend_synchronize(backend.get());throw;}
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
