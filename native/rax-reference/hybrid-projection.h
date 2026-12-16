#pragma once
// Experimental single-vector row partition. Immutable original host weights
// and the borrowed CUDA weight source represent the same packed tensor.
// GGML CPU quantization/reduction can differ from CUDA; owner must qualify
// this route against full model logits before admission.
#include "rax-runtime.h"
#include "ggml-cpu.h"
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
namespace roots::rax2::hybrid {
inline unsigned cpu_rows(unsigned rows,unsigned percent) noexcept {
    if(rows<256||!percent||percent>=100)return 0;
    const auto n=unsigned((std::uint64_t(rows)*percent/100)/32*32);
    return n&&n<rows?n:0;
}
inline void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
// One reusable CPU team on the inference owner thread. Every worker
// owns disjoint output rows; no weight copies or per-matrix thread creation.
class RowTeam {
    std::mutex mutex_;
    std::condition_variable ready_,done_;
    std::vector<std::thread> threads_;
    std::function<void(unsigned,unsigned)> job_;
    unsigned generation_=0,remaining_=0,rows_=0;
    bool stop_=false;
public:
    explicit RowTeam(unsigned count){
        try{
            for(unsigned i=0;i<count;++i)threads_.emplace_back([this,i,count]{
                unsigned seen=0;
                for(;;){
                    std::unique_lock<std::mutex> lock(mutex_);
                    ready_.wait(lock,[&]{return stop_||generation_!=seen;});
                    if(stop_)return;
                    seen=generation_;const unsigned n=rows_;lock.unlock();
                    job_(unsigned(std::uint64_t(n)*i/count),unsigned(std::uint64_t(n)*(i+1)/count));
                    lock.lock();if(!--remaining_)done_.notify_one();
                }
            });
        }catch(...){
            {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
            ready_.notify_all();for(auto& th:threads_)th.join();throw;
        }
    }
    ~RowTeam(){
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
        ready_.notify_all();for(auto& th:threads_)th.join();
    }
    void run(unsigned rows,std::function<void(unsigned,unsigned)> job){
        std::unique_lock<std::mutex> lock(mutex_);
        job_=std::move(job);rows_=rows;remaining_=unsigned(threads_.size());++generation_;
        ready_.notify_all();done_.wait(lock,[&]{return remaining_==0;});job_={};
    }
};
inline bool project(const runtime::Plan& p,const void* gpu_weights,const void* host_weights,
        const float* input,float* output,void* workspace,std::size_t workspace_bytes,cudaStream_t stream,
        unsigned percent){
    const auto tail=cpu_rows(p.rows,percent);
    if(!tail||!host_weights||!gpu_weights||p.experts!=1||!stream)return false;
    cudaStreamCaptureStatus capture{};
    if(cudaStreamIsCapturing(stream,&capture)!=cudaSuccess||capture!=cudaStreamCaptureStatusNone)return false;
    const auto type=static_cast<ggml_type>(p.type);
    const auto* traits=ggml_get_type_traits_cpu(type);
    if(!traits||!traits->vec_dot)return false;
    const auto* quant=ggml_get_type_traits_cpu(traits->vec_dot_type);
    if(!quant||!quant->from_float||p.cols%ggml_blck_size(traits->vec_dot_type))return false;
    runtime::Plan gpu{};
    if(!runtime::prepare(gpu,p.type,p.rows-tail,p.cols,1,p.route)||
        gpu.workspace_bytes>workspace_bytes||p.weight_bytes%p.rows||
        ggml_row_size(type,p.cols)!=p.weight_bytes/p.rows)return false;
    const auto row_bytes=p.weight_bytes/p.rows;
    std::vector<float> x(p.cols),y(tail);
    std::vector<std::uint64_t> q((ggml_row_size(traits->vec_dot_type,p.cols)+7)/8);
    // The activation is the only dependency crossing into the CPU worker.
    check(cudaMemcpyAsync(x.data(),input,x.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    // Submit GPU prefix first, then compute disjoint CPU rows concurrently.
    check(runtime::submit(gpu,0,gpu_weights,gpu.weight_bytes,input,x.size()*sizeof(float),
        output,std::size_t(gpu.rows)*sizeof(float),workspace,gpu.workspace_bytes,stream));
    quant->from_float(x.data(),q.data(),p.cols);
    const auto* weights=static_cast<const unsigned char*>(host_weights)+std::size_t(gpu.rows)*row_bytes;
    static thread_local RowTeam team(std::max(1u,std::min(4u,std::thread::hardware_concurrency())));
    team.run(tail,[&](unsigned first,unsigned last){
        for(unsigned i=first;i<last;++i)
            traits->vec_dot(int(p.cols),y.data()+i,0,weights+std::size_t(i)*row_bytes,0,q.data(),0,1);
    });
    check(cudaMemcpyAsync(output+gpu.rows,y.data(),y.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    // CPU staging lifetime and GPU prefix both retire before graph continues.
    check(cudaStreamSynchronize(stream));
    return true;
}
}
