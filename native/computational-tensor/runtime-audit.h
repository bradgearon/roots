#pragma once
// Runtime-only asynchronous audit. This header is included by the generated
// Whole adapter, not the hash-bound encoder. Every reference calculation
// uses the original canonical CPU matrix_project/matrix_row implementation.
#include "whole-matrix.h"
#include "compile-audit.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace roots::rct::runtime_audit {
namespace ra=roots::rct::assembly;
inline void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
inline void cuda_check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Result{double relative_l2=0,cpu_ms=0;std::uint64_t bytes=0;};
class Batch {
    struct Pinned {
        unsigned char* data=nullptr;
        explicit Pinned(std::size_t n){
            cuda_check(cudaSetDevice(0));
            cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&data),n,cudaHostAllocPortable));
        }
        ~Pinned(){if(data)(void)cudaFreeHost(data);}
    };
    struct Sample{
        const ra::MatrixProgram* program=nullptr;
        unsigned op=0;
        std::size_t input_offset=0,output_offset=0,input_bytes=0,output_bytes=0;
        cudaEvent_t event=nullptr;
        cudaStream_t stream=nullptr;
        bool submitted=false,recorded=false;
        std::future<Result> result;
        std::vector<std::future<Result>> bands;
        std::vector<double> reference;
        ~Sample(){
            if(submitted){
                // Error paths can interrupt capture between the two copies
                // and event record. Never free source/destination storage
                // until the actual stream (or recorded event) has retired.
                if(recorded)(void)cudaEventSynchronize(event);
                else if(stream)(void)cudaStreamSynchronize(stream);
            }
            if(event)(void)cudaEventDestroy(event);
        }
    };
    // Slab outlives every sample, task, and worker.
    std::unique_ptr<Pinned> slab_;
    std::vector<std::unique_ptr<Sample>> samples_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<Result()>> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_=false,split_=false,sampled_=false;
    std::size_t queue_limit_=0,band_jobs_=0;
    std::size_t captured_=0,retired_=0;
    std::uint64_t bytes_=0;
    double max_rel_=0,cpu_ms_=0,join_ms_=0;
    void shutdown()noexcept{
        {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;}
        cv_.notify_all();
        for(auto& t:workers_)if(t.joinable())t.join();
    }
    Result verify(Sample& s){
        cuda_check(cudaSetDevice(0));
        cuda_check(cudaEventSynchronize(s.event));
        auto start=Clock::now();
        auto* input=slab_->data+s.input_offset;
        auto* output=reinterpret_cast<const float*>(slab_->data+s.output_offset);
        if(sampled_&&s.op==1){
            const auto relative=roots::rct::compile_audit::sampled_matvec(*s.program,reinterpret_cast<const float*>(input),output);
            return {relative,elapsed(start),s.input_bytes+s.output_bytes};
        }
        std::vector<double> ref;
        if(s.op==1){
            auto* x=reinterpret_cast<const float*>(input);
            std::vector<float> a(x,x+s.program->cols);
            ref=ra::matrix_project(*s.program,a);
        }else{
            std::int32_t id=-1;std::memcpy(&id,input,sizeof(id));
            check(id>=0&&unsigned(id)<s.program->rows,"async audit lookup ID");
            ref=ra::matrix_row(*s.program,unsigned(id));
        }
        check(ref.size()*sizeof(float)==s.output_bytes,"async audit output extent");
        double err=0,norm=0;
        for(std::size_t i=0;i<ref.size();++i){
            check(std::isfinite(output[i])&&std::isfinite(ref[i]),"async native audit finite");
            double d=output[i]-ref[i];err+=d*d;norm+=ref[i]*ref[i];
        }
        double rel=std::sqrt(err/std::max(norm,1e-30));
        check(std::isfinite(rel)&&rel<2e-4,"async native audit parity");
        return {rel,elapsed(start),s.input_bytes+s.output_bytes};
    }

    // Canonical matrix_project accumulates column tiles in their serialized
    // order. Partition only the disjoint row bands; each task preserves
    // this order and writes an exclusive reference slice. No nested pool.
    Result verify_band(Sample& s,unsigned row){
        cuda_check(cudaSetDevice(0));cuda_check(cudaEventSynchronize(s.event));
        auto start=Clock::now();
        auto* x=reinterpret_cast<const float*>(slab_->data+s.input_offset);
        const auto cols=(s.program->cols+4095)/4096;
        const std::size_t first=std::size_t(row/2048)*cols;
        check(row<s.program->rows&&first+cols<=s.program->tiles.size(),"audit band geometry");
        auto n=std::min(2048u,s.program->rows-row);
        for(unsigned c=0;c<cols;++c){
            const auto& tile=s.program->tiles[first+c];auto sh=tile.object.shape;
            check(tile.row==row&&sh.rows==n&&tile.col+sh.cols<=s.program->cols,"audit band binding");
            std::vector<double> input(x+tile.col,x+tile.col+sh.cols);
            auto values=ra::project_float(tile.object,input,false);
            check(values.size()==n,"audit band result");
            for(unsigned r=0;r<n;++r)s.reference[row+r]+=values[r];
        }
        return {0,elapsed(start),0};
    }
    Result reduce_bands(Sample& s){
        double cpu=0;std::exception_ptr failure;
        for(auto& f:s.bands)try{cpu+=f.get().cpu_ms;}catch(...){if(!failure)failure=std::current_exception();}
        if(failure)std::rethrow_exception(failure);
        auto* y=reinterpret_cast<const float*>(slab_->data+s.output_offset);
        double err=0,norm=0;
        for(std::size_t i=0;i<s.reference.size();++i){
            const auto v=s.reference[i];
            check(std::isfinite(y[i])&&std::isfinite(v),"split audit finite");
            double d=y[i]-v;err+=d*d;norm+=v*v;
        }
        auto rel=std::sqrt(err/std::max(norm,1e-30));
        check(std::isfinite(rel)&&rel<2e-4,"split native audit parity");
        return {rel,cpu,s.input_bytes+s.output_bytes};
    }
    void enqueue(std::packaged_task<Result()> job){
        {std::lock_guard<std::mutex> lock(mutex_);
         check(!stopping_&&jobs_.size()<queue_limit_,"async audit queue bound");
         jobs_.push_back(std::move(job));}
        cv_.notify_one();
    }

public:
    explicit Batch(const std::vector<const ra::MatrixProgram*>& programs,unsigned workers,bool split=false):split_(split&&!roots::rct::compile_audit::quick()),sampled_(roots::rct::compile_audit::quick()){
        check(!programs.empty()&&workers>=1&&workers<=8,"async audit worker extent");
        std::size_t bytes=0;
        for(auto* p:programs){
            check(p&&(p->ops&3),"async audit program");
            for(unsigned op:{1u,2u})if(p->ops&op){
                auto s=std::make_unique<Sample>();s->program=p;s->op=op;
                s->input_bytes=op==1?std::size_t(p->cols)*sizeof(float):sizeof(std::int32_t);
                s->output_bytes=std::size_t(op==1?p->rows:p->cols)*sizeof(float);
                check(s->input_bytes&&s->output_bytes&&s->input_bytes<=64*1024*1024&&s->output_bytes<=64*1024*1024,"async audit sample extent");
                bytes=(bytes+63)&~std::size_t(63);s->input_offset=bytes;bytes+=s->input_bytes;
                bytes=(bytes+63)&~std::size_t(63);s->output_offset=bytes;bytes+=s->output_bytes;
                check(bytes<=64*1024*1024,"async audit pinned budget");
                if(split_&&op==1&&p->rows>2048){
                    s->reference.resize(p->rows,0.0);
                    s->bands.reserve((p->rows+2047)/2048);
                    queue_limit_+=(p->rows+2047)/2048;
                }else ++queue_limit_;
                check(queue_limit_<=65536,"async audit total task budget");
                cuda_check(cudaEventCreateWithFlags(&s->event,cudaEventDisableTiming));
                samples_.push_back(std::move(s));
            }
        }
        slab_=std::make_unique<Pinned>(bytes);
        try{
            for(unsigned i=0;i<std::min<std::size_t>(workers,queue_limit_);++i)workers_.emplace_back([this]{
                for(;;){
                    std::packaged_task<Result()> job;
                    {std::unique_lock<std::mutex> lock(mutex_);
                     cv_.wait(lock,[&]{return stopping_||!jobs_.empty();});
                     if(jobs_.empty()&&stopping_)return;
                     job=std::move(jobs_.front());jobs_.pop_front();}
                    job();
                }
            });
        }catch(...){shutdown();throw;}
    }
    Batch(const Batch&)=delete;Batch& operator=(const Batch&)=delete;
    ~Batch(){shutdown();samples_.clear();}
    void capture(const ra::MatrixProgram& p,unsigned op,const void* x,const void* y,cudaStream_t stream){
        auto it=std::find_if(samples_.begin(),samples_.end(),[&](const auto& s){return s->program==&p&&s->op==op;});
        check(it!=samples_.end()&&!(*it)->submitted&&x&&y&&stream,"async audit capture binding");
        auto& s=**it;
        s.stream=stream;s.submitted=true;
        // The native operation and both snapshots are on the actual
        // scheduler stream, before any subsequent node can reuse x or y.
        cuda_check(cudaMemcpyAsync(slab_->data+s.input_offset,x,s.input_bytes,cudaMemcpyDeviceToHost,stream));
        cuda_check(cudaMemcpyAsync(slab_->data+s.output_offset,y,s.output_bytes,cudaMemcpyDeviceToHost,stream));
        cuda_check(cudaEventRecord(s.event,stream));s.recorded=true;
        auto* sample=&s;
        if(!s.reference.empty()){
            for(unsigned row=0;row<s.program->rows;row+=2048){
                std::packaged_task<Result()> job([this,sample,row]{return verify_band(*sample,row);});
                s.bands.push_back(job.get_future());enqueue(std::move(job));++band_jobs_;
            }
        }else{
            std::packaged_task<Result()> job([this,sample]{return verify(*sample);});
            s.result=job.get_future();enqueue(std::move(job));
        }
        ++captured_;
    }
    void finish(){
        auto start=Clock::now();
        std::exception_ptr failure;
        for(auto& s:samples_)if(s->result.valid()||(!s->bands.empty()&&s->bands.front().valid())){
            try{auto r=s->result.valid()?s->result.get():reduce_bands(*s);max_rel_=std::max(max_rel_,r.relative_l2);bytes_+=r.bytes;cpu_ms_+=r.cpu_ms;++retired_;}
            catch(...){if(!failure)failure=std::current_exception();}
        }
        join_ms_+=elapsed(start);
        if(failure)std::rethrow_exception(failure);
    }
    std::size_t band_jobs()const{return band_jobs_;}
    std::size_t captured()const{return captured_;}
    std::size_t retired()const{return retired_;}
    std::uint64_t bytes()const{return bytes_;}
    double max_rel()const{return max_rel_;}
    double cpu_ms()const{return cpu_ms_;}
    double join_ms()const{return join_ms_;}
};
}
