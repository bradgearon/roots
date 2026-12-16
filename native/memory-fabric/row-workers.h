#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <cstdint>
#include <stdexcept>
namespace roots::memory {
class RowWorkers {
    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable work_,done_;
    std::function<void(unsigned,unsigned)> job_;
    std::atomic<unsigned> next_{0};
    unsigned rows_=0,remaining_=0,chunk_=32;
    uint64_t epoch_=0;
    bool stopping_=false;
    std::exception_ptr error_;
    void run_rows(){
        try{
            for(;;){const auto a=next_.fetch_add(chunk_,std::memory_order_relaxed);if(a>=rows_)break;
                job_(a,std::min(a+chunk_,rows_));}
        }catch(...){std::lock_guard<std::mutex> l(lock_);if(!error_)error_=std::current_exception();}
    }
    void worker(){
        uint64_t seen=0;
        for(;;){
            {std::unique_lock<std::mutex> l(lock_);work_.wait(l,[&]{return stopping_||epoch_!=seen;});
             if(stopping_)return;seen=epoch_;}
            run_rows();
            {std::lock_guard<std::mutex> l(lock_);if(--remaining_==0)done_.notify_one();}
        }
    }
    void stop()noexcept{
        {std::lock_guard<std::mutex> l(lock_);stopping_=true;}work_.notify_all();
        for(auto& t:threads_)if(t.joinable())t.join();
    }
public:
    explicit RowWorkers(unsigned n){
        if(n<1||n>16)throw std::invalid_argument("packed CPU worker count");
        try{for(unsigned i=1;i<n;++i)threads_.emplace_back([this]{worker();});}
        catch(...){stop();throw;}
    }
    ~RowWorkers(){stop();}
    RowWorkers(const RowWorkers&)=delete;RowWorkers& operator=(const RowWorkers&)=delete;
    // Caller serializes this object. No work is retained after return.
    template<class F> void rows(unsigned n,F&& f){
        if(!n)return;
        if(threads_.empty()||n<128){f(0,n);return;}
        {std::lock_guard<std::mutex> l(lock_);job_=std::forward<F>(f);rows_=n;next_=0;
         // Large homogeneous packed projections do not need thousands of
         // contended 32-row atomic claims. Keep enough chunks to balance
         // heterogeneous ARM cores, but preserve contiguous weight reads.
         chunk_=std::clamp(unsigned((n/((threads_.size()+1)*16)+31)/32*32),32u,256u);
         remaining_=unsigned(threads_.size());error_=nullptr;++epoch_;}
        work_.notify_all();run_rows();
        std::unique_lock<std::mutex> l(lock_);done_.wait(l,[&]{return !remaining_;});
        job_={};if(error_)std::rethrow_exception(error_);
    }
};

}
