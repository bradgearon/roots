#pragma once
#include "memory-fabric.h"
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <thread>
#include <type_traits>
namespace roots::memory {
// Bounded FIFO executor. All accesses use this queue. No caller-owned
// raw buffers cross threads. Futures establish the completion boundary.
class async_fabric {
    fabric core_;
    const std::size_t limit_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::function<void()>> jobs_;
    bool closing_=false;
    std::thread worker_;
    static std::size_t valid(std::size_t n){if(!n)throw std::invalid_argument("zero queue size");return n;}
    void work(){
        for(;;){
            std::function<void()> job;
            {std::unique_lock<std::mutex> lock(mutex_);ready_.wait(lock,[&]{return closing_||!jobs_.empty();});if(jobs_.empty())return;job=std::move(jobs_.front());jobs_.pop_front();}
            job();
        }
    }
public:
    explicit async_fabric(std::size_t max_pending=32,std::size_t staging=8*1024*1024)
        :core_(staging),limit_(valid(max_pending)),worker_([this]{work();}){}
    async_fabric(const async_fabric&)=delete;
    async_fabric& operator=(const async_fabric&)=delete;
    ~async_fabric(){{std::lock_guard<std::mutex> lock(mutex_);closing_=true;}ready_.notify_all();worker_.join();}
    // Trusted extension. Captures own their state; no queue re-entry,
    // escaped core references or unjoined native work.
    template<class F> auto submit(F&& f)->std::future<std::invoke_result_t<F,fabric&>>{
        using R=std::invoke_result_t<F,fabric&>;
        static_assert(!std::is_reference_v<R>,"cannot return a borrowed reference");
        auto task=std::make_shared<std::packaged_task<R()>>([this,fn=std::forward<F>(f)]() mutable -> R{return fn(core_);});
        auto result=task->get_future();
        {std::lock_guard<std::mutex> lock(mutex_);if(closing_||jobs_.size()>=limit_)throw std::runtime_error("memory queue full or closed");jobs_.emplace_back([task]{(*task)();});}
        ready_.notify_one();return result;
    }
    auto add_device(std::string hw,std::shared_ptr<provider> p,bytes n){return submit([hw=std::move(hw),p=std::move(p),n](fabric& f){f.add_device(hw,p,n);});}
    auto allocate(std::string hw,bytes n){return submit([hw=std::move(hw),n](fabric& f){return f.allocate(hw,n);});}
    auto prefetch(std::string hw,std::filesystem::path p){return submit([hw=std::move(hw),p=std::move(p)](fabric& f){return f.load_file(hw,p);});}
    auto transfer(address s,address d,bytes n){return submit([s=std::move(s),d=std::move(d),n](fabric& f){return f.transfer(s,d,n);});}
    auto upload(address d,std::vector<unsigned char> b){return submit([d=std::move(d),b=std::move(b)](fabric& f){f.upload(d,b.data(),b.size());});}
    auto download(address a,bytes n){return submit([a=std::move(a),n](fabric& f){if(!n||n>f.remaining(a))throw std::out_of_range("download");std::vector<unsigned char> b(host_size(n));f.download(a,b.data(),b.size());return b;});}
    auto release(address a){return submit([a=std::move(a)](fabric& f){f.release(a);});}
    auto release_and_trim(address a){return submit([a=std::move(a)](fabric& f){return f.release_and_trim(a);});}
    auto trim(std::string hw){return submit([hw=std::move(hw)](fabric& f){return f.trim(hw);});}
    auto publish(std::string name,address a){return submit([name=std::move(name),a=std::move(a)](fabric& f){f.publish(name,a);});}
    auto resolve(std::string name){return submit([name=std::move(name)](fabric& f){return f.resolve(name);});}
};
}
