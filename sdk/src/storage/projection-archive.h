#pragma once
// Shared owner-local asynchronous writer for exact RAX records.
#include "persistent-memo.h"
#include <utility>
namespace roots::rax2::projection {
namespace fs=std::filesystem;
class ProjectionArchive {
public:
    static constexpr unsigned max_slots=4096;
    struct Batch {
        fs::path path;unsigned words=0;
        std::vector<unsigned> slots;
        persist::Bytes records;
    };
private:
    std::string identity_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Batch> jobs_;
    std::size_t queued_=0;
    bool stop_=false,failed_=false;
    std::atomic<std::uint64_t> saved_{0};
    std::thread worker_;
    void run()noexcept{
        try{
            for(;;){
                Batch job;
                {std::unique_lock lock(mutex_);
                 cv_.wait(lock,[&]{return stop_||!jobs_.empty();});
                 if(jobs_.empty())break;
                 job=std::move(jobs_.front());jobs_.pop_front();}
                const auto stride=std::size_t(job.words)*4;
                persist::IndexedArchive archive(job.path,max_slots,stride,0,0,identity_);
                persist::Bytes record(stride);
                for(std::size_t i=0;i<job.slots.size();++i){
                    std::memcpy(record.data(),job.records.data()+i*stride,stride);
                    archive.operation(job.slots[i],record);
                }
                archive.flush();saved_+=job.slots.size();
                {std::lock_guard lock(mutex_);queued_-=job.records.size();}
                cv_.notify_all();
            }
        }catch(const std::exception& e){
            {std::lock_guard lock(mutex_);failed_=true;jobs_.clear();queued_=0;}
            cv_.notify_all();std::cerr<<"roots_audio_rax_persistence=failed reason="<<e.what()<<"\n";
        }catch(...){
            {std::lock_guard lock(mutex_);failed_=true;jobs_.clear();queued_=0;}
            cv_.notify_all();std::cerr<<"roots_audio_rax_persistence=failed reason=unknown\n";
        }
    }
public:
    explicit ProjectionArchive(std::string identity):identity_(std::move(identity)){
        if(identity_.size()!=64||!std::all_of(identity_.begin(),identity_.end(),[](char c){
            return (c>='0'&&c<='9')||(c>='a'&&c<='f');}))throw std::invalid_argument("RAX audio archive identity");
        worker_=std::thread([this]{run();});
    }
    ~ProjectionArchive(){
        {std::lock_guard lock(mutex_);stop_=true;}
        cv_.notify_all();if(worker_.joinable())worker_.join();
        std::cerr<<"roots_audio_rax_persistence="<<(failed_?"failed":"flushed")<<" saved_records="<<saved_.load()<<"\n";
    }
    template<class Visitor> void restore(const fs::path& path,unsigned words,Visitor&& visit){
        if(!fs::exists(path))return;
        persist::IndexedArchive archive(path,max_slots,std::size_t(words)*4,0,0,identity_);
        archive.visit_operations(std::forward<Visitor>(visit));
    }
    void submit(Batch batch){
        if(batch.slots.empty())return;
        constexpr std::size_t limit=64ull*1024*1024;
        const auto bytes=batch.records.size();
        std::unique_lock lock(mutex_);
        cv_.wait(lock,[&]{return failed_||queued_==0||(bytes<=limit&&queued_<=limit-bytes);});
        if(failed_)throw std::runtime_error("RAX audio persistent writer failed");
        jobs_.push_back(std::move(batch));queued_+=bytes;
        lock.unlock();cv_.notify_all();
    }
    // A live inference request must not wait for disk throughput.
    // On saturation the owner retains its dirty record for a later boundary.
    bool try_submit(Batch&& batch){
        if(batch.slots.empty())return true;
        constexpr std::size_t limit=64ull*1024*1024;
        const auto bytes=batch.records.size();
        std::unique_lock lock(mutex_);
        if(failed_||stop_||bytes>limit||queued_>limit-bytes)return false;
        jobs_.push_back(std::move(batch));queued_+=bytes;
        lock.unlock();cv_.notify_all();return true;
    }
    void ensure_healthy()const{std::lock_guard lock(mutex_);if(failed_)throw std::runtime_error("RAX operation archive writer failed");}
    std::uint64_t saved()const noexcept{return saved_.load();}
};
} // namespace roots::rax2::projection
