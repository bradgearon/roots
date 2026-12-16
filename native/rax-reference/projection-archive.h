#pragma once
// Shared owner-local asynchronous writer for exact RAX records.
#include "persistent-memo.h"
#include <utility>
#include <map>
#include <charconv>
namespace roots::rax2::projection {
namespace fs=std::filesystem;
class ProjectionArchive {
public:
    // Legacy on-disk block geometry. Additional blocks are separate files;
    // the logical tensor slot space is not restricted to this shard size.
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
    static fs::path shard_path(const fs::path& base,unsigned shard){
        if(!shard)return base;
        auto path=base;path+=".part-"+std::to_string(shard);return path;
    }
    void run()noexcept{
        try{
            for(;;){
                Batch job;
                {std::unique_lock lock(mutex_);
                 cv_.wait(lock,[&]{return stop_||!jobs_.empty();});
                 if(jobs_.empty())break;
                 job=std::move(jobs_.front());jobs_.pop_front();}
                const auto stride=std::size_t(job.words)*4;
                std::map<unsigned,std::vector<std::size_t>> shards;
                for(std::size_t i=0;i<job.slots.size();++i)shards[job.slots[i]/max_slots].push_back(i);
                persist::Bytes record(stride);
                for(const auto& [shard,indices]:shards){
                    persist::IndexedArchive archive(shard_path(job.path,shard),max_slots,stride,0,0,identity_);
                    for(auto i:indices){
                        std::memcpy(record.data(),job.records.data()+i*stride,stride);
                        archive.operation(job.slots[i]%max_slots,record);
                    }
                    archive.flush();saved_+=indices.size();
                }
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
        bool more=true;
        auto load=[&](const fs::path& file,unsigned shard){
            persist::IndexedArchive archive(file,max_slots,std::size_t(words)*4,0,0,identity_);
            archive.visit_operations([&](std::uint64_t slot,const auto& record){
                more=visit(std::uint64_t(shard)*max_slots+slot,record);
                return more;
            });
        };
        if(fs::exists(path))load(path,0);
        if(!more)return;
        if(!fs::exists(path.parent_path()))return;
        const auto prefix=path.filename().string()+".part-";
        std::map<unsigned,fs::path> shards;
        for(const auto& entry:fs::directory_iterator(path.parent_path())){
            if(!entry.is_regular_file())continue;
            const auto name=entry.path().filename().string();
            if(name.compare(0,prefix.size(),prefix)!=0)continue;
            unsigned shard=0;const auto* begin=name.data()+prefix.size();const auto* end=name.data()+name.size();
            const auto parsed=std::from_chars(begin,end,shard);
            if(parsed.ec==std::errc{}&&parsed.ptr==end&&shard&&shard<=UINT32_MAX/max_slots)
                shards.emplace(shard,entry.path());
        }
        for(const auto& [shard,file]:shards){if(!more)break;load(file,shard);}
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
