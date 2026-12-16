#pragma once
// Model-independent, exact projection cache. Graphs borrow device views;
// persistent records use the existing RAX IndexedArchive format.
#include "projection-adapter.h"
#include "persistent-memo.h"
#include "operation-memo-layout.h"
#include <cuda_runtime_api.h>
#include <map>
#include <tuple>
#include <memory>
#include <algorithm>
#include <stdexcept>
#include <set>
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
    std::mutex mutex_;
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
    std::uint64_t saved()const noexcept{return saved_.load();}
};
class ResidentMemo {
    struct Allocation {
        void* ptr=nullptr;
        ~Allocation(){if(ptr)(void)cudaFree(ptr);}
        Allocation()=default;Allocation(const Allocation&)=delete;
        void swap(Allocation& other)noexcept{std::swap(ptr,other.ptr);}
        bool allocate(std::size_t n){
            if(cudaMalloc(&ptr,n)!=cudaSuccess){(void)cudaGetLastError();return false;}
            if(cudaMemset(ptr,0,n)!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess){(void)cudaFree(ptr);ptr=nullptr;(void)cudaGetLastError();return false;}
            return true;
        }
    };
    using Key=std::tuple<std::uint64_t,std::uint64_t,std::uintptr_t,unsigned,unsigned,unsigned,unsigned>;
    struct Entry {
        Allocation data;generic_memo::View view{};unsigned id=0;
        fs::path path;bool grow=false;
    };
    std::map<Key,std::unique_ptr<Entry>> entries_;
    std::set<fs::path> paths_;
    Allocation control_;
    std::size_t budget_=0,used_=0;
    unsigned initial_slots_=0;
    bool allocation_failed_=false;
    const void* owner_=nullptr;
    fs::path directory_;
    std::unique_ptr<ProjectionArchive> archive_;
    std::uint64_t restored_=0;
    static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
    static std::size_t bytes(unsigned slots,unsigned words){return std::size_t(slots)*(words+3)*4;}
    generic_memo::View view(Allocation& data,unsigned slots,unsigned words)const{
        auto* base=static_cast<std::uint32_t*>(data.ptr);
        auto* ctrl=static_cast<std::uint32_t*>(control_.ptr);
        generic_memo::View v{base,base+std::size_t(slots)*words,
                 reinterpret_cast<std::uint64_t*>(ctrl+4),ctrl,slots,words};
        v.enabled=ctrl+2;v.retain=true;v.fingerprints=v.dirty+slots;v.scores=v.fingerprints+slots;
        return v;
    }
    static bool valid_record(const std::uint32_t* r,unsigned words,unsigned nx,unsigned ny){
        if(words!=generic_memo::extent(nx,ny)||!r[0]||r[1]!=1||r[2]!=2||r[3]!=nx||r[4]!=ny)return false;
        unsigned h=0;
        for(unsigned i=0;i<nx;++i)h^=operation_memo::mix(r[generic_memo::header_words+i],i);
        h^=operation_memo::mix(1,nx)^operation_memo::mix(2,nx+1)^
            operation_memo::mix(ny,nx+2)^operation_memo::mix(nx,nx+3);
        return r[0]==(h?h:1);
    }
    // Keep graph allocations small until a tensor actually needs more slots.
    unsigned capacity(unsigned desired,unsigned words)const{
        return unsigned(std::min<std::size_t>(desired,(budget_-used_)/bytes(1,words)));
    }
public:
    struct Bound {generic_memo::View view{};unsigned id=0;};
    struct Stats {std::uint64_t lookups=0,hits=0;std::size_t bytes=0,tensors=0;
                  std::uint64_t restored=0,saved=0,slots=0;};
    ResidentMemo(std::size_t budget,unsigned slots,fs::path directory,std::string identity):
        budget_(budget),initial_slots_(slots),directory_(std::move(directory)){
        if(budget_<32||!slots||!control_.allocate(32)){budget_=0;return;}
        used_=32;
        if(directory_.empty())throw std::invalid_argument("RAX audio persistence directory required");
        fs::create_directories(directory_);
        archive_=std::make_unique<ProjectionArchive>(std::move(identity));
        std::cerr<<"roots_audio_rax_persistence=enabled path="<<directory_.string()<<" initial_slots="<<slots
                 <<" capacity_bytes="<<budget_<<"\n";
    }
    ~ResidentMemo(){
        try{checkpoint(false);}catch(const std::exception& e){std::cerr<<"roots_audio_rax_persistence=failed reason="<<e.what()<<"\n";}
        archive_.reset();
    }
    bool available()const noexcept{return control_.ptr!=nullptr;}
    void enable(bool on){
        if(!available())return;
        const std::uint32_t v=on?1:0;
        ck(cudaMemcpy(static_cast<std::uint32_t*>(control_.ptr)+2,&v,4,cudaMemcpyHostToDevice));
    }
    Bound bind(const void* owner,std::uint64_t registration,std::uint64_t offset,
                const Binding& b,std::uint64_t stable_object,std::uint64_t stable_offset){
        if(!available()||!owner||!registration||!b.qualified||!b.weights||
           b.plan.experts!=1||!memo_route(b.plan.route))return {};
        if(!owner_)owner_=owner;
        if(owner_!=owner)return {};
        const Key key{registration,offset,reinterpret_cast<std::uintptr_t>(b.weights),
            b.plan.type,b.plan.rows,b.plan.cols,unsigned(b.plan.route)};
        auto hit=entries_.find(key);
        if(hit!=entries_.end())return {hit->second->view,hit->second->id};
        const auto words=unsigned(generic_memo::extent(b.plan.cols,b.plan.rows));
        if(!words||allocation_failed_||entries_.size()>=UINT32_MAX-1)return {};
        auto e=std::make_unique<Entry>();
        // Symbolic tensor identity is stable across allocations and graph
        // capture. Each isolated table uses wire tensor ID 1.
        e->path=directory_/(std::to_string(stable_object)+"-"+std::to_string(stable_offset)+"-"+
            std::to_string(b.plan.type)+"-"+std::to_string(b.plan.rows)+"-"+std::to_string(b.plan.cols)+"-"+
            std::to_string(unsigned(b.plan.route))+".rax");
        if(paths_.count(e->path))throw std::runtime_error("duplicate persistent projection identity");
        unsigned slots=capacity(initial_slots_,words);
        if(!slots)return {};
        std::vector<std::pair<unsigned,std::vector<std::uint32_t>>> records;
        const unsigned max_fit=capacity(ProjectionArchive::max_slots,words);
        archive_->restore(e->path,words,[&](std::uint64_t i,const persist::Bytes& data){
            if(i>=max_fit)return false;
            std::vector<std::uint32_t> record(words);
            std::memcpy(record.data(),data.data(),data.size());
            if(valid_record(record.data(),words,b.plan.cols,b.plan.rows)){
                records.emplace_back(unsigned(i),std::move(record));
                while(slots<=i)slots=std::min(max_fit,slots*2);
            }
            return true;
        });
        if(!e->data.allocate(bytes(slots,words))){allocation_failed_=true;return {};}
        e->id=unsigned(entries_.size()+1);e->view=view(e->data,slots,words);
        if(!records.empty()){
            std::vector<std::uint32_t> table(std::size_t(slots)*words),fp(slots),scores(slots);
            for(const auto& record:records){
                std::copy(record.second.begin(),record.second.end(),table.begin()+std::size_t(record.first)*words);
                fp[record.first]=record.second[0];scores[record.first]=1;
            }
            ck(cudaMemcpy(e->view.records,table.data(),table.size()*4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(e->view.fingerprints,fp.data(),slots*4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(e->view.scores,scores.data(),slots*4,cudaMemcpyHostToDevice));
            restored_+=records.size();
        }
        const Bound result{e->view,e->id};
        paths_.insert(e->path);entries_.emplace(key,std::move(e));used_+=bytes(slots,words);return result;
    }
    // Called only after the executor's stream has retired. Disk writes use
    // immutable copies on one bounded archive worker, never graph memory.
    bool checkpoint(bool allow_growth=true){
        if(!archive_)return false;
        bool due=false;
        for(auto& item:entries_){
            auto& e=*item.second;const auto v=e.view;
            std::vector<std::uint32_t> directory(std::size_t(v.slots)*2);
            ck(cudaMemcpy(directory.data(),v.dirty,directory.size()*4,cudaMemcpyDeviceToHost));
            ProjectionArchive::Batch batch;batch.path=e.path;batch.words=v.stride;
            unsigned occupied=0;
            for(unsigned i=0;i<v.slots;++i){
                if(directory[v.slots+i])++occupied;
                if(directory[i])batch.slots.push_back(i);
            }
            if(batch.slots.empty())continue;
            const auto stride=std::size_t(v.stride)*4;
            std::vector<std::uint32_t> table(std::size_t(v.slots)*v.stride);
            ck(cudaMemcpy(table.data(),v.records,table.size()*4,cudaMemcpyDeviceToHost));
            batch.records.resize(batch.slots.size()*stride);
            for(std::size_t i=0;i<batch.slots.size();++i)
                std::memcpy(batch.records.data()+i*stride,table.data()+std::size_t(batch.slots[i])*v.stride,stride);
            archive_->submit(std::move(batch));ck(cudaMemset(v.dirty,0,v.slots*4));
            const auto next=std::min(ProjectionArchive::max_slots,v.slots*2);
            if(allow_growth&&!allocation_failed_&&occupied>=v.slots-v.slots/4&&next>v.slots&&
               bytes(next-v.slots,v.stride)<=budget_-used_){e.grow=true;due=true;}
        }
        return due;
    }
    // Graphs referring to old table pointers must already be destroyed.
    void grow(){
        for(auto& item:entries_){
            auto& e=*item.second;if(!e.grow)continue;e.grow=false;
            const auto old=e.view;
            const auto next=std::min(ProjectionArchive::max_slots,old.slots*2);
            const auto extra=bytes(next-old.slots,old.stride);
            if(extra>budget_-used_)continue;
            Allocation fresh;
            if(!fresh.allocate(bytes(next,old.stride))){allocation_failed_=true;break;}
            const auto v=view(fresh,next,old.stride);
            ck(cudaMemcpy(v.records,old.records,std::size_t(old.slots)*old.stride*4,cudaMemcpyDeviceToDevice));
            ck(cudaMemcpy(v.fingerprints,old.fingerprints,old.slots*4,cudaMemcpyDeviceToDevice));
            ck(cudaMemcpy(v.scores,old.scores,old.slots*4,cudaMemcpyDeviceToDevice));
            e.data.swap(fresh);e.view=v;used_+=extra;
        }
    }
    Stats stats()const{
        Stats s{};s.bytes=used_;s.tensors=entries_.size();s.restored=restored_;s.saved=archive_?archive_->saved():0;
        for(const auto& item:entries_)s.slots+=item.second->view.slots;
        if(available()){
            std::uint64_t counts[2]{};
            ck(cudaMemcpy(counts,static_cast<const std::uint32_t*>(control_.ptr)+4,sizeof(counts),cudaMemcpyDeviceToHost));
            s.lookups=counts[0];s.hits=counts[1];
        }
        return s;
    }
};
} // namespace roots::rax2::projection
