#pragma once
#include "kv-live-cache.h"
#include "../roots-llama/roots-kv-vmm.h"
#include <map>
#include <tuple>
#include <chrono>
#include <future>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <iostream>
#include "ordered-trace.h"
namespace roots::rax2::kv::live_cache {
// Model-owned, retired native index. The temporary packed snapshots
// verify real bytes and positions; no fake immutable VRAM backing lease.
class NativeIndex {
    Service service_;
    using Key=std::tuple<std::uint64_t,std::uint64_t,unsigned,unsigned,unsigned>;
    struct Location {PageId id;std::string content;double priority;};
    std::map<Key,Location> current_;
    std::uint64_t pages_=0,rows_=0,rejected_=0,observations_=0;
    double priority_=0;
    struct Snapshot {
        roots_kv_vmm_head_sample sample{};
        std::vector<std::int64_t> positions;
        std::vector<std::uint16_t> keys,values;
        void rebind(){sample.positions=positions.data();sample.keys=keys.data();sample.values=values.data();}
    };
    struct Result {
        std::uint64_t pages=0,rows=0,rejected=0,observations=0,hits=0,restored=0,arc_restored=0;
        double priority=0;
        bool healthy=true;
    };
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Snapshot> pending_;
    bool has_pending_=false,stopping_=false;
    Result latest_{},published_{};
    std::uint64_t queued_=0,completed_sequence_=0,seen_sequence_=0;
    bool completed_=false;
    void harvest_locked(){
        completed_=completed_sequence_!=seen_sequence_;
        if(completed_){published_=latest_;seen_sequence_=completed_sequence_;}
    }
    static void word(roots::mobile::Sha256& sha,unsigned x){
        const unsigned char bytes[4]={static_cast<unsigned char>(x>>24),static_cast<unsigned char>(x>>16),
            static_cast<unsigned char>(x>>8),static_cast<unsigned char>(x)};
        sha.add(bytes,4);
    }
    static std::string hex(const unsigned* words){
        constexpr char digits[]="0123456789abcdef";
        std::string out;out.reserve(64);
        for(unsigned i=0;i<8;++i)for(int shift=28;shift>=0;shift-=4)out.push_back(digits[(words[i]>>shift)&15]);
        return out;
    }
    static bool verify(const roots_kv_vmm_head_sample& s){
        if(!s.owner||!s.group||!s.generation||s.end<=s.begin||s.end-s.begin>128||
            !s.count||s.count>s.end-s.begin||!s.width||s.width>512||!s.keys||!s.values||!s.positions)return false;
        roots::mobile::Sha256 content;word(content,0x4b565332u);
        word(content,s.width);word(content,0);word(content,s.head);word(content,s.begin);word(content,s.end);
        unsigned row=0;
        for(unsigned first=s.begin;first<s.end;first+=8){
            roots::mobile::Sha256 chunk;word(chunk,0x52434832u);
            const auto end=std::min(s.end,first+8);word(chunk,end-first);
        for(unsigned cell=first;cell<end;++cell){
            const unsigned offset=cell-s.begin;
            const bool visible=s.visible[offset/32]&(1u<<(offset%32));
            roots::mobile::Sha256 sha;word(sha,0x524f5731u);word(sha,visible?0:0xfc00u);
            if(visible){
                if(row>=s.count)return false;
                const auto* k=s.keys+std::size_t(row)*s.width;
                const auto* v=s.values+std::size_t(row)*s.width;
                // Preserve the exact big-endian word stream, but feed the
                // compressor one contiguous native row rather than 4-byte calls.
                unsigned char bytes[2048];
                std::size_t at=0;
                for(unsigned i=0;i<s.width;i+=2){
                    unsigned x=k[i],y=v[i];
                    if(i+1<s.width){x|=unsigned(k[i+1])<<16;y|=unsigned(v[i+1])<<16;}
                    for(unsigned z:{x,y})for(int shift=24;shift>=0;shift-=8)bytes[at++]=static_cast<unsigned char>(z>>shift);
                }
                sha.add(bytes,at);
                ++row;
            }
            for(auto value:sha.finish_words())word(chunk,value);
        }
        for(auto value:chunk.finish_words())word(content,value);
        }
        const auto digest=content.finish_words();
        return row==s.count&&std::equal(digest.begin(),digest.end(),s.digest);
    }
    static double half(unsigned x){
        const unsigned exponent=(x>>10)&31,mantissa=x&1023;
        if(exponent==31)return mantissa?std::numeric_limits<double>::quiet_NaN():
            (x&32768?-index::infinity:index::infinity);
        double result=exponent?std::ldexp(double(1024+mantissa),int(exponent)-25):std::ldexp(double(mantissa),-24);
        return x&32768?-result:result;
    }
    void observe(const roots_kv_vmm_head_sample& s,bool verified){
        if(!verified){++rejected_;return;}
        std::vector<double> k(std::size_t(s.count)*s.width),v(k.size());
        for(std::size_t i=0;i<k.size();++i){k[i]=half(s.keys[i]);v[i]=half(s.values[i]);}
        const auto page=(s.group<<32)|s.begin;
        PageDescriptor p{{s.owner,page,s.generation,s.layer,s.head,s.head},s.count,s.width,s.width,
            Encoding::f16,Encoding::f16,true,
            {reinterpret_cast<std::uintptr_t>(s.keys),k.size()*sizeof(std::uint16_t)},
            {reinterpret_cast<std::uintptr_t>(s.values),v.size()*sizeof(std::uint16_t)}};
        try{
            auto bound=service_.bind(p,s.positions,k.data(),v.data());
            // Actual post-merge attention mass, measured on the device.
            // Transfer cost is the amortized retirement snapshot cost,
            // not an invented GPU compute latency. Coactivation is the
            // preceding observed segment in the same head/query.
            PageId predecessor{};
            const Key key{s.owner,s.group,s.layer,s.head,s.begin};
            auto before=current_.lower_bound(key);
            if(before!=current_.begin()){
                --before;
                if(std::get<0>(before->first)==s.owner&&std::get<1>(before->first)==s.group&&
                    std::get<2>(before->first)==s.layer&&std::get<3>(before->first)==s.head)
                    predecessor=before->second.id;
            }
            arc::ActivityTrace trace{p.id,predecessor,1,s.digest[0],0,s.mass,s.retrieval_us};
            if(service_.arc.observe(bound,p.id,trace,4096)){
                ++observations_;
                const auto priority=service_.arc.priority(bound,p.id,4096);
                priority_=std::max(priority_,priority);
                current_[key]={p.id,bound.indexed.content,priority};
            }else current_[key]={p.id,bound.indexed.content,0};
            ++pages_;rows_+=s.count;
        }catch(const std::invalid_argument&){++rejected_;}
    }
    Result process(std::vector<Snapshot>& snapshots){
        ROOTS_ORDER_SCOPE("kv.canonical.worker",snapshots.size());
        for(auto& x:snapshots)x.rebind();
        std::vector<unsigned char> verified(snapshots.size());
        const auto workers=std::min<std::size_t>(4,snapshots.size());
        std::vector<std::future<void>> tasks;
        for(std::size_t w=0;w<workers;++w)tasks.push_back(std::async(std::launch::async,[&,w]{
            ROOTS_ORDER_SCOPE("kv.canonical.verify_worker",w);
            for(std::size_t i=w;i<snapshots.size();i+=workers)verified[i]=verify(snapshots[i].sample);
        }));
        for(auto& task:tasks)task.get();
        current_.clear();pages_=rows_=rejected_=observations_=0;priority_=0;
        const auto before=service_.index_hits();
        {ROOTS_ORDER_SCOPE("kv.canonical.bind",snapshots.size());
            for(std::size_t i=0;i<snapshots.size();++i)observe(snapshots[i].sample,verified[i]!=0);}
        ROOTS_ORDER_CALL("kv.canonical.checkpoint",service_.checkpoint(512));
        return {pages_,rows_,rejected_,observations_,service_.index_hits()-before,
            service_.index_restored(),service_.arc_restored(),priority_,service_.healthy()};
    }
    void run(){
        for(;;){
            std::vector<Snapshot> snapshots;
            {std::unique_lock lock(mutex_);cv_.wait(lock,[&]{return stopping_||has_pending_;});
             if(!has_pending_&&stopping_)return;
             snapshots=std::move(pending_);has_pending_=false;}
            cv_.notify_all();
            Result result{};
            try{result=process(snapshots);std::cerr<<"rax_canonical_worker=complete pages="<<result.pages<<" rows="<<result.rows<<" rejected="<<result.rejected<<" index_hits="<<result.hits<<std::endl;}
            catch(const std::exception& e){result.healthy=false;std::cerr<<"rax_canonical_worker_failed="<<e.what()<<std::endl;}
            catch(...){result.healthy=false;}
            {std::lock_guard lock(mutex_);latest_=result;++completed_sequence_;}
        }
    }
public:
    NativeIndex(const std::filesystem::path& root,const std::string& model):
        service_(root,index::PageIdentity{model,1,1},512,4096,1,16384){
        published_.healthy=service_.healthy();published_.restored=service_.index_restored();published_.arc_restored=service_.arc.restored();
        worker_=std::thread([this]{run();});
    }
    ~NativeIndex(){
        {std::lock_guard lock(mutex_);stopping_=true;}
        cv_.notify_all();if(worker_.joinable())worker_.join();
    }
    void collect(const roots_kv_vmm_owner* owner){
        {std::unique_lock lock(mutex_);
         if(has_pending_){ROOTS_ORDER_SCOPE("kv.canonical.queue.backpressure",1);cv_.wait(lock,[&]{return !has_pending_;});}
         harvest_locked();}
        std::vector<Snapshot> snapshots;
        ROOTS_ORDER_CALL("kv.canonical.snapshot",roots_kv_vmm_visit_head_samples(owner,&snapshots,[](void* u,const roots_kv_vmm_head_sample& s){
            if(!s.count||s.count>128||!s.width||s.width>512||!s.positions||!s.keys||!s.values)return;
            auto& out=*static_cast<std::vector<Snapshot>*>(u);Snapshot x;x.sample=s;
            const auto n=std::size_t(s.count)*s.width;
            x.positions.assign(s.positions,s.positions+s.count);
            x.keys.assign(s.keys,s.keys+n);x.values.assign(s.values,s.values+n);
            out.push_back(std::move(x));
        }));
        std::cout<<"rax_canonical_snapshot=queued pages="<<snapshots.size()<<std::endl;
        {std::lock_guard lock(mutex_);pending_=std::move(snapshots);has_pending_=true;++queued_;}
        cv_.notify_all();
    }
    std::uint64_t queued()const{return queued_;}
    bool completed()const{return completed_;}
    std::uint64_t pages()const{return completed_?published_.pages:0;}
    std::uint64_t rows()const{return completed_?published_.rows:0;}
    std::uint64_t rejected()const{return completed_?published_.rejected:0;}
    std::uint64_t observations()const{return completed_?published_.observations:0;}
    std::uint64_t index_hits()const{return completed_?published_.hits:0;}
    std::uint64_t restored()const{return published_.restored;}
    std::uint64_t arc_restored()const{return published_.arc_restored;}
    double priority()const{return completed_?published_.priority:0;}
    bool healthy()const{return published_.healthy;}
};
}
