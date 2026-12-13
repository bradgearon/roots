#pragma once
#include "striped-storage.h"

namespace roots::memory {
// A reusable, seekable logical byte source. Opens each shard once.
// The validated manifest is owned by this reader; Windows file handles
// deny writes/deletes for their lifetime. On other platforms the caller
// must ensure the generation remains immutable. Not a content hash or
// direct-to-GPU transfer API. No llama/GGML/accelerator dependency.
class rootsmap_reader {
    striped::layout map_;
    std::vector<std::unique_ptr<striped::file>> files_;
    mutable std::mutex mutex_;
    bytes read_bytes_=0,parallel_reads_=0,raw_bytes_=0;
    bool parallel_=false;
public:
    explicit rootsmap_reader(striped::layout map,bool parallel=false):map_(std::move(map)),parallel_(parallel){
        const auto lengths=striped::validate(map_);
        files_.reserve(map_.files.size());
        for(size_t i=0;i<map_.files.size();++i){
            const auto& p=map_.files[i];
            if(!std::filesystem::is_regular_file(p)||std::filesystem::file_size(p)!=lengths[i])
                throw std::runtime_error("RootsMap shard length mismatch");
            auto handle=std::make_unique<striped::file>(p,false);
#ifdef _WIN32
            LARGE_INTEGER size{};
            if(!GetFileSizeEx(handle->buffered_handle(),&size)||size.QuadPart<0||bytes(size.QuadPart)!=lengths[i])
                throw std::runtime_error("RootsMap opened shard length mismatch");
#endif
            files_.push_back(std::move(handle));
        }
    }
    explicit rootsmap_reader(const std::filesystem::path& manifest,bool parallel=false):rootsmap_reader(striped::read_map(manifest),parallel){}
    rootsmap_reader(const rootsmap_reader&)=delete;
    rootsmap_reader& operator=(const rootsmap_reader&)=delete;
    bytes size()const noexcept{return map_.size;}
    bytes read_bytes()const{std::lock_guard<std::mutex> lock(mutex_);return read_bytes_;}
    bytes parallel_reads()const{std::lock_guard<std::mutex> lock(mutex_);return parallel_reads_;}
    bytes raw_bytes()const{std::lock_guard<std::mutex> lock(mutex_);return raw_bytes_;}
    // Exact read; on failure the destination may be partly written and
    // must not be published. Each piece is bounded by the stripe size.
    void read_at(bytes offset,void* destination,size_t count){
        check_range(map_.size,offset,count);
        if(!count)return;
        if(!destination)throw std::invalid_argument("RootsMap destination");
        std::lock_guard<std::mutex> lock(mutex_);
        auto* out=static_cast<unsigned char*>(destination);
        struct part {bytes physical;size_t n;unsigned char* dest;};
        std::vector<std::vector<part>> lanes(parallel_?files_.size():0);
        bytes at=offset,left=count;
        while(left){
            const auto& r=map_.regions.at(host_size(at/map_.stripe));
            if(at<r.logical||at-r.logical>=r.length)throw std::logic_error("RootsMap lookup");
            const auto rel=at-r.logical;
            const auto n=std::min(left,r.length-rel);
            if(parallel_)lanes[r.lane].push_back({r.physical+rel,host_size(n),out});
            else{
                if(files_[r.lane]->read(r.physical+rel,out,host_size(n)))raw_bytes_+=n;
                read_bytes_=n>UINT64_MAX-read_bytes_?UINT64_MAX:read_bytes_+n;
            }
            at+=n;out+=host_size(n);left-=n;
        }
        if(parallel_){
            size_t active=0;
            for(const auto& lane:lanes)if(!lane.empty())++active;
            auto read_lane=[&](size_t i){
                bytes raw=0;
                for(const auto& p:lanes[i])if(files_[i]->read(p.physical,p.dest,p.n))raw+=p.n;
                return raw;
            };
            // One outstanding reader per shard: striped::file owns a
            // single event/stream. Each writes disjoint destination ranges.
            // All futures retire before the caller may publish or free RAM.
            bytes raw=0;
            if(active>1){
                std::vector<std::future<bytes>> jobs;
                for(size_t i=0;i<lanes.size();++i)if(!lanes[i].empty())
                    jobs.push_back(std::async(std::launch::async,read_lane,i));
                std::exception_ptr failure;
                for(auto& job:jobs)try{raw+=job.get();}catch(...){if(!failure)failure=std::current_exception();}
                if(failure)std::rethrow_exception(failure);
                ++parallel_reads_;
            }else for(size_t i=0;i<lanes.size();++i)if(!lanes[i].empty())raw+=read_lane(i);
            raw_bytes_+=raw;
            read_bytes_=count>UINT64_MAX-read_bytes_?UINT64_MAX:read_bytes_+count;
        }
    }
};

// Bounded double buffering above the validated logical reader. Only
// the caller thread publishes into the backend; the read worker never
// touches a model allocation or invokes GGML. Future destruction joins
// an in-flight read even when publication throws.
class rootsmap_pipeline {
    using clock=std::chrono::steady_clock;
    struct interval {clock::time_point start,end;};
    size_t chunk_;
    std::unique_ptr<striped::scratch> buffers_[2];
    bytes scheduled_=0,completed_=0,read_ahead_=0;
    double overlap_ms_=0;
public:
    explicit rootsmap_pipeline(size_t chunk):chunk_(chunk){
        if(!chunk||chunk>128*striped::mib)throw std::invalid_argument("RootsMap pipeline chunk cap");
    }
    bytes read_ahead_bytes()const noexcept{return read_ahead_;}
    bytes completed_bytes()const noexcept{return completed_;}
    double overlap_ms()const noexcept{return overlap_ms_;}
    bytes staging_bytes()const noexcept{return chunk_*(unsigned(bool(buffers_[0]))+unsigned(bool(buffers_[1])));}
    template<class Publish>
    void read(rootsmap_reader& reader,bytes offset,bytes count,Publish publish){
        check_range(reader.size(),offset,count);
        if(!count)return;
        if(!buffers_[0])buffers_[0]=std::make_unique<striped::scratch>(chunk_);
        if(count>chunk_&&!buffers_[1])buffers_[1]=std::make_unique<striped::scratch>(chunk_);
        size_t current=0;
        bytes at=0;
        size_t n=host_size(std::min<bytes>(chunk_,count));
        reader.read_at(offset,buffers_[0]->data(),n);
        while(at<count){
            const bytes next=at+n;
            const size_t next_n=host_size(std::min<bytes>(chunk_,count-next));
            std::future<interval> pending;
            if(next_n){
                auto* dest=buffers_[1-current]->data();
                pending=std::async(std::launch::async,[&reader,offset,next,next_n,dest]{
                    const auto begin=clock::now();
                    reader.read_at(offset+next,dest,next_n);
                    return interval{begin,clock::now()};
                });
                scheduled_+=next_n;
            }
            const auto begin=clock::now();
            publish(at,buffers_[current]->data(),n);
            const auto end=clock::now();
            completed_+=n;
            if(pending.valid()){
                const auto read=pending.get();
                read_ahead_+=next_n;
                const auto lo=std::max(begin,read.start),hi=std::min(end,read.end);
                if(hi>lo)overlap_ms_+=std::chrono::duration<double,std::milli>(hi-lo).count();
            }
            at=next;n=next_n;current=1-current;
        }
        if(scheduled_!=read_ahead_)throw std::logic_error("RootsMap pipeline retirement");
    }
};
}
