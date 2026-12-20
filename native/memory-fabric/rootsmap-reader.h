#pragma once
#include "striped-storage.h"
#include <condition_variable>
#include <thread>

namespace roots::memory {
// Single-slot executor. Each shard keeps its own file event and worker.
// Futures must be retired by the submitter before borrowed data expires.
template<class R> class rootsmap_worker {
    std::mutex mutex_;
    std::condition_variable cv_;
    std::packaged_task<R()> task_;
    bool stop_=false;
    std::thread thread_;
    void run(){
        for(;;){
            std::packaged_task<R()> work;
            {std::unique_lock<std::mutex> lock(mutex_);
             cv_.wait(lock,[&]{return stop_||task_.valid();});
             if(!task_.valid()&&stop_)return;
             work=std::move(task_);}
            work();
        }
    }
public:
    rootsmap_worker():thread_([this]{run();}){}
    rootsmap_worker(const rootsmap_worker&)=delete;
    rootsmap_worker& operator=(const rootsmap_worker&)=delete;
    ~rootsmap_worker(){
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
        cv_.notify_one();thread_.join();
    }
    template<class F> std::future<R> submit(F&& fn){
        std::packaged_task<R()> work(std::forward<F>(fn));
        auto result=work.get_future();
        {std::lock_guard<std::mutex> lock(mutex_);
         if(stop_||task_.valid())throw std::logic_error("RootsMap worker busy");
         task_=std::move(work);}
        cv_.notify_one();return result;
    }
};
// A reusable, seekable logical byte source. Opens each shard once.
// The validated manifest is owned by this reader; Windows file handles
// deny writes/deletes for their lifetime. On other platforms the caller
// must ensure the generation remains immutable. Not a content hash or
// direct-to-GPU transfer API. No llama/GGML/accelerator dependency.
class rootsmap_reader {
    striped::layout map_;
    bytes packed_block_=0;
    std::vector<unsigned char> packed_zeros_;
    std::vector<bytes> packed_offsets_;
    std::vector<std::unique_ptr<striped::file>> files_;
    mutable std::mutex mutex_;
    bytes read_bytes_=0,parallel_reads_=0,raw_bytes_=0;
    bool parallel_=false;
    std::vector<std::unique_ptr<rootsmap_worker<bytes>>> workers_;
    bytes worker_jobs_=0,queue_requests_=0,queue_fallback_bytes_=0,queue_pending_=0;
    double read_ms_=0;
    size_t queue_depth_=1,queue_chunk_=4*striped::mib;
#ifdef _WIN32
    std::vector<std::unique_ptr<wds_nvme::queue>> queues_;
#endif
public:
    explicit rootsmap_reader(striped::layout map,bool parallel=false,bool persistent=false,size_t depth=1,size_t chunk=4*striped::mib,bytes packed_block=0,std::vector<unsigned char> packed_zeros={}):map_(std::move(map)),parallel_(parallel),queue_depth_(depth),queue_chunk_(chunk){
        if(!depth||depth>32||chunk<4096||chunk>64*striped::mib||chunk%4096||depth>256*striped::mib/chunk)
            throw std::invalid_argument("RootsMap queue bounds");
        if(depth>1&&(!parallel||!persistent))throw std::invalid_argument("queued RootsMap requires persistent parallel readers");
#ifndef _WIN32
        if(depth>1)throw std::invalid_argument("RootsMap completion queues require Windows");
#endif
        auto lengths=striped::validate(map_);
        if(packed_block){auto p=striped::bind_packed(map_,packed_block,std::move(packed_zeros));
            packed_block_=p.block;packed_zeros_=std::move(p.zeros);packed_offsets_=std::move(p.offsets);lengths=std::move(p.lengths);}
        else if(!packed_zeros.empty())throw std::invalid_argument("packed reader mask without block size");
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
#else
            if(handle->opened_size()!=lengths[i])throw std::runtime_error("RootsMap opened shard length mismatch");
#endif
            files_.push_back(std::move(handle));
        }
        if(persistent){
            if(!parallel_)throw std::invalid_argument("persistent RootsMap workers require parallel mode");
            for(size_t i=0;i<files_.size();++i)workers_.push_back(std::make_unique<rootsmap_worker<bytes>>());
        }
#ifdef _WIN32
        if(depth>1)for(size_t i=0;i<files_.size();++i)queues_.push_back(std::make_unique<wds_nvme::queue>());
#endif
    }
    explicit rootsmap_reader(const std::filesystem::path& manifest,bool parallel=false,bool persistent=false,size_t depth=1,size_t chunk=4*striped::mib):rootsmap_reader(striped::read_map(manifest),parallel,persistent,depth,chunk){}
    explicit rootsmap_reader(striped::packed_layout p,bool parallel=false,bool persistent=false,size_t depth=1,size_t chunk=4*striped::mib):rootsmap_reader(std::move(p.logical),parallel,persistent,depth,chunk,p.block,std::move(p.zeros)){}
    rootsmap_reader(const rootsmap_reader&)=delete;
    rootsmap_reader& operator=(const rootsmap_reader&)=delete;
    bytes size()const noexcept{return map_.size;}
    // A locator for an immutable physical generation, not a content
    // digest. Use the actual opened handles, not path names or the
    // manifest timestamp. Re-striping, replacing a shard, or changing
    // the logical layout produces a different locator. No payload IO.
    std::string storage_generation()const{
        std::lock_guard<std::mutex> lock(mutex_);
        if(packed_block_)return {}; // ordinary complete maps only
        std::string key="ROOTSMAP-GENERATION-V1:"+std::to_string(map_.size)+":"+std::to_string(map_.stripe);
        for(const auto& f:files_){
#ifdef _WIN32
            BY_HANDLE_FILE_INFORMATION info{};
            if(!GetFileInformationByHandle(f->buffered_handle(),&info)||
                !(info.nFileIndexHigh||info.nFileIndexLow))return {};
            for(const auto value:{info.dwVolumeSerialNumber,info.nFileIndexHigh,info.nFileIndexLow,
                info.nFileSizeHigh,info.nFileSizeLow,info.ftCreationTime.dwHighDateTime,
                info.ftCreationTime.dwLowDateTime,info.ftLastWriteTime.dwHighDateTime,
                info.ftLastWriteTime.dwLowDateTime})key+=":"+std::to_string(value);
            key+=";";
#else
            key+=":linux:"+f->storage_generation()+";";
#endif
        }
        key+="|";
        for(const auto& r:map_.regions)key+=std::to_string(r.logical)+":"+
            std::to_string(r.physical)+":"+std::to_string(r.length)+":"+std::to_string(r.lane)+";";
        return key;
    }
    bytes read_bytes()const{std::lock_guard<std::mutex> lock(mutex_);return read_bytes_;}
    bytes parallel_reads()const{std::lock_guard<std::mutex> lock(mutex_);return parallel_reads_;}
    bytes raw_bytes()const{std::lock_guard<std::mutex> lock(mutex_);return raw_bytes_;}
    bytes worker_jobs()const{std::lock_guard<std::mutex> lock(mutex_);return worker_jobs_;}
    size_t worker_count()const noexcept{return workers_.size();}
    bytes queue_requests()const{std::lock_guard<std::mutex> lock(mutex_);return queue_requests_;}
    bytes queue_fallback_bytes()const{std::lock_guard<std::mutex> lock(mutex_);return queue_fallback_bytes_;}
    bytes queue_pending()const{std::lock_guard<std::mutex> lock(mutex_);return queue_pending_;}
    double read_ms()const{std::lock_guard<std::mutex> lock(mutex_);return read_ms_;}
    // Exact read; on failure the destination may be partly written and
    // must not be published. Each piece is bounded by the stripe size.
    using completion_observer=bool (*)(void*,const unsigned char*,size_t) noexcept;
    // Once a completion is observed it may already have a DMA consumer.
    // A failed observed batch must abort, never replay published RAM.
    // Optional immutable logical block mask. A nonzero entry means that
    // the caller has supplied that block separately; this reader must not
    // touch it or report completion for it. Queue all remaining ranges by
    // shard as one batch, preserving multi-disk parallelism.
    void read_at(bytes offset,void* destination,size_t count,completion_observer observer=nullptr,void* user=nullptr,
                 const unsigned char* skip_mask=nullptr,bytes mask_block=0,size_t mask_size=0){
        check_range(map_.size,offset,count);
        if(!count)return;
        if(!destination)throw std::invalid_argument("RootsMap destination");
        if(skip_mask&&(!mask_block||mask_size!=(map_.size-1)/mask_block+1))throw std::invalid_argument("RootsMap skip mask geometry");
        if(!skip_mask&&(mask_block||mask_size))throw std::invalid_argument("RootsMap missing skip mask");
        if(packed_block_&&(!skip_mask||mask_block!=packed_block_||mask_size!=packed_zeros_.size()||
            !std::equal(packed_zeros_.begin(),packed_zeros_.end(),skip_mask)))throw std::invalid_argument("packed RootsMap mask mismatch");
        std::lock_guard<std::mutex> lock(mutex_);
        const auto read_start=std::chrono::steady_clock::now();
        auto* out=static_cast<unsigned char*>(destination);
        struct part {bytes physical;size_t n;unsigned char* dest;};
        std::vector<std::vector<part>> lanes(parallel_?files_.size():0);
        bytes at=offset,left=count,live_count=0;
        while(left){
            const auto& r=map_.regions.at(host_size(at/map_.stripe));
            if(at<r.logical||at-r.logical>=r.length)throw std::logic_error("RootsMap lookup");
            const auto rel=at-r.logical;
            auto n=std::min(left,r.length-rel);
            if(skip_mask){
                const bool skip=skip_mask[host_size(at/mask_block)]!=0;
                bytes run=std::min(n,mask_block-at%mask_block);
                while(run<n&&(skip_mask[host_size((at+run)/mask_block)]!=0)==skip)
                    run+=std::min(n-run,mask_block);
                n=run;
                if(skip){at+=n;out+=host_size(n);left-=n;continue;}
            }
            live_count+=n;
            const auto physical=packed_block_?packed_offsets_.at(host_size(at/packed_block_))+at%packed_block_:r.physical+rel;
            if(parallel_)lanes[r.lane].push_back({physical,host_size(n),out});
            else{
                if(files_[r.lane]->read(physical,out,host_size(n)))raw_bytes_+=n;
                if(observer&&!observer(user,out,host_size(n)))throw std::runtime_error("RootsMap completion rejected span");
                read_bytes_=n>UINT64_MAX-read_bytes_?UINT64_MAX:read_bytes_+n;
            }
            at+=n;out+=host_size(n);left-=n;
        }
        if(parallel_){
            size_t active=0;
            for(const auto& lane:lanes)if(!lane.empty())++active;
            struct lane_stats {bytes requests=0,fallback=0,pending=0;};
            std::vector<lane_stats> measured(lanes.size());
            auto read_lane=[&](size_t i){
                bytes raw=0;
#ifdef _WIN32
                if(queue_depth_>1){
                    auto& file=*files_[i];auto& queue=*queues_[i];auto& st=measured[i];
                    std::vector<wds_nvme::range> direct,buffered;
                    const auto align=file.alignment();
                    for(const auto& p:lanes[i]){
                        const bool aligned=align&&p.physical%align==reinterpret_cast<uintptr_t>(p.dest)%align;
                        const auto head=aligned?std::min(p.n,(align-p.physical%align)%align):p.n;
                        const auto middle=aligned?(p.n-head)/align*align:0;
                        if(head)buffered.push_back({p.physical,p.dest,head});
                        if(middle)direct.push_back({p.physical+head,p.dest+head,middle});
                        if(p.n-head-middle)buffered.push_back({p.physical+head+middle,p.dest+head+middle,p.n-head-middle});
                    }
                    // Ordinary RAM only. Queue depth and chunk size bound
                    // outstanding requests; no secondary payload staging.
                    wds_nvme::settings cfg{queue_depth_,queue_chunk_,std::max<size_t>(wds_nvme::max_inflight,queue_depth_*queue_chunk_),false,false,false};
                    auto run=[&](const std::vector<wds_nvme::range>& ranges,bool unbuffered){
                        for(size_t at=0;at<ranges.size();){
                            const auto n=std::min(wds_nvme::max_stream_ranges,ranges.size()-at);
                            wds_nvme::stats result{};
                            auto account=[&]{st.requests+=result.requests;st.pending=std::max<bytes>(st.pending,result.peak_pending);};
                            auto ok=queue.run_many(unbuffered?file.unbuffered_handle():file.buffered_handle(),ranges.data()+at,n,unbuffered?align:1,cfg,result,observer,user);
                            account();
                            if(ok&&unbuffered)raw+=result.completed;
                            if(!ok&&unbuffered&&!observer){
                                // run_many drains before returning. Replay
                                // the entire batch, never publish partial IO.
                                ok=queue.run_many(file.buffered_handle(),ranges.data()+at,n,1,cfg,result);account();
                                if(ok)st.fallback+=result.completed;
                            }
                            if(!ok)throw std::runtime_error("RootsMap queued read failed: "+std::to_string(result.error));
                            at+=n;
                        }
                    };
                    run(direct,true);run(buffered,false);return raw;
                }
#endif
                for(const auto& p:lanes[i]){
                    if(files_[i]->read(p.physical,p.dest,p.n))raw+=p.n;
                    if(observer&&!observer(user,p.dest,p.n))throw std::runtime_error("RootsMap completion rejected span");
                }
                return raw;
            };
            // One outstanding reader per shard: striped::file owns a
            // single event/stream. Each writes disjoint destination ranges.
            // All futures retire before the caller may publish or free RAM.
            bytes raw=0;
            if(active>1){
                std::vector<std::future<bytes>> jobs;jobs.reserve(active);
                std::exception_ptr failure;
                try{
                    for(size_t i=0;i<lanes.size();++i)if(!lanes[i].empty()){
                        if(workers_.empty())jobs.push_back(std::async(std::launch::async,read_lane,i));
                        else{jobs.push_back(workers_[i]->submit([&,i]{return read_lane(i);}));++worker_jobs_;}
                    }
                }catch(...){failure=std::current_exception();}
                // Even partial submission failure must drain all borrowed
                // destinations and lane descriptors before returning.
                for(auto& job:jobs)try{raw+=job.get();}catch(...){if(!failure)failure=std::current_exception();}
                if(failure)std::rethrow_exception(failure);
                ++parallel_reads_;
            }else for(size_t i=0;i<lanes.size();++i)if(!lanes[i].empty())raw+=read_lane(i);
            for(const auto& st:measured){queue_requests_+=st.requests;queue_fallback_bytes_+=st.fallback;queue_pending_=std::max(queue_pending_,st.pending);}
            raw_bytes_+=raw;
            read_bytes_=live_count>UINT64_MAX-read_bytes_?UINT64_MAX:read_bytes_+live_count;
        }
        read_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-read_start).count();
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
    std::unique_ptr<rootsmap_worker<interval>> worker_;
    bytes worker_jobs_=0;
    bool failed_=false;
public:
    explicit rootsmap_pipeline(size_t chunk,bool persistent=false):chunk_(chunk){
        if(!chunk||chunk>128*striped::mib)throw std::invalid_argument("RootsMap pipeline chunk cap");
        if(persistent)worker_=std::make_unique<rootsmap_worker<interval>>();
    }
    bytes worker_jobs()const noexcept{return worker_jobs_;}
    bytes read_ahead_bytes()const noexcept{return read_ahead_;}
    bytes completed_bytes()const noexcept{return completed_;}
    double overlap_ms()const noexcept{return overlap_ms_;}
    bytes staging_bytes()const noexcept{return chunk_*(unsigned(bool(buffers_[0]))+unsigned(bool(buffers_[1])));}
    template<class Publish>
    void read(rootsmap_reader& reader,bytes offset,bytes count,Publish publish){
        if(failed_)throw std::logic_error("RootsMap pipeline invalid after failure");
        check_range(reader.size(),offset,count);
        if(!count)return;
        // Mark unusable until every read and publication retires.
        failed_=true;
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
                auto read=[&reader,offset,next,next_n,dest]{
                    const auto begin=clock::now();
                    reader.read_at(offset+next,dest,next_n);
                    return interval{begin,clock::now()};
                };
                if(worker_){pending=worker_->submit(read);++worker_jobs_;}
                else pending=std::async(std::launch::async,read);
                scheduled_+=next_n;
            }
            const auto begin=clock::now();
            try{publish(at,buffers_[current]->data(),n);}
            catch(...){
                // Packaged-task futures do not join in their destructor.
                // Drain explicitly before unwinding borrowed buffers.
                if(pending.valid())try{(void)pending.get();}catch(...){}
                throw;
            }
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
        failed_=false;
    }
};
}
