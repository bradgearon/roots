#pragma once
#include "native-cuda-provider.h"
#include "striped-storage.h"
#include "striped-read-scheduler.h"
#include "rootsmap-reader.h"
#include <atomic>
#include <cstdlib>
namespace roots::memory {
// Ordinary aligned file IO -> bounded pinned host double buffer -> CUDA.
// Overlap CPU read/copy of chunk i+1 with device DMA of i, retire every
// submitted copy before publishing the destination or freeing staging.
class gguf_cuda_range_loader {
    static constexpr size_t chunk=8u<<20,pad=65536;
    std::shared_ptr<native_cuda_context> ctx_;
    striped::scratch aligned_{chunk+2*pad};
    void* pinned_[2]{};
    CUevent done_[2]{};
    CUstream stream_=nullptr;
    void cleanup()noexcept{
        if(stream_&&cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();
        for(int i=0;i<2;++i){if(done_[i])(void)cuEventDestroy(done_[i]);if(pinned_[i])(void)cuMemFreeHost(pinned_[i]);}
        if(stream_)(void)cuStreamDestroy(stream_);
    }
    // Caller holds the fabric's validated native span lease and owns the
    // stream and staging buffers; each parallel lane uses its own loader.
    void load_native(CUdeviceptr ptr,uint64_t n,striped::file& source,uint64_t offset,uint64_t file_size){
        check_range(file_size,offset,n);
        native_cuda_context::scope scope(*ctx_);
        bool busy[2]{};
        try{
            for(uint64_t at=0;at<n;){
                unsigned slot=unsigned((at/chunk)%2);size_t count=host_size(std::min<uint64_t>(chunk,n-at));
                uint64_t begin=offset+at,end=begin+count,read_begin=begin,read_end=end;
#ifdef _WIN32
                auto alignment=source.alignment();
                if(alignment&&alignment<=pad){
                    auto lo=begin&~uint64_t(alignment-1);
                    auto hi=(end+alignment-1)&~uint64_t(alignment-1);
                    if(hi<=file_size){read_begin=lo;read_end=hi;}
                }
#endif
                auto actual=host_size(read_end-read_begin);
                if(actual>chunk+2*pad)throw std::logic_error("GGUF staging extent");
                if(source.read(read_begin,aligned_.data(),actual))unbuffered+=actual;
                physical_read+=actual;++requests;
                if(busy[slot])native_cuda_check(cuEventSynchronize(done_[slot]),"GGUF staging retirement");
                std::memcpy(pinned_[slot],aligned_.data()+host_size(begin-read_begin),count);
                native_cuda_check(cuMemcpyHtoDAsync(ptr+at,pinned_[slot],count,stream_),"GGUF asynchronous upload");
                native_cuda_check(cuEventRecord(done_[slot],stream_),"GGUF upload record");
                busy[slot]=true;uploaded+=count;at+=count;
            }
            native_cuda_check(cuStreamSynchronize(stream_),"GGUF upload completion");
        }catch(...){if(cuStreamSynchronize(stream_)!=CUDA_SUCCESS)std::abort();throw;}
    }
public:
    uint64_t physical_read=0,unbuffered=0,uploaded=0,requests=0;
    explicit gguf_cuda_range_loader(std::shared_ptr<native_cuda_context> c):ctx_(std::move(c)){
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING),"GGUF upload stream");
            for(int i=0;i<2;++i){
                native_cuda_check(cuMemAllocHost(&pinned_[i],chunk),"GGUF pinned staging");
                native_cuda_check(cuEventCreate(&done_[i],CU_EVENT_DISABLE_TIMING),"GGUF upload event");
            }
        }catch(...){cleanup();throw;}
    }
    ~gguf_cuda_range_loader(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    gguf_cuda_range_loader(const gguf_cuda_range_loader&)=delete;
    void load(fabric& mem,const address& dest,uint64_t length,striped::file& source,uint64_t offset,uint64_t file_size){
        check_range(file_size,offset,length);
        mem.with_allocation(dest,length,[&](allocation& owner,bytes base,bytes n){
            auto* gpu=dynamic_cast<native_cuda_buffer*>(&owner);
            if(!gpu||gpu->context()!=ctx_.get())throw std::invalid_argument("GGUF CUDA destination");
            native_cuda_context::scope scope(*ctx_);
            auto ptr=gpu->native_range(base,n);
            load_native(ptr,n,source,offset,file_size);
        });
    }
    struct range_request{address dest;uint64_t offset,length;};
    // Grouped loading is opt-in. Independent ranges in one allocation
    // may be populated in parallel, but overlapping writes never may.
    static void validate_destinations(const std::vector<range_request>& ranges,bool slices){
        for(size_t i=0;i<ranges.size();++i){
            const auto& a=ranges[i];
            if(!a.length||a.length>UINT64_MAX-a.dest.offset)throw std::invalid_argument("GGUF destination extent");
            for(size_t j=0;j<i;++j){
                const auto& b=ranges[j];
                if(a.dest.hardware_id!=b.dest.hardware_id||a.dest.registration_id!=b.dest.registration_id)continue;
                if(!slices||a.dest.generation!=b.dest.generation||
                   (a.dest.offset<b.dest.offset+b.length&&b.dest.offset<a.dest.offset+a.length))
                    throw std::invalid_argument("duplicate or overlapping GGUF destination object");
            }
        }
    }

    // One lease for all destinations. Each worker owns a separate file,
    // aligned staging pair and DMA stream. No callback re-enters fabric.
    // All workers join and all streams retire before any tensor is published.
    struct batch_stats{
        uint64_t uploaded=0,physical_read=0,unbuffered=0,requests=0;
        size_t workers=0,lanes=0;double ms=0;
        bool array_reader=false;
        uint64_t queue_requests=0,read_ahead=0,worker_jobs=0,queue_fallback=0;
    };
    static unsigned env_integer(const char* key,unsigned fallback,unsigned lo,unsigned hi){
        const char* value=std::getenv(key);if(!value||!*value)return fallback;
        char* end=nullptr;auto n=std::strtoul(value,&end,10);
        if(*end||n<lo||n>hi)throw std::invalid_argument(key);
        return unsigned(n);
    }
    // Same persistent per-shard readers and IOCP completion queues as the
    // RCT executable. The common double-buffered publisher overlaps aligned
    // file windows with pinned CUDA DMA. Audio currently uses trusted local
    // RootsMap generations, not RCT's full VerifiedAhead block hashes.
    static batch_stats load_array(std::shared_ptr<native_cuda_context> ctx,fabric& mem,
            striped::layout layout,const std::vector<range_request>& ranges,bool slices=false){
        validate_destinations(ranges,slices);
        const auto started=std::chrono::steady_clock::now();
        const auto depth=env_integer("ROOTS_AUDIO_MAP_QUEUE_DEPTH",
#ifdef _WIN32
            8,
#else
            1,
#endif
            1,32);
        const auto io_chunk=env_integer("ROOTS_AUDIO_MAP_IO_CHUNK_KIB",8192,4,65536)*1024ull;
        const auto window=env_integer("ROOTS_AUDIO_MAP_READ_MIB",64,8,128)*striped::mib;
        batch_stats result;result.array_reader=true;result.lanes=layout.files.size();
        rootsmap_reader reader(std::move(layout),true,true,depth,host_size(io_chunk));
        result.workers=reader.worker_count();
        rootsmap_pipeline pipeline(host_size(window),true);
        std::vector<fabric::native_binding> bindings;
        std::vector<size_t> order;
        for(size_t i=0;i<ranges.size();++i){
            auto& r=ranges[i];check_range(reader.size(),r.offset,r.length);
            if(!r.length)throw std::invalid_argument("empty GGUF range");
            bindings.push_back({r.dest,r.length,true});order.push_back(i);
        }
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return ranges[a].offset<ranges[b].offset;});
        mem.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
            std::vector<CUdeviceptr> pointers;
            for(auto& span:spans){
                auto* gpu=dynamic_cast<native_cuda_buffer*>(span.data);
                if(!gpu||gpu->context()!=ctx.get())throw std::invalid_argument("GGUF array CUDA destination");
                pointers.push_back(gpu->native_range(span.offset,span.length));
            }
            gguf_cuda_range_loader upload(ctx);
            native_cuda_context::scope scope(*ctx);
            bool busy[2]{};unsigned slot=0;
            auto publish=[&](CUdeviceptr dst,const unsigned char* src,uint64_t n){
                for(uint64_t at=0;at<n;){
                    size_t count=host_size(std::min<uint64_t>(chunk,n-at));
                    if(busy[slot])native_cuda_check(cuEventSynchronize(upload.done_[slot]),"array DMA retirement");
                    std::memcpy(upload.pinned_[slot],src+host_size(at),count);
                    native_cuda_check(cuMemcpyHtoDAsync(dst+at,upload.pinned_[slot],count,upload.stream_),"array DMA upload");
                    native_cuda_check(cuEventRecord(upload.done_[slot],upload.stream_),"array DMA event");
                    busy[slot]=true;slot^=1;at+=count;result.uploaded+=count;
                }
            };
            try{
                for(size_t first=0;first<order.size();){
                    size_t last=first+1;
                    const auto& initial=ranges[order[first]];
                    uint64_t begin=initial.offset,end=begin+initial.length;
                    // Group adjacent tensor extents, bounded gaps, and read
                    // aligned windows so the shared reader can queue NVMe IO.
                    while(last<order.size()){
                        const auto& next=ranges[order[last]];
                        if(next.offset>end&&next.offset-end>64*1024)break;
                        end=std::max(end,next.offset+next.length);++last;
                    }
                    begin&=~uint64_t(65535);
                    if(end<=UINT64_MAX-65535)end=std::min<uint64_t>(reader.size(),(end+65535)&~uint64_t(65535));
                    pipeline.read(reader,begin,end-begin,[&](uint64_t relative,const void* data,size_t count){
                        uint64_t lo=begin+relative,hi=lo+count;
                        const auto* src=static_cast<const unsigned char*>(data);
                        for(size_t j=first;j<last;++j){
                            auto i=order[j];const auto& r=ranges[i];
                            if(r.offset>=hi)break;
                            auto a=std::max(lo,r.offset),b=std::min(hi,r.offset+r.length);
                            if(b>a)publish(pointers[i]+a-r.offset,src+host_size(a-lo),b-a);
                        }
                    });
                    first=last;
                }
                native_cuda_check(cuStreamSynchronize(upload.stream_),"array DMA completion");
            }catch(...){if(cuStreamSynchronize(upload.stream_)!=CUDA_SUCCESS)std::abort();throw;}
        });
        uint64_t expected=0;for(auto& r:ranges)expected+=r.length;
        if(result.uploaded!=expected)throw std::runtime_error("GGUF array upload coverage");
        result.physical_read=reader.read_bytes();result.unbuffered=reader.raw_bytes();
        result.queue_requests=reader.queue_requests();result.requests=result.queue_requests;
        result.worker_jobs=reader.worker_jobs();result.queue_fallback=reader.queue_fallback_bytes();
        result.read_ahead=pipeline.read_ahead_bytes();
        result.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        return result;
    }
    static batch_stats load_batch(std::shared_ptr<native_cuda_context> ctx,fabric& mem,
            const std::filesystem::path& original,const std::vector<range_request>& ranges,
            unsigned workers=4,const std::filesystem::path& trusted_map={},bool use_array=true,bool slices=false){
        if(ranges.empty())return {};
        if(!workers||workers>8||ranges.size()>16384)throw std::invalid_argument("GGUF batch limits");
        const auto size=std::filesystem::file_size(original);
        striped::layout layout;
        if(trusted_map.empty()){
            layout.size=size;layout.stripe=chunk;layout.files={std::filesystem::absolute(original)};
            for(uint64_t at=0;at<size;){auto n=std::min<uint64_t>(chunk,size-at);layout.regions.push_back({at,at,n,0});at+=n;}
        }else layout=striped::read_map(trusted_map);
        const auto lengths=striped::validate(layout);
        if(layout.size!=size)throw std::invalid_argument("GGUF RootsMap source size mismatch");
        for(size_t i=0;i<lengths.size();++i)
            if(std::filesystem::file_size(layout.files[i])!=lengths[i])throw std::runtime_error("GGUF RootsMap shard length mismatch");
        if(use_array&&!trusted_map.empty())return load_array(ctx,mem,std::move(layout),ranges,slices);
        validate_destinations(ranges,slices);
        std::vector<fabric::native_binding> bindings;
        struct task{size_t destination,lane;uint64_t offset,relative,length;};
        std::vector<task> tasks;
        std::vector<std::vector<size_t>> lanes(layout.files.size());
        for(size_t i=0;i<ranges.size();++i){
            const auto& r=ranges[i];check_range(size,r.offset,r.length);
            if(!r.length)throw std::invalid_argument("empty GGUF range");
            bindings.push_back({r.dest,r.length,true});
            auto it=std::lower_bound(layout.regions.begin(),layout.regions.end(),r.offset,
                [](const striped::region& x,uint64_t value){return x.logical+x.length<=value;});
            for(uint64_t at=r.offset;at<r.offset+r.length;){
                if(it==layout.regions.end()||at<it->logical||at>=it->logical+it->length)throw std::runtime_error("GGUF stripe range");
                auto count=std::min<uint64_t>({chunk,r.offset+r.length-at,it->logical+it->length-at});
                if(tasks.size()>=1048576)throw std::length_error("GGUF batch request budget");
                lanes[it->lane].push_back(tasks.size());
                tasks.push_back({i,it->lane,it->physical+at-it->logical,at-r.offset,count});
                at+=count;if(at==it->logical+it->length)++it;
            }
        }
        // Order by source offsets per lane, with existing weighted lane admission.
        striped_read_scheduler scheduler(lanes.size());
        for(size_t i=0;i<lanes.size();++i){
            auto& lane=lanes[i];std::stable_sort(lane.begin(),lane.end(),[&](auto a,auto b){return tasks[a].offset<tasks[b].offset;});
            for(auto j:lane)scheduler.add(i,j,tasks[j].length);
        }
        std::mutex schedule_mutex;std::atomic<bool> failed{false};
        batch_stats result;result.lanes=lanes.size();result.workers=std::min<size_t>(workers,tasks.size());
        auto start=std::chrono::steady_clock::now();
        mem.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
            std::vector<CUdeviceptr> pointers;
            for(auto& span:spans){
                auto* gpu=dynamic_cast<native_cuda_buffer*>(span.data);
                if(!gpu||gpu->context()!=ctx.get())throw std::invalid_argument("GGUF batch CUDA destination");
                pointers.push_back(gpu->native_range(span.offset,span.length));
            }
            std::vector<std::future<batch_stats>> work;
            for(size_t w=0;w<result.workers;++w)work.push_back(std::async(std::launch::async,[&]{
                try{
                    gguf_cuda_range_loader loader(ctx);
                    std::vector<std::unique_ptr<striped::file>> sources(lanes.size());
                    while(!failed.load()){
                        size_t id;
                        {std::lock_guard<std::mutex> lock(schedule_mutex);if(!scheduler.remaining())break;id=scheduler.take(chunk);}
                        const auto& job=tasks[id];
                        auto& file=sources[job.lane];
                        if(!file)file=std::make_unique<striped::file>(layout.files[job.lane],false);
                        loader.load_native(pointers[job.destination]+job.relative,job.length,*file,job.offset,lengths[job.lane]);
                        {std::lock_guard<std::mutex> lock(schedule_mutex);scheduler.complete(job.lane,job.length);}
                    }
                    batch_stats st;st.uploaded=loader.uploaded;st.physical_read=loader.physical_read;st.unbuffered=loader.unbuffered;st.requests=loader.requests;return st;
                }catch(...){failed.store(true);throw;}
            }));
            std::exception_ptr error;
            for(auto& worker:work)try{auto st=worker.get();result.uploaded+=st.uploaded;result.physical_read+=st.physical_read;result.unbuffered+=st.unbuffered;result.requests+=st.requests;}
                catch(...){if(!error)error=std::current_exception();}
            if(error)std::rethrow_exception(error);
        });
        uint64_t expected=0;for(auto& r:ranges)expected+=r.length;
        if(result.uploaded!=expected)throw std::runtime_error("GGUF batch incomplete");
        result.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        return result;
    }
    static std::filesystem::path configured_map(const std::filesystem::path& original){
        // Explicitly configured trusted local maps only. V1 maps do not
        // authenticate source contents: the owner must use the unchanged
        // source paired with its exact stripe generation.
        const char* dir=std::getenv("ROOTS_AUDIO_ROOTSMAP_DIR");
        if(!dir||!*dir)return {};
        auto path=std::filesystem::u8path(dir)/original.filename();path+=L".rootsmap";
        return std::filesystem::is_regular_file(path)?path:std::filesystem::path{};
    }
    static unsigned configured_workers(){
        const char* s=std::getenv("ROOTS_AUDIO_STORAGE_THREADS");if(!s||!*s)return 4;
        char* end=nullptr;auto n=std::strtoul(s,&end,10);
        if(*end||n<1||n>8)throw std::invalid_argument("ROOTS_AUDIO_STORAGE_THREADS must be 1..8");
        return unsigned(n);
    }

};
}
