#pragma once
// General RCT/RAX exact operation cache, shared across compatible
// single-vector kernels. CUDA writes mapped RAM; the archive worker
// receives copies only after the whole decode stream retires.
#include "../rax-reference/persistent-memo.h"
#include "../rax-reference/projection-archive.h"
#include "../rax-reference/residency-policy.h"
#include "../rax-reference/prompt-memo.h"
#include "../rax-reference/generic-operation-memo.h"
#include "../rax-reference/operation-memo-layout.h"
#include <algorithm>
#include <utility>
#include <atomic>
#include <limits>
#include <cstdlib>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#endif
namespace runnable {
template<class Owner,class Projection,bool Archive> class BasicGeneralMemo {
    using Store=roots::rax2::persist::Store;
    using View=roots::rax2::generic_memo::View;
    struct Pinned {
        void* host=nullptr;void* device=nullptr;
        bool local=false;
        void allocate(std::size_t n,bool device_local=false){
            if(device_local){
                local=true;
                if(cudaMalloc(&device,n)!=cudaSuccess)throw std::runtime_error("tensor memo VRAM allocation");
                if(cudaMemset(device,0,n)!=cudaSuccess)throw std::runtime_error("tensor memo VRAM initialization");
                return;
            }
            if(cudaHostAlloc(&host,n,cudaHostAllocMapped)!=cudaSuccess)throw std::runtime_error("memo pinned RAM allocation");
            if(cudaHostGetDevicePointer(&device,host,0)!=cudaSuccess)throw std::runtime_error("memo mapped RAM alias");
            std::memset(host,0,n);
        }
        void swap(Pinned& other)noexcept{std::swap(host,other.host);std::swap(device,other.device);std::swap(local,other.local);}
        ~Pinned(){if(local){if(device)cudaFree(device);}else if(host)cudaFreeHost(host);}
        Pinned()=default;Pinned(const Pinned&)=delete;Pinned& operator=(const Pinned&)=delete;
    };
    Owner& owner_;
    roots_live_graph_hook stock_;
    Projection* rax_;
    std::unique_ptr<Store> store_;
    std::unique_ptr<roots::rax2::prompt::MultiMemo> kv_;
    Pinned records_,dirty_,counters_,enabled_;
    struct Slice{std::string name;std::size_t word_offset,slot_offset;unsigned words,slots;};
    std::vector<Slice> slices_;
    std::size_t partition_bytes_=0,partition_cap_=0;
    unsigned window_=0,miss_requests_=0,requested_window_=0,max_partition_used_=0;
    bool elastic_partitions_=false,restore_tail_pending_=false;
    bool partitioned_=false,partition_gpu_=false;
    std::uint32_t* state_=nullptr;
    std::uint32_t* fingerprints_=nullptr;
    std::uint32_t* scores_=nullptr;
    std::unique_ptr<roots::rax2::projection::ProjectionArchive> partition_archive_;
    std::filesystem::path partition_dir_;
    std::uint64_t partition_restored_=0,partition_queued_=0;
    std::size_t checkpoint_cursor_=0;
    bool partition_archive_failed_=false;
    // Slot IDs are 32-bit device indices, not an application cache cap.
    static constexpr unsigned partition_max=UINT32_MAX-1;
    View view_{};
    cudaStream_t stream_=nullptr;
    std::size_t stride_=0,slots_=0,max_slots_=0,used_records_=0,used_bytes_=0;
    std::uint64_t last_misses_=0,last_hits_=0;
    bool grow_requested_=false;
    std::map<std::string,unsigned> identities_;
    std::uint64_t skipped_=0;
    bool installed_=false,admitted_=false,kv_qualified_=false,kv_attempted_=false;
    std::uint64_t kv_hits_=0,kv_tokens_=0;
    // A record fingerprint is the raw hash except for the zero sentinel.
    // Reconstruct that rare case to preserve the exact device bucket rule.
    static unsigned record_hash(const std::uint32_t* r){
        using namespace roots::rax2::operation_memo;
        if(r[0]!=1)return r[0];
        unsigned h=0,nx=r[3],ny=r[4];
        for(unsigned i=0;i<nx;++i)h^=mix(r[roots::rax2::generic_memo::header_words+i],i);
        return h^mix(r[1],nx)^mix(r[2],nx+1)^mix(ny,nx+2)^mix(nx,nx+3);
    }
    std::size_t record_words(const std::uint32_t* r)const noexcept{
        if(!r[0])return 0;
        const auto n=roots::rax2::generic_memo::extent(r[3],r[4]);
        return n&&n<=stride_/4?n:0;
    }
    std::uint32_t* record_at(Pinned& p,std::size_t i)const noexcept{
        return static_cast<std::uint32_t*>(p.host)+i*(stride_/4);
    }
    const std::uint32_t* record_at(const Pinned& p,std::size_t i)const noexcept{
        return static_cast<const std::uint32_t*>(p.host)+i*(stride_/4);
    }
    unsigned insert_record(Pinned& dst,Pinned& dirty,std::size_t count,const std::uint32_t* r,bool changed){
        using namespace roots::rax2::operation_memo;
        const auto h=record_hash(r);const auto b=bucket(h,unsigned(count));
        unsigned slot=victim(h,b);
        for(unsigned i=0;i<b.width;++i){
            auto* d=record_at(dst,b.first+i);
            if(!d[0]){slot=b.first+i;break;}
        }
        std::memcpy(record_at(dst,slot),r,stride_);
        static_cast<std::uint32_t*>(dirty.host)[slot]=changed?1:0;
        return slot;
    }
    void refresh_usage(){
        used_records_=used_bytes_=0;
        if(partitioned_){
            max_partition_used_=0;
            if(partition_gpu_){
                // The directory is a compact, synchronized occupancy summary.
                // Do not download the projection payload just to count records.
                std::vector<std::uint32_t> directory(slots_);
                if(cudaMemcpy(directory.data(),fingerprints_,slots_*4,cudaMemcpyDeviceToHost)!=cudaSuccess)
                    throw std::runtime_error("read tensor memo occupancy");
                for(const auto& slice:slices_){
                    unsigned used=0;
                    for(unsigned i=0;i<slice.slots;++i)
                        if(directory[slice.slot_offset+i]){++used;++used_records_;used_bytes_+=std::size_t(slice.words)*4;}
                    max_partition_used_=std::max(max_partition_used_,used);
                }
                return;
            }
            const auto* base=static_cast<const std::uint32_t*>(records_.host);
            for(const auto& slice:slices_){
                unsigned used=0;
                for(unsigned i=0;i<slice.slots;++i){
                    const auto* r=base+slice.word_offset+std::size_t(i)*slice.words;
                    if(r[0]){++used;++used_records_;used_bytes_+=std::size_t(slice.words)*4;}
                }
                max_partition_used_=std::max(max_partition_used_,used);
            }
            return;
        }
        for(std::size_t i=0;i<slots_;++i)if(auto n=record_words(record_at(records_,i))){
            ++used_records_;used_bytes_+=n*sizeof(std::uint32_t);
        }
    }
    void publish_view(){
        view_={static_cast<std::uint32_t*>(records_.device),static_cast<std::uint32_t*>(dirty_.device),
            static_cast<std::uint64_t*>(counters_.device),state_,unsigned(slots_),unsigned(stride_/4)};
    }
    void attach_partitions(const std::vector<Slice>& slices,Pinned& records,Pinned& dirty,std::uint32_t* fingerprints,std::uint32_t* scores){
        std::map<std::string,View> views;
        for(const auto& s:slices){
            View v{static_cast<std::uint32_t*>(records.device)+s.word_offset,
                static_cast<std::uint32_t*>(dirty.device)+s.slot_offset,
                static_cast<std::uint64_t*>(counters_.device),state_,s.slots,s.words};
            v.enabled=static_cast<const std::uint32_t*>(enabled_.device);v.retain=true;
            v.fingerprints=fingerprints+s.slot_offset;
            v.device_local=partition_gpu_;
            v.scores=scores+s.slot_offset;v.priority_retention=true;
            v.preserve_on_full=elastic_partitions_;
            views.emplace(s.name,v);
        }
        rax_->attach_tensor_memo(views,&stream_,identities_);
    }
    void clear_partitions(){
        if(!partitioned_)return;
        if(cudaMemset(fingerprints_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||
           cudaMemset(scores_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)
            throw std::runtime_error("clear tensor memo directory");
        if(partition_gpu_){
            if(cudaMemset(records_.device,0,partition_bytes_)!=cudaSuccess||
               cudaMemset(dirty_.device,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||
               cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("clear GPU tensor memo");
        }else{
            std::memset(records_.host,0,partition_bytes_);
            std::memset(dirty_.host,0,slots_*sizeof(std::uint32_t));
        }
        used_records_=used_bytes_=0;
    }
    void initialize_partitions(std::uint64_t budget){
        if(!rax_||!budget||budget>SIZE_MAX)return;
        const auto* policy=std::getenv("ROOTS_RAX_DENSE_MEMO_POLICY");
        const bool exact_mode=policy&&std::string_view(policy)=="exact";
        const auto extents=rax_->memo_tensor_extents(exact_mode);
        const auto record_limit=exact_mode?roots::rax2::generic_memo::max_partition_record_words:
            roots::rax2::generic_memo::max_record_words;
        std::size_t row_words=0;
        for(const auto& [name,words]:extents){
            if(!identities_.count(name)||!words||words>record_limit)continue;
            if(words>SIZE_MAX-row_words)throw std::runtime_error("tensor cache extent overflow");
            row_words+=words;
        }
        if(!row_words||row_words>SIZE_MAX/4)return;
        const auto row_bytes=row_words*4;
        const auto count=std::size_t(std::min<std::uint64_t>(partition_max,budget/row_bytes));
        if(!count)return;
        partition_cap_=std::size_t(budget);
        const auto* growth=std::getenv("ROOTS_RAX_DENSE_MEMO_GROWTH");
        if(growth&&std::string_view(growth)!="elastic"&&std::string_view(growth)!="fixed")
            throw std::runtime_error("ROOTS_RAX_DENSE_MEMO_GROWTH must be elastic or fixed");
        elastic_partitions_=growth?std::string_view(growth)=="elastic":exact_mode;
        if(elastic_partitions_)partition_cap_=SIZE_MAX;
        // An explicit exact-cache budget is a requested working set, not
        // just a ceiling. The old 64 MiB bootstrap retained seven tokens
        // per projection on E4B, then grew only AFTER a 128-token request
        // had already evicted its records. On every restart it also
        // ignored all persisted slots beyond that same tiny window.
        // Start exact mode at the budget-supported extent, constrained
        // by actual headroom. Keep the small adaptive bootstrap for the
        // default performance policy; never allocate past the budget.
        const auto target=exact_mode?count:
            std::min<std::size_t>(count,std::max<std::size_t>(1,(64ull*1024*1024)/row_bytes));
        const auto* setting=std::getenv("ROOTS_RAX_DENSE_MEMO_STORAGE");
        const std::string_view storage=setting?setting:"auto";
        if(storage!="auto"&&storage!="gpu"&&storage!="mapped")
            throw std::runtime_error("ROOTS_RAX_DENSE_MEMO_STORAGE must be auto, gpu or mapped");
        auto fitting=[&](bool gpu){
            std::size_t lo=0,hi=target;
            while(lo<hi){
                const auto mid=lo+(hi-lo+1)/2;
                if(gpu?device_room(row_bytes*mid):room_to_grow(row_bytes*mid))lo=mid;
                else hi=mid-1;
            }
            return lo;
        };
        const auto gpu_count=storage=="mapped"?std::size_t(0):
            exact_mode?fitting(true):(device_room(row_bytes*target)?target:0);
        partition_gpu_=gpu_count!=0;
        if(storage=="gpu"&&!partition_gpu_)throw std::runtime_error("insufficient GPU tensor memo headroom");
        const auto actual=partition_gpu_?gpu_count:
            exact_mode?fitting(false):(room_to_grow(row_bytes*target)?target:0);
        window_=unsigned(actual);
        if(!window_)return;
        std::cerr<<"rax_dense_memo_initial_plan=yes policy="<<(exact_mode?"exact":"performance")
            <<" budget_records_per_tensor="<<count<<" target_records_per_tensor="<<target
            <<" allocated_records_per_tensor="<<window_<<" bytes_per_full_tensor_row="<<row_bytes
            <<" headroom_limited="<<(actual<target?"yes":"no")
            <<" growth="<<(elastic_partitions_?"elastic":"fixed")
            <<" capacity_policy="<<(elastic_partitions_?"physical_headroom":"configured_budget")<<'\n';
        std::size_t words_at=0,slot_at=0;
        for(const auto& [name,words]:extents){
            if(!identities_.count(name)||!words||words>record_limit)continue;
            slices_.push_back({name,words_at,slot_at,unsigned(words),window_});
            words_at+=words*window_;slot_at+=window_;
        }
        partition_bytes_=words_at*4;slots_=slot_at;
        records_.allocate(partition_bytes_,partition_gpu_);dirty_.allocate(slots_*4,partition_gpu_);
        counters_.allocate(16,partition_gpu_);enabled_.allocate(4);
        if(cudaMalloc(reinterpret_cast<void**>(&state_),partition_gpu_?12:8)!=cudaSuccess)throw std::runtime_error("tensor memo device state");
        if(cudaMalloc(reinterpret_cast<void**>(&fingerprints_),slots_*sizeof(std::uint32_t))!=cudaSuccess)
            throw std::runtime_error("tensor memo device directory");
        if(cudaMalloc(reinterpret_cast<void**>(&scores_),slots_*sizeof(std::uint32_t))!=cudaSuccess||
           cudaMemset(fingerprints_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||
           cudaMemset(scores_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)
            throw std::runtime_error("initialize tensor memo directory");
        partitioned_=true;installed_=true;attach_partitions(slices_,records_,dirty_,fingerprints_,scores_);
        std::cerr<<"rax_dense_operation_memo=yes layout=tensor_local_retained tensors="<<slices_.size()
            <<" slots="<<slots_<<" records_per_tensor="<<window_<<" bytes="<<partition_bytes_
            <<" capacity_limit_bytes="<<partition_cap_<<" adaptive=yes lookup=exact_cuda_ordered"
            <<" storage="<<(partition_gpu_?"gpu":"mapped_ram")<<" mapped_ram="<<(partition_gpu_?"no":"yes")<<'\n';
    }
    std::filesystem::path slice_path(const Slice& s)const{
        return partition_dir_/(std::to_string(identities_.at(s.name))+"-"+std::to_string(s.words)+".rax");
    }
    bool valid_partition_record(const Slice& s,const std::uint32_t* r)const{
        if(!r[0]||r[1]!=identities_.at(s.name)||r[2]!=2||
           roots::rax2::generic_memo::extent(r[3],r[4],roots::rax2::generic_memo::max_partition_record_words)!=s.words)return false;
        const auto h=record_hash(r);
        // Recompute even non-sentinel fingerprints before installing an
        // archive record in the device directory.
        using roots::rax2::operation_memo::mix;
        unsigned exact=0;
        for(unsigned i=0;i<r[3];++i)exact^=mix(r[roots::rax2::generic_memo::header_words+i],i);
        exact^=mix(r[1],r[3])^mix(r[2],r[3]+1)^mix(r[4],r[3]+2)^mix(r[3],r[3]+3);
        return r[0]==(exact?exact:1)&&(h?h:1)==r[0];
    }
    void restore_partitions(){
        if(!partition_archive_||!partitioned_)return;
        std::vector<std::uint32_t> directory(slots_,0);
        std::uint64_t outside_window=0;
        partition_restored_=0;
        for(const auto& s:slices_){
            const auto bytes=std::size_t(s.words)*4;
            // The payload owner was initialized before restore. Only copy
            // checksum-verified occupied records; do not allocate, zero or
            // upload a second full tensor window for empty slots.
            // Coalesce adjacent archive slots into bounded transfer runs.
            constexpr std::size_t transfer_limit=4ull*1024*1024;
            std::vector<std::uint32_t> run;
            std::size_t first=0;
            bool transfer_failed=false;
            auto flush=[&](){
                if(run.empty())return;
                const auto offset=s.word_offset+first*s.words;
                if(partition_gpu_){
                    if(cudaMemcpy(static_cast<std::uint32_t*>(records_.device)+offset,
                        run.data(),run.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess){
                        transfer_failed=true;
                        throw std::runtime_error("restore occupied GPU tensor memo payload");
                    }
                }else std::memcpy(static_cast<std::uint32_t*>(records_.host)+offset,
                    run.data(),run.size()*4);
                run.clear();
            };
            try{
                partition_archive_->restore(slice_path(s),s.words,[&](std::uint64_t slot,const auto& record){
                    if(slot>=s.slots){
                        ++outside_window;
                        if(elastic_partitions_&&slot<partition_max){
                            requested_window_=std::max(requested_window_,unsigned(slot+1));
                            restore_tail_pending_=true;
                        }
                        return true;
                    }
                    if(record.size()!=bytes)return true;
                    if(!run.empty()&&(slot!=first+run.size()/s.words||
                            run.size()*4+bytes>std::max(transfer_limit,bytes)))flush();
                    if(run.empty())first=std::size_t(slot);
                    const auto off=run.size();
                    run.resize(off+s.words);
                    auto* dst=run.data()+off;
                    std::memcpy(dst,record.data(),bytes);
                    if(!valid_partition_record(s,dst)){run.resize(off);return true;}
                    directory[s.slot_offset+slot]=dst[0];++partition_restored_;return true;
                });
            }catch(const std::exception& e){
                // Do not publish a directory whose payload transfer failed.
                // Propagate CUDA errors to the existing owner-wide fallback.
                if(transfer_failed)throw;
                flush();
                std::cerr<<"rax_dense_memo_restore_warning tensor="<<identities_.at(s.name)
                    <<" reason="<<e.what()<<'\n';
            }
            flush();
        }
        if(cudaMemcpy(fingerprints_,directory.data(),directory.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess)
            throw std::runtime_error("restore tensor memo directory");
        for(auto& fp:directory)fp=fp?roots::rax2::operation_memo::key_priority(fp):0;
        if(cudaMemcpy(scores_,directory.data(),directory.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess)
            throw std::runtime_error("restore tensor memo retention");
        std::cerr<<"rax_dense_memo_restore=yes restored_records="<<partition_restored_
            <<" outside_window_records="<<outside_window<<" records_per_tensor="<<window_
            <<" storage="<<(partition_gpu_?"gpu":"mapped_ram")<<'\n';
    }
    // Persistence failure must not disable qualified in-memory arithmetic.
    // Never publish partially restored metadata to a live graph.
    void restore_partition_archive(){
        if(!partition_archive_||partition_archive_failed_)return;
        try{restore_partitions();}
        catch(const std::exception& e){
            partition_archive_failed_=true;partition_restored_=0;
            std::cerr<<"rax_dense_memo_persistence=failed reason="<<e.what()<<'\n';
            clear_partitions();
        }
    }
    void checkpoint_partitions(bool drain){
        if(!partition_archive_||!admitted_||partition_archive_failed_||!slots_||slices_.empty())return;
        using ArchiveType=roots::rax2::projection::ProjectionArchive;
        try{
            partition_archive_->ensure_healthy();
            std::vector<std::uint32_t> dirty(slots_);
            if(partition_gpu_){
                if(cudaMemcpy(dirty.data(),dirty_.device,slots_*4,cudaMemcpyDeviceToHost)!=cudaSuccess)
                    throw std::runtime_error("read tensor memo dirty directory");
            }else std::memcpy(dirty.data(),dirty_.host,slots_*4);
            constexpr std::size_t request_budget=16ull*1024*1024;
            std::size_t remaining=request_budget;
            for(std::size_t pass=0;pass<slices_.size();++pass){
                const auto index=(checkpoint_cursor_+pass)%slices_.size();
                const auto& s=slices_[index];
                const auto bytes=std::size_t(s.words)*4;
                unsigned cursor=0;
                do{
                ArchiveType::Batch batch;batch.path=slice_path(s);batch.words=s.words;
                // Even a vocabulary-sized record is staged in bounded
                // chunks; never accumulate the entire tensor's archive
                // in one host buffer at shutdown.
                for(;cursor<s.slots;++cursor)if(dirty[s.slot_offset+cursor]){
                    const auto j=cursor;
                    if(drain&&!batch.slots.empty()&&
                            batch.records.size()+bytes>std::max(request_budget,bytes))break;
                    if(!drain&&bytes>remaining)break;
                    const auto off=batch.records.size();batch.records.resize(off+bytes);
                    const auto* src=static_cast<const std::uint32_t*>(records_.device)+s.word_offset+std::size_t(j)*s.words;
                    if(partition_gpu_){
                        if(cudaMemcpy(batch.records.data()+off,src,bytes,cudaMemcpyDeviceToHost)!=cudaSuccess)
                            throw std::runtime_error("snapshot GPU tensor memo");
                    }else std::memcpy(batch.records.data()+off,
                        static_cast<const std::uint32_t*>(records_.host)+s.word_offset+std::size_t(j)*s.words,bytes);
                    batch.slots.push_back(j);
                    if(!drain)remaining-=bytes;
                }
                if(batch.slots.empty()){
                    if(!drain&&remaining<bytes){checkpoint_cursor_=index;return;}
                    break;
                }
                const auto saved=batch.slots;
                if(drain)partition_archive_->submit(std::move(batch));
                else if(!partition_archive_->try_submit(std::move(batch))){checkpoint_cursor_=index;return;}
                for(auto j:saved)dirty[s.slot_offset+j]=0;
                if(partition_gpu_){
                    if(cudaMemcpy(static_cast<std::uint32_t*>(dirty_.device)+s.slot_offset,
                        dirty.data()+s.slot_offset,s.slots*4,cudaMemcpyHostToDevice)!=cudaSuccess)
                        throw std::runtime_error("retire tensor memo dirty snapshot");
                }else std::memcpy(static_cast<std::uint32_t*>(dirty_.host)+s.slot_offset,dirty.data()+s.slot_offset,s.slots*4);
                partition_queued_+=saved.size();
                if(!drain&&remaining<bytes){checkpoint_cursor_=index;return;}
                }while(drain&&cursor<s.slots);
            }
            checkpoint_cursor_=(checkpoint_cursor_+1)%slices_.size();
        }catch(const std::exception& e){
            partition_archive_failed_=true;
            std::cerr<<"rax_dense_memo_persistence=failed reason="<<e.what()<<'\n';
        }
    }
    static bool device_room(std::size_t bytes){
        std::size_t free=0,total=0;
        constexpr std::size_t reserve=2ull*1024*1024*1024;
        return cudaMemGetInfo(&free,&total)==cudaSuccess&&free>reserve&&bytes<=free-reserve;
    }
    static bool room_to_grow(std::size_t bytes){
#ifdef _WIN32
        MEMORYSTATUSEX m{};m.dwLength=sizeof(m);
        if(!GlobalMemoryStatusEx(&m))return false;
        constexpr std::uint64_t reserve=1024ull*1024*1024;
        return m.ullAvailPhys>reserve&&bytes<=m.ullAvailPhys-reserve;
#else
        return true;
#endif
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* n,int count,ggml_tensor* const* in,int ni)noexcept{
        auto& s=*static_cast<BasicGeneralMemo*>(u);return s.stock_.check(s.stock_.user,b,n,count,in,ni);
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicGeneralMemo*>(u);return s.stock_.window(s.stock_.user,b,n,count);
    }
    static bool prepare(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicGeneralMemo*>(u);return s.stock_.prepare(s.stock_.user,b,n,count);
    }
    static bool after_stock(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicGeneralMemo*>(u);return !s.stock_.after_stock||s.stock_.after_stock(s.stock_.user,b,n,count);
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* n,int count)noexcept{
        auto& s=*static_cast<BasicGeneralMemo*>(u);
        try{return s.execute(b,n,count);}
        catch(...){s.owner_.failure=std::current_exception();return -1;}
    }
    int execute(ggml_backend_t b,ggml_tensor* const* n,int count){
        auto stock=[&]{return stock_.dispatch(stock_.user,b,n,count);};
        if constexpr(!Archive){return stock();}else{
        if(owner_.audit||count!=1)return stock();
        auto* t=n[0];const auto i=owner_.match(t);
        if(i==SIZE_MAX)return stock();
        const auto op=owner_.verify(b,t,i);auto& e=owner_.entries[i];auto* x=t->src[1];
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        if(op!=1||x->ne[1]!=1||!(e.seen&op)||!view_.eligible(e.s.cols,e.s.rows)||
           !stream||(stream_&&stream_!=stream)){++skipped_;return stock();}
        // Matmul outputs must not alias their exact input key.
        const auto src=reinterpret_cast<std::uintptr_t>(x->data),dst=reinterpret_cast<std::uintptr_t>(t->data);
        const auto nx=ggml_nbytes(x),ny=ggml_nbytes(t);
        if(src<=dst?dst-src<nx:src-dst<ny){++skipped_;return stock();}
        stream_=stream;
        if(!e.gpu->matmul_memo(static_cast<const float*>(x->data),static_cast<float*>(t->data),stream,view_,unsigned(i))){
            ++skipped_;return stock();
        }
        ++owner_.requests;++owner_.matmuls;return 1;
        }
    }
public:
    BasicGeneralMemo(Owner& owner,Projection* rax,const std::map<std::string,unsigned>& identities,
                const std::filesystem::path& dir,const std::string& identity,
                std::uint64_t source_bytes,std::uint64_t budget,std::size_t kv_budget,
                std::size_t context,unsigned vocab):owner_(owner),stock_(owner.hook),rax_(rax),identities_(identities){
        if constexpr(!Archive){
            if(dir.empty()&&rax_){
                try{initialize_partitions(budget);}
                catch(...){if(installed_)rax_->detach_memo();if(state_)cudaFree(state_);if(fingerprints_)cudaFree(fingerprints_);if(scores_)cudaFree(scores_);state_=nullptr;fingerprints_=nullptr;scores_=nullptr;throw;}
                return;
            }
        }
        if constexpr(Archive)for(const auto& e:owner_.entries)
            stride_=std::max(stride_,roots::rax2::generic_memo::extent(e.s.cols,e.s.rows));
        if(rax_)stride_=std::max(stride_,rax_->memo_stride());
        stride_*=4;
        if(stride_&&budget>=stride_&&budget<=SIZE_MAX)max_slots_=std::min<std::uint64_t>(budget/stride_,UINT32_MAX);
        constexpr std::size_t initial_bytes=64ull*1024*1024;
        if(max_slots_)slots_=std::min(max_slots_,std::max<std::size_t>(1,initial_bytes/stride_));
        if(!slots_)stride_=0;
        if(kv_budget)kv_=std::make_unique<roots::rax2::prompt::MultiMemo>(kv_budget);
        try{
            if(slots_){
                records_.allocate(slots_*stride_);dirty_.allocate(slots_*4);counters_.allocate(16);
                if(cudaMalloc(reinterpret_cast<void**>(&state_),8)!=cudaSuccess)throw std::runtime_error("memo device state");
                publish_view();
            }
            if(!dir.empty()&&(slots_||kv_)){
                try{
                    // Persist against a stable maximum-capacity index, not
                    // against the current RAM hash table geometry. Restore
                    // only a bounded initial subset; no eager maximum allocation.
                    store_=std::make_unique<Store>(dir/identity,max_slots_,stride_,kv_budget,0,identity,source_bytes);
                    if(slots_){
                        std::vector<std::uint32_t> record(stride_/4);
                        std::size_t loaded=0;
                        store_->visit_operations([&](std::uint64_t,const auto& data){
                            if(loaded>=std::max<std::size_t>(1,slots_*2/3))return false;
                            if(data.size()!=stride_)return true;
                            std::memcpy(record.data(),data.data(),stride_);
                            if(record_words(record.data())){insert_record(records_,dirty_,slots_,record.data(),false);++loaded;}
                            return true;
                        });
                    }
                    if(kv_)store_->restore_kv(context,vocab,[&](const auto& input,std::size_t count,const auto* data,std::size_t n){
                        if(count%128||n>kv_->limit()-kv_->bytes()||count>(kv_->limit()-kv_->bytes()-n)/4)return false;
                        if(!kv_->prepare(input,count,n))return false;
                        std::memcpy(kv_->write_data(),data,n);return kv_->commit(n);
                    });
                }catch(const std::exception& e){store_.reset();std::cerr<<"rct_memo_persistence=no reason="<<e.what()<<"\n";}
            }
            if(slots_){
                if constexpr(Archive)owner_.hook={this,check,window,prepare,dispatch,true,after_stock};
                installed_=true;
                if(rax_)rax_->attach_memo(view_,&stream_,identities_);
            }
        }catch(...){if(installed_){if constexpr(Archive)owner_.hook=stock_;if(rax_)rax_->detach_memo();}if(state_)cudaFree(state_);state_=nullptr;throw;}
        refresh_usage();
        std::cerr<<(Archive?"rct_operation_memo":"rax_dense_operation_memo")<<"=yes slots="<<slots_<<" bytes="<<slots_*stride_
            <<" used_records="<<used_records_<<" used_bytes="<<used_bytes_
            <<" capacity_limit_bytes="<<max_slots_*stride_<<" adaptive=yes"
            <<" restored="<<(store_?store_->op_restored():0)<<" lookup=exact_cuda_ordered mapped_ram="<<(slots_?"yes":"no")<<"\n";
    }
    ~BasicGeneralMemo(){
        if(installed_){if constexpr(Archive)owner_.hook=stock_;if(rax_)rax_->detach_memo();}
        try{
            flush(true);
            if(admitted_&&kv_qualified_&&kv_&&store_)kv_->visit([&](const auto& entry){
                (void)store_->kv(entry.prefix(),entry.data(),entry.state_size(),true);
            });
        }catch(...){}
        if(state_)cudaFree(state_);
        if(fingerprints_)cudaFree(fingerprints_);
        if(scores_)cudaFree(scores_);
    }
    void flush(bool drain=false){
        if(partitioned_){checkpoint_partitions(drain);return;}
        if(!store_||store_->failed()||!admitted_||!slots_)return;
        // Caller has synchronized all graph work (Whole::decode).
        auto* dirty=static_cast<std::uint32_t*>(dirty_.host);
        auto* records=static_cast<std::uint8_t*>(records_.host);
        std::size_t budget=32ull*1024*1024;
        for(std::size_t i=0;i<slots_;++i)if(dirty[i]){
            if(!drain&&stride_>budget)break;
            const auto* record=record_at(records_,i);
            if(!record_words(record)){dirty[i]=0;continue;}
            const auto h=record_hash(record);
            using namespace roots::rax2::operation_memo;
            const auto disk_slot=victim(h,bucket(h,unsigned(max_slots_)));
            if(!store_->operation(disk_slot,records+i*stride_,drain))break;
            dirty[i]=0;if(!drain)budget-=stride_;
        }
    }
    // Single archive owner for both legacy and streaming-mesh callers.
    // Startup only: callers have retired qualification work before binding.
    void configure_partition_archive(const std::filesystem::path& dir,const std::string& identity){
        if(!partitioned_||dir.empty()||partition_archive_)return;
        auto path=dir/identity;
        std::filesystem::create_directories(path);
        auto archive=std::make_unique<roots::rax2::projection::ProjectionArchive>(identity);
        partition_dir_=std::move(path);
        partition_archive_=std::move(archive);
        std::cerr<<"rax_dense_memo_persistence=enabled directory="<<partition_dir_.string()<<'\n';
        // Older hosts admitted the in-memory cache before attaching disk.
        // Discard their synthetic qualification records, then restore once.
        if(admitted_){
            clear_partitions();restore_partition_archive();
            refresh_usage();last_misses_=lookups()-hits();last_hits_=hits();
        }
    }
    void enable_partition_persistence(const std::filesystem::path& dir,const std::string& identity){
        configure_partition_archive(dir,identity);
    }
    void admit(){
        if(admitted_)return;
        // Synthetic startup qualification is not user cache demand.
        // Discard its dirty records without persisting or growing them.
        if(partitioned_){clear_partitions();restore_partition_archive();}
        else if(slots_){
            auto* dirty=static_cast<std::uint32_t*>(dirty_.host);
            for(std::size_t i=0;i<slots_;++i)if(dirty[i]){record_at(records_,i)[0]=0;dirty[i]=0;}
        }
        admitted_=true;refresh_usage();last_misses_=lookups()-hits();last_hits_=hits();
    }
    void note_request(){
        if(!admitted_||!slots_)return;
        refresh_usage();
        const auto misses=lookups()-hits(),delta=misses-last_misses_;
        const auto now_hits=hits(),hit_delta=now_hits-last_hits_;
        last_misses_=misses;last_hits_=now_hits;
        if(partitioned_){
            checkpoint_partitions(false);
            if(!delta&&!hit_delta)return;
            // Age admission priority without clearing exact records.
            // One compact transfer at the retired request boundary.
            std::vector<std::uint32_t> scores(slots_);
            if(cudaMemcpy(scores.data(),scores_,slots_*4,cudaMemcpyDeviceToHost)!=cudaSuccess)
                throw std::runtime_error("read tensor memo retention");
            for(auto& score:scores)score=roots::rax2::operation_memo::retire_priority(score);
            if(cudaMemcpy(scores_,scores.data(),slots_*4,cudaMemcpyHostToDevice)!=cudaSuccess)
                throw std::runtime_error("age tensor memo retention");
            const auto row_bytes=window_?partition_bytes_/window_:0;
            const auto* mode=std::getenv("ROOTS_RAX_DENSE_MEMO_POLICY");
            const bool exact_mode=mode&&std::string_view(mode)=="exact";
            if(!elastic_partitions_&&(exact_mode||(hit_delta&&hit_delta>=(delta+99)/99))&&row_bytes&&window_<partition_max&&
                row_bytes<=partition_cap_/(window_+1)&&used_records_>=slots_*2/3)
                grow_requested_=true;
            return;
        }
        // Raw dense activations are not expert routes: a full table of
        // misses is not evidence of reusable work. Only expand for
        // demonstrated >=1% real-request reuse. Archive policy is unchanged.
        if constexpr(!Archive){
            if(!hit_delta||hit_delta<(delta+99)/99){grow_requested_=false;return;}
        }
        if(slots_<max_slots_&&used_records_>=std::max<std::size_t>(1,slots_*2/3)&&
            delta>=std::max<std::size_t>(1,slots_/16))grow_requested_=true;
    }
    // Reserve room for a worst-case new exact key per decode step BEFORE
    // graph capture and inference. Repeated requests reuse the same storage;
    // growth is driven by actual occupied slots, not cumulative token count.
    void reserve_request(unsigned predictions){
        if(!admitted_||!partitioned_||!elastic_partitions_||!window_)return;
        const auto row_bytes=partition_bytes_/window_;
        // A larger persisted window may be full even though only its
        // bootstrap prefix is resident. Reserve for both the archive tail
        // and the next request, rather than restoring a full table.
        const auto occupied=std::max(max_partition_used_,requested_window_);
        const auto desired=std::min<std::uint64_t>(partition_max,
            std::uint64_t(occupied)+predictions);
        if(desired<=window_)return;
        const auto maximum=std::min<std::uint64_t>(partition_max,SIZE_MAX/row_bytes);
        std::size_t lo=window_,hi=std::size_t(std::min(desired,maximum));
        while(lo<hi){
            const auto mid=lo+(hi-lo+1)/2;
            if(partition_gpu_?device_room(row_bytes*mid):room_to_grow(row_bytes*mid))lo=mid;
            else hi=mid-1;
        }
        if(lo>window_){requested_window_=unsigned(lo);grow_requested_=true;}
        if(lo<desired)std::cerr<<"rax_dense_memo_growth_pressure=yes requested_records_per_tensor="
            <<desired<<" available_records_per_tensor="<<lo<<" preserve_existing=yes\n";
    }
    // Once user execution begins, never overwrite live entries by
    // reloading the initial archive snapshot after a later growth.
    void finish_initial_restore()noexcept{restore_tail_pending_=false;requested_window_=0;}
    bool growth_due()const noexcept{return admitted_&&grow_requested_&&(partitioned_?window_<partition_max:slots_<max_slots_);}
    bool tensor_local()const noexcept{return partitioned_;}
    std::size_t tensor_count()const noexcept{return slices_.size();}
    unsigned largest_record_words()const noexcept{
        unsigned n=0;for(const auto& s:slices_)n=std::max(n,s.words);return n;
    }
    unsigned window()const noexcept{return window_;}
    void set_window(bool active)noexcept{
        if(partitioned_){*static_cast<std::uint32_t*>(enabled_.host)=active?1u:0u;std::atomic_thread_fence(std::memory_order_seq_cst);}
    }
    // Caller has retired and destroyed all contexts/graphs holding old
    // device pointers. Rehash exact records, then atomically publish view.
    void grow(){
        if(!growth_due())return;
        grow_requested_=false;stream_=nullptr; // old context was already retired, even if allocation fails
        if(partitioned_){
            const auto row_bytes=partition_bytes_/window_;
            const auto next=unsigned(std::min<std::size_t>({std::size_t(partition_max),
                elastic_partitions_?std::size_t(requested_window_):std::size_t(window_)*2,partition_cap_/row_bytes}));
            if(next<=window_||!(partition_gpu_?device_room(row_bytes*next):room_to_grow(row_bytes*next)))return;
            std::uint32_t* next_fingerprints=nullptr;
            std::uint32_t* next_scores=nullptr;
            try{
                Pinned records,dirty;
                records.allocate(row_bytes*next,partition_gpu_);dirty.allocate(slices_.size()*next*4,partition_gpu_);
                auto updated=slices_;
                std::size_t w=0,k=0;
                for(std::size_t i=0;i<slices_.size();++i){
                    const auto& old=slices_[i];auto& s=updated[i];
                    const auto bytes=std::size_t(old.slots)*old.words*4;
                    // Preserve any dirty records deferred by writer backpressure.
                    if(partition_gpu_){
                        if(cudaMemcpy(static_cast<std::uint32_t*>(dirty.device)+k,
                            static_cast<const std::uint32_t*>(dirty_.device)+old.slot_offset,
                            old.slots*4,cudaMemcpyDeviceToDevice)!=cudaSuccess)
                            throw std::runtime_error("grow GPU tensor memo dirty state");
                    }else std::memcpy(static_cast<std::uint32_t*>(dirty.host)+k,
                        static_cast<const std::uint32_t*>(dirty_.host)+old.slot_offset,old.slots*4);
                    if(partition_gpu_){
                        if(cudaMemcpy(static_cast<std::uint32_t*>(records.device)+w,
                            static_cast<const std::uint32_t*>(records_.device)+old.word_offset,
                            bytes,cudaMemcpyDeviceToDevice)!=cudaSuccess)
                            throw std::runtime_error("grow GPU tensor memo payload");
                    }else std::memcpy(static_cast<std::uint32_t*>(records.host)+w,
                        static_cast<const std::uint32_t*>(records_.host)+old.word_offset,bytes);
                    s.word_offset=w;s.slot_offset=k;s.slots=next;w+=std::size_t(s.words)*next;k+=next;
                }
                if(cudaMalloc(reinterpret_cast<void**>(&next_fingerprints),k*sizeof(std::uint32_t))!=cudaSuccess)
                    throw std::runtime_error("grow tensor memo directory");
                if(partition_gpu_){
                    if(cudaMemset(next_fingerprints,0,k*sizeof(std::uint32_t))!=cudaSuccess)
                        throw std::runtime_error("initialize grown GPU memo directory");
                    for(std::size_t i=0;i<slices_.size();++i)
                        if(cudaMemcpy(next_fingerprints+updated[i].slot_offset,
                            fingerprints_+slices_[i].slot_offset,slices_[i].slots*4,
                            cudaMemcpyDeviceToDevice)!=cudaSuccess)
                            throw std::runtime_error("grow GPU tensor memo directory");
                }else{
                    std::vector<std::uint32_t> directory(k,0);
                    for(const auto& s:updated)for(unsigned j=0;j<s.slots;++j)
                        directory[s.slot_offset+j]=static_cast<const std::uint32_t*>(records.host)[s.word_offset+std::size_t(j)*s.words];
                    if(cudaMemcpy(next_fingerprints,directory.data(),k*sizeof(std::uint32_t),cudaMemcpyHostToDevice)!=cudaSuccess)
                        throw std::runtime_error("grow tensor memo directory");
                }
                if(cudaMalloc(reinterpret_cast<void**>(&next_scores),k*sizeof(std::uint32_t))!=cudaSuccess||
                   cudaMemset(next_scores,0,k*sizeof(std::uint32_t))!=cudaSuccess)
                    throw std::runtime_error("grow tensor memo retention");
                for(std::size_t i=0;i<slices_.size();++i)
                    if(cudaMemcpy(next_scores+updated[i].slot_offset,scores_+slices_[i].slot_offset,
                        slices_[i].slots*4,cudaMemcpyDeviceToDevice)!=cudaSuccess)
                        throw std::runtime_error("copy tensor memo retention");
                if(cudaDeviceSynchronize()!=cudaSuccess)throw std::runtime_error("retire tensor memo growth");
                // Build all new views before publishing or releasing any old allocation.
                attach_partitions(updated,records,dirty,next_fingerprints,next_scores);
                records_.swap(records);dirty_.swap(dirty);slices_.swap(updated);
                std::swap(fingerprints_,next_fingerprints);std::swap(scores_,next_scores);
                window_=next;slots_=k;partition_bytes_=w*4;
                requested_window_=0;
                if(next_fingerprints){cudaFree(next_fingerprints);next_fingerprints=nullptr;}
                if(next_scores){cudaFree(next_scores);next_scores=nullptr;}
                if(restore_tail_pending_){
                    restore_tail_pending_=false;
                    // This is initial archive hydration, before live requests.
                    // Unlike a newly allocated owner, the enlarged table
                    // contains old entries; clear its prior publication state
                    // before restoring the authoritative occupied directory.
                    clear_partitions();
                    restore_partition_archive();
                }
                refresh_usage();
                std::cerr<<"rax_dense_operation_memo_grow=yes layout=tensor_local_retained records_per_tensor="<<window_
                    <<" slots="<<slots_<<" bytes="<<partition_bytes_<<" used_records="<<used_records_<<std::endl;
            }catch(const std::exception& e){if(next_fingerprints)cudaFree(next_fingerprints);if(next_scores)cudaFree(next_scores);(void)cudaGetLastError();std::cerr<<"rax_dense_operation_memo_grow=no reason="<<e.what()<<std::endl;}
            return;
        }
        const auto next=slots_>max_slots_/2?max_slots_:slots_*2;
        if(next>SIZE_MAX/stride_||!room_to_grow(next*stride_)){
            std::cerr<<(Archive?"rct_operation_memo":"rax_dense_operation_memo")<<"_grow=no reason=host_memory_headroom\n";return;
        }
        try{
            Pinned records,dirty;
            records.allocate(next*stride_);dirty.allocate(next*sizeof(std::uint32_t));
            const auto* old_dirty=static_cast<const std::uint32_t*>(dirty_.host);
            for(std::size_t i=0;i<slots_;++i){
                const auto* r=record_at(records_,i);
                if(record_words(r))insert_record(records,dirty,next,r,old_dirty[i]!=0);
            }
            const auto previous=slots_;
            records_.swap(records);dirty_.swap(dirty);slots_=next;stream_=nullptr;
            publish_view();
            if(rax_)rax_->attach_memo(view_,&stream_,identities_);
            refresh_usage();
            std::cerr<<(Archive?"rct_operation_memo":"rax_dense_operation_memo")<<"_grow=yes previous_slots="<<previous<<" slots="<<slots_
                <<" bytes="<<bytes()<<" used_records="<<used_records_<<" used_bytes="<<used_bytes_
                <<" capacity_limit_bytes="<<capacity_limit_bytes()<<"\n";
        }catch(const std::exception& e){(void)cudaGetLastError();std::cerr<<(Archive?"rct_operation_memo":"rax_dense_operation_memo")<<"_grow=no reason="<<e.what()<<"\n";}
    }
    bool kv_enabled()const{return admitted_&&kv_qualified_&&bool(kv_);}
    bool kv_pending()const{return admitted_&&bool(kv_)&&!kv_attempted_;}
    std::size_t kv_bytes()const{return kv_?kv_->bytes():0;}
    std::size_t kv_entries()const{return kv_?kv_->entry_count():0;}
    std::size_t kv_limit()const{return kv_?kv_->limit():0;}
    std::uint64_t kv_hits()const{return kv_hits_;}
    std::uint64_t kv_tokens()const{return kv_tokens_;}
    template<class Decode> void qualify_kv(llama_context* ctx,const std::vector<Token>& seed,unsigned vocab,Decode&& decode){
        if(!kv_pending()||!ctx||seed.size()<=128)return;
        kv_attempted_=true;
        auto reset=[&]{llama_synchronize(ctx);llama_memory_clear(llama_get_memory(ctx),false);};
        try{
            reset();
            std::vector<Token> prefix(seed.begin(),seed.begin()+128);
            std::vector<Token> next{seed[128]};
            decode(prefix);
            const auto n=llama_state_seq_get_size(ctx,0);
            if(n&&n<=kv_->limit()){
                std::vector<std::uint8_t> state(n);
                if(llama_state_seq_get_data(ctx,state.data(),n,0)==n){
                    decode(next);
                    const auto* logits=llama_get_logits_ith(ctx,-1);
                    if(logits){
                        std::vector<float> reference(logits,logits+vocab);
                        reset();
                        auto restored=llama_state_seq_set_data(ctx,state.data(),n,0);
                        llama_synchronize(ctx);
                        if(restored==n&&llama_memory_seq_pos_max(llama_get_memory(ctx),0)==127){
                            decode(next);logits=llama_get_logits_ith(ctx,-1);
                            kv_qualified_=logits&&!std::memcmp(logits,reference.data(),vocab*sizeof(float));
                        }
                    }
                }
            }
            reset();
        }catch(const std::exception& e){
            reset();
            // A native execution failure is not a recoverable cache miss.
            if(owner_.failure)throw;
            kv_qualified_=false;std::cerr<<"rct_prompt_memo_qualification_error="<<e.what()<<"\n";
        }
        if(!kv_qualified_)kv_->clear();
        std::cerr<<"rct_prompt_memo_qualification="<<(kv_qualified_?"exact":"disabled")
            <<" batch_boundary=128 full_sequence_state=yes\n";
    }
    std::size_t restore_prompt(llama_context* ctx,const std::vector<Token>& input){
        if(!kv_enabled())return 0;
        auto n=kv_->match(input);if(!n)return 0;
        const auto bytes=llama_state_seq_set_data(ctx,kv_->data(),kv_->state_size(),0);
        llama_synchronize(ctx);
        if(bytes==kv_->state_size()&&llama_memory_seq_pos_max(llama_get_memory(ctx),0)==llama_pos(n-1)){
            ++kv_hits_;kv_tokens_+=n;return n;
        }
        llama_memory_clear(llama_get_memory(ctx),false);kv_->clear();kv_qualified_=false;
        std::cerr<<"rct_prompt_memo_disabled=yes reason=restore_failed\n";return 0;
    }
    void capture_prompt(llama_context* ctx,const std::vector<Token>& input,std::size_t count){
        if(!kv_enabled()||!count||count%128||count>=input.size())return;
        try{
            if(llama_memory_seq_pos_max(llama_get_memory(ctx),0)!=llama_pos(count-1))return;
            const auto n=llama_state_seq_get_size(ctx,0);
            if(!kv_->prepare(input,count,n))return;
            if(kv_->commit(llama_state_seq_get_data(ctx,kv_->write_data(),n,0))&&store_){
                const auto* e=kv_->selected();if(e)(void)store_->kv(e->prefix(),e->data(),e->state_size());
            }
        }catch(const std::exception& e){kv_->clear();std::cerr<<"rct_prompt_memo_save_error="<<e.what()<<"\n";}
    }
    std::uint64_t counter(unsigned i)const{
        if(partition_gpu_&&counters_.device){
            std::uint64_t result=0;
            if(cudaMemcpy(&result,static_cast<const std::uint64_t*>(counters_.device)+i,
                sizeof(result),cudaMemcpyDeviceToHost)!=cudaSuccess)
                throw std::runtime_error("read GPU tensor memo counters");
            return result;
        }
        return counters_.host?static_cast<const std::uint64_t*>(counters_.host)[i]:0;
    }
    std::uint64_t lookups()const{return counter(0);}
    std::uint64_t hits()const{return counter(1);}
    bool gpu_resident()const noexcept{return partition_gpu_;}
    bool partition_persistent()const noexcept{return bool(partition_archive_)&&!partition_archive_failed_;}
    std::uint64_t partition_restored()const noexcept{return partition_restored_;}
    std::uint64_t partition_queued()const noexcept{return partition_queued_;}
    std::uint64_t partition_saved()const noexcept{return partition_archive_?partition_archive_->saved():0;}
    // Legacy Windows callers use these names. They are views of the same
    // state, not a second persistence implementation.
    bool persistent_partitions()const noexcept{return partition_persistent();}
    std::uint64_t persistent_restored()const noexcept{return partition_restored();}
    std::uint64_t persistent_saved()const noexcept{return partition_saved();}
    std::uint64_t skipped()const{return skipped_;}
    std::uint64_t copy_bytes()const{return 0;}
    std::size_t bytes()const{return partitioned_?partition_bytes_:slots_*stride_;}
    std::size_t used_records()const{return used_records_;}
    std::size_t used_bytes()const{return used_bytes_;}
    std::size_t capacity_limit_bytes()const{return partitioned_?partition_cap_:max_slots_*stride_;}
    const Store* store()const{return store_.get();}
};
}
