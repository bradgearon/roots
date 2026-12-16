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
#ifdef _WIN32
#include <windows.h>
#endif
namespace runnable {
template<class Owner,class Projection,bool Archive> class BasicGeneralMemo {
    using Store=roots::rax2::persist::Store;
    using View=roots::rax2::generic_memo::View;
    struct Pinned {
        void* host=nullptr;void* device=nullptr;
        void allocate(std::size_t n){
            if(cudaHostAlloc(&host,n,cudaHostAllocMapped)!=cudaSuccess)throw std::runtime_error("memo pinned RAM allocation");
            if(cudaHostGetDevicePointer(&device,host,0)!=cudaSuccess)throw std::runtime_error("memo mapped RAM alias");
            std::memset(host,0,n);
        }
        void swap(Pinned& other)noexcept{std::swap(host,other.host);std::swap(device,other.device);}
        ~Pinned(){if(host)cudaFreeHost(host);}
        Pinned()=default;Pinned(const Pinned&)=delete;Pinned& operator=(const Pinned&)=delete;
    };
    Owner& owner_;
    roots_live_graph_hook stock_;
    Projection* rax_;
    std::unique_ptr<Store> store_;
    std::unique_ptr<roots::rax2::projection::ProjectionArchive> partition_archive_;
    std::filesystem::path partition_directory_;
    std::uint64_t partition_restored_=0;
    std::size_t partition_flush_cursor_=0;
    std::unique_ptr<roots::rax2::prompt::MultiMemo> kv_;
    Pinned records_,dirty_,counters_,enabled_;
    struct Slice{std::string name;std::size_t word_offset,slot_offset;unsigned words,slots;};
    std::vector<Slice> slices_;
    std::size_t partition_bytes_=0,partition_cap_=0;
    unsigned window_=0,miss_requests_=0;
    bool partitioned_=false;
    std::uint32_t* state_=nullptr;
    std::uint32_t* fingerprints_=nullptr;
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
            const auto* base=static_cast<const std::uint32_t*>(records_.host);
            for(const auto& slice:slices_)for(unsigned i=0;i<slice.slots;++i){
                const auto* r=base+slice.word_offset+std::size_t(i)*slice.words;
                if(r[0]){++used_records_;used_bytes_+=std::size_t(slice.words)*4;}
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
    void attach_partitions(const std::vector<Slice>& slices,Pinned& records,Pinned& dirty,std::uint32_t* fingerprints){
        std::map<std::string,View> views;
        for(const auto& s:slices){
            View v{static_cast<std::uint32_t*>(records.device)+s.word_offset,
                static_cast<std::uint32_t*>(dirty.device)+s.slot_offset,
                static_cast<std::uint64_t*>(counters_.device),state_,s.slots,s.words};
            v.enabled=static_cast<const std::uint32_t*>(enabled_.device);v.retain=true;
            v.fingerprints=fingerprints+s.slot_offset;
            views.emplace(s.name,v);
        }
        rax_->attach_tensor_memo(views,&stream_,identities_);
    }
    std::filesystem::path partition_path(const Slice& s)const{
        return partition_directory_/(std::to_string(identities_.at(s.name))+"-"+std::to_string(s.words)+".rax");
    }
    bool partition_record_valid(const Slice& s,const std::uint32_t* r)const{
        const auto n=roots::rax2::generic_memo::extent(r[3],r[4]);
        return r[0]&&r[1]==identities_.at(s.name)&&n==s.words;
    }
    void flush_partitions(bool drain=false){
        if(!partition_archive_||!admitted_||slices_.empty())return;
        auto* dirty=static_cast<std::uint32_t*>(dirty_.host);
        auto* records=static_cast<const std::uint32_t*>(records_.host);
        std::size_t remaining=8ull*1024*1024;
        const auto count=slices_.size();
        for(std::size_t pass=0;pass<count;++pass){
            const auto index=partition_flush_cursor_;
            const auto& s=slices_[index];
            roots::rax2::projection::ProjectionArchive::Batch batch;
            batch.path=partition_path(s);batch.words=s.words;
            const auto stride=std::size_t(s.words)*4;
            for(unsigned j=0;j<s.slots;++j)if(dirty[s.slot_offset+j]){
                const auto* r=records+s.word_offset+std::size_t(j)*s.words;
                if(!partition_record_valid(s,r)){dirty[s.slot_offset+j]=0;continue;}
                if(!drain&&stride>remaining)break;
                batch.slots.push_back(j);
                const auto* raw=reinterpret_cast<const std::uint8_t*>(r);
                batch.records.insert(batch.records.end(),raw,raw+stride);
                if(!drain)remaining-=stride;
            }
            if(!batch.slots.empty()){
                const auto submitted=batch.slots;
                if(drain)partition_archive_->submit(std::move(batch));
                else if(!partition_archive_->try_submit(std::move(batch)))return;
                for(auto j:submitted)dirty[s.slot_offset+j]=0;
            }
            bool pending=false;
            for(unsigned j=0;j<s.slots;++j)pending=pending||dirty[s.slot_offset+j]!=0;
            if(pending&&!drain)return;
            partition_flush_cursor_=(index+1)%count;
            if(!drain&&!remaining)return;
        }
    }
    void clear_partitions(){
        if(!partitioned_)return;
        if(cudaMemset(fingerprints_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)
            throw std::runtime_error("clear tensor memo directory");
        std::memset(records_.host,0,partition_bytes_);
        std::memset(dirty_.host,0,slots_*sizeof(std::uint32_t));
        used_records_=used_bytes_=0;
    }
    void initialize_partitions(std::uint64_t budget){
        if(!rax_||!budget||budget>SIZE_MAX)return;
        const auto extents=rax_->memo_tensor_extents();
        std::size_t row_words=0;
        for(const auto& [name,words]:extents){
            if(!identities_.count(name)||!words||words>roots::rax2::generic_memo::max_record_words)continue;
            if(words>SIZE_MAX-row_words)throw std::runtime_error("tensor cache extent overflow");
            row_words+=words;
        }
        if(!row_words||row_words>SIZE_MAX/4)return;
        const auto row_bytes=row_words*4;
        const auto count=std::size_t(std::min<std::uint64_t>(32,budget/row_bytes));
        if(!count)return;
        partition_cap_=std::size_t(budget);
        window_=unsigned(std::min<std::size_t>(count,std::max<std::size_t>(1,(64ull*1024*1024)/row_bytes)));
        if(!room_to_grow(row_bytes*window_)){window_=0;return;}
        std::size_t words_at=0,slot_at=0;
        for(const auto& [name,words]:extents){
            if(!identities_.count(name)||!words||words>roots::rax2::generic_memo::max_record_words)continue;
            slices_.push_back({name,words_at,slot_at,unsigned(words),window_});
            words_at+=words*window_;slot_at+=window_;
        }
        partition_bytes_=words_at*4;slots_=slot_at;
        records_.allocate(partition_bytes_);dirty_.allocate(slots_*4);counters_.allocate(16);enabled_.allocate(4);
        if(cudaMalloc(reinterpret_cast<void**>(&state_),8)!=cudaSuccess)throw std::runtime_error("tensor memo device state");
        if(cudaMalloc(reinterpret_cast<void**>(&fingerprints_),slots_*sizeof(std::uint32_t))!=cudaSuccess)
            throw std::runtime_error("tensor memo device directory");
        if(cudaMemset(fingerprints_,0,slots_*sizeof(std::uint32_t))!=cudaSuccess||cudaDeviceSynchronize()!=cudaSuccess)
            throw std::runtime_error("initialize tensor memo directory");
        partitioned_=true;installed_=true;attach_partitions(slices_,records_,dirty_,fingerprints_);
        std::cerr<<"rax_dense_operation_memo=yes layout=tensor_local_retained tensors="<<slices_.size()
            <<" slots="<<slots_<<" records_per_tensor="<<window_<<" bytes="<<partition_bytes_
            <<" capacity_limit_bytes="<<partition_cap_<<" adaptive=yes lookup=exact_cuda_ordered mapped_ram=yes\n";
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
                catch(...){if(installed_)rax_->detach_memo();if(state_)cudaFree(state_);if(fingerprints_)cudaFree(fingerprints_);state_=nullptr;fingerprints_=nullptr;throw;}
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
    }
    void flush(bool drain=false){
        if(partitioned_){flush_partitions(drain);return;}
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
    void admit(){
        // Synthetic startup qualification is not user cache demand.
        // Discard its dirty records without persisting or growing them.
        if(partitioned_)clear_partitions();
        else if(slots_){
            auto* dirty=static_cast<std::uint32_t*>(dirty_.host);
            for(std::size_t i=0;i<slots_;++i)if(dirty[i]){record_at(records_,i)[0]=0;dirty[i]=0;}
        }
        admitted_=true;refresh_usage();last_misses_=lookups()-hits();last_hits_=hits();
    }
    // Restore only after independent cold/warm qualification and after
    // synthetic startup records are discarded. The live mapped allocation
    // and graph-visible addresses are unchanged.
    void enable_partition_persistence(const std::filesystem::path& dir,const std::string& identity){
        if(!partitioned_||!admitted_||partition_archive_||dir.empty())return;
        partition_directory_=dir/identity;
        std::filesystem::create_directories(partition_directory_);
        auto archive=std::make_unique<roots::rax2::projection::ProjectionArchive>(identity);
        std::vector<std::uint32_t> directory(slots_,0);
        auto* records=static_cast<std::uint32_t*>(records_.host);
        for(const auto& s:slices_){
            archive->restore(partition_path(s),s.words,[&](std::uint64_t i,const roots::rax2::persist::Bytes& data){
                if(i>=s.slots)return false;
                if(data.size()!=std::size_t(s.words)*4)return true;
                // Avoid treating a byte-vector's address as aligned words.
                auto* r=records+s.word_offset+std::size_t(i)*s.words;
                std::memcpy(r,data.data(),data.size());
                if(!partition_record_valid(s,r)){std::memset(r,0,data.size());return true;}
                directory[s.slot_offset+std::size_t(i)]=r[0];++partition_restored_;return true;
            });
        }
        if(cudaMemcpy(fingerprints_,directory.data(),slots_*4,cudaMemcpyHostToDevice)!=cudaSuccess)
            throw std::runtime_error("restore dense tensor memo directory");
        partition_archive_=std::move(archive);
        refresh_usage();
        std::cerr<<"rax_dense_memo_persistence=yes restored="<<partition_restored_
            <<" path="<<partition_directory_.string()<<"\n";
    }
    bool persistent_partitions()const noexcept{return bool(partition_archive_);}
    std::uint64_t persistent_restored()const noexcept{return partition_restored_;}
    std::uint64_t persistent_saved()const noexcept{return partition_archive_?partition_archive_->saved():0;}
    void note_request(){
        if(!admitted_||!slots_)return;
        refresh_usage();
        const auto misses=lookups()-hits(),delta=misses-last_misses_;
        const auto now_hits=hits(),hit_delta=now_hits-last_hits_;
        last_misses_=misses;last_hits_=now_hits;
        if(partitioned_){
            if(!delta&&!hit_delta)return;
            // Preserve one full cold request for a subsequent exact replay.
            // After two consecutive unrelated/unproductive windows, recycle
            // the retained records at the synchronized request boundary.
            if(partition_archive_){
                // Persistent records must not be erased wholesale after
                // unrelated requests. Backpressure retains dirty slots.
                // Retained tables currently fill rather than evict; a
                // future policy can replace low-priority records individually.
                try{flush_partitions(false);}catch(const std::exception& e){
                    std::cerr<<"rax_dense_memo_checkpoint_deferred=yes reason="<<e.what()<<std::endl;
                }
                miss_requests_=0;
            }else if(hit_delta)miss_requests_=0;
            else if(++miss_requests_>=2){clear_partitions();miss_requests_=0;}
            const auto row_bytes=window_?partition_bytes_/window_:0;
            if(hit_delta&&hit_delta>=(delta+99)/99&&row_bytes&&window_<32&&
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
    bool growth_due()const noexcept{return admitted_&&grow_requested_&&(partitioned_?window_<32:slots_<max_slots_);}
    bool tensor_local()const noexcept{return partitioned_;}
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
            const auto next=unsigned(std::min<std::size_t>({32,std::size_t(window_)*2,partition_cap_/row_bytes}));
            if(next<=window_||!room_to_grow(row_bytes*next))return;
            std::uint32_t* next_fingerprints=nullptr;
            try{
                Pinned records,dirty;
                records.allocate(row_bytes*next);dirty.allocate(slices_.size()*next*4);
                auto updated=slices_;
                std::size_t w=0,k=0;
                for(std::size_t i=0;i<slices_.size();++i){
                    const auto& old=slices_[i];auto& s=updated[i];
                    std::memcpy(static_cast<std::uint32_t*>(records.host)+w,
                        static_cast<const std::uint32_t*>(records_.host)+old.word_offset,
                        std::size_t(old.slots)*old.words*4);
                    std::memcpy(static_cast<std::uint32_t*>(dirty.host)+k,
                        static_cast<const std::uint32_t*>(dirty_.host)+old.slot_offset,
                        std::size_t(old.slots)*4);
                    s.word_offset=w;s.slot_offset=k;s.slots=next;w+=std::size_t(s.words)*next;k+=next;
                }
                std::vector<std::uint32_t> directory(k,0);
                for(const auto& s:updated)for(unsigned j=0;j<s.slots;++j)
                    directory[s.slot_offset+j]=static_cast<const std::uint32_t*>(records.host)[s.word_offset+std::size_t(j)*s.words];
                if(cudaMalloc(reinterpret_cast<void**>(&next_fingerprints),k*sizeof(std::uint32_t))!=cudaSuccess||
                    cudaMemcpy(next_fingerprints,directory.data(),k*sizeof(std::uint32_t),cudaMemcpyHostToDevice)!=cudaSuccess||
                    cudaDeviceSynchronize()!=cudaSuccess)
                    throw std::runtime_error("grow tensor memo directory");
                // Build all new views before publishing or releasing any old allocation.
                attach_partitions(updated,records,dirty,next_fingerprints);
                records_.swap(records);dirty_.swap(dirty);slices_.swap(updated);
                std::swap(fingerprints_,next_fingerprints);
                window_=next;slots_=k;partition_bytes_=w*4;
                if(next_fingerprints){cudaFree(next_fingerprints);next_fingerprints=nullptr;}
                refresh_usage();
                std::cerr<<"rax_dense_operation_memo_grow=yes layout=tensor_local_retained records_per_tensor="<<window_
                    <<" slots="<<slots_<<" bytes="<<partition_bytes_<<" used_records="<<used_records_<<std::endl;
            }catch(const std::exception& e){if(next_fingerprints)cudaFree(next_fingerprints);(void)cudaGetLastError();std::cerr<<"rax_dense_operation_memo_grow=no reason="<<e.what()<<std::endl;}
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
    std::uint64_t lookups()const{return counters_.host?static_cast<const std::uint64_t*>(counters_.host)[0]:0;}
    std::uint64_t hits()const{return counters_.host?static_cast<const std::uint64_t*>(counters_.host)[1]:0;}
    std::uint64_t skipped()const{return skipped_;}
    std::uint64_t copy_bytes()const{return 0;}
    std::size_t bytes()const{return partitioned_?partition_bytes_:slots_*stride_;}
    std::size_t used_records()const{return used_records_;}
    std::size_t used_bytes()const{return used_bytes_;}
    std::size_t capacity_limit_bytes()const{return partitioned_?partition_cap_:max_slots_*stride_;}
    const Store* store()const{return store_.get();}
};
}
