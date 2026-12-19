// Shared retained worker backing. Packed RAM slabs outlive GPU pool
// epochs. A policy resize releases only clean VRAM copies; no source
// reads, no model reload, and no exposed native pointers.
#pragma once
#include <future>
class WorkerBacking {
    Catalog catalog_;
    std::shared_ptr<Source> source_;
    std::string path_;
    std::shared_ptr<mem::native_cuda_context> context_;
    mem::fabric fabric_;
    std::vector<mem::address> slabs_;
    std::vector<mem::fabric::native_binding> ready_bindings_;
    std::optional<mem::address> memo_ram_;
    std::uint64_t read_bytes_=0,stored_bytes_=0,compressed_experts_=0;
    double preload_ms_=0;
    void prepare_compact(){
        const auto start=Clock::now();
        std::size_t jobs=0;
        // Each layer is built and published independently. Temporary
        // host storage is bounded to one layer plus four expert codecs,
        // not a full expanded model. No second raw catalog is retained.
        for(const auto& spec:catalog_.specs){
            const auto one=mem::host_size(spec.expert_bytes);
            std::vector<roots::rax2::rcp_ready::Words> images(spec.experts);
            std::atomic<unsigned> next{0},done{0};std::atomic<bool> stop{false};
            std::mutex failure_mutex;std::exception_ptr failure;
            {
                std::vector<std::jthread> readers;
                for(unsigned w=0;w<4;++w)readers.emplace_back([&]{
                    try{
                        Source reader(path_.c_str(),catalog_.file_bytes);
                        while(!stop.load()){
                            const auto e=next.fetch_add(1);if(e>=spec.experts)break;
                            roots::rax2::rcp_ready::Words raw(one/4);
                            reader.read(spec.offset+std::uint64_t(e)*one,raw.data(),one);
                            images[e]=roots::rax2::rcp_ready::encode(std::move(raw));done.fetch_add(1);
                        }
                        reader.check();
                    }catch(...){stop.store(true);std::lock_guard<std::mutex> lock(failure_mutex);if(!failure)failure=std::current_exception();}
                });
            }
            if(failure)std::rethrow_exception(failure);
            need(done.load()==spec.experts,"compact worker coverage");
            std::uint64_t total=0;
            for(const auto& im:images){
                const auto n=im.size()*4;
                need(n&&n<=one,"compact expert extent");total+=n;compressed_experts_+=n<one;
            }
            auto slab=fabric_.allocate("ram",total);slabs_.push_back(slab);
            fabric_.with_allocations({{slab,total,true}},[&](const std::vector<mem::fabric::native_span>& spans){
                auto* ram=dynamic_cast<mem::native_cuda_ram*>(spans.front().data);
                need(ram&&ram->context()==context_.get()&&!spans.front().offset,"compact RAM slab");
                auto* dst=static_cast<std::uint8_t*>(ram->mapped_write(0,total));
                std::uint64_t at=0;
                for(const auto& im:images){
                    const auto n=im.size()*4;
                    std::memcpy(dst+at,im.data(),n);
                    ready_bindings_.push_back({mem::fabric::offset(slab,at),n,false});at+=n;
                }
                need(at==total,"compact slab coverage");ram->finish_mapped_write();
            });
            jobs+=spec.experts;read_bytes_+=spec.weight_bytes;stored_bytes_+=total;
        }
        source_->check();preload_ms_=elapsed(start);
        need(read_bytes_==catalog_.weight_bytes&&stored_bytes_<=read_bytes_&&
            ready_bindings_.size()==catalog_.specs.size()*catalog_.experts(),"compact catalog coverage");
        std::cout<<"rax_moe_worker_preload=yes read_workers=4 read_jobs="<<jobs
            <<" source_bytes="<<read_bytes_<<" ram_resident_bytes="<<stored_bytes_
            <<" wall_ms="<<preload_ms_<<" layer_slabs="<<slabs_.size()<<" physical_traffic_measured=no"<<std::endl;
        std::cout<<"rax_moe_ram_ready=yes packed_format="<<catalog_.packed_format()<<" ram_encoding=RCP1_mixed"
            <<" ready_bytes="<<stored_bytes_<<" logical_bytes="<<read_bytes_
            <<" compressed_experts="<<compressed_experts_<<" saved_bytes="<<read_bytes_-stored_bytes_
            <<" logical_expert_bindings="<<ready_bindings_.size()
            <<" prepared_projection_plans="<<catalog_.specs.size()<<" rct_reencoded=no lossless_rcp=yes"<<std::endl;
    }
public:
    WorkerBacking(const Catalog& catalog,const std::shared_ptr<Source>& source,const char* path,
            roots::rax2::persist::Store* restore_store=nullptr):
        catalog_(catalog),source_(source),path_(path),context_(std::make_shared<mem::native_cuda_context>()){
        need(catalog_.workers&&catalog_.mapped&&catalog_.warm_ram,"worker backing configuration");
        mem::native_cuda_context::scope scope(*context_);
        fabric_.add_device("ram",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.weight_bytes);
        // This is a logical upper bound; each epoch is separately
        // admitted by policy and actual free VRAM before allocation.
        fabric_.add_device("gpu",std::make_shared<mem::native_cuda_provider>(context_,false),catalog_.weight_bytes);
        if(catalog_.operation_memo_bytes){
            fabric_.add_device("memo",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.operation_memo_bytes);
            memo_ram_=fabric_.allocate("memo",catalog_.operation_memo_bytes);
        }
        auto restore_memo=[&](void* ptr){
            if(restore_store)restore_store->restore_operations(ptr);
            else std::memset(ptr,0,mem::host_size(catalog_.operation_memo_bytes));
        };
        auto report_memo=[&]{
            if(memo_ram_)std::cout<<"rax_operation_memo_ready=yes ram_bytes="<<catalog_.operation_memo_bytes
                <<" slots_per_tensor="<<catalog_.operation_memo_slots<<" pinned=yes model_local=yes"
                <<" restored_in_backing="<<(restore_store?"yes":"no")<<std::endl;
        };
        if(catalog_.compact){
            if(memo_ram_)fabric_.with_allocations({{*memo_ram_,catalog_.operation_memo_bytes,true}},[&](const std::vector<mem::fabric::native_span>& spans){
                auto* ram=dynamic_cast<mem::native_cuda_ram*>(spans.front().data);
                need(ram&&ram->context()==context_.get(),"operation memo RAM provider");
                restore_memo(ram->mapped_write(0,catalog_.operation_memo_bytes));ram->finish_mapped_write();
            });
            report_memo();
            need(catalog_.specs.front().type==GGML_TYPE_Q4_K,"compact RCP1 requires Q4_K");prepare_compact();return;
        }
        const bool striped=std::filesystem::path(path_).extension()==".rootsmap";
        const auto start=Clock::now();
        std::vector<mem::fabric::native_binding> fill;
        for(const auto& spec:catalog_.specs){
            need(spec.expert_bytes&&spec.weight_bytes==std::uint64_t(spec.experts)*spec.expert_bytes,"worker slab geometry");
            slabs_.push_back(fabric_.allocate("ram",spec.weight_bytes));
            fill.push_back({slabs_.back(),spec.weight_bytes,true});
        }
        if(memo_ram_)fill.push_back({*memo_ram_,catalog_.operation_memo_bytes,true});
    struct Job{std::uint64_t offset,length;void* destination;};
    std::uint64_t read_bytes=0;std::size_t read_jobs=0,reader_count=0;
    fabric_.with_allocations(fill,[&](const std::vector<mem::fabric::native_span>& spans){
        std::vector<Job> jobs;
        need(spans.size()==catalog_.specs.size()+(memo_ram_?1:0),"worker backing span coverage");
        // Lease both allocations until the IO workers have joined. The
        // archive reader and expert readers write disjoint pinned RAM.
        std::future<void> restore;
        if(memo_ram_){
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(spans.back().data);
            need(ram&&ram->context()==context_.get()&&!spans.back().offset,"operation memo RAM provider");
            auto* ptr=ram->mapped_write(0,catalog_.operation_memo_bytes);
            restore=std::async(std::launch::async,[&,ptr]{restore_memo(ptr);});
        }
        for(std::size_t i=0;i<catalog_.specs.size();++i){
            const auto& r=spans[i];const auto& spec=catalog_.specs.at(i);
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
            need(ram&&ram->context()==context_.get()&&!r.offset&&r.length==spec.weight_bytes,"worker RAM slab");
            auto* base=static_cast<std::uint8_t*>(ram->mapped_write(0,r.length));
            // Feed the RootsMap's per-shard completion queues with
            // larger contiguous ranges. Eight-expert jobs repeatedly
            // drained the inner queues before issuing the next range.
            // Raw GGUF retains the prior bounded buffered reader path.
            const unsigned batch=striped?64u:8u;
            const auto one=spec.expert_bytes;
            for(unsigned e=0;e<spec.experts;e+=batch)
                jobs.push_back({spec.offset+e*one,std::min<unsigned>(batch,spec.experts-e)*one,base+mem::host_size(e*one)});
        }
        // Physical-order reads improve locality even when projection
        // catalog order differs from the original tensor layout.
        if(striped)std::sort(jobs.begin(),jobs.end(),[](const Job& a,const Job& b){return a.offset<b.offset;});
        std::atomic<std::size_t> next{0},done{0};
        std::atomic<std::uint64_t> bytes{0};
        std::atomic<bool> stop{false};
        std::mutex failure_mutex;std::exception_ptr failure;
        reader_count=std::min<std::size_t>(4,jobs.size());
        {
            std::vector<std::jthread> readers;readers.reserve(reader_count);
            for(std::size_t w=0;w<reader_count;++w)readers.emplace_back([&]{
                try{
                    // Separate persistent read-only handle per worker.
                    // The outer Source prevents ordinary write/delete
                    // opens for the whole Windows session.
                    Source reader(path_.c_str(),catalog_.file_bytes);
                    while(!stop.load()){
                        auto i=next.fetch_add(1);if(i>=jobs.size())break;
                        const auto& job=jobs[i];reader.read(job.offset,job.destination,job.length);
                        bytes.fetch_add(job.length);done.fetch_add(1);
                    }
                    reader.check();
                }catch(...){
                    stop.store(true);std::lock_guard<std::mutex> lock(failure_mutex);
                    if(!failure)failure=std::current_exception();
                }
            });
            // jthread destruction joins every reader before the lease
            // can leave, including thread creation/allocation failure.
        }
        if(failure)std::rethrow_exception(failure);
        need(done.load()==jobs.size()&&bytes.load()==catalog_.weight_bytes,"worker read coverage");
        if(restore.valid())restore.get();
        for(const auto& r:spans)r.data->finish_mapped_write();
        read_bytes=bytes.load();read_jobs=done.load();
    });
    report_memo();
    source_->check();
    const double preload_ms=elapsed(start);
    std::cout<<"rax_moe_worker_preload=yes read_workers="<<reader_count<<" read_jobs="<<read_jobs
        <<" source_bytes="<<read_bytes<<" ram_resident_bytes="<<catalog_.weight_bytes
        <<" wall_ms="<<preload_ms<<" experts_per_read="<<(striped?64:8)<<" layer_slabs="<<slabs_.size()<<" physical_traffic_measured=no"<<std::endl;
        read_bytes_=stored_bytes_=read_bytes;preload_ms_=preload_ms;
        ready_bindings_.reserve(catalog_.specs.size()*catalog_.experts());
        for(std::size_t i=0;i<slabs_.size();++i)
            for(unsigned e=0;e<catalog_.specs[i].experts;++e){
                const auto one=catalog_.specs[i].expert_bytes;
                ready_bindings_.push_back({mem::fabric::offset(slabs_[i],e*one),one,false});
            }
        std::cout<<"rax_moe_ram_ready=yes packed_format="<<catalog_.packed_format()<<" ready_bytes="<<read_bytes_
            <<" logical_expert_bindings="<<ready_bindings_.size()
            <<" prepared_projection_plans="<<catalog_.specs.size()
            <<" rct_reencoded=no"<<std::endl;
    }
    void attach_operation_memo(const Catalog& catalog,roots::rax2::persist::Store* store){
        need(!memo_ram_&&!catalog_.operation_memo_bytes&&catalog_.specs.size()==catalog.specs.size()&&
            catalog_.weight_bytes==catalog.weight_bytes,"late operation memo backing geometry");
        catalog_.operation_memo_bytes=catalog.operation_memo_bytes;
        catalog_.operation_memo_slots=catalog.operation_memo_slots;
        if(!catalog_.operation_memo_bytes)return;
        mem::native_cuda_context::scope scope(*context_);
        fabric_.add_device("memo",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.operation_memo_bytes);
        memo_ram_=fabric_.allocate("memo",catalog_.operation_memo_bytes);
        fabric_.with_allocations({{*memo_ram_,catalog_.operation_memo_bytes,true}},[&](const std::vector<mem::fabric::native_span>& spans){
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(spans.front().data);
            need(ram&&ram->context()==context_.get(),"operation memo RAM provider");
            auto* dst=ram->mapped_write(0,catalog_.operation_memo_bytes);
            if(store)store->restore_operations(dst);
            else std::memset(dst,0,mem::host_size(catalog_.operation_memo_bytes));
            ram->finish_mapped_write();
        });
        std::cout<<"rax_operation_memo_ready=yes ram_bytes="<<catalog_.operation_memo_bytes
            <<" slots_per_tensor="<<catalog_.operation_memo_slots<<" pinned=yes model_local=yes"
            <<" restored_in_backing="<<(store?"yes":"no")<<" late_attach=yes"<<std::endl;
    }
    WorkerBacking(const WorkerBacking&)=delete;WorkerBacking& operator=(const WorkerBacking&)=delete;
    std::uint64_t source_bytes()const noexcept{return read_bytes_;}
    double preload_ms()const noexcept{return preload_ms_;}
    std::uint64_t stored_bytes()const noexcept{return stored_bytes_;}
    std::uint64_t compressed_experts()const noexcept{return compressed_experts_;}
    void check()const{source_->check();}
    template<class F> void with_pool(std::uint64_t capacity,F&& run){
        mem::native_cuda_context::scope scope(*context_);
        const auto one=catalog_.pool_slot_bytes();
        need(capacity<=catalog_.weight_bytes&&capacity%one==0,"worker device pool capacity");
        auto bindings=ready_bindings_;
        if(memo_ram_)bindings.push_back({*memo_ram_,catalog_.operation_memo_bytes,true});
        if(capacity){
            auto pool=fabric_.allocate("gpu",capacity);
            try{
                bindings.push_back({pool,capacity,true});
                fabric_.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                    run(*context_,spans,capacity);
                });
            }catch(...){fabric_.release(pool);throw;}
            fabric_.release(pool);
        }else{
            fabric_.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                run(*context_,spans,capacity);
            });
        }
        source_->check();
    }
    void report()const{
        std::cout<<"rax_moe_worker_backing=yes source_bytes="<<read_bytes_
            <<" trial_source_bytes=0 source_leases_retired=yes device_pool_released=yes"<<std::endl;
    }
};
template<class F> static void with_worker_backing(const Catalog& catalog,const std::shared_ptr<Source>& source,
        const char* path,F&& run){
    WorkerBacking backing(catalog,source,path);
    const auto one=catalog.pool_slot_bytes();
    backing.with_pool(catalog.budget/one*one,std::forward<F>(run));
    backing.report();
}
