// Shared retained worker backing. Packed RAM slabs outlive GPU pool
// epochs. A policy resize releases only clean VRAM copies; no source
// reads, no model reload, and no exposed native pointers.
#pragma once
class WorkerBacking {
    const Catalog& catalog_;
    std::shared_ptr<Source> source_;
    std::string path_;
    std::shared_ptr<mem::native_cuda_context> context_;
    mem::fabric fabric_;
    std::vector<mem::address> slabs_;
    std::vector<mem::fabric::native_binding> ready_bindings_;
    std::uint64_t read_bytes_=0;
    double preload_ms_=0;
public:
    WorkerBacking(const Catalog& catalog,const std::shared_ptr<Source>& source,const char* path):
        catalog_(catalog),source_(source),path_(path),context_(std::make_shared<mem::native_cuda_context>()){
        need(catalog_.workers&&catalog_.mapped&&catalog_.warm_ram,"worker backing configuration");
        mem::native_cuda_context::scope scope(*context_);
        fabric_.add_device("ram",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.weight_bytes);
        // This is a logical upper bound; each epoch is separately
        // admitted by policy and actual free VRAM before allocation.
        fabric_.add_device("gpu",std::make_shared<mem::native_cuda_provider>(context_,false),catalog_.weight_bytes);
        const auto one=catalog_.specs.front().expert_bytes;
        const auto start=Clock::now();
        std::vector<mem::fabric::native_binding> fill;
        for(const auto& spec:catalog_.specs){
            need(spec.expert_bytes==one&&spec.weight_bytes==128*one,"worker slab geometry");
            slabs_.push_back(fabric_.allocate("ram",spec.weight_bytes));
            fill.push_back({slabs_.back(),spec.weight_bytes,true});
        }
    struct Job{std::uint64_t offset,length;void* destination;};
    std::uint64_t read_bytes=0;std::size_t read_jobs=0,reader_count=0;
    fabric_.with_allocations(fill,[&](const std::vector<mem::fabric::native_span>& spans){
        std::vector<Job> jobs;
        for(std::size_t i=0;i<spans.size();++i){
            const auto& r=spans[i];const auto& spec=catalog_.specs.at(i);
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
            need(ram&&ram->context()==context_.get()&&!r.offset&&r.length==spec.weight_bytes,"worker RAM slab");
            auto* base=static_cast<std::uint8_t*>(ram->mapped_write(0,r.length));
            // Eight contiguous experts per read job; the stable Source
            // uses bounded 8 MiB internal reads. No disk bandwidth claim.
            for(unsigned e=0;e<spec.experts;e+=8)
                jobs.push_back({spec.offset+e*one,8*one,base+mem::host_size(e*one)});
        }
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
        for(const auto& r:spans)r.data->finish_mapped_write();
        read_bytes=bytes.load();read_jobs=done.load();
    });
    source_->check();
    const double preload_ms=elapsed(start);
    std::cout<<"rax_moe_worker_preload=yes read_workers="<<reader_count<<" read_jobs="<<read_jobs
        <<" source_bytes="<<read_bytes<<" ram_resident_bytes="<<catalog_.weight_bytes
        <<" wall_ms="<<preload_ms<<" layer_slabs="<<slabs_.size()<<" physical_traffic_measured=no"<<std::endl;
        read_bytes_=read_bytes;preload_ms_=preload_ms;
        ready_bindings_.reserve(catalog_.specs.size()*128);
        for(std::size_t i=0;i<slabs_.size();++i)
            for(unsigned e=0;e<catalog_.specs[i].experts;++e)
                ready_bindings_.push_back({mem::fabric::offset(slabs_[i],e*one),one,false});
        std::cout<<"rax_moe_ram_ready=yes packed_format=Q4_K ready_bytes="<<read_bytes_
            <<" logical_expert_bindings="<<ready_bindings_.size()
            <<" prepared_projection_plans="<<catalog_.specs.size()
            <<" rct_reencoded=no"<<std::endl;
    }
    WorkerBacking(const WorkerBacking&)=delete;WorkerBacking& operator=(const WorkerBacking&)=delete;
    std::uint64_t source_bytes()const noexcept{return read_bytes_;}
    double preload_ms()const noexcept{return preload_ms_;}
    void check()const{source_->check();}
    template<class F> void with_pool(std::uint64_t capacity,F&& run){
        mem::native_cuda_context::scope scope(*context_);
        const auto one=catalog_.specs.front().expert_bytes;
        need(capacity<=catalog_.weight_bytes&&capacity%one==0,"worker device pool capacity");
        auto bindings=ready_bindings_;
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
    const auto one=catalog.specs.front().expert_bytes;
    backing.with_pool(catalog.budget/one*one,std::forward<F>(run));
    backing.report();
}
