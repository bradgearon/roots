// Included within rax_page. Worker reads fill disjoint ranges of
// preallocated fabric-owned layer slabs. No CUDA calls from read workers,
// no raw pointer escapes, no second copy of the model weights.
#pragma once
template<class F> static void with_worker_backing(const Catalog& catalog,const std::shared_ptr<Source>& source,
        const char* path,F&& run){
    need(catalog.workers&&catalog.mapped&&catalog.warm_ram,"worker backing configuration");
    auto context=std::make_shared<mem::native_cuda_context>();
    mem::native_cuda_context::scope scope(*context);
    mem::fabric fabric;
    fabric.add_device("ram",std::make_shared<mem::native_cuda_provider>(context,true),catalog.weight_bytes);
    fabric.add_device("gpu",std::make_shared<mem::native_cuda_provider>(context,false),catalog.budget);
    const auto one=catalog.specs.front().expert_bytes;
    const auto capacity=catalog.budget/one*one;
    need(capacity>=8*one&&capacity<catalog.weight_bytes,"worker device pool capacity");
    const auto start=Clock::now();
    std::vector<mem::address> slabs;
    std::vector<mem::fabric::native_binding> fill;
    for(const auto& spec:catalog.specs){
        need(spec.expert_bytes==one&&spec.weight_bytes==128*one,"worker slab geometry");
        slabs.push_back(fabric.allocate("ram",spec.weight_bytes));
        fill.push_back({slabs.back(),spec.weight_bytes,true});
    }
    struct Job{std::uint64_t offset,length;void* destination;};
    std::uint64_t read_bytes=0;std::size_t read_jobs=0,reader_count=0;
    fabric.with_allocations(fill,[&](const std::vector<mem::fabric::native_span>& spans){
        std::vector<Job> jobs;
        for(std::size_t i=0;i<spans.size();++i){
            const auto& r=spans[i];const auto& spec=catalog.specs.at(i);
            auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
            need(ram&&ram->context()==context.get()&&!r.offset&&r.length==spec.weight_bytes,"worker RAM slab");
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
                    Source reader(path,catalog.file_bytes);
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
        need(done.load()==jobs.size()&&bytes.load()==catalog.weight_bytes,"worker read coverage");
        for(const auto& r:spans)r.data->finish_mapped_write();
        read_bytes=bytes.load();read_jobs=done.load();
    });
    source->check();
    const double preload_ms=elapsed(start);
    std::cout<<"rax_moe_worker_preload=yes read_workers="<<reader_count<<" read_jobs="<<read_jobs
        <<" source_bytes="<<read_bytes<<" ram_resident_bytes="<<catalog.weight_bytes
        <<" wall_ms="<<preload_ms<<" layer_slabs="<<slabs.size()<<" physical_traffic_measured=no"<<std::endl;
    auto pool=fabric.allocate("gpu",capacity);
    std::vector<mem::fabric::native_binding> bindings;
    for(std::size_t i=0;i<slabs.size();++i)
        for(unsigned e=0;e<catalog.specs[i].experts;++e)
            bindings.push_back({mem::fabric::offset(slabs[i],e*one),one,false});
    bindings.push_back({pool,capacity,true});
    fabric.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
        run(*context,spans,capacity);
    });
    source->check();
    fabric.release(pool);
    for(const auto& slab:slabs)fabric.release(slab);
    std::cout<<"rax_moe_worker_backing=yes source_bytes="<<read_bytes
        <<" trial_source_bytes=0 source_leases_retired=yes device_pool_released=yes"<<std::endl;
}
