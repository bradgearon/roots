// Included after Fixture/Scratch definitions in fabric-check.cpp.
// All native addresses below are scoped to the existing fabric lease.
// This is bounded known-sequence replay, not future-router prediction.
struct PipelineStep {
    rt::RoutedPlan plan;
    std::vector<unsigned> first_use;
    std::size_t upload{},download{};
};
static std::vector<PipelineStep> pipeline_plan(const Fixture& a,const Scratch& scratch){
    std::vector<PipelineStep> steps;
    std::set<unsigned> published;
    for(const auto& group:a.groups){
        PipelineStep step;
        need(rt::prepare_routed(step.plan,a.type,a.rows,a.cols,a.experts,
            unsigned(group.size()),1,rt::Route::q8_1_shared),"pipeline plan");
        const auto& p=step.plan;
        need(p.matrix.expert_bytes==a.expert_bytes&&p.input_bytes==scratch.input_bytes&&
            p.workspace_bytes==a.shared.workspace_bytes,"pipeline plan geometry");
        step.upload=p.input_bytes+scratch.table_bytes+p.id_bytes;
        step.download=p.output_bytes+p.status_bytes;
        need(step.upload<=scratch.ingress_bytes&&step.download<=scratch.egress_bytes,"pipeline packet bounds");
        for(unsigned id:group)if(published.insert(id).second)step.first_use.push_back(id);
        steps.push_back(std::move(step));
    }
    return steps;
}
// Each group's input and result host packet stays live through the final
// retirement. Only two device ingress packets are needed. The existing
// ordered compute stream shares one output/status packet and workspace.
struct PipelinePackets {
    struct Events {cudaEvent_t copy_begin=nullptr,copy_end=nullptr,
        compute_begin=nullptr,compute_end=nullptr,done=nullptr;};
    cudaStream_t transfer=nullptr;
    cudaStream_t compute=nullptr; // borrowed; caller owns lifetime
    cudaEvent_t origin=nullptr;
    std::vector<Events> events;
    std::uint8_t* device_in=nullptr,*host_in=nullptr,*host_out=nullptr;
    std::size_t in_stride,out_stride;
    const std::size_t groups;
    static std::size_t stride(std::size_t n){return (n+255)&~std::size_t(255);}
    PipelinePackets(Scratch& s,std::size_t n):compute(s.stream),events(n),
        in_stride(stride(s.ingress_bytes)),out_stride(stride(s.egress_bytes)),groups(n){
        need(n&&n<=32&&(in_stride+out_stride)*n<=64ull*1024*1024,"pipeline staging cap (64 MiB)");
        try{
            ck(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
            ck(cudaEventCreate(&origin));
            for(auto& e:events){
                ck(cudaEventCreate(&e.copy_begin));ck(cudaEventCreate(&e.copy_end));
                ck(cudaEventCreate(&e.compute_begin));ck(cudaEventCreate(&e.compute_end));
                ck(cudaEventCreate(&e.done));
            }
            ck(cudaMalloc(reinterpret_cast<void**>(&device_in),2*in_stride));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_in),groups*in_stride));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_out),groups*out_stride));
        }catch(...){cleanup();throw;}
    }
    // On all paths, including failed submissions, retire work before
    // relinquishing any host staging, device allocation or fabric lease.
    void retire()noexcept{
        if(transfer&&cudaStreamSynchronize(transfer)!=cudaSuccess)std::abort();
        if(compute&&cudaStreamSynchronize(compute)!=cudaSuccess)std::abort();
    }
    void cleanup()noexcept{
        retire();
        for(auto& e:events){
            if(e.copy_begin)(void)cudaEventDestroy(e.copy_begin);
            if(e.copy_end)(void)cudaEventDestroy(e.copy_end);
            if(e.compute_begin)(void)cudaEventDestroy(e.compute_begin);
            if(e.compute_end)(void)cudaEventDestroy(e.compute_end);
            if(e.done)(void)cudaEventDestroy(e.done);
        }
        if(origin)(void)cudaEventDestroy(origin);
        if(device_in)(void)cudaFree(device_in);
        if(host_in)(void)cudaFreeHost(host_in);
        if(host_out)(void)cudaFreeHost(host_out);
        if(transfer)(void)cudaStreamDestroy(transfer);
    }
    ~PipelinePackets(){cleanup();}
    PipelinePackets(const PipelinePackets&)=delete;
    PipelinePackets& operator=(const PipelinePackets&)=delete;
    std::uint8_t* ingress(std::size_t i){return host_in+i*in_stride;}
    std::uint8_t* egress(std::size_t i){return host_out+i*out_stride;}
    std::uint8_t* slot(std::size_t i){return device_in+(i%2)*in_stride;}
};
struct PipelineMetrics {
    bytes weight_bytes=0,weight_copies=0,packet_bytes=0,result_bytes=0,exact_values=0;
    double wall_ms=0,gpu_ms=0,copy_ms=0,compute_ms=0,overlap_ms=0;
};
static PipelineMetrics pipeline_run(const Fixture& a,Scratch& scratch,PipelinePackets& packets,
        const std::vector<PipelineStep>& steps,const std::vector<const void*>& host_regions,
        const std::vector<std::uint8_t*>& device_regions,
        const std::vector<std::vector<float>>& expected,bool overlap){
    PipelineMetrics m;
    const auto begin=clock_type::now();
    try{
        ck(cudaEventRecord(packets.origin,packets.transfer));
        ck(cudaStreamWaitEvent(packets.compute,packets.origin,0));
        for(std::size_t g=0;g<steps.size();++g){
            auto& e=packets.events[g];const auto& step=steps[g];const auto& p=step.plan;
            // Serial control: the next upload waits for the preceding
            // result. Overlap: recycle ingress slot only after its own
            // previous consumer (g-2), never while still being read.
            // Every wait refers to an event already recorded by host.
            if(g>=(overlap?2u:1u)){
                const auto previous=g-(overlap?2u:1u);
                ck(cudaStreamWaitEvent(packets.transfer,packets.events[previous].done,0));
            }
            ck(cudaEventRecord(e.copy_begin,packets.transfer));
            for(unsigned id:step.first_use){
                need(host_regions.at(id)&&device_regions.at(id),"pipeline source/destination binding");
                ck(cudaMemcpyAsync(device_regions[id],host_regions[id],host_size(a.expert_bytes),
                    cudaMemcpyHostToDevice,packets.transfer));
                m.weight_bytes+=a.expert_bytes;++m.weight_copies;
            }
            // The transfer stream is FIFO. An earlier first-use upload
            // is necessarily retired before this group's copy_end.
            auto* d=packets.slot(g);
            ck(cudaMemcpyAsync(d,packets.ingress(g),step.upload,cudaMemcpyHostToDevice,packets.transfer));
            m.packet_bytes+=step.upload;
            ck(cudaEventRecord(e.copy_end,packets.transfer));
            ck(cudaStreamWaitEvent(packets.compute,e.copy_end,0));
            ck(cudaEventRecord(e.compute_begin,packets.compute));
            auto* input=reinterpret_cast<const float*>(d);
            auto* table=reinterpret_cast<const rt::ExpertRegion*>(d+p.input_bytes);
            auto* ids=reinterpret_cast<const std::int32_t*>(d+p.input_bytes+scratch.table_bytes);
            auto* status=reinterpret_cast<std::uint32_t*>(scratch.egress+p.output_bytes);
            ck(rt::submit_routed_indirect(p,table,scratch.table_bytes,input,p.input_bytes,ids,p.id_bytes,
                scratch.output,p.output_bytes,status,p.status_bytes,
                scratch.workspace,a.shared.workspace_bytes,packets.compute));
            ck(cudaEventRecord(e.compute_end,packets.compute));
            // Each published device address table is cleared before
            // the ingress slot can be recycled or the lease released.
            ck(cudaMemsetAsync(d+p.input_bytes,0,scratch.table_bytes,packets.compute));
            ck(cudaMemcpyAsync(packets.egress(g),scratch.egress,step.download,
                cudaMemcpyDeviceToHost,packets.compute));
            m.result_bytes+=step.download;
            ck(cudaEventRecord(e.done,packets.compute));
        }
        packets.retire();m.wall_ms=ms(begin);
        auto stamp=[&](cudaEvent_t event){
            float t=0;ck(cudaEventElapsedTime(&t,packets.origin,event));return double(t);
        };
        struct Interval{double begin,end;};
        std::vector<Interval> copies,computes;
        for(const auto& e:packets.events){
            copies.push_back({stamp(e.copy_begin),stamp(e.copy_end)});
            computes.push_back({stamp(e.compute_begin),stamp(e.compute_end)});
            m.copy_ms+=std::max(0.0,copies.back().end-copies.back().begin);
            m.compute_ms+=std::max(0.0,computes.back().end-computes.back().begin);
        }
        m.gpu_ms=stamp(packets.events.back().done);
        // Both interval lists are ordered on their own stream.
        // Intersection is a GPU timeline measurement, not hardware
        // utilization counters or proof of maximal copy throughput.
        std::size_t i=0,j=0;
        while(i<copies.size()&&j<computes.size()){
            m.overlap_ms+=std::max(0.0,std::min(copies[i].end,computes[j].end)-
                std::max(copies[i].begin,computes[j].begin));
            if(copies[i].end<=computes[j].end)++i;else ++j;
        }
        for(std::size_t g=0;g<steps.size();++g){
            const auto& p=steps[g].plan;auto* r=packets.egress(g);
            std::vector<float> got(p.output_bytes/sizeof(float));
            std::memcpy(got.data(),r,p.output_bytes);
            for(unsigned slot=0;slot<p.slots;++slot){
                std::uint32_t flag=0;
                std::memcpy(&flag,r+p.output_bytes+slot*sizeof(flag),sizeof(flag));
                need(flag==0,"pipeline invalid expert status");
            }
            need(same(got,expected.at(g)),"pipeline exact output mismatch");
            m.exact_values+=got.size();
        }
        return m;
    }catch(...){packets.retire();throw;}
}
template<class Fill> static std::uint64_t run_fabric_pipeline(tiered_residency& cache,
        const std::shared_ptr<native_cuda_context>& ctx,const Fixture& a,Scratch& scratch,
        const std::set<unsigned>& unique,std::vector<float>& input,Fill&& fill_input,
        const std::vector<std::vector<float>>& expected){
    const auto steps=pipeline_plan(a,scratch);
    const bytes payload=a.expert_bytes*unique.size();
    std::vector<unsigned> order(unique.begin(),unique.end());
    std::vector<std::string> keys;for(unsigned id:order)keys.push_back(key(id));
    std::size_t planned_copies=0;for(const auto& s:steps)planned_copies+=s.first_use.size();
    need(planned_copies==unique.size(),"pipeline first-use conservation");
    const auto before=cache.stats().get();
    need(before.ram_bytes==payload&&before.device_bytes==0,"pipeline needs warm RAM and empty device cache");
    PipelineMetrics serial,overlapped;
    cache.use_many(keys,tiered_residency::tier::ram,[&](fabric& f,const std::vector<tiered_residency::region_view>& regions){
        // These are temporary writable promotion destinations, not
        // entries adopted by the tiered cache. All are released after
        // the matched phases. They occupy exactly the same payload
        // budget as the trimmed device cache.
        std::vector<address> dst;dst.reserve(order.size());
        try{
            need(regions.size()==order.size(),"pipeline region count");
            std::vector<fabric::native_binding> bindings;bindings.reserve(2*order.size());
            for(const auto& r:regions){need(r.length==a.expert_bytes,"pipeline RAM extent");bindings.push_back({r.location,r.length,false});}
            for(std::size_t i=0;i<order.size();++i){
                dst.push_back(f.allocate("gpu",a.expert_bytes));
                bindings.push_back({dst.back(),a.expert_bytes,true});
            }
            f.with_allocations(bindings,[&](const std::vector<fabric::native_span>& spans){
                native_cuda_context::scope scope(*ctx);
                PipelinePackets packets(scratch,steps.size());
                std::vector<const void*> hosts(a.experts,nullptr);
                std::vector<std::uint8_t*> gpus(a.experts,nullptr);
                for(std::size_t i=0;i<order.size();++i){
                    const auto& r=spans[i];const auto& w=spans[i+order.size()];
                    auto* ram=dynamic_cast<native_cuda_ram*>(r.data);
                    auto* gpu=dynamic_cast<native_cuda_buffer*>(w.data);
                    need(ram&&gpu&&ram->context()==ctx.get()&&gpu->context()==ctx.get()&&
                        r.length==a.expert_bytes&&w.length==a.expert_bytes,"pipeline provider binding");
                    hosts[order[i]]=ram->mapped_write(r.offset,r.length);
                    gpus[order[i]]=reinterpret_cast<std::uint8_t*>(gpu->native_range(w.offset,w.length));
                }
                // Prepare the same host packets before either timed phase.
                // All addresses are valid only inside this callback.
                for(std::size_t g=0;g<steps.size();++g){
                    const auto& p=steps[g].plan;auto* h=packets.ingress(g);
                    fill_input(unsigned(g));need(input.size()*sizeof(float)==p.input_bytes,"pipeline activation");
                    std::memset(h,0,steps[g].upload);std::memcpy(h,input.data(),p.input_bytes);
                    for(std::size_t slot=0;slot<a.groups[g].size();++slot){
                        const auto id=static_cast<std::int32_t>(a.groups[g][slot]);
                        need(gpus.at(id)!=nullptr,"pipeline address table");
                        const rt::ExpertRegion entry{std::uint64_t(reinterpret_cast<std::uintptr_t>(gpus[id])),a.expert_bytes};
                        std::memcpy(h+p.input_bytes+std::size_t(id)*sizeof(entry),&entry,sizeof(entry));
                        std::memcpy(h+p.input_bytes+scratch.table_bytes+slot*sizeof(id),&id,sizeof(id));
                    }
                }
                // Both phases intentionally re-upload each first-use
                // expert to the SAME allocation; no residency advantage.
                serial=pipeline_run(a,scratch,packets,steps,hosts,gpus,expected,false);
                overlapped=pipeline_run(a,scratch,packets,steps,hosts,gpus,expected,true);
                std::memset(packets.host_in,0,packets.groups*packets.in_stride);
            });
        }catch(...){for(const auto& d:dst)f.release(d);throw;}
        for(const auto& d:dst)f.release(d);
    }).get();
    const auto after=cache.stats().get();
    need(after.source_bytes==before.source_bytes&&after.promoted_bytes==before.promoted_bytes&&
         after.device_bytes==0&&after.ram_bytes==payload,"pipeline cache accounting");
    auto check=[&](const PipelineMetrics& m){
        need(m.weight_bytes==payload&&m.weight_copies==unique.size()&&m.exact_values>0&&m.wall_ms>0,
            "pipeline actual transfer/output conservation");
    };
    check(serial);check(overlapped);
    need(serial.packet_bytes==overlapped.packet_bytes&&serial.result_bytes==overlapped.result_bytes&&
        serial.exact_values==overlapped.exact_values,"pipeline matched work");
    auto print=[&](const char* mode,const PipelineMetrics& m){
        std::cout<<"rax_fabric_pipeline="<<mode<<" groups="<<steps.size()<<" ingress_slots=2"
            <<" source_bytes=0 uploaded_weight_bytes="<<m.weight_bytes<<" weight_copy_calls="<<m.weight_copies
            <<" ingress_payload_bytes="<<m.packet_bytes<<" egress_payload_bytes="<<m.result_bytes
            <<" preparation_launches="<<steps.size()<<" projection_launches="<<steps.size()
            <<" wall_ms="<<m.wall_ms<<" gpu_timeline_ms="<<m.gpu_ms
            <<" copy_interval_ms="<<m.copy_ms<<" compute_interval_ms="<<m.compute_ms
            <<" interval_overlap_ms="<<m.overlap_ms<<" exact_values="<<m.exact_values
            <<" exact=yes\n";
    };
    print("serial",serial);print("overlapped",overlapped);
    std::cout<<"rax_fabric_pipeline_validated=yes speedup="<<serial.wall_ms/overlapped.wall_ms
        <<" overlap_observed="<<(overlapped.overlap_ms>0?"yes":"no")
        <<" matched_payload=yes cache_adoption=no known_sequence=yes live_decoder=no production_enabled=no\n";
    return serial.exact_values+overlapped.exact_values;
}
