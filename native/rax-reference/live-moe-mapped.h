// Included inside namespace rax_page after Executor and Cache.
// All RAM and device pool addresses are borrowed under one fabric
// owner lease. The decoder runs inside that callback. No pointer can
// escape; the context and all streams retire before release.
#pragma once
class MappedExecutor final:public Executor {
    const Catalog& catalog_;
    const std::size_t entries_,one_,capacity_,table_bytes_,audit_bytes_;
    std::vector<const void*> hosts_;
    std::vector<unsigned char> resident_,seen_;
    rt::ExpertRegion* host_table_=nullptr,*table_=nullptr;
    std::uint32_t* host_audit_=nullptr,*audit_=nullptr;
    void* scratch_=nullptr;
    std::uint8_t* pool_=nullptr;
    cudaStream_t transfer_=nullptr,compute_=nullptr;
    std::size_t used_=0;
    bool active_=false;
    std::uint64_t token_count_=0,host_slots_=0,gpu_slots_=0,table_upload_bytes_=0;
    std::uint64_t promotion_batches_=0,promotion_bytes_=0,distinct_host_uses_=0;
    double audit_ms_=0,promotion_ms_=0,submit_ms_=0;
    static constexpr std::size_t experts=128,slots=8,packet_words=2*slots;
    void retire()noexcept{
        // The borrowed compute stream is owned by the llama context
        // and may already be destroyed during exception unwinding.
        // The retained primary context is still current in the lease.
        if(cudaDeviceSynchronize()!=cudaSuccess)std::abort();
    }
    void cleanup()noexcept{
        retire();
        if(transfer_)(void)cudaStreamDestroy(transfer_);
        if(scratch_)(void)cudaFree(scratch_);
        if(audit_)(void)cudaFree(audit_);
        if(table_)(void)cudaFree(table_);
        if(host_audit_)(void)cudaFreeHost(host_audit_);
        if(host_table_)(void)cudaFreeHost(host_table_);
    }
    std::size_t layer(const Spec& s)const{
        for(std::size_t i=0;i<catalog_.specs.size();++i)if(&catalog_.specs[i]==&s)return i;
        throw std::runtime_error("mapped layer identity");
    }
    void publish(){
        ck(cudaMemcpyAsync(table_,host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
        table_upload_bytes_+=table_bytes_;
        // No device table mutation while any token executes.
        ck(cudaStreamSynchronize(transfer_));
    }
public:
    Stats stats;
    MappedExecutor(const Catalog& catalog,mem::native_cuda_context& context,
        const std::vector<mem::fabric::native_span>& spans,mem::bytes pool_bytes):
        catalog_(catalog),entries_(catalog.specs.size()*experts),
        one_(mem::host_size(catalog.specs.front().expert_bytes)),capacity_(mem::host_size(pool_bytes)/one_),
        table_bytes_(entries_*sizeof(rt::ExpertRegion)),
        audit_bytes_(catalog.specs.size()*packet_words*sizeof(std::uint32_t)),
        hosts_(entries_,nullptr),resident_(entries_,0),seen_(catalog.specs.size(),0){
        need(entries_&&capacity_>=slots&&capacity_<entries_&&pool_bytes==capacity_*one_&&
            spans.size()==entries_+1,"mapped session geometry");
        CUdevice device=0;int uva=0,can_map=0;
        mem::native_cuda_check(cuCtxGetDevice(&device),"mapped session device");
        mem::native_cuda_check(cuDeviceGetAttribute(&uva,CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,device),"mapped UVA support");
        mem::native_cuda_check(cuDeviceGetAttribute(&can_map,CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,device),"mapped host support");
        need(uva&&can_map,"CUDA device does not support mapped pinned backing");
        const auto& dst=spans.back();auto* gpu=dynamic_cast<mem::native_cuda_buffer*>(dst.data);
        need(gpu&&gpu->context()==&context&&dst.length==pool_bytes,"mapped GPU pool binding");
        pool_=reinterpret_cast<std::uint8_t*>(gpu->native_range(dst.offset,dst.length));
        need(reinterpret_cast<std::uintptr_t>(pool_)%4==0&&one_%4==0,"mapped slot alignment");
        try{
            ck(cudaStreamCreateWithFlags(&transfer_,cudaStreamNonBlocking));
            ck(cudaMalloc(reinterpret_cast<void**>(&table_),table_bytes_));
            ck(cudaMalloc(reinterpret_cast<void**>(&audit_),audit_bytes_));
            ck(cudaMalloc(&scratch_,moe_workspace_cap));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_table_),table_bytes_));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_audit_),audit_bytes_));
            for(std::size_t i=0;i<entries_;++i){
                const auto& r=spans[i];auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
                need(ram&&ram->context()==&context&&!r.offset&&r.length==one_,"mapped RAM binding");
                auto* host=ram->mapped_write(r.offset,r.length);CUdeviceptr alias=0;
                // cuMemAllocHost allocations are directly accessible in
                // UVA contexts. Query the actual device alias instead of
                // assuming a CPU pointer is a valid device address.
                mem::native_cuda_check(cuMemHostGetDevicePointer(&alias,host,0),"map pinned expert device alias");
                need(alias&&alias%4==0&&one_<=UINT64_MAX-alias,"mapped host address extent");
                hosts_[i]=host;host_table_[i]={std::uint64_t(alias),one_};
            }
            publish(); // every entry has a valid immutable RAM fallback
        }catch(...){cleanup();throw;}
        std::cout<<"rax_moe_mapped_session=yes entries="<<entries_<<" gpu_slot_capacity="<<capacity_
            <<" gpu_pool_bytes="<<pool_bytes<<" table_bytes="<<table_bytes_<<" token_audit_bytes="<<audit_bytes_
            <<" all_entries_bound=yes uva=yes can_map_host=yes immutable_backing=yes"<<std::endl;
    }
    ~MappedExecutor()override{cleanup();}
    MappedExecutor(const MappedExecutor&)=delete;MappedExecutor& operator=(const MappedExecutor&)=delete;
    void begin_token()override{
        need(!active_,"previous mapped token not retired");
        active_=true;compute_=nullptr;std::fill(seen_.begin(),seen_.end(),0);
    }
    void execute(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p)override{
        const auto begin=Clock::now();
        const auto i=layer(spec);
        need(active_&&!seen_[i]&&p.slots==slots&&p.matrix.experts==experts&&
             p.matrix.expert_bytes==one_&&p.id_bytes==slots*sizeof(std::int32_t)&&
             p.status_bytes==slots*sizeof(std::uint32_t),"mapped routed geometry");
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        need(stream&&(!compute_||compute_==stream),"mapped token must use one ordered CUDA stream");
        cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(stream,&capture));
        need(capture==cudaStreamCaptureStatusNone,"mapped stream capture unsupported");
        if(!compute_){
            CUcontext actual=nullptr,owner=nullptr;
            mem::native_cuda_check(cuCtxGetCurrent(&actual),"mapped current context");
            mem::native_cuda_check(cuStreamGetCtx(reinterpret_cast<CUstream>(stream),&owner),"mapped stream context");
            need(actual&&actual==owner,"mapped stream context mismatch");
            compute_=stream;
        }
        // Preserve original IDs before allocator reuse, on the same
        // ordered stream. They never travel through the CPU here.
        auto* packet=audit_+i*packet_words;
        ck(cudaMemcpyAsync(packet+slots,t->src[2]->data,p.id_bytes,cudaMemcpyDeviceToDevice,stream));
        ck(rt::submit_routed_indirect(p,table_+i*experts,experts*sizeof(rt::ExpertRegion),
            static_cast<const float*>(t->src[1]->data),p.input_bytes,
            static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
            packet,p.status_bytes,scratch_,moe_workspace_cap,stream));
        seen_[i]=1;++stats.nodes;stats.slots+=slots;++stats.by_tensor[spec.name];
        submit_ms_+=elapsed(begin);
        // Deliberately no host synchronization, table update or
        // fabric lookup at this graph boundary. All selected IDs have
        // a valid mapped host or device entry.
    }
    void finish_token()override{
        need(active_&&compute_&&std::all_of(seen_.begin(),seen_.end(),[](unsigned char v){return v==1;}),
            "mapped token coverage");
        const auto begin=Clock::now();
        // Called only after llama_synchronize on the owning context.
        // One contiguous status/ID read for the entire token.
        ck(cudaMemcpyAsync(host_audit_,audit_,audit_bytes_,cudaMemcpyDeviceToHost,compute_));
        ck(cudaStreamSynchronize(compute_));
        std::vector<std::size_t> missing;missing.reserve(catalog_.specs.size()*slots);
        for(std::size_t i=0;i<catalog_.specs.size();++i){
            const auto* packet=host_audit_+i*packet_words;
            for(std::size_t j=0;j<slots;++j){
                need(packet[j]==0&&packet[slots+j]<experts,"mapped routed ID/status");
                const auto index=i*experts+packet[slots+j];
                if(resident_[index])++gpu_slots_;
                else{
                    ++host_slots_;
                    if(std::find(missing.begin(),missing.end(),index)==missing.end())missing.push_back(index);
                }
            }
        }
        stats.id_read_bytes+=catalog_.specs.size()*slots*sizeof(std::int32_t);
        stats.status_read_bytes+=catalog_.specs.size()*slots*sizeof(std::uint32_t);
        distinct_host_uses_+=missing.size();audit_ms_+=elapsed(begin);
        // Append-only admission, based on actual past selections.
        // A full pool is not a failure: remaining experts retain their
        // immutable mapped RAM entries. Never overwrite a used slot.
        const auto pbegin=Clock::now();std::size_t admitted=0;
        for(auto index:missing){
            if(used_==capacity_)break;
            need(!resident_[index]&&hosts_[index],"mapped promotion identity");
            auto* dst=pool_+used_*one_;
            ck(cudaMemcpyAsync(dst,hosts_[index],one_,cudaMemcpyHostToDevice,transfer_));
            host_table_[index]={std::uint64_t(reinterpret_cast<std::uintptr_t>(dst)),one_};
            resident_[index]=1;++used_;++admitted;
            promotion_bytes_+=one_;
        }
        if(admitted){publish();++promotion_batches_;promotion_ms_+=elapsed(pbegin);}
        ++token_count_;active_=false;compute_=nullptr;
    }
    void report(){
        need(!active_&&token_count_&&stats.nodes==token_count_*catalog_.specs.size()&&
             stats.slots==stats.nodes*slots&&stats.slots==host_slots_+gpu_slots_&&
             promotion_bytes_==used_*one_&&used_<=capacity_&&
             used_==std::count(resident_.begin(),resident_.end(),static_cast<unsigned char>(1)),
             "mapped session byte/count conservation");
        for(const auto& spec:catalog_.specs)
            need(stats.by_tensor.at(spec.name)==token_count_,"mapped tensor coverage");
        std::cout<<"rax_moe_mapped_cache=yes native_nodes="<<stats.nodes<<" tokens="<<token_count_
            <<" selected_slots="<<stats.slots<<" gpu_slots="<<gpu_slots_<<" mapped_host_slots="<<host_slots_
            <<" logical_mapped_selected_bytes="<<host_slots_*one_<<" unique_host_requests_per_token_sum="<<distinct_host_uses_
            <<" promoted_experts="<<used_<<" gpu_evictions=0 gpu_pool_bytes="<<capacity_*one_
            <<" gpu_populated_bytes="<<used_*one_<<" gpu_budget_bytes="<<catalog_.budget
            <<" original_omitted_bytes="<<catalog_.weight_bytes
            <<" bounded_payload_saving_bytes="<<catalog_.weight_bytes-capacity_*one_
            <<" uploaded_weight_bytes="<<promotion_bytes_<<" promotion_batches="<<promotion_batches_
            <<" metadata_upload_bytes="<<table_upload_bytes_<<" id_read_bytes="<<stats.id_read_bytes
            <<" status_read_bytes="<<stats.status_read_bytes<<" audit_reads="<<token_count_
            <<" adapter_projection_host_waits=0 token_boundary_audit_ms="<<audit_ms_
            <<" token_boundary_promotion_ms="<<promotion_ms_<<" dispatch_submit_ms="<<submit_ms_
            <<" device_id_capture=yes no_future_ids=yes physical_traffic_measured=no"<<std::endl;
    }
};
