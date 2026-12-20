// Included inside namespace rax_page after Executor and Cache.
// All RAM and device pool addresses are borrowed under one fabric
// owner lease. The decoder runs inside that callback. No pointer can
// escape; the context and all streams retire before release.
#pragma once
class MappedExecutor final:public Executor {
    const Catalog& catalog_;
    roots::rax2::ready::Groups* ready_=nullptr;
    std::vector<std::size_t> refill_order_;
    std::uint64_t ready_prefetch_bytes_=0;
    bool ready_retired_=false;
    const std::size_t experts,slots,packet_words;
    const std::size_t entries_,one_,table_bytes_,audit_bytes_;
    std::size_t capacity_=0;
    std::vector<const void*> hosts_;
    // resident_ describes the ACTIVE published table only. requested_
    // also includes pending DMA and queued admissions. Never change
    // resident_ or active_table_ while a decoder token is executing.
    std::vector<unsigned char> resident_,seen_,requested_;
    // Event ordinals remain valid across vector growth and never escape a token.
    std::vector<std::size_t> cognition_events_;
    std::vector<std::uint64_t> demand_,heat_,request_demand_;
    std::vector<rt::ExpertRegion> ram_table_;
    roots::rax2::backfill::Slots slots_ledger_;
    bool request_active_=false,rebalance_due_=false,profile_refresh_due_=true;
    unsigned profile_checkpoint_tokens_=0;
    std::uint64_t operation_stores_=0,operation_admission_rejections_=0;
    std::uint64_t prefill_operation_hits_=0,prefill_operation_lookups_=0;
    bool memo_prefill_=false;
    unsigned cold_decode_tokens_=0;
    std::uint64_t token_memo_hits_before_=0;
     bool token_operation_memo_=false,qualification_memo_=true,prepared_reuse_enabled_=false;
    const ggml_tensor* prepared_input_=nullptr;
    const void* prepared_data_=nullptr;
    rt::Plan prepared_plan_{};
    std::string_view prepared_block_;
    std::uint64_t prepared_reuses_=0;
    struct PartialBank {
        rt::RoutedPartialMemo view{};
        cudaEvent_t begin=nullptr,end=nullptr;
        double baseline=0,candidate=0;
        std::size_t baseline_calls=0,candidate_calls=0;
        bool admitted=false,last_miss=false;
    };
    std::vector<PartialBank> partial_banks_;
    unsigned partial_trial_=0; // 1 ordinary, 2 hierarchical
    std::uint64_t partial_bytes_=0,partial_calls_=0;
    void release_partial(PartialBank& bank)noexcept{
        if(bank.begin)(void)cudaEventDestroy(bank.begin);
        if(bank.end)(void)cudaEventDestroy(bank.end);
        if(bank.view.data)(void)cudaFree(bank.view.data);
        bank={};
    }
    std::uint64_t memo_bypassed_nodes_=0,imported_operations_=0;
    roots::rax2::backfill::TemporalRoutes temporal_;
    std::vector<std::uint64_t> normalized_heat_;
    unsigned worker_epoch_tokens_=0;
     // Online workers learn only from retired, actually executed routes.
    // Bound swaps per request and never wait for a pending weight copy.
    std::vector<std::uint64_t> recent_;
    std::vector<unsigned char> protected_slots_;
    std::uint64_t recent_gpu_=0,recent_host_=0,async_demotions_=0,demotion_waits_=0;
    unsigned worker_tokens_=0,worker_swaps_=0;
    std::uint64_t worker_batches_=0,worker_replacements_=0;
    static constexpr unsigned worker_interval_=16,worker_batch_=16;
    unsigned worker_request_cap()const noexcept{
        return unsigned(std::max<std::size_t>(64,std::min<std::size_t>(512,capacity_/8)));
    }
    static constexpr std::size_t worker_dma_batch_=32;
    std::uint64_t evictions_=0,rebalance_batches_=0;
    double rebalance_ms_=0;
    std::vector<std::size_t> queued_,pending_;
    rt::ExpertRegion* host_table_=nullptr,*demotion_staging_=nullptr;
    cudaEvent_t demotion_ready_=nullptr;
    bool demotion_pending_=false;
    rt::ExpertRegion* tables_[2]{};
    unsigned active_table_=0,pending_table_=1;
    cudaEvent_t copy_begin_=nullptr,copy_ready_=nullptr,lane_ready_=nullptr;
    cudaStream_t lane_=nullptr;
    std::uint64_t lane_bytes_=0,backfill_batches_=0;
    std::uint32_t* host_audit_=nullptr,*audit_=nullptr;
    std::uint32_t* batch_audit_=nullptr,*batch_host_audit_=nullptr;
    unsigned batch_capacity_=0,batch_width_=1;
    std::uint32_t* promotion_error_=nullptr,*host_promotion_error_=nullptr;
    rt::ExpertRegion* materialized_table_=nullptr;
    void* materialized_weights_=nullptr;
    std::size_t compact_entries_=0;
    std::uint32_t* operation_records_=nullptr,*operation_scores_=nullptr,*operation_fingerprints_=nullptr;
    std::uint8_t* operation_host_=nullptr;
    roots::rax2::persist::Store* persistent_=nullptr,*routing_persistent_=nullptr;
    std::set<std::size_t> dirty_records_;
<<<<<<< HEAD
    std::vector<unsigned char> restored_record_slots_,operation_persisted_;
    bool audit_queued_=false;
    unsigned batch_count_=1,batch_slice_=0;
=======
    // Track admission provenance for both disk-restored and live records.
    std::vector<unsigned char> restored_record_slots_;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
    std::vector<std::uint64_t> operation_slot_turn_;
    std::uint64_t operation_turn_=0,live_operation_records_=0,prior_turn_hits_=0,new_operation_slots_=0,operation_overwrites_=0;
    std::uint64_t restored_operation_hits_=0,restored_operation_overwrites_=0;
    unsigned operation_checkpoint_tokens_=0;
    using RestoreBlock=roots::rax2::persist::IndexedArchive::OperationBlock;
    std::future<RestoreBlock> restore_job_;
    std::uint64_t restore_next_=0,restore_conflicts_=0;
    bool restore_active_=false;
    void launch_restore_block(){
        const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
        const auto first=restore_next_;
        const auto count=std::max<std::size_t>(1,(8ull<<20)/stride);
        auto* store=persistent_;
        restore_job_=std::async(std::launch::async,[store,first,count]{
            return store->read_operation_block(first,count);
        });
    }
    std::vector<unsigned char> predicted_,prefetch_intent_;
    std::uint64_t predicted_promotions_=0,predicted_useful_=0,predicted_late_=0;
    std::size_t operation_layer_bytes_=0;
    std::uint64_t operation_hits_=0,operation_lookups_=0,memo_slots_=0;
    std::uint64_t rcp_promotion_bytes_=0,rcp_materialized_slots_=0,ram_stored_bytes_=0;
    void* scratch_=nullptr;
    std::uint8_t* pool_=nullptr;
    struct Segment{std::uint8_t* base;std::size_t first,count;};
    std::vector<Segment> segments_;
    std::uint64_t resize_count_=0,resize_retired_=0,resize_preserved_=0;
    static constexpr std::size_t segment_slots_=64;
    std::uint8_t* slot_address(std::size_t slot)const{
        need(slot<capacity_,"pool slot extent");
        if(!catalog_.elastic)return pool_+slot*one_;
        // Segments are in ascending contiguous slot order. Avoid a
        // linear search through hundreds of allocations per promotion.
        const auto it=std::upper_bound(segments_.begin(),segments_.end(),slot,
            [](std::size_t i,const Segment& s){return i<s.first;});
        if(it!=segments_.begin()){
            const auto& s=*(it-1);
            if(slot-s.first<s.count)return s.base+(slot-s.first)*one_;
        }
        throw std::runtime_error("elastic slot not allocated");
    }
    void free_segments()noexcept{
        for(const auto& s:segments_)if(cudaFree(s.base)!=cudaSuccess)std::abort();
        segments_.clear();
    }
    // Called under the long-lived Fabric RAM lease, in its retained
    // native CUDA context. Only the executor owns these raw allocations.
    // No re-entry into the locked fabric; no addresses escape the session.
    void grow_segments(std::size_t target){
        need(catalog_.elastic&&target<=entries_&&target>=capacity_,"elastic grow bounds");
        while(capacity_<target){
            const auto count=std::min(segment_slots_,target-capacity_);
            void* ptr=nullptr;
            const auto status=cudaMalloc(&ptr,count*one_);
            if(status==cudaErrorMemoryAllocation){
                (void)cudaGetLastError();
                std::cout<<"rax_elastic_allocation_pressure=yes requested_slots="<<target
                    <<" admitted_slots="<<capacity_<<std::endl;break;
            }
            ck(status);
            segments_.push_back({static_cast<std::uint8_t*>(ptr),capacity_,count});
            capacity_+=count;
        }
        slots_ledger_.resize(capacity_);
    }
    cudaStream_t transfer_=nullptr,compute_=nullptr;
    std::size_t used_=0;
    bool active_=false;
    std::uint64_t token_count_=0,host_slots_=0,gpu_slots_=0,table_upload_bytes_=0;
    std::uint64_t promotion_batches_=0,promotion_bytes_=0,promoted_count_=0,distinct_host_uses_=0,host_selected_bytes_=0;
    std::uint64_t published_batches_=0,tokens_pending_at_entry_=0,pending_at_finish_=0;
    double audit_ms_=0,promotion_ms_=0,submit_ms_=0,promotion_event_ms_=0,final_drain_ms_=0;
    void retire()noexcept{
        // The borrowed compute stream is owned by the llama context
        // and may already be destroyed during exception unwinding.
        // The retained primary context is still current in the lease.
        const auto status=cudaDeviceSynchronize();
        if(status!=cudaSuccess){
            std::fprintf(stderr,"rax_moe_retirement_failed cuda_error=%d name=%s detail=%s\n",
                int(status),cudaGetErrorName(status),cudaGetErrorString(status));
            std::fflush(stderr);
            std::abort(); // never release leased memory with unknown retirement
        }
    }
    void cleanup()noexcept{
        retire();
        free_segments();
        for(auto& bank:partial_banks_)release_partial(bank);
        if(copy_begin_)(void)cudaEventDestroy(copy_begin_);
        if(copy_ready_)(void)cudaEventDestroy(copy_ready_);
        if(lane_ready_)(void)cudaEventDestroy(lane_ready_);
        if(demotion_ready_)(void)cudaEventDestroy(demotion_ready_);
        if(lane_)(void)cudaStreamDestroy(lane_);
        if(transfer_)(void)cudaStreamDestroy(transfer_);
        if(scratch_)(void)cudaFree(scratch_);
        if(operation_scores_)(void)cudaFree(operation_scores_);
        if(audit_)(void)cudaFree(audit_);
        if(batch_audit_)(void)cudaFree(batch_audit_);
        if(batch_host_audit_)(void)cudaFreeHost(batch_host_audit_);
        if(promotion_error_)(void)cudaFree(promotion_error_);
        if(host_promotion_error_)(void)cudaFreeHost(host_promotion_error_);
        if(materialized_table_)(void)cudaFree(materialized_table_);
        if(materialized_weights_)(void)cudaFree(materialized_weights_);
        for(auto* table:tables_)if(table)(void)cudaFree(table);
        if(host_audit_)(void)cudaFreeHost(host_audit_);
        if(host_table_)(void)cudaFreeHost(host_table_);
        if(demotion_staging_)(void)cudaFreeHost(demotion_staging_);
    }
    std::size_t layer(const Spec& s)const{
        for(std::size_t i=0;i<catalog_.specs.size();++i)if(&catalog_.specs[i]==&s)return i;
        throw std::runtime_error("mapped layer identity");
    }
    void publish_initial(){
        ck(cudaMemcpyAsync(tables_[active_table_],host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
        table_upload_bytes_+=table_bytes_;
        ck(cudaStreamSynchronize(transfer_));
    }
    // The event is recorded AFTER all weight copies and the inactive
    // table upload, on the same stream. Query success is the only
    // nonblocking publication condition. It also retires host_table_
    // staging. Both device tables and all mapped RAM outlive the lease.
    bool publish_pending(bool wait){
        need(!active_,"mapped table publication during token");
        if(pending_.empty())return true;
        if(wait)ck(cudaEventSynchronize(copy_ready_));
        else{
            auto status=cudaEventQuery(copy_ready_);
            if(status==cudaErrorNotReady)return false;
            ck(status);
        }
        if(promotion_error_)need(*host_promotion_error_==0,"compressed promotion failed validation");
        float duration=0;ck(cudaEventElapsedTime(&duration,copy_begin_,copy_ready_));
        promotion_event_ms_+=duration;
        need(active_table_!=pending_table_,"mapped inactive table identity");
        for(auto index:pending_){
            need(!resident_[index]&&requested_[index]&&slots_ledger_.slot(index)<capacity_,"mapped publication identity");
            resident_[index]=1;
        }
        active_table_=pending_table_;pending_.clear();demotion_pending_=false;++published_batches_;
        return true;
    }
    void enqueue(std::size_t index){
        if(requested_[index]||used_+queued_.size()==capacity_)return;
        need(used_+queued_.size()<capacity_&&!resident_[index]&&hosts_[index],"mapped queued admission");
        requested_[index]=1;queued_.push_back(index);
    }
    void submit_queued(bool profile_boundary=false){
        need(!active_&&(!profile_boundary||!request_active_),"mapped promotion submission during token");
        if(!pending_.empty()||queued_.empty())return;
        // Both previous compute and previous DMA have retired for the
        // inactive table. Never overwrite an occupied expert slot.
        if(catalog_.workers&&!profile_boundary)std::stable_sort(queued_.begin(),queued_.end(),[&](auto a,auto b){
            if(request_active_&&catalog_.elastic_workers&&recent_[a]!=recent_[b])return recent_[a]>recent_[b];
            return demand_[a]>demand_[b];
        });
        if(catalog_.elastic_workers&&!profile_boundary&&queued_.size()>worker_dma_batch_){
            // Publish smaller batches so the next tokens can access
            // completed promotions instead of waiting for a large upload.
            pending_.assign(queued_.begin(),queued_.begin()+worker_dma_batch_);
            queued_.erase(queued_.begin(),queued_.begin()+worker_dma_batch_);
        }else pending_.swap(queued_);
        pending_table_=1-active_table_;
        if(catalog_.workers)++backfill_batches_;
        if(promotion_error_)ck(cudaMemsetAsync(promotion_error_,0,4,transfer_));
        ck(cudaEventRecord(copy_begin_,transfer_));
        if(lane_)ck(cudaStreamWaitEvent(lane_,copy_begin_,0));
        std::size_t ordinal=0;
        for(auto index:pending_){
            need(used_<capacity_&&!resident_[index]&&requested_[index]&&hosts_[index],"mapped promotion identity");
            const auto slot=slots_ledger_.claim(index);
            need(slot<capacity_,"mapped slot extent");
            auto* dst=slot_address(slot);
            auto stream=lane_&&(ordinal++%2)?lane_:transfer_;
            const auto bytes=catalog_.specs[index/experts].expert_bytes;
            if(ram_table_[index].length<bytes){
                need(promotion_error_!=nullptr,"compressed promotion state");
                ck(rt::expand_ready_rcp1(ram_table_[index],dst,bytes,promotion_error_,stream));
                rcp_promotion_bytes_+=ram_table_[index].length;
            }else ck(cudaMemcpyAsync(dst,hosts_[index],bytes,cudaMemcpyHostToDevice,stream));
            if(stream==lane_)lane_bytes_+=bytes;
            host_table_[index]={std::uint64_t(reinterpret_cast<std::uintptr_t>(dst)),bytes};
            ++used_;++promoted_count_;promotion_bytes_+=bytes;
            if(prefetch_intent_[index]){ready_prefetch_bytes_+=bytes;prefetch_intent_[index]=0;}
        }
        if(lane_){ck(cudaEventRecord(lane_ready_,lane_));ck(cudaStreamWaitEvent(transfer_,lane_ready_,0));}
        ck(cudaMemcpyAsync(tables_[pending_table_],host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
        table_upload_bytes_+=table_bytes_;
        if(promotion_error_)ck(cudaMemcpyAsync(host_promotion_error_,promotion_error_,4,cudaMemcpyDeviceToHost,transfer_));
        ck(cudaEventRecord(copy_ready_,transfer_));++promotion_batches_;
        // The legacy mapped route is the matched synchronous control.
        if(!catalog_.async_promotions)(void)publish_pending(true);
    }
    void service_promotions(bool entry){
        const auto start=Clock::now();
        (void)publish_pending(false);
        submit_queued();
        // At entry the following token can run using the old immutable
        // table while this transfer remains unretired. This is a
        // pending-batch observation, not a hardware overlap counter.
        if(!pending_.empty()){
            if(entry)++tokens_pending_at_entry_;
            else ++pending_at_finish_;
        }
        promotion_ms_+=elapsed(start);
    }
public:
    Stats stats;
    MappedExecutor(const Catalog& catalog,mem::native_cuda_context& context,
        const std::vector<mem::fabric::native_span>& spans,mem::bytes pool_bytes,roots::rax2::ready::Groups* ready=nullptr,
        roots::rax2::persist::Store* persistent=nullptr,roots::rax2::persist::Store* routing=nullptr,
        bool initial_archive_restore=false):
        catalog_(catalog),ready_(ready),experts(catalog.experts()),slots(catalog.active_experts()),packet_words(2*slots+3),
         entries_(catalog.specs.size()*experts),
        one_(mem::host_size(catalog.pool_slot_bytes())),
        table_bytes_(entries_*sizeof(rt::ExpertRegion)),
        audit_bytes_(catalog.specs.size()*packet_words*sizeof(std::uint32_t)),
        capacity_(catalog.elastic?0:mem::host_size(pool_bytes)/one_),
        hosts_(entries_,nullptr),resident_(entries_,0),seen_(catalog.specs.size(),0),requested_(entries_,0),demand_(entries_,0),
        heat_(entries_,0),request_demand_(entries_,0),ram_table_(entries_),slots_ledger_(entries_,capacity_),temporal_(entries_),recent_(entries_,0),protected_slots_(entries_,0),persistent_(persistent),routing_persistent_(routing?routing:persistent),predicted_(entries_,0),prefetch_intent_(entries_,0){
        queued_.reserve(entries_);pending_.reserve(entries_);
         need(bool(ready_)==catalog_.ready_memo,"ready group ownership");
        if(ready_){
            need(ready_->heat().size()==entries_,"ready group catalog identity");
            heat_=ready_->heat();refill_order_=ready_->refill_order(capacity_);
        }
        need(entries_&&pool_bytes%one_==0&&pool_bytes/one_<=entries_&&
            spans.size()==entries_+(catalog_.operation_memo_bytes?1:0)+(!catalog_.elastic&&capacity_?1:0),"mapped session geometry");
        if(catalog_.elastic)segments_.reserve(entries_);
        CUdevice device=0;int uva=0,can_map=0;
        mem::native_cuda_check(cuCtxGetDevice(&device),"mapped session device");
        mem::native_cuda_check(cuDeviceGetAttribute(&uva,CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,device),"mapped UVA support");
        mem::native_cuda_check(cuDeviceGetAttribute(&can_map,CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,device),"mapped host support");
        need(uva&&can_map,"CUDA device does not support mapped pinned backing");
        if(capacity_){
            const auto& dst=spans.back();auto* gpu=dynamic_cast<mem::native_cuda_buffer*>(dst.data);
            need(gpu&&gpu->context()==&context&&dst.length==pool_bytes,"mapped GPU pool binding");
            pool_=reinterpret_cast<std::uint8_t*>(gpu->native_range(dst.offset,dst.length));
            need(reinterpret_cast<std::uintptr_t>(pool_)%4==0&&one_%4==0,"mapped slot alignment");
        }
        try{
            ck(cudaStreamCreateWithFlags(&transfer_,cudaStreamNonBlocking));
            ck(cudaEventCreate(&copy_begin_));ck(cudaEventCreate(&copy_ready_));
            if(catalog_.workers){ck(cudaStreamCreateWithFlags(&lane_,cudaStreamNonBlocking));ck(cudaEventCreateWithFlags(&lane_ready_,cudaEventDisableTiming));}
            for(auto& table:tables_)ck(cudaMalloc(reinterpret_cast<void**>(&table),table_bytes_));
            ck(cudaMalloc(reinterpret_cast<void**>(&audit_),audit_bytes_*catalog_.routed_prefill_width));
            ck(cudaMalloc(&scratch_,catalog_.workspace_bytes()));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_table_),table_bytes_));
            if(catalog_.elastic_workers){
                ck(cudaMallocHost(reinterpret_cast<void**>(&demotion_staging_),table_bytes_));
                ck(cudaEventCreateWithFlags(&demotion_ready_,cudaEventDisableTiming));
            }
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_audit_),audit_bytes_*catalog_.routed_prefill_width));
            for(std::size_t i=0;i<entries_;++i){
                const auto& r=spans[i];auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
                const auto bytes=catalog_.specs[i/experts].expert_bytes;
                need(ram&&ram->context()==&context&&r.length&&r.length%4==0&&r.length<=bytes&&
                    (catalog_.compact||r.length==bytes),"mapped RAM binding");
                auto* host=ram->mapped_write(r.offset,r.length);CUdeviceptr alias=0;
                // cuMemAllocHost allocations are directly accessible in
                // UVA contexts. Query the actual device alias instead of
                // assuming a CPU pointer is a valid device address.
                mem::native_cuda_check(cuMemHostGetDevicePointer(&alias,ram->mapped_write(0,1),0),"map pinned expert device alias");
                need(alias&&r.offset<=UINT64_MAX-alias,"mapped host offset");alias+=r.offset;
                need(alias%4==0&&r.length<=UINT64_MAX-alias,"mapped host address extent");
                hosts_[i]=host;ram_table_[i]={std::uint64_t(alias),r.length};host_table_[i]=ram_table_[i];
                ram_stored_bytes_+=r.length;compact_entries_+=r.length<bytes;
            }
            if(catalog_.operation_memo_bytes){
                const auto& r=spans[entries_];auto* ram=dynamic_cast<mem::native_cuda_ram*>(r.data);
                need(ram&&ram->context()==&context&&r.length==catalog_.operation_memo_bytes&&!r.offset&&
                    catalog_.operation_memo_slots,"operation memo owner");
                CUdeviceptr alias=0;
                mem::native_cuda_check(cuMemHostGetDevicePointer(&alias,ram->mapped_write(0,1),0),"map operation memo");
                need(alias&&alias%4==0&&r.length<=UINT64_MAX-alias,"operation memo alias");
                operation_records_=reinterpret_cast<std::uint32_t*>(alias);
                operation_host_=static_cast<std::uint8_t*>(ram->mapped_write(0,r.length));
                operation_layer_bytes_=mem::host_size(r.length)/catalog_.specs.size();
                const auto stride=catalog_.memo_record_words();
                need(operation_layer_bytes_==stride*4*catalog_.operation_memo_slots&&
                    operation_layer_bytes_*catalog_.specs.size()==r.length,"operation memo geometry");
                const auto score_bytes=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots)*4;
                const auto score_result=cudaMalloc(reinterpret_cast<void**>(&operation_scores_),score_bytes*2);
                if(score_result==cudaErrorMemoryAllocation){
                    (void)cudaGetLastError();operation_scores_=nullptr;
                    throw std::runtime_error("cannot allocate small operation memo retention sidecar");
                }else{
                    ck(score_result);
                    operation_fingerprints_=operation_scores_+score_bytes/4;
                    // The RAM slab belongs to WorkerBacking, not this GPU
                    // pool epoch. A new directory must index its retained
                    // records before any token executes, including after
                    // a resize which does not repeat model qualification.
                    seed_restored_priorities(initial_archive_restore?"restore":"pool_bind");
                    std::cout<<"rax_operation_retention=observed_execution decode_admission=every_token disk_admission=all_retained_records full_table_policy=adaptive_cold_replacement protect_observed_and_reused=yes grow_owner=on_next_startup overflow_ways=32 directory=gpu_local bytes="<<score_bytes*2<<std::endl;
                }
            }
            if(compact_entries_){
                ck(cudaMalloc(reinterpret_cast<void**>(&promotion_error_),4));
                ck(cudaMallocHost(reinterpret_cast<void**>(&host_promotion_error_),4));
                ck(cudaMalloc(reinterpret_cast<void**>(&materialized_table_),experts*sizeof(rt::ExpertRegion)));
                ck(cudaMalloc(&materialized_weights_,slots*one_));
            }
            publish_initial(); // every entry has a valid immutable RAM fallback
            if(catalog_.elastic){grow_segments(mem::host_size(pool_bytes)/one_);if(ready_)refill_order_=ready_->refill_order(capacity_);}
        }catch(...){cleanup();throw;}
        std::cout<<"rax_moe_mapped_session=yes entries="<<entries_<<" gpu_slot_capacity="<<capacity_
            <<" gpu_pool_bytes="<<capacity_*one_<<" table_bytes="<<table_bytes_<<" token_audit_bytes="<<audit_bytes_
            <<" all_entries_bound=yes uva=yes can_map_host=yes immutable_backing=yes"
            <<" table_buffers=2 async_promotions="<<(catalog_.async_promotions?"yes":"no")
            <<" adaptive_backfill="<<(catalog_.adaptive_backfill?"yes":"no")
            <<" ready_group_memo="<<(ready_?"yes":"no")<<" ready_refill_candidates="<<refill_order_.size()
            <<" elastic_pool="<<(catalog_.elastic?"yes":"no")<<" pool_segments="<<segments_.size()
            <<" compact_experts="<<compact_entries_<<" ram_stored_bytes="<<ram_stored_bytes_<<std::endl;
    }
    ~MappedExecutor()override{
        // A staging worker owns no GPU addresses. Join it before the
        // archive or executor lease can disappear, even on exceptions.
        if(restore_job_.valid())restore_job_.wait();
        cleanup();
    }
    MappedExecutor(const MappedExecutor&)=delete;MappedExecutor& operator=(const MappedExecutor&)=delete;
    void memo_prefill(bool value)override{memo_prefill_=value;}
    void begin_token()override{begin_batch(1);}
    void begin_batch(unsigned count)override{
        need(count&&count<=catalog_.routed_prefill_width,"mapped audit batch extent");
        need(count==1||(!partial_trial_&&!roots::rax2::cognition::active&&!roots::rax2::cognition::bridges::capture_enabled()),"mapped batch diagnostic scope");
        need(!active_,"previous mapped token not retired");
<<<<<<< HEAD
        batch_count_=count;batch_slice_=0;
=======
        poll_operation_restore();
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        service_promotions(true);
        active_=true;compute_=nullptr;audit_queued_=false;std::fill(seen_.begin(),seen_.end(),0);
        prepared_input_=nullptr;prepared_data_=nullptr;prepared_block_={};
        // Exact memo participates in every real routed projection.
        // Only qualification can deliberately select the independent
        // uncached path. No miss streak or token window disables reuse.
        token_operation_memo_=roots::rax2::operation_memo::use_exact_memo(
            operation_records_!=nullptr,request_active_,qualification_memo_);
        token_memo_hits_before_=operation_hits_;
        if(roots::rax2::cognition::active)cognition_events_.assign(catalog_.specs.size(),SIZE_MAX);
    }
    void select_batch_slice(unsigned index)override{
        need(active_&&index<batch_count_,"mapped batch slice extent");batch_slice_=index;
    }
    void execute(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p)override{
        const auto begin=Clock::now();
        const auto i=layer(spec);
        need(active_&&seen_[i]==batch_slice_&&p.slots==slots&&p.matrix.experts==experts&&
             p.matrix.expert_bytes==spec.expert_bytes&&p.matrix.expert_bytes<=one_&&p.id_bytes==slots*sizeof(std::int32_t)&&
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
            // Only the metadata handoff gates compute. Weight DMA
            // continues on both nonblocking lanes after that event.
            if(demotion_pending_){
                ck(cudaStreamWaitEvent(compute_,demotion_ready_,0));++demotion_waits_;
            }
        }
        // Preserve original IDs before allocator reuse, on the same
        // ordered stream. They never travel through the CPU here.
        auto* packet=audit_+std::size_t(batch_slice_)*(audit_bytes_/sizeof(std::uint32_t))+i*packet_words;
        ck(cudaMemcpyAsync(packet+slots,t->src[2]->data,p.id_bytes,cudaMemcpyDeviceToDevice,stream));
        auto* trace=roots::rax2::cognition::active;
        if(trace)(void)rt::native_cache_take_executable();
        // The router and other graph consumers keep the original tensor.
        // Only this RAX projection receives a private replacement input.
        struct InputSwapBuffer{
            float* data=nullptr;
            ~InputSwapBuffer(){if(data)cudaFree(data);}
        } replacement;
        const float* projection_input=static_cast<const float*>(t->src[1]->data);
        const bool boundary=trace&&trace->prompt_tokens&&trace->position==trace->prompt_tokens-1;
        const bool swap=boundary&&trace->intervention.input_swap&&trace->intervention_target(spec.name);
        const bool scan=boundary&&trace->intervention.scan;
        if(scan||swap){
            need(p.input_vectors==1&&p.input_bytes==std::size_t(p.matrix.cols)*sizeof(float),
                 "cognition scan input extent");
            std::vector<float> original(p.matrix.cols);
            ck(cudaMemcpyAsync(original.data(),projection_input,p.input_bytes,cudaMemcpyDeviceToHost,stream));
            ck(cudaStreamSynchronize(stream));
            for(float v:original)need(std::isfinite(v),"cognition scan nonfinite");
            ++trace->intervention_visits;
            if(scan){
                trace->layer_inputs.push_back({spec.name,std::move(original)});
                roots::rax2::cognition::capture_topology(*trace,t);
            }else{
                need(!operation_records_&&trace->intervention.replacement.size()==p.matrix.cols,
                     "input swap requires exact extent and no operation memo");
                trace->full_input=std::move(original);
                ck(cudaMalloc(reinterpret_cast<void**>(&replacement.data),p.input_bytes));
                ck(cudaMemcpyAsync(replacement.data,trace->intervention.replacement.data(),p.input_bytes,cudaMemcpyHostToDevice,stream));
                projection_input=replacement.data;
                ++trace->input_applied;
            }
        }
        roots::rax2::cognition::bridges::RoutedCapture routed_capture;
        if(roots::rax2::cognition::bridges::routed_enabled()){
            need(!operation_records_&&!swap,"routed boundary capture requires unmodified actual execution");
            routed_capture.begin(t,ggml_backend_dev_buffer_type(ggml_backend_get_device(b)),stream,true,unsigned(p.matrix.route));
        }
        // Reuse only the same immutable logical graph input for a
        // sibling gate/up projection in this token, on the same stream.
        // A fused kernel, memo hit or intervention invalidates scratch.
        const auto block=std::string_view(spec.name).substr(0,spec.name.find(".ffn_"));
        rt::RoutedPreparation prep;
        const bool sibling=spec.name.find(".ffn_gate_exps")!=std::string::npos||
            spec.name.find(".ffn_up_exps")!=std::string::npos;
        const bool allow_preparation=batch_count_==1&&prepared_reuse_enabled_&&
            (!token_operation_memo_||(request_active_&&!memo_prefill_&&cold_decode_tokens_>=8&&
                sibling&&!compact_entries_&&rt::prepared_layout(p.matrix.route)))&&
            !trace&&!swap&&!roots::rax2::cognition::bridges::routed_enabled()&&p.input_vectors==1;
        prep.reuse=allow_preparation&&prepared_input_==t->src[1]&&prepared_data_==projection_input&&
            prepared_block_==block&&rt::prepared_compatible(prepared_plan_,p.matrix);
        prepared_input_=nullptr;prepared_data_=nullptr;prepared_block_={};
        auto* partial=partial_banks_.empty()?nullptr:&partial_banks_[i];
        const bool measure_partial=partial_trial_&&partial&&partial->view.data;
        const bool use_partial=partial&&partial->view.data&&(partial_trial_==2||
            (partial->admitted&&(!token_operation_memo_||partial->last_miss)))&&
            !compact_entries_&&!trace&&!swap&&!roots::rax2::cognition::bridges::routed_enabled();
        if(measure_partial)ck(cudaEventRecord(partial->begin,stream));
        if(token_operation_memo_){
            const auto stride=roots::rax2::operation_memo::record_words(p.input_bytes/4,p.id_bytes/4,p.output_bytes/4);
            need(stride&&operation_layer_bytes_>=stride*4*catalog_.operation_memo_slots,"operation memo live geometry");
            rt::OperationMemoView memo{operation_records_+i*operation_layer_bytes_/4,
                operation_layer_bytes_,catalog_.operation_memo_slots,
                operation_scores_?operation_scores_+i*std::size_t(catalog_.operation_memo_slots):nullptr,
                roots::rax2::operation_memo::live_admission_mode(request_active_),
                operation_fingerprints_?operation_fingerprints_+i*std::size_t(catalog_.operation_memo_slots):nullptr,
                operation_layer_bytes_/catalog_.operation_memo_slots/4};
            ck(rt::submit_routed_indirect_memo(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
                projection_input,p.input_bytes,
                static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
                packet,p.status_bytes,scratch_,catalog_.workspace_bytes(),memo,packet+2*slots+1,
                materialized_table_,compact_entries_?experts*sizeof(rt::ExpertRegion):0,
                materialized_weights_,compact_entries_?slots*one_:0,packet+2*slots,stream,
                use_partial?partial->view:rt::RoutedPartialMemo{},
                allow_preparation&&!use_partial?&prep:nullptr));
            if(use_partial)++partial_calls_; // dispatches; exact hits skip lower-tier math on device
        }else if(use_partial){
            ck(rt::submit_routed_indirect_partial(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
                projection_input,p.input_bytes,static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,
                static_cast<float*>(t->data),p.output_bytes,packet,p.status_bytes,scratch_,catalog_.workspace_bytes(),
                partial->view,stream));
            ++partial_calls_;
        }else if(compact_entries_){
            ck(rt::submit_routed_indirect_compact(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
                projection_input,p.input_bytes,
                static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
                packet,p.status_bytes,scratch_,catalog_.workspace_bytes(),materialized_table_,experts*sizeof(rt::ExpertRegion),
                materialized_weights_,slots*one_,packet+2*slots,stream,allow_preparation?&prep:nullptr));
        }else{
        ck(rt::submit_routed_indirect(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
            projection_input,p.input_bytes,
            static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
            packet,p.status_bytes,scratch_,catalog_.workspace_bytes(),stream,allow_preparation?&prep:nullptr));
        }
        if(measure_partial)ck(cudaEventRecord(partial->end,stream));
        if(allow_preparation&&!use_partial&&prep.materialized){
            prepared_input_=t->src[1];prepared_data_=projection_input;prepared_block_=block;prepared_plan_=p.matrix;
            prepared_reuses_+=prep.reused;
        }
        if(trace){
            // Native executable identity is captured immediately after the
            // real RAX submission. Its actual memo status is known at retirement.
            const auto* executable=rt::native_cache_take_executable();
            roots::rax2::cognition::Sample x{},y{};
            std::array<roots::rax2::cognition::Sample,8> outputs{};
            need(slots<=outputs.size(),"cognition diagnostic supports up to eight route slots");
            bool sampled=false;
            if(trace->want_samples()&&p.matrix.cols>=x.size()&&p.matrix.rows>=y.size()){
                // Explicit diagnostic mode only. Capture before any later
                // graph node can reuse these activation buffers. Sample the
                // leading coordinates of every expert output, in route order.
                const auto a=cudaMemcpyAsync(x.data(),projection_input,sizeof(x),cudaMemcpyDeviceToHost,stream);
                const auto b2=cudaMemcpy2DAsync(outputs.data(),sizeof(y),t->data,
                    std::size_t(p.matrix.rows)*sizeof(float),sizeof(y),slots,cudaMemcpyDeviceToHost,stream);
                const auto retired=cudaStreamSynchronize(stream);
                ck(a);ck(b2);ck(retired);
                sampled=true;
                for(float v:x)sampled&=std::isfinite(v);
                for(const auto& sample:outputs)for(float v:sample)sampled&=std::isfinite(v);
                if(sampled)y=outputs[0];
            }
            const auto index=trace->events.size();
            trace->add(p.matrix.type,p.matrix.rows,p.matrix.cols,unsigned(p.matrix.route),
                spec.name.c_str(),t->src[1]->name,t->name,executable,token_operation_memo_,
                sampled,x,y,trace->tensor(t->src[1]),trace->tensor(t));
            if(trace->events.size()>index){
                cognition_events_[i]=index;
                auto& event=trace->events[index];
                event.experts=p.matrix.experts;event.route_slots=p.slots;
                event.expert_samples=sampled;
                if(sampled)event.expert_y=outputs;
            }
        }
        routed_capture.end(t,stream,true);
        // After the genuine projection and observational sampling, but
        // before the consumer can see the result. Only the local trace
        // plan enables this diagnostic. Original route IDs are unchanged.
        if(trace&&!trace->intervention.input_swap&&trace->intervention_target(spec.name)){
            ++trace->intervention_visits;
            std::vector<std::int32_t> ids(slots);
            ck(cudaMemcpyAsync(ids.data(),t->src[2]->data,p.id_bytes,cudaMemcpyDeviceToHost,stream));
            ck(cudaStreamSynchronize(stream));
            for(unsigned j=0;j<slots;++j)
                if(ids[j]>=0&&unsigned(ids[j])==trace->intervention.expert)
                    trace->intervention_slots.push_back(j);
            if(!trace->intervention_slots.empty()){
                const auto cols=std::size_t(p.matrix.cols),rows=std::size_t(p.matrix.rows);
                need(p.input_vectors==1&&p.output_bytes==rows*slots*sizeof(float),
                     "intervention contiguous single-token layout");
                trace->full_input.resize(cols);
                trace->full_output.resize(rows*trace->intervention_slots.size());
                ck(cudaMemcpyAsync(trace->full_input.data(),t->src[1]->data,cols*sizeof(float),cudaMemcpyDeviceToHost,stream));
                for(std::size_t k=0;k<trace->intervention_slots.size();++k){
                    const auto j=trace->intervention_slots[k];
                    ck(cudaMemcpyAsync(trace->full_output.data()+k*rows,
                       static_cast<float*>(t->data)+j*rows,rows*sizeof(float),cudaMemcpyDeviceToHost,stream));
                }
                ck(cudaStreamSynchronize(stream));
                for(float v:trace->full_input)need(std::isfinite(v),"intervention input nonfinite");
                for(float v:trace->full_output)need(std::isfinite(v),"intervention output nonfinite");
                if(trace->intervention.zero){
                    for(const auto j:trace->intervention_slots){
                        ck(cudaMemsetAsync(static_cast<float*>(t->data)+j*rows,0,rows*sizeof(float),stream));
                        ++trace->intervention_zeroed;
                    }
                    // Same ordered stream, before dependent graph windows.
                }
            }
        }
        if(swap){
            trace->full_output.resize(p.output_bytes/sizeof(float));
            ck(cudaMemcpyAsync(trace->full_output.data(),t->data,p.output_bytes,cudaMemcpyDeviceToHost,stream));
            ck(cudaStreamSynchronize(stream));
            for(float v:trace->full_output)need(std::isfinite(v),"nonfinite cognition swap output");
        }
        ++seen_[i];++stats.nodes;stats.slots+=slots;++stats.by_tensor[spec.name];
        submit_ms_+=elapsed(begin);
        // Deliberately no host synchronization, table update or
        // fabric lookup at this graph boundary. All selected IDs have
        // a valid mapped host or device entry.
    }
<<<<<<< HEAD
    void queue_token_audit()override{
        if(audit_queued_)return;
        need(active_&&compute_&&std::all_of(seen_.begin(),seen_.end(),[this](unsigned char v){return v==batch_count_;}),
            "mapped token coverage");
        // Queue the status copy before the model's retirement fence.
        ck(cudaMemcpyAsync(host_audit_,audit_,audit_bytes_*batch_count_,cudaMemcpyDeviceToHost,compute_));
        audit_queued_=true;
    }
    void finish_token()override{
        const auto begin=Clock::now();
        queue_token_audit();
        const auto status=cudaStreamQuery(compute_);
        if(status==cudaErrorNotReady)ck(cudaStreamSynchronize(compute_));
        else ck(status);
=======
    void begin_batch(unsigned width){
        need(width>1&&width<=32&&!active_&&!roots::rax2::cognition::active&&!partial_trial_,
            "mapped batch boundary");
        if(width>batch_capacity_){
            if(batch_audit_){ck(cudaFree(batch_audit_));batch_audit_=nullptr;}
            if(batch_host_audit_){ck(cudaFreeHost(batch_host_audit_));batch_host_audit_=nullptr;}
            batch_capacity_=0;
            ck(cudaMalloc(reinterpret_cast<void**>(&batch_audit_),audit_bytes_*width));
            ck(cudaMallocHost(reinterpret_cast<void**>(&batch_host_audit_),audit_bytes_*width));
            batch_capacity_=width;
        }
        begin_token();batch_width_=width;
    }
    void execute_batch(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p,unsigned width){
        const auto begin=Clock::now();
        const auto i=layer(spec);
        need(active_&&!seen_[i]&&width==batch_width_&&p.slots==slots&&!compact_entries_,
            "mapped batch projection geometry");
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        need(stream&&(!compute_||compute_==stream),"mapped batch stream");
        if(!compute_){
            compute_=stream;
            if(demotion_pending_){ck(cudaStreamWaitEvent(compute_,demotion_ready_,0));++demotion_waits_;}
        }
        // Each row has independent ordered IDs, input and memo result.
        // Reuse the exact single-row CUDA kernels and scratch on the
        // same stream; the surrounding transformer is one causal graph.
        for(unsigned row=0;row<width;++row){
            auto* packet=batch_audit_+row*(audit_bytes_/4)+i*packet_words;
            auto* x=reinterpret_cast<const float*>(static_cast<const char*>(t->src[1]->data)+row*t->src[1]->nb[2]);
            auto* ids=reinterpret_cast<const std::int32_t*>(static_cast<const char*>(t->src[2]->data)+row*t->src[2]->nb[1]);
            auto* y=reinterpret_cast<float*>(static_cast<char*>(t->data)+row*t->nb[2]);
            ck(cudaMemcpyAsync(packet+slots,ids,p.id_bytes,cudaMemcpyDeviceToDevice,stream));
            if(token_operation_memo_){
                rt::OperationMemoView memo{operation_records_+i*operation_layer_bytes_/4,
                    operation_layer_bytes_,catalog_.operation_memo_slots,
                    operation_scores_+i*std::size_t(catalog_.operation_memo_slots),
                    request_active_?roots::rax2::operation_memo::adaptive_admission:0u,
                    operation_fingerprints_+i*std::size_t(catalog_.operation_memo_slots)};
                ck(rt::submit_routed_indirect_memo(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
                    x,p.input_bytes,ids,p.id_bytes,y,p.output_bytes,packet,p.status_bytes,
                    scratch_,catalog_.workspace_bytes(),memo,packet+2*slots+1,
                    nullptr,0,nullptr,0,packet+2*slots,stream,rt::RoutedPartialMemo{}));
            }else ck(rt::submit_routed_indirect(p,tables_[active_table_]+i*experts,experts*sizeof(rt::ExpertRegion),
                    x,p.input_bytes,ids,p.id_bytes,y,p.output_bytes,packet,p.status_bytes,
                    scratch_,catalog_.workspace_bytes(),stream,nullptr));
        }
        seen_[i]=1;stats.nodes+=width;stats.slots+=width*slots;stats.by_tensor[spec.name]+=width;
        submit_ms_+=elapsed(begin);
    }
    bool supports_batch()const noexcept{return !compact_entries_;}
    void abort_batch(){
        ck(cudaDeviceSynchronize());active_=false;compute_=nullptr;batch_width_=1;
    }
    void finish_batch(){
        need(active_&&compute_&&batch_width_>1&&
            std::all_of(seen_.begin(),seen_.end(),[](unsigned char v){return v==1;}),"mapped batch coverage");
        const auto width=batch_width_;
        ck(cudaMemcpyAsync(batch_host_audit_,batch_audit_,audit_bytes_*width,cudaMemcpyDeviceToHost,compute_));
        ck(cudaStreamSynchronize(compute_));
        // No table publication or eviction until every row has been
        // accounted against the immutable table used by this graph.
        for(unsigned row=0;row<width;++row)
            retire_token_audit(batch_host_audit_+row*(audit_bytes_/4),row+1==width);
        batch_width_=1;
    }
    void finish_token()override{
        need(active_&&compute_&&std::all_of(seen_.begin(),seen_.end(),[](unsigned char v){return v==1;}),
            "mapped token coverage");
        ck(cudaMemcpyAsync(host_audit_,audit_,audit_bytes_,cudaMemcpyDeviceToHost,compute_));
        ck(cudaStreamSynchronize(compute_));
        retire_token_audit(host_audit_,true);
    }
    void retire_token_audit(const std::uint32_t* host,bool last){
        const auto begin=Clock::now();
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        if(partial_trial_)for(auto& bank:partial_banks_)if(bank.view.data){
            float ms=0;ck(cudaEventElapsedTime(&ms,bank.begin,bank.end));
            if(partial_trial_==1){bank.baseline+=ms;++bank.baseline_calls;}
            else{bank.candidate+=ms;++bank.candidate_calls;}
        }
        const unsigned retired_count=batch_count_;
        std::vector<std::size_t> missing;missing.reserve(catalog_.specs.size()*slots);
        for(unsigned token=0;token<retired_count;++token){
         for(std::size_t i=0;i<catalog_.specs.size();++i){
<<<<<<< HEAD
            const auto* packet=host_audit_+std::size_t(token)*(audit_bytes_/sizeof(std::uint32_t))+i*packet_words;
=======
            const auto* packet=host+i*packet_words;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            if(compact_entries_||token_operation_memo_)need(packet[2*slots]==0,"ready routed materialization error");
            const bool memo_hit=token_operation_memo_&&packet[2*slots+1]!=0;
            if(request_active_&&!partial_banks_.empty())partial_banks_[i].last_miss=!memo_hit;
            if(token_operation_memo_){
                const auto record=packet[2*slots+2];
                need(packet[2*slots+1]<=1&&record<=catalog_.operation_memo_slots&&
                    (!memo_hit||record<catalog_.operation_memo_slots),"operation memo audit");
                ++operation_lookups_;operation_hits_+=memo_hit;
                if(request_active_&&memo_prefill_){++prefill_operation_lookups_;prefill_operation_hits_+=memo_hit;}
                if(request_active_&&record<catalog_.operation_memo_slots&&!restored_record_slots_.empty()){
                    const auto index=i*std::size_t(catalog_.operation_memo_slots)+record;
                    if(restored_record_slots_[index]){
                        if(memo_hit)++restored_operation_hits_;
                        else{++restored_operation_overwrites_;restored_record_slots_[index]=0;}
                    }
                }
                if(request_active_&&record<catalog_.operation_memo_slots&&!operation_slot_turn_.empty()){
                    const auto index=i*std::size_t(catalog_.operation_memo_slots)+record;
                    auto& learned=operation_slot_turn_[index];
                    if(memo_hit){
                        if(learned&&learned!=UINT64_MAX&&learned<operation_turn_)++prior_turn_hits_;
                    }else{
                        if(learned==UINT64_MAX){++live_operation_records_;++new_operation_slots_;}
                        else ++operation_overwrites_;
                        learned=operation_turn_;
                    }
                }
                if(request_active_&&record<catalog_.operation_memo_slots&&persistent_&&!operation_persisted_.empty()&&
                    persistent_->operation_restore_report().deferred==0){
                    const auto index=i*std::size_t(catalog_.operation_memo_slots)+record;
                    // Every retained exact result is numerical work
                    // actually executed by the GPU. Do not overwrite an
                    // unseen disk slot when a diagnostic partial restore
                    // was explicitly requested. Ordinary owners restore
                    // fully. The writer owns immutable snapshots.
                    if(!memo_hit)operation_persisted_[index]=0;
                    if(!operation_persisted_[index]){
                        dirty_records_.insert(index);
                        operation_persisted_[index]=1;
                    }
                }
                if(request_active_&&!memo_hit){
                    if(record==catalog_.operation_memo_slots)++operation_admission_rejections_;
                    else ++operation_stores_;
                }
            }
            for(std::size_t j=0;j<slots;++j){
                need(packet[j]==0&&packet[slots+j]<experts,"mapped routed ID/status");
                const auto index=i*experts+packet[slots+j];
                ++demand_[index];
                if(catalog_.elastic_workers&&request_active_&&!memo_hit){
                    if(recent_[index]!=UINT64_MAX)++recent_[index];
                    temporal_.observe(index,token_count_+1);
                }
                if(request_active_&&catalog_.adaptive_backfill&&!ready_)++request_demand_[index];
                if(!memo_hit&&predicted_[index]){
                    if(resident_[index])++predicted_useful_;else ++predicted_late_;
                    predicted_[index]=0;
                }
                if(memo_hit)++memo_slots_;
                else if(resident_[index]){++gpu_slots_;if(catalog_.elastic_workers&&request_active_)++recent_gpu_;}
                else{
                    ++host_slots_;host_selected_bytes_+=catalog_.specs[i].expert_bytes;
                    if(catalog_.elastic_workers&&request_active_)++recent_host_;
                    rcp_materialized_slots_+=ram_table_[index].length<catalog_.specs[i].expert_bytes;
                    if(std::find(missing.begin(),missing.end(),index)==missing.end())missing.push_back(index);
                }
            }
            if(auto* trace=roots::rax2::cognition::active)
                trace->finish_routed(cognition_events_[i],packet+slots,slots,memo_hit);
            if(request_active_&&ready_)ready_->observe(i,packet+slots,slots);
        }
        ++token_count_;
        }
        stats.id_read_bytes+=std::uint64_t(retired_count)*catalog_.specs.size()*slots*sizeof(std::int32_t);
        stats.status_read_bytes+=std::uint64_t(retired_count)*catalog_.specs.size()*slots*sizeof(std::uint32_t);
        distinct_host_uses_+=missing.size();audit_ms_+=elapsed(begin);
        // The just-retired token used exactly the old published table.
        // Queue observed misses before attempting any new publication.
        if(catalog_.workers)std::stable_sort(missing.begin(),missing.end(),[&](auto a,auto b){return demand_[a]>demand_[b];});
        for(auto index:missing)enqueue(index);
<<<<<<< HEAD
        active_=false;compute_=nullptr;batch_count_=1;batch_slice_=0;
        if(request_active_&&operation_records_&&!token_operation_memo_)
            memo_bypassed_nodes_+=std::uint64_t(retired_count)*catalog_.specs.size();
        if(request_active_&&!memo_prefill_&&token_operation_memo_){
            if(operation_hits_!=token_memo_hits_before_){
                cold_decode_tokens_=0;
            }else if(cold_decode_tokens_<8)++cold_decode_tokens_;
        }
        // Publish retired records immediately, including prefill. Only
        // immutable CPU snapshots cross to the disk worker; do not wait
        // for queue space or disk IO on the decoder thread.
        // A bounded copy budget keeps a backlog from monopolizing a token.
        if(request_active_&&persistent_&&operation_host_&&!dirty_records_.empty()){
            try{persist_operations(false,4ull*1024*1024);}
=======
        ++token_count_;
        if(request_active_&&operation_records_&&!token_operation_memo_)
            memo_bypassed_nodes_+=catalog_.specs.size();
        if(!last)return;
        active_=false;compute_=nullptr;
        // Send small retired operation batches to the existing writer
        // while generation is in progress. Previously only request/exit
        // boundaries submitted these records, so an interrupted long
        // completion could preserve routing heat but lose exact records.
        // Avoid copying megabytes of mapped cache records during
        // latency-sensitive prefill. Persistence is not lookup admission.
        if(request_active_&&!memo_prefill_&&persistent_&&operation_host_&&
            !dirty_records_.empty()&&++operation_checkpoint_tokens_>=128){
            operation_checkpoint_tokens_=0;
            try{persist_operations(false,32ull*1024*1024);}
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
            catch(const std::exception& e){std::cerr<<"rax_persistent_cache_error=yes action=defer_live_operations reason="<<e.what()<<std::endl;}
        }
        // The route memo exists from the first observed token. Periodic
        // small snapshots survive interruption without waiting for exit.
        if(request_active_&&!memo_prefill_&&ready_&&routing_persistent_&&++profile_checkpoint_tokens_>=128){
            profile_checkpoint_tokens_=0;
            try{(void)routing_persistent_->profile(ready_->profile(true));}
            catch(const std::exception&){std::cerr<<"rax_persistent_cache_error=yes action=defer_live_profile\n";}
        }
        service_promotions(false);
        if(catalog_.elastic_workers&&request_active_){
            // Periodically replenish the swap quota and expire old
            // protection; long completions continue learning rather
            // than freezing after the first few hundred tokens.
            if((worker_epoch_tokens_+=retired_count)>=128){
                worker_epoch_tokens_%=128;worker_swaps_=0;
                std::fill(protected_slots_.begin(),protected_slots_.end(),0);
            }
            if(worker_tokens_<worker_interval_)worker_tokens_=std::min<unsigned>(worker_interval_,worker_tokens_+retired_count);
            const auto interval=recent_host_>recent_gpu_/3?8u:worker_interval_;
            if(worker_tokens_>=interval&&pending_.empty()&&queued_.empty()){
                // The token and prior copy lanes have retired. Publish
                // RAM aliases before reusing any victim slot.
                rebalance(true);
                for(auto& n:recent_)n/=2;
                recent_gpu_=recent_host_=0;worker_tokens_=0;
            }
        }
    }
    // Only call at retired token/request boundaries. The worker owns
    // its copies; the next GPU token can overwrite live records safely.
    void clear_operations(){
        // Whole-result qualification can itself visit the lower tiers.
        // Clear synthetic partial records before real requests.
        for(auto& bank:partial_banks_)if(bank.view.data)ck(cudaMemset(bank.view.data,0,bank.view.bytes));
        if(partial_bytes_)ck(cudaDeviceSynchronize());
        partial_calls_=0;
        need(!active_&&!request_active_,"operation memo reset boundary");
        if(operation_host_)std::memset(operation_host_,0,mem::host_size(catalog_.operation_memo_bytes));
        dirty_records_.clear();
        restored_record_slots_.clear();operation_persisted_.clear();
        operation_slot_turn_.clear();live_operation_records_=0;
        operation_checkpoint_tokens_=0;
        if(operation_scores_){
            const auto count=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots);
            ck(cudaMemset(operation_scores_,0,count*8));
            ck(cudaDeviceSynchronize());
            operation_slot_turn_.assign(count,UINT64_MAX);
            restored_record_slots_.assign(count,0);
        }
    }
    void seed_restored_priorities(const char* phase="restore"){
        if(!operation_host_||!operation_scores_)return;
        const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
        const auto count=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots);
        std::vector<std::uint32_t> metadata(count*2);
        // Rebuild the device-local index from checksum-verified exact
        // records. Admission rank is independent of process, capacity
        // and token position; no new persistent format is needed.
        const auto populated=roots::rax2::operation_memo::restore_metadata(operation_host_,count,stride,metadata.data());
        if(persistent_)persistent_->load_operation_heat(metadata);
        operation_slot_turn_.assign(count,UINT64_MAX);
        operation_persisted_.assign(count,0);
        live_operation_records_=populated;
<<<<<<< HEAD
        for(std::size_t i=0;i<count;++i)if(metadata[count+i]){
            operation_slot_turn_[i]=0;operation_persisted_[i]=1;
        }
=======
        for(std::size_t i=0;i<count;++i)if(metadata[count+i])operation_slot_turn_[i]=0;
        restored_record_slots_.assign(count,0);
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        if(std::string_view(phase)!="pool_bind"){
            for(std::size_t i=0;i<count;++i)restored_record_slots_[i]=metadata[count+i]!=0;
        }
        ck(cudaMemcpy(operation_scores_,metadata.data(),count*8,cudaMemcpyHostToDevice));
        std::cout<<"rax_operation_directory_rebuilt=yes phase="<<phase
            <<" indexed_records="<<populated<<" capacity="<<count<<std::endl;
    }
    void restore_operations(){
        if(persistent_&&operation_host_)persistent_->restore_operations(operation_host_);
        seed_restored_priorities();
    }
    bool start_operation_restore(){
        if(!persistent_||!operation_host_||!operation_scores_||!persistent_->has_operation_payload())return false;
        need(!active_&&!restore_active_,"operation staging start boundary");
        restore_next_=restore_conflicts_=0;restore_active_=true;
        try{launch_restore_block();}catch(...){restore_active_=false;throw;}
        std::cout<<"rax_operation_restore_stream=yes phase=started block_mib=8 concurrent_inference=yes"<<std::endl;
        return true;
    }
    void poll_operation_restore(bool wait=false){
        if(!restore_active_)return;
        need(!active_,"operation restore publication requires retired graph");
        if(!wait&&restore_job_.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return;
        try{
            auto block=restore_job_.get();
            const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
            const auto total=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots);
            need(block.first==restore_next_&&block.count&&block.count<=total-block.first,
                "operation restore block extent");
            restore_next_+=block.count;
            // Start the next I/O while publishing this verified block.
            if(restore_next_<total)launch_restore_block();
            std::vector<std::uint32_t> scores(block.count),fingerprints(block.count);
            ck(cudaMemcpy(scores.data(),operation_scores_+block.first,block.count*4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(fingerprints.data(),operation_fingerprints_+block.first,block.count*4,cudaMemcpyDeviceToHost));
            std::uint64_t published=0;
            for(std::size_t i=0;i<block.count;++i)if(block.valid[i]){
                auto* dest=operation_host_+(block.first+i)*stride;
                std::uint32_t existing=0,fp=0;
                std::memcpy(&existing,dest,4);
                // Newly generated records win, including dirty records
                // whose retention score has aged to zero.
                if(existing||fingerprints[i]){++restore_conflicts_;continue;}
                const auto* source=block.data.data()+i*stride;
                std::memcpy(&fp,source,4);
                std::memcpy(dest,source,stride);
                fingerprints[i]=fp;scores[i]=roots::rax2::operation_memo::key_priority(fp);
                const auto index=std::size_t(block.first)+i;
                if(operation_slot_turn_[index]==UINT64_MAX)++live_operation_records_;
                operation_slot_turn_[index]=0;restored_record_slots_[index]=1;
                ++published;
            }
            if(published){
                ck(cudaMemcpy(operation_scores_+block.first,scores.data(),block.count*4,cudaMemcpyHostToDevice));
                ck(cudaMemcpy(operation_fingerprints_+block.first,fingerprints.data(),block.count*4,cudaMemcpyHostToDevice));
            }
            persistent_->note_operation_block(block.report,published);
            if(restore_next_==total){
                restore_active_=false;
                std::cout<<"rax_operation_restore_stream=yes phase=complete restored_records="<<persistent_->op_restored()
                    <<" preserved_live_records="<<restore_conflicts_<<std::endl;
            }
        }catch(const std::exception& e){
            if(restore_job_.valid())restore_job_.wait();
            restore_active_=false;
            std::cerr<<"rax_operation_restore_stream=no reason="<<e.what()<<std::endl;
        }
    }
    bool operation_restore_active()const noexcept{return restore_active_;}
    void stop_operation_restore(){
        // Do not delay process exit by scanning the entire remaining archive.
        if(restore_active_)poll_operation_restore(true);
        if(restore_job_.valid())restore_job_.wait();
        if(restore_active_)std::cout<<"rax_operation_restore_stream=yes phase=stopped next_record="<<restore_next_<<std::endl;
        restore_active_=false;
    }
    std::uint64_t operation_stores()const noexcept{return operation_stores_;}
    std::uint64_t restored_operation_hits()const noexcept{return restored_operation_hits_;}
    std::uint64_t prior_turn_hits()const noexcept{return prior_turn_hits_;}
    std::uint64_t live_operation_records()const noexcept{return live_operation_records_;}
    std::uint64_t new_operation_slots()const noexcept{return new_operation_slots_;}
    std::uint64_t operation_overwrites()const noexcept{return operation_overwrites_;}
    std::uint64_t restored_operation_overwrites()const noexcept{return restored_operation_overwrites_;}
    std::uint64_t operation_admission_rejections()const noexcept{return operation_admission_rejections_;}
    std::uint64_t prefill_operation_hits()const noexcept{return prefill_operation_hits_;}
    std::uint64_t prefill_operation_lookups()const noexcept{return prefill_operation_lookups_;}
    std::uint64_t imported_operations()const noexcept{return imported_operations_;}
    // One-time recovery across the old executable/numerical-build identity.
    // Recompute each candidate with the *current* tensor, route and input.
    // A checksum or a key match alone never authorizes a numerical hit.
    void recover_legacy_operations(){
        need(!active_&&!request_active_,"legacy operation recovery boundary");
        if(!persistent_||!operation_host_||compact_entries_||catalog_.heterogeneous)return;
        const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
        const auto count=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots);
        const auto candidates=roots::rax2::persist::legacy_operation_archives(persistent_->archive_path(),
            catalog_.file_bytes,count,stride);
        if(candidates.empty())return;
        const auto start=Clock::now();
        struct Buffers{
            float* output=nullptr;std::uint32_t* status=nullptr;
            ~Buffers(){if(status)(void)cudaFree(status);if(output)(void)cudaFree(output);}
        } buffers;
        const auto& plan=catalog_.specs.front().ready_plan;
        ck(cudaMalloc(reinterpret_cast<void**>(&buffers.output),plan.output_bytes));
        ck(cudaMalloc(reinterpret_cast<void**>(&buffers.status),plan.status_bytes));
        std::vector<std::uint32_t> result(plan.output_bytes/4),status(plan.status_bytes/4);
        std::vector<std::uint32_t> record(stride/4);
        std::uint64_t compared=0,rejected=0;
        // No in-flight expert promotion may change table or physical slots.
        (void)publish_pending(true);
        for(const auto& path:candidates){
            roots::rax2::persist::LegacyOperations old(path,catalog_.file_bytes,count,stride);
            const auto accepted=old.visit([&](std::uint64_t index,const auto& data){
                const auto layer=index/catalog_.operation_memo_slots;
                const auto& p=catalog_.specs[layer].ready_plan;
                need(p.input_bytes==plan.input_bytes&&p.output_bytes==plan.output_bytes&&
                    p.id_bytes==plan.id_bytes,"legacy operation geometry");
                const auto nx=unsigned(p.input_bytes/4),ni=unsigned(p.id_bytes/4);
                std::memcpy(record.data(),data.data(),stride);
                const auto* ids=record.data()+1+nx;
                for(unsigned i=0;i<ni;++i)if(ids[i]>=p.matrix.experts)return false;
                auto* dst=reinterpret_cast<std::uint32_t*>(operation_host_+layer*operation_layer_bytes_);
                unsigned inserted=0;
                if(!roots::rax2::operation_memo::import_record(dst,catalog_.operation_memo_slots,
                    stride/4,record.data(),nx,ni,inserted))return false;
                auto* host=dst+std::size_t(inserted)*stride/4;
                const auto* device=operation_records_+layer*operation_layer_bytes_/4+std::size_t(inserted)*stride/4;
                // Keep a candidate invalid until the independent computation
                // is compared. Failure cannot leave an unqualified record.
                host[0]=0;
                ck(rt::submit_routed_indirect(p,tables_[active_table_]+layer*experts,experts*sizeof(rt::ExpertRegion),
                    reinterpret_cast<const float*>(device+1),p.input_bytes,
                    reinterpret_cast<const std::int32_t*>(device+1+nx),p.id_bytes,
                    buffers.output,p.output_bytes,buffers.status,p.status_bytes,scratch_,catalog_.workspace_bytes(),transfer_));
                ck(cudaStreamSynchronize(transfer_));
                ck(cudaMemcpy(result.data(),buffers.output,p.output_bytes,cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(status.data(),buffers.status,p.status_bytes,cudaMemcpyDeviceToHost));
                ++compared;
                if(std::any_of(status.begin(),status.end(),[](auto s){return s!=0;})||
                    std::memcmp(result.data(),record.data()+1+nx+ni,p.output_bytes)!=0){
                    ++rejected;return false;
                }
                host[0]=record[0];
                ++imported_operations_;
                dirty_records_.insert(layer*std::size_t(catalog_.operation_memo_slots)+inserted);
                return true;
            });
            std::cout<<"rax_legacy_operation_archive_verified=yes accepted="<<accepted<<" path="<<path<<std::endl;
            // One successful old archive is sufficient to seed the
            // bounded working set; do not validate redundant archives.
            if(accepted)break;
        }
        seed_restored_priorities();
        std::cout<<"rax_legacy_operation_recovery=yes compared="<<compared<<" rejected="<<rejected
            <<" restored="<<imported_operations_<<" validation_ms="<<elapsed(start)
            <<" exact_current_projection=yes source_retained=yes"<<std::endl;
        // Commit verified results under the current identity once, before
        // admitting real requests. Subsequent launches read normally.
        if(imported_operations_)persist_operations(true);
    }
    void import_operations(roots::rax2::persist::IndexedArchive& old,unsigned old_slots){
        need(!active_&&!request_active_&&operation_host_&&old_slots,"operation capacity import boundary");
        const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
        std::vector<std::uint32_t> record(stride/4);
        const auto scanned=old.visit_operations([&](std::uint64_t index,const auto& data){
            const auto layer=index/old_slots;
            need(layer<catalog_.specs.size()&&data.size()==stride,"operation capacity import geometry");
            const auto& p=catalog_.specs[layer].ready_plan;
            const auto nx=unsigned(p.input_bytes/4),ni=unsigned(p.id_bytes/4);
            std::memcpy(record.data(),data.data(),stride);
            auto* dst=reinterpret_cast<std::uint32_t*>(operation_host_+layer*operation_layer_bytes_);
            unsigned inserted=0;
            if(roots::rax2::operation_memo::import_record(dst,catalog_.operation_memo_slots,
                    stride/4,record.data(),nx,ni,inserted)){
                ++imported_operations_;
                dirty_records_.insert(layer*std::size_t(catalog_.operation_memo_slots)+inserted);
            }
            return true;
        });
        seed_restored_priorities();
        std::cout<<"rax_operation_capacity_import=yes source_slots="<<old_slots
            <<" target_slots="<<catalog_.operation_memo_slots<<" compatible_records="<<scanned
            <<" imported_records="<<imported_operations_<<" source_retained=yes"<<std::endl;
    }
    void persist_operations(bool drain=false,std::size_t budget=32ull*1024*1024){
        if(!persistent_||!operation_host_||active_||restore_active_)return;
        if(persistent_->failed()){
            if(drain&&!dirty_records_.empty())throw std::runtime_error("RAX operation writer failed; dirty records remain");
            return;
        }
        const auto stride=operation_layer_bytes_/catalog_.operation_memo_slots;
        for(auto i=dirty_records_.begin();i!=dirty_records_.end();){
            if(!drain&&stride>budget)break;
            if(!persistent_->operation(*i,operation_host_+*i*stride,drain)){
                if(drain)throw std::runtime_error("RAX operation writer failed to drain retained records");
                break;
            }
            if(!drain)budget-=stride;i=dirty_records_.erase(i);
        }
    }
    std::uint64_t predicted_promotions()const noexcept{return predicted_promotions_;}
    std::uint64_t predicted_useful()const noexcept{return predicted_useful_;}
    std::uint64_t predicted_late()const noexcept{return predicted_late_;}
    std::size_t dirty_records()const noexcept{return dirty_records_.size();}
    void ready_refill(){
        if(!ready_||active_||request_active_||!pending_.empty()||!queued_.empty())return;
        std::size_t admitted=0;
        for(auto e:refill_order_){
            if(used_+queued_.size()==capacity_||admitted==64)break;
            if(requested_[e])continue;
            enqueue(e);prefetch_intent_[e]=1;++admitted;
        }
        if(admitted)submit_queued();
    }
    // Apply the live learned profile exactly as at startup. Do not wait
    // for a disk reload or limit a retired request boundary to 32 swaps.
    // Preserve the existing GPU copies in the target; move only the delta.
    void warm_ready_profile(const char* phase="startup"){
        need(!active_&&!request_active_,"mapped warm profile boundary");
        if(!ready_||!profile_refresh_due_||refill_order_.empty()||!capacity_)return;
        const auto start=Clock::now();
        // Retire already submitted DMA before changing the address table.
        (void)publish_pending(true);
        // Old unsubmitted demand hints no longer outrank the final profile.
        for(auto e:queued_){
            need(!resident_[e],"profile queued resident");
            requested_[e]=0;prefetch_intent_[e]=0;
        }
        queued_.clear();
        slots_ledger_.check(resident_);
        const auto moves=roots::rax2::backfill::reconcile_profile(refill_order_,heat_,resident_,capacity_);
        if(!moves.outgoing.empty()){
            for(auto e:moves.outgoing){
                need(resident_[e]&&requested_[e],"profile victim identity");
                host_table_[e]=ram_table_[e];
            }
            // No token can access an old address after this publication.
            // Retire demotion before reusing any released physical slot.
            const auto next=1-active_table_;
            ck(cudaMemcpyAsync(tables_[next],host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
            ck(cudaStreamSynchronize(transfer_));
            table_upload_bytes_+=table_bytes_;active_table_=next;
            for(auto e:moves.outgoing){
                resident_[e]=requested_[e]=0;
                slots_ledger_.release(e);--used_;++evictions_;ready_->retire(1);
                predicted_[e]=0;prefetch_intent_[e]=0;
            }
        }
        for(auto e:moves.incoming){
            need(!resident_[e]&&!requested_[e],"profile admission identity");
            enqueue(e);prefetch_intent_[e]=1;
        }
        need(queued_.size()==moves.incoming.size(),"profile admission coverage");
        // At a retired boundary use one bulk, dual-lane publication.
        // Online token promotions still use the bounded asynchronous path.
        submit_queued(true);
        (void)publish_pending(true);
        slots_ledger_.check(resident_);
        for(auto e:refill_order_)need(resident_[e],"profile target not resident");
        rebalance_due_=false;profile_refresh_due_=false;
        std::cout<<"rax_expert_profile_warm=yes phase="<<phase
            <<" promoted_experts="<<moves.incoming.size()
            <<" evicted_experts="<<moves.outgoing.size()
            <<" retained_experts="<<moves.retained
            <<" gpu_resident_experts="<<used_<<" profile_candidates="<<refill_order_.size()
            <<" warm_ms="<<elapsed(start)<<std::endl;
    }
    void begin_request(){
        need(!active_&&!request_active_,"mapped request boundary");
        if(ready_){
            if(profile_refresh_due_&&!refill_order_.empty())warm_ready_profile("request");
            else service_promotions(false);
            ready_->begin();
        }
        request_active_=true;
        ++operation_turn_;
        memo_prefill_=true;
        cold_decode_tokens_=0;
        if(catalog_.elastic_workers){
            worker_tokens_=worker_swaps_=worker_epoch_tokens_=0;recent_gpu_=recent_host_=0;
            normalized_heat_=roots::rax2::backfill::normalize_history(heat_);
            profile_checkpoint_tokens_=0;
            std::fill(recent_.begin(),recent_.end(),0);
            std::fill(protected_slots_.begin(),protected_slots_.end(),0);
        }
        if(catalog_.adaptive_backfill&&!ready_)std::fill(request_demand_.begin(),request_demand_.end(),0);
    }
    void rebalance(bool online=false){
        if(!catalog_.adaptive_backfill)return;
        if(online){
            if(!catalog_.elastic_workers||!request_active_||worker_swaps_>=worker_request_cap())return;
        }else if(!rebalance_due_||request_active_)return;
        need(!active_,"mapped rebalance during token");
        // Do not wait on an outstanding bulk transfer or touch its
        // pinned address-table staging while the event is pending.
        if(!pending_.empty()||!queued_.empty())return;
        if(!online)rebalance_due_=false;
        if(!capacity_||capacity_==entries_||used_!=capacity_)return;
        const auto start=Clock::now();
        // When mapped misses dominate, use a larger but bounded batch;
        // when residency is already good, avoid perturbing the hot set.
        unsigned batch=worker_batch_;
        if(recent_host_>recent_gpu_/3)batch=32;
        else if(recent_host_<recent_gpu_/8)batch=4;
        auto ranked_recent=recent_;
        std::vector<std::uint64_t> predicted;
        // Predict later layers of the next token using the just-retired
        // token. No additional synchronization or speculative arithmetic.
        if(online&&recent_host_){
            predicted=ready_&&ready_->predictive()?ready_->predict():std::vector<std::uint64_t>(entries_);
            for(std::size_t i=0;i<entries_;++i){
                if(resident_[i]||recent_[i]<2){predicted[i]=0;continue;}
                predicted[i]=std::max<std::uint64_t>(predicted[i],temporal_.bonus(i,token_count_));
                if(predicted[i])ranked_recent[i]=std::min<std::uint64_t>(UINT64_MAX-predicted[i],ranked_recent[i])+predicted[i];
            }
        }
        const auto changes=catalog_.elastic_workers?
            roots::rax2::backfill::choose_interleaved(online?normalized_heat_:heat_,ranked_recent,resident_,protected_slots_,
                online?std::min(batch,worker_request_cap()-worker_swaps_):32u,online):
            roots::rax2::backfill::choose(heat_,resident_);
        if(changes.empty())return;
        slots_ledger_.check(resident_);
        for(const auto& change:changes){
            need(resident_[change.outgoing]&&requested_[change.outgoing]&&
                !resident_[change.incoming]&&!requested_[change.incoming]&&
                slots_ledger_.slot(change.outgoing)<capacity_&&
                slots_ledger_.slot(change.incoming)==roots::rax2::backfill::none,
                "mapped rebalance identity");
            host_table_[change.outgoing]=ram_table_[change.outgoing];
        }
        // Stage 1: all prior compute and DMA retired. Publish RAM
        // fallback for EVERY victim before any slot can be overwritten.
        // Only this small metadata copy waits at the request boundary.
        const auto demotion_table=1-active_table_;
        if(catalog_.elastic_workers){
            // The old compute token is retired. Use independent pinned
            // staging: host_table_ will be modified by submit_queued.
            // transfer_ orders demotion before weight copies; lane_
            // waits on copy_begin_ recorded after demotion. New compute
            // waits only on demotion_ready_, not on the weight copies.
            need(!demotion_pending_,"interleaved demotion already pending");
            std::copy_n(host_table_,entries_,demotion_staging_);
            ck(cudaMemcpyAsync(tables_[demotion_table],demotion_staging_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
            ck(cudaEventRecord(demotion_ready_,transfer_));
            demotion_pending_=true;++async_demotions_;
        }else{
            ck(cudaMemcpyAsync(tables_[demotion_table],host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
            ck(cudaStreamSynchronize(transfer_));
        }
        table_upload_bytes_+=table_bytes_;active_table_=demotion_table;
        for(const auto& change:changes){
            resident_[change.outgoing]=0;requested_[change.outgoing]=0;
            predicted_[change.outgoing]=0;prefetch_intent_[change.outgoing]=0;
            slots_ledger_.release(change.outgoing);--used_;++evictions_;
            if(ready_)ready_->retire(1);
        }
        // Stage 2: reuse only now-unreachable slots. Normal async
        // publication joins both DMA lanes before exposing addresses.
        for(const auto& change:changes){
            enqueue(change.incoming);
            if(catalog_.elastic_workers)protected_slots_[change.incoming]=1;
            if(!predicted.empty()&&predicted[change.incoming]){
                predicted_[change.incoming]=1;++predicted_promotions_;
                prefetch_intent_[change.incoming]=1;
            }
        }
        need(queued_.size()==changes.size(),"mapped replacement reservation");
        submit_queued();++rebalance_batches_;rebalance_ms_+=elapsed(start);
        if(online){
            worker_swaps_+=unsigned(changes.size());++worker_batches_;worker_replacements_+=changes.size();
        }
    }
    void finish_request(){
        need(request_active_&&!active_,"mapped request retirement");
        request_active_=false;
        if(operation_scores_){
            const auto count=catalog_.specs.size()*std::size_t(catalog_.operation_memo_slots);
            std::vector<std::uint32_t> metadata(count*2);
            ck(cudaMemcpy(metadata.data(),operation_scores_,count*8,cudaMemcpyDeviceToHost));
            // Retain real reuse/age across process restarts as well as
            // turns; fingerprints make the sidecar advisory per slot.
            for(std::size_t i=0;i<count;++i)
                metadata[i]=roots::rax2::operation_memo::retire_priority(metadata[i]);
            ck(cudaMemcpy(operation_scores_,metadata.data(),count*4,cudaMemcpyHostToDevice));
            if(persistent_){
                if(operation_persisted_.size()==count)
                    for(std::size_t i=0;i<count;++i)if(!operation_persisted_[i]){
                        metadata[i]=0;metadata[count+i]=0;
                    }
                persistent_->save_operation_heat(metadata);
            }
        }
        if(!catalog_.adaptive_backfill)return;
        if(ready_){
            ready_->finish();heat_=ready_->heat();refill_order_=ready_->refill_order(capacity_);
            profile_refresh_due_=true;
        }else for(std::size_t i=0;i<entries_;++i)
            heat_[i]=roots::rax2::backfill::update_heat(heat_[i],request_demand_[i]);
        // The learned ready profile is available immediately. Apply it
        // at the next request, after any GPU budget resize, rather than
        // spending a tiny replacement batch here and deferring the rest
        // until process restart. Non-ready modes keep legacy scheduling.
        rebalance_due_=!ready_;
        service_promotions(false);
        if(!ready_)rebalance();
    }
    // Fill otherwise unused capacity during idle service calls only
    // when the entire catalog fits. A capped append-only pool must
    // preserve its slots for observed demand, not arbitrary prefetch.
    void idle_backfill(){
        need(!active_,"idle backfill during token");
        poll_operation_restore();
        service_promotions(false);
        rebalance();ready_refill();
        try{persist_operations();}catch(const std::exception&){std::cerr<<"rax_persistent_cache_error=yes action=defer_idle_checkpoint\n";}
        if(!catalog_.workers||capacity_!=entries_||!pending_.empty())return;
        unsigned admitted=0;
        for(std::size_t i=0;i<entries_&&admitted<32;++i){
            if(!requested_[i]){
                enqueue(i);++admitted;
            }
        }
        submit_queued();
    }
    bool elastic_pool()const noexcept{return catalog_.elastic;}
    bool elastic_workers()const noexcept{return catalog_.elastic_workers;}
    std::uint64_t worker_batches()const noexcept{return worker_batches_;}
    std::uint64_t worker_replacements()const noexcept{return worker_replacements_;}
    std::uint64_t async_demotions()const noexcept{return async_demotions_;}
    std::uint64_t demotion_waits()const noexcept{return demotion_waits_;}
    std::uint64_t pool_segments()const noexcept{return segments_.size();}
    std::uint64_t pool_resizes()const noexcept{return resize_count_;}
    std::uint64_t pool_retired_slots()const noexcept{return resize_retired_;}
    std::uint64_t pool_preserved_slots()const noexcept{return resize_preserved_;}
    void resize_pool(std::uint64_t bytes){
        // KV page growth may reclaim clean expert copies between retired
        // tokens of a live request. Never grow or remap during a token.
        need(catalog_.elastic&&!active_&&(!request_active_||bytes<=pool_bytes())&&
            bytes%one_==0&&bytes/one_<=entries_,"elastic pool resize boundary");
        const auto target=mem::host_size(bytes)/one_;
        const auto previous=capacity_;
        if(target==previous)return;
        // Retire in-flight transfers. Drop unsubmitted hints; they can
        // be recovered from the persistent ready profile. Never change
        // an address used by a live token.
        (void)publish_pending(true);
        for(auto e:queued_){need(!resident_[e],"elastic queued resident");requested_[e]=0;prefetch_intent_[e]=0;}
        queued_.clear();
        slots_ledger_.check(resident_);
        const auto old_used=used_;
        if(target<capacity_){
            std::size_t keep=segments_.size(),new_capacity=capacity_;
            while(new_capacity>target){--keep;new_capacity=segments_[keep].first;}
            std::vector<std::size_t> victims;
            for(std::size_t e=0;e<entries_;++e)
                if(resident_[e]&&slots_ledger_.slot(e)>=new_capacity){
                    victims.push_back(e);host_table_[e]=ram_table_[e];
                }
            // Demote every victim before releasing physical segments.
            if(!victims.empty()){
                const auto next=1-active_table_;
                ck(cudaMemcpyAsync(tables_[next],host_table_,table_bytes_,cudaMemcpyHostToDevice,transfer_));
                ck(cudaStreamSynchronize(transfer_));
                table_upload_bytes_+=table_bytes_;active_table_=next;
                for(auto e:victims){
                    resident_[e]=requested_[e]=0;slots_ledger_.release(e);
                    --used_;++evictions_;++resize_retired_;
                    if(ready_)ready_->retire(1);
                }
            }
            slots_ledger_.resize(new_capacity);
            while(segments_.size()>keep){
                ck(cudaFree(segments_.back().base));segments_.pop_back();
            }
            capacity_=new_capacity;
        }else grow_segments(target);
        slots_ledger_.check(resident_);
        ++resize_count_;resize_preserved_+=std::min(old_used,used_);
        // The active ready-group accumulator is finalized at finish_request.
        if(ready_){
            profile_refresh_due_=true;
            if(!request_active_)refill_order_=ready_->refill_order(capacity_);
        }
        std::cout<<"rax_elastic_resize=yes old_pool_bytes="<<previous*one_
            <<" target_bytes="<<bytes<<" actual_pool_bytes="<<capacity_*one_
            <<" preserved_experts="<<std::min(old_used,used_)
            <<" retired_experts="<<old_used-std::min(old_used,used_)
            <<" segments="<<segments_.size()<<" table_retained=yes"<<std::endl;
    }
    std::uint64_t pool_bytes()const noexcept{return capacity_*one_;}
    std::uint64_t populated_bytes()const noexcept{
        std::uint64_t bytes=0;
        for(std::size_t i=0;i<resident_.size();++i)if(resident_[i])bytes+=catalog_.specs[i/experts].expert_bytes;
        return bytes;
    }
    std::uint64_t selected_slots()const noexcept{return stats.slots;}
    std::uint64_t gpu_slots()const noexcept{return gpu_slots_;}
    std::uint64_t upload_bytes()const noexcept{return promotion_bytes_;}
    std::uint64_t operation_lookups()const noexcept{return operation_lookups_;}
    std::uint64_t operation_hits()const noexcept{return operation_hits_;}
    std::uint64_t memo_bypassed_nodes()const noexcept{return memo_bypassed_nodes_;}
     std::uint64_t prepared_reuses()const noexcept{return prepared_reuses_;}
    std::uint64_t partial_bytes()const noexcept{return partial_bytes_;}
    std::uint64_t partial_calls()const noexcept{return partial_calls_;}
    std::size_t partial_tensors()const noexcept{
        return std::count_if(partial_banks_.begin(),partial_banks_.end(),[](const auto& b){return b.admitted;});
    }
    roots::rax2::hierarchical::Counters partial_counters()const{
        roots::rax2::hierarchical::Counters out{};
        for(const auto& bank:partial_banks_)if(bank.view.data){
            roots::rax2::hierarchical::Counters c{};
            ck(cudaMemcpy(&c,bank.view.data,sizeof(c),cudaMemcpyDeviceToHost));
            out.unchanged_pairs+=c.unchanged_pairs;out.delta_pairs+=c.delta_pairs;
            out.eligible_pairs+=c.eligible_pairs;out.reused_experts+=c.reused_experts;
            out.selected_experts+=c.selected_experts;
        }
        return out;
    }
    bool allocate_partial_candidates(bool diagnostics=true){
        need(!active_&&!request_active_&&partial_banks_.empty(),"partial candidate boundary");
        if(!catalog_.partial_memo_budget||catalog_.compact||catalog_.heterogeneous)return false;
        const auto bytes=rt::routed_partial_memo_bytes(catalog_.specs.front().ready_plan);
        if(!bytes||bytes>catalog_.partial_memo_budget)return false;
        const auto n=std::min<std::size_t>(catalog_.specs.size(),mem::host_size(catalog_.partial_memo_budget)/bytes);
        partial_banks_.resize(catalog_.specs.size());
        // Spread initial candidates through the graph rather than
        // assuming that a particular model or layer is always hottest.
        for(std::size_t j=0;j<n;++j){
            const auto i=j*catalog_.specs.size()/n;
            auto& bank=partial_banks_[i];
            void* ptr=nullptr;const auto result=cudaMalloc(&ptr,bytes);
            if(result==cudaErrorMemoryAllocation){(void)cudaGetLastError();break;}
            ck(result);bank.view={ptr,bytes};partial_bytes_+=bytes;
            ck(cudaMemset(ptr,0,bytes));
            if(diagnostics){ck(cudaEventCreate(&bank.begin));ck(cudaEventCreate(&bank.end));}
            else bank.admitted=true;
        }
        std::cout<<"rax_hierarchical_candidates=yes bytes="<<partial_bytes_
            <<" tensors="<<partial_bytes_/bytes<<" budget_bytes="<<catalog_.partial_memo_budget
            <<" mode="<<(diagnostics?"diagnostic":"live_integer_delta")<<std::endl;
        return partial_bytes_!=0;
    }
    void begin_partial_trial(bool candidate){
        need(!active_&&!request_active_&&!partial_trial_,"partial trial boundary");
        partial_trial_=candidate?2:1;
        if(candidate){
            for(auto& bank:partial_banks_)if(bank.view.data)ck(cudaMemset(bank.view.data,0,bank.view.bytes));
            ck(cudaDeviceSynchronize());
        }
    }
    void end_partial_trial(){
        need(!active_&&!request_active_&&partial_trial_,"partial trial retirement");
        partial_trial_=0;
    }
    void admit_partial_candidates(bool exact){
        need(!active_&&!request_active_&&!partial_trial_,"partial admission boundary");
        for(std::size_t i=0;i<partial_banks_.size();++i){
            auto& bank=partial_banks_[i];if(!bank.view.data)continue;
            roots::rax2::hierarchical::Counters c{};
            ck(cudaMemcpy(&c,bank.view.data,sizeof(c),cudaMemcpyDeviceToHost));
            const bool faster=bank.baseline_calls&&bank.candidate_calls==bank.baseline_calls&&
                bank.baseline>0&&bank.candidate>0&&bank.candidate<bank.baseline*0.98;
            bank.admitted=exact&&faster&&(c.unchanged_pairs||c.delta_pairs);
            std::cout<<"rax_hierarchical_admission="<<(bank.admitted?"qualified":"rejected")
                <<" tensor="<<catalog_.specs[i].name<<" exact="<<(exact?"yes":"no")
                <<" baseline_ms="<<bank.baseline<<" candidate_ms="<<bank.candidate
                <<" unchanged_pairs="<<c.unchanged_pairs<<" delta_pairs="<<c.delta_pairs
                <<" reused_experts="<<c.reused_experts<<" compared_calls="<<bank.candidate_calls<<std::endl;
            if(!bank.admitted){partial_bytes_-=bank.view.bytes;release_partial(bank);continue;}
            ck(cudaEventDestroy(bank.begin));bank.begin=nullptr;
            ck(cudaEventDestroy(bank.end));bank.end=nullptr;
            // Never keep synthetic qualification activations in live cache.
            ck(cudaMemset(bank.view.data,0,bank.view.bytes));
        }
        if(partial_bytes_)ck(cudaDeviceSynchronize());
        partial_calls_=0;
        std::cout<<"rax_hierarchical_qualification="<<(partial_tensors()?"admitted":"disabled")
            <<" retained_bytes="<<partial_bytes_<<" retained_tensors="<<partial_tensors()<<std::endl;
    }
    void set_qualification_paths(bool memo,bool prepared){
        need(!active_&&!request_active_,"qualification path boundary");
        qualification_memo_=memo;prepared_reuse_enabled_=prepared;
    }
    std::uint64_t memo_slots()const noexcept{return memo_slots_;}
    std::uint64_t rcp_promotion_bytes()const noexcept{return rcp_promotion_bytes_;}
    std::uint64_t rcp_materialized_slots()const noexcept{return rcp_materialized_slots_;}
    std::uint64_t evictions()const noexcept{return evictions_;}
    std::uint64_t rebalance_batches()const noexcept{return rebalance_batches_;}
    bool adaptive_backfill()const noexcept{return catalog_.adaptive_backfill;}
    std::uint64_t ready_prefetch_bytes()const noexcept{return ready_prefetch_bytes_;}
    void retire_ready(){
        if(!ready_)return;
        need(!active_&&!request_active_&&!ready_retired_,"ready epoch retirement");
        (void)publish_pending(true);
        slots_ledger_.check(resident_);
        ready_->retire(used_);ready_retired_=true;
        std::cout<<"rax_moe_ready_retirement=yes retired_gpu_copies="<<used_
            <<" ram_ready_bytes="<<ram_stored_bytes_
            <<" memo_groups="<<ready_->group_count()<<" cumulative_retired_experts="<<ready_->retired()
            <<" gpu_to_ram_copy_bytes=0 packed_format="<<catalog_.packed_format()<<std::endl;
    }
    void report(){
        need(!active_&&!request_active_,"mapped report during request");
        // No extra uploads merely to improve the final counters. Drain
        // submitted work, but report any queued/unsubmitted demand.
        const auto drain=Clock::now();(void)publish_pending(true);final_drain_ms_=elapsed(drain);
        need(promotion_batches_==published_batches_&&
             std::size_t(std::count(requested_.begin(),requested_.end(),static_cast<unsigned char>(1)))==used_+queued_.size()&&
             used_+queued_.size()<=capacity_,"mapped publication accounting");
        slots_ledger_.check(resident_);
        need(!active_&&token_count_&&stats.nodes==token_count_*catalog_.specs.size()&&
             stats.slots==stats.nodes*slots&&stats.slots==host_slots_+gpu_slots_+memo_slots_&&
             operation_hits_<=operation_lookups_&&memo_slots_==operation_hits_*slots&&
             promoted_count_==used_+evictions_&&used_==slots_ledger_.size()&&used_<=capacity_&&
             used_==std::count(resident_.begin(),resident_.end(),static_cast<unsigned char>(1)),
             "mapped session byte/count conservation");
        for(const auto& spec:catalog_.specs)
            need(stats.by_tensor.at(spec.name)==token_count_,"mapped tensor coverage");
        std::cout<<"rax_moe_mapped_cache=yes native_nodes="<<stats.nodes<<" tokens="<<token_count_
            <<" selected_slots="<<stats.slots<<" gpu_slots="<<gpu_slots_<<" mapped_host_slots="<<host_slots_
            <<" memo_slots="<<memo_slots_<<" operation_memo_lookups="<<operation_lookups_
            <<" operation_memo_hits="<<operation_hits_
            <<" logical_mapped_selected_bytes="<<host_selected_bytes_<<" unique_host_requests_per_token_sum="<<distinct_host_uses_
            <<" promoted_experts="<<used_<<" gpu_evictions="<<evictions_<<" gpu_pool_bytes="<<capacity_*one_
            <<" adaptive_backfill="<<(catalog_.adaptive_backfill?"yes":"no")
            <<" rebalance_batches="<<rebalance_batches_<<" rebalance_ms="<<rebalance_ms_
            <<" elastic_workers="<<(catalog_.elastic_workers?"yes":"no")
            <<" online_worker_batches="<<worker_batches_<<" online_worker_replacements="<<worker_replacements_
            <<" async_demotion_batches="<<async_demotions_<<" compute_demotion_event_waits="<<demotion_waits_
            <<" worker_dma_batch_limit="<<(catalog_.elastic_workers?worker_dma_batch_:0)
            <<" gpu_populated_bytes="<<populated_bytes()<<" gpu_budget_bytes="<<capacity_*one_
            <<" original_omitted_bytes="<<catalog_.weight_bytes
            <<" bounded_payload_saving_bytes="<<catalog_.weight_bytes-capacity_*one_
            <<" uploaded_weight_bytes="<<promotion_bytes_<<" promotion_batches="<<promotion_batches_
            <<" rcp_promotion_source_bytes="<<rcp_promotion_bytes_<<" rcp_materialized_slots="<<rcp_materialized_slots_
            <<" compact_experts="<<compact_entries_<<" ram_stored_bytes="<<ram_stored_bytes_
            <<" metadata_upload_bytes="<<table_upload_bytes_<<" id_read_bytes="<<stats.id_read_bytes
            <<" extended_audit_bytes="<<token_count_*catalog_.specs.size()*3*sizeof(std::uint32_t)
            <<" status_read_bytes="<<stats.status_read_bytes<<" audit_reads="<<token_count_
            <<" adapter_projection_host_waits=0 token_boundary_audit_ms="<<audit_ms_
            <<" token_boundary_promotion_ms="<<promotion_ms_<<" dispatch_submit_ms="<<submit_ms_
            <<" async_promotions="<<(catalog_.async_promotions?"yes":"no")
            <<" published_batches="<<published_batches_<<" tokens_pending_at_entry="<<tokens_pending_at_entry_
            <<" tokens_pending_at_finish="<<pending_at_finish_
            <<" queued_unsubmitted_experts="<<queued_.size()
            <<" promotion_copy_lanes="<<(lane_?2:1)<<" second_lane_bytes="<<lane_bytes_
            <<" demand_ranked_backfill_batches="<<backfill_batches_
            <<" promotion_event_ms="<<promotion_event_ms_<<" final_drain_ms="<<final_drain_ms_
            <<" device_id_capture=yes no_future_ids=yes physical_traffic_measured=no"<<std::endl;
    }
};
