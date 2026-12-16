#pragma once
#ifdef ROOTS_LLAMA_LIVE_GRAPH
#include "roots-live-graph-hook.h"
#include "live-host-ffn.h"
#include "live-native-pair.h"
#include <algorithm>
#include <exception>
#include <memory>
#include <regex>
#include <unordered_map>
#include <set>
#include <vector>
#include <limits>
#include <chrono>
#include <cstring>
#include <functional>
#include <cuda.h>
struct roots_weight_pool;
extern "C" roots_weight_pool* roots_cuda_weight_pool_create(ggml_backend_buffer_type_t,size_t);
extern "C" void roots_cuda_weight_pool_destroy(roots_weight_pool*);
extern "C" bool roots_cuda_weight_pool_attach(ggml_backend_buffer_t,roots_weight_pool*);
extern "C" bool roots_cuda_weight_pool_stats(roots_weight_pool*,uint64_t*);
extern "C" ggml_backend_buffer_t roots_cuda_weight_vmm_alloc_pooled(ggml_backend_buffer_type_t,size_t,roots_weight_pool*);

namespace roots::llama_adapter {
struct live_global_pool {
    explicit live_global_pool(uint64_t cap):budget(cap){}
    uint64_t budget;
    std::shared_ptr<roots_weight_pool> pool;
    std::array<uint64_t,5> stats()const{
        std::array<uint64_t,5> out{};
        if(!pool||!roots_cuda_weight_pool_stats(pool.get(),out.data())||out[0]>budget)
            throw std::runtime_error("global physical budget invariant");
        return out;
    }
};
// A deliberately restricted model-wide catalog of dense block projections.
// GGML owns the model metadata and original immutable host storage; this
// owner owns distinct stable CUDA VMM reservations and mapped pages.
class live_paged_weights {
    struct piece {
        ggml_tensor* source=nullptr;
        ggml_backend_buffer_t original_buffer=nullptr;
        void* original_data=nullptr;
        const void* mapped_data=nullptr;
        ggml_context* metadata=nullptr;
        ggml_tensor* gpu=nullptr;
        uint64_t logical=0,extent=0,offset=0;
        bool bound=false;
        ~piece(){if(metadata)ggml_free(metadata);}
    };
    struct entry {
        ggml_backend_buffer_t buffer=nullptr;
        void* packed_host=nullptr;
        std::vector<std::unique_ptr<piece>> pieces;
        uint64_t charge=0,logical=0,last=0,extent=0;
        ~entry(){if(buffer)ggml_backend_buffer_free(buffer);if(packed_host)(void)cuMemFreeHost(packed_host);}
        entry()=default;
        entry(const entry&)=delete;
        entry& operator=(const entry&)=delete;
    };
    std::string mode_,pattern_,policy_;
    // Exact ordered dependencies from the current scheduler preflight.
    // No retained GGML graph or tensor pointers in the prediction index.
    std::vector<std::vector<size_t>> use_positions_;
    size_t planned_nodes_=0,consumed_nodes_=0;
    bool executing_plan_=false;
    uint64_t planned_graphs_=0,next_use_evictions_=0,unobserved_evictions_=0;
    bool native_pair_enabled_=false, pool_enabled_=false,dma_enabled_=false,prefetch_enabled_=false,native_ordered_=false;
    bool pack_enabled_=false,native_ffn_enabled_=false,native_plan_started_=false;
    bool batch_enabled_=false,resident_fast_enabled_=false,fast_active_=false,evict_batch_enabled_=false;
    bool auto_policy_=false,allow_qwen2_=false,resident_only_=false,resident_lean_=false;
    bool rct_catalog_=false; // explicit hybrid catalog; archive-backed and fixed tensors remain separately owned
    std::function<bool(ggml_backend_buffer_type_t,const ggml_tensor*)> rct_direct_;
    uint64_t rct_mapped_alias_bytes_=0,rct_direct_gpu_nodes_=0,rct_direct_host_nodes_=0,rct_ordered_graphs_=0;
    std::vector<std::vector<size_t>> lean_dependencies_;
    uint64_t lean_windows_=0;
    std::string architecture_,auto_strategy_;
    uint64_t eviction_batches_=0,eviction_batch_victims_=0;
    double eviction_rank_ms_=0;
    static constexpr uint64_t host_stage_limit_=512ull*1048576;
    uint64_t staged_host_bytes_=0,staged_pages_=0,stage_failures_=0;
    uint64_t dma_wire_bytes_=0,dma_copy_submissions_=0,batched_restores_=0,copy_submissions_saved_=0;
    uint64_t fast_graphs_=0,fast_windows_=0;
    std::unordered_map<const ggml_tensor*,size_t> native_consumers_;
    uint64_t individual_reserved_=0,catalog_tensors_=0;
    uint64_t window_limit_=0,max_node_charge_=0,pin_limit_=0,pin_charge_=0,pin_logical_=0;
    uint64_t pin_hits_=0,pin_restores_=0,pin_demotions_=0,prefetch_evictions_=0;
    bool pins_selected_=false;
    std::vector<size_t> pin_order_;
    std::vector<bool> pinned_;
    // The pool must outlive all catalog buffers. DMA is drained in the
    // owner destructor before entry destruction (also on exceptions).
    struct pool_deleter{void operator()(roots_weight_pool* p)const{roots_cuda_weight_pool_destroy(p);}};
    std::shared_ptr<roots_weight_pool> pool_;
    std::shared_ptr<live_global_pool> global_;
    uint64_t external_evictions_=0;
    live_paged_weights* peer_=nullptr; // linked only after both live contexts exist; no ownership
    uint64_t window_requests_=0,window_pressure_=0,window_reclaimed_=0;
    CUstream dma_=nullptr;
    CUcontext dma_context_=nullptr;
    CUdevice dma_device_{};
    bool dma_pending_=false;
    uint64_t dma_bytes_=0,dma_batches_=0,dma_fallback_bytes_=0,prefetch_bytes_=0,prefetch_hits_=0,prefetch_wasted_=0;
    double dma_wait_ms_=0;
    std::vector<bool> speculative_;
    std::array<uint64_t,5> pool_start_{};
    live_native_pair native_pair_;
    std::regex selector_;
    std::set<std::string> catalog_;
    int first_,count_;
    uint64_t budget_,reserved_=0,backed_=0,logical_=0,clock_=0;
    ggml_backend_dev_t device_=nullptr;
    ggml_backend_buffer_type_t host_=nullptr,device_buffer_=nullptr;
    std::array<llama_model_tensor_buft_override,2> overrides_{};
    std::vector<std::unique_ptr<entry>> entries_;
    std::unordered_map<ggml_backend_buffer_t,size_t> index_;
    std::exception_ptr failure_;
    uint64_t windows_=0,restores_=0,evictions_=0,hits_=0,restore_bytes_=0,evicted_bytes_=0;
    uint64_t start_logical_=0,peak_=0;
    std::set<size_t> observed_;
    roots_live_graph_hook hook_{this,check_cb,window_cb,prepare_cb,dispatch_cb,false};

    static bool overlap(uintptr_t a,uint64_t n,uintptr_t b,uint64_t m){
        if(n>UINTPTR_MAX-a||m>UINTPTR_MAX-b)throw std::overflow_error("tensor address extent");
        return a<b+m&&b<a+n;
    }
    static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
    const entry* find(const ggml_tensor* t,size_t* id=nullptr)const{
        unsigned depth=0;
        while(t){
            auto it=index_.find(t->buffer);
            if(it!=index_.end()){
                if(id)*id=it->second;
                return entries_[it->second].get();
            }
            t=t->view_src;
            if(++depth>32)throw std::runtime_error("paged view chain limit");
        }
        return nullptr;
    }
    static bool metadata_only(ggml_op op){
        return op==GGML_OP_NONE||op==GGML_OP_VIEW||op==GGML_OP_RESHAPE||
            op==GGML_OP_PERMUTE||op==GGML_OP_TRANSPOSE;
    }
    static bool read_only_consumer(ggml_op op){
        switch(op){
        case GGML_OP_MUL_MAT:case GGML_OP_ADD:case GGML_OP_SUB:
        case GGML_OP_MUL:case GGML_OP_DIV:case GGML_OP_GET_ROWS:
        case GGML_OP_ROPE:case GGML_OP_RMS_NORM:case GGML_OP_NORM:
        case GGML_OP_DUP:case GGML_OP_CONT:case GGML_OP_SCALE:
        case GGML_OP_REPEAT:case GGML_OP_CONCAT:return true;
        default:return metadata_only(op);
        }
    }
    static bool within(const ggml_tensor* t,const entry& e){
        if(!t||!t->data)return false;
        const auto addr=reinterpret_cast<uintptr_t>(t->data);
        for(const auto& p:e.pieces){
            const auto base=reinterpret_cast<uintptr_t>(p->gpu->data);
            if(addr>=base&&addr-base<=p->logical&&ggml_nbytes(t)<=p->logical-(addr-base))return true;
        }
        return false;
    }
    static bool exact_source(const ggml_tensor* t,const entry& e){
        for(const auto& p:e.pieces)if(t==p->source&&t->data==p->gpu->data)return true;
        return false;
    }
    // Projection mode accepts only plain dense matrix consumers.
    // Catalog mode additionally supports checked immutable read-only
    // consumers and metadata-only views, never writes into weight pages.
    // Reject a cross-backend scheduler copy before it can access an
    // unbacked VA. No hidden use through a view or a graph output.
    void check(ggml_backend_t backend,ggml_tensor* const* nodes,int n,
               ggml_tensor* const* inputs,int ni){
        require(n>=0&&ni>=0,"invalid graph dimensions");
        if(native_ffn_enabled_){
            if(native_plan_started_){native_consumers_.clear();native_plan_started_=false;}
            for(int i=0;i<ni;++i)++native_consumers_[inputs[i]];
            for(int i=0;i<n;++i){
                require(nodes[i]!=nullptr,"null FFN graph node");
                for(auto* src:nodes[i]->src)if(src)++native_consumers_[src];
                if(nodes[i]->view_src)++native_consumers_[nodes[i]->view_src];
            }
        }
        if(policy_=="next-use"){
            if(executing_plan_){
                require(consumed_nodes_==planned_nodes_,"incomplete prior paging plan");
                begin_plan();
            }
            if(use_positions_.size()!=entries_.size())use_positions_.assign(entries_.size(),{});
            require(size_t(n)<=1000000-planned_nodes_,"paging lookahead node limit");
        }
        for(int i=0;i<ni;++i)require(!find(inputs[i]),"paged weight copied across backend split");
        for(int i=0;i<n;++i){
            auto* t=nodes[i];
            require(t!=nullptr,"null graph node");
            if(auto* e=find(t))
                require(mode_=="weights"&&metadata_only(t->op)&&within(t,*e),
                    "paged weight is a writable graph output or unsupported view");
            for(int j=0;j<GGML_MAX_SRC;++j){
                const auto* src=t->src[j];
                if(auto* e=find(src)){
                    if(mode_=="weights")
                        require(within(src,*e)&&read_only_consumer(t->op)&&
                            (metadata_only(t->op)||ggml_backend_get_device(backend)==device_),
                            "unsupported catalog weight consumer");
                    else
                        require(exact_source(src,*e)&&!src->view_src&&
                            src->buffer==e->buffer&&t->op==GGML_OP_MUL_MAT&&j==0&&
                            ggml_backend_get_device(backend)==device_,
                            "unsupported live paged weight consumer");
                }
            }
            if(policy_=="next-use"){
                uint64_t charge=0;
                const auto ids=dependencies(nodes+i,1);
                if(resident_lean_)lean_dependencies_.emplace_back(ids.begin(),ids.end());
                for(auto id:ids){
                    use_positions_[id].push_back(planned_nodes_+size_t(i));
                    require(entries_[id]->charge<=UINT64_MAX-charge,"node charge overflow");charge+=entries_[id]->charge;
                }
                max_node_charge_=std::max(max_node_charge_,charge);
            }
        }
        if(policy_=="next-use")planned_nodes_+=size_t(n);
    }
    void begin_plan(){
        use_positions_.assign(entries_.size(),{});
        planned_nodes_=consumed_nodes_=0;executing_plan_=false;max_node_charge_=0;
        lean_dependencies_.clear();
        fast_active_=false;hook_.ordered_only=mode_=="native"&&native_ordered_;
    }
    size_t next_distance(size_t id)const{
        const auto& positions=use_positions_[id];
        if(positions.empty())return std::numeric_limits<size_t>::max();
        auto it=std::lower_bound(positions.begin(),positions.end(),consumed_nodes_);
        // Current graph's remaining uses are exact. Across the graph
        // boundary, use a cyclic estimate, not a guarantee about the next
        // graph (prefill and decode can differ).
        if(it!=positions.end())return *it-consumed_nodes_;
        return planned_nodes_-consumed_nodes_+positions.front();
    }
    const piece* rct_direct_piece(const ggml_tensor* t,size_t* id=nullptr)const{
        if(!rct_catalog_||!rct_direct_||!t||t->op!=GGML_OP_MUL_MAT||!t->src[0])return nullptr;
        const auto* e=find(t->src[0],id);
        if(!e||!rct_direct_(device_buffer_,t))return nullptr;
        for(const auto& m:e->pieces)
            if(m->mapped_data&&m->source==t->src[0]&&m->source->data==m->gpu->data&&
               m->logical==ggml_nbytes(t->src[0]))return m.get();
        return nullptr;
    }
    std::set<size_t> dependencies(ggml_tensor* const* nodes,int n)const{
        std::set<size_t> ids;
        for(int i=0;i<n;++i){
            size_t id=0;
            if(find(nodes[i],&id))ids.insert(id);
            const auto* direct=rct_direct_piece(nodes[i]);
            for(int j=0;j<GGML_MAX_SRC;++j){
                const auto* src=nodes[i]->src[j];
                if(j==0&&direct)continue;
                if(find(src,&id))ids.insert(id);
            }
        }
        return ids;
    }
    bool pinned(size_t id)const noexcept{return pins_selected_&&pinned_[id];}
    void select_pins(){
        if(!pin_limit_)return;
        require(max_node_charge_<=budget_,"single graph dependency exceeds physical budget");
        const auto cap=std::min(pin_limit_,budget_-max_node_charge_);
        if(!pins_selected_){
            std::vector<size_t> candidates;
            for(size_t i=0;i<entries_.size();++i)if(!use_positions_[i].empty())candidates.push_back(i);
            if(candidates.empty())return;
            auto score=[&](size_t i){
                return static_cast<long double>(use_positions_[i].size())*
                    static_cast<long double>(entries_[i]->logical)/entries_[i]->charge;
            };
            std::sort(candidates.begin(),candidates.end(),[&](size_t a,size_t b){
                const auto sa=score(a),sb=score(b);
                if(sa!=sb)return sa>sb;
                if(entries_[a]->logical!=entries_[b]->logical)return entries_[a]->logical>entries_[b]->logical;
                return a<b;
            });
            pinned_.assign(entries_.size(),false);
            for(auto id:candidates){
                const auto& e=*entries_[id];
                if(e.charge>cap-pin_charge_)continue;
                pinned_[id]=true;pin_order_.push_back(id);pin_charge_+=e.charge;pin_logical_+=e.logical;
            }
            pins_selected_=true;
            std::cout<<"live_page_pin_setup requested_bytes="<<pin_limit_<<" reserved_pin_bytes="<<pin_charge_
                <<" logical_pin_bytes="<<pin_logical_<<" pinned_tensors="<<pin_order_.size()<<std::endl;
        }
        // If a later graph has a bigger operation, demote lowest ranked
        // pinned tensors, without changing their physical mappings.
        while(pin_charge_>cap){
            const auto id=pin_order_.back();pin_order_.pop_back();pinned_[id]=false;
            pin_charge_-=entries_[id]->charge;pin_logical_-=entries_[id]->logical;++pin_demotions_;
        }
    }
    uint64_t window_cap()const noexcept{
        auto available=budget_-pin_charge_;
        auto cap=window_limit_?window_limit_:(prefetch_enabled_?available/2:available);
        return std::min(available,std::max(cap,max_node_charge_));
    }
    bool full_ffn(ggml_backend_t backend,ggml_tensor* const* nodes,int n)const{
        if(!native_ffn_enabled_||!native_pair_.eligible_ffn(backend,device_,device_buffer_,nodes,n))return false;
        for(int i=0;i<2;++i){auto it=native_consumers_.find(nodes[i]);
            if(it==native_consumers_.end()||it->second!=1||(nodes[i]->flags&GGML_TENSOR_FLAG_OUTPUT))return false;}
        return true;
    }
    int window(ggml_backend_t backend,ggml_tensor* const* nodes,int n){
        require(n>0,"empty paged graph window");
        select_pins();native_plan_started_=true;
        if(resident_fast_enabled_&&!executing_plan_){
            // Preflight has collected every split. No page can change
            // backing while this graph executes on the ordinary streams.
            fast_active_=!dma_pending_;
            for(size_t i=0;i<entries_.size()&&fast_active_;++i)
                if(!use_positions_[i].empty()&&roots_cuda_weight_vmm_backed(entries_[i]->buffer)!=entries_[i]->charge)fast_active_=false;
            hook_.ordered_only=fast_active_;
            if(fast_active_){++fast_graphs_;if(resident_lean_)verify();}
        }
        if(fast_active_&&!native_pair_enabled_)return n;
        std::set<size_t> required;
        uint64_t bytes=0;
        const auto cap=window_cap();
        int at=0;
        for(;at<n;++at){
            if(full_ffn(backend,nodes+at,n-at)){
                const int count=native_pair_.ffn_nodes();
                auto ids=dependencies(nodes+at,count);uint64_t charge=0;
                for(auto id:ids)if(!pinned(id))charge+=entries_[id]->charge;
                if(charge<=cap){if(at)return at;return count;}
            }
            if(native_pair_enabled_&&native_pair_.eligible(backend,device_,device_buffer_,nodes+at,n-at)){
                auto pair_ids=dependencies(nodes+at,2);
                uint64_t pair_charge=0;for(auto id:pair_ids)if(!pinned(id))pair_charge+=entries_[id]->charge;
                if(pair_charge<=cap){if(at)return at;return 2;}
            }
            auto ids=dependencies(nodes+at,1);
            uint64_t add=0;
            for(auto id:ids)if(!required.count(id)&&!pinned(id))add+=entries_[id]->charge;
            if(add>cap-bytes){
                // A single operation may exceed an explicitly reduced
                // window limit. It still must fit the full physical cap.
                if(at==0&&add<=budget_-pin_charge_)return 1;
                break;
            }
            required.insert(ids.begin(),ids.end());
            bytes+=add;
        }
        require(at>0,"single graph operation exceeds paged budget");
        return at;
    }
    void verify()const{
        uint64_t physical=0,logical=0;
        for(const auto& p:entries_){
            const auto& e=*p;
            for(const auto& m:e.pieces)require(m->bound&&m->source->buffer==e.buffer&&m->source->data==m->gpu->data,
                "paged virtual binding changed");
            auto n=roots_cuda_weight_vmm_backed(e.buffer);
            require(n==0||n==e.charge,"partial physical tensor backing");
            physical+=n;if(n)logical+=e.logical;
        }
        require(physical==backed_&&logical==logical_&&physical<=budget_,"paged capacity invariant");
        if(pool_){std::array<uint64_t,5> stats{};require(roots_cuda_weight_pool_stats(pool_.get(),stats.data())&&(global_?stats[1]>=backed_:stats[1]==backed_)&&stats[0]<=(global_?global_->budget:budget_),"pooled physical capacity invariant");}
    }
    void evict(entry& e){
        require(!dma_pending_,"cannot evict while DMA in flight");
        const auto id=index_.at(e.buffer);
        if(speculative_[id]){prefetch_wasted_+=e.logical;speculative_[id]=false;}
        require(roots_cuda_weight_vmm_backed(e.buffer)==e.charge,"evict of absent page");
        require(roots_cuda_weight_vmm_resident(e.buffer,false)&&
                !roots_cuda_weight_vmm_backed(e.buffer),"paged unmap failed");
        backed_-=e.charge;logical_-=e.logical;++evictions_;evicted_bytes_+=e.logical;
    }
    static void cuda_check(CUresult code,const char* message){roots::memory::native_cuda_check(code,message);}
    void init_dma(){
        if(dma_)return;
        CUcontext current=nullptr;
        cuda_check(cuCtxGetCurrent(&current),"paging DMA current context");
        require(current!=nullptr,"paging DMA context unavailable");
        cuda_check(cuCtxGetDevice(&dma_device_),"paging DMA device");
        cuda_check(cuDevicePrimaryCtxRetain(&dma_context_,dma_device_),"paging DMA retain context");
        if(dma_context_!=current){
            (void)cuDevicePrimaryCtxRelease(dma_device_);dma_context_=nullptr;
            throw std::runtime_error("paging DMA requires primary context");
        }
        cuda_check(cuStreamCreate(&dma_,CU_STREAM_NON_BLOCKING),"paging DMA stream");
    }
    bool pinned_source(const entry& e)const{
        if(e.packed_host)return true;
        for(const auto& p:e.pieces){
            unsigned type=0;
            if(cuPointerGetAttribute(&type,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                   reinterpret_cast<CUdeviceptr>(p->original_data))!=CUDA_SUCCESS||type!=CU_MEMORYTYPE_HOST)return false;
        }
        return true;
    }
    void wait_dma(){
        if(!dma_pending_)return;
        const auto start=std::chrono::steady_clock::now();
        cuda_check(cuStreamSynchronize(dma_),"paging DMA publication");
        dma_pending_=false;++dma_batches_;
        dma_wait_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    }
    void restore(entry& e,bool async=false){
        require(e.charge<=budget_-backed_&&!roots_cuda_weight_vmm_backed(e.buffer),"paged admission capacity");
        require(roots_cuda_weight_vmm_resident(e.buffer,true)&&
                roots_cuda_weight_vmm_backed(e.buffer)==e.charge,"paged map failed");
        // Source remains immutable. Synchronous publication of payload and
        // zero padding precedes execution on the independent GGML stream.
        if(async){
            init_dma();
            dma_pending_=true;
            if(e.packed_host){
                const auto addr=reinterpret_cast<CUdeviceptr>(ggml_backend_buffer_get_base(e.buffer));
                cuda_check(cuMemcpyHtoDAsync(addr,e.packed_host,e.extent,dma_),"packed page DMA payload");
                dma_wire_bytes_+=e.extent;++dma_copy_submissions_;++batched_restores_;
                copy_submissions_saved_+=e.pieces.size()-1;
            }else{
                for(const auto& p:e.pieces){
                    const auto addr=reinterpret_cast<CUdeviceptr>(p->gpu->data);
                    require(p->extent>=p->logical,"paging DMA tensor extent");
                    if(p->extent>p->logical)cuda_check(cuMemsetD8Async(addr+p->logical,0,p->extent-p->logical,dma_),"paging DMA padding");
                    cuda_check(cuMemcpyHtoDAsync(addr,p->original_data,p->logical,dma_),"paging DMA payload");
                    dma_wire_bytes_+=p->logical;++dma_copy_submissions_;
                }
            }
            dma_bytes_+=e.logical;
        }else{
            wait_dma();
            ggml_backend_buffer_clear(e.buffer,0);
            for(const auto& p:e.pieces)ggml_backend_tensor_set(p->gpu,p->original_data,0,p->logical);
            if(dma_enabled_)dma_fallback_bytes_+=e.logical;
        }
        backed_+=e.charge;logical_+=e.logical;restore_bytes_+=e.logical;++restores_;
        peak_=std::max(peak_,backed_);
    }
    void prepare(ggml_backend_t,ggml_tensor* const* nodes,int n){
        wait_dma();
        auto required=dependencies(nodes,n);
        if(policy_=="next-use"){
            require(n>0&&size_t(n)<=planned_nodes_-consumed_nodes_,"paging plan cursor mismatch");
            if(!executing_plan_){executing_plan_=true;++planned_graphs_;}
            const size_t end=consumed_nodes_+size_t(n);
            // Validate all runtime window dependencies against the preflight
            // before allowing them to drive eviction.
            if(fast_active_&&resident_lean_){
                require(lean_dependencies_.size()==planned_nodes_,"resident lean preflight coverage");
                std::set<size_t> expected;
                for(size_t j=consumed_nodes_;j<end;++j)
                    expected.insert(lean_dependencies_[j].begin(),lean_dependencies_[j].end());
                require(expected==required,"resident lean dependency mismatch");
            }else for(size_t id=0;id<entries_.size();++id){
                const auto& positions=use_positions_[id];
                const auto it=std::lower_bound(positions.begin(),positions.end(),consumed_nodes_);
                const bool expected=it!=positions.end()&&*it<end;
                require(expected==(required.count(id)!=0),"paging lookahead dependency mismatch");
            }
            consumed_nodes_=end;
        }
        // Direct projections and dependency-free windows cannot trigger
        // weight promotions. The earlier cursor check still applies.
        if(rct_catalog_&&required.empty()){++windows_;return;}
        uint64_t missing=0;
        for(auto id:required){
            auto& e=*entries_[id];
            if(!roots_cuda_weight_vmm_backed(e.buffer))missing+=e.charge;
        }
        if(fast_active_){require(missing==0&&!dma_pending_,"resident graph lost weight backing");++fast_windows_;}
        if(resident_only_)require(missing<=budget_-backed_,"resident-only would require eviction");
        if(fast_active_&&resident_lean_){
            // The complete catalog was verified at graph entry. Nothing
            // can change mappings in this local, non-prefetch fast graph.
            for(auto id:required){auto& e=*entries_[id];++hits_;e.last=++clock_;observed_.insert(id);}
            ++windows_;++lean_windows_;
            if(consumed_nodes_==planned_nodes_)verify();
            return;
        }
        if(evict_batch_enabled_&&missing>budget_-backed_){
            const auto start=std::chrono::steady_clock::now();
            std::vector<size_t> victims;
            for(size_t i=0;i<entries_.size();++i)if(!required.count(i)&&!pinned(i)&&roots_cuda_weight_vmm_backed(entries_[i]->buffer))victims.push_back(i);
            // Exactly the iterative next-use comparator, with index as
            // final tie-break (the original loop selects first index).
            std::sort(victims.begin(),victims.end(),[&](size_t a,size_t b){
                auto da=next_distance(a),db=next_distance(b);
                if(da!=db)return da>db;
                const auto& x=*entries_[a];const auto& y=*entries_[b];
                if(x.charge!=y.charge)return x.charge>y.charge;
                if(x.last!=y.last)return x.last<y.last;
                return a<b;
            });
            eviction_rank_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            ++eviction_batches_;
            for(auto id:victims){
                if(missing<=budget_-backed_)break;
                ++next_use_evictions_;++eviction_batch_victims_;
                if(use_positions_[id].empty())++unobserved_evictions_;
                evict(*entries_[id]);
            }
            require(missing<=budget_-backed_,"batched eviction capacity");
        }
        while(missing>budget_-backed_){
            entry* victim=nullptr;
            size_t victim_id=0,distance=0;
            for(size_t i=0;i<entries_.size();++i){
                auto& e=*entries_[i];
                if(required.count(i)||pinned(i)||!roots_cuda_weight_vmm_backed(e.buffer))continue;
                if(policy_=="next-use"){
                    auto next=next_distance(i);
                    if(!victim||next>distance||
                       (next==distance&&(e.charge>victim->charge||
                        (e.charge==victim->charge&&e.last<victim->last)))){
                        victim=&e;victim_id=i;distance=next;
                    }
                }else if(!victim||e.last<victim->last)victim=&e;
            }
            require(victim!=nullptr,"paged budget cannot admit window");
            if(policy_=="next-use"){
                ++next_use_evictions_;
                if(use_positions_[victim_id].empty())++unobserved_evictions_;
            }
            evict(*victim);
        }
        if(peer_){
            // Both sessions are run serially, and the prior slice or
            // prefill has retired before entering this graph. Local
            // eviction is complete; reclaim only the actual deficit.
            ++window_requests_;
            auto stats=global_->stats();
            require(stats[1]==backed_+peer_->backed_,"global window mapping mismatch");
            if(missing>global_->budget-stats[1]){
                const auto deficit=missing-(global_->budget-stats[1]);
                const auto before=peer_->backed_;
                require(deficit<=before,"global window deficit exceeds inactive backing");
                ++window_pressure_;
                peer_->trim_inactive(before-deficit);
                require(peer_->backed_<=before-deficit,"global reclaim incomplete");
                window_reclaimed_+=before-peer_->backed_;
            }
            require(missing<=global_->budget-global_->stats()[1],"global window admission capacity");
        }
        for(auto id:required){
            auto& e=*entries_[id];
            if(!roots_cuda_weight_vmm_backed(e.buffer)){restore(e,dma_enabled_&&pinned_source(e));if(pinned(id))++pin_restores_;}
            else{++hits_;if(pinned(id))++pin_hits_;}
            if(speculative_[id]){++prefetch_hits_;speculative_[id]=false;}
            e.last=++clock_;observed_.insert(id);
        }
        wait_dma(); // all current window inputs must be published
        ++windows_;verify();
        if(prefetch_enabled_)prefetch_next(required);
    }
    void prefetch_next(const std::set<size_t>& required){
        // Upcoming consumers from this graph only. Plan one bounded
        // next window by ordered first use; no blind whole-model reads.
        if(consumed_nodes_>=planned_nodes_)return;
        std::vector<std::pair<size_t,size_t>> upcoming;
        for(size_t id=0;id<entries_.size();++id){
            const auto& uses=use_positions_[id];
            auto it=std::lower_bound(uses.begin(),uses.end(),consumed_nodes_);
            if(it!=uses.end())upcoming.emplace_back(*it,id);
        }
        std::sort(upcoming.begin(),upcoming.end());
        const auto cap=window_cap();
        uint64_t next_bytes=0;
        std::set<size_t> protect=required;
        std::vector<size_t> candidates;
        for(auto item:upcoming){
            auto id=item.second;auto& e=*entries_[id];
            if(!pinned(id)){
                if(e.charge>cap-next_bytes)break;
                next_bytes+=e.charge;
            }
            protect.insert(id);
            if(!roots_cuda_weight_vmm_backed(e.buffer)&&pinned_source(e))candidates.push_back(id);
        }
        // All retirements occur BEFORE any DMA submission. Preserve both
        // the current window and the anticipated next window's residents.
        // Never evict a nearer future consumer to prefetch a farther one.
        std::vector<size_t> victims;
        for(size_t i=0;i<entries_.size();++i)
            if(!protect.count(i)&&!pinned(i)&&roots_cuda_weight_vmm_backed(entries_[i]->buffer))
                victims.push_back(i);
        std::sort(victims.begin(),victims.end(),[&](size_t a,size_t b){
            auto da=next_distance(a),db=next_distance(b);
            if(da!=db)return da>db;
            return entries_[a]->charge>entries_[b]->charge;
        });
        uint64_t planned=0,freed=0;
        size_t victim_count=0;
        std::vector<size_t> selected;
        for(auto id:candidates){
            auto& e=*entries_[id];
            size_t take=victim_count;
            uint64_t extra=freed;
            while(e.charge>budget_-backed_+extra-planned&&take<victims.size()&&
                  next_distance(victims[take])>next_distance(id)){
                extra+=entries_[victims[take]]->charge;++take;
            }
            if(e.charge>budget_-backed_+extra-planned)continue;
            victim_count=take;freed=extra;planned+=e.charge;selected.push_back(id);
        }
        for(size_t i=0;i<victim_count;++i){
            auto id=victims[i];++next_use_evictions_;++prefetch_evictions_;
            if(use_positions_[id].empty())++unobserved_evictions_;
            evict(*entries_[id]);
        }
        for(auto id:selected){
            auto& e=*entries_[id];
            restore(e,true);if(pinned(id))++pin_restores_;
            speculative_[id]=true;prefetch_bytes_+=e.logical;
        }
        // No wait here: current compute can overlap the copy stream.
        // Next prepare joins before reading or evicting the new mappings.
    }
    static bool check_cb(void* p,ggml_backend_t b,ggml_tensor* const* n,int c,
                         ggml_tensor* const* i,int ni)noexcept{
        auto& self=*static_cast<live_paged_weights*>(p);
        try{self.check(b,n,c,i,ni);return true;}catch(...){self.failure_=std::current_exception();return false;}
    }
    static int window_cb(void* p,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& self=*static_cast<live_paged_weights*>(p);
        try{return self.window(b,n,c);}catch(...){self.failure_=std::current_exception();return -1;}
    }
    static bool prepare_cb(void* p,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& self=*static_cast<live_paged_weights*>(p);
        try{self.prepare(b,n,c);return true;}catch(...){self.failure_=std::current_exception();return false;}
    }
    static int dispatch_cb(void* p,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& self=*static_cast<live_paged_weights*>(p);
        try{
            if(c==self.native_pair_.ffn_nodes()&&self.full_ffn(b,n,c)){self.native_pair_.run_ffn(b,n);return 1;}
            if(!self.native_pair_enabled_||c!=2||!self.native_pair_.eligible(b,self.device_,self.device_buffer_,n,c))return 0;
            self.native_pair_.run(b,n,self.native_ordered_);return 1;
        }catch(...){self.failure_=std::current_exception();return -1;}
    }
public:
    live_paged_weights(std::string mode,int first,int count,uint64_t budget,bool native_pair=false,
                       const std::vector<std::string>& catalog={},std::string policy="lru",
                       bool pool=false,bool dma=false,bool prefetch=false,uint64_t window=0,bool ordered=false,uint64_t pin=0,bool pack=false,bool ffn=false,std::shared_ptr<live_global_pool> global={},std::string down_route="generic",bool ffn_profile=false,bool batch=false,bool resident_fast=false,std::string gate_route="block",bool evict_batch=false,bool auto_policy=false,bool allow_qwen2=false,bool resident_only=false,bool resident_lean=false)
        :mode_(std::move(mode)),policy_(std::move(policy)),native_pair_enabled_(native_pair),
         pool_enabled_(pool),dma_enabled_(dma),prefetch_enabled_(prefetch),native_ordered_(ordered),
         pack_enabled_(pack),native_ffn_enabled_(ffn),batch_enabled_(batch),resident_fast_enabled_(resident_fast),window_limit_(window),pin_limit_(pin),global_(std::move(global)),catalog_(catalog.begin(),catalog.end()),first_(first),count_(count),budget_(budget){
        native_pair_.set_down_route(std::move(down_route));
        native_pair_.set_profile(ffn_profile);
        native_pair_.set_gate_route(std::move(gate_route));evict_batch_enabled_=evict_batch;
        auto_policy_=auto_policy;allow_qwen2_=allow_qwen2;resident_only_=resident_only;resident_lean_=resident_lean;
        require((!resident_only_&&!resident_lean_)||(auto_policy_&&resident_fast_enabled_&&!global_&&!prefetch_enabled_&&!pin_limit_&&!native_pair_enabled_),"invalid resident-only/lean route");
        hook_.ordered_only=mode_=="native"&&native_ordered_;
    }
    ~live_paged_weights(){
        if(dma_context_){
            if(cuCtxPushCurrent(dma_context_)!=CUDA_SUCCESS)std::abort();
            if(dma_&&cuStreamSynchronize(dma_)!=CUDA_SUCCESS)std::abort();
            if(dma_)(void)cuStreamDestroy(dma_);
            CUcontext popped=nullptr;
            if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::abort();
            (void)cuDevicePrimaryCtxRelease(dma_device_);
        }
    }
    // RCT uses the same dense graph pager, but its immutable catalog
    // excludes archive-backed tensors and permits separately resident
    // embeddings/norms/output. No pooled idle physical allocation: owner
    // cap reductions must actually release VRAM to other clients.
    void enable_rct_catalog(){
        require(mode_=="weights"&&!pool_enabled_&&!global_&&!pin_limit_&&!native_pair_enabled_&&
            !native_ffn_enabled_&&!auto_policy_&&policy_=="next-use","RCT pager configuration");
        rct_catalog_=true;
    }
    void configure(llama_model_params& mp,ggml_backend_dev_t device){
        require(device&&budget_,"paged device or budget missing");
        device_=device;
        host_=ggml_backend_dev_host_buffer_type(device);
        device_buffer_=ggml_backend_dev_buffer_type(device);
        require(host_&&device_buffer_,"paged CUDA buffer types unavailable");
        if(mode_=="native"){require(native_pair_enabled_,"native-only mode needs native dispatch");return;}
        if(mode_=="ffn"){
            pattern_="^blk\\.(";
            for(int i=0;i<count_;++i){if(i)pattern_+="|";pattern_+=std::to_string(first_+i);}
            pattern_+=")\\.ffn_(gate|up|down)\\.weight$";
        }else if(mode_=="model"){
            // Model-wide eligible dense block projections, not tied
            // embeddings, normalization, bias, expert, or KV storage.
            pattern_="^blk\\.[0-9]+\\.(ffn_(gate|up|down)|attn_(q|k|v|qkv|output))\\.weight$";
        }else if(mode_=="weights"){
            require(!catalog_.empty()&&catalog_.size()<=4096,"missing or oversized stock GPU catalog");
            pattern_="^(";
            bool first=true;
            for(const auto& name:catalog_){
                if(!first)pattern_+="|";
                first=false;
                for(char ch:name){
                    if(std::string("\\.^$|()[]{}*+?").find(ch)!=std::string::npos)pattern_+="\\";
                    pattern_+=ch;
                }
            }
            pattern_+=")$";
        }else throw std::invalid_argument("unknown paged mode");
        selector_=std::regex(pattern_);
        overrides_[0]={pattern_.c_str(),host_};overrides_[1]={nullptr,nullptr};
        mp.tensor_buft_overrides=overrides_.data();
    }
    void bind(llama_model* model,int gpu_layers){
        char arch[64]={},experts[64]={};
        require(llama_model_meta_val_str(model,"general.architecture",arch,sizeof(arch))>0,"paged model architecture unavailable");
        architecture_=arch;
        require(architecture_=="gemma4"||(allow_qwen2_&&architecture_=="qwen2"&&mode_=="weights"&&!global_&&!native_pair_enabled_)||
            (rct_catalog_&&(architecture_=="llama"||architecture_=="mistral3"||architecture_=="qwen2")),
            "paged mode supports dense Gemma4 or explicitly enabled dense Qwen2 weights");
        const auto expert_key=architecture_+".expert_count";
        int n=llama_model_meta_val_str(model,expert_key.c_str(),experts,sizeof(experts));
        require(n<0||std::strcmp(experts,"0")==0,"paged expert model unsupported");
        require(mode_=="weights"?gpu_layers>0:gpu_layers>llama_model_n_layer(model),
            "projection paging requires full offload; catalog paging requires GPU layers");
        if(mode_=="native")return;
        if(global_){
            if(!global_->pool)global_->pool=std::shared_ptr<roots_weight_pool>(
                roots_cuda_weight_pool_create(device_buffer_,global_->budget),pool_deleter{});
            pool_=global_->pool;require(bool(pool_),"global weight pool creation failed");
        }else if(pool_enabled_){
            pool_=std::shared_ptr<roots_weight_pool>(roots_cuda_weight_pool_create(device_buffer_,budget_),pool_deleter{});
            require(bool(pool_),"weight pool creation failed");
        }
        if(mode_=="ffn")require(first_+count_<=llama_model_n_layer(model),"paged layer range");
        // Reserve each VA one at a time. The initialization mapping is
        // immediately retired, so even total reservations larger than the
        // physical budget do not require simultaneous physical backing.
        std::set<std::string> selected_names;
        std::set<ggml_tensor*> selected_sources;
        std::vector<std::unique_ptr<piece>> pieces;
        for(const auto& item:model->tensors_by_name){
            if(!std::regex_match(item.first,selector_))continue;
            selected_names.insert(item.first);
            auto* src=item.second;
            if(mode_=="weights"&&selected_sources.count(src))continue;
            selected_sources.insert(src);
            require(src&&src->data&&src->buffer&&!src->view_src&&!src->extra&&
                ggml_is_contiguous(src)&&src->ne[0]>0&&src->ne[1]>0&&
                (mode_=="weights"||(src->ne[2]==1&&src->ne[3]==1))&&
                ggml_backend_buffer_get_type(src->buffer)==host_&&
                ggml_backend_buffer_is_host(src->buffer)&&
                ggml_backend_buffer_get_usage(src->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                "unsupported paged source layout");
            const auto bytes=ggml_nbytes(src);
            require(bytes>0,"empty paged tensor");
            // Reject tied or aliased source storage. Rebinding only one
            // alias would not be a complete ownership contract.
            for(const auto& other:model->tensors_by_name){
                auto* t=other.second;
                if(!t||!t->data||t->buffer!=src->buffer)continue;
                if(&other==&item||(mode_=="weights"&&t==src&&catalog_.count(other.first)))continue;
                require(!overlap(reinterpret_cast<uintptr_t>(src->data),bytes,
                    reinterpret_cast<uintptr_t>(t->data),ggml_nbytes(t)),"aliased paged source");
            }
            auto m=std::make_unique<piece>();
            m->source=src;m->original_buffer=src->buffer;m->original_data=src->data;m->logical=bytes;
            if(rct_catalog_){
                CUdeviceptr alias=0;CUmemorytype kind{};
                const auto addr=reinterpret_cast<CUdeviceptr>(src->data);
                if(cuPointerGetAttribute(&kind,CU_POINTER_ATTRIBUTE_MEMORY_TYPE,addr)==CUDA_SUCCESS&&kind==CU_MEMORYTYPE_HOST&&
                   cuPointerGetAttribute(&alias,CU_POINTER_ATTRIBUTE_DEVICE_POINTER,addr)==CUDA_SUCCESS&&alias&&alias%4==0){
                    m->mapped_data=reinterpret_cast<const void*>(alias);rct_mapped_alias_bytes_+=bytes;
                }
            }
            m->extent=ggml_backend_buft_get_alloc_size(device_buffer_,src);
            const auto charge=roots_cuda_weight_vmm_size(device_buffer_,m->extent);
            require(m->extent>=bytes&&charge&&charge<=budget_&&charge<=UINT64_MAX-individual_reserved_,"individual paged tensor exceeds budget");
            individual_reserved_+=charge;
            pieces.push_back(std::move(m));
        }
        catalog_tensors_=pieces.size();
        require(catalog_tensors_&&(mode_!="ffn"||catalog_tensors_==size_t(count_)*3),"incomplete paged tensor catalog");
        // Pack only small tensors into one VMM granule. Group by block
        // prefix to keep related consumers close; large weights remain
        // separate. All member offsets meet the backend alignment.
        const auto gran=roots_cuda_weight_vmm_size(device_buffer_,1);
        const auto alignment=ggml_backend_buft_get_alignment(device_buffer_);
        require(gran&&alignment&&gran>=alignment,"invalid VMM packing alignment");
        auto block=[](const piece& m){
            std::string name=ggml_get_name(m.source);
            if(name.compare(0,4,"blk.")==0){auto end=name.find('.',4);if(end!=std::string::npos)return name.substr(0,end);}
            return std::string("global");
        };
        if(pack_enabled_)std::stable_sort(pieces.begin(),pieces.end(),[&](const auto& a,const auto& b){
            auto x=block(*a),y=block(*b);
            if(x!=y)return x<y;
            return a->extent>b->extent;
        });
        std::vector<std::unique_ptr<entry>> groups;
        for(auto& m:pieces){
            entry* target=nullptr;
            uint64_t offset=0;
            if(pack_enabled_&&m->extent<=gran/2){
                for(auto& group:groups){
                    if(group->extent>gran||group->pieces.front()->extent>gran/2||block(*group->pieces.front())!=block(*m))continue;
                    const auto at=((group->extent+alignment-1)/alignment)*alignment;
                    if(at<=gran&&m->extent<=gran-at){target=group.get();offset=at;break;}
                }
            }
            if(!target){groups.push_back(std::make_unique<entry>());target=groups.back().get();}
            m->offset=offset;target->extent=offset+m->extent;target->logical+=m->logical;
            target->pieces.push_back(std::move(m));
        }
        for(auto& e:groups){
            e->charge=roots_cuda_weight_vmm_size(device_buffer_,e->extent);
            require(e->charge&&e->charge<=budget_,"packed page exceeds budget");
            e->buffer=global_?roots_cuda_weight_vmm_alloc_pooled(device_buffer_,e->extent,pool_.get()):roots_cuda_weight_vmm_alloc(device_buffer_,e->extent);
            require(e->buffer&&roots_cuda_weight_vmm_backed(e->buffer)==e->charge,"paged VA allocation failed");
            ggml_backend_buffer_set_usage(e->buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for(auto& m:e->pieces){
                ggml_init_params params{};params.mem_size=ggml_tensor_overhead();params.no_alloc=true;
                m->metadata=ggml_init(params);require(m->metadata,"paged metadata allocation failed");
                m->gpu=ggml_dup_tensor(m->metadata,m->source);require(m->gpu,"paged tensor allocation failed");
                auto* at=static_cast<char*>(ggml_backend_buffer_get_base(e->buffer))+m->offset;
                require(ggml_backend_tensor_alloc(e->buffer,m->gpu,at)==GGML_STATUS_SUCCESS&&!m->gpu->extra,"paged tensor binding failed");
                for(int j=0;j<GGML_MAX_DIMS;++j)
                    require(m->gpu->ne[j]==m->source->ne[j]&&m->gpu->nb[j]==m->source->nb[j],"paged stride mismatch");
            }
            // Materialize an immutable, zero-padded host image only for
            // multi-member pages. Bound extra pinned RAM and retain the
            // original per-member path if staging allocation fails.
            if(batch_enabled_&&e->pieces.size()>1&&e->extent<=host_stage_limit_-staged_host_bytes_){
                void* host=nullptr;
                if(cuMemHostAlloc(&host,e->extent,CU_MEMHOSTALLOC_PORTABLE)==CUDA_SUCCESS){
                    e->packed_host=host;std::memset(host,0,e->extent);
                    for(const auto& m:e->pieces){
                        require(m->offset<=e->extent&&m->extent<=e->extent-m->offset&&m->logical<=m->extent,"packed host image bounds");
                        std::memcpy(static_cast<char*>(host)+m->offset,m->original_data,m->logical);
                    }
                    staged_host_bytes_+=e->extent;++staged_pages_;
                }else ++stage_failures_;
            }
            require(roots_cuda_weight_vmm_resident(e->buffer,false),"initial page retirement failed");
            if(pool_&&!global_)require(roots_cuda_weight_pool_attach(e->buffer,pool_.get()),"weight pool attach failed");
            require(e->charge<=UINT64_MAX-reserved_,"paged virtual size overflow");
            reserved_+=e->charge;index_.emplace(e->buffer,entries_.size());entries_.push_back(std::move(e));
        }
        if(mode_=="weights"){
            require(selected_names==catalog_,"stock GPU catalog not fully resolved");
            if(!rct_catalog_)for(const auto& item:model->tensors_by_name){
                auto* t=item.second;
                if(t&&t->buffer&&!ggml_backend_buffer_is_host(t->buffer)&&
                   ggml_backend_buffer_get_usage(t->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
                    require(selected_sources.count(t)!=0,"unmanaged GPU weight left outside catalog");
            }
        }
        for(auto& p:entries_){
            auto& e=*p;for(auto& m:e.pieces){m->source->buffer=e.buffer;m->source->data=m->gpu->data;m->bound=true;}
        }
        speculative_.assign(entries_.size(),false);
        if(resident_only_)require(reserved_<=budget_,"resident-only packed catalog exceeds cap");
        if(auto_policy_){
            require(pack_enabled_&&pool_enabled_&&dma_enabled_&&evict_batch_enabled_&&policy_=="next-use"&&!global_,"automatic residency configuration");
            auto_strategy_=reserved_<=budget_?"resident-fit":"bounded-paging";
            // Always test actual graph dependencies for fast-path safety.
            // Even a catalog that exceeds its cap can contain unused pages.
            // The strategy is an advisory classification, not a promise
            // that a graph will fit or that another policy is slower.
            std::cout<<"live_page_auto_setup validated=yes architecture="<<architecture_<<" strategy="<<auto_strategy_
                <<" catalog_bytes="<<reserved_<<" budget_bytes="<<budget_<<" packed=yes next_use=yes dma=yes"<<std::endl;
        }
        if(batch_enabled_)std::cout<<"live_page_batch_setup pages="<<staged_pages_<<" pinned_host_bytes="<<staged_host_bytes_<<" host_limit_bytes="<<host_stage_limit_<<" allocation_failures="<<stage_failures_<<std::endl;
        verify();
        if(pack_enabled_){require(reserved_<=individual_reserved_,"packing increased reservation");
            std::cout<<"live_page_pack validated=yes tensors="<<catalog_tensors_<<" pages="<<entries_.size()
                <<" individual_bytes="<<individual_reserved_<<" packed_bytes="<<reserved_
                <<" saved_bytes="<<individual_reserved_-reserved_<<std::endl;}
        std::cout<<"live_page_setup mode="<<mode_<<" tensors="<<entries_.size()
            <<" reserved_bytes="<<reserved_<<" physical_budget_bytes="<<budget_
            <<" initial_backed_bytes=0 catalog_names="<<selected_names.size()
            <<" all_stock_gpu_weights="<<(mode_=="weights"&&!rct_catalog_?"yes":"no")<<" rct_hybrid_catalog="<<(rct_catalog_?"yes":"no")<<std::endl;
    }
    void restore_bindings()noexcept{
        // Guard runs after context destruction but BEFORE model host storage
        // is freed, including failures during context construction/decoding.
        if(dma_context_&&dma_pending_){
            if(cuCtxPushCurrent(dma_context_)!=CUDA_SUCCESS)std::abort();
            if(cuStreamSynchronize(dma_)!=CUDA_SUCCESS)std::abort();
            dma_pending_=false;
            CUcontext popped=nullptr;
            if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::abort();
        }
        if(native_ordered_)native_pair_.retire_context();
        for(auto& p:entries_)for(auto& m:p->pieces)if(m->bound){
            m->source->buffer=m->original_buffer;m->source->data=m->original_data;m->bound=false;
        }
    }
    class binding_guard {
        std::unique_ptr<live_paged_weights>& owner_;
    public:
        explicit binding_guard(std::unique_ptr<live_paged_weights>& o):owner_(o){}
        ~binding_guard(){if(owner_)owner_->restore_bindings();}
    };
    class scope {
        roots_live_graph_hook* old_=nullptr;bool active_=false;
    public:
        explicit scope(live_paged_weights* p){
            if(p){p->failure_=nullptr;p->native_consumers_.clear();p->native_plan_started_=false;if(p->policy_=="next-use")p->begin_plan();old_=roots_live_graph_set(&p->hook_);active_=true;}
        }
        ~scope(){if(active_)roots_live_graph_set(old_);}
        scope(const scope&)=delete;scope& operator=(const scope&)=delete;
    };
    roots_live_graph_hook& graph_hook() noexcept{return hook_;}
    void set_rct_direct(std::function<bool(ggml_backend_buffer_type_t,const ggml_tensor*)> predicate){
        require(rct_catalog_,"RCT direct predicate owner");rct_direct_=std::move(predicate);
    }
    bool rct_direct_candidate(const ggml_tensor* t)const{return rct_direct_piece(t)!=nullptr;}
    const void* rct_direct_host_weights(const ggml_tensor* t)const{
        size_t id=0;const auto* piece=rct_direct_piece(t,&id);
        // Do not split fast VRAM-resident projections onto the CPU.
        return piece&&(dma_pending_||!roots_cuda_weight_vmm_backed(entries_[id]->buffer))?piece->original_data:nullptr;
    }
    const void* rct_direct_weights(const ggml_tensor* t){
        size_t id=0;const auto* m=rct_direct_piece(t,&id);
        if(!m)return nullptr;
        if(!dma_pending_&&roots_cuda_weight_vmm_backed(entries_[id]->buffer)){
            ++rct_direct_gpu_nodes_;return m->gpu->data;
        }
        ++rct_direct_host_nodes_;return m->mapped_data;
    }
    bool rct_can_order_graph()const noexcept{
        // All splits have passed check() before the first window.
        // With zero paged dependencies, no mapping can change during
        // the graph and every published allocation remains immutable.
        return rct_catalog_&&bool(rct_direct_)&&policy_=="next-use"&&
            planned_nodes_>0&&max_node_charge_==0&&!dma_pending_;
    }
    void rct_note_ordered_graph()noexcept{++rct_ordered_graphs_;}
    uint64_t rct_ordered_graphs()const noexcept{return rct_ordered_graphs_;}
    uint64_t rct_mapped_alias_bytes()const noexcept{return rct_mapped_alias_bytes_;}
    uint64_t rct_direct_gpu_nodes()const noexcept{return rct_direct_gpu_nodes_;}
    uint64_t rct_direct_host_nodes()const noexcept{return rct_direct_host_nodes_;}
    double rct_dma_wait_ms()const noexcept{return dma_wait_ms_;}
    uint64_t rct_dma_bytes()const noexcept{return dma_bytes_+dma_fallback_bytes_;}
    uint64_t rct_prefetch_bytes()const noexcept{return prefetch_bytes_;}
    uint64_t rct_evictions()const noexcept{return evictions_;}
    uint64_t catalog_bytes()const noexcept{return reserved_;}
    uint64_t budget()const noexcept{return budget_;}
    void resize_rct_budget(uint64_t cap){
        require(rct_catalog_&&!pool_&&!global_&&!pin_limit_,"RCT elastic budget owner");
        wait_dma();
        require(cap>0,"RCT GPU paging capacity unavailable");
        for(const auto& e:entries_)require(e->charge<=cap,"RCT VRAM policy cannot fit largest indivisible page");
        while(backed_>cap){
            entry* victim=nullptr;
            for(auto& e:entries_)if(roots_cuda_weight_vmm_backed(e->buffer)&&(!victim||e->last<victim->last))victim=e.get();
            require(victim,"RCT budget reclaim victim");evict(*victim);
        }
        budget_=cap;verify();
    }
    void check_failure(){if(failure_)std::rethrow_exception(failure_);}
    void check_plan_complete()const{if(policy_=="next-use"&&executing_plan_)require(consumed_nodes_==planned_nodes_,"incomplete live lookahead plan");require(!dma_pending_,"DMA publication incomplete at graph end");}
    void link_peer(live_paged_weights& peer){
        require(global_&&global_==peer.global_&&this!=&peer&&!prefetch_enabled_&&!peer.prefetch_enabled_&&!pin_limit_&&!peer.pin_limit_,"invalid global window peer");
        peer_=&peer;
    }
    uint64_t window_requests()const noexcept{return window_requests_;}
    uint64_t window_pressure()const noexcept{return window_pressure_;}
    uint64_t window_reclaimed()const noexcept{return window_reclaimed_;}
    uint64_t backing()const noexcept{return backed_;}
    uint64_t allowance()const noexcept{return std::min(budget_,reserved_);}
    uint64_t restore_count()const noexcept{return restores_;}
    uint64_t cross_evictions()const noexcept{return external_evictions_;}
    void trim_inactive(uint64_t cap){
        require(bool(global_)&&!pin_limit_,"global trim requires unpinned catalog");
        wait_dma();
        while(backed_>cap){
            entry* victim=nullptr;
            for(auto& p:entries_)if(roots_cuda_weight_vmm_backed(p->buffer)&&(!victim||p->last<victim->last))victim=p.get();
            require(victim!=nullptr,"global victim unavailable");evict(*victim);++external_evictions_;
        }
        verify();
    }
    void reset_counts(){
        wait_dma();verify();windows_=restores_=evictions_=hits_=restore_bytes_=evicted_bytes_=0;
        rct_direct_gpu_nodes_=rct_direct_host_nodes_=rct_ordered_graphs_=0;
        dma_bytes_=dma_batches_=dma_fallback_bytes_=prefetch_bytes_=prefetch_hits_=prefetch_wasted_=0;dma_wait_ms_=0;
        pin_hits_=pin_restores_=pin_demotions_=prefetch_evictions_=0;
        dma_wire_bytes_=dma_copy_submissions_=batched_restores_=copy_submissions_saved_=fast_graphs_=fast_windows_=0;
        eviction_batches_=eviction_batch_victims_=0;eviction_rank_ms_=0;lean_windows_=0;
        if(pool_)require(roots_cuda_weight_pool_stats(pool_.get(),pool_start_.data()),"weight pool initial stats");
        planned_graphs_=next_use_evictions_=unobserved_evictions_=external_evictions_=0;
        window_requests_=window_pressure_=window_reclaimed_=0;
        observed_.clear();peak_=backed_;start_logical_=logical_;native_pair_.reset();
    }
    void report(const std::string& label,int round)const{
        verify();check_plan_complete();
        if(policy_=="next-use"){
            require(planned_graphs_&&next_use_evictions_+external_evictions_==evictions_,"next-use eviction accounting");
            std::cout<<"live_page_policy validated=yes model="<<label<<" round="<<round
                <<" policy=next-use planned_graphs="<<planned_graphs_
                <<" next_use_evictions="<<next_use_evictions_
                <<" unobserved_evictions="<<unobserved_evictions_<<std::endl;
        }
        if(evict_batch_enabled_){
            require(eviction_batch_victims_<=next_use_evictions_,"batched eviction accounting");
            std::cout<<"live_page_evict_batch validated=yes model="<<label<<" round="<<round<<" batches="<<eviction_batches_<<" victims="<<eviction_batch_victims_<<" rank_ms="<<eviction_rank_ms_<<std::endl;
        }
        if(pin_limit_){
            require(pin_charge_<=pin_limit_&&pin_charge_<=budget_,"pin budget invariant");
            std::cout<<"live_page_pin validated=yes model="<<label<<" round="<<round<<" pin_bytes="<<pin_charge_<<" logical_pin_bytes="<<pin_logical_
                <<" pinned_tensors="<<pin_order_.size()<<" pin_hits="<<pin_hits_<<" pin_restores="<<pin_restores_<<" demotions="<<pin_demotions_<<std::endl;
        }
        if(pool_&&!global_){std::array<uint64_t,5> stats{};require(roots_cuda_weight_pool_stats(pool_.get(),stats.data()),"weight pool final stats");
            require(stats[2]-pool_start_[2]+stats[3]-pool_start_[3]==restores_,"weight pool reuse accounting");
            std::cout<<"live_page_pool validated=yes model="<<label<<" round="<<round<<" physical_bytes="<<stats[0]<<" mapped_bytes="<<stats[1]
                <<" idle_bytes="<<stats[0]-stats[1]<<" creates="<<stats[2]-pool_start_[2]<<" reuses="<<stats[3]-pool_start_[3]<<" releases="<<stats[4]-pool_start_[4]<<std::endl;
        }
        if(dma_enabled_){require(dma_bytes_+dma_fallback_bytes_==restore_bytes_,"DMA upload accounting");
            std::cout<<"live_page_dma validated=yes model="<<label<<" round="<<round<<" async_h2d_bytes="<<dma_bytes_
                <<" fallback_h2d_bytes="<<dma_fallback_bytes_<<" batches="<<dma_batches_<<" wait_ms="<<dma_wait_ms_
                <<" prefetch_h2d_bytes="<<prefetch_bytes_<<" prefetch_hits="<<prefetch_hits_<<" prefetch_wasted_bytes="<<prefetch_wasted_
                <<" prefetch_evictions="<<prefetch_evictions_<<std::endl;
        }
        if(batch_enabled_){
            require(dma_wire_bytes_>=dma_bytes_&&batched_restores_<=restores_&&staged_host_bytes_<=host_stage_limit_,"packed DMA accounting");
            std::cout<<"live_page_batch validated=yes model="<<label<<" round="<<round<<" staged_pages="<<staged_pages_
                <<" pinned_host_bytes="<<staged_host_bytes_<<" batched_restores="<<batched_restores_<<" copy_submissions="<<dma_copy_submissions_
                <<" copy_submissions_saved="<<copy_submissions_saved_<<" async_wire_bytes="<<dma_wire_bytes_<<" async_logical_bytes="<<dma_bytes_<<std::endl;
        }
        if(resident_fast_enabled_)std::cout<<"live_page_resident validated=yes model="<<label<<" round="<<round<<" fast_graphs="<<fast_graphs_<<" fast_windows="<<fast_windows_<<" planned_graphs="<<planned_graphs_<<std::endl;
        if(auto_policy_){
            require(!auto_strategy_.empty()&&((auto_strategy_=="resident-fit")== (reserved_<=budget_)),"automatic residency classification");
            std::cout<<"live_page_auto validated=yes model="<<label<<" round="<<round<<" architecture="<<architecture_<<" strategy="<<auto_strategy_
                <<" fast_graphs="<<fast_graphs_<<" planned_graphs="<<planned_graphs_<<" restores="<<restores_<<" evictions="<<evictions_
                <<" restore_bytes="<<restore_bytes_<<" peak_bytes="<<peak_<<" budget_bytes="<<budget_<<std::endl;
        }
        if(resident_only_||resident_lean_){
            require(!resident_only_||(!evictions_&&reserved_<=budget_),"resident-only eviction invariant");
            require(lean_windows_<=fast_windows_,"lean window accounting");
            std::cout<<"live_page_resident_profile validated=yes model="<<label<<" round="<<round<<" resident_only="<<(resident_only_?"yes":"no")
                <<" lean="<<(resident_lean_?"yes":"no")<<" lean_windows="<<lean_windows_<<" fast_windows="<<fast_windows_<<" evictions="<<evictions_<<std::endl;
        }
        if(native_pair_enabled_)native_pair_.report(label,round,native_ffn_enabled_);
        if(mode_=="native")return;
        require(windows_&&!observed_.empty()&&start_logical_+restore_bytes_==logical_+evicted_bytes_,
            "paged graph byte accounting or coverage");
        std::cout<<"live_page validated=yes model="<<label<<" round="<<round
            <<" mode="<<mode_<<" catalog_tensors="<<catalog_tensors_<<" catalog_pages="<<entries_.size()
            <<" observed_tensors="<<observed_.size()<<" reserved_bytes="<<reserved_
            <<" physical_budget_bytes="<<budget_<<" peak_backed_bytes="<<peak_
            <<" final_backed_bytes="<<backed_<<" windows="<<windows_
            <<" restores="<<restores_<<" evictions="<<evictions_<<" hits="<<hits_
            <<" restore_h2d_bytes="<<restore_bytes_<<" evicted_logical_bytes="<<evicted_bytes_
            <<" stable_addresses=yes"<<std::endl;
    }
};
}
#endif
