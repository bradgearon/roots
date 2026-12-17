// Included after the stock CUDA buffer interface and Roots weight VMM.
// A logical GGML KV buffer has a stable virtual address. Only pages
// covering admitted cache rows acquire physical VRAM. No tensor layout
// changes, host staging or model-weight allocations use this owner.
#include "roots-kv-vmm.h"
#include <algorithm>
#include <limits>
#include <vector>
#include <map>
#include <cstdlib>
#include "../rax-reference/kv-row-directory.h"

struct roots_kv_vmm_buffer;
struct roots_kv_vmm_owner {
    std::vector<roots_kv_vmm_buffer*> buffers;
    roots_kv_vmm_stats stats{};
    struct IndexLayer {const ggml_tensor* k=nullptr;const ggml_tensor* v=nullptr;};
    struct IndexGroup {
        std::uint64_t id=0;
        roots::rax2::kv::RowDirectory rows;
        std::map<unsigned,IndexLayer> layers;
    };
    std::map<const void*,IndexGroup> index;
    std::uint64_t next_group=0;
};
struct roots_kv_vmm_buffer {
    struct tensor_range {size_t offset,row,cells;};
    struct mapping {size_t offset,bytes;};
    roots_kv_vmm_owner* owner;
    int device;
    CUdeviceptr address;
    size_t reserved,gran;
    std::vector<unsigned char> mapped;
    std::vector<tensor_range> tensors;
    std::vector<mapping> mappings;
    roots::rax2::kv_mesh::tma::Counters* attention_activity=nullptr;
    unsigned char* device_residency=nullptr;
    roots_kv_vmm_buffer(roots_kv_vmm_owner* o,int d,CUdeviceptr a,size_t n,size_t g):
        owner(o),device(d),address(a),reserved(n),gran(g),mapped(n/g,0){}
};
static thread_local roots_kv_vmm_owner* roots_kv_current=nullptr;
static thread_local bool roots_kv_allocating=false;

extern "C" roots_kv_vmm_owner* roots_kv_vmm_create(){return new(std::nothrow) roots_kv_vmm_owner{};}
extern "C" void roots_kv_vmm_destroy(roots_kv_vmm_owner* o){
    if(!o)return;
    if(!o->buffers.empty())std::abort(); // tensors must retire first
    delete o;
}
extern "C" roots_kv_vmm_owner* roots_kv_vmm_set_owner(roots_kv_vmm_owner* o){
    auto* old=roots_kv_current;roots_kv_current=o;return old;
}
extern "C" bool roots_kv_vmm_set_allocating(bool enabled){
    const bool old=roots_kv_allocating;roots_kv_allocating=enabled;return old;
}
extern "C" roots_kv_vmm_stats roots_kv_vmm_query(const roots_kv_vmm_owner* o){
    return o?o->stats:roots_kv_vmm_stats{};
}
extern "C" bool roots_kv_vmm_index_enabled(){
    static const bool enabled=[]{
        const auto* index=std::getenv("ROOTS_RAX_KV_INDEX");
        const auto* live=std::getenv("ROOTS_RAX_LIVE_KNOWLEDGE");
        return (index&&std::strcmp(index,"1")==0)||(live&&std::strcmp(live,"1")==0);
    }();
    return enabled;
}
static roots_kv_vmm_buffer* roots_kv_index_buffer(const ggml_tensor* t){
    if(!t||!t->buffer||!ggml_backend_buffer_is_cuda(t->buffer))return nullptr;
    return static_cast<ggml_backend_cuda_buffer_context*>(t->buffer->context)->roots_kv;
}
extern "C" void roots_kv_vmm_index_layer(const void* cache,unsigned layer,const ggml_tensor* k,const ggml_tensor* v){
    auto* kb=roots_kv_index_buffer(k);auto* vb=roots_kv_index_buffer(v);
    if(!kb||!vb||kb->owner!=vb->owner)return;
    auto& group=kb->owner->index[cache];
    if(!group.id)group.id=++kb->owner->next_group;
    group.layers.try_emplace(layer,roots_kv_vmm_owner::IndexLayer{k,v});
}
extern "C" void roots_kv_vmm_index_stage(const void* cache,const ggml_tensor* k,unsigned cell,std::int64_t position){
    auto* b=roots_kv_index_buffer(k);if(!b)return;
    auto it=b->owner->index.find(cache);
    if(it!=b->owner->index.end())it->second.rows.stage(cell,position);
}
extern "C" void roots_kv_vmm_index_invalidate(const void* cache,const ggml_tensor* k){
    auto* b=roots_kv_index_buffer(k);if(!b)return;
    auto it=b->owner->index.find(cache);if(it!=b->owner->index.end())it->second.rows.invalidate();
}
extern "C" void roots_kv_vmm_index_retire(roots_kv_vmm_owner* o){
    if(o)for(auto& item:o->index)item.second.rows.retire();
}
extern "C" roots_kv_vmm_index_stats roots_kv_vmm_index_query(const roots_kv_vmm_owner* o){
    roots_kv_vmm_index_stats result{};
    if(o)for(const auto& item:o->index){
        const auto& g=item.second;++result.groups;result.layers+=g.layers.size();
        result.ready_rows+=g.rows.ready();result.retired_rows+=g.rows.retired();result.invalidated_rows+=g.rows.invalidated();
    }
    return result;
}
static bool roots_kv_index_span(const ggml_tensor* t,unsigned cell,
        std::uint64_t& address,std::uint64_t& bytes,unsigned& device){
    const auto* b=roots_kv_index_buffer(t);
    if(!b||t->view_src||!ggml_is_contiguous(t)||t->ne[1]<=cell||
            t->ne[2]!=1||t->ne[3]!=1||!t->nb[1])return false;
    const auto ptr=reinterpret_cast<CUdeviceptr>(t->data);
    if(ptr<b->address||ptr-b->address>=b->reserved)return false;
    const auto base=size_t(ptr-b->address),row=t->nb[1];
    if(cell>(b->reserved-base)/row)return false;
    const auto offset=base+size_t(cell)*row;
    if(row>b->reserved-offset)return false;
    for(auto i=offset/b->gran;i<=(offset+row-1)/b->gran;++i)if(!b->mapped[i])return false;
    address=b->address+offset;bytes=row;device=unsigned(b->device);return true;
}
extern "C" bool roots_kv_vmm_index_resolve(const roots_kv_vmm_owner* o,std::uint64_t group,unsigned layer,
        unsigned cell,std::uint64_t expected,roots_kv_vmm_row_location* out){
    if(!o||!out||!group)return false;
    for(const auto& item:o->index){
        const auto& g=item.second;if(g.id!=group)continue;
        const auto* row=g.rows.resolve(cell,expected);if(!row)return false;
        auto it=g.layers.find(layer);if(it==g.layers.end())return false;
        roots_kv_vmm_row_location result{};
        if(!roots_kv_index_span(it->second.k,cell,result.key_address,result.key_bytes,result.key_device)||
           !roots_kv_index_span(it->second.v,cell,result.value_address,result.value_bytes,result.value_device))return false;
        result.generation=row->generation;result.position=row->position;*out=result;return true;
    }
    return false;
}
static roots::rax2::kv_mesh::tma::Counters* roots_kv_vmm_tma_counters(const ggml_tensor* t){
    if(!t||!t->buffer||!ggml_backend_buffer_is_cuda(t->buffer))return nullptr;
    auto* c=static_cast<ggml_backend_cuda_buffer_context*>(t->buffer->context);
    return c->roots_kv?c->roots_kv->attention_activity:nullptr;
}
static roots::rax2::kv_mesh::tma::Residency roots_kv_tma_residency(const ggml_tensor* t){
    if(!t||!t->buffer||!ggml_backend_buffer_is_cuda(t->buffer))return {};
    auto* c=static_cast<ggml_backend_cuda_buffer_context*>(t->buffer->context);
    if(c->roots_kv){
        const auto* b=c->roots_kv;
        if(!b->device_residency)return {};
        return {b->device_residency,std::uintptr_t(b->address),b->reserved,b->gran};
    }
    // Weight VMM is a separate owner; do not infer full residency from
    // its virtual extent. Ordinary cudaMalloc buffers are fully backed.
    if(c->roots_reserved)return {};
    return {nullptr,reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer)),
        ggml_backend_buffer_get_size(t->buffer),0};
}
extern "C" roots_kv_vmm_activity_stats roots_kv_vmm_read_activity(const roots_kv_vmm_owner* owner){
    roots_kv_vmm_activity_stats total{};
    if(!owner)return total;
    int previous=-1;CUDA_CHECK(cudaGetDevice(&previous));
    for(const auto* b:owner->buffers)if(b->attention_activity){
        ggml_cuda_set_device(b->device);
        CUDA_CHECK(cudaDeviceSynchronize()); // diagnostics at retirement only
        roots::rax2::kv_mesh::tma::Counters value{};
        CUDA_CHECK(cudaMemcpy(&value,b->attention_activity,sizeof(value),cudaMemcpyDeviceToHost));
        total.bulk_tiles+=value.bulk;total.guarded_tiles+=value.guarded;total.masked_bulk_tiles+=value.masked_bulk;
        total.mma_tiles+=value.mma;total.masked_rows+=value.masked_rows;++total.enabled_buffers;
    }
    if(previous>=0)ggml_cuda_set_device(previous);
    return total;
}
static void roots_kv_vmm_release(roots_kv_vmm_buffer* b){
    if(!b)return;
    ggml_cuda_set_device(b->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if(b->attention_activity)CUDA_CHECK(cudaFree(b->attention_activity));
    if(b->device_residency)CUDA_CHECK(cudaFree(b->device_residency));
    for(const auto& m:b->mappings){
        CU_CHECK(cuMemUnmap(b->address+m.offset,m.bytes));
        b->owner->stats.committed_bytes-=m.bytes;
    }
    CU_CHECK(cuMemAddressFree(b->address,b->reserved));
    // Destruction invalidates all observed tensor pointers before release.
    b->owner->index.clear();
    auto& list=b->owner->buffers;
    list.erase(std::remove(list.begin(),list.end(),b),list.end());
    b->owner->stats.reserved_bytes-=b->reserved;
    --b->owner->stats.buffers;
    delete b;
}
static bool roots_kv_vmm_register(roots_kv_vmm_buffer* b,const ggml_tensor* t){
    if(!b||t->view_src)return true;
    // Only contiguous non-transposed K/V with one stream are opted in.
    const auto ptr=reinterpret_cast<CUdeviceptr>(t->data);
    if(t->ne[1]<=0||t->ne[2]!=1||t->ne[3]!=1||ggml_is_quantized(t->type)||
        ptr<b->address||ptr-b->address>b->reserved||!t->nb[1]||
        size_t(t->ne[1])>(b->reserved-size_t(ptr-b->address))/t->nb[1]||
        !ggml_is_contiguous(t))return false;
    try{
        b->tensors.push_back({size_t(ptr-b->address),t->nb[1],size_t(t->ne[1])});
    }catch(...){return false;}
    return true;
}
static std::vector<unsigned char> roots_kv_wanted(const roots_kv_vmm_buffer& b,unsigned cells){
    auto wanted=b.mapped;
    for(const auto& t:b.tensors){
        const size_t count=std::min<size_t>(cells,t.cells);
        if(!count)continue;
        const size_t first=t.offset/b.gran;
        const size_t last=(t.offset+t.row*count-1)/b.gran;
        std::fill(wanted.begin()+first,wanted.begin()+last+1,1);
    }
    return wanted;
}
static bool roots_kv_map(roots_kv_vmm_buffer& b,const std::vector<unsigned char>& wanted){
    ggml_cuda_set_device(b.device);
    auto prop=roots_weight_prop(b.device);
    CUmemAccessDesc access{};access.location=prop.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for(size_t i=0;i<wanted.size();){
        if(!wanted[i]||b.mapped[i]){++i;continue;}
        const size_t first=i;
        while(i<wanted.size()&&wanted[i]&&!b.mapped[i])++i;
        const size_t offset=first*b.gran,bytes=(i-first)*b.gran;
        // Allocate bookkeeping first; a failure cannot orphan a mapping.
        try{b.mappings.reserve(b.mappings.size()+1);}catch(...){return false;}
        CUmemGenericAllocationHandle handle{};
        if(cuMemCreate(&handle,bytes,&prop,0)!=CUDA_SUCCESS)return false;
        const auto status=cuMemMap(b.address+offset,bytes,0,handle,0);
        CU_CHECK(cuMemRelease(handle));
        if(status!=CUDA_SUCCESS)return false;
        if(cuMemSetAccess(b.address+offset,bytes,&access,1)!=CUDA_SUCCESS){
            CU_CHECK(cuMemUnmap(b.address+offset,bytes));return false;
        }
        // Masked padding must be zero, including newly committed pages.
        if(cuMemsetD8(b.address+offset,0,bytes)!=CUDA_SUCCESS||
            cuStreamSynchronize(nullptr)!=CUDA_SUCCESS){
            std::abort(); // do not release memory while work is unretired
        }
        b.mappings.push_back({offset,bytes});
        std::fill(b.mapped.begin()+first,b.mapped.begin()+i,1);
        b.owner->stats.committed_bytes+=bytes;
    }
    // Publish only after all new mappings are accessible and zeroed.
    // Commitment is monotonic for this buffer; old captured graphs
    // see the same pointer and new bitmap contents on their next replay.
    if(b.device_residency){
        CUDA_CHECK(cudaMemcpy(b.device_residency,b.mapped.data(),b.mapped.size(),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    return true;
}
extern "C" size_t roots_kv_vmm_required(roots_kv_vmm_owner* o,unsigned cells){
    if(!o||cells<=o->stats.prepared_cells)return 0;
    size_t required=0;
    try{
        for(const auto* b:o->buffers){
            const auto wanted=roots_kv_wanted(*b,cells);
            for(size_t i=0;i<wanted.size();++i)
                if(wanted[i]&&!b->mapped[i]){
                    if(required>SIZE_MAX-b->gran)return SIZE_MAX;
                    required+=b->gran;
                }
        }
    }catch(...){return SIZE_MAX;}
    return required;
}
extern "C" bool roots_kv_vmm_commit(roots_kv_vmm_owner* o,unsigned cells){
    if(!o||cells<=o->stats.prepared_cells)return true;
    const auto before=o->stats.committed_bytes;
    try{
        for(auto* b:o->buffers)if(!roots_kv_map(*b,roots_kv_wanted(*b,cells)))return false;
    }catch(...){return false;}
    o->stats.prepared_cells=cells;
    if(o->stats.committed_bytes!=before)++o->stats.growth_events;
    return true;
}
extern "C" bool roots_kv_vmm_prepare_tensor(const ggml_tensor* t,unsigned cells){
    if(!t||!t->buffer||!ggml_backend_buffer_is_cuda(t->buffer))return true;
    auto* c=static_cast<ggml_backend_cuda_buffer_context*>(t->buffer->context);
    return !c->roots_kv||roots_kv_vmm_commit(c->roots_kv->owner,cells);
}
static bool roots_kv_vmm_clear(roots_kv_vmm_buffer* b,uint8_t value){
    if(!b)return false;
    // A nonzero full-buffer clear requires all physical pages. The KV
    // constructor and reset only use zero; uncommitted pages are zero-on-map.
    if(value){
        std::vector<unsigned char> all(b->mapped.size(),1);
        if(!roots_kv_map(*b,all))std::abort();
    }
    ggml_cuda_set_device(b->device);
    for(const auto& m:b->mappings)CU_CHECK(cuMemsetD8(b->address+m.offset,value,m.bytes));
    if(!b->mappings.empty())CU_CHECK(cuStreamSynchronize(nullptr));
    return true;
}
static ggml_backend_buffer_t roots_kv_vmm_try_alloc(ggml_backend_buffer_type_t buft,size_t bytes){
    if(!roots_kv_current||!roots_kv_allocating)return nullptr;
    auto* o=roots_kv_current;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    ggml_cuda_set_device(b->device);
    const auto reserved=roots_cuda_weight_vmm_size(buft,bytes);
    size_t gran=0;auto prop=roots_weight_prop(b->device);
    CUdeviceptr addr=0;
    if(!reserved||cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM)!=CUDA_SUCCESS||
        !gran||cuMemAddressReserve(&addr,reserved,0,0,0)!=CUDA_SUCCESS){
        ++o->stats.fallback_buffers;return nullptr;
    }
    roots_kv_vmm_buffer* backing=nullptr;
    ggml_backend_cuda_buffer_context* c=nullptr;
    try{
        backing=new roots_kv_vmm_buffer(o,b->device,addr,reserved,gran);
        c=new ggml_backend_cuda_buffer_context(b->device,reinterpret_cast<void*>(addr));
        o->buffers.push_back(backing);
    }catch(...){
        // c has not acquired the reservation; do not call cudaFree on it.
        if(c){c->dev_ptr=nullptr;delete c;}
        delete backing;CU_CHECK(cuMemAddressFree(addr,reserved));
        ++o->stats.fallback_buffers;return nullptr;
    }
    // Optional instrumentation is allocated before graph capture and
    // shares the actual KV allocation lifetime. Normal decode has no
    // per-tile atomics or trace readback.
    if(roots_rax_attention_tma_requested()&&roots_rax_attention_tma_trace_requested()){
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&backing->attention_activity),
            sizeof(roots::rax2::kv_mesh::tma::Counters)));
        CUDA_CHECK(cudaMemset(backing->attention_activity,0,sizeof(roots::rax2::kv_mesh::tma::Counters)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if(roots_rax_attention_tma_requested()&&roots_rax_attention_tma_residency_requested()){
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&backing->device_residency),backing->mapped.size()));
        CUDA_CHECK(cudaMemset(backing->device_residency,0,backing->mapped.size()));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    c->roots_kv=backing;
    o->stats.reserved_bytes+=reserved;++o->stats.buffers;
    return ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,c,bytes);
}
