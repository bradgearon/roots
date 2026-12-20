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
#include <atomic>
#include <chrono>
#include <cstdio>
#include "../rax-reference/kv-row-directory.h"
#include "../rax-reference/mesh-services.h"

struct roots_kv_vmm_buffer;
struct roots_kv_vmm_owner {
    std::vector<roots_kv_vmm_buffer*> buffers;
    roots_kv_vmm_stats stats{};
    struct IndexLayer {
        const ggml_tensor* k=nullptr;const ggml_tensor* v=nullptr;
        roots::rax2::kv_mesh::memo::Trace* trace=nullptr;
        int device=0;
        roots::rax2::kv_mesh::memo::CachedRow* digests=nullptr;
        unsigned digest_groups=0,digest_cells=0;
        bool digest_attempted=false;
    };
    std::uint64_t identity=0;
    struct IndexGroup {
        std::uint64_t id=0;
        roots::rax2::kv::RowDirectory rows;
        bool recover=false;
        // Stable device generations shared by all layers of this group.
        std::vector<std::uint64_t> generations;
        std::uint64_t* device_generations=nullptr;
        // Experimental publication resources; absent in the baseline path.
        std::uint64_t* publish_staging=nullptr;
        cudaStream_t publish_stream=nullptr, waited_stream=nullptr;
        cudaEvent_t publish_ready=nullptr;
        bool publish_pending=false, wait_inserted=false;
        std::uint64_t generation=0;
        unsigned dirty_first=UINT_MAX,dirty_end=0;
        int digest_device=-1;
        bool in_flight=false;
        std::map<unsigned,IndexLayer> layers;
    };
    std::map<const void*,IndexGroup> index;
    std::uint64_t next_group=0;
    std::size_t memo_budget=0,memo_used=0;
    bool memo_window=false;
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

extern "C" roots_kv_vmm_owner* roots_kv_vmm_create(){
    static std::atomic<std::uint64_t> next{0};
    auto* o=new(std::nothrow) roots_kv_vmm_owner{};
    if(o)o->identity=++next;
    return o;
}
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
<<<<<<< HEAD
// Keep invalidation/staging enabled after a memo window has been opened,
// even between requests. No device generation upload during cold decode.
static thread_local bool roots_kv_auto_index=false;
extern "C" void roots_kv_vmm_configure_memo(roots_kv_vmm_owner* o,std::size_t bytes){
    if(o)o->memo_budget=bytes;
}
extern "C" void roots_kv_vmm_memo_window(roots_kv_vmm_owner* o,bool enabled){
    if(!o)return;
    o->memo_window=enabled;
    if(enabled&&o->memo_budget)roots_kv_auto_index=true;
}
static bool roots_kv_explicit_index(){
    static const bool enabled=[]{
        const auto* index=std::getenv("ROOTS_RAX_KV_INDEX");
        const auto* live=std::getenv("ROOTS_RAX_LIVE_KNOWLEDGE");
        const auto* canonical=std::getenv("ROOTS_RAX_KV_CANONICAL");
        return (index&&std::strcmp(index,"1")==0)||(live&&std::strcmp(live,"1")==0)||
            (canonical&&std::strcmp(canonical,"1")==0);
    }();
    return enabled;
=======
extern "C" bool roots_kv_vmm_index_enabled(){
    return roots_rax_runtime_policy_get().index;
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
}
extern "C" bool roots_kv_vmm_index_enabled(){return roots_kv_auto_index||roots_kv_explicit_index();}
static bool roots_kv_async_publication_requested(){
    static const bool enabled=[](){const auto* s=std::getenv("ROOTS_RAX_KV_PUBLISH_ASYNC");return s&&std::strcmp(s,"1")==0;}();
    return enabled;
}
// Called only while creating the generation buffer, on its device.
// Allocation failure retains the exact existing synchronous path.
static void roots_kv_init_publication(roots_kv_vmm_owner::IndexGroup& g,std::size_t bytes){
    if(!roots_kv_async_publication_requested())return;
    if(cudaStreamCreateWithFlags(&g.publish_stream,cudaStreamNonBlocking)==cudaSuccess&&
       cudaEventCreateWithFlags(&g.publish_ready,cudaEventDisableTiming)==cudaSuccess&&
       cudaMallocHost(reinterpret_cast<void**>(&g.publish_staging),bytes)==cudaSuccess){
        CUDA_CHECK(cudaStreamSynchronize(nullptr)); // retire initial zero fill once
        std::fprintf(stderr,"rax_kv_publication=async staging_bytes=%zu\n",bytes);
        return;
    }
    if(g.publish_staging)cudaFreeHost(g.publish_staging);
    if(g.publish_ready)cudaEventDestroy(g.publish_ready);
    if(g.publish_stream)cudaStreamDestroy(g.publish_stream);
    g.publish_staging=nullptr;g.publish_ready=nullptr;g.publish_stream=nullptr;
    (void)cudaGetLastError();
    std::fprintf(stderr,"rax_kv_publication=sync reason=allocation_failed\n");
}
static roots_kv_vmm_buffer* roots_kv_index_buffer(const ggml_tensor* t){
    if(!t||!t->buffer||!ggml_backend_buffer_is_cuda(t->buffer))return nullptr;
    return static_cast<ggml_backend_cuda_buffer_context*>(t->buffer->context)->roots_kv;
}
extern "C" void roots_kv_vmm_index_layer(const void* cache,unsigned layer,const ggml_tensor* k,const ggml_tensor* v,
        unsigned query_heads,unsigned key_heads){
    auto* kb=roots_kv_index_buffer(k);auto* vb=roots_kv_index_buffer(v);
    if(!kb||!vb||kb->owner!=vb->owner)return;
    auto& group=kb->owner->index[cache];
    if(!group.id)group.id=++kb->owner->next_group;
    auto inserted=group.layers.try_emplace(layer,roots_kv_vmm_owner::IndexLayer{k,v,nullptr,kb->device});
<<<<<<< HEAD
    static const bool canonical=[]{
        const auto* enabled=std::getenv("ROOTS_RAX_KV_CANONICAL");
        return enabled&&std::strcmp(enabled,"1")==0;
    }();
    if(inserted.second&&canonical&&kb->device==vb->device&&
=======
    const auto policy=roots_rax_runtime_policy_get();
    if(inserted.second&&policy.canonical&&kb->device==vb->device&&
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        k->type==GGML_TYPE_F16&&v->type==GGML_TYPE_F16){
        auto& entry=inserted.first->second;
        ggml_cuda_set_device(kb->device);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&entry.trace),sizeof(*entry.trace)));
        CUDA_CHECK(cudaMemset(entry.trace,0,sizeof(*entry.trace)));
    }
<<<<<<< HEAD
    auto& entry=inserted.first->second;
    auto* owner=kb->owner;
    // Memo tail executes directly, so row storage can be allocated
    // lazily without changing any captured ordinary decode graph.
    if(entry.digest_attempted||!owner->memo_window||!owner->memo_budget||!query_heads||!key_heads||
=======
    if(!inserted.second||!policy.segment_memo||!query_heads||!key_heads||
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
        query_heads>128||query_heads%key_heads||kb->device!=vb->device||
        k->type!=GGML_TYPE_F16||v->type!=GGML_TYPE_F16||
        k->ne[1]!=v->ne[1]||k->ne[1]<=0||k->ne[1]>131072)return;
    entry.digest_attempted=true;
    const unsigned cells=unsigned(k->ne[1]),ratio=query_heads/key_heads;
    const unsigned groups=query_heads/roots::rax2::mesh::services::query_group(ratio);
    // Cache a bounded historical prefix, not the entire virtual context.
    // No modulo aliases: concurrent segments write disjoint row slots.
    const auto remaining=owner->memo_budget-owner->memo_used;
    const auto generation_bytes=group.device_generations?0:std::size_t(cells)*sizeof(std::uint64_t);
    if(remaining<=generation_bytes)return;
    const auto per_cell=std::size_t(groups)*sizeof(roots::rax2::kv_mesh::memo::CachedRow);
    const auto available=std::min<std::size_t>(512ull*1024,remaining-generation_bytes);
    const unsigned cached=unsigned(std::min<std::size_t>({cells,1024,available/per_cell}));
    if(cached<128)return;
    const std::size_t bytes=std::size_t(cached)*per_cell;
    int previous=0;CUDA_CHECK(cudaGetDevice(&previous));ggml_cuda_set_device(kb->device);
    struct RestoreDevice {int device;~RestoreDevice(){ggml_cuda_set_device(device);}} restore{previous};
    if(!group.device_generations){
        if(cudaMalloc(reinterpret_cast<void**>(&group.device_generations),std::size_t(cells)*sizeof(std::uint64_t))!=cudaSuccess){
            group.device_generations=nullptr;(void)cudaGetLastError();return;
        }
        group.generations.resize(cells);group.digest_device=kb->device;
        owner->memo_used+=generation_bytes;
        // The directory may have been created before this first eligible
        // request. Republish all existing live cells before hashing them.
        group.recover=true;
        CUDA_CHECK(cudaMemset(group.device_generations,0,std::size_t(cells)*sizeof(std::uint64_t)));
        roots_kv_init_publication(group,std::size_t(cells)*sizeof(std::uint64_t));
    }
    if(group.digest_device!=kb->device||group.generations.size()!=cells)return;
    if(cudaMalloc(reinterpret_cast<void**>(&entry.digests),bytes)!=cudaSuccess){
        entry.digests=nullptr;(void)cudaGetLastError();return;
    }
    entry.digest_groups=groups;entry.digest_cells=cached;owner->memo_used+=bytes;
    CUDA_CHECK(cudaMemset(entry.digests,0,bytes));
    if(group.publish_stream)CUDA_CHECK(cudaStreamSynchronize(nullptr)); // lazy allocation only
}
extern "C" void roots_kv_vmm_index_stage(const void* cache,const ggml_tensor* k,unsigned cell,std::int64_t position){
    auto* b=roots_kv_index_buffer(k);if(!b)return;
    auto it=b->owner->index.find(cache);
    if(it!=b->owner->index.end()){
        auto& group=it->second;group.rows.stage(cell,position);
        if(cell<group.generations.size()){
            if(group.generation==UINT64_MAX)std::abort();
            group.generations[cell]=++group.generation;
            group.dirty_first=std::min(group.dirty_first,cell);
            group.dirty_end=std::max(group.dirty_end,cell+1);
        }
    }
}
extern "C" void roots_kv_vmm_index_invalidate(const void* cache,const ggml_tensor* k){
    auto* b=roots_kv_index_buffer(k);if(!b)return;
    auto it=b->owner->index.find(cache);if(it!=b->owner->index.end()){
        auto& g=it->second;g.rows.invalidate();g.recover=true;
        std::fill(g.generations.begin(),g.generations.end(),0);
        g.dirty_first=0;g.dirty_end=unsigned(g.generations.size());
    }
}
extern "C" bool roots_kv_vmm_index_recover(const void* cache,const ggml_tensor* k){
    auto* b=roots_kv_index_buffer(k);if(!b)return false;
    auto it=b->owner->index.find(cache);
    if(it==b->owner->index.end()||!it->second.recover)return false;
    it->second.recover=false;return true;
}
extern "C" void roots_kv_vmm_index_publish(const void* cache,const ggml_tensor* k){
    auto* b=roots_kv_index_buffer(k);if(!b)return;
    auto it=b->owner->index.find(cache);if(it==b->owner->index.end())return;
    auto& g=it->second;
    if(!g.device_generations||g.dirty_first>=g.dirty_end||
        (!b->owner->memo_window&&!roots_kv_explicit_index()))return;
    int previous=0;CUDA_CHECK(cudaGetDevice(&previous));ggml_cuda_set_device(g.digest_device);
    // Serial decode has already retired. Multiple unretired ubatches
    // require a fence before changing the captured generation buffer.
    const bool overlap=g.in_flight;
    if(overlap)CUDA_CHECK(cudaDeviceSynchronize());
    const auto first=g.dirty_first,count=g.dirty_end-first;
    const auto bytes=std::size_t(count)*sizeof(std::uint64_t);
    if(g.publish_pending){
        // Do not overwrite pinned staging until the DMA has completed.
        // If the consumer already retired, this normally needs no host wait.
        if(!overlap){
            const auto ready=cudaEventQuery(g.publish_ready);
            if(ready==cudaErrorNotReady)CUDA_CHECK(cudaEventSynchronize(g.publish_ready));
            else CUDA_CHECK(ready);
        }
        g.publish_pending=false;g.wait_inserted=false;
    }
    if(g.publish_stream&&b->owner->memo_window&&!overlap){
        std::copy_n(g.generations.data()+first,count,g.publish_staging+first);
        CUDA_CHECK(cudaMemcpyAsync(g.device_generations+first,g.publish_staging+first,bytes,
            cudaMemcpyHostToDevice,g.publish_stream));
        CUDA_CHECK(cudaEventRecord(g.publish_ready,g.publish_stream));
        g.publish_pending=true;g.wait_inserted=false;
    }else{
        // Explicit index/graph replay and overlapping ubatches keep the original fence.
        CUDA_CHECK(cudaMemcpy(g.device_generations+first,g.generations.data()+first,bytes,cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    g.dirty_first=UINT_MAX;g.dirty_end=0;g.in_flight=true;
    ggml_cuda_set_device(previous);
}
extern "C" void roots_kv_vmm_index_retire(roots_kv_vmm_owner* o){
    if(o)for(auto& item:o->index){item.second.rows.retire();item.second.in_flight=false;}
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
// The dispatcher must prove its actual attention views are interleaved
// head slices of the registered native base rows. No guessed head geometry.
static roots::rax2::kv_mesh::memo::Trace* roots_kv_vmm_head_trace(const ggml_tensor* k,const ggml_tensor* v,
        const roots::rax2::kv_mesh::Params& p){
    const auto* b=roots_kv_index_buffer(k);
    if(!b||!roots_kv_index_buffer(v)||p.dk!=p.dv||p.k.format!=roots::rax2::kv_mesh::Format::f16||
        p.v.format!=roots::rax2::kv_mesh::Format::f16||p.key_heads!=p.value_heads||
        p.k.head_stride!=std::size_t(p.dk)*2||p.v.head_stride!=std::size_t(p.dv)*2)return nullptr;
    for(const auto& group:b->owner->index)for(const auto& item:group.second.layers){
        const auto& layer=item.second;
        if(layer.trace&&layer.k->data==k->data&&layer.v->data==v->data&&
            layer.k->nb[1]==p.k.token_stride&&layer.v->nb[1]==p.v.token_stride&&
            layer.k->ne[0]==std::int64_t(p.dk)*p.key_heads&&
            layer.v->ne[0]==std::int64_t(p.dv)*p.value_heads)return layer.trace;
    }
    return nullptr;
}
static roots::rax2::kv_mesh::memo::RowCache roots_kv_vmm_row_cache(const ggml_tensor* k,const ggml_tensor* v,
        const roots::rax2::kv_mesh::Params& p,unsigned groups,cudaStream_t stream){
    const auto* b=roots_kv_index_buffer(k);
    if(!b||!roots_kv_index_buffer(v)||p.dk!=p.dv||p.k.format!=roots::rax2::kv_mesh::Format::f16||
        p.v.format!=roots::rax2::kv_mesh::Format::f16||p.key_heads!=p.value_heads||
        p.k.head_stride!=std::size_t(p.dk)*2||p.v.head_stride!=std::size_t(p.dv)*2)return {};
    for(auto& group:b->owner->index)for(const auto& item:group.second.layers){
        auto& g=group.second;const auto& layer=item.second;
        if(g.device_generations&&layer.digests&&layer.device==g.digest_device&&
            layer.digest_groups==groups&&g.generations.size()>=unsigned(p.tokens)&&
            layer.k->data==k->data&&layer.v->data==v->data&&layer.k->nb[1]==p.k.token_stride&&
            layer.v->nb[1]==p.v.token_stride&&layer.k->ne[0]==std::int64_t(p.dk)*p.key_heads&&
            layer.v->ne[0]==std::int64_t(p.dv)*p.value_heads){
            if(g.publish_pending&&(!g.wait_inserted||g.waited_stream!=stream)){
                cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
                // Never capture an external publication event. The ordinary
                // content fingerprint is still exact without the row cache.
                if(capture!=cudaStreamCaptureStatusNone)return {};
                CUDA_CHECK(cudaStreamWaitEvent(stream,g.publish_ready,0));
                g.waited_stream=stream;g.wait_inserted=true;
            }
            return {g.device_generations,layer.digests,unsigned(g.generations.size()),groups,layer.digest_cells};
        }
    }
    return {};
}
extern "C" void roots_kv_vmm_visit_head_samples(const roots_kv_vmm_owner* o,void* user,roots_kv_vmm_sample_visitor visit){
    namespace memo=roots::rax2::kv_mesh::memo;
    if(!o||!visit)return;
    int previous=0;CUDA_CHECK(cudaGetDevice(&previous));
    struct RestoreDevice {int device;~RestoreDevice(){ggml_cuda_set_device(device);}} restore{previous};
    auto trace=std::make_unique<memo::Trace>();
    for(const auto& entry:o->index){
        const auto& group=entry.second;if(group.rows.pending())continue;
        for(const auto& item:group.layers){
            const auto& layer=item.second;if(!layer.trace)continue;
            ggml_cuda_set_device(layer.device);
            CUDA_CHECK(cudaMemcpy(trace.get(),layer.trace,sizeof(*trace),cudaMemcpyDeviceToHost));
            if(!trace->heads||trace->heads>memo::trace_heads||!trace->key_heads||trace->heads%trace->key_heads||
                !trace->segments||trace->segments>memo::trace_segments||!trace->width||trace->width>memo::max_width||
                layer.k->ne[0]!=std::int64_t(trace->width)*trace->key_heads||
                layer.v->ne[0]!=std::int64_t(trace->width)*trace->key_heads)continue;
            // Copy each contiguous run of retired native rows once per
            // layer. Never read unmapped/pending padding. Head packing is
            // performed on the temporary retirement snapshot.
            struct Row {unsigned cell;roots::rax2::kv::NativeRow row;};
            std::vector<Row> rows;
            group.rows.visit_ready([&](unsigned cell,const auto& row){if(cell<trace->tokens)rows.push_back({cell,row});});
            if(rows.empty())continue;
            const auto stride=std::size_t(layer.k->nb[1]),vstride=std::size_t(layer.v->nb[1]);
            if(stride%2||vstride%2||rows.size()>SIZE_MAX/std::max(stride,vstride))continue;
            std::vector<std::uint16_t> keys(rows.size()*stride/2),values(rows.size()*vstride/2);
            const auto start=std::chrono::steady_clock::now();
            bool backed=true;
            for(std::size_t i=0;i<rows.size();){
                std::size_t j=i+1;
                while(j<rows.size()&&rows[j].cell==rows[j-1].cell+1)++j;
                for(std::size_t x=i;x<j;++x){
                    std::uint64_t ka,kb,va,vb;unsigned kd,vd;
                    if(!roots_kv_index_span(layer.k,rows[x].cell,ka,kb,kd)||
                       !roots_kv_index_span(layer.v,rows[x].cell,va,vb,vd)){backed=false;break;}
                }
                if(!backed)break;
                CUDA_CHECK(cudaMemcpy(keys.data()+i*stride/2,
                    static_cast<const char*>(layer.k->data)+std::size_t(rows[i].cell)*stride,(j-i)*stride,cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(values.data()+i*vstride/2,
                    static_cast<const char*>(layer.v->data)+std::size_t(rows[i].cell)*vstride,(j-i)*vstride,cudaMemcpyDeviceToHost));
                i=j;
            }
            if(!backed)continue;
            const double transfer=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            const unsigned ratio=trace->heads/trace->key_heads;
            for(unsigned kh=0;kh<trace->key_heads;++kh)for(unsigned seg=0;seg<trace->segments;++seg){
                const auto& s=trace->samples[std::size_t(kh*ratio)*memo::trace_segments+seg];
                if(!s.valid||s.end<=s.begin||s.end-s.begin>memo::max_rows||s.end>trace->tokens)continue;
                double mass=0;bool same=true;
                for(unsigned q=0;q<ratio;++q){
                    const auto& other=trace->samples[std::size_t(kh*ratio+q)*memo::trace_segments+seg];
                    if(!other.valid||other.begin!=s.begin||other.end!=s.end||
                        std::memcmp(other.visible,s.visible,sizeof(s.visible))||
                        std::memcmp(&other.content,&s.content,sizeof(s.content))||
                        !std::isfinite(other.mass)||other.mass<0||other.mass>1.0001f){same=false;break;}
                    mass+=std::min(1.0,double(other.mass));
                }
                if(!same)continue;
                std::vector<std::int64_t> pos;
                std::vector<std::uint16_t> k,v;
                std::uint64_t generation=0;
                for(unsigned cell=s.begin;cell<s.end;++cell){
                    const auto offset=cell-s.begin;
                    if(!(s.visible[offset/32]&(1u<<(offset%32))))continue;
                    auto at=std::lower_bound(rows.begin(),rows.end(),cell,[](const Row& r,unsigned c){return r.cell<c;});
                    if(at==rows.end()||at->cell!=cell){same=false;break;}
                    const auto i=std::size_t(at-rows.begin());
                    pos.push_back(at->row.position);generation=std::max(generation,at->row.generation);
                    const auto* kr=keys.data()+i*stride/2+std::size_t(kh)*trace->width;
                    const auto* vr=values.data()+i*vstride/2+std::size_t(kh)*trace->width;
                    k.insert(k.end(),kr,kr+trace->width);v.insert(v.end(),vr,vr+trace->width);
                }
                if(!same||pos.empty())continue;
                roots_kv_vmm_head_sample sample{};
                sample.owner=o->identity;sample.group=group.id;sample.generation=generation;sample.layer=item.first;
                sample.head=kh;sample.begin=s.begin;sample.end=s.end;sample.count=unsigned(pos.size());sample.width=trace->width;
                std::memcpy(sample.visible,s.visible,sizeof(sample.visible));std::memcpy(sample.digest,s.content.words,sizeof(sample.digest));
                sample.positions=pos.data();sample.keys=k.data();sample.values=v.data();
                sample.mass=mass/ratio;sample.retrieval_us=transfer*double(pos.size())/(rows.size()*trace->key_heads);
                visit(user,sample);
            }
        }
    }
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
        total.mma_tiles+=value.mma;total.value_mma_tiles+=value.value_mma;
        total.masked_rows+=value.masked_rows;++total.enabled_buffers;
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
    for(auto& group:b->owner->index){
        auto& g=group.second;
        if(g.publish_stream){
            ggml_cuda_set_device(g.digest_device);
            CUDA_CHECK(cudaStreamSynchronize(g.publish_stream));
            CUDA_CHECK(cudaEventDestroy(g.publish_ready));
            CUDA_CHECK(cudaStreamDestroy(g.publish_stream));
            CUDA_CHECK(cudaFreeHost(g.publish_staging));
        }
        for(auto& item:group.second.layers){
            ggml_cuda_set_device(item.second.device);
            if(item.second.trace)CUDA_CHECK(cudaFree(item.second.trace));
            if(item.second.digests)CUDA_CHECK(cudaFree(item.second.digests));
        }
        if(group.second.device_generations){
            ggml_cuda_set_device(group.second.digest_device);CUDA_CHECK(cudaFree(group.second.device_generations));
        }
    }
    ggml_cuda_set_device(b->device);
    b->owner->index.clear();b->owner->memo_used=0;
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
    bool changed=false;
    // Batch zeroing on one ordered stream. Retirement also runs on
    // exceptional exit: never leave an outstanding write to a mapping.
    struct RetireZeroes {
        bool pending=false;
        ~RetireZeroes(){if(pending&&cuStreamSynchronize(nullptr)!=CUDA_SUCCESS)std::abort();}
    } retire;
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
        if(cuMemsetD8Async(b.address+offset,0,bytes,nullptr)!=CUDA_SUCCESS)
            std::abort();
        retire.pending=true;
        b.mappings.push_back({offset,bytes});
        std::fill(b.mapped.begin()+first,b.mapped.begin()+i,1);
        b.owner->stats.committed_bytes+=bytes;changed=true;
    }
    // Publish only after all new mappings are accessible and zeroed.
    // Commitment is monotonic for this buffer; old captured graphs
    // see the same pointer and new bitmap contents on their next replay.
    if(changed&&b.device_residency){
        // Same ordered stream: zeroes precede bitmap publication. The
        // host bitmap remains alive until the one retirement fence.
        CUDA_CHECK(cudaMemcpyAsync(b.device_residency,b.mapped.data(),b.mapped.size(),cudaMemcpyHostToDevice,nullptr));
        retire.pending=true;
    }
    if(retire.pending){
        CUDA_CHECK(cudaStreamSynchronize(nullptr));retire.pending=false;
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
    // Cover direct backing clears as well as the llama sequence hooks.
    for(auto& item:b->owner->index){
        auto& g=item.second;g.rows.invalidate();g.recover=true;
        std::fill(g.generations.begin(),g.generations.end(),0);
        g.dirty_first=0;g.dirty_end=unsigned(g.generations.size());
    }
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
