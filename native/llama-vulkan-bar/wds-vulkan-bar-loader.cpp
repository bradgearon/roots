// Windows local NVMe to existing portable Vulkan mapped weights.
// Bounded aligned system-RAM reads, then CPU copies to Vulkan mappings.
// ReadFile completion is NOT proof of physical peer-to-peer DMA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#include <io.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <immintrin.h>
#include <cwchar>
#include <stdexcept>
#include <string>
#include <vector>
#include "wds-vulkan-bar-loader.h"
#include "wds-vulkan-pool-api.h"
#include "wds-vulkan-metadata-cache.h"
#include "../ggml/src/ggml-vulkan/roots-native/memory-fabric/striped-storage.h"
#include "../ggml/src/ggml-vulkan/roots-native/memory-fabric/ranked-range-plan.h"
#include "../ggml/src/ggml-vulkan/roots-native/memory-fabric/tensor-range-dependencies.h"
#include "../ggml/src/ggml-vulkan/roots-native/memory-fabric/publication-gate.h"
#include "wds-vulkan-gpu-abi.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "wds-sector-layout.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

namespace {
constexpr size_t MiB = 1024ull*1024;
struct handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~handle() { reset(); }
    handle() = default;
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
    bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
    void reset(HANDLE next = INVALID_HANDLE_VALUE) { if (valid()) CloseHandle(h); h = next; }
};
bool enabled(const char * key) {
    const char * v = std::getenv(key);
    return v && std::strcmp(v,"1")==0;
}
thread_local wds_sector_scope * active_sector_scope=nullptr;
thread_local wds_rootsmap_host_scope * roots_host_scope=nullptr;
bool trace_enabled() { return enabled("WDS_NVME_TRACE"); }
// Dense GGUF layer names carry execution-order information. Unknown
// global tensors are kept ahead of the final output, after embeddings.
// This is a scheduling hint, not a graph-readiness guarantee.
uint64_t roots_layer_rank(const ggml_tensor * tensor) {
    const char * name=ggml_get_name(tensor);
    if(std::strncmp(name,"token_embd.",11)==0)return 0;
    if(std::strncmp(name,"blk.",4)==0){
        const char * p=name+4;
        uint64_t n=0;bool digit=false;
        while(*p>='0'&&*p<='9'){
            digit=true;if(n>1000000)return UINT64_MAX-1;
            n=n*10+uint64_t(*p++-'0');
        }
        if(digit&&*p=='.')return n+1;
    }
    if(std::strncmp(name,"output",6)==0)return UINT64_MAX;
    return UINT64_MAX-1;
}
bool same_file(const BY_HANDLE_FILE_INFORMATION & a, const BY_HANDLE_FILE_INFORMATION & b) {
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
        a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow &&
        a.nFileSizeHigh == b.nFileSizeHigh && a.nFileSizeLow == b.nFileSizeLow &&
        CompareFileTime(&a.ftLastWriteTime,&b.ftLastWriteTime)==0;
}
bool confirmed_nvme(HANDLE file) {
    std::vector<wchar_t> path(32768);
    DWORD n = GetFinalPathNameByHandleW(file,path.data(),DWORD(path.size()),VOLUME_NAME_GUID);
    if (!n || n >= path.size() || std::wcsncmp(path.data(),L"\\\\?\\Volume{",11)!=0) return false;
    auto end = std::wcschr(path.data(),L'}');
    if (!end) return false;
    end[1] = 0;
    handle volume;
    volume.h = CreateFileW(path.data(),0,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr);
    if (!volume.valid()) return false;
    VOLUME_DISK_EXTENTS extents{};
    DWORD got = 0;
    if (!DeviceIoControl(volume.h,IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,nullptr,0,&extents,sizeof(extents),&got,nullptr) ||
        got < sizeof(extents) || extents.NumberOfDiskExtents != 1) return false;
    handle disk;
    auto name = L"\\\\.\\PhysicalDrive" + std::to_wstring(extents.Extents[0].DiskNumber);
    disk.h = CreateFileW(name.c_str(),0,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr);
    if (!disk.valid()) return false;
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceProperty; q.QueryType = PropertyStandardQuery;
    alignas(STORAGE_DEVICE_DESCRIPTOR) std::array<unsigned char,4096> desc{};
    return DeviceIoControl(disk.h,IOCTL_STORAGE_QUERY_PROPERTY,&q,sizeof(q),desc.data(),DWORD(desc.size()),&got,nullptr) &&
        got >= offsetof(STORAGE_DEVICE_DESCRIPTOR,BusType)+sizeof(STORAGE_BUS_TYPE) &&
        reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(desc.data())->BusType == BusTypeNvme;
}
// Geometry of the exact original file, not a guessed drive default.
bool ordinary_nvme_file(const llama_file & file,HANDLE & original,BY_HANDLE_FILE_INFORMATION & before) {
    const int fd=file.file_id();
    if (fd<0) return false;
    original=reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    return original && original!=INVALID_HANDLE_VALUE && GetFileType(original)==FILE_TYPE_DISK &&
        GetFileInformationByHandle(original,&before) &&
        !(before.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE)) &&
        confirmed_nvme(original);
}
size_t open_direct(HANDLE original,const BY_HANDLE_FILE_INFORMATION & before,handle & source) {
    source.reset(ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED));
    FILE_STORAGE_INFO sectors{};
    FILE_ALIGNMENT_INFO align{};
    BY_HANDLE_FILE_INFORMATION after{};
    size_t alignment=0;
    if (source.valid() && GetFileInformationByHandle(source.h,&after) && same_file(before,after) &&
        GetFileInformationByHandleEx(source.h,FileStorageInfo,&sectors,sizeof(sectors)) &&
        GetFileInformationByHandleEx(source.h,FileAlignmentInfo,&align,sizeof(align)) && sectors.LogicalBytesPerSector) {
        alignment=std::max({size_t(sectors.LogicalBytesPerSector),size_t(sectors.PhysicalBytesPerSectorForAtomicity),
            size_t(sectors.PhysicalBytesPerSectorForPerformance),size_t(sectors.FileSystemEffectivePhysicalBytesPerSectorForAtomicity),
            size_t(align.AlignmentRequirement)+1});
    }
    if (!wds_sector::power2(alignment)||alignment>MiB) {
        source.reset(); return 0;
    }
    return alignment;
}
using buffer_map = bool (*)(ggml_backend_buffer_t,void **,size_t *);
using gpu_local_info = bool (*)(ggml_backend_buffer_t,const ggml_tensor *,size_t *);
using gpu_allocate=ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t,size_t);
using gpu_publish=int (*)(void *,size_t,const wds_vk_gpu_range *,size_t,size_t,size_t,size_t,wds_vk_gpu_stats *);
using gpu_publish_mixed=int (*)(void *,size_t,const wds_vk_gpu_range *,size_t,size_t,size_t,size_t,wds_vk_gpu_stats *,
    const wds_vk_host_range *,size_t,const uint64_t *,wds_vk_mixed_stats *);
using gpu_publish_mixed_v2=int (*)(void *,size_t,const wds_vk_gpu_range *,size_t,size_t,size_t,size_t,wds_vk_gpu_stats *,
    const wds_vk_host_range *,size_t,const uint64_t *,wds_vk_mixed_stats *,wds_vk_range_visible,void *);
// First actual model-weight graph consumer. This opt-in probe executes
// the real token embedding gather on an independent CPU backend. It
// does not modify the model, KV cache, or the later request graph.
struct early_embedding_result {
    double start_ms=0,end_ms=0;
    std::vector<float> values;
    // Only populated by the opt-in first-divergent-layer trace.
    std::vector<float> trace_qkv,trace_attention,trace_rope;
    std::vector<float> prefix_kv,logits;
    wds_early_kv_ptr resident_kv;
};
early_embedding_result roots_compute_embedding(ggml_tensor* weight,const std::vector<int32_t>& tokens,
        std::chrono::steady_clock::time_point epoch) {
    const auto now_ms=[&]{return std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-epoch).count();};
    if(!weight||!weight->buffer||!weight->data||weight->op!=GGML_OP_NONE||
       weight->view_src||!ggml_is_matrix(weight)||!ggml_is_contiguous(weight)||
       !ggml_backend_buffer_is_host(weight->buffer)||tokens.empty()||tokens.size()>128||
       std::any_of(tokens.begin(),tokens.end(),[&](int32_t t){return t<0||t>=weight->ne[1];})||
       weight->ne[0]<=0||weight->ne[0]>65536)
        throw std::runtime_error("early embedding weight/token eligibility");
    auto dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev)throw std::runtime_error("early embedding CPU backend unavailable");
    ggml_backend_ptr backend(ggml_backend_dev_init(dev,nullptr));
    if(!backend||!ggml_backend_supports_buft(backend.get(),ggml_backend_buffer_get_type(weight->buffer)))
        throw std::runtime_error("early embedding CPU weight buffer unsupported");
    // Only the graph metadata, one token and one output row are allocated.
    ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead()+ggml_graph_overhead_custom(16,false)+4096,nullptr,true}));
    if(!ctx)throw std::runtime_error("early embedding graph context");
    auto* ids=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I32,tokens.size());
    auto* output=ggml_get_rows(ctx.get(),weight,ids);
    if(output->type!=GGML_TYPE_F32||!ggml_backend_supports_op(backend.get(),output))
        throw std::runtime_error("early embedding GET_ROWS unsupported");
    auto* graph=ggml_new_graph_custom(ctx.get(),16,false);
    ggml_build_forward_expand(graph,output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()));
    if(!buffer)throw std::runtime_error("early embedding graph allocation");
    ggml_backend_tensor_set(ids,tokens.data(),0,tokens.size()*sizeof(int32_t));
    early_embedding_result result;
    result.start_ms=now_ms();
    if(ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("early embedding graph execution");
    result.end_ms=now_ms();
    result.values.resize(static_cast<size_t>(weight->ne[0])*tokens.size());
    ggml_backend_tensor_get(output,result.values.data(),0,result.values.size()*sizeof(float));
    for(float v:result.values)if(!std::isfinite(v))throw std::runtime_error("early embedding nonfinite");
    return result;
}
// Opt-in thread count for independent early CPU graphs. The live context
// configures its own backend separately; leave its settings untouched.
void roots_configure_early_cpu_threads(ggml_backend_t backend,const char* graph) {
    const char* value=std::getenv("WDS_NVME_EARLY_CPU_THREADS");
    if(!value||!*value||std::strcmp(value,"0")==0)return;
    char* end=nullptr;
    errno=0;
    const long n=std::strtol(value,&end,10);
    if(errno||end==value||*end||n<1||n>64)
        throw std::runtime_error("early CPU thread count invalid");
    auto* dev=ggml_backend_get_device(backend);
    if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU)
        throw std::runtime_error("early CPU thread backend invalid");
    auto* reg=ggml_backend_dev_backend_reg(dev);
    auto set_threads=reg?reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads")):nullptr;
    if(!set_threads)throw std::runtime_error("early CPU thread setter unavailable");
    set_threads(backend,int(n));
    std::fprintf(stderr,"roots early CPU threads: graph=%s threads=%ld\n",graph,n);
}
// CPU-only, separate Q/K/V Mistral3 projection, using the actual loaded
// model weights and early prompt activation. No RoPE, KV writes or FFN yet.
early_embedding_result roots_compute_qkv(const std::vector<ggml_tensor*>& weights,float eps,
        const std::vector<float>& input,size_t tokens,std::chrono::steady_clock::time_point epoch,
        ggml_backend_dev_t destination=nullptr) {
    if(weights.size()!=4||!tokens||tokens>128||!std::isfinite(eps)||eps<=0)
        throw std::runtime_error("early QKV eligibility");
    auto* norm=weights[0];
    const auto width=norm->ne[0];
    if(width<=0||width>65536||input.size()!=size_t(width)*tokens||
       norm->type!=GGML_TYPE_F32||norm->ne[1]!=1||norm->ne[2]!=1||norm->ne[3]!=1)
        throw std::runtime_error("early QKV norm shape");
    auto dev=destination?destination:ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev)throw std::runtime_error("early QKV backend unavailable");
    ggml_backend_ptr backend(ggml_backend_dev_init(dev,nullptr));
    if(!backend)throw std::runtime_error("early QKV CPU backend init");
    if(!destination)roots_configure_early_cpu_threads(backend.get(),"qkv");
    for(auto* w:weights){
        if(!w||!w->buffer||!w->data||w->view_src||w->op!=GGML_OP_NONE||
           !ggml_is_contiguous(w)||
           (destination?ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer))!=destination:
                         !ggml_backend_buffer_is_host(w->buffer))||
           !ggml_backend_supports_buft(backend.get(),ggml_backend_buffer_get_type(w->buffer))||
           w->ne[0]!=width||w->ne[1]<=0||w->ne[1]>65536||w->ne[2]!=1||w->ne[3]!=1)
            throw std::runtime_error("early QKV weight shape/buffer");
    }
    ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead()+ggml_graph_overhead_custom(32,false)+4096,nullptr,true}));
    if(!ctx)throw std::runtime_error("early QKV graph context");
    auto* x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,width,tokens);
    auto* rms=ggml_rms_norm(ctx.get(),x,eps);
    auto* scaled=ggml_mul(ctx.get(),rms,norm);
    auto* graph=ggml_new_graph_custom(ctx.get(),32,false);
    std::vector<ggml_tensor*> outputs;
    for(size_t i=1;i<weights.size();++i){
        auto* y=ggml_mul_mat(ctx.get(),weights[i],scaled);
        if(y->type!=GGML_TYPE_F32||!ggml_backend_supports_op(backend.get(),y))
            throw std::runtime_error("early QKV matmul unsupported");
        ggml_build_forward_expand(graph,y);
        outputs.push_back(y);
    }
    if(!ggml_backend_supports_op(backend.get(),rms)||!ggml_backend_supports_op(backend.get(),scaled))
        throw std::runtime_error("early QKV norm unsupported");
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()));
    if(!buffer)throw std::runtime_error("early QKV graph allocation");
    ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
    const auto now=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-epoch).count();};
    early_embedding_result result;
    result.start_ms=now();
    if(ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("early QKV graph execution");
    result.end_ms=now();
    for(auto* y:outputs){
        const auto offset=result.values.size();
        result.values.resize(offset+size_t(ggml_nelements(y)));
        ggml_backend_tensor_get(y,result.values.data()+offset,0,ggml_nbytes(y));
    }
    for(float v:result.values)if(!std::isfinite(v))throw std::runtime_error("early QKV nonfinite");
    return result;
}
// Full dense layer-zero prefill probe. Independent causal F16 K/V
// attention, no mutation of the live request's KV cache.
// Compare public GGML tensor metadata; the pinned engine does not expose
// ggml_are_same_layout to this translation unit.
bool roots_same_activation_layout(const ggml_tensor* a,const ggml_tensor* b){
    if(a->type!=b->type)return false;
    for(int i=0;i<GGML_MAX_DIMS;++i){
        if(a->ne[i]!=b->ne[i]||a->nb[i]!=b->nb[i])return false;
    }
    return true;
}
// Ingress-local owner: retain only the most recent GPU graph allocation.
struct roots_resident_boundary {
    ggml_backend_ptr backend;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor* out=nullptr;
};
early_embedding_result roots_compute_layer(const wds_early_layer_spec& spec,
        const std::vector<float>& embedding,const std::vector<float>& qkv,size_t n,
        std::chrono::steady_clock::time_point epoch,bool trace=false,ggml_backend_dev_t destination=nullptr,
        const std::vector<ggml_tensor*>* fused_qkv=nullptr,roots_resident_boundary* resident=nullptr,
        const wds_early_logits_result* first_logits=nullptr,
        ggml_tensor* ingress_input=nullptr,ggml_backend_t ingress_backend=nullptr){
    if(first_logits&&(!destination||!fused_qkv||trace||resident||!enabled("WDS_NVME_EARLY_PREFIX_REUSE")))
        throw std::runtime_error("early first logits eligibility");
    if(resident&&(!destination||!fused_qkv||trace))
        throw std::runtime_error("early resident GPU eligibility");
    if(fused_qkv&&(!destination||trace||fused_qkv->size()!=4||!qkv.empty()))
        throw std::runtime_error("early fused GPU QKV eligibility");
    const auto& w=spec.weights;
    const int64_t d=spec.head_dim,h=spec.heads,hk=spec.kv_heads;
    // Qwen2 GPU comparison only: separate QKV and layer graphs, no
    // resident/fused path or GPU KV substitution until qualified.
    if(spec.qwen2_biases&&(fused_qkv||resident||first_logits||trace||
       enabled("WDS_NVME_EARLY_GPU_CHAIN_REUSE")||
       (destination&&(!enabled("WDS_NVME_EARLY_GPU_LAYER")||
                      !enabled("WDS_NVME_EARLY_LAYER_COMPARE")||
                      enabled("WDS_NVME_EARLY_PREFIX_REUSE")))))
        throw std::runtime_error("Qwen2 early GPU layer is comparison only");
    if((spec.qwen2_biases?w.size()!=8:(w.size()!=5&&w.size()!=6))||!n||n>128||d<=0||h<=0||hk<=0||h%hk||
       d>1024||h>256||!w[1]||!std::isfinite(spec.eps)||spec.eps<=0)
        throw std::runtime_error("early layer eligibility");
    // Mistral3 resolves the default (zero metadata scale) to 1/sqrt(d)
    // before constructing the graph. A zero here is an uninitialized spec.
    if(!std::isfinite(spec.kq_scale)||spec.kq_scale==0.0f)
        throw std::runtime_error("early layer unresolved attention scale");
    const int64_t width=w[1]->ne[0],ff=w[2]->ne[1];
    if(width<=0||width>65536||ff<=0||ff>262144||
       ((!ingress_input&&!(resident&&resident->out))&&embedding.size()!=size_t(width)*n)||(!fused_qkv&&qkv.size()!=size_t(d*(h+2*hk))*n)||
       w[1]->type!=GGML_TYPE_F32||w[1]->ne[1]!=1||
       w[0]->ne[0]!=d*h||w[0]->ne[1]!=width||
       w[2]->ne[0]!=width||w[3]->ne[0]!=width||w[3]->ne[1]!=ff||
       w[4]->ne[0]!=ff||w[4]->ne[1]!=width)
        throw std::runtime_error("early layer weight shape");
    auto dev=destination?destination:ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev)throw std::runtime_error("early layer backend unavailable");
    ggml_backend_ptr owned_backend;
    if(resident){
        if(!resident->backend)resident->backend.reset(ggml_backend_dev_init(dev,nullptr));
    }else if(!ingress_backend)owned_backend.reset(ggml_backend_dev_init(dev,nullptr));
    auto* backend=resident?resident->backend.get():ingress_backend?ingress_backend:owned_backend.get();
    if(!backend||ggml_backend_get_device(backend)!=dev)
        throw std::runtime_error("early layer backend init/device");
    if(!destination)roots_configure_early_cpu_threads(backend,"layer");
    for(auto* t:w){
        if(!t||!t->buffer||!t->data||t->view_src||t->op!=GGML_OP_NONE||
           !ggml_is_contiguous(t)||
           (destination?ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer))!=destination:
                         !ggml_backend_buffer_is_host(t->buffer))||
           !ggml_backend_supports_buft(backend,ggml_backend_buffer_get_type(t->buffer)))
            throw std::runtime_error("early layer weight buffer unsupported");
    }
    if(spec.qwen2_biases){
        for(size_t i=5;i<8;++i){
            const auto* b=w[i];
            if(b->type!=GGML_TYPE_F32||b->ne[0]!=d*(i==5?h:hk)||
               b->ne[1]!=1||b->ne[2]!=1||b->ne[3]!=1)
                throw std::runtime_error("Qwen2 early layer bias shape");
        }
    }
    if(fused_qkv){
        for(size_t i=0;i<4;++i){
            auto* t=(*fused_qkv)[i];
            const int64_t rows=i==0?1:i==1?d*h:d*hk;
            if(!t||!t->buffer||!t->data||t->view_src||t->op!=GGML_OP_NONE||
               !ggml_is_contiguous(t)||t->ne[0]!=width||t->ne[1]!=rows||
               t->ne[2]!=1||t->ne[3]!=1||(i==0&&t->type!=GGML_TYPE_F32)||
               ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer))!=destination||
               !ggml_backend_supports_buft(backend,ggml_backend_buffer_get_type(t->buffer)))
                throw std::runtime_error("early fused GPU QKV weight shape/buffer");
        }
    }
    ggml_context_ptr ctx(ggml_init({112*ggml_tensor_overhead()+ggml_graph_overhead_custom(128,false)+4096,nullptr,true}));
    if(!ctx)throw std::runtime_error("early layer graph context");
    auto* c=ctx.get();
    auto* x=ggml_new_tensor_2d(c,GGML_TYPE_F32,width,n);
    // Bind a fresh graph leaf to the preceding completed device allocation.
    // Do not link its original op or src[]: that would rebuild the old graph.
    auto* prev=resident&&resident->out?resident->out:ingress_input;
    const bool aliased=prev!=nullptr;
    if(aliased){
        if((resident&&(!resident->buffer||!resident->ctx))||!prev->buffer||!prev->data||prev->view_src||
           ggml_backend_buffer_is_host(prev->buffer)||
           ggml_backend_buffer_get_type(prev->buffer)!=ggml_backend_get_default_buffer_type(backend)||
           !roots_same_activation_layout(prev,x)||
           ggml_backend_tensor_alloc(prev->buffer,x,prev->data)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("early resident GPU boundary alias");
    }
    ggml_tensor * q0=nullptr,* k0=nullptr,* v0=nullptr;
    if(fused_qkv){
        const auto& p=*fused_qkv;
        auto* normalized=ggml_mul(c,ggml_rms_norm(c,x,spec.eps),p[0]);
        q0=ggml_reshape_3d(c,ggml_mul_mat(c,p[1],normalized),d,h,n);
        k0=ggml_reshape_3d(c,ggml_mul_mat(c,p[2],normalized),d,hk,n);
        v0=ggml_reshape_3d(c,ggml_mul_mat(c,p[3],normalized),d,hk,n);
    }else{
        q0=ggml_new_tensor_3d(c,GGML_TYPE_F32,d,h,n);
        k0=ggml_new_tensor_3d(c,GGML_TYPE_F32,d,hk,n);
        v0=ggml_new_tensor_3d(c,GGML_TYPE_F32,d,hk,n);
    }
    auto* pos=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
    // Match llama_kv_cache::get_n_kv for a fresh single sequence.
    // The probe admits at most 128 tokens; live KV views pad to 256.
    const size_t nk=GGML_PAD(n,256);
    auto* mask32=ggml_new_tensor_2d(c,GGML_TYPE_F32,nk,n);
    auto* factors=!spec.qwen2_biases&&w.size()==6?w[5]:nullptr;
    auto* q_live=q0; auto* k_live=k0; auto* v_live=v0;
    if(spec.qwen2_biases){
        auto add_bias=[&](ggml_tensor* raw,ggml_tensor* bias,int64_t heads){
            auto* flat=ggml_reshape_2d(c,raw,d*heads,n);
            return ggml_reshape_3d(c,ggml_add(c,flat,bias),d,heads,n);
        };
        q_live=add_bias(q0,w[5],h);
        k_live=add_bias(k0,w[6],hk);
        v_live=add_bias(v0,w[7],hk);
    }
    auto rotate=[&](ggml_tensor* t){
        return ggml_rope_ext(c,t,pos,factors,int(d),spec.qwen2_biases?GGML_ROPE_TYPE_NEOX:GGML_ROPE_TYPE_NORMAL,spec.ctx_orig,
            spec.base,spec.scale,spec.ext_factor,spec.attn_factor,spec.beta_fast,spec.beta_slow);
    };
    auto* q_rot=rotate(q_live);
    ggml_tensor* temp=nullptr;
    if(spec.temp_scale!=0.0f){
        if(!spec.temp_length)throw std::runtime_error("early layer attention temperature length");
        temp=ggml_new_tensor_3d(c,GGML_TYPE_F32,1,1,n);
        q_rot=ggml_mul(c,q_rot,temp);
    }
    auto* q=ggml_permute(c,q_rot,0,2,1,3);
    auto* k_rot=rotate(k_live);
    // Pad in F32 before the cast (CPU pad supports F32). Preserve the
    // original unpadded projections for diagnostics. All added rows are
    // zero, and masked with -infinity below.
    auto* k_padded=ggml_cast(c,ggml_pad(c,k_rot,0,0,nk-n,0),GGML_TYPE_F16);
    auto* v_padded=ggml_cast(c,ggml_pad(c,v_live,0,0,nk-n,0),GGML_TYPE_F16);
    auto* k=ggml_permute(c,k_padded,0,2,1,3);
    auto* v=ggml_permute(c,v_padded,0,2,1,3);
    auto* mask=ggml_cast(c,mask32,GGML_TYPE_F16);
    auto* attn=ggml_flash_attn_ext(c,q,k,v,mask,spec.kq_scale,0.0f,0.0f);
    ggml_prec_set_acc(attn,GGML_PREC_F32);
    // Ordinary KV-backed build_attn_mha passes zero for n_kv_max.
    ggml_flash_attn_ext_set_n_kv_max(attn,0);
    auto* attn_out=ggml_mul_mat(c,w[0],ggml_reshape_2d(c,attn,d*h,n));
    // Mistral3 gathers the requested output row BEFORE the final FFN.
    ggml_tensor* selected=nullptr;
    auto* residual_input=x;
    if(first_logits){
        selected=ggml_new_tensor_1d(c,GGML_TYPE_I32,1);
        attn_out=ggml_get_rows(c,attn_out,selected);
        residual_input=ggml_get_rows(c,x,selected);
    }
    auto* residual=(first_logits||spec.qwen2_biases)?ggml_add(c,attn_out,residual_input):ggml_add(c,x,attn_out);
    auto* norm=ggml_mul(c,ggml_rms_norm(c,residual,spec.eps),w[1]);
    auto* up=ggml_mul_mat(c,w[2],norm);
    auto* gate=ggml_mul_mat(c,w[3],norm);
    auto* ffn=ggml_mul_mat(c,w[4],ggml_swiglu_split(c,gate,up));
    auto* out=(first_logits||spec.qwen2_biases)?ggml_add(c,ffn,residual):ggml_add(c,residual,ffn);
    ggml_tensor* logits=nullptr;
    if(first_logits){
        auto* nw=first_logits->norm_weight;
        auto* ow=first_logits->output_weight;
        for(auto* t:{nw,ow}){
            if(!t||!t->buffer||!t->data||t->view_src||t->op!=GGML_OP_NONE||
               !ggml_is_contiguous(t)||t->ne[0]!=width||t->ne[2]!=1||t->ne[3]!=1||
               ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer))!=destination||
               !ggml_backend_supports_buft(backend,ggml_backend_buffer_get_type(t->buffer)))
                throw std::runtime_error("early first logits weight/device");
        }
        if(nw->type!=GGML_TYPE_F32||nw->ne[1]!=1||ow->ne[1]<=0||ow->ne[1]>1048576||
           ow->type==GGML_TYPE_NVFP4)
            throw std::runtime_error("early first logits output geometry");
        out=ggml_mul(c,ggml_rms_norm(c,out,spec.eps),nw);
        logits=ggml_mul_mat(c,ow,out);
    }
    auto* graph=ggml_new_graph_custom(c,128,false);
    ggml_build_forward_expand(graph,logits?logits:out);
    for(int i=0;i<ggml_graph_n_nodes(graph);++i){
        auto* op=ggml_graph_node(graph,i);
        if(!ggml_backend_supports_op(backend,op))
            throw std::runtime_error(std::string("early layer op unsupported: ")+ggml_op_name(op->op));
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(c,backend));
    if(!buffer)throw std::runtime_error("early layer graph allocation");
    if(aliased){
        if(x->data!=prev->data||x->buffer!=prev->buffer)
            throw std::runtime_error("early resident GPU alias overwritten");
    }else ggml_backend_tensor_set(x,embedding.data(),0,ggml_nbytes(x));
    if(!fused_qkv){
        size_t offset=0;
        for(auto* t:{q0,k0,v0}){
            ggml_backend_tensor_set(t,qkv.data()+offset,0,ggml_nbytes(t));
            offset+=ggml_nbytes(t)/sizeof(float);
        }
    }
    std::vector<int32_t> positions(n);
    std::vector<float> masks(n*nk,-INFINITY);
    for(size_t i=0;i<n;++i){
        positions[i]=int32_t(i);
        for(size_t j=0;j<=i;++j)masks[i*nk+j]=0.0f;
    }
    if(selected){
        const int32_t last=int32_t(n-1);
        ggml_backend_tensor_set(selected,&last,0,sizeof(last));
    }
    ggml_backend_tensor_set(pos,positions.data(),0,ggml_nbytes(pos));
    ggml_backend_tensor_set(mask32,masks.data(),0,ggml_nbytes(mask32));
    if(temp){
        std::vector<float> factors(n);
        for(size_t i=0;i<n;++i){
            if(spec.temp_pow)
                factors[i]=float(std::exp(double(spec.temp_scale)*std::log1p((double(i)+spec.temp_offset)/double(spec.temp_length))));
            else
                factors[i]=float(std::log(std::floor((float(i)+spec.temp_offset)/spec.temp_length)+1.0)*spec.temp_scale+1.0);
            if(!std::isfinite(factors[i]))throw std::runtime_error("early layer attention temperature nonfinite");
        }
        ggml_backend_tensor_set(temp,factors.data(),0,ggml_nbytes(temp));
    }
    const auto now=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-epoch).count();};
    early_embedding_result result;
    result.start_ms=now();
    if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("early layer graph execution");
    result.end_ms=now();
    const bool defer_activation=resident&&!first_logits&&
        enabled("WDS_NVME_EARLY_DEFER_ACTIVATION")&&enabled("WDS_NVME_EARLY_KV_RESIDENT")&&
        enabled("WDS_NVME_EARLY_PREFIX_COMPACT")&&enabled("WDS_NVME_EARLY_GPU_CHAIN_REUSE");
    if(!defer_activation){
        result.values.resize(size_t(width)*(first_logits?1:n));
        ggml_backend_tensor_get(out,result.values.data(),0,ggml_nbytes(out));
    }
    if(logits){
        result.logits.resize(size_t(ggml_nelements(logits)));
        ggml_backend_tensor_get(logits,result.logits.data(),0,ggml_nbytes(logits));
        for(float value:result.logits)if(!std::isfinite(value))
            throw std::runtime_error("early first logits nonfinite");
    }
    if(enabled("WDS_NVME_EARLY_PREFIX_REUSE")){
        // Preserve F32 post-RoPE K and raw V; ordinary set_rows will round
        // to F16 at the actual request's destination indices.
        const size_t count=size_t(d*hk)*n;
        // Allocate just the two persistent projections, not the entire
        // temporary layer graph. No GPU-to-host transfer on the resident path.
        if(destination&&enabled("WDS_NVME_EARLY_KV_RESIDENT")){
            auto payload=std::make_shared<wds_early_resident_kv>();
            payload->ctx.reset(ggml_init({5*ggml_tensor_overhead()+1024,nullptr,true}));
            if(payload->ctx){
                payload->k=ggml_new_tensor_3d(payload->ctx.get(),GGML_TYPE_F32,d,hk,n);
                payload->v=ggml_new_tensor_3d(payload->ctx.get(),GGML_TYPE_F32,d,hk,n);
                if(defer_activation)payload->activation=ggml_new_tensor_2d(payload->ctx.get(),GGML_TYPE_F32,width,n);
                payload->buffer.reset(ggml_backend_alloc_ctx_tensors(payload->ctx.get(),backend));
                if(payload->buffer&&!ggml_backend_buffer_is_host(payload->buffer.get())&&
                   roots_same_activation_layout(k_rot,payload->k)&&roots_same_activation_layout(v0,payload->v)&&
                   (!payload->activation||roots_same_activation_layout(out,payload->activation))){
                    ggml_backend_tensor_copy(k_rot,payload->k);
                    ggml_backend_tensor_copy(v0,payload->v);
                    if(payload->activation)ggml_backend_tensor_copy(out,payload->activation);
                    result.resident_kv=std::move(payload);
                    std::fprintf(stderr,"roots early KV resident prepared: bytes=%zu\n",2*count*sizeof(float));
                }
            }
        }
        if(!result.resident_kv){
            result.prefix_kv.resize(2*count);
            ggml_backend_tensor_get(k_rot,result.prefix_kv.data(),0,count*sizeof(float));
            ggml_backend_tensor_get(v_live,result.prefix_kv.data()+count,0,count*sizeof(float));
            for(float value:result.prefix_kv)if(!std::isfinite(value))
                throw std::runtime_error("early prefix nonfinite KV");
        }
    }
    if(defer_activation&&(!result.resident_kv||!result.resident_kv->activation)){
        // Allocation or geometry fallback: preserve the ordinary host result.
        result.values.resize(size_t(width)*n);
        ggml_backend_tensor_get(out,result.values.data(),0,ggml_nbytes(out));
    }
    if(trace){
        std::fprintf(stderr,"roots early attention geometry: backend=%s tokens=%zu kv=%zu kv_max=0 q_stride=%zu k_stride=%zu v_stride=%zu scale=%.9g\n",
            ggml_backend_name(backend),n,nk,q->nb[1],k->nb[1],v->nb[1],double(spec.kq_scale));
        result.trace_qkv=qkv;
        result.trace_attention.resize(size_t(ggml_nelements(attn)));
        ggml_backend_tensor_get(attn,result.trace_attention.data(),0,ggml_nbytes(attn));
        // Q after temperature scaling, K after RoPE, then cache-rounded K/V.
        for(auto* t:{q_rot,k_rot,k_padded,v_padded}){
            const size_t count=t->type==GGML_TYPE_F16?size_t(d*hk)*n:size_t(ggml_nelements(t));
            const size_t off=result.trace_rope.size();
            result.trace_rope.resize(off+count);
            if(t->type==GGML_TYPE_F32){
                ggml_backend_tensor_get(t,result.trace_rope.data()+off,0,ggml_nbytes(t));
            }else{
                std::vector<ggml_fp16_t> half(count);
                ggml_backend_tensor_get(t,half.data(),0,count*sizeof(ggml_fp16_t));
                for(size_t i=0;i<count;++i)result.trace_rope[off+i]=ggml_fp16_to_fp32(half[i]);
            }
        }
    }
    for(float value:result.values)if(!std::isfinite(value))throw std::runtime_error("early layer nonfinite");
    if(resident){
        // graph_compute is synchronous, and all diagnostic reads completed.
        // Only now may the preceding allocation (aliased by x) be released.
        if(!out->buffer||!out->data||out->view_src||ggml_backend_buffer_is_host(out->buffer)||
           ggml_backend_buffer_get_type(out->buffer)!=ggml_backend_get_default_buffer_type(backend))
            throw std::runtime_error("early resident GPU output buffer");
        resident->out=nullptr;
        resident->buffer.reset();
        resident->ctx.reset();
        resident->ctx=std::move(ctx);
        resident->buffer=std::move(buffer);
        resident->out=out;
    }
    return result;
}
// One future per contiguous admitted layer; never wait in the storage callback.
// Each stage captures its predecessor and immutable model-owned weights.
struct roots_chain_stage {
    wds_early_chain_spec spec;
    std::vector<size_t> pending;
    size_t pending_at_submit=0;
    std::shared_future<early_embedding_result> task;
};
struct raw_tensor_observer {
    roots::memory::tensor_range_dependencies dependencies;
    roots::memory::publication_gate visible;
    size_t gpu_ranges=0;
    std::chrono::steady_clock::time_point started=std::chrono::steady_clock::now();
    double first_ms=0,last_ms=0;
    size_t pending_at_first=0;
    size_t embedding_range=SIZE_MAX,embedding_pending=0;
    ggml_tensor* embedding=nullptr;
    int32_t embedding_token=1;
    std::vector<int32_t> embedding_tokens;
    // Last member: the async future joins before the observer is destroyed,
    // including exception paths; model/weight owners outlive this scope.
    std::shared_future<early_embedding_result> embedding_task;
    std::vector<ggml_tensor*> qkv_weights;
    std::vector<size_t> qkv_pending_ranges;
    float qkv_eps=0;
    size_t qkv_pending_at_submit=0;
    std::shared_future<early_embedding_result> qkv_task;
    wds_early_layer_spec layer;
    std::vector<size_t> layer_pending_ranges;
    size_t layer_pending_at_submit=0;
    std::shared_future<early_embedding_result> layer_task;
    std::vector<roots_chain_stage> chain;
    // The default owner-thread path is unchanged. The opt-in worker owns
    // GPU execution and receives only fully published contiguous stages.
    struct gpu_stage_state {
        wds_early_chain_spec spec;
        ggml_backend_dev_t device=nullptr;
        std::vector<size_t> pending,required;
        early_embedding_result result;
        bool attempted=false;
        size_t pending_at_submit=0;
        double dispatch_ms=0,finish_ms=0;
    };
    std::vector<gpu_stage_state> gpu_chain;
    wds_early_logits_result final_spec;
    std::vector<size_t> final_pending,final_required;
    early_embedding_result final_result;
    bool final_admitted=false,final_queued=false;
    double final_dispatch_ms=0,final_finish_ms=0;
    roots_resident_boundary gpu_boundary;
    std::mutex gpu_mutex;
    std::condition_variable gpu_cv;
    size_t gpu_queued=0,gpu_finished=0;
    bool gpu_closed=false;
    std::future<void> gpu_worker;
    // Independent RAX diagnostic; ready is published by the SAME acquire
    // gate that owns the weight ranges. Never dereference an incomplete tail.
    ggml_tensor* rax_embedding=nullptr;
    std::vector<ggml_tensor*> rax_weights;
    std::vector<int32_t> rax_tokens;
    std::vector<size_t> rax_required;
    ggml_backend_dev_t rax_device=nullptr;
    float rax_eps=0,rax_scale=1;
    size_t rax_pending_at_submit=0;
    std::future<early_embedding_result> rax_task;
    bool rax_joined=false;
    early_embedding_result rax_result;
    void queue_rax(){
        if(!rax_embedding||!rax_device||rax_task.valid()||rax_joined||
            !dependencies.ranges_pending()||!visible.ready(rax_required))return;
        rax_pending_at_submit=dependencies.ranges_pending();
        // The callback does not wait for the CPU embedding or Vulkan graph.
        // Worker owns its own backend context on the SAME device; transfer
        // and compute queue coordination remains with the backend.
        rax_task=std::async(std::launch::async,[this]{
            const auto begin=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-started).count();
            auto x=roots_compute_embedding(rax_embedding,rax_tokens,started).values;
            for(float& v:x)v*=rax_scale;
            auto y=roots_compute_qkv(rax_weights,rax_eps,x,rax_tokens.size(),started,rax_device);
            y.start_ms=begin;
            y.end_ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-started).count();
            return y;
        });
    }
    void finish_rax() noexcept{
        if(!rax_task.valid())return;
        try{rax_result=rax_task.get();}
        catch(const std::exception& ex){
            std::fprintf(stderr,"rax_vk_ingress_failure reason=%s\n",ex.what());
        }catch(...){std::fprintf(stderr,"rax_vk_ingress_failure reason=unknown\n");}
        rax_joined=true;
    }
    void report_rax(double ingress_end,bool success){
        finish_rax();
        if(!rax_embedding)return;
        if(!rax_joined){
            std::fprintf(stderr,"rax_vk_ingress_admission=no reason=no_fully_visible_dependencies_before_end\n");
            return;
        }
        // Compare the same immutable raw projection operands after ingress.
        // This is overlap validation, not proof of full Gemma logits.
        if(!success||rax_result.values.empty()){
            std::fprintf(stderr,"rax_vk_ingress_result qualified=no reason=failed_or_empty\n");
            return;
        }
        try{
            auto x=roots_compute_embedding(rax_embedding,rax_tokens,started).values;
            for(float& v:x)v*=rax_scale;
            const auto late=roots_compute_qkv(rax_weights,rax_eps,x,rax_tokens.size(),started,rax_device);
            bool exact=late.values==rax_result.values;
            const bool overlap=rax_pending_at_submit&&rax_result.start_ms<ingress_end;
            const bool retired=overlap&&rax_result.end_ms<=ingress_end;
            std::fprintf(stderr,"rax_vk_ingress_result elements=%zu pending_at_submit=%zu start_ms=%.3f end_ms=%.3f ingress_end_ms=%.3f overlap=%d retired_before_end=%d exact_replay=%d live_reuse=no\n",
                rax_result.values.size(),rax_pending_at_submit,rax_result.start_ms,rax_result.end_ms,
                ingress_end,int(overlap),int(retired),int(exact));
        }catch(const std::exception& ex){std::fprintf(stderr,"rax_vk_ingress_compare_failure reason=%s\n",ex.what());}
    }
    static std::vector<bool> domains(size_t gpu,size_t host){
        std::vector<bool> v(gpu+host,true);std::fill(v.begin(),v.begin()+gpu,false);return v;
    }
    explicit raw_tensor_observer(size_t gpu,size_t host):dependencies(gpu+host),visible(domains(gpu,host)),gpu_ranges(gpu){}
    ~raw_tensor_observer(){finish_rax();finish_gpu_worker();}
    bool run_gpu_stage(size_t i,const std::shared_future<early_embedding_result>& previous){
        auto& stage=gpu_chain[i];
        const auto now=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();};
        stage.dispatch_ms=now();
        try{
            if(!visible.ready(stage.required))throw std::runtime_error("graph pipe range not compute visible");
            const auto& x=i?gpu_chain[i-1].result.values:previous.get().values;
            const auto n=embedding_tokens.size();
            if(enabled("WDS_NVME_EARLY_GPU_FUSED")){
                const bool resident=enabled("WDS_NVME_EARLY_GPU_RESIDENT");
                const bool aliased=resident&&gpu_boundary.out;
                stage.result=roots_compute_layer(stage.spec.layer,x,{},n,started,false,stage.device,&stage.spec.qkv,
                    resident?&gpu_boundary:nullptr);
                const size_t activation_bytes=wds_early_activation_elements(stage.result.values,stage.result.resident_kv)*sizeof(float);
                if(resident){
                    std::fprintf(stderr,"roots early GPU resident: layer=%zu aliased=%d upload_elided=%zu diagnostic_readback=%zu\n",
                        chain.size()+1+i,int(aliased),aliased?activation_bytes:size_t(0),
                        stage.result.values.size()*sizeof(float));
                    if(stage.result.resident_kv&&stage.result.resident_kv->activation)
                        std::fprintf(stderr,"roots early activation deferred: layer=%zu bytes=%zu\n",chain.size()+1+i,activation_bytes);
                }
                const size_t bytes=size_t(stage.spec.layer.head_dim)*
                    size_t(stage.spec.layer.heads+2*stage.spec.layer.kv_heads)*n*sizeof(float);
                std::fprintf(stderr,"roots early GPU fused: layer=%zu qkv_readback_elided=%zu qkv_upload_elided=%zu input_upload_elided=%zu\n",
                    chain.size()+1+i,bytes,bytes,activation_bytes);
            }else{
                const auto q=roots_compute_qkv(stage.spec.qkv,stage.spec.layer.eps,x,n,started,stage.device);
                stage.result=roots_compute_layer(stage.spec.layer,x,q.values,n,started,false,stage.device);
                stage.result.start_ms=q.start_ms;
            }
            stage.finish_ms=now();
        }catch(const std::exception& ex){
            stage.result={};
            std::fprintf(stderr,"roots early GPU layer failure: layer=%zu reason=%s\n",chain.size()+1+i,ex.what());
            return false;
        }catch(...){
            stage.result={};
            std::fprintf(stderr,"roots early GPU layer failure: layer=%zu reason=unknown\n",chain.size()+1+i);
            return false;
        }
        return true;
    }
    void run_final_logits(){
        try{
            if(!visible.ready(final_required))throw std::runtime_error("graph pipe final dependencies not visible");
            auto& prior=gpu_chain.back().result;
            auto* input=prior.resident_kv?prior.resident_kv->activation:nullptr;
            auto* backend=gpu_boundary.backend.get();
            if(!input||!backend)throw std::runtime_error("final ingress activation not resident");
            const auto now=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();};
            final_dispatch_ms=now();
            final_result=roots_compute_layer(final_spec.spec.layer,prior.values,{},embedding_tokens.size(),
                started,false,gpu_chain.back().device,&final_spec.spec.qkv,nullptr,&final_spec,input,backend);
            final_finish_ms=now();
        }catch(const std::exception& ex){
            final_result={};
            std::fprintf(stderr,"roots ingress logits fallback: reason=%s\n",ex.what());
        }catch(...){final_result={};}
    }
    void queue_gpu(const std::shared_future<early_embedding_result>& previous){
        // The last CPU stage must have been admitted, not just an earlier
        // ready stage under adaptive out-of-order storage publication.
        if(!previous.valid()||gpu_chain.empty()||(!chain.empty()&&!chain.back().task.valid()))return;
        std::lock_guard<std::mutex> lock(gpu_mutex);
        const auto pending=dependencies.ranges_pending();
        while(gpu_queued<gpu_chain.size()&&gpu_chain[gpu_queued].pending.empty()&&pending&&
              visible.ready(gpu_chain[gpu_queued].required)){
            auto& stage=gpu_chain[gpu_queued++];
            stage.attempted=true;
            stage.pending_at_submit=pending;
        }
        if(final_admitted&&gpu_queued==gpu_chain.size()&&final_pending.empty()&&visible.ready(final_required))final_queued=true;
        if(gpu_queued&&!gpu_worker.valid()){
            gpu_worker=std::async(std::launch::async,[this,previous]{
                previous.wait(); // never block the storage publication callback
                for(size_t i=0;;++i){
                    {
                        std::unique_lock<std::mutex> lock(gpu_mutex);
                        gpu_cv.wait(lock,[&]{return gpu_closed||i<gpu_queued||(i==gpu_chain.size()&&final_queued);});
                        if(i>=gpu_queued&&!(i==gpu_chain.size()&&final_queued))return;
                    }
                    if(i==gpu_chain.size()){run_final_logits();return;}
                    if(!run_gpu_stage(i,previous))return;
                    ++gpu_finished;
                }
            });
        }
        gpu_cv.notify_one();
    }
    void finish_gpu_worker() noexcept{
        {
            std::lock_guard<std::mutex> lock(gpu_mutex);
            gpu_closed=true;
        }
        gpu_cv.notify_one();
        if(gpu_worker.valid()){
            try{gpu_worker.get();}catch(...){}
            std::fprintf(stderr,"roots early GPU worker: queued=%zu finished=%zu\n",gpu_queued,gpu_finished);
        }
    }
    static bool publish(void* opaque,size_t id) noexcept {
        try {
            auto& self=*static_cast<raw_tensor_observer*>(opaque);
            // Reserved failure-drain notification from the backend. The
            // outer device lock must be released before this call.
            if(id==SIZE_MAX){self.visible.fail();self.finish_rax();self.finish_gpu_worker();return true;}
            self.visible.publish_acquired(id,id>=self.gpu_ranges);
            const auto before=self.dependencies.ready();
            self.dependencies.publish(id);
            if(self.dependencies.ready()!=before){
                self.last_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-self.started).count();
                if(!before){self.first_ms=self.last_ms;self.pending_at_first=self.dependencies.ranges_pending();}
            }
            if(self.embedding&&id==self.embedding_range){
                if(self.embedding_task.valid())throw std::logic_error("early embedding duplicate");
                self.embedding_pending=self.dependencies.ranges_pending();
                auto* weight=self.embedding;
                const auto tokens=self.embedding_tokens.empty()?std::vector<int32_t>{self.embedding_token}:self.embedding_tokens;
                const auto epoch=self.started;
                self.embedding_task=std::async(std::launch::async,[weight,tokens,epoch]{
                    return roots_compute_embedding(weight,tokens,epoch);
                }).share();
            }
            auto& pending=self.qkv_pending_ranges;
            pending.erase(std::remove(pending.begin(),pending.end(),id),pending.end());
            if(!self.qkv_weights.empty()&&pending.empty()&&self.embedding_task.valid()&&!self.qkv_task.valid()){
                self.qkv_pending_at_submit=self.dependencies.ranges_pending();
                const auto embedding=self.embedding_task;
                const auto weights=self.qkv_weights;
                const auto eps=self.qkv_eps;
                const auto n=self.embedding_tokens.size();
                const auto epoch=self.started;
                self.qkv_task=std::async(std::launch::async,[embedding,weights,eps,n,epoch]{
                    return roots_compute_qkv(weights,eps,embedding.get().values,n,epoch);
                }).share();
            }
            auto& lp=self.layer_pending_ranges;
            lp.erase(std::remove(lp.begin(),lp.end(),id),lp.end());
            if(!self.layer.weights.empty()&&lp.empty()&&self.qkv_task.valid()&&!self.layer_task.valid()){
                self.layer_pending_at_submit=self.dependencies.ranges_pending();
                const auto embedding=self.embedding_task;
                const auto qkv=self.qkv_task;
                const auto layer=self.layer;
                const auto n=self.embedding_tokens.size();
                const auto epoch=self.started;
                self.layer_task=std::async(std::launch::async,[embedding,qkv,layer,n,epoch]{
                    return roots_compute_layer(layer,embedding.get().values,qkv.get().values,n,epoch);
                }).share();
            }
            for(auto& stage:self.chain)
                stage.pending.erase(std::remove(stage.pending.begin(),stage.pending.end(),id),stage.pending.end());
            auto previous=self.layer_task;
            for(auto& stage:self.chain){
                if(!previous.valid()||!stage.pending.empty())break;
                if(!stage.task.valid()){
                    stage.pending_at_submit=self.dependencies.ranges_pending();
                    const auto spec=stage.spec;
                    const auto n=self.embedding_tokens.size();
                    const auto epoch=self.started;
                    const bool trace=(&stage==&self.chain.front())&&enabled("WDS_NVME_EARLY_CHAIN_TRACE");
                    stage.task=std::async(std::launch::async,[previous,spec,n,epoch,trace]{
                        const auto& x=previous.get().values;
                        const auto qkv=roots_compute_qkv(spec.qkv,spec.layer.eps,x,n,epoch);
                        auto out=roots_compute_layer(spec.layer,x,qkv.values,n,epoch,trace);
                        out.start_ms=qkv.start_ms;
                        return out;
                    }).share();
                }
                previous=stage.task;
            }
            for(auto& stage:self.gpu_chain)
                stage.pending.erase(std::remove(stage.pending.begin(),stage.pending.end(),id),stage.pending.end());
            // A stage may use only its fully acquired weights and the
            // immediately preceding completed activation. Do not wait for
            // CPU work, and never jump a failed or unready stage.
            self.final_pending.erase(std::remove(self.final_pending.begin(),self.final_pending.end(),id),self.final_pending.end());
            self.queue_rax();
            if(enabled("WDS_NVME_EARLY_GPU_WORKER"))self.queue_gpu(previous);
            else if(!self.gpu_chain.empty()&&previous.valid()&&
               (self.chain.empty()||self.chain.back().task.valid())&&
               previous.wait_for(std::chrono::seconds(0))==std::future_status::ready&&
               self.dependencies.ranges_pending()>0){
                for(size_t i=0;i<self.gpu_chain.size();++i){
                    auto& stage=self.gpu_chain[i];
                    if(stage.attempted){
                        if(!wds_early_activation_elements(stage.result.values,stage.result.resident_kv))break;
                        continue;
                    }
                    if(!stage.pending.empty()||!self.dependencies.ranges_pending())break;
                    stage.attempted=true;
                    stage.pending_at_submit=self.dependencies.ranges_pending();
                    if(!self.run_gpu_stage(i,previous))break;
                }
            }
            return true;
        }catch(...){return false;}
    }
};
bool gpu_publication_requested(){return enabled("WDS_NVME_GPU_PUBLICATION")&&(enabled("WDS_LLAMA_VULKAN_BAR_VERIFY")||enabled("WDS_NVME_GPU_PUBLICATION_FAST"));}
bool gpu_local_requested(){return enabled("WDS_NVME_DEVICE_LOCAL")&&gpu_publication_requested()&&
    !enabled("WDS_LLAMA_VULKAN_BAR_VERIFY");}
using reader = bool (*)(void *,void *,size_t,bool);
using bar_read = bool (*)(ggml_tensor *,size_t,reader,void *);
using pool_status=const char * (*)(ggml_backend_buffer_t,size_t *);
struct pool_state {
    uint64_t id=0,budget=0;
    llama_wds_vulkan_pool_stats stats{};
    std::vector<ggml_backend_buffer_ptr> idle;
    void trim() noexcept {
        stats.evicted_bytes+=stats.retained_bytes;
        stats.retained_bytes=0;
        idle.clear();
    }
};
std::atomic<uint64_t> pool_ids{0};
// Explicit begin/end required. No process-global allocator owns Vulkan
// objects across backend shutdown, and never share a session across threads.
thread_local std::unique_ptr<pool_state> active_pool;
ggml_backend_reg_t pool_registry(ggml_backend_buffer_type_t buft) {
    auto * dev=buft?ggml_backend_buft_get_device(buft):nullptr;
    return dev && buft==ggml_backend_dev_buffer_type(dev)?ggml_backend_dev_backend_reg(dev):nullptr;
}
pool_status get_pool_status(ggml_backend_buffer_type_t buft) {
    auto * reg=pool_registry(buft);
    return reg?reinterpret_cast<pool_status>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_pool_status_v7")):nullptr;
}
void pool_event(const char * event,const char * reason,size_t bytes,size_t refs) noexcept {
    std::fprintf(stderr,"WDS Vulkan pool event: event=%s reason=%s bytes=%zu refs=%zu\n",
        event,reason?reason:"null_status",bytes,refs);
    std::fflush(stderr);
}
ggml_backend_buffer_ptr pool_take(ggml_backend_buffer_type_t buft,size_t bytes,size_t alignment) {
    if (!active_pool) return {};
    auto & p=*active_pool;
    size_t chosen=p.idle.size(),best=SIZE_MAX;
    auto reg=pool_registry(buft);
    auto map=reg?reinterpret_cast<buffer_map>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_buffer_v4")):nullptr;
    auto status=get_pool_status(buft);
    if (!status) pool_event("checkout_reject","missing_v7_backend_callback",bytes,0);
    if (map && status) for (size_t i=0;i<p.idle.size();++i) {
        const auto & b=p.idle[i];
        if (ggml_backend_buffer_get_type(b.get())!=buft) continue;
        const size_t n=ggml_backend_buffer_get_size(b.get());
        // Reuse close sizes for adjacent models; never hide excessive
        // reserved capacity. The caller accounts actual buffer size.
        if (n<bytes || n-bytes>std::min(4*MiB,bytes/64) || n>=best) continue;
        size_t refs=0;
        const char * reason=status(b.get(),&refs);
        if (!reason || std::strcmp(reason,"ready")!=0) {
            pool_event("checkout_reject",reason,n,refs);continue;
        }
        void * ptr=nullptr;size_t mapped=0;
        if (!map(b.get(),&ptr,&mapped) || !ptr || mapped<n ||
            reinterpret_cast<uintptr_t>(ptr)%alignment) {
            pool_event("checkout_reject","mapping_or_alignment",n,refs);continue;
        }
        chosen=i;best=n;
    }
    if (chosen==p.idle.size()) { ++p.stats.misses;return {}; }
    auto result=std::move(p.idle[chosen]);
    p.idle.erase(p.idle.begin()+chosen);
    p.stats.retained_bytes-=best;
    ++p.stats.hits;p.stats.reused_bytes+=best;
    pool_event("checkout","ready",best,1);
    ggml_backend_buffer_reset(result.get());
    ggml_backend_buffer_set_usage(result.get(),GGML_BACKEND_BUFFER_USAGE_ANY);
    return result;
}
struct tensor_read {
    ggml_tensor * tensor=nullptr;
    size_t offset=0, bytes=0, direct_bytes=0;
    const unsigned char * reference=nullptr;
    unsigned char * dst=nullptr;
    bool uma=false, loaded=false, direct_span=false, local=false;
    wds_nvme_extent extent{};
    static bool capture(void * opaque,void * mapped,size_t count,bool shared_memory) {
        auto & r=*static_cast<tensor_read *>(opaque);
        if (!mapped || count!=r.bytes || count>UINTPTR_MAX-reinterpret_cast<uintptr_t>(mapped)) return false;
        r.dst=static_cast<unsigned char *>(mapped); r.uma=shared_memory;
        return true;
    }
    bool overlaps(const tensor_read & other) const {
        const uintptr_t a=reinterpret_cast<uintptr_t>(dst), b=reinterpret_cast<uintptr_t>(other.dst);
        return a<b+other.bytes && b<a+bytes;
    }
};
}
// Explicit opt-in to experimental storage. Full readback is diagnostic,
// not required for fast mode. Completion/bounds/identity remain mandatory.
// A prior slice test failed byte equality; fast mode is not qualification.
bool wds_vulkan_bar_enabled() {
    return enabled("WDS_LLAMA_VULKAN_BAR");
}
std::future<int> wds_startup_prepare_ingress(ggml_backend_dev_t dev){
    if(!dev||!wds_vulkan_bar_enabled()||!gpu_publication_requested()||
       !enabled("WDS_NVME_GPU_PUBLICATION_CACHE")||!enabled("WDS_NVME_STARTUP_PREPARE_INGRESS"))return {};
    try{
        auto reg=pool_registry(ggml_backend_dev_buffer_type(dev));
        using prepare_fn=int(*)(ggml_backend_dev_t,size_t,size_t,size_t);
        auto prepare=reg?reinterpret_cast<prepare_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_prepare_ingress_v1")):nullptr;
        if(!prepare)return {};
        const auto chunk=wds_nvme::env_uint("WDS_NVME_CHUNK_KIB",65536,4,65536)*1024;
        const auto depth=wds_nvme::env_uint("WDS_NVME_QUEUE_DEPTH",4,1,wds_nvme::max_depth);
        const auto budget=wds_nvme::env_uint("WDS_NVME_INFLIGHT_MIB",256,64,wds_nvme::max_experimental_inflight/MiB)*MiB;
        return std::async(std::launch::async,[=]{
            const auto begin=std::chrono::steady_clock::now();
            const auto status=prepare(dev,chunk,depth,budget);
            std::fprintf(stderr,"roots startup ingress prepare: status=%d chunk=%zu depth=%zu budget=%zu ms=%.3f\n",
                status,size_t(chunk),size_t(depth),size_t(budget),
                std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
            return status;
        });
    }catch(...){return {};}
}
void wds_startup_join_ingress(std::future<int>& task){
    if(!task.valid())return;
    const auto begin=std::chrono::steady_clock::now();
    int status=0;
    try{status=task.get();}catch(...){}
    std::fprintf(stderr,"roots startup ingress join: status=%d wait_ms=%.3f\n",status,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
}
extern "C" LLAMA_API int llama_wds_vulkan_pool_begin(uint64_t max_retained_bytes) {
    if (active_pool || !wds_vulkan_bar_enabled() || !max_retained_bytes ||
        max_retained_bytes>64ull*1024*MiB) return 0;
    try {
        auto p=std::make_unique<pool_state>();
        p->id=++pool_ids;
        if (!p->id) return 0;
        p->budget=max_retained_bytes;
        p->idle.reserve(256);
        wds_metadata_reset();
        active_pool=std::move(p);
        return 1;
    } catch (...) { return 0; }
}
extern "C" LLAMA_API int llama_wds_vulkan_pool_prepare(const char * device_name,const char * buffer_bytes_csv) {
    if(!active_pool||!active_pool->idle.empty()||!device_name||!buffer_bytes_csv||!*buffer_bytes_csv||
        !gpu_publication_requested()||!enabled("WDS_NVME_GPU_PUBLICATION_CACHE"))return 0;
    try{
        const auto start=std::chrono::steady_clock::now();
        auto& p=*active_pool;
        std::vector<size_t> sizes;uint64_t total=0,n=0;bool digits=false;
        for(const char* c=buffer_bytes_csv;;++c){
            if(*c>='0'&&*c<='9'){
                const unsigned digit=unsigned(*c-'0');
                if(n>(UINT64_MAX-digit)/10)return 0;
                n=n*10+digit;digits=true;continue;
            }
            if((*c!=','&&*c!='\0')||!digits||!n||n%4||n>SIZE_MAX||n>p.budget-total||sizes.size()>=256)return 0;
            sizes.push_back(size_t(n));total+=n;n=0;digits=false;
            if(!*c)break;
        }
        auto* dev=ggml_backend_dev_by_name(device_name);
        if(!dev)return 0;
        auto* buft=ggml_backend_dev_buffer_type(dev);auto* reg=pool_registry(buft);
        if(!reg)return 0;
        auto allocate=reinterpret_cast<gpu_allocate>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_allocate_v1"));
        auto warm=reinterpret_cast<gpu_publish>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_prewarm_v1"));
        auto status=get_pool_status(buft);
        if(!allocate||!warm||!status)return 0;
        std::vector<ggml_backend_buffer_ptr> buffers;std::vector<wds_vk_gpu_range> plan;
        buffers.reserve(sizes.size());plan.reserve(sizes.size());
        for(auto size:sizes){
            ggml_backend_buffer_ptr buf(allocate(buft,size));
            if(!buf||ggml_backend_buffer_get_size(buf.get())!=size)return 0;
            size_t refs=0;const char* reason=status(buf.get(),&refs);
            if(!reason||std::strcmp(reason,"ready")!=0)return 0;
            plan.push_back({buf.get(),0,0,size});buffers.push_back(std::move(buf));
        }
        const auto chunk=wds_nvme::env_uint("WDS_NVME_CHUNK_KIB",65536,4,65536)*1024;
        const auto depth=wds_nvme::env_uint("WDS_NVME_QUEUE_DEPTH",4,1,wds_nvme::max_depth);
        const auto budget=wds_nvme::env_uint("WDS_NVME_INFLIGHT_MIB",256,64,wds_nvme::max_experimental_inflight/MiB)*MiB;
        wds_vk_gpu_stats result{};
        if(warm(nullptr,4,plan.data(),plan.size(),chunk,depth,budget,&result)!=1||
            result.completed!=total||result.requests||!result.submissions)return 0;
        // Commit only after all synthetic writes have completed. Pool
        // entries are ordinary unused capacity, never valid model data.
        p.idle=std::move(buffers);
        p.stats.retained_bytes=total;p.stats.peak_retained_bytes=std::max(p.stats.peak_retained_bytes,total);
        p.stats.fresh_bytes+=total;
        std::fprintf(stderr,"WDS Vulkan pool prewarm: buffers=%zu bytes=%llu submissions=%llu gpu_ms=%.3f prepare_ms=%.3f\n",
            sizes.size(),(unsigned long long)total,(unsigned long long)result.submissions,result.ingress_ms,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        std::fflush(stderr);return 1;
    }catch(...){return 0;}
}
extern "C" LLAMA_API int llama_wds_vulkan_pool_get_stats(llama_wds_vulkan_pool_stats * out) {
    if (!active_pool || !out) return 0;
    *out=active_pool->stats;return 1;
}
extern "C" LLAMA_API void llama_wds_vulkan_pool_trim() {
    if (active_pool) active_pool->trim();
}
extern "C" LLAMA_API void llama_wds_vulkan_pool_end() {
    wds_metadata_reset();
    active_pool.reset();
}
uint64_t wds_vulkan_pool_session() { return active_pool?active_pool->id:0; }
void wds_vulkan_pool_trim_unused(uint64_t session) noexcept {
    if (session && session==wds_vulkan_pool_session()) active_pool->trim();
}
void wds_vulkan_pool_recycle(uint64_t session,ggml_backend_buffer_ptr & buffer) noexcept {
    if (!session || session!=wds_vulkan_pool_session() || !buffer) {
        if (session) pool_event("return_reject","session_or_null",0,0);
        return;
    }
    try {
        auto & p=*active_pool;
        const auto bytes=ggml_backend_buffer_get_size(buffer.get());
        if (!bytes || bytes>p.budget-p.stats.retained_bytes || p.idle.size()>=256) {
            pool_event("return_reject","budget_or_capacity",bytes,0);return;
        }
        auto status=get_pool_status(ggml_backend_buffer_get_type(buffer.get()));
        if (!status) {pool_event("return_reject","missing_v7_backend_callback",bytes,0);return;}
        size_t refs=0;
        const char * reason=status(buffer.get(),&refs);
        const bool ready=reason && std::strcmp(reason,"ready")==0;
        const bool deferred=reason && std::strcmp(reason,"shared_backing")==0;
        if (!ready && !deferred) {pool_event("return_reject",reason,bytes,refs);return;}
        // Move the uniquely owned GGML wrapper, not shared backing
        // ownership. Do not reset or touch memory until checkout proves
        // the backing has become exclusive. The idle budget also counts
        // quarantined capacity; trim drops its reference normally.
        p.idle.push_back(std::move(buffer));
        p.stats.retained_bytes+=bytes;
        p.stats.peak_retained_bytes=std::max(p.stats.peak_retained_bytes,p.stats.retained_bytes);
        ++p.stats.returned_buffers;
        pool_event(ready?"returned":"quarantined",reason,bytes,refs);
    } catch (...) {
        pool_event("return_reject","exception",0,0);
        // Original unique_ptr owns the buffer if the move failed.
    }
}
void wds_vulkan_trace(const char * stage) {
    if (trace_enabled()) {
        std::fprintf(stderr,"WDS Vulkan trace: %s\n",stage);
        std::fflush(stderr);
    }
}
void wds_roots_startup_stage(const char * stage) {
    if(!active_sector_scope || !wds_vulkan_bar_enabled())return;
    std::fprintf(stderr,"roots startup stage: phase=%s elapsed_ms=%.3f\n",stage,
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-active_sector_scope->started).count());
}
wds_sector_scope::wds_sector_scope():previous(active_sector_scope),started(std::chrono::steady_clock::now()) {
    active_sector_scope=this;
    if (trace_enabled()) {
        std::fprintf(stderr,"WDS Vulkan trace: allocation scope sector_layout=%zu storage_enabled=%d\n",
            wds_nvme::env_uint("WDS_NVME_SECTOR_LAYOUT",1,0,1),int(wds_vulkan_bar_enabled()));
        std::fflush(stderr);
    }
}
wds_sector_scope::~wds_sector_scope() {
    active_sector_scope=previous;
    std::fprintf(stderr,"WDS Vulkan NVMe model_phase: tensor_phase_ms=%.3f\n",
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
    std::fflush(stderr);
}
// Allocate real model buffers in GGUF-offset-compatible slots. No change
// to tensor shape/type, model bytes, GPU assignment, or compute backend.
// Allocate and check EVERY buffer before binding any tensor. Unsupported
// contexts are left completely untouched for the upstream allocator.
bool wds_vulkan_bar_allocate(llama_model_loader & ml,ggml_context * ctx,ggml_backend_buffer_type_t buft,
                             std::vector<ggml_backend_buffer_ptr> & out) {
    if (!wds_vulkan_bar_enabled()) return false;
    const auto plan_start=std::chrono::steady_clock::now();
    auto reject=[&](const char * reason,const ggml_tensor * t=nullptr) {
        std::fprintf(stderr,"WDS Vulkan sector rejected: reason=%s buft=%s tensor=%s bytes=%zu\n",
            reason,buft?ggml_backend_buft_name(buft):"none",t?ggml_get_name(t):"none",t?ggml_nbytes(t):size_t(0));
        std::fflush(stderr);
        return false;
    };
    if (wds_nvme::env_uint("WDS_NVME_SECTOR_LAYOUT",1,0,1)==0) return reject("disabled");
    if (!active_sector_scope) return reject("missing_scope");
    if (!ctx || !buft || !out.empty()) return reject("invalid_context");
    if (!ml.use_mmap || ml.no_alloc || ml.check_tensors || ml.files.empty()) return reject("load_policy");
    auto * dev=ggml_backend_buft_get_device(buft);
    if (!dev || buft!=ggml_backend_dev_buffer_type(dev) || ggml_backend_buft_is_host(buft)) return reject("non_default_device_buffer");
    auto * reg=ggml_backend_dev_backend_reg(dev);
    auto map=reg?reinterpret_cast<buffer_map>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_buffer_v4")):nullptr;
    if (!map) return reject("missing_v4_backend_callback");
    wds_vulkan_trace("sector allocation: plan begin");
    const size_t backend_align=ggml_backend_buft_get_alignment(buft);
    const size_t max_size=ggml_backend_buft_get_max_size(buft);
    if (!wds_sector::power2(backend_align) || !max_size) return reject("invalid_backend_alignment");
    // File handles are only used to query geometry here; the loader opens
    // its own identity-checked handles for actual transfers.
    std::vector<size_t> sectors(ml.files.size(),0);
    for (size_t i=0;i<ml.files.size();++i) {
        HANDLE original=INVALID_HANDLE_VALUE;
        BY_HANDLE_FILE_INFORMATION info{};
        handle direct;
        if (ordinary_nvme_file(*ml.files[i],original,info))
            sectors[i]=open_direct(original,info,direct);
    }
    struct placement {
        ggml_tensor * tensor;
        size_t shard, file_offset, bytes, alloc_bytes, offset=0, group=0;
        wds_sector::slot slot{};
        bool padded=false, storage_eligible=false;
    };
    std::vector<placement> placements;
    std::vector<ggml_tensor *> views;
    std::unordered_map<const ggml_tensor *,bool> owned;
    size_t logical=0, ordinary_only=0;
    for (auto * t=ggml_get_first_tensor(ctx);t;t=ggml_get_next_tensor(ctx,t)) {
        // Preserve upstream view ownership. A view is never an independent
        // storage destination. Bind it only after its base is bound.
        if (t->view_src) {
            if (t->buffer || t->data) return reject("preallocated_view",t);
            if (!owned.count(t->view_src) ||
                t->view_offs>ggml_nbytes(t->view_src) ||
                ggml_nbytes(t)>ggml_nbytes(t->view_src)-t->view_offs)
                return reject("unsupported_view_source",t);
            views.push_back(t);
            owned.emplace(t,true);
            continue;
        }
        if (t->data || t->buffer || t->view_offs) return reject("preallocated_owner",t);
        const size_t bytes=ggml_nbytes(t);
        const size_t alloc_bytes=ggml_backend_buft_get_alloc_size(buft,t);
        if (!bytes || alloc_bytes<bytes || !wds_sector::add(logical,alloc_bytes,logical))
            return reject("invalid_tensor_size",t);
        const auto * w=ml.get_weight(ggml_get_name(t));
        const bool eligible=w && w->tensor && w->idx<ml.files.size() &&
            !ml.lazy.has(t) && ggml_is_contiguous(t) &&
            w->tensor->type==t->type && ggml_nbytes(w->tensor)==bytes && alloc_bytes==bytes;
        // Synthetic/expanded/incompatible weights receive ordinary slots,
        // rather than vetoing every other sector-compatible tensor.
        placement p{t,eligible?size_t(w->idx):SIZE_MAX,eligible?w->offs:0,bytes,alloc_bytes};
        p.storage_eligible=eligible;
        if (!eligible) ++ordinary_only;
        placements.push_back(p);
        owned.emplace(t,true);
    }
    if (placements.empty()) return reject("no_owning_tensors");
    std::stable_sort(placements.begin(),placements.end(),[](const auto & a,const auto & b) {
        return a.shard!=b.shard?a.shard<b.shard:a.file_offset<b.file_offset;
    });
    std::vector<size_t> sizes(1,0);
    std::vector<size_t> group_align(1,backend_align);
    const bool pack=wds_nvme::env_uint("WDS_NVME_PACK_SECTORS",1,0,1)==1 &&
                    wds_nvme::env_uint("WDS_NVME_COALESCE",1,0,1)==1;
    size_t padded_bytes=0, padded_count=0, incompatible=0, packed_neighbors=0;
    const placement * previous=nullptr;
    for (auto & p:placements) {
        const size_t sector=p.storage_eligible?sectors[p.shard]:0;
        bool eligible=sector && (p.file_offset%sector)%backend_align==0;
        // Try a padded slot in the existing block, then a new block.
        if (eligible) {
            // GGML's max_size is a *grouping* target (normally 1 GiB),
            // not the device's maximum allocation size. Upstream permits
            // a larger single tensor in a dedicated buffer. Do likewise;
            // the real backend allocation still enforces hardware limits.
            if (pack && previous && previous->padded && previous->shard==p.shard &&
                previous->group==sizes.size()-1 &&
                wds_sector::pack_after(previous->slot,previous->file_offset,previous->bytes,
                    p.file_offset,p.bytes,ml.files[p.shard]->size(),sector,backend_align,sizes.back(),max_size,p.slot)) {
                ++packed_neighbors;
            } else if (!wds_sector::plan(p.file_offset,p.bytes,ml.files[p.shard]->size(),sector,backend_align,
                                 sizes.back(),max_size,p.slot)) {
                wds_sector::slot fresh{};
                if (wds_sector::plan(p.file_offset,p.bytes,ml.files[p.shard]->size(),sector,backend_align,0,SIZE_MAX,fresh)) {
                    if (sizes.back()) { sizes.push_back(0);group_align.push_back(backend_align); }
                    p.slot=fresh;
                } else eligible=false;
            }
        }
        if (eligible) {
            p.padded=true;p.offset=p.slot.tensor_offset;
            sizes.back()=p.slot.end;group_align.back()=std::max(group_align.back(),sector);
            padded_bytes+=p.bytes;++padded_count;
        } else {
            // Still use the ordinary safe Vulkan layout for incompatible
            // residues. No attempt to weaken descriptor alignment.
            ++incompatible;
            size_t start=0,end=0,rounded=0;
            if (!wds_sector::round_up(p.alloc_bytes,backend_align,rounded)) return reject("ordinary_slot_overflow",p.tensor);
            if (!wds_sector::round_up(sizes.back(),backend_align,start) ||
                !wds_sector::add(start,rounded,end) || end>max_size) {
                if (sizes.back()) { sizes.push_back(0);group_align.push_back(backend_align); }
                start=0;end=rounded;
            }
            p.offset=start;sizes.back()=end;
        }
        p.group=sizes.size()-1;
        previous=&p;
    }
    if (!padded_count) {
        std::fprintf(stderr,"WDS Vulkan sector allocation: planned=0 incompatible=%zu backend_alignment=%zu\n",incompatible,backend_align);
        return reject("no_sector_compatible_tensors");
    }
    size_t total=0;
    for (auto n:sizes) if (!n||!wds_sector::add(total,n,total)) return reject("allocation_size_overflow");
    // Avoid pathological padding overhead or exhausting a tightly fitted
    // GPU. Normal GGUF sector overhead is only a few MiB.
    if (total<logical || total-logical>64*MiB) return reject("padding_budget");
    std::fprintf(stderr,"WDS Vulkan sector plan: tensors=%zu ordinary_only=%zu views=%zu padded=%zu incompatible=%zu group_target=%zu backend_alignment=%zu allocation_bytes=%zu packed_neighbors=%zu packing=%d\n",
        placements.size(),ordinary_only,views.size(),padded_count,incompatible,max_size,backend_align,total,packed_neighbors,int(pack));
    std::fflush(stderr);
    auto allocate_gpu=gpu_publication_requested()?reinterpret_cast<gpu_allocate>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_allocate_v1")):nullptr;
    auto allocate_weight=[&](size_t n){return allocate_gpu?allocate_gpu(buft,n):ggml_backend_buft_alloc_buffer(buft,n);};
    const auto alloc_start=std::chrono::steady_clock::now();
    size_t actual_total=0,reused_buffers=0;
    std::vector<ggml_backend_buffer_ptr> buffers;
    buffers.reserve(sizes.size());
    for (size_t i=0;i<sizes.size();++i) {
        if (trace_enabled()) {
            std::fprintf(stderr,"WDS Vulkan trace: sector buffer allocate group=%zu bytes=%zu\n",i,sizes[i]);
            std::fflush(stderr);
        }
        auto buf=gpu_local_requested()?ggml_backend_buffer_ptr{}:pool_take(buft,sizes[i],group_align[i]);
        if (buf) ++reused_buffers;
        else {
            buf.reset(allocate_weight(sizes[i]));
            // An idle reservation must not prevent a new model from
            // allocating. Release unused capacity and retry once.
            if (!buf && active_pool && !active_pool->idle.empty()) {
                active_pool->trim();
                buf.reset(allocate_weight(sizes[i]));
            }
            if (buf && active_pool) active_pool->stats.fresh_bytes+=ggml_backend_buffer_get_size(buf.get());
        }
        void * ptr=nullptr;size_t bytes=0;
        auto local_info=reinterpret_cast<gpu_local_info>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_local_info_v1"));
        const bool local=buf&&gpu_local_requested()&&local_info&&local_info(buf.get(),nullptr,&bytes)&&bytes>=sizes[i];
        const bool mapped=buf&&!gpu_local_requested()&&map(buf.get(),&ptr,&bytes)&&ptr&&bytes>=sizes[i]&&
            reinterpret_cast<uintptr_t>(ptr)%group_align[i]==0&&sizes[i]<=UINTPTR_MAX-reinterpret_cast<uintptr_t>(ptr);
        if (!buf || (!local&&!mapped) ||
            reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf.get()))%backend_align) {
            return reject(!buf?"backend_allocation_failed":"mapped_buffer_alignment_or_flags");
        }
        if (!wds_sector::add(actual_total,ggml_backend_buffer_get_size(buf.get()),actual_total))
            return reject("actual_allocation_size_overflow");
        buffers.push_back(std::move(buf));
    }
    // Store metadata before binding so allocation exceptions cannot leave
    // partially bound tensors in a context that will be reused.
    const auto bind_start=std::chrono::steady_clock::now();
    wds_vulkan_trace("sector allocation: bind begin");
    for (const auto & p:placements) if (p.padded) {
        active_sector_scope->extents.emplace(p.tensor,wds_nvme_extent{
            sectors[p.shard],p.slot.file_start,p.slot.reserved,p.slot.valid,p.slot.prefix,p.slot.gpu_start,buffers[p.group].get()});
    }
    for (const auto & p:placements) {
        auto * buf=buffers[p.group].get();
        const auto base=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(buf));
        if (p.offset>UINTPTR_MAX-base ||
            ggml_backend_tensor_alloc(buf,p.tensor,reinterpret_cast<void *>(base+p.offset))!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Vulkan sector weight binding failed");
    }
    for (auto * t:views) {
        if (!t->view_src->buffer || !t->view_src->data ||
            ggml_backend_view_init(t)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Vulkan sector view binding failed");
    }
    out=std::move(buffers);
    const auto bind_end=std::chrono::steady_clock::now();
    std::fprintf(stderr,"WDS Vulkan NVMe setup: sector_plan_ms=%.3f sector_alloc_ms=%.3f sector_bind_ms=%.3f\n",
        std::chrono::duration<double,std::milli>(alloc_start-plan_start).count(),
        std::chrono::duration<double,std::milli>(bind_start-alloc_start).count(),
        std::chrono::duration<double,std::milli>(bind_end-bind_start).count());
    wds_vulkan_trace("sector allocation: bind complete");
    std::fprintf(stderr,"WDS Vulkan sector allocation: planned=%zu incompatible=%zu planned_bytes=%zu allocation_bytes=%zu padding_bytes=%zu buffers=%zu backend_alignment=%zu\n",
        padded_count,incompatible,padded_bytes,actual_total,actual_total-logical,out.size(),backend_align);
    if (active_pool) std::fprintf(stderr,"WDS Vulkan allocation pool: reused_buffers=%zu retained_bytes=%llu session=%llu\n",reused_buffers,
        (unsigned long long)active_pool->stats.retained_bytes,(unsigned long long)active_pool->id);
    std::fflush(stderr);
    return true;
}
struct wds_vulkan_bar_loader::impl {
    handle source, cached_source;
    wds_nvme::queue queue;
    const bool packed_defaults=wds_nvme::env_uint("WDS_NVME_STREAM",1,0,1)==1 &&
        wds_nvme::env_uint("WDS_NVME_SECTOR_LAYOUT",1,0,1)==1 &&
        wds_nvme::env_uint("WDS_NVME_PACK_SECTORS",1,0,1)==1 &&
        wds_nvme::env_uint("WDS_NVME_COALESCE",1,0,1)==1;
    const wds_nvme::settings config=[](bool packed){
        auto c=wds_nvme::model_settings(packed);
        if(gpu_publication_requested()){
            c.chunk=wds_nvme::env_uint("WDS_NVME_CHUNK_KIB",65536,4,65536)*1024;
            c.budget=wds_nvme::env_uint("WDS_NVME_INFLIGHT_MIB",256,64,wds_nvme::max_experimental_inflight/MiB)*MiB;
            c.depth=wds_nvme::env_uint("WDS_NVME_QUEUE_DEPTH",4,1,wds_nvme::max_depth);
        }
        return c;
    }(packed_defaults);
    const bool coalesce=wds_nvme::env_uint("WDS_NVME_COALESCE",1,0,1)==1;
    const bool verify=enabled("WDS_LLAMA_VULKAN_BAR_VERIFY");
    uint64_t examined=0, layout_rejected=0, backend_rejected=0, registry_rejected=0,
        mapping_rejected=0, source_rejected=0, fast_bytes=0, hook_rejected=0;
    const size_t verify_chunk=wds_nvme::env_uint("WDS_NVME_VERIFY_MIB",16,1,64)*MiB;
    uint64_t requests=0;
    size_t peak_pending=0, peak_ranges=0, peak_batch=0, batch_count=0, peak_unbuffered_ranges=0, peak_buffered_ranges=0;
    // Plan a whole sector-compatible context by default, but never grow
    // outstanding IO beyond the proven QD/byte budget. Legacy and mixed
    // exact-range loads retain the original small batch policy.
    const bool stream=wds_nvme::env_uint("WDS_NVME_STREAM",1,0,1)==1;
    const size_t batch_limit=wds_nvme::env_uint("WDS_NVME_BATCH_TENSORS",stream?wds_nvme::max_stream_ranges:wds_nvme::max_ranges,1,wds_nvme::max_stream_ranges);
    const size_t batch_byte_limit=wds_nvme::env_uint("WDS_NVME_BATCH_MIB",stream?16384:256,1,65536)*MiB;
    const size_t legacy_batch_limit=std::min(batch_limit,wds_nvme::max_ranges);
    const size_t legacy_byte_limit=wds_nvme::env_uint("WDS_NVME_BATCH_MIB",256,1,1024)*MiB;
    size_t transfer_calls=0, peak_submitted_spans=0, effective_depth=0, effective_chunk=0, inflight_limit_bytes=0, peak_pending_bytes=0;
    uint64_t physical_io_bytes=0,staged_io_bytes=0,streamed_copy_bytes=0,gpu_publication_bytes=0,gpu_publication_submissions=0;
    uint64_t gpu_publication_batches=0,gpu_publication_unsupported=0;
    double gpu_publication_ms=0;
    size_t staging_capacity=0;
    double staging_copy_ms=0;
    std::vector<tensor_read> pending;
    size_t pending_bytes=0;
    int source_fd=-1;
    size_t alignment=0;
    bool source_failed=false, direct_failed=false, buffered_failed=false;
    uint64_t accepted=0, buffered=0, edges=0, verified=0, tensors=0, skipped=0, failures=0, buffered_failures=0, fallback=0, candidates=0, shared=0;
    uint64_t aligned_eligible=0, unaligned_bytes=0, merged_tensors=0, planned_spans=0, planned_tensors=0;
    uint64_t envelope_tensors=0, envelope_weight_bytes=0, envelope_io_bytes=0, eof_short_reads=0, eof_edge_fallbacks=0;
    std::chrono::steady_clock::duration elapsed{}, direct_elapsed{}, buffered_elapsed{}, edge_elapsed{}, verify_elapsed{}, fallback_elapsed{}, batch_elapsed{};
    std::vector<unsigned char> verification_scratch;
    ~impl() {
        // Write the small diagnostic summary synchronously. Server log
        // filtering/async logger shutdown must not hide path activation.
        std::fprintf(stderr,"WDS Vulkan NVMe admission: examined=%llu hook_rejected=%llu layout_rejected=%llu backend_rejected=%llu registry_rejected=%llu mapping_rejected=%llu source_rejected=%llu fast_bytes=%llu verify=%d\n",
            (unsigned long long)examined,(unsigned long long)hook_rejected,(unsigned long long)layout_rejected,
            (unsigned long long)backend_rejected,(unsigned long long)registry_rejected,
            (unsigned long long)mapping_rejected,(unsigned long long)source_rejected,(unsigned long long)fast_bytes,int(verify));
        std::fprintf(stderr,"WDS Vulkan NVMe timing: unbuffered_ms=%.3f buffered_ms=%.3f edge_copy_ms=%.3f gpu_verify_ms=%.3f fallback_copy_ms=%.3f batch_wall_ms=%.3f\n",
            std::chrono::duration<double,std::milli>(direct_elapsed).count(),
            std::chrono::duration<double,std::milli>(buffered_elapsed).count(),
            std::chrono::duration<double,std::milli>(edge_elapsed).count(),
            std::chrono::duration<double,std::milli>(verify_elapsed).count(),
            std::chrono::duration<double,std::milli>(fallback_elapsed).count(),
            std::chrono::duration<double,std::milli>(batch_elapsed).count());
        std::fprintf(stderr,"WDS Vulkan NVMe stream: enabled=%d batch_limit=%zu batch_byte_limit=%zu transfer_calls=%zu peak_submitted_spans=%zu physical_io_bytes=%llu\n",
            int(stream),batch_limit,batch_byte_limit,transfer_calls,peak_submitted_spans,(unsigned long long)physical_io_bytes);
        std::fprintf(stderr,"WDS Vulkan NVMe staging: enabled=1 staged_io_bytes=%llu capacity_bytes=%zu copy_ms=%.3f direct_gpu_io_bytes=0 streaming_copy=%d streamed_copy_bytes=%llu\n",
            (unsigned long long)staged_io_bytes,staging_capacity,staging_copy_ms,int(config.streaming_copy),(unsigned long long)streamed_copy_bytes);
        std::fprintf(stderr,"WDS Vulkan NVMe gpu_publication: enabled=%d gpu_publication_bytes=%llu gpu_publication_submissions=%llu gpu_publication_batches=%llu gpu_publication_unsupported=%llu gpu_publication_ms=%.3f\n",
            int(gpu_publication_requested()),(unsigned long long)gpu_publication_bytes,(unsigned long long)gpu_publication_submissions,
            (unsigned long long)gpu_publication_batches,(unsigned long long)gpu_publication_unsupported,gpu_publication_ms);
        std::fprintf(stderr,"WDS Vulkan NVMe envelopes: tensors=%llu weight_bytes=%llu io_bytes=%llu eof_short_reads=%llu eof_edge_fallbacks=%llu\n",
            (unsigned long long)envelope_tensors,(unsigned long long)envelope_weight_bytes,(unsigned long long)envelope_io_bytes,
            (unsigned long long)eof_short_reads,(unsigned long long)eof_edge_fallbacks);
        std::fprintf(stderr,"WDS Vulkan NVMe layout: planned_tensors=%llu planned_spans=%llu merged_tensors=%llu aligned_eligible_bytes=%llu unaligned_bytes=%llu verify_chunk_bytes=%zu coalescing=%d\n",
            (unsigned long long)planned_tensors,(unsigned long long)planned_spans,(unsigned long long)merged_tensors,
            (unsigned long long)aligned_eligible,(unsigned long long)unaligned_bytes,verify_chunk,int(coalesce));
        std::fprintf(stderr,"WDS Vulkan NVMe queue: configured_depth=%zu chunk_bytes=%zu requests=%llu peak_pending=%zu batches=%zu peak_batch_tensors=%zu peak_pending_tensors=%zu peak_unbuffered_tensors=%zu peak_buffered_tensors=%zu effective_depth=%zu effective_chunk_bytes=%zu inflight_limit_bytes=%zu packed_defaults=%d inflight_budget_bytes=%zu peak_pending_bytes=%zu\n",
            config.depth,config.chunk,(unsigned long long)requests,peak_pending,batch_count,peak_batch,peak_ranges,peak_unbuffered_ranges,peak_buffered_ranges,effective_depth,effective_chunk,inflight_limit_bytes,int(packed_defaults),config.budget,peak_pending_bytes);
        std::fprintf(stderr,"WDS Vulkan storage v2: tensors=%llu unbuffered_bytes=%llu buffered_bytes=%llu edge_bytes=%llu verified_bytes=%llu candidate_bytes=%llu fallback_bytes=%llu shared_memory_bytes=%llu skipped=%llu unbuffered_failures=%llu buffered_failures=%llu read_ms=%.3f native_p2p_qualified=false\n",
            (unsigned long long)tensors,(unsigned long long)accepted,(unsigned long long)buffered,(unsigned long long)edges,
            (unsigned long long)verified,(unsigned long long)candidates,(unsigned long long)fallback,(unsigned long long)shared,
            (unsigned long long)skipped,(unsigned long long)failures,(unsigned long long)buffered_failures,
            std::chrono::duration<double,std::milli>(elapsed).count());
        std::fflush(stderr);
    }
    bool open(const llama_file & file) {
        const int fd=file.file_id();
        if (fd<0) return false;
        if (fd==source_fd) return !source_failed;
        source.reset(); cached_source.reset(); alignment=0; source_fd=fd; source_failed=true;
        direct_failed=false; buffered_failed=false;
        HANDLE original=INVALID_HANDLE_VALUE;
        BY_HANDLE_FILE_INFORMATION before{},after{};
        if (!ordinary_nvme_file(file,original,before)) {
            LLAMA_LOG_INFO("WDS Vulkan BAR: source not a confirmed ordinary local NVMe file; mapped fallback\n");
            return false;
        }
        cached_source.reset(ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED));
        if (!cached_source.valid() || !GetFileInformationByHandle(cached_source.h,&after) || !same_file(before,after)) {
            cached_source.reset(); buffered_failed=true;
        }
        alignment=open_direct(original,before,source);
        if (!alignment) {
            direct_failed=true;
            LLAMA_LOG_INFO("WDS Vulkan storage: unbuffered file reopen/alignment unavailable; try buffered mapped destination\n");
        }
        source_failed=!source.valid() && !cached_source.valid();
        return !source_failed;
    }
    int gpu_transfer(HANDLE file,const std::vector<wds_nvme::range>& ranges,size_t align,wds_nvme::stats& stats){
        if(!gpu_publication_requested()||!align||config.chunk%65536||config.depth<2||config.depth%2||config.depth>config.budget/config.chunk)return 0;
        struct mapped_owner{ggml_backend_buffer_t owner;uintptr_t base;size_t length;};
        std::vector<mapped_owner> owners;std::vector<wds_vk_gpu_range> plan;
        ggml_backend_reg_t registry=nullptr;
        for(auto& r:pending){
            auto owner=r.tensor->buffer;
            if(std::any_of(owners.begin(),owners.end(),[&](auto& x){return x.owner==owner;}))continue;
            auto reg=pool_registry(ggml_backend_buffer_get_type(owner));
            if(!reg||(registry&&registry!=reg))return 0;registry=reg;
            auto map=reinterpret_cast<buffer_map>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_buffer_v4"));
            void* base=nullptr;size_t n=0;
            if(!map||!map(owner,&base,&n)||!base)return 0;
            owners.push_back({owner,reinterpret_cast<uintptr_t>(base),n});
        }
        if(!registry)return 0;
        auto publish=reinterpret_cast<gpu_publish>(ggml_backend_reg_get_proc_address(registry,"wds_vk_gpu_publish_v2"));
        if(!publish)return 0;
        for(auto& r:ranges){
            // Short final sectors and non-four-byte edges retain existing CPU route.
            if(r.valid_bytes||!r.bytes||r.bytes%4||r.offset%align||r.bytes%align)return 0;
            auto ptr=reinterpret_cast<uintptr_t>(r.destination);
            auto it=std::find_if(owners.begin(),owners.end(),[&](auto& o){return ptr>=o.base&&ptr-o.base<=o.length&&r.bytes<=o.length-(ptr-o.base);});
            if(it==owners.end()||(ptr-it->base)%4)return 0;
            plan.push_back({it->owner,r.offset,ptr-it->base,r.bytes});
        }
        wds_vk_gpu_stats got{};
        int status=publish(file,align,plan.data(),plan.size(),config.chunk,config.depth,config.budget,&got);
        if(status<0)throw std::runtime_error("Vulkan GPU publication failed; disable WDS_NVME_GPU_PUBLICATION");
        if(status==1){
            uint64_t expected=0;for(auto& r:ranges)expected+=r.bytes;
            if(got.completed!=expected||!got.requests||!got.submissions)throw std::runtime_error("Vulkan GPU publication accounting mismatch");
            stats.completed=got.completed;stats.requests=got.requests;stats.peak_pending=got.peak_pending;
            stats.peak_pending_bytes=got.peak_pending_bytes;
            stats.staging_capacity=got.capacity;stats.effective_depth=config.depth;stats.chunk_bytes=config.chunk;
            gpu_publication_bytes+=got.completed;gpu_publication_submissions+=got.submissions;++gpu_publication_batches;gpu_publication_ms+=got.ingress_ms;
        }
        return status;
    }
    bool transfer(HANDLE file,std::vector<wds_nvme::range> & ranges,size_t align,DWORD & error) {
        if (ranges.empty()) return true;
        // The batch planner already sorts spans by actual source offset.
        wds_nvme::stats stats{};
        const auto start=std::chrono::steady_clock::now();
        const int gpu=gpu_transfer(file,ranges,align,stats);
        if(!gpu&&gpu_publication_requested())++gpu_publication_unsupported;
        bool ok=gpu==1||queue.run_many(file,ranges.data(),ranges.size(),align,config,stats);
        const auto duration=std::chrono::steady_clock::now()-start;
        elapsed+=duration;
        if (align==1) buffered_elapsed+=duration; else direct_elapsed+=duration;
        error=stats.error; requests+=stats.requests;
        ++transfer_calls;peak_submitted_spans=std::max(peak_submitted_spans,ranges.size());
        physical_io_bytes+=stats.completed;
        staged_io_bytes+=stats.staged_bytes;
        streamed_copy_bytes+=stats.streamed_bytes;
        staging_capacity=std::max(staging_capacity,stats.staging_capacity);
        staging_copy_ms+=stats.copy_ms;
        effective_depth=std::max(effective_depth,stats.effective_depth);
        peak_pending_bytes=std::max(peak_pending_bytes,stats.peak_pending_bytes);
        effective_chunk=std::max(effective_chunk,stats.chunk_bytes);
        inflight_limit_bytes=std::max(inflight_limit_bytes,stats.effective_depth*stats.chunk_bytes);
        peak_pending=std::max(peak_pending,stats.peak_pending);
        peak_ranges=std::max(peak_ranges,stats.peak_ranges);
        auto & peak=align==1?peak_buffered_ranges:peak_unbuffered_ranges;
        peak=std::max(peak,stats.peak_ranges);
        return ok;
    }
    // Load sector envelopes into reserved GPU spans. Identical shared
    // sectors are unioned before submission.
    // Full-sector reads and the optional short final file sector are
    // separate phases: EOF quirks cannot poison the whole drive queue.
    void load_envelopes() {
        if (!source.valid() || direct_failed || !alignment) return;
        struct owned_range {
            wds_nvme::range io;
            ggml_backend_buffer_t owner;
        };
        std::vector<owned_range> full_candidates,tail_candidates;
        std::vector<wds_nvme::range> full,tail;
        std::vector<tensor_read *> members;
        uint64_t full_bytes=0,tail_bytes=0;
        for (auto & r:pending) {
            const auto & e=r.extent;
            if (e.sector!=alignment) continue;
            auto * dst=r.dst-e.prefix;
            const size_t bulk=e.valid&~(alignment-1);
            if (bulk) full_candidates.push_back({{e.file_start,dst,bulk},e.owner});
            if (e.valid>bulk)
                tail_candidates.push_back({{e.file_start+bulk,dst+bulk,alignment,e.valid-bulk},e.owner});
            members.push_back(&r);
        }
        // Sort by actual destination first. Tensors may have duplicate
        // source offsets in different buffers. Never submit two writes
        // to the same destination sector concurrently.
        auto by_destination=[](const owned_range & x,const owned_range & y) {
            return reinterpret_cast<uintptr_t>(x.io.destination)<reinterpret_cast<uintptr_t>(y.io.destination);
        };
        std::stable_sort(full_candidates.begin(),full_candidates.end(),by_destination);
        ggml_backend_buffer_t last_owner=nullptr;
        for (const auto & item:full_candidates) {
            if (coalesce && !full.empty() && wds_nvme::merge_mapped(full.back(),item.io,last_owner,item.owner))
                ++merged_tensors;
            else { full.push_back(item.io);last_owner=item.owner; }
        }
        std::stable_sort(tail_candidates.begin(),tail_candidates.end(),by_destination);
        last_owner=nullptr;
        for (const auto & item:tail_candidates) {
            if (!tail.empty() && last_owner==item.owner &&
                tail.back().destination==item.io.destination && tail.back().offset==item.io.offset &&
                tail.back().bytes==item.io.bytes && tail.back().valid_bytes==item.io.valid_bytes) {
                ++merged_tensors;
                continue;
            }
            tail.push_back(item.io);last_owner=item.owner;
        }
        auto by_source=[](const wds_nvme::range & x,const wds_nvme::range & y){return x.offset<y.offset;};
        std::stable_sort(full.begin(),full.end(),by_source);
        std::stable_sort(tail.begin(),tail.end(),by_source);
        for (const auto & r:full) full_bytes+=r.bytes;
        for (const auto & r:tail) tail_bytes+=r.valid_bytes;
        if (members.empty()) return;
        DWORD error=0;
        if (!transfer(source.h,full,alignment,error)) {
            ++failures;direct_failed=true;
            LLAMA_LOG_WARN("WDS Vulkan storage: sector envelope read rejected Win32=%lu; ordinary fallback\n",(unsigned long)error);
            return;
        }
        envelope_io_bytes+=full_bytes;
        const bool tail_ok=transfer(source.h,tail,alignment,error);
        if (tail_ok) {
            envelope_io_bytes+=tail_bytes;
            eof_short_reads+=tail.size();
        } else {
            eof_edge_fallbacks+=tail.size();
            LLAMA_LOG_WARN("WDS Vulkan storage: short EOF sector not supported Win32=%lu; copy only remaining tensor tail\n",(unsigned long)error);
        }
        const auto start=std::chrono::steady_clock::now();
        for (auto * r:members) {
            const auto & e=r->extent;
            const size_t covered=tail_ok?e.valid:(e.valid&~(alignment-1));
            const size_t n=covered>e.prefix?std::min(r->bytes,covered-e.prefix):0;
            if (n<r->bytes) std::memcpy(r->dst+n,r->reference+n,r->bytes-n);
            r->direct_bytes=n;r->direct_span=true;r->loaded=true;
            ++envelope_tensors;envelope_weight_bytes+=n;
            aligned_eligible+=n;unaligned_bytes+=r->bytes-n;
        }
        edge_elapsed+=std::chrono::steady_clock::now()-start;
        planned_spans+=full.size()+tail.size();
    }
    // Separate handle/offset-only path for non-mappable GPU memory. Never
    // pass these destinations through ReadFile, memcpy or mapped fallback.
    size_t flush_local() {
        const auto start=std::chrono::steady_clock::now();
        ++batch_count;peak_batch=std::max(peak_batch,pending.size());
        std::vector<wds_vk_gpu_range> plan;
        std::vector<const ggml_tensor*> early_tails;
        early_tails.reserve(pending.size());
        for(const auto &r:pending) {
            const auto &e=r.extent;
            const size_t bulk=e.valid&~(alignment-1);
            if(bulk)plan.push_back({e.owner,e.file_start,e.gpu_start,bulk});
        }
        std::sort(plan.begin(),plan.end(),[](const auto&a,const auto&b){
            return a.owner==b.owner?a.buffer_offset<b.buffer_offset:std::less<void*>{}(a.owner,b.owner);
        });
        std::vector<wds_vk_gpu_range> merged;
        bool compatible=true;
        for(const auto&r:plan){
            if(!merged.empty()&&merged.back().owner==r.owner){
                auto &last=merged.back();
                const auto delta=r.buffer_offset-last.buffer_offset;
                if(delta<=last.bytes){
                    if(r.file_offset<last.file_offset||r.file_offset-last.file_offset!=delta){
                        if(delta<last.bytes){compatible=false;break;}
                    }else{last.bytes=std::max(last.bytes,delta+r.bytes);++merged_tensors;continue;}
                }
            }
            merged.push_back(r);
        }
        const bool fine_order=enabled("WDS_NVME_LOAD_LAYER_FINE")&&enabled("WDS_NVME_LOAD_LAYER_ORDER");
        if(fine_order&&compatible){
            const auto plan_begin=std::chrono::steady_clock::now();
            size_t plan_hits=0;
            const bool plan_cache=enabled("WDS_NVME_STARTUP_PLAN_CACHE");
            const size_t before=merged.size();
            std::vector<wds_vk_gpu_range> split;
            for(const auto& m:merged){
                std::vector<roots::memory::ranked_extent> members;
                for(const auto& r:pending){
                    const auto& e=r.extent;
                    const size_t bulk=e.valid&~(alignment-1);
                    if(e.owner!=m.owner || !bulk ||
                        e.gpu_start>=m.buffer_offset+m.bytes ||
                        m.buffer_offset>=e.gpu_start+bulk)continue;
                    // An overlapping sector must represent the same file
                    // mapping; never construct a new destination mapping.
                    if(e.gpu_start>=m.buffer_offset){
                        if(e.file_start<m.file_offset ||
                            e.file_start-m.file_offset!=e.gpu_start-m.buffer_offset)
                            throw std::runtime_error("ranked destination mapping mismatch");
                    }else if(m.file_offset<e.file_start ||
                        m.file_offset-e.file_start!=m.buffer_offset-e.gpu_start)
                        throw std::runtime_error("ranked destination mapping mismatch");
                    members.push_back({e.gpu_start,bulk,roots_layer_rank(r.tensor)});
                }
                bool hit=false;
                auto parts=plan_cache?roots::memory::partition_ranked_extent_cached(m.buffer_offset,m.bytes,alignment,members,hit):
                    roots::memory::partition_ranked_extent(m.buffer_offset,m.bytes,alignment,members);
                plan_hits+=hit;
                for(const auto& part:parts){
                    const auto delta=part.offset-m.buffer_offset;
                    split.push_back({m.owner,m.file_offset+delta,size_t(part.offset),size_t(part.bytes)});
                }
            }
            if(split.empty()||split.size()>8192)throw std::runtime_error("ranked range count outside ingress ABI");
            merged.swap(split);
            std::fprintf(stderr,"roots fine range plan: original=%zu split=%zu\n",before,merged.size());
            if(plan_cache)std::fprintf(stderr,"roots startup plan cache: queries=%zu hits=%zu ms=%.3f\n",
                before,plan_hits,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-plan_begin).count());
        }
        std::vector<uint64_t> priorities(merged.size(),0);
        if(enabled("WDS_NVME_LOAD_LAYER_ORDER")){
            // Maintain the already validated and coalesced extents.
            // Rank each extent by the earliest layer it actually covers.
            // Within a physical lane, the map reader preserves this order.
            std::vector<std::pair<uint64_t,wds_vk_gpu_range>> ranked;
            ranked.reserve(merged.size());
            for(const auto & m:merged){
                uint64_t rank=UINT64_MAX;
                for(const auto & r:pending){
                    const auto & e=r.extent;
                    const size_t overlap_bytes=fine_order?(e.valid&~(alignment-1)):e.valid;
                    if(e.owner!=m.owner || !overlap_bytes || e.file_start>=m.file_offset+m.bytes ||
                       m.file_offset>=e.file_start+overlap_bytes)continue;
                    rank=std::min(rank,roots_layer_rank(r.tensor));
                }
                ranked.emplace_back(rank,m);
            }
            std::stable_sort(ranked.begin(),ranked.end(),[](const auto & a,const auto & b){
                return a.first!=b.first?a.first<b.first:a.second.file_offset<b.second.file_offset;
            });
            for(size_t i=0;i<ranked.size();++i){merged[i]=ranked[i].second;priorities[i]=ranked[i].first;}
            std::fprintf(stderr,"roots startup order: target=gpu ranges=%zu policy=layer\n",merged.size());
        }else std::sort(merged.begin(),merged.end(),[](const auto&a,const auto&b){return a.file_offset<b.file_offset;});
        auto reg=pool_registry(ggml_backend_buffer_get_type(pending.front().tensor->buffer));
        auto publish=reg?reinterpret_cast<gpu_publish>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_publish_v2")):nullptr;
        wds_vk_gpu_stats got{};
        int status=0;
        const auto io_start=std::chrono::steady_clock::now();
        auto * scope=roots_host_scope;
        const bool tracked=scope&&enabled("WDS_NVME_SHARED_STORAGE");
        if(tracked)for(const auto& r:pending)scope->publication.emplace(r.tensor,false);
        if(compatible&&publish&&!merged.empty()&&source.valid()&&!direct_failed&&
            config.depth>=2&&config.depth%2==0&&config.chunk%65536==0){
            if(scope&&scope->shared_pending){
                auto mixed=reg?reinterpret_cast<gpu_publish_mixed>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_publish_mixed_v1")):nullptr;
                std::vector<wds_vk_host_range> hosts;
                uint64_t expected=0,cpu_bytes=0;size_t cpu_tensors=0;
                BY_HANDLE_FILE_INFORMATION x{},y{};
                auto actual=reinterpret_cast<HANDLE>(_get_osfhandle(scope->original->file_id()));
                const bool identity=GetFileInformationByHandle(source.h,&x)&&GetFileInformationByHandle(actual,&y)&&same_file(x,y);
                if(mixed&&identity){
                    for(const auto& h:scope->plan){
                        auto* t=h.tensor;const size_t n=ggml_nbytes(t);
                        if(!wds_rootsmap_host_tensor(t)||!n||h.offset>scope->original->size()||n>scope->original->size()-h.offset)
                            throw std::runtime_error("shared host tensor eligibility");
                        const auto ptr=reinterpret_cast<uintptr_t>(t->data),base=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
                        const size_t capacity=ggml_backend_buffer_get_size(t->buffer);
                        if(!base||ptr<base||ptr-base>capacity||n>capacity-(ptr-base)||n>UINTPTR_MAX-ptr||n>UINT64_MAX-expected)
                            throw std::runtime_error("shared host tensor bounds");
                        expected+=n;
                        if(ggml_backend_buffer_get_type(t->buffer)==ggml_backend_cpu_buffer_type()){cpu_bytes+=n;++cpu_tensors;}
                        hosts.push_back({t->data,h.offset,n,enabled("WDS_NVME_LOAD_LAYER_ORDER")?roots_layer_rank(t):0});
                    }
                    wds_vk_mixed_stats result{};
                    auto observed=reg?reinterpret_cast<gpu_publish_mixed_v2>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_publish_mixed_v2")):nullptr;
                    if(observed&&enabled("WDS_NVME_EARLY_RANGE_ACQUIRE")){
                        // Extend the mixed plan with exact EOF suffixes only.
                        // RootsMap already splits buffered edges into normal
                        // staging slots; the ordinary transfer/acquire callback
                        // publishes their visibility. No separate tensor_set.
                        const size_t bulk_count=merged.size();
                        const bool rax_ingress=!scope->rax_ingress_weights.empty();
                        const bool logits_ingress=enabled("WDS_NVME_STARTUP_INGRESS_LOGITS")&&enabled("WDS_NVME_EARLY_GPU_LAYER");
                        if((logits_ingress||rax_ingress)&&
                           _wgetenv(L"WDS_NVME_ROOTSMAP")&&*_wgetenv(L"WDS_NVME_ROOTSMAP")){
                            const auto& f=scope->early_first_logits;
                            for(const auto& r:pending){
                                const auto& e=r.extent;
                                const size_t bulk=e.valid&~(alignment-1);
                                const size_t n=bulk>e.prefix?std::min(r.bytes,bulk-e.prefix):0;
                                if(n==r.bytes||(!n&&!rax_ingress))continue;
                                const bool required=(logits_ingress&&(r.tensor==f.norm_weight||r.tensor==f.output_weight||
                                    std::find(f.spec.qkv.begin(),f.spec.qkv.end(),r.tensor)!=f.spec.qkv.end()||
                                    std::find(f.spec.layer.weights.begin(),f.spec.layer.weights.end(),r.tensor)!=f.spec.layer.weights.end()))||
                                    (rax_ingress&&std::find(scope->rax_ingress_weights.begin(),scope->rax_ingress_weights.end(),r.tensor)!=scope->rax_ingress_weights.end());
                                if(!required)continue;
                                const size_t tail=r.bytes-n;
                                const uint64_t lo=e.gpu_start+e.prefix+n,hi=lo+tail;
                                const auto src=r.offset+n;
                                const bool disjoint=std::none_of(merged.begin(),merged.end(),[&](const auto& m){
                                    return m.owner==e.owner&&lo<m.buffer_offset+m.bytes&&m.buffer_offset<hi;
                                });
                                if(tail<alignment&&!(lo%alignment)&&!(src%alignment)&&!(tail%4)&&disjoint&&
                                   r.tensor->buffer==e.owner&&!r.tensor->view_src&&ggml_is_contiguous(r.tensor)&&
                                   src<=scope->original->size()&&tail<=scope->original->size()-src&&merged.size()<8192){
                                    merged.push_back({e.owner,src,size_t(lo),tail});
                                    priorities.push_back(roots_layer_rank(r.tensor));
                                    early_tails.push_back(r.tensor);
                                }else{
                                    std::fprintf(stderr,"roots ingress tail rejected: tensor=%s offset=%zu bytes=%zu disjoint=%d alignment=%zu\n",
                                        ggml_get_name(r.tensor),n,tail,int(disjoint),alignment);
                                }
                            }
                        }
                        raw_tensor_observer observer(merged.size(),hosts.size());
                        // Map actual tensor bytes to every intersecting range,
                        // not just the earliest rank or a shared sector owner.
                        std::unordered_map<const ggml_tensor*,std::vector<size_t>> gpu_dependencies;
                        for(const auto& r:pending){
                            const auto& e=r.extent;
                            const size_t bulk=e.valid&~(alignment-1);
                            const bool ring_tail=std::find(early_tails.begin(),early_tails.end(),r.tensor)!=early_tails.end();
                            const size_t n=ring_tail?r.bytes:bulk>e.prefix?std::min(r.bytes,bulk-e.prefix):0;
                            const uint64_t lo=e.gpu_start+e.prefix,hi=lo+n;
                            std::vector<size_t> ids;
                            uint64_t covered=0;
                            for(size_t i=0;n&&i<merged.size();++i){
                                const auto& m=merged[i];
                                if(m.owner!=e.owner)continue;
                                const uint64_t a=std::max<uint64_t>(lo,m.buffer_offset);
                                const uint64_t b=std::min<uint64_t>(hi,m.buffer_offset+m.bytes);
                                if(a<b){ids.push_back(i);covered+=b-a;}
                            }
                            if(covered!=n)throw std::runtime_error("tensor range coverage mismatch");
                            if((enabled("WDS_NVME_EARLY_GPU_LAYER")||rax_ingress)&&n==r.bytes)
                                gpu_dependencies.emplace(r.tensor,ids);
                            observer.dependencies.add(std::move(ids),n!=r.bytes);
                        }
                        for(size_t i=0;i<hosts.size();++i)
                            observer.dependencies.add({merged.size()+i},false);
                        if(rax_ingress){
                            auto host=std::find_if(scope->plan.begin(),scope->plan.end(),
                                [&](const auto& x){return x.tensor==scope->rax_ingress_embedding;});
                            bool eligible=host!=scope->plan.end();
                            std::vector<size_t> required;
                            ggml_backend_dev_t device=nullptr;
                            if(eligible)required.push_back(merged.size()+size_t(host-scope->plan.begin()));
                            for(auto* w:scope->rax_ingress_weights){
                                auto it=gpu_dependencies.find(w);
                                if(!w||!w->buffer||it==gpu_dependencies.end()||ggml_backend_buffer_is_host(w->buffer)){
                                    std::fprintf(stderr,"rax_vk_ingress_weight_missing tensor=%s\n",w?ggml_get_name(w):"null");
                                    eligible=false;break;
                                }
                                auto* dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
                                if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU||(device&&device!=dev)){
                                    eligible=false;break;
                                }
                                device=dev;required.insert(required.end(),it->second.begin(),it->second.end());
                            }
                            if(eligible&&device&&!required.empty()){
                                std::sort(required.begin(),required.end());
                                required.erase(std::unique(required.begin(),required.end()),required.end());
                                observer.rax_embedding=scope->rax_ingress_embedding;
                                observer.rax_weights=scope->rax_ingress_weights;
                                observer.rax_tokens=scope->rax_ingress_tokens;
                                observer.rax_device=device;observer.rax_required=std::move(required);
                                observer.rax_eps=scope->rax_ingress_eps;observer.rax_scale=scope->rax_ingress_scale;
                                std::fprintf(stderr,"rax_vk_ingress_admission=yes ranges=%zu backend=%s\n",
                                    observer.rax_required.size(),ggml_backend_dev_name(device));
                            }else std::fprintf(stderr,"rax_vk_ingress_admission=no reason=weight_or_host_dependency_unavailable\n");
                        }
                        if(enabled("WDS_NVME_EARLY_EMBEDDING")){
                            observer.embedding_tokens=scope->early_prompt_tokens;
                            if(const char* value=std::getenv("WDS_NVME_EARLY_EMBEDDING_TOKEN")){
                                char* end=nullptr;errno=0;
                                const long parsed=std::strtol(value,&end,10);
                                if(errno||end==value||*end||parsed<0||parsed>INT32_MAX)
                                    throw std::invalid_argument("early embedding token");
                                observer.embedding_token=static_cast<int32_t>(parsed);
                            }
                            for(size_t i=0;i<scope->plan.size();++i){
                                auto* t=scope->plan[i].tensor;
                                if(std::strcmp(ggml_get_name(t),"token_embd.weight")!=0)continue;
                                if(observer.embedding)throw std::runtime_error("ambiguous early embedding weight");
                                observer.embedding=t;
                                observer.embedding_range=merged.size()+i;
                            }
                            if(!observer.embedding)
                                std::fprintf(stderr,"roots early embedding unsupported: host embedding not in mixed plan\n");
                        }
                        if(!scope->early_qkv_weights.empty()&&observer.embedding&&!observer.embedding_tokens.empty()){
                            observer.qkv_weights=scope->early_qkv_weights;
                            observer.qkv_eps=scope->early_qkv_eps;
                            for(auto* w:observer.qkv_weights){
                                const auto it=std::find_if(scope->plan.begin(),scope->plan.end(),
                                    [w](const auto& h){return h.tensor==w;});
                                if(it==scope->plan.end()){
                                    observer.qkv_weights.clear();observer.qkv_pending_ranges.clear();break;
                                }
                                observer.qkv_pending_ranges.push_back(merged.size()+size_t(it-scope->plan.begin()));
                            }
                        }
                        if(enabled("WDS_NVME_EARLY_QKV"))
                            std::fprintf(stderr,"roots early QKV admission: host_weights=%zu tokens=%zu\n",
                                observer.qkv_weights.size(),observer.embedding_tokens.size());
                        if(!scope->early_layer.weights.empty()&&!observer.qkv_weights.empty()){
                            observer.layer=scope->early_layer;
                            for(auto* w:observer.layer.weights){
                                const auto it=std::find_if(scope->plan.begin(),scope->plan.end(),
                                    [w](const auto& h){return h.tensor==w;});
                                if(it==scope->plan.end()){
                                    std::fprintf(stderr,"roots early layer missing host weight: %s\n",ggml_get_name(w));
                                    observer.layer.weights.clear();observer.layer_pending_ranges.clear();break;
                                }
                                observer.layer_pending_ranges.push_back(merged.size()+size_t(it-scope->plan.begin()));
                            }
                        }
                        if(enabled("WDS_NVME_EARLY_LAYER"))
                            std::fprintf(stderr,"roots early layer admission: host_weights=%zu tokens=%zu\n",
                                observer.layer.weights.size(),observer.embedding_tokens.size());
                        if(enabled("WDS_NVME_EARLY_CHAIN")&&!observer.layer.weights.empty()){
                            for(const auto& spec:scope->early_chain){
                                roots_chain_stage stage;
                                stage.spec=spec;
                                auto weights=spec.qkv;
                                weights.insert(weights.end(),spec.layer.weights.begin(),spec.layer.weights.end());
                                bool eligible=true;
                                for(auto* w:weights){
                                    const auto it=std::find_if(scope->plan.begin(),scope->plan.end(),
                                        [w](const auto& h){return h.tensor==w;});
                                    if(it==scope->plan.end()){
                                        std::fprintf(stderr,"roots early chain stop: layer=%zu reason=missing_host_weight tensor=%s\n",
                                            observer.chain.size()+1,ggml_get_name(w));
                                        eligible=false;break;
                                    }
                                    stage.pending.push_back(merged.size()+size_t(it-scope->plan.begin()));
                                }
                                if(!eligible)break;
                                std::sort(stage.pending.begin(),stage.pending.end());
                                stage.pending.erase(std::unique(stage.pending.begin(),stage.pending.end()),stage.pending.end());
                                observer.chain.push_back(std::move(stage));
                            }
                            std::fprintf(stderr,"roots early chain admission: layers=%zu tokens=%zu\n",
                                observer.chain.size()+1,observer.embedding_tokens.size());
                        }
                        if(enabled("WDS_NVME_EARLY_GPU_LAYER")&&!observer.layer.weights.empty()){
                            const size_t first=observer.chain.size();
                            const bool chain_gpu=enabled("WDS_NVME_EARLY_GPU_CHAIN");
                            ggml_backend_dev_t chain_device=nullptr;
                            for(size_t next=first;next<scope->early_chain.size();++next){
                                if(next!=first&&!chain_gpu)break;
                                const auto& spec=scope->early_chain[next];
                                raw_tensor_observer::gpu_stage_state stage;
                                stage.spec=spec;
                                auto weights=spec.qkv;
                                weights.insert(weights.end(),spec.layer.weights.begin(),spec.layer.weights.end());
                                bool eligible=true;
                                for(auto* w:weights){
                                    const auto it=gpu_dependencies.find(w);
                                    if(!w||!w->buffer||w->view_src||it==gpu_dependencies.end()||
                                       ggml_backend_buffer_is_host(w->buffer)){
                                        std::fprintf(stderr,"roots early GPU layer rejected: layer=%zu reason=not_fully_visible_gpu_weight tensor=%s\n",
                                            next+1,w?ggml_get_name(w):"null");
                                        eligible=false;break;
                                    }
                                    auto* dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
                                    if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU||
                                       (stage.device&&stage.device!=dev)||(chain_device&&chain_device!=dev)){
                                        std::fprintf(stderr,"roots early GPU layer rejected: layer=%zu reason=device_mismatch\n",next+1);
                                        eligible=false;break;
                                    }
                                    stage.device=dev;
                                    stage.pending.insert(stage.pending.end(),it->second.begin(),it->second.end());
                                }
                                if(!eligible||!stage.device)break;
                                chain_device=stage.device;
                                std::sort(stage.pending.begin(),stage.pending.end());
                                stage.pending.erase(std::unique(stage.pending.begin(),stage.pending.end()),stage.pending.end());
                                std::fprintf(stderr,"roots early GPU layer admission: layer=%zu ranges=%zu backend=%s\n",
                                    next+1,stage.pending.size(),ggml_backend_dev_name(stage.device));
                                stage.required=stage.pending;
                                observer.gpu_chain.push_back(std::move(stage));
                            }
                            std::fprintf(stderr,"roots early GPU chain admitted: first=%zu layers=%zu\n",
                                first+1,observer.gpu_chain.size());
                        }
                        // The final graph is eligible only when all of its actual
                        // tensor bytes have range dependencies (no late tails).
                        // The original postprocessing-boundary path is the fallback.
                        if(enabled("WDS_NVME_STARTUP_INGRESS_LOGITS")&&enabled("WDS_NVME_EARLY_GPU_WORKER")&&
                           enabled("WDS_NVME_EARLY_DEFER_ACTIVATION")&&enabled("WDS_NVME_EARLY_FIRST_LOGITS_REUSE")&&
                           !observer.gpu_chain.empty()&&observer.chain.size()+observer.gpu_chain.size()+1==scope->early_first_logits.layer){
                            const auto& final=scope->early_first_logits;
                            auto weights=final.spec.qkv;
                            weights.insert(weights.end(),final.spec.layer.weights.begin(),final.spec.layer.weights.end());
                            weights.push_back(final.norm_weight);weights.push_back(final.output_weight);
                            bool eligible=!final.spec.layer.qwen2_biases&&final.spec.qkv.size()==4;
                            for(auto* w:weights){
                                const auto it=gpu_dependencies.find(w);
                                if(!w||!w->buffer||w->view_src||it==gpu_dependencies.end()||
                                   ggml_backend_buffer_is_host(w->buffer)||
                                   ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer))!=observer.gpu_chain.back().device){
                                    std::fprintf(stderr,"roots ingress logits fallback: reason=late_or_nonlocal_weight tensor=%s\n",w?ggml_get_name(w):"null");
                                    eligible=false;break;
                                }
                                observer.final_pending.insert(observer.final_pending.end(),it->second.begin(),it->second.end());
                            }
                            if(eligible){
                                std::sort(observer.final_pending.begin(),observer.final_pending.end());
                                observer.final_pending.erase(std::unique(observer.final_pending.begin(),observer.final_pending.end()),observer.final_pending.end());
                                observer.final_required=observer.final_pending;
                                observer.final_spec=final;observer.final_admitted=true;
                                std::fprintf(stderr,"roots ingress logits admitted: ranges=%zu\n",observer.final_pending.size());
                            }
                        }
                        observer.started=std::chrono::steady_clock::now();
                        status=observed(source.h,alignment,merged.data(),merged.size(),config.chunk,config.depth,config.budget,&got,
                            hosts.data(),hosts.size(),priorities.data(),&result,raw_tensor_observer::publish,&observer);
                        const auto ingress_end=std::chrono::duration<double,std::milli>(
                            std::chrono::steady_clock::now()-observer.started).count();
                        if(status==1){
                            for(size_t i=bulk_count;i<merged.size();++i){
                                const auto* t=early_tails.at(i-bulk_count);
                                std::fprintf(stderr,"roots ingress ring tail: tensor=%s bytes=%zu\n",ggml_get_name(t),merged[i].bytes);
                            }
                        }else{
                            // Unsupported mixed path: restore the original
                            // aligned plan for the established fallback.
                            merged.resize(bulk_count);priorities.resize(bulk_count);early_tails.clear();
                        }
                        // Never join while the Vulkan ingress device lock is held.
                        observer.finish_gpu_worker();
                        observer.report_rax(ingress_end,status==1);
                        if(observer.embedding_task.valid()){
                            const auto early=observer.embedding_task.get();
                            if(status==1){
                                // Compare a single computed output row after
                                // ingress, not the model bytes or GPU memory.
                                const auto tokens=observer.embedding_tokens.empty()?std::vector<int32_t>{observer.embedding_token}:observer.embedding_tokens;
                                const auto reference=roots_compute_embedding(observer.embedding,tokens,observer.started);
                                const bool match=early.values==reference.values;
                                const bool overlap=observer.embedding_pending>0&&early.start_ms<ingress_end;
                                const bool retired_before_end=overlap&&early.end_ms<=ingress_end;
                                std::fprintf(stderr,"roots early embedding graph: token=%d elements=%zu pending_at_submit=%zu start_ms=%.3f end_ms=%.3f ingress_end_ms=%.3f overlap=%d retired_before_end=%d match=%d reused=0\n",
                                    tokens.front(),early.values.size(),observer.embedding_pending,early.start_ms,early.end_ms,ingress_end,
                                    int(overlap),int(retired_before_end),int(match));
                                if(!match)throw std::runtime_error("early embedding graph output mismatch");
                                if(!observer.embedding_tokens.empty()&&retired_before_end){
                                    scope->early_prompt_weight=observer.embedding;
                                    scope->early_prompt_rows=early.values;
                                    std::fprintf(stderr,"roots early prompt prepared: tokens=%zu elements=%zu\n",tokens.size(),early.values.size());
                                }
                            }
                        }
                        if(observer.qkv_task.valid()){
                            const auto early=observer.qkv_task.get();
                            if(status==1){
                                const auto reference=roots_compute_qkv(observer.qkv_weights,observer.qkv_eps,
                                    observer.embedding_task.get().values,observer.embedding_tokens.size(),observer.started);
                                const bool match=early.values==reference.values;
                                const bool overlap=observer.qkv_pending_at_submit>0&&early.start_ms<ingress_end;
                                const bool retired=overlap&&early.end_ms<=ingress_end;
                                std::fprintf(stderr,"roots early QKV graph: tokens=%zu elements=%zu pending_at_submit=%zu start_ms=%.3f end_ms=%.3f ingress_end_ms=%.3f overlap=%d retired_before_end=%d match=%d reused=0\n",
                                    observer.embedding_tokens.size(),early.values.size(),observer.qkv_pending_at_submit,
                                    early.start_ms,early.end_ms,ingress_end,int(overlap),int(retired),int(match));
                                if(!match)throw std::runtime_error("early QKV output mismatch");
                                if(retired&&enabled("WDS_NVME_EARLY_QKV_REUSE")){
                                    scope->early_qkv_rows=early.values;
                                    std::fprintf(stderr,"roots early QKV prepared: tokens=%zu elements=%zu\n",
                                        observer.embedding_tokens.size(),early.values.size());
                                }
                            }
                        }
                        if(observer.layer_task.valid()){
                            // This probe is optional: failures do not invalidate an otherwise
                            // successful model load or the established QKV reuse cache.
                            try {
                                const auto early=observer.layer_task.get();
                                if(status==1){
                                    const auto reference=roots_compute_layer(observer.layer,
                                        observer.embedding_task.get().values,observer.qkv_task.get().values,
                                        observer.embedding_tokens.size(),observer.started);
                                    const bool match=early.values==reference.values;
                                    const bool overlap=observer.layer_pending_at_submit>0&&early.start_ms<ingress_end;
                                    const bool retired=overlap&&early.end_ms<=ingress_end;
                                    std::fprintf(stderr,"roots early layer graph: tokens=%zu elements=%zu pending_at_submit=%zu start_ms=%.3f end_ms=%.3f ingress_end_ms=%.3f overlap=%d retired_before_end=%d match=%d reused=0\n",
                                        observer.embedding_tokens.size(),early.values.size(),observer.layer_pending_at_submit,
                                        early.start_ms,early.end_ms,ingress_end,int(overlap),int(retired),int(match));
                                    if(retired&&match&&(enabled("WDS_NVME_EARLY_LAYER_COMPARE")||enabled("WDS_NVME_EARLY_LAYER_REUSE")||enabled("WDS_NVME_EARLY_PREFIX_REUSE"))){
                                        scope->early_layer_rows=early.values;
                                        if(enabled("WDS_NVME_EARLY_PREFIX_REUSE")){
                                            const bool kv_match=!early.prefix_kv.empty()&&early.prefix_kv==reference.prefix_kv;
                                            std::fprintf(stderr,"roots early prefix layer zero KV: elements=%zu reference=%zu match=%d\n",
                                                early.prefix_kv.size(),reference.prefix_kv.size(),int(kv_match));
                                            if(kv_match)scope->early_prefix_kv.push_back(early.prefix_kv);
                                        }
                                    }
                                }
                            } catch(const std::exception& e){
                                std::fprintf(stderr,"roots early layer probe failed: %s\n",e.what());
                            }
                        }
                        if(!observer.chain.empty()){
                            // Every submitted task is joined, even after failure or
                            // a missed deadline. Publish only the contiguous prefix
                            // that actually retired before storage ingress finished.
                            bool prefix_ok=status==1&&!scope->early_layer_rows.empty();
                            for(size_t i=0;i<observer.chain.size();++i){
                                auto& stage=observer.chain[i];
                                if(!stage.task.valid()){prefix_ok=false;continue;}
                                try{
                                    const auto& early=stage.task.get();
                                    const bool retired=stage.pending_at_submit>0&&early.start_ms<ingress_end&&early.end_ms<=ingress_end;
                                    std::fprintf(stderr,"roots early chain graph: layer=%zu tokens=%zu elements=%zu pending_at_submit=%zu start_ms=%.3f end_ms=%.3f ingress_end_ms=%.3f retired=%d\n",
                                        i+1,observer.embedding_tokens.size(),early.values.size(),stage.pending_at_submit,
                                        early.start_ms,early.end_ms,ingress_end,int(retired));
                                    prefix_ok=prefix_ok&&retired&&!early.values.empty();
                                    if(prefix_ok){
                                        scope->early_chain_rows.push_back(early.values);
                                        if(enabled("WDS_NVME_EARLY_PREFIX_REUSE")&&scope->early_prefix_kv.size()==i+1&&!early.prefix_kv.empty())
                                            scope->early_prefix_kv.push_back(early.prefix_kv);
                                        if(i==0){
                                            scope->early_chain_trace_qkv=early.trace_qkv;
                                            scope->early_chain_trace_attention=early.trace_attention;
                                            scope->early_chain_trace_rope=early.trace_rope;
                                        }
                                    }
                                }catch(const std::exception& e){
                                    prefix_ok=false;
                                    std::fprintf(stderr,"roots early chain failure: layer=%zu reason=%s\n",i+1,e.what());
                                }
                            }
                            std::fprintf(stderr,"roots early chain retained: layers=%zu\n",
                                scope->early_layer_rows.empty()?size_t(0):scope->early_chain_rows.size()+1);
                        }
                        if(!observer.gpu_chain.empty()){
                            bool prefix_ok=status==1&&!scope->early_layer_rows.empty()&&
                                scope->early_chain_rows.size()==observer.chain.size();
                            size_t retained=0;
                            for(size_t i=0;i<observer.gpu_chain.size();++i){
                                auto& stage=observer.gpu_chain[i];
                                const size_t il=observer.chain.size()+1+i;
                                const size_t activation_elements=wds_early_activation_elements(stage.result.values,stage.result.resident_kv);
                                const bool retired=status==1&&stage.attempted&&activation_elements&&
                                    stage.pending_at_submit>0&&stage.finish_ms<=ingress_end;
                                std::fprintf(stderr,"roots early GPU layer graph: layer=%zu tokens=%zu elements=%zu pending_at_submit=%zu dispatch_ms=%.3f start_ms=%.3f end_ms=%.3f finish_ms=%.3f ingress_end_ms=%.3f retired=%d\n",
                                    il,observer.embedding_tokens.size(),activation_elements,stage.pending_at_submit,
                                    stage.dispatch_ms,stage.result.start_ms,stage.result.end_ms,stage.finish_ms,ingress_end,int(retired));
                                prefix_ok=prefix_ok&&retired;
                                if(prefix_ok){
                                    // GPU reuse is explicitly enabled separately from
                                    // the comparison probe; preserve a gap-free KV prefix.
                                    if(enabled("WDS_NVME_EARLY_GPU_CHAIN_REUSE")&&
                                       enabled("WDS_NVME_EARLY_PREFIX_REUSE")&&
                                       scope->early_prefix_kv.size()==il&&
                                       wds_early_kv_elements(stage.result.prefix_kv,stage.result.resident_kv)==2*observer.embedding_tokens.size()*
                                           size_t(stage.spec.layer.head_dim)*size_t(stage.spec.layer.kv_heads)){
                                        if(stage.result.resident_kv)scope->early_resident_kv.emplace(il,std::move(stage.result.resident_kv));
                                        scope->early_prefix_kv.push_back(std::move(stage.result.prefix_kv));
                                    }
                                    scope->early_chain_rows.push_back(std::move(stage.result.values));
                                    ++retained;
                                }
                            }
                            if(retained==observer.gpu_chain.size()&&observer.final_queued&&
                               !observer.final_result.logits.empty()&&!observer.final_result.values.empty()&&
                               wds_early_kv_elements(observer.final_result.prefix_kv,observer.final_result.resident_kv)&&
                               scope->early_prefix_kv.size()==scope->early_first_logits.layer){
                                auto& f=scope->early_first_logits;
                                auto& result=observer.final_result;
                                const auto prior=scope->early_resident_kv.find(f.layer-1);
                                if(prior!=scope->early_resident_kv.end()&&prior->second->activation)
                                    std::fprintf(stderr,"roots early final activation alias: bytes=%zu backend_reused=1\n",ggml_nbytes(prior->second->activation));
                                f.embedding=std::move(result.values);f.kv=std::move(result.prefix_kv);
                                f.resident_kv=std::move(result.resident_kv);f.logits=std::move(result.logits);
                                std::fprintf(stderr,"roots ingress logits completed: dispatch_ms=%.3f finish_ms=%.3f ingress_end_ms=%.3f\n",
                                    observer.final_dispatch_ms,observer.final_finish_ms,ingress_end);
                                std::fprintf(stderr,"roots early first logits prepared: layer=%zu tokens=%zu vocab=%zu kv_elements=%zu graph_ms=%.3f stage_ms=%.3f ready_ms=%.3f\n",
                                    f.layer,observer.embedding_tokens.size(),f.logits.size(),wds_early_kv_elements(f.kv,f.resident_kv),
                                    result.end_ms-result.start_ms,observer.final_finish_ms-observer.final_dispatch_ms,
                                    std::chrono::duration<double,std::milli>(observer.started-scope->started).count()+observer.final_finish_ms);
                            }
                            if(retained==observer.gpu_chain.size()&&enabled("WDS_NVME_EARLY_DEFER_ACTIVATION")){
                                // The compact snapshots have separate allocation owners.
                                // Retire the temporary graph before transferring its backend.
                                observer.gpu_boundary.out=nullptr;
                                observer.gpu_boundary.buffer.reset();
                                observer.gpu_boundary.ctx.reset();
                                scope->early_gpu_backend=std::move(observer.gpu_boundary.backend);
                            }
                            std::fprintf(stderr,"roots early GPU chain retained: layers=%zu\n",retained);
                        }
                        if(status==1){
                            const auto& d=observer.dependencies;
                            const auto graph_visibility=observer.visible.snapshot();
                            if(graph_visibility.pending||graph_visibility.retired||graph_visibility.visible!=merged.size()+hosts.size())
                                throw std::runtime_error("graph pipe visibility incomplete");
                            std::fprintf(stderr,"roots graph pipe publication: visible=%zu gpu=%zu host=%zu complete=1\n",
                                graph_visibility.visible,merged.size(),hosts.size());
                            if(d.ranges_pending()||d.ready()+d.tail_blocked()!=d.tensors())
                                throw std::runtime_error("tensor range publication incomplete");
                            std::fprintf(stderr,"roots raw tensor visibility: tracked=%zu visible=%zu tail_blocked=%zu pending_at_first=%zu first_ms=%.3f last_ms=%.3f graph_ready=0\n",
                                d.tensors(),d.ready(),d.tail_blocked(),observer.pending_at_first,observer.first_ms,observer.last_ms);
                        }
                    }else status=mixed(source.h,alignment,merged.data(),merged.size(),config.chunk,config.depth,config.budget,&got,
                        hosts.data(),hosts.size(),priorities.data(),&result);
                    if(status==1){
                        if(result.host_bytes!=expected||result.ranges_published!=hosts.size()+merged.size())
                            throw std::runtime_error("shared host publication accounting mismatch");
                        scope->shared_pending=false;scope->shared_used=true;scope->loaded=true;scope->joined=true;
                        for(const auto& h:scope->plan)scope->publication.at(h.tensor)=true;
                        if(cpu_bytes)std::fprintf(stderr,"WDS Vulkan RootsMap CPU: bytes=%llu tensors=%zu\n",(unsigned long long)cpu_bytes,cpu_tensors);
                    }
                }
                if(status==0){
                    // Unsupported before admission only: use established
                    // separate readers. A failure after admission is fatal.
                    scope->shared_pending=false;
                    scope->task=std::async(std::launch::async,[scope]{return wds_rootsmap_host_load(*scope->original,scope->plan);});
                    std::fprintf(stderr,"roots shared storage fallback: mixed ingress not admitted\n");
                }
            }
            if(status==0)status=publish(source.h,alignment,merged.data(),merged.size(),config.chunk,config.depth,config.budget,&got);
        }
        if(status<0)throw std::runtime_error("Device-local GPU publication failed after admission");
        const auto duration=std::chrono::steady_clock::now()-io_start;
        if(status==1){
            uint64_t expected=0;for(auto&r:merged)expected+=r.bytes;
            if(got.completed!=expected||!got.requests||!got.submissions)throw std::runtime_error("Device-local publication accounting mismatch");
            elapsed+=duration;direct_elapsed+=duration;
            requests+=got.requests;++transfer_calls;peak_submitted_spans=std::max(peak_submitted_spans,merged.size());
            peak_pending=std::max(peak_pending,size_t(got.peak_pending));
            peak_pending_bytes=std::max(peak_pending_bytes,size_t(got.peak_pending_bytes));
            staging_capacity=std::max(staging_capacity,size_t(got.capacity));
            effective_depth=std::max(effective_depth,config.depth);effective_chunk=std::max(effective_chunk,config.chunk);
            inflight_limit_bytes=std::max(inflight_limit_bytes,config.depth*config.chunk);
            physical_io_bytes+=got.completed;gpu_publication_bytes+=got.completed;
            gpu_publication_submissions+=got.submissions;++gpu_publication_batches;gpu_publication_ms+=got.ingress_ms;
            envelope_io_bytes+=got.completed;
        }else{++gpu_publication_unsupported;}
        for(auto&r:pending){
            const auto&e=r.extent;
            const size_t bulk=e.valid&~(alignment-1);
            const size_t n=status==1&&bulk>e.prefix?std::min(r.bytes,bulk-e.prefix):0;
            // Only a CPU source pointer is used here, never a GPU pointer.
            const bool tail_already_published=status==1&&
                std::find(early_tails.begin(),early_tails.end(),r.tensor)!=early_tails.end();
            if(n<r.bytes&&!tail_already_published){
                const auto edge_start=std::chrono::steady_clock::now();
                ggml_backend_tensor_set(r.tensor,r.reference+n,n,r.bytes-n);
                if(status==1)edge_elapsed+=std::chrono::steady_clock::now()-edge_start;
                else fallback_elapsed+=std::chrono::steady_clock::now()-edge_start;
            }
            if(status==1){accepted+=n;edges+=r.bytes-n;aligned_eligible+=n;unaligned_bytes+=r.bytes-n;
                fast_bytes+=r.bytes;++tensors;++envelope_tensors;envelope_weight_bytes+=n;}
            else{fallback+=r.bytes;++skipped;}
            // Bulk DMA has been acquired by compute; synchronous tensor_set
            // has also published any uncovered tail. Not before either.
            if(tracked)scope->publication.at(r.tensor)=true;
        }
        planned_tensors+=pending.size();planned_spans+=merged.size();
        std::fprintf(stderr,"WDS Vulkan device-local publication: status=%d tensors=%zu gpu_bytes=%llu\n",
            status,pending.size(),(unsigned long long)got.completed);std::fflush(stderr);
        const size_t done=pending_bytes;pending.clear();pending_bytes=0;
        batch_elapsed+=std::chrono::steady_clock::now()-start;
        return done;
    }
    size_t flush() {
        if (pending.empty()) return 0;
        if(pending.front().local)return flush_local();
        const auto batch_start=std::chrono::steady_clock::now();
        ++batch_count;
        peak_batch=std::max(peak_batch,pending.size());
        if (trace_enabled()) {
            std::fprintf(stderr,"WDS Vulkan trace: batch=%zu begin tensors=%zu bytes=%zu verify=%d\n",
                batch_count,pending.size(),pending_bytes,int(verify));
            std::fflush(stderr);
        }
        // Plan contiguous source AND destination spans before sector
        // rounding. This allows neighboring sub-sector tensors to share
        // a direct read, without reading or writing any padding or gaps.
        // No change to GGML allocation order or tensor layout.
        std::stable_sort(pending.begin(),pending.end(),[](const auto & x,const auto & y){return x.offset<y.offset;});
        load_envelopes();
        wds_vulkan_trace("batch: envelope phase complete");
        struct span {
            wds_nvme::range io;
            ggml_backend_buffer_t owner;
            size_t first,last,head=0,middle=0;
            bool direct=false,loaded=false;
        };
        std::vector<span> spans;
        spans.reserve(pending.size());
        for (size_t i=0;i<pending.size();++i) {
            auto & r=pending[i];
            if (r.loaded) continue;
            const wds_nvme::range next{r.offset,r.dst,r.bytes};
            if (coalesce && !spans.empty() && spans.back().last==i &&
                wds_nvme::adjacent(spans.back().io,next,spans.back().owner,r.tensor->buffer)) {
                spans.back().io.bytes+=r.bytes;
                spans.back().last=i+1;
                ++merged_tensors;
            } else {
                spans.push_back({next,r.tensor->buffer,i,i+1});
            }
        }
        planned_tensors+=pending.size();
        planned_spans+=spans.size();
        std::vector<wds_nvme::range> ranges;
        ranges.reserve(spans.size());
        for (auto & s:spans) {
            if (source.valid() && alignment) {
                s.head=(alignment-s.io.offset%alignment)%alignment;
                s.middle=s.head<s.io.bytes?((s.io.bytes-s.head)/alignment)*alignment:0;
                if ((reinterpret_cast<uintptr_t>(s.io.destination)+s.head)%alignment!=0) s.middle=0;
            }
            aligned_eligible+=s.middle;
            unaligned_bytes+=s.io.bytes-s.middle;
            s.direct=s.middle && !direct_failed;
            if (s.direct) ranges.push_back({s.io.offset+s.head,static_cast<unsigned char *>(s.io.destination)+s.head,s.middle});
        }
        DWORD error=0;
        if (!transfer(source.h,ranges,alignment,error)) {
            // All submitted requests have drained. Retry whole spans,
            // not just the failing request or its partially written tail.
            ++failures; direct_failed=true;
            for (auto & s:spans) s.direct=false;
            LLAMA_LOG_WARN("WDS Vulkan storage: unbuffered batch rejected Win32=%lu; retrying whole tensors\n",(unsigned long)error);
        } else {
            const auto start=std::chrono::steady_clock::now();
            for (auto & s:spans) if (s.direct) {
                s.loaded=true;
                // Use each tensor's own reference for edge bytes. The
                // union is exactly the original admitted tensor ranges.
                for (size_t i=s.first;i<s.last;++i) {
                    auto & r=pending[i];
                    const size_t relative=r.offset-s.io.offset;
                    const size_t prefix=relative<s.head?std::min(r.bytes,s.head-relative):0;
                    const size_t middle=wds_nvme::covered_middle(relative,r.bytes,s.head,s.middle);
                    const size_t suffix=r.bytes-prefix-middle;
                    if (prefix) std::memcpy(r.dst,r.reference,prefix);
                    if (suffix) std::memcpy(r.dst+prefix+middle,r.reference+prefix+middle,suffix);
                    r.direct_bytes=middle;
                    r.direct_span=true;
                    r.loaded=true;
                }
            }
            edge_elapsed+=std::chrono::steady_clock::now()-start;
        }
        ranges.clear();
        if (cached_source.valid() && !buffered_failed) {
            for (auto & s:spans) if (!s.loaded) ranges.push_back(s.io);
            error=0;
            if (!transfer(cached_source.h,ranges,1,error)) {
                ++buffered_failures; buffered_failed=true;
                LLAMA_LOG_WARN("WDS Vulkan storage: buffered batch rejected Win32=%lu; upstream fallback\n",(unsigned long)error);
            } else for (auto & s:spans) if (!s.loaded) {
                s.loaded=true;
                for (size_t i=s.first;i<s.last;++i) pending[i].loaded=true;
            }
        }
        // Order our write-combining CPU stores (staged copies and edges).
        // All ordinary system-RAM I/O completions have been joined.
        _mm_sfence();
        wds_vulkan_trace("batch: IO complete; verification/fallback begin");
        // All IO is complete before optional GPU verification, ordinary fallback,
        // progress publication, or any buffer can be freed. Reuse a bounded
        // verification scratch; it is not a storage staging allocation.
        auto & actual=verification_scratch;
        for (auto & r:pending) {
            if (!r.loaded) {
                const auto start=std::chrono::steady_clock::now();
                ggml_backend_tensor_set(r.tensor,r.reference,0,r.bytes);
                fallback_elapsed+=std::chrono::steady_clock::now()-start;
                ++skipped; fallback+=r.bytes;
                continue;
            }
            if (verify) {
                const auto verify_start=std::chrono::steady_clock::now();
                if (actual.size()<std::min(verify_chunk,r.bytes)) actual.resize(std::min(verify_chunk,r.bytes));
                for (size_t at=0;at<r.bytes;) {
                    const size_t n=std::min(actual.size(),r.bytes-at);
                    ggml_backend_tensor_get(r.tensor,actual.data(),at,n);
                    if (std::memcmp(actual.data(),r.reference+at,n)) {
                        // Failure-only diagnostics: locate the first bad byte and compare
                        // the final host mapping with the backend readback. Do not retry
                        // or qualify a failed configuration as a successful fast load.
                        size_t bad=0;
                        while (bad<n && actual[bad]==r.reference[at+bad]) ++bad;
                        const size_t relative=at+bad;
                        const size_t window=std::min<size_t>(64,n-bad);
                        const unsigned char mapped=r.dst[relative];
                        const bool mapped_matches=std::memcmp(r.dst+relative,r.reference+relative,window)==0;
                        const bool mapped_matches_readback=std::memcmp(r.dst+relative,actual.data()+bad,window)==0;
                        LLAMA_LOG_ERROR("WDS Vulkan storage: weight byte mismatch in %s tensor_offset=%zu file_offset=%zu tensor_bytes=%zu expected=%02x backend=%02x mapped=%02x mapped_matches_reference=%d mapped_matches_readback=%d compare_bytes=%zu qd=%zu chunk_bytes=%zu budget_bytes=%zu sector_prefix=%zu\n",
                            r.tensor->name,relative,r.offset+relative,r.bytes,
                            unsigned(r.reference[relative]),unsigned(actual[bad]),unsigned(mapped),
                            int(mapped_matches),int(mapped_matches_readback),window,config.depth,config.chunk,config.budget,r.extent.prefix);
                        throw std::runtime_error("Vulkan storage qualification failed; disable experimental loader");
                    }
                    at+=n;
                }
                verify_elapsed+=std::chrono::steady_clock::now()-verify_start;
                verified+=r.bytes;
            } else {
                fast_bytes+=r.bytes;
            }
            ++tensors;
            if (r.direct_span) { accepted+=r.direct_bytes; edges+=r.bytes-r.direct_bytes; }
            else buffered+=r.bytes;
            if (r.uma) shared+=r.bytes;
        }
        const size_t done=pending_bytes;
        pending.clear(); pending_bytes=0;
        batch_elapsed+=std::chrono::steady_clock::now()-batch_start;
        wds_vulkan_trace("batch: complete");
        return done;
    }
    bool enqueue(const llama_file & file,size_t offset,ggml_tensor * t,size_t bytes,const void * reference,size_t & completed,const wds_nvme_extent * extent) {
        ++examined;
        if (!t || !t->buffer || !t->data || !reference || t->view_src || t->view_offs || !ggml_is_contiguous(t) ||
            !bytes || bytes!=ggml_nbytes(t) || offset>file.size() || bytes>file.size()-offset ||
            offset>size_t(INT64_MAX) || bytes>size_t(INT64_MAX)-offset ||
            ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_is_host(t->buffer)) { ++layout_rejected; return false; }
        auto * type=ggml_backend_buffer_get_type(t->buffer);
        auto * dev=ggml_backend_buft_get_device(type);
        if (!dev || type!=ggml_backend_dev_buffer_type(dev)) { ++backend_rejected; return false; }
        auto * reg=ggml_backend_dev_backend_reg(dev);
        if (!reg) { ++registry_rejected; return false; }
        auto call=reinterpret_cast<bar_read>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_map_v3"));
        if (!call) { ++registry_rejected; return false; }
        // The model-loading call owns these original weight allocations
        // until flush returns. No GPU work is submitted during capture.
        tensor_read r{};
        r.tensor=t; r.offset=offset; r.bytes=bytes;
        r.reference=static_cast<const unsigned char *>(reference);
        candidates+=bytes;
        if(gpu_local_requested()){
            auto info=reinterpret_cast<gpu_local_info>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_local_info_v1"));
            size_t position=0,capacity=0;
            if(!info||!info(t->buffer,t,&position)||!info(t->buffer,nullptr,&capacity)){
                ++mapping_rejected;++skipped;fallback+=bytes;return false;
            }
            if(file.file_id()!=source_fd)completed+=flush();
            if(!open(file)||!source.valid()||!alignment||direct_failed){
                ++source_rejected;++skipped;fallback+=bytes;return false;
            }
            if(!extent||extent->owner!=t->buffer||extent->sector!=alignment||
                extent->file_start%alignment||extent->gpu_start%alignment||
                !extent->reserved||extent->reserved%alignment||extent->prefix>=alignment||
                extent->prefix>extent->valid||extent->file_start>offset||offset-extent->file_start!=extent->prefix||
                extent->file_start>file.size()||extent->valid!=std::min(extent->reserved,file.size()-extent->file_start)||
                bytes>extent->valid-extent->prefix||extent->gpu_start>capacity||
                extent->reserved>capacity-extent->gpu_start||position!=extent->gpu_start+extent->prefix){
                ++mapping_rejected;++skipped;fallback+=bytes;return false;
            }
            r.local=true;r.extent=*extent;
            if(!pending.empty()&&(!pending.front().local||pending.size()>=batch_limit||
                pending_bytes>=batch_byte_limit||bytes>batch_byte_limit-pending_bytes))completed+=flush();
            pending.push_back(r);pending_bytes+=bytes;
            if(pending.size()>=batch_limit||pending_bytes>=batch_byte_limit)completed+=flush();
            return true;
        }
        if (!call(t,bytes,tensor_read::capture,&r)) { ++mapping_rejected; ++skipped; fallback+=bytes; return false; }
        if (file.file_id()!=source_fd) completed+=flush();
        if (!open(file) || (direct_failed && buffered_failed)) { ++source_rejected; ++skipped; fallback+=bytes; return false; }
        // Revalidate the reserved envelope against the current file and
        // actual Vulkan mapping. A stale or incompatible plan falls back
        // to ordinary exact-range loading, never an out-of-bounds read.
        if (extent && extent->owner==t->buffer && extent->sector==alignment && alignment &&
            extent->file_start%alignment==0 && extent->gpu_start%alignment==0 &&
            extent->reserved && extent->reserved%alignment==0 &&
            extent->prefix<alignment && extent->prefix<=extent->valid &&
            extent->file_start<=offset && offset-extent->file_start==extent->prefix &&
            extent->file_start<=file.size() && extent->valid==std::min(extent->reserved,file.size()-extent->file_start) &&
            bytes<=extent->valid-extent->prefix && extent->valid<=extent->reserved) {
            auto map=reinterpret_cast<buffer_map>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_buffer_v4"));
            void * base=nullptr;size_t capacity=0;
            if (map && map(t->buffer,&base,&capacity) && base &&
                extent->gpu_start<=capacity && extent->reserved<=capacity-extent->gpu_start &&
                capacity<=UINTPTR_MAX-reinterpret_cast<uintptr_t>(base) &&
                reinterpret_cast<uintptr_t>(base)%alignment==0 &&
                reinterpret_cast<uintptr_t>(r.dst)==reinterpret_cast<uintptr_t>(base)+extent->gpu_start+extent->prefix)
                r.extent=*extent;
        }
        // Do not mix a model-sized envelope plan with the ordinary exact
        // range path. Flush at file/layout barriers and logical aliases.
        // Shared sector padding is intentionally excluded from this test:
        // load_envelopes unions the matching physical sectors first.
        const bool sector_stream=stream && r.extent.sector && !direct_failed;
        const size_t limit=sector_stream?batch_limit:legacy_batch_limit;
        const size_t byte_limit=sector_stream?batch_byte_limit:legacy_byte_limit;
        if (!pending.empty() && ((stream && bool(pending.front().extent.sector)!=bool(r.extent.sector)) ||
            pending.size()>=limit || pending_bytes>=byte_limit ||
            bytes>byte_limit-pending_bytes ||
            std::any_of(pending.begin(),pending.end(),[&](const auto & p){return r.overlaps(p);})))
            completed+=flush();
        pending.push_back(r); pending_bytes+=bytes;
        if (pending.size()>=limit || pending_bytes>=byte_limit)
            completed+=flush();
        return true;
    }
};
wds_vulkan_bar_loader::wds_vulkan_bar_loader() {
    if (wds_vulkan_bar_enabled()) {
        p=std::make_unique<impl>();
        p->pending.reserve(p->batch_limit);
        std::fprintf(stderr,"WDS Vulkan storage activation v3: enabled=1 verify=%d qd=%zu chunk_bytes=%zu batch_tensors=%zu native_p2p_qualified=false\n",
            int(p->verify),p->config.depth,p->config.chunk,p->batch_limit);
        std::fflush(stderr);
    }
}
wds_vulkan_bar_loader::~wds_vulkan_bar_loader()=default;
bool wds_vulkan_bar_loader::enqueue(const llama_file & f,size_t o,ggml_tensor * t,size_t n,const void * r,size_t & completed) {
    if (!p) return false;
    const wds_nvme_extent * extent=nullptr;
    if (active_sector_scope) {
        const auto it=active_sector_scope->extents.find(t);
        if (it!=active_sector_scope->extents.end()) extent=&it->second;
    }
    return p->enqueue(f,o,t,n,r,completed,extent);
}
size_t wds_vulkan_bar_loader::flush() {
    return p?p->flush():0;
}

void wds_vulkan_bar_loader::context(bool mmap,bool mlock,bool check) {
    if (p) {
        std::fprintf(stderr,"WDS Vulkan storage context: mmap=%d mlock=%d check_tensors=%d\n",int(mmap),int(mlock),int(check));
        std::fflush(stderr);
    }
}
void wds_vulkan_bar_loader::rejected_by_hook() {
    if (p) ++p->hook_rejected;
}

bool wds_rootsmap_cpu_allocate(ggml_backend_buffer_type_t buft) {
    return enabled("WDS_NVME_ROOTSMAP_HOST") && enabled("WDS_NVME_ROOTSMAP_CPU") &&
        !enabled("WDS_LLAMA_VULKAN_BAR_VERIFY") &&
        buft==ggml_backend_cpu_buffer_type();
}
bool wds_rootsmap_host_tensor(const ggml_tensor * t) {
    if(!t || !t->data || !t->buffer || t->view_src || t->view_offs ||
       !ggml_is_contiguous(t) || !ggml_backend_buffer_is_host(t->buffer)) return false;
    auto buft=ggml_backend_buffer_get_type(t->buffer);
    if(ggml_backend_buft_get_alloc_size(buft,t)!=ggml_nbytes(t)) return false;
    return std::strcmp(ggml_backend_buffer_name(t->buffer),"Vulkan_Host")==0 ||
           wds_rootsmap_cpu_allocate(buft);
}
bool wds_rootsmap_host_load(const llama_file & original,const std::vector<wds_rootsmap_host_range> & ranges) {
    namespace ss=roots::memory::striped;
    if(ranges.empty()||!enabled("WDS_NVME_ROOTSMAP_HOST")||enabled("WDS_LLAMA_VULKAN_BAR_VERIFY"))return false;
    const auto * manifest=_wgetenv(L"WDS_NVME_ROOTSMAP");
    const auto * model=_wgetenv(L"WDS_NVME_ROOTSMAP_MODEL");
    if(!manifest||!*manifest||!model||!*model)throw std::runtime_error("RootsMap host requires explicit model and map");
    handle identity;identity.h=CreateFileW(model,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    BY_HANDLE_FILE_INFORMATION a{},b{};
    HANDLE actual=reinterpret_cast<HANDLE>(_get_osfhandle(original.file_id()));
    if(!identity.valid()||!GetFileInformationByHandle(identity.h,&a)||!GetFileInformationByHandle(actual,&b)||!same_file(a,b))
        throw std::runtime_error("RootsMap host original identity mismatch");
    const auto m=ss::read_map(ss::fs::path(manifest));const auto sizes=ss::validate(m);
    if(m.size!=original.size())throw std::runtime_error("RootsMap host source size mismatch");
    if(m.files.size()>4)throw std::runtime_error("RootsMap host supports up to four lanes with bounded staging");
    struct span{uintptr_t begin,end;};
    std::vector<span> destinations;
    std::vector<std::vector<wds_nvme::range>> lanes(m.files.size());
    uint64_t expected=0,cpu_bytes=0;
    size_t cpu_tensors=0;
    auto ordered=ranges;
    if(enabled("WDS_NVME_LOAD_LAYER_ORDER")){
        std::stable_sort(ordered.begin(),ordered.end(),[](const auto & a,const auto & b){
            const auto x=roots_layer_rank(a.tensor),y=roots_layer_rank(b.tensor);
            return x!=y?x<y:a.offset<b.offset;
        });
        std::fprintf(stderr,"roots startup order: target=host ranges=%zu policy=layer\n",ordered.size());
    }
    for(const auto& r:ordered){
        auto * t=r.tensor;const size_t n=ggml_nbytes(t);
        if(!wds_rootsmap_host_tensor(t)||
           !n||r.offset>m.size||n>m.size-r.offset)throw std::runtime_error("RootsMap host tensor ineligible");
        const uintptr_t ptr=reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t base=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
        const size_t capacity=ggml_backend_buffer_get_size(t->buffer);
        if(!base||ptr<base||ptr-base>capacity||n>capacity-(ptr-base)||n>UINTPTR_MAX-ptr||n>UINT64_MAX-expected)
            throw std::runtime_error("RootsMap host tensor bounds");
        destinations.push_back({ptr,ptr+n});expected+=n;
        if(ggml_backend_buffer_get_type(t->buffer)==ggml_backend_cpu_buffer_type()) {cpu_bytes+=n;++cpu_tensors;}
        auto it=std::lower_bound(m.regions.begin(),m.regions.end(),r.offset,
            [](const ss::region& x,uint64_t v){return x.logical+x.length<=v;});
        uint64_t at=r.offset,end=at+n;
        while(at<end){
            if(it==m.regions.end()||at<it->logical||at>=it->logical+it->length)
                throw std::runtime_error("RootsMap host extent");
            const auto k=std::min<uint64_t>(end-at,it->logical+it->length-at);
            lanes[it->lane].push_back({it->physical+at-it->logical,reinterpret_cast<void*>(ptr+at-r.offset),size_t(k)});
            at+=k;++it;
        }
    }
    std::sort(destinations.begin(),destinations.end(),[](const span& x,const span& y){return x.begin<y.begin;});
    for(size_t i=1;i<destinations.size();++i)if(destinations[i-1].end>destinations[i].begin)
        throw std::runtime_error("RootsMap host aliased destinations");
    const auto stats=ss::parallel(m,[&](size_t lane){
        ss::io_stats st;ss::file in(m.files[lane],false);LARGE_INTEGER length{};
        if(!GetFileSizeEx(in.buffered_handle(),&length)||length.QuadPart<0||uint64_t(length.QuadPart)!=sizes[lane])
            throw std::runtime_error("RootsMap host shard length");
        // Stage in ordinary aligned RAM even for Vulkan host mappings.
        // No IO into a GPU BAR mapping, no adjacent tensor padding writes.
        const size_t align=in.alignment();
        std::vector<wds_nvme::range> raw,buffered;
        for(const auto& r:lanes[lane]){
            auto* p=static_cast<unsigned char*>(r.destination);
            const size_t head=align?std::min(r.bytes,size_t((align-r.offset%align)%align)):r.bytes;
            const size_t middle=align?(r.bytes-head)/align*align:0;
            if(head)buffered.push_back({r.offset,p,head});
            if(middle)raw.push_back({r.offset+head,p+head,middle});
            if(r.bytes>head+middle)buffered.push_back({r.offset+head+middle,p+head+middle,r.bytes-head-middle});
        }
        wds_nvme::queue q;
        // Budget is per physical shard, independent of GPU staging.
        // Keep historical defaults until a measured profile selects others.
        const size_t budget=wds_nvme::env_uint("WDS_NVME_HOST_INFLIGHT_MIB",64,64,512)*MiB;
        const size_t chunk=wds_nvme::env_uint("WDS_NVME_HOST_CHUNK_KIB",16384,64,65536)*1024;
        const size_t depth=wds_nvme::env_uint("WDS_NVME_HOST_QUEUE_DEPTH",4,1,wds_nvme::max_depth);
        if(chunk%65536 || depth>budget/chunk)throw std::runtime_error("RootsMap host staging configuration");
        wds_nvme::settings cfg{depth,chunk,budget,true,true,false};
        std::fprintf(stderr,"roots host storage: lane=%zu depth=%zu chunk_bytes=%zu budget_bytes=%zu\n",lane,depth,chunk,budget);
        auto run=[&](const std::vector<wds_nvme::range>& plan,bool direct){
            for(size_t i=0;i<plan.size();){
                size_t n=std::min(wds_nvme::max_stream_ranges,plan.size()-i);wds_nvme::stats result{};
                bool ok=q.run_many(direct?in.unbuffered_handle():in.buffered_handle(),plan.data()+i,n,direct?align:1,cfg,result);
                if(!ok)throw std::runtime_error("RootsMap host read failed: "+std::to_string(result.error));
                st.read+=result.completed;st.requests+=result.requests;
                if(direct)st.raw_read+=result.completed;
                i+=n;
            }
        };
        run(raw,true);run(buffered,false);return st;
    });
    if(stats.read!=expected)throw std::runtime_error("RootsMap host incomplete");
    std::fprintf(stderr,"WDS Vulkan RootsMap host: bytes=%llu unbuffered=%llu buffered=%llu requests=%llu elapsed_ms=%.3f\n",
        (unsigned long long)stats.read,(unsigned long long)stats.raw_read,(unsigned long long)(stats.read-stats.raw_read),
        (unsigned long long)stats.requests,stats.ms);
    if(cpu_bytes)std::fprintf(stderr,"WDS Vulkan RootsMap CPU: bytes=%llu tensors=%zu\n",(unsigned long long)cpu_bytes,cpu_tensors);
    return true;
}


wds_rootsmap_host_scope::wds_rootsmap_host_scope(llama_model_loader & ml,const std::vector<ggml_context *> & contexts,bool mlock) {
    previous=roots_host_scope;
    if(enabled("WDS_NVME_PARALLEL_HOST") && enabled("WDS_NVME_ROOTSMAP_HOST") &&
       ml.use_mmap && !ml.check_tensors && !mlock && ml.files.size()==1 &&
       !enabled("WDS_LLAMA_VULKAN_BAR_VERIFY")) {
        for(auto * context:contexts) for(auto * t=ggml_get_first_tensor(context);t;t=ggml_get_next_tensor(context,t)){
            const auto * w=ml.get_weight(ggml_get_name(t));
            if(w && w->idx==0 && !ml.lazy.has(t) && w->tensor &&
               ggml_nbytes(w->tensor)==ggml_nbytes(t) && w->tensor->type==t->type &&
               wds_rootsmap_host_tensor(t))
                plan.push_back({w->offs,t});
        }
        if(!plan.empty()){
            original=ml.files.at(0).get();
            started=std::chrono::steady_clock::now();
            if(enabled("WDS_NVME_SHARED_STORAGE")){
                shared_pending=true;
                for(const auto& h:plan)publication.emplace(h.tensor,false);
            }else task=std::async(std::launch::async,[this]{return wds_rootsmap_host_load(*original,plan);});
        }
    }
    roots_host_scope=this;
}
bool wds_rootsmap_host_scope::join(){
    if(shared_pending){
        // No eligible GPU batch consumed the combined plan. Complete host
        // publication using the existing synchronous path, never skip it.
        shared_pending=false;loaded=wds_rootsmap_host_load(*original,plan);joined=true;
        std::fprintf(stderr,"roots shared storage fallback: no eligible GPU batch\n");
    }
    if(!joined && task.valid()){
        const auto begin=std::chrono::steady_clock::now();
        loaded=task.get();joined=true;
        const auto now=std::chrono::steady_clock::now();
        std::fprintf(stderr,"roots parallel host: tensors=%zu loaded=%d elapsed_ms=%.3f join_ms=%.3f\n",
            plan.size(),int(loaded),std::chrono::duration<double,std::milli>(now-started).count(),
            std::chrono::duration<double,std::milli>(now-begin).count());
    }
    if(loaded&&enabled("WDS_NVME_SHARED_STORAGE"))
        for(const auto& h:plan)publication.at(h.tensor)=true;
    return loaded;
}
void wds_rootsmap_host_scope::require_publication() const {
    if(!enabled("WDS_NVME_SHARED_STORAGE")||publication.empty())return;
    size_t ready=0;for(const auto& item:publication)if(item.second)++ready;
    std::fprintf(stderr,"roots tensor readiness: tracked=%zu ready=%zu shared=%d\n",publication.size(),ready,int(shared_used));
    if(ready!=publication.size())throw std::runtime_error("model tensor publication dependency unsatisfied");
}
wds_rootsmap_host_scope::~wds_rootsmap_host_scope(){
    if(task.valid())task.wait();
    roots_host_scope=previous;
}
namespace {
struct roots_prompt_entry { std::vector<int32_t> tokens; std::vector<float> rows; std::vector<ggml_tensor*> qkv_weights; std::vector<float> qkv_rows; std::vector<float> layer_rows; wds_early_layer_spec layer_spec; std::vector<std::vector<float>> chain_rows; std::vector<float> trace_qkv,trace_attention,trace_rope; std::vector<wds_early_chain_spec> chain_specs; std::vector<std::vector<float>> prefix_kv; wds_early_logits_result first_logits; std::unordered_map<size_t,wds_early_kv_ptr> resident_kv; };
struct roots_prompt_registry {
    std::mutex mutex;
    std::unordered_map<const ggml_tensor*,roots_prompt_entry> entries;
};
roots_prompt_registry& prompt_registry(){static roots_prompt_registry r;return r;}
}
// All tracked tensor ranges, including unaligned tails, have been published
// before this entry point. No context, sampler or HTTP request is needed.
void wds_rootsmap_host_scope::prepare_first_logits(){
    if(!enabled("WDS_NVME_EARLY_FIRST_LOGITS"))return;
    auto& f=early_first_logits;
    if(!shared_used||!early_prompt_weight||early_prompt_tokens.size()<2||
       !f.norm_weight||!f.output_weight||f.layer==0||
       early_chain.size()+1!=f.layer||early_chain_rows.size()!=early_chain.size()||
       early_chain_rows.empty()||early_prefix_kv.size()!=f.layer||
       f.spec.qkv.size()!=4){
        // Ingress may have computed a speculative result; the final
        // publication gate must reject the payload as well as the log.
        f.embedding.clear();f.kv.clear();f.logits.clear();f.resident_kv.reset();
        std::fprintf(stderr,"roots early first logits rejected: reason=incomplete_prefix_or_head\n");
        return;
    }
    if(!f.logits.empty())return; // fully visible ingress result; ordinary publication barrier reached
    try{
        auto* weight=f.output_weight;
        if(!weight->buffer||ggml_backend_buffer_is_host(weight->buffer))
            throw std::runtime_error("output not device local");
        auto* dev=ggml_backend_buft_get_device(ggml_backend_buffer_get_type(weight->buffer));
        if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_GPU)
            throw std::runtime_error("output device unavailable");
        const auto begin=std::chrono::steady_clock::now();
        ggml_tensor* ingress_input=nullptr;
        const auto prior=early_resident_kv.find(f.layer-1);
        if(prior!=early_resident_kv.end())ingress_input=prior->second->activation;
        auto* ingress_backend=early_gpu_backend.get();
        if(ingress_backend&&ggml_backend_get_device(ingress_backend)!=dev)ingress_backend=nullptr;
        auto result=roots_compute_layer(f.spec.layer,early_chain_rows.back(),{},early_prompt_tokens.size(),
            started,false,dev,&f.spec.qkv,nullptr,&f,ingress_input,ingress_backend);
        if(ingress_input)
            std::fprintf(stderr,"roots early final activation alias: bytes=%zu backend_reused=%d\n",
                ggml_nbytes(ingress_input),int(ingress_backend!=nullptr));
        if(result.logits.empty()||!wds_early_kv_elements(result.prefix_kv,result.resident_kv)||result.values.empty())
            throw std::runtime_error("incomplete first logits result");
        f.embedding=std::move(result.values);
        f.kv=std::move(result.prefix_kv);
        f.resident_kv=std::move(result.resident_kv);
        f.logits=std::move(result.logits);
        const auto finish=std::chrono::steady_clock::now();
        std::fprintf(stderr,"roots early first logits prepared: layer=%zu tokens=%zu vocab=%zu kv_elements=%zu graph_ms=%.3f stage_ms=%.3f ready_ms=%.3f\n",
            f.layer,early_prompt_tokens.size(),f.logits.size(),wds_early_kv_elements(f.kv,f.resident_kv),result.end_ms-result.start_ms,
            std::chrono::duration<double,std::milli>(finish-begin).count(),
            std::chrono::duration<double,std::milli>(finish-started).count());
    }catch(const std::exception& ex){
        f.embedding.clear();f.kv.clear();f.logits.clear();f.resident_kv.reset();
        std::fprintf(stderr,"roots early first logits rejected: reason=%s\n",ex.what());
    }
}
void wds_rootsmap_host_scope::publish_early_prompt(const ggml_tensor* weight){
    if(!weight||weight!=early_prompt_weight||early_prompt_tokens.empty()||
       early_prompt_rows.size()!=early_prompt_tokens.size()*static_cast<size_t>(weight->ne[0]))return;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    if(enabled("WDS_NVME_EARLY_QKV_REUSE"))
        std::fprintf(stderr,"roots early QKV published: tokens=%zu weights=%zu elements=%zu\n",
            early_prompt_tokens.size(),early_qkv_weights.size(),early_qkv_rows.size());
    if(enabled("WDS_NVME_EARLY_PREFIX_REUSE"))
        std::fprintf(stderr,"roots early prefix published: tokens=%zu layers=%zu kv_layers=%zu chain_specs=%zu\n",
            early_prompt_tokens.size(),early_layer_rows.empty()?size_t(0):early_chain_rows.size()+1,
            early_prefix_kv.size(),early_chain.size());
    r.entries[weight]={std::move(early_prompt_tokens),std::move(early_prompt_rows),std::move(early_qkv_weights),std::move(early_qkv_rows),std::move(early_layer_rows),std::move(early_layer),std::move(early_chain_rows),std::move(early_chain_trace_qkv),std::move(early_chain_trace_attention),std::move(early_chain_trace_rope),std::move(early_chain),std::move(early_prefix_kv),std::move(early_first_logits),std::move(early_resident_kv)};
}
const ggml_tensor* wds_early_layer_find_weight(const int32_t* tokens,size_t n,
        const ggml_tensor* down,const ggml_tensor* wo,const wds_early_layer_spec& actual){
    if(!tokens||!n||n>128||!down||!wo)return nullptr;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    for(const auto& item:r.entries){
        const auto& e=item.second;
        const auto& a=e.layer_spec;
        if(a.weights.size()<5||a.weights[4]!=down||a.weights[0]!=wo||
           e.layer_rows.size()!=n*size_t(item.first->ne[0])||e.tokens.size()!=n||
           a.head_dim!=actual.head_dim||a.heads!=actual.heads||a.kv_heads!=actual.kv_heads||
           a.ctx_orig!=actual.ctx_orig||a.eps!=actual.eps||a.base!=actual.base||
           a.scale!=actual.scale||a.ext_factor!=actual.ext_factor||a.attn_factor!=actual.attn_factor||
           a.beta_fast!=actual.beta_fast||a.beta_slow!=actual.beta_slow||
           a.kq_scale!=actual.kq_scale||a.temp_scale!=actual.temp_scale||
           a.temp_offset!=actual.temp_offset||a.temp_length!=actual.temp_length||a.temp_pow!=actual.temp_pow||
           !std::equal(e.tokens.begin(),e.tokens.end(),tokens))continue;
        return item.first;
    }
    return nullptr;
}
bool wds_early_chain_trace_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,
        std::vector<float>* qkv,std::vector<float>* attention,std::vector<float>* rope){
    if(!weight||!tokens||!n||n>128)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end()||it->second.tokens.size()!=n||it->second.chain_rows.empty()||
       it->second.trace_qkv.empty()||it->second.trace_attention.empty()||
       !std::equal(it->second.tokens.begin(),it->second.tokens.end(),tokens))return false;
    if(qkv)*qkv=it->second.trace_qkv;
    if(attention)*attention=it->second.trace_attention;
    if(rope)*rope=it->second.trace_rope;
    return true;
}
bool wds_early_prefix_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,size_t il,
        const wds_early_chain_spec& actual,std::vector<float>* rows,std::vector<float>* kv,wds_early_kv_ptr* resident){
    const auto reject=[&](const char* why){
        std::fprintf(stderr,"roots early prefix lookup: layer=%zu selected=0 reason=%s\n",il,why);
        return false;
    };
    if(!weight||!tokens||!n||n>128)return reject("invalid_input");
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end())return reject("registry_miss");
    const auto& e=it->second;
    if(e.tokens.size()!=n||!std::equal(e.tokens.begin(),e.tokens.end(),tokens))return reject("tokens");
    if(il>=e.prefix_kv.size())return reject("kv_prefix_end");
    if(il&&(il>e.chain_rows.size()||il>e.chain_specs.size()))return reject("activation_prefix_end");
    const auto& a=il?e.chain_specs[il-1].layer:e.layer_spec;
    const auto& q=il?e.chain_specs[il-1].qkv:e.qkv_weights;
    const auto& b=actual.layer;
    const auto& x=il?e.chain_rows[il-1]:e.layer_rows;
    const auto& k=e.prefix_kv[il];
    const auto ri=e.resident_kv.find(il);
    const wds_early_kv_ptr device=ri==e.resident_kv.end()?nullptr:ri->second;
    if(q!=actual.qkv)return reject("qkv_identity");
    if(a.weights!=b.weights)return reject("layer_weight_identity");
    if(a.qwen2_biases!=b.qwen2_biases){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=qkv_bias_mode cached=%d live=%d\n",
            il,int(a.qwen2_biases),int(b.qwen2_biases));
        return reject("qkv_bias_mode");
    }
    if(a.head_dim!=b.head_dim){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=head_dim cached=%.9g live=%.9g\n",il,double(a.head_dim),double(b.head_dim));
        return reject("head_dim");
    }
    if(a.heads!=b.heads){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=heads cached=%.9g live=%.9g\n",il,double(a.heads),double(b.heads));
        return reject("heads");
    }
    if(a.kv_heads!=b.kv_heads){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=kv_heads cached=%.9g live=%.9g\n",il,double(a.kv_heads),double(b.kv_heads));
        return reject("kv_heads");
    }
    if(a.ctx_orig!=b.ctx_orig){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=ctx_orig cached=%.9g live=%.9g\n",il,double(a.ctx_orig),double(b.ctx_orig));
        return reject("ctx_orig");
    }
    if(a.eps!=b.eps){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=eps cached=%.9g live=%.9g\n",il,double(a.eps),double(b.eps));
        return reject("eps");
    }
    if(a.base!=b.base){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=base cached=%.9g live=%.9g\n",il,double(a.base),double(b.base));
        return reject("base");
    }
    if(a.scale!=b.scale){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=scale cached=%.9g live=%.9g\n",il,double(a.scale),double(b.scale));
        return reject("scale");
    }
    if(a.ext_factor!=b.ext_factor){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=ext_factor cached=%.9g live=%.9g\n",il,double(a.ext_factor),double(b.ext_factor));
        return reject("ext_factor");
    }
    if(a.attn_factor!=b.attn_factor){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=attn_factor cached=%.9g live=%.9g\n",il,double(a.attn_factor),double(b.attn_factor));
        return reject("attn_factor");
    }
    if(a.beta_fast!=b.beta_fast){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=beta_fast cached=%.9g live=%.9g\n",il,double(a.beta_fast),double(b.beta_fast));
        return reject("beta_fast");
    }
    if(a.beta_slow!=b.beta_slow){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=beta_slow cached=%.9g live=%.9g\n",il,double(a.beta_slow),double(b.beta_slow));
        return reject("beta_slow");
    }
    if(a.kq_scale!=b.kq_scale){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=kq_scale cached=%.9g live=%.9g\n",il,double(a.kq_scale),double(b.kq_scale));
        return reject("kq_scale");
    }
    if(a.temp_scale!=b.temp_scale){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=temp_scale cached=%.9g live=%.9g\n",il,double(a.temp_scale),double(b.temp_scale));
        return reject("temp_scale");
    }
    if(a.temp_offset!=b.temp_offset){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=temp_offset cached=%.9g live=%.9g\n",il,double(a.temp_offset),double(b.temp_offset));
        return reject("temp_offset");
    }
    if(a.temp_length!=b.temp_length){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=temp_length cached=%.9g live=%.9g\n",il,double(a.temp_length),double(b.temp_length));
        return reject("temp_length");
    }
    if(a.temp_pow!=b.temp_pow){
        std::fprintf(stderr,"roots early prefix parameter: layer=%zu field=temp_pow cached=%.9g live=%.9g\n",il,double(a.temp_pow),double(b.temp_pow));
        return reject("temp_pow");
    }
    if(wds_early_activation_elements(x,device)!=n*size_t(weight->ne[0]))return reject("activation_shape");
    if(wds_early_kv_elements(k,device)!=2*n*size_t(b.head_dim)*size_t(b.kv_heads))return reject("kv_shape");
    if(rows){
        *rows=x;
        if(!resident)wds_early_activation_materialize(*rows,device);
    }
    if(resident)*resident=device;
    if(kv){
        *kv=k;
        if(device&&!resident){
            kv->resize(wds_early_kv_elements(k,device));
            ggml_backend_tensor_get(device->k,kv->data(),0,ggml_nbytes(device->k));
            ggml_backend_tensor_get(device->v,kv->data()+ggml_nbytes(device->k)/sizeof(float),0,ggml_nbytes(device->v));
        }
    }
    std::fprintf(stderr,"roots early prefix lookup: layer=%zu selected=1 reason=accepted\n",il);
    return true;
}
bool wds_early_first_logits_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,size_t il,
        const wds_early_chain_spec& actual,const ggml_tensor* norm,const ggml_tensor* output,wds_early_logits_result* result){
    if(!weight||!tokens||!result||!norm||!output)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end())return false;
    const auto& e=it->second;
    const auto& f=e.first_logits;
    const auto& a=f.spec.layer;
    const auto& b=actual.layer;
    if(e.tokens.size()!=n||!std::equal(e.tokens.begin(),e.tokens.end(),tokens)||
       f.layer!=il||e.prefix_kv.size()!=il||f.norm_weight!=norm||f.output_weight!=output||
       f.spec.qkv!=actual.qkv||a.weights!=b.weights||
       a.qwen2_biases!=b.qwen2_biases||
       a.head_dim!=b.head_dim||a.heads!=b.heads||a.kv_heads!=b.kv_heads||a.ctx_orig!=b.ctx_orig||
       a.eps!=b.eps||a.base!=b.base||a.scale!=b.scale||a.ext_factor!=b.ext_factor||
       a.attn_factor!=b.attn_factor||a.beta_fast!=b.beta_fast||a.beta_slow!=b.beta_slow||
       a.kq_scale!=b.kq_scale||a.temp_scale!=b.temp_scale||a.temp_offset!=b.temp_offset||
       a.temp_length!=b.temp_length||a.temp_pow!=b.temp_pow||
       f.embedding.size()!=size_t(weight->ne[0])||f.logits.size()!=size_t(output->ne[1])||
       wds_early_kv_elements(f.kv,f.resident_kv)!=2*n*size_t(b.head_dim)*size_t(b.kv_heads))return false;
    *result=f;
    return true;
}
void wds_early_first_logits_compare(const ggml_tensor* weight,const int32_t* tokens,size_t n,ggml_tensor* actual){
    if(!weight||!tokens||!actual||actual->type!=GGML_TYPE_F32||!actual->buffer||!ggml_is_contiguous(actual))return;
    std::vector<float> expected;
    {
        auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
        const auto it=r.entries.find(weight);
        if(it==r.entries.end()||it->second.tokens.size()!=n||
           !std::equal(it->second.tokens.begin(),it->second.tokens.end(),tokens))return;
        expected=it->second.first_logits.logits;
    }
    if(expected.empty()||ggml_nbytes(actual)!=expected.size()*sizeof(float))return;
    std::vector<float> live(expected.size());
    ggml_backend_tensor_get(actual,live.data(),0,ggml_nbytes(actual));
    size_t exact=0,nonfinite=0;
    double max_abs=0;
    for(size_t i=0;i<live.size();++i){
        if(!std::isfinite(live[i])||!std::isfinite(expected[i])){++nonfinite;continue;}
        exact+=live[i]==expected[i];
        max_abs=std::max(max_abs,std::abs(double(live[i])-expected[i]));
    }
    const auto top=[](const std::vector<float>& v){return size_t(std::max_element(v.begin(),v.end())-v.begin());};
    std::fprintf(stderr,"roots early first logits compare: vocab=%zu exact=%zu nonfinite=%zu max_abs=%.9g early_top=%zu live_top=%zu\n",
        live.size(),exact,nonfinite,max_abs,top(expected),top(live));
}
bool wds_early_chain_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,size_t layer,std::vector<float>* rows){
    if(!weight||!tokens||!n||n>128||!layer)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end()||it->second.tokens.size()!=n||layer>it->second.chain_rows.size()||
       !std::equal(it->second.tokens.begin(),it->second.tokens.end(),tokens))return false;
    const auto& x=it->second.chain_rows[layer-1];
    const auto ri=it->second.resident_kv.find(layer);
    const wds_early_kv_ptr device=ri==it->second.resident_kv.end()?nullptr:ri->second;
    if(wds_early_activation_elements(x,device)!=n*size_t(weight->ne[0]))return false;
    if(rows){*rows=x;wds_early_activation_materialize(*rows,device);}
    return true;
}
bool wds_early_layer_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,std::vector<float>* rows){
    if(!weight||!tokens||!n||n>128)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end()||it->second.tokens.size()!=n||
       it->second.layer_rows.empty()||it->second.layer_rows.size()!=n*size_t(weight->ne[0])||
       !std::equal(it->second.tokens.begin(),it->second.tokens.end(),tokens))return false;
    if(rows)*rows=it->second.layer_rows;
    return true;
}
bool wds_early_prompt_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,std::vector<float>* rows){
    if(!weight||!tokens||!n||n>128)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end()||it->second.tokens.size()!=n||
       !std::equal(it->second.tokens.begin(),it->second.tokens.end(),tokens))return false;
    if(rows)*rows=it->second.rows;
    return true;
}
const ggml_tensor* wds_early_qkv_find_weight(const int32_t* tokens,size_t n,
        const ggml_tensor* norm,const ggml_tensor* q,const ggml_tensor* k,const ggml_tensor* v){
    if(!tokens||!n||n>128||!norm||!q||!k||!v)return nullptr;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    for(const auto& item:r.entries){
        const auto& e=item.second;
        if(e.qkv_weights.size()==4&&e.qkv_weights[0]==norm&&e.qkv_weights[1]==q&&
           e.qkv_weights[2]==k&&e.qkv_weights[3]==v&&!e.qkv_rows.empty()&&
           e.tokens.size()==n&&e.qkv_rows.size()==n*size_t(q->ne[1]+k->ne[1]+v->ne[1])&&
           std::equal(e.tokens.begin(),e.tokens.end(),tokens))return item.first;
    }
    return nullptr;
}
bool wds_early_qkv_lookup(const ggml_tensor* weight,const int32_t* tokens,size_t n,
        const ggml_tensor* norm,const ggml_tensor* q,const ggml_tensor* k,const ggml_tensor* v,std::vector<float>* rows){
    if(!weight||!tokens||!n||n>128||!norm||!q||!k||!v)return false;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    const auto it=r.entries.find(weight);
    if(it==r.entries.end())return false;
    const auto& e=it->second;
    if(e.tokens.size()!=n||!std::equal(e.tokens.begin(),e.tokens.end(),tokens)||
       e.qkv_weights.size()!=4||e.qkv_weights[0]!=norm||e.qkv_weights[1]!=q||
       e.qkv_weights[2]!=k||e.qkv_weights[3]!=v||e.qkv_rows.empty()||
       e.qkv_rows.size()!=n*size_t(q->ne[1]+k->ne[1]+v->ne[1]))return false;
    if(rows)*rows=e.qkv_rows;
    return true;
}
void wds_early_prompt_forget(const ggml_tensor* weight) noexcept {
    if(!weight)return;
    auto& r=prompt_registry();std::lock_guard<std::mutex> lock(r.mutex);
    r.entries.erase(weight);
}
bool wds_rootsmap_host_load_or_join(const llama_file & original,const std::vector<wds_rootsmap_host_range> & ranges){
    auto * scope=roots_host_scope;
    if(scope && scope->original==&original){
        // Only skip copies when all requested destinations were prepared.
        const bool loaded=scope->join();
        if(loaded && std::all_of(ranges.begin(),ranges.end(),[&](const auto & r){
            return std::any_of(scope->plan.begin(),scope->plan.end(),[&](const auto & p){
                return p.tensor==r.tensor && p.offset==r.offset;
            });
        }))return true;
    }
    return wds_rootsmap_host_load(original,ranges);
}

// Scheduler input placement is explicit so F32 K/V never pass through
// CPU merely because they are graph inputs. Ordinary cache set_rows
// still performs the same F16 conversion and slot installation.
size_t wds_early_kv_elements(const std::vector<float>& host,const wds_early_kv_ptr& device){
    return device?size_t(ggml_nelements(device->k)+ggml_nelements(device->v)):host.size();
}
void wds_early_kv_place(ggml_backend_sched_t sched,const wds_early_kv_ptr& device,ggml_tensor* k,ggml_tensor* v){
    if(!device||!sched)return;
    const auto buft=ggml_backend_buffer_get_type(device->buffer.get());
    for(int i=0;i<ggml_backend_sched_get_n_backends(sched);++i){
        auto* be=ggml_backend_sched_get_backend(sched,i);
        if(ggml_backend_get_default_buffer_type(be)==buft){
            ggml_backend_sched_set_tensor_backend(sched,k,be);
            ggml_backend_sched_set_tensor_backend(sched,v,be);
            return;
        }
    }
}
void wds_early_kv_install(size_t layer,const std::vector<float>& host,const wds_early_kv_ptr& device,ggml_tensor* k,ggml_tensor* v){
    const size_t bytes=ggml_nbytes(k)+ggml_nbytes(v);
    if(!device){
        if(host.size()*sizeof(float)!=bytes)throw std::runtime_error("early host KV size");
        ggml_backend_tensor_set(k,host.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,host.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
        return;
    }
    if(!k->buffer||!v->buffer||!roots_same_activation_layout(device->k,k)||!roots_same_activation_layout(device->v,v))
        throw std::runtime_error("early resident KV layout");
    const auto bt=ggml_backend_buffer_get_type(device->buffer.get());
    const bool local=!ggml_backend_buffer_is_host(k->buffer)&&!ggml_backend_buffer_is_host(v->buffer)&&
        ggml_backend_buffer_get_type(k->buffer)==bt&&ggml_backend_buffer_get_type(v->buffer)==bt;
    // Same Vulkan buffer type invokes the native device copy. A different
    // destination is legal but is measured as a nonqualified fallback.
    ggml_backend_tensor_copy(device->k,k);
    ggml_backend_tensor_copy(device->v,v);
    std::fprintf(stderr,"roots early KV resident installed: layer=%zu bytes=%zu device=%d\n",layer,bytes,int(local));
}

size_t wds_early_activation_elements(const std::vector<float>& host,const wds_early_kv_ptr& device){
    return device&&device->activation?size_t(ggml_nelements(device->activation)):host.size();
}
void wds_early_activation_materialize(std::vector<float>& host,const wds_early_kv_ptr& device){
    if(!host.empty()||!device||!device->activation)return;
    host.resize(size_t(ggml_nelements(device->activation)));
    ggml_backend_tensor_get(device->activation,host.data(),0,ggml_nbytes(device->activation));
    for(float value:host)if(!std::isfinite(value))
        throw std::runtime_error("early activation fallback nonfinite");
    std::fprintf(stderr,"roots early activation materialized: bytes=%zu\n",ggml_nbytes(device->activation));
}
