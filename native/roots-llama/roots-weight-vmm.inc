// Included at the end of the pinned ggml-cuda.cu translation unit.
#ifndef GGML_USE_VMM
#error "Roots weight VMM requires GGML CUDA driver VMM support"
#endif
static CUmemAllocationProp roots_weight_prop(int device) {
    CUmemAllocationProp p{};
    p.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id=ggml_cuda_get_physical_device(device);
    return p;
}
extern "C" size_t roots_cuda_weight_vmm_size(ggml_backend_buffer_type_t buft,size_t bytes) {
    if(!buft||!bytes||!ggml_backend_buft_is_cuda(buft))return 0;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    ggml_cuda_set_device(b->device);
    if(cudaFree(nullptr)!=cudaSuccess)return 0;
    auto p=roots_weight_prop(b->device);
    int supported=0;size_t gran=0;
    if(cuDeviceGetAttribute(&supported,CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,p.location.id)!=CUDA_SUCCESS||
       !supported||cuMemGetAllocationGranularity(&gran,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM)!=CUDA_SUCCESS||
       !gran||bytes>SIZE_MAX-(gran-1))return 0;
    return ((bytes+gran-1)/gran)*gran;
}
// One owner (live weight catalog), one CUDA primary context. Idle handles
// remain physically charged to the same cap; no cross-context reuse.
struct roots_weight_pool {
    struct idle_entry {size_t bytes;CUmemGenericAllocationHandle handle;};
    int device;
    CUcontext context;
    size_t budget,total=0,mapped=0;
    uint64_t creates=0,reuses=0,releases=0;
    std::vector<idle_entry> idle;
};
static void roots_weight_pool_discard(roots_weight_pool* p,CUmemGenericAllocationHandle handle,size_t bytes){
    CU_CHECK(cuMemRelease(handle));
    p->mapped-=bytes;p->total-=bytes;++p->releases;
}
static bool roots_weight_pool_current(roots_weight_pool* p,int device){
    CUcontext current=nullptr;
    return p&&p->device==device&&cuCtxGetCurrent(&current)==CUDA_SUCCESS&&current==p->context;
}
extern "C" roots_weight_pool* roots_cuda_weight_pool_create(ggml_backend_buffer_type_t buft,size_t cap){
    if(!buft||!cap||!ggml_backend_buft_is_cuda(buft))return nullptr;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    ggml_cuda_set_device(b->device);
    if(cudaFree(nullptr)!=cudaSuccess)return nullptr;
    CUcontext ctx=nullptr;
    if(cuCtxGetCurrent(&ctx)!=CUDA_SUCCESS||!ctx)return nullptr;
    auto* p=new(std::nothrow) roots_weight_pool{};
    if(p){p->device=b->device;p->context=ctx;p->budget=cap;}
    return p;
}
extern "C" void roots_cuda_weight_pool_destroy(roots_weight_pool* p){
    if(!p)return;
    ggml_cuda_set_device(p->device);
    if(!roots_weight_pool_current(p,p->device)||p->mapped)std::abort();
    for(auto& e:p->idle)CU_CHECK(cuMemRelease(e.handle));
    delete p;
}
extern "C" bool roots_cuda_weight_pool_attach(ggml_backend_buffer_t buffer,roots_weight_pool* p){
    if(!buffer||!ggml_backend_buffer_is_cuda(buffer)||!p)return false;
    auto* ctx=static_cast<ggml_backend_cuda_buffer_context*>(buffer->context);
    ggml_cuda_set_device(ctx->device);
    if(!ctx->roots_reserved||ctx->roots_mapped||ctx->roots_pool||
       !roots_weight_pool_current(p,ctx->device)||ctx->roots_reserved>p->budget)return false;
    ctx->roots_pool=p;return true;
}
extern "C" bool roots_cuda_weight_pool_stats(roots_weight_pool* p,uint64_t* out){
    if(!p||!out||p->mapped>p->total||p->total>p->budget)return false;
    out[0]=p->total;out[1]=p->mapped;out[2]=p->creates;out[3]=p->reuses;out[4]=p->releases;
    return true;
}
static bool roots_weight_pool_take(roots_weight_pool* p,size_t bytes,const CUmemAllocationProp& prop,CUmemGenericAllocationHandle& handle){
    if(bytes>p->budget-p->mapped)return false;
    for(size_t i=0;i<p->idle.size();++i)if(p->idle[i].bytes==bytes){
        handle=p->idle[i].handle;p->idle[i]=p->idle.back();p->idle.pop_back();
        p->mapped+=bytes;++p->reuses;return true;
    }
    while(bytes>p->budget-p->total){
        if(p->idle.empty())return false;
        auto e=p->idle.back();p->idle.pop_back();
        CU_CHECK(cuMemRelease(e.handle));p->total-=e.bytes;++p->releases;
    }
    if(cuMemCreate(&handle,bytes,&prop,0)!=CUDA_SUCCESS)return false;
    p->total+=bytes;p->mapped+=bytes;++p->creates;return true;
}
static void roots_weight_pool_put(roots_weight_pool* p,CUmemGenericAllocationHandle handle,size_t bytes){
    // If bookkeeping allocation fails, release rather than leak backing.
    try{p->idle.push_back({bytes,handle});p->mapped-=bytes;}
    catch(...){roots_weight_pool_discard(p,handle,bytes);}
}
static bool roots_weight_map(ggml_backend_cuda_buffer_context* ctx){
    if(ctx->roots_mapped)return true;
    auto p=roots_weight_prop(ctx->device);
    CUmemGenericAllocationHandle handle{};
    auto* pool=ctx->roots_pool;
    if(pool){
        if(!roots_weight_pool_current(pool,ctx->device)||!roots_weight_pool_take(pool,ctx->roots_reserved,p,handle))return false;
    }else if(cuMemCreate(&handle,ctx->roots_reserved,&p,0)!=CUDA_SUCCESS)return false;
    const auto ptr=reinterpret_cast<CUdeviceptr>(ctx->dev_ptr);
    auto status=cuMemMap(ptr,ctx->roots_reserved,0,handle,0);
    if(!pool)CU_CHECK(cuMemRelease(handle));
    if(status!=CUDA_SUCCESS){if(pool)roots_weight_pool_put(pool,handle,ctx->roots_reserved);return false;}
    CUmemAccessDesc access{};
    access.location=p.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if(cuMemSetAccess(ptr,ctx->roots_reserved,&access,1)!=CUDA_SUCCESS){
        CU_CHECK(cuMemUnmap(ptr,ctx->roots_reserved));
        if(pool)roots_weight_pool_put(pool,handle,ctx->roots_reserved);
        return false;
    }
    if(pool)ctx->roots_handle=handle;
    ctx->roots_mapped=true;
    return true;
}
static ggml_backend_buffer_t roots_weight_alloc_impl(ggml_backend_buffer_type_t buft,size_t bytes,roots_weight_pool* pool){
    const size_t reserved=roots_cuda_weight_vmm_size(buft,bytes);
    if(!reserved)return nullptr;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    CUdeviceptr address=0;
    if(cuMemAddressReserve(&address,reserved,0,0,0)!=CUDA_SUCCESS)return nullptr;
    auto* ctx=new(std::nothrow) ggml_backend_cuda_buffer_context(b->device,reinterpret_cast<void*>(address));
    if(!ctx){CU_CHECK(cuMemAddressFree(address,reserved));return nullptr;}
    ctx->roots_reserved=reserved;ctx->roots_pool=pool;
    if(!roots_weight_map(ctx)){delete ctx;return nullptr;}
    return ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,ctx,bytes);
}
extern "C" ggml_backend_buffer_t roots_cuda_weight_vmm_alloc(ggml_backend_buffer_type_t buft,size_t bytes){
    return roots_weight_alloc_impl(buft,bytes,nullptr);
}
extern "C" ggml_backend_buffer_t roots_cuda_weight_vmm_alloc_pooled(ggml_backend_buffer_type_t buft,size_t bytes,roots_weight_pool* pool){
    if(!pool)return nullptr;
    return roots_weight_alloc_impl(buft,bytes,pool);
}
extern "C" bool roots_cuda_weight_vmm_resident(ggml_backend_buffer_t buffer,bool resident){
    if(!buffer||!ggml_backend_buffer_is_cuda(buffer))return false;
    auto* ctx=static_cast<ggml_backend_cuda_buffer_context*>(buffer->context);
    if(!ctx->roots_reserved)return false;
    if(ctx->roots_omitted)return !resident;
    ggml_cuda_set_device(ctx->device);
    if(ctx->roots_mapped==resident)return true;
    if(resident)return roots_weight_map(ctx);
    // Conservative whole-device barrier before removing physical backing.
    if(cudaDeviceSynchronize()!=cudaSuccess)return false;
    if(cuMemUnmap(reinterpret_cast<CUdeviceptr>(ctx->dev_ptr),ctx->roots_reserved)!=CUDA_SUCCESS)return false;
    if(ctx->roots_pool){roots_weight_pool_put(ctx->roots_pool,ctx->roots_handle,ctx->roots_reserved);ctx->roots_handle={};}
    ctx->roots_mapped=false;return true;
}
extern "C" size_t roots_cuda_weight_vmm_backed(ggml_backend_buffer_t buffer){
    if(!buffer||!ggml_backend_buffer_is_cuda(buffer))return 0;
    auto* ctx=static_cast<ggml_backend_cuda_buffer_context*>(buffer->context);
    return ctx->roots_mapped?ctx->roots_reserved:0;
}

// Pinned GGML CUDA context stream. Borrow only while the backend is live;
// caller must never destroy it or use it during capture.
extern "C" CUstream roots_cuda_backend_compute_stream(ggml_backend_t backend){
    if(!backend||!ggml_backend_is_cuda(backend))return nullptr;
    auto* ctx=static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_cuda_set_device(ctx->device);
    // Graph compute returns to stream zero after its internal joins.
    if(ctx->curr_stream_no!=0)return nullptr;
    return reinterpret_cast<CUstream>(ctx->stream());
}

extern "C" ggml_backend_buffer_t roots_cuda_rct_reserve(ggml_backend_buffer_type_t buft,size_t bytes){
    const size_t reserved=roots_cuda_weight_vmm_size(buft,bytes);
    if(!reserved)return nullptr;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    CUdeviceptr address=0;
    if(cuMemAddressReserve(&address,reserved,0,0,0)!=CUDA_SUCCESS)return nullptr;
    auto* ctx=new(std::nothrow) ggml_backend_cuda_buffer_context(b->device,reinterpret_cast<void*>(address));
    if(!ctx){CU_CHECK(cuMemAddressFree(address,reserved));return nullptr;}
    ctx->roots_reserved=reserved;ctx->roots_omitted=true;
    // Intentionally no cuMemCreate, map, access, copy or physical backing.
    return ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,ctx,bytes);
}
