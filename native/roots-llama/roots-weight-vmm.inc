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
static bool roots_weight_map(ggml_backend_cuda_buffer_context* ctx){
    if(ctx->roots_mapped)return true;
    auto p=roots_weight_prop(ctx->device);
    CUmemGenericAllocationHandle handle{};
    if(cuMemCreate(&handle,ctx->roots_reserved,&p,0)!=CUDA_SUCCESS)return false;
    const auto ptr=reinterpret_cast<CUdeviceptr>(ctx->dev_ptr);
    auto status=cuMemMap(ptr,ctx->roots_reserved,0,handle,0);
    CU_CHECK(cuMemRelease(handle));
    if(status!=CUDA_SUCCESS)return false;
    CUmemAccessDesc access{};
    access.location=p.location;access.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if(cuMemSetAccess(ptr,ctx->roots_reserved,&access,1)!=CUDA_SUCCESS){
        CU_CHECK(cuMemUnmap(ptr,ctx->roots_reserved));return false;
    }
    ctx->roots_mapped=true;
    return true;
}
extern "C" ggml_backend_buffer_t roots_cuda_weight_vmm_alloc(ggml_backend_buffer_type_t buft,size_t bytes){
    const size_t reserved=roots_cuda_weight_vmm_size(buft,bytes);
    if(!reserved)return nullptr;
    auto* b=static_cast<ggml_backend_cuda_buffer_type_context*>(buft->context);
    CUdeviceptr address=0;
    if(cuMemAddressReserve(&address,reserved,0,0,0)!=CUDA_SUCCESS)return nullptr;
    auto* ctx=new(std::nothrow) ggml_backend_cuda_buffer_context(b->device,reinterpret_cast<void*>(address));
    if(!ctx){CU_CHECK(cuMemAddressFree(address,reserved));return nullptr;}
    ctx->roots_reserved=reserved;
    if(!roots_weight_map(ctx)){delete ctx;return nullptr;}
    return ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,ctx,bytes);
}
extern "C" bool roots_cuda_weight_vmm_resident(ggml_backend_buffer_t buffer,bool resident){
    if(!buffer||!ggml_backend_buffer_is_cuda(buffer))return false;
    auto* ctx=static_cast<ggml_backend_cuda_buffer_context*>(buffer->context);
    if(!ctx->roots_reserved)return false;
    ggml_cuda_set_device(ctx->device);
    if(ctx->roots_mapped==resident)return true;
    if(resident)return roots_weight_map(ctx);
    // Conservative whole-device barrier before removing physical backing.
    if(cudaDeviceSynchronize()!=cudaSuccess)return false;
    if(cuMemUnmap(reinterpret_cast<CUdeviceptr>(ctx->dev_ptr),ctx->roots_reserved)!=CUDA_SUCCESS)return false;
    ctx->roots_mapped=false;return true;
}
extern "C" size_t roots_cuda_weight_vmm_backed(ggml_backend_buffer_t buffer){
    if(!buffer||!ggml_backend_buffer_is_cuda(buffer))return 0;
    auto* ctx=static_cast<ggml_backend_cuda_buffer_context*>(buffer->context);
    return ctx->roots_mapped?ctx->roots_reserved:0;
}
