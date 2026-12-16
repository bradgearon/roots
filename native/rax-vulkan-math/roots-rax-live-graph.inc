// Included in the pinned GGML Vulkan translation unit before build_graph.
// All commands use the owner's existing graph/descriptor allocator and
// queue. Never map a model tensor, create a second VkDevice, or wait per op.
static int roots_vk_math_mode(const char* name) {
    const char* v=std::getenv(name);
    return v&&v[0]&&v[1]=='\0'?(v[0]=='1'?1:v[0]=='2'?2:0):0;
}
static bool roots_vk_live_buffer(ggml_backend_vk_context* ctx,const ggml_tensor* t,const ggml_tensor* dst){
    if(!t||!dst||!t->buffer||!dst->buffer||!t->data||t->buffer->buft!=dst->buffer->buft||
       !ggml_backend_buffer_is_vk(t->buffer)||ggml_is_empty(t)||
       ggml_nbytes(t)>ctx->device->properties.limits.maxStorageBufferRange||
       ggml_nbytes(t)%4||get_misalign_bytes(ctx,t)!=0)return false;
    auto* owner=static_cast<ggml_backend_vk_buffer_context*>(t->buffer->context);
    return owner->dev_buffer&&owner->dev_buffer->device==ctx->device;
}
static bool roots_vk_live_overlap(const ggml_tensor* a,const ggml_tensor* b){
    auto* ab=static_cast<ggml_backend_vk_buffer_context*>(a->buffer->context);
    auto* bb=static_cast<ggml_backend_vk_buffer_context*>(b->buffer->context);
    if(ab->dev_buffer!=bb->dev_buffer)return false;
    const auto x=vk_tensor_offset(a)+a->view_offs,y=vk_tensor_offset(b)+b->view_offs;
    return x<=y?y-x<ggml_nbytes(a):x-y<ggml_nbytes(b);
}
static bool roots_vk_live_device(ggml_backend_vk_context* ctx){
#ifdef GGML_VULKAN_CHECK_RESULTS
    return false;
#endif
    return !ctx->device->uma&&ctx->device->subgroup_size==32&&ctx->device->subgroup_basic&&
        ctx->device->subgroup_arithmetic&&ctx->device->properties.limits.maxComputeWorkGroupInvocations>=128&&
        ctx->device->properties.limits.maxComputeWorkGroupSize[0]>=128;
}
#include "roots-rax-live-memo.inc"
static bool roots_vk_live_projection(ggml_backend_vk_context* ctx,vk_context& sub,ggml_tensor* dst){
    static const int mode=roots_vk_math_mode("ROOTS_VK_RAX_PROJECTION");
    if(!mode||!roots_vk_live_device(ctx)||ctx->num_additional_fused_ops)return false;
    auto* w=dst->src[0];auto* x=dst->src[1];
    if(!w||!x||!w->buffer||w->type!=GGML_TYPE_Q6_K||x->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_F32||
       !ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(dst)||
       ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS||
       w->ne[0]<=0||w->ne[0]>65536||w->ne[0]%256||w->ne[1]<=0||w->ne[1]>131072||
       w->ne[2]!=1||w->ne[3]!=1||x->ne[0]!=w->ne[0]||ggml_nelements(x)!=x->ne[0]||
       dst->ne[0]!=w->ne[1]||ggml_nelements(dst)!=dst->ne[0]||
       !roots_vk_live_buffer(ctx,dst,dst)||!roots_vk_live_buffer(ctx,w,dst)||!roots_vk_live_buffer(ctx,x,dst)||
       roots_vk_live_overlap(dst,w)||roots_vk_live_overlap(dst,x))return false;
    // Keep the measured losing small key/value shape on stock unless
    // explicitly sweeping all Q6 geometries in mode 2.
    if(mode==1&&w->ne[1]<1024)return false;
    const uint32_t rows=uint32_t(w->ne[1]),cols=uint32_t(w->ne[0]);
    if((rows+1)/2>ctx->device->properties.limits.maxComputeWorkGroupCount[0])return false;
    if(roots_vk_live_memo(ctx,sub,dst,rows,cols))return true;
    auto& pipe=ctx->device->roots_rax_projection;
    if(!pipe)return false;
    ggml_pipeline_request_descriptor_sets(ctx,pipe,1);
    struct Push{uint32_t type,rows,cols,row0,wb,xb,yb,tokens;};
    ggml_vk_dispatch_pipeline(ctx,sub,pipe,{ggml_vk_tensor_subbuffer(ctx,w,false),
        ggml_vk_tensor_subbuffer(ctx,x,false),ggml_vk_tensor_subbuffer(ctx,dst,false)},
        Push{uint32_t(GGML_TYPE_Q6_K),rows,cols,0,0,0,0,1},{rows,1,1});
    ++ctx->roots_rax_projection_nodes;
    return true;
}
static bool roots_vk_live_scalar(ggml_backend_vk_context* ctx,vk_context& sub,ggml_tensor* dst){
    static const int mode=roots_vk_math_mode("ROOTS_VK_RAX_SCALAR");
    if(!mode||!roots_vk_live_device(ctx)||ctx->num_additional_fused_ops||
        ctx->do_add_rms_partials||ctx->do_add_rms_partials_offset_calculation)return false;
    auto* x=dst->src[0];
    if(!x||x->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_F32||
        !ggml_is_contiguous(x)||!ggml_is_contiguous(dst)||
        x->ne[0]<=0||x->ne[0]>65536||!ggml_are_same_shape(x,dst)||
        !roots_vk_live_buffer(ctx,dst,dst)||!roots_vk_live_buffer(ctx,x,dst)||roots_vk_live_overlap(dst,x))return false;
    const auto rows=ggml_nelements(x)/x->ne[0];
    if(rows<=0||uint64_t(rows)>ctx->device->properties.limits.maxComputeWorkGroupCount[0])return false;
    float eps;std::memcpy(&eps,dst->op_params,4);
    if(!std::isfinite(eps)||eps<0)return false;
    auto& pipe=ctx->device->roots_rax_scalar;
    if(!pipe)return false;
    ggml_pipeline_request_descriptor_sets(ctx,pipe,1);
    struct Push{uint32_t width,rows;float eps;};
    ggml_vk_dispatch_pipeline(ctx,sub,pipe,{ggml_vk_tensor_subbuffer(ctx,x,false),
        ggml_vk_tensor_subbuffer(ctx,dst,false)},Push{uint32_t(x->ne[0]),uint32_t(rows),eps},{uint32_t(rows),1,1});
    ++ctx->roots_rax_scalar_nodes;
    return true;
}
struct roots_vk_mesh_push {
    uint32_t dk,dv,tokens,heads,kh,vh,mh,segments,kfmt,vfmt,krow,vrow,has_sink;
    float scale,softcap;
    uint32_t qhead,khead,vhead,mhead;
};
static_assert(sizeof(roots_vk_mesh_push)==76);
static bool roots_vk_live_mesh(ggml_backend_vk_context* ctx,vk_context& sub,ggml_tensor* dst){
    static const int mode=roots_vk_math_mode("ROOTS_VK_RAX_MESH");
    if(!mode||!roots_vk_live_device(ctx)||ctx->num_additional_fused_ops||
       ctx->device->properties.limits.maxComputeSharedMemorySize<16*1024)return false;
    auto* q=dst->src[0];auto* k=dst->src[1];auto* v=dst->src[2];auto* mask=dst->src[3];auto* sinks=dst->src[4];
    if(!q||!k||!v||!mask||q->type!=GGML_TYPE_F32||k->type!=GGML_TYPE_F16||
       v->type!=GGML_TYPE_F16||mask->type!=GGML_TYPE_F16||dst->type!=GGML_TYPE_F32||
       q->ne[1]!=1||q->ne[3]!=1||k->ne[3]!=1||v->ne[3]!=1||mask->ne[1]!=1||mask->ne[3]!=1||
       q->ne[0]!=k->ne[0]||q->ne[0]<=0||q->ne[0]>512||v->ne[0]<=0||v->ne[0]>512||
       q->ne[0]%2||v->ne[0]%2||k->ne[1]!=v->ne[1]||k->ne[1]!=mask->ne[0]||
       k->ne[1]<=0||k->ne[1]>8192||q->ne[2]<=0||q->ne[2]>256||
       k->ne[2]<=0||k->ne[2]!=v->ne[2]||mask->ne[2]<=0||
       q->ne[2]%k->ne[2]||q->ne[2]%mask->ne[2]||q->ne[2]/k->ne[2]>4||
       q->nb[0]!=4||k->nb[0]!=2||v->nb[0]!=2||mask->nb[0]!=2||
       dst->ne[0]!=v->ne[0]||dst->ne[1]!=q->ne[2]||dst->ne[2]!=1||dst->ne[3]!=1||
       !ggml_is_contiguous(dst))return false;
    // 512-dimensional samples lost to stock cooperative attention.
    // Mode 1 deliberately preserves that stock route; mode 2 sweeps it.
    if(mode==1&&(q->ne[0]>256||v->ne[0]>256))return false;
    if(sinks&&(sinks->type!=GGML_TYPE_F32||ggml_nelements(sinks)!=q->ne[2]||!ggml_is_contiguous(sinks)))return false;
    if(!roots_vk_live_buffer(ctx,dst,dst))return false;
    for(const auto* t:{q,k,v,mask,sinks})if(t&&(!roots_vk_live_buffer(ctx,t,dst)||roots_vk_live_overlap(dst,t)))return false;
    for(auto stride:{q->nb[2],k->nb[1],k->nb[2],v->nb[1],v->nb[2],mask->nb[2]})
        if(stride>UINT32_MAX||stride%4)return false;
    float f[3];std::memcpy(f,dst->op_params,sizeof(f));
    if(!std::isfinite(f[0])||f[1]!=0||!std::isfinite(f[2])||f[2]<0)return false;
    // Sparse masks/index arrays need their own semantic contract.
    for(unsigned i=5;i<GGML_MAX_SRC;++i)if(dst->src[i])return false;
    uint32_t tokens=uint32_t(k->ne[1]),heads=uint32_t(q->ne[2]),kh=uint32_t(k->ne[2]);
    const uint32_t cores=ctx->device->shader_core_count;
    uint32_t target=cores?std::max(32u,std::min(128u,(cores+kh-1)/kh)):32u;
    if(const char* env=std::getenv("ROOTS_VK_RAX_MESH_SEGMENTS")){
        char* end=nullptr;const auto count=std::strtoul(env,&end,10);
        if(end!=env&&!*end&&count>=1&&count<=128)target=uint32_t(count);
    }
    uint32_t segments=std::min({tokens,128u,std::max(target,(tokens+63)/64)});
    if((tokens+segments-1)/segments>64||kh>ctx->device->properties.limits.maxComputeWorkGroupCount[0]||
        segments>ctx->device->properties.limits.maxComputeWorkGroupCount[1]||
        heads>ctx->device->properties.limits.maxComputeWorkGroupCount[0])return false;
    auto& pipe=ctx->device->roots_rax_mesh;
    auto& merge=ctx->device->roots_rax_merge;
    if(!pipe||!merge)return false;
    const size_t scratch=size_t(heads)*segments*(uint32_t(v->ne[0])+2)*4;
    if(scratch>ctx->device->properties.limits.maxStorageBufferRange)return false;
    if(ctx->prealloc_size_split_k<scratch){
        ctx->prealloc_size_split_k=scratch;
        ggml_vk_preallocate_buffers(ctx,sub);
    }
    if(ctx->prealloc_split_k_need_sync)ggml_vk_sync_buffers(ctx,sub);
    auto qb=ggml_vk_tensor_subbuffer(ctx,q,false),kb=ggml_vk_tensor_subbuffer(ctx,k,false),
         vb=ggml_vk_tensor_subbuffer(ctx,v,false),mb=ggml_vk_tensor_subbuffer(ctx,mask,false),
         sb=sinks?ggml_vk_tensor_subbuffer(ctx,sinks,false):qb,ob=ggml_vk_tensor_subbuffer(ctx,dst,false);
    vk_subbuffer partial{ctx->prealloc_split_k,0,scratch};
    roots_vk_mesh_push pc{uint32_t(q->ne[0]),uint32_t(v->ne[0]),tokens,heads,kh,uint32_t(v->ne[2]),
        uint32_t(mask->ne[2]),segments,1,1,uint32_t(k->nb[1]),uint32_t(v->nb[1]),sinks?1u:0u,
        f[0],f[2],uint32_t(q->nb[2]/4),uint32_t(k->nb[2]/4),uint32_t(v->nb[2]/4),uint32_t(mask->nb[2]/2)};
    ggml_pipeline_request_descriptor_sets(ctx,pipe,1);
    ggml_vk_dispatch_pipeline(ctx,sub,pipe,{qb,kb,vb,mb,sb,ob,partial},pc,{kh,segments,1});
    if(segments>1){
        ggml_vk_sync_buffers(ctx,sub);
        ggml_pipeline_request_descriptor_sets(ctx,merge,1);
        ggml_vk_dispatch_pipeline(ctx,sub,merge,{qb,kb,vb,mb,sb,ob,partial},pc,{heads,1,1});
    }
    ctx->prealloc_split_k_need_sync=true;
    ++ctx->roots_rax_mesh_nodes;ctx->roots_rax_mesh_segments+=segments;
    return true;
}
