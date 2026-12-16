// Queue-ordered small input snapshots, NOT an asynchronous raw host pointer.
// Included near the Vulkan backend registry, after native context APIs.
static bool roots_vk_queue_input(ggml_backend_t backend,const ggml_tensor* src,ggml_tensor* dst){
    static const bool enabled=roots_vk_math_mode("ROOTS_VK_RAX_ASYNC_INPUT")==1;
    if(!enabled||!src||!dst||!src->buffer||!dst->buffer||!src->data||
       !(src->flags&GGML_TENSOR_FLAG_INPUT)||!ggml_backend_buffer_is_host(src->buffer)||
       dst->buffer->buft!=ggml_backend_vk_get_default_buffer_type(backend)||
       src->type!=dst->type||!ggml_are_same_shape(src,dst)||
       !ggml_is_contiguous(src)||!ggml_is_contiguous(dst)||src->view_src||dst->view_src)return false;
    auto* ctx=static_cast<ggml_backend_vk_context*>(backend->context);
    const size_t size=ggml_nbytes(src);
    // Bound outstanding inline upload storage. Let stock synchronize when
    // necessary, not on each small input. Profiling assumes a fresh context.
    if(!size||size>65536||size%4||reinterpret_cast<uintptr_t>(src->data)%4||
        ctx->device->serialize_submissions||vk_perf_logger_enabled||ctx->device->uma||
        !ctx->transfer_ctx.expired()||
        (ctx->device->async_use_transfer_queue&&
         ctx->transfer_semaphore_last_submitted!=ctx->transfer_semaphore.value)||
        ctx->roots_rax_input_pending>=64||
        ctx->roots_rax_input_pending_bytes+size>256*1024)return false;
    auto* owner=static_cast<ggml_backend_vk_buffer_context*>(dst->buffer->context);
    if(!owner->dev_buffer||owner->dev_buffer->device!=ctx->device)return false;
    const auto offset=vk_tensor_offset(dst)+dst->view_offs;
    if(offset%4||offset>owner->dev_buffer->size||size>owner->dev_buffer->size-offset)return false;
    auto sub=ggml_vk_get_compute_ctx(ctx);
    vk::BufferMemoryBarrier barrier{};
    barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer=owner->dev_buffer->buffer;
    barrier.offset=offset;barrier.size=size;
    barrier.srcAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|
        vk::AccessFlagBits::eTransferRead|vk::AccessFlagBits::eTransferWrite;
    barrier.dstAccessMask=vk::AccessFlagBits::eTransferWrite;
    const auto stages=vk::PipelineStageFlagBits::eComputeShader|vk::PipelineStageFlagBits::eTransfer;
    sub->s->buffer->buf.pipelineBarrier(stages,vk::PipelineStageFlagBits::eTransfer,{}, {}, {barrier}, {});
    // Vulkan consumes pData during vkCmdUpdateBuffer recording; the CPU
    // can immediately reuse the token/position/mask input storage.
    vkCmdUpdateBuffer(static_cast<VkCommandBuffer>(sub->s->buffer->buf),
        static_cast<VkBuffer>(owner->dev_buffer->buffer),offset,size,src->data);
    barrier.srcAccessMask=vk::AccessFlagBits::eTransferWrite;
    barrier.dstAccessMask=vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite|
        vk::AccessFlagBits::eTransferRead|vk::AccessFlagBits::eTransferWrite;
    sub->s->buffer->buf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,stages,{}, {}, {barrier}, {});
    ++ctx->roots_rax_input_pending;
    ctx->roots_rax_input_pending_bytes+=size;
    ++ctx->roots_rax_input_updates;ctx->roots_rax_input_bytes+=size;
    return true;
}
static void* roots_vk_reg_get_proc_address(ggml_backend_reg_t,const char* name){
    return std::strcmp(name,"roots_vk_queue_input")==0?reinterpret_cast<void*>(roots_vk_queue_input):nullptr;
}
