#ifdef _WIN32
// Private load-time callback on an actual Vulkan-owned mapping, never on
// the synthetic tensor pointer used by GGML's Vulkan buffer interface.
using wds_vk_bar_reader=bool (*)(void *,void *,size_t,bool);
static bool wds_vk_bar_read(ggml_tensor * t,size_t bytes,wds_vk_bar_reader read,void * opaque) {
    if (!t || !t->buffer || !t->data || t->view_src || t->view_offs || !read ||
        !ggml_backend_buffer_is_vk(t->buffer) || !ggml_is_contiguous(t) ||
        bytes!=ggml_nbytes(t) ||
        ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(t->buffer->context);
    const auto buf=ctx->dev_buffer;
    if (!ctx->wds_owned_allocation || !buf || !buf->device || !buf->ptr) return false;
    const auto kind=buf->device->properties.deviceType;
    if (kind!=vk::PhysicalDeviceType::eDiscreteGpu && kind!=vk::PhysicalDeviceType::eIntegratedGpu) return false;
    const auto flags=vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    if ((buf->memory_property_flags&flags)!=flags) return false;
    const auto offset=vk_tensor_offset(t);
    if (offset>buf->size || bytes>buf->size-offset) return false;
    std::lock_guard<std::recursive_mutex> lock(buf->device->mutex);
    // Private load-time capture. The caller owns the original weight
    // allocation for the whole synchronous load_all_data scope and must
    // drain all IO before any other backend work or source cleanup.
    // Future queue submission publishes host writes; physical DMA remains
    // unqualified. Never use this callback outside exclusive model loading.
    return read(opaque,static_cast<unsigned char *>(buf->ptr)+offset,bytes,buf->device->uma || kind==vk::PhysicalDeviceType::eIntegratedGpu);
}
// Query the actual mapped base for a freshly allocated Vulkan buffer.
// The logical GGML buffer size is a stricter bound than VkDeviceMemory.
static bool wds_vk_bar_buffer(ggml_backend_buffer_t buffer,void ** base,size_t * bytes) {
    if (!buffer || !base || !bytes || !ggml_backend_buffer_is_vk(buffer)) return false;
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    const auto buf=ctx->dev_buffer;
    if (!ctx->wds_owned_allocation || !buf || !buf->device || !buf->ptr) return false;
    const auto kind=buf->device->properties.deviceType;
    if (kind!=vk::PhysicalDeviceType::eDiscreteGpu && kind!=vk::PhysicalDeviceType::eIntegratedGpu) return false;
    const auto flags=vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    if ((buf->memory_property_flags&flags)!=flags) return false;
    std::lock_guard<std::recursive_mutex> lock(buf->device->mutex);
    *base=buf->ptr;
    *bytes=ggml_backend_buffer_get_size(buffer);
    return *bytes<=buf->size;
}
// Versioned retirement/checkout handshake. Only the model's exclusive
// lifecycle owner can transfer its buffer into the pool. Shared backing
// references are NOT permission to overwrite: a retired buffer with
// other references stays quarantined until a later checkout proves
// unique ownership. The caller has already synchronized and destroyed
// every context using the model. This is not a GPU fence by itself.
static const char * wds_vk_bar_pool_status_v7(ggml_backend_buffer_t buffer,size_t * refs) {
    if (refs) *refs=0;
    if (!buffer || !ggml_backend_buffer_is_vk(buffer)) return "not_vulkan_buffer";
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    if (!ctx || !ctx->wds_owned_allocation) return "not_owned_allocation";
    if (!ctx->dev_buffer || !ctx->dev_buffer->device) return "missing_backing";
    std::lock_guard<std::recursive_mutex> lock(ctx->dev_buffer->device->mutex);
    const auto & buf=ctx->dev_buffer;
    const auto n=buf.use_count();
    if (refs) *refs=size_t(n);
    const auto flags=vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    if (!buf->ptr || !buf->buffer || !buf->device_memory ||
        ggml_backend_buffer_get_size(buffer)>buf->size) return "invalid_mapping";
    if ((buf->memory_property_flags&flags)!=flags) return "memory_flags";
    if (buf->device->uma || buf->device->properties.deviceType!=vk::PhysicalDeviceType::eDiscreteGpu)
        return "not_discrete";
    // The tracked model ownership is authoritative. GGML usage is a
    // scheduler hint, not an ownership lock. ANY is safe for explicitly
    // tracked sector allocations; never accept a compute buffer.
    const auto usage=ggml_backend_buffer_get_usage(buffer);
    if (usage!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS && usage!=GGML_BACKEND_BUFFER_USAGE_ANY)
        return "compute_or_other_usage";
    return n==1?"ready":"shared_backing";
}
// Keep the v6 ABI for consumers of older llama.dll builds. Do not make
// the older callback accept quarantined buffers or change its semantics.
static bool wds_vk_bar_pool_reusable(ggml_backend_buffer_t buffer) {
    return buffer && ggml_backend_buffer_get_usage(buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        strcmp(wds_vk_bar_pool_status_v7(buffer,nullptr),"ready")==0;
}
static void * wds_vk_reg_proc(ggml_backend_reg_t reg,const char * name) {
    UNUSED(reg);
    if (name && strcmp(name,"wds_vk_bar_map_v3")==0) return reinterpret_cast<void *>(wds_vk_bar_read);
    if (name && strcmp(name,"wds_vk_bar_buffer_v4")==0) return reinterpret_cast<void *>(wds_vk_bar_buffer);
    if (name && strcmp(name,"wds_vk_bar_pool_reusable_v6")==0) return reinterpret_cast<void *>(wds_vk_bar_pool_reusable);
    if (name && strcmp(name,"wds_vk_bar_pool_status_v7")==0) return reinterpret_cast<void *>(wds_vk_bar_pool_status_v7);
    return nullptr;
}
#endif
