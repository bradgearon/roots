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
// Additional opt-in gate for transferring ownership of an IDLE model
// buffer to the native pool. The caller has already synchronized and
// destroyed every context using the model. Do not cache shared backing
// resources or imported mappings. This is not a GPU fence by itself.
static bool wds_vk_bar_pool_reusable(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_vk(buffer) ||
        ggml_backend_buffer_get_usage(buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    if (!ctx->wds_owned_allocation || !ctx->dev_buffer || !ctx->dev_buffer->device) return false;
    std::lock_guard<std::recursive_mutex> lock(ctx->dev_buffer->device->mutex);
    const auto & buf=ctx->dev_buffer;
    const auto flags=vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    return buf.use_count()==1 && buf->ptr && (buf->memory_property_flags&flags)==flags &&
        !buf->device->uma && buf->device->properties.deviceType==vk::PhysicalDeviceType::eDiscreteGpu;
}
static void * wds_vk_reg_proc(ggml_backend_reg_t reg,const char * name) {
    UNUSED(reg);
    if (name && strcmp(name,"wds_vk_bar_map_v3")==0) return reinterpret_cast<void *>(wds_vk_bar_read);
    if (name && strcmp(name,"wds_vk_bar_buffer_v4")==0) return reinterpret_cast<void *>(wds_vk_bar_buffer);
    if (name && strcmp(name,"wds_vk_bar_pool_reusable_v6")==0) return reinterpret_cast<void *>(wds_vk_bar_pool_reusable);
    return nullptr;
}
#endif
