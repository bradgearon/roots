#ifdef _WIN32
// Private load-time callback on an actual Vulkan-owned mapping, never on
// the synthetic tensor pointer used by GGML's Vulkan buffer interface.
using ggml_vk_nvme_reader=bool (*)(void *,void *,size_t,bool);
static bool ggml_vk_nvme_read(ggml_tensor * t,size_t bytes,ggml_vk_nvme_reader read,void * opaque) {
    if (!t || !t->buffer || !t->data || t->view_src || t->view_offs || !read ||
        !ggml_backend_buffer_is_vk(t->buffer) || !ggml_is_contiguous(t) ||
        bytes!=ggml_nbytes(t) ||
        ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(t->buffer->context);
    const auto buf=ctx->dev_buffer;
    if (!ctx->nvme_owned_allocation || !buf || !buf->device || !buf->ptr) return false;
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
static bool ggml_vk_nvme_buffer(ggml_backend_buffer_t buffer,void ** base,size_t * bytes) {
    if (!buffer || !base || !bytes || !ggml_backend_buffer_is_vk(buffer)) return false;
    auto * ctx=static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    const auto buf=ctx->dev_buffer;
    if (!ctx->nvme_owned_allocation || !buf || !buf->device || !buf->ptr) return false;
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
static void * ggml_vk_nvme_get_proc(ggml_backend_reg_t reg,const char * name) {
    UNUSED(reg);
    if (name && strcmp(name,"ggml_vk_nvme_tensor_map")==0) return reinterpret_cast<void *>(ggml_vk_nvme_read);
    if (name && strcmp(name,"ggml_vk_nvme_buffer_map")==0) return reinterpret_cast<void *>(ggml_vk_nvme_buffer);
    return nullptr;
}
#endif
