#ifdef _WIN32
#include "roots-native/memory-fabric/vulkan-host-ingress.h"
#include "roots-native/memory-fabric/striped-native-map.h"
#include "roots-native/memory-fabric/publication-gate.h"
#include "wds-vulkan-gpu-abi.h"
#include <map>
#include <condition_variable>
#include <future>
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
// GPU-only range identity. No CPU mapping or fake host pointer is returned.
static bool wds_vk_gpu_local_info(ggml_backend_buffer_t owner,const ggml_tensor * t,size_t * value) {
    if(!owner||!value||!ggml_backend_buffer_is_vk(owner))return false;
    auto *ctx=static_cast<ggml_backend_vk_buffer_context *>(owner->context);
    if(!ctx||!ctx->wds_owned_allocation||!ctx->dev_buffer)return false;
    const auto &buf=ctx->dev_buffer;
    if(!buf->device||buf->device->uma||!buf->buffer||!buf->device_memory||buf->ptr||
        !(buf->memory_property_flags&vk::MemoryPropertyFlagBits::eDeviceLocal)||
        (buf->memory_property_flags&vk::MemoryPropertyFlagBits::eHostVisible))return false;
    const size_t capacity=ggml_backend_buffer_get_size(owner);
    if(capacity>buf->size)return false;
    if(!t){*value=capacity;return true;}
    if(t->buffer!=owner||!t->data||t->view_src||t->view_offs||!ggml_is_contiguous(t))return false;
    const size_t offset=vk_tensor_offset(t);
    if(offset>capacity||ggml_nbytes(t)>capacity-offset)return false;
    *value=offset;return true;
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
// Only the sector allocator calls this function. Do not change sharing
// for ordinary GGML buffers or compute scratch.
static ggml_backend_buffer_t wds_vk_gpu_allocate(ggml_backend_buffer_type_t buft,size_t size) {
    if (!buft || !size) return nullptr;
    struct scope {
        bool prior=wds_concurrent_weight_scope;
        scope(){wds_concurrent_weight_scope=true;}
        ~scope(){wds_concurrent_weight_scope=prior;}
    } guard;
    return ggml_backend_buft_alloc_buffer(buft,size);
}
// 0 = unsupported before transfer; 1 = complete and visible to compute;
// -1 = fatal, never allow inference or a partial fallback after submission.
// Exclusive standalone model loading only (no live inference on this device).
// The logical device owns at most one cached ring. No strong reference
// back to vk_device_struct: the queue handle has a weak device reference.
// Reset before the device destroys its queue handles or VkDevice.
struct wds_vk_ingress_cache {
    size_t chunk,depth,budget;
    std::unique_ptr<roots::memory::vulkan_host_ingress> ring;
};
// Prepare only staging resources, not model allocations or contents.
static int wds_vk_gpu_prepare_ingress(ggml_backend_dev_t device,size_t chunk,size_t depth,size_t budget) {
    if(!device)return 0;
    try{
        auto* ctx=static_cast<ggml_backend_vk_device_context*>(device->context);
        if(!ctx)return 0;
        auto dev=ggml_vk_get_device(ctx->device);
        std::lock_guard<std::recursive_mutex> lock(dev->mutex);
        if(dev->uma||!dev->transfer_queue||!dev->compute_queue)return 0;
        if(dev->wds_gpu_ingress_cache){
            auto old=std::static_pointer_cast<wds_vk_ingress_cache>(dev->wds_gpu_ingress_cache);
            // Do not evict an existing context: ordinary ingress owns that decision.
            return old->chunk==chunk&&old->depth==depth&&old->budget==budget?2:0;
        }
        auto& transfer=*dev->transfer_queue;
        auto submit=[handle=transfer.handle,device=vk_device_ref(dev)](VkCommandBuffer cmd,VkFence fence){
            auto owner=device.lock();
            if(!owner)throw std::runtime_error("ingress device expired");
            std::lock_guard<std::recursive_mutex> guard(owner->mutex);
            vk::CommandBuffer command(cmd);vk::SubmitInfo info{};
            info.commandBufferCount=1;info.pCommandBuffers=&command;
            handle->submit(info,vk::Fence(fence));
        };
        auto context=std::make_shared<wds_vk_ingress_cache>();
        context->chunk=chunk;context->depth=depth;context->budget=budget;
        context->ring=std::make_unique<roots::memory::vulkan_host_ingress>(static_cast<VkPhysicalDevice>(dev->physical_device),
            static_cast<VkDevice>(dev->device),static_cast<VkQueue>(transfer.handle->queue),
            transfer.queue_family_index,chunk,depth,budget,false,true,submit);
        dev->wds_gpu_ingress_cache=std::move(context);
        return 1;
    }catch(...){return 0;}
}
static int wds_vk_gpu_cache_trim(ggml_backend_dev_t device) {
    if(!device)return 0;
    auto* ctx=static_cast<ggml_backend_vk_device_context*>(device->context);
    if(!ctx)return 0;
    try{
        auto dev=ggml_vk_get_device(ctx->device);
        std::lock_guard<std::recursive_mutex> lock(dev->mutex);
        if(!dev->wds_gpu_ingress_cache)return 0;
        dev->wds_gpu_ingress_cache.reset();
        std::fprintf(stderr,"WDS Vulkan GPU ingress cache: trimmed=1\n");std::fflush(stderr);
        return 1;
    }catch(...){return -1;}
}
static int wds_vk_gpu_publish_impl(void * file,size_t alignment,const wds_vk_gpu_range * ranges,size_t count,
                              size_t chunk,size_t depth,size_t budget,wds_vk_gpu_stats * stats,bool prewarm,
                              const wds_vk_host_range * hosts=nullptr,size_t host_count=0,
                              const uint64_t * gpu_priorities=nullptr,wds_vk_mixed_stats * mixed=nullptr,
                              wds_vk_range_visible visible=nullptr,void* visible_context=nullptr) {
    using namespace roots::memory;
    if(!stats||!ranges||!count||count>8192||!alignment||!chunk||chunk%alignment||(!prewarm&&!file))return 0;
    *stats={};
    if(host_count&&(!hosts||!mixed||!gpu_priorities||prewarm||host_count>8192))return 0;
    if(mixed)*mixed={};
    vk_device dev;
    std::vector<vk_buffer> retained;
    std::vector<vulkan_host_ingress::native_range> plan;
    try {
        for(size_t j=0;j<count;++j){
            const auto& r=ranges[j];auto owner=static_cast<ggml_backend_buffer_t>(r.owner);
            // Only observed mixed RootsMap ingress can publish a short
            // buffered EOF edge. The map validates actual source bounds;
            // ordinary native/direct ingress remains sector aligned.
            const auto* tail_flag=std::getenv("WDS_NVME_STARTUP_INGRESS_LOGITS");
            const auto* map_path=_wgetenv(L"WDS_NVME_ROOTSMAP");
            const bool buffered_tail=!prewarm&&host_count&&visible&&tail_flag&&std::strcmp(tail_flag,"1")==0&&
                map_path&&*map_path&&r.bytes<alignment&&r.buffer_offset%alignment==0;
            if(!owner||!ggml_backend_buffer_is_vk(owner)||!r.bytes||r.bytes%4||r.buffer_offset%4||
                r.file_offset%alignment||(r.bytes%alignment&&!buffered_tail)||
                r.buffer_offset>ggml_backend_buffer_get_size(owner)||r.bytes>ggml_backend_buffer_get_size(owner)-r.buffer_offset||
                (prewarm?ggml_backend_buffer_get_usage(owner)!=GGML_BACKEND_BUFFER_USAGE_ANY:
                         ggml_backend_buffer_get_usage(owner)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS))return 0;
            auto *ctx=static_cast<ggml_backend_vk_buffer_context *>(owner->context);
            if(!ctx||!ctx->wds_owned_allocation||!ctx->dev_buffer)return 0;
            auto buf=ctx->dev_buffer;
            size_t local_capacity=0;
            const char *local_mode=std::getenv("WDS_NVME_DEVICE_LOCAL");
            const bool local=!prewarm&&local_mode&&std::strcmp(local_mode,"1")==0&&wds_vk_gpu_local_info(owner,nullptr,&local_capacity);
            if(!buf->device||!buf->buffer||(!buf->ptr&&!local)||r.buffer_offset>buf->size||r.bytes>buf->size-r.buffer_offset)return 0;
            if(!dev)dev=buf->device;
            if(dev!=buf->device||dev->uma||!dev->transfer_queue||!dev->compute_queue)return 0;
            if(dev->transfer_queue->queue_family_index!=dev->compute_queue->queue_family_index&&!buf->wds_concurrent_weight)return 0;
            retained.push_back(buf);plan.push_back({r.file_offset,static_cast<VkBuffer>(buf->buffer),r.buffer_offset,r.bytes,nullptr,gpu_priorities?gpu_priorities[j]:0,j});
        }
        // No concurrent writes to overlapping physical ranges. The planner
        // normally unions shared sector envelopes before reaching this hook.
        auto sorted=plan;
        std::sort(sorted.begin(),sorted.end(),[](const auto& a,const auto& b){
            return a.buffer==b.buffer?a.buffer_offset<b.buffer_offset:std::less<VkBuffer>{}(a.buffer,b.buffer);
        });
        for(size_t j=1;j<sorted.size();++j)if(sorted[j-1].buffer==sorted[j].buffer&&
            sorted[j].buffer_offset-sorted[j-1].buffer_offset<sorted[j-1].length)return 0;
        if(host_count){
            std::vector<std::pair<uintptr_t,uintptr_t>> spans;
            spans.reserve(host_count);
            for(size_t j=0;j<host_count;++j){
                const auto& h=hosts[j];const auto ptr=reinterpret_cast<uintptr_t>(h.destination);
                if(!ptr||!h.bytes||h.bytes>UINTPTR_MAX-ptr||h.bytes>UINT64_MAX-h.file_offset)return 0;
                spans.emplace_back(ptr,ptr+h.bytes);
                plan.push_back({h.file_offset,VK_NULL_HANDLE,0,h.bytes,static_cast<unsigned char*>(h.destination),h.priority,count+j});
            }
            std::sort(spans.begin(),spans.end());
            for(size_t j=1;j<spans.size();++j)if(spans[j].first<spans[j-1].second)return 0;
            std::stable_sort(plan.begin(),plan.end(),[](const auto& a,const auto& b){
                return a.priority!=b.priority?a.priority<b.priority:a.file_offset<b.file_offset;
            });
        }
    }catch(...){return 0;}
    std::unique_lock<std::recursive_mutex> lock(dev->mutex);
    auto& transfer=*dev->transfer_queue;auto& compute=*dev->compute_queue;
    // The ingress cache is device-owned. Do not create a strong cycle
    // from the cached submit closure back to the device.
    auto submit=[handle=transfer.handle,device=vk_device_ref(dev)](VkCommandBuffer cmd,VkFence fence){
        auto owner=device.lock();
        if(!owner)throw std::runtime_error("ingress device expired");
        std::lock_guard<std::recursive_mutex> submit_lock(owner->mutex);
        vk::CommandBuffer command(cmd);vk::SubmitInfo info{};
        info.commandBufferCount=1;info.pCommandBuffers=&command;
        handle->submit(info,vk::Fence(fence));
    };
    const auto setup_start=std::chrono::steady_clock::now();
    const char* cache_env=std::getenv("WDS_NVME_GPU_PUBLICATION_CACHE");
    const bool cache_enabled=cache_env&&std::strcmp(cache_env,"1")==0;
    if(prewarm&&!cache_enabled)return 0;
    bool cache_hit=false;
    std::shared_ptr<wds_vk_ingress_cache> context;
    try{
        if(!cache_enabled)dev->wds_gpu_ingress_cache.reset();
        if(cache_enabled&&dev->wds_gpu_ingress_cache){
            context=std::static_pointer_cast<wds_vk_ingress_cache>(dev->wds_gpu_ingress_cache);
            if(context->chunk==chunk&&context->depth==depth&&context->budget==budget)cache_hit=true;
            else{context.reset();dev->wds_gpu_ingress_cache.reset();}
        }
        if(!context){
            context=std::make_shared<wds_vk_ingress_cache>();
            context->chunk=chunk;context->depth=depth;context->budget=budget;
            context->ring=std::make_unique<vulkan_host_ingress>(static_cast<VkPhysicalDevice>(dev->physical_device),
                static_cast<VkDevice>(dev->device),static_cast<VkQueue>(transfer.handle->queue),
                transfer.queue_family_index,chunk,depth,budget,false,true,submit);
            if(cache_enabled)dev->wds_gpu_ingress_cache=context;
        }
    }catch(const std::exception& e){
        std::fprintf(stderr,"WDS Vulkan GPU ingress unsupported: %s\n",e.what());return 0;
    }catch(...){return 0;}
    bool independent_active=false;
    const auto drain_independent=[&](){
        if(independent_active&&visible){
            lock.unlock();
            visible(visible_context,SIZE_MAX);
            lock.lock();
            independent_active=false;
        }
    };
    vk::Semaphore semaphore{};vk::Fence fence{};
    auto cleanup=[&](){if(fence)dev->device.destroyFence(fence);if(semaphore)dev->device.destroySemaphore(semaphore);};
    try{
        semaphore=dev->device.createSemaphore(vk::SemaphoreCreateInfo{});
        fence=dev->device.createFence(vk::FenceCreateInfo{});
    }catch(...){cleanup();return 0;}
    try{
        const auto start=std::chrono::steady_clock::now();
        const double setup_ms=std::chrono::duration<double,std::milli>(start-setup_start).count();
        const char* prewarm_mode=prewarm?std::getenv("WDS_NVME_PREWARM_MODE"):nullptr;
        const bool device_fill=prewarm_mode&&std::strcmp(prewarm_mode,"fill")==0;
        if(prewarm_mode&&std::strcmp(prewarm_mode,"copy")!=0&&!device_fill)
            throw std::invalid_argument("WDS_NVME_PREWARM_MODE must be copy or fill");
        std::vector<bool> host_domains;
        if(host_count)for(const auto& range:plan)host_domains.push_back(range.host_dest!=nullptr);
        publication_gate dependencies(std::move(host_domains));
        // Opt-in qualification of range-level compute visibility. Keep the
        // default single final handoff for throughput; this probe deliberately
        // waits for individual acquire fences. No graph runs under this lock.
        const char* early_env=std::getenv("WDS_NVME_EARLY_RANGE_ACQUIRE");
        const bool early_acquire=host_count&&early_env&&std::strcmp(early_env,"1")==0;
        const char* async_env=std::getenv("WDS_NVME_EARLY_ASYNC_ACQUIRE");
        const bool async_requested=async_env&&std::strcmp(async_env,"1")==0;
        auto handoff=[&](bool independent_wait=false){
            std::unique_lock<std::recursive_mutex> handoff_lock(dev->mutex);
            const VkFence native_fence=static_cast<VkFence>(fence);
            if(vkResetFences(static_cast<VkDevice>(dev->device),1,&native_fence)!=VK_SUCCESS)
                throw std::runtime_error("compute queue handoff reset failed");
            vk::SubmitInfo signal{};signal.signalSemaphoreCount=1;signal.pSignalSemaphores=&semaphore;
            transfer.handle->submit(signal,{});
            vk::PipelineStageFlags stage=vk::PipelineStageFlagBits::eAllCommands;
            vk::SubmitInfo acquire{};acquire.waitSemaphoreCount=1;acquire.pWaitSemaphores=&semaphore;acquire.pWaitDstStageMask=&stage;
            compute.handle->submit(acquire,fence);
            // This fence and binary semaphore are private to the publication
            // worker. Only queue submission requires the device mutex; the
            // worker may wait while the storage and graph owners submit.
            if(independent_wait)handoff_lock.unlock();
            if(vkWaitForFences(static_cast<VkDevice>(dev->device),1,&native_fence,VK_TRUE,UINT64_MAX)!=VK_SUCCESS)
                throw std::runtime_error("compute queue handoff failed");
        };
        size_t early_count=0,pending_at_first=0;
        double first_compute_ms=0,last_compute_ms=0,early_handoff_ms=0;
        // Rank buckets are range-coverage diagnostics, not tensor/graph
        // readiness: edge writes, aliases and transforms may remain.
        struct rank_progress { size_t total=0,remaining=0; };
        std::map<uint64_t,rank_progress> rank_progress_rows;
        if(early_acquire)for(const auto& r:plan){
            auto& progress=rank_progress_rows[r.priority];++progress.total;++progress.remaining;
        }
        auto publish_retired=[&](size_t id,bool host,bool acquired=false){
            dependencies.retire(id,host);
            if(!host&&early_acquire){
                const auto begin=std::chrono::steady_clock::now();
                if(!acquired)handoff();
                dependencies.acquire(id);
                const auto now=std::chrono::steady_clock::now();
                last_compute_ms=std::chrono::duration<double,std::milli>(now-start).count();
                if(!acquired)early_handoff_ms+=std::chrono::duration<double,std::milli>(now-begin).count();
                if(!early_count){first_compute_ms=last_compute_ms;pending_at_first=dependencies.snapshot().pending;}
                ++early_count;
            }
            if(visible&&(host||early_acquire)&&!visible(visible_context,plan.at(id).publication_id))
                throw std::runtime_error("range visible observer failed");
            if(early_acquire){
                auto& progress=rank_progress_rows.at(plan.at(id).priority);
                if(!progress.remaining)throw std::logic_error("rank publication duplicate");
                if(--progress.remaining==0){
                    const auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                    std::fprintf(stderr,"roots startup rank visible: rank=%llu ranges=%zu pending=%zu elapsed_ms=%.3f graph_ready=0\n",
                        (unsigned long long)plan[id].priority,progress.total,dependencies.snapshot().pending,elapsed);
                }
            }
        };
        range_retired_callback on_retired;
        if(host_count)on_retired=[&](size_t id,bool host){publish_retired(id,host);};
        gpu_ingress_result result(address{});
        if(prewarm)result=context->ring->prewarm_native_ranges(plan,device_fill);
        else{
            const auto* manifest=_wgetenv(L"WDS_NVME_ROOTSMAP");
            const auto* original=_wgetenv(L"WDS_NVME_ROOTSMAP_MODEL");
            if(manifest&&*manifest){
                if(!original||!*original)throw std::invalid_argument("WDS_NVME_ROOTSMAP_MODEL required");
                file_detail::handle identity;
                identity.value=CreateFileW(original,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
                if(identity.value==INVALID_HANDLE_VALUE)throw std::runtime_error("RootsMap original unavailable");
                if(striped::same_windows_file(identity.value,static_cast<HANDLE>(file))){
                    const char* worker_env=std::getenv("WDS_NVME_EARLY_GPU_WORKER");
                    const bool parallel=early_acquire&&visible&&worker_env&&std::strcmp(worker_env,"1")==0;
                    // Ring state is private to this startup; its queue submits
                    // and acquire fences still use the device lock. Release
                    // the outer lock only while the rolling ring owns IO.
                    if(parallel){
                        independent_active=true;
                        std::fprintf(stderr,"roots early GPU worker ingress: independent=1\n");
                        lock.unlock();
                    }
                    try{
                        if(async_requested&&parallel){
                            // Single observer owner: retire events from the ring
                            // are immutable, ordered and bounded by the plan.
                            // The ring never waits for a compute-acquire fence.
                            struct retired_event { size_t id; bool host; };
                            std::vector<retired_event> events;
                            events.reserve(plan.size());
                            std::mutex event_mutex;
                            std::condition_variable event_cv;
                            bool closed=false;
                            size_t consumed=0,peak_backlog=0,batches=0,max_batch=0,acquired_ranges=0;
                            double worker_wait_ms=0;
                            std::future<void> publisher;
                            auto close=[&](){
                                {
                                    std::lock_guard<std::mutex> guard(event_mutex);
                                    closed=true;
                                }
                                event_cv.notify_one();
                            };
                            publisher=std::async(std::launch::async,[&](){
                                size_t cursor=0;
                                for(;;){
                                    // Copy the ready contiguous GPU run (or one
                                    // host event). Never hold the event mutex
                                    // during queue operations or callbacks.
                                    std::vector<retired_event> ready;
                                    {
                                        std::unique_lock<std::mutex> guard(event_mutex);
                                        event_cv.wait(guard,[&]{return closed||cursor<events.size();});
                                        if(cursor==events.size())return;
                                        const bool host=events[cursor].host;
                                        size_t end=cursor+1;
                                        if(!host)while(end<events.size()&&!events[end].host)++end;
                                        ready.assign(events.begin()+cursor,events.begin()+end);
                                        cursor=end;
                                    }
                                    if(!ready.front().host){
                                        const auto begin=std::chrono::steady_clock::now();
                                        // Every range in this batch has retired
                                        // its transfer fence before enqueue.
                                        // A single queue semaphore acquisition
                                        // covers all preceding transfer writes.
                                        handoff(true);
                                        const double ms=std::chrono::duration<double,std::milli>(
                                            std::chrono::steady_clock::now()-begin).count();
                                        worker_wait_ms+=ms;early_handoff_ms+=ms;
                                        ++batches;max_batch=std::max(max_batch,ready.size());
                                        acquired_ranges+=ready.size();
                                    }
                                    for(const auto& e:ready)publish_retired(e.id,e.host,!e.host);
                                    {
                                        std::lock_guard<std::mutex> guard(event_mutex);
                                        consumed=cursor;
                                    }
                                }
                            });
                            try{
                                range_retired_callback enqueue=[&](size_t id,bool host){
                                    {
                                        std::lock_guard<std::mutex> guard(event_mutex);
                                        if(closed||events.size()>=plan.size())
                                            throw std::runtime_error("async acquire event overflow");
                                        events.push_back({id,host});
                                        peak_backlog=std::max(peak_backlog,events.size()-consumed);
                                    }
                                    event_cv.notify_one();
                                };
                                result=striped::publish_map(*context->ring,std::filesystem::path(manifest),static_cast<HANDLE>(file),plan,chunk,enqueue);
                            }catch(...){
                                close();
                                try{publisher.get();}catch(...){}
                                throw;
                            }
                            const auto drain_start=std::chrono::steady_clock::now();
                            close();
                            publisher.get();
                            const double drain_ms=std::chrono::duration<double,std::milli>(
                                std::chrono::steady_clock::now()-drain_start).count();
                            if(consumed!=plan.size()||acquired_ranges!=count)
                                throw std::runtime_error("async acquire publication incomplete");
                            std::fprintf(stderr,"roots async range acquire: events=%zu acquired=%zu batches=%zu max_batch=%zu peak_backlog=%zu worker_wait_ms=%.3f drain_ms=%.3f\n",
                                consumed,acquired_ranges,batches,max_batch,peak_backlog,worker_wait_ms,drain_ms);
                        }else{
                            result=striped::publish_map(*context->ring,std::filesystem::path(manifest),static_cast<HANDLE>(file),plan,chunk,on_retired);
                        }
                    }catch(...){
                        if(parallel)lock.lock();
                        throw;
                    }
                    if(parallel)lock.lock();
                    std::fprintf(stderr,"WDS Vulkan RootsMap ingress: bytes=%llu unbuffered=%llu buffered=%llu submissions=%llu rolling_ms=%.3f%c",
                        (unsigned long long)result.gpu_bytes,(unsigned long long)(result.unbuffered-result.host_unbuffered),
                        (unsigned long long)(result.buffered-result.host_buffered),(unsigned long long)result.gpu_submissions,result.ingress_ms,10);
                }else {
                    if(host_count)throw std::runtime_error("shared RootsMap original mismatch");
                    result=context->ring->load_native_ranges(static_cast<HANDLE>(file),alignment,plan);
                }
            }else {
                if(host_count)throw std::runtime_error("shared RootsMap manifest required");
                result=context->ring->load_native_ranges(static_cast<HANDLE>(file),alignment,plan);
            }
        }
        if(prewarm){
            const auto sample=device_fill?std::min<size_t>(64*1024,(static_cast<size_t>(plan.front().length)/depth)&~size_t(3))*depth:0;
            std::fprintf(stderr,"WDS Vulkan GPU prewarm mode: mode=%s filled_bytes=%llu host_copy_bytes=%llu\n",
                device_fill?"fill":"copy",(unsigned long long)(device_fill?result.gpu_bytes:0),
                (unsigned long long)(device_fill?sample:result.gpu_bytes));
        }
        // All source slot fences have completed. Signal on the transfer
        // queue, acquire visibility on compute, wait before publishing.
        // Concurrent sharing handles ownership; this semaphore handles
        // memory availability/visibility between queues.
        const auto handoff_start=std::chrono::steady_clock::now();
        handoff();
        if(host_count){
            const auto before=dependencies.snapshot();
            if(before.pending || before.visible!=host_count+early_count ||
                early_count>count || before.retired!=count-early_count ||
                (early_acquire&&early_count!=count))
                throw std::runtime_error("mixed publication dependency retirement mismatch");
            if(!early_acquire)for(size_t i=0;i<plan.size();++i)if(!plan[i].host_dest){
                dependencies.acquire(i);
                if(visible&&!visible(visible_context,plan[i].publication_id))
                    throw std::runtime_error("range visible observer failed");
            }
            const auto after=dependencies.snapshot();
            if(after.visible!=plan.size() || after.pending || after.retired)
                throw std::runtime_error("mixed publication dependency acquire mismatch");
            std::fprintf(stderr,"roots range dependencies: host_visible=%zu gpu_retired=%zu compute_visible=%zu early_graph=0\n",
                host_count,count,after.visible);
            if(early_acquire)std::fprintf(stderr,"roots early range acquire: acquired=%zu pending_at_first=%zu first_compute_ms=%.3f last_compute_ms=%.3f handoff_ms=%.3f early_graph=0\n",
                early_count,pending_at_first,first_compute_ms,last_compute_ms,early_handoff_ms);
            uint64_t expected=0;for(size_t j=0;j<host_count;++j)expected+=hosts[j].bytes;
            if(result.host_bytes!=expected||result.published_ranges!=plan.size())
                throw std::runtime_error("shared RootsMap publication incomplete");
            mixed->host_bytes=result.host_bytes;mixed->host_unbuffered=result.host_unbuffered;
            mixed->host_buffered=result.host_buffered;mixed->host_requests=result.host_requests;
            mixed->ranges_published=result.published_ranges;
            std::fprintf(stderr,"roots shared storage: host_bytes=%llu gpu_bytes=%llu ranges=%llu requests=%llu staging_bytes=%llu elapsed_ms=%.3f\n",
                (unsigned long long)result.host_bytes,(unsigned long long)result.gpu_bytes,
                (unsigned long long)result.published_ranges,(unsigned long long)result.requests,
                (unsigned long long)result.staging_capacity,result.ingress_ms);
            std::fprintf(stderr,"roots shared readiness timing: first_host_range_ms=%.3f last_host_range_ms=%.3f last_gpu_transfer_range_ms=%.3f compute_acquired=1\n",
                result.first_host_range_ms,result.last_host_range_ms,result.last_gpu_range_ms);
            std::fprintf(stderr,"WDS Vulkan RootsMap host: bytes=%llu unbuffered=%llu buffered=%llu requests=%llu elapsed_ms=%.3f\n",
                (unsigned long long)result.host_bytes,(unsigned long long)result.host_unbuffered,
                (unsigned long long)result.host_buffered,(unsigned long long)result.host_requests,result.ingress_ms);
        }
        stats->completed=result.gpu_bytes;stats->requests=result.requests-result.host_requests;stats->submissions=result.gpu_submissions;
        stats->peak_pending=result.peak_pending;stats->capacity=static_cast<size_t>(result.staging_capacity);
        stats->ingress_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        stats->peak_pending_bytes=result.peak_io_bytes;
        const auto families=dev->physical_device.getQueueFamilyProperties();
        const auto family=transfer.queue_family_index;
        const auto flags=family<families.size()?static_cast<VkQueueFlags>(families[family].queueFlags):0;
        std::fprintf(stderr,"WDS Vulkan GPU %s detail: transfer_family=%u compute_family=%u queue_flags=0x%x dedicated_transfer=%d cache_enabled=%d cache_hit=%d setup_ms=%.3f rolling_ms=%.3f handoff_ms=%.3f storage_submit_ms=%.3f storage_wait_ms=%.3f gpu_submit_ms=%.3f gpu_fence_wait_ms=%.3f peak_io_bytes=%zu peak_gpu_pending=%zu peak_slots_busy=%zu fence_timeouts=%llu\n",
            prewarm?"prewarm":"ingress",family,compute.queue_family_index,unsigned(flags),int((flags&VK_QUEUE_TRANSFER_BIT)&&!(flags&(VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT))),int(cache_enabled),int(cache_hit),setup_ms,result.ingress_ms,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-handoff_start).count(),result.submit_ms,result.wait_ms,result.gpu_submit_ms,result.gpu_fence_wait_ms,
            result.peak_io_bytes,result.peak_gpu_pending,result.peak_slots_busy,(unsigned long long)result.fence_timeouts);
        if(!prewarm)std::fprintf(stderr,"WDS Vulkan GPU ingress timestamps: enabled=%d samples=%llu copy_sum_ms=%.3f copy_max_ms=%.3f first_retired_copy_ms=%.3f submit_to_retire_sum_ms=%.3f submit_to_retire_max_ms=%.3f\n",
            int(result.gpu_timestamp_enabled),(unsigned long long)result.gpu_timestamp_samples,result.gpu_copy_sum_ms,
            result.gpu_copy_max_ms,result.gpu_first_copy_ms,result.gpu_submit_to_retire_sum_ms,result.gpu_submit_to_retire_max_ms);
        std::fflush(stderr);cleanup();return 1;
    }catch(const std::exception& e){
        drain_independent();
        (void)vkDeviceWaitIdle(static_cast<VkDevice>(dev->device));cleanup();dev->wds_gpu_ingress_cache.reset();
        std::fprintf(stderr,"WDS Vulkan GPU ingress fatal: %s\n",e.what());return -1;
    }catch(...){drain_independent();(void)vkDeviceWaitIdle(static_cast<VkDevice>(dev->device));cleanup();dev->wds_gpu_ingress_cache.reset();return -1;}
}
static int wds_vk_gpu_publish(void * file,size_t alignment,const wds_vk_gpu_range * ranges,size_t count,
                              size_t chunk,size_t depth,size_t budget,wds_vk_gpu_stats * stats) {
    return wds_vk_gpu_publish_impl(file,alignment,ranges,count,chunk,depth,budget,stats,false);
}
static int wds_vk_gpu_publish_mixed(void * file,size_t alignment,const wds_vk_gpu_range * ranges,size_t count,
                              size_t chunk,size_t depth,size_t budget,wds_vk_gpu_stats * stats,
                              const wds_vk_host_range * hosts,size_t host_count,const uint64_t * gpu_priorities,wds_vk_mixed_stats * mixed) {
    if(!host_count)return 0;
    return wds_vk_gpu_publish_impl(file,alignment,ranges,count,chunk,depth,budget,stats,false,hosts,host_count,gpu_priorities,mixed);
}
static int wds_vk_gpu_publish_mixed_observed(void * file,size_t alignment,const wds_vk_gpu_range * ranges,size_t count,
                              size_t chunk,size_t depth,size_t budget,wds_vk_gpu_stats * stats,
                              const wds_vk_host_range * hosts,size_t host_count,const uint64_t * gpu_priorities,wds_vk_mixed_stats * mixed,
                              wds_vk_range_visible visible,void* visible_context) {
    if(!host_count||!visible)return 0;
    return wds_vk_gpu_publish_impl(file,alignment,ranges,count,chunk,depth,budget,stats,false,hosts,host_count,gpu_priorities,mixed,visible,visible_context);
}
static int wds_vk_gpu_prewarm(void *,size_t alignment,const wds_vk_gpu_range * ranges,size_t count,
                              size_t chunk,size_t depth,size_t budget,wds_vk_gpu_stats * stats) {
    return wds_vk_gpu_publish_impl(nullptr,alignment,ranges,count,chunk,depth,budget,stats,true);
}
// Native lookahead for graph-owned disjoint destinations.
static bool wds_vk_inference_prefetch_eligible(ggml_backend_t backend, ggml_backend_t source,
                                      const ggml_tensor * src, ggml_tensor * dst) {
    if (!backend || !source || !src || !dst || !src->buffer || !dst->buffer ||
        !src->data || !dst->data || src->view_src || dst->view_src ||
        strcmp(ggml_backend_buffer_name(src->buffer), "Vulkan_Host") != 0 ||
        dst->buffer->buft != ggml_backend_vk_get_default_buffer_type(backend) ||
        ggml_nbytes(src) != ggml_nbytes(dst) || ggml_nbytes(src) <= 128*1024) return false;
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device->async_use_transfer_queue || ctx->device->serialize_submissions ||
        !ctx->compute_ctx.expired()) return false;
    vk_buffer pinned = nullptr;
    size_t offset = 0;
    ggml_vk_host_get(ctx->device, src->data, pinned, offset);
    auto * dc = static_cast<ggml_backend_vk_buffer_context *>(dst->buffer->context);
    if (!pinned || !dc || !dc->dev_buffer || offset > pinned->size ||
        ggml_nbytes(src) > pinned->size-offset) return false;
    if (ctx->device->compute_queue->queue_family_index != ctx->device->transfer_queue->queue_family_index &&
        (!pinned->roots_lookahead_concurrent || !dc->dev_buffer->roots_lookahead_concurrent)) return false;
    return true;
}
// Group only disjoint graph-owned copies. The caller keeps allocations
// and source tensors alive and fences before consumption. Prefix result
// allows the scheduler to fall back for every unaccepted tensor.
static size_t wds_vk_inference_prefetch_group(ggml_backend_t backend, ggml_backend_t * sources,
        const ggml_tensor * const * src, ggml_tensor * const * dst, size_t count) {
    if (!backend || !sources || !src || !dst || !count || count>64) return 0;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->transfer_ctx.expired()) return 0;
    size_t accepted=0;
    for (;accepted<count;++accepted) {
        if (!wds_vk_inference_prefetch_eligible(backend,sources[accepted],src[accepted],dst[accepted])) break;
        if (!ggml_backend_vk_cpy_tensor_async(sources[accepted],backend,src[accepted],dst[accepted])) break;
    }
    if (!accepted) return 0;
    // Submit the command buffer containing the whole accepted prefix once.
    if (!ggml_vk_submit_transfer_ctx(ctx)) {
        ggml_backend_vk_synchronize(backend);
        return 0;
    }
    ctx->submit_pending=true;
    return accepted;
}
static bool wds_vk_inference_prefetch(ggml_backend_t backend, ggml_backend_t source,
                                      const ggml_tensor * src, ggml_tensor * dst) {
    return wds_vk_inference_prefetch_group(backend,&source,&src,&dst,1)==1;
}
// Dedicated slot DMA has its own monotonic timeline. Ordinary graph
// transfers continue to use the upstream transfer semaphore. The caller
// owns the persistent destinations and retires their previous consumers.
static size_t wds_vk_slot_dma_issue_v2(ggml_backend_t backend,ggml_backend_t * sources,
        const ggml_tensor * const * src,ggml_tensor * const * dst,size_t count,const uint64_t * retire,uint64_t * ticket) {
    if (ticket) *ticket=0;
    if (!backend || !sources || !src || !dst || !ticket || !count || count>64 || vk_perf_logger_enabled) return 0;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->compute_ctx.expired() || !ctx->transfer_ctx.expired()) return 0;
    struct region {vk_buffer from,to;size_t from_offset,to_offset,bytes;};
    std::vector<region> regions;
    for (size_t i=0;i<count;++i) {
        if (!wds_vk_inference_prefetch_eligible(backend,sources[i],src[i],dst[i])) break;
        size_t offset=0,capacity=0;
        vk_buffer pinned=nullptr;
        if (!wds_vk_gpu_local_info(dst[i]->buffer,nullptr,&capacity)) break;
        ggml_vk_host_get(ctx->device,src[i]->data,pinned,offset);
        auto * dc=static_cast<ggml_backend_vk_buffer_context *>(dst[i]->buffer->context);
        const auto to_offset=vk_tensor_offset(dst[i]);
        const auto bytes=ggml_nbytes(src[i]);
        if (!pinned || !dc || !dc->dev_buffer || !bytes ||
            offset%4 || to_offset%4 || bytes%4 || offset>pinned->size || bytes>pinned->size-offset ||
            to_offset>capacity || bytes>capacity-to_offset) break;
        regions.push_back({pinned,dc->dev_buffer,offset,to_offset,bytes});
    }
    if (regions.empty()) return 0;
    uint64_t retirement=0;
    if (retire) for (size_t i=0;i<regions.size();++i) retirement=std::max(retirement,retire[i]);
    if (retirement && (!ctx->roots_slot_retired.s || retirement>ctx->roots_slot_retired.value)) return 0;
    if (!ctx->roots_slot_dma.s) {
        vk::SemaphoreTypeCreateInfo type{vk::SemaphoreType::eTimeline,0};
        vk::SemaphoreCreateInfo ci{};ci.setPNext(&type);
        ctx->roots_slot_dma={ctx->device->device.createSemaphore(ci),0};
    }
    auto cpy=ggml_vk_create_context(ctx,ctx->transfer_cmd_pool);
    ggml_vk_ctx_begin(ctx->device,cpy);
    // All retirement signals were submitted on compute before this batch.
    // Wait on the device, not on the scheduling CPU.
    if (retirement) cpy->s->wait_semaphores.push_back({ctx->roots_slot_retired.s,retirement});
    uint64_t profile_bytes=0;for(const auto & r:regions)profile_bytes+=r.bytes;
    roots_vk_profile_begin(ctx,cpy,true,profile_bytes);
    for (auto & r:regions)
        ggml_vk_buffer_copy_async(cpy,r.to,r.to_offset,r.from,r.from_offset,r.bytes);
    roots_vk_profile_end(ctx,cpy);
    ggml_vk_ctx_end(cpy);
    // No host staging or deferred memcpy: sources are already pinned.
    GGML_ASSERT(cpy->in_memcpys.empty() && cpy->out_memcpys.empty());
    ctx->roots_slot_dma.value++;
    cpy->seqs.back().back().signal_semaphores.push_back(ctx->roots_slot_dma);
    ggml_vk_submit(cpy,{});
    ctx->submit_pending=true;
    *ticket=ctx->roots_slot_dma.value;
    return regions.size();
}
static size_t wds_vk_slot_dma_issue(ggml_backend_t backend,ggml_backend_t * sources,
        const ggml_tensor * const * src,ggml_tensor * const * dst,size_t count,uint64_t * ticket) {
    return wds_vk_slot_dma_issue_v2(backend,sources,src,dst,count,nullptr,ticket);
}
// One compute-queue signal per consumer split, shared by all its slots.
// No VkEvent object is needed in the new path. A CPU fallback can still
// wait on this timeline when a subsequent direct DMA submission rejects.
static uint64_t wds_vk_slot_retire(ggml_backend_t backend) {
    if (!backend || vk_perf_logger_enabled) return 0;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device->async_use_transfer_queue || ctx->device->serialize_submissions) return 0;
    if (!ctx->roots_slot_retired.s) {
        vk::SemaphoreTypeCreateInfo type{vk::SemaphoreType::eTimeline,0};
        vk::SemaphoreCreateInfo ci{};ci.setPNext(&type);
        ctx->roots_slot_retired={ctx->device->device.createSemaphore(ci),0};
    }
    if(ctx->roots_graph_retirement_ticket){
        const auto ticket=ctx->roots_graph_retirement_ticket;
        ctx->roots_graph_retirement_ticket=0;
        return ticket;
    }
    ggml_vk_submit_transfer_ctx(ctx);
    auto compute=ggml_vk_get_compute_ctx(ctx);
    ctx->roots_slot_retired.value++;
    compute->s->signal_semaphores.push_back(ctx->roots_slot_retired);
    ggml_vk_ctx_end(compute);
    ggml_vk_submit(compute,{});
    ctx->submit_pending=true;
    ctx->compute_ctx.reset();
    return ctx->roots_slot_retired.value;
}
static bool wds_vk_slot_retire_wait(ggml_backend_t backend,uint64_t ticket) {
    if (!backend || !ticket) return false;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->roots_slot_retired.s || ticket>ctx->roots_slot_retired.value) return false;
    auto sem=ctx->roots_slot_retired.s;
    vk::SemaphoreWaitInfo info{vk::SemaphoreWaitFlags{},sem,ticket};
    VK_CHECK(ctx->device->device.waitSemaphores(info,UINT64_MAX),"slot retirement fallback",ctx->device);
    return true;
}
static bool wds_vk_slot_dma_consume(ggml_backend_t backend,uint64_t ticket) {
    if (!backend || !ticket) return false;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->roots_slot_dma.s || ticket>ctx->roots_slot_dma.value) return false;
    ctx->roots_slot_requested=std::max(ctx->roots_slot_requested,ticket);
    return true;
}
// Return actual driver-budget headroom for non-host-visible local heaps.
// Never substitute total installed VRAM when the extension is unavailable.
static bool wds_vk_local_headroom(ggml_backend_t backend,size_t * free_bytes){
    if(!backend||!free_bytes)return false;
    auto * ctx=static_cast<ggml_backend_vk_context *>(backend->context);
    if(!ctx||!ctx->device||ctx->device->uma)return false;
    const auto physical=ctx->device->physical_device;
    const auto exts=physical.enumerateDeviceExtensionProperties();
    if(std::none_of(exts.begin(),exts.end(),[](const auto & e){return std::strcmp(e.extensionName.data(),VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)==0;}))return false;
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    vk::PhysicalDeviceMemoryProperties2 props{};props.pNext=&budget;physical.getMemoryProperties2(&props);
    size_t available=0;
    for(uint32_t i=0;i<props.memoryProperties.memoryTypeCount;++i){
        const auto & type=props.memoryProperties.memoryTypes[i];
        if(!(type.propertyFlags&vk::MemoryPropertyFlagBits::eDeviceLocal) ||
           (type.propertyFlags&vk::MemoryPropertyFlagBits::eHostVisible))continue;
        const auto heap=type.heapIndex;
        const auto limit=std::min(budget.heapBudget[heap],props.memoryProperties.memoryHeaps[heap].size);
        if(limit>budget.heapUsage[heap])available=std::max(available,size_t(limit-budget.heapUsage[heap]));
    }
    *free_bytes=available;return true;
}
static void * wds_vk_reg_proc(ggml_backend_reg_t reg,const char * name) {
    UNUSED(reg);
    if (name && strcmp(name,"wds_vk_local_headroom_v1")==0) return reinterpret_cast<void *>(wds_vk_local_headroom);
    if (name && strcmp(name,"wds_vk_slot_dma_issue_v2")==0) return reinterpret_cast<void *>(wds_vk_slot_dma_issue_v2);
    if (name && strcmp(name,"wds_vk_slot_retire_v1")==0) return reinterpret_cast<void *>(wds_vk_slot_retire);
    if (name && strcmp(name,"wds_vk_slot_retire_wait_v1")==0) return reinterpret_cast<void *>(wds_vk_slot_retire_wait);
    if (name && strcmp(name,"wds_vk_slot_dma_issue_v1")==0) return reinterpret_cast<void *>(wds_vk_slot_dma_issue);
    if (name && strcmp(name,"wds_vk_slot_dma_consume_v1")==0) return reinterpret_cast<void *>(wds_vk_slot_dma_consume);
    if (name && strcmp(name,"wds_vk_inference_prefetch_v1")==0) return reinterpret_cast<void *>(wds_vk_inference_prefetch);
    if (name && strcmp(name,"wds_vk_inference_prefetch_group_v1")==0) return reinterpret_cast<void *>(wds_vk_inference_prefetch_group);
    if (name && strcmp(name,"wds_vk_gpu_local_info_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_local_info);
    if (name && strcmp(name,"wds_vk_gpu_allocate_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_allocate);
    if (name && strcmp(name,"wds_vk_gpu_cache_trim_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_cache_trim);
    if (name && strcmp(name,"wds_vk_gpu_prepare_ingress_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_prepare_ingress);
    if (name && strcmp(name,"wds_vk_gpu_prewarm_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_prewarm);
    if (name && strcmp(name,"wds_vk_gpu_publish_mixed_v2")==0) return reinterpret_cast<void *>(wds_vk_gpu_publish_mixed_observed);
    if (name && strcmp(name,"wds_vk_gpu_publish_mixed_v1")==0) return reinterpret_cast<void *>(wds_vk_gpu_publish_mixed);
    if (name && strcmp(name,"wds_vk_gpu_publish_v2")==0) return reinterpret_cast<void *>(wds_vk_gpu_publish);
    if (name && strcmp(name,"wds_vk_bar_map_v3")==0) return reinterpret_cast<void *>(wds_vk_bar_read);
    if (name && strcmp(name,"wds_vk_bar_buffer_v4")==0) return reinterpret_cast<void *>(wds_vk_bar_buffer);
    if (name && strcmp(name,"wds_vk_bar_pool_reusable_v6")==0) return reinterpret_cast<void *>(wds_vk_bar_pool_reusable);
    if (name && strcmp(name,"wds_vk_bar_pool_status_v7")==0) return reinterpret_cast<void *>(wds_vk_bar_pool_status_v7);
    return nullptr;
}
#endif
