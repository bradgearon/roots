#include "../memory-fabric/vulkan-provider.h"
#include "../memory-fabric/arena-provider.h"
#include "../memory-fabric/segmented-provider.h"
#include "../memory-fabric/vulkan-transfer-queue.h"
#include <limits>
using namespace roots::memory;
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
thread_local char error_text[512]{};
template<class F> int guard(F&& f) noexcept {
    try { f(); error_text[0]=0; return 0; }
    catch(const std::exception& e) {
        std::strncpy(error_text,e.what(),sizeof(error_text)-1);
        error_text[sizeof(error_text)-1]=0; return -1;
    } catch(...) { std::strcpy(error_text,"unknown native error"); return -1; }
}
struct context {
    VkInstance instance=VK_NULL_HANDLE;
    VkPhysicalDevice physical=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    bool has_budget=false, gpu_readback=false;
    std::unique_ptr<fabric> memory;
    std::unordered_map<uint64_t,address> objects;
    ~context() {
        memory.reset();
        if(device) vkDestroyDevice(device,nullptr);
        if(instance) vkDestroyInstance(instance,nullptr);
    }
    void open(uint32_t index,uint64_t budget,uint64_t slab,uint32_t read_chunk=0,uint32_t read_depth=0) {
        VkApplicationInfo app{}; app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
        vk_check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t n=0;vk_check(vkEnumeratePhysicalDevices(instance,&n,nullptr));
        std::vector<VkPhysicalDevice> list(n);
        vk_check(vkEnumeratePhysicalDevices(instance,&n,list.data()));
        if(index>=n) throw std::out_of_range("Vulkan device index");
        physical=list[index];
        VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);
        if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            throw std::runtime_error("VRAM backend requires a discrete GPU");
        uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&qn,nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(physical,&qn,qs.data());
        uint32_t q=select_transfer_family(qs,transfer_queue_policy::automatic);
        if(q==UINT32_MAX) throw std::runtime_error("no transfer-capable queue");
        uint32_t en=0;vk_check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&en,nullptr));
        std::vector<VkExtensionProperties> exts(en);
        vk_check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&en,exts.data()));
        for(const auto& e:exts) if(std::strcmp(e.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)==0) has_budget=true;
        const char* extension=VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex=q;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        if(has_budget){di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&extension;}
        vk_check(vkCreateDevice(physical,&di,nullptr,&device));
        std::shared_ptr<vulkan_readback_context> readback;
        if(read_chunk){
            VkQueue queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,q,0,&queue);
            try{readback=std::make_shared<vulkan_readback_context>(physical,device,queue,q,read_chunk,read_depth);}
            catch(const std::exception&){/* explicit capability flag reports fallback */}
        }
        gpu_readback=bool(readback);
        auto pool=std::make_shared<arena_provider>(std::make_shared<vulkan_provider>(physical,device,readback),slab,budget);
        memory=std::make_unique<fabric>();
        memory->add_device("gpu",std::make_shared<segmented_provider>(pool,slab),budget);
    }
    uint64_t available() const {
        if(!has_budget) return UINT64_MAX;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 props{};
        props.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;props.pNext=&budget;
        vkGetPhysicalDeviceMemoryProperties2(physical,&props);
        uint64_t free=UINT64_MAX;bool found=false;
        const auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(uint32_t i=0;i<props.memoryProperties.memoryTypeCount;++i) {
            const auto& type=props.memoryProperties.memoryTypes[i];
            if((type.propertyFlags&flags)!=flags) continue;
            auto h=type.heapIndex;found=true;
            uint64_t remaining=budget.heapBudget[h]>budget.heapUsage[h]?budget.heapBudget[h]-budget.heapUsage[h]:0;
            free=std::min(free,remaining);
        }
        return found?free:0;
    }
};
}
// All entry points are serialized by the owning managed heap. Never pass a
// GPU mapping to OS networking APIs. No physical DMA claim is made.
API const char* rm_error() noexcept {return error_text;}
API int rm_open(uint32_t index,uint64_t budget,uint64_t slab,context** out) noexcept {
    return guard([&]{*out=nullptr;auto c=std::make_unique<context>();c->open(index,budget,slab);*out=c.release();});
}
API int rm_open_v2(uint32_t index,uint64_t budget,uint64_t slab,uint32_t chunk,uint32_t depth,context** out,int* readback) noexcept {
    return guard([&]{*out=nullptr;*readback=0;auto c=std::make_unique<context>();c->open(index,budget,slab,chunk,depth);*readback=c->gpu_readback?1:0;*out=c.release();});
}
API void rm_close(context* c) noexcept {delete c;}
API int rm_available(context* c,uint64_t* out) noexcept {return guard([&]{*out=c->available();});}
API int rm_alloc(context* c,uint64_t size,uint64_t* out) noexcept {
    return guard([&]{auto a=c->memory->allocate("gpu",size);try{c->objects.emplace(a.registration_id,a);}catch(...){c->memory->release_and_trim(a);throw;}*out=a.registration_id;});
}
API int rm_write(context* c,uint64_t id,uint64_t offset,const void* p,size_t n) noexcept {
    return guard([&]{c->memory->upload(fabric::offset(c->objects.at(id),offset),p,n);});
}
API int rm_read(context* c,uint64_t id,uint64_t offset,void* p,size_t n) noexcept {
    return guard([&]{c->memory->download(fabric::offset(c->objects.at(id),offset),p,n);});
}
API int rm_free(context* c,uint64_t id) noexcept {
    return guard([&]{auto it=c->objects.find(id);if(it==c->objects.end())throw std::out_of_range("GPU handle");
        c->memory->release(it->second);c->objects.erase(it);});
}
API int rm_trim(context* c) noexcept {return guard([&]{c->memory->trim("gpu");});}
