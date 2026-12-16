#pragma once
// Native RAX Plan on existing Fabric Vulkan allocations. No GGML backend.
// Exclusive queue ownership; all commands retire before the fabric lease ends.
#include "roots/vulkan.hpp"
#include "roots/rax.hpp"
#include "roots-rax-projection-spv.h"
#include "roots-rax-subgroup-spv.h"
#include "roots-rax-gemm-spv.h"
#include <cstdlib>
#include <fstream>
#include "../../../rax-reference/portable-sha256.h"
#include "../../../rax-reference/route-profile.h"
#include <chrono>
#include <iostream>
namespace roots::runtime::dma {
class VulkanDevice {
    VkInstance instance_=VK_NULL_HANDLE;VkDevice device_=VK_NULL_HANDLE;
    VkPhysicalDevice physical_=VK_NULL_HANDLE;VkQueue queue_=VK_NULL_HANDLE;
    uint32_t family_=0,heap_index_=0,api_version_=VK_API_VERSION_1_0;uint64_t heap_=0,range_=0;
    bool memory_budget_=false;
    uint32_t subgroup_size_=0;
    void cleanup()noexcept{if(device_)vkDestroyDevice(device_,nullptr);if(instance_)vkDestroyInstance(instance_,nullptr);}
public:
    VulkanDevice(){
        try{
            VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;
            auto version=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(nullptr,"vkEnumerateInstanceVersion"));
            uint32_t loader=VK_API_VERSION_1_0;
            if(version&&version(&loader)!=VK_SUCCESS)loader=VK_API_VERSION_1_0;
            app.apiVersion=std::min(loader,uint32_t(VK_API_VERSION_1_1));api_version_=app.apiVersion;
            VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
            mem::vk_check(vkCreateInstance(&ci,nullptr,&instance_));
            uint32_t n=0;mem::vk_check(vkEnumeratePhysicalDevices(instance_,&n,nullptr));
            std::vector<VkPhysicalDevice> ds(n);if(n)mem::vk_check(vkEnumeratePhysicalDevices(instance_,&n,ds.data()));
            for(auto p:ds){
                VkPhysicalDeviceMemoryProperties mp{};vkGetPhysicalDeviceMemoryProperties(p,&mp);
                constexpr auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                uint64_t heap=0;uint32_t index=0;
                for(uint32_t i=0;i<mp.memoryTypeCount;++i)if((mp.memoryTypes[i].propertyFlags&flags)==flags){
                    auto h=mp.memoryTypes[i].heapIndex;
                    if(mp.memoryHeaps[h].size>heap){heap=mp.memoryHeaps[h].size;index=h;}
                }
                VkPhysicalDeviceProperties prop{};vkGetPhysicalDeviceProperties(p,&prop);
                if(!heap||heap<=heap_||prop.limits.maxComputeWorkGroupInvocations<64||prop.limits.maxComputeWorkGroupSize[0]<64)continue;
                uint32_t count=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&count,nullptr);
                std::vector<VkQueueFamilyProperties> qs(count);vkGetPhysicalDeviceQueueFamilyProperties(p,&count,qs.data());
                for(uint32_t j=0;j<count;++j)if(qs[j].queueCount&&(qs[j].queueFlags&VK_QUEUE_COMPUTE_BIT)){
                    physical_=p;family_=j;heap_=heap;heap_index_=index;range_=prop.limits.maxStorageBufferRange;break;
                }
            }
            if(!physical_)throw std::runtime_error("no coherent device-local compute Vulkan memory");
            VkPhysicalDeviceProperties physical_props{};vkGetPhysicalDeviceProperties(physical_,&physical_props);
            api_version_=std::min(api_version_,physical_props.apiVersion);
            if(api_version_>=VK_API_VERSION_1_1){
                auto query=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(vkGetInstanceProcAddr(instance_,"vkGetPhysicalDeviceProperties2"));
                if(query){
                    VkPhysicalDeviceSubgroupProperties sub{};sub.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
                    VkPhysicalDeviceProperties2 props{};props.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;props.pNext=&sub;
                    query(physical_,&props);
                    if(sub.subgroupSize&&sub.subgroupSize<=64&&64%sub.subgroupSize==0&&
                       (sub.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)&&
                       (sub.supportedOperations&VK_SUBGROUP_FEATURE_BASIC_BIT)&&
                       (sub.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT))subgroup_size_=sub.subgroupSize;
                }
            }
            const auto* legacy=std::getenv("ROOTS_RAX_VK_SHARED_REDUCTION");
            if(legacy&&std::string_view(legacy)=="1")subgroup_size_=0;
#ifdef VK_EXT_memory_budget
            uint32_t ext_count=0;
            if(api_version_>=VK_API_VERSION_1_1&&vkEnumerateDeviceExtensionProperties(physical_,nullptr,&ext_count,nullptr)==VK_SUCCESS){
                std::vector<VkExtensionProperties> exts(ext_count);
                if(vkEnumerateDeviceExtensionProperties(physical_,nullptr,&ext_count,exts.data())==VK_SUCCESS)
                    for(auto& e:exts)if(std::string_view(e.extensionName)==VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)memory_budget_=true;
            }
#endif
            float priority=1;VkDeviceQueueCreateInfo q{};q.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;q.queueFamilyIndex=family_;q.queueCount=1;q.pQueuePriorities=&priority;
            VkDeviceCreateInfo dc{};dc.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&q;
            mem::vk_check(vkCreateDevice(physical_,&dc,nullptr,&device_));vkGetDeviceQueue(device_,family_,0,&queue_);
        }catch(...){cleanup();throw;}
    }
    ~VulkanDevice(){cleanup();}
    VulkanDevice(const VulkanDevice&)=delete;VulkanDevice& operator=(const VulkanDevice&)=delete;
    auto physical()const{return physical_;}auto device()const{return device_;}auto queue()const{return queue_;}
    uint32_t family()const{return family_;}uint64_t heap_bytes()const{return heap_;}
    uint64_t storage_range()const{return range_;}
    uint32_t subgroup_size()const{return subgroup_size_;}
    uint64_t available_bytes()const{
#ifdef VK_EXT_memory_budget
        if(memory_budget_){
            auto query=reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
                vkGetInstanceProcAddr(instance_,"vkGetPhysicalDeviceMemoryProperties2"));
            if(query){
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
                budget.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
                VkPhysicalDeviceMemoryProperties2 props{};
                props.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;props.pNext=&budget;
                query(physical_,&props);
                if(budget.heapBudget[heap_index_])
                    return std::min<uint64_t>(heap_,budget.heapBudget[heap_index_]>budget.heapUsage[heap_index_]?
                        budget.heapBudget[heap_index_]-budget.heapUsage[heap_index_]:0);
            }
        }
#endif
        return heap_;
    }
    bool memory_budget_supported()const{return memory_budget_;}
    std::shared_ptr<mem::provider> weight_provider()const{
        return std::make_shared<mem::vulkan_provider>(physical_,device_);
    }
    void map(mem::fabric& f,const std::string& endpoint,uint64_t budget)const{
        if(budget>heap_)throw std::length_error("Vulkan budget exceeds reported heap");
        map_vulkan(f,endpoint,physical_,device_,queue_,family_,budget);
    }
};
class RaxVulkanExecutor {
    VkDevice d_;VkQueue q_;VkPhysicalDeviceLimits limits_{};
    uint32_t rows_per_group_=1;
    VkDescriptorSetLayout layout_=VK_NULL_HANDLE;VkPipelineLayout pl_=VK_NULL_HANDLE;std::map<std::pair<uint32_t,uint32_t>,VkPipeline> pipelines_;VkShaderModule shader_=VK_NULL_HANDLE,gemm_shader_=VK_NULL_HANDLE;
    bool gemm_available_=false;
    std::map<std::tuple<uint32_t,uint32_t,uint32_t,uint32_t>,bool> gemm_routes_;
    uint64_t gemm_calls_=0;
    VkPipelineCache native_cache_=VK_NULL_HANDLE;
    std::filesystem::path native_cache_path_;
    bool native_cache_dirty_=false;
    VkDescriptorPool descriptors_=VK_NULL_HANDLE;VkDescriptorSet set_=VK_NULL_HANDLE;
    VkCommandPool pool_=VK_NULL_HANDLE;VkCommandBuffer cmd_=VK_NULL_HANDLE;VkFence fence_=VK_NULL_HANDLE;
    struct Push{uint32_t type,rows,cols,row0,wb,xb,yb,tokens;};
    struct Native{VkDescriptorBufferInfo desc;uint32_t delta;};
    void open_native_cache(const VulkanDevice& device,const VkPhysicalDeviceProperties& props,const std::filesystem::path& default_dir){
        constexpr size_t cap=16*1024*1024;
        std::vector<unsigned char> data;
        const char* enabled=std::getenv("ROOTS_RAX_NATIVE_CACHE");
        if(!enabled||std::string_view(enabled)!="0"){
            try{
                std::filesystem::path dir;
                if(const auto* p=std::getenv("ROOTS_RAX_NATIVE_CACHE_DIR");p&&*p)dir=p;
                else if(const auto* p=std::getenv("ROOTS_RAX_PERSIST_DIR");p&&*p)dir=std::filesystem::path(p)/"native";
                else dir=default_dir;
                if(!dir.empty()){
                    roots::mobile::Sha256 key;
                    key.add(roots_rax_projection_spv,sizeof(roots_rax_projection_spv));
                    key.add(roots_rax_subgroup_spv,sizeof(roots_rax_subgroup_spv));
                    key.add(roots_rax_gemm_spv,sizeof(roots_rax_gemm_spv));
                    key.add(props.pipelineCacheUUID,VK_UUID_SIZE);key.add(&props.driverVersion,sizeof(props.driverVersion));
                    auto subgroup=device.subgroup_size();key.add(&subgroup,sizeof(subgroup));
                    native_cache_path_=dir/(key.finish()+".vkcache");
                    std::ifstream f(native_cache_path_,std::ios::binary);
                    char magic[8]{};uint64_t n=0;std::string digest(64,'0');
                    if(f.read(magic,8)&&std::string_view(magic,8)=="RAXVK001"&&
                       f.read(reinterpret_cast<char*>(&n),8)&&n>=sizeof(VkPipelineCacheHeaderVersionOne)&&n<=cap&&f.read(digest.data(),64)){
                        data.resize(size_t(n));
                        if(!f.read(reinterpret_cast<char*>(data.data()),std::streamsize(n))||f.peek()!=std::char_traits<char>::eof())data.clear();
                        if(!data.empty()){
                            roots::mobile::Sha256 h;h.add(data.data(),data.size());
                            VkPipelineCacheHeaderVersionOne head{};std::memcpy(&head,data.data(),sizeof(head));
                            if(h.finish()!=digest||head.headerSize<sizeof(head)||head.headerSize>data.size()||
                               head.headerVersion!=VK_PIPELINE_CACHE_HEADER_VERSION_ONE||head.vendorID!=props.vendorID||
                               head.deviceID!=props.deviceID||std::memcmp(head.pipelineCacheUUID,props.pipelineCacheUUID,VK_UUID_SIZE))data.clear();
                        }
                    }
                }
            }catch(const std::exception&){data.clear();native_cache_path_.clear();}
        }
        VkPipelineCacheCreateInfo pc{};pc.sType=VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pc.initialDataSize=data.size();pc.pInitialData=data.empty()?nullptr:data.data();
        auto status=vkCreatePipelineCache(d_,&pc,nullptr,&native_cache_);
        if(status!=VK_SUCCESS&&!data.empty()){
            data.clear();pc.initialDataSize=0;pc.pInitialData=nullptr;
            status=vkCreatePipelineCache(d_,&pc,nullptr,&native_cache_);
        }
        if(status!=VK_SUCCESS)native_cache_=VK_NULL_HANDLE;
        if(native_cache_&&!data.empty())std::clog<<"roots_rax_native_executable=disk_hit bytes="<<data.size()<<std::endl;
    }
    void save_native_cache()noexcept{
        if(!native_cache_||!native_cache_dirty_||native_cache_path_.empty())return;
        try{
            size_t n=0;if(vkGetPipelineCacheData(d_,native_cache_,&n,nullptr)!=VK_SUCCESS||
               n<sizeof(VkPipelineCacheHeaderVersionOne)||n>16*1024*1024)return;
            std::vector<unsigned char> data(n);
            if(vkGetPipelineCacheData(d_,native_cache_,&n,data.data())!=VK_SUCCESS||!n)return;
            data.resize(n);roots::mobile::Sha256 hash;hash.add(data.data(),data.size());auto digest=hash.finish();
            std::error_code ec;std::filesystem::create_directories(native_cache_path_.parent_path(),ec);if(ec)return;
            auto tmp=native_cache_path_;
            tmp+=".tmp-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+"-"+std::to_string(reinterpret_cast<uintptr_t>(this));
            std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
            const uint64_t size=data.size();f.write("RAXVK001",8);f.write(reinterpret_cast<const char*>(&size),8);
            f.write(digest.data(),64);f.write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size()));f.close();
            if(!f){std::filesystem::remove(tmp,ec);return;}
            std::filesystem::rename(tmp,native_cache_path_,ec);
            if(ec)std::filesystem::remove(tmp,ec);
            else std::clog<<"roots_rax_native_executable=saved bytes="<<data.size()<<std::endl;
        }catch(...){}
    }
    void cleanup()noexcept{
        if(fence_)vkDestroyFence(d_,fence_,nullptr);if(pool_)vkDestroyCommandPool(d_,pool_,nullptr);
        for(auto& [_,p]:pipelines_)vkDestroyPipeline(d_,p,nullptr);if(shader_)vkDestroyShaderModule(d_,shader_,nullptr);
        if(gemm_shader_)vkDestroyShaderModule(d_,gemm_shader_,nullptr);
        if(pl_)vkDestroyPipelineLayout(d_,pl_,nullptr);
        if(descriptors_)vkDestroyDescriptorPool(d_,descriptors_,nullptr);if(layout_)vkDestroyDescriptorSetLayout(d_,layout_,nullptr);
        if(native_cache_)vkDestroyPipelineCache(d_,native_cache_,nullptr);
    }
    VkPipeline pipeline(uint32_t type,uint32_t tile){
        const auto key=std::make_pair(type,tile);
        auto it=pipelines_.find(key);if(it!=pipelines_.end())return it->second;
        uint32_t values[2]{type,tile};
        VkSpecializationMapEntry entries[2]{{0,0,sizeof(uint32_t)},{1,sizeof(uint32_t),sizeof(uint32_t)}};
        VkSpecializationInfo spec{2,entries,sizeof(values),values};
        VkComputePipelineCreateInfo pc{};pc.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;pc.layout=pl_;
        pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module=tile==8u?gemm_shader_:shader_;pc.stage.pName="main";pc.stage.pSpecializationInfo=&spec;
        VkPipeline result=VK_NULL_HANDLE;
        auto status=vkCreateComputePipelines(d_,native_cache_,1,&pc,nullptr,&result);
        if(status!=VK_SUCCESS){if(result)vkDestroyPipeline(d_,result,nullptr);mem::vk_check(status);}
        try{pipelines_.emplace(key,result);}catch(...){vkDestroyPipeline(d_,result,nullptr);throw;}
        native_cache_dirty_=true;return result;
    }
    std::optional<Native> resolve(const mem::fabric::native_span& s)const{
        auto off=s.offset;auto& backing=mem::backing_allocation(*s.data,off);
        auto* v=dynamic_cast<mem::vulkan_allocation*>(&backing);
        if(!v||v->device()!=d_)return {};
        auto align=std::max<VkDeviceSize>(4,limits_.minStorageBufferOffsetAlignment);
        auto base=off/align*align,delta=off-base;
        auto n=(delta+s.length+3)/4*4;
        if(n>limits_.maxStorageBufferRange||n>UINT32_MAX||base>v->size()||n>v->size()-base)return {};
        return Native{{v->buffer(),base,n},uint32_t(delta)};
    }
public:
    RaxVulkanExecutor(const VulkanDevice& device,const std::filesystem::path& default_cache_dir={}):d_(device.device()),q_(device.queue()){
        VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(device.physical(),&props);limits_=props.limits;
        if(device.subgroup_size())rows_per_group_=64/device.subgroup_size();
        try{
            open_native_cache(device,props,default_cache_dir);
            VkDescriptorSetLayoutBinding bindings[3]{};
            for(unsigned i=0;i<3;++i){bindings[i].binding=i;bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[i].descriptorCount=1;bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
            VkDescriptorSetLayoutCreateInfo dl{};dl.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;dl.bindingCount=3;dl.pBindings=bindings;
            mem::vk_check(vkCreateDescriptorSetLayout(d_,&dl,nullptr,&layout_));
            VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};
            VkPipelineLayoutCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;pi.setLayoutCount=1;pi.pSetLayouts=&layout_;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pr;
            mem::vk_check(vkCreatePipelineLayout(d_,&pi,nullptr,&pl_));
            VkShaderModuleCreateInfo sc{};sc.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;sc.codeSize=device.subgroup_size()?sizeof(roots_rax_subgroup_spv):sizeof(roots_rax_projection_spv);
            sc.pCode=device.subgroup_size()?roots_rax_subgroup_spv:roots_rax_projection_spv;
            mem::vk_check(vkCreateShaderModule(d_,&sc,nullptr,&shader_));
            if(limits_.maxComputeSharedMemorySize>=9*1024){
                sc.codeSize=sizeof(roots_rax_gemm_spv);sc.pCode=roots_rax_gemm_spv;
                gemm_available_=vkCreateShaderModule(d_,&sc,nullptr,&gemm_shader_)==VK_SUCCESS;
            }
            const auto* gemm=std::getenv("ROOTS_RAX_VK_GEMM");if(gemm&&std::string_view(gemm)=="0")gemm_available_=false;
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dp{};dp.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;
            mem::vk_check(vkCreateDescriptorPool(d_,&dp,nullptr,&descriptors_));
            VkDescriptorSetAllocateInfo da{};da.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;da.descriptorPool=descriptors_;da.descriptorSetCount=1;da.pSetLayouts=&layout_;
            mem::vk_check(vkAllocateDescriptorSets(d_,&da,&set_));
            VkCommandPoolCreateInfo cp{};cp.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;cp.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;cp.queueFamilyIndex=device.family();
            mem::vk_check(vkCreateCommandPool(d_,&cp,nullptr,&pool_));
            VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;ca.commandPool=pool_;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
            mem::vk_check(vkAllocateCommandBuffers(d_,&ca,&cmd_));
            VkFenceCreateInfo fc{};fc.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;mem::vk_check(vkCreateFence(d_,&fc,nullptr,&fence_));
        }catch(...){cleanup();throw;}
    }
    ~RaxVulkanExecutor(){save_native_cache();cleanup();}
    RaxVulkanExecutor(const RaxVulkanExecutor&)=delete;
    void prepare(uint32_t type,uint32_t tokens){(void)pipeline(type,tokens==1?1u:4u);}
    const roots::rax2::route_profile::Routes& routes()const{return gemm_routes_;}
    bool restore_routes(const roots::rax2::route_profile::Routes& routes){
        for(auto& [k,fast]:routes){
            auto [type,rows,cols,tokens]=k;
            if(!roots::rax2::route_profile::valid(k)||(fast&&(!gemm_available_||(type!=2&&type!=3)||tokens<8||rows<64||cols<128)))return false;
        }
        gemm_routes_=routes;return true;
    }
    uint64_t gemm_calls()const{return gemm_calls_;}
private:
    bool dispatch(uint32_t type,uint32_t rows,uint32_t cols,uint32_t tokens,const std::vector<mem::fabric::native_span>& spans,bool gemm){
        namespace rx=roots::rax2::runtime;
        rx::Plan plan{};
        if(type>1&&!rx::prepare_plan(plan,type,rows,cols,1,rx::Route::fp32))return false;
        const uint64_t weights=type<=1?uint64_t(rows)*cols*(type==0?4:2):plan.weight_bytes;
        if(spans.size()!=3||!rows||!cols||!tokens||(tokens+(tokens==1?0u:3u))/(tokens==1?1u:4u)>limits_.maxComputeWorkGroupCount[1]||
           spans[0].length!=weights||spans[1].length!=uint64_t(tokens)*cols*4||spans[2].length!=uint64_t(tokens)*rows*4)return false;
        auto w=resolve(spans[0]),x=resolve(spans[1]),y=resolve(spans[2]);if(!w||!x||!y||x->delta%4||y->delta%4)return false;
        auto alias=[](const Native& a,const Native& b){return a.desc.buffer==b.desc.buffer&&a.desc.offset<b.desc.offset+b.desc.range&&b.desc.offset<a.desc.offset+a.desc.range;};
        if(alias(*y,*w)||alias(*y,*x))return false;
        VkDescriptorBufferInfo info[3]{w->desc,x->desc,y->desc};VkWriteDescriptorSet writes[3]{};
        for(unsigned j=0;j<3;++j){writes[j].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[j].dstSet=set_;writes[j].dstBinding=j;writes[j].descriptorCount=1;writes[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[j].pBufferInfo=&info[j];}
        const unsigned tile=gemm?8u:tokens==1?1u:4u;
        const unsigned rows_per_group=gemm?8u:rows_per_group_;
        auto selected=pipeline(type,tile);
        vkUpdateDescriptorSets(d_,3,writes,0,nullptr);
        mem::vk_check(vkResetFences(d_,1,&fence_));mem::vk_check(vkResetCommandBuffer(cmd_,0));
        VkCommandBufferBeginInfo bi{};bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;mem::vk_check(vkBeginCommandBuffer(cmd_,&bi));
        VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;barrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_MEMORY_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        vkCmdBindPipeline(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,selected);vkCmdBindDescriptorSets(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pl_,0,1,&set_,0,nullptr);
        Push p{type,rows,cols,0,w->delta,x->delta/4,y->delta/4,tokens};
        for(uint32_t row=0;row<rows;){
            p.row0=row;
            const auto count=uint32_t(std::min<uint64_t>(rows-row,uint64_t(limits_.maxComputeWorkGroupCount[0])*rows_per_group));
            vkCmdPushConstants(cmd_,pl_,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(cmd_,(count+rows_per_group-1)/rows_per_group,(tokens+tile-1u)/tile,1);row+=count;
        }
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        mem::vk_check(vkEndCommandBuffer(cmd_));VkSubmitInfo si{};si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;si.commandBufferCount=1;si.pCommandBuffers=&cmd_;
        mem::vk_check(vkQueueSubmit(q_,1,&si,fence_));
        auto status=vkWaitForFences(d_,1,&fence_,VK_TRUE,UINT64_MAX);if(status!=VK_SUCCESS){(void)vkDeviceWaitIdle(d_);mem::vk_check(status);}
        if(gemm)++gemm_calls_;
        return true;
    }
public:
    bool submit(uint32_t type,uint32_t rows,uint32_t cols,uint32_t tokens,const std::vector<mem::fabric::native_span>& spans){
        // The tiled kernel is a qualified alternate route, never an
        // unconditional replacement. Keep measurements local to this
        // device and shape and compare the actual output before admission.
        if(!gemm_available_||(type!=2&&type!=3)||tokens<8||rows<64||cols<128)
            return dispatch(type,rows,cols,tokens,spans,false);
        const auto key=std::make_tuple(type,rows,cols,tokens);
        auto it=gemm_routes_.find(key);
        if(it!=gemm_routes_.end())return dispatch(type,rows,cols,tokens,spans,it->second);
        if(gemm_routes_.size()>=roots::rax2::route_profile::max_routes)return dispatch(type,rows,cols,tokens,spans,false);
        if(spans.size()!=3||spans[2].length!=uint64_t(rows)*tokens*4||
           spans[2].length>64ull*1024*1024)return dispatch(type,rows,cols,tokens,spans,false);
        using clock=std::chrono::steady_clock;
        // Compile before timing; no driver pipeline creation in the
        // measured candidate interval.
        (void)pipeline(type,4u);
        try{(void)pipeline(type,8u);}catch(const std::exception&){
            gemm_routes_.emplace(key,false);return dispatch(type,rows,cols,tokens,spans,false);
        }
        std::vector<float> ref,candidate;
        try{ref.resize(size_t(rows)*tokens);candidate.resize(ref.size());}
        catch(const std::bad_alloc&){return dispatch(type,rows,cols,tokens,spans,false);}
        auto start=clock::now();
        if(!dispatch(type,rows,cols,tokens,spans,false))return false;
        auto base=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        spans[2].data->read(spans[2].offset,ref.data(),ref.size()*4);
        start=clock::now();
        if(!dispatch(type,rows,cols,tokens,spans,true)){gemm_routes_.emplace(key,false);return true;}
        auto tiled=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        spans[2].data->read(spans[2].offset,candidate.data(),candidate.size()*4);
        double peak=0,error=0,energy=0,residual=0;bool valid=true;
        for(size_t i=0;i<ref.size();++i){
            if(!std::isfinite(ref[i])||!std::isfinite(candidate[i])){valid=false;break;}
            const double a=ref[i],d=a-candidate[i];
            peak=std::max(peak,std::abs(a));error=std::max(error,std::abs(d));energy+=a*a;residual+=d*d;
        }
        valid=valid&&error<=0.0005+0.001*peak&&residual<=0.000001*energy+1e-8*ref.size();
        const bool use=valid&&tiled<base*.95;
        gemm_routes_.emplace(key,use);
        if(!use)spans[2].data->write(spans[2].offset,ref.data(),ref.size()*4);
        std::clog<<"roots_rax_vk_kernel="<<(use?"tiled_q4_gemm":"packed_matvec")
                 <<" rows="<<rows<<" cols="<<cols<<" tokens="<<tokens
                 <<" reference_ms="<<base<<" candidate_ms="<<tiled
                 <<" parity="<<(valid?"yes":"no")<<std::endl;
        return true;
    }
};
class MixedRaxVulkanProvider final:public mixed::TensorProvider {
    RaxVulkanExecutor executor_;MappedVulkanReference mapped_;MixedRaxCpuProvider cpu_;std::string endpoint_;
    bool force_;
    uint64_t gpu_calls_=0,cpu_calls_=0,qualified_=0;
    double gpu_ms_=0,cpu_ms_=0;
    struct Decision{bool gpu;double cpu_us,gpu_us;};
    std::map<std::tuple<uint32_t,uint32_t,uint32_t,uint32_t>,Decision> decisions_;
public:
    MixedRaxVulkanProvider(const VulkanDevice& device,std::string endpoint,bool force=false,unsigned workers=4):
        executor_(device),mapped_(device.device(),endpoint),
        cpu_(workers,mapped_,[d=device.device()](const mem::fabric::native_span& s)->void*{
            if(auto* p=s.data->direct_host_destination(s.offset,s.length))return p;
            auto off=s.offset;auto& backing=mem::backing_allocation(*s.data,off);
            auto* v=dynamic_cast<mem::vulkan_allocation*>(&backing);
            if(!v||v->device()!=d)return nullptr;
            return s.data->mapped_write(s.offset,s.length);
        }),endpoint_(std::move(endpoint)),force_(force){}
    uint64_t gpu_calls()const{return gpu_calls_;}uint64_t cpu_calls()const{return cpu_calls_;}
    uint64_t qualified_shapes()const{return qualified_;}
    double gpu_ms()const{return gpu_ms_;}double cpu_ms()const{return cpu_ms_;}
    bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b)const override{return cpu_.supports(t,b);}
    void execute(mem::fabric& owner,const mixed::Tensor& t,const std::vector<mixed::Binding>& b)override{
        if(!supports(t,b))throw std::invalid_argument("RAX Vulkan bindings");
        using clock=std::chrono::steady_clock;
        auto fallback=[&]{auto start=clock::now();cpu_.execute(owner,t,b);++cpu_calls_;
            cpu_ms_+=std::chrono::duration<double,std::milli>(clock::now()-start).count();};
        if(t.program.code.size()!=1){fallback();return;}
        auto i=t.program.code.front();const bool quant=isa::quantized_matmul(i.code);
        if(!quant&&i.code!=isa::op::matmul_f32_t&&i.code!=isa::op::matmul_f16_weight){fallback();return;}
        auto w=isa::reg(t.program,i.b),x=isa::reg(t.program,i.a),y=isa::reg(t.program,i.dst);
        auto s=quant?isa::quant_geometry(t.program,i):isa::f32_geometry(t.program,i);
        uint32_t type=UINT32_MAX;
        for(uint32_t id:{0u,1u,2u,3u,6u,7u,8u,12u,13u,14u})if(isa::ggml_dtype(id)==w.type)type=id;
        if(type==UINT32_MAX||s.m>2048||(!force_&&uint64_t(s.m)*s.n*s.k<262144)){fallback();return;}
        auto wa=mixed::locate(b,w.address),xa=mixed::locate(b,x.address),ya=mixed::locate(b,y.address);
        if(wa.hardware_id!=endpoint_||xa.hardware_id!=endpoint_||ya.hardware_id!=endpoint_){fallback();return;}
        if(!mixed::binding(b,y.address.object).writable)throw std::invalid_argument("RAX output read-only");
        auto key=std::make_tuple(type,s.n,s.k,s.m);auto decision=decisions_.find(key);
        if(!force_&&decision!=decisions_.end()&&!decision->second.gpu){fallback();return;}
        auto gpu=[&]{
            auto start=clock::now();bool ran=false;owner.with_allocations({{wa,w.address.bytes,false},{xa,x.address.bytes,false},{ya,y.address.bytes,true}},[&](const auto& spans){
                ran=executor_.submit(type,s.n,s.k,s.m,spans);
            });if(ran){++gpu_calls_;gpu_ms_+=std::chrono::duration<double,std::milli>(clock::now()-start).count();}return ran;
        };
        if(force_||decision!=decisions_.end()){
            if(!gpu())fallback();return;
        }
        // First actual shape qualification: compare the candidate to the
        // optimized CPU path on the same immutable weights/activation. No
        // replay after native submission errors. Keep only a small result.
        // Create format/tile pipelines before timing. A compile must not
        // be mistaken for the steady-state cost of this projection.
        executor_.prepare(type,s.m);
        auto start=clock::now();fallback();auto end=clock::now();
        double cu=std::chrono::duration<double,std::micro>(end-start).count();
        std::vector<float> ref(size_t(s.m)*s.n),candidate(ref.size());
        owner.download(ya,ref.data(),ref.size()*4);
        start=clock::now();if(!gpu()){decisions_.emplace(key,Decision{false,cu,0});return;}end=clock::now();
        double gu=std::chrono::duration<double,std::micro>(end-start).count();
        owner.download(ya,candidate.data(),candidate.size()*4);
        double peak=0,error=0,energy=0,residual=0;bool valid=true;
        for(size_t j=0;j<ref.size();++j){
            if(!std::isfinite(ref[j])||!std::isfinite(candidate[j])){valid=false;break;}
            double a=ref[j],delta=std::abs(a-candidate[j]);peak=std::max(peak,std::abs(a));error=std::max(error,delta);energy+=a*a;residual+=delta*delta;
        }
        valid=valid&&error<=0.0005+0.001*peak&&residual<=0.000001*energy+1e-8*ref.size();
        if(valid)++qualified_;
        bool use=valid&&gu<cu;decisions_.emplace(key,Decision{use,cu,gu});
        std::clog<<"roots_rax_shape_route="<<(use?"vulkan":"cpu")<<" dtype="<<type
                 <<" rows="<<s.n<<" cols="<<s.k<<" tokens="<<s.m
                 <<" cpu_ms="<<cu/1000<<" gpu_ms="<<gu/1000<<" parity="<<(valid?"yes":"no")<<std::endl;
        if(!use)owner.upload(ya,ref.data(),ref.size()*4);
    }
};
}
