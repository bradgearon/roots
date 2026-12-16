// Vulkan-only real-model mathematical replay. Diagnostic, never changes
// the live decoder, its cache, or production admission policy.
#include "llama.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "mask-compaction.h"
#include "../memory-fabric/vulkan-transfer-queue.h"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Bytes=std::vector<std::uint8_t>;
using u32=std::uint32_t;
static void need(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static void vkcheck(VkResult e){if(e!=VK_SUCCESS)throw std::runtime_error("Vulkan result "+std::to_string(e));}
template<class T> static T load(const Bytes& b,std::size_t at){
    need(at<=b.size()&&sizeof(T)<=b.size()-at,"operand extent");
    T v;std::memcpy(&v,b.data()+at,sizeof(v));return v;
}
template<class T> static Bytes raw(const std::vector<T>& x){
    Bytes b(x.size()*sizeof(T));if(!b.empty())std::memcpy(b.data(),x.data(),b.size());return b;
}
template<class T> static Bytes raw_one(const T& x){
    Bytes b(sizeof(T));std::memcpy(b.data(),&x,sizeof(T));return b;
}
static double median(std::vector<double> a){std::sort(a.begin(),a.end());return a[a.size()/2];}
static std::size_t round4(std::size_t n){return (std::max<std::size_t>(n,4)+3)&~std::size_t(3);}
struct Tensor {
    ggml_type type=GGML_TYPE_F32;
    std::array<int64_t,4> ne{};
    std::array<std::size_t,4> nb{};
    Bytes bytes;
    std::string name;
    std::size_t row_bytes()const{return ggml_row_size(type,ne[0]);}
    std::size_t at(int64_t row,int64_t head,int64_t batch=0)const{
        return std::size_t(row)*nb[1]+std::size_t(head)*nb[2]+std::size_t(batch)*nb[3];
    }
    Bytes packed(bool first_row=false)const{
        const auto size=row_bytes();Bytes b;
        for(int64_t j=0;j<ne[3];++j)for(int64_t h=0;h<ne[2];++h)
            for(int64_t t=0;t<(first_row?1:ne[1]);++t){
                const auto offset=at(t,h,j);
                need(offset<=bytes.size()&&size<=bytes.size()-offset,"strided operand");
                b.insert(b.end(),bytes.begin()+offset,bytes.begin()+offset+size);
            }
        return b;
    }
};
enum class Family {tensor,scalar,attention};
static const char* label(Family f){return f==Family::tensor?"tensor":f==Family::scalar?"scalar":"mesh";}
struct Sample {
    Family family{};unsigned prefix=0;std::string name;
    std::array<Tensor,5> src;
    std::array<bool,5> present{};
    std::array<std::uint8_t,GGML_MAX_OP_PARAMS> params{};
    Tensor output;
};
static Tensor snapshot(const ggml_tensor* t){
    Tensor x;x.type=t->type;x.name=t->name;
    for(unsigned i=0;i<4;++i){x.ne[i]=t->ne[i];x.nb[i]=t->nb[i];}
    x.bytes.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t,x.bytes.data(),0,x.bytes.size());
    return x;
}
static bool packed_type(ggml_type t){
    switch(t){case GGML_TYPE_F32:case GGML_TYPE_F16:case GGML_TYPE_Q4_0:case GGML_TYPE_Q4_1:
    case GGML_TYPE_Q5_0:case GGML_TYPE_Q5_1:case GGML_TYPE_Q8_0:case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:case GGML_TYPE_Q6_K:return true;default:return false;}
}
static bool kv_type(ggml_type t){return t==GGML_TYPE_F32||t==GGML_TYPE_F16||t==GGML_TYPE_Q8_0;}
static bool overlap(const ggml_tensor* x,const ggml_tensor* y){
    if(x->buffer!=y->buffer)return false;
    const auto a=reinterpret_cast<std::uintptr_t>(x->data),b=reinterpret_cast<std::uintptr_t>(y->data);
    return a<=b?b-a<ggml_nbytes(x):a-b<ggml_nbytes(y);
}
struct Capture {
    ggml_backend_buffer_type_t bt;
    bool active=false;unsigned prefix=0;
    unsigned counts[3]{},skipped=0;
    std::size_t bytes=0;
    std::set<std::string> seen;
    std::vector<Sample> samples;
    std::exception_ptr failure;
    static constexpr std::size_t budget=384ull*1024*1024;
    explicit Capture(ggml_backend_buffer_type_t type):bt(type){}
    bool gpu(const ggml_tensor* t)const{
        return t&&t->data&&t->buffer&&ggml_backend_buffer_get_type(t->buffer)==bt&&ggml_nbytes(t)>0;
    }
    bool eligible(const ggml_tensor* t,Family& family,std::size_t& size,std::string& key){
        if(!active||!gpu(t)||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
        switch(t->op){case GGML_OP_MUL_MAT:family=Family::tensor;break;
        case GGML_OP_RMS_NORM:family=Family::scalar;break;
        case GGML_OP_FLASH_ATTN_EXT:family=Family::attention;break;default:return false;}
        const unsigned max=family==Family::tensor?6:family==Family::scalar?4:8;
        if(counts[unsigned(family)]>=max)return false;
        auto* a=t->src[0];auto* b=t->src[1];auto* c=t->src[2];auto* m=t->src[3];auto* s=t->src[4];
        if(!a)return false;
        if(family==Family::tensor){
            if(!b||!packed_type(a->type)||b->type!=GGML_TYPE_F32||
               !ggml_is_contiguous(a)||!ggml_is_contiguous(b)||a->ne[2]!=1||a->ne[3]!=1||
               b->ne[1]!=1||b->ne[2]!=1||b->ne[3]!=1||b->ne[0]!=a->ne[0]||
               t->ne[0]!=a->ne[1]||ggml_nelements(t)!=t->ne[0]||
               a->ne[0]>65536||a->ne[1]>262144||!a->buffer||
               ggml_backend_buffer_get_usage(a->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)return false;
        }else if(family==Family::scalar){
            if(a->type!=GGML_TYPE_F32||a->ne[0]>65536||ggml_nelements(a)!=ggml_nelements(t)||
               ggml_nelements(a)/a->ne[0]>65535||a->nb[0]!=4)return false;
        }else{
            if(!b||!c||!m||a->type!=GGML_TYPE_F32||!kv_type(b->type)||!kv_type(c->type)||
               m->type!=GGML_TYPE_F16||a->ne[1]!=1||a->ne[3]!=1||b->ne[3]!=1||c->ne[3]!=1||m->ne[3]!=1||
               a->ne[0]!=b->ne[0]||a->ne[0]>512||c->ne[0]>512||b->ne[1]!=c->ne[1]||
               b->ne[1]!=m->ne[0]||b->ne[1]>8192||a->ne[2]>256||a->ne[2]%b->ne[2]||
               a->ne[2]%c->ne[2]||a->ne[2]%m->ne[2]||t->ne[0]!=c->ne[0]||
               t->ne[1]!=a->ne[2]||t->ne[2]!=1||t->ne[3]!=1)return false;
            float p[3];std::memcpy(p,t->op_params,sizeof(p));
            if(!std::isfinite(p[0])||p[1]!=0||!std::isfinite(p[2])||p[2]<0)return false;
            if(s&&(s->type!=GGML_TYPE_F32||ggml_nelements(s)!=a->ne[2]))return false;
        }
        size=ggml_nbytes(t);std::ostringstream k;k<<label(family);
        // Capture only original unaliased live inputs. An output alias
        // cannot be replayed from the post-execution bytes.
        for(unsigned j=0;j<GGML_MAX_SRC;++j){
            const auto* x=t->src[j];if(!x)continue;
            if(j>=5||!gpu(x)||overlap(x,t)||x->nb[0]!=ggml_type_size(x->type)||
               ggml_nbytes(x)>96ull*1024*1024)return false;
            size+=ggml_nbytes(x);k<<':'<<unsigned(x->type);
            for(unsigned d=0;d<4;++d)k<<','<<x->ne[d]<<'/'<<x->nb[d];
        }
        if(family==Family::attention)k<<":prefix="<<prefix;
        key=k.str();return size<=budget-bytes&&!seen.count(key);
    }
    static bool eval(ggml_tensor* t,bool ask,void* user)noexcept{
        auto& self=*static_cast<Capture*>(user);
        try{
            Family f;std::size_t n=0;std::string key;
            if(!self.eligible(t,f,n,key))return !ask;
            if(ask)return true;
            Sample s;s.family=f;s.prefix=self.prefix;s.name=t->name;
            std::memcpy(s.params.data(),t->op_params,s.params.size());
            for(unsigned i=0;i<5;++i)if(t->src[i]){s.present[i]=true;s.src[i]=snapshot(t->src[i]);}
            s.output=snapshot(t);
            self.samples.push_back(std::move(s));self.seen.insert(key);self.bytes+=n;++self.counts[unsigned(f)];
            std::cout<<"rax_vk_capture family="<<label(f)<<" name="<<t->name<<" prefix="<<self.prefix
                <<" bytes="<<n<<" source=live_stock_model"<<std::endl;
            return true;
        }catch(...){self.failure=std::current_exception();return false;}
    }
};
struct Backend {
    ggml_backend_t p=nullptr;
    explicit Backend(unsigned index):p(ggml_backend_vk_init(index)){need(bool(p),"stock Vulkan backend");}
    ~Backend(){if(p)ggml_backend_free(p);}
};
struct Stock {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> storage{nullptr,ggml_backend_buffer_free};
    ggml_backend_t backend;ggml_cgraph* graph=nullptr;ggml_tensor* result=nullptr;
    std::array<ggml_tensor*,5> inputs{};
    Stock(ggml_backend_t b,const Sample& s):backend(b){
        ggml_init_params p{ggml_tensor_overhead()*16+ggml_graph_overhead_custom(16,false)+4096,nullptr,true};
        ctx.reset(ggml_init(p));need(bool(ctx),"stock replay graph");
        for(unsigned i=0;i<5;++i)if(s.present[i]){
            const auto& x=s.src[i];
            auto* t=ggml_new_tensor_4d(ctx.get(),x.type,x.ne[0],x.ne[1],x.ne[2],x.ne[3]);
            for(unsigned d=0;d<4;++d)t->nb[d]=x.nb[d];
            need(ggml_nbytes(t)==x.bytes.size(),"stock replay stride mismatch");inputs[i]=t;
        }
        if(s.family==Family::tensor)result=ggml_mul_mat(ctx.get(),inputs[0],inputs[1]);
        else if(s.family==Family::scalar)result=ggml_rms_norm(ctx.get(),inputs[0],load<float>(Bytes(s.params.begin(),s.params.end()),0));
        else{
            float a[3];std::memcpy(a,s.params.data(),sizeof(a));
            result=ggml_flash_attn_ext(ctx.get(),inputs[0],inputs[1],inputs[2],inputs[3],a[0],a[1],a[2]);
            if(inputs[4])ggml_flash_attn_ext_add_sinks(result,inputs[4]);
        }
        std::memcpy(result->op_params,s.params.data(),s.params.size());
        need(ggml_nbytes(result)==s.output.bytes.size()&&ggml_backend_supports_op(backend,result),"unsupported stock replay");
        graph=ggml_new_graph_custom(ctx.get(),16,false);ggml_build_forward_expand(graph,result);
        storage.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend));need(bool(storage),"stock Vulkan allocation");
        for(unsigned i=0;i<5;++i)if(inputs[i])ggml_backend_tensor_set(inputs[i],s.src[i].bytes.data(),0,s.src[i].bytes.size());
        ggml_backend_synchronize(backend);
    }
    void execute(){need(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"stock replay failed");ggml_backend_synchronize(backend);}
    std::vector<float> output(){
        std::vector<float> v(ggml_nelements(result));ggml_backend_tensor_get(result,v.data(),0,v.size()*4);return v;
    }
    double measure(unsigned n){
        execute();execute();std::vector<double> times;
        for(unsigned pass=0;pass<3;++pass){
            auto start=Clock::now();for(unsigned i=0;i<n;++i)execute();
            times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/n);
        }
        return median(times);
    }
};
struct Vulkan {
    VkInstance instance=VK_NULL_HANDLE;VkPhysicalDevice physical=VK_NULL_HANDLE;VkDevice device=VK_NULL_HANDLE;
    VkQueue compute=VK_NULL_HANDLE,transfer=VK_NULL_HANDLE;
    u32 cf=UINT32_MAX,tf=UINT32_MAX,subgroup=0,timestamp_bits=0;
    VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties memory{};
    bool coop_extension=false;
    void cleanup(){if(device){vkDeviceWaitIdle(device);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
    explicit Vulkan(const std::string& name){
        try{
            VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="Roots Vulkan math replay";app.apiVersion=VK_API_VERSION_1_1;
            VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;vkcheck(vkCreateInstance(&ci,nullptr,&instance));
            u32 n=0;vkcheck(vkEnumeratePhysicalDevices(instance,&n,nullptr));std::vector<VkPhysicalDevice> devices(n);
            vkcheck(vkEnumeratePhysicalDevices(instance,&n,devices.data()));
            for(auto dev:devices){
                VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(dev,&p);
                if(name==p.deviceName){need(!physical,"ambiguous same-name Vulkan GPUs; select uniquely");physical=dev;props=p;}
            }
            need(physical!=VK_NULL_HANDLE,"stock and candidate physical device names differ");
            VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 prop2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};prop2.pNext=&sub;
            vkGetPhysicalDeviceProperties2(physical,&prop2);subgroup=sub.subgroupSize;
            need(props.apiVersion>=VK_API_VERSION_1_1&&subgroup&&subgroup<=64&&64%subgroup==0&&
                 (sub.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)&&
                 (sub.supportedOperations&VK_SUBGROUP_FEATURE_BASIC_BIT)&&
                 (sub.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)&&
                 props.limits.maxComputeWorkGroupInvocations>=128&&props.limits.maxComputeWorkGroupSize[0]>=128&&
                 props.limits.maxPerStageDescriptorStorageBuffers>=7&&props.limits.maxPushConstantsSize>=64,
                 "Vulkan subgroup compute features unavailable");
            vkGetPhysicalDeviceMemoryProperties(physical,&memory);
            vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,nullptr);
            std::vector<VkQueueFamilyProperties> families(n);vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,families.data());
            for(u32 i=0;i<n;++i)if(families[i].queueCount&&(families[i].queueFlags&VK_QUEUE_COMPUTE_BIT)){
                if(cf==UINT32_MAX||(!(families[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)&&(families[cf].queueFlags&VK_QUEUE_GRAPHICS_BIT)))cf=i;
            }
            need(cf!=UINT32_MAX,"compute queue unavailable");timestamp_bits=families[cf].timestampValidBits;
            tf=roots::memory::select_transfer_family(families,roots::memory::transfer_queue_policy::transfer);
            if(tf==UINT32_MAX)tf=cf;
            vkcheck(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,nullptr));std::vector<VkExtensionProperties> exts(n);
            vkcheck(vkEnumerateDeviceExtensionProperties(physical,nullptr,&n,exts.data()));
            for(const auto& e:exts)if(std::string(e.extensionName)=="VK_KHR_cooperative_matrix"||
                std::string(e.extensionName)=="VK_NV_cooperative_matrix"||std::string(e.extensionName)=="VK_NV_cooperative_matrix2")coop_extension=true;
            float priority=1.f;VkDeviceQueueCreateInfo qs[2]{};
            for(unsigned i=0;i<2;++i){qs[i].sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qs[i].queueFamilyIndex=i?tf:cf;qs[i].queueCount=1;qs[i].pQueuePriorities=&priority;}
            VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dc.queueCreateInfoCount=tf==cf?1:2;dc.pQueueCreateInfos=qs;
            vkcheck(vkCreateDevice(physical,&dc,nullptr,&device));vkGetDeviceQueue(device,cf,0,&compute);vkGetDeviceQueue(device,tf,0,&transfer);
            std::cout<<"rax_vk_device name="<<props.deviceName<<" subgroup="<<subgroup<<" compute_family="<<cf
                <<" transfer_family="<<tf<<" dedicated_transfer="<<(tf!=cf?"yes":"no")
                <<" cooperative_matrix_extension="<<(coop_extension?"present":"absent")
                <<" cooperative_matrix_enabled=no backend=vulkan_only"<<std::endl;
        }catch(...){cleanup();throw;}
    }
    ~Vulkan(){cleanup();}
    Vulkan(const Vulkan&)=delete;
    u32 type(u32 bits,VkMemoryPropertyFlags wanted)const{
        for(u32 i=0;i<memory.memoryTypeCount;++i)if((bits&(1u<<i))&&(memory.memoryTypes[i].propertyFlags&wanted)==wanted)return i;
        throw std::runtime_error("required Vulkan memory type unavailable");
    }
};
struct Buffer {
    Vulkan& g;VkBuffer buffer=VK_NULL_HANDLE;VkDeviceMemory memory=VK_NULL_HANDLE;std::size_t size;void* map=nullptr;
    Buffer(Vulkan& gpu,std::size_t n,bool host):g(gpu),size(round4(n)){
        try{
            need(size<=g.props.limits.maxStorageBufferRange,"storage buffer range");
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;
            bi.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT|(host?0:VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            u32 families[]{g.cf,g.tf};bi.sharingMode=g.cf==g.tf?VK_SHARING_MODE_EXCLUSIVE:VK_SHARING_MODE_CONCURRENT;
            if(g.cf!=g.tf){bi.queueFamilyIndexCount=2;bi.pQueueFamilyIndices=families;}
            vkcheck(vkCreateBuffer(g.device,&bi,nullptr,&buffer));VkMemoryRequirements req{};vkGetBufferMemoryRequirements(g.device,buffer,&req);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;
            ai.memoryTypeIndex=g.type(req.memoryTypeBits,host?(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vkcheck(vkAllocateMemory(g.device,&ai,nullptr,&memory));vkcheck(vkBindBufferMemory(g.device,buffer,memory,0));
            if(host){vkcheck(vkMapMemory(g.device,memory,0,size,0,&map));std::memset(map,0,size);}
        }catch(...){release();throw;}
    }
    void release(){if(map)vkUnmapMemory(g.device,memory);if(buffer)vkDestroyBuffer(g.device,buffer,nullptr);if(memory)vkFreeMemory(g.device,memory,nullptr);}
    ~Buffer(){release();}
    Buffer(const Buffer&)=delete;
};
struct Command {
    Vulkan& g;VkQueue queue;VkCommandPool pool=VK_NULL_HANDLE;VkCommandBuffer cmd=VK_NULL_HANDLE;VkFence fence=VK_NULL_HANDLE;
    Command(Vulkan& gpu,u32 family,VkQueue q):g(gpu),queue(q){
        try{
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=family;pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            vkcheck(vkCreateCommandPool(g.device,&pi,nullptr,&pool));
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
            vkcheck(vkAllocateCommandBuffers(g.device,&ai,&cmd));VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};vkcheck(vkCreateFence(g.device,&fi,nullptr,&fence));
        }catch(...){release();throw;}
    }
    ~Command(){release();}
    void release(){if(fence)vkDestroyFence(g.device,fence,nullptr);if(pool)vkDestroyCommandPool(g.device,pool,nullptr);}
    void begin(){vkcheck(vkResetCommandBuffer(cmd,0));VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vkcheck(vkBeginCommandBuffer(cmd,&b));}
    void end(){vkcheck(vkEndCommandBuffer(cmd));}
    void run(VkSemaphore wait=VK_NULL_HANDLE,VkSemaphore signal=VK_NULL_HANDLE){
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if(wait){si.waitSemaphoreCount=1;si.pWaitSemaphores=&wait;si.pWaitDstStageMask=&stage;}
        if(signal){si.signalSemaphoreCount=1;si.pSignalSemaphores=&signal;}
        vkcheck(vkResetFences(g.device,1,&fence));vkcheck(vkQueueSubmit(queue,1,&si,fence));
        auto status=vkWaitForFences(g.device,1,&fence,VK_TRUE,UINT64_MAX);
        if(status!=VK_SUCCESS){vkDeviceWaitIdle(g.device);vkcheck(status);}
    }
};
static void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkPipelineStageFlags dst,VkAccessFlags from,VkAccessFlags to){
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=from;b.dstAccessMask=to;
    vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
}
struct Program {
    Vulkan& g;VkDescriptorSetLayout desc=VK_NULL_HANDLE;VkPipelineLayout layout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;VkDescriptorSet set=VK_NULL_HANDLE;VkPipeline pipe=VK_NULL_HANDLE,merge=VK_NULL_HANDLE;
    Program(Vulkan& gpu,const fs::path& shaders,const char* file,const char* second,const std::array<std::unique_ptr<Buffer>,7>& buffers,
            bool projection,u32 type):g(gpu){
        try{
            VkDescriptorSetLayoutBinding bindings[7]{};
            for(u32 i=0;i<7;++i)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
            VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dl.bindingCount=7;dl.pBindings=bindings;
            vkcheck(vkCreateDescriptorSetLayout(g.device,&dl,nullptr,&desc));
            VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,64};
            VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&desc;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&range;
            vkcheck(vkCreatePipelineLayout(g.device,&pl,nullptr,&layout));
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7};VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;
            vkcheck(vkCreateDescriptorPool(g.device,&dp,nullptr,&pool));VkDescriptorSetAllocateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ds.descriptorPool=pool;ds.descriptorSetCount=1;ds.pSetLayouts=&desc;
            vkcheck(vkAllocateDescriptorSets(g.device,&ds,&set));
            VkDescriptorBufferInfo info[7]{};VkWriteDescriptorSet writes[7]{};
            for(u32 i=0;i<7;++i){info[i]={buffers[i]->buffer,0,buffers[i]->size};writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&info[i];}
            vkUpdateDescriptorSets(g.device,7,writes,0,nullptr);
            pipe=create(shaders/file,projection,type);if(second)merge=create(shaders/second,false,0);
        }catch(...){release();throw;}
    }
    VkPipeline create(const fs::path& path,bool projection,u32 type){
        const auto bytes=fs::file_size(path);need(bytes>0&&bytes%4==0&&bytes<16ull*1024*1024,"SPIR-V extent");
        std::vector<u32> code(std::size_t(bytes/4));std::ifstream in(path,std::ios::binary);in.read(reinterpret_cast<char*>(code.data()),std::streamsize(bytes));need(bool(in),"SPIR-V read");
        VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sc.codeSize=std::size_t(bytes);sc.pCode=code.data();
        VkShaderModule module=VK_NULL_HANDLE;vkcheck(vkCreateShaderModule(g.device,&sc,nullptr,&module));
        const u32 data[]{type,1};const VkSpecializationMapEntry entries[]{{0,0,4},{1,4,4}};
        VkSpecializationInfo spec{2,entries,sizeof(data),data};
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;stage.module=module;stage.pName="main";stage.pSpecializationInfo=projection?&spec:nullptr;
        VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pc.stage=stage;pc.layout=layout;
        VkPipeline result=VK_NULL_HANDLE;auto status=vkCreateComputePipelines(g.device,VK_NULL_HANDLE,1,&pc,nullptr,&result);vkDestroyShaderModule(g.device,module,nullptr);vkcheck(status);return result;
    }
    void release(){if(merge)vkDestroyPipeline(g.device,merge,nullptr);if(pipe)vkDestroyPipeline(g.device,pipe,nullptr);if(pool)vkDestroyDescriptorPool(g.device,pool,nullptr);if(layout)vkDestroyPipelineLayout(g.device,layout,nullptr);if(desc)vkDestroyDescriptorSetLayout(g.device,desc,nullptr);}
    ~Program(){release();}
};
struct ProjectionPush{u32 type,rows,cols,row0,wb,xb,yb,tokens;};
struct ScalarPush{u32 width,rows;float eps;};
struct MeshPush{u32 dk,dv,tokens,heads,kh,vh,mh,segments,kfmt,vfmt,krow,vrow,has_sink;float scale,softcap;};
static_assert(sizeof(MeshPush)==60);
struct Work {
    std::array<Bytes,7> payload;
    ProjectionPush projection{};ScalarPush scalar{};MeshPush mesh{};
    std::size_t output=0,scratch=0;unsigned out_binding=0;
};
static Work make_work(const Sample& s){
    Work w;w.output=s.output.bytes.size();
    const auto& a=s.src[0];const auto& b=s.src[1];const auto& c=s.src[2];const auto& m=s.src[3];
    if(s.family==Family::tensor){
        w.projection={u32(a.type),u32(a.ne[1]),u32(a.ne[0]),0,0,0,0,1};
        w.payload[0]=a.packed();w.payload[1]=b.packed();w.out_binding=2;
    }else if(s.family==Family::scalar){
        float eps;std::memcpy(&eps,s.params.data(),4);need(std::isfinite(eps)&&eps>=0,"RMS epsilon");
        w.scalar={u32(a.ne[0]),u32(s.output.bytes.size()/4/std::size_t(a.ne[0])),eps};
        w.payload[0]=a.packed();w.out_binding=1;
    }else{
        float p[3];std::memcpy(p,s.params.data(),sizeof(p));
        const u32 tokens=u32(b.ne[1]),heads=u32(a.ne[2]);
        auto format=[](ggml_type t){return t==GGML_TYPE_F32?0u:t==GGML_TYPE_F16?1u:2u;};
        w.mesh={u32(a.ne[0]),u32(c.ne[0]),tokens,heads,u32(b.ne[2]),u32(c.ne[2]),u32(m.ne[2]),
            std::min(64u,(tokens+127u)/128u),format(b.type),format(c.type),u32(b.row_bytes()),u32(c.row_bytes()),
            s.present[4]?1u:0u,p[0],p[2]};
        w.payload[0]=a.packed();w.payload[1]=b.packed();w.payload[2]=c.packed();w.payload[3]=m.packed(true);
        if(s.present[4])w.payload[4]=s.src[4].packed();
        w.out_binding=5;w.scratch=w.mesh.segments>1?std::size_t(heads)*w.mesh.segments*(w.mesh.dv+2u)*4:0;
    }
    return w;
}
// Exact mask compaction for a captured query: preserve every row that
// can contribute to ANY mask head and every original finite bias.
// This is outside timed replay and must be charged to a future live path.
static Work compact_mesh(const Work& original){
    Work w=original;
    const auto old=original.mesh.tokens;
    const auto keep=roots::vulkan_math::retained_rows(original.payload[3],old,w.mesh.mh);
    w.payload[1]=roots::vulkan_math::copy_rows(original.payload[1],old,w.mesh.kh,w.mesh.krow,keep);
    w.payload[2]=roots::vulkan_math::copy_rows(original.payload[2],old,w.mesh.vh,w.mesh.vrow,keep);
    w.payload[3]=roots::vulkan_math::copy_rows(original.payload[3],old,w.mesh.mh,2,keep);
    w.mesh.tokens=u32(keep.size());return w;
}
static void mesh_segments(Work& w,u32 count){
    w.mesh.segments=std::max(1u,std::min({w.mesh.tokens,count,128u}));
    w.scratch=w.mesh.segments>1?std::size_t(w.mesh.heads)*w.mesh.segments*(w.mesh.dv+2u)*4:0;
}
static bool grouped_eligible(const Work& w,const Vulkan& g){
    const auto& p=w.mesh;
    return p.kfmt==1&&p.vfmt==1&&p.kh==p.vh&&p.kh&&p.heads%p.kh==0&&p.heads/p.kh<=4&&
        p.dk%2==0&&p.dv%2==0&&p.krow%4==0&&p.vrow%4==0&&
        p.dk<=512&&p.dv<=512&&p.tokens<=8192&&
        g.props.limits.maxComputeSharedMemorySize>=16*1024&&g.subgroup>=2;
}
enum class Variant{original,compact,grouped,grouped_native,q6_reuse};
static const char* variant_name(Variant v){
    switch(v){case Variant::original:return "original";case Variant::compact:return "compact";
        case Variant::grouped:return "grouped_compact";case Variant::grouped_native:return "grouped_native";
        case Variant::q6_reuse:return "q6_packed_reuse";}
    return "unknown";
}
struct Timing{double wall=0,gpu=0,batch_wall=0;std::vector<float> output;};
struct Semaphore {
    VkDevice d;VkSemaphore p=VK_NULL_HANDLE;
    explicit Semaphore(VkDevice device):d(device){VkSemaphoreCreateInfo i{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};vkcheck(vkCreateSemaphore(d,&i,nullptr,&p));}
    ~Semaphore(){vkDestroySemaphore(d,p,nullptr);}
};
struct Queries {
    VkDevice d;VkQueryPool p=VK_NULL_HANDLE;
    Queries(VkDevice device,bool enabled):d(device){
        if(enabled){VkQueryPoolCreateInfo i{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};i.queryType=VK_QUERY_TYPE_TIMESTAMP;i.queryCount=2;vkcheck(vkCreateQueryPool(d,&i,nullptr,&p));}
    }
    ~Queries(){if(p)vkDestroyQueryPool(d,p,nullptr);}
};
static Timing candidate(Vulkan& g,const fs::path& shaders,const Sample& s,const Work& w,unsigned repeats,Variant variant){
    std::array<std::unique_ptr<Buffer>,7> buffers,staging;
    Command upload(g,g.tf,g.transfer),compute(g,g.cf,g.compute),readback(g,g.cf,g.compute);
    Semaphore ready(g.device);Queries queries(g.device,g.timestamp_bits!=0);
    upload.begin();
    barrier(upload.cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
    for(unsigned i=0;i<7;++i){
        const auto n=i==w.out_binding?w.output:i==6?w.scratch:w.payload[i].size();
        buffers[i]=std::make_unique<Buffer>(g,n,false);
        if(i==w.out_binding||i==6)continue;
        staging[i]=std::make_unique<Buffer>(g,n,true);
        if(!w.payload[i].empty())std::memcpy(staging[i]->map,w.payload[i].data(),w.payload[i].size());
        VkBufferCopy copy{0,0,buffers[i]->size};vkCmdCopyBuffer(upload.cmd,staging[i]->buffer,buffers[i]->buffer,1,&copy);
    }
    upload.end();upload.run(VK_NULL_HANDLE,ready.p);
    // All writes are handed off using a semaphore, including on distinct
    // transfer/compute queue families. Buffer sharing is concurrent.
    const bool tensor=s.family==Family::tensor,mesh=s.family==Family::attention;
    const bool grouped=variant==Variant::grouped||variant==Variant::grouped_native;
    if(grouped)need(w.mesh.segments>0&&w.mesh.segments<=128&&
        (w.mesh.tokens+w.mesh.segments-1)/w.mesh.segments<=64,"grouped mesh tile extent");
    Program p(g,shaders,tensor?(variant==Variant::q6_reuse?"projection-q6-reuse.spv":"projection.spv"):
        mesh?(grouped?"mesh-grouped.spv":"mesh.spv"):"scalar.spv",
        mesh&&w.mesh.segments>1?(variant==Variant::original?"merge.spv":"merge-parallel.spv"):nullptr,
        buffers,tensor,w.projection.type);
    auto record_operation=[&](){
    vkCmdBindDescriptorSets(compute.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p.layout,0,1,&p.set,0,nullptr);
    vkCmdBindPipeline(compute.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p.pipe);
    if(tensor){
        auto push=w.projection;const u32 per=64/g.subgroup;
        for(u32 start=0;start<push.rows;){
            const auto count=u32(std::min<std::uint64_t>(push.rows-start,std::uint64_t(g.props.limits.maxComputeWorkGroupCount[0])*per));
            push.row0=start;vkCmdPushConstants(compute.cmd,p.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),&push);
            vkCmdDispatch(compute.cmd,(count+per-1)/per,1,1);start+=count;
        }
    }else if(mesh){
        vkCmdPushConstants(compute.cmd,p.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(w.mesh),&w.mesh);
        vkCmdDispatch(compute.cmd,grouped?w.mesh.kh:w.mesh.heads,w.mesh.segments,1);
        if(p.merge){
            barrier(compute.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
            vkCmdBindPipeline(compute.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p.merge);
            vkCmdDispatch(compute.cmd,w.mesh.heads,1,1);
        }
    }else{
        need(w.scalar.rows<=g.props.limits.maxComputeWorkGroupCount[0],"scalar dispatch limit");
        vkCmdPushConstants(compute.cmd,p.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(w.scalar),&w.scalar);vkCmdDispatch(compute.cmd,w.scalar.rows,1,1);
    }
    barrier(compute.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT);
    };
    // Wall time remains one operation per submission, no query bookkeeping.
    compute.begin();record_operation();compute.end();compute.run(ready.p);compute.run();
    std::vector<double> wall,gpu,batch_wall;
    for(unsigned pass=0;pass<3;++pass){
        const auto start=Clock::now();for(unsigned i=0;i<repeats;++i)compute.run();
        wall.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/repeats);
    }
    // Fresh command recording and a timestamp interval spanning a batch,
    // not one resubmitted timestamp pair per operation. Barriers preserve
    // WAW/RAW ordering for repeated use of the same resident buffers.
    for(unsigned pass=0;pass<3;++pass){
        compute.begin();
        if(queries.p){
            vkCmdResetQueryPool(compute.cmd,queries.p,0,2);
            vkCmdWriteTimestamp(compute.cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries.p,0);
        }
        for(unsigned i=0;i<repeats;++i)record_operation();
        if(queries.p)vkCmdWriteTimestamp(compute.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries.p,1);
        compute.end();
        const auto start=Clock::now();compute.run();
        batch_wall.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/repeats);
        if(queries.p){
            std::uint64_t ticks[4]{};
            auto status=vkGetQueryPoolResults(g.device,queries.p,0,2,sizeof(ticks),ticks,16,
                VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT|VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            if(status==VK_SUCCESS&&ticks[1]&&ticks[3]){
                const auto mask=g.timestamp_bits==64?UINT64_MAX:(std::uint64_t(1)<<g.timestamp_bits)-1;
                const auto us=double((ticks[2]-ticks[0])&mask)*g.props.limits.timestampPeriod/1000.0/repeats;
                if(std::isfinite(us)&&us>0&&us<=batch_wall.back()*1.05)gpu.push_back(us);
            }
        }
    }
    Buffer host(g,w.output,true);readback.begin();
    VkBufferCopy copy{0,0,buffers[w.out_binding]->size};vkCmdCopyBuffer(readback.cmd,buffers[w.out_binding]->buffer,host.buffer,1,&copy);
    barrier(readback.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);
    readback.end();readback.run();Timing t;t.wall=median(wall);t.gpu=gpu.size()==3?median(gpu):0;t.batch_wall=median(batch_wall);
    t.output.resize(w.output/4);std::memcpy(t.output.data(),host.map,w.output);return t;
}
struct Error {double rel=0,max=0;std::size_t exact=0,n=0,bad=0;};
static Error compare(const std::vector<float>& x,const std::vector<float>& y){
    need(x.size()==y.size(),"comparison extent");Error e;e.n=x.size();double sq=0,norm=0;
    for(std::size_t i=0;i<x.size();++i){
        float a=x[i],b=y[i];e.exact+=std::bit_cast<u32>(a)==std::bit_cast<u32>(b);
        if(!std::isfinite(a)||!std::isfinite(b)){if(!(std::isnan(a)&&std::isnan(b))&&a!=b)++e.bad;continue;}
        const double d=double(a)-b;e.max=std::max(e.max,std::abs(d));sq+=d*d;norm+=double(a)*a;
    }
    e.rel=std::sqrt(sq/std::max(norm,1e-30));return e;
}
static std::vector<float> floats(const Bytes& x){
    need(x.size()%4==0,"float payload");std::vector<float> a(x.size()/4);std::memcpy(a.data(),x.data(),x.size());return a;
}
static void decode_row(const Tensor& t,const Bytes& data,std::size_t row,float* out){
    const std::int64_t width=t.ne[0];
    const std::size_t stride=t.row_bytes();
    const auto* p=data.data()+row*stride;
    if(t.type==GGML_TYPE_F32)std::memcpy(out,p,std::size_t(width)*4);
    else{auto* traits=ggml_get_type_traits(t.type);need(traits&&traits->to_float,"model weight decoder");traits->to_float(p,out,width);}
}
struct Oracle {std::vector<std::size_t> indices;std::vector<float> values;};
static Oracle math_reference(const Sample& s,const Work& w){
    Oracle o;const auto& a=s.src[0];
    if(s.family==Family::tensor){
        const auto& p=w.projection;auto x=floats(w.payload[1]);std::vector<float> row(p.cols);
        // The full output, not a four-row sample, qualifies packed
        // arithmetic. Decode one row at a time to avoid a second dense
        // weight allocation. FP64 accumulation is outside the timing.
        o.indices.reserve(p.rows);o.values.reserve(p.rows);
        for(u32 r=0;r<p.rows;++r){
            decode_row(a,w.payload[0],r,row.data());double sum=0;
            for(u32 i=0;i<p.cols;++i)sum+=double(row[i])*x[i];o.indices.push_back(r);o.values.push_back(float(sum));
        }
    }else if(s.family==Family::scalar){
        auto x=floats(w.payload[0]);const auto& p=w.scalar;
        for(u32 r=0;r<p.rows;++r){
            double ss=0;for(u32 i=0;i<p.width;++i){const double v=x[std::size_t(r)*p.width+i];ss+=v*v;}
            const double scale=1/std::sqrt(ss/p.width+p.eps);
            for(u32 i=0;i<p.width;++i){auto at=std::size_t(r)*p.width+i;o.indices.push_back(at);o.values.push_back(float(x[at]*scale));}
        }
    }else{
        const auto& p=w.mesh;auto q=floats(w.payload[0]);
        std::vector<float> k(std::size_t(p.kh)*p.tokens*p.dk),v(std::size_t(p.vh)*p.tokens*p.dv);
        for(std::size_t i=0;i<std::size_t(p.kh)*p.tokens;++i)decode_row(s.src[1],w.payload[1],i,k.data()+i*p.dk);
        for(std::size_t i=0;i<std::size_t(p.vh)*p.tokens;++i)decode_row(s.src[2],w.payload[2],i,v.data()+i*p.dv);
        auto sinks=p.has_sink?floats(w.payload[4]):std::vector<float>{};
        for(u32 h=0;h<p.heads;++h){
            std::vector<double> scores(p.tokens,-INFINITY),num(p.dv);double m=p.has_sink?sinks[h]:-INFINITY;
            const auto kh=h/(p.heads/p.kh),vh=h/(p.heads/p.vh);
            for(u32 t=0;t<p.tokens;++t){
                float bias=ggml_fp16_to_fp32(load<ggml_fp16_t>(w.payload[3],2*(std::size_t(h%p.mh)*p.tokens+t)));
                if(bias==-INFINITY)continue;
                double dot=0;const auto* key=k.data()+(std::size_t(kh)*p.tokens+t)*p.dk;
                for(u32 d=0;d<p.dk;++d)dot+=double(q[std::size_t(h)*p.dk+d])*key[d];
                double score=dot*p.scale;if(p.softcap>0)score=p.softcap*std::tanh(score/p.softcap);score+=bias;
                scores[t]=score;m=std::max(m,score);
            }
            double mass=p.has_sink&&sinks[h]!=-INFINITY?std::exp(double(sinks[h])-m):0;
            for(u32 t=0;t<p.tokens;++t)if(scores[t]!=-INFINITY){
                double weight=std::exp(scores[t]-m);mass+=weight;const auto* value=v.data()+(std::size_t(vh)*p.tokens+t)*p.dv;
                for(u32 d=0;d<p.dv;++d)num[d]+=weight*value[d];
            }
            for(u32 d=0;d<p.dv;++d){o.indices.push_back(std::size_t(h)*p.dv+d);o.values.push_back(mass>0?float(num[d]/mass):std::numeric_limits<float>::quiet_NaN());}
        }
    }
    return o;
}
static Error against(const Oracle& o,const std::vector<float>& x){
    std::vector<float> selected;selected.reserve(o.indices.size());for(auto i:o.indices)selected.push_back(x.at(i));return compare(o.values,selected);
}
static unsigned number(const char* text,unsigned lo,unsigned hi){
    std::size_t used=0;const auto value=std::stoul(text,&used);need(used==std::strlen(text)&&value>=lo&&value<=hi,"argument range");return unsigned(value);
}
int main(int argc,char** argv)try{
    need(argc>=2&&argc<=5,"usage: roots-rax-vulkan-math MODEL.gguf [gpu_index=0] [repeats=20] [gpu_layers=999]");
    const unsigned index=argc>2?number(argv[2],0,15):0,repeats=argc>3?number(argv[3],3,200):20,layers=argc>4?number(argv[4],1,999):999;
    const auto shaders=fs::absolute(fs::path(argv[0])).parent_path();
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    need(index<unsigned(ggml_backend_vk_get_device_count()),"Vulkan model device unavailable");
    char description[256]{};ggml_backend_vk_get_device_description(int(index),description,sizeof(description));
    const auto devname="Vulkan"+std::to_string(index);ggml_backend_dev_t devices[]{ggml_backend_dev_by_name(devname.c_str()),nullptr};need(bool(devices[0]),"Vulkan device registration");
    Capture capture(ggml_backend_vk_buffer_type(index));
    {
        auto mp=llama_model_default_params();mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=int(layers);
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        need(bool(model),"real GGUF load failed");
        auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=128;cp.n_ubatch=128;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
        cp.cb_eval=Capture::eval;cp.cb_eval_user_data=&capture;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);need(bool(ctx),"model capture context");
        std::string text;for(unsigned i=0;i<40;++i)text+="A scientific experiment compares a control with a treatment. Memory stores observations; a later computation retrieves relevant observations, evaluates the evidence, and draws a conclusion. The engineer measures latency, bandwidth, and numerical error before optimizing the calculation. ";
        std::vector<llama_token> tokens(text.size()+64);auto* vocab=llama_model_get_vocab(model.get());
        int n=llama_tokenize(vocab,text.data(),int(text.size()),tokens.data(),int(tokens.size()),true,false);
        need(n>=1025,"model tokenizer corpus too short");
        unsigned position=0;
        auto feed=[&](unsigned count){
            int rc=llama_decode(ctx.get(),llama_batch_get_one(tokens.data()+position,int(count)));
            llama_synchronize(ctx.get());if(capture.failure)std::rethrow_exception(capture.failure);
            need(rc==0,"stock model capture decode");position+=count;
        };
        for(unsigned target:{64u,256u,1024u}){
            capture.active=false;
            while(position<target)feed(std::min(128u,target-position));
            capture.prefix=target;capture.active=true;feed(1);capture.active=false;
        }
    }
    // Only bounded operand snapshots survive; release the full model
    // before allocating independent replay buffers on the same GPU.
    std::cout<<"rax_vk_capture_summary tensor="<<capture.counts[0]<<" scalar="<<capture.counts[1]<<" mesh="<<capture.counts[2]
        <<" bytes="<<capture.bytes<<" model_released=yes"<<std::endl;
    need(!capture.samples.empty(),"no eligible actual model operands");
    Backend stock(index);Vulkan gpu(description);
    unsigned compared[3]{},wins[3]{},failures=0;
    for(const auto& s:capture.samples){
        try{
            const auto work=make_work(s);Stock reference(stock.p,s);const auto stock_us=reference.measure(repeats);
            const auto stock_out=reference.output(),captured=floats(s.output.bytes);
            const auto control=compare(captured,stock_out);
            const auto oracle=math_reference(s,work);const auto stock_math=against(oracle,stock_out);
            const bool control_ok=!control.bad&&control.rel<=1e-5;
            bool won=false;double best=std::numeric_limits<double>::infinity();std::string best_name="stock";
            u32 best_segments=0;double best_preparation=0;
            auto run=[&](const Work& candidate_work,Variant variant,double preparation_us=0.0){try{
            const auto result=candidate(gpu,shaders,s,candidate_work,repeats,variant);
            const auto error=compare(stock_out,result.output);
            const auto candidate_math=against(oracle,result.output);
            const bool math_ok=!error.bad&&!candidate_math.bad&&std::isfinite(candidate_math.rel)&&
                std::isfinite(stock_math.rel)&&candidate_math.rel<=std::max(1e-5,stock_math.rel+1e-4)&&
                oracle.values.size()==stock_out.size();
            // Compare wall submit-to-retirement timings, not a GPU-only
            // timestamp against the stock host API's elapsed time.
            const bool exact=error.exact==error.n&&!error.bad;
            const bool faster=stock_us>result.wall*1.03;
            if(control_ok&&math_ok&&faster){
                won=true;if(result.wall<best){best=result.wall;best_name=variant_name(variant);
                    best_segments=candidate_work.mesh.segments;best_preparation=preparation_us;}
            }
            std::cout<<"rax_vk_math family="<<label(s.family)<<" variant="<<variant_name(variant)<<" tensor="<<(s.family==Family::tensor?s.src[0].name:s.name)
                <<" prefix="<<s.prefix<<" shape="<<s.src[0].ne[0]<<'x'<<s.src[0].ne[1]<<'x'<<s.src[0].ne[2]
                <<" stock_wall_us="<<stock_us<<" rax_wall_us="<<result.wall<<" rax_batch_wall_us="<<result.batch_wall
                <<" rax_gpu_us="<<result.gpu<<" gpu_timestamp_available="<<(result.gpu>0?"yes":"no")
                <<" physical_kv_rows="<<work.mesh.tokens<<" evaluated_kv_rows="<<candidate_work.mesh.tokens<<" segments="<<candidate_work.mesh.segments
                <<" preparation_us="<<preparation_us<<" preparation_included_in_wall=no"
                <<" including_preparation_speedup="<<stock_us/(result.wall+preparation_us)
                <<" preparation_break_even_replays="<<(stock_us>result.wall?std::max(1.0,std::ceil(preparation_us/(stock_us-result.wall))):0.0)
                <<" wall_speedup="<<stock_us/result.wall<<" control_rel_l2="<<control.rel<<" control_ok="<<(control_ok?"yes":"no")
                <<" exact_vs_stock="<<error.exact<<'/'<<error.n<<" relative_l2="<<error.rel<<" max_abs="<<error.max<<" nonfinite_mismatch="<<error.bad
                <<" math_samples="<<oracle.values.size()<<" stock_vs_math_l2="<<stock_math.rel<<" rax_vs_math_l2="<<candidate_math.rel
                <<" math_ok="<<(math_ok?"yes":"no")<<" faster="<<(faster?"yes":"no")<<" bitwise="<<(exact?"yes":"no")
                <<" isolated_win="<<(control_ok&&math_ok&&faster?"yes":"no")<<std::endl;
            }catch(const std::exception& e){
                ++failures;std::cerr<<"rax_vk_variant_failed family="<<label(s.family)<<" variant="<<variant_name(variant)
                    <<" segments="<<candidate_work.mesh.segments<<" reason="<<e.what()<<std::endl;
            }};
            run(work,Variant::original);
            if(s.family==Family::tensor&&work.projection.type==GGML_TYPE_Q6_K)run(work,Variant::q6_reuse);
            if(s.family==Family::attention){
                if(grouped_eligible(work,gpu)){
                    auto native=work;mesh_segments(native,std::max(32u,(native.mesh.tokens+63u)/64u));
                    run(native,Variant::grouped_native);
                }
                const auto prepare_start=Clock::now();
                auto compact=compact_mesh(work);
                const auto prepare_us=std::chrono::duration<double,std::micro>(Clock::now()-prepare_start).count();
                mesh_segments(compact,(compact.mesh.tokens+31u)/32u);
                run(compact,Variant::compact,prepare_us);
                if(grouped_eligible(compact,gpu)){
                    // Sweep occupancy and tile width without changing
                    // the captured input or the mathematical reference.
                    const auto sparse=std::min(128u,std::max(1u,(compact.mesh.tokens+63u)/64u));
                    const auto wide=std::min(128u,std::max(sparse,32u));
                    mesh_segments(compact,sparse);run(compact,Variant::grouped,prepare_us);
                    if(wide!=sparse){mesh_segments(compact,wide);run(compact,Variant::grouped,prepare_us);}
                }
            }
            const unsigned f=unsigned(s.family);++compared[f];wins[f]+=won;
            std::cout<<"rax_vk_selected family="<<label(s.family)<<" name="<<s.name<<" prefix="<<s.prefix
                <<" variant="<<best_name<<" segments="<<best_segments<<" preparation_us="<<best_preparation
                <<" isolated_win="<<(won?"yes":"no")<<std::endl;
        }catch(const std::exception& e){++failures;std::cerr<<"rax_vk_math_sample_failed family="<<label(s.family)<<" reason="<<e.what()<<std::endl;}
    }
    std::cout<<"rax_vk_math_summary tensor="<<compared[0]<<" scalar="<<compared[1]<<" mesh="<<compared[2]
        <<" tensor_wins="<<wins[0]<<" scalar_wins="<<wins[1]<<" mesh_wins="<<wins[2]
        <<" failures="<<failures<<" production_enabled=no full_decoder_throughput_measured=no"<<std::endl;
    return failures||!compared[0]||!compared[1]||!compared[2]?2:0;
}catch(const std::exception& e){std::cerr<<"roots-rax-vulkan-math: "<<e.what()<<std::endl;return 1;}
