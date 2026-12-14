#include <roots/dma.hpp>
#include <roots/projection.hpp>
#include <roots/rax.hpp>
#include <iostream>
#ifdef ROOTS_MOBILE_VULKAN
#include <roots/vulkan.hpp>
#endif
namespace rt=roots::runtime;namespace mem=roots::memory;namespace m=rt::mixed;
static void check(bool ok){if(!ok)throw std::runtime_error("native DMA/assembly parity");}
static void run(mem::fabric& owner,const std::string& endpoint,m::TensorProvider& provider,bool native_copy){
    auto x=owner.allocate(endpoint,128),w=owner.allocate(endpoint,36),y=owner.allocate(endpoint,8);
    auto x2=owner.allocate(endpoint,128);
    float input[32];for(auto& v:input)v=1;
    uint8_t q[36]{};q[1]=q[19]=0x3c;
    std::fill(q+2,q+18,uint8_t(0x99));std::fill(q+20,q+36,uint8_t(0x77));
    rt::dma::read_range(owner,x,128,[&](uint64_t at,void* dst,uint64_t n){
        std::memcpy(dst,reinterpret_cast<const uint8_t*>(input)+at,size_t(n));});
    owner.upload(w,q,sizeof(q));
    auto moved=rt::dma::move(owner,x,x2,128);check(moved.moved==128);
    if(native_copy)check(moved.provider_copy);
    auto op=rt::projection(2,32,rt::isa::dtype::q4_0);
    rt::Runtime runtime;
    std::vector<m::Binding> b{rt::dma::bind(1,x2,128,false),rt::dma::bind(2,w,36,false),rt::dma::bind(3,y,8,true)};
    auto stats=rt::dma::run(runtime,owner,{op},b,provider);
    float out[2];owner.download(y,out,8);
    check(stats.completed==1&&out[0]==32&&out[1]==-32);
    for(auto a:{x,x2,w,y})owner.release(a);
    // The same existing RCP and RCT instructions execute in ordinary RAM.
    auto packed=runtime.execute(rt::rcp::pack_u32{256},std::vector<rt::rcp::word>(256,19));
    check(runtime.execute(rt::rcp::unpack_u32{0,1},packed)==std::vector<rt::rcp::word>(256,19));
    auto a=rt::rct::pack(std::vector<rt::rct::I>{-2,3,1},1,4);
    auto c=rt::rct::pack(std::vector<rt::rct::I>{4,-1,2},-1,4);
    auto d=runtime.execute(rt::compressed_isa::dot_instruction{4},a.get(),c.get());
    check(d.coefficient==-9&&d.exponent==0);
    std::cout<<"roots_dma_assembly=yes endpoint="<<endpoint<<" native_copy="<<(moved.provider_copy?"yes":"no")
        <<" q4_0_parity=yes rcp_parity=yes rct_parity=yes gpu_compute=no\n";
}
#ifdef ROOTS_MOBILE_VULKAN
static int vulkan(){
    VkInstance instance=VK_NULL_HANDLE;VkDevice device=VK_NULL_HANDLE;
    struct Cleanup{VkInstance& i;VkDevice& d;~Cleanup(){if(d)vkDestroyDevice(d,nullptr);if(i)vkDestroyInstance(i,nullptr);}} cleanup{instance,device};
    VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;app.apiVersion=VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
    auto status=vkCreateInstance(&ci,nullptr,&instance);if(status==VK_ERROR_INCOMPATIBLE_DRIVER)return 77;mem::vk_check(status);
    uint32_t n=0;mem::vk_check(vkEnumeratePhysicalDevices(instance,&n,nullptr));if(!n)return 77;
    std::vector<VkPhysicalDevice> devices(n);mem::vk_check(vkEnumeratePhysicalDevices(instance,&n,devices.data()));
    VkPhysicalDevice physical=VK_NULL_HANDLE;uint32_t family=0;
    for(auto p:devices){
        VkPhysicalDeviceMemoryProperties mp{};vkGetPhysicalDeviceMemoryProperties(p,&mp);
        const auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        bool coherent=false;for(uint32_t j=0;j<mp.memoryTypeCount;++j)coherent|=(mp.memoryTypes[j].propertyFlags&flags)==flags;
        if(!coherent)continue;
        uint32_t count=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&count,nullptr);std::vector<VkQueueFamilyProperties> qs(count);
        vkGetPhysicalDeviceQueueFamilyProperties(p,&count,qs.data());
        for(uint32_t j=0;j<count;++j)if(qs[j].queueCount&&(qs[j].queueFlags&VK_QUEUE_COMPUTE_BIT)){physical=p;family=j;break;}
        if(physical)break;
    }
    if(!physical)return 77;
    float priority=1;VkDeviceQueueCreateInfo q{};q.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;q.queueFamilyIndex=family;q.queueCount=1;q.pQueuePriorities=&priority;
    VkDeviceCreateInfo dc{};dc.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&q;
    mem::vk_check(vkCreateDevice(physical,&dc,nullptr,&device));
    VkQueue queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,family,0,&queue);
    {mem::fabric owner;rt::dma::map_vulkan(owner,"vk",physical,device,queue,family,1u<<20);
    rt::dma::MappedVulkanReference provider(device,"vk");run(owner,"vk",provider,true);}
    return 0;
}
#endif
int main(int argc,char** argv)try{
    if(argc==2&&std::string(argv[1])=="vulkan"){
#ifdef ROOTS_MOBILE_VULKAN
        return vulkan();
#else
        return 77;
#endif
    }
    if(argc!=1)return 1;
    mem::fabric owner;rt::dma::map_ram(owner,"ram",1u<<20);rt::MixedRaxCpuProvider cpu;run(owner,"ram",cpu,false);check(cpu.rax_calls()==1);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
