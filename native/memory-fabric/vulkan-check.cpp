#include "vulkan-provider.h"
#include "arena-provider.h"
#include "segmented-provider.h"
#include "vulkan-copy.h"
#include "storage-array-vulkan.h"
#include <iostream>
using namespace roots::memory;
int main() {
    VkInstance instance=VK_NULL_HANDLE;VkDevice device=VK_NULL_HANDLE;
    int result=1;
    try {
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        auto rc=vkCreateInstance(&ci,nullptr,&instance);
        if(rc==VK_ERROR_INCOMPATIBLE_DRIVER) return 77;
        vk_check(rc);
        uint32_t count=0;vk_check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        if(!count) {vkDestroyInstance(instance,nullptr);return 77;}
        std::vector<VkPhysicalDevice> physical(count);vk_check(vkEnumeratePhysicalDevices(instance,&count,physical.data()));
        VkPhysicalDevice selected=VK_NULL_HANDLE;uint32_t queue=0;
        for(auto p:physical) {
            VkPhysicalDeviceMemoryProperties m{};vkGetPhysicalDeviceMemoryProperties(p,&m);
            const auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            bool suitable=false;for(uint32_t i=0;i<m.memoryTypeCount;++i) if((m.memoryTypes[i].propertyFlags&flags)==flags)suitable=true;
            if(!suitable) continue;
            uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&n,nullptr);
            std::vector<VkQueueFamilyProperties> q(n);vkGetPhysicalDeviceQueueFamilyProperties(p,&n,q.data());
            for(uint32_t i=0;i<n;++i)if(q[i].queueCount&&(q[i].queueFlags&VK_QUEUE_COMPUTE_BIT)){selected=p;queue=i;break;}
            if(selected)break;
        }
        if(!selected){vkDestroyInstance(instance,nullptr);return 77;}
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qi.queueFamilyIndex=queue;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        vk_check(vkCreateDevice(selected,&di,nullptr,&device));
        {
            fabric f;f.add_device("vk",std::make_shared<vulkan_provider>(selected,device),16*1024*1024);
            auto a=f.allocate("vk",1024*1024);
            std::vector<unsigned char> in(1024*1024),out(in.size());for(size_t i=0;i<in.size();++i)in[i]=static_cast<unsigned char>((i*13+i/4096)%251);
            f.upload(a,in.data(),in.size());f.download(a,out.data(),out.size());if(in!=out)throw std::runtime_error("Vulkan byte mismatch");
            f.with_allocation(a,in.size(),[](allocation& b,bytes,bytes){if(!dynamic_cast<vulkan_allocation&>(b).buffer())throw std::runtime_error("missing buffer");});
            auto released=f.release_and_trim(a);
            if(released.logical_released!=in.size()||released.cached_capacity_trimmed||f.stats("vk").allocated)throw std::runtime_error("dedicated release accounting");
            auto arena=std::make_shared<arena_provider>(std::make_shared<vulkan_provider>(selected,device),4*1024*1024,8*1024*1024);
            f.add_device("pooled",arena,8*1024*1024);
            auto x=f.allocate("pooled",in.size()),y=f.allocate("pooled",in.size());
            f.upload(y,in.data(),in.size());
            if(f.release_and_trim(x).cached_capacity_trimmed!=0)throw std::runtime_error("trim freed a live slab");
            f.download(y,out.data(),out.size());if(in!=out)throw std::runtime_error("live neighbor damaged");
            if(f.release_and_trim(y).cached_capacity_trimmed!=4*1024*1024||arena->stats().reserved)throw std::runtime_error("empty Vulkan slab retained");
            auto segmented=std::make_shared<segmented_provider>(std::make_shared<vulkan_provider>(selected,device),256*1024);
            f.add_device("segmented",segmented,8*1024*1024);
            auto z=f.allocate("segmented",in.size());
            f.upload(z,in.data(),in.size());f.download(z,out.data(),out.size());
            if(in!=out)throw std::runtime_error("segmented Vulkan round trip");
            f.with_allocation(z,in.size(),[](allocation& a,bytes o,bytes n){
                unsigned count=0;
                a.visit_spans(o,n,[&](allocation& p,bytes,bytes k){if(!dynamic_cast<vulkan_allocation&>(p).buffer()||k!=256*1024)throw std::runtime_error("native segment");++count;});
                if(count!=4)throw std::runtime_error("segment count");
            });
            VkQueue native_queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,queue,0,&native_queue);
            vulkan_copy_context copies(device,native_queue,queue);
            auto target=f.allocate("segmented",in.size());
            // Different segment boundaries in the source and destination.
            if(!copies.copy(f,z,target,in.size()))throw std::runtime_error("native segmented copy unavailable");
            f.download(target,out.data(),out.size());
            if(in!=out)throw std::runtime_error("native segmented copy mismatch");
            if(copies.copy(f,z,fabric::offset(z,4),in.size()-4))throw std::runtime_error("overlap accepted");
            if(copies.copy(f,fabric::offset(z,1),target,in.size()-4))throw std::runtime_error("unaligned copy accepted");
            f.release(target);f.release(z);
            {
                namespace ap=roots::memory::array_pipe;
                auto destination=f.allocate("vk",in.size());
                auto consumer=f.allocate("vk",in.size());
                VkBuffer buffer=VK_NULL_HANDLE;
                f.with_allocation(destination,in.size(),[&](allocation& a,bytes,bytes){buffer=dynamic_cast<vulkan_allocation&>(a).buffer();});
                auto submission=std::make_shared<std::mutex>();
                std::promise<void> later;auto allowed=later.get_future().share();
                const bytes half=in.size()/2;
                ap::source src{in.size(),[&](bytes at,void* p,size_t n){
                    if(at>=half)allowed.wait();
                    std::memcpy(p,in.data()+host_size(at),n);
                }};
                auto sink=ap::to_vulkan(selected,device,native_queue,queue,buffer,in.size(),submission,256*1024);
                ap::pipe pipe(std::move(src),std::move(sink),[&](bytes at,const void* p,size_t n){
                    if(std::memcmp(p,in.data()+host_size(at),n))throw std::runtime_error("Vulkan array source mismatch");
                },{{0,0,half,0},{half,half,half,1}},256*1024);
                auto producer=std::async(std::launch::async,[&]{pipe.run();});
                bool released=false;
                try{
                    if(!pipe.wait_for({0},std::chrono::seconds(30))||pipe.ready({1}))throw std::runtime_error("Vulkan array first admission");
                    {
                        std::lock_guard<std::mutex> lock(*submission);
                        if(!copies.copy(f,destination,consumer,half))throw std::runtime_error("Vulkan array consumer copy");
                    }
                    f.download(consumer,out.data(),host_size(half));
                    if(!std::equal(out.begin(),out.begin()+host_size(half),in.begin())||pipe.ready({1}))
                        throw std::runtime_error("Vulkan array first parity");
                    later.set_value();released=true;producer.get();
                    if(!pipe.ready({0,1}))throw std::runtime_error("Vulkan array final admission");
                    {
                        std::lock_guard<std::mutex> lock(*submission);
                        if(!copies.copy(f,destination,consumer,in.size()))throw std::runtime_error("Vulkan array final copy");
                    }
                    f.download(consumer,out.data(),out.size());
                    if(in!=out)throw std::runtime_error("Vulkan array final parity");
                    std::cout<<"vulkan_array_pipe=yes first_range_consumed_while_later_pending=yes byte_parity=yes compute_queue_barrier=yes\n";
                }catch(...){pipe.cancel();if(!released)later.set_value();if(producer.valid())try{producer.get();}catch(...){}throw;}
                f.release(consumer);f.release(destination);
            }
        }
        std::cout<<"Vulkan mapped allocation and byte round-trip passed (not GPU readback or peer DMA qualification)\n";result=0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";}
    if(device)vkDestroyDevice(device,nullptr);
    if(instance)vkDestroyInstance(instance,nullptr);
    return result;
}
