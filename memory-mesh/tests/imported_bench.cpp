#include "roots/mesh.hpp"
#include "vulkan-imported-ram.h"
#include "roots/policy.hpp"
#include "vulkan-provider.h"
#include "segmented-provider.h"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
using namespace roots::memory;
using clock_type=std::chrono::steady_clock;
static double ms(clock_type::time_point start){return std::chrono::duration<double,std::milli>(clock_type::now()-start).count();}
static bytes number(const wchar_t* p){
    bytes n=0;if(!*p)throw std::invalid_argument("empty number");
    for(;*p;++p){if(*p<L'0'||*p>L'9'||n>(UINT64_MAX-bytes(*p-L'0'))/10)throw std::invalid_argument("invalid number");n=n*10+bytes(*p-L'0');}return n;
}
struct gpu {
    VkInstance instance=VK_NULL_HANDLE;
    VkPhysicalDevice physical=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    VkQueue queue=VK_NULL_HANDLE;uint32_t family=UINT32_MAX;
    ~gpu(){if(device){vkDeviceWaitIdle(device);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr);}
    void open(bytes index){
        VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
        vk_check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=0;vk_check(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        if(index>=count)throw std::runtime_error("Vulkan device index");
        std::vector<VkPhysicalDevice> devices(count);vk_check(vkEnumeratePhysicalDevices(instance,&count,devices.data()));
        if(index>=count)throw std::runtime_error("Vulkan enumeration changed");
        physical=devices[host_size(index)];
        VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);
        if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)throw std::runtime_error("Select discrete Vulkan GPU");
        uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,nullptr);
        std::vector<VkQueueFamilyProperties> queues(n);vkGetPhysicalDeviceQueueFamilyProperties(physical,&n,queues.data());
        family=UINT32_MAX;for(uint32_t i=0;i<n;++i)if(queues[i].queueCount&&(queues[i].queueFlags&(VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT))){family=i;break;}
        if(family==UINT32_MAX)throw std::runtime_error("No graphics/compute queue");
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        uint32_t extension_count=0;vk_check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extension_count,nullptr));
        std::vector<VkExtensionProperties> extensions(extension_count);
        vk_check(vkEnumerateDeviceExtensionProperties(physical,nullptr,&extension_count,extensions.data()));
        const char* extension=VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        bool supported=false;for(const auto& e:extensions)if(std::strcmp(e.extensionName,extension)==0)supported=true;
        if(!supported)throw std::runtime_error("VK_EXT_external_memory_host unavailable");
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&extension;
        vk_check(vkCreateDevice(physical,&di,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
        std::cout<<"gpu="<<props.deviceName<<" index="<<index<<"\n";
    }
};
int wmain(int argc,wchar_t** argv){
    try{
        if(argc>4){std::cerr<<"usage: roots-memory-imported-bench [gpu-index=0] [object-MiB=256] [repeats=4]\n";return 2;}
        const auto index=argc>1?number(argv[1]):0,mib=argc>2?number(argv[2]):256,repeats=argc>3?number(argv[3]):4;
        if(!mib||mib>2048||repeats<2||repeats>10)throw std::invalid_argument("object 1..2048 MiB, repeats 2..10");
        const bytes n=mib*MiB,segment=std::min(n,256*MiB),gpu_budget=((n+segment-1)/segment)*segment;
        gpu g;g.open(index);
        auto start=clock_type::now();
        auto ram=std::make_shared<vulkan_imported_ram_pool>(g.physical,g.device,g.queue,g.family,n,n);
        auto slabs=std::make_shared<arena_provider>(std::make_shared<vulkan_provider>(g.physical,g.device),segment,gpu_budget);
        mesh m;
        m.add_device("gpu",std::make_shared<segmented_provider>(slabs,segment),n);
        m.add_device("imported",ram,n);
        std::cout<<"setup_ms="<<ms(start)<<" object_bytes="<<n<<" gpu_arena_budget_bytes="<<gpu_budget<<"\n";
        std::vector<unsigned char> expected(host_size(n)),verify(host_size(std::min(n,4*MiB)));
        uint32_t rng=0x8123abcd;
        for(auto& v:expected){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;v=static_cast<unsigned char>(rng);}
        for(unsigned trial=1;trial<=repeats;++trial){
            // Change every byte each run. GPU upload is preparation, not a
            // bandwidth benchmark. The source's arena stays cached.
            for(auto& v:expected)v^=static_cast<unsigned char>(trial);
            const auto gb=slabs->stats();start=clock_type::now();
            auto h=m.allocate("gpu",n);const auto gpu_acquire=ms(start);const auto ga=slabs->stats();
            m.upload(h,0,expected.data(),expected.size());
            const auto before=ram->stats();mesh::migration_metrics detail{};
            start=clock_type::now();m.migrate(h,"imported",&detail);const auto total=ms(start);
            const auto after=ram->stats();const auto gr=slabs->stats();
            if(!detail.replication.provider_copy||detail.replication.direct_host_bytes||detail.replication.staged_bytes||
               after.gpu_bytes-before.gpu_bytes!=n||after.submissions-before.submissions!=1||
               m.where(h).device!="imported"||m.device_stats("gpu").allocated||gr.live||
               gr.reserved!=ga.reserved||gr.slabs!=ga.slabs)
                throw std::runtime_error("GPU copy or arena accounting mismatch");
            if(trial==1){
                if(after.fresh-before.fresh!=1||gb.reserved||!ga.reserved)throw std::runtime_error("expected fresh allocations");
            }else{
                if(after.reused-before.reused!=1||after.fresh!=before.fresh||ga.reserved!=gb.reserved||ga.slabs!=gb.slabs)
                    throw std::runtime_error("expected cached host registration and GPU arena reuse");
            }
            for(bytes at=0;at<n;){
                auto k=host_size(std::min<bytes>(verify.size(),n-at));
                m.download(h,at,verify.data(),k);
                if(std::memcmp(expected.data()+host_size(at),verify.data(),k))throw std::runtime_error("imported destination mismatch");
                at+=k;
            }
            start=clock_type::now();m.release(h);const auto release=ms(start);
            const auto end=ram->stats();
            if(end.live||end.cached!=n||m.device_stats("imported").allocated||end.scrubbed-after.scrubbed!=n)
                throw std::runtime_error("imported pool release mismatch");
            std::cout<<std::fixed<<std::setprecision(4)<<"mode="<<(trial==1?"fresh":"reused")<<" trial="<<trial<<" bytes="<<n
                <<" total_ms="<<total<<" GBps="<<(total>0?double(n)/total/1e6:0)
                <<" allocation_ms="<<detail.replication.allocation_ms<<" transfer_ms="<<detail.replication.transfer_ms
                <<" transfer_GBps="<<(detail.replication.transfer_ms>0?double(n)/detail.replication.transfer_ms/1e6:0)
                <<" gpu_acquire_ms="<<gpu_acquire<<" source_release_ms="<<detail.source_release_ms<<" destination_release_ms="<<release
                <<" gpu_bytes="<<after.gpu_bytes-before.gpu_bytes<<" submits="<<after.submissions-before.submissions
                <<" submit_ms="<<after.submit_ms-before.submit_ms<<" wait_ms="<<after.wait_ms-before.wait_ms
                <<" application_payload_copy_bytes=0 fabric_staged_bytes=0"
                <<" import_fresh="<<after.fresh-before.fresh<<" import_reused="<<after.reused-before.reused
                <<" host_committed_bytes="<<end.committed<<" imported_bytes="<<end.imported<<" host_cached_bytes="<<end.cached
                <<" gpu_arena_reserved="<<gr.reserved<<" gpu_slabs="<<gr.slabs
                <<" gpu_new_slab_bytes="<<ga.reserved-gb.reserved<<" scrubbed_bytes="<<end.scrubbed-after.scrubbed
                <<" verified=yes\n";
        }
        start=clock_type::now();const auto host_trim=m.trim("imported"),gpu_trim=m.trim("gpu");
        auto end=ram->stats();auto end_gpu=slabs->stats();
        std::cout<<"host_trimmed="<<host_trim<<" gpu_trimmed="<<gpu_trim<<" trim_ms="<<ms(start)
                 <<" host_reserved="<<end.reserved<<" host_committed="<<end.committed<<" gpu_reserved="<<end_gpu.reserved
                 <<" native_p2p_qualified=false\n";
        if(end.reserved||end.committed||end_gpu.reserved)throw std::runtime_error("pool trim failed");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
