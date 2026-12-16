#include "roots/mesh.hpp"
#include "windows-page-pool.h"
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
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        vk_check(vkCreateDevice(physical,&di,nullptr,&device));vkGetDeviceQueue(device,family,0,&queue);
        std::cout<<"gpu="<<props.deviceName<<" index="<<index<<"\n";
    }
};
static void print_delta(const vulkan_readback_context::metrics& a,const vulkan_readback_context::metrics& b){
    std::cout<<" gpu_bytes="<<b.copied-a.copied<<" submits="<<b.submissions-a.submissions
             <<" submit_ms="<<b.submit_ms-a.submit_ms<<" wait_ms="<<b.wait_ms-a.wait_ms<<" host_copy_ms="<<b.memcpy_ms-a.memcpy_ms;
}
int wmain(int argc,wchar_t** argv){
    try{
        if(argc>4){std::cerr<<"usage: roots-memory-destination-bench [gpu-index=0] [object-MiB=256] [repeats=3]\n";return 2;}
        auto index=argc>1?number(argv[1]):0,mib=argc>2?number(argv[2]):256,repeats=argc>3?number(argv[3]):3;
        if(!mib||mib>2048||!repeats||repeats>10)throw std::invalid_argument("object 1..2048 MiB, repeats 1..10");
        const bytes n=mib*MiB;
        gpu g;g.open(index);
        auto rb=std::make_shared<vulkan_readback_context>(g.physical,g.device,g.queue,g.family,16*MiB,4);
        // Independent allocations, zeroed on release before returning to pool.
        auto pool=std::make_shared<windows_page_pool>(n,n);
        mesh m(64*MiB);
        m.add_device("gpu",std::make_shared<segmented_provider>(std::make_shared<vulkan_provider>(g.physical,g.device,rb),256*MiB),n);
        m.add_device("vector",std::make_shared<ram_provider>(),n);
        m.add_device("pool",pool,n);
        // Validate actual alignment, exact-size reuse, cleared contents,
        // and budget accounting before measuring. No legacy speed sweep.
        {
            auto a=pool->allocate(4096);
            auto* p=a->mapped_write(0,4096);
            if(reinterpret_cast<uintptr_t>(p)%pool->page_size())throw std::runtime_error("page alignment");
            std::memset(p,0xa5,4096);a.reset();
            auto b=pool->allocate(4096);
            if(b->mapped_write(0,4096)!=p)throw std::runtime_error("pool did not reuse block");
            unsigned char zero[4096]{},out[4096];b->read(0,out,4096);
            if(std::memcmp(zero,out,4096))throw std::runtime_error("pool not scrubbed");
            b.reset();pool->trim();
            if(pool->stats().reserved)throw std::runtime_error("pool trim failed");
        }
        std::vector<unsigned char> expected(host_size(n)),verify(host_size(std::min(n,4*MiB)));
        uint32_t rng=0x8123abcd;
        for(auto& v:expected){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;v=static_cast<unsigned char>(rng);}
        auto run=[&](const char* label,const char* dest,unsigned trial){
            // Fixture upload excluded; deliberately vary the bytes between
            // trials so a previously cached destination cannot pass by accident.
            for(auto& v:expected)v^=0xff;
            auto h=m.allocate("gpu",n);m.upload(h,0,expected.data(),expected.size());
            auto pb=pool->stats();auto before=rb->stats();mesh::migration_metrics detail{};
            auto start=clock_type::now();m.migrate(h,dest,&detail);auto total=ms(start);
            auto after=rb->stats();auto pa=pool->stats();
            if(detail.replication.direct_host_bytes!=n||detail.replication.staged_bytes||
               after.copied-before.copied!=n||m.device_stats("gpu").allocated||m.where(h).device!=dest)
                throw std::runtime_error("direct destination/accounting mismatch");
            for(bytes at=0;at<n;){auto k=host_size(std::min<bytes>(verify.size(),n-at));
                m.download(h,at,verify.data(),k);
                if(std::memcmp(expected.data()+host_size(at),verify.data(),k))throw std::runtime_error("destination data mismatch");
                at+=k;
            }
            start=clock_type::now();m.release(h);const auto release=ms(start);
            auto end=pool->stats();
            if(m.device_stats(dest).allocated||end.live)throw std::runtime_error("live allocations after release");
            std::cout<<std::fixed<<std::setprecision(4)<<"destination="<<label<<" trial="<<trial<<" bytes="<<n
                <<" total_ms="<<total<<" GBps="<<(total>0?double(n)/total/1e6:0)
                <<" allocation_ms="<<detail.replication.allocation_ms<<" transfer_ms="<<detail.replication.transfer_ms
                <<" source_release_ms="<<detail.source_release_ms<<" destination_release_ms="<<release
                <<" direct_host_bytes="<<detail.replication.direct_host_bytes<<" fabric_staged_bytes="<<detail.replication.staged_bytes
                <<" pool_fresh="<<pa.fresh-pb.fresh<<" pool_reused="<<pa.reused-pb.reused
                <<" pool_cached_bytes="<<end.cached<<" scrubbed_bytes="<<end.scrubbed-pa.scrubbed;
            print_delta(before,after);std::cout<<" verified=yes\n";
            if(std::string(label)=="pool_fresh"&&pa.fresh-pb.fresh!=1)throw std::runtime_error("expected fresh pool allocation");
            if(std::string(label)=="pool_reused"&&pa.reused-pb.reused!=1)throw std::runtime_error("expected reused pool allocation");
        };
        for(unsigned i=1;i<=repeats;++i){
            run("vector_fresh","vector",i);
            pool->trim();if(pool->stats().reserved)throw std::runtime_error("pool trim failed");
            run("pool_fresh","pool",i);
            run("pool_reused","pool",i);
        }
        auto trimmed=m.trim("pool");
        std::cout<<"trimmed_bytes="<<trimmed<<" pool_reserved="<<pool->stats().reserved<<" gpu_allocated="<<m.device_stats("gpu").allocated<<" native_p2p_qualified=false\n";
        if(pool->stats().reserved)throw std::runtime_error("pool trim failed");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
