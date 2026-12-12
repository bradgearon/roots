#include "roots/mesh.hpp"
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
        if(argc>5){std::cerr<<"usage: roots-memory-readback-bench [gpu-index=0] [object-MiB=256] [chunk-MiB=16] [depth=2]\n";return 2;}
        const auto index=argc>1?number(argv[1]):0,object_mib=argc>2?number(argv[2]):256,
            chunk_mib=argc>3?number(argv[3]):16,depth=argc>4?number(argv[4]):2;
        if(!object_mib||object_mib>2048||!chunk_mib||chunk_mib>64||!depth||depth>8||chunk_mib*depth>256)
            throw std::invalid_argument("object 1..2048 MiB, chunk 1..64 MiB, depth 1..8, staging <=256 MiB");
        const bytes n=object_mib*MiB;
        gpu g;g.open(index);
        auto start=clock_type::now();
        auto rb=std::make_shared<vulkan_readback_context>(g.physical,g.device,g.queue,g.family,chunk_mib*MiB,static_cast<unsigned>(depth));
        std::cout<<"setup_ms="<<ms(start)<<" object_bytes="<<n<<" staging_bytes="<<rb->staging_bytes()<<" chunk_mib="<<chunk_mib<<" depth="<<depth<<"\n";
        mesh m(64*MiB);
        m.add_device("gpu",std::make_shared<segmented_provider>(std::make_shared<vulkan_provider>(g.physical,g.device,rb),256*MiB),n);
        m.add_device("ram",std::make_shared<ram_provider>(),n);
        auto h=m.allocate("gpu",n);
        // Deterministic non-repeating fixture. Upload is preparation only;
        // no timings for existing RAM, disk or GPU write paths.
        std::vector<unsigned char> expected(host_size(n)),out(host_size(n));
        uint32_t rng=0x8123abcd;
        for(auto& v:expected){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;v=static_cast<unsigned char>(rng);}
        m.upload(h,0,expected.data(),expected.size());
        std::vector<bytes> requests={4096,65536,2*MiB,32*MiB,n};
        std::sort(requests.begin(),requests.end());requests.erase(std::unique(requests.begin(),requests.end()),requests.end());
        for(auto k:requests){
            if(k>n)continue;
            const unsigned repeats=k<=65536?32:k<=2*MiB?12:3;
            std::vector<double> samples;
            auto before=rb->stats();
            for(unsigned rep=0;rep<repeats;++rep){
                const bytes offset=k==n?0:((bytes(rep)*104729)%(1+(n-k)/4096))*4096;
                for(bytes i=0;i<k;++i)out[host_size(i)]=static_cast<unsigned char>(~expected[host_size(offset+i)]);
                start=clock_type::now();m.download(h,offset,out.data(),host_size(k));samples.push_back(ms(start));
                if(std::memcmp(expected.data()+host_size(offset),out.data(),host_size(k)))throw std::runtime_error("readback mismatch");
            }
            auto after=rb->stats();
            if(after.copied-before.copied!=k*repeats)throw std::runtime_error("not all bytes used GPU readback");
            std::sort(samples.begin(),samples.end());
            double median=samples[samples.size()/2];double p95=samples[(samples.size()*95+99)/100-1];
            std::cout<<std::fixed<<std::setprecision(4)<<"readback bytes="<<k<<" repeats="<<repeats<<" median_us="<<median*1000<<" p95_us="<<p95*1000<<" GBps="<<(median>0?double(k)/median/1e6:0);
            print_delta(before,after);std::cout<<" verified=yes\n";
        }
        // Actual mesh migration, which also includes RAM allocation and the
        // generic fabric staging copy. No timing of any other route.
        auto before=rb->stats();start=clock_type::now();m.migrate(h,"ram");auto elapsed=ms(start);auto after=rb->stats();
        if(after.copied-before.copied!=n||m.where(h).device!="ram"||m.device_stats("gpu").allocated)
            throw std::runtime_error("migration route/accounting mismatch");
        m.download(h,0,out.data(),out.size());if(out!=expected)throw std::runtime_error("migration mismatch");
        std::cout<<"migration gpu_to_ram bytes="<<n<<" ms="<<elapsed<<" GBps="<<(elapsed>0?double(n)/elapsed/1e6:0);
        print_delta(before,after);std::cout<<" verified=yes\n";
        m.release(h);
        std::cout<<"ram_allocated="<<m.device_stats("ram").allocated<<" gpu_allocated="<<m.device_stats("gpu").allocated<<" native_p2p_qualified=false\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
