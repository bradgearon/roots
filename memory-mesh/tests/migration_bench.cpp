#include "roots/file_provider.hpp"
#include "windows-ingress.h"
#ifdef ROOTS_MESH_VULKAN
#include "vulkan-provider.h"
#include "segmented-provider.h"
#endif
#include <chrono>
#include <iostream>
#include <fstream>
using namespace roots::memory;
using clock_type=std::chrono::steady_clock;
static double ms(clock_type::time_point start){return std::chrono::duration<double,std::milli>(clock_type::now()-start).count();}
static bytes number(const wchar_t* p){
    bytes n=0;if(!*p)throw std::invalid_argument("empty number");
    for(;*p;++p){if(*p<L'0'||*p>L'9'||n>(UINT64_MAX-bytes(*p-L'0'))/10)throw std::invalid_argument("invalid number");n=n*10+bytes(*p-L'0');}return n;
}
static unsigned char pattern(bytes offset){return static_cast<unsigned char>((offset*13+offset/4096)%251);}
struct fixture {
    std::filesystem::path path;
    explicit fixture(const std::filesystem::path& dir){
        wchar_t name[MAX_PATH]{};
        if(!GetTempFileNameW(dir.c_str(),L"rmm",0,name))throw std::runtime_error("GetTempFileNameW failed");
        path=name;
    }
    ~fixture(){std::error_code ec;std::filesystem::remove(path,ec);}
};
#ifdef ROOTS_MESH_VULKAN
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
#endif
int wmain(int argc,wchar_t** argv){
    try{
        if(argc>4){std::cerr<<"usage: roots-memory-migration-bench [MiB=64] [gpu-index|-] [local-directory]\n";return 2;}
        const bytes size_mib=argc>1?number(argv[1]):64;
        if(!size_mib||size_mib>4096)throw std::invalid_argument("choose 1..4096 MiB");
        const bytes n=size_mib*MiB;
        const bool use_gpu=argc>2&&std::wstring(argv[2])!=L"-";
#ifndef ROOTS_MESH_VULKAN
        if(use_gpu)throw std::runtime_error("reconfigure with ROOTS_MEMORY_MESH_VULKAN=ON");
#else
        gpu g;if(use_gpu)g.open(number(argv[2]));
#endif
        const auto dir=argc>3?std::filesystem::path(argv[3]):std::filesystem::temp_directory_path()/L"RootsMemoryMeshBench";
        std::filesystem::create_directories(dir);
        fixture source(dir);
        std::vector<unsigned char> buffer(host_size(std::min(n,MiB)));
        {
            std::ofstream out(source.path,std::ios::binary|std::ios::trunc);
            for(bytes at=0;at<n;at+=buffer.size()){
                for(size_t i=0;i<buffer.size();++i)buffer[i]=pattern(at+i);
                if(!out.write(reinterpret_cast<const char*>(buffer.data()),buffer.size()))throw std::runtime_error("fixture write failed");
            }
            out.close();if(!out)throw std::runtime_error("fixture close failed");
        }
        policy p;p.arena_mib=size_mib;
        mesh m(use_gpu?64*MiB:8*MiB);
        m.add_device("ram",std::make_shared<ram_provider>(),n);
        m.add_device("file",std::make_shared<mapped_file_provider>(dir,p),n);
#ifdef ROOTS_MESH_VULKAN
        if(use_gpu){auto rb=std::make_shared<vulkan_readback_context>(g.physical,g.device,g.queue,g.family);m.add_device("gpu",std::make_shared<segmented_provider>(std::make_shared<vulkan_provider>(g.physical,g.device,rb),256*MiB),n);}
#endif
        windows_ingress_context context;
        auto verify=[&](mesh::handle h){
            for(bytes at=0;at<n;at+=buffer.size()){
                m.download(h,at,buffer.data(),buffer.size());
                for(size_t i=0;i<buffer.size();++i)if(buffer[i]!=pattern(at+i))throw std::runtime_error("byte mismatch");
            }
        };
        auto import=[&](const char* destination){
            file_ingress_result report{};
            auto h=m.import([&](fabric& f){
                report=load_windows_file(f,destination,source.path,{8,32*wds_nvme::MiB,256*wds_nvme::MiB,true,false},&context);
                return report.location;
            });
            auto start=clock_type::now();verify(h);
            std::cout<<"ingress destination="<<destination<<" bytes="<<n<<" allocation_ms="<<report.allocation_ms<<" ingress_ms="<<report.ingress_ms<<" unbuffered="<<report.unbuffered<<" buffered="<<report.buffered<<" requests="<<report.requests<<" peak_pending="<<report.peak_pending<<" verify_ms="<<ms(start)<<" verified=yes native_p2p_qualified=false\n";
            return h;
        };
        auto move=[&](mesh::handle h,const char* destination){
            auto from=m.where(h).device;auto start=clock_type::now();m.migrate(h,destination);auto elapsed=ms(start);
            if(m.device_stats(from).allocated!=0||m.where(h).device!=destination)throw std::runtime_error("migration accounting");
            start=clock_type::now();verify(h);
            std::cout<<"migration from="<<from<<" to="<<destination<<" id="<<h.id<<" bytes="<<n<<" ms="<<elapsed<<" GBps="<<(elapsed>0?double(n)/elapsed/1e6:0)<<" verify_ms="<<ms(start)<<" verified=yes\n";
        };
        auto h=import("ram");move(h,"file");move(h,"ram");
        if(use_gpu){move(h,"gpu");move(h,"ram");}
        m.release(h);
        if(use_gpu){auto v=import("gpu");move(v,"file");m.release(v);}
        const auto stats=m.metrics();
        std::cout<<"migrations="<<stats.migrations<<" moved_bytes="<<stats.moved<<" ram_allocated="<<m.device_stats("ram").allocated<<" file_allocated="<<m.device_stats("file").allocated;
        if(use_gpu)std::cout<<" gpu_allocated="<<m.device_stats("gpu").allocated;
        std::cout<<" verification=provider_readback cache_state=uncontrolled\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
