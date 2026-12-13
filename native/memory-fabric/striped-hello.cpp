#include "striped-storage.h"
#ifdef ROOTS_STRIPED_VULKAN
#include "vulkan-provider.h"
#include "vulkan-copy.h"
#endif
#include <iostream>
using namespace roots::memory;
namespace ss=roots::memory::striped;
namespace fs=std::filesystem;
static void report(const ss::io_stats& s){
    std::cout<<"read_bytes="<<s.read<<" written_bytes="<<s.written
        <<" unbuffered_read_bytes="<<s.raw_read<<" unbuffered_write_bytes="<<s.raw_written
        <<" elapsed_ms="<<s.ms<<" GBps="<<(s.ms?(s.written?s.written:s.read)/s.ms/1e6:0)<<std::endl;
}
struct fixture{
    fs::path path;
    explicit fixture(const fs::path& root):path(root/ss::generation()){if(!fs::create_directory(path))throw std::runtime_error("fixture creation");}
    ~fixture(){std::error_code ec;fs::remove_all(path,ec);}
};
static void hello(fabric& f,const std::string& hw,const fs::path& root){
    fixture temp(root);auto p=temp.path;
    fs::create_directory(p/"lane0");fs::create_directory(p/"lane1");
    const std::string message="Hello, world!   "; // 16 bytes, split into four regions
    {std::ofstream out(p/"hello.bin",std::ios::binary);out.write(message.data(),message.size());if(!out)throw std::runtime_error("fixture write");}
    auto manifest=p/"hello.rootsmap";
    report(ss::prepare(p/"hello.bin",manifest,{{p/"lane0",1},{p/"lane1",1}},4,8));
    auto map=ss::read_map(manifest);auto lengths=ss::validate(map);
    if(lengths!=std::vector<bytes>{8,8}||map.regions.size()!=4)throw std::runtime_error("stripe distribution");
    // Prove the map is sufficient; original is not required for reload.
    fs::remove(p/"hello.bin");
    auto a=ss::load(f,hw,map,0,map.size,8);report(a.io);
    std::string result(message.size(),' ');f.download(a.location,result.data(),result.size());
    if(result!=message)throw std::runtime_error("hello mismatch");
    f.release(a.location);
    auto partial=ss::load(f,hw,map,2,11,8);
    std::string part(11,' ');f.download(partial.location,part.data(),part.size());
    if(part!=message.substr(2,11))throw std::runtime_error("cross-stripe range mismatch");
    f.release(partial.location);
    fs::resize_file(map.files[0],7);
    bool failed=false;try{ss::load(f,hw,map,0,map.size,8);}catch(const std::exception&){failed=true;}
    if(!failed||f.stats(hw).allocated)throw std::runtime_error("invalid shard admitted or allocation leaked");
    std::cout<<result<<std::endl<<"PASS: destination offsets, both lanes, partial reads, missing bytes, release"<<std::endl;
}
#ifdef ROOTS_STRIPED_VULKAN
static void gpu_hello(const fs::path& root){
    VkInstance instance=VK_NULL_HANDLE;VkDevice device=VK_NULL_HANDLE;
    try{
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;vk_check(vkCreateInstance(&ci,nullptr,&instance));
        uint32_t count=0;vk_check(vkEnumeratePhysicalDevices(instance,&count,nullptr));std::vector<VkPhysicalDevice> list(count);vk_check(vkEnumeratePhysicalDevices(instance,&count,list.data()));
        VkPhysicalDevice selected=VK_NULL_HANDLE;uint32_t family=0;
        for(auto p:list){
            VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(p,&props);
            if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)continue;
            VkPhysicalDeviceMemoryProperties mp{};vkGetPhysicalDeviceMemoryProperties(p,&mp);
            auto flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            bool mapped=false;for(uint32_t i=0;i<mp.memoryTypeCount;++i)if((mp.memoryTypes[i].propertyFlags&flags)==flags)mapped=true;
            if(!mapped)continue;
            uint32_t n=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&n,nullptr);std::vector<VkQueueFamilyProperties> q(n);vkGetPhysicalDeviceQueueFamilyProperties(p,&n,q.data());
            for(uint32_t i=0;i<n;++i)if(q[i].queueCount&&(q[i].queueFlags&VK_QUEUE_COMPUTE_BIT)){selected=p;family=i;break;}
            if(selected){std::cout<<"gpu="<<props.deviceName<<std::endl;break;}
        }
        if(!selected)throw std::runtime_error("no suitable discrete Vulkan device");
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;vk_check(vkCreateDevice(selected,&di,nullptr,&device));
        {fabric f;f.add_device("gpu",std::make_shared<vulkan_provider>(selected,device),16*ss::mib);hello(f,"gpu",root);}
        vkDestroyDevice(device,nullptr);device=VK_NULL_HANDLE;vkDestroyInstance(instance,nullptr);instance=VK_NULL_HANDLE;
    }catch(...){if(device)vkDestroyDevice(device,nullptr);if(instance)vkDestroyInstance(instance,nullptr);throw;}
}
#endif
int main(int argc,char** argv){
    try{
        if(argc==3&&std::string(argv[1])=="hello"){
            fabric f;f.add_device("ram",std::make_shared<ram_provider>(),16*ss::mib);hello(f,"ram",argv[2]);return 0;
        }
#ifdef ROOTS_STRIPED_VULKAN
        if(argc==3&&std::string(argv[1])=="hello-gpu"){gpu_hello(argv[2]);return 0;}
#endif
        if(argc>=6&&std::string(argv[1])=="prepare"){
            std::vector<ss::channel> channels;
            if((argc-4)%2)throw std::invalid_argument("provide directory and weight pairs");
            for(int i=4;i<argc;i+=2){auto n=std::stoul(argv[i+1]);if(!n||n>1000000)throw std::invalid_argument("weight");channels.push_back({argv[i],static_cast<uint32_t>(n)});}
            report(ss::prepare(argv[2],argv[3],channels));return 0;
        }
        if(argc==5&&std::string(argv[1])=="load"){
            auto m=ss::read_map(argv[2]);bytes offset=std::stoull(argv[3]),length=std::stoull(argv[4]);
            fabric f;f.add_device("ram",std::make_shared<ram_provider>(),length);
            auto r=ss::load(f,"ram",m,offset,length);report(r.io);f.release(r.location);return 0;
        }
        std::cerr<<"usage: roots-striped-hello hello <existing-directory>"<<std::endl
                 <<"       roots-striped-hello hello-gpu <existing-directory> (Vulkan build)"<<std::endl
                 <<"       roots-striped-hello prepare <source> <manifest> <directory> <weight> [directory weight ...]"<<std::endl
                 <<"       roots-striped-hello load <manifest> <offset-bytes> <length-bytes>"<<std::endl;
        return 2;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
