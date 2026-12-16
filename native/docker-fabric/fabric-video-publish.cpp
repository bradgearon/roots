// Explicit single-reader Vulkan video exporter. Input: tightly packed RGBA
// frames from a user-selected raw file or stdin (e.g. an FFmpeg decoder).
#define VK_USE_PLATFORM_WIN32_KHR
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "shared-video-frame.h"
#include "video-source-registry.h"
#include <vulkan/vulkan.h>
#include <io.h>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <vector>
#include <cstring>
#include <limits>
namespace gp=roots::memory::gl_preview;
static void vk_check(VkResult r,const char* what){
    if(r!=VK_SUCCESS)throw std::runtime_error(std::string(what)+" VkResult="+std::to_string(r));
}
struct publisher {
    gp::shared_descriptor desc;
    VkInstance instance=VK_NULL_HANDLE;
    VkPhysicalDevice physical=VK_NULL_HANDLE;
    VkDevice device=VK_NULL_HANDLE;
    uint32_t family=0;
    VkQueue queue=VK_NULL_HANDLE;
    VkBuffer gpu=VK_NULL_HANDLE,staging=VK_NULL_HANDLE;
    VkDeviceMemory gpu_memory=VK_NULL_HANDLE,host_memory=VK_NULL_HANDLE;
    VkSemaphore ready=VK_NULL_HANDLE,done=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer command=VK_NULL_HANDLE;
    void* mapped=nullptr;
    gp::win_handle memory_handle,ready_handle,done_handle,ready_event,done_event,closed,viewer;
    bool first=true;
    uint64_t frames=0;
    explicit publisher(gp::shared_descriptor d):desc(std::move(d)){
        try{initialize();}catch(...){cleanup();throw;}
    }
    ~publisher(){cleanup();}
    void cleanup()noexcept{
        if(closed.value)SetEvent(closed.value);
        if(device){
            if(vkDeviceWaitIdle(device)!=VK_SUCCESS)std::abort();
            if(mapped)vkUnmapMemory(device,host_memory);
            if(pool)vkDestroyCommandPool(device,pool,nullptr);
            if(ready)vkDestroySemaphore(device,ready,nullptr);
            if(done)vkDestroySemaphore(device,done,nullptr);
            if(gpu)vkDestroyBuffer(device,gpu,nullptr);
            if(staging)vkDestroyBuffer(device,staging,nullptr);
            if(gpu_memory)vkFreeMemory(device,gpu_memory,nullptr);
            if(host_memory)vkFreeMemory(device,host_memory,nullptr);
            vkDestroyDevice(device,nullptr);
        }
        if(instance)vkDestroyInstance(instance,nullptr);
    }
    uint32_t memory_type(uint32_t mask,VkMemoryPropertyFlags flags){
        VkPhysicalDeviceMemoryProperties props{};vkGetPhysicalDeviceMemoryProperties(physical,&props);
        for(uint32_t i=0;i<props.memoryTypeCount;++i)
            if((mask&(1u<<i))&&(props.memoryTypes[i].propertyFlags&flags)==flags)return i;
        throw std::runtime_error("required Vulkan memory type unavailable");
    }
    bool supports(VkPhysicalDevice candidate){
        VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(candidate,&p);
        if(p.vendorID!=0x10de||p.apiVersion<VK_API_VERSION_1_1)return false;
        uint32_t n=0;
        vk_check(vkEnumerateDeviceExtensionProperties(candidate,nullptr,&n,nullptr),"device extensions");
        std::vector<VkExtensionProperties> extensions(n);
        vk_check(vkEnumerateDeviceExtensionProperties(candidate,nullptr,&n,extensions.data()),"device extensions");
        for(const auto* name:{VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME}){
            bool found=false;for(const auto& e:extensions)found|=std::strcmp(e.extensionName,name)==0;
            if(!found)return false;
        }
        VkPhysicalDeviceExternalBufferInfo bi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        bi.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;bi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkExternalBufferProperties bp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(candidate,&bi,&bp);
        if(!(bp.externalMemoryProperties.externalMemoryFeatures&VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))return false;
        VkPhysicalDeviceExternalSemaphoreInfo si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
        si.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkExternalSemaphoreProperties sp{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
        vkGetPhysicalDeviceExternalSemaphoreProperties(candidate,&si,&sp);
        return (sp.externalSemaphoreFeatures&VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT)!=0;
    }
    VkSemaphore make_sem(const wchar_t* suffix,gp::win_handle& handle){
        auto name=gp::object_name(desc.name,suffix);
        VkExportSemaphoreWin32HandleInfoKHR win{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        win.dwAccess=GENERIC_ALL;win.name=name.c_str();
        VkExportSemaphoreCreateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        export_info.handleTypes=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;export_info.pNext=&win;
        VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};create.pNext=&export_info;
        VkSemaphore sem=VK_NULL_HANDLE;vk_check(vkCreateSemaphore(device,&create,nullptr,&sem),"export semaphore");
        try{
            auto get=reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(device,"vkGetSemaphoreWin32HandleKHR"));
            if(!get)throw std::runtime_error("missing Vulkan semaphore export");
            VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
            info.semaphore=sem;info.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
            HANDLE h=nullptr;vk_check(get(device,&info,&h),"named semaphore handle");handle=gp::win_handle(h);
            return sem;
        }catch(...){vkDestroySemaphore(device,sem,nullptr);throw;}
    }
    void initialize(){
        gp::validate(desc.frame);
        // Create the session objects before exporting GPU memory. Refuse
        // collisions; all object names are explicit and local to the session.
        ready_event=gp::new_event(desc.name,L"-ready-event");
        done_event=gp::new_event(desc.name,L"-done-event");
        closed=gp::new_event(desc.name,L"-closed",true);
        auto mutex=CreateMutexW(nullptr,FALSE,gp::object_name(desc.name,L"-viewer").c_str());auto error=GetLastError();
        viewer=gp::win_handle(mutex);if(error==ERROR_ALREADY_EXISTS)throw std::runtime_error("share viewer mutex already exists");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="RootsVideoPublisher";app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;
        vk_check(vkCreateInstance(&ci,nullptr,&instance),"Vulkan instance");
        uint32_t n=0;vk_check(vkEnumeratePhysicalDevices(instance,&n,nullptr),"physical devices");
        std::vector<VkPhysicalDevice> devices(n);vk_check(vkEnumeratePhysicalDevices(instance,&n,devices.data()),"physical devices");
        for(auto candidate:devices)if(supports(candidate)){physical=candidate;break;}
        if(!physical)throw std::runtime_error("no NVIDIA Vulkan device with opaque Win32 memory/semaphore export");
        VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};properties.pNext=&ids;
        vkGetPhysicalDeviceProperties2(physical,&properties);desc.uuid=gp::uuid_hex(ids.deviceUUID);
        uint32_t families=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,nullptr);
        std::vector<VkQueueFamilyProperties> q(families);vkGetPhysicalDeviceQueueFamilyProperties(physical,&families,q.data());
        for(family=0;family<families;++family)if(q[family].queueCount&&(q[family].queueFlags&VK_QUEUE_GRAPHICS_BIT))break;
        if(family==families)throw std::runtime_error("graphics queue unavailable");
        float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        const char* extensions[]={VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&qi;dc.enabledExtensionCount=2;dc.ppEnabledExtensionNames=extensions;
        vk_check(vkCreateDevice(physical,&dc,nullptr,&device),"Vulkan device");vkGetDeviceQueue(device,family,0,&queue);
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};b.size=desc.frame.allocation_bytes;b.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;b.pNext=&external;
        vk_check(vkCreateBuffer(device,&b,nullptr,&gpu),"shared video buffer");
        VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device,gpu,&req);
        desc.memory_bytes=req.size;gp::validate_share(desc);
        auto name=gp::object_name(desc.name,L"-memory");
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};dedicated.buffer=gpu;
        VkExportMemoryWin32HandleInfoKHR win{VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR};
        win.name=name.c_str();win.dwAccess=GENERIC_ALL;win.pNext=&dedicated;
        VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};exp.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;exp.pNext=&win;
        VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.pNext=&exp;mi.allocationSize=req.size;mi.memoryTypeIndex=memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(device,&mi,nullptr,&gpu_memory),"allocate exported video memory");
        vk_check(vkBindBufferMemory(device,gpu,gpu_memory,0),"bind shared video memory");
        auto get=reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(device,"vkGetMemoryWin32HandleKHR"));
        if(!get)throw std::runtime_error("missing Vulkan memory export");
        VkMemoryGetWin32HandleInfoKHR hi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
        hi.memory=gpu_memory;hi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        HANDLE h=nullptr;vk_check(get(device,&hi,&h),"named video memory handle");memory_handle=gp::win_handle(h);
        b.pNext=nullptr;b.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        vk_check(vkCreateBuffer(device,&b,nullptr,&staging),"publisher upload buffer");
        vkGetBufferMemoryRequirements(device,staging,&req);
        mi.pNext=nullptr;mi.allocationSize=req.size;mi.memoryTypeIndex=memory_type(req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vk_check(vkAllocateMemory(device,&mi,nullptr,&host_memory),"publisher staging memory");
        vk_check(vkBindBufferMemory(device,staging,host_memory,0),"bind publisher staging");
        vk_check(vkMapMemory(device,host_memory,0,VK_WHOLE_SIZE,0,&mapped),"map publisher staging");
        ready=make_sem(L"-ready-semaphore",ready_handle);done=make_sem(L"-done-semaphore",done_handle);
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pc.queueFamilyIndex=family;pc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk_check(vkCreateCommandPool(device,&pc,nullptr,&pool),"video command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
        vk_check(vkAllocateCommandBuffers(device,&ca,&command),"video command buffer");
        std::cerr<<"publisher_gpu="<<properties.properties.deviceName<<" uuid="<<desc.uuid<<" share="<<desc.name<<"\n";
    }
    bool publish(std::istream& in){
        const auto bytes=static_cast<std::streamsize>(desc.frame.allocation_bytes);
        in.read(static_cast<char*>(mapped),bytes);
        if(in.gcount()==0&&in.eof())return false;
        if(in.gcount()!=bytes)throw std::runtime_error("incomplete raw RGBA frame");
        // The previous publish waited for reader retirement. The GPU
        // semaphore is also waited to establish external memory visibility.
        vk_check(vkResetCommandBuffer(command,0),"reset video command");
        VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};cb.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(command,&cb),"begin video upload");
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};barrier.buffer=gpu;barrier.offset=0;barrier.size=VK_WHOLE_SIZE;
        if(!first){
            barrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL;barrier.dstQueueFamilyIndex=family;
            barrier.srcAccessMask=0;barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&barrier,0,nullptr);
        }
        VkBufferCopy copy{0,0,desc.frame.allocation_bytes};vkCmdCopyBuffer(command,staging,gpu,1,&copy);
        barrier.srcQueueFamilyIndex=family;barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL;
        barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=0;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,nullptr,1,&barrier,0,nullptr);
        vk_check(vkEndCommandBuffer(command),"end video upload");
        VkPipelineStageFlags wait_stage=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&command;
        if(!first){submit.waitSemaphoreCount=1;submit.pWaitSemaphores=&done;submit.pWaitDstStageMask=&wait_stage;}
        submit.signalSemaphoreCount=1;submit.pSignalSemaphores=&ready;
        vk_check(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE),"publish video frame");
        vk_check(vkQueueWaitIdle(queue),"retire publisher upload");gp::set_event(ready_event.value);
        // No submission waits on an unconfirmed consumer signal.
        const auto result=WaitForSingleObject(done_event.value,120000);
        if(result!=WAIT_OBJECT_0)throw std::runtime_error("viewer did not release frame in 120 seconds; stopping publisher");
        first=false;++frames;return true;
    }
};
int main(int argc,char** argv){
    try{
        if(argc!=5&&argc!=6)throw std::invalid_argument("usage: fabric-video-publish NAME WIDTH HEIGHT MANIFEST [RAW_RGBA_FILE]");
        auto number=[](const char* s){size_t pos=0;auto n=std::stoul(s,&pos);if(pos!=std::strlen(s)||!n||n>4096)throw std::invalid_argument("dimension 1..4096");return uint32_t(n);};
        gp::shared_descriptor d;d.name=argv[1];(void)gp::object_name(d.name,L"");
        d.frame.width=number(argv[2]);d.frame.height=number(argv[3]);d.frame.first.pitch=d.frame.width*4;
        d.frame.allocation_bytes=d.frame.texture_bytes();gp::validate(d.frame);
        std::ifstream file;
        if(argc==6){file.open(argv[5],std::ios::binary);if(!file)throw std::runtime_error("cannot open selected raw file");}
        else if(_setmode(_fileno(stdin),_O_BINARY)==-1)throw std::runtime_error("cannot set stdin binary mode");
        publisher p(d);
        {std::ofstream manifest(argv[4],std::ios::binary|std::ios::trunc);gp::write_share(manifest,p.desc);manifest.close();if(!manifest)throw std::runtime_error("manifest write failed");}
        gp::video_registration registration(p.desc);
        std::cerr<<"discovery_registered=yes registry="<<registration.path().string()<<"\n";
        std::cerr<<"manifest="<<argv[4]<<" waiting for viewer; actual input frames, publisher_host_upload=yes\n";
        auto& in=argc==6?static_cast<std::istream&>(file):std::cin;
        while(p.publish(in)){}
        std::cerr<<"publisher_frames="<<p.frames<<" publisher_upload_bytes="<<p.frames*p.desc.frame.allocation_bytes<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"video publisher: "<<e.what()<<'\n';return 1;}
}
