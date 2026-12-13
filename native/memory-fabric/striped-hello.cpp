#include "striped-storage.h"
#include "striped-saturation.h"
#ifdef ROOTS_STRIPED_VULKAN
#include "vulkan-provider.h"
#include "vulkan-copy.h"
#include "segmented-provider.h"
#include "vulkan-transfer-queue.h"
#ifdef _WIN32
#include "striped-vulkan-ingress.h"
#include "striped-native-map.h"
#endif
#endif
#include <iostream>
using namespace roots::memory;
namespace ss=roots::memory::striped;
namespace fs=std::filesystem;
static void report(const ss::io_stats& s){
    std::cout<<"read_bytes="<<s.read<<" written_bytes="<<s.written
        <<" unbuffered_read_bytes="<<s.raw_read<<" unbuffered_write_bytes="<<s.raw_written
        <<" direct_ram_bytes="<<s.direct_ram<<" staged_gpu_bytes="<<s.staged_gpu
        <<" requests="<<s.requests<<" sum_lane_peak_pending="<<s.peak_pending_sum<<" staging_capacity_bytes="<<s.staging_capacity
        <<" allocation_ms="<<s.allocation_ms<<" elapsed_ms="<<s.ms<<" GBps="<<(s.ms?(s.written?s.written:s.read)/s.ms/1e6:0)<<std::endl;
}
struct fixture{
    fs::path path;
    explicit fixture(const fs::path& root):path(root/ss::generation()){if(!fs::create_directory(path))throw std::runtime_error("fixture creation");}
    ~fixture(){std::error_code ec;fs::remove_all(path,ec);}
};
using native_copy=std::function<void(fabric&,const address&,const address&,bytes)>;
static void hello(fabric& f,const std::string& hw,const fs::path& root,const native_copy& copy={}){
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
    std::string result(message.size(),' ');
    if(copy){
        auto target=f.allocate(hw,map.size);
        try{copy(f,a.location,target,map.size);f.download(target,result.data(),result.size());}
        catch(...){f.release(target);throw;}
        f.release(target);
        std::cout<<"native_gpu_copy_bytes="<<map.size<<std::endl;
    }else f.download(a.location,result.data(),result.size());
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
// Larger aligned hello fixture: useful for seeing real unbuffered bytes.
// Optional roots may live on different physical disks. Only temporary
// directories created by this test are removed.
static void hello_io(const fs::path& root,const fs::path& a,const fs::path& b){
    fixture temp(root),lane0(a),lane1(b);
    const std::string text="Hello, world!   ";
    std::vector<char> data(ss::mib);
    for(size_t i=0;i<data.size();++i)data[i]=text[i%text.size()];
    auto source=temp.path/"hello-aligned.bin",manifest=temp.path/"hello-aligned.rootsmap";
    {std::ofstream out(source,std::ios::binary);for(int i=0;i<8;++i)out.write(data.data(),data.size());out.close();if(!out)throw std::runtime_error("aligned fixture write");}
    auto prepared=ss::prepare(source,manifest,{{lane0.path,1},{lane1.path,1}},ss::mib,2*ss::mib);
    report(prepared);
    auto m=ss::read_map(manifest);
    if(ss::validate(m)!=std::vector<bytes>{4*ss::mib,4*ss::mib})throw std::runtime_error("aligned stripe distribution");
    fabric f;f.add_device("ram",std::make_shared<ram_provider>(),8*ss::mib);
    auto r=ss::load(f,"ram",m,0,m.size,2*ss::mib);report(r.io);
    std::vector<char> sample(data.size());
    for(bytes at=0;at<m.size;at+=ss::mib){
        f.download(fabric::offset(r.location,at),sample.data(),sample.size());
        if(sample!=data)throw std::runtime_error("aligned hello mismatch");
    }
    f.release(r.location);
#ifdef _WIN32
    f.add_device("aligned",std::make_shared<ss::aligned_ram_provider>(),8*ss::mib);
    auto fast=ss::load_queued(f,"aligned",m,0,m.size,{4,ss::mib,128*ss::mib});report(fast.io);
    if(fast.io.direct_ram!=m.size||fast.io.staging_capacity)throw std::runtime_error("direct RAM route accounting");
    for(bytes at=0;at<m.size;at+=ss::mib){
        f.download(fabric::offset(fast.location,at),sample.data(),sample.size());
        if(sample!=data)throw std::runtime_error("queued hello mismatch");
    }
    f.release(fast.location);
    auto odd=ss::load_queued(f,"aligned",m,3,ss::mib+7,{4,ss::mib,128*ss::mib});
    std::vector<char> odd_bytes(ss::mib+7);f.download(odd.location,odd_bytes.data(),odd_bytes.size());
    for(size_t i=0;i<odd_bytes.size();++i)if(odd_bytes[i]!=text[(i+3)%text.size()])throw std::runtime_error("unaligned queued read mismatch");
    f.release(odd.location);
#endif
    std::cout<<text<<std::endl<<"PASS: 8 MiB aligned striped round trip"<<std::endl;
}
#ifdef ROOTS_STRIPED_VULKAN
template<class F> static void with_gpu(F fn,transfer_queue_policy policy=transfer_queue_policy::graphics){
    VkInstance instance=VK_NULL_HANDLE;VkDevice device=VK_NULL_HANDLE;
    try{
        VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;vk_check(vkCreateInstance(&ci,nullptr,&instance));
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
            auto chosen=select_transfer_family(q,policy);
            if(chosen!=UINT32_MAX){selected=p;family=chosen;std::cout<<"queue_family="<<family<<" transfer_only="<<dedicated_transfer(q[family])<<std::endl;}
            if(selected){std::cout<<"gpu="<<props.deviceName<<std::endl;break;}
        }
        if(!selected)throw std::runtime_error("no suitable discrete Vulkan device");
        float priority=1;VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;vk_check(vkCreateDevice(selected,&di,nullptr,&device));
        fn(selected,device,family);
        vkDestroyDevice(device,nullptr);device=VK_NULL_HANDLE;vkDestroyInstance(instance,nullptr);instance=VK_NULL_HANDLE;
    }catch(...){if(device)vkDestroyDevice(device,nullptr);if(instance)vkDestroyInstance(instance,nullptr);throw;}
 }
static void gpu_hello(const fs::path& root){
    with_gpu([&](VkPhysicalDevice physical,VkDevice device,uint32_t family){
        VkQueue queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,family,0,&queue);
        vulkan_copy_context copies(device,queue,family);
        fabric f;f.add_device("gpu",std::make_shared<vulkan_provider>(physical,device),16*ss::mib);
        hello(f,"gpu",root,[&](fabric& mem,const address& src,const address& dst,bytes n){
            if(!copies.copy(mem,src,dst,n))throw std::runtime_error("native Vulkan copy not supported");
        });
    });
}
#ifdef _WIN32
static void gpu_load(const ss::layout& m,bytes offset,bytes length,ss::queue_options opt){
    with_gpu([&](VkPhysicalDevice physical,VkDevice device,uint32_t){
        fabric f;
        f.add_device("gpu",std::make_shared<segmented_provider>(std::make_shared<vulkan_provider>(physical,device),256*ss::mib),length);
        auto r=ss::load_queued(f,"gpu",m,offset,length,opt);report(r.io);
        f.release(r.location);
    });
}

static void gpu_native(const ss::layout& m,bytes offset,bytes length,size_t slots,size_t chunk,size_t repeats,
                       transfer_queue_policy policy,bool verify_fixture=false,bool prewarm=false){
    if(!repeats||repeats>100)throw std::invalid_argument("repeats 1..100");
    with_gpu([&](VkPhysicalDevice physical,VkDevice device,uint32_t family){
        using clock=std::chrono::steady_clock;
        auto ms=[](clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        VkQueue queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,family,0,&queue);
        fabric f;
        const char* mode=std::getenv("WDS_NVME_GPU_DESTINATION");
        const bool local=!verify_fixture&&mode&&!std::strcmp(mode,"local");
        f.add_device("gpu",std::make_shared<segmented_provider>(
            std::make_shared<vulkan_provider>(physical,device,std::shared_ptr<vulkan_readback_context>{},local),256*ss::mib),length);
        auto t=clock::now();auto dest=f.allocate("gpu",length);const auto allocation_ms=ms(t);
        t=clock::now();
        const bytes staging_budget=std::max<bytes>(256*ss::mib,bytes(slots)*chunk);
        ss::vulkan_striped_ingress ingress(m,physical,device,queue,family,chunk,slots,staging_budget);
        const auto ring_ms=ms(t);
        std::cout<<"route=vulkan_native_queue slots_total="<<slots<<" chunk_bytes="<<chunk
            <<" allocation_ms="<<allocation_ms<<" ring_setup_ms="<<ring_ms
            <<" destination="<<(local?"unmapped_device_local":"mapped_device_local")
            <<" host_committed_bytes="<<ingress.host_committed_bytes()
            <<" native_p2p_qualified=false"<<std::endl;
        if(prewarm){
            auto start=clock::now();auto warm=ingress.prewarm(f,dest,length);
            std::cout<<"prewarm_mode=fill prewarm_bytes="<<warm.gpu_bytes
                <<" prewarm_ms="<<ms(start)<<" prewarm_submissions="<<warm.gpu_submissions<<std::endl;
        }
        for(size_t i=0;i<repeats;++i){
            auto start=clock::now();auto r=ingress.load_into(f,dest,offset,length);const auto wall=ms(start);
            std::cout<<"trial="<<(i+1)<<" read_bytes="<<r.unbuffered+r.buffered
                <<" unbuffered_read_bytes="<<r.unbuffered<<" buffered_read_bytes="<<r.buffered
                <<" gpu_bytes="<<r.gpu_bytes<<" requests="<<r.requests<<" gpu_submissions="<<r.gpu_submissions
                <<" peak_io="<<r.peak_pending<<" peak_gpu="<<r.peak_gpu_pending<<" peak_slots="<<r.peak_slots_busy
                <<" staging_capacity_bytes="<<r.staging_capacity<<" gpu_submit_ms="<<r.gpu_submit_ms
                <<" gpu_fence_wait_ms="<<r.gpu_fence_wait_ms<<" fence_timeouts="<<r.fence_timeouts
                <<" elapsed_ms="<<r.ingress_ms<<" wall_ms="<<wall
                <<" GBps="<<(wall?length/wall/1e6:0)
                <<" timestamp_enabled="<<r.gpu_timestamp_enabled<<" timestamp_samples="<<r.gpu_timestamp_samples
                <<" gpu_copy_sum_ms="<<r.gpu_copy_sum_ms<<" gpu_copy_max_ms="<<r.gpu_copy_max_ms
                <<" gpu_first_retired_copy_ms="<<r.gpu_first_copy_ms
                <<" gpu_submit_to_retire_sum_ms="<<r.gpu_submit_to_retire_sum_ms
                <<" gpu_submit_to_retire_max_ms="<<r.gpu_submit_to_retire_max_ms<<std::endl;
        }
        if(verify_fixture){
            std::string out(host_size(length),' ');f.download(dest,out.data(),out.size());
            if(out!="Hello, world!   ")throw std::runtime_error("native striped GPU fixture mismatch");
            std::cout<<out<<std::endl<<"PASS: multi-source native Vulkan queue copy"<<std::endl;
        }
        f.release(dest);
    },policy);
}
static void gpu_shared_hello(const fs::path& root){
    fixture tmp(root);
    fs::create_directory(tmp.path/"lane0");fs::create_directory(tmp.path/"lane1");
    auto src=tmp.path/"mixed.bin",manifest=tmp.path/"mixed.rootsmap";
    std::vector<unsigned char> data(8*ss::mib);
    for(size_t i=0;i<data.size();++i)data[i]=static_cast<unsigned char>((i*17+(i>>12)*31+(i>>20)*7)%251);
    {std::ofstream out(src,std::ios::binary);out.write(reinterpret_cast<const char*>(data.data()),data.size());
        out.close();if(!out)throw std::runtime_error("mixed fixture write");}
    ss::prepare(src,manifest,{{tmp.path/"lane0",1},{tmp.path/"lane1",1}},ss::mib,2*ss::mib);
    with_gpu([&](VkPhysicalDevice physical,VkDevice device,uint32_t family){
        VkQueue queue=VK_NULL_HANDLE;vkGetDeviceQueue(device,family,0,&queue);
        vulkan_host_ingress ring(physical,device,queue,family,ss::mib,4,256*ss::mib,false,true);
        fabric f;f.add_device("gpu",std::make_shared<vulkan_provider>(physical,device),8*ss::mib);
        auto target=f.allocate("gpu",4*ss::mib);
        const size_t host_len=3*ss::mib-7;
        std::vector<unsigned char> host(host_len+2,0xa5),gpu(4*ss::mib);
        file_detail::handle original;original.value=CreateFileW(src.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(original.value==INVALID_HANDLE_VALUE)throw std::runtime_error("mixed fixture open");
        try{
            f.with_allocation(target,4*ss::mib,[&](allocation& owner,bytes offset,bytes n){
                auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(owner,offset));
                if(!v||n!=4*ss::mib)throw std::runtime_error("mixed fixture GPU buffer");
                std::vector<vulkan_host_ingress::native_range> plan{
                    {3,VK_NULL_HANDLE,0,host_len,host.data()+1,0},
                    {4*ss::mib,v->buffer(),offset,n,nullptr,1}};
                auto r=ss::publish_map(ring,manifest,original.value,plan,ss::mib);
                if(r.host_bytes!=host_len||r.gpu_bytes!=n||r.published_ranges!=2||
                   r.host_unbuffered+r.host_buffered!=host_len||
                   r.unbuffered+r.buffered!=host_len+n||!r.host_requests||!r.gpu_submissions)
                    throw std::runtime_error("mixed fixture publication accounting");
            });
            // Readback is deliberately limited to the synthetic fixture.
            f.download(target,gpu.data(),gpu.size());
            if(host.front()!=0xa5||host.back()!=0xa5||
               !std::equal(host.begin()+1,host.end()-1,data.begin()+3)||
               !std::equal(gpu.begin(),gpu.end(),data.begin()+4*ss::mib))
                throw std::runtime_error("mixed fixture bytes");
            auto m=ss::read_map(manifest);
            fs::resize_file(m.files[0],fs::file_size(m.files[0])-1);
            bool rejected=false;
            try{
                std::vector<vulkan_host_ingress::native_range> plan{{3,VK_NULL_HANDLE,0,host_len,host.data()+1,0}};
                (void)ss::publish_map(ring,manifest,original.value,plan,ss::mib);
            }catch(const std::exception&){rejected=true;}
            if(!rejected)throw std::runtime_error("mixed fixture truncated shard admitted");
        }catch(...){f.release(target);throw;}
        f.release(target);
        std::cout<<"PASS: shared CPU/GPU striped publication, unaligned host edges, range completion, truncated shard rejection\n";
    });
}
static void gpu_native_hello(const fs::path& root){
    fixture tmp(root);
    fs::create_directory(tmp.path/"lane0");fs::create_directory(tmp.path/"lane1");
    auto src=tmp.path/"hello.bin",map=tmp.path/"hello.rootsmap";
    {std::ofstream out(src,std::ios::binary);out<<"Hello, world!   ";out.close();if(!out)throw std::runtime_error("native fixture write");}
    ss::prepare(src,map,{{tmp.path/"lane0",1},{tmp.path/"lane1",1}},4,8);
    fs::remove(src);
    gpu_native(ss::read_map(map),0,16,4,ss::mib,2,transfer_queue_policy::graphics,true);
}
#endif
#endif

#ifdef _WIN32
static void probe_drives(const ss::layout& m,bytes sample){
    if(!sample)throw std::invalid_argument("zero probe size");
    auto sizes=ss::validate(m);
    for(size_t lane=0;lane<m.files.size();++lane){
        ss::file in(m.files[lane],false);
        auto alignment=in.alignment();
        if(!alignment||64*ss::mib%alignment||!sizes[lane]){
            std::cout<<"lane="<<lane<<" skipped=unbuffered_unavailable path="<<m.files[lane].string()<<std::endl;
            continue;
        }
        const bytes n=std::min(sample,sizes[lane])/alignment*alignment;
        if(!n){std::cout<<"lane="<<lane<<" skipped=too_small"<<std::endl;continue;}
        ss::scratch storage(std::min<bytes>(n,64*ss::mib));wds_nvme::queue q;
        wds_nvme::settings cfg{8,8*ss::mib,64*ss::mib,false,false,false};
        bytes done=0;
        auto start=std::chrono::steady_clock::now();
        while(done<n){
            auto k=std::min<bytes>(n-done,64*ss::mib);
            wds_nvme::stats st{};
            if(!q.run(in.unbuffered_handle(),done,storage.data(),host_size(k),alignment,cfg,st)||st.completed!=k)
                throw std::runtime_error("drive probe failed lane="+std::to_string(lane)+" error="+std::to_string(st.error));
            done+=k;
        }
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"lane="<<lane<<" probe_bytes="<<done<<" elapsed_ms="<<ms
            <<" GBps="<<(ms?done/ms/1e6:0)<<" path="<<m.files[lane].string()<<std::endl;
    }
}
#endif
int main(int argc,char** argv){
    try{
#ifdef _WIN32
        if(argc==8&&std::string(argv[1])=="probe-saturation"){
            ss::probe_saturation(ss::read_map(argv[2]),std::stoull(argv[3]),argv[4],
                host_size(std::stoull(argv[5])),host_size(std::stoull(argv[6])),argv[7]);return 0;
        }
        if((argc==3||argc==4)&&std::string(argv[1])=="probe"){
            probe_drives(ss::read_map(argv[2]),argc==4?std::stoull(argv[3]):1024*ss::mib);return 0;
        }
#endif
        if((argc==3||argc==5)&&std::string(argv[1])=="hello-io"){
            hello_io(argv[2],argc==5?argv[3]:argv[2],argc==5?argv[4]:argv[2]);return 0;
        }
        if(argc==3&&std::string(argv[1])=="hello"){
            fabric f;f.add_device("ram",std::make_shared<ram_provider>(),16*ss::mib);hello(f,"ram",argv[2]);return 0;
        }
#ifdef ROOTS_STRIPED_VULKAN
        if(argc==3&&std::string(argv[1])=="hello-gpu"){gpu_hello(argv[2]);return 0;}
#endif

#if defined(_WIN32) && defined(ROOTS_STRIPED_VULKAN)
        if(argc==3&&std::string(argv[1])=="hello-gpu-native"){gpu_native_hello(argv[2]);return 0;}
        if(argc==3&&std::string(argv[1])=="hello-gpu-shared"){gpu_shared_hello(argv[2]);return 0;}
        if(argc>=5&&argc<=10&&std::string(argv[1])=="load-gpu-native"){
            auto m=ss::read_map(argv[2]);auto offset=std::stoull(argv[3]),length=std::stoull(argv[4]);
            auto slots=argc>5?std::stoull(argv[5]):24,chunk=argc>6?std::stoull(argv[6]):8,repeats=argc>7?std::stoull(argv[7]):3;
            auto queue=argc>8?std::string(argv[8]):"auto";
            if(slots<2||slots>32||slots%2||!chunk||chunk>64||slots*chunk>wds_nvme::max_experimental_inflight/ss::mib||!repeats||repeats>100||
                (queue!="auto"&&queue!="transfer"&&queue!="graphics"))throw std::invalid_argument("native slots even 2..32, chunk MiB 1..64, total <=2048 MiB, repeats 1..100, queue auto|transfer|graphics");
            auto policy=queue=="auto"?transfer_queue_policy::automatic:queue=="transfer"?transfer_queue_policy::transfer:transfer_queue_policy::graphics;
            if(argc==10&&std::string(argv[9])!="prewarm")throw std::invalid_argument("last argument must be prewarm");
            gpu_native(m,offset,length,host_size(slots),host_size(chunk*ss::mib),host_size(repeats),policy,false,argc==10);return 0;
        }
#endif
        if(argc>=6&&std::string(argv[1])=="prepare"){
            std::vector<ss::channel> channels;
            if((argc-4)%2)throw std::invalid_argument("provide directory and weight pairs");
            for(int i=4;i<argc;i+=2){auto n=std::stoul(argv[i+1]);if(!n||n>1000000)throw std::invalid_argument("weight");channels.push_back({argv[i],static_cast<uint32_t>(n)});}
            report(ss::prepare(argv[2],argv[3],channels));return 0;
        }
#ifdef _WIN32
        if((argc==5||argc==7)&&(std::string(argv[1])=="load"||std::string(argv[1])=="load-fast"
#ifdef ROOTS_STRIPED_VULKAN
            ||std::string(argv[1])=="load-gpu"
#endif
            )){
            auto m=ss::read_map(argv[2]);bytes offset=std::stoull(argv[3]),length=std::stoull(argv[4]);
            ss::queue_options opt;
            if(argc==7){
                auto depth=std::stoull(argv[5]),chunk=std::stoull(argv[6]);
                if(!depth||depth>32||!chunk||chunk>64)throw std::invalid_argument("depth 1..32, chunk MiB 1..64");
                opt.depth=static_cast<size_t>(depth);opt.chunk=host_size(chunk*ss::mib);
            }
#ifdef ROOTS_STRIPED_VULKAN
            if(std::string(argv[1])=="load-gpu"){gpu_load(m,offset,length,opt);return 0;}
#endif
            fabric f;f.add_device("ram",std::make_shared<ss::aligned_ram_provider>(),length);
            auto r=ss::load_queued(f,"ram",m,offset,length,opt);report(r.io);f.release(r.location);return 0;
        }
#endif
        if(argc==5&&(std::string(argv[1])=="load-staged"||std::string(argv[1])=="load")){
            auto m=ss::read_map(argv[2]);bytes offset=std::stoull(argv[3]),length=std::stoull(argv[4]);
            fabric f;f.add_device("ram",std::make_shared<ram_provider>(),length);
            auto r=ss::load(f,"ram",m,offset,length);report(r.io);f.release(r.location);return 0;
        }
        std::cerr<<"usage: roots-striped-hello hello <existing-directory>"<<std::endl
                 <<"       roots-striped-hello hello-io <workspace> [channel0 channel1]"<<std::endl
                 <<"       roots-striped-hello hello-gpu <existing-directory> (Vulkan build)"<<std::endl
                 <<"       roots-striped-hello hello-gpu-native <workspace> (Windows Vulkan)"<<std::endl
                 <<"       roots-striped-hello hello-gpu-shared <workspace> (Windows Vulkan synthetic fixture)"<<std::endl
                 <<"       roots-striped-hello load-gpu-native <manifest> <offset> <length> [total-slots chunk-MiB repeats queue prewarm]"<<std::endl
                 <<"       roots-striped-hello probe-saturation <manifest> <sample-bytes> <lane|all> <depth> <chunk-KiB> <direct|staged|batched>"<<std::endl
                 <<"       roots-striped-hello prepare <source> <manifest> <directory> <weight> [directory weight ...]"<<std::endl
                 <<"       roots-striped-hello load <manifest> <offset-bytes> <length-bytes> [depth chunk-MiB]"<<std::endl
                 <<"       roots-striped-hello load-staged <manifest> <offset-bytes> <length-bytes>"<<std::endl
                 <<"       roots-striped-hello load-gpu <manifest> <offset-bytes> <length-bytes> [depth chunk-MiB] (Windows Vulkan)"<<std::endl;
        return 2;
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
