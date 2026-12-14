#include "gguf-cuda-range-loader.h"
#include <iostream>
using namespace roots::memory;
namespace ss=striped;
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        if(argc!=2)throw std::invalid_argument("usage: roots-audio-stripe-ingress-check existing-directory");
        auto root=std::filesystem::u8path(argv[1])/ss::generation();
        if(!std::filesystem::create_directory(root))throw std::runtime_error("stripe fixture directory");
        struct cleanup{std::filesystem::path path;~cleanup(){std::error_code ec;std::filesystem::remove_all(path,ec);}} guard{root};
        auto lane0=root/"lane0",lane1=root/"lane1",source=root/"source.bin",map=root/"source.rootsmap";
        std::filesystem::create_directory(lane0);std::filesystem::create_directory(lane1);
        constexpr uint64_t size=19*ss::mib+131;
        std::vector<unsigned char> contents(size);
        for(uint64_t i=0;i<size;++i)contents[i]=static_cast<unsigned char>((i^(i>>11)^(i>>23))%251);
        {std::ofstream out(source,std::ios::binary);out.write(reinterpret_cast<const char*>(contents.data()),contents.size());if(!out)throw std::runtime_error("fixture write");}
        ss::prepare(source,map,{{lane0,1},{lane1,1}},ss::mib,16*ss::mib);
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),64*ss::mib);
        const std::vector<std::pair<uint64_t,uint64_t>> spans{{3,ss::mib+9},{2*ss::mib+53,9*ss::mib+117},{size-5001,5001}};
        std::vector<gguf_cuda_range_loader::range_request> requests;
        uint64_t expected=0;
        for(auto [offset,n]:spans){requests.push_back({mem.allocate("gpu",n),offset,n});expected+=n;}
        for(unsigned mode=0;mode<4;++mode){
            auto st=gguf_cuda_range_loader::load_batch(ctx,mem,source,requests,mode?4:1,mode>=2?map:std::filesystem::path{},mode==3);
            if(st.uploaded!=expected||st.lanes!=(mode>=2?2:1)||st.workers!=(mode==3?2:mode?4:1)||st.array_reader!=(mode==3))throw std::runtime_error("batch accounting");
            for(auto& r:requests){std::vector<unsigned char> got(r.length);mem.download(r.dest,got.data(),r.length);
                if(!std::equal(got.begin(),got.end(),contents.begin()+r.offset))throw std::runtime_error("batch byte parity");}
            std::cout<<"audio_storage_route="<<(mode==0?"serial":mode==1?"threaded":mode==2?"striped-legacy":"filesystem-array")
                <<" workers="<<st.workers<<" lanes="<<st.lanes<<" bytes="<<st.uploaded<<" physical_read="<<st.physical_read
                <<" queue_requests="<<st.queue_requests<<" read_ahead="<<st.read_ahead<<" worker_jobs="<<st.worker_jobs<<" ms="<<st.ms<<" GBps="<<st.uploaded/st.ms/1e6<<" byte_parity=yes\n";
        }
        bool rejected=false;
        try{auto bad=requests;bad.push_back(bad.front());gguf_cuda_range_loader::load_batch(ctx,mem,source,bad,4,map);}
        catch(const std::invalid_argument&){rejected=true;}
        if(!rejected)throw std::runtime_error("duplicate allocation admitted");
        std::cout<<"audio_storage_ingress_validated=yes cross_stripe=yes duplicate_rejected=yes\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
