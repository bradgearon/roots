#include "windows-ingress.h"
#include "arena-provider.h"
#include "segmented-provider.h"
#include <iostream>
using namespace roots::memory;
int main(int argc,char** argv){
    if(argc!=2)return 1;
    auto path=std::filesystem::path(argv[1]);
    std::vector<unsigned char> expected(8*1024*1024+137),got(expected.size());
    for(size_t i=0;i<expected.size();++i)expected[i]=static_cast<unsigned char>((i*13+i/4096)%251);
    {std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(expected.data()),expected.size());}
    try {
        fabric f;f.add_device("ram",std::make_shared<ram_provider>(),32*1024*1024);
        windows_ingress_context ring;
        const wds_nvme::settings normal{4,1024*1024,64*wds_nvme::MiB,true,false};
        auto result=load_windows_file(f,"ram",path,normal,&ring);
        f.download(result.location,got.data(),got.size());if(got!=expected||result.unbuffered+result.buffered!=expected.size())throw std::runtime_error("file bytes");
        f.release(result.location);
        auto streaming=normal;streaming.streaming_copy=true;
        auto again=load_windows_file(f,"ram",path,streaming,&ring);
        f.download(again.location,got.data(),got.size());
        if(got!=expected||!again.streamed_bytes||again.staging_allocations||!again.retained_staging_bytes)throw std::runtime_error("reusable streaming ring");
        f.release(again.location);
        auto split=normal;split.split_publication=true;
        auto piped=load_windows_file(f,"ram",path,split,&ring);
        f.download(piped.location,got.data(),got.size());
        if(got!=expected||!piped.worker_copies||!piped.peak_publishing||piped.staging_allocations)throw std::runtime_error("split publication");
        f.release(piped.location);ring.trim();
        f.add_device("seg",std::make_shared<segmented_provider>(std::make_shared<ram_provider>(),3*1024*1024+17),32*1024*1024);
        split.streaming_copy=true;
        auto segmented=load_windows_file(f,"seg",path,split,&ring);
        f.download(segmented.location,got.data(),got.size());
        if(got!=expected||segmented.unbuffered+segmented.buffered!=expected.size())throw std::runtime_error("segmented ingress bytes");
        f.release(segmented.location);
        // A deliberately unaligned final destination is legal for staged
        // reads. Win32 sees only the aligned scratch slot.
        file_detail::handle input;
        input.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,nullptr);
        if(input.value!=INVALID_HANDLE_VALUE){
            FILE_STORAGE_INFO storage{};FILE_ALIGNMENT_INFO align{};
            if(GetFileInformationByHandleEx(input.value,FileStorageInfo,&storage,sizeof(storage))&&
               GetFileInformationByHandleEx(input.value,FileAlignmentInfo,&align,sizeof(align))){
                auto sector=std::max({std::size_t(storage.LogicalBytesPerSector),std::size_t(storage.PhysicalBytesPerSectorForPerformance),
                    std::size_t(storage.PhysicalBytesPerSectorForAtomicity),std::size_t(align.AlignmentRequirement)+1});
                if(sector>1&&sector<=1024*1024&&!(sector&(sector-1))){
                    std::vector<unsigned char> dest(4*1024*1024+sector+2,0xcd);
                    auto* ptr=dest.data()+1;
                    if(reinterpret_cast<uintptr_t>(ptr)%sector==0)++ptr;
                    wds_nvme::queue queue;wds_nvme::stats st{};
                    const wds_nvme::settings cfg{4,1024*1024,64*wds_nvme::MiB,true,false};
                    if(!queue.run(input.value,0,ptr,4*1024*1024,sector,cfg,st) ||
                       st.staged_bytes!=4*1024*1024||std::memcmp(ptr,expected.data(),4*1024*1024)||
                       ptr[-1]!=0xcd||ptr[4*1024*1024]!=0xcd)throw std::runtime_error("staged unaligned destination");
                    std::cout<<"unaligned final destination passed unbuffered read\n";
                }
            }
        }
        std::cout<<"file bytes="<<expected.size()<<" unbuffered="<<result.unbuffered<<" buffered="<<result.buffered<<" requests="<<result.requests<<"\n";
        if(input.value!=INVALID_HANDLE_VALUE){CloseHandle(input.value);input.value=INVALID_HANDLE_VALUE;}
        std::filesystem::remove(path);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";std::filesystem::remove(path);return 2;}
}
