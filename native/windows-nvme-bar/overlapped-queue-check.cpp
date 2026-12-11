// Ordinary temporary-file correctness test for the shared queue. It
// intentionally does not claim GPU memory or physical NVMe qualification.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "wds-overlapped-read.h"
#include <vector>
#include <cstdio>
#include <cstring>
struct file {
    HANDLE h=INVALID_HANDLE_VALUE;
    ~file(){if(h!=INVALID_HANDLE_VALUE) CloseHandle(h);}
};
struct temporary {
    wchar_t path[MAX_PATH]{};
    ~temporary(){if(path[0]) DeleteFileW(path);}
};
int main() {
    wchar_t dir[MAX_PATH]{};
    temporary tmp;
    if (!GetTempPathW(MAX_PATH,dir) || !GetTempFileNameW(dir,L"rnv",0,tmp.path)) return 1;
    constexpr size_t n=5*wds_nvme::MiB+137;
    std::vector<unsigned char> src(n),dst(n+16,0xcd);
    for(size_t i=0;i<n;++i) src[i]=static_cast<unsigned char>((i*29+i/4096)%251);
    {
        file out;
        out.h=CreateFileW(tmp.path,GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,0,nullptr);
        if(out.h==INVALID_HANDLE_VALUE) return 2;
        DWORD written=0;
        if(!WriteFile(out.h,src.data(),DWORD(n),&written,nullptr)||written!=n) return 3;
    }
    file in;
    in.h=CreateFileW(tmp.path,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
    if(in.h==INVALID_HANDLE_VALUE) return 4;
    wds_nvme::queue q;
    wds_nvme::stats stats{};
    for(size_t depth:{1u,2u,4u,8u,16u,32u}) {
        std::fill(dst.begin(),dst.end(),0xcd);
        if(!q.run(in.h,0,dst.data(),n,1,{depth,256*1024},stats) ||
           stats.completed!=n || !stats.requests ||
           stats.peak_pending>stats.effective_depth ||
           std::memcmp(dst.data(),src.data(),n)!=0) return 5;
        for(size_t i=n;i<dst.size();++i) if(dst[i]!=0xcd) return 6;
        std::printf("depth=%zu requests=%llu peak_pending=%zu verified=%zu\n",
            depth,(unsigned long long)stats.requests,stats.peak_pending,n);
    }
    // EOF must fail and drain outstanding operations. Reuse exactly the
    // same queue after failure; no late writes may cross into this run.
    if(q.run(in.h,n-137,dst.data(),1024*1024,1,{8,64*1024},stats)) return 7;
    std::fill(dst.begin(),dst.end(),0xcd);
    if(!q.run(in.h,17,dst.data(),n-17,1,{8,128*1024},stats) ||
       std::memcmp(dst.data(),src.data()+17,n-17)!=0) return 8;
    if(q.run(in.h,1,dst.data(),4096,4096,{8,4096},stats) ||
       stats.error!=ERROR_INVALID_PARAMETER) return 9;
    // Mimic independent small tensor destinations, with source ranges
    // out of order and untouched guard gaps in the destination.
    std::fill(dst.begin(),dst.end(),0xcd);
    const wds_nvme::range many[]={{2*1024*1024,dst.data()+16,16384},
        {4096,dst.data()+32768,16384},{32768,dst.data()+65536,8192},
        {3*1024*1024,dst.data()+131072,65536}};
    if(!q.run_many(in.h,many,4,1,{8,16384},stats) ||
       stats.completed!=106496 || stats.requests!=7 ||
       stats.peak_ranges>4 || stats.peak_pending>stats.effective_depth) return 10;
    for(const auto & r:many)
        if(std::memcmp(r.destination,src.data()+r.offset,r.bytes)) return 11;
    for(size_t i=0;i<dst.size();++i) {
        bool covered=false;
        for(const auto & r:many) {
            const auto begin=static_cast<unsigned char *>(r.destination)-dst.data();
            if(i>=size_t(begin) && i<size_t(begin)+r.bytes) covered=true;
        }
        if(!covered && dst[i]!=0xcd) return 12;
    }
    const wds_nvme::range overlap[]={{0,dst.data(),4096},{4096,dst.data()+2048,4096}};
    if(q.run_many(in.h,overlap,2,1,{8,4096},stats) || stats.error!=ERROR_INVALID_PARAMETER ||
       stats.requests!=0) return 13;
    const wds_nvme::range eof[]={{0,dst.data(),65536},{n-137,dst.data()+131072,65536},
        {4096,dst.data()+262144,65536}};
    if(q.run_many(in.h,eof,3,1,{8,16384},stats)) return 14;
    std::fill(dst.begin(),dst.end(),0xcd);
    if(!q.run_many(in.h,many,4,1,{8,16384},stats)) return 15;
    for(const auto & r:many)
        if(std::memcmp(r.destination,src.data()+r.offset,r.bytes)) return 16;
    std::printf("multi_range_verified=%llu requests=%llu peak_regions=%zu peak_pending=%zu\n",
        (unsigned long long)stats.completed,(unsigned long long)stats.requests,stats.peak_ranges,stats.peak_pending);
    // Coalescing requires adjacent file and GPU spans in the exact same
    // allocation; a gap or separate allocation must stay independent.
    int owner_a=0,owner_b=0;
    const wds_nvme::range first{4096,dst.data()+4096,4096}, second{8192,dst.data()+8192,4096},
        file_gap{8193,dst.data()+8192,4096}, memory_gap{8192,dst.data()+8193,4096};
    if(!wds_nvme::adjacent(first,second,&owner_a,&owner_a) ||
       wds_nvme::adjacent(first,second,&owner_a,&owner_b) ||
       wds_nvme::adjacent(first,second,nullptr,nullptr) ||
       wds_nvme::adjacent(first,file_gap,&owner_a,&owner_a) ||
       wds_nvme::adjacent(first,memory_gap,&owner_a,&owner_a)) return 17;
    // Tiny tensors may straddle the aligned group's middle boundary.
    if(wds_nvme::covered_middle(0,1024,2048,4096)!=0 ||
       wds_nvme::covered_middle(1024,2048,2048,4096)!=1024 ||
       wds_nvme::covered_middle(3072,2048,2048,4096)!=2048 ||
       wds_nvme::covered_middle(5120,2048,2048,4096)!=1024 ||
       wds_nvme::covered_middle(7168,1024,2048,4096)!=0) return 18;
    std::puts("Overlapped queue byte equality, independent ranges, overlap rejection, EOF drain, reuse and coalescing bounds passed.");
    return 0;
}
