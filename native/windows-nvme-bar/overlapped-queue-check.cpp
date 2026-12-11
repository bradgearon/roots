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
    std::puts("Overlapped queue byte equality, bounds, EOF drain and reuse passed.");
    return 0;
}
