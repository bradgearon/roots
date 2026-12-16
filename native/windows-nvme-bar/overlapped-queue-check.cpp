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
    // Check the measured packed defaults, legacy behavior, explicit
    // overrides, and the actual depth cap for oversized requests.
    _putenv_s("WDS_NVME_QUEUE_DEPTH","");
    _putenv_s("WDS_NVME_CHUNK_KIB","");
    _putenv_s("WDS_NVME_INFLIGHT_MIB","");
    _putenv_s("WDS_NVME_STREAMING_COPY","");
    const auto packed_defaults=wds_nvme::model_settings(true);
    if(packed_defaults.streaming_copy) return 62;
    _putenv_s("WDS_NVME_STREAMING_COPY","1");
    if(!wds_nvme::model_settings(true).streaming_copy) return 63;
    _putenv_s("WDS_NVME_STREAMING_COPY","");
    const auto legacy_defaults=wds_nvme::model_settings(false);
    const auto probe_defaults=wds_nvme::from_environment();
    if(packed_defaults.depth!=8 || packed_defaults.chunk!=8*wds_nvme::MiB ||
       legacy_defaults.depth!=32 || legacy_defaults.chunk!=wds_nvme::MiB ||
       probe_defaults.depth!=8 || probe_defaults.chunk!=wds_nvme::MiB) return 27;
    _putenv_s("WDS_NVME_CHUNK_KIB","16384");
    if(wds_nvme::model_settings(true).depth!=4) return 28;
    _putenv_s("WDS_NVME_QUEUE_DEPTH","32");
    const auto explicit_settings=wds_nvme::model_settings(true);
    if(explicit_settings.depth!=32 || explicit_settings.chunk!=16*wds_nvme::MiB ||
       wds_nvme::bounded_depth(explicit_settings.depth,explicit_settings.chunk,32)!=4 ||
       wds_nvme::bounded_depth(8,8*wds_nvme::MiB,1)!=1) return 29;
    _putenv_s("WDS_NVME_QUEUE_DEPTH","");
    _putenv_s("WDS_NVME_INFLIGHT_MIB","128");
    const auto expanded=wds_nvme::model_settings(true);
    if(expanded.depth!=8 || expanded.chunk!=16*wds_nvme::MiB || expanded.budget!=128*wds_nvme::MiB ||
       wds_nvme::bounded_depth(16,16*wds_nvme::MiB,32,expanded.budget)!=8) return 30;
    _putenv_s("WDS_NVME_INFLIGHT_MIB","256");
    if(wds_nvme::model_settings(true).depth!=16 ||
       wds_nvme::bounded_depth(32,16*wds_nvme::MiB,32,256*wds_nvme::MiB)!=16 ||
       wds_nvme::bounded_depth(32,16*wds_nvme::MiB,32,257*wds_nvme::MiB)!=0) return 31;
    _putenv_s("WDS_NVME_CHUNK_KIB","32768");
    if(wds_nvme::model_settings(true).chunk!=32*wds_nvme::MiB ||
       wds_nvme::model_settings(true).depth!=8 ||
       wds_nvme::model_settings(false).chunk!=32*wds_nvme::MiB) return 41;
    _putenv_s("WDS_NVME_CHUNK_KIB","65536");
    if(wds_nvme::model_settings(true).chunk!=64*wds_nvme::MiB ||
       wds_nvme::model_settings(true).depth!=4 ||
       wds_nvme::bounded_depth(32,64*wds_nvme::MiB,32,128*wds_nvme::MiB)!=2 ||
       wds_nvme::from_environment().chunk!=wds_nvme::MiB) return 42;
    _putenv_s("WDS_NVME_CHUNK_KIB","65537");
    if(wds_nvme::model_settings(true).chunk!=8*wds_nvme::MiB) return 43;
    _putenv_s("WDS_NVME_CHUNK_KIB","16384");
    _putenv_s("WDS_NVME_INFLIGHT_MIB","257");
    if(wds_nvme::model_settings(true).budget!=64*wds_nvme::MiB) return 32;
    _putenv_s("WDS_NVME_INFLIGHT_MIB","");
    _putenv_s("WDS_NVME_CHUNK_KIB","");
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
    // A validated short final sector must match the actual EOF length.
    // Buffered temporary file exercises the completion accounting; this
    // is not a claim of Windows unbuffered/GPU support.
    struct aligned_memory {
        void * p=VirtualAlloc(nullptr,8192,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
        ~aligned_memory(){if(p) VirtualFree(p,0,MEM_RELEASE);}
    } mem;
    if(!mem.p) return 19;
    std::memset(mem.p,0xcd,8192);
    const wds_nvme::range final_sector{n-137,mem.p,4096,137};
    if(!q.run_many(in.h,&final_sector,1,4096,{8,4096},stats) ||
        stats.completed!=137 || std::memcmp(mem.p,src.data()+n-137,137)) return 20;
    for(size_t i=137;i<8192;++i)
        if(static_cast<unsigned char *>(mem.p)[i]!=0xcd) return 21;
    // Staged EOF must copy only the actual completed length, not the
    // requested sector size; shared padding must remain untouched.
    std::memset(mem.p,0xcd,8192);
    if(!q.run_many(in.h,&final_sector,1,4096,{8,4096,64*wds_nvme::MiB,true},stats) ||
        stats.completed!=137 || stats.staged_bytes!=137 ||
        stats.staging_capacity!=4096 || std::memcmp(mem.p,src.data()+n-137,137)) return 50;
    for(size_t i=137;i<8192;++i)
        if(static_cast<unsigned char *>(mem.p)[i]!=0xcd) return 51;
    const wds_nvme::range wrong_short{n-137,mem.p,4096,138};
    if(q.run_many(in.h,&wrong_short,1,4096,{8,4096},stats) ||
        stats.error!=ERROR_HANDLE_EOF) return 22;
    const wds_nvme::range invalid_short{0,mem.p,8192,137};
    if(q.run_many(in.h,&invalid_short,1,4096,{8,4096},stats) ||
        stats.error!=ERROR_INVALID_PARAMETER || stats.requests) return 23;
    // A whole-context queue can exceed the historical 64-range batch
    // limit, while the number/bytes of outstanding requests stay bounded.
    std::vector<wds_nvme::range> model;
    constexpr size_t count=719, block=4096;
    for(size_t i=0;i<count;++i) model.push_back({i*block,dst.data()+i*block,block});
    std::reverse(model.begin(),model.end());
    if(!q.run_many(in.h,model.data(),model.size(),1,{32,4096},stats) ||
       stats.completed!=count*block || stats.requests!=count ||
       stats.peak_pending>32 || std::memcmp(dst.data(),src.data(),count*block)) return 24;
    model.back().destination=static_cast<unsigned char *>(model.front().destination)+1;
    if(q.run_many(in.h,model.data(),model.size(),1,{32,4096},stats) ||
       stats.error!=ERROR_INVALID_PARAMETER || stats.requests) return 25;
    wds_nvme::range packed{4096,dst.data()+4096,8192};
    const wds_nvme::range shared{8192,dst.data()+8192,8192},
        conflicting{8192,dst.data()+8193,4096};
    if(wds_nvme::merge_mapped(packed,conflicting,&owner_a,&owner_a) ||
       wds_nvme::merge_mapped(packed,shared,&owner_a,&owner_b) ||
       !wds_nvme::merge_mapped(packed,shared,&owner_a,&owner_a) ||
       packed.bytes!=12288 || !q.run_many(in.h,&packed,1,1,{32,4096},stats) ||
       std::memcmp(packed.destination,src.data()+packed.offset,packed.bytes)) return 26;
    // Exercise the expanded queue with a real large ordinary file,
    // while keeping RAM use bounded. The last partial read is included.
    constexpr size_t big_n=257*wds_nvme::MiB+137;
    temporary large;
    if(!GetTempFileNameW(dir,L"rbi",0,large.path)) return 33;
    std::vector<unsigned char> big_src(big_n),big_dst(big_n+16,0xcd);
    for(size_t i=0;i<big_n;++i) big_src[i]=static_cast<unsigned char>((i*29+i/4096)%251);
    {
        file out;
        out.h=CreateFileW(large.path,GENERIC_WRITE,0,nullptr,CREATE_ALWAYS,0,nullptr);
        DWORD written=0;
        if(out.h==INVALID_HANDLE_VALUE || !WriteFile(out.h,big_src.data(),DWORD(big_n),&written,nullptr) || written!=big_n) return 34;
    }
    file big_in;
    big_in.h=CreateFileW(large.path,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OVERLAPPED,nullptr);
    if(big_in.h==INVALID_HANDLE_VALUE) return 35;
    for(size_t budget:{64u,128u,256u}) {
        const wds_nvme::settings cfg{budget/16,16*wds_nvme::MiB,budget*wds_nvme::MiB};
        std::fill(big_dst.begin(),big_dst.end(),0xcd);
        if(!q.run(big_in.h,0,big_dst.data(),big_n,1,cfg,stats) ||
           stats.completed!=big_n || stats.effective_depth!=cfg.depth ||
           stats.requests!=(big_n+cfg.chunk-1)/cfg.chunk ||
           stats.peak_pending>cfg.depth || stats.peak_pending_bytes>cfg.budget ||
           std::memcmp(big_dst.data(),big_src.data(),big_n)) return 36;
        for(size_t i=big_n;i<big_dst.size();++i) if(big_dst[i]!=0xcd) return 37;
    }
    if(q.run(big_in.h,0,big_dst.data(),big_n,1,{16,16*wds_nvme::MiB,257*wds_nvme::MiB},stats) || stats.requests) return 38;
    if(q.run(big_in.h,big_n-137,big_dst.data(),32*wds_nvme::MiB,1,{16,16*wds_nvme::MiB,256*wds_nvme::MiB},stats)) return 39;
    if(!q.run(big_in.h,0,big_dst.data(),big_n,1,{16,16*wds_nvme::MiB,256*wds_nvme::MiB},stats) ||
       std::memcmp(big_dst.data(),big_src.data(),big_n)) return 40;
    // Hold the outstanding byte budget fixed; exercise full requests,
    // multiple in-flight slots, and a final short request for each size.
    for(size_t request_mib:{8u,16u,32u,64u}) {
        const wds_nvme::settings cfg{256/request_mib,request_mib*wds_nvme::MiB,256*wds_nvme::MiB};
        std::fill(big_dst.begin(),big_dst.end(),0xcd);
        if(!q.run(big_in.h,0,big_dst.data(),big_n,1,cfg,stats) ||
           stats.completed!=big_n || stats.effective_depth!=cfg.depth ||
           stats.chunk_bytes!=cfg.chunk ||
           stats.requests!=(big_n+cfg.chunk-1)/cfg.chunk ||
           stats.peak_pending>cfg.depth || stats.peak_pending_bytes>cfg.budget ||
           std::memcmp(big_dst.data(),big_src.data(),big_n)) return 44;
        for(size_t i=big_n;i<big_dst.size();++i) if(big_dst[i]!=0xcd) return 45;
        std::printf("fixed-budget request_mib=%zu depth=%zu requests=%llu peak_pending_bytes=%zu\n",
            request_mib,cfg.depth,(unsigned long long)stats.requests,stats.peak_pending_bytes);
    }
    if(q.run(big_in.h,0,big_dst.data(),big_n,1,{4,65*wds_nvme::MiB,256*wds_nvme::MiB},stats) ||
       stats.error!=ERROR_INVALID_PARAMETER || stats.requests) return 46;
    // Force an overrun at EOF with large reads and verify that the
    // cancelled/drained queue is reusable without any late writes.
    if(q.run(big_in.h,big_n-137,big_dst.data(),128*wds_nvme::MiB,1,{4,64*wds_nvme::MiB,256*wds_nvme::MiB},stats)) return 47;
    std::fill(big_dst.begin(),big_dst.end(),0xcd);
    if(!q.run(big_in.h,0,big_dst.data(),big_n,1,{4,64*wds_nvme::MiB,256*wds_nvme::MiB},stats) ||
       std::memcmp(big_dst.data(),big_src.data(),big_n)) return 48;
    for(size_t i=big_n;i<big_dst.size();++i) if(big_dst[i]!=0xcd) return 49;
    // Real large ordinary file, staged publication, all request sizes.
    // A single slot is never reused until its completed bytes are copied.
    for(size_t request_mib:{8u,16u,32u,64u}) {
        const wds_nvme::settings cfg{256/request_mib,request_mib*wds_nvme::MiB,256*wds_nvme::MiB,true};
        std::fill(big_dst.begin(),big_dst.end(),0xcd);
        if(!q.run(big_in.h,0,big_dst.data(),big_n,1,cfg,stats) ||
           stats.completed!=big_n || stats.staged_bytes!=big_n ||
           stats.staging_capacity!=cfg.depth*cfg.chunk ||
           stats.peak_pending_bytes>cfg.budget ||
           std::memcmp(big_dst.data(),big_src.data(),big_n)) return 52;
        for(size_t i=big_n;i<big_dst.size();++i) if(big_dst[i]!=0xcd) return 53;
    }
    const wds_nvme::settings staged{4,64*wds_nvme::MiB,256*wds_nvme::MiB,true};
    if(q.run(big_in.h,big_n-137,big_dst.data(),128*wds_nvme::MiB,1,staged,stats)) return 54;
    std::fill(big_dst.begin(),big_dst.end(),0xcd);
    if(!q.run(big_in.h,0,big_dst.data(),big_n,1,staged,stats) ||
       stats.staged_bytes!=big_n || std::memcmp(big_dst.data(),big_src.data(),big_n)) return 55;
    for(size_t i=big_n;i<big_dst.size();++i) if(big_dst[i]!=0xcd) return 56;
    // Exercise actual FILE_FLAG_NO_BUFFERING with aligned ordinary RAM.
    // Use 64 KiB alignment (at least the supported physical sector size)
    // and complete sectors only, so filesystem-specific short-EOF
    // behavior cannot make the bulk transfer test ambiguous.
    constexpr size_t disk_align=64*1024;
    constexpr size_t bulk_n=257*wds_nvme::MiB;
    struct bulk_memory {
        void * p=VirtualAlloc(nullptr,bulk_n+disk_align,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
        ~bulk_memory(){if(p) VirtualFree(p,0,MEM_RELEASE);}
    } bulk_dst;
    if(!bulk_dst.p || reinterpret_cast<uintptr_t>(bulk_dst.p)%disk_align) return 57;
    file unbuffered_in;
    unbuffered_in.h=CreateFileW(large.path,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
        FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,nullptr);
    if(unbuffered_in.h==INVALID_HANDLE_VALUE) return 58;
    auto * bulk=static_cast<unsigned char *>(bulk_dst.p);
    // Nonzero file offsets and reversed submission order exercise the
    // independent file-offset / destination-offset contract.
    const wds_nvme::range disk_ranges[]={
        {128*wds_nvme::MiB,bulk+128*wds_nvme::MiB,128*wds_nvme::MiB},
        {disk_align,bulk+disk_align,128*wds_nvme::MiB-disk_align}
    };
    for(size_t request_mib:{8u,16u,32u,64u}) {
        const wds_nvme::settings cfg{256/request_mib,request_mib*wds_nvme::MiB,256*wds_nvme::MiB,true};
        std::memset(bulk,0xcd,bulk_n+disk_align);
        if(!q.run_many(unbuffered_in.h,disk_ranges,2,disk_align,cfg,stats) ||
           stats.completed!=256*wds_nvme::MiB-disk_align ||
           stats.staged_bytes!=stats.completed || stats.staging_capacity>cfg.budget ||
           std::memcmp(bulk+disk_align,big_src.data()+disk_align,256*wds_nvme::MiB-disk_align)) return 59;
        for(size_t i=0;i<disk_align;++i) if(bulk[i]!=0xcd) return 60;
        for(size_t i=256*wds_nvme::MiB;i<bulk_n+disk_align;++i) if(bulk[i]!=0xcd) return 61;
    }
    // Compare streaming stores and memcpy, including arbitrary residues,
    // exact end guards and the short EOF path.
    for(size_t residue:{0u,1u,15u,63u}) {
        const size_t bytes=1024*1024+13;
        std::vector<unsigned char> copy_dst(bytes+128,0xcd);
        const auto streamed=wds_nvme::copy_completed(copy_dst.data()+residue+1,
            big_src.data()+7,bytes,true);
        if(!streamed || streamed>bytes || std::memcmp(copy_dst.data()+residue+1,big_src.data()+7,bytes)) return 64;
        for(size_t i=0;i<=residue;++i) if(copy_dst[i]!=0xcd) return 65;
        for(size_t i=residue+1+bytes;i<copy_dst.size();++i) if(copy_dst[i]!=0xcd) return 66;
    }
    const wds_nvme::settings streaming_cfg{4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,true};
    std::memset(bulk,0xcd,bulk_n+disk_align);
    if(!q.run_many(unbuffered_in.h,disk_ranges,2,disk_align,streaming_cfg,stats) ||
        stats.streamed_bytes!=stats.staged_bytes ||
        std::memcmp(bulk+disk_align,big_src.data()+disk_align,256*wds_nvme::MiB-disk_align)) return 67;
    for(size_t i=0;i<disk_align;++i) if(bulk[i]!=0xcd) return 68;
    for(size_t i=256*wds_nvme::MiB;i<bulk_n+disk_align;++i) if(bulk[i]!=0xcd) return 69;
    std::memset(mem.p,0xcd,8192);
    if(!q.run_many(in.h,&final_sector,1,4096,{8,4096,64*wds_nvme::MiB,true,true},stats) ||
        stats.staged_bytes!=137 || stats.streamed_bytes || std::memcmp(mem.p,src.data()+n-137,137)) return 70;
    for(size_t i=137;i<8192;++i) if(static_cast<unsigned char *>(mem.p)[i]!=0xcd) return 71;
    // A 4 MiB request with a 64 MiB configured chunk needs only 4 MiB
    // of actual staging. Retain exact byte count and configured chunk.
    {
        std::vector<unsigned char> small(4*wds_nvme::MiB);
        const wds_nvme::settings large_chunk{4,64*wds_nvme::MiB,256*wds_nvme::MiB,true,false};
        if(!q.run(in.h,0,small.data(),small.size(),1,large_chunk,stats)||
           stats.staging_capacity!=small.size()||stats.chunk_bytes!=64*wds_nvme::MiB||
           stats.staged_bytes!=small.size()||std::memcmp(small.data(),src.data(),small.size())) return 72;
    }
    std::puts("Overlapped queue, staged publication, 719-range plan, 64/128/256 MiB budgets, 8/16/32/64 MiB requests, shared sectors, EOF drain and byte equality passed.");
    return 0;
}
