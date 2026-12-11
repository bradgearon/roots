// Windows local NVMe to existing portable Vulkan mapped weights.
// Experimental: no application staging for accepted aligned reads.
// ReadFile completion is NOT proof of physical peer-to-peer DMA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#include <io.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <stdexcept>
#include <string>
#include <vector>
#include "wds-vulkan-bar-loader.h"
#include "wds-overlapped-read.h"
#include "llama-mmap.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

namespace {
constexpr size_t MiB = 1024ull*1024;
struct handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~handle() { reset(); }
    handle() = default;
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
    bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
    void reset(HANDLE next = INVALID_HANDLE_VALUE) { if (valid()) CloseHandle(h); h = next; }
};
bool enabled(const char * key) {
    const char * v = std::getenv(key);
    return v && std::strcmp(v,"1")==0;
}
bool same_file(const BY_HANDLE_FILE_INFORMATION & a, const BY_HANDLE_FILE_INFORMATION & b) {
    return a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
        a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow &&
        a.nFileSizeHigh == b.nFileSizeHigh && a.nFileSizeLow == b.nFileSizeLow &&
        CompareFileTime(&a.ftLastWriteTime,&b.ftLastWriteTime)==0;
}
bool confirmed_nvme(HANDLE file) {
    std::vector<wchar_t> path(32768);
    DWORD n = GetFinalPathNameByHandleW(file,path.data(),DWORD(path.size()),VOLUME_NAME_GUID);
    if (!n || n >= path.size() || std::wcsncmp(path.data(),L"\\\\?\\Volume{",11)!=0) return false;
    auto end = std::wcschr(path.data(),L'}');
    if (!end) return false;
    end[1] = 0;
    handle volume;
    volume.h = CreateFileW(path.data(),0,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr);
    if (!volume.valid()) return false;
    VOLUME_DISK_EXTENTS extents{};
    DWORD got = 0;
    if (!DeviceIoControl(volume.h,IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,nullptr,0,&extents,sizeof(extents),&got,nullptr) ||
        got < sizeof(extents) || extents.NumberOfDiskExtents != 1) return false;
    handle disk;
    auto name = L"\\\\.\\PhysicalDrive" + std::to_wstring(extents.Extents[0].DiskNumber);
    disk.h = CreateFileW(name.c_str(),0,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,0,nullptr);
    if (!disk.valid()) return false;
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceProperty; q.QueryType = PropertyStandardQuery;
    alignas(STORAGE_DEVICE_DESCRIPTOR) std::array<unsigned char,4096> desc{};
    return DeviceIoControl(disk.h,IOCTL_STORAGE_QUERY_PROPERTY,&q,sizeof(q),desc.data(),DWORD(desc.size()),&got,nullptr) &&
        got >= offsetof(STORAGE_DEVICE_DESCRIPTOR,BusType)+sizeof(STORAGE_BUS_TYPE) &&
        reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(desc.data())->BusType == BusTypeNvme;
}
using reader = bool (*)(void *,void *,size_t,bool);
using bar_read = bool (*)(ggml_tensor *,size_t,reader,void *);
struct request {
    HANDLE direct, buffered;
    size_t alignment, offset, bytes;
    const unsigned char * reference;
    bool * direct_failed;
    bool * buffered_failed;
    wds_nvme::queue * queue;
    wds_nvme::settings config;
    uint64_t requests=0;
    size_t peak_pending=0;
    size_t unbuffered=0, cached=0, edges=0;
    bool uma=false;
    DWORD direct_error=0, buffered_error=0;
    bool range(HANDLE file,size_t off,unsigned char * dst,size_t count,size_t align,DWORD & error) {
        wds_nvme::stats stats{};
        bool ok=queue->run(file,off,dst,count,align,config,stats);
        error=stats.error;
        requests+=stats.requests;
        peak_pending=std::max(peak_pending,stats.peak_pending);
        return ok;
    }
    static bool read(void * opaque,void * mapped,size_t count,bool shared_memory) {
        auto & r=*static_cast<request *>(opaque);
        if (!mapped || count!=r.bytes) return false;
        r.uma=shared_memory;
        auto * dst=static_cast<unsigned char *>(mapped);
        // Unbuffered I/O requires compatible source/destination sector
        // residues. Never enlarge a transfer into an adjacent allocation.
        if (r.alignment && !*r.direct_failed && r.direct!=INVALID_HANDLE_VALUE) {
            const size_t head=(r.alignment-r.offset%r.alignment)%r.alignment;
            const size_t middle=head<count?((count-head)/r.alignment)*r.alignment:0;
            if (middle && (reinterpret_cast<uintptr_t>(dst)+head)%r.alignment==0) {
                if (r.range(r.direct,r.offset+head,dst+head,middle,r.alignment,r.direct_error)) {
                    if (head) std::memcpy(dst,r.reference,head);
                    const size_t tail=count-head-middle;
                    if (tail) std::memcpy(dst+head+middle,r.reference+head+middle,tail);
                    r.unbuffered=middle; r.edges=head+tail;
                    return true;
                }
                // A synchronous rejection/short read may have written part
                // of the tensor. The next path must overwrite ALL its bytes.
                *r.direct_failed=true;
            }
        }
        // For incongruent GGUF offsets, read the exact range directly into
        // the same mapped device allocation. Windows may use the file cache
        // or a kernel bounce buffer; this is NOT unbuffered or peer DMA.
        if (!*r.buffered_failed && r.buffered!=INVALID_HANDLE_VALUE) {
            if (r.range(r.buffered,r.offset,dst,count,1,r.buffered_error)) {
                r.cached=count;
                return true;
            }
            *r.buffered_failed=true;
        }
        // Let the upstream loader overwrite the entire tensor. No new
        // application staging allocation or GPU copy is introduced here.
        return false;
    }
};
}
// A physical RTX 5080 test returned success from ReadFile but incorrect
// GPU-visible bytes. Never publish unverified experimental weights.
bool wds_vulkan_bar_enabled() {
    return enabled("WDS_LLAMA_VULKAN_BAR") && enabled("WDS_LLAMA_VULKAN_BAR_VERIFY");
}
struct wds_vulkan_bar_loader::impl {
    handle source, cached_source;
    wds_nvme::queue queue;
    const wds_nvme::settings config=wds_nvme::from_environment();
    uint64_t requests=0;
    size_t peak_pending=0;
    int source_fd=-1;
    size_t alignment=0;
    bool source_failed=false, direct_failed=false, buffered_failed=false;
    const bool verify=enabled("WDS_LLAMA_VULKAN_BAR_VERIFY");
    uint64_t accepted=0, buffered=0, edges=0, verified=0, tensors=0, skipped=0, failures=0, buffered_failures=0, fallback=0, candidates=0, shared=0;
    std::chrono::steady_clock::duration elapsed{};
    ~impl() {
        LLAMA_LOG_INFO("WDS Vulkan NVMe queue: configured_depth=%zu chunk_bytes=%zu requests=%llu peak_pending=%zu\n",
            config.depth,config.chunk,(unsigned long long)requests,peak_pending);
        LLAMA_LOG_INFO("WDS Vulkan storage v2: tensors=%llu unbuffered_bytes=%llu buffered_bytes=%llu edge_bytes=%llu verified_bytes=%llu candidate_bytes=%llu fallback_bytes=%llu shared_memory_bytes=%llu skipped=%llu unbuffered_failures=%llu buffered_failures=%llu read_ms=%.3f native_p2p_qualified=false\n",
            (unsigned long long)tensors,(unsigned long long)accepted,(unsigned long long)buffered,(unsigned long long)edges,
            (unsigned long long)verified,(unsigned long long)candidates,(unsigned long long)fallback,(unsigned long long)shared,
            (unsigned long long)skipped,(unsigned long long)failures,(unsigned long long)buffered_failures,
            std::chrono::duration<double,std::milli>(elapsed).count());
    }
    bool open(const llama_file & file) {
        const int fd=file.file_id();
        if (fd<0) return false;
        if (fd==source_fd) return !source_failed;
        source.reset(); cached_source.reset(); alignment=0; source_fd=fd; source_failed=true;
        direct_failed=false; buffered_failed=false;
        HANDLE original=reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (!original || original==INVALID_HANDLE_VALUE || GetFileType(original)!=FILE_TYPE_DISK) return false;
        BY_HANDLE_FILE_INFORMATION before{},after{};
        if (!GetFileInformationByHandle(original,&before) ||
            (before.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE)) ||
            !confirmed_nvme(original)) {
            LLAMA_LOG_INFO("WDS Vulkan BAR: source not a confirmed ordinary local NVMe file; mapped fallback\n");
            return false;
        }
        // Reopen the same actual model, sharing reads only. Never bypass
        // filesystem permissions or submit raw disk requests.
        cached_source.reset(ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED));
        if (!cached_source.valid() || !GetFileInformationByHandle(cached_source.h,&after) || !same_file(before,after)) {
            cached_source.reset(); buffered_failed=true;
        }
        source.reset(ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED));
        FILE_STORAGE_INFO sectors{};
        FILE_ALIGNMENT_INFO align{};
        if (source.valid() && GetFileInformationByHandle(source.h,&after) && same_file(before,after) &&
            GetFileInformationByHandleEx(source.h,FileStorageInfo,&sectors,sizeof(sectors)) &&
            GetFileInformationByHandleEx(source.h,FileAlignmentInfo,&align,sizeof(align)) &&
            sectors.LogicalBytesPerSector) {
            alignment=std::max({size_t(sectors.LogicalBytesPerSector),size_t(sectors.PhysicalBytesPerSectorForAtomicity),
                size_t(sectors.PhysicalBytesPerSectorForPerformance),size_t(sectors.FileSystemEffectivePhysicalBytesPerSectorForAtomicity),
                size_t(align.AlignmentRequirement)+1});
        }
        if (!alignment || (alignment&(alignment-1)) || alignment>MiB) {
            source.reset(); alignment=0; direct_failed=true;
            LLAMA_LOG_INFO("WDS Vulkan storage: unbuffered file reopen/alignment unavailable; try buffered mapped destination\n");
        }
        source_failed=!source.valid() && !cached_source.valid();
        return !source_failed;
    }
    bool load(const llama_file & file,size_t offset,ggml_tensor * t,size_t bytes,const void * reference) {
        if (!t || !t->buffer || !t->data || !reference || t->view_src || t->view_offs || !ggml_is_contiguous(t) ||
            !bytes || bytes!=ggml_nbytes(t) || offset>file.size() || bytes>file.size()-offset ||
            offset>size_t(INT64_MAX) || bytes>size_t(INT64_MAX)-offset ||
            ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_is_host(t->buffer)) return false;
        auto * type=ggml_backend_buffer_get_type(t->buffer);
        auto * dev=ggml_backend_buft_get_device(type);
        if (!dev || type!=ggml_backend_dev_buffer_type(dev)) return false;
        auto * reg=ggml_backend_dev_backend_reg(dev);
        if (!reg) return false;
        auto call=reinterpret_cast<bar_read>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_read_v2"));
        if (!call) return false;
        candidates+=bytes;
        if (!open(file)) { ++skipped; fallback+=bytes; return false; }
        request r{source.h,cached_source.h,alignment,offset,bytes,static_cast<const unsigned char *>(reference),&direct_failed,&buffered_failed,&queue,config};
        auto start=std::chrono::steady_clock::now();
        bool ok=call(t,bytes,request::read,&r);
        requests+=r.requests;
        peak_pending=std::max(peak_pending,r.peak_pending);
        elapsed+=std::chrono::steady_clock::now()-start;
        if (r.direct_error) {
            ++failures;
            LLAMA_LOG_WARN("WDS Vulkan storage: unbuffered request rejected Win32=%lu; trying ordinary mapped destination\n",(unsigned long)r.direct_error);
        }
        if (r.buffered_error) {
            ++buffered_failures;
            LLAMA_LOG_WARN("WDS Vulkan storage: buffered request rejected Win32=%lu; upstream fallback\n",(unsigned long)r.buffered_error);
        }
        if (!ok) { ++skipped; fallback+=bytes; return false; }
        if (r.unbuffered+r.cached+r.edges!=bytes)
            throw std::runtime_error("Vulkan storage: incomplete tensor accounting");
        // Explicit qualification only: cover all tensor bytes, including
        // edges and buffered reads. On UMA upstream may read mapped shared
        // memory rather than using a dedicated device-to-host transfer.
        if (verify) {
            std::vector<unsigned char> actual(std::min(4*MiB,bytes));
            for (size_t at=0;at<bytes;) {
                size_t n=std::min(actual.size(),bytes-at);
                ggml_backend_tensor_get(t,actual.data(),at,n);
                if (std::memcmp(actual.data(),r.reference+at,n)) {
                    LLAMA_LOG_ERROR("WDS Vulkan storage: weight byte mismatch in %s\n",t->name);
                    throw std::runtime_error("Vulkan storage qualification failed; disable experimental loader");
                }
                at+=n;
            }
            verified+=bytes;
        }
        ++tensors; accepted+=r.unbuffered; buffered+=r.cached; edges+=r.edges;
        if (r.uma) shared+=bytes;
        return true;
    }
};
wds_vulkan_bar_loader::wds_vulkan_bar_loader() {
    if (wds_vulkan_bar_enabled()) p=std::make_unique<impl>();
    else if (enabled("WDS_LLAMA_VULKAN_BAR"))
        LLAMA_LOG_WARN("WDS Vulkan storage: experimental reads suspended without explicit per-tensor verification; using upstream loader\n");
}
wds_vulkan_bar_loader::~wds_vulkan_bar_loader()=default;
bool wds_vulkan_bar_loader::load(const llama_file & f,size_t o,ggml_tensor * t,size_t n,const void * r) {
    return p && p->load(f,o,t,n,r);
}
