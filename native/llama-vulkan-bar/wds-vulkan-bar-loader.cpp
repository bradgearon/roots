// Windows local NVMe to existing NVIDIA Vulkan mapped weights.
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
#include "llama-mmap.h"
#include "llama-impl.h"
#include "ggml.h"
#include "ggml-backend.h"

namespace {
constexpr size_t MiB = 1024ull*1024;
constexpr size_t chunk = 16*MiB;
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
using reader = bool (*)(void *,void *,size_t);
using bar_read = bool (*)(ggml_tensor *,size_t,reader,void *);
struct request {
    HANDLE file;
    size_t alignment, offset, bytes;
    const unsigned char * reference;
    size_t prefix=0, interior=0;
    DWORD error=0;
    bool issued=false;
    static bool read(void * opaque,void * mapped,size_t count) {
        auto & r=*static_cast<request *>(opaque);
        if (!mapped || count!=r.bytes || !r.alignment) return false;
        auto * dst=static_cast<unsigned char *>(mapped);
        const size_t head=(r.alignment-r.offset%r.alignment)%r.alignment;
        if (head>=count || (reinterpret_cast<uintptr_t>(dst)+head)%r.alignment) return false;
        const size_t middle=((count-head)/r.alignment)*r.alignment;
        if (!middle) return false;
        LARGE_INTEGER pos{};
        pos.QuadPart=static_cast<LONGLONG>(r.offset+head);
        r.issued=true;
        if (!SetFilePointerEx(r.file,pos,nullptr,FILE_BEGIN)) { r.error=GetLastError(); return false; }
        const size_t batch=(chunk/r.alignment)*r.alignment;
        // Never round a transfer outward into neighboring tensors.
        for (size_t at=0;at<middle;) {
            DWORD got=0, n=DWORD(std::min(batch,middle-at));
            if (!ReadFile(r.file,dst+head+at,n,&got,nullptr)) { r.error=GetLastError(); return false; }
            if (got!=n) { r.error=ERROR_HANDLE_EOF; return false; }
            at+=n;
        }
        // Only unaligned edges touch the ordinary file mapping on this route.
        if (head) std::memcpy(dst,r.reference,head);
        const size_t tail=count-head-middle;
        if (tail) std::memcpy(dst+head+middle,r.reference+head+middle,tail);
        r.prefix=head; r.interior=middle;
        return true;
    }
};
}
bool wds_vulkan_bar_enabled() { return enabled("WDS_LLAMA_VULKAN_BAR"); }
struct wds_vulkan_bar_loader::impl {
    handle source;
    int source_fd=-1;
    size_t alignment=0;
    bool source_failed=false;
    const bool verify=enabled("WDS_LLAMA_VULKAN_BAR_VERIFY");
    uint64_t accepted=0, edges=0, verified=0, tensors=0, skipped=0, failures=0;
    std::chrono::steady_clock::duration elapsed{};
    ~impl() {
        LLAMA_LOG_INFO("WDS Vulkan BAR: tensors=%llu accepted_bytes=%llu edge_bytes=%llu verified_bytes=%llu skipped=%llu failures=%llu read_ms=%.3f native_p2p_qualified=false\n",
            (unsigned long long)tensors,(unsigned long long)accepted,(unsigned long long)edges,
            (unsigned long long)verified,(unsigned long long)skipped,(unsigned long long)failures,
            std::chrono::duration<double,std::milli>(elapsed).count());
    }
    bool open(const llama_file & file) {
        const int fd=file.file_id();
        if (fd<0) return false;
        if (fd==source_fd) return source.valid()&&!source_failed;
        source.reset(); alignment=0; source_fd=fd; source_failed=true;
        HANDLE original=reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (!original || original==INVALID_HANDLE_VALUE || GetFileType(original)!=FILE_TYPE_DISK) return false;
        BY_HANDLE_FILE_INFORMATION before{},after{};
        if (!GetFileInformationByHandle(original,&before) ||
            (before.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_COMPRESSED|FILE_ATTRIBUTE_ENCRYPTED|FILE_ATTRIBUTE_SPARSE_FILE)) ||
            !confirmed_nvme(original)) {
            LLAMA_LOG_INFO("WDS Vulkan BAR: source not a confirmed ordinary local NVMe file; mapped fallback\n");
            return false;
        }
        source.reset(ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_NO_BUFFERING));
        FILE_STORAGE_INFO sectors{};
        FILE_ALIGNMENT_INFO align{};
        if (!source.valid() || !GetFileInformationByHandle(source.h,&after) || !same_file(before,after) ||
            !GetFileInformationByHandleEx(source.h,FileStorageInfo,&sectors,sizeof(sectors)) ||
            !GetFileInformationByHandleEx(source.h,FileAlignmentInfo,&align,sizeof(align)) ||
            !sectors.LogicalBytesPerSector) {
            LLAMA_LOG_WARN("WDS Vulkan BAR: unbuffered reopen/alignment unavailable; mapped fallback\n");
            return false;
        }
        alignment=std::max({size_t(sectors.LogicalBytesPerSector),size_t(sectors.PhysicalBytesPerSectorForAtomicity),
            size_t(sectors.PhysicalBytesPerSectorForPerformance),size_t(sectors.FileSystemEffectivePhysicalBytesPerSectorForAtomicity),
            size_t(align.AlignmentRequirement)+1});
        if (!alignment || (alignment&(alignment-1)) || alignment>MiB) return false;
        source_failed=false; return true;
    }
    bool load(const llama_file & file,size_t offset,ggml_tensor * t,size_t bytes,const void * reference) {
        if (!t || !t->buffer || !t->data || !reference || t->view_src || t->view_offs || !ggml_is_contiguous(t) ||
            bytes<64*1024 || bytes!=ggml_nbytes(t) || offset>file.size() || bytes>file.size()-offset ||
            offset>size_t(INT64_MAX) || bytes>size_t(INT64_MAX)-offset ||
            ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_is_host(t->buffer)) return false;
        auto * type=ggml_backend_buffer_get_type(t->buffer);
        auto * dev=ggml_backend_buft_get_device(type);
        if (!dev || type!=ggml_backend_dev_buffer_type(dev)) return false;
        auto * reg=ggml_backend_dev_backend_reg(dev);
        if (!reg) return false;
        auto call=reinterpret_cast<bar_read>(ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_read_v1"));
        if (!call) return false;
        if (!open(file)) { ++skipped; return false; }
        request r{source.h,alignment,offset,bytes,static_cast<const unsigned char *>(reference)};
        auto start=std::chrono::steady_clock::now();
        bool ok=call(t,bytes,request::read,&r);
        elapsed+=std::chrono::steady_clock::now()-start;
        if (!ok) {
            ++skipped;
            // Synchronous I/O has completed. On any failure stock mapped
            // loading overwrites the entire tensor, including partial reads.
            if (r.issued) {
                ++failures; source_failed=true;
                LLAMA_LOG_WARN("WDS Vulkan BAR: unbuffered read rejected Win32=%lu; mapped fallback\n",(unsigned long)r.error);
            }
            return false;
        }
        if (!r.interior) throw std::runtime_error("Vulkan BAR: no completed bytes");
        // Independent device readback only in hardware qualification.
        if (verify) {
            std::vector<unsigned char> actual(std::min(4*MiB,r.interior));
            for (size_t at=0;at<r.interior;) {
                size_t n=std::min(actual.size(),r.interior-at);
                ggml_backend_tensor_get(t,actual.data(),r.prefix+at,n);
                if (std::memcmp(actual.data(),r.reference+r.prefix+at,n)) {
                    LLAMA_LOG_ERROR("WDS Vulkan BAR: GPU byte mismatch in %s\n",t->name);
                    throw std::runtime_error("Vulkan BAR qualification failed; disable experimental loader");
                }
                at+=n;
            }
            verified+=r.interior;
        }
        ++tensors; accepted+=r.interior; edges+=bytes-r.interior;
        return true;
    }
};
wds_vulkan_bar_loader::wds_vulkan_bar_loader() {
    if (wds_vulkan_bar_enabled()) p=std::make_unique<impl>();
}
wds_vulkan_bar_loader::~wds_vulkan_bar_loader()=default;
bool wds_vulkan_bar_loader::load(const llama_file & f,size_t o,ggml_tensor * t,size_t n,const void * r) {
    return p && p->load(f,o,t,n,r);
}
