#pragma once
// Linux userspace; read-only by default, optional explicit writable mapping.
// One CPU accessor; no external source mutations while mapped. Quiesce before
// writeback, eviction or destruction. Not a kernel/HMM driver.
#include <linux/userfaultfd.h>
#include <linux/memfd.h>
#include <linux/falloc.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/eventfd.h>
#include <poll.h>
#include <unistd.h>
#include <fcntl.h>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>
#include <algorithm>
#include <mutex>
#include <future>
#include <cstring>

namespace roots::memory {
class linux_fabric_pager {
public:
    enum class preparation { touch, reserve, populate };
    struct options { size_t max_block=8*1024*1024; bool adaptive=true; preparation prepare=preparation::touch; bool lookahead=false; bool tracked_writes=false; };
    struct counters { size_t faults=0, fetched=0; double prepare_ms=0, transfer_ms=0, map_ms=0; size_t prepared_hits=0, speculative_bytes=0, discarded_bytes=0; double speculative_work_ms=0, speculative_wait_ms=0; };
    using reader = std::function<void(size_t, void*, size_t)>;
    using writer = std::function<void(size_t, const void*, size_t)>;
private:
    size_t bytes_, page_, end_=0, run_=0;
    options opt_; reader read_; writer write_;
    int uffd_=-1, backing_=-1, stop_=-1;
    unsigned char *alias_=nullptr, *client_=nullptr;
    std::vector<unsigned char> resident_, dirty_;
    std::thread worker_; mutable std::mutex m_; counters stats_;
    // One background preparation slot, never published before provider completion.
    std::future<double> pending_; size_t pending_off_=0, pending_len_=0;
    static void check(bool yes, const char* what) { if(!yes) throw std::system_error(errno,std::generic_category(),what); }
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point a,clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
    void prepare_extent(size_t off,size_t len) {
                if(opt_.prepare==preparation::reserve) check(::fallocate(backing_,0,off,len)==0,"fallocate prepare");
                else if(opt_.prepare==preparation::populate){
#ifdef MADV_POPULATE_WRITE
                    check(::madvise(alias_+off,len,MADV_POPULATE_WRITE)==0,"MADV_POPULATE_WRITE");
#else
                    throw std::runtime_error("MADV_POPULATE_WRITE missing from build headers");
#endif
                } else for(size_t i=0;i<len;i+=page_) static_cast<volatile unsigned char*>(alias_)[off+i]=0;
    }
    size_t extent_size(size_t off,size_t run) const {
        const size_t sizes[]={page_,65536,262144,1048576,2097152,8388608};
        size_t len=opt_.adaptive?std::min(opt_.max_block,std::max(page_,sizes[run])):opt_.max_block;
        len=std::min(len,bytes_-off);
        for(size_t p=page_;p<len;p+=page_)if(resident_[(off+p)/page_]){len=p;break;}
        return len;
    }
    bool consume_prepared(size_t off,size_t len) {
        if(!pending_.valid())return false;
        auto t=clock::now();stats_.speculative_work_ms+=pending_.get();
        stats_.speculative_wait_ms+=ms(t,clock::now());
        bool hit=off==pending_off_&&len==pending_len_;
        if(hit)++stats_.prepared_hits;
        else {
            check(fallocate(backing_,FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE,pending_off_,pending_len_)==0,"discard speculative extent");
            stats_.discarded_bytes+=pending_len_;
        }
        pending_len_=0;return hit;
    }
    void schedule_next(size_t off) {
        if(!opt_.lookahead||off>=bytes_||resident_[off/page_]||(opt_.adaptive&&run_<2))return;
        const size_t len=extent_size(off,std::min<size_t>(run_+1,5));
        pending_off_=off;pending_len_=len;
        pending_=std::async(std::launch::async,[this,off,len]{
            auto t=clock::now();prepare_extent(off,len);return ms(t,clock::now());
        });
        stats_.speculative_bytes+=len;
    }
    void service() {
        for(;;){
            pollfd p[2]={{uffd_,POLLIN,0},{stop_,POLLIN,0}};
            int rc; do {rc=poll(p,2,-1);} while(rc<0&&errno==EINTR);
            check(rc>0,"poll"); if(p[1].revents&POLLIN)return;
            check((p[0].revents&POLLIN)!=0,"poll uffd");
            uffd_msg msg{}; auto got=::read(uffd_,&msg,sizeof msg); if(got<0&&(errno==EAGAIN||errno==EINTR))continue;
            if(got!=sizeof msg||msg.event!=UFFD_EVENT_PAGEFAULT||msg.arg.pagefault.flags&UFFD_PAGEFAULT_FLAG_WP)throw std::runtime_error("unexpected UFFD event");
            auto ptr=msg.arg.pagefault.address; auto base=reinterpret_cast<uintptr_t>(client_);
            if(ptr<base||ptr-base>=bytes_)throw std::runtime_error("fault outside region");
            size_t off=(ptr-base)/page_*page_;
            std::lock_guard<std::mutex> lock(m_);
            // A resident backing page can still incur a minor fault after the OS drops its PTE.
            size_t len=page_; bool existing=resident_[off/page_];
            if(!existing){
                if(opt_.adaptive)run_=(end_&&off==end_)?std::min<size_t>(run_+1,5):0;
                len=extent_size(off,run_);
                end_=off+len;
            }
            auto t0=clock::now();
            if(!existing&&!consume_prepared(off,len))prepare_extent(off,len);
            auto t1=clock::now();
            if(!existing){
                schedule_next(off+len);
                read_(off,alias_+off,len);
            }
            auto t2=clock::now();
            uffdio_continue c{};c.range.start=base+off;c.range.len=len;
            check(ioctl(uffd_,UFFDIO_CONTINUE,&c)==0,"UFFDIO_CONTINUE");
            if(c.mapped!=static_cast<long long>(len))throw std::runtime_error("short page mapping");
            auto t3=clock::now();
            if(!existing){for(size_t i=0;i<len;i+=page_)resident_[(off+i)/page_]=1;stats_.fetched+=len;}
            ++stats_.faults;stats_.prepare_ms+=ms(t0,t1);stats_.transfer_ms+=ms(t1,t2);stats_.map_ms+=ms(t2,t3);
        }
    }
    // Raw pointer mode conservatively writes every resident page. Tracked
    // mode writes only explicitly modified pages. Never publish speculation.
    // On failure retain all local pages so caller can retry; source may have
    // been partially updated. Callers must serialize all source access.
    size_t flush_locked() {
        if(!write_)return 0;
        size_t written=0;
        const auto needs_write=[this](size_t i){return resident_[i]&&(!opt_.tracked_writes||dirty_[i]);};
        for(size_t i=0;i<resident_.size();){
            if(!needs_write(i)){++i;continue;}
            const size_t first=i;
            const size_t cap=std::min(resident_.size()-first,opt_.max_block/page_);
            while(i-first<cap&&needs_write(i))++i;
            const size_t off=first*page_,n=(i-first)*page_;
            write_(off,alias_+off,n);
            written+=n;
        }
        // Clear only after the complete flush succeeds. Failed writes can retry.
        if(opt_.tracked_writes)std::fill(dirty_.begin(),dirty_.end(),0);
        return written;
    }
    void cleanup() noexcept {
        if(worker_.joinable()){uint64_t one=1; if(::write(stop_,&one,sizeof one)!=sizeof one)std::abort();worker_.join();}
        if(pending_.valid()){try{pending_.get();}catch(...){/* unpublished backing discarded on destruction */}}
        if(client_)munmap(client_,bytes_);
        if(alias_)munmap(alias_,bytes_);
        if(uffd_>=0)close(uffd_);
        if(backing_>=0)close(backing_);
        if(stop_>=0)close(stop_);
    }
public:
    linux_fabric_pager(size_t bytes,reader source,options opt,writer sink={}):bytes_(bytes),page_(0),opt_(opt),read_(std::move(source)),write_(std::move(sink)){
        try{
            long p=sysconf(_SC_PAGESIZE); if(p<=0)throw std::runtime_error("page size unavailable");page_=size_t(p);
            if(!read_||!bytes_||bytes_%page_||!opt_.max_block||opt_.max_block%page_||bytes_>size_t(std::numeric_limits<off_t>::max()))throw std::invalid_argument("invalid pager geometry");
            resident_.resize(bytes_/page_);
            if(opt_.tracked_writes){if(!write_)throw std::invalid_argument("tracked writes require a sink");dirty_.resize(resident_.size());}
            uffd_=syscall(SYS_userfaultfd,O_CLOEXEC|O_NONBLOCK|UFFD_USER_MODE_ONLY);check(uffd_>=0,"userfaultfd");
            uffdio_api api{};api.api=UFFD_API;api.features=UFFD_FEATURE_MINOR_SHMEM|UFFD_FEATURE_MISSING_SHMEM;
            check(ioctl(uffd_,UFFDIO_API,&api)==0,"UFFDIO_API");if((api.features&(UFFD_FEATURE_MINOR_SHMEM|UFFD_FEATURE_MISSING_SHMEM))!=(UFFD_FEATURE_MINOR_SHMEM|UFFD_FEATURE_MISSING_SHMEM))throw std::runtime_error("missing shmem features");
            backing_=syscall(SYS_memfd_create,"roots-fabric-pages",MFD_CLOEXEC);check(backing_>=0,"memfd_create");check(ftruncate(backing_,bytes_)==0,"ftruncate");
            auto a=mmap(nullptr,bytes_,PROT_READ|PROT_WRITE,MAP_SHARED,backing_,0);check(a!=MAP_FAILED,"alias mmap");alias_=static_cast<unsigned char*>(a);
            auto c=mmap(nullptr,bytes_,PROT_READ|((write_&&!opt_.tracked_writes)?PROT_WRITE:0),MAP_SHARED,backing_,0);check(c!=MAP_FAILED,"client mmap");client_=static_cast<unsigned char*>(c);
            uffdio_register reg{};reg.range.start=reinterpret_cast<uintptr_t>(client_);reg.range.len=bytes_;reg.mode=UFFDIO_REGISTER_MODE_MISSING|UFFDIO_REGISTER_MODE_MINOR;
            check(ioctl(uffd_,UFFDIO_REGISTER,&reg)==0,"UFFDIO_REGISTER");if(!(reg.ioctls&(1ULL<<_UFFDIO_CONTINUE)))throw std::runtime_error("CONTINUE unavailable");
            stop_=eventfd(0,EFD_CLOEXEC);check(stop_>=0,"eventfd");
            // Fail closed on provider failure: no corrupt or uninitialized page is published.
            worker_=std::thread([this]{try{service();}catch(const std::exception& e){std::fprintf(stderr,"fatal pager failure: %s\n",e.what());std::abort();}catch(...){std::abort();}});
        }catch(...){cleanup();throw;}
    }
    ~linux_fabric_pager(){cleanup();}
    linux_fabric_pager(const linux_fabric_pager&)=delete; linux_fabric_pager& operator=(const linux_fabric_pager&)=delete;
    const unsigned char* data() const noexcept{return client_;}
    unsigned char* writable_data(){if(!write_||opt_.tracked_writes)throw std::logic_error("raw writable pointer unavailable");return client_;}
    // Single CPU accessor contract. Source must be an ordinary valid
    // non-overlapping buffer. Do NOT hold m_ during stores: the fault worker
    // may need it to materialize the destination before memcpy can finish.
    void write_bytes(size_t off,const void* src,size_t len){
        if(!opt_.tracked_writes)throw std::logic_error("tracked writes not enabled");
        if(off>bytes_||len>bytes_-off||(!src&&len))throw std::out_of_range("write range");
        if(!len)return;
        // The client is genuinely read-only in tracked mode. Fault in each
        // affected page before taking the lock, then write through the private
        // alias. Both mappings share the same memfd pages.
        const size_t first=off/page_,last=(off+len-1)/page_;
        for(size_t i=first;i<=last;++i){
            (void)static_cast<const volatile unsigned char*>(client_)[i*page_];
        }
        std::lock_guard<std::mutex> lock(m_);
        std::memcpy(alias_+off,src,len);
        for(size_t i=first;i<=last;++i)dirty_[i]=1;
    }
    // Explicit commit required before destruction. No implicit destructor I/O.
    size_t flush_quiescent(){std::lock_guard<std::mutex> lock(m_);return flush_locked();}
    counters stats() const {std::lock_guard<std::mutex> lock(m_);return stats_;}
    uint64_t host_bytes() const {std::lock_guard<std::mutex> lock(m_);struct stat st{};check(fstat(backing_,&st)==0,"fstat");return uint64_t(st.st_blocks)*512;}
    // Caller guarantees quiescence. Writable pages must be committed before
    // their backing can be reclaimed. Returns bytes written to the source.
    size_t evict_quiescent(){std::lock_guard<std::mutex> lock(m_);if(pending_.valid()){pending_.get();pending_len_=0;}auto written=flush_locked();check(fallocate(backing_,FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE,0,bytes_)==0,"punch hole");std::fill(resident_.begin(),resident_.end(),0);end_=run_=0;stats_={};return written;}
};
// Uses the existing Fabric contract, not unchecked device pointers. Caller
// retains the Fabric and its registered source until the pager is destroyed.
template<class Fabric,class Address>
auto fabric_page_reader(Fabric& fabric, Address source){return [&fabric,source](size_t offset,void* dst,size_t n){fabric.download(Fabric::offset(source,offset),dst,n);};}
template<class Fabric,class Address>
auto fabric_page_writer(Fabric& fabric, Address source){return [&fabric,source](size_t offset,const void* src,size_t n){fabric.upload(Fabric::offset(source,offset),src,n);};}
}
