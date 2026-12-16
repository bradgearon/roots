// Native generation executable for a locally qualified RWM1 hybrid.
// No Python, teacher model, calibration or quantizer is needed at inference.
#include "rct-whole-shared.h"
#include "gguf.h"
#include "native-chat-template.h"
#include <cctype>
#include <bcrypt.h>
#include <cstdlib>
#include <sstream>
#include <limits>
#include <future>
#include <array>
#include <atomic>
#include <thread>
#include <windows.h>
#include <winioctl.h>
#include <iomanip>
#include <deque>
#include <functional>
#include "../memory-fabric/rootsmap-reader.h"
#include "../memory-fabric/publication-gate.h"
#include "rax-live.h"
#include "rct-worker-runtime.h"
#include "general-memo.h"
#include <nlohmann/json.hpp>
#include "httplib.h"
#include <mutex>
#include <condition_variable>
namespace runnable {
static void status(NTSTATUS s){require(s>=0,"package SHA-256 failure");}
struct Sha256{
    BCRYPT_ALG_HANDLE algorithm=nullptr;
    BCRYPT_HASH_HANDLE hash=nullptr;
    std::vector<unsigned char> object;
    Sha256(){
        try{
            status(BCryptOpenAlgorithmProvider(&algorithm,BCRYPT_SHA256_ALGORITHM,nullptr,0));
            DWORD n=0,received=0;
            status(BCryptGetProperty(algorithm,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&n),sizeof(n),&received,0));
            require(n>0&&n<=1024*1024&&received==sizeof(n),"SHA-256 state extent");
            object.resize(n);
            status(BCryptCreateHash(algorithm,&hash,object.data(),n,nullptr,0,0));
        }catch(...){release();throw;}
    }
    void release()noexcept{if(hash)BCryptDestroyHash(hash);if(algorithm)BCryptCloseAlgorithmProvider(algorithm,0);}
    ~Sha256(){release();}
    Sha256(const Sha256&)=delete;Sha256& operator=(const Sha256&)=delete;
};
static std::string digest(const fs::path& path){
    std::ifstream in(path,std::ios::binary);require(bool(in),"package file unavailable");
    Sha256 h;std::vector<unsigned char> bytes(8*1024*1024);
    while(in){
        in.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(bytes.size()));
        auto n=in.gcount();if(n)status(BCryptHashData(h.hash,bytes.data(),ULONG(n),0));
    }
    require(in.eof()&&!in.bad(),"package hash read");
    unsigned char value[32];status(BCryptFinishHash(h.hash,value,sizeof(value),0));
    constexpr char alphabet[]="0123456789abcdef";
    std::string hex;hex.reserve(64);for(auto b:value){hex+=alphabet[b>>4];hex+=alphabet[b&15];}return hex;
}
static void check_digest(const fs::path& p,std::uint64_t n,const std::string& hash){
    require(hash.size()==64&&fs::is_regular_file(p)&&fs::file_size(p)==n&&digest(p)==hash,"package file size/hash mismatch");
}

// Keep the base file open without write/delete sharing until the verified
// data is consumed. File-backed pages are shared with the Windows cache;
// no second full-model heap allocation and no persisted verification bypass.
struct VerifiedMapping {
    HANDLE file=INVALID_HANDLE_VALUE,mapping=nullptr;
    const unsigned char* data=nullptr;
    std::uint64_t bytes=0;
    VerifiedMapping(const fs::path& path,std::uint64_t n):bytes(n){
        try{
            file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL|FILE_FLAG_SEQUENTIAL_SCAN,nullptr);
            require(file!=INVALID_HANDLE_VALUE,"verified base open");
            LARGE_INTEGER actual{};
            require(GetFileSizeEx(file,&actual)&&actual.QuadPart>=0&&std::uint64_t(actual.QuadPart)==n,"verified base size");
            require(n&&n<=SIZE_MAX,"verified base address extent");
            mapping=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
            require(mapping!=nullptr,"verified base mapping");
            data=static_cast<const unsigned char*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,0));
            require(data!=nullptr,"verified base view");
        }catch(...){close();throw;}
    }
    void close()noexcept{
        if(data){UnmapViewOfFile(data);data=nullptr;}
        if(mapping){CloseHandle(mapping);mapping=nullptr;}
        if(file!=INVALID_HANDLE_VALUE){CloseHandle(file);file=INVALID_HANDLE_VALUE;}
    }
    ~VerifiedMapping(){close();}
    VerifiedMapping(const VerifiedMapping&)=delete;VerifiedMapping& operator=(const VerifiedMapping&)=delete;
};
static std::string hash_span(const unsigned char* data,std::size_t n){
    require(data&&n&&n<=ULONG_MAX,"block hash extent");
    Sha256 h;
    status(BCryptHashData(h.hash,const_cast<PUCHAR>(data),ULONG(n),0));
    unsigned char value[32];status(BCryptFinishHash(h.hash,value,sizeof(value),0));
    constexpr char alphabet[]="0123456789abcdef";
    std::string hex;hex.reserve(64);for(auto b:value){hex+=alphabet[b>>4];hex+=alphabet[b&15];}return hex;
}
static unsigned verify_blocks(const VerifiedMapping& m,std::uint64_t block,
                             const std::vector<std::string>& expected){
    require(block>=1024*1024&&block<=32ull*1024*1024&&
        (block&(block-1))==0&&expected.size()==(m.bytes+block-1)/block,"block manifest geometry");
    unsigned lanes=std::min<unsigned>({8u,std::max(1u,std::thread::hardware_concurrency()),unsigned(expected.size())});
    std::atomic<std::size_t> next{0};
    std::atomic<bool> bad{false};
    std::vector<std::future<void>> jobs;
    for(unsigned j=0;j<lanes;++j)jobs.emplace_back(std::async(std::launch::async,[&]{
        try{
            while(!bad.load(std::memory_order_relaxed)){
                auto i=next.fetch_add(1,std::memory_order_relaxed);
                if(i>=expected.size())return;
                auto offset=std::uint64_t(i)*block,n=std::min(block,m.bytes-offset);
                require(hash_span(m.data+std::size_t(offset),std::size_t(n))==expected[i],"base block SHA-256 mismatch");
            }
        }catch(...){bad.store(true,std::memory_order_relaxed);throw;}
    }));
    for(auto& job:jobs)job.get();
    require(!bad.load(),"base block verification failed");
    return lanes;
}

// Included inside runnable, after VerifiedMapping and hash_span.
// Reuse the existing native RootsMap IOCP reader and its persistent
// per-shard workers. Every window is authenticated before publication.
// Read-ahead slots hold only a bounded portion of the model, not a second
// complete model image. CUDA uploads retain their original event contract.
struct StartupOptions {
    std::string route="auto";
    fs::path map;
    unsigned window_mib=192,lookahead_mib=768,verify_workers=0; // 0 = profile/default, never passed to a worker
    int audit_workers=-1; // -1 = profile/default, 0 = original synchronous audit
    int native_batch=0,audit_split=-1,shared_batch=-1;
    unsigned map_depth=8,map_chunk_kib=8192,map_readers=1;
    unsigned upload_depth=8,upload_chunk_mib=16;
    bool parallel=true,workers=true,pipeline=true;
    bool verify_base=true; // qualification/default console; resident local storage can opt out
    int direct=-1,overlap_native=-1,overlap_slots=-1;
    bool progressive_first_wave=false; // opt-in; retain RSP9 defaults
    bool progressive_first_hash=false; // first-use IO/hash overlap, lazy registration
    bool compact_zero_blocks=false,packed_map=false;
    unsigned prefix_route=0; // 0=overlapped duplicate read, 1=prefix first, 2=prefix first and reuse
    unsigned deferred_retire=0; // 0=existing, 1=deferred, 2=deferred with one spare slot
    void validate()const{
        require(route=="auto"||route=="mapped"||route=="prefetch"||route=="rootsmap","startup route");
        require(window_mib>=8&&window_mib<=256&&lookahead_mib>=window_mib&&lookahead_mib<=2048,"startup staging budget");
        require(verify_workers>=1&&verify_workers<=8,"startup verification workers");
        require(audit_workers>=0&&audit_workers<=8,"startup audit workers");
        require(native_batch>=1&&native_batch<=16&&(audit_split==0||audit_split==1),"native batch/audit split extent");
        require(!audit_split||audit_workers>0,"split audit requires parallel audit");
        require(shared_batch==0||shared_batch==1,"shared batch extent");
        require(map_depth>=1&&map_depth<=32&&map_chunk_kib>=4&&map_chunk_kib<=65536&&map_chunk_kib%4==0&&
            std::uint64_t(map_depth)*map_chunk_kib<=256*1024,"RootsMap completion queue budget");
        require(map_depth==1||(parallel&&workers),"RootsMap queue requires persistent parallel workers");
        require(map_readers>=1&&map_readers<=2,"RootsMap reader count");
        require(map_readers==1||(route=="rootsmap"&&overlap_slots==4&&parallel&&workers&&map_depth>1&&
            lookahead_mib/window_mib>=map_readers&&std::uint64_t(map_readers)*map_depth*map_chunk_kib<=256*1024),
            "concurrent RootsMap readers require mode 4, queued parallel IO and bounded lookahead/queue");
        require(!workers||parallel,"RootsMap workers require parallel reads");
        require(direct==0||(direct==1&&route=="rootsmap"),"direct upload requires RootsMap");
        require(overlap_slots==0||(overlap_slots>=1&&overlap_slots<=4&&direct==1&&pipeline),"overlapped slots require direct RootsMap pipeline");
        require(overlap_native==0||overlap_native==1,"native preparation overlap policy");
        require(!progressive_first_wave||overlap_slots==4,"progressive first wave requires mode 4");
        require(!compact_zero_blocks||(route=="rootsmap"&&overlap_slots==4),"compact zero blocks require direct RootsMap mode 4");
        require(!packed_map||compact_zero_blocks,"packed map requires compact zero blocks");
        require(deferred_retire<=2&&(!deferred_retire||(route=="rootsmap"&&overlap_slots==4)),
            "deferred retirement requires direct RootsMap mode 4");
        require(deferred_retire!=2||(std::min(8u,lookahead_mib/window_mib)+1)*window_mib<=2048,
            "deferred spare slot exceeds 2 GiB staging bound");
        require(prefix_route<=2&&(!prefix_route||(route=="rootsmap"&&overlap_slots==4&&window_mib>=64)),
            "prefix route requires direct RootsMap mode 4 and window >=64 MiB");
        require(!progressive_first_hash||(overlap_slots==4&&!progressive_first_wave),
            "progressive first hash requires mode 4 and first-wave pin disabled");
        require(upload_depth>=1&&upload_depth<=32&&upload_chunk_mib>=1&&upload_chunk_mib<=64&&
            std::uint64_t(upload_depth)*upload_chunk_mib<=2048,"pinned upload staging budget");
    }
};
static StartupOptions resolve_startup(const fs::path& dir,StartupOptions o,bool legacy){
    if(legacy){require(!o.deferred_retire,"deferred retirement incompatible with legacy load");require(!o.prefix_route,"prefix route incompatible with legacy load");require(!o.packed_map,"packed map incompatible with legacy load");require(!o.compact_zero_blocks,"compact zero blocks are incompatible with legacy load");require(o.map_readers==1,"concurrent RootsMap readers are incompatible with legacy load");require(!o.progressive_first_wave&&!o.progressive_first_hash,"progressive first wave/hash is incompatible with legacy load");o.route="mapped";o.map.clear();o.direct=0;o.overlap_native=0;o.overlap_slots=0;if(!o.verify_workers)o.verify_workers=4;if(o.audit_workers<0)o.audit_workers=0;if(!o.native_batch)o.native_batch=1;if(o.audit_split<0)o.audit_split=0;if(o.shared_batch<0)o.shared_batch=0;return o;}
    if(o.route=="auto"){
        if(!o.map.empty())o.route="rootsmap";
        else{
            std::ifstream f(dir/"startup.profile");
            if(f){
                std::string magic,path;
                require(bool(f>>magic>>o.route>>std::quoted(path))&&(magic=="RSP1"||magic=="RSP2"||magic=="RSP3"||magic=="RSP4"||magic=="RSP5"||magic=="RSP6"||magic=="RSP7"||magic=="RSP8"||magic=="RSP9")&&
                    (o.route=="mapped"||o.route=="prefetch"||o.route=="rootsmap"),"startup profile");
                if(magic=="RSP2"||magic=="RSP3"||magic=="RSP4"||magic=="RSP5"||magic=="RSP6"||magic=="RSP7"||magic=="RSP8"||magic=="RSP9"){
                    int direct=0,overlap=0;
                    require(bool(f>>direct>>overlap)&&(direct==0||direct==1)&&(overlap==0||overlap==1),"startup profile flags");
                    if(o.direct<0)o.direct=direct;
                    if(o.overlap_native<0)o.overlap_native=overlap;
                }
                if(magic=="RSP3"||magic=="RSP4"||magic=="RSP5"||magic=="RSP6"||magic=="RSP7"||magic=="RSP8"||magic=="RSP9"){
                    int slots=0;require(bool(f>>slots)&&slots>=0&&slots<=((magic=="RSP5"||magic=="RSP6"||magic=="RSP7"||magic=="RSP8"||magic=="RSP9")?4:magic=="RSP4"?3:1),"startup slot profile");
                    if(o.overlap_slots<0)o.overlap_slots=o.direct==1&&o.pipeline?slots:0;
                }
                if(magic=="RSP6"||magic=="RSP7"||magic=="RSP8"||magic=="RSP9"){
                    unsigned workers=0;require(bool(f>>workers)&&workers>=1&&workers<=8,"startup verification profile");
                    if(!o.verify_workers)o.verify_workers=workers;
                }
                if(magic=="RSP7"||magic=="RSP8"||magic=="RSP9"){
                    int workers=-1;require(bool(f>>workers)&&workers>=0&&workers<=8,"startup audit profile");
                    if(o.audit_workers<0)o.audit_workers=workers;
                }
                if(magic=="RSP8"||magic=="RSP9"){
                    int batch=0,split=-1;require(bool(f>>batch>>split)&&batch>=1&&batch<=16&&(split==0||split==1),"startup batch profile");
                    if(!o.native_batch)o.native_batch=batch;
                    if(o.audit_split<0)o.audit_split=o.audit_workers>0?split:0;
                }
                if(magic=="RSP9"){
                    int shared=-1;require(bool(f>>shared)&&(shared==0||shared==1),"startup shared batch profile");
                    if(o.shared_batch<0)o.shared_batch=shared;
                }
                require(!(f>>magic),"startup profile trailing data");
                o.map=fs::u8path(path);
            }else o.route="mapped";
        }
    }
    require(o.route!="rootsmap"||!o.map.empty(),"RootsMap route requires --map or a prepared profile");
    if(o.direct<0)o.direct=0;
    if(o.overlap_native<0)o.overlap_native=o.route=="mapped"?1:0;
    if(o.overlap_slots<0)o.overlap_slots=0;
    if(!o.verify_workers)o.verify_workers=4;
    if(o.audit_workers<0)o.audit_workers=0;
    if(!o.native_batch)o.native_batch=1;
    if(o.audit_split<0)o.audit_split=0;
    if(o.shared_batch<0)o.shared_batch=0;
    if(!o.verify_base){o.progressive_first_wave=false;o.progressive_first_hash=false;}
    o.validate();return o;
}

// Planned, authenticated window residency. Build the schedule from all
// allocated contexts in the actual loader order, including repeated
// tied weights. A window cannot be recycled until its last logical
// consumer and its CUDA copy event retire. No host payload expansion.
class VerifiedAhead {
    using Reader=roots::memory::rootsmap_reader;
    using Scratch=roots::memory::striped::scratch;
    const VerifiedMapping& base_;
    StartupOptions options_;
    std::uint64_t block_,window_,windows_;
    std::vector<std::string> hashes_;
    std::vector<unsigned char> zero_blocks_;
    std::uint64_t synthetic_bytes_=0,prefix_bytes_=0,local_prefix_reused_=0;
    bool prefix_verified_=false;
    double prefix_copy_ms_=0;
    std::unique_ptr<Reader> reader_,second_reader_;
    struct Slot{
        Scratch storage;bool pinned=false,used=false;
        std::uint64_t bytes;
        explicit Slot(std::uint64_t n):storage(n),bytes(n){}
        double pin(){
            if(pinned)return 0;
            auto t=Clock::now();
            require(cudaSetDevice(0)==cudaSuccess,"RCT pin CUDA device");
            auto st=cudaHostRegister(storage.data(),std::size_t(bytes),cudaHostRegisterPortable);
            if(st!=cudaSuccess)throw std::runtime_error(std::string("RCT pinned window registration: ")+cudaGetErrorString(st));
            pinned=true;
            return ms(t);
        }
        ~Slot(){if(pinned)(void)cudaHostUnregister(storage.data());}
    };
    struct Window{
        const unsigned char* data=nullptr;
        std::uint64_t n=0;
        double io_ms=0,hash_ms=0,pin_ms=0,order_wait_ms=0,hash_tail_ms=0;
        std::uint64_t synthetic_bytes=0,local_prefix_bytes=0;
        double prefix_copy_ms=0;
        ggml_backend_event_t event=nullptr;
        ~Window(){if(event){ggml_backend_event_synchronize(event);ggml_backend_event_free(event);}}
    };

    // One bounded CPU pool for all live progressive windows. Jobs
    // never own GPU contexts and never write model payloads.
    class HashPool {
        std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<std::function<void()>> jobs_;
        std::vector<std::thread> workers_;
        bool stop_=false;
        std::size_t limit_;
        void shutdown()noexcept{
            {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}
            cv_.notify_all();
            for(auto& t:workers_)if(t.joinable())t.join();
        }
    public:
        HashPool(unsigned count,std::size_t limit):limit_(limit){
            try{
                for(unsigned i=0;i<count;++i)workers_.emplace_back([this]{
                    for(;;){
                        std::function<void()> job;
                        {std::unique_lock<std::mutex> lock(mutex_);
                         cv_.wait(lock,[&]{return stop_||!jobs_.empty();});
                         if(jobs_.empty()&&stop_)return;
                         job=std::move(jobs_.front());jobs_.pop_front();}
                        job();
                    }
                });
            }catch(...){shutdown();throw;}
        }
        ~HashPool(){shutdown();}
        void submit(std::function<void()> job){
            {std::lock_guard<std::mutex> lock(mutex_);
             require(!stop_&&jobs_.size()<limit_,"progressive hash queue bounds");
             jobs_.push_back(std::move(job));}
            cv_.notify_one();
        }
    };
    // IO completion callbacks run on independent disk lanes. They report
    // disjoint exact destination spans. A hash becomes eligible only
    // after every byte of that integrity block has completed.
    struct Progress {
        HashPool& pool;
        const std::vector<std::string>& hashes;
        std::uint64_t start,block;
        Window view;
        std::mutex mutex;
        std::condition_variable cv;
        std::vector<std::uint64_t> arrived;
        std::vector<unsigned char> ready;
        std::exception_ptr failure;
        std::size_t jobs=0;
        double hash_ms=0;
        Progress(HashPool& p,const std::vector<std::string>& h,std::uint64_t at,
                 std::uint64_t b,const unsigned char* data,std::uint64_t n):
            pool(p),hashes(h),start(at),block(b),arrived(std::size_t((n+b-1)/b),0),ready(arrived.size(),0){
            view.data=data;view.n=n;
        }
        std::uint64_t extent(std::size_t i)const{return std::min(block,view.n-std::uint64_t(i)*block);}
        void hash_one(std::size_t i)noexcept{
            auto t=Clock::now();std::exception_ptr err;
            try{
                require(hash_span(view.data+i*block,std::size_t(extent(i)))==hashes.at(std::size_t(start/block+i)),
                        "progressive block SHA-256 mismatch");
            }catch(...){err=std::current_exception();}
            {std::lock_guard<std::mutex> lock(mutex);
             if(err&&!failure)failure=err;
             if(!err)ready[i]=1;
             hash_ms+=ms(t);--jobs;cv.notify_all();}
        }
        bool complete(const unsigned char* data,std::size_t n)noexcept{
            try{
                std::lock_guard<std::mutex> lock(mutex);
                if(failure)return false;
                auto p=reinterpret_cast<std::uintptr_t>(data),base=reinterpret_cast<std::uintptr_t>(view.data);
                require(n&&p>=base&&p-base<=view.n&&n<=view.n-(p-base),"progressive completion range");
                auto at=std::uint64_t(p-base),left=std::uint64_t(n);
                while(left){
                    auto i=std::size_t(at/block);auto take=std::min(left,extent(i)-at%block);
                    require(take&&arrived[i]<=extent(i)&&take<=extent(i)-arrived[i],"progressive completion coverage");
                    arrived[i]+=take;
                    if(arrived[i]==extent(i)){
                        ++jobs;
                        try{pool.submit([this,i]{hash_one(i);});}
                        catch(...){--jobs;throw;}
                    }
                    at+=take;left-=take;
                }
                return true;
            }catch(...){
                {std::lock_guard<std::mutex> lock(mutex);if(!failure)failure=std::current_exception();}
                cv.notify_all();return false;
            }
        }
        static bool callback(void* u,const unsigned char* data,std::size_t n)noexcept{
            return static_cast<Progress*>(u)->complete(data,n);
        }
        std::size_t available(std::uint64_t rel,std::size_t wanted){
            require(wanted&&rel<view.n&&wanted<=view.n-rel,"progressive consumer range");
            std::unique_lock<std::mutex> lock(mutex);
            auto i=std::size_t(rel/block);
            cv.wait(lock,[&]{return ready[i]||failure;});
            if(failure)std::rethrow_exception(failure);
            std::uint64_t end=std::min(view.n,(std::uint64_t(i)+1)*block);
            while(end<rel+wanted&&i+1<ready.size()&&ready[i+1]){
                ++i;end=std::min(view.n,(std::uint64_t(i)+1)*block);
            }
            return std::size_t(std::min<std::uint64_t>(wanted,end-rel));
        }
        double finish(){
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock,[&]{return jobs==0;});
            if(failure)std::rethrow_exception(failure);
            require(std::all_of(ready.begin(),ready.end(),[](auto v){return v==1;}),"progressive whole-window integrity");
            return hash_ms;
        }
        void abort(std::exception_ptr err)noexcept{
            std::unique_lock<std::mutex> lock(mutex);
            if(!failure)failure=err;
            cv.notify_all();
            cv.wait(lock,[&]{return jobs==0;});
        }
    };

    struct Pending{
        std::future<std::unique_ptr<Window>> job;
        std::unique_ptr<Window> ready;
        std::shared_ptr<Progress> progress;
        std::size_t slot=SIZE_MAX;
        bool ahead=false,early_publish=false; // fixed on scheduler thread, never read Slot::pinned concurrently
    };
    std::vector<std::unique_ptr<Slot>> slots_;
    std::unique_ptr<HashPool> hash_pool_;
    std::vector<unsigned char> verified_;
    std::vector<std::uint64_t> remaining_,plan_;
    bool planned_=false;
    std::size_t cursor_=0,capacity_=1,peak_slots_=0,peak_leased_slots_=0,peak_retiring_slots_=0;
    std::uint64_t retirement_blocking_joins_=0,retirement_ready_joins_=0;
    double retirement_blocking_ms_=0;
    std::uint64_t verified_bytes_=0,read_ahead_bytes_=0,loaded_windows_=0,loaded_bytes_=0,
        cache_hits_=0,demand_windows_=0,planned_ranges_=0,forced_evictions_=0,
        direct_bytes_=0,direct_calls_=0,host_copy_bytes_=0,repeat_bytes_=0,deferred_retires_=0,early_windows_=0;
    double wait_ms_=0,copy_ms_=0,read_ms_=0,hash_ms_=0,event_wait_ms_=0,
        slot_setup_ms_=0,initial_pin_ms_=0,lazy_pin_ms_=0,prefix_ms_=0,event_worker_ms_=0,order_wait_ms_=0;
    // The reader itself serializes windows. Assign that serialization to
    // the scheduler rather than relying on nondeterministic mutex admission.
    std::mutex order_mutex_;
    std::condition_variable order_cv_;
    std::uint64_t next_ticket_=0,serving_ticket_=0;
    std::array<std::uint64_t,2> reader_serving_{{0,0}};
    Clock::time_point first_read_{},last_read_{};
    std::uint64_t progressive_windows_=0,progressive_blocks_=0,early_upload_bytes_=0,early_host_bytes_=0,
        progressive_hash_only_windows_=0;
    double hash_tail_ms_=0;
    double block_wait_ms_=0;
    // Futures and events must die before the pinned storage and reader.
    std::map<std::uint64_t,Pending> pending_;
    std::vector<std::future<double>> retiring_;
    // Never allow a real tensor consumer to intersect a synthetic block.
    void require_live_range(std::uint64_t at,std::uint64_t n)const{
        if(zero_blocks_.empty()||!n)return;
        require(at<=base_.bytes&&n<=base_.bytes-at,"compact consumer bounds");
        for(auto i=at/block_;i<=(at+n-1)/block_;++i)
            require(!zero_blocks_.at(std::size_t(i)),"compact zero block overlaps live tensor consumer");
    }
    void check_hashes(const unsigned char* data,std::uint64_t start,std::uint64_t n)const{
        require(start%block_==0&&start<=base_.bytes&&n<=base_.bytes-start&&n>0,"startup hash window geometry");
        if(!options_.verify_base)return;
        const auto count=(n+block_-1)/block_;
        std::atomic<std::uint64_t> next{0};
        const unsigned lanes=unsigned(std::min<std::uint64_t>(options_.verify_workers,count));
        auto work=[&]{
            for(;;){
                auto i=next.fetch_add(1,std::memory_order_relaxed);if(i>=count)return;
                auto pos=i*block_,len=std::min(block_,n-pos);
                require(hash_span(data+std::size_t(pos),std::size_t(len))==hashes_.at(std::size_t(start/block_+i)),
                    "startup window block SHA-256 mismatch");
            }
        };
        std::vector<std::future<void>> jobs;
        for(unsigned i=1;i<lanes;++i)jobs.emplace_back(std::async(std::launch::async,work));
        work();for(auto& j:jobs)j.get();
    }
    std::unique_ptr<Window> load(std::uint64_t index,std::size_t slot,std::uint64_t ticket,std::shared_ptr<Progress> progress){
        try{
        std::unique_ptr<Window> w;
        // First-use registration may overlap other windows and metadata hashing.
        // A failure must still pass through ordered ticket retirement; no read
        // or completion callback can publish bytes before registration succeeds.
        double first_pin_ms=0;std::exception_ptr pin_failure;
        if(options_.progressive_first_wave&&progress){
            try{require(slot<slots_.size(),"progressive first-wave slot");first_pin_ms=slots_[slot]->pin();}
            catch(...){pin_failure=std::current_exception();}
        }
        auto read=[&]{
            if(pin_failure)std::rethrow_exception(pin_failure);
            require(index<windows_,"startup window index");
            w=std::make_unique<Window>();w->pin_ms=first_pin_ms;const auto at=index*window_;w->n=std::min(window_,base_.bytes-at);
            auto t=Clock::now();
            if(reader_){
                require(slot<slots_.size(),"startup slot binding");
                auto* p=slots_[slot]->storage.data();
                auto& reader=(ticket%options_.map_readers==0)?*reader_:*second_reader_;
                // Reuse the immutable, authenticated local metadata prefix instead
                // of fetching the same logical bytes from striped storage. The
                // copied staging bytes still pass the normal window hash gate.
                if(options_.prefix_route==2&&at<prefix_bytes_){
                    require(prefix_verified_,"local prefix not authenticated");
                    const auto n=std::min(w->n,prefix_bytes_-at);
                    require_live_range(at,n);
                    auto copy=Clock::now();std::memcpy(p,base_.data+std::size_t(at),std::size_t(n));
                    w->prefix_copy_ms=ms(copy);w->local_prefix_bytes=n;
                    if(progress)require(progress->complete(p,std::size_t(n)),"local prefix completion rejected");
                }
                const auto skip=w->local_prefix_bytes;
                if(zero_blocks_.empty()){
                    if(skip<w->n)reader.read_at(at+skip,p+std::size_t(skip),std::size_t(w->n-skip),progress?Progress::callback:nullptr,progress.get());
                }
                else{
                    // Preserve the virtual GGUF geometry; synthesize only
                    // manifest-bound zero blocks. All blocks still hash.
                    for(std::uint64_t rel=skip;rel<w->n;){
                        const bool zero=zero_blocks_.at(std::size_t((at+rel)/block_))!=0;
                        auto end=std::min(w->n,rel+block_);
                        while(end<w->n&&(zero_blocks_.at(std::size_t((at+end)/block_))!=0)==zero)end=std::min(w->n,end+block_);
                        auto* dst=p+std::size_t(rel);const auto n=std::size_t(end-rel);
                        if(zero){std::memset(dst,0,n);w->synthetic_bytes+=n;
                            if(progress)require(progress->complete(dst,n),"compact synthetic completion rejected");}
                        rel=end;
                    }
                    // Submit the live runs together rather than serializing
                    // each gap and losing the three-disk window geometry.
                    if(skip<w->n)reader.read_at(at+skip,p+std::size_t(skip),std::size_t(w->n-skip),progress?Progress::callback:nullptr,progress.get(),
                        zero_blocks_.data(),block_,zero_blocks_.size());
                }
                w->data=p;
            }else w->data=base_.data+std::size_t(at);
            w->io_ms=ms(t);
        };
        if(options_.overlap_slots>=2){
            auto t=Clock::now();
            std::unique_lock<std::mutex> lock(order_mutex_);
            const auto lane=std::size_t(ticket%options_.map_readers),ordinal=ticket/options_.map_readers;
            order_cv_.wait(lock,[&]{return reader_serving_[lane]==ordinal;});
            const auto waited=ms(t);
            const auto begin=Clock::now();
            if(first_read_==Clock::time_point{}||begin<first_read_)first_read_=begin;
            // Keep FIFO order within each independent reader, not across
            // readers. Each owns separate file handles, queues and workers.
            lock.unlock();
            auto retire_ticket=[&]{
                {std::lock_guard<std::mutex> done(order_mutex_);
                 ++reader_serving_[lane];++serving_ticket_;last_read_=Clock::now();}
                order_cv_.notify_all();
            };
            try{read();}catch(...){retire_ticket();throw;}
            retire_ticket();w->order_wait_ms=waited;
        }else read();
        auto t=Clock::now();
        if(progress)w->hash_ms=progress->finish();
        else{check_hashes(w->data,index*window_,w->n);w->hash_ms=ms(t);}
        w->hash_tail_ms=ms(t);
        // Disk reading of subsequent slots overlaps the previous slot's
        // authentication and registration. DMA cannot see it until ready.
        if(reader_&&options_.direct&&options_.overlap_slots)w->pin_ms+=slots_[slot]->pin();
        return w;
        }catch(...){if(progress)progress->abort(std::current_exception());throw;}
    }
    bool can_submit()const{
        if(pending_.size()>=capacity_)return false;
        if(!reader_)return true;
        return std::any_of(slots_.begin(),slots_.end(),[](const auto& s){return !s->used;});
    }
    // Retire on a separate host worker. The slot remains leased until
    // the exact same GGML upload event completes. No unchecked event
    // query or assumption about the CUDA backend's private stream.
    bool reap(bool wait){
        bool progress=false;
        auto collect=[&](std::size_t slot,bool blocking){
            auto t=Clock::now();event_worker_ms_+=retiring_[slot].get();const auto elapsed=ms(t);event_wait_ms_+=elapsed;
            if(blocking){++retirement_blocking_joins_;retirement_blocking_ms_+=elapsed;}else ++retirement_ready_joins_;
            require(slots_[slot]->used,"retired slot lease");
            slots_[slot]->used=false;progress=true;
        };
        for(std::size_t slot=0;slot<retiring_.size();++slot)
            if(retiring_[slot].valid()&&retiring_[slot].wait_for(std::chrono::seconds(0))==std::future_status::ready)collect(slot,false);
        if(wait&&!progress){
            for(std::size_t slot=0;slot<retiring_.size();++slot)if(retiring_[slot].valid()){collect(slot,true);break;}
        }
        return progress;
    }
    void submit(std::uint64_t index,bool ahead){
        require(index<windows_&&!pending_.count(index)&&can_submit(),"startup window admission");
        Pending p;p.ahead=ahead;
        if(reader_){
            for(std::size_t i=0;i<slots_.size();++i)if(!slots_[i]->used){p.slot=i;break;}
            require(p.slot!=SIZE_MAX,"startup slot exhausted");
            slots_[p.slot]->used=true;
            peak_leased_slots_=std::max(peak_leased_slots_,std::size_t(std::count_if(slots_.begin(),slots_.end(),[](const auto& s){return s->used;})));
        }
        auto slot=p.slot;
        // A first-use slot can hash IO completions without being registered.
        // Its progressive view is deliberately NOT available to consumers
        // until the worker has joined all hashes and completed lazy pinning.
        // Already pinned slots retain block-by-block publication; v10 may
        // also opt into registration before any IO completion is published.
        try{
            if(hash_pool_&&slot!=SIZE_MAX){
                p.early_publish=slots_[slot]->pinned||options_.progressive_first_wave;
                if(p.early_publish||options_.progressive_first_hash){
                    auto at=index*window_,n=std::min(window_,base_.bytes-at);
                    p.progress=std::make_shared<Progress>(*hash_pool_,hashes_,at,block_,slots_[slot]->storage.data(),n);
                }
            }
            const auto ticket=next_ticket_;
            auto progress=p.progress;
            p.job=std::async(std::launch::async,[this,index,slot,ticket,progress]{return load(index,slot,ticket,progress);});
            ++next_ticket_;
            pending_.emplace(index,std::move(p));
        }catch(...){if(p.job.valid())p.job.wait();if(slot!=SIZE_MAX)slots_[slot]->used=false;throw;}
        peak_slots_=std::max(peak_slots_,pending_.size());
        if(!ahead)++demand_windows_;
    }
    Window& retire(std::map<std::uint64_t,Pending>::iterator it){
        auto& p=it->second;
        if(!p.ready){
            auto t=Clock::now();p.ready=p.job.get();wait_ms_+=ms(t);
            auto& w=*p.ready;
            if(p.progress){
                w.event=p.progress->view.event;p.progress->view.event=nullptr;
                ++progressive_windows_;progressive_blocks_+=p.progress->ready.size();
                if(!p.early_publish)++progressive_hash_only_windows_;
                p.progress.reset();
            }
            if(!verified_[std::size_t(it->first)]){verified_[std::size_t(it->first)]=1;verified_bytes_+=w.n;}
            else repeat_bytes_+=w.n;
            if(p.ahead)read_ahead_bytes_+=w.n;
            ++loaded_windows_;loaded_bytes_+=w.n;synthetic_bytes_+=w.synthetic_bytes;local_prefix_reused_+=w.local_prefix_bytes;prefix_copy_ms_+=w.prefix_copy_ms;read_ms_+=w.io_ms;hash_ms_+=w.hash_ms;hash_tail_ms_+=w.hash_tail_ms;lazy_pin_ms_+=w.pin_ms;order_wait_ms_+=w.order_wait_ms;
        }
        return *p.ready;
    }
    void remove(std::map<std::uint64_t,Pending>::iterator it){
        (void)retire(it);auto slot=it->second.slot;
        if((options_.overlap_slots==1||options_.deferred_retire)&&slot!=SIZE_MAX&&it->second.ready->event){
            require(!retiring_[slot].valid(),"duplicate deferred retirement");
            auto window=std::move(it->second.ready);
            retiring_[slot]=std::async(std::launch::async,[w=std::move(window)]()mutable{
                require(cudaSetDevice(0)==cudaSuccess,"RCT retire CUDA device");
                auto t=Clock::now();w.reset();return ms(t);
            });
            ++deferred_retires_;
            peak_retiring_slots_=std::max(peak_retiring_slots_,std::size_t(std::count_if(retiring_.begin(),retiring_.end(),[](const auto& j){return j.valid();})));
            pending_.erase(it);
        }else{
            auto t=Clock::now();it->second.ready.reset();event_wait_ms_+=ms(t);
            pending_.erase(it);
            if(slot!=SIZE_MAX)slots_[slot]->used=false;
        }
    }
    void fill(){
        if(!options_.pipeline)return;
        reap(false);
        while(cursor_<plan_.size()&&can_submit()){
            auto i=plan_[cursor_++];
            if(!pending_.count(i)&&(!planned_||remaining_[std::size_t(i)]))submit(i,true);
        }
    }
    Window& acquire(std::uint64_t index){
        require(planned_&&index<windows_&&remaining_[std::size_t(index)]>0,"unplanned model window");
        auto it=pending_.find(index);
        if(it==pending_.end()){
            // A bounded fallback for a working set larger than the pool.
            // The victim is reauthenticated if requested again; report it.
            while(!can_submit()){
                // Prefer a retired GPU lease to evicting a verified
                // window which still has future tensor consumers.
                if(reap(true))continue;
                require(!pending_.empty(),"startup slot retirement stalled");
                auto victim=std::prev(pending_.end());++forced_evictions_;remove(victim);
            }
            submit(index,false);it=pending_.find(index);
        }else ++cache_hits_;
        auto& w=it->second.progress&&it->second.early_publish&&!it->second.ready?it->second.progress->view:retire(it);
        fill();return w;
    }
    std::size_t ready_bytes(std::uint64_t index,std::uint64_t rel,std::size_t wanted,bool upload){
        auto& p=pending_.at(index);
        if(!p.progress||p.ready)return wanted;
        require(p.early_publish,"unregistered progressive window publication");
        auto t=Clock::now();auto n=p.progress->available(rel,wanted);block_wait_ms_+=ms(t);
        if(p.job.wait_for(std::chrono::seconds(0))!=std::future_status::ready){
            if(upload)early_upload_bytes_+=n;else early_host_bytes_+=n;
        }
        return n;
    }
    void consumed(std::uint64_t index,std::uint64_t n){
        auto& left=remaining_.at(std::size_t(index));
        require(n<=left,"startup range consumption exceeded plan");
        left-=n;
        if(!left){auto it=pending_.find(index);require(it!=pending_.end(),"startup consumed slot");remove(it);}
        fill();
    }
public:
    // Actual publication logic, without GPU or filesystem. Partial and
    // out-of-order completions must not release an unverified block.
    static void progressive_check(){
        constexpr std::size_t b=4096;
        std::vector<unsigned char> data(3*b);
        for(std::size_t i=0;i<data.size();++i)data[i]=static_cast<unsigned char>((i*17+i/b)%251);
        std::vector<std::string> hashes;
        for(std::size_t i=0;i<3;++i)hashes.push_back(hash_span(data.data()+i*b,b));
        HashPool pool(2,3);
        {
            Progress p(pool,hashes,0,b,data.data(),data.size());
            try{
                require(p.complete(data.data()+b,b),"progressive test second block");
                require(p.available(b,b)==b,"progressive test out-of-order publication");
                require(p.complete(data.data(),b/2),"progressive test partial completion");
                {std::lock_guard<std::mutex> lock(p.mutex);
                 require(!p.ready[0]&&p.arrived[0]==b/2,"partial block became ready");}
                require(p.complete(data.data()+b/2,b/2),"progressive test block completion");
                require(p.available(0,2*b)==2*b,"progressive test contiguous ready extent");
                require(p.complete(data.data()+2*b,b),"progressive test final block");
                (void)p.finish();
            }catch(...){p.abort(std::current_exception());throw;}
        }
        data.back()^=1;
        {
            Progress p(pool,hashes,0,b,data.data(),data.size());
            bool rejected=false;
            try{
                require(p.complete(data.data()+2*b,b),"progressive test corrupted completion");
                (void)p.available(2*b,b);
            }catch(...){p.abort(std::current_exception());rejected=true;}
            require(rejected,"progressive test corruption published");
            {std::lock_guard<std::mutex> lock(p.mutex);
             require(!p.ready[2]&&p.jobs==0,"progressive test failed block lease");}
        }
        std::cout<<"rct_progressive_check=yes partial_block_held=yes out_of_order=yes corruption_rejected=yes\n";
    }
    VerifiedAhead(const VerifiedMapping& base,std::uint64_t block,
        std::vector<std::string> hashes,StartupOptions options,std::vector<unsigned char> zeros={})
        :base_(base),options_(std::move(options)),block_(block),
         window_(std::uint64_t(options_.window_mib)*1024*1024),windows_((base.bytes+window_-1)/window_),
         hashes_(std::move(hashes)),zero_blocks_(std::move(zeros)),verified_(std::size_t(windows_),0),remaining_(std::size_t(windows_),0){
        require(block_&&window_%block_==0&&hashes_.size()==(base.bytes+block_-1)/block_,"startup window/block alignment");
        options_.validate();
        require(options_.compact_zero_blocks==!zero_blocks_.empty()&&
            (zero_blocks_.empty()||zero_blocks_.size()==hashes_.size()),"compact block map extent");
        capacity_=options_.pipeline?std::min<std::size_t>(8,options_.lookahead_mib/options_.window_mib):1;
        require(capacity_>=1,"startup lookahead capacity");
        if(options_.route=="rootsmap"){
            auto make_reader=[&]()->std::unique_ptr<Reader>{
                const auto chunk=std::size_t(options_.map_chunk_kib)*1024;
                if(options_.packed_map){
                    auto packed=roots::memory::striped::read_packed_map(options_.map);
                    require(packed.block==block_&&packed.zeros==zero_blocks_&&packed.logical.size==base.bytes,
                        "packed RootsMap/package geometry mismatch");
                    return std::make_unique<Reader>(std::move(packed),options_.parallel,options_.workers,options_.map_depth,chunk);
                }
                return std::make_unique<Reader>(options_.map,options_.parallel,options_.workers,options_.map_depth,chunk);
            };
            reader_=make_reader();
            require(reader_->size()==base.bytes,"RootsMap logical model size");
            if(options_.map_readers==2){
                second_reader_=make_reader();
                require(second_reader_->size()==base.bytes,"second RootsMap logical model size");
            }
            if(options_.direct)require(cudaSetDevice(0)==cudaSuccess,"RCT pinned window CUDA device");
            auto t=Clock::now();
            const auto physical_slots=capacity_+(options_.deferred_retire==2?1:0);
            for(std::size_t i=0;i<physical_slots;++i){
                auto slot=std::make_unique<Slot>(window_);
                if(options_.direct&&!options_.overlap_slots)initial_pin_ms_+=slot->pin();
                slots_.push_back(std::move(slot));
            }
            retiring_.resize(slots_.size());
            if(options_.verify_base&&options_.overlap_slots==4)hash_pool_=std::make_unique<HashPool>(options_.verify_workers,capacity_*std::size_t(window_/block_));
            slot_setup_ms_=ms(t);
        }
        // The same 64 MiB local metadata integrity gate is mandatory in
        // every mode. Compare ordering alone with reuse of its payload.
        prefix_bytes_=std::min<std::uint64_t>(base.bytes,((64ull*1024*1024+block_-1)/block_)*block_);
        auto verify_prefix=[&]{
            auto t=Clock::now();check_hashes(base_.data,0,prefix_bytes_);prefix_ms_=ms(t);
            prefix_verified_=true;
        };
        auto early_wave=[&]{
            const auto early=options_.overlap_slots==2?1:capacity_;
            for(std::uint64_t k=0;k<std::min<std::uint64_t>(windows_,early);++k)plan_.push_back(k);
            fill();early_windows_=pending_.size();
        };
        if(options_.prefix_route)verify_prefix();
        if(options_.overlap_slots)early_wave();
        if(!options_.prefix_route)verify_prefix();
        if(!options_.overlap_slots){plan_.push_back(0);fill();early_windows_=pending_.size();}
    }
    VerifiedAhead(const VerifiedAhead&)=delete;VerifiedAhead& operator=(const VerifiedAhead&)=delete;
    ~VerifiedAhead(){
        for(auto& kv:pending_)if(kv.second.job.valid())kv.second.job.wait();
        for(auto& job:retiring_)if(job.valid())job.wait();
    }
    void prepare(const roots_rct_load_range* ranges,std::size_t n){
        require(!planned_&&ranges&&n&&n<=100000,"startup global tensor plan extent");
        std::vector<unsigned char> seen(std::size_t(windows_),0);plan_.clear();cursor_=0;
        for(std::size_t i=0;i<n;++i){
            auto at=ranges[i].offset,left=ranges[i].bytes;
            require(left&&at<=base_.bytes&&left<=base_.bytes-at,"startup planned range extent");
            require_live_range(at,left);
            while(left){
                auto index=at/window_;auto take=std::min(left,window_-at%window_);
                auto& count=remaining_.at(std::size_t(index));
                require(take<=UINT64_MAX-count,"startup consumer byte overflow");
                count+=take;
                if(!seen[std::size_t(index)]){plan_.push_back(index);seen[std::size_t(index)]=1;}
                at+=take;left-=take;
            }
        }
        planned_=true;planned_ranges_=n;
        for(auto it=pending_.begin();it!=pending_.end();){
            if(!remaining_[std::size_t(it->first)]){auto old=it++;remove(old);}else ++it;
        }
        fill();
    }
    void read(void* dst,std::uint64_t at,std::size_t n){
        require(dst&&at<=base_.bytes&&n<=base_.bytes-at,"startup read range");
        require_live_range(at,n);
        auto* out=static_cast<unsigned char*>(dst);
        while(n){
            auto index=at/window_;auto& w=acquire(index);auto rel=at%window_;
            auto take=std::size_t(std::min<std::uint64_t>(n,w.n-rel));require(take,"startup read progress");
            take=ready_bytes(index,rel,take,false);
            auto t=Clock::now();std::memcpy(out,w.data+std::size_t(rel),take);copy_ms_+=ms(t);host_copy_bytes_+=take;
            out+=take;at+=take;n-=take;consumed(index,take);
        }
    }
    void upload(ggml_backend_t backend,ggml_tensor* tensor,std::uint64_t at,std::size_t n){
        require(tensor&&n==ggml_nbytes(tensor),"direct startup tensor extent");
        upload_slice(backend,tensor,at,n,0);
    }
    void upload_slice(ggml_backend_t backend,ggml_tensor* tensor,std::uint64_t at,std::size_t n,std::size_t dst){
        require(options_.direct&&reader_&&backend&&tensor&&n&&at<=base_.bytes&&n<=base_.bytes-at&&
            dst<=ggml_nbytes(tensor)&&n<=ggml_nbytes(tensor)-dst,"direct startup upload binding");
        require_live_range(at,n);
        while(n){
            auto index=at/window_;auto& w=acquire(index);auto rel=at%window_;
            auto take=std::size_t(std::min<std::uint64_t>(n,w.n-rel));require(take,"direct startup progress");
            take=ready_bytes(index,rel,take,true);
            if(!w.event){w.event=ggml_backend_event_new(ggml_backend_get_device(backend));require(w.event,"direct startup event");}
            // The source is the same authenticated, registered window that
            // the IOCP reader wrote. No intermediate pinned-buffer memcpy.
            ggml_backend_tensor_set_async(backend,tensor,w.data+std::size_t(rel),dst,take);
            ggml_backend_event_record(w.event,backend);
            direct_bytes_+=take;++direct_calls_;
            dst+=take;at+=take;n-=take;consumed(index,take);
        }
    }
    void finish(){
        require(planned_&&std::all_of(remaining_.begin(),remaining_.end(),[](auto n){return n==0;}),"startup global consumer coverage");
        plan_.clear();cursor_=0;
        while(!pending_.empty())remove(pending_.begin());
        while(reap(true)){}
        // Unconsumed windows need no IO when full cryptographic verification is disabled.
        for(std::uint64_t i=0;options_.verify_base&&i<windows_;){
            while(i<windows_&&can_submit()){if(!verified_[std::size_t(i)])submit(i,false);++i;}
            while(!pending_.empty())remove(pending_.begin());
            while(reap(true)){}
        }
        require((!options_.verify_base||verified_bytes_==base_.bytes)&&loaded_bytes_==verified_bytes_+repeat_bytes_,"startup window coverage");
        if(reader_)require(reader_->read_bytes()+(second_reader_?second_reader_->read_bytes():0)+synthetic_bytes_+local_prefix_reused_==loaded_bytes_,
            "startup read plus synthetic plus local prefix coverage");
        std::cerr<<"rct_startup_pipeline=yes source="<<(reader_?"rootsmap":"mapped")
            <<" planned_ranges="<<planned_ranges_<<" verified_bytes="<<(options_.verify_base?verified_bytes_:0)
            <<" unique_loaded_bytes="<<verified_bytes_<<" base_hash_enabled="<<(options_.verify_base?"yes":"no")
            <<" loaded_windows="<<loaded_windows_<<" read_ahead_bytes="<<read_ahead_bytes_
            <<" repeat_read_bytes="<<repeat_bytes_<<" forced_evictions="<<forced_evictions_
            <<" compact_zero_blocks="<<(options_.compact_zero_blocks?"yes":"no")<<" packed_map="<<(options_.packed_map?"yes":"no")<<" synthetic_zero_bytes="<<synthetic_bytes_
            <<" integrity_scope="<<(!options_.verify_base?"none":options_.compact_zero_blocks?"logical_compact":"full_base")
            <<" demand_windows="<<demand_windows_<<" cache_hits="<<cache_hits_
            <<" peak_slots="<<peak_slots_<<" staging_bound_bytes="<<(reader_?slots_.size()*window_:0)
            <<" pinned_window_bytes="<<(options_.direct?slots_.size()*window_:0)
            <<" direct_upload_bytes="<<direct_bytes_<<" direct_upload_calls="<<direct_calls_
            <<" host_copy_bytes="<<host_copy_bytes_<<" host_copy_ms="<<copy_ms_
            <<" wait_ms="<<wait_ms_<<" event_wait_ms="<<event_wait_ms_
            <<" overlap_slots="<<options_.overlap_slots<<" slot_setup_ms="<<slot_setup_ms_
            <<" initial_pin_ms="<<initial_pin_ms_<<" lazy_pin_ms_sum="<<lazy_pin_ms_
            <<" metadata_verify_ms="<<prefix_ms_<<" prefix_route="<<options_.prefix_route
            <<" local_prefix_reused_bytes="<<local_prefix_reused_<<" prefix_copy_ms="<<prefix_copy_ms_
            <<" staging_prefix_rehashed="<<(options_.verify_base?"yes":"no")<<" early_windows="<<early_windows_
            <<" deferred_retires="<<deferred_retires_<<" event_worker_ms_sum="<<event_worker_ms_
            <<" deferred_window_retire="<<options_.deferred_retire<<" physical_slots="<<slots_.size()
            <<" peak_leased_slots="<<peak_leased_slots_<<" peak_retiring_slots="<<peak_retiring_slots_
            <<" retirement_blocking_joins="<<retirement_blocking_joins_<<" retirement_ready_joins="<<retirement_ready_joins_
            <<" retirement_blocking_ms="<<retirement_blocking_ms_
            <<" ordered_reads="<<(options_.overlap_slots>=2?"yes":"no")<<" map_readers="<<options_.map_readers
            <<" ordered_read_scope="<<(options_.map_readers==1?"global":"per_reader")<<" ordered_read_wait_ms_sum="<<order_wait_ms_
            <<" read_tickets_completed="<<(options_.overlap_slots>=2?serving_ticket_:0)
            <<" progressive_first_wave="<<(options_.progressive_first_wave?"yes":"no")
            <<" progressive_first_hash="<<(options_.progressive_first_hash?"yes":"no")
            <<" progressive_hash_only_windows="<<progressive_hash_only_windows_
            <<" hash_tail_ms_sum="<<hash_tail_ms_
            <<" progressive_windows="<<progressive_windows_<<" progressive_verified_blocks="<<progressive_blocks_
            <<" early_upload_bytes="<<early_upload_bytes_<<" early_host_bytes="<<early_host_bytes_
            <<" block_wait_ms="<<block_wait_ms_<<" shared_hash_workers="<<(hash_pool_?options_.verify_workers:0)
            <<" verify_workers="<<(options_.verify_base?options_.verify_workers:0)
            <<" worker_io_ms_sum="<<read_ms_<<" worker_hash_ms_sum="<<hash_ms_;
        if(reader_){
            const auto* b=second_reader_.get();
            std::cerr<<" rootsmap_read_bytes="<<reader_->read_bytes()+(b?b->read_bytes():0)
                <<" raw_read_bytes="<<reader_->raw_bytes()+(b?b->raw_bytes():0)
                <<" parallel_reads="<<reader_->parallel_reads()+(b?b->parallel_reads():0)
                <<" disk_workers="<<reader_->worker_count()+(b?b->worker_count():0)
                <<" queue_requests="<<reader_->queue_requests()+(b?b->queue_requests():0)
                <<" queue_peak_pending="<<std::max(reader_->queue_pending(),b?b->queue_pending():decltype(reader_->queue_pending())(0))
                <<" queue_fallback_bytes="<<reader_->queue_fallback_bytes()+(b?b->queue_fallback_bytes():0)
                <<" disk_read_ms="<<reader_->read_ms()+(b?b->read_ms():0)
                <<" disk_read_ms_scope=reader_sum";
            if(first_read_!=Clock::time_point{}){
                const auto elapsed=std::chrono::duration<double,std::milli>(last_read_-first_read_).count();
                const auto bytes=reader_->read_bytes()+(b?b->read_bytes():0);
                const auto raw=reader_->raw_bytes()+(b?b->raw_bytes():0);
                std::cerr<<" disk_read_span_ms="<<elapsed
                    <<" rootsmap_read_GBps="<<(elapsed>0?bytes/elapsed/1e6:0)
                    <<" rootsmap_raw_read_GBps="<<(elapsed>0?raw/elapsed/1e6:0)
                    <<" physical_device_counters=no";
            }
        }
        std::cerr<<" complete_integrity="<<(options_.verify_base?"yes":"not_checked")<<std::endl;
    }
    static void plan_callback(void* user,const roots_rct_load_range* ranges,std::size_t n){
        static_cast<VerifiedAhead*>(user)->prepare(ranges,n);
    }
    static void read_callback(void* user,void* dst,std::uint64_t offset,std::size_t n){
        static_cast<VerifiedAhead*>(user)->read(dst,offset,n);
    }
    static void upload_callback(void* user,ggml_backend_t backend,ggml_tensor* tensor,std::uint64_t offset,std::size_t n){
        static_cast<VerifiedAhead*>(user)->upload(backend,tensor,offset,n);
    }
};

#include "rct-streaming.h"

static std::vector<Spec> adapt(std::vector<Spec> list,const fs::path& path,std::uint64_t metadata_bound=UINT64_MAX){
    gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
    auto file=path.string();
    std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(file.c_str(),params),gguf_free);
    require(bool(g),"package GGUF metadata");
    require(gguf_get_data_offset(g.get())<=metadata_bound,"startup metadata exceeds authenticated prefix");
    auto file_bytes=fs::file_size(path);
    for(auto& s:list){
        auto i=gguf_find_tensor(g.get(),s.name.c_str());require(i>=0,"package tensor missing");
        auto ne=gguf_get_tensor_ne(g.get(),i);
        require(ne&&ne[0]==s.cols&&ne[1]==s.rows&&ne[2]==1&&ne[3]==1,"package tensor geometry");
        s.type=unsigned(gguf_get_tensor_type(g.get(),i));s.bytes=gguf_get_tensor_size(g.get(),i);
        s.offset=gguf_get_data_offset(g.get())+gguf_get_tensor_offset(g.get(),i);
        require(s.bytes==std::uint64_t(s.rows)*ggml_row_size(ggml_type(s.type),s.cols)&&
            s.offset<=file_bytes&&s.bytes<=file_bytes-s.offset,"package tensor extent");
    }
    return list;
}
// Match the ordinary RootsMap to the actual package base, not just its name
// or length. Nine small reads mirror the existing launcher discovery check;
// this is not a full model hash. All native reader bounds remain in force.
static bool matching_startup_map(const fs::path& base,const fs::path& map){
    namespace ss=roots::memory::striped;
    try{
        auto layout=ss::read_map(map);
        if(layout.size!=fs::file_size(base))return false;
        auto lengths=ss::validate(layout);
        std::ifstream original(base,std::ios::binary);
        std::vector<std::ifstream> shards;
        if(!original)return false;
        for(std::size_t i=0;i<layout.files.size();++i){
            if(fs::file_size(layout.files[i])!=lengths[i])return false;
            shards.emplace_back(layout.files[i],std::ios::binary);
            if(!shards.back())return false;
        }
        const auto n=std::min<std::uint64_t>(layout.size,65536);
        std::vector<char> expected(std::size_t(n),0),actual(std::size_t(n),0);
        for(unsigned i=0;i<9;++i){
            const auto span=layout.size-n;
            auto at=(span/8)*i+(span%8)*i/8;
            original.seekg(std::streamoff(at));
            if(!original.read(expected.data(),std::streamsize(n)))return false;
            for(std::uint64_t done=0;done<n;){
                const auto& r=layout.regions.at(std::size_t(at/layout.stripe));
                const auto rel=at-r.logical,take=std::min<std::uint64_t>(n-done,r.length-rel);
                auto& in=shards.at(r.lane);
                in.seekg(std::streamoff(r.physical+rel));
                if(!in.read(actual.data()+std::size_t(done),std::streamsize(take)))return false;
                done+=take;at+=take;
            }
            if(expected!=actual)return false;
        }
        return true;
    }catch(const std::exception&){return false;}
}
// The CLI resolves ZIP64 stored-member offsets once. Native code treats
// the index as untrusted input: bounds, non-overlap, matrix extent and
// existing package manifest identity all remain enforced.
struct BundleArchiveSource{
    struct Range{std::uint64_t offset=0,bytes=0;};
    std::shared_ptr<VerifiedMapping> mapping;
    std::map<unsigned,Range> ranges;
    explicit BundleArchiveSource(const fs::path& index){
        require(fs::is_regular_file(index)&&fs::file_size(index)<=1024*1024,"RCT bundle index extent");
        std::ifstream in(index,std::ios::binary);auto j=nlohmann::json::parse(in);
        require(j.at("schema")==1,"RCT bundle index schema");
        auto path=fs::u8path(j.at("bundle").get<std::string>());
        auto n=j.at("bytes").get<std::uint64_t>();
        require(path.is_absolute()&&n>0&&n<=128ull*1024*1024*1024,"RCT bundle extent");
        const auto& entries=j.at("matrices");
        require(entries.is_array()&&entries.size()>0&&entries.size()<=2048,"RCT bundle matrix index count");
        std::vector<Range> sorted;
        for(const auto& item:entries){
            auto id=item.at("id").get<unsigned>();
            Range r{item.at("offset").get<std::uint64_t>(),item.at("bytes").get<std::uint64_t>()};
            require(id<2048&&r.bytes>=40&&r.bytes<=256ull*1024*1024&&r.offset<=n&&r.bytes<=n-r.offset&&
                ranges.emplace(id,r).second,"RCT bundle matrix range");
            sorted.push_back(r);
        }
        std::sort(sorted.begin(),sorted.end(),[](const Range& a,const Range& b){return a.offset<b.offset;});
        for(std::size_t i=1;i<sorted.size();++i)require(sorted[i-1].offset+sorted[i-1].bytes<=sorted[i].offset,"RCT bundle overlapping matrix ranges");
        mapping=std::make_shared<VerifiedMapping>(path,n);
    }
    ra::MatrixProgram load(unsigned id,std::uint64_t n,const std::string& hash)const{
        auto it=ranges.find(id);require(it!=ranges.end()&&it->second.bytes==n,"RCT bundle matrix manifest extent");
        const auto* data=mapping->data+it->second.offset;
        require(hash_span(data,std::size_t(n))==hash,"RCT bundle matrix manifest identity");
        return ra::load_matrix_view(data,std::size_t(n),true);
    }
};
struct Package{
    fs::path dir,base,weights;
    std::string mode,manifest_identity;
    std::unique_ptr<VerifiedMapping> verified_base;
    std::unique_ptr<VerifiedAhead> ahead;
    std::future<std::vector<ra::MatrixProgram>> prepared_archives;
    StartupOptions startup;
    std::vector<Spec> list;
    std::uint64_t file_bytes=0,archive_bytes=0,omitted=0;
    explicit Package(const fs::path& path,bool speed=false,bool legacy_load=false,StartupOptions requested={},const fs::path& bundle_index={}):dir(fs::absolute(path)),base(dir/"base.gguf"),weights(dir/"weights"),startup(resolve_startup(dir,std::move(requested),legacy_load)){
        auto start=Clock::now();
        require(!fs::exists(dir/"compact.zero-blocks")||startup.compact_zero_blocks,
            "compact package requires --compact-zero-blocks 1");
        std::ifstream f(dir/"package.rct",std::ios::binary);
        std::string magic,base_hash,selection_hash;std::uint64_t selection_bytes=0;unsigned count=0;
        require(bool(f>>magic>>mode>>file_bytes>>base_hash>>selection_bytes>>selection_hash>>count)&&
            (magic=="RPK1"||magic=="RPK2")&&(mode=="legacy"||mode=="fused-graph"||mode=="fused-direct")&&
            count>0&&count<=2048&&file_bytes>0&&file_bytes<=64ull*1024*1024*1024&&selection_bytes<=1024*1024,
            "invalid RPK1 package manifest");
        check_digest(dir/"selection.txt",selection_bytes,selection_hash);
        list=specs(dir/"selection.txt");require(list.size()==count,"package selection extent");
        struct FileCheck{fs::path path;std::uint64_t size;std::string hash;};
        std::vector<FileCheck> files{{base,file_bytes,base_hash}};
        for(unsigned j=0;j<count;++j){
            unsigned id=0;std::uint64_t n=0;std::string hash;
            require(bool(f>>id>>n>>hash)&&id==list[j].id&&n>0&&n<=256*1024*1024,"package image manifest");
            files.push_back({image_path(weights,id),n,hash});archive_bytes+=n;
        }
        std::uint64_t block_bytes=0,block_count=0;
        std::vector<std::string> block_hashes;
        const bool rpk2=magic=="RPK2";
        require(bundle_index.empty()||(rpk2&&!legacy_load),"direct bundle requires native RPK2 loading");
        require(startup.verify_base||(!legacy_load&&rpk2),"fast startup requires RPK2 without legacy load");
        if(!startup.verify_base&&startup.route=="rootsmap"&&!startup.packed_map)
            require(matching_startup_map(base,startup.map),"RootsMap does not match RCT package base samples/geometry");
        if(rpk2){
            require(bool(f>>block_bytes>>block_count)&&block_bytes>=1024*1024&&block_bytes<=32ull*1024*1024&&
                (block_bytes&(block_bytes-1))==0&&block_count==(file_bytes+block_bytes-1)/block_bytes&&block_count<=65536,
                "RPK2 block table extent");
            for(std::uint64_t i=0;i<block_count;++i){
                std::string hash;require(bool(f>>hash)&&hash.size()==64&&hash.find_first_not_of("0123456789abcdef")==std::string::npos,
                    "RPK2 block hash");block_hashes.push_back(std::move(hash));
            }
        }
        require(!(f>>magic),"package trailing data");
        manifest_identity=digest(dir/"package.rct");
        const auto verify_start=Clock::now();
        unsigned lanes=1;
        if(!bundle_index.empty()){
            auto source=std::make_shared<BundleArchiveSource>(bundle_index);
            require(source->ranges.size()==count,"RCT bundle matrix inventory");
            auto specs_copy=list;
            // Independent packed archives can be parsed concurrently; keep
            // the final order identical to selection.txt. Workers never write
            // the source map or device state.
            const unsigned archive_workers=std::min<unsigned>({8u,startup.verify_workers,
                std::max(1u,std::thread::hardware_concurrency()),count});
            prepared_archives=std::async(std::launch::async,[source,files,specs_copy,archive_workers]{
                auto start=Clock::now();
                std::vector<ra::MatrixProgram> programs(specs_copy.size());
                std::atomic<std::size_t> next{0};
                std::atomic<bool> failed{false};
                std::vector<std::future<void>> jobs;
                for(unsigned lane=0;lane<archive_workers;++lane)
                    jobs.emplace_back(std::async(std::launch::async,[&]{
                        try{
                            while(!failed.load(std::memory_order_relaxed)){
                                const auto i=next.fetch_add(1,std::memory_order_relaxed);
                                if(i>=specs_copy.size())return;
                                const auto& f=files[i+1];
                                programs[i]=source->load(specs_copy[i].id,f.size,f.hash);
                            }
                        }catch(...){failed.store(true,std::memory_order_relaxed);throw;}
                    }));
                // Join every worker even if one rejects an archive.
                std::exception_ptr error;
                for(auto& job:jobs)try{job.get();}catch(...){if(!error)error=std::current_exception();}
                if(error)std::rethrow_exception(error);
                std::cerr<<"rct_archive_decode=yes workers="<<archive_workers
                    <<" matrices="<<programs.size()<<" elapsed_ms="<<ms(start)
                    <<" integrity=sha256_and_wire_validation ordered=yes\n";
                return programs;
            });
            std::cerr<<"rct_bundle_archive_source=yes matrices="<<count<<" packed_bytes="<<archive_bytes<<" mapped_offsets=yes extracted_matrix_files=0\n";
        }
        if(!rpk2&&(startup.route=="prefetch"||startup.route=="rootsmap"))throw std::runtime_error("startup prefetch requires RPK2 block integrity");
        std::vector<unsigned char> zero_blocks;
        if(startup.compact_zero_blocks){
            require(rpk2&&mode=="fused-direct","compact mode requires fused-direct RPK2");
            std::ifstream z(dir/"compact.zero-blocks");std::string tag,extra;std::uint64_t b=0,n=0;
            require(bool(z>>tag>>b>>n)&&tag=="RCZ1"&&b==block_bytes&&n>0&&n<=block_count,"compact zero block manifest");
            zero_blocks.assign(std::size_t(block_count),0);
            std::vector<unsigned char> zero(std::size_t(block_bytes),0);
            const auto digest_zero=hash_span(zero.data(),zero.size());
            for(std::uint64_t j=0;j<n;++j){
                std::uint64_t i=0;
                require(bool(z>>i)&&i<block_count&&i*block_bytes>=64ull*1024*1024&&
                    (i+1)*block_bytes<=file_bytes&&!zero_blocks[std::size_t(i)]&&block_hashes[std::size_t(i)]==digest_zero,
                    "compact zero block hash or extent");
                zero_blocks[std::size_t(i)]=1;
            }
            require(!(z>>extra),"compact zero block trailing data");
        }
        if(rpk2&&!legacy_load){
            verified_base=std::make_unique<VerifiedMapping>(base,file_bytes);
            // Prepare the actual assembly programs while base allocation,
            // verification and uploads run. Lock each archive against writes
            // until the checksum and canonical decoder have both completed.
            if(startup.route=="prefetch"||startup.route=="rootsmap"){
                if(!prepared_archives.valid())prepared_archives=std::async(std::launch::async,[files]{
                    std::vector<ra::MatrixProgram> programs;programs.reserve(files.size()-1);
                    for(std::size_t i=1;i<files.size();++i){
                        const auto& f=files[i];VerifiedMapping lock(f.path,f.size);
                        require(hash_span(lock.data,std::size_t(lock.bytes))==f.hash,"prepared archive SHA-256 mismatch");
                        programs.push_back(ra::load_matrix(f.path));
                    }
                    return programs;
                });
                ahead=std::make_unique<VerifiedAhead>(*verified_base,block_bytes,block_hashes,startup,std::move(zero_blocks));
                lanes=startup.verify_workers+1;
            }else{
                std::future<void> archives;
                if(!prepared_archives.valid())archives=std::async(std::launch::async,[&]{
                    for(std::size_t i=1;i<files.size();++i)check_digest(files[i].path,files[i].size,files[i].hash);
                });
                lanes=startup.verify_base?verify_blocks(*verified_base,block_bytes,block_hashes)+1:1;
                if(archives.valid())archives.get();
            }
        }else if(speed){
            lanes=3;
            std::array<std::future<void>,3> jobs;
            for(unsigned lane=0;lane<jobs.size();++lane)jobs[lane]=std::async(std::launch::async,[&,lane]{
                for(std::size_t i=lane;i<files.size();i+=3)check_digest(files[i].path,files[i].size,files[i].hash);
            });
            for(auto& job:jobs)job.get();
        }else for(const auto& item:files)check_digest(item.path,item.size,item.hash);
        const double verify_ms=ms(verify_start);
        // Bundle archive work is asynchronous: do not credit pending bytes
        // to the elapsed time of launching the job.
        const bool archive_pending=!bundle_index.empty();
        const auto measured_verify_bytes=archive_pending
            ? (!startup.verify_base?std::uint64_t(0):ahead?std::min<std::uint64_t>(file_bytes,((64ull*1024*1024+block_bytes-1)/block_bytes)*block_bytes):file_bytes)
            : !startup.verify_base?(ahead?0:archive_bytes):ahead?std::min<std::uint64_t>(file_bytes,((64ull*1024*1024+block_bytes-1)/block_bytes)*block_bytes):file_bytes+archive_bytes;
        std::cerr<<"rct_exec_verify_io=yes lanes="<<lanes<<" bytes="<<measured_verify_bytes
            <<" total_integrity_bytes="<<file_bytes+archive_bytes
            <<" archive_verification_pending="<<(archive_pending?"yes":"no")
            <<" elapsed_ms="<<verify_ms<<" effective_GBps="<<(verify_ms>0?measured_verify_bytes/verify_ms/1e6:0)
            <<" strategy="<<(!startup.verify_base?(ahead?"io_completion_only":"archive_sha256_only"):ahead?"preemptive_block_sha256":verified_base?"mapped_block_sha256":"whole_file_sha256")
            <<" complete_base_verification="<<(!startup.verify_base?"not_checked":ahead?"pending":"yes")
            <<" integrity_scope="<<(!startup.verify_base?"archive_only":startup.compact_zero_blocks?"logical_compact":"full_base")<<" physical_io_measured=no\n";
        list=adapt(std::move(list),base,ahead?std::min<std::uint64_t>(file_bytes,((64ull*1024*1024+block_bytes-1)/block_bytes)*block_bytes):UINT64_MAX);for(auto& s:list){require(s.ops==1,"package qualified projection operation");omitted+=s.bytes;}
        require(omitted>archive_bytes,"package must save active weight bytes");
        std::cerr<<(ahead||!startup.verify_base?"rct_exec_package_prepared=yes matrices=":"rct_exec_package_verified=yes matrices=")<<list.size()<<" mode="<<mode
            <<" base_file_bytes="<<file_bytes<<" archive_bytes="<<archive_bytes
            <<" verification_ms="<<ms(start)<<"\n";
    }
};
// Offline: retain GGUF geometry, replacing only entire integrity blocks
// exclusive to archive-backed tensors. Verify original and new artifacts.
static void prepare_compact(const fs::path& source,const fs::path& destination,unsigned block_mib=0){
    StartupOptions o;o.route="mapped";
    Package p(source,false,true,o);
    require(p.mode=="fused-direct","compact preparation requires fused-direct package");
    std::ifstream manifest(p.dir/"package.rct");
    std::string magic,mode,original_hash,selection_hash;
    std::uint64_t bytes=0,selection_bytes=0,block=0,count_blocks=0;
    unsigned count=0;
    require(bool(manifest>>magic>>mode>>bytes>>original_hash>>selection_bytes>>selection_hash>>count)&&
        magic=="RPK2"&&mode==p.mode&&bytes==p.file_bytes&&count==p.list.size(),"compact source manifest");
    struct Archive{unsigned id;std::uint64_t bytes;std::string hash;};
    std::vector<Archive> archives;
    for(unsigned i=0;i<count;++i){
        Archive a{};
        require(bool(manifest>>a.id>>a.bytes>>a.hash)&&a.id==p.list[i].id&&a.bytes>0&&a.bytes<=256ull*1024*1024,"compact source archive");
        archives.push_back(std::move(a));
    }
    require(bool(manifest>>block>>count_blocks)&&block>=1024*1024&&block<=32ull*1024*1024&&
        (block&(block-1))==0&&count_blocks==(bytes+block-1)/block&&count_blocks<=65536,"compact block geometry");
    const auto source_block=block,source_count=count_blocks;
    std::vector<std::string> source_hashes(std::size_t(source_count),std::string{});
    for(auto& h:source_hashes)require(bool(manifest>>h)&&h.size()==64,"compact source block hash");
    if(block_mib){
        require(block_mib==1||block_mib==2||block_mib==4||block_mib==8,"compact target block MiB must be 1, 2, 4 or 8");
        block=std::uint64_t(block_mib)*1024*1024;
    }
    require(block<=source_block&&source_block%block==0,"compact target block must divide source block");
    count_blocks=(bytes+block-1)/block;
    require(count_blocks<=65536,"compact target block table extent");
    std::vector<std::string> hashes(std::size_t(count_blocks),std::string{});
    require(!(manifest>>magic),"compact source manifest trailing data");
    VerifiedMapping original(p.base,bytes);
    // Recheck original block table against the held mapping, regardless of
    // new output geometry. The full original digest is checked below too.
    for(std::uint64_t i=0;i<source_count;++i){
        const auto at=i*source_block,n=std::min(source_block,bytes-at);
        require(hash_span(original.data+std::size_t(at),std::size_t(n))==source_hashes[std::size_t(i)],
            "compact source block mismatch");
    }
    gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
    const auto path=p.base.string();
    std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(path.c_str(),params),gguf_free);
    require(bool(g),"compact GGUF metadata");
    const auto data_at=gguf_get_data_offset(g.get());
    require(data_at<=bytes,"compact metadata bounds");
    std::vector<unsigned char> mask(std::size_t(count_blocks),0);
    const auto safe_prefix=std::max<std::uint64_t>(64ull*1024*1024,data_at);
    for(const auto& selected:p.list){
        require(selected.offset<=bytes&&selected.bytes<=bytes-selected.offset,"compact selected extent");
        const auto first=(std::max<std::uint64_t>(selected.offset,safe_prefix)+block-1)/block;
        const auto last=(selected.offset+selected.bytes)/block;
        for(auto i=first;i<last;++i){
            bool exclusive=true;
            for(int64_t t=0;t<gguf_get_n_tensors(g.get());++t){
                const auto* name=gguf_get_tensor_name(g.get(),t);
                require(name,"compact tensor name");
                if(selected.name==name)continue;
                const auto off=gguf_get_tensor_offset(g.get(),t);
                const auto n=gguf_get_tensor_size(g.get(),t);
                require(off<=bytes-data_at&&n<=bytes-data_at-off,"compact tensor bounds");
                const auto a=data_at+off;
                if(a<(i+1)*block&&i*block<a+n){exclusive=false;break;}
            }
            if(exclusive)mask[std::size_t(i)]=1;
        }
    }
    const auto selected_blocks=std::count(mask.begin(),mask.end(),1);
    require(selected_blocks>0,"no whole omitted blocks can be compacted");
    const auto out=fs::absolute(destination);
    require(fs::is_directory(out.parent_path())&&!fs::exists(out),"compact destination must be a new directory");
    const auto live_bytes=bytes-std::uint64_t(selected_blocks)*block;
    const auto free_bytes=fs::space(out.parent_path()).available;
    require(free_bytes>=live_bytes+256ull*1024*1024,"compact output volume lacks live-byte capacity; free space or choose a different cache volume");
    require(fs::create_directory(out),"compact destination creation");
    try{
        fs::create_directory(out/"weights");
        fs::copy_file(p.dir/"selection.txt",out/"selection.txt");
        check_digest(out/"selection.txt",selection_bytes,selection_hash);
        for(const auto& a:archives){
            auto dst=image_path(out/"weights",a.id);
            fs::copy_file(image_path(p.weights,a.id),dst);
            check_digest(dst,a.bytes,a.hash);
        }
        std::vector<unsigned char> zero(std::size_t(block),0);
        const auto zero_hash=hash_span(zero.data(),zero.size());
        Sha256 original_full,compact_full;
        // Sparse holes preserve the complete virtual GGUF byte image.
        // On filesystems without sparse support, write explicit zeros.
        // Keep the file exclusively open through EOF and flush.
        struct Output {
            HANDLE h=INVALID_HANDLE_VALUE;
            explicit Output(const fs::path& path){
                h=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
                require(h!=INVALID_HANDLE_VALUE,"compact base creation");
            }
            ~Output(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}
            void close(){require(CloseHandle(h)!=0,"compact base close");h=INVALID_HANDLE_VALUE;}
        } model(out/"base.gguf");
        DWORD returned=0;
        const bool sparse=DeviceIoControl(model.h,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&returned,nullptr)!=0;
        auto write_bytes=[&](const unsigned char* data,std::uint64_t n){
            DWORD written=0;
            require(n<=MAXDWORD,"compact write extent");
            if(!WriteFile(model.h,data,DWORD(n),&written,nullptr)||written!=n){
                const auto error=GetLastError();
                throw std::runtime_error("compact base write: Win32 error="+std::to_string(error)+" bytes_written="+std::to_string(written)+" requested="+std::to_string(n));
            }
        };
        for(std::uint64_t i=0;i<count_blocks;++i){
            const auto at=i*block,n=std::min(block,bytes-at);
            const auto* src=original.data+std::size_t(at);
            status(BCryptHashData(original_full.hash,const_cast<PUCHAR>(src),ULONG(n),0));
            const bool omitted=mask[std::size_t(i)]!=0;
            const auto* dst=omitted?zero.data():src;
            hashes[std::size_t(i)]=omitted?zero_hash:hash_span(dst,std::size_t(n));
            status(BCryptHashData(compact_full.hash,const_cast<PUCHAR>(dst),ULONG(n),0));
            if(sparse&&omitted){
                LARGE_INTEGER delta{};delta.QuadPart=LONGLONG(n);
                require(SetFilePointerEx(model.h,delta,nullptr,FILE_CURRENT)!=0,"compact sparse seek");
            }else write_bytes(dst,n);
        }
        require(SetEndOfFile(model.h)&&FlushFileBuffers(model.h),"compact base EOF/flush");
        model.close();
        auto finish_hex=[](Sha256& h){
            unsigned char value[32];status(BCryptFinishHash(h.hash,value,sizeof(value),0));
            constexpr char alphabet[]="0123456789abcdef";
            std::string hex;hex.reserve(64);for(auto b:value){hex+=alphabet[b>>4];hex+=alphabet[b&15];}return hex;
        };
        require(finish_hex(original_full)==original_hash,"compact source full SHA-256 mismatch");
        const auto compact_hash=finish_hex(compact_full);
        check_digest(out/"base.gguf",bytes,compact_hash);
        std::ofstream m(out/"package.rct",std::ios::binary),z(out/"compact.zero-blocks",std::ios::binary);
        require(bool(m)&&bool(z),"compact manifest creation");
        m<<"RPK2 "<<mode<<" "<<bytes<<" "<<compact_hash<<" "<<selection_bytes<<" "<<selection_hash<<" "<<count<<"\n";
        for(const auto& a:archives)m<<a.id<<" "<<a.bytes<<" "<<a.hash<<"\n";
        m<<block<<" "<<count_blocks<<"\n";for(const auto& h:hashes)m<<h<<"\n";
        z<<"RCZ1 "<<block<<" "<<selected_blocks<<"\n";
        for(std::size_t i=0;i<mask.size();++i)if(mask[i])z<<i<<"\n";
        m.close();z.close();require(bool(m)&&bool(z),"compact manifest write");
        std::cout<<"rct_compact_prepared=yes source_integrity=yes source_sha256="<<original_hash
            <<" compact_sha256="<<compact_hash<<" logical_base_bytes="<<bytes
            <<" source_block_bytes="<<source_block<<" target_block_bytes="<<block
            <<" zero_blocks="<<selected_blocks<<" synthetic_zero_bytes="<<std::uint64_t(selected_blocks)*block
            <<" expected_map_read_bytes="<<bytes-std::uint64_t(selected_blocks)*block
            <<" original_package_unchanged=yes launcher_changed=no sparse_base="<<(sparse?"yes":"no")
            <<" rootsmap_shards_compacted=no physical_allocation_measured=no\n";
    }catch(...){std::error_code ec;fs::remove_all(out,ec);throw;}
}
// Offline packed-map preparation from a verified compact package. Reuse
// lane geometry, not the original physical weight payload or launcher.
static void prepare_packed_map(const fs::path& package,const fs::path& original_map,const fs::path& output,
                               const std::vector<unsigned>& lane_weights={}){
    namespace ss=roots::memory::striped;
    const auto dir=fs::absolute(package);
    std::ifstream in(dir/"package.rct");
    std::string magic,mode,digest_base,digest_selection,extra;
    std::uint64_t bytes=0,selection_bytes=0,block=0,blocks=0;
    unsigned matrices=0;
    require(bool(in>>magic>>mode>>bytes>>digest_base>>selection_bytes>>digest_selection>>matrices)&&
        magic=="RPK2"&&mode=="fused-direct"&&bytes>0&&bytes<=64ull*1024*1024*1024&&matrices>0&&matrices<=2048&&selection_bytes<=1024*1024,
        "packed source package header");
    check_digest(dir/"selection.txt",selection_bytes,digest_selection);
    const auto list=specs(dir/"selection.txt");
    require(list.size()==matrices,"packed source selection count");
    for(unsigned j=0;j<matrices;++j){
        unsigned id=0;std::uint64_t n=0;std::string digest_archive;
        require(bool(in>>id>>n>>digest_archive)&&id==list[j].id&&n>0&&n<=256ull*1024*1024,"packed source archive record");
        check_digest(image_path(dir/"weights",id),n,digest_archive);
    }
    require(bool(in>>block>>blocks)&&block>=1024*1024&&block<=32ull*1024*1024&&
        !(block&(block-1))&&blocks==(bytes-1)/block+1&&blocks<=65536,"packed source block table");
    std::vector<std::string> hashes(std::size_t(blocks),std::string{});
    for(auto& h:hashes)require(bool(in>>h)&&h.size()==64,"packed source block hash");
    require(!(in>>extra),"packed source trailing data");
    std::ifstream z(dir/"compact.zero-blocks");std::uint64_t b=0,count=0;
    require(bool(z>>magic>>b>>count)&&magic=="RCZ1"&&b==block&&count>0&&count<=blocks,"packed source mask");
    std::vector<unsigned char> mask(std::size_t(blocks),0),zero(std::size_t(block),0);
    const auto zero_hash=hash_span(zero.data(),zero.size());
    for(std::uint64_t j=0;j<count;++j){
        std::uint64_t i=0;
        require(bool(z>>i)&&i<blocks&&i*block>=64ull*1024*1024&&(i+1)*block<=bytes&&
            !mask[std::size_t(i)]&&hashes[std::size_t(i)]==zero_hash,"packed mask block binding");
        mask[std::size_t(i)]=1;
    }
    require(!(z>>extra),"packed mask trailing data");
    VerifiedMapping base(dir/"base.gguf",bytes);
    check_digest(dir/"base.gguf",bytes,digest_base);
    verify_blocks(base,block,hashes);
    auto logical=ss::read_map(original_map);
    require(logical.size==bytes,"packed source original map size");
    // Reuse the weighted virtual-finish planner from the striped llama
    // ingress. Charge actual live bytes rather than synthetic zero holes.
    // Preserve the logical offsets, lane roots and 64 MiB stripe geometry.
    if(!lane_weights.empty()){
        require(lane_weights.size()==logical.files.size(),"one packed weight required per original map lane");
        std::vector<std::uint64_t> physical(logical.files.size(),0),live(logical.files.size(),0);
        for(auto& region:logical.regions){
            std::uint64_t n=0;
            for(auto at=region.logical;at<region.logical+region.length;at+=block)
                if(!mask.at(std::size_t(at/block)))n+=std::min(block,region.logical+region.length-at);
            std::size_t best=0;
            for(std::size_t i=1;i<live.size();++i)
                if((static_cast<long double>(live[i])+n)/lane_weights[i]<(static_cast<long double>(live[best])+n)/lane_weights[best])best=i;
            region.lane=static_cast<std::uint32_t>(best);region.physical=physical[best];
            physical[best]+=region.length;live[best]+=n;
        }
        ss::validate(logical);
        for(std::size_t i=0;i<live.size();++i){
            require(live[i]>0,"weighted packed map empty lane");
            std::cout<<"rct_packed_map_plan_lane=yes lane="<<i<<" weight="<<lane_weights[i]
                <<" stored_bytes="<<live[i]<<" source_path="<<std::quoted(logical.files[i].u8string())<<"\n";
        }
    }
    auto p=ss::bind_packed(std::move(logical),block,std::move(mask));
    const auto stats=ss::prepare_packed(base.data,std::move(p),output);
    require(stats.written==bytes-count*block,"packed output extent");
    std::cout<<"rct_packed_map_prepared=yes logical_bytes="<<bytes<<" stored_shard_bytes="<<stats.written
        <<" omitted_bytes="<<count*block<<" elapsed_ms="<<stats.ms
        <<" weighted_live_placement="<<(!lane_weights.empty()?"yes":"no")
        <<" source_integrity=yes original_map_unchanged=yes launcher_changed=no\n";
}
// Persistent preparation API. A plan is not an integrity bypass: Package
// still verifies every published byte and archive on each execution.
struct OptimizedPlan {fs::path package,map;};
static OptimizedPlan read_optimized_plan(const fs::path& path){
    require(fs::is_regular_file(path)&&fs::file_size(path)<=131072,"optimized plan extent");
    std::ifstream in(path,std::ios::binary);
    std::string tag,p,m,identity,extra;
    require(bool(in>>tag>>std::quoted(p)>>std::quoted(m)>>identity)&&tag=="RCO1"&&identity.size()==64&&!(in>>extra),
        "optimized plan format");
    OptimizedPlan result{fs::u8path(p),fs::u8path(m)};
    require(result.package.is_absolute()&&result.map.is_absolute()&&fs::exists(result.package/"compact.zero-blocks")&&
        digest(result.package/"package.rct")==identity,"optimized plan package identity");
    auto packed=roots::memory::striped::read_packed_map(result.map);
    require(fs::file_size(result.package/"base.gguf")==packed.logical.size,"optimized plan base extent");
    std::ifstream z(result.package/"compact.zero-blocks",std::ios::binary);
    std::string zero_tag,zero_extra;std::uint64_t block=0,count=0;
    require(bool(z>>zero_tag>>block>>count)&&zero_tag=="RCZ1"&&block==packed.block&&count<=packed.zeros.size(),
        "optimized plan compact mask geometry");
    std::vector<unsigned char> mask(packed.zeros.size(),0);
    for(std::uint64_t j=0;j<count;++j){
        std::uint64_t i=0;require(bool(z>>i)&&i<mask.size()&&!mask[std::size_t(i)],"optimized plan compact mask index");
        mask[std::size_t(i)]=1;
    }
    require(!(z>>zero_extra)&&mask==packed.zeros,"optimized plan compact mask binding");
    for(std::size_t i=0;i<packed.lengths.size();++i)
        require(fs::file_size(packed.logical.files[i])==packed.lengths[i],"optimized plan shard extent");
    return result;
}
static fs::path ensure_optimized_package(const fs::path& source,const fs::path& cache,const fs::path& requested_map,
                                         const std::vector<unsigned>& weights){
    const auto package=fs::canonical(source);
    auto map=requested_map;
    if(map.empty()){
        // Reuse the model's original launcher profile. Never guess disk roots.
        auto profile=resolve_startup(package,StartupOptions{},false);
        require(profile.route=="rootsmap","optimized preparation requires a RootsMap or source startup.profile");
        map=profile.map;
    }
    map=fs::canonical(map);
    require(fs::file_size(map)<=128ull*1024*1024,"optimized source map extent");
    std::ifstream in(map,std::ios::binary);std::string magic;require(bool(in>>magic),"optimized source map header");in.close();
    const bool compact=fs::exists(package/"compact.zero-blocks"),packed=magic=="ROOTS_PACKED_1";
    require(packed||magic=="ROOTS_STRIPE_1","optimized source map format");
    require(!packed||(compact&&weights.empty()),"adopt packed map requires compact package and no new weights");
    const auto manifest_hash=digest(package/"package.rct");
    std::ostringstream material;material<<"RCO1|"<<package.u8string()<<"|"<<manifest_hash<<"|"<<map.u8string()<<"|"<<digest(map);
    if(compact)material<<"|"<<digest(package/"compact.zero-blocks");
    for(auto w:weights)material<<"|"<<w;
    const auto key_data=material.str();
    const auto key=hash_span(reinterpret_cast<const unsigned char*>(key_data.data()),key_data.size());
    fs::create_directories(cache);
    const auto entry=fs::absolute(cache)/key;
    const auto receipt=entry/"optimized.profile";
    if(fs::exists(receipt)){
        auto existing=read_optimized_plan(receipt);
        require(existing.package==(compact?package:entry/"compact")&&(!packed||existing.map==map),"optimized cache binding");
        std::cout<<"rct_optimize_ready=yes reused=yes profile="<<std::quoted(receipt.u8string())<<"\n";
        return receipt;
    }
    // One writer per identity. Publish the profile only when everything
    // exists. On interrupted preparation leave an unreferenced entry for
    // inspection, never overwrite a previously published cache.
    require(fs::create_directory(entry),"optimized cache preparation active or incomplete; inspect cache entry");
    const auto target=compact?package:entry/"compact";
    const auto target_map=packed?map:entry/"packed.rootsmap";
    if(!compact)prepare_compact(package,target,1);
    if(!packed)prepare_packed_map(target,map,target_map,weights);
    const auto temp=entry/"optimized.profile.tmp";
    {
        std::ofstream out(temp,std::ios::binary|std::ios::trunc);
        out<<"RCO1 "<<std::quoted(target.u8string())<<" "<<std::quoted(target_map.u8string())<<" "<<digest(target/"package.rct")<<"\n";
        out.close();require(bool(out),"optimized profile write");
    }
    (void)read_optimized_plan(temp);
    fs::rename(temp,receipt);
    std::cout<<"rct_optimize_ready=yes reused=no profile="<<std::quoted(receipt.u8string())<<"\n";
    return receipt;
}
// Storage-only ceiling probe, using the same unbuffered IOCP reader as
// production. No model allocation, SHA, CUDA, or decoding in the timer.
// Each window is read into bounded scratch; omissions are never consumed.
static void bench_map(const fs::path& path,unsigned window_mib,unsigned depth,unsigned chunk_kib){
    namespace ss=roots::memory::striped;
    using Reader=roots::memory::rootsmap_reader;
    std::ifstream manifest(path,std::ios::binary);
    std::string magic;require(bool(manifest>>magic),"benchmark map header");
    manifest.close();
    ss::layout layout;
    std::vector<unsigned char> mask;
    std::uint64_t block=0;
    if(magic=="ROOTS_PACKED_1"){
        auto p=ss::read_packed_map(path);layout=std::move(p.logical);mask=std::move(p.zeros);block=p.block;
    }else{
        require(magic=="ROOTS_STRIPE_1","benchmark map format");
        layout=ss::read_map(path);
    }
    const auto logical=layout.size;
    const auto window=std::uint64_t(window_mib)*ss::mib;
    require(window&&(!block||window%block==0),"benchmark window alignment");
    std::uint64_t stored=0;
    for(std::size_t i=0;i<layout.files.size();++i){
        const auto n=fs::file_size(layout.files[i]);stored+=n;
        std::cout<<"rootsmap_bench_lane=yes lane="<<i<<" bytes="<<n
            <<" path="<<std::quoted(layout.files[i].u8string())<<"\n";
    }
    Reader reader(std::move(layout),true,true,depth,std::size_t(chunk_kib)*1024,block,mask);
    ss::scratch buffer(std::min(window,logical));
    std::uint64_t windows=0;
    const auto start=Clock::now();
    for(std::uint64_t at=0;at<logical;){
        const auto n=std::min(window,logical-at);
        reader.read_at(at,buffer.data(),std::size_t(n),nullptr,nullptr,mask.empty()?nullptr:mask.data(),block,mask.size());
        at+=n;++windows;
    }
    const double elapsed=ms(start);
    require(reader.read_bytes()==stored,"benchmark stored byte coverage");
    std::cout<<"rootsmap_bench=yes format="<<magic<<" logical_bytes="<<logical
        <<" stored_bytes="<<stored<<" read_bytes="<<reader.read_bytes()<<" raw_read_bytes="<<reader.raw_bytes()
        <<" window_mib="<<window_mib<<" windows="<<windows<<" disk_workers="<<reader.worker_count()
        <<" queue_depth="<<depth<<" chunk_kib="<<chunk_kib<<" parallel_reads="<<reader.parallel_reads()
        <<" queue_requests="<<reader.queue_requests()<<" queue_peak_pending="<<reader.queue_pending()
        <<" queue_fallback_bytes="<<reader.queue_fallback_bytes()<<" elapsed_ms="<<elapsed
        <<" read_GBps="<<(elapsed>0?stored/elapsed/1e6:0)
        <<" logical_GBps="<<(elapsed>0?logical/elapsed/1e6:0)
        <<" integrity_checked=no cuda_upload=no physical_device_counters=no\n";
}
struct Options{
    fs::path package,optimized_profile,bundle_index;
    StartupOptions startup;
    unsigned threads=20,threads_batch=24;
    std::string prompt,selection="gpu@auto+elastic+workers";
    bool serve=false,formatted=false,log_content=false;unsigned port=18083;
    unsigned limit=128,ctx=512,seed=42,speed_repeat=1;
    bool limit_explicit=false,ctx_explicit=false;
    unsigned rax_live=0;
    bool cuda_streaming=false,workers=false,workers_explicit=false,native_wire=false;
    std::string rax_backend_filter="all";
    float temperature=0;
    bool interactive=false,smoke=false,chat=false,help=false,speed=false,speed_test=false,load_test=false,legacy_load=false,cold_qualify=false;
    unsigned min_cold_tps=25;
};
static unsigned number(const char* s,unsigned lo,unsigned hi){
    std::size_t pos=0;auto v=std::stoull(s,&pos);
    require(pos==std::strlen(s)&&v>=lo&&v<=hi,"invalid integer option");return unsigned(v);
}
// Port the worker launcher's storage discovery into the native plan reader.
static fs::path discover_plan_map(const nlohmann::json& config,const fs::path& package){
    std::vector<fs::path> choices;
    if(config.contains("source")&&config["source"].is_object()){
        auto source=fs::u8path(config["source"].value("path",std::string{}));
        if(!source.empty()){
            auto tuned=source;tuned+=L".tuned.rootsmap";choices.push_back(tuned);
            auto adjacent=source;adjacent.replace_extension(L".rootsmap");choices.push_back(adjacent);
            auto ordinary=source;ordinary+=L".rootsmap";choices.push_back(ordinary);
        }
    }
    if(config.contains("map")&&config["map"].is_object()){
        auto saved=fs::u8path(config["map"].value("path",std::string{}));
        if(!saved.empty())choices.push_back(saved);
    }
    auto base=package/"base.gguf";
    for(const auto& map:choices)if(matching_startup_map(base,map))return fs::absolute(map);
    return {};
}
static void append_array_defaults(std::vector<std::string>& args,const fs::path& map){
    const std::vector<std::string> flags={"--startup-route","rootsmap","--map",map.u8string(),
        "--startup-direct","1","--startup-overlap-slots","4","--overlap-native","1",
        "--prefix-route","2","--verify-workers","6","--audit-workers","8","--native-batch","16",
        "--audit-split","0","--shared-batch-workspace","1","--map-io-chunk-kib","32768",
        "--map-read-mib","192","--lookahead-mib","768","--map-queue-depth","8",
        "--map-parallel","1","--map-workers","1","--map-pipeline","1"};
    args.insert(args.end(),flags.begin(),flags.end());
}
static Options options(int argc,char** argv){
    // The local plan is data, not a command or executable path. Expand
    // only the qualified route's native storage options; explicit CLI
    // overrides are parsed last. No Python or external process.
    for(int i=1;i<argc;++i)if(std::string(argv[i])=="--plan"){
        require(i+1<argc,"missing --plan value");
        const auto plan_path=fs::absolute(fs::u8path(argv[i+1]));
        require(fs::file_size(plan_path)<=4ull*1024*1024,"model plan extent");
        std::ifstream in(plan_path,std::ios::binary);
        auto p=nlohmann::json::parse(in);const auto& c=p.at("config");
        require(c.at("schema")==1&&c.at("format")=="rct","native plan must be RCT schema 1");
        const auto package=fs::u8path(p.at("package").get<std::string>());
        require(package.is_absolute()&&digest(package/"package.rct")==p.at("package_sha256").get<std::string>(),"model plan package identity");
        unsigned chosen=0;
        for(const auto& candidate:p.at("candidates"))
            if(candidate.at("label")==p.at("route")&&!candidate.value("benchmark_only",false)&&
                candidate.at("args")==p.at("args")&&candidate.at("package")==p.at("package"))++chosen;
        require(chosen==1,"model plan route contract");
        // This loader validates package integrity itself, and RAX
        // admission re-audits the arithmetic. A new binary cannot
        // claim the prior measured speed qualification.
        auto gpu=c.at("device_uuid").get<std::string>();
        require(gpu.size()==40&&gpu.substr(0,4)=="GPU-"&&
            gpu.find_first_not_of("0123456789abcdefABCDEF-",4)==std::string::npos,"model plan GPU UUID");
        if(auto* current=std::getenv("CUDA_VISIBLE_DEVICES");current&&*current)
            require(gpu==current,"model plan conflicts with CUDA_VISIBLE_DEVICES");
        require(_putenv_s("CUDA_VISIBLE_DEVICES",gpu.c_str())==0,"model plan device selection");
        auto qualification=c.value("qualification",std::string("full"));
        for(const auto& candidate:p.at("candidates"))if(candidate.at("label")==p.at("route"))
            qualification=candidate.value("qualification",qualification);
        require(qualification=="quick"||qualification=="full","model plan qualification");
        require(_putenv_s("ROOTS_RCT_QUALIFICATION",qualification.c_str())==0,"model plan qualification policy");
        std::vector<std::string> args{argv[0],"--package",package.u8string(),
            "--gpu-layers",std::to_string(c.value("rct_layers",256)),
            "--ctx",std::to_string(c.at("context").get<unsigned>())};
        if(p.contains("bundle_index")){args.emplace_back("--bundle-index");args.push_back(p.at("bundle_index").get<std::string>());}
        const auto& flags=p.at("args");
        require(flags.is_array()&&flags.size()%2==0&&flags.size()<=128,"model plan flag extent");
        const std::set<std::string> allowed={"--startup-route","--startup-direct","--overlap-native",
            "--startup-overlap-slots","--progressive-first-wave","--progressive-first-hash",
            "--compact-zero-blocks","--packed-map","--prefix-route","--deferred-window-retire",
            "--map","--map-read-mib","--lookahead-mib","--verify-workers","--audit-workers",
            "--native-batch","--audit-split","--shared-batch-workspace","--map-parallel",
            "--map-workers","--map-pipeline","--map-queue-depth","--map-readers","--map-io-chunk-kib",
            "--upload-depth","--upload-chunk-mib","--threads","--threads-batch","--rax-live",
            "--rax-backend-filter","--cuda-streaming","--verify-base","--workers-auto"};
        bool server=false;for(int j=1;j<argc;++j)server|=std::string(argv[j])=="--serve"||std::string(argv[j])=="--serve-native"||std::string(argv[j])=="--cold-qualify";
        for(std::size_t j=0;j<flags.size();j+=2){
            auto flag=flags[j].get<std::string>(),value=flags[j+1].get<std::string>();
            require(allowed.count(flag)&&value.find('\0')==std::string::npos,"unsupported model plan option");
            // First-prompt streaming cannot be used in a resident HTTP
            // server; fail rather than silently change the qualified route.
            require(!server||flag!="--cuda-streaming"||value=="0","select a non-streaming RCT plan for server mode");
            args.push_back(std::move(flag));args.push_back(std::move(value));
        }
        // A reference arithmetic candidate does not imply single-file storage.
        // Keep explicit caller overrides, packed profiles and qualified map
        // options. For old reference plans, recover the existing tuned array.
        if(server){
            std::string explicit_route;fs::path explicit_map;
            for(int j=1;j<argc;++j){
                const std::string flag=argv[j];
                if((flag=="--startup-route"||flag=="--map")&&j+1<argc){
                    if(flag=="--startup-route")explicit_route=argv[j+1];
                    else explicit_map=fs::u8path(argv[j+1]);
                    ++j;
                }
            }
            bool saved_map=false;std::string saved_route;
            for(std::size_t j=0;j<flags.size();j+=2){
                saved_map|=flags[j]=="--map";
                if(flags[j]=="--startup-route")saved_route=flags[j+1].get<std::string>();
            }
            const auto policy=c.value("storage",std::string("auto"));
            const bool compact=fs::exists(package/"compact.zero-blocks");
            if((explicit_route.empty()||explicit_route=="auto"||explicit_route=="rootsmap")&&
                (!explicit_map.empty()||(policy!="mapped"&&(saved_route.empty()||saved_route=="auto"||saved_route=="rootsmap")))&&!saved_map&&!compact){
                auto map=explicit_map.empty()?discover_plan_map(c,package):fs::absolute(explicit_map);
                if(map.empty()){
                    auto profile=resolve_startup(package,StartupOptions{},false);
                    if(profile.route=="rootsmap"&&matching_startup_map(package/"base.gguf",profile.map))
                        map=fs::absolute(profile.map);
                }
                require(!map.empty(),"RCT server auto storage requires existing matching RootsMap; pass --map PATH or explicitly select --startup-route mapped");
                append_array_defaults(args,map);
                std::cerr<<"rct_native_plan_storage=yes route=rootsmap origin="<<(explicit_map.empty()?"discovered":"explicit")
                    <<" map="<<std::quoted(map.u8string())<<"\n";
            }
        }
        for(int j=1;j<argc;++j){
            if(j==i){++j;continue;}
            require(std::string(argv[j])!="--plan","multiple model plans");
            args.emplace_back(argv[j]);
        }
        std::vector<char*> av;for(auto& arg:args)av.push_back(arg.data());
        std::cerr<<"rct_native_plan=yes route="<<p.at("route").get<std::string>()
            <<" native_manifest_identity=yes previous_performance_not_assumed=yes\n";
        return options(int(av.size()),av.data());
    }
    Options o;o.package=fs::absolute(argv[0]).parent_path();
    for(int j=1;j<argc;++j)if(std::string(argv[j])=="--serve"||std::string(argv[j])=="--serve-native")o.startup.verify_base=false;
    for(int i=1;i<argc;++i){
        std::string a=argv[i];
        auto val=[&](){require(i+1<argc,"missing option value");return argv[++i];};
        if(a=="--package")o.package=fs::u8path(val());
        else if(a=="--bundle-index")o.bundle_index=fs::u8path(val());
        else if(a=="--serve")o.serve=true;
        else if(a=="--log-content")o.log_content=true;
        else if(a=="--port")o.port=number(val(),1024,65535);
        else if(a=="--selection")o.selection=val();
        else if(a=="--gpu-layers"){auto layers=number(val(),2,256);require(_putenv_s("ROOTS_RCT_GPU_LAYERS",std::to_string(layers).c_str())==0,"GPU placement");}
        else if(a=="--optimized-profile")o.optimized_profile=fs::u8path(val());
        else if(a=="--prompt")o.prompt=val();
        else if(a=="--tokens"){o.limit=number(val(),1,2048);o.limit_explicit=true;}
        else if(a=="--ctx"){o.ctx=number(val(),512,8192);o.ctx_explicit=true;}
        else if(a=="--seed")o.seed=number(val(),0,UINT32_MAX);
        else if(a=="--temperature"){
            std::string v=val();std::size_t n=0;o.temperature=std::stof(v,&n);
            require(n==v.size()&&std::isfinite(o.temperature)&&o.temperature>=0&&o.temperature<=2,"invalid temperature");
        }
        else if(a=="--chat"){o.chat=true;o.formatted=false;}
        else if(a=="--raw"){o.chat=false;o.formatted=false;}
        else if(a=="--formatted"){o.chat=false;o.formatted=true;}
        else if(a=="--interactive")o.interactive=true;
        else if(a=="--self-test")o.smoke=true;
        else if(a=="--speed")o.speed=true;
        else if(a=="--load-test"){o.load_test=true;o.speed=true;}
        else if(a=="--legacy-load")o.legacy_load=true;
        else if(a=="--startup-route")o.startup.route=val();
        else if(a=="--startup-direct")o.startup.direct=int(number(val(),0,1));
        else if(a=="--overlap-native")o.startup.overlap_native=int(number(val(),0,1));
        else if(a=="--startup-overlap-slots")o.startup.overlap_slots=int(number(val(),0,4));
        else if(a=="--progressive-first-wave")o.startup.progressive_first_wave=number(val(),0,1)!=0;
        else if(a=="--progressive-first-hash")o.startup.progressive_first_hash=number(val(),0,1)!=0;
        else if(a=="--compact-zero-blocks")o.startup.compact_zero_blocks=number(val(),0,1)!=0;
        else if(a=="--packed-map")o.startup.packed_map=number(val(),0,1)!=0;
        else if(a=="--prefix-route")o.startup.prefix_route=number(val(),0,2);
        else if(a=="--deferred-window-retire")o.startup.deferred_retire=number(val(),0,2);
        else if(a=="--map")o.startup.map=fs::u8path(val());
        else if(a=="--map-read-mib")o.startup.window_mib=number(val(),8,256);
        else if(a=="--lookahead-mib")o.startup.lookahead_mib=number(val(),8,2048);
        else if(a=="--verify-workers")o.startup.verify_workers=number(val(),1,8);
        else if(a=="--verify-base")o.startup.verify_base=number(val(),0,1)!=0;
        else if(a=="--audit-workers")o.startup.audit_workers=int(number(val(),0,8));
        else if(a=="--native-batch")o.startup.native_batch=int(number(val(),1,16));
        else if(a=="--audit-split")o.startup.audit_split=int(number(val(),0,1));
        else if(a=="--shared-batch-workspace")o.startup.shared_batch=int(number(val(),0,1));
        else if(a=="--map-parallel")o.startup.parallel=number(val(),0,1)!=0;
        else if(a=="--map-workers")o.startup.workers=number(val(),0,1)!=0;
        else if(a=="--map-pipeline")o.startup.pipeline=number(val(),0,1)!=0;
        else if(a=="--map-queue-depth")o.startup.map_depth=number(val(),1,32);
        else if(a=="--map-readers")o.startup.map_readers=number(val(),1,2);
        else if(a=="--map-io-chunk-kib")o.startup.map_chunk_kib=number(val(),4,65536);
        else if(a=="--upload-depth")o.startup.upload_depth=number(val(),1,32);
        else if(a=="--upload-chunk-mib")o.startup.upload_chunk_mib=number(val(),1,64);
        else if(a=="--threads")o.threads=number(val(),1,128);
        else if(a=="--threads-batch")o.threads_batch=number(val(),1,128);
        else if(a=="--speed-test"){o.speed=true;o.speed_test=true;}
        else if(a=="--cold-qualify"){o.speed=true;o.cold_qualify=true;}
        else if(a=="--min-cold-tps")o.min_cold_tps=number(val(),1,1000);
        else if(a=="--speed-repeat")o.speed_repeat=number(val(),1,20);
        else if(a=="--rax-live")o.rax_live=number(val(),0,4);
        else if(a=="--cuda-streaming")o.cuda_streaming=number(val(),0,1)!=0;
        else if(a=="--workers-auto"){o.workers=number(val(),0,1)!=0;o.workers_explicit=true;}
        else if(a=="--serve-native"){o.native_wire=true;o.speed=true;}
        else if(a=="--rax-backend-filter")o.rax_backend_filter=val();
        else if(a=="--help"||a=="-h")o.help=true;
        else throw std::invalid_argument("unknown executable option: "+a);
    }
    if(!o.optimized_profile.empty()){
        require(!o.legacy_load,"optimized profile incompatible with legacy load");
        auto plan=read_optimized_plan(o.optimized_profile);
        o.package=plan.package;
        // Profile owns the storage configuration. Prompt/context settings remain caller-owned.
        const bool verify_base=o.startup.verify_base;
        o.startup=StartupOptions{};o.startup.verify_base=verify_base;o.startup.route="rootsmap";o.startup.map=plan.map;
        o.startup.direct=1;o.startup.overlap_native=1;o.startup.overlap_slots=4;
        o.startup.compact_zero_blocks=true;o.startup.packed_map=true;o.startup.prefix_route=2;
        o.startup.verify_workers=6;o.startup.audit_workers=8;o.startup.native_batch=16;
        o.startup.audit_split=0;o.startup.shared_batch=1;o.startup.map_chunk_kib=32768;
        o.startup.validate();
    }
    require(!(o.smoke&&(!o.prompt.empty()||o.interactive||!o.chat))&&!(o.interactive&&!o.prompt.empty()),"conflicting prompt options");
    require(!(o.speed_test&&(o.smoke||o.interactive||o.load_test)),"conflicting speed test options");
    require(o.speed_repeat==1||o.speed_test,"speed repeat requires --speed-test");
    require(!o.rax_live||o.speed_test||(o.rax_live==4&&!o.smoke&&!o.load_test),
        "RAX isolated modes require --speed-test; backend mode 4 supports qualified generation");
    require(o.rax_backend_filter=="all"||o.rax_backend_filter=="attn"||o.rax_backend_filter=="ffn"||o.rax_backend_filter=="q4"||o.rax_backend_filter=="q5"||o.rax_backend_filter=="q6","RAX backend filter");
    require(o.rax_live==4||o.rax_backend_filter=="all","RAX backend filter requires mode 4");
    if(o.smoke){o.limit=64;o.temperature=0;o.ctx=512;o.speed=true;}
    if(o.speed_test){
        if(o.prompt.empty())o.prompt="Write a short C++ hello world.";
        if(!o.limit_explicit)o.limit=96;
        if(!o.ctx_explicit)o.ctx=1024;
        o.temperature=0;
    }
    require(o.selection=="gpu@auto+elastic+workers"||o.selection=="gpu@auto+workers+elastic"||o.selection=="gpu@auto+workers","RCT selection supports gpu@auto+elastic+workers");
    if(o.serve||o.native_wire){
        require(!(o.serve&&o.native_wire)&&o.prompt.empty()&&!o.interactive&&!o.smoke&&!o.speed_test&&!o.load_test&&!o.cuda_streaming,"server mode conflicts with console/test/streaming modes");
        o.speed=true;
        if(!o.workers_explicit)o.workers=true; // owner policy and DMA workers by default
    }
    if(o.cold_qualify){
        require(!o.serve&&!o.native_wire&&!o.speed_test&&!o.smoke&&!o.interactive&&!o.load_test&&!o.cuda_streaming&&o.prompt.empty(),"cold qualification mode conflicts");
        if(!o.workers_explicit)o.workers=true;
        require(o.limit>=16,"cold qualification requires at least 16 output tokens");o.temperature=0;
    }
    if(o.prompt.empty()&&!o.smoke&&!o.serve&&!o.native_wire&&!o.cold_qualify)o.interactive=true;
    require(!o.workers||!o.cuda_streaming,"dense worker paging and first-prompt streaming are distinct ingress modes");
    require(!o.cuda_streaming||o.startup.verify_base,"experimental streaming requires base verification");
    require(!o.cuda_streaming||(!o.interactive&&!o.smoke&&!o.load_test&&!o.legacy_load&&!o.rax_live&&!o.prompt.empty()),
        "CUDA streaming requires a known prompt, no isolated/RAX routes or legacy loader");
    return o;
}
static void help(){
    std::cout<<"roots-rct.exe [--package directory] [--prompt text | --interactive] [--tokens N]\n"
        <<"              [--plan model.plan.json] [--serve --port N | --serve-native] [--selection gpu@auto+elastic+workers --workers-auto 0|1 --gpu-layers N]\n"
        <<"              [--ctx N] [--temperature T] [--seed N] [--raw | --chat | --formatted]\n"
        <<"              [--speed] [--speed-test] [--speed-repeat 1..20] [--cold-qualify --min-cold-tps N] [--load-test] [--legacy-load] [--self-test] [--help]\n"
        <<"Speed test: one warmup, N timed independent greedy requests, optional --prompt/--tokens/--ctx. --rax-live 0|1|2|3|4 (off|isolated RAX|isolated stock control|grouped RAX|CUDA backend RAX; mode 4 also admits normal requests).\n"
        <<"              [--rax-backend-filter all|attn|ffn|q4|q5|q6] (mode 4)\n"
        <<"              [--cuda-streaming 0|1] (experimental direct authenticated RootsMap first prompt)\n"
        <<"              [--version] [--progressive-check]\n"
        <<"Defaults: package next to executable, model chat template, greedy sampling, 512-token context, 128 generated tokens.\n"
        <<"Interactive prompts are independent. Raw is the default; --chat explicitly applies the model template.\n"
        <<"Startup: --startup-route auto|mapped|prefetch|rootsmap --map FILE --map-read-mib N --lookahead-mib N\n"
        <<"         --map-parallel 0|1 --map-workers 0|1 --map-pipeline 0|1 --map-queue-depth N --map-io-chunk-kib N\n"
        <<"         --map-readers 1|2 (mode 4, independent per-reader IOCP queues)\n"
        <<"         --verify-workers N --audit-workers 0..8 --audit-split 0|1 --native-batch 1..16 --shared-batch-workspace 0|1 --upload-depth N --upload-chunk-mib N --threads N --threads-batch N\n"
        <<"         --verify-base 0|1 (server default 0, qualification default 1; archive checks retained)\n"
        <<"         --startup-direct 0|1 --overlap-native 0|1 --startup-overlap-slots 0|1|2|3|4\n"
        <<"         0=eager pin, 1=lazy pin/deferred retire, 2=ordered lazy pin/one early window, 3=ordered lazy pin/full early wave, 4=progressive authenticated blocks\n"
        <<"         --progressive-first-wave 0|1 (mode 4 only; register first-use slots before IO)\n"
        <<"         --progressive-first-hash 0|1 (mode 4 only; hash first-use IO, lazy pin, no early publication)\n"
        <<"         --compact-zero-blocks 0|1 (prepared RCZ1 package, mode 4 only) --packed-map 0|1\n"
        <<"         --prefix-route 0|1|2 (overlap|prefix-first|prefix-first with local payload reuse; mode 4, window >=64 MiB)\n"
        <<"         --deferred-window-retire 0|1|2 (existing|deferred|deferred + spare, mode 4)\n"
        <<"Prepare: roots-rct.exe prepare-map SOURCE.gguf OUTPUT.rootsmap DIRECTORY WEIGHT [DIRECTORY WEIGHT ...]\n"
        <<"         roots-rct.exe prepare-compact SOURCE_PACKAGE NEW_PACKAGE [BLOCK_MIB=source; 1|2|4|8]\n"
        <<"         roots-rct.exe prepare-packed-map COMPACT_PACKAGE ORIGINAL_MAP OUTPUT_MAP [LANE_WEIGHT ...]\n"
        <<"         roots-rct.exe optimize-package PACKAGE CACHE MAP_OR_AUTO [LANE_WEIGHT ...]\n"
        <<"         roots-rct.exe --optimized-profile PROFILE [--prompt TEXT | --interactive | --speed-test]\n";
}
static std::vector<Token> prompt_tokens(llama_model* model,const std::string& prompt,bool chat,bool formatted=false){
    require(!prompt.empty()&&prompt.size()<=65536,"prompt byte extent");
    std::string text=chat?roots::rct::chat::render(model,prompt):prompt;
    if(chat)std::cerr<<"rct_exec_prompt_template=yes renderer=pinned_jinja thinking=no rendered_bytes="<<text.size()<<"\n";
    auto* v=llama_model_get_vocab(model);std::vector<Token> out(text.size()+64);
    int n=llama_tokenize(v,text.data(),int(text.size()),out.data(),int(out.size()),!chat&&!formatted,chat||formatted);
    if(n<0){require(n>=-262144,"prompt token count");out.resize(-n);n=llama_tokenize(v,text.data(),int(text.size()),out.data(),int(out.size()),!chat&&!formatted,chat||formatted);}
    require(n>0,"prompt tokenization");out.resize(n);
    // Match the retained GGUF RAX host: formatted/chat input may already
    // contain a BOS from Jinja, but a model requiring BOS must receive one.
    if((chat||formatted)&&llama_vocab_get_add_bos(v)&&out.front()!=llama_vocab_bos(v)){
        const auto bos=llama_vocab_bos(v);
        require(bos>=0&&bos<llama_vocab_n_tokens(v),"required BOS token");
        out.insert(out.begin(),bos);
    }
    return out;
}
extern "C" void roots_rct_batch_counters(std::uint64_t*,std::uint64_t*);
struct Generator{
    Package& p;
    roots_rct_omit_state state;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<DensePager> pager;
    DensePager::binding_guard pager_binding{pager};
    std::unique_ptr<Whole> native;
    std::unique_ptr<RaxLive> rax_live;
    std::unique_ptr<GeneralMemo> memo;
    std::unique_ptr<llama_context,decltype(&llama_free)> resident_ctx{nullptr,llama_free};
    unsigned resident_context_size=0;
    std::unique_ptr<StreamingIngress> streaming;
    std::vector<Token> last_tokens;
    std::string last_text;
    bool last_eog=false;
    double last_tps=0,last_wall_tps=0,last_prefill_ms=0,last_ttft_ms=0;
    unsigned last_decoded=0,last_prompt_tokens=0,last_generated=0,last_reused=0;
    std::uint64_t logical_bytes=0,compression_source_bytes=0,compression_device_bytes=0,compression_scratch_bytes=0,compression_lut_tables=0,compression_lut_shared=0,compression_lut_saved_bytes=0,compression_dma_bytes=0,compression_dma_calls=0;
    // The llama loader normally visits one allocation context at a time.
    // For elastic RCT, CPU backing and GPU destinations interleave in the
    // GGUF, so that traversal rereads/evicts the same RootsMap windows.
    // Reuse the existing deferred destination contract, but complete all
    // payloads synchronously in global physical file order before decoding.
    void load_sorted_destinations(){
        auto& tensors=state.deferred;
        require(p.ahead&&!tensors.empty(),"sorted RootsMap destinations");
        // Sort window-sized fragments, not whole tensors: tied embedding
        // destinations may overlap several windows. Visit each window once
        // and scatter its payload to every consumer before retirement.
        struct Fragment{ggml_tensor* tensor;std::uint64_t offset,bytes,dst;};
        const auto window=std::uint64_t(p.startup.window_mib)*1024*1024;
        std::vector<Fragment> fragments;
        for(const auto& t:tensors){
            require(t.tensor&&t.tensor->buffer&&t.tensor->data&&t.bytes==ggml_nbytes(t.tensor)&&
                t.offset<=p.file_bytes&&t.bytes<=p.file_bytes-t.offset,"sorted destination extent");
            for(std::uint64_t dst=0;dst<t.bytes;){
                const auto at=t.offset+dst,n=std::min(t.bytes-dst,window-at%window);
                fragments.push_back({t.tensor,at,n,dst});dst+=n;
            }
        }
        std::stable_sort(fragments.begin(),fragments.end(),[](const auto& a,const auto& b){return a.offset<b.offset;});
        std::vector<roots_rct_load_range> ranges;ranges.reserve(fragments.size());
        for(const auto& t:fragments)ranges.push_back({t.offset,t.bytes});
        auto dev=ggml_backend_dev_by_name("CUDA0");require(dev,"sorted ingress CUDA0");
        auto deleter=[](ggml_backend_t b){if(b){ggml_backend_synchronize(b);ggml_backend_free(b);}};
        std::unique_ptr<ggml_backend,decltype(deleter)> backend(ggml_backend_dev_init(dev,nullptr),deleter);
        require(bool(backend),"sorted ingress transfer backend");
        const auto begin=Clock::now();
        p.ahead->prepare(ranges.data(),ranges.size());
        std::uint64_t host_bytes=0,gpu_bytes=0;
        for(const auto& t:fragments){
            if(ggml_backend_buffer_is_host(t.tensor->buffer)){
                p.ahead->read(static_cast<unsigned char*>(t.tensor->data)+std::size_t(t.dst),t.offset,std::size_t(t.bytes));host_bytes+=t.bytes;
            }else{
                require(ggml_backend_buffer_get_type(t.tensor->buffer)==ggml_backend_dev_buffer_type(dev),
                    "sorted ingress unsupported GPU destination");
                p.ahead->upload_slice(backend.get(),t.tensor,t.offset,std::size_t(t.bytes),std::size_t(t.dst));gpu_bytes+=t.bytes;
            }
            state.verified_read_bytes+=t.bytes;++state.verified_read_calls;
        }
        ggml_backend_synchronize(backend.get());
        p.ahead->finish();
        state.direct_upload_bytes+=gpu_bytes;
        std::cerr<<"rct_sorted_ingress=yes order=global_file_offset tensors="<<tensors.size()
            <<" fragments="<<fragments.size()<<" host_bytes="<<host_bytes<<" gpu_bytes="<<gpu_bytes<<" elapsed_ms="<<ms(begin)
            <<" base_hash_enabled="<<(p.startup.verify_base?"yes":"no")<<"\n";
        tensors.clear();state.defer_weights=false;
    }
    explicit Generator(Package& pkg,bool stream=false,bool workers=false):p(pkg){
        require(!stream||(p.ahead&&p.startup.route=="rootsmap"&&p.startup.direct==1&&p.startup.overlap_slots==4),
            "CUDA streaming requires authenticated direct RootsMap mode 4");
        const bool sorted_ingress=!stream&&p.ahead&&p.startup.route=="rootsmap"&&p.startup.direct==1&&!p.startup.verify_base;
        state.defer_weights=stream||sorted_ingress;
        require(_putenv_s("ROOTS_RCT_MATRIX_MODE",p.mode.c_str())==0,"package runtime selection");
        require(_putenv_s("ROOTS_RCT_BATCH_TOKENS",std::to_string(p.startup.native_batch).c_str())==0,"native batch selection");
        require(_putenv_s("ROOTS_RCT_SHARED_BATCH",std::to_string(p.startup.shared_batch).c_str())==0,"shared native workspace selection");
        for(auto& s:p.list)state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
        auto start=Clock::now();auto before=free_gpu();
        const bool mapped=bool(p.verified_base);
        if(mapped){state.verified_base=p.verified_base->data;state.verified_bytes=p.verified_base->bytes;}
        if(p.ahead){state.verified_user=p.ahead.get();state.verified_read=VerifiedAhead::read_callback;state.prepare_ranges=VerifiedAhead::plan_callback;
            if(p.startup.direct)state.upload_direct=VerifiedAhead::upload_callback;}
        state.upload_depth=p.ahead?p.startup.upload_depth:8;
        state.upload_bytes=std::uint64_t(p.ahead?p.startup.upload_chunk_mib:8)*1024*1024;
        struct PreparedNative {
            std::unique_ptr<Whole> native;
            Clock::time_point begin,end;
        };
        std::future<PreparedNative> native_work;
        if(p.prepared_archives.valid()&&p.startup.overlap_native&&(!workers||p.startup.route!="mapped")){
            native_work=std::async(std::launch::async,[this]{
                auto prepared=p.prepared_archives.get();auto t=Clock::now();
                auto native=std::make_unique<Whole>(p.list,p.weights,&prepared);
                native->configure_audit(unsigned(p.startup.audit_workers),p.startup.audit_split!=0);
                return PreparedNative{std::move(native),t,Clock::now()};
            });
        }
        const auto base_begin=Clock::now();
        {
            auto prev=roots_rct_omit_set(&state);
            struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
            std::vector<std::string> catalog;
            if(workers){
                // Capability detection occurs before allocating or mutating
                // a model. Unsupported architectures retain the verified
                // fixed placement path rather than guessing a page layout.
                try{catalog=dense_page_catalog(p.base,state);}
                catch(const std::exception& e){std::cerr<<"rct_worker_fallback=yes reason="<<e.what()<<"\n";}
            }
            if(!catalog.empty()){
                const auto budget=worker_budget(free_gpu(),0,1024ull*1024*1024);
                require(budget>0,"RCT worker initial VRAM headroom");
                pager=std::make_unique<DensePager>("weights",0,0,budget,false,catalog,"next-use",
                    false,true,true,0,false,0,true,false,std::shared_ptr<roots::llama_adapter::live_global_pool>{},
                    "generic",false,true,false,"block",true,false,false,false,false);
                pager->enable_rct_catalog();model=open_worker_model(p.base,*pager);
            }else{
                if(workers)require(roots::rax2::policy::runtime_limits(roots::rax2::policy::local_limits(),roots::rax2::policy::rule_path()).cap==UINT64_MAX,
                    "fixed RCT fallback cannot honor finite pool cap");
                auto path=p.base.string();model=open_model(path.c_str());
            }
        }
        if(sorted_ingress)load_sorted_destinations();
        const auto base_end=Clock::now();
        require(state.allocations==p.list.size()&&state.skipped==p.list.size()&&state.omitted_bytes==p.omitted&&state.skipped_bytes==p.omitted,
            "package original allocation omission");
        if(mapped&&!stream)require(state.verified_read_bytes>0&&state.verified_read_calls>0,"verified mapping not consumed");
        const auto finish_begin=Clock::now();
        if(p.ahead&&!stream&&!sorted_ingress)p.ahead->finish();
        const auto finish_end=Clock::now();
        if(!stream)p.ahead.reset();
        const auto release_end=Clock::now();
        if(!stream){
            state.verified_read=nullptr;state.prepare_ranges=nullptr;state.verified_user=nullptr;state.upload_direct=nullptr;
            state.verified_base=nullptr;state.verified_bytes=0;p.verified_base.reset();
        }
        const auto native_join_begin=Clock::now();
        if(native_work.valid()){
            auto prepared=native_work.get();
            const auto lo=std::max(prepared.begin,base_begin),hi=std::min(prepared.end,base_end);
            const auto overlap=hi>lo?std::chrono::duration<double,std::milli>(hi-lo).count():0.0;
            std::cerr<<"rct_startup_archive_prepare=yes matrices="<<p.list.size()<<" complete_integrity=yes\n";
            std::cerr<<"rct_startup_native_prepare=yes mode=overlapped matrices="<<p.list.size()
                <<" elapsed_ms="<<std::chrono::duration<double,std::milli>(prepared.end-prepared.begin).count()
                <<" actual_base_overlap_ms="<<overlap<<"\n";
            native=std::move(prepared.native);
        }
        else if(p.prepared_archives.valid()){
            auto prepared=p.prepared_archives.get();native=std::make_unique<Whole>(p.list,p.weights,&prepared);
            std::cerr<<"rct_startup_archive_prepare=yes matrices="<<p.list.size()<<" complete_integrity=yes\n";
        }else native=std::make_unique<Whole>(p.list,p.weights);
        if(p.startup.audit_workers&&!native->parallel_audit)native->configure_audit(unsigned(p.startup.audit_workers),p.startup.audit_split!=0);
        if(pager){
            pager->resize_rct_budget(worker_budget(free_gpu(),0,1024ull*1024*1024));
            pager->bind(model.get(),256);
            std::cerr<<"rct_worker_ready=yes catalog_bytes="<<pager->catalog_bytes()<<" budget_bytes="<<pager->budget()
                <<" mapped_alias_bytes="<<pager->rct_mapped_alias_bytes()<<" logical_gpu_layers=all archive_matrices="<<p.list.size()<<" policy=shared_rax_owner next_use=yes dma_prefetch=yes remote_mesh=no\n";
        }
        const auto native_join_end=Clock::now();
        std::cerr<<"rct_startup_phases=yes base_open_ms="<<std::chrono::duration<double,std::milli>(base_end-base_begin).count()
            <<" verification_drain_ms="<<std::chrono::duration<double,std::milli>(finish_end-finish_begin).count()
            <<" staging_release_ms="<<std::chrono::duration<double,std::milli>(release_end-finish_end).count()
            <<" mapping_release_ms="<<std::chrono::duration<double,std::milli>(native_join_begin-release_end).count()
            <<" native_join_ms="<<std::chrono::duration<double,std::milli>(native_join_end-native_join_begin).count()<<"\n";
        auto after=free_gpu();
        std::uint64_t packed_bytes=0,native_scratch=0;
        for(const auto& entry:native->entries){
            const auto m=entry.gpu->metrics();
            packed_bytes+=m.weight_bytes;native_scratch+=m.scratch_bytes;
            compression_dma_bytes+=m.packed_dma_bytes;compression_dma_calls+=m.packed_dma_calls;
            compression_lut_tables+=m.lut_tables;compression_lut_shared+=m.lut_shared_tables;compression_lut_saved_bytes+=m.lut_saved_bytes;
        }
        // cudaMemGetInfo is device-wide; other clients may allocate or free
        // during loading. Native metrics are independent of that delta.
        std::cerr<<"rct_device_memory=yes cuda_device=0 device_free_before="<<before
            <<" device_free_after="<<after<<" native_packed_bytes="<<packed_bytes
            <<" native_scratch_bytes="<<native_scratch
            <<" shared_batch_enabled="<<p.startup.shared_batch<<" shared_batch_bytes="<<ra::batch_workspace_bytes(native->shared_batch_workspace)
            <<" process_owned_delta_measured=no\n";
        auto base_bytes=llama_model_size(model.get());require(base_bytes>=p.omitted,"package logical weight accounting");
        logical_bytes=base_bytes-p.omitted+p.archive_bytes;
        compression_source_bytes=base_bytes;compression_device_bytes=packed_bytes;compression_scratch_bytes=native_scratch;
        // Distinguish encoded weight coverage from the size reduction of
        // the entire hybrid model. A small, fast encoded subset cannot
        // justify claiming the whole model is compressed.
        const double coverage=base_bytes?100.0*double(p.omitted)/double(base_bytes):0.0;
        const double savings=base_bytes?100.0*(1.0-double(logical_bytes)/double(base_bytes)):0.0;
        std::cerr<<"rct_compression_coverage=yes matrices="<<p.list.size()
            <<" original_weight_bytes="<<base_bytes<<" encoded_original_bytes="<<p.omitted
            <<" remaining_stock_bytes="<<base_bytes-p.omitted<<" archive_bytes="<<p.archive_bytes
            <<" device_packed_bytes="<<packed_bytes<<" native_scratch_bytes="<<native_scratch
            <<" packed_dma_bytes="<<compression_dma_bytes<<" packed_dma_calls="<<compression_dma_calls
            <<" unique_lut_tables="<<compression_lut_tables<<" shared_lut_tables="<<compression_lut_shared<<" lut_saved_single_token_bytes="<<compression_lut_saved_bytes
            <<" logical_hybrid_bytes="<<logical_bytes<<" coverage_pct="<<coverage
            <<" total_savings_pct="<<savings
            <<" subset_ratio="<<(p.archive_bytes?double(p.omitted)/double(p.archive_bytes):0.0)
            <<" physical_vram_measured=no"<<std::endl;
        const double load_ms=ms(start);
        if(stream){
            streaming=std::make_unique<StreamingIngress>(*p.ahead,state.deferred);
            std::cerr<<"rct_exec_allocated=yes mode="<<p.mode<<" tensors="<<streaming->tensor_count()
                <<" allocation_and_native_prepare_ms="<<load_ms<<" logical_weight_bytes="<<logical_bytes
                <<" ordinary_weights_pending=yes complete_integrity=pending\n";
            return;
        }
        std::cerr<<"rct_exec_ready=yes mode="<<p.mode<<" matrices="<<p.list.size()<<" logical_weight_bytes="<<logical_bytes
            <<" skipped_original_reads="<<state.skipped_bytes<<" model_vram_delta="<<std::int64_t(before)-std::int64_t(after)
            <<" vram_delta_scope=device_wide"
            <<" verified_reused_bytes="<<(p.startup.verify_base?state.verified_read_bytes:0)<<" verified_read_calls="<<(p.startup.verify_base?state.verified_read_calls:0)
            <<" loaded_reused_bytes="<<state.verified_read_bytes<<" base_hash_enabled="<<(p.startup.verify_base?"yes":"no")
            <<" direct_window_upload_bytes="<<state.direct_upload_bytes
            <<" gpu_pinned_upload_mib="<<(state.direct_upload_bytes?0:mapped?state.upload_bytes/(1024*1024):1)<<" upload_depth="<<(mapped?state.upload_depth:4)<<" load_ms="<<load_ms<<" logical_load_GBps="<<(load_ms>0?logical_bytes/load_ms/1e6:0)
            <<" target_logical_GBps=12 target_met="<<(load_ms>0&&logical_bytes/load_ms/1e6>=12?"yes":"no")
            <<" physical_io_measured=no original_q8_required=no\n";
    }
    unsigned generate(const Options& opt,const std::string& prompt,bool emit=true,
                      const std::function<void(const float*,unsigned)>& observe={},
                      const std::function<void(std::string_view)>& on_piece={}){
        require(opt.ctx<=unsigned(llama_model_n_ctx_train(model.get())),"requested context exceeds model training context");
        auto input=prompt_tokens(model.get(),prompt,opt.chat,opt.formatted);last_prompt_tokens=unsigned(input.size());
        require(input.size()+opt.limit<=opt.ctx,"prompt and requested generation exceed context");
        if(memo&&memo->growth_due()){
            // Captured graphs retain the mapped memo device pointers.
            // Growth is exclusively between requests, never during decode.
            if(resident_ctx){llama_synchronize(resident_ctx.get());resident_ctx.reset();resident_context_size=0;}
            if(rax_live)rax_live->reset_backend_stream();
            memo->grow();
        }
        auto cp=llama_context_default_params();cp.n_ctx=opt.ctx;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=opt.threads;cp.n_threads_batch=opt.threads_batch;
        const auto context_start=Clock::now();
        const auto request_start=context_start;
        // Install the independent dependency gate before context creation;
        // only the first prompt can stream. On exceptions the hook is
        // restored before the model and its allocations are destroyed.
        struct StreamScope {
            roots_stream_graph_hook* previous=nullptr;bool active=false;
            void close(){if(active){roots_stream_graph_set(previous);active=false;}}
            ~StreamScope(){close();}
        } stream_scope;
        if(streaming){
            stream_scope.previous=roots_stream_graph_set(&streaming->hook);stream_scope.active=true;
            streaming->start();
        }
        const bool reused=opt.speed&&resident_ctx&&resident_context_size==opt.ctx;
        std::unique_ptr<llama_context,decltype(&llama_free)> local_ctx(nullptr,llama_free);
        llama_context* ctx=nullptr;
        if(opt.speed){
            if(!reused){resident_ctx.reset();resident_ctx.reset(llama_init_from_model(model.get(),cp));resident_context_size=opt.ctx;}
            ctx=resident_ctx.get();
        }else{local_ctx.reset(llama_init_from_model(model.get(),cp));ctx=local_ctx.get();}
        require(ctx,"generation context");
        // Each request remains independent: retire previous GPU work and
        // clear logical KV state while retaining context allocations.
        if(reused){llama_synchronize(ctx);auto mem=llama_get_memory(ctx);require(mem,"generation decoder memory");llama_memory_clear(mem,false);}
        if(pager){llama_synchronize(ctx);auto cap=worker_budget(free_gpu(),pager->backing(),512ull*1024*1024);
            pager->resize_rct_budget(cap);pager->reset_counts();
            std::cerr<<"rct_worker_budget=yes cap_bytes="<<cap<<" resident_bytes="<<pager->backing()<<" catalog_bytes="<<pager->catalog_bytes()<<"\n";}
        std::cerr<<"rct_exec_context=yes reused="<<(reused?"yes":"no")<<" context_ms="<<ms(context_start)<<"\n";
        last_tokens.clear();last_text.clear();last_eog=false;last_tps=0;last_wall_tps=0;last_decoded=0;
        auto* v=llama_model_get_vocab(model.get());unsigned nv=llama_vocab_n_tokens(v);
        require(nv>0&&nv<1000000,"generation vocabulary");
        auto turn_stops=roots::rct::chat::turn_stops(model.get(),opt.chat||opt.formatted);
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
        require(bool(sampler),"sampler init");
        if(opt.temperature==0)llama_sampler_chain_add(sampler.get(),llama_sampler_init_greedy());
        else{
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_k(40));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_top_p(.95f,1));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_temp(opt.temperature));
            llama_sampler_chain_add(sampler.get(),llama_sampler_init_dist(opt.seed));
        }
        if(memo&&!streaming&&memo->kv_pending()&&input.size()>128){
            std::cerr<<"rct_prompt_memo_qualification=begin actual_prefix_tokens=128"<<std::endl;
            memo->qualify_kv(ctx,input,nv,[&](std::vector<Token>& batch){
                if(pager)worker_decode(*native,*pager,ctx,batch,rax_live.get());else native->decode(ctx,batch);
            });
            if(pager)pager->reset_counts();
        }
        const auto begin_requests=native->requests;
        const auto group_begin=native->grouped_windows,group_projection_begin=native->grouped_projections,
            group_saved_begin=native->grouped_saved_pairs,group_shared_begin=native->grouped_shared_tables;
        std::uint64_t launch_begin=0,token_begin=0;roots_rct_batch_counters(&launch_begin,&token_begin);
        unsigned batches=0;
        auto decode=[&](std::vector<Token>& batch){
            auto before=native->requests;
            if(pager)worker_decode(*native,*pager,ctx,batch,rax_live.get());else native->decode(ctx,batch);
            ++batches;
            require(native->requests-before==p.list.size(),"generation compressed projection coverage");
            if(native->audit){
                for(auto& e:native->entries)require(e.seen==e.s.ops,"generation native audit coverage");
                native->audit=false;
                std::cerr<<"rct_exec_native_audit=yes relative_l2="<<native->max_rel<<" audit_host_bytes="<<native->audit_bytes
                    <<" audit_workers="<<p.startup.audit_workers;
                if(native->parallel_audit)std::cerr<<" captured="<<native->parallel_audit->captured()<<" retired="<<native->parallel_audit->retired()
                    <<" cpu_ms_sum="<<native->parallel_audit->cpu_ms()<<" final_join_ms="<<native->parallel_audit->join_ms()
                    <<" audit_band_jobs="<<native->parallel_audit->band_jobs();
                std::cerr<<"\n";
            }
        };
        auto start=Clock::now();
        last_reused=memo&&!streaming?unsigned(memo->restore_prompt(ctx,input)):0;
        for(std::size_t i=last_reused;i<input.size();i+=128){
            auto n=std::min<std::size_t>(128,input.size()-i);
            std::vector<Token> batch(input.begin()+i,input.begin()+i+n);decode(batch);
            if(memo&&!streaming&&i+n<input.size()&&input.size()-i-n<=128)
                memo->capture_prompt(ctx,input,i+n);
        }
        if(streaming){
            // Do not expose a token until every original and archive range
            // has passed its native integrity contract. The real prefill
            // graph above ran on the same context and produced the live KV.
            stream_scope.close();
            streaming->finish();
            state.direct_upload_bytes=streaming->uploaded();
            state.verified_read_bytes=streaming->uploaded()+streaming->host_bytes();
            state.verified_read_calls=streaming->tensor_count();
            streaming.reset();
            p.ahead.reset();
            state.verified_read=nullptr;state.prepare_ranges=nullptr;state.verified_user=nullptr;state.upload_direct=nullptr;
            state.verified_base=nullptr;state.verified_bytes=0;p.verified_base.reset();
        }
        double prefill=ms(start),decode_ms=0,ttft_ms=0;
        std::uint64_t launch_end=0,token_end=0;roots_rct_batch_counters(&launch_end,&token_end);
        std::cerr<<"rct_native_prefill=yes batch_cap="<<p.startup.native_batch<<" dispatch_pairs="<<launch_end-launch_begin
            <<" projection_tokens="<<token_end-token_begin<<" avoided_launch_pairs="<<(token_end-token_begin)-(launch_end-launch_begin)<<"\n";
        const auto generation_start=Clock::now();
        unsigned generated=0,decoded=0;
        bool eog=false;
        std::size_t text_bytes=0;
        for(unsigned j=0;j<opt.limit;++j){
            auto* logits=llama_get_logits_ith(ctx,-1);require(logits,"generation logits");
            for(unsigned k=0;k<nv;++k)require(std::isfinite(logits[k]),"generation nonfinite logits");
            if(observe)observe(logits,nv);
            Token id=llama_sampler_sample(sampler.get(),ctx,-1);
            require(id>=0&&unsigned(id)<nv,"generation token ID");
            last_tokens.push_back(id);
            if(roots::rct::chat::stop(v,id,turn_stops)){eog=true;break;}
            std::vector<char> b(256);int n=llama_token_to_piece(v,id,b.data(),int(b.size()),0,false);
            if(n<0){require(n>=-65536,"token piece extent");b.resize(-n);n=llama_token_to_piece(v,id,b.data(),int(b.size()),0,false);}
            require(n>=0&&std::size_t(n)<=b.size(),"token piece conversion");
            if(n){if(!text_bytes)ttft_ms=ms(request_start);if(emit){std::cout.write(b.data(),n);std::cout.flush();}text_bytes+=n;last_text.append(b.data(),n);if(on_piece)on_piece(std::string_view(b.data(),n));}
            ++generated;
            if(j+1<opt.limit){std::vector<Token> one{id};start=Clock::now();decode(one);decode_ms+=ms(start);++decoded;}
        }
        if(emit){std::cout<<'\n';std::cout.flush();}
        require(native->requests-begin_requests==std::uint64_t(batches)*p.list.size(),"generation final coverage");
        const double wall=ms(generation_start);
        last_tps=decode_ms>0?decoded*1000/decode_ms:0;
        last_wall_tps=wall>0?generated*1000/wall:0;last_decoded=decoded;last_eog=eog;
        last_prefill_ms=prefill;last_ttft_ms=ttft_ms;last_prompt_tokens=unsigned(input.size());last_generated=generated;
        if(memo)try{llama_synchronize(ctx);memo->note_request();memo->flush();}catch(const std::exception& e){std::cerr<<"rct_memo_flush_deferred="<<e.what()<<"\n";}
        std::cerr<<"rct_exec_generation=yes prompt_tokens="<<input.size()<<" generated_tokens="<<generated
            <<" text_bytes="<<text_bytes<<" eog="<<(eog?"yes":"no")<<" prefill_ms="<<prefill
            <<" request_ttft_ms="<<ttft_ms<<" decode_tps="<<last_tps<<" generation_wall_tps="<<last_wall_tps
            <<" native_matmuls="<<native->requests-begin_requests<<" native_host_activation_bytes_after_audit=0"
            <<" token_sha256="<<hash_span(reinterpret_cast<const unsigned char*>(last_tokens.data()),last_tokens.size()*sizeof(Token))<<"\n";
        std::cerr<<"rct_projection_groups=yes enabled="<<(native->group_enabled?"yes":"no")
            <<" windows="<<native->grouped_windows-group_begin
            <<" projections="<<native->grouped_projections-group_projection_begin
            <<" avoided_launch_pairs="<<native->grouped_saved_pairs-group_saved_begin
            <<" shared_lut_table_uses="<<native->grouped_shared_tables-group_shared_begin
            <<" cached_plans="<<native->projection_groups.size()<<"\n";
        if(pager&&!opt.serve)pager->report("rct-workers",0);
        if(opt.smoke)require(generated>0&&text_bytes>0,"executable produced no text");
        return generated;
    }
};

// Admission is per loaded model/context, not a stale pointer-based cache.
// A short independent greedy reference, shadow audit, and fresh CUDA
// backend context precede any user-visible tokens. Retain admitted kernels
// for subsequent requests; unsupported tensors remain stock.
static void admit_rax(Generator& run,Options& opt,const std::string& prompt){
    if(opt.rax_live!=4||run.rax_live)return;
    auto start=Clock::now();
    // Shadow kernels leave stock outputs authoritative. That pass already
    // supplies the reference tokens; a separate full stock pass is redundant.
    // Do not render the user's chat template (potentially hundreds of system
    // tokens) for a local kernel qualification.
    (void)prompt;
    const std::string probe="The capital of France is";
    auto check=opt;check.speed=true;check.temperature=0;check.limit=4;
    check.chat=false;check.formatted=false;
    std::cerr<<"rax_request_admission=yes phase=shadow_stock_reference tokens="<<check.limit<<" raw_probe=yes\n";
    run.rax_live=std::make_unique<RaxLive>(*run.native,4,opt.rax_backend_filter);
    run.generate(check,probe,false);auto reference=run.last_tokens;
    auto fallback=[&](const char* reason){
        // Only a completed, retired qualification may fall back. Native
        // decode/ownership exceptions still propagate, never swallowed.
        if(run.resident_ctx)llama_synchronize(run.resident_ctx.get());
        run.resident_ctx.reset();run.resident_context_size=0;
        run.rax_live.reset();opt.rax_live=0;opt.rax_backend_filter="all";
        std::cerr<<"rax_request_fallback=yes route=rct_stock reason="<<reason<<"\n";
    };
    if(!run.rax_live->has_audit()){fallback("no_eligible_stock_projection_rct_lookup_active");return;}
    run.rax_live->finish_audit(!opt.serve);
    llama_synchronize(run.resident_ctx.get());
    run.resident_ctx.reset();run.resident_context_size=0;
    run.rax_live->activate_backend();
    // Share the stock GLU oracle with the retained raw GGUF owner.
    // Only run the extra admission pass when fused GLU is explicitly
    // requested. Retire captured graphs before changing the route.
    const auto fresh_context=[&]{
        llama_synchronize(run.resident_ctx.get());
        run.resident_ctx.reset();run.resident_context_size=0;
        run.rax_live->reset_backend_stream();
    };
    if(run.rax_live->backend_glu_enabled()){
        run.rax_live->set_backend_glu_audit(true);
        run.generate(check,probe,false);
        const bool parity=reference==run.last_tokens;
        const auto qualified=run.rax_live->backend_glu_qualified();
        std::cerr<<"rax_rct_glu_stock_summary=yes qualified_pairs="<<qualified
            <<" rejected_pairs="<<run.rax_live->backend_glu_rejected()
            <<" stock_token_parity="<<(parity?"yes":"no")<<"\n";
        fresh_context();
        run.rax_live->set_backend_glu_audit(false);
        if(!parity){fallback("glu_shadow_token_parity");return;}
        if(!qualified){
            run.rax_live->disable_backend_glu();
            std::cerr<<"rax_rct_glu_fallback=yes route=native_pairs reason=no_qualified_groups\n";
        }
        run.rax_live->reset_backend_coverage();
    }
    run.generate(check,probe,false);
    if(run.rax_live->backend_glu_enabled()&&
       (reference!=run.last_tokens||!run.rax_live->backend_glu_groups())){
        const bool parity=reference==run.last_tokens;
        fresh_context();run.rax_live->disable_backend_glu();
        run.rax_live->reset_backend_coverage();
        std::cerr<<"rax_rct_glu_fallback=yes route=native_pairs reason="
            <<(parity?"no_group_submissions":"group_token_parity")<<"\n";
        run.generate(check,probe,false);
    }
    if(reference!=run.last_tokens){fallback("backend_token_parity");return;}
    if(!run.rax_live->launches()){fallback("no_native_submissions");return;}
    opt.speed=true;
    std::cerr<<"rax_request_admitted=yes token_parity=yes host_submissions="<<run.rax_live->launches()
        <<" admission_ms="<<ms(start)<<" scope=per_loaded_model prefill_stock=yes rct_archives_native=yes\n";
}

// Same retained C++ executor; HTTP is only a transport. No Python child.
using Json=nlohmann::json;
static void enable_general_memo(Generator& run,const Options& o){
    if(run.memo)return;
    auto budget=256ull*1024*1024;
    if(const auto* v=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB"))
        budget=roots::rax2::policy::parse_memo_mib(v);
    std::uint64_t kv_budget=1024ull*1024*1024;
    if(const auto* v=std::getenv("ROOTS_RAX_PROMPT_MEMO_MIB"))kv_budget=roots::rax2::policy::parse_memo_mib(v);
    if((!budget&&!kv_budget)||kv_budget>SIZE_MAX)return;
    try{
        // The verified RPK manifest binds every model and compressed
        // tensor byte; bind the executable, placement and arithmetic route.
        roots::rax2::persist::Sha h;
        std::ostringstream key;
        int driver=0,runtime=0;cudaDeviceProp prop{};
        require(cudaDriverGetVersion(&driver)==cudaSuccess&&cudaRuntimeGetVersion(&runtime)==cudaSuccess&&
            cudaGetDeviceProperties(&prop,0)==cudaSuccess,"memo device identity");
        key<<"RCT-MEMO-4|"<<run.p.manifest_identity<<'|'<<o.ctx<<'|'<<o.threads<<'|'<<o.threads_batch
           <<'|'<<o.rax_live<<'|'<<o.rax_backend_filter<<'|'<<run.p.mode<<'|'<<budget<<'|'<<kv_budget
           <<'|'<<driver<<'|'<<runtime<<'|'<<run.p.startup.native_batch<<'|'<<run.p.startup.shared_batch
           <<'|'<<bool(run.pager);
        if(auto* layers=std::getenv("ROOTS_RCT_GPU_LAYERS"))key<<'|'<<layers;
        const auto k=key.str();h.add(k.data(),k.size());h.add(&prop.uuid,sizeof(prop.uuid));
        std::wstring path(32768,L'\0');auto n=GetModuleFileNameW(nullptr,path.data(),DWORD(path.size()));
        require(n&&n<path.size(),"memo executable identity");path.resize(n);
        auto size=fs::file_size(path);roots::rax2::fixture::Source binary(fs::path(path),size);h.source(binary,size);
        fs::path dir;
        if(auto* value=std::getenv("ROOTS_RAX_PERSIST_DIR");value&&*value)dir=fs::u8path(value);
        else if(auto* local=std::getenv("LOCALAPPDATA");local&&*local)dir=fs::u8path(local)/"Roots"/"RaxCache";
        // Stable tensor IDs are the immutable GGUF directory positions,
        // not the set/order of projections visited during startup audit.
        std::map<std::string,unsigned> identities;
        if(run.rax_live){
            gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
            const auto base=run.p.base.string();
            std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(base.c_str(),params),gguf_free);
            require(g&&gguf_get_n_tensors(g.get())<0x7fffffffull,"memo tensor directory");
            for(int64_t t=0;t<gguf_get_n_tensors(g.get());++t){
                const auto* name=gguf_get_tensor_name(g.get(),t);
                require(name&&identities.emplace(name,0x80000000u+unsigned(t)).second,"memo tensor identity");
            }
        }
        // Retire captured nonmemo graphs before binding the mapped table.
        if(run.resident_ctx){llama_synchronize(run.resident_ctx.get());run.resident_ctx.reset();run.resident_context_size=0;}
        if(run.rax_live)run.rax_live->reset_backend_stream();
        run.memo=std::make_unique<GeneralMemo>(*run.native,run.rax_live.get(),identities,dir,h.finish(),run.p.file_bytes,budget,
            std::size_t(kv_budget),o.ctx,llama_vocab_n_tokens(llama_model_get_vocab(run.model.get())));
    }catch(const std::exception& e){(void)cudaGetLastError();std::cerr<<"rct_operation_memo=no reason="<<e.what()<<"\n";}
}
static void qualify_general_memo(Generator& run,Options o){
    if(run.memo)return;
    const auto* op=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB");
    const auto* kv=std::getenv("ROOTS_RAX_PROMPT_MEMO_MIB");
    if(op&&kv&&!roots::rax2::policy::parse_memo_mib(op)&&!roots::rax2::policy::parse_memo_mib(kv))return;
    auto check=o;check.speed=true;check.limit=o.serve?3:8;check.temperature=0;
    check.chat=false;check.formatted=false;
    const std::string prompt="The capital of France is";
    std::cerr<<"rct_memo_qualification_phase=reference tokens="<<check.limit<<std::endl;
    std::vector<std::vector<float>> reference;
    run.generate(check,prompt,false,[&](const float* l,unsigned n){reference.emplace_back(l,l+n);});
    auto tokens=run.last_tokens;
    std::cerr<<"rct_memo_qualification_phase=allocate_restore"<<std::endl;
    enable_general_memo(run,o);
    if(!run.memo)return;
    bool exact=true;
    for(unsigned pass=0;pass<2;++pass){
        std::cerr<<"rct_memo_qualification_phase=replay pass="<<pass+1<<std::endl;
        std::size_t i=0;
        run.generate(check,prompt,false,[&](const float* l,unsigned n){
            if(i>=reference.size()||reference[i].size()!=n||std::memcmp(l,reference[i].data(),n*sizeof(float)))exact=false;
            ++i;
        });
        exact=exact&&i==reference.size()&&tokens==run.last_tokens;
    }
    if(!exact){
        llama_synchronize(run.resident_ctx.get());run.resident_ctx.reset();run.resident_context_size=0;
        run.memo.reset();if(run.rax_live)run.rax_live->reset_backend_stream();
        std::cerr<<"rct_operation_memo_qualification=disabled reason=logit_mismatch\n";return;
    }
    run.memo->admit();
    std::cerr<<"rct_operation_memo_qualification=exact replay_hits="<<run.memo->hits()<<" full_logits=yes\n";
    // Long-prefill qualification belongs to the first actual long request,
    // not the HTTP startup path. Short requests need no KV checkpoint.
    if(run.memo->kv_pending())std::cerr<<"rct_prompt_memo_qualification=pending trigger=first_prompt_over_128_tokens\n";
    run.memo->flush();
}
static std::atomic<httplib::Server*> active_server{nullptr};
static BOOL WINAPI stop_server(DWORD event){
    if(event!=CTRL_C_EVENT&&event!=CTRL_BREAK_EVENT)return FALSE;
    if(auto* s=active_server.load()){s->stop();return TRUE;}
    return FALSE;
}
// Network threads never borrow the model, CUDA context, graph hooks or
// mapped memo table. All tasks run on the original native owner thread.
class ModelOwnerQueue {
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> jobs_;
    bool closed_=false;
public:
    template<class F> void invoke(F&& f){
        std::packaged_task<void()> job(std::forward<F>(f));auto result=job.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(closed_)throw std::runtime_error("native model owner stopping");
            jobs_.push_back(std::move(job));
        }
        cv_.notify_one();result.get();
    }
    void close(){
        {std::lock_guard<std::mutex> lock(mutex_);closed_=true;}
        cv_.notify_all();
    }
    void run(){
        for(;;){
            std::packaged_task<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock,[&]{return closed_||!jobs_.empty();});
                if(jobs_.empty())return;
                job=std::move(jobs_.front());jobs_.pop_front();
            }
            job();
        }
    }
};
static int serve(Generator& run,Options o){
    const auto* env=std::getenv("ROOTS_RESIDENT_API_KEY");
    std::cerr<<"rct_http_startup_phase=qualify_execution"<<std::endl;
    const std::string auth=env&&*env?"Bearer "+std::string(env):std::string{};
    ModelOwnerQueue owner;bool healthy=true;
    // Qualify the existing route before attaching memo hooks. Keep
    // the first audited output independent of cache contents.
    if(o.rax_live==4){
        admit_rax(run,o,"Explain why light travels through a vacuum.");
    }
    std::cerr<<"rct_http_startup_phase=memo_qualification\n";
    qualify_general_memo(run,o);
    auto telemetry=[&](){
        Json j={{"backend","rct"},{"selection",o.selection},{"storage_route",run.p.startup.route},
            {"storage_workers",run.p.startup.workers},{"base_hash_enabled",run.p.startup.verify_base},{"elastic_pool",bool(run.pager)},
            {"total_slots",1},{"instance","standalone"},{"vocab",llama_vocab_n_tokens(llama_model_get_vocab(run.model.get()))},{"rax_admitted",run.rax_live?"yes":"no"},{"rct_lookup_active",!run.native->entries.empty()},{"rax_stock_projection_submissions",run.rax_live?run.rax_live->launches():0},
            {"residency_mode",run.pager?"dense_dma_next_use":"fixed_rct_placement"},{"context_capacity",o.ctx},
            {"workers_auto",run.pager?"yes":"no"},{"worker_catalog_bytes",run.pager?run.pager->catalog_bytes():0},
            {"worker_resident_bytes",run.pager?run.pager->backing():0},{"worker_budget_bytes",run.pager?run.pager->budget():0},
            {"worker_mapped_alias_bytes",run.pager?run.pager->rct_mapped_alias_bytes():0},
            {"worker_direct_gpu_sources",run.pager?run.pager->rct_direct_gpu_nodes():0},
            {"worker_direct_mapped_sources",run.pager?run.pager->rct_direct_host_nodes():0},
            {"worker_ordered_graphs",run.pager?run.pager->rct_ordered_graphs():0},
            {"compression_matrices",run.p.list.size()},{"compression_original_weight_bytes",run.compression_source_bytes},
            {"compression_encoded_original_bytes",run.p.omitted},
            {"compression_remaining_stock_bytes",run.compression_source_bytes-run.p.omitted},
            {"compression_archive_bytes",run.p.archive_bytes},{"compression_device_packed_bytes",run.compression_device_bytes},
            {"compression_packed_dma_bytes",run.compression_dma_bytes},{"compression_packed_dma_calls",run.compression_dma_calls},
            {"compression_native_scratch_bytes",run.compression_scratch_bytes},{"compression_logical_hybrid_bytes",run.logical_bytes},
            {"compression_unique_lut_tables",run.compression_lut_tables},{"compression_shared_lut_tables",run.compression_lut_shared},{"compression_lut_saved_single_token_bytes",run.compression_lut_saved_bytes},
            {"compression_coverage_pct",run.compression_source_bytes?100.0*double(run.p.omitted)/double(run.compression_source_bytes):0.0},
            {"compression_total_savings_pct",run.compression_source_bytes?100.0*(1.0-double(run.logical_bytes)/double(run.compression_source_bytes)):0.0},
            {"compression_subset_ratio",run.p.archive_bytes?double(run.p.omitted)/double(run.p.archive_bytes):0.0},
            {"worker_dma_bytes",run.pager?run.pager->rct_dma_bytes():0},
            {"worker_prefetch_bytes",run.pager?run.pager->rct_prefetch_bytes():0},
            {"worker_evictions",run.pager?run.pager->rct_evictions():0},
            {"operation_memo_lookups",0},{"operation_memo_hits",0},{"operation_memo_bytes",0},
            {"operation_memo_used_records",0},{"operation_memo_used_bytes",0},{"operation_memo_capacity_limit_bytes",0},
            {"persistent_cache","no"},{"persistent_write_failed","no"},
            {"persistent_operation_records_saved",0},{"persistent_operation_records_restored",0},
            {"persistent_operation_records_flushed",0},{"persistent_archive_bytes",0},
            {"persistent_kv_restored",0},{"persistent_kv_saved",0},{"persistent_kv_flushed",0},
            {"prompt_memo_enabled","no"},{"prompt_memo_bytes",0},{"prompt_memo_entries",0},{"prompt_memo_reused_tokens",0}};
        if(auto* m=run.memo.get()){
            j["operation_memo_lookups"]=m->lookups();j["operation_memo_hits"]=m->hits();
            j["operation_memo_bytes"]=m->bytes();j["operation_memo_host_copy_bytes"]=m->copy_bytes();
            j["operation_memo_used_records"]=m->used_records();j["operation_memo_used_bytes"]=m->used_bytes();
            j["operation_memo_capacity_limit_bytes"]=m->capacity_limit_bytes();
            j["operation_memo_skipped"]=m->skipped();
            j["prompt_memo_enabled"]=m->kv_enabled()?"yes":"no";j["prompt_memo_qualification"]=m->kv_pending()?"pending":m->kv_enabled()?"exact":"disabled";j["prompt_memo_bytes"]=m->kv_bytes();
            j["prompt_memo_entries"]=m->kv_entries();j["prompt_memo_hits"]=m->kv_hits();j["prompt_memo_reused_tokens"]=m->kv_tokens();
            if(auto* p=m->store()){
                j["persistent_cache"]="yes";j["persistent_write_failed"]=p->failed()?"yes":"no";
                j["persistent_operation_records_saved"]=p->op_saved();j["persistent_operation_records_restored"]=p->op_restored();
                j["persistent_operation_records_flushed"]=p->op_flushed();j["persistent_archive_bytes"]=p->archive_bytes();
                j["persistent_kv_restored"]=p->kv_restored();j["persistent_kv_saved"]=p->kv_saved();j["persistent_kv_flushed"]=p->kv_flushed();
            }
        }
        return j;
    };
    httplib::Server server;
    server.set_payload_max_length(65536);server.set_read_timeout(30);server.set_write_timeout(120);
    auto reply=[](httplib::Response& res,int status,const Json& body){
        res.status=status;res.set_content(body.dump(-1,' ',false,Json::error_handler_t::replace),"application/json; charset=utf-8");
    };
    server.set_pre_routing_handler([&](const httplib::Request& req,httplib::Response& res){
        const auto host=req.get_header_value("Host");
        const auto origin=req.get_header_value("Origin");
        if((req.has_header("Origin")&&origin!="http://"+host)||(host!="localhost:"+std::to_string(o.port)&&host!="127.0.0.1:"+std::to_string(o.port))){
            reply(res,403,{{"error","local clients only"}});return httplib::Server::HandlerResponse::Handled;
        }
        if(auth.empty())return httplib::Server::HandlerResponse::Unhandled;
        const auto value=req.get_header_value("Authorization");
        unsigned diff=unsigned(value.size()!=auth.size());
        for(std::size_t i=0;i<auth.size();++i)diff|=unsigned(static_cast<unsigned char>(auth[i])^
            (i<value.size()?static_cast<unsigned char>(value[i]):0));
        if(diff){reply(res,401,{{"error","authentication required"}});return httplib::Server::HandlerResponse::Handled;}
        return httplib::Server::HandlerResponse::Unhandled;
    });
    auto health=[&](const httplib::Request&,httplib::Response& res){
        owner.invoke([&]{
            if(healthy&&run.pager)try{
                if(run.resident_ctx)llama_synchronize(run.resident_ctx.get());
                run.pager->resize_rct_budget(worker_budget(free_gpu(),run.pager->backing(),512ull*1024*1024));
            }catch(const std::exception& e){healthy=false;std::cerr<<"rct_worker_status_error="<<e.what()<<"\n";}
            auto j=telemetry();j["status"]=healthy?"ready":"failed";reply(res,healthy?200:503,j);
        });
    };
    server.Get("/health",health);server.Get("/props",health);
    server.Get("/v1/models",[&](const httplib::Request&,httplib::Response& res){
        reply(res,200,{{"object","list"},{"data",Json::array({{{"id","roots-rct"},{"object","model"}}})}});
    });
    // Every HTTP request has an observable status, including errors before
    // generation. Do not log prompts, auth headers, or response text by default.
    server.set_logger([](const httplib::Request& req,const httplib::Response& res){
        // Match the established local HTTP console style; never print
        // credentials or request payloads.
        std::cerr<<"127.0.0.1 - - \""<<req.method<<" "<<req.path<<" "<<req.version<<"\" "<<res.status<<" -"<<std::endl;
    });
    auto complete=[&](const httplib::Request& req,httplib::Response& res){
        const bool chat_api=req.path=="/v1/chat/completions",openai=chat_api||req.path=="/v1/completions";
        Options request=o;std::string prompt,mode;bool streaming_response=false;
        bool valid=false;
        owner.invoke([&]{
            if(!healthy){reply(res,503,{{"error","runtime unavailable"}});return;}
            try{
                const auto j=Json::parse(req.body);
                if(!j.is_object())throw std::invalid_argument("JSON object required");
                streaming_response=j.value("stream",false);
                if(j.value("temperature",0.0)!=0)throw std::invalid_argument("temperature fixed at zero");
                if(j.value("n",1)!=1||j.value("echo",false))throw std::invalid_argument("one completion without echo is supported");
                for(const char* k:{"stop","logprobs","logit_bias","tools","tool_choice"})
                    if(j.contains(k)&&!j[k].is_null()&&!j[k].empty()&&j[k]!=false)throw std::invalid_argument(std::string("unsupported option: ")+k);
                const auto count=j.contains("n_predict")?j["n_predict"]:
                    j.contains("max_completion_tokens")?j["max_completion_tokens"]:j.value("max_tokens",Json(chat_api?o.limit:32));
                if(!count.is_number_integer()||count.get<std::int64_t>()<1||count.get<std::int64_t>()>2048)throw std::invalid_argument("invalid token limit");
                request.limit=count.get<unsigned>();
                request.temperature=0;
                if(chat_api){
                    const auto& turns=j.at("messages");
                    if(!turns.is_array()||turns.empty()||turns.size()>256)throw std::invalid_argument("messages array required");
                    auto messages=common_json::array();std::string last_user;
                    std::size_t bytes=0;
                    for(const auto& turn:turns){
                        const auto role=turn.at("role").get<std::string>(),content=turn.at("content").get<std::string>();
                        if(role!="system"&&role!="user"&&role!="assistant")throw std::invalid_argument("unsupported message role");
                        if(content.find('\0')!=std::string::npos||content.size()>65536-bytes)throw std::invalid_argument("message extent");
                        bytes+=content.size();messages.push_back({{"role",role},{"content",content}});
                        if(role=="user")last_user=content;
                    }
                    if(last_user.empty()||turns.back().at("role")!="user")throw std::invalid_argument("last message must be a nonempty user turn");
                    prompt=roots::rct::chat::render_messages(run.model.get(),messages,last_user);
                    request.chat=false;request.formatted=true;mode="chat";
                }else{
                    if(!j.contains("prompt")||!j["prompt"].is_string())throw std::invalid_argument("string prompt required");
                    prompt=j["prompt"].get<std::string>();
                    mode=j.value("prompt_mode",std::string("raw"));
                    if(mode!="raw"&&mode!="chat"&&mode!="formatted")throw std::invalid_argument("invalid prompt_mode");
                    request.chat=mode=="chat";request.formatted=mode=="formatted";
                }
                if(prompt.empty()||prompt.find('\0')!=std::string::npos)throw std::invalid_argument("invalid prompt");
                if(prompt_tokens(run.model.get(),prompt,request.chat,request.formatted).size()+request.limit>request.ctx)
                    throw std::invalid_argument("context limit");
                valid=true;
            }catch(const std::exception& e){
                std::cerr<<"rct_http_request_rejected=yes reason="<<e.what()<<"\n";
                reply(res,400,{{"error",e.what()}});
            }
        });
        if(!valid)return;
        // Both transports use exactly the same native generation and
        // response accounting. Only the network framing differs.
        auto execute=[&,request,prompt,mode,chat_api,openai](const std::function<void(std::string_view)>& piece)->Json{
            if(!healthy)throw std::runtime_error("runtime unavailable");
            const auto limits=roots::rax2::policy::runtime_limits(roots::rax2::policy::local_limits(),roots::rax2::policy::rule_path());
            if(!run.pager&&(limits.cap!=UINT64_MAX||free_gpu()<limits.floor))
                throw std::runtime_error("GPU residency headroom unavailable");
            const auto before=run.memo?run.memo->lookups():0,hit=run.memo?run.memo->hits():0;
            std::cerr<<"rct_http_generation_begin=yes prompt_mode="<<mode<<" n_predict="<<request.limit<<"\n";
            try{run.generate(request,prompt,false,{},piece);}
            catch(...){healthy=false;throw;}
            auto metrics=telemetry();
            const auto lookups=(run.memo?run.memo->lookups():0)-before,hits=(run.memo?run.memo->hits():0)-hit;
            metrics["operation_memo_lookups"]=lookups;metrics["operation_memo_hits"]=hits;
            metrics["operation_memo_hit_rate"]=lookups?double(hits)/lookups:0.;
            metrics["tokens_per_second"]=run.last_tps;metrics["prefill_ms"]=run.last_prefill_ms;
            metrics["decode_ms"]=run.last_tps>0?run.last_decoded*1000/run.last_tps:0;
            metrics["decoded_tokens"]=run.last_decoded;metrics["prefill_tokens_reused"]=run.last_reused;
            metrics["prefill_tokens_executed"]=run.last_prompt_tokens-run.last_reused;
            metrics["request_ttft_ms"]=run.last_ttft_ms;metrics["prompt_mode"]=mode;
            metrics["content_bytes"]=run.last_text.size();
            const std::vector<Token> tokens(run.last_tokens.begin(),run.last_tokens.begin()+run.last_generated);
            Json result={{"content",run.last_text},{"tokens",tokens},{"tokens_evaluated",run.last_prompt_tokens},
                {"tokens_predicted",run.last_generated},{"stop",run.last_eog},{"telemetry",metrics}};
            if(openai){
                Json choice={{"index",0},{"finish_reason",run.last_eog?"stop":"length"}};
                if(chat_api)choice["message"]={{"role","assistant"},{"content",run.last_text}};
                else choice["text"]=run.last_text;
                result={{"id","roots-rct-completion"},{"object",chat_api?"chat.completion":"text_completion"},
                    {"model","roots-rct"},{"choices",Json::array({choice})},
                    {"usage",{{"prompt_tokens",run.last_prompt_tokens},{"completion_tokens",run.last_generated},
                        {"total_tokens",run.last_prompt_tokens+run.last_generated}}},{"telemetry",metrics}};
            }
            std::cerr<<"rct_http_generation_end=yes generated="<<run.last_generated<<" content_bytes="<<run.last_text.size()
                <<" decode_tps="<<run.last_tps<<" memo_hits="<<hits<<" memo_lookups="<<lookups
                <<" dma_bytes="<<(run.pager?run.pager->rct_dma_bytes():0)
                <<" direct_gpu_sources="<<(run.pager?run.pager->rct_direct_gpu_nodes():0)
                <<" direct_mapped_sources="<<(run.pager?run.pager->rct_direct_host_nodes():0)
                <<" evictions="<<(run.pager?run.pager->rct_evictions():0)
                <<" ordered_graphs="<<(run.pager?run.pager->rct_ordered_graphs():0)<<std::endl;
            if(o.log_content)std::cerr<<"rct_http_content="<<Json(run.last_text).dump(-1,' ',false,Json::error_handler_t::replace)<<"\n";
            if(run.last_text.empty())std::cerr<<"rct_http_empty_completion=yes eog="<<run.last_eog<<" generated="<<run.last_generated<<"\n";
            return result;
        };
        if(!streaming_response){
            owner.invoke([&]{
                try{reply(res,200,execute({}));}
                catch(const std::exception& e){std::cerr<<"rct_http_generation_error="<<e.what()<<"\n";reply(res,503,{{"error",e.what()}});}
            });
            return;
        }
        res.set_header("Cache-Control","no-cache");
        res.set_chunked_content_provider("text/event-stream; charset=utf-8",[&,execute,chat_api,openai](std::size_t,httplib::DataSink& sink){
            bool connected=true;
            auto send=[&](const Json& j){
                if(!connected)return;
                const auto frame="data: "+j.dump(-1,' ',false,Json::error_handler_t::replace)+"\n\n";
                connected=sink.write(frame.data(),frame.size());
            };
            auto chunk=[&](const std::string& text,const char* reason){
                if(chat_api)send({{"id","roots-rct-completion"},{"object","chat.completion.chunk"},{"model","roots-rct"},
                    {"choices",Json::array({{{"index",0},{"delta",reason?Json::object():Json{{"content",text}}},
                        {"finish_reason",reason?Json(reason):Json(nullptr)}}})}});
                else if(openai)send({{"id","roots-rct-completion"},{"object","text_completion"},{"model","roots-rct"},
                    {"choices",Json::array({{{"index",0},{"text",text},{"finish_reason",reason?Json(reason):Json(nullptr)}}})}});
                else send({{"content",text},{"stop",reason!=nullptr}});
            };
            try{
                owner.invoke([&]{
                    try{
                        if(chat_api)send({{"id","roots-rct-completion"},{"object","chat.completion.chunk"},{"model","roots-rct"},
                            {"choices",Json::array({{{"index",0},{"delta",{{"role","assistant"}}},{"finish_reason",nullptr}}})}});
                        std::string pending;
                        auto result=execute([&](std::string_view part){
                            pending.append(part.data(),part.size());
                            // Token pieces can split a UTF-8 code point.
                            try{(void)Json(pending).dump();}
                            catch(const Json::type_error&){return;}
                            chunk(pending,nullptr);pending.clear();
                        });
                        if(!pending.empty())chunk(pending,nullptr);
                        if(openai){
                            chunk("",result["choices"][0]["finish_reason"].get_ref<const std::string&>().c_str());
                        }else{
                            result["content"]="";result["stop"]=true;send(result);
                        }
                    }catch(const std::exception& e){
                        std::cerr<<"rct_http_generation_error="<<e.what()<<"\n";send({{"error",e.what()}});
                    }
                });
            }catch(const std::exception& e){send({{"error",e.what()}});}
            if(connected){
                if(openai){const std::string done="data: [DONE]\n\n";connected=sink.write(done.data(),done.size());}
                if(connected)sink.done();
            }
            return connected;
        });
    };
    server.Post("/completion",complete);server.Post("/v1/completions",complete);server.Post("/v1/chat/completions",complete);
    require(server.bind_to_port("127.0.0.1",int(o.port)),"native RCT HTTP bind failed");
    bool success=false;std::exception_ptr network_error;
    active_server=&server;SetConsoleCtrlHandler(stop_server,TRUE);
    std::thread network([&]{
        try{success=server.listen_after_bind();}
        catch(...){network_error=std::current_exception();}
        owner.close();
    });
    server.wait_until_ready();
    if(server.is_running()){
        std::cout<<"Roots native model API: http://127.0.0.1:"<<o.port<<" backend=rct context="<<o.ctx<<std::endl;
        std::cerr<<"roots_rct_http_ready=yes port="<<o.port<<" backend=rct native_cpp=yes selection="<<o.selection<<" single_model_owner=yes"<<std::endl;
    }
    owner.run();network.join();
    active_server=nullptr;SetConsoleCtrlHandler(stop_server,FALSE);
    if(network_error)std::rethrow_exception(network_error);
    return success?0:1;
}


// Same bounded text protocol as the retained RAX server. The adapter
// validates dense status separately from expert-slot accounting.
static std::string wire_hex(std::string_view input){
    static constexpr char digits[]="0123456789abcdef";
    if(input.empty())return "-";
    std::string out;out.reserve(input.size()*2);
    for(unsigned char c:input){out+=digits[c>>4];out+=digits[c&15];}
    return out;
}
static std::string wire_unhex(const std::string& h){
    require(!h.empty()&&h.size()<=131072&&h.size()%2==0,"native prompt hex extent");
    auto nibble=[](char c)->unsigned{
        if(c>='0'&&c<='9')return unsigned(c-'0');
        if(c>='a'&&c<='f')return unsigned(c-'a'+10);
        throw std::invalid_argument("native prompt hex");
    };
    std::string out;out.reserve(h.size()/2);
    for(size_t i=0;i<h.size();i+=2){auto c=char((nibble(h[i])<<4)|nibble(h[i+1]));require(c!=0,"native prompt NUL");out+=c;}
    return out;
}
static void serve_native(Generator& run,Options& opt){
    admit_rax(run,opt,"Explain why light travels through a vacuum.");
    qualify_general_memo(run,opt);
    std::uint64_t requests=0;
    const auto vocab=llama_vocab_n_tokens(llama_model_get_vocab(run.model.get()));
    auto status=[&](const char* tag){
        if(run.pager){
            if(run.resident_ctx)llama_synchronize(run.resident_ctx.get());
            const auto reserve=(run.resident_ctx?512ull:1024ull)*1024*1024;
            run.pager->resize_rct_budget(worker_budget(free_gpu(),run.pager->backing(),reserve));
        }
        std::cout<<tag<<" version=1 status=ready backend=rct context_capacity="<<opt.ctx
            <<" vocab="<<vocab<<" archive_matrices="<<run.p.list.size()<<" requests="<<requests
            <<" logical_weight_bytes="<<run.logical_bytes
            <<" worker_catalog_bytes="<<(run.pager?run.pager->catalog_bytes():0)
            <<" worker_resident_bytes="<<(run.pager?run.pager->backing():0)
            <<" worker_budget_bytes="<<(run.pager?run.pager->budget():0)
            <<" workers_auto="<<(run.pager?"yes":"no")
            <<" rax_admitted="<<(run.rax_live?"yes":"no")
            <<" storage="<<run.p.startup.route<<" remote_mesh=no"<<std::endl;
    };
    status("rax_api_ready");
    for(std::string line;std::getline(std::cin,line);){
        if(line=="quit")break;
        if(line=="status"){status("rax_api_status");continue;}
        std::string prompt,op,h,extra;unsigned n=0;
        try{
            require(line.size()<=132096,"native request extent");
            std::istringstream in(line);
            require(bool(in>>op>>n>>h)&&!(in>>extra)&&n>=1&&n<=1024&&
                (op=="complete"||op=="chat"||op=="formatted"),"native request format");
            prompt=wire_unhex(h);
            const auto ids=prompt_tokens(run.model.get(),prompt,op=="chat",op=="formatted");
            require(ids.size()+n<=opt.ctx,"native request context extent");
        }catch(const std::exception&){std::cout<<"rax_api_error code=invalid_request"<<std::endl;continue;}
        auto request=opt;request.limit=n;request.chat=op=="chat";request.formatted=op=="formatted";request.speed=true;
        // Device/ownership/parity failures terminate the owner, not merely
        // the request. Never continue with an unqualified CUDA graph.
        admit_rax(run,request,prompt);
        const auto generated=run.generate(request,prompt,false);++requests;
        std::cout<<"rax_api_result tokens=";
        if(!generated)std::cout<<"-";
        else for(unsigned i=0;i<generated;++i){if(i)std::cout<<',';std::cout<<run.last_tokens.at(i);}
        std::cout<<" content_hex="<<wire_hex(run.last_text)<<" prompt_tokens="<<run.last_prompt_tokens
            <<" generated="<<generated<<" decoded_tokens="<<run.last_decoded
            <<" stopped="<<(run.last_eog?"yes":"no")<<" prefill_ms="<<run.last_prefill_ms
            <<" decode_ms="<<(run.last_tps>0?run.last_decoded*1000/run.last_tps:0)
            <<" tokens_per_second="<<run.last_tps<<std::endl;
    }
}
static std::string normalized_answer(std::string s){
    for(char& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));
    const auto begin=s.find_first_not_of(" \r\n\t");
    if(begin==std::string::npos)return {};
    auto end=s.find_last_not_of(" \r\n\t");
    return s.substr(begin,end-begin+1);
}
static bool contains_word(const std::string& s,const std::string& word){
    auto boundary=[](char c){return !std::isalnum(static_cast<unsigned char>(c));};
    for(std::size_t i=s.find(word);i!=std::string::npos;i=s.find(word,i+1))
        if((i==0||boundary(s[i-1]))&&(i+word.size()==s.size()||boundary(s[i+word.size()])))return true;
    return false;
}
static bool no_repetition(const std::vector<Token>& ids){
    std::map<std::array<Token,3>,unsigned> counts;
    for(std::size_t i=2;i<ids.size();++i)if(++counts[{ids[i-2],ids[i-1],ids[i]}]>3)return false;
    return true;
}
static void functional_test(Generator& run,Options o){
    struct Case {const char* label;const char* prompt;unsigned limit;};
    const Case tests[]={
        {"arithmetic","What is 7 plus 5? Answer with the number only.",24},
        {"capital","What is the capital of France? Answer with the city name only.",24},
        {"explanation","Explain why trees need sunlight in two simple sentences.",96}
    };
    unsigned passed=0;
    for(unsigned i=0;i<3;++i){
        o.limit=tests[i].limit;
        auto n=run.generate(o,tests[i].prompt);
        auto text=normalized_answer(run.last_text);
        bool answer=false;
        if(i==0)answer=text=="12"||text=="12.";
        else if(i==1)answer=text=="paris"||text=="paris.";
        else answer=n>=8&&(text.find("photosynth")!=std::string::npos||
            (contains_word(text,"energy")&&(contains_word(text,"light")||contains_word(text,"sunlight"))));
        const bool coherent=no_repetition(run.last_tokens);
        bool ok=answer&&coherent&&run.last_eog;
        std::cerr<<"rct_exec_functional_case=yes case="<<tests[i].label<<" answer_correct="<<(answer?"yes":"no")
            <<" nonrepeating="<<(coherent?"yes":"no")<<" turn_terminated="<<(run.last_eog?"yes":"no")
            <<" passed="<<(ok?"yes":"no")<<"\n";
        passed+=ok;
    }
    std::cerr<<"rct_exec_functional_gate=yes passed="<<passed<<" total=3 quality_qualified="<<(passed==3?"yes":"no")<<"\n";
    require(passed==3,"independent chat generation acceptance failed; existing launcher preserved");
}
}
int main(int argc,char** argv)try{
    SetConsoleOutputCP(CP_UTF8);SetConsoleCP(CP_UTF8);
    if(argc==2&&std::string(argv[1])=="--version"){std::cout<<"roots-rct runtime=RPK2-coverage-plan-v30-bundle-offsets\n";return 0;}
    if(argc==2&&std::string(argv[1])=="--progressive-check"){runnable::VerifiedAhead::progressive_check();return 0;}
    if(argc>1&&std::string(argv[1])=="prepare-compact"){
        if(argc!=4&&argc!=5)throw std::invalid_argument("prepare-compact requires source and new package directories, optional block MiB");
        runnable::prepare_compact(std::filesystem::u8path(argv[2]),std::filesystem::u8path(argv[3]),
            argc==5?runnable::number(argv[4],1,8):0);return 0;
    }
    if(argc>1&&std::string(argv[1])=="prepare-packed-map"){
        if(argc<5||argc>21)throw std::invalid_argument("prepare-packed-map requires compact package, original map, output map, optional lane weights");
        std::vector<unsigned> weights;
        for(int i=5;i<argc;++i)weights.push_back(runnable::number(argv[i],1,1000000));
        runnable::prepare_packed_map(std::filesystem::u8path(argv[2]),std::filesystem::u8path(argv[3]),std::filesystem::u8path(argv[4]),weights);return 0;
    }
    if(argc>1&&std::string(argv[1])=="optimize-package"){
        if(argc<5||argc>21)throw std::invalid_argument("optimize-package PACKAGE CACHE MAP_OR_AUTO [LANE_WEIGHT ...]");
        std::vector<unsigned> weights;for(int i=5;i<argc;++i)weights.push_back(runnable::number(argv[i],1,1000000));
        runnable::ensure_optimized_package(std::filesystem::u8path(argv[2]),std::filesystem::u8path(argv[3]),
            std::string(argv[4])=="auto"?std::filesystem::path{}:std::filesystem::u8path(argv[4]),weights);return 0;
    }
    if(argc>1&&std::string(argv[1])=="bench-map"){
        if(argc!=6)throw std::invalid_argument("bench-map MAP WINDOW_MIB QUEUE_DEPTH CHUNK_KIB");
        runnable::bench_map(std::filesystem::u8path(argv[2]),runnable::number(argv[3],8,768),
            runnable::number(argv[4],1,32),runnable::number(argv[5],4,65536));return 0;
    }
    if(argc>1&&std::string(argv[1])=="prepare-map"){
            if(argc<6||(argc-4)%2||(argc-4)/2>16)
                throw std::invalid_argument("prepare-map requires source, manifest, directory/weight pairs");
            namespace ss=roots::memory::striped;
            namespace fs=std::filesystem;
            const auto source=fs::u8path(argv[2]),manifest=fs::u8path(argv[3]);
            std::vector<ss::channel> channels;
            std::set<fs::path> unique;
            for(int i=4;i<argc;i+=2){
                const auto dir=fs::canonical(fs::u8path(argv[i]));
                if(!fs::is_directory(dir)||!unique.insert(dir).second)
                    throw std::invalid_argument("prepare-map needs distinct existing directories");
                channels.push_back({dir,static_cast<uint32_t>(runnable::number(argv[i+1],1,1000000))});
            }
            if(!fs::is_regular_file(source)||!fs::is_directory(fs::absolute(manifest).parent_path()))
                throw std::invalid_argument("prepare-map source or destination parent");
            // Repeat the exact native weighted planner before writing.
            const auto plan=ss::plan(fs::file_size(source),64*ss::mib,channels);
            std::vector<roots::memory::bytes> need(channels.size());
            for(const auto& r:plan.regions)need[r.lane]+=r.length;
            for(size_t i=0;i<channels.size();++i){
                const auto free=fs::space(channels[i].directory).available;
                if(need[i]>free||free-need[i]<256*ss::mib)
                    throw std::runtime_error("prepare-map insufficient disk headroom");
            }
            const auto stats=ss::prepare(source,manifest,channels);
            std::cout<<"rootsmap_prepared validated=yes logical_bytes="<<stats.written
                <<" read_bytes="<<stats.read<<" raw_read_bytes="<<stats.raw_read
                <<" raw_write_bytes="<<stats.raw_written<<" lanes="<<channels.size()
                <<" elapsed_ms="<<stats.ms<<std::endl;
            return 0;
        }
    auto o=runnable::options(argc,argv);
    if(o.help){runnable::help();return 0;}
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    if(o.serve)std::cout<<"Starting Roots native model API: http://127.0.0.1:"<<o.port<<" backend=rct context="<<o.ctx<<" (loading model)"<<std::endl;
    auto startup_start=Clock::now();
    runnable::Package p(o.package,o.speed,o.legacy_load,o.startup,o.bundle_index);runnable::Generator run(p,o.cuda_streaming,o.workers);
    const double startup_ms=ms(startup_start);
    if(o.cuda_streaming){
        std::cerr<<"rct_exec_allocation_startup=yes startup_ms="<<startup_ms<<" logical_weight_bytes="<<run.logical_bytes
            <<" model_ready=no complete_integrity=pending physical_io_measured=no\n";
    }else std::cerr<<"rct_exec_startup=yes startup_ms="<<startup_ms<<" logical_weight_bytes="<<run.logical_bytes
        <<" effective_GBps="<<(startup_ms>0?run.logical_bytes/startup_ms/1e6:0)
        <<" verified_reused_bytes="<<(p.startup.verify_base?run.state.verified_read_bytes:0)
        <<" loaded_reused_bytes="<<run.state.verified_read_bytes<<" base_hash_enabled="<<(p.startup.verify_base?"yes":"no")<<" physical_io_measured=no\n";
    if(const auto* audit=std::getenv("ROOTS_RCT_RUNTIME_AUDIT");audit&&std::string_view(audit)=="0"&&!o.speed_test&&!o.cold_qualify&&!o.smoke){
        // Explicit compile-only runtime policy. Geometry and package binding
        // checks remain active; do not repeat the CPU reconstruction audit.
        run.native->audit=false;
        for(auto& entry:run.native->entries)entry.seen=entry.s.ops;
        std::cerr<<"rct_native_audit=not_requested structural_checks=active\n";
    }
    if(o.load_test)return 0;
    if(o.cold_qualify){
        // Exercise the actual resident worker route without constructing
        // GeneralMemo or restoring KV. Admission is outside timed requests.
        runnable::admit_rax(run,o,"Explain how a clock measures time.");
        const char* prompts[]={
            "Explain the tradeoffs of a lock-free queue compared with a mutex-protected queue.",
            "Describe how changes in ocean salinity affect circulation and climate.",
            "Explain how a compiler transforms a recursive function into an iterative one."
        };
        double minimum=std::numeric_limits<double>::infinity(),seconds=0;
        std::uint64_t decoded=0,dma=0;
        bool coverage=!o.workers||bool(run.pager);
        for(unsigned i=0;i<3;++i){
            require(!run.memo,"cold benchmark must not restore computational memo");
            run.generate(o,prompts[i],false);
            coverage&=run.last_decoded>=std::min(32u,o.limit-1)&&!run.last_text.empty()&&std::isfinite(run.last_tps)&&run.last_tps>0;
            minimum=std::min(minimum,run.last_tps);
            if(run.last_tps>0)seconds+=run.last_decoded/run.last_tps;
            decoded+=run.last_decoded;dma+=run.pager?run.pager->rct_dma_bytes():0;
            std::cerr<<"rct_cold_sample=yes index="<<i+1<<" decoded_tokens="<<run.last_decoded
                <<" decode_tps="<<run.last_tps<<" prefill_ms="<<run.last_prefill_ms
                <<" dma_bytes="<<(run.pager?run.pager->rct_dma_bytes():0)<<" memo=no kv_reused=0\n";
        }
        const double aggregate=seconds>0?decoded/seconds:0;
        const bool passed=coverage&&minimum>=o.min_cold_tps;
        std::cout<<"rct_cold_qualification=yes passed="<<(passed?"yes":"no")
            <<" min_tps="<<minimum<<" aggregate_tps="<<aggregate<<" target_tps="<<o.min_cold_tps
            <<" prompts=3 decoded_tokens="<<decoded<<" dma_bytes="<<dma<<" memo=no kv_reused=0"
            <<" workers="<<(run.pager?"yes":"no")<<" rax="<<(run.rax_live?"yes":"no")<<std::endl;
        return passed?0:2;
    }
    if(o.serve)return runnable::serve(run,o);
    if(o.native_wire){runnable::serve_native(run,o);return 0;}
    if(o.smoke){runnable::functional_test(run,o);}
    else if(o.speed_test){
        // Warmup retains the native audit. Every timed request clears its KV
        // state and checks the entire token sequence against the warmup.
        auto admission_start=Clock::now();
        run.generate(o,o.prompt);auto reference=run.last_tokens;
        if(o.rax_live){
            run.rax_live=std::make_unique<runnable::RaxLive>(*run.native,o.rax_live,o.rax_backend_filter);
            run.generate(o,o.prompt);
            require(reference==run.last_tokens,"RAX stock shadow request token parity");
            run.rax_live->finish_audit();
            if(o.rax_live==4){
                // Retire the stock context and all its captured graphs before
                // changing backend dispatch. The new context remains on the
                // same route until destruction, including graph replays.
                llama_synchronize(run.resident_ctx.get());
                run.resident_ctx.reset();run.resident_context_size=0;
                run.rax_live->activate_backend();
                run.generate(o,o.prompt);
                require(reference==run.last_tokens,"RAX backend warmup token parity");
                // A selective family may have no unfused eligible nodes. Keep
                // it as a measured stock control and report actual coverage.
                require(o.rax_backend_filter!="all"||run.rax_live->launches()>0,"RAX backend warmup has no native submissions");
                std::cerr<<"rax_backend_warmup=yes host_submissions="<<run.rax_live->launches()
                    <<" fresh_context=yes stock_fusion_preserved=yes token_parity=yes\n";
            }
        }
        if(o.rax_live)std::cerr<<"rax_speed_admission=yes elapsed_ms="<<ms(admission_start)<<" tokens="<<o.limit<<"\n";
        std::vector<double> decode,wall,prefill,ttft;
        unsigned passed=0;
        for(unsigned i=0;i<o.speed_repeat;++i){
            auto before=run.rax_live?run.rax_live->launches():0;
            auto reuse_before=run.rax_live?run.rax_live->prepared_reuses():0;
            auto groups_before=run.rax_live?run.rax_live->groups():0;
            auto stock_before=run.rax_live?run.rax_live->stock_windows():0;
            run.generate(o,o.prompt);
            require(run.last_decoded>=8&&reference==run.last_tokens,"speed host repeated token parity or insufficient decode coverage");
            decode.push_back(run.last_tps);wall.push_back(run.last_wall_tps);
            prefill.push_back(run.last_prefill_ms);ttft.push_back(run.last_ttft_ms);
            if(run.last_tps>=160)++passed;
            std::cerr<<"rct_exec_speed_sample=yes sample="<<i+1<<" total="<<o.speed_repeat
                <<" decode_tps="<<run.last_tps<<" generation_wall_tps="<<run.last_wall_tps
                <<" prefill_ms="<<run.last_prefill_ms<<" request_ttft_ms="<<run.last_ttft_ms<<" token_parity=yes"
                <<" rax_launches="<<(run.rax_live?run.rax_live->launches()-before:0)
                <<" rax_count_scope="<<(o.rax_live==4?"host_submissions_excludes_graph_replay":"projection_dispatches")
                <<" rax_prepared_reuses="<<(run.rax_live?run.rax_live->prepared_reuses()-reuse_before:0)
                <<" rax_groups="<<(run.rax_live?run.rax_live->groups()-groups_before:0)
                <<" isolated_stock_windows="<<(run.rax_live?run.rax_live->stock_windows()-stock_before:0)<<"\n";
        }
        if(o.rax_live==4)run.rax_live->report_backend();
        if(run.rax_live)std::cerr<<"rax_live_execution=yes launches="<<run.rax_live->launches()
            <<" isolated_stock_fallbacks="<<run.rax_live->fallbacks()
            <<" prepared_reuses="<<run.rax_live->prepared_reuses()<<" groups="<<run.rax_live->groups()
            <<" isolated_stock_windows="<<run.rax_live->stock_windows()<<" mode="<<o.rax_live
            <<" count_scope="<<(o.rax_live==4?"host_submissions_includes_warmup_excludes_graph_replay":"projection_dispatches")<<" token_parity=yes\n";
        auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());const auto n=v.size();return (v[(n-1)/2]+v[n/2])*0.5;};
        const auto d=median(decode),w=median(wall);
        std::cerr<<"rct_exec_speed_test=yes token_parity=yes context_reused=yes decode_tps="<<d
            <<" generation_wall_tps="<<w<<" target_tps=160 target_met="<<(d>=160?"yes":"no")
            <<" samples="<<o.speed_repeat<<" target_samples="<<passed
            <<" decode_min_tps="<<*std::min_element(decode.begin(),decode.end())
            <<" decode_max_tps="<<*std::max_element(decode.begin(),decode.end())
            <<" prefill_median_ms="<<median(prefill)<<" ttft_median_ms="<<median(ttft)<<"\n";
    }else if(o.interactive){
        std::cerr<<"Enter a prompt (independent generations); /quit exits.\n";
        std::string prompt;bool memo_attempted=false;o.speed=true;
        while(std::cerr<<"> "&&std::getline(std::cin,prompt)){
            if(prompt=="/quit")break;
            if(!prompt.empty()){runnable::admit_rax(run,o,prompt);if(!memo_attempted){runnable::qualify_general_memo(run,o);memo_attempted=true;}run.generate(o,prompt);}
        }
    }else{runnable::admit_rax(run,o,o.prompt);run.generate(o,o.prompt);}
    if(!o.speed_test&&run.rax_live)run.rax_live->report_backend();
    if(o.smoke)std::cerr<<"rct_exec_self_test=yes original_q8_required=no reencoding=no\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"roots-rct: "<<e.what()<<'\n';return 1;}
