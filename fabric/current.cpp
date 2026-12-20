#include "record.h"
#include "publication.h"
#ifdef _WIN32
#include <windows.h>
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <stdexcept>
#include <utility>
#include <functional>

using namespace fabric;
using Clock=std::chrono::steady_clock;
template<class T> class Queue {
    std::mutex m;
    std::condition_variable readable, writable;
    std::deque<T> q;
    bool closed = false;
    const std::size_t limit;
public:
    explicit Queue(std::size_t n): limit(n) {}
    bool push(T v) {
        std::unique_lock<std::mutex> l(m);
        writable.wait(l,[&]{return closed || q.size()<limit;});
        if(closed) return false;
        q.push_back(std::move(v)); readable.notify_one(); return true;
    }
    bool pop(T& v) {
        std::unique_lock<std::mutex> l(m);
        readable.wait(l,[&]{return closed || !q.empty();});
        if(q.empty()) return false;
        v=std::move(q.front()); q.pop_front(); writable.notify_one(); return true;
    }
    bool try_pop(T& v) {
        std::lock_guard<std::mutex> l(m);
        if(q.empty()) return false;
        v=std::move(q.front()); q.pop_front(); writable.notify_one(); return true;
    }
    bool pop_until(T& v,Clock::time_point deadline) {
        std::unique_lock<std::mutex> l(m);
        readable.wait_until(l,deadline,[&]{return closed || !q.empty();});
        if(q.empty()) return false;
        v=std::move(q.front()); q.pop_front(); writable.notify_one(); return true;
    }
    void close() {
        std::lock_guard<std::mutex> l(m);
        closed=true; readable.notify_all(); writable.notify_all();
    }
};
struct TimedRecord { Record record; Clock::time_point admitted; };
struct Scored { Record record; Result result; };
struct Batch {
    std::array<Record,batch_size> input{};
    std::array<Result,batch_size> output{};
    unsigned n=0;
    bool submitted=false;
    Clock::time_point first_admitted;
};
static unsigned cpu_score(const Record& r) {
    unsigned score=0;
    const char* words[]={"gpu","cuda","vulkan","model","kernel"};
    for(unsigned i=0;i<r.length;i++)
        for(auto w:words) {
            auto n=std::strlen(w);
            if(i+n<=r.length && std::memcmp(r.text+i,w,n)==0) ++score;
        }
    return score;
}
static Record make_record(std::uint64_t seq,const std::string& line) {
    Record r{}; r.sequence=seq;
    r.length=static_cast<unsigned>(std::min(line.size(),std::size_t(capacity)));
    for(unsigned i=0;i<r.length;i++) {
        char c=line[i];
        r.text[i]=(c>='A'&&c<='Z')?char(c-'A'+'a'):c;
    }
    return r;
}
static Continuation enrich(const Scored& item) {
    std::uint64_t digest=14695981039346656037ull;
    for(unsigned i=0;i<item.record.length;i++)
        digest=(digest ^ static_cast<unsigned char>(item.record.text[i]))*1099511628211ull;
    return {item.record.sequence,digest,item.result.score};
}
int main(int argc,char** argv) {
    bool gpu=false, quiet=false, show_all=false, escalate_all=false;
    bool publish_gpu=false, surface=false;
    unsigned hold_ms=3000;
    unsigned slots=max_slots, cpu_delay=0;
    std::uint64_t synthetic=0;
    try {
        for(int i=1;i<argc;i++) {
            std::string a=argv[i];
            if(a=="--gpu") gpu=true;
            else if(a=="--publish-gpu") { gpu=true; publish_gpu=true; }
            else if(a=="--surface") { gpu=true; publish_gpu=true; surface=true; }
            else if(a=="--surface-hold-ms" && i+1<argc) {
                auto v=std::stoull(argv[++i]);
                if(v>600000) throw std::runtime_error("--surface-hold-ms must be <= 600000");
                hold_ms=static_cast<unsigned>(v);
            }
            else if(a=="--quiet") quiet=true;
            else if(a=="--show-all") show_all=true;
            else if(a=="--escalate-all") escalate_all=true;
            else if(a=="--slots" && i+1<argc) {
                auto v=std::stoull(argv[++i]);
                if(v<1 || v>max_slots) throw std::runtime_error("--slots must be 1..3");
                slots=static_cast<unsigned>(v);
            }
            else if(a=="--cpu-delay-us" && i+1<argc) {
                auto v=std::stoull(argv[++i]);
                if(v>1000000) throw std::runtime_error("--cpu-delay-us must be <= 1000000");
                cpu_delay=static_cast<unsigned>(v);
            }
            else if(a=="--synthetic" && i+1<argc) synthetic=std::stoull(argv[++i]);
            else throw std::runtime_error("usage: roots-current [--gpu] [--publish-gpu] [--surface] [--surface-hold-ms N] [--quiet] [--show-all] [--escalate-all] [--slots 1..3] [--cpu-delay-us N] [--synthetic COUNT]");
        }
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
#ifndef FABRIC_CUDA
    if(gpu) {std::cerr<<"CUDA backend not built\n"; return 2;}
#endif
#ifndef FABRIC_SURFACE
    if(surface) {std::cerr<<"Native Windows surface not built\n"; return 2;}
#endif
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
#ifdef FABRIC_CUDA
    if(publish_gpu && !gpu_publication_init()) {
        std::cerr<<"GPU publication initialization failed\n"; return 2;
    }
#endif
    SurfaceMetrics surface_metrics;
    std::atomic<bool> finished{false};
    std::thread surface_worker;
#ifdef FABRIC_SURFACE
    if(surface) {
        std::promise<bool> ready;
        auto status=ready.get_future();
        surface_worker=std::thread(run_surface,std::ref(finished),hold_ms,std::move(ready),std::ref(surface_metrics));
        if(!status.get()) {
            surface_worker.join(); gpu_publication_release();
            std::cerr<<"Surface initialization failed\n"; return 2;
        }
    }
#endif
    Queue<TimedRecord> ingress(4096);
    Queue<Scored> cpu(4096);
    Queue<Continuation> resume(4096);
    std::atomic<std::uint64_t> received{0}, filtered{0}, scored{0}, escalated{0}, continued{0},
        resumed{0}, gpu_resumed{0}, batches{0}, gpu_batches{0}, resume_batches{0},
        failures{0}, mismatch{0}, gpu_bytes{0};
    unsigned peak_inflight=0;
    // One latency sample per batch (oldest admitted record, through score completion).
    std::vector<double> latency;
    auto start=Clock::now();
    std::mutex render;
    auto publish=[&](const Scored& e,const char* kind) {
        if(quiet) return;
        std::lock_guard<std::mutex> lock(render);
        std::cout<<kind<<"\t"<<e.record.sequence<<"\t"<<e.result.score<<"\t";
        std::cout.write(e.record.text,e.record.length);
        std::cout<<"\n"<<std::flush;
    };
    std::thread return_worker([&] {
        std::array<Continuation,batch_size> in{};
        std::array<Completion,batch_size> out{};
        bool gpu_ok=gpu;
        while(resume.pop(in[0])) {
            unsigned n=1;
            auto deadline=Clock::now()+std::chrono::microseconds(100);
            while(n<batch_size && resume.pop_until(in[n],deadline)) ++n;
            bool done=false;
#ifdef FABRIC_CUDA
            if(gpu_ok) {
                done=gpu_resume(in.data(),out.data(),n);
                if(!done) {++failures; gpu_ok=false;}
                else {gpu_resumed+=n; gpu_bytes+=n*(sizeof(Continuation)+sizeof(Completion));}
            }
#endif
            if(!done) for(unsigned i=0;i<n;i++) out[i]={in[i].sequence,resume_value(in[i])};
            ++resume_batches;
            for(unsigned i=0;i<n;i++) {
                if(out[i].sequence!=in[i].sequence || out[i].value!=resume_value(in[i])) ++mismatch;
                else ++resumed;
                if(!quiet) {
                    std::lock_guard<std::mutex> lock(render);
                    std::cout<<(done?"gpu-resume":"cpu-resume")<<"\t"<<out[i].sequence<<"\t"
                             <<out[i].value<<"\n"<<std::flush;
                }
            }
        }
    });
    std::thread worker([&] {
        Scored item{};
        while(cpu.pop(item)) {
            if(cpu_delay) std::this_thread::sleep_for(std::chrono::microseconds(cpu_delay));
            auto continuation=enrich(item);
            ++continued; publish(item,"cpu-continuation");
            resume.push(continuation);
        }
        resume.close();
    });
    std::thread scorer([&] {
        std::array<Batch,max_slots> work{};
        std::deque<unsigned> pending;
        unsigned next=0;
        bool gpu_ok=gpu;
        auto complete=[&] {
            unsigned slot=pending.front(); pending.pop_front();
            auto& b=work[slot];
            bool done=false;
#ifdef FABRIC_CUDA
            if(b.submitted) {
                done=gpu_collect(slot,b.output.data(),b.n);
                if(!done) {++failures; gpu_ok=false;}
                else {++gpu_batches; gpu_bytes+=b.n*(sizeof(Record)+sizeof(Result));}
            }
#endif
            if(!done) for(unsigned i=0;i<b.n;i++) b.output[i]={cpu_score(b.input[i]),b.input[i].sequence};
            if(latency.size()<1000000)
                latency.push_back(std::chrono::duration<double,std::micro>(Clock::now()-b.first_admitted).count());
            ++batches;
            for(unsigned i=0;i<b.n;i++) {
                ++scored;
                if(b.output[i].sequence!=b.input[i].sequence) {++mismatch; continue;}
                if(b.output[i].score) ++filtered;
                Scored item{b.input[i],b.output[i]};
                if(item.result.score || show_all) publish(item,item.result.score?"match":"event");
                if(item.result.score>=2 || escalate_all) {++escalated; cpu.push(item);}
            }
            b.submitted=false;
        };
        for(;;) {
            if(pending.size()==slots) complete();
            TimedRecord item{};
            if(pending.empty()) {
                if(!ingress.pop(item)) break;
            } else if(!ingress.try_pop(item)) {
                // Never wait for the next source event while GPU results are pending.
                complete(); continue;
            }
            auto& b=work[next];
            b.n=1; b.input[0]=item.record; b.first_admitted=item.admitted;
            while(b.n<batch_size && ingress.try_pop(item)) b.input[b.n++]=item.record;
#ifdef FABRIC_CUDA
            if(gpu_ok) {
                b.submitted=gpu_submit(next,b.input.data(),b.n);
                if(!b.submitted) {++failures; gpu_ok=false;}
            }
#endif
            pending.push_back(next);
            unsigned inflight=0;
            for(auto s:pending) if(work[s].submitted) ++inflight;
            peak_inflight=std::max(peak_inflight,inflight);
            next=(next+1)%slots;
            if(!b.submitted) complete();
        }
        while(!pending.empty()) complete();
        cpu.close();
    });
    auto admit=[&](const std::string& line) {
        ingress.push({make_record(received.load()+1,line),Clock::now()}); ++received;
    };
    if(synthetic) {
        for(std::uint64_t i=0;i<synthetic;i++) {
            const char* line=i%10==0?"GPU CUDA kernel model update":i%3==0?"Vulkan pipeline update":"ordinary website update";
            admit(line);
        }
    } else {
        std::string line;
        bool first=true;
        while(std::getline(std::cin,line)) {
            if(first && line.compare(0,3,"\xEF\xBB\xBF")==0) line.erase(0,3);
            first=false;
            if(!line.empty() && line.back()=='\r') line.pop_back();
            admit(line);
        }
    }
    ingress.close(); scorer.join(); worker.join(); return_worker.join();
    double sec=std::chrono::duration<double>(Clock::now()-start).count();
    finished.store(true);
    if(surface_worker.joinable()) surface_worker.join();
    PublicationTotals totals;
    bool publication_ok=true;
#ifdef FABRIC_CUDA
    if(publish_gpu) {
        publication_ok=gpu_publication_read(totals) &&
            totals.scored==scored.load() && totals.matched==filtered.load() && totals.resumed==gpu_resumed.load();
        gpu_publication_release();
    }
#endif
    std::sort(latency.begin(),latency.end());
    auto pct=[&](double p) {return latency.empty()?0.0:latency[static_cast<std::size_t>(p*(latency.size()-1))];};
    std::cerr<<"received="<<received<<" scored="<<scored<<" matched="<<filtered
             <<" escalated="<<escalated<<" cpu_continuations="<<continued
             <<" resumed="<<resumed<<" gpu_resumed="<<gpu_resumed
             <<" batches="<<batches<<" gpu_batches="<<gpu_batches<<" resume_batches="<<resume_batches
             <<" peak_gpu_inflight="<<peak_inflight<<" gpu_bytes="<<gpu_bytes
             <<" gpu_failures="<<failures<<" mismatches="<<mismatch
             <<" score_batch_latency_us_p50="<<pct(.5)<<" p95="<<pct(.95)<<" p99="<<pct(.99)
             <<" latency_samples="<<latency.size()<<" seconds="<<sec
             <<" events_per_sec="<<(sec>0?received.load()/sec:0)<<"\n";
    if(publish_gpu) {
        std::cerr<<"gpu_publication_scored="<<totals.scored<<" gpu_publication_matched="<<totals.matched
                 <<" gpu_publication_resumed="<<totals.resumed<<" gpu_publication_verified="<<(publication_ok?1:0)
                 <<" score_bins=";
        for(unsigned i=0;i<publication_bins;i++) std::cerr<<(i?",":"")<<totals.bins[i];
        std::cerr<<"\n";
    }
    if(surface) std::cerr<<"surface_frames="<<surface_metrics.frames<<" surface_errors="<<surface_metrics.errors
        <<" surface_frame_ms_avg="<<(surface_metrics.frames?surface_metrics.frame_ms_total/surface_metrics.frames:0)
        <<" surface_pixel_readback_bytes=0\n";
    return failures || mismatch || !publication_ok || surface_metrics.errors ||
           received!=scored || escalated!=continued || continued!=resumed ? 1:0;
}
