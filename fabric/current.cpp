#include "record.h"
#include <algorithm>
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

using namespace fabric;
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
    void close() {
        std::lock_guard<std::mutex> l(m);
        closed=true; readable.notify_all(); writable.notify_all();
    }
};
struct Scored { Record record; Result result; };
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
int main(int argc,char** argv) {
    bool gpu=false, quiet=false; std::uint64_t synthetic=0;
    try {
        for(int i=1;i<argc;i++) {
            std::string a=argv[i];
            if(a=="--gpu") gpu=true;
            else if(a=="--quiet") quiet=true;
            else if(a=="--synthetic" && i+1<argc) synthetic=std::stoull(argv[++i]);
            else throw std::runtime_error("usage: roots-current [--gpu] [--quiet] [--synthetic COUNT]");
        }
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
#ifndef FABRIC_CUDA
    if(gpu) {std::cerr<<"CUDA backend not built\n"; return 2;}
#endif
    Queue<Record> ingress(4096);
    Queue<Scored> cpu(1024);
    std::atomic<std::uint64_t> received{0}, filtered{0}, continued{0}, batches{0}, gpu_batches{0};
    auto start=std::chrono::steady_clock::now();
    std::mutex render;
    auto publish=[&](const Scored& e,const char* kind) {
        if(quiet) return;
        std::lock_guard<std::mutex> lock(render);
        std::cout<<kind<<"\t"<<e.record.sequence<<"\t"<<e.result.score<<"\t";
        std::cout.write(e.record.text,e.record.length);
        std::cout<<"\n"<<std::flush;
    };
    std::thread worker([&] {
        Scored item{};
        while(cpu.pop(item)) {
            // Placeholder for robust parsing, enrichment, or a MEOW continuation.
            // Echo an observation, not an LLM-generated thought.
            ++continued; publish(item,"cpu-continuation");
        }
    });
    std::thread scorer([&] {
        std::vector<Record> batch(batch_size);
        std::vector<Result> results(batch_size);
        while(ingress.pop(batch[0])) {
            unsigned n=1;
            while(n<batch_size && ingress.try_pop(batch[n])) ++n;
            bool done=false;
#ifdef FABRIC_CUDA
            if(gpu) {
                done=gpu_score(batch.data(),results.data(),n);
                if(!done) { std::cerr<<"CUDA scoring failed; switching to CPU\n"; gpu=false; }
                else ++gpu_batches;
            }
#endif
            if(!done) for(unsigned i=0;i<n;i++) results[i].score=cpu_score(batch[i]);
            ++batches;
            for(unsigned i=0;i<n;i++) {
                if(!results[i].score) continue;
                ++filtered;
                Scored item{batch[i],results[i]};
                publish(item,"match");
                if(item.result.score>=2) cpu.push(item);
            }
        }
        cpu.close();
    });
    if(synthetic) {
        for(std::uint64_t i=0;i<synthetic;i++) {
            const char* line=i%10==0?"GPU CUDA kernel model update":i%3==0?"Vulkan pipeline update":"ordinary website update";
            ingress.push(make_record(i+1,line)); ++received;
        }
    } else {
        std::string line;
        while(std::getline(std::cin,line)) {
            ingress.push(make_record(received.load()+1,line)); ++received;
        }
    }
    ingress.close(); scorer.join(); worker.join();
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cerr<<"received="<<received<<" matched="<<filtered<<" cpu_continuations="<<continued
             <<" batches="<<batches<<" gpu_batches="<<gpu_batches<<" seconds="<<sec
             <<" events_per_sec="<<(sec>0?received.load()/sec:0)<<"\n";
}
