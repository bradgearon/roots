#pragma once
// Read-only saturation diagnostic. Never rewrites cache files or verifies model data.
#ifdef _WIN32
#include "striped-storage.h"
#include <cstring>
#include <iostream>

namespace roots::memory::striped {
struct saturation_result {
    size_t lane=0;
    bytes completed=0,requests=0,peak_bytes=0;
    size_t peak=0,depth=0;
    double ms=0,submit_ms=0,wait_ms=0,completion_ms=0,copy_ms=0;
    double setup_ms=0;
};
inline void probe_saturation(const layout& m,bytes sample,const std::string& selected,
                             size_t depth,size_t chunk_kib,const std::string& mode) {
    const bool batched=mode=="batched",staged=mode=="staged";
    const bytes budget=batched?64*mib:256*mib;
    if (!batched&&!staged&&mode!="direct") throw std::invalid_argument("mode direct|staged|batched");
    if (!sample||sample>4*1024*mib||!depth||depth>wds_nvme::max_depth||
        chunk_kib<4||chunk_kib>64*1024||depth>budget/(chunk_kib*1024))
        throw std::invalid_argument("sample 1..4 GiB bytes; depth 1..32; chunk 4..65536 KiB; depth*chunk <= mode budget");
    const size_t chunk=chunk_kib*1024;
    auto lengths=validate(m);
    std::vector<size_t> lanes;
    if (selected=="all") {
        for (size_t i=0;i<m.files.size();++i) lanes.push_back(i);
    } else {
        size_t used=0;
        const auto i=std::stoull(selected,&used);
        if (used!=selected.size()||i>=m.files.size()) throw std::invalid_argument("lane index");
        lanes.push_back(static_cast<size_t>(i));
    }
    struct prepared {
        size_t lane,alignment;
        bytes count,capacity;
        std::unique_ptr<file> in;
        std::unique_ptr<scratch> target;
        double setup_ms;
    };
    std::vector<prepared> work;
    bytes total_capacity=0;
    for (auto lane:lanes) {
        const auto begin=std::chrono::steady_clock::now();
        if (!fs::is_regular_file(m.files[lane])||fs::file_size(m.files[lane])!=lengths[lane])
            throw std::runtime_error("shard missing or wrong length");
        auto in=std::make_unique<file>(m.files[lane],false);
        const auto alignment=in->alignment();
        if (!alignment||chunk%alignment||in->unbuffered_handle()==INVALID_HANDLE_VALUE)
            throw std::runtime_error("unbuffered alignment unavailable on lane "+std::to_string(lane));
        const bytes count=std::min(sample,lengths[lane])/alignment*alignment;
        if (!count) throw std::runtime_error("empty aligned sample");
        const bytes capacity=batched?std::min(count,budget):count;
        // This is a diagnostic, not the production loader. Keep the full
        // destination in RAM to eliminate forced 64 MiB queue drains.
        if (capacity>8*1024*mib-total_capacity) throw std::runtime_error("probe RAM budget exceeds 8 GiB");
        total_capacity+=capacity;
        auto target=std::make_unique<scratch>(capacity);
        // Touch anonymous destination RAM before the timed section, NOT
        // model data. Report this setup separately from read throughput.
        std::memset(target->data(),0,host_size(capacity));
        const double setup=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        work.push_back({lane,alignment,count,capacity,std::move(in),std::move(target),setup});
    }
    std::promise<void> start_signal;
    const auto gate=start_signal.get_future().share();
    std::vector<std::future<saturation_result>> jobs;
    jobs.reserve(work.size());
    try {
        for (size_t i=0;i<work.size();++i) {
            jobs.push_back(std::async(std::launch::async,[&,i,gate](){
                auto & w=work[i];
                wds_nvme::queue queue;
                const wds_nvme::settings cfg{depth,chunk,host_size(budget),staged,staged,false};
                saturation_result r; r.lane=w.lane;r.setup_ms=w.setup_ms;
                gate.wait();
                const auto begin=std::chrono::steady_clock::now();
                while (r.completed<w.count) {
                    const auto n=std::min(w.count-r.completed,w.capacity);
                    wds_nvme::stats s{};
                    if (!queue.run(w.in->unbuffered_handle(),r.completed,w.target->data(),
                                   host_size(n),w.alignment,cfg,s)||s.completed!=n)
                        throw std::runtime_error("unbuffered probe failed lane="+std::to_string(w.lane)+" error="+std::to_string(s.error));
                    r.completed+=s.completed;r.requests+=s.requests;
                    r.peak=std::max(r.peak,s.peak_pending);r.peak_bytes=std::max<bytes>(r.peak_bytes,s.peak_pending_bytes);
                    r.depth=std::max(r.depth,s.effective_depth);
                    r.submit_ms+=s.submit_ms;r.wait_ms+=s.wait_ms;r.completion_ms+=s.completion_ms;r.copy_ms+=s.copy_ms;
                }
                r.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                return r;
            }));
        }
    } catch (...) { start_signal.set_value();throw; }
    const auto begin=std::chrono::steady_clock::now();
    start_signal.set_value();
    std::vector<saturation_result> results;
    std::exception_ptr failure;
    for (auto & job:jobs) try { results.push_back(job.get()); }
        catch (...) { if (!failure) failure=std::current_exception(); }
    const double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    if (failure) std::rethrow_exception(failure);
    bytes total=0;
    for (const auto & r:results) {
        total+=r.completed;
        std::cout<<"saturation lane="<<r.lane<<" bytes="<<r.completed<<" elapsed_ms="<<r.ms
            <<" GBps="<<(r.ms?r.completed/r.ms/1e6:0)
            <<" requests="<<r.requests<<" effective_depth="<<r.depth<<" peak_pending="<<r.peak
            <<" peak_pending_bytes="<<r.peak_bytes<<" setup_ms="<<r.setup_ms
            <<" submit_ms="<<r.submit_ms<<" wait_ms="<<r.wait_ms<<" completion_ms="<<r.completion_ms
            <<" copy_ms="<<r.copy_ms<<" path="<<m.files[r.lane].string()<<'\n';
    }
    std::cout<<"saturation total lanes="<<results.size()<<" bytes="<<total<<" elapsed_ms="<<wall
        <<" GBps="<<(wall?total/wall/1e6:0)<<" mode="<<mode<<" requested_depth="<<depth
        <<" chunk_kib="<<chunk_kib<<" scratch_bytes="<<total_capacity<<std::endl;
}
}
#endif
