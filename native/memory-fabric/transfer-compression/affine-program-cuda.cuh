#pragma once
#include "affine-program.h"
#include "affine-cuda.cuh"
#include <chrono>
namespace roots::memory::affine::program {
struct gpu_execution {std::unique_ptr<device_tensor> output;std::vector<trace> stages;};
class session {
    plan plan_;
    std::vector<route> selected_;
    std::vector<bool> tuned_;
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    static std::unique_ptr<device_tensor> split(const device_result& a,repack_op op,const stage& s,cudaStream_t stream){
        if(s.bounded)return std::unique_ptr<device_tensor>(new device_tensor(device_tensor::repack_bounded(a,op,s.budget,stream)));
        return std::unique_ptr<device_tensor>(new device_tensor(device_tensor::repack_exact(a,op,stream)));
    }
    static std::unique_ptr<device_tensor> fused(const device_tensor& w,const device_tensor& x,repack_op op,const stage& s,cudaStream_t stream){
        if(s.bounded)return std::unique_ptr<device_tensor>(new device_tensor(w.matvec_packed_bounded(s.rows,s.k,x,op,s.budget,stream)));
        return std::unique_ptr<device_tensor>(new device_tensor(w.matvec_packed(s.rows,s.k,x,op,stream)));
    }
public:
    explicit session(plan p):plan_(std::move(p)),selected_(plan_.stages().size(),route::split),tuned_(plan_.stages().size(),false){}
    // Calibration is opt-in. Reuse per-stage preference within this session;
    // no claim that timings transfer to different hardware or workloads.
    gpu_execution execute(const std::vector<const device_tensor*>& weights,const device_tensor& input,cudaStream_t stream,bool calibrate=false){
        if(input.count()!=plan_.input()||weights.size()!=plan_.stages().size())throw std::invalid_argument("RAG1 GPU binding extent");
        for(size_t i=0;i<weights.size();++i)
            if(!weights[i]||weights[i]->count()!=u64(plan_.stages()[i].rows)*plan_.stages()[i].k)
                throw std::invalid_argument("RAG1 GPU weight binding");
        const device_tensor* previous=&input;
        std::unique_ptr<device_tensor> resident;std::vector<trace> traces;
        for(size_t i=0;i<weights.size();++i){
            const auto s=plan_.stages()[i];const auto& w=*weights[i];const auto& x=*previous;
            const int source=w.transform().get().exponent+x.transform().get().exponent;
            const double error=product_error_bound(w.transform(),x.transform(),s.k);
            auto ops=candidates(s,source,error);
            auto backend=s.backend==route::automatic?selected_[i]:s.backend;
            std::unique_ptr<device_tensor> next;trace t;repack_op chosen{};
            // Split search reuses a single accumulator across candidate
            // grids; fused search avoids global accumulator allocation.
            if(backend==route::fused){
                for(auto op:ops){
                    ++t.attempts;
                    try{next=fused(w,x,op,s,stream);}
                    catch(const std::invalid_argument&){continue;}
                    if(next){chosen=op;break;}
                }
            }else{
                auto a=w.matvec(s.rows,s.k,x,stream);
                for(auto op:ops){
                    ++t.attempts;
                    try{next=split(a,op,s,stream);}
                    catch(const std::invalid_argument&){continue;}
                    if(next){chosen=op;break;}
                }
            }
            if(!next)throw std::invalid_argument("RAG1 GPU no representable output grid");
            t.backend=backend;t.exponent=chosen.exponent;t.bytes=next->resident_bytes();t.absolute_error=next->error_bound();
            if(calibrate&&s.backend==route::automatic&&!tuned_[i]){
                // Compare three retired calls after one untimed warmup.
                // No payload readback. Same exponent and policy in both.
                auto measure=[&](route r){
                    std::vector<double> times;
                    for(int j=0;j<4;++j){
                        auto begin=clock::now();
                        auto probe=r==route::fused?fused(w,x,chosen,s,stream):split(w.matvec(s.rows,s.k,x,stream),chosen,s,stream);
                        const double elapsed=ms(begin);
                        if(probe->resident_bytes()!=t.bytes||probe->error_bound()!=t.absolute_error)
                            throw std::runtime_error("RAG1 calibration output metadata mismatch");
                        if(j)times.push_back(elapsed);
                    }
                    std::sort(times.begin(),times.end());return times[1];
                };
                t.split_ms=measure(route::split);t.fused_ms=measure(route::fused);
                selected_[i]=t.fused_ms<t.split_ms*0.95?route::fused:route::split;
                tuned_[i]=true;
            }
            resident=std::move(next);previous=resident.get();traces.push_back(t);
        }
        return {std::move(resident),std::move(traces)};
    }
};
}
