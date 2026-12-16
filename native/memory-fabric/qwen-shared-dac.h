#pragma once
#include "qwen-dac-graph.h"
#include "tensor-cuda-executor.h"
#include <array>
#include <algorithm>
#include <memory>
#include <iostream>
#include <filesystem>
#include <cstdlib>
namespace roots::memory::compute::tensor::audio {
// Each shape has its own logical tensor IDs. Sequential replays share the
// full-shape immutable weights and compatible scratch ranges. The input is
// bound directly to the codec output allocation in the same fabric/context.
class shared_dac {
    struct fixture {
        t::program p;
        std::vector<std::vector<float>> data;
        std::vector<uint64_t> extent;
        std::vector<bool> writable;
        uint16_t add(uint64_t rows,uint64_t cols,std::vector<float> values={}){
            dac_require(rows&&cols&&rows<=t::max_work/cols&&p.registers.size()<p.register_budget&&p.registers.size()<t::none,"shared DAC geometry");
            const uint64_t n=rows*cols;
            const auto id=uint16_t(p.registers.size());
            const bool write=values.empty();
            dac_require(write||values.size()==n,"shared DAC constant extent");
            p.registers.push_back({{data.size()+1,0,n*4},t::dtype::f32,2,{rows,cols,0,0}});
            extent.push_back(n*4);writable.push_back(write);data.push_back(std::move(values));
            return id;
        }
    };
    struct route {
        fixture f;
        dac_graph_result plan{};
        t::program scheduled;
        std::vector<bool> reuse_full;
        std::vector<address> storage;
        std::vector<t::cuda_binding> bindings;
        t::cuda_executor::prepared_graph graphs[2];
        unsigned selected=0;
    };
    std::vector<std::unique_ptr<route>> routes_;
    uint64_t logical_bytes_=0,allocated_bytes_=0,reused_bytes_=0;
    fabric* mem_=nullptr;
    t::cuda_executor* exec_=nullptr;
    address latent_{};
    static size_t object(const route& r,uint16_t reg){return size_t(t::reg(r.f.p,reg).address.object-1);}
    address location(const route& r,uint16_t reg)const{
        return fabric::offset(r.storage.at(object(r,reg)),t::reg(r.f.p,reg).address.offset);
    }
    t::cuda_stats launch(route& r,unsigned choice){
        t::cuda_stats stats{};
        t::execution_options opts;opts.graph=true;opts.graph_cache_limit=32;opts.audio_f32_tiles=choice==1;
        auto& g=r.graphs[choice];
        if(!g.ready()||!exec_->replay(*mem_,g,stats))
            stats=exec_->execute(*mem_,r.scheduled,r.bindings,t::cuda_route::compiled,true,opts,nullptr,&g);
        dac_require(g.ready()&&!stats.payload_h2d&&!stats.payload_d2h,"shared DAC graph replay");
        return stats;
    }
    bool parity(const route& r){
        for(size_t i=0;i<r.plan.taps.size();++i){
            auto reg=r.plan.taps[i];const auto& want=r.plan.expected[i];
            std::vector<float> got(want.size());
            mem_->download(location(r,reg),got.data(),got.size()*4);
            for(size_t j=0;j<got.size();++j)
                if(!std::isfinite(got[j])||std::abs(got[j]-want[j])>.015f+.01f*std::abs(want[j]))return false;
        }
        return true;
    }
public:
    shared_dac()=default;
    void add(const char* path,uint32_t active_rows=0){
        auto r=std::make_unique<route>();
        r->plan=build_dac_graph(r->f,path,true,active_rows);
        dac_require(r->plan.upsample,"shared DAC requires complete upsample fixture");
        for(auto n:r->f.extent)logical_bytes_+=n;
        r->scheduled=t::schedule_subgraph(r->f.p);
        (void)t::validate(r->scheduled);
        r->reuse_full.resize(r->f.data.size(),false);
        if(!routes_.empty()){
            const auto& full=*routes_.front();
            dac_require(r->plan.rows<full.plan.rows,"shared DAC full shape must be first");
            for(size_t i=0;i<r->f.data.size()&&i<full.f.data.size();++i){
                if(i==object(*r,r->plan.input)||i==object(full,full.plan.input)||
                   r->f.writable[i]!=full.f.writable[i]||r->f.extent[i]>full.f.extent[i])continue;
                // Read-only values may share the exact matching prefix of a
                // larger constant. Release duplicate host weights immediately.
                if(r->f.writable[i]||std::memcmp(r->f.data[i].data(),full.f.data[i].data(),size_t(r->f.extent[i]))==0){
                    r->reuse_full[i]=true;
                    std::vector<float>().swap(r->f.data[i]);
                }
            }
        }
        routes_.push_back(std::move(r));
    }
    uint64_t budget()const{return logical_bytes_;}
    void bind(fabric& mem,address latent,uint64_t rows){
        dac_require(!routes_.empty()&&!mem_,"shared DAC bind state");
        mem_=&mem;latent_=latent;
        // Largest shape owns the backing allocation. Smaller graphs may
        // alias a compatible immutable slot or a retired scratch slot.
        std::sort(routes_.begin(),routes_.end(),[](const auto& a,const auto& b){return a->plan.rows>b->plan.rows;});
        dac_require(routes_[0]->plan.rows==rows&&mem.remaining(latent)>=rows*1024*4,"codec/DAC shared extent");
        for(size_t k=0;k<routes_.size();++k){
            auto& r=*routes_[k];auto& full=*routes_[0];
            dac_require(k==0||r.plan.rows<routes_[k-1]->plan.rows,"duplicate shared DAC shape");
            const auto input=object(r,r.plan.input);
            for(size_t i=0;i<r.f.data.size();++i){
                auto n=r.f.extent[i];address addr{};bool reused=false;
                if(i==input){addr=latent_;reused=true;}
                else if(k&&r.reuse_full[i]){addr=full.storage.at(i);reused=true;}
                if(!reused){
                    addr=mem.allocate("gpu",n);allocated_bytes_+=n;
                    if(!r.f.writable[i])mem.upload(addr,r.f.data[i].data(),size_t(n));
                }else reused_bytes_+=n;
                r.storage.push_back(addr);
                r.bindings.push_back({i+1,addr,n,r.f.writable[i]});
            }
        }
        std::cerr<<"qwen_shared_dac_storage=yes graphs="<<routes_.size()<<" logical_bytes="<<logical_bytes_
                 <<" allocated_bytes="<<allocated_bytes_<<" reused_bytes="<<reused_bytes_<<" latent_alias=yes\n";
    }
    void qualify(t::cuda_executor& exec,const native_cuda_context& ctx){
        dac_require(mem_&&!exec_,"shared DAC qualify state");exec_=&exec;
        // The controller scopes this profile to the exact executable and
        // fixture fingerprints. Device/driver and shape are checked here.
        std::filesystem::path profile;
        std::string signature;
        if(const char* value=std::getenv("ROOTS_AUDIO_DAC_PROFILE")){
            profile=std::filesystem::u8path(value);
            native_cuda_context::scope scope(ctx);
            CUdevice device{};CUuuid uuid{};int driver=0;
            native_cuda_check(cuCtxGetDevice(&device),"shared DAC profile device");
            native_cuda_check(cuDeviceGetUuid(&uuid,device),"shared DAC profile UUID");
            native_cuda_check(cuDriverGetVersion(&driver),"shared DAC profile driver");
            signature="RQSDAC1-"+std::to_string(driver)+"-";
            constexpr char hex[]="0123456789abcdef";
            for(unsigned char ch:uuid.bytes){signature+=hex[ch>>4];signature+=hex[ch&15];}
        }
        for(auto& entry:routes_){
            auto& r=*entry;
            const auto& input=r.f.data[object(r,r.plan.input)];
            mem_->upload(latent_,input.data(),input.size()*4);
            std::filesystem::path shape_profile;
            bool cached=false;
            if(!profile.empty()){
                shape_profile=profile;
                shape_profile+=std::string(".")+std::to_string(r.plan.rows);
                std::ifstream in(shape_profile);
                std::string key,choice,extra;
                if(in>>key>>choice&&key==signature&&(choice=="tiled"||choice=="baseline")&&!(in>>extra)){
                    r.selected=choice=="tiled"?1:0;
                    const auto stats=launch(r,r.selected);
                    cached=(!r.selected||stats.audio_f32_tile_launches)&&parity(r);
                    if(cached){
                        const auto warm=launch(r,r.selected);
                        std::cerr<<"qwen_shared_dac_shape_ready=yes rows="<<r.plan.rows<<" selected="<<choice
                                 <<" cache=hit kernel_ms="<<warm.kernel_ms<<" parity=yes\n";
                        continue;
                    }
                }
            }
            launch(r,0);dac_require(parity(r),"shared DAC baseline numerical mismatch");
            const auto tiled=launch(r,1);
            const bool tiled_ok=tiled.audio_f32_tile_launches&&parity(r);
            auto median=[&](unsigned choice){
                std::array<double,3> times{};for(auto& v:times)v=launch(r,choice).kernel_ms;
                std::sort(times.begin(),times.end());return times[1];
            };
            const auto baseline=median(0);const auto tiled_ms=tiled_ok?median(1):0.;
            r.selected=tiled_ok&&tiled_ms<baseline*.98?1:0;
            std::cerr<<"qwen_shared_dac_shape_ready=yes rows="<<r.plan.rows<<" baseline_ms="<<baseline
                     <<" tiled_ms="<<tiled_ms<<" selected="<<(r.selected?"tiled":"baseline")<<" cache=miss parity=yes\n";
            if(!shape_profile.empty()){
                // Reject truncated/invalid records on the next launch. The
                // cached route is always requalified against the fixture.
                std::ofstream out(shape_profile,std::ios::trunc);
                if(out)out<<signature<<' '<<(r.selected?"tiled":"baseline")<<'\n';
                if(out)out.close();
                std::cerr<<"qwen_shared_dac_profile="<<(out?"saved":"unavailable")<<" rows="<<r.plan.rows<<"\n";
            }
        }
        // The original fixture values are no longer necessary after all
        // immutable deduplication and per-shape validation have completed.
        for(auto& r:routes_){r->f.data.clear();r->plan.expected.clear();}
    }
    std::string memo_route_identity()const{
        std::string result="codec-dac";
        for(const auto& r:routes_)result+="-"+std::to_string(r->plan.rows)+"-"+std::to_string(r->selected);
        return result;
    }
    uint32_t memo_output_shape(uint32_t valid)const{
        dac_require(exec_&&valid&&valid<=routes_[0]->plan.rows,"shared DAC memo frame extent");
        auto* r=routes_[0].get();
        for(const auto& candidate:routes_)if(candidate->plan.rows>=valid)r=candidate.get();
        return r->plan.rows;
    }
    uint32_t run(uint32_t valid,std::vector<float>& pcm){
        dac_require(exec_&&valid&&valid<=routes_[0]->plan.rows,"shared DAC frame extent");
        auto* r=routes_[0].get();
        for(auto& candidate:routes_)if(candidate->plan.rows>=valid)r=candidate.get();
        launch(*r,r->selected);
        pcm.resize(size_t(valid)*1920);
        mem_->download(location(*r,r->plan.output),pcm.data(),pcm.size()*4);
        for(float x:pcm)dac_require(std::isfinite(x),"shared DAC nonfinite PCM");
        return r->plan.rows;
    }
};
}
