#pragma once
// Select the actual resident memory endpoint, not merely the faster of
// two compute paths accessing potentially uncached Vulkan memory.
#include "roots/gguf.hpp"
#include "roots/projection.hpp"
#include "roots/rax-vulkan.hpp"
#include <iostream>
namespace roots::runtime::plamo {
struct ProbeResult{
    std::array<double,2> ms{};
    std::array<std::vector<float>,2> output;
};
inline ProbeResult projection_probe(const GgufDirectory& model,const GgufDirectory::Tensor& spec,
        memory::fabric& f,const std::string& endpoint,mixed::TensorProvider& provider,
        const std::string& weights_endpoint={},unsigned batch=32){
    if(!batch||batch>2048)throw std::invalid_argument("probe batch");
    const uint64_t rows=spec.rows,cols=spec.cols;
    auto w=f.allocate(weights_endpoint.empty()?endpoint:weights_endpoint,weights_endpoint.empty()?(spec.bytes+3)/4*4:spec.bytes);
    auto x=f.allocate(endpoint,batch*cols*4),y=f.allocate(endpoint,batch*rows*4);
    model.load(f,w,spec.name);
    std::vector<float> input(batch*cols);
    for(size_t i=0;i<input.size();++i)input[i]=float(int((i*37+19)%113)-56)/64.f;
    f.upload(x,input.data(),input.size()*4);
    Runtime runtime;ProbeResult result;
    for(unsigned i=0;i<2;++i){
        unsigned count=i?batch:1;
        auto op=projection(rows,cols,spec.type,count);
        std::vector<mixed::Binding> bindings{
            dma::bind(1,x,count*cols*4,false),dma::bind(2,w,spec.bytes,false),dma::bind(3,y,count*rows*4,true)};
        auto run=[&]{dma::run(runtime,f,{op},bindings,provider);};
        run(); // Exclude shader creation and first-touch faults from steady timing.
        std::array<double,3> samples{};
        for(auto& t:samples){
            auto start=std::chrono::steady_clock::now();run();
            t=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        }
        std::sort(samples.begin(),samples.end());result.ms[i]=samples[1];
        result.output[i].resize(count*rows);
        f.download(y,result.output[i].data(),result.output[i].size()*4);
    }
    return result;
}
inline bool probe_parity(const ProbeResult& a,const ProbeResult& b){
    for(unsigned i=0;i<2;++i){
        if(a.output[i].size()!=b.output[i].size())return false;
        double peak=0,error=0,energy=0,residual=0;
        for(size_t j=0;j<a.output[i].size();++j){
            double x=a.output[i][j],y=b.output[i][j],d=x-y;
            if(!std::isfinite(x)||!std::isfinite(y))return false;
            peak=std::max(peak,std::abs(x));error=std::max(error,std::abs(d));energy+=x*x;residual+=d*d;
        }
        if(error>0.0005+0.001*peak||residual>0.000001*energy+1e-8*a.output[i].size())return false;
    }
    return true;
}
inline bool prefer_vulkan(const std::filesystem::path& path,const dma::VulkanDevice& vk,
                          uint64_t budget,unsigned workers,std::ostream& log=std::clog){
    try{
        GgufDirectory dir(path);
        auto spec=dir.matrix("blk.0.ffn_up.weight");
        if(spec.rows>65536||spec.cols>65536)return false;
        const uint64_t bytes=(spec.bytes+3)/4*4+32*(spec.rows+spec.cols)*4;
        if(bytes>budget||bytes>vk.heap_bytes())return false;
        log<<"roots_plamo_device_probe=yes tensor="<<spec.name<<" rows="<<spec.rows<<" cols="<<spec.cols
           <<" prefill_batch=32"<<std::endl;
        ProbeResult cpu,gpu;
        {
            memory::fabric f;dma::map_ram(f,"ram",bytes);MixedRaxCpuProvider p(workers);
            cpu=projection_probe(dir,spec,f,"ram",p);
        }
        {
            memory::fabric f;vk.map(f,"vk",bytes);dma::MixedRaxVulkanProvider p(vk,"vk",true,workers);
            gpu=projection_probe(dir,spec,f,"vk",p);
            if(p.gpu_calls()!=8){log<<"roots_plamo_device_probe_gpu_unsupported=yes"<<std::endl;return false;}
        }
        bool parity=probe_parity(cpu,gpu);
        // Typical interactive translation: one prompt batch followed by
        // multiple single-token steps. Require an actual margin over RAM.
        double cpu_total=cpu.ms[1]+8*cpu.ms[0],gpu_total=gpu.ms[1]+8*gpu.ms[0];
        bool use=parity&&gpu_total<0.85*cpu_total;
        log<<"roots_plamo_device_choice="<<(use?"vulkan":"cpu")
           <<" cpu_decode_ms="<<cpu.ms[0]<<" gpu_decode_ms="<<gpu.ms[0]
           <<" cpu_prefill32_ms="<<cpu.ms[1]<<" gpu_prefill32_ms="<<gpu.ms[1]
           <<" parity="<<(parity?"yes":"no")<<std::endl;
        return use;
    }catch(const std::exception& e){
        log<<"roots_plamo_device_probe_failed="<<e.what()<<" selected=cpu"<<std::endl;return false;
    }
}
}
