#pragma once
// Common DAC compiler, used by the standalone oracle and resident audio pipeline.
#include "tensor-audio.h"
#include <fstream>
#include <cstring>
#include <cmath>
namespace roots::memory::compute::tensor::audio {
namespace t=roots::memory::compute::tensor;
namespace a=roots::memory::compute::tensor::audio;
inline void dac_require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct dac_graph_result {
    uint16_t input,output;
    uint32_t rows;
    bool upsample;
    std::vector<uint16_t> taps;
    std::vector<std::vector<float>> expected;
};
template<class Fixture>
inline dac_graph_result build_dac_graph(Fixture& f,const char* path,bool serve,uint32_t active_rows=0){
    std::ifstream file(path,std::ios::binary);char magic[8]{};uint32_t rows=0;
    file.read(magic,8);file.read(reinterpret_cast<char*>(&rows),4);
    const bool upsample=!std::memcmp(magic,"RFQDAC2",8);
    dac_require(bool(file)&&(upsample||!std::memcmp(magic,"RFQDAC1",8))&&rows>=1&&rows<=(serve?32:2),"invalid DAC fixture");
    auto read=[&](uint64_t n){
        dac_require(n<=t::max_work,"DAC fixture extent");std::vector<float> v(size_t(n),0.f);
        file.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*4));
        dac_require(bool(file),"truncated DAC fixture");
        for(float x:v)dac_require(std::isfinite(x),"nonfinite DAC fixture");
        return v;
    };
    const uint32_t stored_rows=rows;
    if(active_rows){dac_require(active_rows<=stored_rows,"DAC active row extent");rows=active_rows;}
    // Causal taps have a row-major prefix shared with the full fixture.
    // Reuse one on-disk fixture, including its original immutable weights.
    auto read_prefix=[&](uint64_t n){
        dac_require(n%rows==0&&n/rows<=t::max_work/stored_rows,"DAC prefix extent");
        auto v=read(n/rows*stored_rows);v.resize(size_t(n));return v;
    };
    f.p.register_budget=t::max_batch_registers;f.p.work_budget=t::max_program_work;
    std::vector<uint16_t> taps;std::vector<std::vector<float>> expected;
    auto capture=[&](uint16_t reg){taps.push_back(reg);expected.push_back(read_prefix(t::reg(f.p,reg).elements()));};
    auto bias=[&](uint16_t input,std::vector<float> b){
        auto v=t::reg(f.p,input);auto nr=v.shape[0],nc=v.shape[1];
        auto gain=f.add(1,nc,std::move(b)),ones=f.add(nr,1,std::vector<float>(nr,1)),tmp=f.add(nr,nc);
        a::emit(f.p,t::op::matmul_f32,tmp,ones,gain);a::emit(f.p,t::op::add,input,input,tmp);
        return input;
    };
    auto conv=[&](uint16_t input,uint64_t oc,uint64_t k,uint64_t dilation=1){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],ic=shape[1],pad=(k-1)*dilation;
        auto padded=f.add(nr+pad,ic),dest=f.add(nr,oc),tmp=f.add(nr,oc);
        a::emit(f.p,t::op::fill,padded);
        auto interior=a::slice(f.p,padded,pad*ic,nr*ic,nr,ic);a::emit(f.p,t::op::copy,interior,input);
        a::emit(f.p,t::op::fill,dest);
        for(uint64_t tap=0;tap<k;++tap){
            auto weight=f.add(oc,ic,read(oc*ic));
            auto src=a::slice(f.p,padded,tap*dilation*ic,nr*ic,nr,ic);
            a::emit(f.p,t::op::matmul_f32_t,tmp,src,weight);a::emit(f.p,t::op::add,dest,dest,tmp);
        }
        return bias(dest,read(oc));
    };
    auto snake=[&](uint16_t input){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],nc=shape[1];
        auto alpha=f.add(1,nc,read(nc)),beta=f.add(1,nc,read(nc));
        auto dest=f.add(nr,nc),ones=f.add(nr,1,std::vector<float>(nr,1)),at=f.add(nr,nc),bt=f.add(nr,nc);
        a::snake_beta(f.p,{input,dest,alpha,beta,ones,at,bt});return dest;
    };
    auto transconv=[&](uint16_t input,uint64_t oc,uint64_t stride,uint64_t kernel=0){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],ic=shape[1],k=kernel?kernel:2*stride;
        dac_require(k==stride||k==2*stride,"DAC transconv kernel");
        auto w=f.add(ic,k*oc,read(ic*k*oc));auto b=read(oc);
        auto tmp=f.add(nr,k*oc);
        a::emit(f.p,t::op::matmul_f32,tmp,input,w);
        uint16_t cropped=t::none;
        if(k==stride)cropped=a::slice(f.p,tmp,0,nr*stride*oc,nr*stride,oc);
        else{
            // Each projected row holds two stride-wide halves. Keep the
            // first half and add the previous row's second half; discard
            // the final overlap, exactly matching causal right trim.
            const uint64_t span=stride*oc;
            auto first=f.add(nr,span);
            a::emit(f.p,t::op::window_pack,first,tmp,t::none,float(2*span));
            if(nr>1){
                auto tail=a::slice(f.p,tmp,span,(nr-1)*2*span,nr-1,2*span);
                auto prior=f.add(nr-1,span);
                a::emit(f.p,t::op::window_pack,prior,tail,t::none,float(2*span));
                auto dest=a::slice(f.p,first,span,(nr-1)*span,nr-1,span);
                a::emit(f.p,t::op::add,dest,dest,prior);
            }
            cropped=a::slice(f.p,first,0,nr*span,nr*stride,oc);
        }
        return bias(cropped,std::move(b));
    };
    auto pointwise=[&](uint16_t input,uint64_t oc){
        auto shape=t::reg(f.p,input).shape;auto weight=f.add(oc,shape[1],read(oc*shape[1]));
        auto dest=f.add(shape[0],oc);
        a::emit(f.p,t::op::matmul_f32_t,dest,input,weight);return bias(dest,read(oc));
    };
    auto convnext=[&](uint16_t input){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],c=shape[1];
        auto padded=f.add(nr+6,c),dest=f.add(nr,c),tmp=f.add(nr,c);
        a::emit(f.p,t::op::fill,padded);
        auto interior=a::slice(f.p,padded,6*c,nr*c,nr,c);a::emit(f.p,t::op::copy,interior,input);
        a::emit(f.p,t::op::fill,dest);
        for(uint64_t j=0;j<7;++j){
            auto tap=read(c);std::vector<float> repeated;
            for(uint64_t row=0;row<nr;++row)repeated.insert(repeated.end(),tap.begin(),tap.end());
            auto w=f.add(nr,c,std::move(repeated)),src=a::slice(f.p,padded,j*c,nr*c,nr,c);
            a::emit(f.p,t::op::mul,tmp,src,w);a::emit(f.p,t::op::add,dest,dest,tmp);
        }
        dest=bias(dest,read(c));
        auto gamma=f.add(1,c,read(c)),beta=f.add(1,c,read(c));
        auto normalized=f.add(nr,c),sq=f.add(nr,c),expanded=f.add(nr,c);
        auto mean=f.add(nr,1),rt=f.add(nr,1),ones_c=f.add(1,c,std::vector<float>(c,1)),ones_t=f.add(nr,1,std::vector<float>(nr,1));
        a::layer_norm(f.p,{dest,normalized,sq,expanded,mean,rt,ones_c,ones_t,gamma,beta},1e-6f);
        auto h=pointwise(normalized,4*c);
        a::emit(f.p,t::op::gelu,h,h);h=pointwise(h,c);
        auto scale=read(c);std::vector<float> repeated;
        for(uint64_t row=0;row<nr;++row)repeated.insert(repeated.end(),scale.begin(),scale.end());
        auto gain=f.add(nr,c,std::move(repeated));
        a::emit(f.p,t::op::mul,h,h,gain);
        auto y=f.add(nr,c);a::emit(f.p,t::op::add,y,input,h);return y;
    };
    auto input=f.add(rows,1024,read_prefix(uint64_t(rows)*1024));auto x=input;
    if(upsample)for(unsigned i=0;i<2;++i){x=convnext(transconv(x,1024,2,2));capture(x);}
    x=conv(x,1536,7);capture(x);
    const uint64_t channels[]={768,384,192,96},strides[]={8,5,4,3};
    for(unsigned i=0;i<4;++i){
        auto oc=channels[i];x=transconv(snake(x),oc,strides[i]);
        for(uint64_t dilation:{1ull,3ull,9ull}){
            auto h=conv(snake(x),oc,7,dilation);h=conv(snake(h),oc,1);
            auto nr=t::reg(f.p,x).shape[0];auto dest=f.add(nr,oc);
            a::emit(f.p,t::op::add,dest,x,h);x=dest;
        }
        capture(x);
    }
    x=conv(snake(x),1,7);capture(x);
    dac_require(file.peek()==std::char_traits<char>::eof(),"trailing DAC fixture bytes");
    return {input,x,rows,upsample,std::move(taps),std::move(expected)};
}
}
