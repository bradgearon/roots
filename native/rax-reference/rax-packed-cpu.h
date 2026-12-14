#pragma once
#include "rax-reference.hpp"
#include "rax-plan.h"
#include "fixture-source.h"
#include "../memory-fabric/row-workers.h"
#include <cmath>
#include <filesystem>
#include <span>
#include <vector>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
namespace roots::rax2::cpu {
namespace fs=std::filesystem;
using roots::memory::RowWorkers;
namespace rax=roots::rax2;
inline int nibble_dot16(const uint8_t* packed,const int8_t* x,bool high,bool centered){
#ifdef __aarch64__
    uint8x16_t q=vld1q_u8(packed);
    q=high?vshrq_n_u8(q,4):vandq_u8(q,vdupq_n_u8(15));
    int8x16_t a=vreinterpretq_s8_u8(q);
    if(centered)a=vsubq_s8(a,vdupq_n_s8(8));
    const int8x16_t b=vld1q_s8(x);
    const auto lo=vmull_s8(vget_low_s8(a),vget_low_s8(b));
    const auto hi=vmull_s8(vget_high_s8(a),vget_high_s8(b));
    return vaddlvq_s16(vaddq_s16(lo,hi));
#else
    int sum=0;
    for(unsigned j=0;j<16;++j)sum+=(int((packed[j]>>(high?4:0))&15)-(centered?8:0))*int(x[j]);
    return sum;
#endif
}
struct RaxPackedWorkspace {
    std::vector<int> activation_sums;
    uint64_t calls=0;
    size_t scratch_bytes()const{return activation_sums.capacity()*sizeof(int);}
};
inline void rax_packed_project(std::span<const uint8_t> raw,unsigned rows,unsigned cols,
                              bool q4k,std::span<const int8_t> x,std::span<double> y,
                              RaxPackedWorkspace& ws,RowWorkers& workers){
    const unsigned block=q4k?256:32,stride=q4k?144:18;
    need(rows&&rows<=65536&&cols&&cols<=65536&&cols%block==0&&
        raw.size()==uint64_t(rows)*(cols/block)*stride&&x.size()==cols&&y.size()==rows,
        "RAX packed matrix geometry");
    const auto blocks=cols/block;
    if(q4k){
        ws.activation_sums.resize(cols/32);
        for(unsigned i=0;i<cols/32;++i){int sum=0;for(unsigned j=0;j<32;++j)sum+=x[i*32+j];ws.activation_sums[i]=sum;}
    }
    workers.rows(rows,[&](unsigned first,unsigned last){
        for(unsigned row=first;row<last;++row){
            double v=0;
            for(unsigned k=0;k<blocks;++k){
                auto b=raw.subspan((size_t(row)*blocks+k)*stride,stride);
                const double d=rax::half(uint16_t(rax::get_le(b,0,2)));
                if(q4k){
                    const double dm=rax::half(uint16_t(rax::get_le(b,2,2)));
                    for(unsigned g=0;g<8;++g){
                        unsigned s,m;rax::q4_scale(b,g,s,m);
                        auto* p=b.data()+16+(g/2)*32;
                        auto* a=x.data()+size_t(k)*256+g*32;
                        const int dot=nibble_dot16(p,a,g%2,false)+nibble_dot16(p+16,a+16,g%2,false);
                        v+=d*double(s)*dot-dm*double(m)*ws.activation_sums[k*8+g];
                    }
                }else{
                    auto* a=x.data()+size_t(k)*32;
                    const int dot=nibble_dot16(b.data()+2,a,false,true)+nibble_dot16(b.data()+2,a+16,true,true);
                    v+=d*dot;
                }
            }
            need(std::isfinite(v),"RAX packed result nonfinite");y[row]=v;
        }
    });
    ++ws.calls;
}
class RaxPackedMatrix {
    runtime::Plan plan_{};
    bool q4k_;
    std::vector<uint8_t> raw_;
    RaxPackedWorkspace workspace_;
    RowWorkers workers_;
public:
    RaxPackedMatrix(const fs::path& path,uint64_t offset,unsigned rows,unsigned cols,bool q4k,unsigned threads):
        q4k_(q4k),workers_(std::min(threads,16u)){
        // Use the exact current runner's geometry contract. The CPU int8
        // arithmetic takes explicit signed codes; it does not claim CUDA
        // fp32/digit8 workspace compatibility.
        need(runtime::prepare_plan(plan_,q4k?12:2,rows,cols,1,runtime::Route::fp32),"RAX packed geometry");
        const uint64_t n=plan_.weight_bytes;
        need(n<=256ull*1024*1024,"RAX packed matrix budget");
        // Same current native fixture source: exact range and extent checks.
        rax::fixture::Source source(path,fs::file_size(path));
        raw_.resize(size_t(n));source.read(offset,raw_.data(),n);
    }
    unsigned rows()const{return plan_.rows;}unsigned cols()const{return plan_.cols;}
    const runtime::Plan& plan()const{return plan_;}
    std::vector<double> project(const std::vector<int8_t>& x){
        std::vector<double> y(plan_.rows);
        rax_packed_project(raw_,plan_.rows,plan_.cols,q4k_,x,y,workspace_,workers_);
        return y;
    }
    static const char* kernel()noexcept{
#ifdef __aarch64__
        return "arm64-neon";
#else
        return "portable-packed";
#endif
    }
};
}
