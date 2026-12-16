#pragma once
#include "rax-reference.hpp"
#include "rax-plan.h"
#include "fixture-source.h"
#include "../memory-fabric/row-workers.h"
#include "../memory-fabric/tensor-ggml-lowering.h"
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
// The common RAX Plan supports exact FP32 activations as well as the
// explicit int8 oracle. Borrow existing Roots allocation spans; no weights,
// activation quantization, extra model state or staging is introduced.
namespace tensor=roots::memory::compute::tensor;
#ifdef __aarch64__
// AArch64 has native half-to-float conversion. Avoid scalar ldexp calls
// for every block's half scale. Only vector registers hold decoded weights.
inline float packed_half(const unsigned char* p){
    __fp16 h;std::memcpy(&h,p,2);return float(h);
}
template<unsigned Tile> inline void accumulate16_tile(float32x4_t (&acc)[Tile],int8x16_t codes,
        float scale,float bias,const unsigned char* x,size_t token_stride,unsigned count){
    auto lo=vmovl_s8(vget_low_s8(codes)),hi=vmovl_s8(vget_high_s8(codes));
    const int32x4_t lanes[4]{vmovl_s16(vget_low_s16(lo)),vmovl_s16(vget_high_s16(lo)),
                             vmovl_s16(vget_low_s16(hi)),vmovl_s16(vget_high_s16(hi))};
    for(unsigned j=0;j<4;++j){
        auto w=vmulq_n_f32(vcvtq_f32_s32(lanes[j]),scale);
        if(bias!=0)w=vsubq_f32(w,vdupq_n_f32(bias));
        for(unsigned t=0;t<count;++t){
            float32x4_t a;std::memcpy(&a,x+t*token_stride+j*16,16);
            acc[t]=vfmaq_f32(acc[t],a,w);
        }
    }
}
template<tensor::dtype Type,unsigned Tile> inline void neon_row_tile(const unsigned char* w,
        const unsigned char* x,unsigned cols,unsigned count,float (&result)[Tile]){
    float32x4_t acc[Tile];for(unsigned t=0;t<Tile;++t)acc[t]=vdupq_n_f32(0);
    const size_t stride=size_t(cols)*4;
    auto apply=[&](int8x16_t q,float d,float bias,const unsigned char* a){
        accumulate16_tile(acc,q,d,bias,a,stride,count);
    };
    if constexpr(Type==tensor::dtype::q4_0||Type==tensor::dtype::q4_1){
        constexpr bool affine=Type==tensor::dtype::q4_1;
        for(unsigned k=0;k<cols;k+=32,w+=affine?20:18,x+=128){
            auto q=vld1q_u8(w+(affine?4:2));float d=packed_half(w);
            auto lo=vreinterpretq_s8_u8(vandq_u8(q,vdupq_n_u8(15)));
            auto hi=vreinterpretq_s8_u8(vshrq_n_u8(q,4));
            if constexpr(!affine){const auto center=vdupq_n_s8(8);lo=vsubq_s8(lo,center);hi=vsubq_s8(hi,center);}
            float bias=affine?-packed_half(w+2):0;
            apply(lo,d,bias,x);apply(hi,d,bias,x+64);
        }
    }else if constexpr(Type==tensor::dtype::q4_k||Type==tensor::dtype::q5_k){
        constexpr bool five=Type==tensor::dtype::q5_k;
        for(unsigned k=0;k<cols;k+=256,w+=five?176:144,x+=1024){
            float d=packed_half(w),dm=packed_half(w+2);auto* scales=w+4;
            for(unsigned g=0;g<8;++g){
                unsigned sc=g<4?scales[g]&63:(scales[g+4]&15)|((scales[g-4]>>6)<<4);
                unsigned mn=g<4?scales[g+4]&63:(scales[g+4]>>4)|((scales[g]>>6)<<4);
                auto* p=w+(five?48:16)+(g/2)*32;auto* a=x+g*128;
                for(unsigned j=0;j<2;++j){
                    auto q=vld1q_u8(p+16*j);
                    q=g%2?vshrq_n_u8(q,4):vandq_u8(q,vdupq_n_u8(15));
                    if constexpr(five){
                        auto high=vld1q_u8(w+16+16*j);
                        high=vshlq_u8(high,vdupq_n_s8(-int(g)));
                        q=vorrq_u8(q,vshlq_n_u8(vandq_u8(high,vdupq_n_u8(1)),4));
                    }
                    apply(vreinterpretq_s8_u8(q),d*sc,dm*mn,a+64*j);
                }
            }
        }
    }else if constexpr(Type==tensor::dtype::q6_k){
        for(unsigned k=0;k<cols;k+=256,w+=210,x+=1024){
            float d=packed_half(w+208);
            for(unsigned h=0;h<2;++h)for(unsigned g=0;g<4;++g)for(unsigned j=0;j<2;++j){
                auto lo=vld1q_u8(w+h*64+(g%2)*32+j*16);
                lo=g<2?vandq_u8(lo,vdupq_n_u8(15)):vshrq_n_u8(lo,4);
                auto hi=vld1q_u8(w+128+h*32+j*16);
                hi=vandq_u8(vshlq_u8(hi,vdupq_n_s8(-int(g*2))),vdupq_n_u8(3));
                auto q=vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo,vshlq_n_u8(hi,4))),vdupq_n_s8(32));
                unsigned at=h*128+g*32+j*16;
                int scale=int(w[192+at/16]);if(scale>=128)scale-=256;
                apply(q,d*scale,0,x+at*4);
            }
        }
    }else if constexpr(Type==tensor::dtype::q8_0){
        for(unsigned k=0;k<cols;k+=32,w+=34,x+=128){
            float d=packed_half(w);
            apply(vld1q_s8(reinterpret_cast<const int8_t*>(w+2)),d,0,x);
            apply(vld1q_s8(reinterpret_cast<const int8_t*>(w+18)),d,0,x+64);
        }
    }
    for(unsigned t=0;t<count;++t)result[t]=vaddvq_f32(acc[t]);
}
#endif
template<tensor::dtype Type> inline void project_rows_fp32(const runtime::Plan& p,
        const unsigned char* weights,const unsigned char* input,unsigned char* output,
        unsigned tokens,RowWorkers& workers){
    const auto fmt=tensor::format_of(Type);
    const size_t row_bytes=size_t(p.cols/fmt.values)*fmt.bytes;
    workers.rows(p.rows,[&](unsigned first,unsigned last){
        for(unsigned row=first;row<last;++row){
#ifdef __aarch64__
            if constexpr(Type==tensor::dtype::q4_0||Type==tensor::dtype::q4_1||Type==tensor::dtype::q4_k||
                         Type==tensor::dtype::q5_k||Type==tensor::dtype::q6_k||Type==tensor::dtype::q8_0){
                auto* w=weights+size_t(row)*row_bytes;
                if(tokens==1){float v[1];neon_row_tile<Type,1>(w,input,p.cols,1,v);tensor::write_f32(output,row,v[0]);}
                else for(unsigned t=0;t<tokens;t+=4){
                    auto n=std::min(4u,tokens-t);float v[4];
                    neon_row_tile<Type,4>(w,input+size_t(t)*p.cols*4,p.cols,n,v);
                    for(unsigned j=0;j<n;++j)tensor::write_f32(output,uint64_t(t+j)*p.rows+row,v[j]);
                }
            }else
#endif
            for(unsigned token=0;token<tokens;++token){
                const auto* x=input+size_t(token)*p.cols*4;
                float v=0;
                for(unsigned k=0;k<p.cols;++k)
                    v=std::fma(tensor::read_f32(x,k),tensor::read_quantized(Type,weights,uint64_t(row)*p.cols+k),v);
                tensor::write_f32(output,uint64_t(token)*p.rows+row,v);
            }
        }
    });
}
inline void submit_fp32(const runtime::Plan& plan,std::span<const unsigned char> weights,
        std::span<const unsigned char> input,std::span<unsigned char> output,
        unsigned tokens,RowWorkers& workers){
    runtime::Plan expected;
    need(runtime::prepare_plan(expected,plan.type,plan.rows,plan.cols,1,runtime::Route::fp32)&&
         expected==plan&&tokens&&tokens<=2048&&weights.size()==plan.weight_bytes&&
         input.size()==uint64_t(tokens)*plan.cols*4&&output.size()==uint64_t(tokens)*plan.rows*4,
         "RAX CPU submission geometry");
    switch(plan.type){
    case 2:project_rows_fp32<tensor::dtype::q4_0>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 3:project_rows_fp32<tensor::dtype::q4_1>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 6:project_rows_fp32<tensor::dtype::q5_0>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 7:project_rows_fp32<tensor::dtype::q5_1>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 8:project_rows_fp32<tensor::dtype::q8_0>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 12:project_rows_fp32<tensor::dtype::q4_k>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 13:project_rows_fp32<tensor::dtype::q5_k>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    case 14:project_rows_fp32<tensor::dtype::q6_k>(plan,weights.data(),input.data(),output.data(),tokens,workers);break;
    default:throw std::invalid_argument("RAX CPU dtype");
    }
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
