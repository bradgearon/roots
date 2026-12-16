#pragma once
// GGUF K-block layout, independent of llama and GGML. Little-endian
// packed weights, row-major logical matrix, FP32 activation and output.
#include "memory-fabric.h"
#include <cmath>

namespace roots::memory::quantized {
enum class format { q4_k, q6_k };
inline bytes block_bytes(format type){
    switch(type){case format::q4_k:return 144;case format::q6_k:return 210;}
    throw std::invalid_argument("unsupported quantized format");
}
struct geometry {
    uint32_t rows,cols;
    format type;
    void validate()const{
        (void)block_bytes(type);
        if(!rows||rows>65536||!cols||cols>65536||cols%256||
           uint64_t(rows)*cols>(uint64_t(1)<<30))
            throw std::invalid_argument("quantized GEMV geometry");
    }
    bytes weights()const{validate();return bytes(rows)*(cols/256)*block_bytes(type);}
    bytes input()const{validate();return bytes(cols)*4;}
    bytes output()const{validate();return bytes(rows)*4;}
};
inline float half(const unsigned char* p){
    const unsigned x=unsigned(p[0])|(unsigned(p[1])<<8),e=(x>>10)&31,m=x&1023;
    const float v=e==31?(m?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):
        e?std::ldexp(float(1024+m),int(e)-25):std::ldexp(float(m),-24);
    return x&32768?-v:v;
}
inline float weight(format type,const unsigned char* p,unsigned i){
    if(i>=256)throw std::out_of_range("K block element");
    if(type==format::q4_k){
        const unsigned g=i/32,l=i%32;
        const auto* s=p+4;
        const unsigned sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        const unsigned mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        const unsigned packed=p[16+(g/2)*32+l];
        const unsigned v=(packed>>((g%2)*4))&15;
        return (half(p)*float(sc))*float(v)-half(p+2)*float(mn);
    }
    if(type==format::q6_k){
        const unsigned h=i/128,g=(i%128)/32,l=i%32;
        const unsigned lo=(p[h*64+(g%2)*32+l]>>((g/2)*4))&15;
        const unsigned hi=(p[128+h*32+l]>>(g*2))&3;
        const int raw=int(lo|(hi<<4))-32;
        const int sc=int(p[192+i/16])-(p[192+i/16]>=128?256:0);
        return (half(p+208)*float(sc))*float(raw);
    }
    throw std::invalid_argument("unsupported quantized format");
}
// Independent scalar, high-precision accumulation reference. The GPU
// uses FP32 FMA and a fixed tree; compare with a numerical tolerance.
inline std::vector<float> reference(geometry g,const std::vector<unsigned char>& w,const std::vector<float>& x){
    if(w.size()!=g.weights()||x.size()!=g.cols)throw std::invalid_argument("quantized host extent");
    std::vector<float> y(g.rows);
    const auto bs=block_bytes(g.type);
    for(uint32_t r=0;r<g.rows;++r){
        double sum=0;
        for(uint32_t j=0;j<g.cols;++j)
            sum+=double(weight(g.type,w.data()+(bytes(r)*(g.cols/256)+j/256)*bs,j%256))*x[j];
        y[r]=static_cast<float>(sum);
    }
    return y;
}
}
