#pragma once
#include "attention-evaluation.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace roots::rax2::kv::quantized {
// Phase-2 portable arithmetic oracle. This is not the GGML Q8_0 wire
// format (which has a half scale), nor a new persistent cache format.
inline constexpr std::size_t block_width=32;
struct Block {float scale=0;std::array<std::int8_t,block_width> codes{};};
static_assert(sizeof(Block)==36);
inline std::size_t blocks(std::size_t width)noexcept{return width/block_width+(width%block_width!=0);}
inline void prepare(const float* row,std::size_t width,Block* output){
    if(!row||!width||!output)throw std::invalid_argument("Q8 row");
    for(std::size_t b=0;b<blocks(width);++b){
        const auto n=(std::min)(block_width,width-b*block_width);
        float max=0;auto& out=output[b];out={};
        for(std::size_t i=0;i<n;++i){const float x=row[b*block_width+i];if(!std::isfinite(x))throw std::invalid_argument("Q8 input");max=(std::max)(max,std::abs(x));}
        if(max==0)continue;
        out.scale=(std::max)(max/127.0f,std::numeric_limits<float>::denorm_min());
        for(std::size_t i=0;i<n;++i){const auto q=std::round(double(row[b*block_width+i])/out.scale);out.codes[i]=static_cast<std::int8_t>((std::max)(-127.0,(std::min)(127.0,q)));}
    }
}
inline double dot(const Block* q,const Block* k,std::size_t width)noexcept{
    double sum=0;
    for(std::size_t b=0;b<blocks(width);++b){
        std::int32_t integer=0;const auto n=(std::min)(block_width,width-b*block_width);
        for(std::size_t i=0;i<n;++i)integer+=std::int32_t(q[b].codes[i])*std::int32_t(k[b].codes[i]);
        sum+=double(integer)*double(q[b].scale)*double(k[b].scale);
    }
    return sum;
}
// Borrowed sealed page rows. Owner supplies extents and lifetime. Query
// preparation is reused across pages; the original FP32 rows are not read.
// Scale/softmax/reduction are FP64 in this oracle, not integer-only softmax.
inline attention::State evaluate(const Block* query,const Block* keys,const Block* values,
    std::size_t tokens,std::size_t key_dims,std::size_t value_dims,const double* mask,
    double scale,double softcap=0){
    if(!query||!keys||!values||!tokens||tokens>attention::page_tokens||!key_dims||!value_dims||
       !std::isfinite(scale)||!std::isfinite(softcap)||softcap<0)throw std::invalid_argument("Q8 page");
    const auto kb=blocks(key_dims),vb=blocks(value_dims);
    attention::State state(value_dims);std::vector<double> scores(tokens,-std::numeric_limits<double>::infinity());
    for(std::size_t i=0;i<tokens;++i){
        const double bias=mask?mask[i]:0;
        if(bias==-std::numeric_limits<double>::infinity())continue;
        double s=dot(query,keys+i*kb,key_dims)*scale;
        if(softcap>0)s=softcap*std::tanh(s/softcap);
        s+=bias;if(!std::isfinite(s))throw std::invalid_argument("Q8 score");
        scores[i]=s;state.maximum=(std::max)(state.maximum,s);
    }
    for(std::size_t i=0;i<tokens;++i){
        if(scores[i]==-std::numeric_limits<double>::infinity())continue;
        const double w=std::exp(scores[i]-state.maximum);state.denominator+=w;
        for(std::size_t d=0;d<value_dims;++d){
            const auto& block=values[i*vb+d/block_width];
            state.numerator[d]+=w*double(block.scale)*block.codes[d%block_width];
        }
    }
    return state;
}
} // namespace roots::rax2::kv::quantized
