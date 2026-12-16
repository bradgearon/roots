#pragma once
#include <cstddef>
#include <cstdint>
namespace roots::rax2::rcp_ready {
#if defined(__CUDACC__)
#define ROOTS_READY_HD __host__ __device__
#else
#define ROOTS_READY_HD
#endif
inline constexpr std::uint32_t page_words=256,q4k_words=36;
// Wire-in-RAM layout: [order flag][RCP1 descriptors][offsets][payload].
// order=1 means word-plane transpose of the original 144-byte blocks.
// Stored size == logical size identifies raw original bytes. Encoded
// sizes are strictly smaller. All reads are checked against extent.
ROOTS_READY_HD inline bool read_word(const std::uint32_t* src,std::size_t stored,
        std::uint32_t logical,std::uint32_t j,std::uint32_t& out){
    if(!src||!logical||j>=logical||!stored||stored>logical)return false;
    if(stored==logical){out=src[j];return true;}
    const auto order=src[0];
    if(order>1||(order==1&&logical%q4k_words))return false;
    if(order==1)j=(j%q4k_words)*(logical/q4k_words)+j/q4k_words;
    const std::size_t pages=(std::size_t(logical)+page_words-1)/page_words;
    const std::size_t offsets=1+2*pages,base=offsets+pages+1;
    if(base>stored)return false;
    const auto p=j/page_words,k=j%page_words;
    const auto delta_base=src[1+2*p],width=src[2+2*p];
    if(width!=0&&width!=1&&width!=2&&width!=4)return false;
    const auto remaining=logical-p*page_words;
    const auto n=remaining<page_words?remaining:page_words;
    const std::size_t begin=src[offsets+p],end=src[offsets+p+1];
    if(begin>end||end>stored-base||end-begin!=(n*width+3)/4)return false;
    std::uint32_t delta=0;
    if(width){
        const auto mask=width==1?255u:width==2?65535u:0xffffffffu;
        delta=(src[base+begin+k*width/4]>>((k*width%4)*8))&mask;
    }
    if(delta>0xffffffffu-delta_base)return false;
    out=delta_base+delta;return true;
}
#undef ROOTS_READY_HD
} // namespace roots::rax2::rcp_ready
