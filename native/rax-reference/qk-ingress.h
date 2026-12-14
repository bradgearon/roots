#pragma once
// RQK1 experiment: losslessly bit-pack the 16 metadata byte lanes of
// GGML Q4_K/Q5_K in tiles of 256 blocks. Quant codes stay opaque and
// unchanged. In-memory canonical image: tile directory, raw codes,
// per-tile descriptors and packed metadata. Not a disk/wire ABI yet.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace roots::rax2::qk_ingress {
using word=std::uint32_t;
constexpr unsigned tile_blocks=256,meta_bytes=16;
inline unsigned block_bytes(unsigned type){if(type==12)return 144;if(type==13)return 176;throw std::invalid_argument("RQK1 type");}
inline unsigned tiles(unsigned blocks){return (blocks+tile_blocks-1)/tile_blocks;}
inline void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct Image{
    unsigned type=0,blocks=0;
    std::vector<word> words;
    size_t bytes()const{return words.size()*4;}
};
inline Image pack(unsigned type,const unsigned char* src,size_t n){
    const auto stride=block_bytes(type),code_words=(stride-meta_bytes)/4;
    need(src&&n&&n%stride==0&&n<=64ull*1024*1024,"RQK1 source extent");
    Image out;out.type=type;out.blocks=unsigned(n/stride);
    const auto count=tiles(out.blocks);
    const size_t code_at=count+1,meta_at=code_at+size_t(out.blocks)*code_words;
    out.words.resize(meta_at);
    for(unsigned b=0;b<out.blocks;++b)
        std::memcpy(out.words.data()+code_at+size_t(b)*code_words,src+size_t(b)*stride+meta_bytes,code_words*4);
    for(unsigned t=0;t<count;++t){
        const auto first=t*tile_blocks,len=std::min(tile_blocks,out.blocks-first);
        const size_t start=out.words.size();out.words[t]=word(start);
        out.words.resize(start+meta_bytes);
        for(unsigned k=0;k<meta_bytes;++k){
            unsigned lo=255,hi=0;
            for(unsigned j=0;j<len;++j){unsigned v=src[size_t(first+j)*stride+k];lo=std::min(lo,v);hi=std::max(hi,v);}
            unsigned width=0;for(unsigned d=hi-lo;d;d>>=1)++width;
            const size_t at=out.words.size(),offset=at-start;
            need(offset<=65535,"RQK1 descriptor offset");
            out.words[start+k]=word(lo|(width<<8)|(offset<<16));
            // One extra zero word allows a bounded cross-word extraction.
            if(width){
                out.words.resize(at+(len*width+31)/32+1,0);
                for(unsigned j=0;j<len;++j){
                    const word delta=src[size_t(first+j)*stride+k]-lo;
                    const unsigned bit=j*width,shift=bit%32;
                    out.words[at+bit/32]|=delta<<shift;
                    if(shift+width>32)out.words[at+bit/32+1]|=delta>>(32-shift);
                }
            }
        }
    }
    out.words[count]=word(out.words.size());return out;
}
inline std::vector<unsigned char> unpack(const Image& in){
    const auto stride=block_bytes(in.type),code_words=(stride-meta_bytes)/4;
    need(in.blocks&&size_t(in.blocks)*stride<=64ull*1024*1024,"RQK1 output extent");
    const auto count=tiles(in.blocks);
    const size_t code_at=count+1,meta_at=code_at+size_t(in.blocks)*code_words;
    need(in.words.size()>=meta_at&&in.words[0]==meta_at&&in.words[count]==in.words.size(),"RQK1 directory");
    std::vector<unsigned char> out(size_t(in.blocks)*stride);
    for(unsigned b=0;b<in.blocks;++b)std::memcpy(out.data()+size_t(b)*stride+meta_bytes,in.words.data()+code_at+size_t(b)*code_words,code_words*4);
    for(unsigned t=0;t<count;++t){
        const auto first=t*tile_blocks,len=std::min(tile_blocks,in.blocks-first);
        const size_t start=in.words[t],end=in.words[t+1];
        need(start>=meta_at&&start<=end&&end<=in.words.size()&&end-start>=meta_bytes,"RQK1 tile extent");
        size_t next=start+meta_bytes;
        for(unsigned k=0;k<meta_bytes;++k){
            const word d=in.words[start+k];const unsigned base=d&255,width=(d>>8)&255;
            const size_t at=start+(d>>16);
            need(width<=8&&at==next&&at<=end,"RQK1 lane descriptor");
            if(width){next=at+(len*width+31)/32+1;need(next<=end&&in.words[next-1]==0,"RQK1 lane extent");}
            for(unsigned j=0;j<len;++j){
                unsigned delta=0;
                if(width){const unsigned bit=j*width,shift=bit%32;
                    const auto v=std::uint64_t(in.words[at+bit/32])|(std::uint64_t(in.words[at+bit/32+1])<<32);
                    delta=unsigned(v>>shift)&((1u<<width)-1);}
                need(base+delta<=255,"RQK1 delta overflow");
                out[size_t(first+j)*stride+k]=static_cast<unsigned char>(base+delta);
            }
        }
        need(next==end,"RQK1 trailing tile data");
    }
    return out;
}
}
