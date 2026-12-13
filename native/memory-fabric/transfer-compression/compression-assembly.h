#pragma once
// RCP1 in-process transfer assembly. Not a serialized archive or RFA1 wire ABI.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace roots::memory::compression {
using word=std::uint32_t;
inline constexpr word page_words=256, max_words=word(1)<<28;
struct pack_u32 { word words; };
struct unpack_u32 { word first_page, pages; };
struct page_desc { word base, width; }; // width in bytes: 0,1,2,4
static_assert(sizeof(page_desc)==8);
inline word page_count(word n) {
    if (!n || n>max_words) throw std::invalid_argument("RCP1 batch must be 1..2^28 words");
    return (n+page_words-1)/page_words;
}
inline word page_length(word n,word p) {
    if(p>=page_count(n)) throw std::invalid_argument("RCP1 page index");
    return std::min(page_words,n-p*page_words);
}
inline word width_for(word delta) {
    return delta==0?0:delta<=255?1:delta<=65535?2:4;
}
inline word payload_words(word n,word width) {
    if(width!=0&&width!=1&&width!=2&&width!=4) throw std::invalid_argument("RCP1 width");
    return (n*width+3)/4;
}
inline word output_words(word n,unpack_u32 op) {
    const auto count=page_count(n);
    if(!op.pages || op.first_page>=count || op.pages>count-op.first_page)
        throw std::invalid_argument("RCP1 unpack range");
    return std::min(n,(op.first_page+op.pages)*page_words)-op.first_page*page_words;
}
inline std::uint64_t stored_bytes(word pages,word data_words) {
    return std::uint64_t(pages)*sizeof(page_desc)+std::uint64_t(pages+1)*4+std::uint64_t(data_words)*4;
}
// CPU oracle. No reinterpretation of floating-point values; these are opaque bits.
struct image {
    word words=0;
    std::vector<page_desc> desc;
    std::vector<word> offset,payload;
    std::uint64_t bytes()const {return stored_bytes(word(desc.size()),word(payload.size()));}
};
inline image execute(pack_u32 op,const std::vector<word>& input) {
    if(input.size()!=op.words)throw std::invalid_argument("RCP1 pack extent");
    const auto count=page_count(op.words);
    image out;out.words=op.words;out.offset.push_back(0);
    for(word p=0;p<count;++p) {
        const auto first=p*page_words,n=page_length(op.words,p);
        const auto mm=std::minmax_element(input.begin()+first,input.begin()+first+n);
        const word base=*mm.first,width=width_for(*mm.second-base);
        out.desc.push_back({base,width});
        const auto start=out.payload.size();
        out.payload.resize(start+payload_words(n,width),0);
        if(width)for(word j=0;j<n;++j) {
            const auto shift=(j*width%4)*8;
            out.payload[start+j*width/4]|=(input[first+j]-base)<<shift;
        }
        out.offset.push_back(word(out.payload.size()));
    }
    return out;
}
inline std::vector<word> execute(unpack_u32 op,const image& in) {
    const auto n=output_words(in.words,op),count=page_count(in.words);
    if(in.desc.size()!=count||in.offset.size()!=count+1||in.offset.front()!=0||
       in.offset.back()!=in.payload.size()) throw std::invalid_argument("RCP1 directory extent");
    std::vector<word> out(n);
    for(word i=0;i<op.pages;++i) {
        const word p=op.first_page+i, len=page_length(in.words,p);
        const auto d=in.desc[p];const auto at=in.offset[p],end=in.offset[p+1];
        if(at>end||end>in.payload.size()||end-at!=payload_words(len,d.width))
            throw std::invalid_argument("RCP1 payload extent");
        const word mask=d.width==1?255u:d.width==2?65535u:0xffffffffu;
        for(word j=0;j<len;++j) {
            const word delta=d.width?(in.payload[at+j*d.width/4]>>((j*d.width%4)*8))&mask:0;
            if(delta>0xffffffffu-d.base)throw std::invalid_argument("RCP1 delta overflow");
            out[i*page_words+j]=d.base+delta;
        }
    }
    return out;
}
}
