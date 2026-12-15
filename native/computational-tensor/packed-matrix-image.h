#pragma once
// Backend-independent, relocatable layout for already encoded matrix weights.
// No dense values, new quantization, host pointers or device addresses.
#include "whole-matrix.h"
#include <cstring>
#include <type_traits>
namespace roots::rct::assembly {
struct PackedSpan {
    std::size_t offset=0,bytes=0;
};
struct PackedStreamLayout {PackedSpan data,descriptors,offsets;};
struct PackedTileLayout {PackedStreamLayout codes,extra,scales;PackedSpan dict,residual;};
struct PackedMatrixImage {
    std::vector<U8> bytes;
    std::vector<PackedTileLayout> tiles;
    template<class T> PackedSpan append(const std::vector<T>& values){
        static_assert(std::is_trivially_copyable<T>::value,"packed array representation");
        if(values.empty())return {};
        const auto limit=ffn_wire::max_file;
        ffn_require(bytes.size()<=limit&&values.size()<=limit/sizeof(T),"packed image extent");
        const auto padding=(alignof(T)-bytes.size()%alignof(T))%alignof(T);
        const auto n=values.size()*sizeof(T);
        ffn_require(padding<=limit-bytes.size()&&n<=limit-bytes.size()-padding,"packed image budget");
        const auto at=bytes.size()+padding;
        bytes.resize(at+n);
        std::memcpy(bytes.data()+at,values.data(),n);
        return {at,n};
    }
    PackedStreamLayout stream(const Stream& s){
        if(!s.compressed)return {append(s.raw),{},{}};
        return {append(s.packed.payload),append(s.packed.desc),append(s.packed.offset)};
    }
};
inline PackedMatrixImage compile_packed_matrix_image(const MatrixProgram& p,std::size_t validated_bytes){
    PackedMatrixImage out;
    ffn_require(validated_bytes<=ffn_wire::max_file,"packed image capacity");
    out.bytes.reserve(validated_bytes);
    out.tiles.reserve(p.tiles.size());
    for(const auto& tile:p.tiles){
        const auto& o=tile.object;
        PackedTileLayout t;
        t.codes=out.stream(o.codes);t.extra=out.stream(o.extra);t.scales=out.stream(o.scales.stream);
        t.dict=out.append(o.dict);t.residual=out.append(o.residual);
        out.tiles.push_back(t);
    }
    return out;
}
}
