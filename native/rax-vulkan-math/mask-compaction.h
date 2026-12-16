#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>
namespace roots::vulkan_math {
using Bytes=std::vector<std::uint8_t>;
inline std::size_t extent(std::uint32_t rows,std::uint32_t heads,std::uint32_t stride){
    if(!rows||!heads||!stride||std::size_t(rows)>std::numeric_limits<std::size_t>::max()/heads/stride)
        throw std::invalid_argument("invalid packed extent");
    return std::size_t(rows)*heads*stride;
}
// Masks contain binary16, little-endian. Only exact negative infinity
// can eliminate a row; retain finite biases and nonfinite anomalies.
inline std::vector<std::uint32_t> retained_rows(std::span<const std::uint8_t> mask,std::uint32_t rows,std::uint32_t heads){
    if(mask.size()!=extent(rows,heads,2))throw std::invalid_argument("mask extent");
    std::vector<std::uint32_t> keep;keep.reserve(rows);
    for(std::uint32_t t=0;t<rows;++t){
        for(std::uint32_t h=0;h<heads;++h){
            const auto at=2*(std::size_t(h)*rows+t);
            if(mask[at]!=0||mask[at+1]!=0xfc){keep.push_back(t);break;}
        }
    }
    if(keep.empty())keep.push_back(0); // preserve all-masked sink semantics
    return keep;
}
inline Bytes copy_rows(std::span<const std::uint8_t> source,std::uint32_t rows,std::uint32_t heads,
                      std::uint32_t stride,std::span<const std::uint32_t> keep){
    if(source.size()!=extent(rows,heads,stride)||keep.empty()||keep.size()>rows)
        throw std::invalid_argument("packed row extent");
    for(std::size_t i=0;i<keep.size();++i)
        if(keep[i]>=rows||(i&&keep[i]<=keep[i-1]))throw std::invalid_argument("row ordering");
    Bytes out;out.reserve(extent(std::uint32_t(keep.size()),heads,stride));
    for(std::uint32_t h=0;h<heads;++h)for(auto t:keep){
        const auto at=(std::size_t(h)*rows+t)*stride;
        out.insert(out.end(),source.begin()+at,source.begin()+at+stride);
    }
    return out;
}
}
