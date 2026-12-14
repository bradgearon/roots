#pragma once
// Local typed compressed assembly extension. C++20, no wire ABI.
// Delegates to the existing RCP1 and RCT reference implementations.
#include "transfer-compression/compression-assembly.h"
#include "../computational-tensor/rct.hpp"
#include <limits>
namespace roots::memory::compute::compressed {
namespace rcp=roots::memory::compression;
namespace rct=roots::rct;
// RCP operands are opaque u32 words, not numerical tensor elements.
using pack=rcp::pack_u32;
using unpack=rcp::unpack_u32;
using page_image=rcp::image;
inline page_image execute(pack instruction,const std::vector<rcp::word>& source) {
    return rcp::execute(instruction,source);
}
inline std::vector<rcp::word> execute(unpack instruction,const page_image& source) {
    return rcp::execute(instruction,source);
}
// The exact dyadic result is coefficient * 2^exponent. Prefix truncation
// refers to the encoded weight, not the original floating point source.
// No dense expansion, implicit activation quantization or float rounding.
struct dot_instruction {unsigned prefix;};
struct dyadic {rct::I coefficient;int exponent;};
inline dyadic execute(dot_instruction instruction,rct::View weights,rct::View activations) {
    // Revalidate descriptor and backing span before the primitive consumes it.
    // A View has already been sliced at its descriptor offset by rct::view.
    auto wd=weights.d,ad=activations.d;
    wd.offset=0;ad.offset=0;
    weights=rct::view(wd,weights.data);
    activations=rct::view(ad,activations.data);
    auto coefficient=rct::dot(weights,activations,instruction.prefix);
    return {coefficient,int(wd.exponent)+int(wd.bits)-int(instruction.prefix)+int(ad.exponent)};
}
}
