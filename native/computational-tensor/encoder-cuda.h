#pragma once
#include <cstddef>
#include <cstdint>
namespace roots::rct::encode_gpu {
// The caller retains the original source weights and the exact wire format.
// Assign base dictionary codes and fit the existing per-256-weight scale.
void assign(const float* weights,std::size_t blocks,unsigned groups,
    const std::int8_t* dict,unsigned entries,const double* hessian,
    const std::uint16_t* initial,std::uint16_t* scales,std::uint8_t* ids);
// Device pointers; sample-major x and y, row-major weights.
void dense_reference(const float* w,const float* x,double* y,unsigned rows,
    unsigned cols,unsigned samples,void* stream);
}
