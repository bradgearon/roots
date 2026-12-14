#pragma once
#include <cstdint>
// Host-facing CUDA encoder primitive. One invocation per bounded RWM1 tile.
// Dictionary training and row-feedback remain the canonical host algorithm.
namespace roots::rct::encode_cuda {
void assign_base(const float* weights,unsigned rows,unsigned cols,
    const std::int8_t* dictionary,unsigned entries,const double* metric,
    std::uint16_t* scales,std::uint8_t* ids);
void assign_residual(const float* weights,unsigned rows,unsigned cols,
    const std::int8_t* dictionary,const std::int8_t* residual,const double* metric,
    const std::uint8_t* ids,std::uint16_t* scales,std::uint8_t* corrections);
void dense_reference(const float* weights,unsigned rows,unsigned cols,
    const float* inputs,unsigned count,float* outputs);
}
