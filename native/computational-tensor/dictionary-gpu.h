#pragma once
#include <cstdint>
struct GpuResult { double upload_ms,matvec_ms; };
GpuResult gpu_dictionary(unsigned rows,unsigned cols,unsigned bits,
    const std::uint8_t* packed,const std::int8_t* dict,const std::int16_t* exps,
    const std::int8_t* x,float* y);
