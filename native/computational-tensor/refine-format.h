#pragma once
#include <cstdint>
// Packed RVQ1 descriptor is a wire contract, not a C++ memory image.
namespace rvq {
using U8=std::uint8_t;
using I8=std::int8_t;
using U16=std::uint16_t;
inline constexpr unsigned tile=256, groups_per_tile=64;
struct Shape {
    unsigned rows,cols,bits,corrections;
    unsigned groups() const {return cols/4;}
    unsigned tiles() const {return cols/tile;}
    unsigned entries() const {return 1u<<bits;}
    unsigned base_bytes() const {return 8*bits;}
    unsigned extra_bytes() const {
        return corrections==64?32:(corrections*10+7)/8;
    }
};
struct GpuResult {double upload_ms,matvec_ms;std::uint64_t total_bytes,free_bytes;double tensor_core_ms;};
GpuResult run_gpu(Shape s,const I8* d,const I8* residual,const U16* scale,
                  const U8* codes,const U8* extra,const I8* x,float* y);
}
