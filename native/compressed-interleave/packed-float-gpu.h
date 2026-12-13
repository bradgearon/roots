#pragma once
#include "../memory-fabric/transfer-compression/affine-assembly.h"
#include <memory>
namespace roots::packed_float_gpu {
namespace a=roots::memory::affine;
struct tile_view {a::word first,rows;const a::image* weights;};
// A bounded immutable CUDA allocation, separate from the model's
// native weight cache. Only FP32 input/output cross the host boundary
// after preparation. The owner serializes compute calls.
class session {
    struct impl;
    std::unique_ptr<impl> p_;
public:
    session(const std::vector<tile_view>&,a::word rows,a::word padded_cols,a::u64 budget);
    ~session();
    session(const session&)=delete;session& operator=(const session&)=delete;
    std::vector<float> compute(const std::vector<float>& input);
    a::u64 reserved_bytes()const;
    a::u64 weight_upload_bytes()const;
    a::u64 activation_upload_bytes()const;
    a::u64 output_download_bytes()const;
};
}
