#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
namespace roots::q8_cpu_order {
// Reproduce pinned GGML x86 AVX2 Q8_0 dot ordering using eight DP4A
// groups per row. Activation bytes must come from the engine's own
// Q8_0 from_float function. No approximate re-encoding of weights.
class session {
    struct impl;
    std::unique_ptr<impl> p_;
public:
    static std::uint64_t required(unsigned rows,unsigned cols);
    session(unsigned rows,unsigned cols,const unsigned char* source,std::size_t bytes,std::uint64_t budget,bool reference_fields=false);
    ~session();
    session(const session&)=delete;session& operator=(const session&)=delete;
    void compute(const unsigned char* activation,std::size_t bytes,float* output);
    std::uint64_t reserved_bytes()const;
    std::uint64_t weight_upload_bytes()const;
    std::uint64_t activation_bytes()const;
    bool reference_fields()const;
    unsigned packed_field_count()const;
    std::uint64_t reference_archive_bytes()const;
};
}
