#pragma once
#include <cstdint>
#include <cstddef>
namespace fabric {
constexpr unsigned capacity = 512;
constexpr unsigned batch_size = 256;
struct Record {
    std::uint64_t sequence;
    std::uint32_t length;
    char text[capacity];
};
struct Result {
    std::uint32_t score;
};
#ifdef FABRIC_CUDA
bool gpu_score(const Record* input, Result* output, unsigned n);
#endif
}
