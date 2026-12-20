#pragma once
#include <cstdint>
#include <cstddef>
namespace fabric {
constexpr unsigned capacity = 512;
constexpr unsigned batch_size = 256;
constexpr unsigned max_slots = 3;
constexpr unsigned event_capacity = 4096;
constexpr unsigned max_terms = 16, term_capacity = 32;
struct Filter {
    std::uint32_t revision=0, count=0;
    std::uint32_t lengths[max_terms]{};
    char terms[max_terms][term_capacity]{};
};
struct Record {
    std::uint64_t sequence;
    std::uint32_t length;
    char text[capacity];
};
struct Result {
    std::uint32_t score;
    std::uint32_t revision;
    std::uint64_t sequence;
};
struct Event {
    Record record;
    Result result;
};
struct Continuation {
    std::uint64_t sequence;
    std::uint64_t digest;
    std::uint32_t score;
};
struct Completion {
    std::uint64_t sequence;
    std::uint64_t value;
};
#ifdef __CUDACC__
#define FABRIC_HD __host__ __device__
#else
#define FABRIC_HD
#endif
FABRIC_HD inline std::uint64_t resume_value(const Continuation& c) {
    return (c.digest ^ c.sequence) * 1099511628211ull + c.score;
}
#undef FABRIC_HD
#ifdef FABRIC_CUDA
bool gpu_submit(unsigned slot, const Record* input, unsigned n, const Filter& filter, bool preserve_case=false);
bool gpu_bus_init();
// Caller must drain all scoring slots before reading; no producer runs during snapshot.
bool gpu_bus_read(std::uint64_t first, unsigned n, Event* output);
void gpu_bus_release();
bool gpu_collect(unsigned slot, Result* output, unsigned n);
bool gpu_resume(const Continuation* input, Completion* output, unsigned n);
#endif
}
