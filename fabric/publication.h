#pragma once
#include <cstdint>
#include <atomic>
#include <future>
namespace fabric {
constexpr unsigned publication_shards=64;
constexpr unsigned publication_bins=8;
struct PublicationShard {
    unsigned long long bins[publication_bins];
    unsigned long long resumed;
};
struct PublicationTotals {
    std::uint64_t scored=0, matched=0, resumed=0;
    std::uint64_t bins[publication_bins]{};
};
struct SurfaceMetrics {
    std::uint64_t frames=0, errors=0;
    double frame_ms_total=0;
};
#ifdef FABRIC_CUDA
bool gpu_publication_init();
bool gpu_publication_read(PublicationTotals& totals);
void gpu_publication_release();
#endif
#ifdef FABRIC_SURFACE
void run_surface(std::atomic<bool>& finished,unsigned hold_ms,
                 std::promise<bool> ready,SurfaceMetrics& metrics);
#endif
}
