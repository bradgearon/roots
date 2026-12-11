#pragma once
#include <cstddef>

// Opaque Windows interop owner; no Windows headers in the nvcc translation unit.
struct wds_shared_weight;
wds_shared_weight * wds_shared_weight_create(int device, size_t bytes, void ** pointer) noexcept;
void wds_shared_weight_destroy(wds_shared_weight * owner) noexcept;
void * wds_shared_weight_resource(wds_shared_weight * owner) noexcept;
