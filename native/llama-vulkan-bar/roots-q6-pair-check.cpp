// Diagnostic only: compare two actual Q6_K output vectors between processes.
// No model loading or production-path readback. Pinned ggml b11960.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

static uint32_t rng = 0x13579bdfu;
static float sample() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return float(int32_t(rng & 65535u) - 32768) / 32768.0f;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: roots-q6-pair-check output.bin\n");
        return 2;
    }
    constexpr int64_t k = 2560, m = 10240;
    constexpr int trials = 4;
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!backend) { std::fprintf(stderr, "Vulkan0 unavailable\n"); return 2; }
    ggml_init_params params{};
    params.mem_size = 16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false) + 4096;
    params.no_alloc = true;
    auto ctx = ggml_init(params);
    if (!ctx) return 2;
    auto wa = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, m);
    auto wb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, m);
    auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    ggml_set_name(wa, "check.gate.weight");
    ggml_set_name(wb, "check.up.weight");
    ggml_set_name(x, "check.activation");
    ggml_set_input(x);
    auto a = ggml_mul_mat(ctx, wa, x);
    auto b = ggml_mul_mat(ctx, wb, x);
    ggml_set_output(a); ggml_set_output(b);
    auto graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, a);
    ggml_build_forward_expand(graph, b);
    if (ggml_graph_n_nodes(graph) != 2 || ggml_graph_node(graph, 0) != a ||
        ggml_graph_node(graph, 1) != b) {
        std::fprintf(stderr, "unexpected projection graph\n"); return 2;
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) return 2;
    std::vector<float> weights(size_t(k*m));
    std::vector<uint8_t> quant(ggml_nbytes(wa));
    for (auto * w : {wa, wb}) {
        for (auto & v : weights) v = sample() * 0.0625f;
        if (ggml_quantize_chunk(GGML_TYPE_Q6_K, weights.data(), quant.data(), 0, m, k, nullptr) != quant.size()) return 2;
        ggml_backend_tensor_set(w, quant.data(), 0, quant.size());
    }
    std::vector<float> activation(k), out(m);
    std::ofstream file(argv[1], std::ios::binary | std::ios::trunc);
    if (!file) return 2;
    for (int trial=0; trial<trials; ++trial) {
        for (auto & v : activation) v = sample() * (trial == 2 ? 8.0f : 1.0f);
        if (trial == 0) for (auto & v : activation) v = 0.0f;
        if (trial == 1) { for (auto & v : activation) v = 0.0f; activation[131] = 1.0f; }
        ggml_backend_tensor_set(x, activation.data(), 0, activation.size()*sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 2;
        ggml_backend_synchronize(backend);
        for (auto * t : {a,b}) {
            ggml_backend_tensor_get(t, out.data(), 0, out.size()*sizeof(float));
            file.write(reinterpret_cast<const char *>(out.data()), out.size()*sizeof(float));
        }
    }
    file.close();
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    if (!file) return 2;
    std::printf("Q6 pair check: %d trials, two %lld-element outputs each\n", trials, (long long)m);
    return 0;
}
