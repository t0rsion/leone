#include <ggml-cpu.h>
#include <cmath>
#include <cstdio>
#include <initializer_list>

int main() {
    ggml_cpu_init();
    int failures = 0;
    for (int n : {2047, 2048, 2049, 4096, 8005, 8192, 8193}) {
        for (auto vt : {GGML_TYPE_F16, GGML_TYPE_F32}) {
            auto * ctx = ggml_init({8 << 20, nullptr, false});
            if (!ctx) return 2;
            auto * q = ggml_set_f32(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1), 0);
            auto * k = ggml_set_f32(ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, n), 0);
            auto * v = ggml_set_f32(ggml_new_tensor_2d(ctx, vt, 64, n), 1);
            auto * out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 0.125f, 0, 0);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            auto * graph = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(graph, out);
            if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 2;
            int wrong = 0;
            for (int i = 0; i < 64; ++i) wrong += !(std::abs(ggml_get_f32_1d(out, i) - 1) < 1e-6f);
            std::printf("n=%d v=%s expected=1 first=%.9g wrong=%d/64\n",
                        n, ggml_type_name(vt), ggml_get_f32_1d(out, 0), wrong);
            failures += wrong;
            ggml_free(ctx);
        }
    }
    return failures != 0;
}
