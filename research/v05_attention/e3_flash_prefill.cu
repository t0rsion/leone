#include "common.h"

// These bounds assume F16 K,V in [-1,1] and unrounded FP32 Q in [-0.5,0.5] or [-6,6].
constexpr double kE3MaxAbsError = 2e-3;
constexpr double kE3MeanAbsError = 1e-4;

using namespace experiment;

namespace {
struct PrefillCase {
    uint32_t tokens;
    uint32_t start;
    uint32_t capacity;
    DeviceBuffer<float> query;
    DeviceSpan span;
    DeviceBuffer<KvSpanDescriptor> table;
    DeviceBuffer<float> output;
    PrefillCase(uint32_t count, uint32_t offset, uint32_t storage)
        : tokens(count), start(offset), capacity(storage), query(size_t(count) * kHeads * kDim),
          span(0, offset + count, storage, kSeed, 1), table(1), output(query.size()) {
        table.upload({{span.key.get(), span.value.get(), 0, offset + count, storage}});
        generate_query(query, kSeed);
        plant_spikes<<<kHeads, kDim>>>(span.key.get(), capacity, start + tokens, query.get());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(output.get(), 0xff, output.size() * sizeof(float)));
    }
    void launch() {
        const FlashPrefillArgs args{query.get(), table.get(), output.get(),
                                    tokens, start, start + tokens, 1, kHeads, kKvHeads};
        CUDA_CHECK(flash_prefill_launch(args, nullptr));
    }
};

std::vector<uint32_t> sampled_rows() {
    std::vector<uint32_t> rows{0, 1, 31, 32, 63, 64, 65, 4095, 4096, 16383, 16384, 32766, 32767};
    for (uint64_t draw = 0; rows.size() < 32; ++draw) {
        const uint32_t row = hash64(kSeed + draw) % 32768;
        if (std::find(rows.begin(), rows.end(), row) == rows.end()) rows.push_back(row);
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

void check_case(Report &report, const std::string &name, PrefillCase &data,
                 const std::vector<uint32_t> &rows) {
    data.launch();
    const auto actual = data.output.download();
    Views views(data.tokens, {0});
    auto positions = row_indices(data.tokens);
    for (auto &position : positions) position += data.start;
    std::vector<HostSpan> spans;
    spans.push_back(data.span.download());
    const auto expected = oracle(data.query.download(), views, positions, spans, rows);
    report.add_oracle(name, output_error(actual, expected, rows), kE3MaxAbsError, kE3MeanAbsError, rows);
}

void check_two_span_chunk(Report &report) {
    DeviceBuffer<float> query(size_t(300) * kHeads * kDim);
    generate_query(query, kSeed);
    DeviceSpan first(0, 500, 530, kSeed, 1);
    DeviceSpan second(500, 500, 520, kSeed, 3);
    DeviceBuffer<KvSpanDescriptor> table(std::vector<KvSpanDescriptor>{
        {first.key.get(), first.value.get(), 0, 500, 530},
        {second.key.get(), second.value.get(), 500, 500, 520}});
    DeviceBuffer<float> output(query.size());
    const FlashPrefillArgs args{query.get(), table.get(), output.get(),
                                300, 700, 1000, 2, kHeads, kKvHeads};
    CUDA_CHECK(ie_flash_prefill_f16(&args, nullptr));
    const auto rows = row_indices(300);
    auto positions = rows;
    for (auto &position : positions) position += 700;
    const auto expected = oracle(query.download(), Views(300, {0, 1}), positions,
                                  {first.download(), second.download()}, rows);
    report.add_oracle("two_span_chunk", output_error(output.download(), expected, rows),
                      kE3MaxAbsError, kE3MeanAbsError, rows);
}

void check_small_cases(Report &report) {
    check_two_span_chunk(report);
    {
        PrefillCase small(1000, 0, 1000);
        check_case(report, "small_causal", small, row_indices(1000));
    }
    {
        PrefillCase chunk(300, 700, 1000);
        check_case(report, "chunk_offset", chunk, row_indices(300));
    }
}

void time_prefill(Report &report, PrefillCase &data) {
    const auto samples = measure(1, [&](uint32_t) { data.launch(); });
    const uint64_t flops = 4ULL * kDim * kHeads * data.tokens * (data.tokens + 1) / 2;
    const double tflops = double(flops) / (samples.median * 1e6);
    const char *band = tflops >= 60 ? "adopt" : tflops >= 40 ? "adopt_and_report" : "bounded_cublaslt_fallback_and_report";
    report.timings.push_back(Json::object({{"tokens", data.tokens}, {"start_position", data.start},
        {"capacity", data.capacity}, {"heads", kHeads}, {"kv_heads", kKvHeads}, {"head_dim", kDim},
        {"warmup_calls", 2}, {"repetitions", 5}, {"samples_us", Json::numbers(samples.us)},
        {"median_us", samples.median}, {"min_us", samples.minimum}, {"max_us", samples.maximum},
        {"flops", flops}, {"tflops", tflops},
        {"flop_definition", "4 * head_dim * heads * T * (T + 1) / 2; QK^T and PV multiply-adds count as 2 FLOPs each; causal keys include self"}}));
    report.performance_pass = tflops >= 40;
    report.criteria = Json::object({{"adopt_tflops", 60}, {"adopt_and_report_tflops", 40}, {"band", band}});
    report.timing_complete = true;
}
}

int main(int argc, char **argv) {
    return harness_main("E3", argc, argv, [](const Options &options, Report &report) {
        report.tolerances = Json::object({{"max_abs_error", kE3MaxAbsError}, {"mean_abs_error", kE3MeanAbsError}});
        report.criteria = Json::object({{"adopt_tflops", 60}, {"adopt_and_report_tflops", 40}, {"band", "unmeasured"}});
        if (options.self_test) { report.correctness_complete = true; return; }
        if (options.correctness) check_small_cases(report);
        PrefillCase large(32768, 0, 32768);
        if (options.correctness) check_case(report, "causal_32k", large, sampled_rows());
        report.correctness_complete = options.correctness;
        if (options.timing) time_prefill(report, large);
    });
}
