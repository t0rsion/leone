#include "common.h"

// These bounds assume F16 K,V in [-1,1] and FP32 Q in [-0.5,0.5] or [-6,6].
constexpr double kE2MaxAbsError = 1e-5;
constexpr double kE2BitwiseTolerance = 0;
constexpr uint32_t kE2LegacyTargetSplits = 32;
constexpr const char *kE2SplitRule = "logical_chunk_tree";

using namespace experiment;

namespace {
struct SpanShape {
    uint32_t start;
    uint32_t mapped;
    uint32_t capacity;
};

struct Shape {
    std::vector<SpanShape> spans;
    Views views;
    std::vector<uint32_t> positions;
    uint32_t shared_tokens;
    uint32_t prefix;
    uint32_t suffix;
};

Shape mixed_shape() {
    Shape shape{{{0, 600, 600}, {600, 400, 400}}, Views(5, {0, 1}), {}, 1000, 1000, 0};
    const uint32_t suffixes[] = {0, 1, 31, 32, 77};
    for (uint32_t row = 0; row < 5; ++row) {
        uint32_t remaining = suffixes[row];
        uint32_t start = 1000;
        while (remaining) {
            const uint32_t count = std::min(remaining, 40u);
            shape.views[row].push_back(shape.spans.size());
            shape.spans.push_back({start, count, count + 64});
            remaining -= count;
            start += count;
        }
        shape.positions.push_back(start - 1);
    }
    shape.positions.back() -= 50;
    return shape;
}

Shape timing_shape(uint32_t rows, uint32_t suffix) {
    constexpr uint32_t prefix = 131072;
    Shape shape{{{0, prefix, prefix}}, Views(rows, {0}),
                std::vector<uint32_t>(rows, prefix + suffix - 1),
                rows == 1 ? prefix + suffix : prefix, prefix, suffix};
    if (suffix) {
        for (uint32_t row = 0; row < rows; ++row) {
            shape.views[row].push_back(shape.spans.size());
            shape.spans.push_back({prefix, suffix, suffix + 64});
        }
    }
    return shape;
}

std::vector<AttentionRowsSpan> shape_descriptors(const Shape &shape) {
    std::vector<AttentionRowsSpan> result;
    for (const auto &span : shape.spans) result.push_back({nullptr, nullptr, span.start, span.mapped, span.capacity});
    return result;
}

bool rejects_claim(const Views &views, const std::vector<AttentionRowsSpan> &spans, uint32_t shared) {
    try { plan_rows(views, spans, shared); }
    catch (const std::runtime_error &) { return true; }
    return false;
}

// Coverage expands each aligned tree node to its logical tiles.
bool work_coverage(const AttentionRowsWork &work, uint32_t row, const Plan &plan,
                    std::vector<std::vector<uint32_t>> &seen) {
    if (row >= seen.size() || work.kv_head >= kKvHeads) return false;
    if (work.split >= plan.split_count[row]) return false;
    const uint32_t chunks = plan.split_chunks[row][work.split];
    if (chunks == 0 || (chunks & (chunks - 1)) != 0) return false;
    if (work.tile_count != chunks * kAttentionRowsMinSplitTiles) return false;
    if (work.first_tile % work.tile_count != 0) return false;
    for (uint32_t tile = work.first_tile; tile < work.first_tile + work.tile_count; ++tile) {
        const size_t index = size_t(tile) * kKvHeads + work.kv_head;
        if (index >= seen[row].size()) return false;
        ++seen[row][index];
    }
    return true;
}

bool plan_coverage(const Shape &shape, const Plan &plan) {
    std::vector<std::vector<uint32_t>> seen(shape.views.size());
    for (uint32_t row = 0; row < shape.views.size(); ++row) {
        const auto &last = shape.spans.at(shape.views[row].back());
        const uint32_t chunks = (last.start + last.mapped + 255) / 256;
        seen[row].resize(chunks * kAttentionRowsMinSplitTiles * kKvHeads, 0);
    }
    for (const auto &work : plan.work) {
        for (uint32_t row = work.first_row; row < work.first_row + work.row_count; ++row) {
            if (!work_coverage(work, row, plan, seen)) return false;
        }
    }
    for (const auto &row : seen) {
        if (!std::all_of(row.begin(), row.end(), [](uint32_t count) { return count == 1; })) return false;
    }
    return true;
}

bool mixed_plans_pass(const Shape &shape, const Plan &shared, const Plan &private_plan) {
    bool pass = shared.shared_items == 16 && shared.private_items == 12 &&
                shared.split_count == std::vector<uint32_t>({4, 4, 5, 5, 5});
    pass = pass && private_plan.shared_items == 0 && private_plan.private_items == 92;
    return pass && plan_coverage(shape, shared) && plan_coverage(shape, private_plan);
}

bool split_rule_passes() {
    return kAttentionRowsMinSplitTiles == 8 && block_chunks(64) == 2 &&
           block_chunks(512) == 16 && aligned_chunks(511, 9, 16) == 1;
}

Json planner_self_test() {
    const auto shape = mixed_shape();
    auto descriptors = shape_descriptors(shape);
    const auto shared = plan_rows(shape.views, descriptors, 1000);
    const auto private_plan = plan_rows(shape.views, descriptors, 0);
    bool pass = mixed_plans_pass(shape, shared, private_plan);
    pass = pass && rejects_claim(shape.views, descriptors, 999) && rejects_claim(shape.views, descriptors, 1001);
    descriptors.push_back(descriptors[0]);
    auto false_views = shape.views;
    false_views[1][0] = descriptors.size() - 1;
    pass = pass && rejects_claim(false_views, descriptors, 1000);
    const auto long_shape = timing_shape(5, 512);
    const auto long_plan = plan_rows(long_shape.views, shape_descriptors(long_shape), long_shape.shared_tokens);
    pass = pass && plan_coverage(long_shape, long_plan) && long_plan.shared_items == 128 && long_plan.private_items == 40;
    pass = pass && split_rule_passes();
    if (!pass) throw std::runtime_error("E2 planner self-test failed");
    return Json::object({{"name", "planner_self_test"}, {"pass", true}});
}

struct Layer {
    DeviceBuffer<float> query;
    std::vector<DeviceSpan> spans;
    std::vector<AttentionRowsSpan> descriptors;
    std::unique_ptr<DeviceBuffer<AttentionRowsSpan>> device_spans;
    Layer(const Shape &shape, uint64_t seed) : query(shape.views.size() * kHeads * kDim) {
        generate_query(query, seed);
        for (size_t i = 0; i < shape.spans.size(); ++i) {
            const auto &span = shape.spans[i];
            spans.emplace_back(span.start, span.mapped, span.capacity, seed, 1 + 2 * i);
            descriptors.push_back(spans.back().descriptor);
        }
        plant_spikes<<<kHeads, kDim>>>(spans[0].key.get(), shape.spans[0].capacity,
                                     shape.spans[0].mapped, query.get());
        CUDA_CHECK(cudaGetLastError());
        device_spans = std::make_unique<DeviceBuffer<AttentionRowsSpan>>(descriptors);
    }
    std::vector<HostSpan> host_spans() const {
        std::vector<HostSpan> result;
        for (const auto &span : spans) result.push_back(span.download());
        return result;
    }
};

size_t total_span_count(const Views &views) {
    size_t count = 0;
    for (const auto &view : views) count += view.size();
    return count;
}

struct LaunchState {
    Plan plan;
    uint32_t rows;
    uint32_t capacity;
    uint32_t shared_tokens;
    DeviceBuffer<uint32_t> chunks;
    DeviceBuffer<AttentionRowsWork> work;
    DeviceBuffer<uint32_t> counts;
    DeviceBuffer<uint32_t> views;
    DeviceBuffer<uint32_t> span_counts;
    DeviceBuffer<uint32_t> positions;
    DeviceBuffer<const uint32_t *> position_pointers;
    DeviceBuffer<uint32_t> view_tokens;
    DeviceBuffer<float> output;
    DeviceBuffer<float> maximum;
    DeviceBuffer<float> sum;
    DeviceBuffer<float> partial;
    LaunchState(const Views &views, const std::vector<AttentionRowsSpan> &spans,
                const std::vector<uint32_t> &position, uint32_t shared)
        : plan(plan_rows(views, spans, shared)), rows(views.size()),
          capacity(*std::max_element(plan.split_count.begin(), plan.split_count.end())),
          shared_tokens(shared), chunks(size_t(rows) * capacity),
          work(plan.work), counts(plan.split_count), positions(position), position_pointers(rows), view_tokens(rows),
          views(total_span_count(views)), span_counts(rows),
          output(size_t(rows) * kHeads * kDim), maximum(size_t(rows) * kHeads * capacity * kAttentionRowsPartialPlanes),
          sum(maximum.size()), partial(maximum.size() * kDim) {
        std::vector<const uint32_t *> pointers;
        std::vector<uint32_t> tokens;
        std::vector<uint32_t> view_table;
        std::vector<uint32_t> counts;
        std::vector<uint32_t> chunk_table(size_t(rows) * capacity);
        for (uint32_t row = 0; row < rows; ++row) {
            std::copy(plan.split_chunks[row].begin(), plan.split_chunks[row].end(),
                      chunk_table.begin() + size_t(row) * capacity);
            pointers.push_back(positions.get() + row);
            const auto &last = spans[views[row].back()];
            tokens.push_back(last.logical_start + last.mapped_tokens);
            counts.push_back(views[row].size());
            view_table.insert(view_table.end(), views[row].begin(), views[row].end());
        }
        chunks.upload(chunk_table);
        position_pointers.upload(pointers);
        view_tokens.upload(tokens);
        this->views.upload(view_table);
        span_counts.upload(counts);
        CUDA_CHECK(cudaMemset(output.get(), 0xff, output.size() * sizeof(float)));
        CUDA_CHECK(cudaMemset(maximum.get(), 0xff, maximum.size() * sizeof(float)));
        CUDA_CHECK(cudaMemset(sum.get(), 0xff, sum.size() * sizeof(float)));
        CUDA_CHECK(cudaMemset(partial.get(), 0xff, partial.size() * sizeof(float)));
    }
    void launch(const Layer &layer, const float *query) {
        const AttentionRowsArgs args{query, output.get(), position_pointers.get(), view_tokens.get(), nullptr,
            layer.device_spans->get(), views.get(), span_counts.get(), work.get(), uint32_t(plan.work.size()),
            counts.get(), chunks.get(), maximum.get(), sum.get(), partial.get(),
            rows, kHeads, kKvHeads, capacity, kDim, shared_tokens};
        CUDA_CHECK(attention_rows_launch(args, nullptr));
    }
};

std::vector<float> run_variant(const Layer &layer, const Shape &shape,
                               const std::vector<uint32_t> &selection, uint32_t shared) {
    const auto original_query = layer.query.download();
    Views views;
    std::vector<uint32_t> positions;
    std::vector<float> query;
    for (uint32_t row : selection) {
        views.push_back(shape.views[row]);
        positions.push_back(shape.positions[row]);
        const auto first = original_query.begin() + size_t(row) * kHeads * kDim;
        query.insert(query.end(), first, first + kHeads * kDim);
    }
    DeviceBuffer<float> device_query(query);
    LaunchState state(views, layer.descriptors, positions, shared);
    state.launch(layer, device_query.get());
    return state.output.download();
}

void compare_rows(Report &report, const std::string &name, const std::vector<float> &baseline,
                  const std::vector<float> &variant, const std::vector<uint32_t> &selection) {
    for (size_t i = 0; i < selection.size(); ++i) {
        const size_t width = kHeads * kDim;
        const bool equal = std::memcmp(baseline.data() + size_t(selection[i]) * width,
                                       variant.data() + i * width, width * sizeof(float)) == 0;
        report.add_check(name + "/row_" + std::to_string(selection[i]), equal);
    }
}

void check_oracle(Report &report, const std::string &name, const Shape &shape,
                  const Layer &layer, const std::vector<float> &output) {
    const auto rows = row_indices(shape.views.size());
    const auto expected = oracle(layer.query.download(), shape.views, shape.positions, layer.host_spans(), rows);
    report.add_oracle(name, output_error(output, expected, rows), kE2MaxAbsError,
                      std::numeric_limits<double>::infinity(), rows);
}

void check_mixed(Report &report) {
    const Shape shape = mixed_shape();
    Layer layer(shape, kSeed);
    const auto all = row_indices(5);
    const auto baseline = run_variant(layer, shape, all, shape.shared_tokens);
    check_oracle(report, "mixed_spans", shape, layer, baseline);
    compare_rows(report, "mixed_spans/shared_zero", baseline, run_variant(layer, shape, all, 0), all);
    const std::vector<uint32_t> reversed{4, 3, 2, 1, 0};
    compare_rows(report, "mixed_spans/reversed", baseline, run_variant(layer, shape, reversed, 1000), reversed);
    const std::vector<uint32_t> reduced{0, 2, 4};
    compare_rows(report, "mixed_spans/removed", baseline, run_variant(layer, shape, reduced, 1000), reduced);
    for (uint32_t row : all) {
        const uint32_t end = shape.spans[shape.views[row].back()].start + shape.spans[shape.views[row].back()].mapped;
        compare_rows(report, "mixed_spans/alone", baseline, run_variant(layer, shape, {row}, end), {row});
    }
}

struct Measurement {
    uint32_t rows;
    uint32_t suffix;
    uint64_t bytes;
    Samples samples;
    double rate() const { return double(bytes) / (samples.median * 1e6); }
};

uint64_t tree_stack_bytes(const Plan &plan) {
    const uint32_t rows = plan.split_count.size();
    if (rows <= 4 || attention_rows_detail::phased_base_shared_bytes<kDim>(rows) +
        attention_rows_detail::shared_tree_bytes<kDim>(rows) <=
        attention_rows_detail::kAttentionRowsSharedMemoryBudget) return 0;
    uint64_t states = 0;
    for (const auto &work : plan.work) {
        const uint32_t chunks = work.tile_count / kAttentionRowsMinSplitTiles;
        states += uint64_t(work.row_count) * 4 * (chunks / 8 + chunks / 16);
    }
    return 2 * states * (kDim + 2) * sizeof(float);
}

uint64_t bytes_per_call(const Shape &shape, const Plan &plan) {
    const uint64_t kv = 2ULL * kKvHeads * kDim * sizeof(__half) *
                        (shape.prefix + shape.views.size() * shape.suffix);
    const uint64_t splits = std::accumulate(plan.split_count.begin(), plan.split_count.end(), uint64_t(0));
    return kv + 2ULL * kHeads * splits * (kDim + 2) * sizeof(float) + tree_stack_bytes(plan);
}

Json measurement_json(const Shape &shape, const LaunchState &state, const Measurement &measurement) {
    return Json::object({{"rows", measurement.rows}, {"prefix_tokens", shape.prefix},
        {"suffix_tokens", shape.suffix}, {"shared_tokens", shape.shared_tokens}, {"layers", 8},
        {"warmup_passes", 2}, {"repetitions", 5}, {"samples_us", Json::numbers(measurement.samples.us)},
        {"median_us", measurement.samples.median}, {"min_us", measurement.samples.minimum},
        {"max_us", measurement.samples.maximum}, {"bytes_per_call", measurement.bytes},
        {"effective_tb_s", measurement.rate()}, {"shared_work_items", state.plan.shared_items},
        {"private_work_items", state.plan.private_items}, {"grid_size", uint32_t(state.plan.work.size())},
        {"split_counts", Json::numbers(state.plan.split_count)}, {"split_capacity", state.capacity},
        {"tile_tokens", kAttentionRowsTile}, {"target_splits", kE2LegacyTargetSplits},
        {"min_split_tiles", kAttentionRowsMinSplitTiles}, {"split_rule", kE2SplitRule},
        {"max_block_chunks", kAttentionRowsMaxBlockChunks},
        {"partial_planes", kAttentionRowsPartialPlanes},
        {"tree_stack_bytes_per_call", tree_stack_bytes(state.plan)}});
}

void check_large(Report &report, const Shape &shape, Layer &layer, LaunchState &state) {
    state.launch(layer, layer.query.get());
    const auto output = state.output.download();
    const auto name = "prefix_131072_rows_" + std::to_string(shape.views.size()) +
                      "_suffix_" + std::to_string(shape.suffix);
    check_oracle(report, name, shape, layer, output);
    if (shape.views.size() == 5 && shape.suffix == 512) {
        const auto rows = row_indices(5);
        compare_rows(report, name + "/shared_zero", output, run_variant(layer, shape, rows, 0), rows);
    }
}

std::vector<Measurement> large_shapes(const Options &options, Report &report) {
    std::vector<Measurement> measurements;
    for (uint32_t suffix : {0u, 512u, 1024u}) {
        for (uint32_t rows : {1u, 5u}) {
            const auto shape = timing_shape(rows, suffix);
            std::vector<std::unique_ptr<Layer>> layers;
            layers.push_back(std::make_unique<Layer>(shape, kSeed));
            LaunchState state(shape.views, layers[0]->descriptors, shape.positions, shape.shared_tokens);
            if (options.correctness) check_large(report, shape, *layers[0], state);
            if (!options.timing) continue;
            for (uint32_t layer = 1; layer < 8; ++layer) layers.push_back(std::make_unique<Layer>(shape, kSeed + layer));
            const auto samples = measure(8, [&](uint32_t layer) { state.launch(*layers[layer], layers[layer]->query.get()); });
            Measurement measurement{rows, suffix, bytes_per_call(shape, state.plan), samples};
            report.timings.push_back(measurement_json(shape, state, measurement));
            measurements.push_back(measurement);
        }
    }
    return measurements;
}

void evaluate_timing(Report &report, const std::vector<Measurement> &measurements) {
    std::vector<Json> criteria;
    report.performance_pass = measurements.size() == 6;
    for (size_t i = 0; i + 1 < measurements.size(); i += 2) {
        const auto &single = measurements[i];
        const auto &batch = measurements[i + 1];
        const bool rate_pass = batch.rate() >= 0.8;
        const bool time_pass = batch.samples.median <= 1.1 * single.samples.median;
        report.performance_pass = report.performance_pass && rate_pass && time_pass;
        criteria.push_back(Json::object({{"suffix_tokens", batch.suffix}, {"rate_pass", rate_pass},
            {"time_pass", time_pass}, {"time_ratio", batch.samples.median / single.samples.median}}));
    }
    report.criteria = Json::object({{"minimum_tb_s", 0.8}, {"maximum_time_ratio", 1.1},
        {"shapes", Json::array(criteria)}});
}
}

int main(int argc, char **argv) {
    return harness_main("E2", argc, argv, [](const Options &options, Report &report) {
        report.tolerances = Json::object({{"max_abs_error", kE2MaxAbsError}, {"bitwise", kE2BitwiseTolerance}});
        report.criteria = Json::object({{"minimum_tb_s", 0.8}, {"maximum_time_ratio", 1.1}, {"shapes", Json::array({})}});
        if (options.correctness) report.checks.push_back(planner_self_test());
        if (options.self_test) { report.correctness_complete = true; return; }
        if (options.correctness) check_mixed(report);
        const auto measurements = large_shapes(options, report);
        report.correctness_complete = options.correctness;
        report.timing_complete = options.timing;
        if (options.timing) evaluate_timing(report, measurements);
    });
}
