use super::*;
use leone::{CausalConvShape, GatedDeltaStep};
use serde_json::Value;

const RECURRENT: &str = include_str!("../../../../research/oracle/fixtures/qwen35-recurrent.json");
const ATTENTION: &str =
    include_str!("../../../../research/oracle/fixtures/qwen35-full-attention.json");
const HEAD256: &str = include_str!("../../../../research/oracle/fixtures/qwen35-head256.json");

fn floats(tensor: &Value) -> Vec<f32> {
    tensor["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn count(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn close_fixture(fixture: &Value, actual: &[f32], expected: &[f32]) {
    oracle_support::assert_close(
        "executed hybrid layer fixture",
        actual,
        expected,
        fixture["tolerance"]["absolute"].as_f64().unwrap() as f32,
        fixture["tolerance"]["relative"].as_f64().unwrap() as f32,
    );
}

fn projection64(weights: &[f32], input: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(input.len())
        .map(|row| {
            row.iter()
                .zip(input)
                .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
                .sum::<f64>() as f32
        })
        .collect()
}

fn rope_shape(config: &Value, heads: usize) -> HeadNormRopeShape {
    let width = count(&config["head_dim"]);
    let rope = &config["rope_parameters"];
    let rotary = (width as f64 * rope["partial_rotary_factor"].as_f64().unwrap()) as usize;
    HeadNormRopeShape::new(
        heads,
        width,
        rotary,
        rope["rope_theta"].as_f64().unwrap() as f32,
        std::array::from_fn(|axis| count(&rope["mrope_section"][axis])),
        config["rms_norm_eps"].as_f64().unwrap() as f32,
    )
    .unwrap()
}

#[test]
fn attention_activations_match_executed_head24_and_head256_layers() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for source in [ATTENTION, HEAD256] {
        let fixture: Value = serde_json::from_str(source).unwrap();
        for index in [1, 3] {
            for call in fixture["cases"][index]["calls"].as_array().unwrap() {
                attention_step(&mut backend, &fixture, call);
            }
        }
    }
}

fn attention_step(backend: &mut MetalBackend, fixture: &Value, call: &Value) {
    let config = &fixture["config"];
    let width = count(&config["head_dim"]);
    let heads = count(&config["num_attention_heads"]);
    let traces = &call["trace"];
    let packed = upload_f32(backend, &floats(&traces["self_attn.q_proj"]));
    let mut query = upload_f32(backend, &vec![0.0; heads * width]);
    let mut gate = upload_f32(backend, &vec![0.0; heads * width]);
    backend
        .split_query_gate(
            &packed,
            &mut query,
            &mut gate,
            QueryGateShape::new(heads, width).unwrap(),
        )
        .unwrap();
    fixture_norm_rope(backend, fixture, call, &query, "q", heads);
    let key = upload_f32(backend, &floats(&traces["self_attn.k_proj"]));
    fixture_norm_rope(
        backend,
        fixture,
        call,
        &key,
        "k",
        count(&config["num_key_value_heads"]),
    );
    let attended = upload_f32(backend, &floats(&traces["eager_attention_forward:0"]));
    let mut result = upload_f32(backend, &vec![0.0; heads * width]);
    backend
        .sigmoid_gate(
            &attended,
            &gate,
            &mut result,
            VectorShape::new(heads, width).unwrap(),
        )
        .unwrap();
    let result = read_f32(backend, &result, heads * width);
    let projected = projection64(
        &floats(&fixture["weights"]["self_attn.o_proj.weight"]),
        &result,
    );
    close_fixture(fixture, &projected, &floats(&traces["self_attn.o_proj"]));
}

fn fixture_norm_rope(
    backend: &mut MetalBackend,
    fixture: &Value,
    call: &Value,
    input: &MetalBuffer,
    kind: &str,
    heads: usize,
) {
    let shape = rope_shape(&fixture["config"], heads);
    let direct: Vec<_> = floats(&fixture["weights"][format!("self_attn.{kind}_norm.weight")])
        .iter()
        .map(|value| value + 1.0)
        .collect();
    let weights = upload_f32(backend, &direct);
    let elements = shape.vectors().elements().unwrap();
    let mut output = upload_f32(backend, &vec![0.0; elements]);
    let positions = std::array::from_fn(|axis| count(&call["positions"]["values"][axis]));
    backend
        .head_norm_rope(
            input,
            &weights,
            &mut output,
            shape,
            MropePosition::Axes(positions),
        )
        .unwrap();
    let trace = if kind == "q" {
        "apply_rotary_pos_emb:0"
    } else {
        "apply_rotary_pos_emb:1"
    };
    close_fixture(
        fixture,
        &read_f32(backend, &output, elements),
        &floats(&call["trace"][trace]),
    );
}

fn recurrent_layout(config: &Value, order: HeadOrder) -> HeadLayout {
    let delta = GatedDeltaShape::new(
        count(&config["linear_num_key_heads"]),
        count(&config["linear_num_value_heads"]),
        count(&config["linear_key_head_dim"]),
        count(&config["linear_value_head_dim"]),
    )
    .unwrap();
    HeadLayout::new(delta, order).unwrap()
}

fn stored_qkv(values: &[f32], layout: HeadLayout, taps: usize) -> Vec<f32> {
    let offset = 2 * layout.delta().query_elements() * taps;
    let mut result = values[..offset].to_vec();
    result.extend(stored(
        &values[offset..],
        layout,
        layout.delta().value_dim() * taps,
    ));
    result
}

struct RecurrentFixtureState {
    layout: HeadLayout,
    conv: CausalConvShape,
    weights: MetalBuffer,
    history: MetalBuffer,
    matrix: MetalBuffer,
}

impl RecurrentFixtureState {
    fn new(backend: &mut MetalBackend, fixture: &Value, case: &Value, order: HeadOrder) -> Self {
        let layout = recurrent_layout(&fixture["config"], order);
        let width = count(&fixture["config"]["linear_conv_kernel_dim"]);
        let conv = CausalConvShape::new(layout.packed_qkv_elements(), width).unwrap();
        let weights = stored_qkv(
            &floats(&fixture["weights"]["linear_attn.conv1d.weight"]),
            layout,
            width,
        );
        let matrix = initial_values(case, "matrix", layout.delta().state_elements());
        let history = stored_qkv(
            &initial_values(case, "history", conv.state_elements()),
            layout,
            width,
        );
        Self {
            layout,
            conv,
            weights: upload_f32(backend, &weights),
            history: upload_f32(backend, &history),
            matrix: upload_f32(backend, &matrix),
        }
    }

    fn step(&mut self, backend: &mut MetalBackend, fixture: &Value, call: &Value) {
        let convolved = self.convolve(backend, fixture, call);
        let shape = self.layout.delta();
        let mut query = upload_f32(backend, &vec![0.0; shape.query_elements()]);
        let mut key = upload_f32(backend, &vec![0.0; shape.query_elements()]);
        let mut value = upload_f32(backend, &vec![0.0; shape.value_elements()]);
        backend
            .unpack_recurrent_qkv(&convolved, &mut query, &mut key, &mut value, self.layout)
            .unwrap();
        let (decay, beta) = fixture_gates(backend, fixture, call, self.layout);
        let mut output = upload_f32(backend, &vec![0.0; shape.value_elements()]);
        backend
            .recurrent_gated_delta(
                GatedDeltaStep {
                    query: &query,
                    key: &key,
                    value: &value,
                    log_decay: &decay,
                    beta: &beta,
                },
                &mut self.matrix,
                &mut output,
                shape,
            )
            .unwrap();
        close_fixture(
            fixture,
            &read_f32(backend, &output, shape.value_elements()),
            &floats(&call["trace"]["delta_output"]),
        );
        close_fixture(
            fixture,
            &read_f32(backend, &self.matrix, shape.state_elements()),
            &floats(&call["state"]["matrix"]),
        );
        recurrent_output(backend, fixture, call, &output, self.layout);
    }

    fn convolve(
        &mut self,
        backend: &mut MetalBackend,
        fixture: &Value,
        call: &Value,
    ) -> MetalBuffer {
        let values = stored_qkv(
            &floats(&call["trace"]["linear_attn.in_proj_qkv"]),
            self.layout,
            1,
        );
        let input = upload_f32(backend, &values);
        let mut output = upload_f32(backend, &vec![0.0; self.conv.channels()]);
        backend
            .causal_conv_silu(
                &input,
                &self.weights,
                &mut self.history,
                &mut output,
                self.conv,
            )
            .unwrap();
        let trace = &call["trace"];
        let tensor = trace
            .get("causal_conv1d_update:0")
            .unwrap_or(&trace["causal_conv1d_fn:0"]);
        let raw = floats(tensor);
        let columns = raw.len() / self.conv.channels();
        let grouped: Vec<_> = raw
            .chunks_exact(columns)
            .map(|row| row[columns - 1])
            .collect();
        close_fixture(
            fixture,
            &read_f32(backend, &output, values.len()),
            &stored_qkv(&grouped, self.layout, 1),
        );
        let expected = stored_qkv(
            &floats(&call["state"]["history"]),
            self.layout,
            self.conv.kernel_width(),
        );
        assert_eq!(
            bits(&read_f32(backend, &self.history, expected.len())),
            bits(&expected)
        );
        output
    }
}

fn initial_values(case: &Value, name: &str, count: usize) -> Vec<f32> {
    case["initial_state"]
        .get(name)
        .map_or_else(|| vec![0.0; count], floats)
}

fn fixture_gates(
    backend: &mut MetalBackend,
    fixture: &Value,
    call: &Value,
    layout: HeadLayout,
) -> (MetalBuffer, MetalBuffer) {
    let alpha = floats(&call["trace"]["linear_attn.in_proj_a"]);
    let beta = floats(&call["trace"]["linear_attn.in_proj_b"]);
    let negative: Vec<_> = floats(&fixture["weights"]["linear_attn.A_log"])
        .iter()
        .map(|value| -value.exp())
        .collect();
    let bias = floats(&fixture["weights"]["linear_attn.dt_bias"]);
    let inputs = GateBuffers::new(backend, [&alpha, &beta, &negative, &bias], layout);
    let mut decay = upload_f32(backend, &vec![0.0; alpha.len()]);
    let mut probability = upload_f32(backend, &vec![0.0; alpha.len()]);
    backend
        .recurrent_gates(inputs.borrow(), &mut decay, &mut probability, layout)
        .unwrap();
    backend.synchronize().unwrap();
    (decay, probability)
}

fn recurrent_output(
    backend: &mut MetalBackend,
    fixture: &Value,
    call: &Value,
    input: &MetalBuffer,
    layout: HeadLayout,
) {
    let values = floats(&call["trace"]["linear_attn.in_proj_z"]);
    let tiled = upload_f32(
        backend,
        &stored(&values, layout, layout.delta().value_dim()),
    );
    let mut gate = upload_f32(backend, &vec![0.0; values.len()]);
    let weights = upload_f32(
        backend,
        &floats(&fixture["weights"]["linear_attn.norm.weight"]),
    );
    let mut output = upload_f32(backend, &vec![0.0; values.len()]);
    let mut result = upload_f32(backend, &vec![0.0; values.len()]);
    backend
        .reorder_recurrent_values(&tiled, &mut gate, layout, HeadDirection::StoredToGrouped)
        .unwrap();
    let shape = VectorShape::new(layout.delta().value_heads(), layout.delta().value_dim()).unwrap();
    backend
        .gated_rms_norm(input, &gate, &weights, &mut output, shape, 1e-6)
        .unwrap();
    close_fixture(
        fixture,
        &read_f32(backend, &output, values.len()),
        &floats(&call["trace"]["linear_attn.norm"]),
    );
    backend
        .reorder_recurrent_values(&output, &mut result, layout, HeadDirection::GroupedToStored)
        .unwrap();
    let original = floats(&fixture["weights"]["linear_attn.out_proj.weight"]);
    let matrix: Vec<_> = original
        .chunks_exact(values.len())
        .flat_map(|row| stored(row, layout, layout.delta().value_dim()))
        .collect();
    let projected = projection64(&matrix, &read_f32(backend, &result, values.len()));
    close_fixture(
        fixture,
        &projected,
        &floats(&call["trace"]["linear_attn.out_proj"]),
    );
}

#[test]
fn recurrent_operations_match_executed_cold_and_warm_layers() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let fixture: Value = serde_json::from_str(RECURRENT).unwrap();
    for order in [HeadOrder::Grouped, HeadOrder::GgufTiled] {
        for index in [1, 3] {
            let case = &fixture["cases"][index];
            let mut state = RecurrentFixtureState::new(&mut backend, &fixture, case, order);
            for call in case["calls"].as_array().unwrap() {
                state.step(&mut backend, &fixture, call);
            }
        }
    }
}
