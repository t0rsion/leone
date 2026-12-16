use leone::backend::{
    fallback::logit_digest, DecodeRow, DecodeRows, HeadDirection, HeadLayout, HeadNormRopeShape,
    HeadOrder, KvAppendRow, KvAppendRows, MropePosition, RecurrentGateInputs, RecurrentRowInputs,
    RecurrentRows, RecurrentSlabLayout, RowPositions, Rows, RowsMut,
};
use leone::test_support::upload_f32 as upload;
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, CpuBackend, CpuBuffer, GatedDeltaShape,
    GatedDeltaStep, KvReadSpan, KvReadView, KvWriteSpan, Position, RecurrentShape, VectorShape,
};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use std::num::NonZeroUsize;

fn zeros(backend: &mut CpuBackend, elements: usize) -> CpuBuffer {
    backend
        .allocate(BufferLayout::f32(elements).unwrap())
        .unwrap()
}

fn words(backend: &mut CpuBackend, values: &[u32]) -> CpuBuffer {
    let mut buffer = backend
        .allocate(BufferLayout::u32(values.len()).unwrap())
        .unwrap();
    backend.write_u32(&mut buffer, values).unwrap();
    buffer
}

fn read(backend: &mut CpuBackend, buffer: &CpuBuffer) -> Vec<f32> {
    let n = backend.download_buffer(buffer).unwrap().layout().elements();
    let mut values = vec![0.0; n];
    backend.read_f32(buffer, &mut values).unwrap();
    values
}

fn read_words(backend: &mut CpuBackend, buffer: &CpuBuffer) -> Vec<u32> {
    let n = backend.download_buffer(buffer).unwrap().layout().elements();
    let mut values = vec![0; n];
    backend.read_u32(buffer, &mut values).unwrap();
    values
}

fn bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

fn random(rng: &mut SmallRng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-0.5..0.5)).collect()
}

fn permuted_rows(rng: &mut SmallRng, n: usize, width: usize) -> Vec<f32> {
    let data = random(rng, n * width);
    let mut order: Vec<_> = (0..n).collect();
    order.shuffle(rng);
    order
        .into_iter()
        .flat_map(|r| data[r * width..(r + 1) * width].to_vec())
        .collect()
}

#[test]
fn norm_rows_match_single_rows() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(101);
    for n in 1..=8 {
        let data = permuted_rows(&mut rng, n, 32);
        let input = upload(&mut backend, &data);
        let weight = upload(&mut backend, &random(&mut rng, 32));
        let mut output = upload(&mut backend, &vec![19.0; (n + 1) * 32]);
        backend
            .rms_norm_rows_q8(
                Rows::new(&input, n, 32).unwrap(),
                &weight,
                RowsMut::new(&mut output, n, 32).unwrap(),
                1e-6,
            )
            .unwrap();
        let actual = read(&mut backend, &output);
        for (r, row) in data.chunks_exact(32).enumerate() {
            let one = upload(&mut backend, row);
            let mut expected = zeros(&mut backend, 32);
            backend
                .rms_norm_rows_q8(
                    Rows::new(&one, 1, 32).unwrap(),
                    &weight,
                    RowsMut::new(&mut expected, 1, 32).unwrap(),
                    1e-6,
                )
                .unwrap();
            bits_equal(
                &actual[r * 32..(r + 1) * 32],
                &read(&mut backend, &expected),
            );
            backend
                .rms_norm(
                    &one,
                    &weight,
                    &mut expected,
                    VectorShape::new(1, 32).unwrap(),
                    1e-6,
                )
                .unwrap();
            bits_equal(
                &actual[r * 32..(r + 1) * 32],
                &read(&mut backend, &expected),
            );
        }
        bits_equal(&actual[n * 32..], &[19.0; 32]);
    }
}

#[test]
fn rope_rows_match_single_rows_with_host_and_device_positions() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(102);
    let shape = HeadNormRopeShape::new(4, 8, 6, 10000.0, [1, 1, 1], 1e-6).unwrap();
    let weight = upload(&mut backend, &random(&mut rng, 8));
    for n in 1..=8 {
        let data = permuted_rows(&mut rng, n, 32);
        let input = upload(&mut backend, &data);
        let positions: Vec<_> = (0..n).map(|r| 3 + r * 7).collect();
        let mut device_values: Vec<_> = positions.iter().map(|&p| p as u32).collect();
        device_values.push(u32::MAX);
        let device = words(&mut backend, &device_values);
        for positions in [
            RowPositions::Host(&positions),
            RowPositions::Device {
                positions: &device,
                rows: NonZeroUsize::new(n).unwrap(),
            },
        ] {
            check_rope(&mut backend, &input, &weight, shape, positions, &data);
        }
    }
}

fn check_rope(
    backend: &mut CpuBackend,
    input: &CpuBuffer,
    weight: &CpuBuffer,
    shape: HeadNormRopeShape,
    positions: RowPositions<'_, CpuBuffer>,
    data: &[f32],
) {
    let n = data.len() / 32;
    let mut output = upload(backend, &vec![19.0; (n + 1) * 32]);
    backend
        .head_norm_rope_rows(
            Rows::new(input, n, 32).unwrap(),
            weight,
            RowsMut::new(&mut output, n, 32).unwrap(),
            shape,
            positions,
        )
        .unwrap();
    let actual = read(backend, &output);
    for (r, row) in data.chunks_exact(32).enumerate() {
        let one = upload(backend, row);
        let mut expected = zeros(backend, 32);
        let position = [3 + r * 7];
        backend
            .head_norm_rope_rows(
                Rows::new(&one, 1, 32).unwrap(),
                weight,
                RowsMut::new(&mut expected, 1, 32).unwrap(),
                shape,
                RowPositions::Host(&position),
            )
            .unwrap();
        bits_equal(&actual[r * 32..(r + 1) * 32], &read(backend, &expected));
        backend
            .head_norm_rope(
                &one,
                weight,
                &mut expected,
                shape,
                MropePosition::Text(Position::Host(position[0])),
            )
            .unwrap();
        bits_equal(&actual[r * 32..(r + 1) * 32], &read(backend, &expected));
    }
    bits_equal(&actual[n * 32..], &[19.0; 32]);
}

#[test]
fn argmax_and_digest_rows_match_single_rows_and_preserve_tail() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(103);
    for n in 1..=8 {
        let mut data = permuted_rows(&mut rng, n, 8);
        data[..8].copy_from_slice(&[
            f32::NAN,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::NEG_INFINITY,
        ]);
        if n > 1 {
            data[8..16].copy_from_slice(&[0.0, 3.0, 3.0, -1.0, 3.0, 0.0, -0.0, 2.0]);
        }
        let mut ordered: Vec<_> = data.chunks_exact(8).collect();
        ordered.shuffle(&mut rng);
        let data: Vec<_> = ordered.into_iter().flatten().copied().collect();
        let mut storage = data.clone();
        storage.extend_from_slice(&[f32::INFINITY; 8]);
        let input = upload(&mut backend, &storage);
        let mut maxima = words(&mut backend, &vec![97; n + 3]);
        let mut digests = words(&mut backend, &vec![97; 8 * n + 3]);
        backend
            .argmax_rows(Rows::new(&input, n, 8).unwrap(), &mut maxima, 0)
            .unwrap();
        backend
            .logit_digest_rows(Rows::new(&input, n, 8).unwrap(), &mut digests, 0)
            .unwrap();
        let maxima = read_words(&mut backend, &maxima);
        let digests = read_words(&mut backend, &digests);
        for (r, row) in data.chunks_exact(8).enumerate() {
            let one = upload(&mut backend, row);
            let mut expected = words(&mut backend, &[0]);
            backend.argmax(&one, &mut expected).unwrap();
            assert_eq!(maxima[r], read_words(&mut backend, &expected)[0]);
            backend
                .argmax_rows(Rows::new(&one, 1, 8).unwrap(), &mut expected, 0)
                .unwrap();
            assert_eq!(maxima[r], read_words(&mut backend, &expected)[0]);
            let expected: Vec<_> = logit_digest(row)
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(&digests[r * 8..(r + 1) * 8], expected);
            let mut one_digest = words(&mut backend, &[0; 8]);
            backend
                .logit_digest_rows(Rows::new(&one, 1, 8).unwrap(), &mut one_digest, 0)
                .unwrap();
            assert_eq!(read_words(&mut backend, &one_digest), expected);
        }
        assert_eq!(&maxima[n..], &[97; 3]);
        assert_eq!(&digests[8 * n..], &[97; 3]);
    }
}

struct Cache {
    key: CpuBuffer,
    value: CpuBuffer,
    start: usize,
    tokens: usize,
    capacity: usize,
}

impl Cache {
    fn new(backend: &mut CpuBackend, rng: &mut SmallRng, start: usize, tokens: usize) -> Self {
        let capacity = tokens + 2;
        Self {
            key: upload(backend, &random(rng, 16 * capacity)),
            value: upload(backend, &random(rng, 16 * capacity)),
            start,
            tokens,
            capacity,
        }
    }
    fn span(&self) -> KvReadSpan<'_, CpuBuffer> {
        KvReadSpan::new(
            &self.key,
            &self.value,
            self.start,
            self.tokens,
            self.capacity,
        )
        .unwrap()
    }
    fn target(&mut self) -> KvWriteSpan<'_, CpuBuffer> {
        KvWriteSpan::new(&mut self.key, &mut self.value, self.start, self.capacity).unwrap()
    }
}

#[test]
fn attention_rows_match_single_rows_with_shared_prefix() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(104);
    let shape = AttentionShape::new(4, 2, 8, 16).unwrap();
    let prefix = Cache::new(&mut backend, &mut rng, 0, 2);
    for n in 1..=8 {
        let mut suffixes: Vec<_> = (0..n)
            .map(|r| Cache::new(&mut backend, &mut rng, 2, r + 1))
            .collect();
        suffixes.shuffle(&mut rng);
        let spans: Vec<_> = suffixes
            .iter()
            .map(|suffix| [prefix.span(), suffix.span()])
            .collect();
        let rows: Vec<_> = spans
            .iter()
            .map(|spans| DecodeRow {
                cache: KvReadView::new(spans).unwrap(),
                position: Position::Host(spans[1].mapped_end() - 1),
            })
            .collect();
        let data = permuted_rows(&mut rng, n, 32);
        let input = upload(&mut backend, &data);
        let mut expected = Vec::new();
        for (row, values) in rows.iter().zip(data.chunks_exact(32)) {
            let one = upload(&mut backend, values);
            let mut output = zeros(&mut backend, 32);
            backend
                .attention_decode_rows(DecodeRows {
                    query: Rows::new(&one, 1, 32).unwrap(),
                    output: RowsMut::new(&mut output, 1, 32).unwrap(),
                    rows: std::slice::from_ref(row),
                    shared_tokens: 0,
                    shape,
                })
                .unwrap();
            let actual = read(&mut backend, &output);
            backend
                .attention_decode_spans(&one, row.cache, &mut output, shape, row.position)
                .unwrap();
            bits_equal(&actual, &read(&mut backend, &output));
            expected.extend(actual);
        }
        for shared_tokens in [0, 1, 2] {
            let mut output = upload(&mut backend, &vec![19.0; (n + 1) * 32]);
            backend
                .attention_decode_rows(DecodeRows {
                    query: Rows::new(&input, n, 32).unwrap(),
                    output: RowsMut::new(&mut output, n, 32).unwrap(),
                    rows: &rows,
                    shared_tokens,
                    shape,
                })
                .unwrap();
            let actual = read(&mut backend, &output);
            bits_equal(&actual[..n * 32], &expected);
            bits_equal(&actual[n * 32..], &[19.0; 32]);
        }
        if n > 1 {
            let mut output = upload(&mut backend, &vec![19.0; n * 32]);
            let before = backend.download_buffer(&output).unwrap();
            let error = backend.attention_decode_rows(DecodeRows {
                query: Rows::new(&input, n, 32).unwrap(),
                output: RowsMut::new(&mut output, n, 32).unwrap(),
                rows: &rows,
                shared_tokens: 3,
                shape,
            });
            assert!(matches!(error, Err(BackendError::Operation { .. })));
            assert_eq!(backend.download_buffer(&output).unwrap(), before);
        }
    }
}

#[test]
fn kv_append_rows_match_single_rows() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(105);
    let shape = AttentionShape::new(4, 2, 8, 16).unwrap();
    for n in 1..=8 {
        let key_data = permuted_rows(&mut rng, n, 16);
        let value_data = permuted_rows(&mut rng, n, 16);
        let key = upload(&mut backend, &key_data);
        let value = upload(&mut backend, &value_data);
        let mut targets: Vec<_> = (0..n)
            .map(|r| Cache::new(&mut backend, &mut rng, r, 3))
            .collect();
        targets.shuffle(&mut rng);
        let mut expected = Vec::new();
        for (r, target) in targets.iter().enumerate() {
            let mut k = backend
                .restore_buffer(&backend_snapshot(&target.key))
                .unwrap();
            let mut v = backend
                .restore_buffer(&backend_snapshot(&target.value))
                .unwrap();
            let one_k = upload(&mut backend, &key_data[r * 16..(r + 1) * 16]);
            let one_v = upload(&mut backend, &value_data[r * 16..(r + 1) * 16]);
            backend
                .kv_append_rows(KvAppendRows {
                    key: Rows::new(&one_k, 1, 16).unwrap(),
                    value: Rows::new(&one_v, 1, 16).unwrap(),
                    shape,
                    rows: &mut [KvAppendRow {
                        target: KvWriteSpan::new(&mut k, &mut v, target.start, target.capacity)
                            .unwrap(),
                        position: Position::Host(target.start + 1),
                    }],
                })
                .unwrap();
            let actual = (
                backend.download_buffer(&k).unwrap(),
                backend.download_buffer(&v).unwrap(),
            );
            let mut scalar_k = backend
                .restore_buffer(&backend_snapshot(&target.key))
                .unwrap();
            let mut scalar_v = backend
                .restore_buffer(&backend_snapshot(&target.value))
                .unwrap();
            backend
                .kv_append_span(
                    &one_k,
                    &one_v,
                    KvWriteSpan::new(&mut scalar_k, &mut scalar_v, target.start, target.capacity)
                        .unwrap(),
                    shape,
                    Position::Host(target.start + 1),
                )
                .unwrap();
            assert_eq!(backend_snapshot(&scalar_k), actual.0);
            assert_eq!(backend_snapshot(&scalar_v), actual.1);
            expected.push(actual);
        }
        let mut rows: Vec<_> = targets
            .iter_mut()
            .map(|target| {
                let position = Position::Host(target.start + 1);
                KvAppendRow {
                    target: target.target(),
                    position,
                }
            })
            .collect();
        backend
            .kv_append_rows(KvAppendRows {
                key: Rows::new(&key, n, 16).unwrap(),
                value: Rows::new(&value, n, 16).unwrap(),
                rows: &mut rows,
                shape,
            })
            .unwrap();
        for (target, (key, value)) in targets.iter().zip(expected) {
            assert_eq!(backend.download_buffer(&target.key).unwrap(), key);
            assert_eq!(backend.download_buffer(&target.value).unwrap(), value);
        }
    }
}

fn backend_snapshot(buffer: &CpuBuffer) -> leone::BufferSnapshot {
    CpuBackend::new().download_buffer(buffer).unwrap()
}

struct RecurrentData {
    layout: HeadLayout,
    slab: RecurrentSlabLayout,
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    convolution: Vec<f32>,
    negative_exp_a: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl RecurrentData {
    fn new(rng: &mut SmallRng, n: usize, order: HeadOrder) -> Self {
        let delta = GatedDeltaShape::new(2, 4, 8, 8).unwrap();
        let layout = HeadLayout::new(delta, order).unwrap();
        let slab = RecurrentSlabLayout::new(RecurrentShape::new(delta, 4).unwrap(), 2).unwrap();
        Self {
            layout,
            slab,
            qkv: permuted_rows(rng, n, layout.packed_qkv_elements()),
            alpha: permuted_rows(rng, n, 4),
            beta: permuted_rows(rng, n, 4),
            convolution: random(rng, slab.shape().convolution().state_elements()),
            negative_exp_a: vec![-0.25, -0.5, -0.75, -1.0],
            dt_bias: random(rng, 4),
        }
    }
    fn buffers(&self, backend: &mut CpuBackend, range: std::ops::Range<usize>) -> RecurrentBuffers {
        let width = self.layout.packed_qkv_elements();
        RecurrentBuffers {
            qkv: upload(backend, &self.qkv[range.start * width..range.end * width]),
            alpha: upload(backend, &self.alpha[range.start * 4..range.end * 4]),
            beta: upload(backend, &self.beta[range.start * 4..range.end * 4]),
            convolution: upload(backend, &self.convolution),
            negative_exp_a: upload(backend, &self.negative_exp_a),
            dt_bias: upload(backend, &self.dt_bias),
            rows: range.len(),
            width,
        }
    }
}

struct RecurrentBuffers {
    qkv: CpuBuffer,
    alpha: CpuBuffer,
    beta: CpuBuffer,
    convolution: CpuBuffer,
    negative_exp_a: CpuBuffer,
    dt_bias: CpuBuffer,
    rows: usize,
    width: usize,
}

impl RecurrentBuffers {
    fn inputs(&self) -> RecurrentRowInputs<'_, CpuBuffer> {
        RecurrentRowInputs {
            qkv: Rows::new(&self.qkv, self.rows, self.width).unwrap(),
            alpha: Rows::new(&self.alpha, self.rows, 4).unwrap(),
            beta: Rows::new(&self.beta, self.rows, 4).unwrap(),
            convolution: &self.convolution,
            negative_exp_a: &self.negative_exp_a,
            dt_bias: &self.dt_bias,
        }
    }
}

fn recurrent_call(
    backend: &mut CpuBackend,
    data: &RecurrentData,
    buffers: &RecurrentBuffers,
    states: &mut [CpuBuffer],
    ranges: &[(usize, usize, usize)],
    output: &mut CpuBuffer,
) -> Result<(), BackendError> {
    let mut sequences: Vec<_> = states
        .iter_mut()
        .zip(ranges)
        .map(|(state, &(first_row, rows, layer))| RecurrentRows {
            state,
            first_row,
            rows: NonZeroUsize::new(rows).unwrap(),
            layer,
        })
        .collect();
    backend.recurrent_rows(
        buffers.inputs(),
        &mut sequences,
        RowsMut::new(output, buffers.rows, 32).unwrap(),
        data.slab,
        data.layout,
    )
}

#[test]
fn recurrent_decode_rows_match_single_rows_and_full_slabs() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(106);
    for order in [HeadOrder::Grouped, HeadOrder::GgufTiled] {
        for n in 1..=8 {
            let data = RecurrentData::new(&mut rng, n, order);
            let buffers = data.buffers(&mut backend, 0..n);
            let initial: Vec<_> = (0..n)
                .map(|_| random(&mut rng, data.slab.elements()))
                .collect();
            let mut states: Vec<_> = initial.iter().map(|v| upload(&mut backend, v)).collect();
            let ranges: Vec<_> = (0..n).map(|r| (r, 1, 1)).collect();
            let mut output = upload(&mut backend, &vec![19.0; (n + 1) * 32]);
            recurrent_call(
                &mut backend,
                &data,
                &buffers,
                &mut states,
                &ranges,
                &mut output,
            )
            .unwrap();
            let actual = read(&mut backend, &output);
            for r in 0..n {
                let one = data.buffers(&mut backend, r..r + 1);
                let mut state = upload(&mut backend, &initial[r]);
                let mut expected = zeros(&mut backend, 32);
                recurrent_call(
                    &mut backend,
                    &data,
                    &one,
                    std::slice::from_mut(&mut state),
                    &[(0, 1, 1)],
                    &mut expected,
                )
                .unwrap();
                bits_equal(
                    &actual[r * 32..(r + 1) * 32],
                    &read(&mut backend, &expected),
                );
                assert_eq!(
                    backend.download_buffer(&states[r]).unwrap(),
                    backend.download_buffer(&state).unwrap()
                );
            }
            bits_equal(&actual[n * 32..], &[19.0; 32]);
        }
    }
}

#[test]
fn recurrent_chunks_match_chained_rows_and_single_token_path() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(107);
    for t in [1, 2, 7] {
        let data = RecurrentData::new(&mut rng, t, HeadOrder::GgufTiled);
        let buffers = data.buffers(&mut backend, 0..t);
        let initial = random(&mut rng, data.slab.elements());
        let mut state = upload(&mut backend, &initial);
        let mut chained = upload(&mut backend, &initial);
        let mut output = zeros(&mut backend, t * 32);
        recurrent_call(
            &mut backend,
            &data,
            &buffers,
            std::slice::from_mut(&mut state),
            &[(0, t, 1)],
            &mut output,
        )
        .unwrap();
        let actual = read(&mut backend, &output);
        let matrix_offset = data.slab.matrix_offset(1).unwrap();
        let window_offset = data.slab.window_offset(1).unwrap();
        let mut matrix = upload(
            &mut backend,
            &initial[matrix_offset..matrix_offset + data.layout.delta().state_elements()],
        );
        let mut window = upload(&mut backend, &initial[window_offset..]);
        for r in 0..t {
            let one = data.buffers(&mut backend, r..r + 1);
            let mut expected = zeros(&mut backend, 32);
            recurrent_call(
                &mut backend,
                &data,
                &one,
                std::slice::from_mut(&mut chained),
                &[(0, 1, 1)],
                &mut expected,
            )
            .unwrap();
            bits_equal(
                &actual[r * 32..(r + 1) * 32],
                &read(&mut backend, &expected),
            );
            let reference = single_token(&mut backend, &data, &one, &mut matrix, &mut window);
            bits_equal(&actual[r * 32..(r + 1) * 32], &reference);
        }
        assert_eq!(
            backend.download_buffer(&state).unwrap(),
            backend.download_buffer(&chained).unwrap()
        );
        let mut expected = initial;
        expected[matrix_offset..matrix_offset + data.layout.delta().state_elements()]
            .copy_from_slice(&read(&mut backend, &matrix));
        expected[window_offset..].copy_from_slice(&read(&mut backend, &window));
        bits_equal(&read(&mut backend, &state), &expected);
    }
}

fn single_token(
    backend: &mut CpuBackend,
    data: &RecurrentData,
    one: &RecurrentBuffers,
    matrix: &mut CpuBuffer,
    window: &mut CpuBuffer,
) -> Vec<f32> {
    let mut convolved = zeros(backend, data.layout.packed_qkv_elements());
    let mut query = zeros(backend, 16);
    let mut key = zeros(backend, 16);
    let mut value = zeros(backend, 32);
    let mut log_decay = zeros(backend, 4);
    let mut beta = zeros(backend, 4);
    let mut grouped = zeros(backend, 32);
    let mut stored = zeros(backend, 32);
    backend
        .causal_conv_silu(
            &one.qkv,
            &one.convolution,
            window,
            &mut convolved,
            data.slab.shape().convolution(),
        )
        .unwrap();
    backend
        .unpack_recurrent_qkv(&convolved, &mut query, &mut key, &mut value, data.layout)
        .unwrap();
    backend
        .recurrent_gates(
            RecurrentGateInputs {
                alpha: &one.alpha,
                beta: &one.beta,
                negative_exp_a: &one.negative_exp_a,
                dt_bias: &one.dt_bias,
            },
            &mut log_decay,
            &mut beta,
            data.layout,
        )
        .unwrap();
    backend
        .recurrent_gated_delta(
            GatedDeltaStep {
                query: &query,
                key: &key,
                value: &value,
                log_decay: &log_decay,
                beta: &beta,
            },
            matrix,
            &mut grouped,
            data.layout.delta(),
        )
        .unwrap();
    backend
        .reorder_recurrent_values(
            &grouped,
            &mut stored,
            data.layout,
            HeadDirection::GroupedToStored,
        )
        .unwrap();
    read(backend, &stored)
}

#[test]
fn recurrent_invalid_inputs_leave_all_slabs_unchanged() {
    for poison in 0..3 {
        let mut backend = CpuBackend::new();
        let mut rng = SmallRng::seed_from_u64(108);
        let mut data = RecurrentData::new(&mut rng, 4, HeadOrder::GgufTiled);
        match poison {
            0 => data.alpha[15] = f32::NAN,
            1 => data.negative_exp_a[3] = 0.25,
            _ => data.beta[15] = f32::INFINITY,
        }
        let buffers = data.buffers(&mut backend, 0..4);
        assert_recurrent_rejected(
            &mut backend,
            &mut rng,
            &data,
            &buffers,
            &[(0, 1, 1), (1, 1, 0), (2, 2, 1)],
        );
    }
}

fn assert_recurrent_rejected(
    backend: &mut CpuBackend,
    rng: &mut SmallRng,
    data: &RecurrentData,
    buffers: &RecurrentBuffers,
    ranges: &[(usize, usize, usize)],
) {
    let mut states: Vec<_> = ranges
        .iter()
        .map(|_| upload(backend, &random(rng, data.slab.elements())))
        .collect();
    let before: Vec<_> = states.iter().map(backend_snapshot).collect();
    let mut output = upload(backend, &vec![19.0; buffers.rows * 32]);
    let output_before = backend_snapshot(&output);
    assert!(recurrent_call(backend, data, buffers, &mut states, ranges, &mut output).is_err());
    for (state, before) in states.iter().zip(before) {
        assert_eq!(backend.download_buffer(state).unwrap(), before);
    }
    assert_eq!(backend.download_buffer(&output).unwrap(), output_before);
}

#[test]
fn recurrent_shape_errors_precede_writes() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(109);
    let data = RecurrentData::new(&mut rng, 4, HeadOrder::GgufTiled);
    let buffers = data.buffers(&mut backend, 0..4);
    for ranges in [
        vec![(0, 2, 0), (1, 2, 1)],
        vec![(0, 1, 0), (2, 2, 1)],
        vec![(0, 2, 0), (2, 2, 2)],
        vec![(0, 3, 0)],
        vec![(0, 5, 0)],
        vec![],
    ] {
        assert_recurrent_rejected(&mut backend, &mut rng, &data, &buffers, &ranges);
    }
    let mut buffers = buffers;
    buffers.width -= 1;
    assert_recurrent_rejected(&mut backend, &mut rng, &data, &buffers, &[(0, 4, 1)]);
}

#[test]
fn row_shape_errors_precede_output_writes() {
    let mut backend = CpuBackend::new();
    let input = upload(&mut backend, &[1.0; 64]);
    let weight = upload(&mut backend, &[1.0; 32]);
    let mut output = upload(&mut backend, &[19.0; 64]);
    let before = backend_snapshot(&output);
    for (rows, width) in [(2, 31), (1, 32)] {
        assert!(backend
            .rms_norm_rows_q8(
                Rows::new(&input, 2, 32).unwrap(),
                &weight,
                RowsMut::new(&mut output, rows, width).unwrap(),
                1e-6
            )
            .is_err());
        assert_eq!(backend_snapshot(&output), before);
    }
    let shape = HeadNormRopeShape::new(4, 8, 6, 10000.0, [1, 1, 1], 1e-6).unwrap();
    for (width, positions) in [(31, vec![0, 1]), (32, vec![0])] {
        assert!(backend
            .head_norm_rope_rows(
                Rows::new(&input, 2, width).unwrap(),
                &weight,
                RowsMut::new(&mut output, 2, 32).unwrap(),
                shape,
                RowPositions::Host(&positions)
            )
            .is_err());
        assert_eq!(backend_snapshot(&output), before);
    }
    let mut short = words(&mut backend, &[97]);
    assert!(backend
        .argmax_rows(Rows::new(&input, 2, 32).unwrap(), &mut short, 0)
        .is_err());
    assert!(backend
        .logit_digest_rows(Rows::new(&input, 2, 32).unwrap(), &mut short, 0)
        .is_err());
    assert_eq!(read_words(&mut backend, &short), vec![97]);
}

#[test]
fn attention_shape_errors_precede_output_writes() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(110);
    let shape = AttentionShape::new(4, 2, 8, 16).unwrap();
    let cache = Cache::new(&mut backend, &mut rng, 0, 3);
    let spans = [cache.span()];
    let rows: Vec<_> = (0..2)
        .map(|_| DecodeRow {
            cache: KvReadView::new(&spans).unwrap(),
            position: Position::Host(2),
        })
        .collect();
    let input = upload(&mut backend, &[1.0; 64]);
    let mut output = upload(&mut backend, &[19.0; 64]);
    let before = backend_snapshot(&output);
    for (query_rows, query_width, output_rows, output_width, descriptors) in [
        (2, 31, 2, 32, 2),
        (2, 32, 2, 31, 2),
        (2, 32, 1, 32, 2),
        (2, 32, 2, 32, 1),
    ] {
        let result = backend.attention_decode_rows(DecodeRows {
            query: Rows::new(&input, query_rows, query_width).unwrap(),
            output: RowsMut::new(&mut output, output_rows, output_width).unwrap(),
            rows: &rows[..descriptors],
            shared_tokens: 0,
            shape,
        });
        assert!(matches!(result, Err(BackendError::SizeMismatch { .. })));
        assert_eq!(backend_snapshot(&output), before);
    }
}

#[test]
fn shared_prefix_claim_checks_buffer_identity_and_span_extents() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(111);
    let prefix = Cache::new(&mut backend, &mut rng, 0, 3);
    let other = Cache::new(&mut backend, &mut rng, 0, 3);
    let shape = AttentionShape::new(4, 2, 8, 16).unwrap();
    let input = upload(&mut backend, &[1.0; 64]);
    let first = [prefix.span()];
    let cases = [
        vec![KvReadSpan::new(&other.key, &prefix.value, 0, 3, 5).unwrap()],
        vec![KvReadSpan::new(&prefix.key, &other.value, 0, 3, 5).unwrap()],
        vec![KvReadSpan::new(&prefix.key, &prefix.value, 0, 2, 5).unwrap()],
        vec![KvReadSpan::new(&prefix.key, &prefix.value, 0, 3, 4).unwrap()],
        vec![],
    ];
    for spans in &cases {
        let rows = [
            DecodeRow {
                cache: KvReadView::new(&first).unwrap(),
                position: Position::Host(0),
            },
            DecodeRow {
                cache: KvReadView::new(spans).unwrap(),
                position: Position::Host(0),
            },
        ];
        assert_shared_claim_rejected(&mut backend, &input, &rows, shape, 2);
    }
    let rows = [DecodeRow {
        cache: KvReadView::new(&first).unwrap(),
        position: Position::Host(0),
    }];
    assert_shared_claim_rejected(&mut backend, &input, &rows, shape, 4);
}

fn assert_shared_claim_rejected(
    backend: &mut CpuBackend,
    input: &CpuBuffer,
    rows: &[DecodeRow<'_, CpuBuffer>],
    shape: AttentionShape,
    shared_tokens: usize,
) {
    let mut output = upload(backend, &vec![19.0; rows.len() * 32]);
    let before = backend_snapshot(&output);
    let result = backend.attention_decode_rows(DecodeRows {
        query: Rows::new(input, rows.len(), 32).unwrap(),
        output: RowsMut::new(&mut output, rows.len(), 32).unwrap(),
        rows,
        shared_tokens,
        shape,
    });
    assert!(matches!(result, Err(BackendError::Operation { .. })));
    assert_eq!(backend_snapshot(&output), before);
}

#[test]
fn kv_append_shape_errors_precede_target_writes() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(112);
    let shape = AttentionShape::new(4, 2, 8, 16).unwrap();
    let input = upload(&mut backend, &[1.0; 32]);
    let mut targets: Vec<_> = (0..2)
        .map(|_| Cache::new(&mut backend, &mut rng, 0, 2))
        .collect();
    let before: Vec<_> = targets
        .iter()
        .map(|c| (backend_snapshot(&c.key), backend_snapshot(&c.value)))
        .collect();
    for (key_rows, key_width, value_rows, value_width) in [
        (2, 15, 2, 16),
        (2, 16, 2, 15),
        (1, 16, 2, 16),
        (2, 16, 1, 16),
    ] {
        let mut rows: Vec<_> = targets
            .iter_mut()
            .map(|c| KvAppendRow {
                target: c.target(),
                position: Position::Host(1),
            })
            .collect();
        let result = backend.kv_append_rows(KvAppendRows {
            key: Rows::new(&input, key_rows, key_width).unwrap(),
            value: Rows::new(&input, value_rows, value_width).unwrap(),
            rows: &mut rows,
            shape,
        });
        assert!(matches!(result, Err(BackendError::SizeMismatch { .. })));
        for (target, (key, value)) in targets.iter().zip(&before) {
            assert_eq!(&backend_snapshot(&target.key), key);
            assert_eq!(&backend_snapshot(&target.value), value);
        }
    }
}

#[test]
fn undersized_active_buffers_are_rejected_before_writes() {
    let mut backend = CpuBackend::new();
    let weight = upload(&mut backend, &[1.0; 32]);
    for (input_len, output_len) in [(32, 64), (64, 32)] {
        let input = upload(&mut backend, &vec![1.0; input_len]);
        let mut output = upload(&mut backend, &vec![19.0; output_len]);
        let before = backend_snapshot(&output);
        assert!(matches!(
            backend.rms_norm_rows_q8(
                Rows::new(&input, 2, 32).unwrap(),
                &weight,
                RowsMut::new(&mut output, 2, 32).unwrap(),
                1e-6
            ),
            Err(BackendError::SizeMismatch { .. })
        ));
        assert_eq!(backend_snapshot(&output), before);
    }
}

#[test]
fn device_position_count_and_capacity_errors_precede_writes() {
    let mut backend = CpuBackend::new();
    let shape = HeadNormRopeShape::new(4, 8, 6, 10000.0, [1, 1, 1], 1e-6).unwrap();
    let input = upload(&mut backend, &[1.0; 64]);
    let weight = upload(&mut backend, &[1.0; 8]);
    let mut output = upload(&mut backend, &[19.0; 64]);
    let before = backend_snapshot(&output);
    for (values, rows) in [(vec![0, 1], 1), (vec![0], 2)] {
        let positions = words(&mut backend, &values);
        let result = backend.head_norm_rope_rows(
            Rows::new(&input, 2, 32).unwrap(),
            &weight,
            RowsMut::new(&mut output, 2, 32).unwrap(),
            shape,
            RowPositions::Device {
                positions: &positions,
                rows: NonZeroUsize::new(rows).unwrap(),
            },
        );
        assert!(matches!(result, Err(BackendError::SizeMismatch { .. })));
        assert_eq!(backend_snapshot(&output), before);
    }
}

#[test]
fn recurrent_input_and_output_shapes_precede_slab_writes() {
    let mut backend = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(113);
    let data = RecurrentData::new(&mut rng, 2, HeadOrder::GgufTiled);
    let buffers = data.buffers(&mut backend, 0..2);
    for case in 0..8 {
        let mut state = upload(&mut backend, &random(&mut rng, data.slab.elements()));
        let before = backend_snapshot(&state);
        let mut output = upload(&mut backend, &[19.0; 64]);
        let output_before = backend_snapshot(&output);
        let result =
            bad_recurrent_shape(&mut backend, &data, &buffers, &mut state, &mut output, case);
        assert!(result.is_err());
        assert_eq!(backend_snapshot(&state), before);
        assert_eq!(backend_snapshot(&output), output_before);
    }
}

fn bad_recurrent_shape(
    backend: &mut CpuBackend,
    data: &RecurrentData,
    buffers: &RecurrentBuffers,
    state: &mut CpuBuffer,
    output: &mut CpuBuffer,
    case: usize,
) -> Result<(), BackendError> {
    let mut inputs = buffers.inputs();
    let mut output_rows = 2;
    let mut output_width = 32;
    let mut slab = data.slab;
    match case {
        0 => inputs.alpha = Rows::new(&buffers.alpha, 2, 3).unwrap(),
        1 => inputs.beta = Rows::new(&buffers.beta, 2, 3).unwrap(),
        2 => inputs.alpha = Rows::new(&buffers.alpha, 1, 4).unwrap(),
        3 => inputs.beta = Rows::new(&buffers.beta, 1, 4).unwrap(),
        4 => output_rows = 1,
        5 => output_width = 31,
        6 => {
            slab = RecurrentSlabLayout::new(
                RecurrentShape::new(GatedDeltaShape::new(1, 4, 8, 8).unwrap(), 4).unwrap(),
                2,
            )
            .unwrap()
        }
        _ => inputs.qkv = Rows::new(&buffers.qkv, 1, buffers.width).unwrap(),
    }
    backend.recurrent_rows(
        inputs,
        &mut [RecurrentRows {
            state,
            layer: 1,
            first_row: 0,
            rows: NonZeroUsize::new(2).unwrap(),
        }],
        RowsMut::new(output, output_rows, output_width).unwrap(),
        slab,
        data.layout,
    )
}
