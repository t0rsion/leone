use crate::test_support::f32_bytes;
use crate::KvReadSpan;
use crate::MemoryError;

use super::*;

#[test]
fn attention_and_kv_ranges_report_zero_based_positions() {
    let shape = AttentionShape::new(4, 1, 128, 64).unwrap();
    for tokens in [1, 2] {
        let expected = BackendError::PositionOutOfBounds {
            position: 64 + tokens - 1,
            max_context: 64,
        };
        assert_eq!(
            validate_kv_chunk_position(64, tokens, shape),
            Err(expected.clone())
        );
        assert_eq!(
            validate_attention_range(64, tokens, &[64], "test range"),
            Err(expected)
        );
    }
}

#[test]
fn attention_decode_reports_zero_based_host_and_device_positions() {
    let mut backend = CpuBackend::new();
    let shape = AttentionShape::new(4, 1, 128, 64).unwrap();
    let query = backend
        .allocate(BufferLayout::f32(shape.query_elements().unwrap()).unwrap())
        .unwrap();
    let cache = backend
        .allocate(BufferLayout::f32(shape.cache_elements().unwrap()).unwrap())
        .unwrap();
    let mut output = backend
        .allocate(BufferLayout::f32(shape.query_elements().unwrap()).unwrap())
        .unwrap();
    for position in [64_u32, 65] {
        let device = backend
            .upload(BufferLayout::u32(1).unwrap(), &position.to_le_bytes())
            .unwrap();
        for source in [Position::Host(position as usize), Position::Device(&device)] {
            assert_eq!(
                backend.attention_decode(&query, &cache, &cache, &mut output, shape, source),
                Err(BackendError::PositionOutOfBounds {
                    position: position as usize,
                    max_context: 64,
                })
            );
        }
    }
}

fn q8_zero_fixture() -> (QuantMatrix, Vec<u8>, Vec<f32>) {
    let shape = QuantMatrix::new(3, 64, QuantFormat::Q8Zero).unwrap();
    let mut packed = Vec::with_capacity(shape.layout().unwrap().bytes());
    let mut decoded = Vec::with_capacity(shape.rows() * shape.columns());
    for row in 0..shape.rows() {
        for block in 0..shape.columns() / 32 {
            let scale = [0.25_f32, -0.125, 0.5][(row + block) % 3];
            packed.extend_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
            for column in 0..32 {
                let code = ((row * 37 + block * 19 + column * 7) % 255) as i16 - 127;
                packed.push(code as i8 as u8);
                decoded.push(code as f32 * scale);
            }
        }
    }
    (shape, packed, decoded)
}

fn q8_zero_reference_product(weights: &[f32], input: &[f32], columns: usize) -> Vec<f32> {
    weights
        .chunks_exact(columns)
        .map(|row| {
            row.iter()
                .zip(input)
                .fold(0.0_f32, |sum, (weight, value)| weight.mul_add(*value, sum))
        })
        .collect()
}

#[test]
fn q8_zero_cpu_gemv_and_residual_match_fp32_reference() {
    let (shape, packed, decoded) = q8_zero_fixture();
    let mut backend = CpuBackend::new();
    let weights = backend.upload(shape.layout().unwrap(), &packed).unwrap();
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::ModelWeight)
            .live_bytes,
        204
    );
    let input_values: Vec<f32> = (0..shape.columns())
        .map(|index| (index as f32 - 31.0) * 0.03125)
        .collect();
    let input = backend
        .upload(
            BufferLayout::f32(shape.columns()).unwrap(),
            &f32_bytes(&input_values),
        )
        .unwrap();
    let mut output = backend
        .allocate(BufferLayout::f32(shape.rows()).unwrap())
        .unwrap();
    backend.gemv(&weights, &input, &mut output, shape).unwrap();
    let mut observed = vec![0.0; shape.rows()];
    backend.read_f32(&output, &mut observed).unwrap();
    let expected = q8_zero_reference_product(&decoded, &input_values, shape.columns());
    assert_eq!(observed, expected);

    let residual_values = [1.0_f32, -2.0, 0.5];
    let residual = backend
        .upload(
            BufferLayout::f32(shape.rows()).unwrap(),
            &f32_bytes(&residual_values),
        )
        .unwrap();
    backend
        .gemv_residual(&weights, &input, &residual, &mut output, shape)
        .unwrap();
    backend.read_f32(&output, &mut observed).unwrap();
    let expected: Vec<f32> = expected
        .iter()
        .zip(residual_values)
        .map(|(product, residual)| product + residual)
        .collect();
    assert_eq!(observed, expected);
}

#[test]
fn q8_zero_cpu_prefill_and_verifier_match_fp32_reference() {
    let (shape, packed, decoded) = q8_zero_fixture();
    let mut backend = CpuBackend::new();
    let weights = backend.upload(shape.layout().unwrap(), &packed).unwrap();
    let input_values: Vec<f32> = (0..2 * shape.columns())
        .map(|index| (index as f32 - 47.0) * 0.015625)
        .collect();
    let input = backend
        .upload(
            BufferLayout::f32(input_values.len()).unwrap(),
            &f32_bytes(&input_values),
        )
        .unwrap();
    let mut output = backend
        .allocate(BufferLayout::f32(2 * shape.rows()).unwrap())
        .unwrap();
    let expected: Vec<f32> = input_values
        .chunks_exact(shape.columns())
        .flat_map(|row| q8_zero_reference_product(&decoded, row, shape.columns()))
        .collect();
    backend
        .prefill_gemm(&weights, &input, &mut output, shape, 2)
        .unwrap();
    let mut observed = vec![0.0; expected.len()];
    backend.read_f32(&output, &mut observed).unwrap();
    assert_eq!(observed, expected);
    backend
        .gemm_rows(&weights, &input, &mut output, shape, 2)
        .unwrap();
    backend.read_f32(&output, &mut observed).unwrap();
    assert_eq!(observed, expected);
}

#[test]
fn q8_zero_cpu_embedding_rows_match_fp32_reference() {
    let (shape, packed, decoded) = q8_zero_fixture();
    let mut backend = CpuBackend::new();
    let table = backend.upload(shape.layout().unwrap(), &packed).unwrap();
    let snapshot = backend.download_buffer(&table).unwrap();
    assert_eq!(snapshot.bytes(), packed.as_slice());
    let restored_table = backend.restore_buffer(&snapshot).unwrap();
    let row = backend
        .upload(BufferLayout::u32(1).unwrap(), &2_u32.to_le_bytes())
        .unwrap();
    let mut output = backend
        .allocate(BufferLayout::f32(shape.columns()).unwrap())
        .unwrap();
    backend
        .embed_gather(&table, &row, &mut output, shape)
        .unwrap();
    let mut observed = vec![0.0; shape.columns()];
    backend.read_f32(&output, &mut observed).unwrap();
    assert_eq!(observed.as_slice(), &decoded[2 * shape.columns()..]);

    let rows = backend
        .upload(
            BufferLayout::u32(2).unwrap(),
            &[2_u32.to_le_bytes(), 0_u32.to_le_bytes()].concat(),
        )
        .unwrap();
    let mut batch = backend
        .allocate(BufferLayout::f32(2 * shape.columns()).unwrap())
        .unwrap();
    backend
        .embed_gather_batch(&restored_table, &rows, &mut batch, shape, 2)
        .unwrap();
    let mut observed = vec![0.0; 2 * shape.columns()];
    backend.read_f32(&batch, &mut observed).unwrap();
    assert_eq!(
        &observed[..shape.columns()],
        &decoded[2 * shape.columns()..]
    );
    assert_eq!(&observed[shape.columns()..], &decoded[..shape.columns()]);
}

#[test]
fn scalar_backend_declares_single_row_decode() {
    assert_eq!(CpuBackend::new().max_batch_size().get(), 1);
}

#[test]
fn classified_restore_and_clone_preserve_peaks_and_ownership() {
    let mut backend = CpuBackend::new();
    let layout = BufferLayout::f32(4).unwrap();
    let buffer = backend
        .allocate_classified(layout, MemoryClass::KvCache)
        .unwrap();
    let snapshot = backend.download_buffer(&buffer).unwrap();
    let restored = backend
        .restore_buffer_classified(&snapshot, MemoryClass::KvCache)
        .unwrap();
    let cloned = backend.clone_buffer(&buffer).unwrap();
    assert_ne!(buffer.allocation.identity(), cloned.allocation.identity());
    let live = backend.memory_accounting();
    assert_eq!(live.class(MemoryClass::KvCache).live_bytes, 48);
    assert_eq!(live.class(MemoryClass::ContractBuffer).peak_live_bytes, 0);
    assert_eq!(live.class(MemoryClass::ModelWeight).peak_live_bytes, 0);
    drop((buffer, restored, cloned));
    let empty = backend.memory_accounting();
    assert_eq!(empty.live_bytes, 0);
    assert_eq!(empty.class(MemoryClass::KvCache).frees, 3);
}

#[test]
fn memory_accounting_tracks_cpu_buffer_lifetime() {
    let mut backend = CpuBackend::new();
    let buffer = backend.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    let live = backend.memory_accounting();
    assert_eq!(live.live_bytes, 16);
    assert_eq!(live.live_allocations, 1);
    drop(buffer);
    let empty = backend.memory_accounting();
    assert_eq!(empty.live_bytes, 0);
    assert_eq!(empty.frees, 1);
}

#[test]
fn buffer_owner_accepts_its_tracker_without_allocating() {
    let mut backend = CpuBackend::new();
    assert_eq!(backend.memory_topology(), MemoryTopology::Unified);
    let buffer = backend.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    assert_eq!(backend.validate_buffer_owner(&buffer), Ok(()));
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn buffer_owner_rejects_sibling_tracker_without_allocating() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let mut owner = CpuBackend::with_memory_tracker(MemoryTracker::child(
        MemoryBudget::limited(64).unwrap(),
        root.clone(),
    ));
    let mut other = CpuBackend::with_memory_tracker(MemoryTracker::child(
        MemoryBudget::limited(64).unwrap(),
        root.clone(),
    ));
    let buffer = owner.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    let owner_before = owner.memory_accounting();
    let other_before = other.memory_accounting();
    let root_before = root.snapshot();
    other.fail_allocations_after(0);
    assert_eq!(
        other.validate_buffer_owner(&buffer),
        Err(BackendError::operation(
            "validate buffer owner",
            "buffer belongs to another backend",
        ))
    );
    assert_eq!(owner.memory_accounting(), owner_before);
    assert_eq!(other.memory_accounting(), other_before);
    assert_eq!(root.snapshot(), root_before);
}

#[test]
fn memory_budget_rejects_cpu_buffer_before_storage_allocation() {
    let mut backend = CpuBackend::with_memory_budget(MemoryBudget::limited(16).unwrap());
    let error = backend.allocate(BufferLayout::f32(5).unwrap()).unwrap_err();
    assert!(matches!(
        error,
        BackendError::Memory(crate::backend::MemoryError::BudgetExceeded { .. })
    ));
    let memory = backend.memory_accounting();
    assert_eq!(memory.live_bytes, 0);
    assert_eq!(memory.reserved_bytes, 0);
}

#[test]
fn memory_tracker_injection_shares_parent_and_rejects_live_swap() {
    let root = crate::MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let tracker = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root.clone());
    let replacement = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root);
    let mut backend = CpuBackend::new();
    backend.set_memory_tracker(tracker).unwrap();
    let buffer = backend.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    assert_eq!(backend.memory_accounting().live_bytes, 16);
    assert_eq!(backend.memory_tracker_root().owned_bytes(), 16);
    assert!(matches!(
        backend.set_memory_tracker(replacement.clone()),
        Err(BackendError::Memory(MemoryError::TrackerInUse {
            owned: 16,
            reserved: 0,
        }))
    ));
    drop(buffer);
    backend.set_memory_tracker(replacement).unwrap();
}

#[test]
fn host_staged_rope_retains_cpu_table_charge() {
    let staging = HostStaging::new(MemoryBudget::limited(64).unwrap());
    let mut backend = CpuBackend::new();
    backend
        .configure_rope_with_host_staging(16, 10_000.0, None, RopePairing::HalfSplit, &staging)
        .unwrap();
    assert_eq!(backend.rope_inverse_frequencies.len(), 8);
    assert_eq!(staging.snapshot().live_bytes, 64);
    drop(backend);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn host_staged_rope_denial_keeps_cpu_table_unchanged() {
    let staging = HostStaging::new(MemoryBudget::limited(63).unwrap());
    let mut backend = CpuBackend::new();
    let error = backend
        .configure_rope_with_host_staging(16, 10_000.0, None, RopePairing::HalfSplit, &staging)
        .unwrap_err();
    assert!(matches!(
        error,
        BackendError::Memory(MemoryError::BudgetExceeded { .. })
    ));
    assert!(backend.rope_inverse_frequencies.is_empty());
    assert_eq!(staging.snapshot().live_bytes, 0);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
}

#[test]
fn rms_norm_and_argmax_use_the_contract() {
    let mut backend = CpuBackend::new();
    let input = backend
        .upload(
            BufferLayout::f32(4).unwrap(),
            &f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        )
        .unwrap();
    let weight = backend
        .upload(BufferLayout::f32(2).unwrap(), &f32_bytes(&[1.0, 0.5]))
        .unwrap();
    let mut normalized = backend.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    backend
        .rms_norm(
            &input,
            &weight,
            &mut normalized,
            VectorShape::new(2, 2).unwrap(),
            1e-6,
        )
        .unwrap();
    let mut token = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    backend.argmax(&normalized, &mut token).unwrap();
    let mut observed = [0];
    backend.read_u32(&token, &mut observed).unwrap();
    assert_eq!(observed, [2]);
}

#[test]
fn kv_append_uses_head_major_cache_rows() {
    let mut backend = CpuBackend::new();
    let key = backend
        .upload(
            BufferLayout::f32(4).unwrap(),
            &f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        )
        .unwrap();
    let value = backend
        .upload(
            BufferLayout::f32(4).unwrap(),
            &f32_bytes(&[5.0, 6.0, 7.0, 8.0]),
        )
        .unwrap();
    let shape = AttentionShape::new(4, 2, 2, 3).unwrap();
    let mut key_cache = backend
        .allocate(BufferLayout::f32(shape.cache_elements().unwrap()).unwrap())
        .unwrap();
    let mut value_cache = backend
        .allocate(BufferLayout::f32(shape.cache_elements().unwrap()).unwrap())
        .unwrap();
    backend
        .kv_append(
            &key,
            &value,
            &mut key_cache,
            &mut value_cache,
            shape,
            Position::Host(1),
        )
        .unwrap();
    let mut observed = vec![0.0; shape.cache_elements().unwrap()];
    backend.read_f32(&key_cache, &mut observed).unwrap();
    assert_eq!(
        observed,
        [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    );
}

#[test]
fn prefill_attention_is_causal_within_the_position_block() {
    let mut backend = CpuBackend::new();
    let shape = AttentionShape::new(2, 1, 2, 2).unwrap();
    let key = backend
        .upload(
            BufferLayout::f32(4).unwrap(),
            &f32_bytes(&[1.0, 0.0, 0.0, 1.0]),
        )
        .unwrap();
    let value = backend
        .upload(
            BufferLayout::f32(4).unwrap(),
            &f32_bytes(&[2.0, 4.0, 6.0, 8.0]),
        )
        .unwrap();
    let query = backend
        .upload(
            BufferLayout::f32(8).unwrap(),
            &f32_bytes(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]),
        )
        .unwrap();
    let mut key_cache = backend
        .allocate(BufferLayout::f32(shape.cache_elements().unwrap()).unwrap())
        .unwrap();
    let mut value_cache = backend
        .allocate(BufferLayout::f32(shape.cache_elements().unwrap()).unwrap())
        .unwrap();
    backend
        .kv_append_chunk(&key, &value, &mut key_cache, &mut value_cache, shape, 0, 2)
        .unwrap();
    let mut output = backend.allocate(BufferLayout::f32(8).unwrap()).unwrap();
    backend
        .attention_prefill(&query, &key_cache, &value_cache, &mut output, shape, 0, 2)
        .unwrap();
    let mut observed = vec![0.0; 8];
    backend.read_f32(&output, &mut observed).unwrap();
    assert_eq!(&observed[..4], &[2.0, 4.0, 2.0, 4.0]);
    let high = (1.0_f32 / 2.0_f32.sqrt()).exp();
    let denominator = high + 1.0;
    let expected = [
        (high * 2.0 + 6.0) / denominator,
        (high * 4.0 + 8.0) / denominator,
        (2.0 + high * 6.0) / denominator,
        (4.0 + high * 8.0) / denominator,
    ];
    for (actual, expected) in observed[4..].iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
fn q8_1_emulation_uses_block_scale_and_round_to_even() {
    let mut input = vec![0.0; 32];
    input[0] = 1.0;
    input[1] = -1.0;
    input[2] = 0.5 / 127.0;
    let observed = emulate_q8_1(&input);
    let scale = f16::from_f32(1.0 / 127.0).to_f32();
    assert_eq!(observed[0], 127.0 * scale);
    assert_eq!(observed[1], -127.0 * scale);
    assert_eq!(observed[2], 0.0);
}

#[test]
fn q8_kv_decoder_exhausts_every_block_code() {
    let scale = f16::from_f32(0.125);
    for raw_code in u8::MIN..=u8::MAX {
        let mut block = [0_u8; 34];
        block[..2].copy_from_slice(&scale.to_bits().to_le_bytes());
        block[2..].fill(raw_code);
        let expected = f32::from(raw_code as i8) * scale.to_f32();
        for logical_index in 0..32 {
            assert_eq!(q8_kv_load(&block, logical_index), expected);
        }
    }
}

#[test]
fn span_attention_matches_contiguous_for_all_kv_storages() {
    for storage in [BufferStorage::F32, BufferStorage::F16, BufferStorage::Q8Kv] {
        run_span_attention_case(storage);
    }
}

fn run_span_attention_case(storage: BufferStorage) {
    let mut backend = CpuBackend::new();
    let shape = AttentionShape::new(2, 1, 32, 8).unwrap();
    let projected = shape.projected_kv_elements().unwrap();
    let key_values: Vec<f32> = (0..shape.max_context() * projected)
        .map(|index| (index as f32 - 17.0) * 0.03125)
        .collect();
    let value_values: Vec<f32> = (0..shape.max_context() * projected)
        .map(|index| (index as f32 + 3.0) * 0.017)
        .collect();
    let key = backend
        .upload(
            BufferLayout::f32(key_values.len()).unwrap(),
            &f32_bytes(&key_values),
        )
        .unwrap();
    let value = backend
        .upload(
            BufferLayout::f32(value_values.len()).unwrap(),
            &f32_bytes(&value_values),
        )
        .unwrap();
    let contiguous_key_layout = test_cache_layout(shape, storage, shape.max_context());
    let mut contiguous_key = backend.allocate(contiguous_key_layout).unwrap();
    let mut contiguous_value = backend.allocate(contiguous_key_layout).unwrap();
    backend
        .kv_append_chunk(
            &key,
            &value,
            &mut contiguous_key,
            &mut contiguous_value,
            shape,
            0,
            shape.max_context(),
        )
        .unwrap();

    let boundaries = [0, 1, 3, 8];
    let mut segments = Vec::new();
    for window in boundaries.windows(2) {
        let start = window[0];
        let tokens = window[1] - start;
        let layout = test_cache_layout(shape, storage, tokens);
        let mut segment_key = backend.allocate(layout).unwrap();
        let mut segment_value = backend.allocate(layout).unwrap();
        let key_chunk = backend
            .upload(
                BufferLayout::f32(tokens * projected).unwrap(),
                &f32_bytes(&key_values[start * projected..window[1] * projected]),
            )
            .unwrap();
        let value_chunk = backend
            .upload(
                BufferLayout::f32(tokens * projected).unwrap(),
                &f32_bytes(&value_values[start * projected..window[1] * projected]),
            )
            .unwrap();
        backend
            .kv_append_chunk_span(
                &key_chunk,
                &value_chunk,
                KvWriteSpan::new(&mut segment_key, &mut segment_value, start, tokens).unwrap(),
                shape,
                start,
                tokens,
            )
            .unwrap();
        segments.push((segment_key, segment_value, start, tokens));
    }
    let contiguous_spans = [KvReadSpan::new(
        &contiguous_key,
        &contiguous_value,
        0,
        shape.max_context(),
        shape.max_context(),
    )
    .unwrap()];
    let segmented_spans: Vec<_> = segments
        .iter()
        .map(|(key, value, start, tokens)| {
            KvReadSpan::new(key, value, *start, *tokens, *tokens).unwrap()
        })
        .collect();
    let contiguous_view = KvReadView::new(&contiguous_spans).unwrap();
    let segmented_view = KvReadView::new(&segmented_spans).unwrap();
    let query_values: Vec<f32> = (0..shape.query_elements().unwrap())
        .map(|index| (index as f32 - 11.0) * 0.013)
        .collect();
    let query = backend
        .upload(
            BufferLayout::f32(query_values.len()).unwrap(),
            &f32_bytes(&query_values),
        )
        .unwrap();
    let mut contiguous_output = backend
        .allocate(BufferLayout::f32(shape.query_elements().unwrap()).unwrap())
        .unwrap();
    let mut segmented_output = backend
        .allocate(BufferLayout::f32(shape.query_elements().unwrap()).unwrap())
        .unwrap();
    backend
        .attention_decode_spans(
            &query,
            contiguous_view,
            &mut contiguous_output,
            shape,
            Position::Host(7),
        )
        .unwrap();
    backend
        .attention_decode_spans(
            &query,
            segmented_view,
            &mut segmented_output,
            shape,
            Position::Host(7),
        )
        .unwrap();
    let mut contiguous_values = vec![0.0; shape.query_elements().unwrap()];
    let mut segmented_values = vec![0.0; shape.query_elements().unwrap()];
    backend
        .read_f32(&contiguous_output, &mut contiguous_values)
        .unwrap();
    backend
        .read_f32(&segmented_output, &mut segmented_values)
        .unwrap();
    assert_eq!(contiguous_values, segmented_values);

    let prefill_tokens = 3;
    let prefill_query_values: Vec<f32> = (0..prefill_tokens * shape.query_elements().unwrap())
        .map(|index| (index as f32 + 5.0) * 0.009)
        .collect();
    let prefill_query = backend
        .upload(
            BufferLayout::f32(prefill_query_values.len()).unwrap(),
            &f32_bytes(&prefill_query_values),
        )
        .unwrap();
    let prefill_output_layout =
        BufferLayout::f32(prefill_tokens * shape.query_elements().unwrap()).unwrap();
    let mut contiguous_prefill = backend.allocate(prefill_output_layout).unwrap();
    let mut segmented_prefill = backend.allocate(prefill_output_layout).unwrap();
    let contiguous_view = KvReadView::new(&contiguous_spans).unwrap();
    let segmented_view = KvReadView::new(&segmented_spans).unwrap();
    backend
        .attention_prefill_spans(
            &prefill_query,
            contiguous_view,
            &mut contiguous_prefill,
            shape,
            5,
            prefill_tokens,
        )
        .unwrap();
    backend
        .attention_prefill_spans(
            &prefill_query,
            segmented_view,
            &mut segmented_prefill,
            shape,
            5,
            prefill_tokens,
        )
        .unwrap();
    let mut contiguous_prefill_values = vec![0.0; prefill_tokens * shape.query_elements().unwrap()];
    let mut segmented_prefill_values = vec![0.0; prefill_tokens * shape.query_elements().unwrap()];
    backend
        .read_f32(&contiguous_prefill, &mut contiguous_prefill_values)
        .unwrap();
    backend
        .read_f32(&segmented_prefill, &mut segmented_prefill_values)
        .unwrap();
    assert_eq!(contiguous_prefill_values, segmented_prefill_values);
}

fn test_cache_layout(
    shape: AttentionShape,
    storage: BufferStorage,
    capacity: usize,
) -> BufferLayout {
    let elements = shape.n_head_kv() * capacity * shape.head_dim();
    match storage {
        BufferStorage::F32 => BufferLayout::f32(elements).unwrap(),
        BufferStorage::F16 => BufferLayout::f16(elements).unwrap(),
        BufferStorage::Q8Kv => BufferLayout::q8_kv(elements).unwrap(),
        _ => unreachable!(),
    }
}
