use super::{
    check_u32_index_range, prefill_dispatch_groups, select_prefill_gemm_mode,
    select_prefill_gemm_mode_with_numerics, AttentionShape, MetalAttentionPath, MetalBackend,
    PrefillGemmMode, PrefillMatrixTile, QuantMatrix, OP_PREFILL_GEMM_T32, OP_PREFILL_GEMM_T8,
    PREFILL_MATRIX_K_TILE, PREFILL_MATRIX_ROW_TILE, PREFILL_MATRIX_THREADS, PRODUCTION_BATCH_SIZE,
    REDUCTION_LANES, RESEARCH_BATCH_SIZE, SHADER_SOURCE,
};
#[cfg(target_os = "macos")]
use super::{PrefillGemmDispatch, HYBRID_BATCH_SIZE};
#[cfg(target_os = "macos")]
use half::f16;
use leone::backend::PrefillNumerics;
#[cfg(target_os = "macos")]
use leone::{Backend, BufferLayout, CpuBackend, ModelArchitecture};
use leone::{BackendError, PrefillPlan, QuantFormat, VectorShape};

#[test]
fn prepared_span_scratch_survives_shared_buffer_handles() {
    use leone::{Backend, BufferLayout, KvReadSpan, KvReadView, MemoryClass};

    if cfg!(not(target_os = "macos")) {
        return;
    }
    let mut backend = MetalBackend::new().unwrap();
    let baseline = backend.memory_accounting();
    let shape = AttentionShape::new(1, 1, 2, 4).unwrap();
    let layout = BufferLayout::f16(shape.cache_elements().unwrap()).unwrap();
    let key = backend.allocate(layout).unwrap();
    let value = backend.allocate(layout).unwrap();
    let alias = backend.buffer_prefix(&key, layout, "KV alias").unwrap();
    let spans = [KvReadSpan::new(&key, &value, 0, 4, 4).unwrap()];
    backend
        .prepare_kv_read_view(KvReadView::new(&spans).unwrap(), shape)
        .unwrap();
    let scratch_bytes = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch)
        .live_bytes;
    assert!(scratch_bytes > 0);
    drop(key);
    drop(value);
    backend.synchronize().unwrap();
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::BackendScratch)
            .live_bytes,
        scratch_bytes
    );
    drop(alias);
    assert_eq!(
        backend.memory_accounting().live_allocations,
        baseline.live_allocations
    );
    assert_eq!(backend.memory_accounting().live_bytes, baseline.live_bytes);
}

#[test]
#[cfg(target_os = "macos")]
fn row_workspace_prepares_and_accounts_status_once() {
    use leone::backend::{LogitRows, RecurrentShape, RowWorkspacePlan};

    let mut backend = MetalBackend::new().unwrap();
    let plan = RowWorkspacePlan {
        rows: std::num::NonZeroUsize::new(8).unwrap(),
        logits: LogitRows::Last,
        vocabulary: 32,
        hidden: 32,
        recurrent: RecurrentShape::new(leone::GatedDeltaShape::new(2, 4, 8, 8).unwrap(), 4)
            .unwrap(),
        attention: AttentionShape::new(4, 2, 32, 512).unwrap(),
    };
    let admitted = backend.row_workspace_bytes(plan).unwrap();
    assert!(backend.hybrid_status.is_none());
    backend.prepare_row_workspace(plan).unwrap();
    let status = backend.hybrid_status.as_ref().unwrap().shared_handle();
    let scratch = backend.row_workspace.as_ref().unwrap().shared_handle();
    assert_eq!(status.layout, BufferLayout::u32(1).unwrap());
    assert_eq!(
        admitted,
        status.layout.bytes() + scratch.layout.bytes() + super::position_ring::BYTES
    );
    assert_eq!(backend.row_workspace_bytes(plan).unwrap(), admitted);
    backend.prepare_row_workspace(plan).unwrap();
    assert!(std::rc::Rc::ptr_eq(
        &status.allocation,
        &backend.hybrid_status.as_ref().unwrap().allocation,
    ));
    assert!(std::rc::Rc::ptr_eq(
        &scratch.allocation,
        &backend.row_workspace.as_ref().unwrap().allocation,
    ));
}

#[test]
#[cfg(target_os = "macos")]
fn model_configuration_sets_dense_and_hybrid_batch_capacity() {
    for architecture in [ModelArchitecture::Qwen3, ModelArchitecture::Llama] {
        let mut backend = MetalBackend::new().unwrap();
        backend.configure_model(architecture);
        assert_eq!(backend.max_batch_size().get(), PRODUCTION_BATCH_SIZE);
        assert!(!backend.verify_supported());
    }

    let mut backend = MetalBackend::new().unwrap();
    backend.configure_model(ModelArchitecture::Qwen35);
    assert_eq!(backend.max_batch_size().get(), HYBRID_BATCH_SIZE);
    assert!(!backend.verify_supported());
}

#[test]
#[cfg(target_os = "macos")]
fn research_batch_opt_in_survives_model_configuration_order() {
    for architecture in [
        ModelArchitecture::Qwen3,
        ModelArchitecture::Llama,
        ModelArchitecture::Qwen35,
    ] {
        let mut before = MetalBackend::new().unwrap();
        before.set_research_batch_size();
        before.configure_model(architecture);
        assert_eq!(before.max_batch_size().get(), RESEARCH_BATCH_SIZE);
        assert!(before.verify_supported());

        let mut after = MetalBackend::new().unwrap();
        after.configure_model(architecture);
        after.set_research_batch_size();
        assert_eq!(after.max_batch_size().get(), RESEARCH_BATCH_SIZE);
        assert!(after.verify_supported());
    }
}

#[test]
fn attention_paths_keep_production_row_kernel_distinct() {
    assert!(!MetalAttentionPath::PerRow.uses_native_kernel());
    assert!(MetalAttentionPath::FixedTilePerRow.uses_native_kernel());
    assert!(MetalAttentionPath::SharedReadUnconstrained.uses_shared_reads());
    assert!(MetalAttentionPath::SharedReadFixedReduction.uses_shared_reads());
    assert_eq!(PRODUCTION_BATCH_SIZE, 1);
    assert_eq!(RESEARCH_BATCH_SIZE, 8);
}

#[test]
fn gemv_dispatch_keeps_complete_simd_groups() {
    for rows in [1, 7, 8, 9, 17, 257] {
        let shape = QuantMatrix::new(rows, 256, QuantFormat::Q4K).unwrap();
        let args = MetalBackend::gemv_args(shape, 1, false).unwrap();
        assert_eq!(args.threads as usize, rows.div_ceil(2) * 32);
    }
}

#[test]
fn gemv_dispatch_selects_instances_and_fuses_residual() {
    for (format, single_op, batch_op) in [
        (QuantFormat::Q4K, 1, 2),
        (QuantFormat::Q6K, 41, 42),
        (QuantFormat::Q8Zero, 43, 44),
    ] {
        let shape = QuantMatrix::new(33, 512, format).unwrap();
        for (tokens, threads) in [
            (1, 544),
            (2, 544),
            (3, 1088),
            (4, 1088),
            (5, 1632),
            (6, 1632),
            (7, 2176),
            (8, 2176),
            (9, 2720),
            (17, 4896),
            (23, 6528),
        ] {
            let operation = if tokens == 1 { single_op } else { batch_op };
            for residual in [false, true] {
                let args = MetalBackend::gemv_args(shape, tokens, residual).unwrap();
                assert_eq!(args.op, operation);
                assert_eq!(args.threads, threads);
                assert_eq!(args.tokens as usize, tokens);
                assert_eq!(args.residual, u32::from(residual));
            }
        }
        assert!(MetalBackend::gemv_args(shape, 0, false).is_err());
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn gemv_dispatch_rejects_thread_count_overflow() {
    let rows = (u32::MAX as usize / 32) * 2;
    assert_eq!(
        super::gemv_dispatch_threads(rows, 1).unwrap(),
        rows / 2 * 32
    );
    assert!(super::gemv_dispatch_threads(rows + 1, 1).is_err());
    assert!(super::gemv_dispatch_threads(usize::MAX, 8).is_err());
}

#[test]
#[cfg(target_pointer_width = "64")]
fn gemv_dispatch_accepts_q8_short_and_maximum_column_widths() {
    let maximum = (u32::MAX as usize / 32) * 32;
    for columns in [32, 96, 288, maximum] {
        let shape = QuantMatrix::new(1, columns, QuantFormat::Q8Zero).unwrap();
        let args = MetalBackend::gemv_args(shape, 1, false).unwrap();
        assert_eq!(args.columns as usize, columns);
        assert_eq!(args.threads, 32);
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn gemv_dispatch_rejects_weight_scalar_index_wrap() {
    let columns = 1_usize << 31;
    let limit = QuantMatrix::new(2, columns, QuantFormat::Q4K).unwrap();
    assert!(MetalBackend::gemv_args(limit, 1, false).is_ok());
    let overflow = QuantMatrix::new(3, columns, QuantFormat::Q4K).unwrap();
    assert!(matches!(
        MetalBackend::gemv_args(overflow, 1, false),
        Err(BackendError::SizeOverflow {
            field: "GEMV weight scalar index"
        })
    ));
}

#[test]
fn prefill_scalar_index_range_rejects_shader_index_wrap() {
    if usize::BITS <= u32::BITS {
        return;
    }
    let maximum = usize::try_from(u32::MAX).expect("u32 fits in usize");
    assert!(check_u32_index_range(maximum + 1, "prefill input scalar index").is_ok());
    assert!(matches!(
        check_u32_index_range(maximum + 2, "prefill input scalar index"),
        Err(BackendError::SizeOverflow {
            field: "prefill input scalar index"
        })
    ));
}

#[test]
fn simdgroup_prefill_dispatch_tiles_rows_and_tokens() {
    let shape = QuantMatrix::new(33, 256, QuantFormat::Q4K).expect("matrix shape");
    for (tokens, groups) in [
        (5, 2),
        (9, 4),
        (16, 4),
        (17, 2),
        (32, 2),
        (33, 4),
        (512, 32),
    ] {
        assert_eq!(prefill_dispatch_groups(shape, tokens).unwrap(), groups);
        assert_eq!(
            super::prefill_dispatch_threads(shape, tokens).unwrap(),
            groups * 128
        );
    }
}

#[test]
fn prefill_matrix_tile_follows_chunk_length() {
    for (tokens, tile) in [
        (1, PrefillMatrixTile::Tokens8),
        (8, PrefillMatrixTile::Tokens8),
        (9, PrefillMatrixTile::Tokens8),
        (16, PrefillMatrixTile::Tokens8),
        (17, PrefillMatrixTile::Tokens32),
        (4_096, PrefillMatrixTile::Tokens32),
    ] {
        assert_eq!(PrefillMatrixTile::for_tokens(tokens), tile);
    }
    assert_eq!(PrefillMatrixTile::Tokens8.op(), OP_PREFILL_GEMM_T8);
    assert_eq!(PrefillMatrixTile::Tokens32.op(), OP_PREFILL_GEMM_T32);
    assert_eq!(PREFILL_MATRIX_ROW_TILE, 32);
    assert_eq!(PREFILL_MATRIX_THREADS, 128);
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        assert!(format
            .block_elements()
            .is_multiple_of(PREFILL_MATRIX_K_TILE));
    }
}

#[test]
fn rows_prefill_dispatch_shares_vectors() {
    let shape = QuantMatrix::new(3, 256, QuantFormat::Q6K).expect("matrix shape");
    let threads = super::gemv_dispatch_threads(shape.rows(), 8).expect("rows dispatch threads");
    assert_eq!(threads, 2 * 4 * 32);
}

#[test]
fn prefill_mode_ignores_chunk_length() {
    assert_eq!(select_prefill_gemm_mode(false), PrefillGemmMode::Rows);
    assert_eq!(
        select_prefill_gemm_mode(true),
        PrefillGemmMode::SimdgroupMatrix
    );
    for supports_matrix in [false, true] {
        assert_eq!(
            select_prefill_gemm_mode_with_numerics(
                supports_matrix,
                PrefillNumerics::BackendPreferred,
            ),
            select_prefill_gemm_mode(supports_matrix)
        );
    }
}

#[test]
fn decode_equivalent_prefill_mode_avoids_matrix_selection() {
    for supports_matrix in [false, true] {
        assert_eq!(
            select_prefill_gemm_mode_with_numerics(
                supports_matrix,
                PrefillNumerics::DecodeEquivalent,
            ),
            PrefillGemmMode::Rows
        );
    }
}

#[test]
fn decode_equivalent_prefill_plan_rejects_nonstandard_shapes() {
    let head256 =
        PrefillPlan::new(8, 8, 32, 8, 256, 8_192, 32_768, 32_768).expect("head256 prefill plan");
    assert!(MetalBackend::check_decode_equivalent_prefill_plan(head256).is_ok());
    let wide =
        PrefillPlan::new(8, 8, 32, 8, 512, 16_384, 32_768, 32_768).expect("wide prefill plan");
    assert!(MetalBackend::check_decode_equivalent_prefill_plan(wide).is_err());
    let mismatched =
        PrefillPlan::new(8, 8, 32, 8, 128, 4_095, 32_768, 32_768).expect("mismatched prefill plan");
    assert!(MetalBackend::check_decode_equivalent_prefill_plan(mismatched).is_err());
}

#[test]
fn prefill_shader_constants_match_host_selection() {
    let source = std::str::from_utf8(SHADER_SOURCE).expect("Metal source is UTF-8");
    for declaration in [
        format!("#define PREFILL_MATRIX_K_TILE {PREFILL_MATRIX_K_TILE}"),
        "#define PREFILL_MATRIX_DIM 8".to_owned(),
        format!("#define PREFILL_MATRIX_THREADS {PREFILL_MATRIX_THREADS}"),
        format!("LEONE_PREFILL_GEMM_KERNEL(leone_prefill_gemm_t8, 8, {PREFILL_MATRIX_ROW_TILE})"),
        format!("LEONE_PREFILL_GEMM_KERNEL(leone_prefill_gemm_t32, 32, {PREFILL_MATRIX_ROW_TILE})"),
    ] {
        assert!(source.contains(&declaration), "missing {declaration}");
    }
    assert!(source.contains("args.tile_tokens == TOKENS && args.prefill_tile_rows == ROWS"));
    for (name, instance) in [
        ("leone_gemv_q4_1", "0, 1, 2"),
        ("leone_gemv_q4_2", "0, 2, 2"),
        ("leone_gemv_q6_1", "1, 1, 2"),
        ("leone_gemv_q6_2", "1, 2, 2"),
        ("leone_gemv_q8_1", "2, 1, 2"),
        ("leone_gemv_q8_2", "2, 2, 2"),
    ] {
        let declaration = format!("host_name(\"{name}\")]] kernel void gemv_rows<{instance}>");
        assert!(source.contains(&declaration), "missing {declaration}");
    }
}

#[test]
fn rows_prefill_dispatch_covers_token_tail() {
    let shape = QuantMatrix::new(33, 256, QuantFormat::Q4K).expect("matrix shape");
    let threads = super::gemv_dispatch_threads(shape.rows(), 15).expect("rows dispatch threads");
    assert_eq!(threads, 17 * 8 * 32);
}

#[cfg(target_os = "macos")]
#[test]
fn forced_rows_at_large_tokens_matches_cpu_gemv() {
    let mut metal = MetalBackend::new().expect("native Metal backend");
    assert!(
        metal.device_info().supports_simdgroup_matrix,
        "the selected Metal device does not support SIMD-group matrix operations"
    );
    let rows = 3;
    let columns = 256;
    let mut cpu = CpuBackend::new();

    for tokens in [128, 129] {
        let input_values = (0..tokens * columns)
            .map(|index| (index % 23) as f32 / 11.0 - 1.0)
            .collect::<Vec<_>>();
        let input_bytes = backend_test_f32_bytes(&input_values);
        for (format, operation) in [(QuantFormat::Q4K, 2), (QuantFormat::Q6K, 42)] {
            let shape = QuantMatrix::new(rows, columns, format).expect("test matrix shape");
            let weight_bytes = rows_test_weights(format, rows, columns);
            let weight_layout = shape.layout().expect("test weight layout");
            let metal_weights = metal
                .upload(weight_layout, &weight_bytes)
                .expect("Metal weights");
            let metal_input = metal
                .upload(
                    BufferLayout::f32(input_values.len()).expect("Metal input layout"),
                    &input_bytes,
                )
                .expect("Metal input");
            let metal_output = metal
                .upload(
                    BufferLayout::f32(tokens * rows).expect("Metal output layout"),
                    &backend_test_f32_bytes(&vec![91.0; tokens * rows]),
                )
                .expect("Metal output");
            let dispatch = PrefillGemmDispatch {
                shape,
                tokens,
                mode: PrefillGemmMode::Rows,
            };
            let args = metal
                .prefill_gemm_args(&metal_weights, &metal_input, &metal_output, dispatch)
                .expect("rows arguments");
            assert_eq!(args.op, operation);
            assert_eq!(args.tile_tokens, 0);
            assert_eq!(args.prefill_tile_rows, 0);
            assert_eq!(args.prefill_k_tile, 0);
            assert_eq!(
                args.threads,
                (tokens.div_ceil(2) * rows.div_ceil(2) * 32) as u32
            );
            metal
                .dispatch(
                    args,
                    [
                        Some(&metal_weights),
                        Some(&metal_input),
                        Some(&metal_output),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ],
                )
                .expect("forced rows dispatch");
            let mut actual = vec![0.0; tokens * rows];
            metal
                .read_f32(&metal_output, &mut actual)
                .expect("read rows output");

            let cpu_weights = cpu
                .upload(weight_layout, &weight_bytes)
                .expect("CPU weights");
            let mut expected = vec![0.0; tokens * rows];
            for token in 0..tokens {
                let start = token * columns;
                let cpu_input = cpu
                    .upload(
                        BufferLayout::f32(columns).expect("CPU input layout"),
                        &backend_test_f32_bytes(&input_values[start..start + columns]),
                    )
                    .expect("CPU input");
                let mut cpu_output = cpu
                    .allocate(BufferLayout::f32(rows).expect("CPU output layout"))
                    .expect("CPU output");
                cpu.gemv(&cpu_weights, &cpu_input, &mut cpu_output, shape)
                    .expect("CPU GEMV");
                cpu.read_f32(&cpu_output, &mut expected[token * rows..(token + 1) * rows])
                    .expect("read CPU GEMV");
            }
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert!(actual.is_finite(), "nonfinite rows output at {index}");
                let tolerance = 1e-4 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "rows output differs at {index}: actual={actual:e}, expected={expected:e}"
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn backend_test_f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect()
}

#[cfg(target_os = "macos")]
fn rows_test_weights(format: QuantFormat, rows: usize, columns: usize) -> Vec<u8> {
    let block_bytes = format.block_bytes();
    let mut bytes = vec![0_u8; rows * (columns / format.block_elements()) * block_bytes];
    for (block_index, block) in bytes.chunks_exact_mut(block_bytes).enumerate() {
        match format {
            QuantFormat::Q4K => fill_rows_q4_block(block, block_index),
            QuantFormat::Q6K => fill_rows_q6_block(block, block_index),
            QuantFormat::Q8Zero => fill_rows_q8_block(block, block_index),
        }
    }
    bytes
}

#[cfg(target_os = "macos")]
fn fill_rows_q8_block(block: &mut [u8], block_index: usize) {
    set_rows_f16(block, 0, 0.125);
    for (index, byte) in block[2..].iter_mut().enumerate() {
        *byte = (index * 29 + block_index * 17 + 3) as u8;
    }
}

#[cfg(target_os = "macos")]
fn fill_rows_q4_block(block: &mut [u8], block_index: usize) {
    set_rows_f16(block, 0, 0.25);
    set_rows_f16(block, 2, 0.125);
    block[4..16].copy_from_slice(&[
        0xc1, 0x82, 0xe3, 0x44, 0xf5, 0xa6, 0xd7, 0x68, 0xb9, 0xca, 0xeb, 0x9c,
    ]);
    for (index, byte) in block[16..].iter_mut().enumerate() {
        *byte = (index * 11 + block_index * 7 + 3) as u8;
    }
}

#[cfg(target_os = "macos")]
fn fill_rows_q6_block(block: &mut [u8], block_index: usize) {
    for (index, byte) in block[..128].iter_mut().enumerate() {
        *byte = (index * 29 + block_index * 17 + 3) as u8;
    }
    for (index, byte) in block[128..192].iter_mut().enumerate() {
        *byte = (index * 53 + block_index * 31 + 0xa5) as u8;
    }
    block[192..208].copy_from_slice(&[
        0x81, 0x7f, 0x82, 0x03, 0xfe, 0x05, 0x86, 0x09, 0x0a, 0xf0, 0x0c, 0x8d, 0x10, 0x91, 0x12,
        0x13,
    ]);
    set_rows_f16(block, 208, 0.125);
}

#[cfg(target_os = "macos")]
fn set_rows_f16(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}

#[test]
fn batch_workspace_rejects_descriptor_index_wrap() {
    let shape = AttentionShape::new(2, 2, 128, 16_777_248).expect("valid shape");
    let tile_count = MetalBackend::attention_tile_count(shape).expect("tile count");
    let error = MetalBackend::attention_workspace_sizes(shape, 1_024, tile_count)
        .expect_err("descriptor index must fit Metal uint");
    assert!(matches!(
        error,
        BackendError::SizeOverflow {
            field: "batch attention tile descriptor index"
        }
    ));
}

#[test]
fn packed_cache_rejects_scalar_index_wrap() {
    let shape = AttentionShape::new(2, 2, 128, 16_777_248).expect("valid shape");
    let error = MetalBackend::packed_cache_elements(shape, shape.max_context())
        .expect_err("packed KV index must fit Metal uint");
    assert!(matches!(
        error,
        BackendError::SizeOverflow {
            field: "Metal packed KV scalar index"
        }
    ));
}

#[test]
fn plain_rms_norm_uses_one_fixed_group_per_row() {
    let shape = VectorShape::new(3, 257).expect("RMSNorm shape");
    let args = MetalBackend::rms_norm_args(shape, shape.elements().unwrap(), 1e-5)
        .expect("RMSNorm dispatch arguments");
    assert_eq!(
        args.threads,
        u32::try_from(3 * REDUCTION_LANES).expect("thread count fits")
    );
    assert_eq!(args.rows, 3);
    assert_eq!(args.columns, 257);
}

#[test]
fn plain_rms_norm_rejects_row_group_index_wrap() {
    if usize::BITS <= u32::BITS {
        return;
    }
    let maximum_rows = usize::try_from(u32::MAX).expect("u32 fits in usize") / REDUCTION_LANES;
    let shape = VectorShape::new(maximum_rows + 1, 1).expect("valid RMSNorm shape");
    let error = MetalBackend::rms_norm_args(shape, shape.elements().unwrap(), 1e-5)
        .expect_err("RMSNorm thread count must fit Metal uint");
    assert!(matches!(
        error,
        BackendError::SizeOverflow {
            field: "RMSNorm dispatch threads"
        }
    ));
}

#[test]
fn plain_rms_norm_accepts_the_maximum_scalar_index() {
    if usize::BITS <= u32::BITS {
        return;
    }
    let maximum = usize::try_from(u32::MAX).expect("u32 fits in usize");
    let shape = VectorShape::new(1, maximum).expect("valid RMSNorm shape");
    let args = MetalBackend::rms_norm_args(shape, shape.elements().unwrap(), 1e-5)
        .expect("maximum RMSNorm scalar index fits");
    assert_eq!(args.columns, u32::MAX);
}
