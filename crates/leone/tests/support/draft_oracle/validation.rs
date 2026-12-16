use super::*;

pub(crate) fn row_copy_preserves_payload_bits_and_checked_extents<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let copy = F32RowCopy::new(17, 13, 7, 19, 11, 23)?;
    let source: Vec<_> = (0..copy.source_elements() + 5)
        .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e3779b9)))
        .collect();
    let destination = vec![f32::from_bits(0x7fc12345); copy.destination_elements() + 7];
    let source_buffer = upload(backend, &source)?;
    let mut output = upload(backend, &destination)?;
    let before = allocation_limit(backend)?;
    backend.copy_f32_rows(&source_buffer, &mut output, copy)?;
    let actual = read(backend, &output)?;
    assert_eq!(backend.memory_accounting(), before);
    assert_copy(&source, &destination, &actual, copy);
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    short_row_copy(backend, &source_buffer, copy)
}

fn assert_copy(source: &[f32], destination: &[f32], actual: &[f32], copy: F32RowCopy) {
    let mut expected = destination.to_vec();
    for row in 0..copy.rows() {
        let from = copy.source_offset() + row * copy.source_stride();
        let to = copy.destination_offset() + row * copy.destination_stride();
        expected[to..to + copy.width()].copy_from_slice(&source[from..from + copy.width()]);
    }
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(actual), bits(&expected));
}

fn short_row_copy<B: Backend>(backend: &mut B, source: &B::Buffer, copy: F32RowCopy) -> TestResult {
    let expected = vec![17.0; copy.destination_elements() - 1];
    let mut short = upload(backend, &expected)?;
    assert!(backend.copy_f32_rows(source, &mut short, copy).is_err());
    assert_eq!(read(backend, &short)?, expected);
    Ok(())
}

pub(crate) fn small_spec() -> TestResult<DraftExecutionSpec> {
    Ok(DraftExecutionSpec::new(4, 10000.0, 4, 32)?)
}

fn assert_numeric_error<B: Backend>(backend: &mut B, reason: &str) -> TestResult {
    let error = backend.synchronize().unwrap_err().to_string();
    assert!(error.contains(reason), "{error}");
    backend.synchronize()?;
    Ok(())
}

pub(crate) fn projection_numeric_errors_are_sticky_and_preserve_all_outputs<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = backend.prepare_draft_execution(small_spec()?)?;
    let inputs = ProjectionInputs::new(backend)?;
    for invalid in [
        (&inputs.invalid_weights, &inputs.input),
        (&inputs.weights, &inputs.invalid_input),
    ] {
        projection_rejection(backend, &plan, &inputs, invalid)?;
    }
    Ok(())
}

struct ProjectionInputs<B: Backend> {
    weights: B::Buffer,
    invalid_weights: B::Buffer,
    input: B::Buffer,
    invalid_input: B::Buffer,
    shape: DenseProjection,
}

impl<B: Backend> ProjectionInputs<B> {
    fn new(backend: &mut B) -> TestResult<Self> {
        let matrix = DenseMatrix::bf16(17, 3)?;
        let mut words = vec![0x3f80_u16; matrix.layout().elements()];
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let weights = backend.upload(matrix.layout(), &bytes)?;
        words[50] = 0x7f80;
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let invalid_weights = backend.upload(matrix.layout(), &bytes)?;
        let input = upload(backend, &[1.0; 6])?;
        let invalid_input = upload(backend, &[1.0, 1.0, 1.0, 1.0, 1.0, f32::NAN])?;
        let shape = DenseProjection::new(matrix, 2)?;
        Ok(Self {
            weights,
            invalid_weights,
            input,
            invalid_input,
            shape,
        })
    }
}

fn projection_rejection<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    inputs: &ProjectionInputs<B>,
    invalid: (&B::Buffer, &B::Buffer),
) -> TestResult {
    let mut output = upload(backend, &[17.0; 34])?;
    backend.dense_project(plan, invalid.0, invalid.1, &mut output, inputs.shape)?;
    backend.dense_project(
        plan,
        &inputs.weights,
        &inputs.input,
        &mut output,
        inputs.shape,
    )?;
    assert_numeric_error(backend, "arithmetic inputs must be finite")?;
    assert_eq!(read(backend, &output)?, [17.0; 34]);
    backend.dense_project(
        plan,
        &inputs.weights,
        &inputs.input,
        &mut output,
        inputs.shape,
    )?;
    assert_eq!(read(backend, &output)?, [3.0; 34]);
    Ok(())
}

pub(crate) fn pending_rotary_error<B: Backend>(
    backend: &mut B,
    spec: DraftExecutionSpec,
) -> TestResult<B::Buffer> {
    let plan = backend.prepare_draft_execution(spec)?;
    let values = [1.0, 2.0, 3.0, f32::NAN];
    let mut invalid = upload(backend, &values)?;
    let batch = DraftRotaryBatch::new(spec, 1, 1, 0)?;
    backend.draft_rope(&mut invalid, &plan, batch)?;
    drop(plan);
    Ok(invalid)
}

pub(crate) fn assert_pending_rotary_error<B: Backend>(
    backend: &mut B,
    replacement: &Plan<B>,
    valid: &mut B::Buffer,
    invalid: &B::Buffer,
) -> TestResult {
    let batch = DraftRotaryBatch::new(replacement.spec(), 1, 1, 3)?;
    backend.draft_rope(valid, replacement, batch)?;
    assert_numeric_error(backend, "arithmetic inputs must be finite")?;
    assert_eq!(read(backend, valid)?, [1.0, 2.0, 3.0, 4.0]);
    let actual: Vec<_> = read(backend, invalid)?
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(actual, [1.0, 2.0, 3.0, f32::NAN].map(f32::to_bits));
    Ok(())
}

pub(crate) fn foreign_execution_plan_rejects_arithmetic_before_writes<B: Backend>(
    first: &mut B,
    second: &mut B,
) -> TestResult {
    let plan = first.prepare_draft_execution(small_spec()?)?;
    let mut values = upload(second, &[1.0; 4])?;
    let batch = DraftRotaryBatch::new(plan.spec(), 1, 1, 0)?;
    let error = second
        .draft_rope(&mut values, &plan, batch)
        .unwrap_err()
        .to_string();
    assert!(error.contains("execution plan belongs to a different backend"));
    assert_eq!(read(second, &values)?, [1.0; 4]);
    foreign_projection_and_attention(second, &plan)
}

pub(crate) fn foreign_projection_and_attention<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
) -> TestResult {
    let matrix = DenseMatrix::bf16(1, 4)?;
    let weights = backend.upload(matrix.layout(), &[0; 8])?;
    let input = upload(backend, &[1.0; 4])?;
    let mut output = upload(backend, &[17.0])?;
    assert!(backend
        .dense_project(
            plan,
            &weights,
            &input,
            &mut output,
            DenseProjection::new(matrix, 1)?
        )
        .is_err());
    assert_eq!(read(backend, &output)?, [17.0]);
    let mut output = upload(backend, &[19.0; 4])?;
    let shape = BlockAttentionShape::new(1, 1, 4, 0, 1, BlockAttentionMask::Full { causal: true })?;
    assert!(backend
        .block_attention(
            plan,
            BlockAttentionInputs {
                query: &input,
                features: FeatureKvView::Empty,
                noise_keys: &input,
                noise_values: &input,
            },
            &mut output,
            shape
        )
        .is_err());
    assert_eq!(read(backend, &output)?, [19.0; 4]);
    Ok(())
}

pub(crate) fn failed_execution_preparation_releases_partial_allocations<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let spec = small_spec()?;
    let before = backend.memory_accounting();
    for extra in [1, spec.frequency_layout().bytes() as u64] {
        backend.set_memory_budget(MemoryBudget::limited(before.live_bytes + extra)?)?;
        assert!(backend.prepare_draft_execution(spec).is_err());
        let after = backend.memory_accounting();
        assert_eq!(after.live_bytes, before.live_bytes);
        assert_eq!(after.live_allocations, before.live_allocations);
        assert_eq!(after.reserved_bytes, before.reserved_bytes);
    }
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    let plan = backend.prepare_draft_execution(spec)?;
    drop(plan);
    assert_eq!(
        backend.memory_accounting().live_bytes,
        before.live_bytes + 4
    );
    Ok(())
}

pub(crate) fn attention_rejects_invalid_inputs_and_scores_then_recovers<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = backend.prepare_draft_execution(small_spec()?)?;
    let shape =
        BlockAttentionShape::new(1, 1, 4, 0, 2, BlockAttentionMask::Full { causal: false })?;
    let query = upload(backend, &[1.0; 8])?;
    reject_invalid_attention(backend, &plan, &query, shape)?;
    attention_extremes(backend, &plan, &query, shape)
}

fn reject_invalid_attention<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    query: &B::Buffer,
    shape: BlockAttentionShape,
) -> TestResult {
    let invalid = upload(backend, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f32::NAN])?;
    let mut output = upload(backend, &[17.0; 8])?;
    backend.block_attention(
        plan,
        BlockAttentionInputs {
            query,
            features: FeatureKvView::Empty,
            noise_keys: &invalid,
            noise_values: query,
        },
        &mut output,
        shape,
    )?;
    assert_numeric_error(backend, "arithmetic inputs must be finite")?;
    assert_eq!(read(backend, &output)?, [17.0; 8]);
    Ok(())
}

fn attention_extremes<B: Backend>(
    backend: &mut B,
    plan: &Plan<B>,
    query: &B::Buffer,
    shape: BlockAttentionShape,
) -> TestResult {
    let maximum = upload(backend, &[f32::MAX; 8])?;
    let mut output = upload(backend, &[17.0; 8])?;
    backend.block_attention(
        plan,
        BlockAttentionInputs {
            query: &maximum,
            features: FeatureKvView::Empty,
            noise_keys: query,
            noise_values: query,
        },
        &mut output,
        shape,
    )?;
    assert_numeric_error(backend, "attention scores must be finite")?;
    let zero = upload(backend, &[0.0; 8])?;
    backend.block_attention(
        plan,
        BlockAttentionInputs {
            query: &zero,
            features: FeatureKvView::Empty,
            noise_keys: &zero,
            noise_values: &maximum,
        },
        &mut output,
        shape,
    )?;
    assert_eq!(read(backend, &output)?, [f32::MAX; 8]);
    Ok(())
}

pub(crate) fn prepared_bounds_and_rotary_spec_reject_before_writes<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let spec = DraftExecutionSpec::new(4, 10000.0, 1, 2)?;
    let plan = backend.prepare_draft_execution(spec)?;
    reject_projection_rows(backend, &plan)?;
    reject_rotary_layouts(backend, &plan)?;
    reject_attention_ranges(backend, &plan)
}

fn reject_projection_rows<B: Backend>(backend: &mut B, plan: &Plan<B>) -> TestResult {
    let matrix = DenseMatrix::bf16(1, 4)?;
    let weights = backend.upload(matrix.layout(), &[0; 8])?;
    let input = upload(backend, &[1.0; 8])?;
    let mut output = upload(backend, &[17.0; 2])?;
    let shape = DenseProjection::new(matrix, 2)?;
    let error = backend
        .dense_project(plan, &weights, &input, &mut output, shape)
        .unwrap_err()
        .to_string();
    assert!(error.contains("row count exceeds the prepared bound"));
    assert_eq!(read(backend, &output)?, [17.0; 2]);
    Ok(())
}

fn reject_rotary_layouts<B: Backend>(backend: &mut B, plan: &Plan<B>) -> TestResult {
    let mut output = upload(backend, &[17.0; 4])?;
    let wrong_spec = DraftExecutionSpec::new(4, 1e6, 1, 2)?;
    let batch = DraftRotaryBatch::new(wrong_spec, 1, 1, 0)?;
    assert!(backend.draft_rope(&mut output, plan, batch).is_err());
    assert_eq!(read(backend, &output)?, [17.0; 4]);
    let batch = DraftRotaryBatch::new(plan.spec(), 1, 1, 0)?;
    let mut short = upload(backend, &[19.0; 3])?;
    assert!(backend.draft_rope(&mut short, plan, batch).is_err());
    assert_eq!(read(backend, &short)?, [19.0; 3]);
    Ok(())
}

fn reject_attention_ranges<B: Backend>(backend: &mut B, plan: &Plan<B>) -> TestResult {
    let input = upload(backend, &[1.0; 4])?;
    let mut output = upload(backend, &[17.0; 4])?;
    let shape = BlockAttentionShape::new(1, 1, 4, 1, 1, BlockAttentionMask::Full { causal: true })?;
    let span = DraftKvSpan::new(&input, &input, DraftKvRange::new(0, 1, 0, 2)?);
    for features in [FeatureKvView::Empty, FeatureKvView::Contiguous(span)] {
        assert!(backend
            .block_attention(
                plan,
                BlockAttentionInputs {
                    query: &input,
                    features,
                    noise_keys: &input,
                    noise_values: &input,
                },
                &mut output,
                shape
            )
            .is_err());
        assert_eq!(read(backend, &output)?, [17.0; 4]);
    }
    Ok(())
}

pub(crate) fn rotary_phase_overflow_preserves_input_and_reports_at_sync<B: Backend>(
    backend: &mut B,
    width: usize,
    max_position: usize,
) -> TestResult {
    let spec = DraftExecutionSpec::new(width, f32::from_bits(1), 1, max_position)?;
    let plan = backend.prepare_draft_execution(spec)?;
    let batch = DraftRotaryBatch::new(spec, 1, 1, max_position - 1)?;
    let expected = vec![1.0; width];
    let mut values = upload(backend, &expected)?;
    backend.draft_rope(&mut values, &plan, batch)?;
    assert_numeric_error(backend, "rotary phase must be finite")?;
    assert_eq!(read(backend, &values)?, expected);
    Ok(())
}

pub(crate) fn projection_overflow_is_deferred_and_cleared_at_sync<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let plan = plan(backend, 4, 1)?;
    let matrix = DenseMatrix::bf16(1, 1)?;
    let weights = backend.upload(matrix.layout(), &0x7f7f_u16.to_le_bytes())?;
    let input = upload(backend, &[f32::MAX])?;
    let mut output = upload(backend, &[17.0])?;
    backend.dense_project(
        &plan,
        &weights,
        &input,
        &mut output,
        DenseProjection::new(matrix, 1)?,
    )?;
    assert_numeric_error(backend, "arithmetic output must be finite")
}
