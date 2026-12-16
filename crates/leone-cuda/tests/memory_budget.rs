use leone::backend::{
    hybrid_readback_words, DecodeRow, DecodeRows, LogitRows, RowWorkspacePlan, Rows, RowsMut,
};
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, GatedDeltaShape, KvReadSpan, KvReadView,
    MemoryBudget, MemoryClass, MemoryError, Position, RecurrentShape, VectorShape,
};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::num::NonZeroUsize;

fn row_plan(rows: usize, attention: AttentionShape) -> RowWorkspacePlan {
    RowWorkspacePlan {
        rows: NonZeroUsize::new(rows).unwrap(),
        logits: LogitRows::Last,
        vocabulary: 32,
        hidden: 8,
        recurrent: RecurrentShape::new(GatedDeltaShape::new(2, 4, 8, 8).unwrap(), 4).unwrap(),
        attention,
    }
}

fn assert_fresh_prepare_matches_admission(shape: AttentionShape, rows: usize) {
    let mut backend = CudaBackend::new(0).unwrap();
    let plan = row_plan(rows, shape);
    let before = backend.memory_accounting();
    let admitted = u64::try_from(backend.row_workspace_bytes(plan).unwrap()).unwrap();

    backend.prepare_row_workspace(plan).unwrap();
    backend.synchronize().unwrap();
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes - before.live_bytes, admitted);

    backend.prepare_row_workspace(plan).unwrap();
    backend.synchronize().unwrap();
    assert_eq!(backend.memory_accounting(), after);
}

fn assert_reprepared_workspace_matches_admission(shapes: &[AttentionShape]) {
    let mut backend = CudaBackend::new(0).unwrap();
    let startup = backend.memory_accounting().live_bytes;
    let mut persistent_bytes = 0;
    for &shape in shapes {
        let plan = row_plan(8, shape);
        let before_charge = backend.row_workspace_bytes(plan).unwrap();
        backend.prepare_row_workspace(plan).unwrap();
        backend.synchronize().unwrap();
        let after_charge = backend.row_workspace_bytes(plan).unwrap();
        // Scalar scratch entries and hybrid status are charged only on first allocation.
        persistent_bytes +=
            u64::try_from(before_charge.checked_sub(after_charge).unwrap()).unwrap();
        let after = backend.memory_accounting();
        assert_eq!(
            after.live_bytes - startup - persistent_bytes,
            u64::try_from(after_charge).unwrap(),
            "retained row workspace differs from admission for {shape:?}"
        );

        backend.prepare_row_workspace(plan).unwrap();
        backend.synchronize().unwrap();
        assert_eq!(backend.memory_accounting(), after);
        assert_eq!(backend.row_workspace_bytes(plan).unwrap(), after_charge);
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_repreparation_replaces_mixed_dimensions() {
    let wide = AttentionShape::new(64, 16, 128, 262_144).unwrap();
    let narrow = AttentionShape::new(4, 1, 256, 262_144).unwrap();
    let smaller = AttentionShape::new(4, 1, 128, 262_144).unwrap();
    assert_reprepared_workspace_matches_admission(&[wide, narrow, wide, smaller, narrow]);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_repreparation_releases_noncanonical_capacity() {
    let canonical = AttentionShape::new(16, 4, 256, 262_144).unwrap();
    let fallback = AttentionShape::new(16, 4, 64, 262_144).unwrap();
    assert_reprepared_workspace_matches_admission(&[canonical, fallback, canonical]);
}

fn zero_upload(backend: &mut CudaBackend, layout: BufferLayout) -> CudaBuffer {
    backend.upload(layout, &vec![0; layout.bytes()]).unwrap()
}

fn decode_single_attention_row(
    backend: &mut CudaBackend,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    let width = shape.query_elements()?;
    let projected = shape.projected_kv_elements()?;
    let query_layout = BufferLayout::f32(width)?;
    let cache_layout = BufferLayout::f16(projected)?;
    let query = zero_upload(backend, query_layout);
    let mut output = zero_upload(backend, query_layout);
    let key = zero_upload(backend, cache_layout);
    let value = zero_upload(backend, cache_layout);
    let spans = [KvReadSpan::new(&key, &value, 0, 1, 1)?];
    let rows = [DecodeRow {
        cache: KvReadView::new(&spans)?,
        position: Position::Host(0),
    }];
    backend.attention_decode_rows(DecodeRows {
        query: Rows::new(&query, 1, width)?,
        output: RowsMut::new(&mut output, 1, width)?,
        rows: &rows,
        shared_tokens: 1,
        shape,
    })
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_dispatch_grows_only_without_preparation() {
    let mut backend = CudaBackend::new(0).unwrap();
    let small = AttentionShape::new(4, 1, 128, 32).unwrap();
    let large = AttentionShape::new(64, 16, 128, 32).unwrap();
    decode_single_attention_row(&mut backend, small).unwrap();
    decode_single_attention_row(&mut backend, large).unwrap();
    backend.prepare_row_workspace(row_plan(8, small)).unwrap();
    backend.synchronize().unwrap();
    let before = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch);
    assert!(matches!(
        decode_single_attention_row(&mut backend, large),
        Err(BackendError::Operation {
            operation: "run decode row attention",
            ..
        })
    ));
    backend.synchronize().unwrap();
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::BackendScratch),
        before
    );
}

fn assert_cold_fallback_keeps_persistent_scratch(shape: AttentionShape) {
    const ROWS: usize = 9;
    let mut backend = CudaBackend::new(0).unwrap();
    let plan = row_plan(ROWS, shape);
    backend.prepare_row_workspace(plan).unwrap();
    backend.synchronize().unwrap();

    let width = shape.query_elements().unwrap();
    let projected = shape.projected_kv_elements().unwrap();
    let query = zero_upload(&mut backend, BufferLayout::f32(ROWS * width).unwrap());
    let mut output = zero_upload(&mut backend, BufferLayout::f32(ROWS * width).unwrap());
    let key = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let value = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let span = KvReadSpan::new(&key, &value, 0, 1, 1).unwrap();
    let span_rows: Vec<Vec<KvReadSpan<'_, _>>> = (0..ROWS).map(|_| vec![span]).collect();
    let rows: Vec<DecodeRow<'_, _>> = span_rows
        .iter()
        .map(|spans| DecodeRow {
            cache: KvReadView::new(spans).unwrap(),
            position: Position::Host(0),
        })
        .collect();
    let before = backend.memory_accounting();
    let before_graph = before.class(MemoryClass::GraphBuffer);
    let before_contract = before.class(MemoryClass::ContractBuffer);

    backend
        .attention_decode_rows(DecodeRows {
            query: Rows::new(&query, ROWS, width).unwrap(),
            output: RowsMut::new(&mut output, ROWS, width).unwrap(),
            rows: &rows,
            shared_tokens: 1,
            shape,
        })
        .unwrap();
    backend.synchronize().unwrap();
    let after = backend.memory_accounting();
    let after_graph = after.class(MemoryClass::GraphBuffer);
    let after_contract = after.class(MemoryClass::ContractBuffer);

    assert_eq!(
        after.class(MemoryClass::BackendScratch),
        before.class(MemoryClass::BackendScratch),
        "cold fallback allocated persistent attention scratch"
    );
    assert_eq!(
        after_contract.live_bytes, before_contract.live_bytes,
        "fallback row scratch remained live"
    );
    assert!(
        after_contract.allocations > before_contract.allocations,
        "fallback row scratch allocation was not observed"
    );
    assert!(
        after_contract.peak_live_bytes > before_contract.peak_live_bytes,
        "fallback row scratch peak was not observed"
    );
    assert!(
        after_graph.allocations > before_graph.allocations,
        "cold fallback span table allocation was not observed"
    );
}

fn assert_gemv_reuse_admission(shape: AttentionShape, output_scratch_is_prepared: bool) {
    let plan = row_plan(8, shape);
    let fresh = CudaBackend::new(0).unwrap();
    let fresh_admitted = u64::try_from(fresh.row_workspace_bytes(plan).unwrap()).unwrap();
    drop(fresh);

    let mut backend = CudaBackend::new(0).unwrap();
    let width = shape.query_elements().unwrap();
    let input = zero_upload(&mut backend, BufferLayout::f32(width).unwrap());
    let weights = zero_upload(&mut backend, BufferLayout::f32(width).unwrap());
    let mut output = zero_upload(&mut backend, BufferLayout::f32(width).unwrap());
    let before_gemv = backend.memory_accounting();
    backend
        .rms_norm(
            &input,
            &weights,
            &mut output,
            VectorShape::new(1, width).unwrap(),
            1e-6,
        )
        .unwrap();
    backend.synchronize().unwrap();
    let after_gemv = backend.memory_accounting();
    let gemv_delta = after_gemv.class(MemoryClass::BackendScratch).live_bytes
        - before_gemv.class(MemoryClass::BackendScratch).live_bytes;
    assert!(gemv_delta > 0);

    let admitted = u64::try_from(backend.row_workspace_bytes(plan).unwrap()).unwrap();
    if output_scratch_is_prepared {
        assert_eq!(fresh_admitted - admitted, gemv_delta);
    } else {
        assert_eq!(fresh_admitted, admitted);
    }

    let before_prepare = backend.memory_accounting();
    backend.prepare_row_workspace(plan).unwrap();
    backend.synchronize().unwrap();
    let after_prepare = backend.memory_accounting();
    assert_eq!(
        after_prepare.live_bytes - before_prepare.live_bytes,
        admitted
    );
}

fn assert_scalar_dispatch_reuse_admission(shape: AttentionShape) {
    let plan = row_plan(8, shape);
    let fresh = CudaBackend::new(0).unwrap();
    let fresh_admitted = u64::try_from(fresh.row_workspace_bytes(plan).unwrap()).unwrap();
    drop(fresh);

    let mut backend = CudaBackend::new(0).unwrap();
    let width = shape.query_elements().unwrap();
    let query = zero_upload(&mut backend, BufferLayout::f32(width).unwrap());
    let mut output = zero_upload(&mut backend, BufferLayout::f32(width).unwrap());
    let projected = shape.projected_kv_elements().unwrap();
    let key = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let value = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let span = KvReadSpan::new(&key, &value, 0, 1, 1).unwrap();
    let spans = [span];
    let view = KvReadView::new(&spans).unwrap();
    let before_dispatch = backend.memory_accounting();

    backend
        .attention_decode_spans(&query, view, &mut output, shape, Position::Host(0))
        .unwrap();
    backend.synchronize().unwrap();
    let after_dispatch = backend.memory_accounting();
    let scratch_delta = after_dispatch.class(MemoryClass::BackendScratch).live_bytes
        - before_dispatch
            .class(MemoryClass::BackendScratch)
            .live_bytes;
    assert!(scratch_delta > 0);

    let admitted = u64::try_from(backend.row_workspace_bytes(plan).unwrap()).unwrap();
    assert_eq!(fresh_admitted.checked_sub(admitted).unwrap(), scratch_delta);

    let before_prepare = backend.memory_accounting();
    backend.prepare_row_workspace(plan).unwrap();
    backend.synchronize().unwrap();
    let after_prepare = backend.memory_accounting();
    assert_eq!(
        after_prepare.live_bytes - before_prepare.live_bytes,
        admitted
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_admission_matches_fresh_qwen_d256_prepare() {
    let shape = AttentionShape::new(16, 4, 256, 262_144).unwrap();
    assert_fresh_prepare_matches_admission(shape, 8);
    assert_fresh_prepare_matches_admission(shape, 4096);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_admission_matches_fresh_d128_prepare() {
    assert_fresh_prepare_matches_admission(AttentionShape::new(16, 4, 128, 262_144).unwrap(), 8);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_admission_matches_fresh_noncanonical_prepare() {
    assert_fresh_prepare_matches_admission(AttentionShape::new(16, 4, 64, 262_144).unwrap(), 8);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_cold_fallback_reuses_prepared_qwen_d256_attention_scratch() {
    assert_cold_fallback_keeps_persistent_scratch(
        AttentionShape::new(16, 4, 256, 262_144).unwrap(),
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_cold_fallback_reuses_prepared_d128_attention_scratch() {
    assert_cold_fallback_keeps_persistent_scratch(
        AttentionShape::new(16, 4, 128, 262_144).unwrap(),
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_cold_fallback_reuses_prepared_noncanonical_attention_scratch() {
    assert_cold_fallback_keeps_persistent_scratch(AttentionShape::new(16, 4, 64, 262_144).unwrap());
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_reuses_existing_d128_gemv_scratch() {
    assert_gemv_reuse_admission(AttentionShape::new(16, 4, 128, 262_144).unwrap(), true);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_d256_ignores_existing_gemv_scratch() {
    assert_gemv_reuse_admission(AttentionShape::new(16, 4, 256, 262_144).unwrap(), false);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_reuses_direct_d128_attention_dispatch_scratch() {
    assert_scalar_dispatch_reuse_admission(AttentionShape::new(16, 4, 128, 262_144).unwrap());
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_row_workspace_reuses_direct_d256_attention_dispatch_scratch() {
    assert_scalar_dispatch_reuse_admission(AttentionShape::new(16, 4, 256, 262_144).unwrap());
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_attention_row_budget_caps_prefill_rows() {
    let backend = CudaBackend::new(0).unwrap();
    let plan = RowWorkspacePlan {
        rows: NonZeroUsize::new(8).unwrap(),
        logits: LogitRows::Last,
        vocabulary: 32,
        hidden: 8,
        recurrent: RecurrentShape::new(GatedDeltaShape::new(2, 4, 8, 8).unwrap(), 4).unwrap(),
        attention: AttentionShape::new(16, 4, 256, 262_144).unwrap(),
    };
    let attention_bytes = |plan: RowWorkspacePlan| {
        // A noncanonical attention shape excludes only the attention row workspace.
        let without_attention = RowWorkspacePlan {
            attention: AttentionShape::new(16, 8, 256, 262_144).unwrap(),
            ..plan
        };
        backend.row_workspace_bytes(plan).unwrap()
            - backend.row_workspace_bytes(without_attention).unwrap()
    };
    let decode_bytes = attention_bytes(plan);
    assert!(decode_bytes > 0);
    assert_eq!(
        attention_bytes(RowWorkspacePlan {
            rows: NonZeroUsize::new(4096).unwrap(),
            ..plan
        }),
        decode_bytes
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_budget_rejection_preserves_buffers_and_recovers_after_release() {
    let mut backend = CudaBackend::with_memory_budget(0, MemoryBudget::Unlimited).unwrap();
    let startup = backend.memory_accounting();
    let tracker = backend.memory_tracker_root();
    let budget_bytes = startup.live_bytes.checked_add(16).unwrap();
    let budget = MemoryBudget::limited(budget_bytes).unwrap();
    backend.set_memory_budget(budget).unwrap();
    let mut source = backend.allocate(BufferLayout::u32(4).unwrap()).unwrap();
    backend.write_u32(&mut source, &[3, 1, 4, 1]).unwrap();
    let before = backend.memory_accounting();

    match backend.clone_buffer(&source) {
        Err(BackendError::Memory(MemoryError::BudgetExceeded {
            requested,
            budget,
            owned,
            reserved,
        })) => assert_eq!(
            (requested, budget, owned, reserved),
            (16, budget_bytes, before.live_bytes, 0)
        ),
        result => panic!("unexpected clone result: {result:?}"),
    }
    assert_eq!(backend.memory_accounting(), before);
    let mut actual = [0; 4];
    backend.read_u32(&source, &mut actual).unwrap();
    assert_eq!(actual, [3, 1, 4, 1]);

    backend
        .set_memory_budget(MemoryBudget::limited(startup.live_bytes + 32).unwrap())
        .unwrap();
    let copy = backend.clone_buffer(&source).unwrap();
    backend.synchronize().unwrap();
    let full = backend.memory_accounting();
    assert_eq!(full.live_bytes, startup.live_bytes + 32);
    assert_eq!(full.reserved_bytes, 0);
    assert!(matches!(
        backend.set_memory_budget(budget),
        Err(BackendError::Memory(MemoryError::BudgetBelowOwned { .. }))
    ));
    assert_eq!(backend.memory_accounting(), full);

    drop(copy);
    backend.set_memory_budget(budget).unwrap();
    drop(source);
    let replacement = backend.allocate(BufferLayout::u32(4).unwrap()).unwrap();
    assert_eq!(
        backend.memory_accounting().live_bytes,
        startup.live_bytes + 16
    );
    drop(replacement);
    let empty = backend.memory_accounting();
    assert_eq!(empty.live_bytes, startup.live_bytes);
    assert_eq!(empty.reserved_bytes, 0);
    assert_eq!(empty.live_allocations, startup.live_allocations);
    assert_eq!(
        empty.allocations - empty.frees,
        startup.allocations - startup.frees
    );

    drop(backend);
    let released = tracker.snapshot();
    assert_eq!(released.live_bytes, 0);
    assert_eq!(released.reserved_bytes, 0);
    assert_eq!(released.live_allocations, 0);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_budget_admits_readback_before_budget_full_generic_reads() {
    let mut backend = CudaBackend::with_memory_budget(0, MemoryBudget::Unlimited).unwrap();
    let source_values: Vec<u32> = (0..65).collect();
    let mut source = backend
        .allocate(BufferLayout::u32(source_values.len()).unwrap())
        .unwrap();
    backend.write_u32(&mut source, &source_values).unwrap();
    let before_workspace = backend.memory_accounting();
    let delta = GatedDeltaShape::new(2, 4, 8, 8).unwrap();
    let plan = RowWorkspacePlan {
        rows: NonZeroUsize::new(1).unwrap(),
        logits: LogitRows::All,
        vocabulary: 32,
        hidden: 8,
        recurrent: RecurrentShape::new(delta, 4).unwrap(),
        attention: AttentionShape::new(2, 1, 8, 16).unwrap(),
    };
    let workspace_bytes = backend.row_workspace_bytes(plan).unwrap();
    backend.prepare_row_workspace(plan).unwrap();
    let admitted_bytes = backend.memory_accounting().live_bytes;
    assert!(
        admitted_bytes - before_workspace.live_bytes >= u64::try_from(workspace_bytes).unwrap()
    );
    backend
        .set_memory_budget(MemoryBudget::limited(admitted_bytes).unwrap())
        .unwrap();
    let admitted = backend.memory_accounting();
    assert_eq!(admitted.reserved_bytes, 0);
    backend.prepare_row_workspace(plan).unwrap();
    assert_eq!(backend.memory_accounting(), admitted);
    assert!(matches!(
        backend.prepare_row_workspace(RowWorkspacePlan {
            rows: NonZeroUsize::new(2).unwrap(),
            ..plan
        }),
        Err(BackendError::Memory(MemoryError::BudgetExceeded { .. }))
    ));
    assert_eq!(backend.memory_accounting(), admitted);

    let before_read = backend.memory_accounting();
    let transfers = backend.device_to_host_transfers();
    let words = hybrid_readback_words(plan.rows.get()).unwrap();
    let mut staged = vec![0; words];
    backend.read_u32_at(&source, 1, &mut staged).unwrap();
    assert_eq!(staged, source_values[1..1 + words]);
    assert_eq!(backend.memory_accounting(), before_read);
    assert_eq!(backend.device_to_host_transfers() - transfers, 1);
    let mut actual = vec![0_u32; source_values.len() - 1];
    backend.read_u32_at(&source, 1, &mut actual).unwrap();
    assert_eq!(actual, source_values[1..]);
    assert_eq!(backend.memory_accounting(), before_read);
    assert_eq!(backend.device_to_host_transfers() - transfers, 2);
}

const ADMISSION_ROWS: usize = 8;
const ADMISSION_SHARED_TOKENS: usize = 40;

fn many_shared_spans<'a>(
    key: &'a CudaBuffer,
    value: &'a CudaBuffer,
) -> Vec<Vec<KvReadSpan<'a, CudaBuffer>>> {
    (0..ADMISSION_ROWS)
        .map(|row| {
            (0..ADMISSION_SHARED_TOKENS + row + 1)
                .map(|token| KvReadSpan::new(key, value, token, 1, 1).unwrap())
                .collect()
        })
        .collect()
}

fn host_decode_rows<'a>(
    spans: &'a [Vec<KvReadSpan<'a, CudaBuffer>>],
) -> Vec<DecodeRow<'a, CudaBuffer>> {
    spans
        .iter()
        .map(|row| DecodeRow {
            cache: KvReadView::new(row).unwrap(),
            position: Position::Host(row.len() - 1),
        })
        .collect()
}

fn dispatch_prepared_rows(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    output: &mut CudaBuffer,
    rows: &[DecodeRow<'_, CudaBuffer>],
    shared_tokens: usize,
    shape: AttentionShape,
) {
    let width = shape.query_elements().unwrap();
    backend
        .attention_decode_rows(DecodeRows {
            query: Rows::new(query, rows.len(), width).unwrap(),
            output: RowsMut::new(output, rows.len(), width).unwrap(),
            rows,
            shared_tokens,
            shape,
        })
        .unwrap();
}

fn assert_admission_stable(backend: &CudaBackend, allocations: u64, live_bytes: u64) {
    let current = backend.memory_accounting();
    assert_eq!(current.allocations, allocations);
    assert_eq!(current.live_bytes, live_bytes);
}

fn assert_shared_decode_rows_keep_admission(shape: AttentionShape) {
    let mut backend = CudaBackend::new(0).unwrap();
    backend
        .prepare_row_workspace(row_plan(ADMISSION_ROWS, shape))
        .unwrap();
    backend.synchronize().unwrap();
    let width = shape.query_elements().unwrap();
    let query = zero_upload(
        &mut backend,
        BufferLayout::f32(ADMISSION_ROWS * width).unwrap(),
    );
    let mut output = zero_upload(
        &mut backend,
        BufferLayout::f32(ADMISSION_ROWS * width).unwrap(),
    );
    let projected = shape.projected_kv_elements().unwrap();
    let key = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let value = zero_upload(&mut backend, BufferLayout::f16(projected).unwrap());
    let spans = many_shared_spans(&key, &value);
    assert!(spans.iter().all(|row| row.len() > 32));
    let rows = host_decode_rows(&spans);
    dispatch_prepared_rows(&mut backend, &query, &mut output, &rows, 0, shape);
    backend.synchronize().unwrap();
    let warm = backend.memory_accounting();
    dispatch_prepared_rows(
        &mut backend,
        &query,
        &mut output,
        &rows,
        ADMISSION_SHARED_TOKENS,
        shape,
    );
    backend.synchronize().unwrap();
    assert_admission_stable(&backend, warm.allocations, warm.live_bytes);
    dispatch_prepared_rows(&mut backend, &query, &mut output, &rows, 0, shape);
    backend.synchronize().unwrap();
    assert_admission_stable(&backend, warm.allocations, warm.live_bytes);
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_shared_decode_rows_keep_qwen_d256_admission() {
    assert_shared_decode_rows_keep_admission(AttentionShape::new(16, 4, 256, 262_144).unwrap());
}

#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_shared_decode_rows_keep_d128_admission() {
    assert_shared_decode_rows_keep_admission(AttentionShape::new(16, 4, 128, 262_144).unwrap());
}
