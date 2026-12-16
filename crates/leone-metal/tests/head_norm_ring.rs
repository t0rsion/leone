mod oracle_support;

use leone::backend::{
    HeadNormRopeShape, LogitRows, MemoryTracker, MropePosition, RowPositions, RowWorkspacePlan,
    Rows, RowsMut,
};
use leone::{
    AttentionShape, Backend, BufferLayout, CpuBackend, GatedDeltaShape, MemoryBudget, MemoryClass,
    Position, RecurrentShape,
};
use leone_metal::{MetalBackend, MetalBuffer};
use oracle_support::{bits_equal, metal_backend, read_f32, upload_f32, upload_u32};
use std::num::NonZeroUsize;

const ROWS: usize = 8;
const SENTINEL: f32 = -37.0;

fn shape() -> HeadNormRopeShape {
    HeadNormRopeShape::new(2, 128, 64, 10_000.0, [12, 10, 10], 1e-6).unwrap()
}

fn plan() -> RowWorkspacePlan {
    RowWorkspacePlan {
        rows: NonZeroUsize::new(ROWS).unwrap(),
        logits: LogitRows::Last,
        vocabulary: 1,
        hidden: 1,
        recurrent: RecurrentShape::new(GatedDeltaShape::new(1, 1, 1, 1).unwrap(), 1).unwrap(),
        attention: AttentionShape::new(2, 1, 128, 8).unwrap(),
    }
}

fn data() -> Vec<f32> {
    (0..ROWS * shape().vectors().elements().unwrap())
        .map(|i| (i as f32 * 0.125).sin())
        .collect()
}

fn patterns() -> [[usize; ROWS]; 3] {
    [
        [73; ROWS],
        [9, 1, 7, 0, 3, 6, 2, 5],
        [0, 511, 512, 131_071, 17, 2048, 19, 65_537],
    ]
}

fn single_rows<B: Backend>(backend: &mut B, values: &[f32], positions: &[usize]) -> Vec<f32> {
    let shape = shape();
    let width = shape.vectors().elements().unwrap();
    let weights = upload_f32(backend, &vec![0.875; shape.head_dim()]);
    let mut expected = Vec::new();
    for (row, &position) in positions.iter().enumerate() {
        let input = upload_f32(backend, &values[row * width..(row + 1) * width]);
        let mut output = backend.allocate(BufferLayout::f32(width).unwrap()).unwrap();
        backend
            .head_norm_rope(
                &input,
                &weights,
                &mut output,
                shape,
                MropePosition::Text(Position::Host(position)),
            )
            .unwrap();
        expected.extend(read_f32(backend, &output, width));
    }
    expected
}

fn enqueue(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    weights: &MetalBuffer,
    output: &mut MetalBuffer,
    positions: &[usize],
) {
    let width = shape().vectors().elements().unwrap();
    backend
        .head_norm_rope_rows(
            Rows::new(input, positions.len(), width).unwrap(),
            weights,
            RowsMut::new(output, positions.len(), width).unwrap(),
            shape(),
            RowPositions::Host(positions),
        )
        .unwrap();
}

#[test]
fn ring_positions_equal_single_host_rows_and_preserve_inactive_storage() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    backend.prepare_row_workspace(plan()).unwrap();
    let values = data();
    let width = shape().vectors().elements().unwrap();
    let input = upload_f32(&mut backend, &values);
    let weights = upload_f32(&mut backend, &vec![0.875; shape().head_dim()]);
    for positions in patterns() {
        for rows in 1..=ROWS {
            let expected = single_rows(&mut backend, &values, &positions[..rows]);
            let mut output = upload_f32(&mut backend, &vec![SENTINEL; (ROWS + 1) * width]);
            let allocations = backend.memory_accounting().allocations;
            enqueue(
                &mut backend,
                &input,
                &weights,
                &mut output,
                &positions[..rows],
            );
            let actual = read_f32(&mut backend, &output, (ROWS + 1) * width);
            bits_equal(&actual[..rows * width], &expected);
            assert!(actual[rows * width..].iter().all(|&x| x == SENTINEL));
            assert_eq!(backend.memory_accounting().allocations, allocations);
        }
    }
}

#[test]
fn queued_ring_wrap_preserves_every_output_and_cached_submission_use() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    backend.prepare_row_workspace(plan()).unwrap();
    let values = data();
    let width = shape().vectors().elements().unwrap();
    let input = upload_f32(&mut backend, &values);
    let weights = upload_f32(&mut backend, &vec![0.875; shape().head_dim()]);
    // Repeated uses cross a command buffer boundary before the first slot wraps.
    let positions: Vec<_> = (0_usize..80)
        .map(|call| {
            let base = call.saturating_sub(39);
            std::array::from_fn::<_, ROWS, _>(|row| base * 1024 + row * 17)
        })
        .collect();
    let expected: Vec<_> = positions
        .iter()
        .map(|p| single_rows(&mut backend, &values, p))
        .collect();
    let mut outputs: Vec<_> = positions
        .iter()
        .map(|_| {
            backend
                .allocate(BufferLayout::f32(ROWS * width).unwrap())
                .unwrap()
        })
        .collect();
    backend.synchronize().unwrap();
    let allocations = backend.memory_accounting().allocations;
    for (positions, output) in positions.iter().zip(&mut outputs) {
        enqueue(&mut backend, &input, &weights, output, positions);
    }
    backend.synchronize().unwrap();
    assert_eq!(backend.memory_accounting().allocations, allocations);
    for (output, expected) in outputs.iter().zip(expected) {
        bits_equal(&read_f32(&mut backend, output, ROWS * width), &expected);
    }
}

#[test]
fn ring_storage_is_admitted_after_shared_tracker_installation() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let tracker = MemoryTracker::new(MemoryBudget::Unlimited);
    backend.set_memory_tracker(tracker.clone()).unwrap();
    let admitted = backend.row_workspace_bytes(plan()).unwrap();
    backend
        .set_memory_budget(MemoryBudget::limited(admitted as u64).unwrap())
        .unwrap();
    backend.prepare_row_workspace(plan()).unwrap();
    let scratch = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch);
    assert_eq!(scratch.live_bytes, admitted as u64);
    assert_eq!(scratch.live_allocations, 8 + 2);
    assert_eq!(tracker.owned_bytes(), admitted as u64);
    let before = backend.memory_accounting();
    backend.prepare_row_workspace(plan()).unwrap();
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn cpu_device_positions_equal_host_positions_for_mixed_rows() {
    let mut backend = CpuBackend::new();
    let values = data();
    let width = shape().vectors().elements().unwrap();
    let input = upload_f32(&mut backend, &values);
    let weights = upload_f32(&mut backend, &vec![0.875; shape().head_dim()]);
    let positions = patterns()[2];
    let device = upload_u32(&mut backend, &positions.map(|p| p as u32));
    for rows in 1..=ROWS {
        let mut output = backend
            .allocate(BufferLayout::f32(rows * width).unwrap())
            .unwrap();
        backend
            .head_norm_rope_rows(
                Rows::new(&input, rows, width).unwrap(),
                &weights,
                RowsMut::new(&mut output, rows, width).unwrap(),
                shape(),
                RowPositions::Device {
                    positions: &device,
                    rows: NonZeroUsize::new(rows).unwrap(),
                },
            )
            .unwrap();
        let actual = read_f32(&mut backend, &output, rows * width);
        let expected = single_rows(&mut backend, &values, &positions[..rows]);
        bits_equal(&actual, &expected);
    }
}
