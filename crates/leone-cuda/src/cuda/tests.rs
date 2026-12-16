use super::*;
use crate::backend::CudaBackend;
use leone::{Backend, MemoryBudget};

fn plan(chunk_tokens: usize, context_tokens: usize, max_matrix_rows: usize) -> leone::PrefillPlan {
    leone::PrefillPlan::new(
        chunk_tokens,
        context_tokens,
        32,
        8,
        128,
        4_096,
        12_288,
        max_matrix_rows,
    )
    .expect("test prefill plan")
}

#[test]
fn prefill_dequant_accepts_wide_indices_and_rejects_grid_overflow() {
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        let wide = QuantizedMatrixShape::new(0x01000001, 256, format).unwrap();
        assert_eq!(prefill_dequant_elements(wide).unwrap(), 0x100000100);
        let last = QuantizedMatrixShape::new(i32::MAX as usize, 256, format).unwrap();
        assert_eq!(prefill_dequant_elements(last).unwrap(), 0x7fffffff00);
        let oversized = QuantizedMatrixShape::new(i32::MAX as usize, 512, format).unwrap();
        assert!(matches!(
            prefill_dequant_elements(oversized),
            Err(Error::TooLarge {
                field: "prefill dequant grid blocks",
                ..
            })
        ));
    }
    let columns = (usize::MAX / 2) / 256 * 256;
    let overflow = QuantizedMatrixShape::new(3, columns, QuantFormat::Q4K).unwrap();
    assert!(matches!(
        prefill_dequant_elements(overflow),
        Err(Error::SizeOverflow {
            field: "prefill dequant elements"
        })
    ));
}

#[test]
fn prefill_capacity_grows_and_retains_larger_requests() {
    let initial = plan(32, 512, 12_288);
    let larger = plan(64, 2_048, 16_384);
    let smaller = plan(16, 256, 8_192);
    let initial_capacity = PrefillCapacity::from_plan(&initial).expect("initial prefill capacity");
    let larger_capacity = initial_capacity
        .grow_for(&larger)
        .expect("matching prefill layout");
    let retained_capacity = larger_capacity
        .grow_for(&smaller)
        .expect("matching prefill layout");

    assert_eq!(retained_capacity, larger_capacity);
    assert_eq!(
        larger_capacity.dimensions,
        prefill_dimensions(&larger).expect("larger dimensions")
    );
    let initial_usage = prefill_usage(&initial_capacity.dimensions).expect("initial usage");
    let retained_usage = prefill_usage(&retained_capacity.dimensions).expect("retained usage");
    assert!(retained_usage.total_bytes > initial_usage.total_bytes);
}

#[test]
fn qwen35_9b_prefill_scratch_uses_prompt_context() {
    // At 131,072 tokens the score and probability scratch stops at
    // PREFILL_ATTENTION_SCORE_BUDGET (a 128-query tile) instead of 1,024 queries.
    for (context_tokens, expected_bytes) in [(2_000, 413_335_552), (131_072, 2_385_510_400)] {
        let plan = leone::PrefillPlan::new(
            context_tokens.min(4_096),
            context_tokens,
            16,
            4,
            256,
            4_096,
            12_288,
            12_288,
        )
        .unwrap();
        let capacity = PrefillCapacity::from_plan(&plan).unwrap();
        let usage = prefill_allocation(&capacity).unwrap().usage;
        assert_eq!(usage.total_bytes, expected_bytes);
    }
}

#[test]
fn prefill_capacity_uses_per_buffer_high_water_marks() {
    let initial = plan(1_024, 1_024, 12_288);
    let asymmetric = plan(16, 131_072, 12_288);
    let initial_dimensions = prefill_dimensions(&initial).expect("initial dimensions");
    let asymmetric_dimensions = prefill_dimensions(&asymmetric).expect("asymmetric dimensions");
    let retained = PrefillCapacity::from_plan(&initial)
        .expect("initial prefill capacity")
        .grow_for(&asymmetric)
        .expect("matching prefill layout");

    assert_eq!(
        retained.dimensions,
        initial_dimensions.high_water(asymmetric_dimensions)
    );
    let independently_maxed_attention =
        checked_product3(32, 1_024, 131_072, "test independently maxed attention")
            .expect("test dimensions");
    assert!(retained.dimensions.attention_elements < independently_maxed_attention);
}

#[test]
fn prefill_capacity_rejects_incompatible_layout() {
    let initial = plan(32, 512, 12_288);
    let changed_heads = leone::PrefillPlan::new(32, 512, 16, 8, 128, 4_096, 12_288, 12_288)
        .expect("test prefill plan");
    assert!(PrefillCapacity::from_plan(&initial)
        .expect("initial prefill capacity")
        .grow_for(&changed_heads)
        .is_err());
}

#[test]
fn prefill_family_dimensions_match_brute_force_high_water() {
    // 1,024 heads move the score-budget tile below the 40-row chunk past 6,553 positions.
    let bound_plan =
        leone::PrefillPlan::new(40, 9_000, 1_024, 8, 2, 64, 96, 80).expect("bounding prefill plan");
    let mut brute_force: Option<PrefillDimensions> = None;
    for context_tokens in 1..=bound_plan.context_tokens() {
        for chunk_tokens in 1..=bound_plan.chunk_tokens().min(context_tokens) {
            let member =
                leone::PrefillPlan::new(chunk_tokens, context_tokens, 1_024, 8, 2, 64, 96, 80)
                    .expect("family prefill plan");
            let dimensions = prefill_dimensions(&member).expect("member dimensions");
            brute_force = Some(match brute_force {
                Some(bound) => bound.high_water(dimensions),
                None => dimensions,
            });
        }
    }
    assert_eq!(
        prefill_family_dimensions(&bound_plan).expect("family dimensions"),
        brute_force.expect("nonempty family")
    );
    assert!(prefill_attention_query_tile(&bound_plan) < bound_plan.chunk_tokens());
}

#[test]
fn prefill_dimensions_report_checked_overflow() {
    let plan = leone::PrefillPlan::new(1, 1, 1, 1, usize::MAX, 1, 1, 1)
        .expect("plan shape checks do not cover compact KV bytes");
    assert!(matches!(
        PrefillCapacity::from_plan(&plan),
        Err(Error::SizeOverflow { .. })
    ));
}

#[test]
fn prefill_growth_retry_only_handles_memory_allocation_errors() {
    assert_eq!(
        prefill_growth_recovery(&Error::Runtime {
            operation: "allocate device memory",
            code: 2,
            message: "out of memory".to_owned(),
        }),
        Some(PrefillGrowthRecovery::RuntimeAllocation)
    );
    assert_eq!(
        prefill_growth_recovery(&Error::Runtime {
            operation: "allocate device memory",
            code: 719,
            message: "launch failure".to_owned(),
        }),
        None
    );
    assert_eq!(
        prefill_growth_recovery(&Error::Memory(MemoryError::BudgetExceeded {
            requested: 8,
            budget: 16,
            owned: 16,
            reserved: 0,
        })),
        Some(PrefillGrowthRecovery::Budget)
    );
    assert_eq!(
        prefill_growth_recovery(&Error::Runtime {
            operation: "synchronize stream",
            code: 719,
            message: "launch failure".to_owned(),
        }),
        None
    );
    assert_eq!(
        prefill_growth_recovery(&Error::SizeOverflow {
            field: "prefill compact KV elements",
        }),
        None
    );
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn budget_recovery_preserves_pending_cuda_allocation_error() {
    let large = plan(64, 4_096, 8);
    let small = plan(4, 128, 4);
    let mut probe = CudaBackend::new(0).expect("create probe backend");
    let target_usage = probe
        .prepare_prefill(large)
        .expect("prepare target workspace");
    let mut backend = CudaBackend::new(0).expect("create test backend");
    let small_usage = backend
        .prepare_prefill(small)
        .expect("prepare initial workspace");
    let budget = MemoryBudget::limited(
        target_usage
            .total_bytes
            .checked_add(64 * 1024)
            .expect("test budget bytes"),
    )
    .expect("test budget");
    backend.set_memory_budget(budget).expect("set test budget");

    let mut pointer = ptr::null_mut();
    // SAFETY: The output pointer is live, and the oversized request has no
    // ownership when CUDA rejects it.
    let code = unsafe { crate::ffi::ie_cuda_malloc(&mut pointer, usize::MAX / 2) };
    assert_eq!(code, 2, "CUDA must report allocation failure");
    assert!(target_usage.total_bytes > small_usage.total_bytes);
    backend
        .prepare_prefill(large)
        .expect("budget recovery allocation");

    // SAFETY: The wrapper reads and clears the current thread's CUDA error.
    let pending_code = unsafe { crate::ffi::ie_cuda_get_last_error() };
    assert_eq!(pending_code, 2);
}
