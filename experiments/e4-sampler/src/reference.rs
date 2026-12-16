#![allow(dead_code)]
include!(concat!(env!("OUT_DIR"), "/reference_sampler.rs"));

// The numeric comparison treats signed zeros as ties, as the extracted selection does.
fn oracle_order(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<_> = (0..logits.len())
        .filter(|index| logits[*index].is_finite())
        .collect();
    order.sort_by(|left, right| {
        logits[*right]
            .partial_cmp(&logits[*left])
            .unwrap()
            .then_with(|| left.cmp(right))
    });
    order
}

#[cfg(test)]
mod extraction_tests {
    use super::*;
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    #[test]
    fn comparison_order_matches_extracted_selection() {
        let mut rng = SmallRng::seed_from_u64(0x6f72_6163_6c65);
        for length in 1..256 {
            let mut logits: Vec<_> = (0..length).map(|_| f32::from_bits(rng.random())).collect();
            logits.extend([
                0.0,
                -0.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                1.0,
            ]);
            assert_eq!(oracle_order(&logits), oracle_selection_order(&logits));
        }
    }
}
