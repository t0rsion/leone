//! Randomized CPU oracle for correctable speculation.
//!
//! Each case draws a target and a draft distribution over 2 to 16 tokens. The
//! accepted mass `min(target, draft)` plus the rejection mass times
//! `correction_residual` must reconstruct the target within `TOLERANCE`.
//! Even cases must accept and odd cases must reject at a fixed verdict.

use leone::{correction_residual, select_draft, verify, Distribution, SamplerRng, Verdict};

const CASES: u64 = 10_000_000;
const SEED: u64 = 0x6c65_6f6e_655f_7638;
const TOLERANCE: f64 = 2e-12;
const MINIMUM_DISTRIBUTIONAL_ACCEPTANCE_RATIO: f64 = 1.20;

#[derive(Default)]
struct Totals {
    reconstruction_mismatches: u64,
    verdict_mismatches: u64,
    maximum_absolute_error: f64,
    distributional_acceptance_sum: f64,
    point_acceptance_sum: f64,
}

struct FixedVerdicts {
    accept_target: Distribution,
    accept_draft: Distribution,
    reject_target: Distribution,
    reject_draft: Distribution,
}

impl FixedVerdicts {
    fn new() -> Self {
        Self {
            accept_target: Distribution::from_probabilities(vec![0.75, 0.25]).unwrap(),
            accept_draft: Distribution::from_probabilities(vec![0.5, 0.5]).unwrap(),
            reject_target: Distribution::from_probabilities(vec![0.0, 1.0]).unwrap(),
            reject_draft: Distribution::from_probabilities(vec![1.0, 0.0]).unwrap(),
        }
    }

    fn mismatch(&self, case: u64) -> bool {
        let (target, draft, expected) = if case & 1 == 0 {
            (&self.accept_target, &self.accept_draft, Verdict::Accept)
        } else {
            (
                &self.reject_target,
                &self.reject_draft,
                Verdict::Reject { token: 1 },
            )
        };
        verify(target, draft, 0, SamplerRng::new(SEED ^ case), case).unwrap() != expected
    }
}

/// SplitMix64 stream that draws vocabulary sizes and unnormalized weights.
struct OracleRandom(u64);

impl OracleRandom {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn index(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// Draws `values` weights; one in eight is zero, and an all-zero draw sets the first to 1.
    fn weights(&mut self, values: usize) -> Vec<f64> {
        let mut weights = Vec::with_capacity(values);
        for _ in 0..values {
            let bits = self.next();
            let value = if bits & 7 == 0 {
                0.0
            } else {
                ((bits >> 11) + 1) as f64
            };
            weights.push(value);
        }
        if weights.iter().all(|value| *value == 0.0) {
            weights[0] = 1.0;
        }
        weights
    }
}

fn reconstruction_error(target: &Distribution, draft: &Distribution) -> f64 {
    let residual = correction_residual(target, draft).unwrap();
    let rejection_mass = 1.0 - overlap(target, draft);
    let mut maximum_absolute_error = 0.0_f64;
    for index in 0..target.probabilities().len() {
        let reconstructed = target.probabilities()[index].min(draft.probabilities()[index])
            + rejection_mass * residual.probabilities()[index];
        maximum_absolute_error =
            maximum_absolute_error.max((reconstructed - target.probabilities()[index]).abs());
    }
    maximum_absolute_error
}

fn overlap(target: &Distribution, draft: &Distribution) -> f64 {
    target
        .probabilities()
        .iter()
        .zip(draft.probabilities())
        .map(|(target, draft)| target.min(*draft))
        .sum()
}

fn run_oracle() -> Totals {
    let mut random = OracleRandom(SEED);
    let verdicts = FixedVerdicts::new();
    let mut totals = Totals::default();
    for case in 0..CASES {
        let vocab = 2 + random.index(15);
        let target = Distribution::from_probabilities(random.weights(vocab)).unwrap();
        let draft = Distribution::from_probabilities(random.weights(vocab)).unwrap();
        let error = reconstruction_error(&target, &draft);
        let drafted = select_draft(&draft, SamplerRng::new(SEED ^ case), case).unwrap() as usize;
        totals.maximum_absolute_error = totals.maximum_absolute_error.max(error);
        totals.reconstruction_mismatches += u64::from(error > TOLERANCE);
        totals.distributional_acceptance_sum += overlap(&target, &draft);
        totals.point_acceptance_sum += target.probabilities()[drafted];
        totals.verdict_mismatches += u64::from(verdicts.mismatch(case));
    }
    totals
}

#[test]
fn correction_residual_reconstructs_the_target_over_ten_million_random_cases() {
    let totals = run_oracle();
    println!(
        "cases={CASES} reconstruction_mismatches={} verdict_mismatches={} maximum_absolute_error={:e} distributional_acceptance_sum={} point_acceptance_sum={}",
        totals.reconstruction_mismatches,
        totals.verdict_mismatches,
        totals.maximum_absolute_error,
        totals.distributional_acceptance_sum,
        totals.point_acceptance_sum,
    );
    assert_eq!(totals.reconstruction_mismatches, 0);
    assert_eq!(totals.verdict_mismatches, 0);
    assert!(totals.point_acceptance_sum > 0.0);
    let ratio = totals.distributional_acceptance_sum / totals.point_acceptance_sum;
    assert!(
        ratio >= MINIMUM_DISTRIBUTIONAL_ACCEPTANCE_RATIO,
        "distributional acceptance ratio {ratio} is below {MINIMUM_DISTRIBUTIONAL_ACCEPTANCE_RATIO}"
    );
}
