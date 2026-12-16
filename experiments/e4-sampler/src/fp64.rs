use crate::{cases::Case, reference};
use serde_json::{json, Value};

#[derive(Default)]
pub struct Counts {
    cases: u64,
    ok_pairs: u64,
    err_pairs: u64,
    error_mismatches: u64,
    length_mismatches: u64,
    nonfinite_mismatches: u64,
    kept_set_mismatches: u64,
    tolerance_mismatches: u64,
    max_absolute_probability_difference: f64,
}

impl Counts {
    pub fn compare(&mut self, logits: &[f32], case: &Case) {
        self.cases += 1;
        match (
            leone::distribution(logits, &case.fast()),
            reference::oracle_distribution(logits, &case.reference()),
        ) {
            (Ok(fast), Ok(oracle)) => self.probabilities(fast.probabilities(), &oracle),
            (Err(fast), Err(oracle)) => {
                self.err_pairs += 1;
                self.error_mismatches += u64::from(format!("{fast:?}") != format!("{oracle:?}"));
            }
            _ => self.error_mismatches += 1,
        }
    }

    fn probabilities(&mut self, fast: &[f64], oracle: &[f64]) {
        self.ok_pairs += 1;
        if fast.len() != oracle.len() {
            self.length_mismatches += 1;
            return;
        }
        if fast.iter().chain(oracle).any(|value| !value.is_finite()) {
            self.nonfinite_mismatches += 1;
            return;
        }
        let worst = fast
            .iter()
            .zip(oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let same_set = fast
            .iter()
            .zip(oracle)
            .all(|(a, b)| (*a > 0.0) == (*b > 0.0));
        self.max_absolute_probability_difference =
            self.max_absolute_probability_difference.max(worst);
        self.kept_set_mismatches += u64::from(!same_set);
        self.tolerance_mismatches += u64::from(worst > reference::FP64_TOLERANCE);
    }

    pub fn merge(mut self, other: Self) -> Self {
        self.cases += other.cases;
        self.ok_pairs += other.ok_pairs;
        self.err_pairs += other.err_pairs;
        self.error_mismatches += other.error_mismatches;
        self.length_mismatches += other.length_mismatches;
        self.nonfinite_mismatches += other.nonfinite_mismatches;
        self.kept_set_mismatches += other.kept_set_mismatches;
        self.tolerance_mismatches += other.tolerance_mismatches;
        self.max_absolute_probability_difference = self
            .max_absolute_probability_difference
            .max(other.max_absolute_probability_difference);
        self
    }

    pub fn pass(&self) -> bool {
        self.error_mismatches
            + self.length_mismatches
            + self.nonfinite_mismatches
            + self.tolerance_mismatches
            + self.kept_set_mismatches
            == 0
    }

    pub fn json(&self) -> Value {
        json!({
            "cases_compared": self.cases, "ok_pairs": self.ok_pairs, "err_pairs": self.err_pairs,
            "error_mismatches": self.error_mismatches,
            "length_mismatches": self.length_mismatches,
            "nonfinite_mismatches": self.nonfinite_mismatches,
            "max_absolute_probability_difference": self.max_absolute_probability_difference,
            "absolute_probability_tolerance": reference::FP64_TOLERANCE,
            "tolerance_mismatches": self.tolerance_mismatches,
            "kept_sets_agree": self.kept_set_mismatches + self.length_mismatches
                + self.nonfinite_mismatches == 0,
            "kept_set_mismatches": self.kept_set_mismatches, "pass": self.pass(),
            "scope": "captured gate cases",
            "ordering": "comparison sort equivalent to extracted oracle_selection_order; FP64 arithmetic unchanged"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_lengths_fail_in_both_directions() {
        let mut counts = Counts::default();
        counts.probabilities(&[1.0], &[1.0, 0.5]);
        counts.probabilities(&[1.0, 0.5], &[1.0]);
        let merged = Counts::default().merge(counts);
        assert_eq!(merged.length_mismatches, 2);
        assert!(!merged.pass());
        assert_eq!(merged.json()["kept_sets_agree"], false);
    }

    #[test]
    fn nonfinite_probabilities_fail_in_both_inputs() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut counts = Counts::default();
            counts.probabilities(&[1.0, value], &[1.0, 0.0]);
            counts.probabilities(&[1.0, 0.0], &[1.0, value]);
            let merged = Counts::default().merge(counts);
            assert_eq!(merged.nonfinite_mismatches, 2);
            assert!(!merged.pass());
            assert_eq!(merged.json()["kept_sets_agree"], false);
        }
    }

    #[test]
    fn probability_tolerance_and_support_are_separate() {
        let mut counts = Counts::default();
        counts.probabilities(&[1.0, 0.0], &[1.0, f64::MIN_POSITIVE]);
        assert_eq!(counts.tolerance_mismatches, 0);
        assert_eq!(counts.kept_set_mismatches, 1);
        assert!(!counts.pass());
        counts.probabilities(&[1.0, 0.0], &[0.5, 0.5]);
        assert_eq!(counts.tolerance_mismatches, 1);
    }
}
