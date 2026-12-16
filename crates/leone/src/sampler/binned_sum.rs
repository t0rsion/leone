//! Exact nonnegative sums for batches of at most 2^32 binary64 values.

use super::exact_sum::ExactSum;

pub(super) struct BinnedSum {
    // At most 2^32 significands of fewer than 2^53 units sum below 2^85.
    // Folding shifts by at most 31 bits, so every add_bin input stays below 2^116.
    bins: [u128; 2048],
}

impl BinnedSum {
    pub(super) fn new() -> Self {
        Self { bins: [0; 2048] }
    }

    /// Adds one finite nonnegative value. A batch contains at most 2^32 terms.
    #[inline]
    pub(super) fn add(&mut self, value: f64) {
        debug_assert!(value.is_finite() && value >= 0.0);
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        self.bins[exponent] += u128::from(significand);
    }

    pub(super) fn exact(&self) -> ExactSum {
        let mut total = ExactSum::new();
        for (exponent, value) in self.bins.iter().copied().enumerate() {
            let shift = exponent.saturating_sub(1);
            total.add_bin(shift / 32, value << (shift % 32));
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    fn compare(values: impl Iterator<Item = f64>) {
        let mut bins = BinnedSum::new();
        let mut exact = ExactSum::new();
        for value in values {
            bins.add(value);
            exact.add(value);
        }
        assert_eq!(bins.exact(), exact);
    }

    #[test]
    fn random_exponents_match_exact_sum() {
        let mut rng = SmallRng::seed_from_u64(0x6269_6e6e_6564);
        for _ in 0..1000 {
            compare((0..1024).map(|_| f64::from_bits(rng.random_range(0..=f64::MAX.to_bits()))));
        }
    }

    #[test]
    fn adversarial_exponents_and_subnormals_match_exact_sum() {
        for exponent in 0..2047_u64 {
            let bits = exponent << 52;
            compare((0..4097).map(|index| f64::from_bits(bits | ((index % 2) * ((1 << 52) - 1)))));
        }
        compare([0.0, -0.0, f64::from_bits(1), f64::MIN_POSITIVE].into_iter());
        compare(
            (0..2047)
                .rev()
                .map(|exponent| f64::from_bits(exponent << 52)),
        );
    }

    #[test]
    fn two_to_32_terms_fit_every_bin() {
        for exponent in 0..2047_u64 {
            let value = f64::from_bits((exponent << 52) | ((1 << 52) - 1));
            let mut bins = BinnedSum::new();
            bins.add(value);
            let mut exact = ExactSum::new();
            exact.add(value);
            for _ in 0..32 {
                for bin in &mut bins.bins {
                    *bin *= 2;
                }
                exact.merge(&exact.clone());
            }
            assert_eq!(bins.exact(), exact);
        }
    }

    #[test]
    fn neighboring_exponents_cross_limb_boundaries_exactly() {
        for lower_exponent in [31_u64, 32, 63, 64, 1023, 1024, 2045] {
            compare((lower_exponent..=lower_exponent + 1).flat_map(|exponent| {
                let bits = exponent << 52;
                [f64::from_bits(bits), f64::from_bits(bits | ((1 << 52) - 1))]
            }));
        }
        compare(
            [1, (1 << 52) - 1, 1 << 52, (1 << 53) - 1]
                .into_iter()
                .map(f64::from_bits),
        );
    }
}
