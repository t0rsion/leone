//! Exact nonnegative binary64 sums with one final ties-to-even rounding.

const LIMBS: usize = 34;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExactSum {
    // sum = 2^-1074 * sum(limbs[i] * 2^(64*i)); every carry is exact.
    // 2176 bits hold at least 2^32 finite binary64 addends without overflow.
    limbs: [u64; LIMBS],
    top: usize,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self::new()
    }
}

impl ExactSum {
    pub(super) fn new() -> Self {
        Self {
            limbs: [0; LIMBS],
            top: 0,
        }
    }

    #[inline]
    pub(super) fn add(&mut self, value: f64) {
        debug_assert!(value.is_finite() && value >= 0.0);
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let shift = exponent.saturating_sub(1);
        let index = shift / 64;
        let wide = u128::from(significand) << (shift % 64);
        self.add_limb(index, wide as u64);
        self.add_limb(index + 1, (wide >> 64) as u64);
    }

    #[inline]
    fn add_limb(&mut self, mut index: usize, mut value: u64) {
        while value != 0 {
            let (sum, carry) = self.limbs[index].overflowing_add(value);
            self.limbs[index] = sum;
            self.top = self.top.max(index);
            value = u64::from(carry);
            index += 1;
        }
    }

    pub(super) fn add_bin(&mut self, index: usize, value: u128) {
        let limb = index / 2;
        if index.is_multiple_of(2) {
            self.add_limb(limb, value as u64);
            self.add_limb(limb + 1, (value >> 64) as u64);
        } else {
            self.add_limb(limb, (value as u64) << 32);
            self.add_limb(limb + 1, (value >> 32) as u64);
            self.add_limb(limb + 2, (value >> 96) as u64);
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for index in 0..=other.top {
            self.add_limb(index, other.limbs[index]);
        }
    }

    /// Rounds the exact sum to binary64, with ties to even and overflow to infinity.
    #[inline]
    pub(super) fn round(&self) -> f64 {
        let high = self.top * 64 + (64 - self.limbs[self.top].leading_zeros() as usize);
        if high <= 52 {
            return f64::from_bits(self.limbs[0]);
        }
        let shift = high - 53;
        let mut significand = self.window(shift);
        if shift != 0 && self.round_up(shift, significand) {
            significand += 1;
        }
        let bits = ((high - 53) as u64 * (1 << 52)) + significand;
        f64::from_bits(bits.min(f64::INFINITY.to_bits()))
    }

    #[inline]
    fn window(&self, shift: usize) -> u64 {
        let index = shift / 64;
        let offset = shift % 64;
        let low = self.limbs[index] >> offset;
        if offset == 0 || index == self.top {
            low
        } else {
            low | (self.limbs[index + 1] << (64 - offset))
        }
    }

    #[inline]
    fn round_up(&self, shift: usize, significand: u64) -> bool {
        let round_bit = shift - 1;
        let index = round_bit / 64;
        let mask = 1_u64 << (round_bit % 64);
        if self.limbs[index] & mask == 0 {
            return false;
        }
        let sticky = self.limbs[index] & (mask - 1) != 0
            || self.limbs[..index].iter().any(|limb| *limb != 0);
        sticky || significand & 1 != 0
    }
}

impl std::iter::Sum<f64> for ExactSum {
    fn sum<I: Iterator<Item = f64>>(values: I) -> Self {
        let mut sum = Self::new();
        for value in values {
            sum.add(value);
        }
        sum
    }
}
