//! Deterministic CPU transcendental functions, independent of the host libm.
//!
//! Binary64 exp and log use the pure-Rust CORE-MATH ports. Sine and cosine use
//! libm 0.2.16 with `force-soft-floats`, which disables architecture overrides
//! and intrinsics even when Cargo feature unification enables `arch`.
//! Arithmetic assumes round-to-nearest, ties-to-even, and gradual underflow.
//! Floating-point exception flags and NaN payloads are outside the contract.

use crate::sampler::{cr_exp::cr_exp, cr_log::cr_log};

/// Returns the correctly rounded binary32 exponential.
///
/// Exhaustive MPFR comparison over every binary32 input proves correct rounding:
/// `receipts/v0.5-experiments/cpu-libm/exhaustive-receipt.json`.
/// Both zeros map to one; negative infinity maps to positive zero; positive
/// infinity maps to itself. NaNs remain NaNs.
pub(crate) fn exp(x: f32) -> f32 {
    cr_exp(f64::from(x)) as f32
}

/// Returns the correctly rounded binary64 exponential.
pub(crate) fn exp64(x: f64) -> f64 {
    cr_exp(x)
}

/// Returns a deterministic binary32 logarithm of `1 + x`.
///
/// The result differs from correct rounding by at most one binary32 ulp.
/// Signed zeros and positive infinity are preserved. Minus one maps to negative
/// infinity; smaller arguments and NaNs map to NaN.
///
/// For `|x| <= 2^-25`, the remainder satisfies
/// `|log(1+x) - x| <= x² / (2(1-|x|))`, less than half the distance to the
/// adjacent binary32 number toward the exact result. Subnormals also round to x.
/// Otherwise, TwoSum forms `1 + x = high + low` exactly in binary64.
/// For positive high, `r = low/high` has `|r| <= 2^-53`; replacing log1p(r)
/// with r costs less than `2^-106`. Division and addition round in binary64.
/// Near one, high is exact and low is zero; otherwise log(high) stays away
/// from zero. Narrowing therefore differs from correct rounding by at most
/// one binary32 ulp, as checked exhaustively in the receipt above.
pub(crate) fn ln_1p(x: f32) -> f32 {
    if x.abs() <= f32::from_bits(0x3300_0000) {
        // |log(1+x)-x| <= x²/(2(1-|x|)) < half an ulp for |x| <= 2^-25.
        return x;
    }
    if !x.is_finite() {
        return if x < 0.0 { f32::NAN } else { x + x };
    }
    let x = f64::from(x);
    let high = 1.0 + x;
    if high <= 0.0 {
        return cr_log(high) as f32;
    }
    let recovered = high - 1.0;
    let low = (1.0 - (high - recovered)) + (x - recovered);
    // TwoSum is exact. |low/high| <= 2^-53; omitting higher log1p terms
    // costs less than 2^-106. Near zero, high is exact and low is zero.
    (cr_log(high) + low / high) as f32
}

/// Returns a deterministic RoPE power for a finite positive base and |power| <= 1.
///
/// The binary64 evaluation has relative error below 2^-44 before narrowing.
/// The binary32 result differs from correct rounding by at most one ulp.
pub(crate) fn rope_pow(base: f32, power: f32) -> f32 {
    rope_pow64(base, f64::from(power)) as f32
}

/// Returns a deterministic binary64 RoPE power.
///
/// The base is finite, positive binary32; |power| <= 1. Thus |log(base)| < 104.
/// Logarithm rounding contributes at most 2^-47 absolute error; multiplication
/// contributes at most another 2^-47. Exponentiation gives relative error
/// below 2^-44, including binary64 rounding. Narrowing to binary32 adds at most
/// one ulp from correct rounding, including gradual underflow.
/// Results are normal binary64 values. This is not a general powf replacement.
pub(crate) fn rope_pow64(base: f32, power: f64) -> f64 {
    debug_assert!(base.is_finite() && base > 0.0);
    debug_assert!(power.is_finite() && power.abs() <= 1.0);
    cr_exp(power * cr_log(f64::from(base)))
}

/// Returns deterministic, host-libm-independent binary32 sine and cosine.
///
/// Each component is within 1 binary32 ulp of correct rounding, checked over
/// every input by `receipts/v0.5-experiments/cpu-libm/exhaustive-receipt.json`.
/// Arguments are radians. Sine preserves signed zero; cosine maps both zeros
/// to one. Subnormal sine inputs round to themselves and cosine to one.
/// Infinities and NaNs produce NaNs in both components.
pub(crate) fn sin_cos(x: f32) -> (f32, f32) {
    (libm::sinf(x), libm::cosf(x))
}

/// Returns deterministic, host-libm-independent binary64 sine and cosine.
///
/// MPFR samples over the RoPE range `[0, 262144]` at quarter-radian intervals
/// and random full-range inputs measured at most 1 binary64 ulp per component.
/// This is a sampled bound, recorded in the exhaustive receipt above.
/// Arguments are radians. Signed zeros, subnormals, infinities, and NaNs follow
/// the binary32 contract above. Correct rounding is not claimed.
pub(crate) fn sin_cos64(x: f64) -> (f64, f64) {
    (libm::sin(x), libm::cos(x))
}

#[cfg(test)]
mod tests;
