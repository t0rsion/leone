use super::exact_sum::ExactSum;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rug::{Float, Integer};

/// Integer units are 2^-1074; the conversion to Float is exact before binary64 rounding.
fn oracle_sum(values: &[f64]) -> f64 {
    let mut total = Integer::new();
    for value in values {
        let mut scaled = Float::with_val(2200, *value);
        scaled <<= 1074;
        total += scaled.to_integer().unwrap();
    }
    let mut exact = Float::with_val(total.significant_bits().max(1), &total);
    exact >>= 1074;
    exact.to_f64()
}

fn accumulate(values: &[f64]) -> ExactSum {
    let mut total = ExactSum::new();
    for value in values {
        total.add(*value);
    }
    total
}

fn check_orders(values: &mut [f64], rng: &mut SmallRng) {
    let expected = oracle_sum(values).to_bits();
    for _ in 0..4 {
        values.shuffle(rng);
        assert_eq!(accumulate(values).round().to_bits(), expected);
        let mut parts: Vec<_> = random_parts(values, rng);
        parts.shuffle(rng);
        let mut merged = ExactSum::new();
        for part in parts {
            merged.merge(&part);
        }
        assert_eq!(merged.round().to_bits(), expected);
    }
}

fn random_parts(values: &[f64], rng: &mut SmallRng) -> Vec<ExactSum> {
    let mut remaining = values;
    let mut parts = Vec::new();
    while !remaining.is_empty() {
        let split = rng.random_range(1..=remaining.len());
        parts.push(accumulate(&remaining[..split]));
        remaining = &remaining[split..];
    }
    parts
}

#[test]
fn random_vectors_and_merges_across_all_exponents() {
    let mut rng = SmallRng::seed_from_u64(0x6578_6163_745f_7375);
    for _ in 0..2000 {
        let len = rng.random_range(0..=256);
        let mut values: Vec<_> = (0..len)
            .map(|_| f64::from_bits(rng.random_range(0..=f64::MAX.to_bits())))
            .collect();
        check_orders(&mut values, &mut rng);
    }
}

#[test]
fn subnormals_equal_values_and_overflow() {
    let mut rng = SmallRng::seed_from_u64(0x6571_7561_6c5f_7375);
    for value in [
        0.0,
        -0.0,
        f64::from_bits(1),
        f64::from_bits((1 << 52) - 1),
        f64::MIN_POSITIVE,
        0.1,
        1.0,
        f64::MAX,
    ] {
        let mut values = vec![value; 4097];
        check_orders(&mut values, &mut rng);
    }
    assert_eq!(accumulate(&[f64::MAX, f64::MAX]).round(), f64::INFINITY);
}

#[test]
fn halfway_ties_sticky_bits_and_power_crossings() {
    let mut rng = SmallRng::seed_from_u64(0x7469_6573_5f73_756d);
    for exponent in 2..=2046_u64 {
        let power = f64::from_bits(exponent << 52);
        let half_ulp = (Float::with_val(53, power) >> 53_i32).to_f64();
        for low in [power.to_bits() - 1, power.to_bits(), power.to_bits() + 1] {
            let mut values = [f64::from_bits(low), half_ulp];
            check_orders(&mut values, &mut rng);
            let mut sticky = [values[0], values[1], f64::from_bits(1)];
            check_orders(&mut sticky, &mut rng);
        }
    }
    let half_ulp = f64::from_bits(1993 << 52);
    assert_eq!(accumulate(&[f64::MAX, half_ulp]).round(), f64::INFINITY);
    assert_eq!(
        accumulate(&[f64::MAX, half_ulp.next_down()]).round(),
        f64::MAX
    );
}

#[test]
fn merging_doubled_sums_has_headroom_for_two_to_32_addends() {
    let mut sum = accumulate(&[f64::MAX]);
    for _ in 0..32 {
        let copy = sum.clone();
        sum.merge(&copy);
    }
    assert_eq!(sum.round(), f64::INFINITY);
    let mut tiny = accumulate(&[f64::from_bits(1)]);
    for _ in 0..32 {
        tiny.merge(&tiny.clone());
    }
    assert_eq!(tiny.round().to_bits(), 1 << 32);
}

#[test]
fn each_prefix_rounds_the_exact_sum() {
    let mut sum = ExactSum::new();
    let mut values = vec![1.0];
    values.extend([f64::EPSILON / 2.0; 100]);
    for (index, value) in values.iter().enumerate() {
        sum.add(*value);
        assert_eq!(
            sum.round().to_bits(),
            oracle_sum(&values[..=index]).to_bits()
        );
    }
}
