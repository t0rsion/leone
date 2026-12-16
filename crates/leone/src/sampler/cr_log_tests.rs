use super::core_math_test_support::{assert_result, decode_subset, parse_hex};
use super::cr_log::cr_log;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use rug::float::Round;
use rug::{Assign, Float};
use sha2::{Digest, Sha256};
use std::time::Instant;

/// Nonzero binary64 logarithms are normal, so MPFR rounds directly at 53 bits.
fn check_log(x: f64, oracle: &mut Float) {
    oracle.assign(x);
    oracle.ln_round(Round::Nearest);
    let expected = oracle.to_f64_round(Round::Nearest);
    let actual = cr_log(x);
    assert_result(x, actual, expected);
}

fn check_worst_cases(fixture: &str) -> usize {
    let mut oracle = Float::new(53);
    let mut count = 0;
    for line in fixture.lines() {
        let value = line.split('#').next().unwrap().trim();
        if !value.is_empty() {
            check_log(parse_hex(value), &mut oracle);
            count += 1;
        }
    }
    count
}

#[test]
fn core_math_worst_cases() {
    let mut oracle = Float::new(53);
    let values = subset_arguments();
    for value in &values {
        check_log(*value, &mut oracle);
    }
    assert_eq!(values.len(), 19_911);
    eprintln!("CORE-MATH subset checked={}", values.len());
}

fn subset_arguments() -> Vec<f64> {
    let fixture = include_str!("../../tests/fixtures/log-worst-cases-subset.wc");
    decode_subset(fixture)
}

fn assert_subset_selection(fixture: &str) {
    let expected: Vec<_> = fixture
        .lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let value = line.split('#').next().unwrap().trim();
            if value.is_empty() {
                return None;
            }
            let x = parse_hex(value);
            subset_contains(index, x).then_some(x.to_bits())
        })
        .collect();
    let actual: Vec<_> = subset_arguments().into_iter().map(f64::to_bits).collect();
    assert_eq!(
        actual, expected,
        "subset must match the upstream selection rule"
    );
}

fn subset_contains(line_index: usize, x: f64) -> bool {
    let strided = x > 0.0 && x.is_finite() && line_index.is_multiple_of(8);
    let subnormal = x > 0.0 && x < f64::MIN_POSITIVE;
    strided || subnormal || (x - 1.0).abs() <= 1.0 / 256.0
}

#[test]
#[ignore = "full upstream fixture requires LEONE_CORE_MATH_LOG_WC"]
fn full_core_math_worst_cases() {
    let start = Instant::now();
    let path = std::env::var_os("LEONE_CORE_MATH_LOG_WC")
        .expect("set LEONE_CORE_MATH_LOG_WC to the full upstream src/binary64/log/log.wc");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("cannot read LEONE_CORE_MATH_LOG_WC={path:?}: {error}"));
    let actual = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        actual,
        "2d213b6758e257a1dc68dee717af2fc04b2907db19639b80bf196dfbf04ed9fb",
        "LEONE_CORE_MATH_LOG_WC must match CORE-MATH commit dae5dd8c0d5bd2691b45de28c9edbe12f067c3d3"
    );
    let fixture = std::str::from_utf8(&bytes).expect("upstream fixture is UTF-8");
    assert_subset_selection(fixture);
    let count = check_worst_cases(fixture);
    assert_eq!(count, 134_957);
    eprintln!(
        "CORE-MATH full worst cases checked={count}, elapsed={:?}",
        start.elapsed()
    );
}

#[test]
fn special_values_and_rounding_boundaries() {
    let mut oracle = Float::new(53);
    for x in [
        -0.0,
        0.0,
        -1.0,
        -f64::MAX,
        f64::NEG_INFINITY,
        f64::INFINITY,
        1.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MAX,
    ] {
        check_log(x, &mut oracle);
    }
    for bits in [
        0x7ff8_0000_0000_0001,
        0x7ff0_0000_0000_0001,
        0xfff0_0000_0000_0001,
    ] {
        check_log(f64::from_bits(bits), &mut oracle);
    }
    for boundary in [
        0x0010_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3ff6_a09e_667f_3bcd,
        0x6a56_2a88_6136_29b6,
    ] {
        for bits in boundary - 32..=boundary + 32 {
            check_log(f64::from_bits(bits), &mut oracle);
        }
    }
    assert_eq!(cr_log(1.0).to_bits(), 0);
    assert_eq!(cr_log(0.0), f64::NEG_INFINITY);
    assert_eq!(cr_log(-0.0), f64::NEG_INFINITY);
}

#[test]
fn subnormals_powers_and_table_boundaries() {
    let mut oracle = Float::new(53);
    for bits in 1..=100_000 {
        check_log(f64::from_bits(bits), &mut oracle);
    }
    for exponent in -1074_i32..=1023 {
        let x = (Float::with_val(53, 1) << exponent).to_f64();
        for bits in x.to_bits().saturating_sub(1)..=x.to_bits() + 1 {
            check_log(f64::from_bits(bits), &mut oracle);
        }
    }
    for index in 362..=724_u64 {
        let x = index as f64 / 512.0;
        for bits in x.to_bits() - 1..=x.to_bits() + 1 {
            check_log(f64::from_bits(bits), &mut oracle);
        }
    }
}

fn random_log_cases(count: usize, seed: u64) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut oracle = Float::new(53);
    for index in 0..count {
        let x = match index % 3 {
            0 => f64::from_bits(rng.random_range(1..=0x7fef_ffff_ffff_ffff)),
            1 => f64::from_bits(rng.random_range(1..=1.0_f64.to_bits())),
            _ => 1.0 - rng.random::<f64>(),
        };
        check_log(x, &mut oracle);
    }
}

#[test]
fn million_random_positive_arguments() {
    random_log_cases(1_000_000, 0x6372_6c6f_675f_726e);
}

#[test]
#[ignore = "110 million MPFR comparisons; run in release"]
fn extensive_random_arguments() {
    let start = Instant::now();
    let count: usize = (0..100_u64)
        .into_par_iter()
        .map(|batch| {
            random_log_cases(1_100_000, 0x6c6f_675f_726e_0000 + batch);
            1_100_000
        })
        .sum();
    eprintln!("cr_log MPFR checked={count}, elapsed={:?}", start.elapsed());
    assert_eq!(count, 110_000_000);
}
