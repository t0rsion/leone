use super::core_math_test_support::{assert_result, decode_subset, parse_hex};
use super::cr_exp::{
    batch::{exp_batch, LANES},
    cr_exp,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use rug::float::Round;
use rug::{Assign, Float};
use sha2::{Digest, Sha256};
use std::time::Instant;

/// MPFR rounds at 53 bits, then subnormalizes with the exp rounding direction.
/// This avoids double rounding without changing MPFR's thread-local exponent limits.
fn check_exp(x: f64, oracle: &mut Float) {
    check_exp_result(x, cr_exp(x), oracle);
}

fn mpfr_exp(x: f64, oracle: &mut Float) -> f64 {
    oracle.assign(x);
    let direction = oracle.exp_round(Round::Nearest);
    oracle.subnormalize_ieee_round(direction, Round::Nearest);
    oracle.to_f64_round(Round::Nearest)
}

fn check_exp_result(x: f64, actual: f64, oracle: &mut Float) {
    assert_result(x, actual, mpfr_exp(x, oracle));
}

fn check_worst_cases(fixture: &str) -> usize {
    let mut oracle = Float::new(53);
    let mut count = 0;
    for line in fixture.lines() {
        let value = line.split('#').next().unwrap().trim();
        if !value.is_empty() {
            check_exp(parse_hex(value), &mut oracle);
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
        check_exp(*value, &mut oracle);
    }
    assert_eq!(values.len(), 97_530);
    eprintln!("CORE-MATH subset checked={}", values.len());
}

fn subset_arguments() -> Vec<f64> {
    let fixture = include_str!("../../tests/fixtures/exp-worst-cases-subset.wc");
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
    let strided = (-746.0..0.0).contains(&x) && line_index.is_multiple_of(32);
    let subnormal =
        (f64::from_bits(0xc087_4910_d52d_3051)..f64::from_bits(0xc086_232b_dd7a_bcd2)).contains(&x);
    let boundary = x.to_bits().abs_diff(0xc087_4910_d52d_3052) <= 4;
    strided || subnormal || boundary
}

#[test]
#[ignore = "full upstream fixture requires LEONE_CORE_MATH_EXP_WC"]
fn full_core_math_worst_cases() {
    let start = Instant::now();
    let fixture = full_worst_case_fixture();
    assert_subset_selection(&fixture);
    let count = check_worst_cases(&fixture);
    assert_eq!(count, 1_129_432);
    eprintln!(
        "CORE-MATH full worst cases checked={count}, elapsed={:?}",
        start.elapsed()
    );
}

#[test]
fn special_values_and_rounding_boundaries() {
    let mut oracle = Float::new(53);
    for x in [-0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY] {
        check_exp(x, &mut oracle);
    }
    for bits in [
        0x7ff8_0000_0000_0001,
        0x7ff0_0000_0000_0001,
        0xfff0_0000_0000_0001,
    ] {
        let result = cr_exp(f64::from_bits(bits));
        assert!(result.is_nan());
        assert_ne!(result.to_bits() & (1 << 51), 0);
    }
    for boundary in [
        0x4086_2e42_fefa_39ef,
        0xc087_4910_d52d_3051,
        0xc087_4385_446d_71c3,
        0xc086_232b_dd7a_bcd2,
    ] {
        for bits in boundary - 32..=boundary + 32 {
            check_exp(f64::from_bits(bits), &mut oracle);
        }
    }
    assert!(cr_exp(f64::from_bits(0x4086_2e42_fefa_39ef)).is_finite());
    assert_eq!(cr_exp(f64::from_bits(0x4086_2e42_fefa_39f0)), f64::INFINITY);
    assert_eq!(cr_exp(f64::from_bits(0xc087_4910_d52d_3051)).to_bits(), 1);
    assert_eq!(cr_exp(f64::from_bits(0xc087_4910_d52d_3052)).to_bits(), 0);
}

#[test]
fn subnormal_sweep_and_arguments_near_zero() {
    let mut oracle = Float::new(53);
    let low = f64::from_bits(0xc087_4910_d52d_3051);
    let high = f64::from_bits(0xc086_232b_dd7a_bcd2);
    for i in 0..=100_000 {
        check_exp(low + (high - low) * (f64::from(i) / 100_000.0), &mut oracle);
    }
    for k in 0..=1074_i32 {
        let x = (Float::with_val(53, 1) >> k).to_f64();
        check_exp(x, &mut oracle);
        check_exp(-x, &mut oracle);
    }
}

fn random_exp_cases(count: usize, seed: u64, low: f64, high: f64) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut oracle = Float::new(53);
    for _ in 0..count {
        check_exp(rng.random_range(low..=high), &mut oracle);
    }
}

#[test]
fn million_random_negative_arguments() {
    random_exp_cases(1_000_000, 0x6372_6578_705f_726e, -1000.0, 0.0);
}

#[test]
#[ignore = "110 million MPFR comparisons; run in release"]
fn extensive_random_arguments() {
    let start = Instant::now();
    let count: usize = (0..100_u64)
        .into_par_iter()
        .map(|batch| {
            random_exp_cases(1_000_000, 0x6578_705f_726e_0000 + batch, -1000.0, 0.0);
            random_exp_cases(100_000, 0x6578_705f_726e_1000 + batch, -745.2, 709.8);
            1_100_000
        })
        .sum();
    eprintln!("cr_exp MPFR checked={count}, elapsed={:?}", start.elapsed());
    assert_eq!(count, 110_000_000);
}

fn full_worst_case_fixture() -> String {
    let path = std::env::var_os("LEONE_CORE_MATH_EXP_WC")
        .expect("set LEONE_CORE_MATH_EXP_WC to the full upstream src/binary64/exp/exp.wc");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("cannot read LEONE_CORE_MATH_EXP_WC={path:?}: {error}"));
    let actual = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        actual,
        "3f1622b3ed80806bfdffd406a9f479dba4f0e03af7358036c1929acfe04b86da",
        "LEONE_CORE_MATH_EXP_WC must match CORE-MATH commit dae5dd8c0d5bd2691b45de28c9edbe12f067c3d3"
    );
    String::from_utf8(bytes).expect("upstream fixture is UTF-8")
}

fn check_worst_case_lanes(x: f64, oracle: &mut Float) -> usize {
    let expected = mpfr_exp(x, oracle);
    for lane in 0..LANES {
        let mut values = std::array::from_fn(|index| -(index as f64 + 1.0));
        values[lane] = x;
        assert_result(x, exp_batch(values)[lane], expected);
    }
    LANES
}

#[test]
#[ignore = "full upstream batch fixture requires LEONE_CORE_MATH_EXP_WC; run in release"]
fn batch_full_core_math_worst_cases() {
    let fixture = full_worst_case_fixture();
    let count: usize = fixture
        .par_lines()
        .map(|line| line.split('#').next().unwrap().trim())
        .filter(|value| !value.is_empty())
        .map_init(
            || Float::new(53),
            |oracle, value| check_worst_case_lanes(parse_hex(value), oracle),
        )
        .sum();
    eprintln!(
        "exp_batch CORE-MATH MPFR arguments={} lanes={LANES} checked={count}",
        count / LANES
    );
}

fn random_batch_exp_cases(count: usize, seed: u64, low: f64, high: f64) -> usize {
    assert!(count.is_multiple_of(LANES));
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut oracle = Float::new(53);
    let mut checked = 0;
    for _ in 0..count / LANES {
        let values = std::array::from_fn(|_| rng.random_range(low..=high));
        for (x, actual) in values.into_iter().zip(exp_batch(values)) {
            check_exp_result(x, actual, &mut oracle);
            checked += 1;
        }
    }
    checked
}

#[test]
#[ignore = "110 million batch MPFR comparisons; run in release"]
fn batch_extensive_random_arguments() {
    let count: usize = (0..100_u64)
        .into_par_iter()
        .map(|batch| {
            random_batch_exp_cases(
                1_000_000,
                0x6578_705f_6261_0000 + batch,
                -700.0,
                -f64::EPSILON,
            ) + random_batch_exp_cases(100_000, 0x6578_705f_6261_1000 + batch, -1000.0, 0.0)
        })
        .sum();
    assert_eq!(count, 110_000_000);
    eprintln!(
        "exp_batch random MPFR checked={count} fast_range=[-700,-EPSILON] full_range=[-1000,0]"
    );
}
