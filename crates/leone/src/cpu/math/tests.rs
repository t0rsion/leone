use super::{exp, exp64, ln_1p, rope_pow, rope_pow64, sin_cos, sin_cos64};
use rug::float::Round;
use rug::ops::PowAssignRound;
use rug::{Assign, Float};
use serde_json::{json, Value};
use std::time::Instant;

const F32_SPACE: u64 = 1 << 32;
const MAX_MISMATCHES: usize = 8;
const DENSE64_STEPS: u64 = 1_048_576;
const RANDOM64_SAMPLES: u64 = 1_048_576;

#[derive(Clone)]
struct FunctionStats {
    name: &'static str,
    tested: u64,
    mismatches: u64,
    special_mismatches: u64,
    max_ulp: u64,
    first_mismatches: Vec<Value>,
}

impl FunctionStats {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            tested: 0,
            mismatches: 0,
            special_mismatches: 0,
            max_ulp: 0,
            first_mismatches: Vec::new(),
        }
    }

    fn value(&self) -> Value {
        json!({
            "function": self.name,
            "tested": self.tested,
            "mismatches": self.mismatches,
            "special_mismatches": self.special_mismatches,
            "max_ulp": self.max_ulp,
            "first_mismatches": self.first_mismatches,
        })
    }
}

fn mpfr_exp(input: f32, oracle: &mut Float) -> f32 {
    if input.is_nan() {
        return f32::NAN;
    }
    oracle.assign(input);
    let direction = oracle.exp_round(Round::Nearest);
    oracle.subnormalize_ieee_round(direction, Round::Nearest);
    oracle.to_f32_round(Round::Nearest)
}

fn mpfr_ln_1p(input: f32, oracle: &mut Float) -> f32 {
    if input.is_nan() {
        return f32::NAN;
    }
    oracle.set_prec(24);
    oracle.assign(input);
    let direction = oracle.ln_1p_round(Round::Nearest);
    oracle.subnormalize_ieee_round(direction, Round::Nearest);
    oracle.to_f32_round(Round::Nearest)
}

fn mpfr_sin_cos(input: f32, sine: &mut Float, cosine: &mut Float) -> (f32, f32) {
    if !input.is_finite() {
        return (f32::NAN, f32::NAN);
    }
    sine.set_prec(24);
    cosine.set_prec(24);
    sine.assign(input);
    let (sine_direction, cosine_direction) = sine.sin_cos_round(cosine, Round::Nearest);
    sine.subnormalize_ieee_round(sine_direction, Round::Nearest);
    cosine.subnormalize_ieee_round(cosine_direction, Round::Nearest);
    (
        sine.to_f32_round(Round::Nearest),
        cosine.to_f32_round(Round::Nearest),
    )
}

fn mpfr_sin_cos64(input: f64, sine: &mut Float, cosine: &mut Float) -> (f64, f64) {
    if !input.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    sine.set_prec(53);
    cosine.set_prec(53);
    sine.assign(input);
    let (sine_direction, cosine_direction) = sine.sin_cos_round(cosine, Round::Nearest);
    sine.subnormalize_ieee_round(sine_direction, Round::Nearest);
    cosine.subnormalize_ieee_round(cosine_direction, Round::Nearest);
    (
        sine.to_f64_round(Round::Nearest),
        cosine.to_f64_round(Round::Nearest),
    )
}

fn ordered_bits(bits: u32) -> u32 {
    if bits & (1 << 31) != 0 {
        !bits
    } else {
        bits | (1 << 31)
    }
}

fn ulp_distance(actual: f32, expected: f32) -> u64 {
    u64::from(ordered_bits(actual.to_bits()).abs_diff(ordered_bits(expected.to_bits())))
}

fn mismatch(stats: &mut FunctionStats, input_bits: u32, actual: f32, expected: f32, ulp: u64) {
    stats.mismatches += 1;
    if stats.first_mismatches.len() < MAX_MISMATCHES {
        stats.first_mismatches.push(json!({
            "input_bits": format!("{input_bits:08x}"),
            "actual_bits": format!("{:08x}", actual.to_bits()),
            "expected_bits": format!("{:08x}", expected.to_bits()),
            "ulp": ulp,
        }));
    }
}

fn record_special(stats: &mut FunctionStats, input_bits: u32, actual: f32, expected: f32) -> bool {
    if expected.is_nan() || actual.is_nan() {
        if expected.is_nan() != actual.is_nan() {
            stats.special_mismatches += 1;
            mismatch(stats, input_bits, actual, expected, u64::MAX);
        }
        return true;
    }
    if expected.is_infinite() || actual.is_infinite() {
        if actual.to_bits() != expected.to_bits() {
            stats.special_mismatches += 1;
            mismatch(stats, input_bits, actual, expected, u64::MAX);
        }
        return true;
    }
    false
}

fn record(stats: &mut FunctionStats, input_bits: u32, actual: f32, expected: f32) {
    stats.tested += 1;
    if record_special(stats, input_bits, actual, expected) {
        return;
    }
    let ulp = ulp_distance(actual, expected);
    stats.max_ulp = stats.max_ulp.max(ulp);
    let exact_input = input_bits & 0x7fff_ffff < 0x0080_0000;
    if exact_input && actual.to_bits() != expected.to_bits() {
        stats.special_mismatches += 1;
        mismatch(stats, input_bits, actual, expected, 0);
    }
    if ulp != 0 {
        mismatch(stats, input_bits, actual, expected, ulp);
    }
}

fn check_range(start: u64, end: u64, step: u64) -> [FunctionStats; 4] {
    assert!(start < end && end <= F32_SPACE && step != 0);
    let mut exp_stats = FunctionStats::new("exp_f32");
    let mut ln_stats = FunctionStats::new("ln_1p_f32");
    let mut sin_stats = FunctionStats::new("sin_f32");
    let mut cos_stats = FunctionStats::new("cos_f32");
    let mut exp_oracle = Float::new(24);
    let mut ln_oracle = Float::new(24);
    let mut sin_oracle = Float::new(24);
    let mut cos_oracle = Float::new(24);
    let mut bits = start;
    while bits < end {
        let input = f32::from_bits(bits as u32);
        let (sine, cosine) = sin_cos(input);
        let (expected_sine, expected_cosine) =
            mpfr_sin_cos(input, &mut sin_oracle, &mut cos_oracle);
        record(
            &mut exp_stats,
            bits as u32,
            exp(input),
            mpfr_exp(input, &mut exp_oracle),
        );
        record(
            &mut ln_stats,
            bits as u32,
            ln_1p(input),
            mpfr_ln_1p(input, &mut ln_oracle),
        );
        record(&mut sin_stats, bits as u32, sine, expected_sine);
        record(&mut cos_stats, bits as u32, cosine, expected_cosine);
        bits = bits.saturating_add(step);
    }
    [exp_stats, ln_stats, sin_stats, cos_stats]
}

fn assert_stats(stats: &FunctionStats) {
    assert_eq!(
        stats.special_mismatches, 0,
        "{} special mismatch",
        stats.name
    );
    assert!(
        stats.max_ulp <= 1,
        "{} exceeds one ulp: max={} first={:?}",
        stats.name,
        stats.max_ulp,
        stats.first_mismatches
    );
    if stats.name == "exp_f32" {
        assert_eq!(stats.mismatches, 0, "exp must be correctly rounded");
    }
}

fn print_partition(start: u64, end: u64, step: u64, started: Instant, stats: &[FunctionStats; 4]) {
    let tested = stats[0].tested;
    let summary = json!({
        "schema": "leone.v0.5.cpu-math.partition.v1",
        "start": start,
        "end": end,
        "range_count": end - start,
        "step": step,
        "tested": tested,
        "elapsed_ns": started.elapsed().as_nanos(),
        "mpfr_version": [
            gmp_mpfr_sys::mpfr::VERSION_MAJOR,
            gmp_mpfr_sys::mpfr::VERSION_MINOR,
            gmp_mpfr_sys::mpfr::VERSION_PATCHLEVEL,
        ],
        "functions": stats.iter().map(FunctionStats::value).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string(&summary).unwrap());
}

fn env_u64(name: &str) -> u64 {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} must be set"))
        .parse()
        .unwrap_or_else(|_| panic!("{name} must be an unsigned integer"))
}

#[test]
#[ignore = "partitioned 2^32-input MPFR receipt run"]
fn exhaustive_f32_cpu_math() {
    let start = env_u64("LEONE_CPU_MATH_START");
    let end = env_u64("LEONE_CPU_MATH_END");
    let step = std::env::var("LEONE_CPU_MATH_SAMPLE_STEP").map_or(1, |value| {
        value.parse().expect("sample step must be an integer")
    });
    let started = Instant::now();
    let stats = check_range(start, end, step);
    print_partition(start, end, step, started, &stats);
    for function in &stats {
        assert_stats(function);
    }
}

fn assert_close_f32(actual: f32, expected: f32, label: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{label}: expected NaN, got {actual:?}");
    } else if expected.is_infinite() || expected == 0.0 {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{label}");
    } else {
        assert!(
            ulp_distance(actual, expected) <= 1,
            "{label}: actual={actual:?} expected={expected:?} ulp={}",
            ulp_distance(actual, expected)
        );
    }
}

fn assert_bits_f32(actual: f32, expected: f32) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn assert_trig_f32(actual: f32, expected: f32, input: f32, label: &str) {
    if !input.is_finite() || input == 0.0 || input.is_subnormal() {
        assert_bits_f32(actual, expected);
    } else {
        assert_close_f32(actual, expected, label);
    }
}

fn ordered_bits64(bits: u64) -> u64 {
    if bits & (1 << 63) != 0 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

fn ulp_distance64(actual: f64, expected: f64) -> u64 {
    ordered_bits64(actual.to_bits()).abs_diff(ordered_bits64(expected.to_bits()))
}

fn mismatch64(stats: &mut FunctionStats, input: f64, actual: f64, expected: f64, ulp: u64) {
    stats.mismatches += 1;
    if stats.first_mismatches.len() < MAX_MISMATCHES {
        stats.first_mismatches.push(json!({
            "input_bits": format!("{:016x}", input.to_bits()),
            "actual_bits": format!("{:016x}", actual.to_bits()),
            "expected_bits": format!("{:016x}", expected.to_bits()),
            "ulp": ulp,
        }));
    }
}

fn record64_special(stats: &mut FunctionStats, input: f64, actual: f64, expected: f64) -> bool {
    if expected.is_nan() || actual.is_nan() {
        if expected.is_nan() != actual.is_nan() {
            stats.special_mismatches += 1;
            mismatch64(stats, input, actual, expected, u64::MAX);
        }
        return true;
    }
    if expected.is_infinite() || actual.is_infinite() {
        if actual.to_bits() != expected.to_bits() {
            stats.special_mismatches += 1;
            mismatch64(stats, input, actual, expected, u64::MAX);
        }
        return true;
    }
    false
}

fn record64(stats: &mut FunctionStats, input: f64, actual: f64, expected: f64) {
    stats.tested += 1;
    if record64_special(stats, input, actual, expected) {
        return;
    }
    let ulp = ulp_distance64(actual, expected);
    stats.max_ulp = stats.max_ulp.max(ulp);
    let exact_input = input == 0.0 || input.is_subnormal();
    if exact_input && actual.to_bits() != expected.to_bits() {
        stats.special_mismatches += 1;
    }
    if ulp != 0 {
        mismatch64(stats, input, actual, expected, ulp);
    }
}

fn check_f64_class<I>(values: I) -> [FunctionStats; 2]
where
    I: IntoIterator<Item = f64>,
{
    let mut sin_stats = FunctionStats::new("sin_f64");
    let mut cos_stats = FunctionStats::new("cos_f64");
    let mut sin_oracle = Float::new(53);
    let mut cos_oracle = Float::new(53);
    for input in values {
        let (sine, cosine) = sin_cos64(input);
        let (expected_sine, expected_cosine) =
            mpfr_sin_cos64(input, &mut sin_oracle, &mut cos_oracle);
        record64(&mut sin_stats, input, sine, expected_sine);
        record64(&mut cos_stats, input, cosine, expected_cosine);
    }
    [sin_stats, cos_stats]
}

fn assert_f64_stats(stats: &[FunctionStats; 2]) {
    for function in stats {
        assert_stats(function);
    }
}

fn f64_class_value(name: &str, stats: &[FunctionStats; 2]) -> Value {
    json!({
        "class": name,
        "functions": stats.iter().map(FunctionStats::value).collect::<Vec<_>>(),
    })
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn dense_f64_values() -> impl Iterator<Item = f64> {
    (0..=DENSE64_STEPS).map(|index| index as f64 * 0.25)
}

fn random_f64_values() -> impl Iterator<Item = f64> {
    let mut state = 0x6a09_e667_f3bc_c909;
    (0..RANDOM64_SAMPLES).map(move |_| f64::from_bits(splitmix64(&mut state)))
}

fn special_f64_values() -> impl Iterator<Item = f64> {
    [
        f64::NEG_INFINITY,
        -f64::MAX,
        -f64::MIN_POSITIVE,
        f64::from_bits(0x800f_ffff_ffff_ffff),
        f64::from_bits(0x8000_0000_0000_0001),
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0xfff8_0000_0000_0001),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0xfff0_0000_0000_0001),
    ]
    .into_iter()
}

fn decode_wp4_subset(fixture: &str) -> Vec<f64> {
    let mut bits = 0_i128;
    fixture
        .lines()
        .map(|line| line.split('#').next().unwrap().trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            bits += i128::from_str_radix(line, 36).unwrap();
            f64::from_bits(u64::try_from(bits).unwrap())
        })
        .collect()
}

#[test]
fn dense_binary32_samples_match_mpfr() {
    let stats = check_range(0, F32_SPACE, 65_537);
    for function in &stats {
        assert_stats(function);
    }
    for bits in [
        0x0000_0000,
        0x0000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x3300_0000,
        0x3300_0001,
        0x42b1_7217,
        0x42b1_7218,
        0xc2cf_f1b4,
        0xc2cf_f1b5,
        0x7f7f_ffff,
        0xff7f_ffff,
    ] {
        let input = f32::from_bits(bits);
        let mut exp_oracle = Float::new(24);
        let mut ln_oracle = Float::new(24);
        let mut sin_oracle = Float::new(24);
        let mut cos_oracle = Float::new(24);
        let (sine, cosine) = sin_cos(input);
        let (expected_sine, expected_cosine) =
            mpfr_sin_cos(input, &mut sin_oracle, &mut cos_oracle);
        assert_close_f32(exp(input), mpfr_exp(input, &mut exp_oracle), "dense exp");
        assert_close_f32(
            ln_1p(input),
            mpfr_ln_1p(input, &mut ln_oracle),
            "dense ln_1p",
        );
        assert_close_f32(sine, expected_sine, "dense sin");
        assert_close_f32(cosine, expected_cosine, "dense cos");
    }
}

#[test]
#[ignore = "dense binary64 trigonometric MPFR sample"]
fn dense_f64_sin_cos_mpfr() {
    let dense = check_f64_class(dense_f64_values());
    let random = check_f64_class(random_f64_values());
    let special = check_f64_class(special_f64_values());
    println!(
        "{}",
        json!({
            "schema": "leone.v0.5.cpu-math.trig64.v1",
            "test": "sin_cos64_mpfr",
            "dense_start": 0.0_f64,
            "dense_end": 262144.0_f64,
            "dense_step": 0.25_f64,
            "dense_count": DENSE64_STEPS + 1,
            "random_count": RANDOM64_SAMPLES,
            "classes": [
                f64_class_value("dense_range", &dense),
                f64_class_value("random_full_bits", &random),
                f64_class_value("special_values", &special),
            ],
        })
    );
    assert_f64_stats(&dense);
    assert_f64_stats(&random);
    assert_f64_stats(&special);
}

#[test]
fn wp4_subset_arguments_match_mpfr() {
    let exp_fixture = include_str!("../../../tests/fixtures/exp-worst-cases-subset.wc");
    let log_fixture = include_str!("../../../tests/fixtures/log-worst-cases-subset.wc");
    let mut exp_oracle = Float::new(24);
    let mut ln_oracle = Float::new(24);
    for value in decode_wp4_subset(exp_fixture) {
        let input = value as f32;
        assert_close_f32(exp(input), mpfr_exp(input, &mut exp_oracle), "WP4 exp");
    }
    for value in decode_wp4_subset(log_fixture) {
        let input = value as f32;
        assert_close_f32(ln_1p(input), mpfr_ln_1p(input, &mut ln_oracle), "WP4 ln_1p");
    }
}

#[test]
fn special_values_and_thresholds_match_mpfr() {
    let inputs = [
        f32::NEG_INFINITY,
        -f32::MAX,
        f32::from_bits(0xc2ae_ac4e),
        f32::from_bits(0xc2ae_ac4f),
        f32::from_bits(0xc2ae_ac50),
        f32::from_bits(0xc2ae_ac51),
        f32::from_bits(0xc2ae_ac52),
        f32::from_bits(0x42b1_7216),
        f32::from_bits(0x42b1_7217),
        f32::from_bits(0x42b1_7218),
        f32::from_bits(0x42b1_7219),
        f32::from_bits(0xc2cf_f1b3),
        f32::from_bits(0xc2cf_f1b5),
        f32::from_bits(0xc2cf_f1b4),
        f32::from_bits(0xc2cf_f1b6),
        -f32::MIN_POSITIVE,
        f32::from_bits(0x807f_ffff),
        f32::from_bits(0x007f_ffff),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x0000_0001),
        f32::from_bits(0xbf80_0001),
        f32::from_bits(0xbf80_0000),
        f32::from_bits(0xbf7f_ffff),
        f32::from_bits(0xb300_0001),
        f32::from_bits(0xb300_0000),
        f32::from_bits(0xb2ff_ffff),
        -0.0,
        0.0,
        f32::from_bits(0x3300_0000),
        f32::from_bits(0x3300_0001),
        f32::from_bits(0x32ff_ffff),
        f32::MAX,
        f32::INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0xff80_0001),
    ];
    let mut exp_oracle = Float::new(24);
    let mut ln_oracle = Float::new(24);
    let mut sin_oracle = Float::new(24);
    let mut cos_oracle = Float::new(24);
    for input in inputs {
        let exponential = exp(input);
        let logarithm = ln_1p(input);
        let (sine, cosine) = sin_cos(input);
        let (expected_sine, expected_cosine) =
            mpfr_sin_cos(input, &mut sin_oracle, &mut cos_oracle);
        assert_bits_f32(exponential, mpfr_exp(input, &mut exp_oracle));
        assert_bits_f32(logarithm, mpfr_ln_1p(input, &mut ln_oracle));
        assert_trig_f32(sine, expected_sine, input, "special sin");
        assert_trig_f32(cosine, expected_cosine, input, "special cos");
        println!(
            "{}",
            json!({
                "test": "special_values",
                "input_bits": format!("{:08x}", input.to_bits()),
                "exp_bits": format!("{:08x}", exponential.to_bits()),
                "ln_1p_bits": format!("{:08x}", logarithm.to_bits()),
                "sin_bits": format!("{:08x}", sine.to_bits()),
                "cos_bits": format!("{:08x}", cosine.to_bits()),
            })
        );
    }
    assert_eq!(ln_1p(-0.0).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(ln_1p(0.0).to_bits(), 0);
}

#[test]
fn binary64_trig_special_values_match_mpfr() {
    let mut sine_oracle = Float::new(53);
    let mut cosine_oracle = Float::new(53);
    let mut sine_stats = FunctionStats::new("sin_f64");
    let mut cosine_stats = FunctionStats::new("cos_f64");
    for input in special_f64_values() {
        let (sine, cosine) = sin_cos64(input);
        let (expected_sine, expected_cosine) =
            mpfr_sin_cos64(input, &mut sine_oracle, &mut cosine_oracle);
        record64(&mut sine_stats, input, sine, expected_sine);
        record64(&mut cosine_stats, input, cosine, expected_cosine);
        println!(
            "{}",
            json!({
                "test": "special_values_f64",
                "input_bits": format!("{:016x}", input.to_bits()),
                "sin_bits": format!("{:016x}", sine.to_bits()),
                "cos_bits": format!("{:016x}", cosine.to_bits()),
            })
        );
    }
    assert_stats(&sine_stats);
    assert_stats(&cosine_stats);
}

fn mpfr_pow64(base: f32, power: f64) -> f64 {
    let mut value = Float::with_val(53, base);
    value.pow_assign_round(power, Round::Nearest);
    value.to_f64_round(Round::Nearest)
}

fn mpfr_pow32(base: f32, power: f32) -> f32 {
    let mut value = Float::with_val(24, base);
    let direction = value.pow_assign_round(f64::from(power), Round::Nearest);
    value.subnormalize_ieee_round(direction, Round::Nearest);
    value.to_f32_round(Round::Nearest)
}

fn check_rope_case(base: f32, power: f64) -> (u64, f64) {
    let expected64 = mpfr_pow64(base, power);
    let expected32 = mpfr_pow32(base, power as f32);
    let actual64 = rope_pow64(base, power);
    let actual32 = rope_pow(base, power as f32);
    let relative_error = ((actual64 - expected64) / expected64).abs();
    assert!(actual64.is_finite());
    assert!(
        relative_error <= 1.0 / 17_592_186_044_416.0,
        "base={base:?} power={power:?} actual={actual64:?} expected={expected64:?}"
    );
    assert_close_f32(actual32, expected32, "rope_pow");
    let distance = if expected32.is_finite() {
        ulp_distance(actual32, expected32)
    } else {
        0
    };
    (distance, relative_error)
}

fn rope_arguments() -> impl Iterator<Item = (f32, f64)> {
    let bases = [
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.5,
        1.0,
        2.0,
        f32::MAX,
    ];
    let powers = [-1.0, -0.75, -0.5, -0.0, 0.0, 0.5, 0.75, 1.0];
    let grid = bases
        .into_iter()
        .flat_map(move |base| powers.into_iter().map(move |power| (base, power)));
    let dense = (0..65_536_u64).map(|index| {
        let bits = 1 + index.wrapping_mul(0x9e37_79b9_7f4a_7c15) % 0x7f7f_ffff;
        let power = -1.0 + 2.0 * index as f64 / 65_535.0;
        (f32::from_bits(bits as u32), power)
    });
    grid.chain(dense)
}

#[test]
fn rope_powers_match_mpfr_on_their_domain() {
    let (count, max_ulp, max_relative_error) = rope_arguments().fold(
        (0_u64, 0_u64, 0.0_f64),
        |(count, max_ulp, max_relative_error), (base, power)| {
            let (ulp, relative_error) = check_rope_case(base, power);
            (
                count + 1,
                max_ulp.max(ulp),
                max_relative_error.max(relative_error),
            )
        },
    );
    println!(
        "{}",
        json!({
            "test": "rope_power_domain",
            "count": count,
            "max_f32_ulp": max_ulp,
            "max_f64_relative_error": max_relative_error,
        })
    );
    assert_eq!(rope_pow(1.0, -0.0).to_bits(), 1.0_f32.to_bits());
    assert_eq!(rope_pow64(1.0, -0.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(exp64(0.0).to_bits(), 1.0_f64.to_bits());
}
