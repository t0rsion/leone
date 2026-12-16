use leone::{Sampler, Truncation};
use std::num::NonZeroUsize;

pub const WIDTHS: [usize; 6] = [1, 2, 1023, 1024, 32768, 248320];

pub fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

pub fn logits(width: usize, case: usize, seed: &mut u64) -> Vec<f32> {
    (0..width).map(|i| value(i, case, seed)).collect()
}

fn value(i: usize, case: usize, seed: &mut u64) -> f32 {
    let x = random(seed);
    match case % 12 {
        0 => 0.0,
        1 => single_finite(i),
        2 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][i % 3],
        3 => [-0.0, 0.0][i % 2],
        4 => (x % 4) as f32,
        5 => f32::from_bits(x as u32),
        6 => [f32::MAX, -f32::MAX, f32::MIN_POSITIVE][i % 3],
        7 => [0.0, -708.0, -709.0, -744.0, -745.0, -746.0][i % 6],
        _ => mixed(x),
    }
}

fn single_finite(i: usize) -> f32 {
    if i == 0 {
        1.0
    } else {
        f32::NAN
    }
}

fn mixed(x: u64) -> f32 {
    match x % 101 {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        _ => ((x >> 32) % 10001) as f32 / 500.0 - 10.0,
    }
}

pub fn policy(case: usize, width: usize) -> Sampler {
    let temperatures = [
        0.1,
        0.4,
        0.8,
        1.0,
        1.5,
        2.0,
        f64::MIN_POSITIVE,
        1e-300,
        1e300,
        f64::MAX,
    ];
    let t = temperatures[case % temperatures.len()];
    let stages = [
        Truncation::TopK(NonZeroUsize::new([1, 40, width + 1][case % 3]).unwrap()),
        Truncation::TopP([0.5, 0.95, 0.999999, 1.0][case / 3 % 4]),
        Truncation::MinP([0.05, 1.0][case / 5 % 2]),
    ];
    let mut sampler = Sampler::temperature(t);
    let count = [0, 1, 2, 3, 6][case / 7 % 5];
    let step = [1, 2, 0][case / 13 % 3];
    for i in 0..count {
        sampler = sampler.then(stages[(case / 11 + step * i) % 3]);
    }
    sampler
}

pub fn uniform(case: usize) -> f64 {
    [
        0.0,
        f64::from_bits(1),
        0.25,
        0.5,
        0.75,
        f64::from_bits(1.0_f64.to_bits() - 1),
    ][case % 6]
}
