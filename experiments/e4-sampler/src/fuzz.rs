use crate::cases::{Case, Stage};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::collections::BTreeSet;

pub const SEED: u64 = 0x4534_5361_6d70_6c65;
pub const FAMILIES: [&str; 13] = [
    "ties",
    "nan_mixed",
    "negative_infinity_mixed",
    "positive_infinity_mixed",
    "all_non_finite",
    "single_finite",
    "flat",
    "signed_zeros",
    "peaked",
    "near_flat_dense",
    "model_like",
    "f32_extremes",
    "uniform",
];

pub fn generate(seed: u64) -> (Vec<f32>, Case, &'static str, BTreeSet<String>) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let family = rng.random_range(0..FAMILIES.len());
    let large = rng.random_ratio(1, 100);
    let len = if large {
        rng.random_range(1000..=300000)
    } else {
        rng.random_range(1..=64)
    };
    let row = row(&mut rng, family, len);
    let mut case = Case {
        temperature: temperature(&mut rng),
        stages: vec![],
    };
    for _ in 0..rng.random_range(0..=4) {
        case.stages.push(stage(&mut rng, row.len()));
    }
    let mut features = BTreeSet::new();
    features.insert(format!("length:{}", if large { "large" } else { "small" }));
    if rng.random_ratio(1, 50) {
        invalid(&mut rng, &mut case, &mut features);
    }
    features.extend(chain_features(&case));
    (row, case, FAMILIES[family], features)
}

fn temperature(rng: &mut SmallRng) -> Option<f64> {
    match rng.random_range(0..20) {
        0 => None,
        1 => Some(f64::MIN_POSITIVE),
        2 => Some(1e-300),
        3 => Some(1e300),
        4 => Some(f64::MAX),
        _ => Some(rng.random_range(0.1..2.0)),
    }
}

fn stage(rng: &mut SmallRng, len: usize) -> Stage {
    let kind = rng.random_range(0..10);
    let p = rng.random_range(f64::EPSILON..=1.0);
    match kind {
        0 => Stage::TopK(rng.random_range(1..=2 * len)),
        1 => Stage::TopP(p),
        2 => Stage::MinP(p),
        3 => Stage::TopA(p),
        4 => Stage::Epsilon(p),
        _ => late_stage(rng, kind, p),
    }
}

fn late_stage(rng: &mut SmallRng, kind: usize, p: f64) -> Stage {
    match kind {
        5 => Stage::Eta(p),
        6 => Stage::Typical(p),
        7 => Stage::TailFree(p),
        8 => Stage::TopNSigma(rng.random_range(0.0..5.0)),
        9 => Stage::MinK(rng.random_range(0.0..10.0)),
        _ => unreachable!(),
    }
}

fn invalid(rng: &mut SmallRng, case: &mut Case, features: &mut BTreeSet<String>) {
    let kind = rng.random_range(0..6);
    let stage = match kind {
        0 => Some(Stage::TopP(1.5)),
        1 => Some(Stage::MinP(0.0)),
        2 => Some(Stage::Eta(-1.0)),
        3 => Some(Stage::TopNSigma(-1.0)),
        4 => {
            case.temperature = Some(0.0);
            None
        }
        _ => {
            case.temperature = Some(f64::NAN);
            None
        }
    };
    if let Some(stage) = stage {
        if case.stages.len() == 4 {
            case.stages.pop();
        }
        let position = rng.random_range(0..=case.stages.len());
        case.stages.insert(position, stage);
    }
    features.insert(format!(
        "invalid:{}",
        [
            "top_p",
            "min_p",
            "eta",
            "top_n_sigma",
            "temperature_zero",
            "temperature_nan"
        ][kind]
    ));
}

fn chain_features(case: &Case) -> BTreeSet<String> {
    let mut features = BTreeSet::from([format!("stages:{}", case.stages.len())]);
    features.insert(format!(
        "temperature:{:?}",
        temperature_class(case.temperature)
    ));
    for (i, stage) in case.fast().truncations.iter().enumerate() {
        features.insert(format!("stage:{}", stage.name()));
        if matches!(
            stage,
            leone::Truncation::TopNSigma(_) | leone::Truncation::MinK(_)
        ) {
            features.insert(format!("raw_position:{i}"));
        }
    }
    features
}

fn temperature_class(value: Option<f64>) -> &'static str {
    match value {
        None => "greedy",
        Some(v) if (0.1..2.0).contains(&v) => "ordinary",
        Some(v) if v.is_nan() => "nan",
        Some(0.0) => "zero",
        Some(v) if v < 0.1 => "tiny",
        _ => "huge",
    }
}

fn row(rng: &mut SmallRng, family: usize, len: usize) -> Vec<f32> {
    let minimum = match family {
        1..=3 => 2,
        7 => 3,
        _ => 1,
    };
    let len = len.max(minimum);
    let ties = rng.random_range(3..=5);
    let mut values: Vec<f32> = (0..len).map(|_| value(rng, family, ties)).collect();
    specialize(rng, family, &mut values);
    values
}

fn specialize(rng: &mut SmallRng, family: usize, values: &mut [f32]) {
    match family {
        1 => {
            values[0] = f32::NAN;
            values[1] = 1.0;
        }
        2 => {
            values[0] = f32::NEG_INFINITY;
            values[1] = 1.0;
        }
        3 => {
            values[0] = f32::INFINITY;
            values[1] = 1.0;
        }
        5 => {
            values[rng.random_range(0..values.len())] = 1.0;
        }
        7 => {
            values[..3].copy_from_slice(&[0.0, -0.0, 0.0]);
        }
        8 => {
            values[0] = 0.0;
        }
        10 => {
            for v in values.iter_mut().take(3) {
                *v = rng.random_range(20.0..30.0);
            }
        }
        _ => {}
    }
}

fn value(rng: &mut SmallRng, family: usize, ties: i32) -> f32 {
    match family {
        0 => rng.random_range(0..ties) as f32,
        4 | 5 => [f32::NAN, f32::NEG_INFINITY, f32::INFINITY][rng.random_range(0..3)],
        6 => 2.0,
        7 => [0.0, -0.0][rng.random_range(0..2)],
        8 => -rng.random_range(50.0..=1000.0),
        _ => dense_value(rng, family),
    }
}

fn dense_value(rng: &mut SmallRng, family: usize) -> f32 {
    match family {
        9 => 1.0 + rng.random_range(-1e-5..1e-5),
        10 => rng.random_range(-7.5..7.5),
        11 => {
            let magnitude = f32::from_bits(f32::MAX.to_bits() - rng.random_range(0..1024));
            if rng.random_bool(0.5) {
                magnitude
            } else {
                -magnitude
            }
        }
        _ => rng.random_range(-30.0..30.0),
    }
}
