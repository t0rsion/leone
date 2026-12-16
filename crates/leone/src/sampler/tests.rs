//! Checks the sampler pipeline against a slow FP64 oracle.
//!
//! The oracle is written to be obviously correct rather than fast. It computes
//! the full softmax before any truncation, builds the descending order by
//! repeated selection instead of sorting, sorts typicality by insertion, and
//! materializes an explicit cumulative array. It shares only the
//! specification with the production sampler: the tie rule, the token-order
//! scan, the renormalization between stages, and the meaning of each stage.
//!
//! `reference_distribution` defines the scalar comparison-sort sampler with
//! correctly rounded exponentials and exact sums. The fast path must match
//! its bits and errors.

use super::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

fn oracle_entropy(kept: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for value in kept {
        if *value > 0.0 {
            total -= value * value.ln();
        }
    }
    total
}

fn oracle_normalize(kept: &mut [f64]) -> Result<(), SamplerError> {
    let mut total = 0.0_f64;
    for value in kept.iter() {
        total += *value;
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    for value in kept {
        *value /= total;
    }
    Ok(())
}

fn oracle_truncate(order: &mut Vec<usize>, kept: &mut Vec<f64>, count: usize) {
    let count = count.clamp(1, kept.len());
    order.truncate(count);
    kept.truncate(count);
}

/// Builds a distribution the slow, obvious way.
fn oracle_distribution(logits: &[f32], sampler: &Sampler) -> Result<Vec<f64>, SamplerError> {
    sampler.validate()?;
    if logits.is_empty() {
        return Err(SamplerError::EmptyRow);
    }
    let mut probabilities = vec![0.0_f64; logits.len()];
    if matches!(sampler.temperature, Temperature::Greedy) {
        oracle_greedy(logits, &mut probabilities)?;
        return Ok(probabilities);
    }
    let temperature = match sampler.temperature {
        Temperature::Scaled(value) => value,
        Temperature::Greedy => unreachable!("greedy temperature returned above"),
    };
    let (mut order, mut kept) =
        oracle_ranked_probabilities(logits, &sampler.truncations, temperature)?;
    oracle_truncations(&mut order, &mut kept, &sampler.truncations)?;
    for (slot, index) in order.iter().enumerate() {
        probabilities[*index] = kept[slot];
    }
    Ok(probabilities)
}

fn oracle_ranked_probabilities(
    logits: &[f32],
    truncations: &[Truncation],
    temperature: f64,
) -> Result<(Vec<usize>, Vec<f64>), SamplerError> {
    let mut row = logits.to_vec();
    oracle_raw_truncations(&mut row, truncations)?;
    let full = oracle_softmax(&row, temperature)?;
    let order = oracle_order(&row);
    let mut kept: Vec<f64> = order.iter().map(|index| full[*index]).collect();
    oracle_normalize(&mut kept)?;
    Ok((order, kept))
}

fn oracle_greedy(logits: &[f32], probabilities: &mut [f64]) -> Result<(), SamplerError> {
    let mut best = None;
    for index in 0..logits.len() {
        if !logits[index].is_finite() {
            continue;
        }
        best = match best {
            Some(current) if logits[current] >= logits[index] => Some(current),
            _ => Some(index),
        };
    }
    probabilities[best.ok_or(SamplerError::AllNaN)?] = 1.0;
    Ok(())
}

fn oracle_raw_truncations(row: &mut [f32], truncations: &[Truncation]) -> Result<(), SamplerError> {
    for truncation in truncations {
        match truncation {
            Truncation::MinK(tau) => oracle_min_k(row, *tau),
            Truncation::TopNSigma(sigmas) => oracle_top_n_sigma(row, *sigmas)?,
            _ => {}
        }
    }
    Ok(())
}

fn oracle_min_k(row: &mut [f32], tau: f64) {
    let mut present = oracle_min_k_present(row);
    if present.len() < 2 {
        return;
    }
    present.sort_by(|left, right| right.total_cmp(left));
    let range = present[0] - present[present.len() - 1] + 1e-8;
    if !range.is_finite() || range <= 0.0 {
        return;
    }
    let cliff = oracle_min_k_cliff(&present, range);
    let fallback = oracle_min_k_fallback(tau, range, present.len());
    let remaining = cliff.max(fallback).clamp(1, present.len());
    let floor = present[remaining - 1];
    oracle_min_k_filter(row, floor, remaining);
}

fn oracle_min_k_present(row: &[f32]) -> Vec<f64> {
    row.iter()
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value))
        .collect()
}

fn oracle_min_k_cliff(present: &[f64], range: f64) -> usize {
    let mut cliff = 1;
    let mut best = f64::NEG_INFINITY;
    for rank in 1..present.len() {
        let weighted = ((present[rank - 1] - present[rank]) / range) / rank as f64;
        if weighted > best {
            best = weighted;
            cliff = rank;
        }
    }
    cliff
}

fn oracle_min_k_fallback(tau: f64, range: f64, count: usize) -> usize {
    let fallback = (tau / range).floor();
    if fallback.is_finite() && fallback >= 0.0 {
        (fallback as usize).min(count)
    } else {
        count
    }
}

fn oracle_min_k_filter(row: &mut [f32], floor: f64, mut remaining: usize) {
    for value in row {
        if !value.is_finite() {
            continue;
        }
        if f64::from(*value) < floor || remaining == 0 {
            *value = f32::NAN;
        } else {
            remaining -= 1;
        }
    }
}

fn oracle_top_n_sigma(row: &mut [f32], sigmas: f64) -> Result<(), SamplerError> {
    let present: Vec<f64> = row
        .iter()
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value))
        .collect();
    if present.is_empty() {
        return Err(SamplerError::AllNaN);
    }
    let count = present.len() as f64;
    let mean = present.iter().sum::<f64>() / count;
    let variance = present
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;
    let peak = present.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cut = peak - sigmas * variance.sqrt();
    if present.len() < 2 || !variance.sqrt().is_finite() {
        return Ok(());
    }
    for value in row {
        if value.is_finite() && f64::from(*value) < cut {
            *value = f32::NAN;
        }
    }
    Ok(())
}

fn oracle_softmax(logits: &[f32], temperature: f64) -> Result<Vec<f64>, SamplerError> {
    let highest = logits
        .iter()
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value) / temperature)
        .fold(f64::NEG_INFINITY, f64::max);
    if !highest.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    let mut full = vec![0.0_f64; logits.len()];
    let mut total = 0.0_f64;
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        let weight = (f64::from(*value) / temperature - highest).exp();
        full[index] = weight;
        total += weight;
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    for value in &mut full {
        *value /= total;
    }
    Ok(full)
}

fn oracle_order(logits: &[f32]) -> Vec<usize> {
    let mut remaining: Vec<usize> = (0..logits.len())
        .filter(|index| logits[*index].is_finite())
        .collect();
    let mut order = Vec::with_capacity(remaining.len());
    while !remaining.is_empty() {
        let mut best = 0;
        for slot in 1..remaining.len() {
            let candidate = remaining[slot];
            let current = remaining[best];
            let left = f64::from(logits[candidate]);
            let right = f64::from(logits[current]);
            if left > right || (left == right && candidate < current) {
                best = slot;
            }
        }
        order.push(remaining.remove(best));
    }
    order
}

fn oracle_truncations(
    order: &mut Vec<usize>,
    kept: &mut Vec<f64>,
    truncations: &[Truncation],
) -> Result<(), SamplerError> {
    for truncation in truncations {
        oracle_truncation(order, kept, truncation)?;
    }
    Ok(())
}

fn oracle_truncation(
    order: &mut Vec<usize>,
    kept: &mut Vec<f64>,
    truncation: &Truncation,
) -> Result<(), SamplerError> {
    match truncation {
        Truncation::TopNSigma(_) | Truncation::MinK(_) => {}
        Truncation::TopK(count) => oracle_truncate(order, kept, count.get()),
        Truncation::TopP(mass) => oracle_truncate(order, kept, oracle_top_p(kept, *mass)),
        Truncation::MinP(fraction) => {
            oracle_truncate(order, kept, oracle_floor_count(kept, fraction * kept[0]));
        }
        Truncation::TopA(fraction) => {
            oracle_truncate(
                order,
                kept,
                oracle_floor_count(kept, fraction * kept[0] * kept[0]),
            );
        }
        Truncation::Epsilon(floor) => {
            oracle_truncate(order, kept, oracle_floor_count(kept, *floor))
        }
        Truncation::Eta(floor) => {
            let bound = floor.min(floor.sqrt() * (-oracle_entropy(kept)).exp());
            oracle_truncate(order, kept, oracle_floor_count(kept, bound));
        }
        Truncation::TailFree(share) => {
            oracle_truncate(order, kept, oracle_tail_free(kept, *share));
        }
        Truncation::Typical(mass) => return oracle_typical(order, kept, *mass),
    }
    oracle_normalize(kept)
}

fn oracle_top_p(kept: &[f64], mass: f64) -> usize {
    let mut covered = 0.0_f64;
    for (slot, value) in kept.iter().enumerate() {
        covered += *value;
        if covered >= mass {
            return slot + 1;
        }
    }
    kept.len()
}

fn oracle_floor_count(kept: &[f64], floor: f64) -> usize {
    kept.iter().filter(|value| **value >= floor).count()
}

fn oracle_tail_free(kept: &[f64], share: f64) -> usize {
    if kept.len() < 3 {
        return kept.len();
    }
    let second: Vec<f64> = (1..kept.len() - 1)
        .map(|slot| (kept[slot - 1] - 2.0 * kept[slot] + kept[slot + 1]).abs())
        .collect();
    let total: f64 = second.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return kept.len();
    }
    let mut covered = 0.0_f64;
    let mut keep = 1;
    for value in &second {
        covered += value / total;
        if covered <= share {
            keep += 1;
        } else {
            break;
        }
    }
    keep
}

fn oracle_typical(
    order: &mut Vec<usize>,
    kept: &mut Vec<f64>,
    mass: f64,
) -> Result<(), SamplerError> {
    let target = oracle_entropy(kept);
    let mut scored: Vec<(usize, f64)> = kept
        .iter()
        .enumerate()
        .map(|(slot, value)| (slot, ((-value.ln()) - target).abs()))
        .collect();
    oracle_sort_typical(&mut scored);
    let mut covered = 0.0_f64;
    let mut chosen = Vec::new();
    for (slot, _) in &scored {
        chosen.push(*slot);
        covered += kept[*slot];
        if covered >= mass {
            break;
        }
    }
    chosen.sort_unstable();
    *order = chosen.iter().map(|slot| order[*slot]).collect();
    *kept = chosen.iter().map(|slot| kept[*slot]).collect();
    oracle_normalize(kept)
}

fn oracle_sort_typical(scored: &mut [(usize, f64)]) {
    for outer in 1..scored.len() {
        let mut inner = outer;
        while inner > 0
            && (scored[inner - 1].1 > scored[inner].1
                || (scored[inner - 1].1 == scored[inner].1
                    && scored[inner - 1].0 > scored[inner].0))
        {
            scored.swap(inner - 1, inner);
            inner -= 1;
        }
    }
}

/// Selects a token from an explicit cumulative array, in token order.
fn oracle_select(probabilities: &[f64], uniform: f64) -> Option<u32> {
    let mut cumulative = Vec::with_capacity(probabilities.len());
    let mut running = 0.0_f64;
    for value in probabilities {
        running += *value;
        cumulative.push(running);
    }
    let mut last = None;
    for (index, value) in probabilities.iter().enumerate() {
        if *value > 0.0 {
            last = Some(index as u32);
        }
    }
    for (index, bound) in cumulative.iter().enumerate() {
        if probabilities[index] > 0.0 && uniform < *bound {
            return Some(index as u32);
        }
    }
    last
}

fn random_truncation(rng: &mut SmallRng, vocab: usize) -> Truncation {
    let kind = rng.random_range(0..10);
    match kind {
        0 => Truncation::TopK(
            NonZeroUsize::new(rng.random_range(1..=vocab)).expect("range starts at one"),
        ),
        1..=5 => random_probability_truncation(rng, kind),
        6 | 7 => random_floor_truncation(rng, kind),
        8 => Truncation::MinK(rng.random_range(0.0_f64..8.0)),
        _ => Truncation::TopNSigma(rng.random_range(0.0_f64..4.0)),
    }
}

fn random_probability_truncation(rng: &mut SmallRng, kind: usize) -> Truncation {
    let value = rng.random_range(0.01_f64..1.0);
    match kind {
        1 => Truncation::TopP(value),
        2 => Truncation::MinP(value),
        3 => Truncation::TopA(value),
        4 => Truncation::TailFree(value),
        _ => Truncation::Typical(value),
    }
}

fn random_floor_truncation(rng: &mut SmallRng, kind: usize) -> Truncation {
    let value = rng.random_range(0.001_f64..0.5);
    match kind {
        6 => Truncation::Epsilon(value),
        _ => Truncation::Eta(value),
    }
}

fn random_sampler(rng: &mut SmallRng, vocab: usize) -> Sampler {
    let temperature = if rng.random_bool(0.15) {
        Temperature::Greedy
    } else {
        Temperature::Scaled(rng.random_range(0.05_f64..3.0))
    };
    let stages = rng.random_range(0..4);
    let truncations = (0..stages).map(|_| random_truncation(rng, vocab)).collect();
    Sampler {
        temperature,
        truncations,
    }
}

fn random_logits(rng: &mut SmallRng, vocab: usize) -> Vec<f32> {
    (0..vocab)
        .map(|_| {
            if rng.random_bool(0.02) {
                // Exercise the NaN and infinity paths a real logit row can
                // contain after a masked or saturated matrix multiply.
                [f32::NAN, f32::NEG_INFINITY, 0.0][rng.random_range(0..3)]
            } else {
                rng.random_range(-30.0_f32..30.0)
            }
        })
        .collect()
}

/// Runs the differential and returns the compared and mismatched counts.
fn differential(cases: usize, seed: u64) -> (usize, usize) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut mismatches = 0;
    let mut compared = 0;
    for _ in 0..cases {
        let vocab = rng.random_range(1..=64);
        let logits = random_logits(&mut rng, vocab);
        let sampler = random_sampler(&mut rng, vocab);
        let stream = SamplerRng::new(rng.random());
        let position = rng.random_range(0..1_000_u64);

        match (
            distribution(&logits, &sampler),
            oracle_distribution(&logits, &sampler),
        ) {
            (Err(left), Err(right)) => {
                if left != right {
                    mismatches += 1;
                }
            }
            (Ok(_), Err(_)) | (Err(_), Ok(_)) => mismatches += 1,
            (Ok(produced), Ok(expected)) => {
                compared += 1;
                let worst = produced
                    .probabilities()
                    .iter()
                    .zip(expected.iter())
                    .map(|(left, right)| (left - right).abs())
                    .fold(0.0_f64, f64::max);
                if worst > 1e-12 {
                    mismatches += 1;
                    continue;
                }
                let uniform = stream.uniform(position, Draw::Select);
                if select_with(&produced, uniform).ok() != oracle_select(&expected, uniform) {
                    mismatches += 1;
                }
            }
        }
    }
    (compared, mismatches)
}

#[test]
fn sampler_matches_the_fp64_oracle_over_one_hundred_thousand_cases() {
    let (compared, mismatches) = differential(100_000, 0x5361_6d70_6c65_7231);
    assert_eq!(mismatches, 0, "compared {compared} distributions");
}

#[test]
#[ignore = "the full sampler gate, ten million cases"]
fn sampler_matches_the_fp64_oracle_over_ten_million_cases() {
    let start = std::time::Instant::now();
    let mut compared = 0;
    let mut mismatches = 0;
    // Ten independent seeds, so one unlucky stream cannot hide a class of
    // inputs the sampler mishandles.
    for shard in 0..10_u64 {
        let (shard_compared, shard_mismatches) =
            differential(1_000_000, 0x5361_6d70_6c65_7200 + shard);
        compared += shard_compared;
        mismatches += shard_mismatches;
    }
    println!(
        "sampler differential: 10000000 cases, {compared} distributions compared, {mismatches} mismatches, elapsed={:?}",
        start.elapsed()
    );
    assert_eq!(mismatches, 0);
}

#[test]
fn greedy_takes_the_lowest_token_on_a_tie() {
    let logits = [1.0, 4.0, 4.0, f32::NAN];
    let produced = distribution(&logits, &Sampler::greedy()).unwrap();
    assert_eq!(produced.probability(1).unwrap(), 1.0);
    assert_eq!(produced.probability(2).unwrap(), 0.0);
    assert_eq!(argmax(&logits), Some(1));
}

#[test]
fn a_row_without_finite_logits_is_an_error_not_a_token() {
    let logits = [f32::NAN, f32::NEG_INFINITY];
    assert_eq!(
        distribution(&logits, &Sampler::greedy()),
        Err(SamplerError::AllNaN)
    );
}

#[test]
fn top_k_keeps_exactly_that_many_tokens() {
    let logits = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
    let sampler = Sampler::temperature(1.0).then(Truncation::TopK(NonZeroUsize::new(2).unwrap()));
    let produced = distribution(&logits, &sampler).unwrap();
    assert_eq!(eligible(&produced), 2);
    assert!((produced.probabilities().iter().sum::<f64>() - 1.0).abs() < 1e-15);
}

#[test]
fn min_p_scales_its_floor_with_confidence() {
    let peaked = [10.0_f32, 0.0, 0.0, 0.0];
    let flat = [1.0_f32, 1.0, 1.0, 1.0];
    let sampler = Sampler::temperature(1.0).then(Truncation::MinP(0.5));
    assert_eq!(eligible(&distribution(&peaked, &sampler).unwrap()), 1);
    assert_eq!(eligible(&distribution(&flat, &sampler).unwrap()), 4);
}

#[test]
fn top_n_sigma_does_not_depend_on_temperature() {
    // The surviving set is fixed by the raw logits. Temperature reweights
    // survivors and never readmits a dropped token.
    let logits = [8.0_f32, 7.5, 2.0, 1.0, 0.5];
    let cold = Sampler::temperature(0.1).then(Truncation::TopNSigma(1.0));
    let hot = Sampler::temperature(1000.0).then(Truncation::TopNSigma(1.0));
    let cold = distribution(&logits, &cold).unwrap();
    let hot = distribution(&logits, &hot).unwrap();
    let support = |produced: &Distribution| {
        produced
            .probabilities()
            .iter()
            .map(|value| *value > 0.0)
            .collect::<Vec<_>>()
    };
    assert_eq!(support(&cold), support(&hot));
    assert!(eligible(&cold) < logits.len());
}

#[test]
fn epsilon_and_eta_keep_at_least_the_peak() {
    let logits = [5.0_f32, 0.0, -5.0];
    for stage in [Truncation::Epsilon(1.0), Truncation::Eta(1.0)] {
        let sampler = Sampler::temperature(1.0).then(stage);
        let produced = distribution(&logits, &sampler).unwrap();
        assert_eq!(produced.probability(0).unwrap(), 1.0);
    }
}

#[test]
fn typical_sampling_keeps_the_least_surprising_tokens() {
    // Locally typical sampling ranks by how close a token's surprise is to the
    // distribution's entropy, not by probability.
    let logits = [4.0_f32, 2.0, 1.5, 1.0, 0.5, 0.0];
    let mass = 0.5;
    let sampler = Sampler::temperature(1.0).then(Truncation::Typical(mass));
    let produced = distribution(&logits, &sampler).unwrap();

    let plain = distribution(&logits, &Sampler::temperature(1.0)).unwrap();
    let entropy: f64 = plain
        .probabilities()
        .iter()
        .filter(|value| **value > 0.0)
        .map(|value| -value * value.ln())
        .sum();
    let mut ranked: Vec<(usize, f64)> = plain
        .probabilities()
        .iter()
        .enumerate()
        .map(|(token, value)| (token, ((-value.ln()) - entropy).abs()))
        .collect();
    ranked.sort_by(|left, right| left.1.total_cmp(&right.1));
    let mut covered = 0.0_f64;
    let mut wanted = Vec::new();
    for (token, _) in ranked {
        wanted.push(token);
        covered += plain.probabilities()[token];
        if covered >= mass {
            break;
        }
    }
    wanted.sort_unstable();

    let kept: Vec<usize> = produced
        .probabilities()
        .iter()
        .enumerate()
        .filter(|(_, value)| **value > 0.0)
        .map(|(token, _)| token)
        .collect();
    assert_eq!(kept, wanted);
}

#[test]
fn every_stage_keeps_a_usable_distribution() {
    let logits = [3.0_f32, 2.0, 1.0, 0.0, -1.0];
    let stages = [
        Truncation::TopK(NonZeroUsize::new(1).unwrap()),
        Truncation::TopP(0.01),
        Truncation::MinP(1.0),
        Truncation::TopA(1.0),
        Truncation::TailFree(0.01),
        Truncation::Typical(0.01),
        Truncation::Epsilon(1.0),
        Truncation::Eta(1.0),
        Truncation::TopNSigma(0.0),
        Truncation::MinK(3.0),
    ];
    for stage in stages {
        let sampler = Sampler::temperature(1.0).then(stage);
        let produced = distribution(&logits, &sampler).unwrap();
        assert!(eligible(&produced) >= 1, "{} emptied the set", stage.name());
        let total: f64 = produced.probabilities().iter().sum();
        assert!(
            (total - 1.0).abs() < 1e-12,
            "{} left mass {total}",
            stage.name()
        );
    }
}

#[test]
fn an_invalid_policy_is_rejected() {
    let logits = [1.0_f32, 2.0];
    for temperature in [0.0, f64::NAN] {
        let sampler = Sampler::temperature(temperature);
        assert_eq!(
            distribution(&logits, &sampler),
            Err(SamplerError::Temperature)
        );
    }
    for stage in [
        Truncation::TopP(1.5),
        Truncation::MinP(0.0),
        Truncation::Eta(-1.0),
        Truncation::TopNSigma(-1.0),
    ] {
        let sampler = Sampler::temperature(1.0).then(stage);
        assert_eq!(
            distribution(&logits, &sampler),
            Err(SamplerError::Truncation {
                stage: stage.name()
            })
        );
    }
}

fn eligible(produced: &Distribution) -> usize {
    produced
        .probabilities()
        .iter()
        .filter(|value| **value > 0.0)
        .count()
}

#[test]
fn a_matching_draft_is_always_accepted() {
    let logits = [1.0_f32, 2.0, 3.0];
    let target = distribution(&logits, &Sampler::greedy()).unwrap();
    let draft = target.clone();
    let rng = SamplerRng::new(7);
    assert_eq!(verify(&target, &draft, 2, rng, 0).unwrap(), Verdict::Accept);
}

#[test]
fn a_draft_outside_the_target_support_is_rejected() {
    let target = distribution(&[0.0_f32, 10.0], &Sampler::greedy()).unwrap();
    let draft = distribution(&[10.0_f32, 0.0], &Sampler::greedy()).unwrap();
    let rng = SamplerRng::new(11);
    assert_eq!(
        verify(&target, &draft, 0, rng, 0).unwrap(),
        Verdict::Reject { token: 1 }
    );
}

#[test]
fn verification_reproduces_the_target_distribution() {
    // The exactness claim, checked empirically: emitted tokens follow the
    // target, not the draft.
    let target_logits = [0.0_f32, 1.0, 2.0, 3.0];
    let draft_logits = [3.0_f32, 2.0, 1.0, 0.0];
    let sampler = Sampler::temperature(1.0);
    let target = distribution(&target_logits, &sampler).unwrap();
    let draft = distribution(&draft_logits, &sampler).unwrap();

    let trials = 400_000_u64;
    let mut counts = [0_u64; 4];
    let rng = SamplerRng::new(0xa11c_e5ed);
    for trial in 0..trials {
        let drafted = select(&draft, rng, trial * 2).unwrap();
        let token = match verify(&target, &draft, drafted, rng, trial * 2 + 1).unwrap() {
            Verdict::Accept => drafted,
            Verdict::Reject { token } => token,
        };
        counts[token as usize] += 1;
    }
    for (token, count) in counts.iter().enumerate() {
        let observed = *count as f64 / trials as f64;
        let expected = target.probability(token as u32).unwrap();
        // Four standard deviations of a binomial at this trial count.
        let tolerance = 4.0 * (expected * (1.0 - expected) / trials as f64).sqrt();
        assert!(
            (observed - expected).abs() <= tolerance.max(1e-4),
            "token {token}: observed {observed}, expected {expected}"
        );
    }
}

#[test]
fn the_random_stream_depends_only_on_seed_position_and_purpose() {
    let rng = SamplerRng::new(1234);
    assert_eq!(rng.uniform(9, Draw::Select), rng.uniform(9, Draw::Select));
    assert_ne!(rng.uniform(9, Draw::Select), rng.uniform(9, Draw::Accept));
    assert_ne!(rng.uniform(9, Draw::Select), rng.uniform(10, Draw::Select));
    assert_ne!(
        rng.uniform(9, Draw::Select),
        SamplerRng::new(1235).uniform(9, Draw::Select)
    );
    for position in 0..10_000 {
        let value = rng.uniform(position, Draw::Select);
        assert!((0.0..1.0).contains(&value));
    }
}

fn reference_distribution(logits: &[f32], sampler: &Sampler) -> Result<Vec<f64>, SamplerError> {
    sampler.validate()?;
    if logits.is_empty() || sampler.temperature == Temperature::Greedy {
        return oracle_distribution(logits, sampler);
    }
    let temperature = scaled_temperature(sampler.temperature);
    let (mut order, mut kept) = reference_scaled_distribution(logits, temperature)?;
    apply_raw_truncations(logits, &mut order, &mut kept, &sampler.truncations)?;
    for truncation in &sampler.truncations {
        apply_truncation(truncation, &mut order, &mut kept)?;
    }
    let mut probabilities = vec![0.0_f64; logits.len()];
    for (slot, index) in order.iter().enumerate() {
        probabilities[*index] = kept[slot];
    }
    Ok(probabilities)
}

fn reference_scaled_distribution(
    logits: &[f32],
    temperature: f64,
) -> Result<(Vec<usize>, Vec<f64>), SamplerError> {
    // Only finite logits are candidates. A negative infinity has zero
    // probability and is excluded from the order.
    let mut order: Vec<usize> = (0..logits.len())
        .filter(|index| logits[*index].is_finite())
        .collect();
    if order.is_empty() {
        return Err(SamplerError::AllNaN);
    }
    order.sort_by(|left, right| {
        f64::from(logits[*right])
            .total_cmp(&f64::from(logits[*left]))
            .then_with(|| left.cmp(right))
    });
    let highest = f64::from(logits[order[0]]) / temperature;
    let mut kept = Vec::with_capacity(order.len());
    let mut total = ExactSum::new();
    for index in &order {
        let weight = cr_exp(f64::from(logits[*index]) / temperature - highest);
        if !weight.is_finite() {
            return Err(SamplerError::AllNaN);
        }
        total.add(weight);
        kept.push(weight);
    }
    let total = total.round();
    if total <= 0.0 || !total.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    for weight in &mut kept {
        *weight /= total;
    }
    Ok((order, kept))
}

fn assert_reference_bits(logits: &[f32], sampler: &Sampler) {
    let produced = distribution(logits, sampler).map(|value| {
        value
            .probabilities
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    });
    let expected = reference_distribution(logits, sampler)
        .map(|values| values.into_iter().map(f64::to_bits).collect::<Vec<_>>());
    assert_eq!(
        produced,
        expected,
        "sampler {sampler:?}, row length {}",
        logits.len()
    );
}

fn exact_temperature(rng: &mut SmallRng, case: usize) -> Temperature {
    match case % 9 {
        0 => Temperature::Greedy,
        1 => Temperature::Scaled(f64::MIN_POSITIVE),
        2 => Temperature::Scaled(1e-300),
        3 => Temperature::Scaled(1e300),
        4 => Temperature::Scaled(f64::MAX),
        _ => Temperature::Scaled(rng.random_range(0.1..2.0)),
    }
}

fn exact_stage(rng: &mut SmallRng, kind: usize, vocab: usize) -> Truncation {
    match kind % 10 {
        0 => Truncation::TopK(NonZeroUsize::new(vocab + rng.random_range(0..=vocab)).unwrap()),
        1 => Truncation::TopP([0.00001, 0.95, 0.999999, 1.0][rng.random_range(0..4)]),
        2..=5 => random_probability_truncation(rng, kind % 10),
        6 | 7 => random_floor_truncation(rng, kind % 10),
        8 => Truncation::MinK(rng.random_range(0.0..8.0)),
        _ => Truncation::TopNSigma(rng.random_range(0.0..4.0)),
    }
}

fn exact_logits(rng: &mut SmallRng, vocab: usize, case: usize) -> Vec<f32> {
    match case % 14 {
        0 => pattern_logits(vocab, &[0.0, 1.0, 2.0, 3.0]),
        1 => pattern_logits(vocab, &[f32::NAN, f32::NEG_INFINITY, f32::INFINITY]),
        2 => {
            let mut row = vec![f32::NAN; vocab];
            row[vocab / 2] = 3.0;
            row
        }
        3 => vec![7.0; vocab],
        4 => pattern_logits(vocab, &[0.0, -0.0]),
        5 => (0..vocab)
            .map(|i| {
                if i == vocab / 2 {
                    0.0
                } else {
                    -rng.random_range(50.0..=1000.0)
                }
            })
            .collect(),
        _ => exact_spread_logits(rng, vocab, case % 14),
    }
}

fn exact_spread_logits(rng: &mut SmallRng, vocab: usize, kind: usize) -> Vec<f32> {
    match kind {
        6 => (0..vocab)
            .map(|_| 1.0 + rng.random_range(-1e-6_f32..1e-6))
            .collect(),
        7 => model_logits(rng, vocab),
        8 => pattern_logits(
            vocab,
            &[
                f32::MAX,
                f32::MIN,
                f32::from_bits(f32::MAX.to_bits() - 1),
                f32::from_bits(f32::MIN.to_bits() - 1),
            ],
        ),
        9 => pattern_logits(
            vocab,
            &[f32::NAN, 2.0, f32::NEG_INFINITY, f32::INFINITY, -1.0],
        ),
        10 => random_bit_logits(rng, vocab),
        11 => (0..vocab)
            .map(|_| -f32::from_bits(rng.random_range(1..=0x007f_ffff)))
            .collect(),
        _ => random_logits(rng, vocab),
    }
}

fn model_logits(rng: &mut SmallRng, vocab: usize) -> Vec<f32> {
    let mut row: Vec<f32> = (0..vocab).map(|_| rng.random_range(-15.0..0.0)).collect();
    for _ in 0..8 {
        row[rng.random_range(0..vocab)] = rng.random_range(20.0..30.0);
    }
    row
}

fn exact_case(rng: &mut SmallRng, case: usize, vocab: usize) {
    let logits = exact_logits(rng, vocab, case);
    let sampler = Sampler {
        temperature: exact_temperature(rng, case / 14),
        truncations: (0..case % 5)
            .map(|slot| exact_stage(rng, case / 5 + slot, vocab))
            .collect(),
    };
    assert_reference_bits(&logits, &sampler);
}

#[test]
fn fast_sampler_matches_the_reference_bit_for_bit() {
    let mut rng = SmallRng::seed_from_u64(0x6578_6163_745f_7635);
    for case in 0..200_000 {
        let vocab = rng.random_range(1..=64);
        exact_case(&mut rng, case, vocab);
    }
    for case in 0..240 {
        let vocab = rng.random_range(1_000..=300_000);
        exact_case(&mut rng, case, vocab);
    }
}

#[test]
fn reference_bits_cover_raw_positions_and_first_stages() {
    let mut rng = SmallRng::seed_from_u64(0x7261_775f_7374_6167);
    let logits = model_logits(&mut rng, 64);
    for kind in 0..10 {
        let first = exact_stage(&mut rng, kind, logits.len());
        assert_reference_bits(&logits, &Sampler::temperature(0.8).then(first));
        for raw in [Truncation::TopNSigma(1.0), Truncation::MinK(3.0)] {
            for position in 0..4 {
                let mut stages = vec![first, Truncation::TopP(0.999999), Truncation::Typical(0.9)];
                stages.insert(position, raw);
                assert_reference_bits(
                    &logits,
                    &Sampler {
                        temperature: Temperature::Scaled(0.8),
                        truncations: stages,
                    },
                );
            }
        }
    }
}

#[test]
fn reference_bits_cover_invalid_options_and_empty_rows() {
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_reference_bits(&[], &Sampler::temperature(temperature));
        assert_reference_bits(&[1.0], &Sampler::temperature(temperature));
    }
    let mut rng = SmallRng::seed_from_u64(123);
    for kind in 1..10 {
        let stage = match exact_stage(&mut rng, kind, 1) {
            Truncation::TopP(_) => Truncation::TopP(f64::NAN),
            other => invalid_exact_stage(other),
        };
        assert_reference_bits(&[], &Sampler::greedy().then(stage));
        assert_reference_bits(&[1.0], &Sampler::temperature(0.8).then(stage));
    }
    assert_reference_bits(&[], &Sampler::temperature(1.0));
    assert_reference_bits(&[], &Sampler::greedy());
}

fn invalid_exact_stage(stage: Truncation) -> Truncation {
    match stage {
        Truncation::MinP(_) => Truncation::MinP(-1.0),
        Truncation::TopA(_) => Truncation::TopA(f64::NAN),
        Truncation::TailFree(_) => Truncation::TailFree(2.0),
        Truncation::Typical(_) => Truncation::Typical(0.0),
        Truncation::Epsilon(_) => Truncation::Epsilon(f64::INFINITY),
        Truncation::Eta(_) => Truncation::Eta(-1.0),
        Truncation::MinK(_) => Truncation::MinK(-1.0),
        _ => Truncation::TopNSigma(f64::NAN),
    }
}

fn model_reference_bits(vocab: usize) {
    let mut rng = SmallRng::seed_from_u64(0x6d6f_6465_6c5f_7635);
    for _ in 0..4 {
        let logits = model_logits(&mut rng, vocab);
        for stage in [
            Truncation::TopP(0.95),
            Truncation::TopK(NonZeroUsize::new(40).unwrap()),
        ] {
            assert_reference_bits(&logits, &Sampler::temperature(0.8).then(stage));
        }
    }
}

#[test]
fn model_rows_32k_match_reference_bits() {
    model_reference_bits(32_768);
}

#[test]
fn model_rows_248320_match_reference_bits() {
    model_reference_bits(248_320);
}

fn pattern_logits(vocab: usize, pattern: &[f32]) -> Vec<f32> {
    (0..vocab).map(|i| pattern[i % pattern.len()]).collect()
}

fn random_bit_logits(rng: &mut SmallRng, vocab: usize) -> Vec<f32> {
    (0..vocab).map(|_| f32::from_bits(rng.random())).collect()
}

#[test]
fn head_path_proves_the_total_and_first_stage_before_truncating() {
    let mut logits = vec![-80.0; 8192];
    logits[0] = 0.0;
    logits[1..=1024].fill(-38.0);
    logits[8190] = f32::NAN;
    logits[8191] = f32::INFINITY;
    let mut scratch = SamplerScratch::default();
    let expected = logits
        .iter()
        .filter(|x| x.is_finite())
        .map(|x| cr_exp(f64::from(*x)))
        .sum::<ExactSum>()
        .round();
    for (stage, keep) in [
        (Truncation::TopK(NonZeroUsize::new(2).unwrap()), 2),
        (Truncation::TopP(0.95), 1),
        (Truncation::MinP(0.1), 1),
        (Truncation::TopA(0.1), 1),
        (Truncation::Epsilon(0.1), 1),
        (Truncation::TopK(NonZeroUsize::new(4096).unwrap()), 4096),
        (Truncation::TopK(NonZeroUsize::new(8192).unwrap()), 8190),
        (Truncation::MinP(1e-30), 1025),
        (Truncation::TopA(1e-30), 1025),
        (Truncation::Epsilon(1e-30), 1025),
    ] {
        let head = scratch.fast_total(&logits, 1.0).unwrap();
        assert_eq!(head.total.to_bits(), expected.to_bits());
        assert!(head.total > 1.0);
        assert_eq!(scratch.packed.len(), 1025);
        assert_eq!(scratch.grow_for_stage(&logits, head, &stage), Some(keep));
        assert_reference_bits(&logits, &Sampler::temperature(1.0).then(stage));
    }
    assert_reference_bits(
        &[0.0, -1.0, -41.0],
        &Sampler::temperature(1.0).then(Truncation::TopP(0.95)),
    );
    assert!(scratch
        .fast_total(&[f32::MAX, f32::MIN], f64::MIN_POSITIVE)
        .is_none());
}

#[test]
fn complete_head_renormalizes_even_when_top_p_keeps_every_token() {
    let mut logits = vec![f32::NEG_INFINITY; 32_769];
    logits[..49].fill(0.0);
    let stage = Truncation::TopP(1.0);
    let mut scratch = SamplerScratch::default();
    let head = scratch.fast_total(&logits, 1.0).unwrap();
    assert_eq!(scratch.grow_for_stage(&logits, head, &stage), Some(49));
    // The rounded exact sum of 49 copies of 1/49 is just below one.
    let sampler = Sampler::temperature(1.0).then(stage);
    let result = distribution(&logits, &sampler).unwrap();
    assert_ne!(result.probabilities()[0], 1.0 / 49.0);
    assert_reference_bits(&logits, &sampler);
}

#[test]
fn head_keep_distinguishes_last_slot_from_unreached_mass() {
    assert_eq!(head_keep(&Truncation::TopP(0.7), &[0.4, 0.3], 3), Some(2));
    assert_eq!(head_keep(&Truncation::TopP(0.8), &[0.4, 0.3], 3), None);
    assert_eq!(head_keep(&Truncation::TopP(0.8), &[0.4, 0.3], 2), Some(2));
    assert_eq!(
        head_keep(&Truncation::MinP(f64::from_bits(1)), &[0.4, 0.3], 3),
        None
    );
}

#[test]
fn radix_order_matches_total_cmp_with_ties_and_signed_zeros() {
    let logits = pattern_logits(
        1024,
        &[
            -0.0,
            0.0,
            f32::MIN,
            f32::MAX,
            1.0,
            -1.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    );
    let mut scratch = SamplerScratch::default();
    scratch.full_row(&logits, 1.0).unwrap();
    let (order, _) = reference_scaled_distribution(&logits, 1.0).unwrap();
    assert_eq!(scratch.order, order);
    scratch.full_row(&[3.0; 1024], 1.0).unwrap();
    assert_eq!(scratch.order, (0..1024).collect::<Vec<_>>());
}

#[test]
fn workers_return_each_row_in_order() {
    let mut rng = SmallRng::seed_from_u64(0x776f_726b_6572_7335);
    let rows: Vec<Vec<f32>> = (0..7).map(|_| model_logits(&mut rng, 4096)).collect();
    let samplers = [
        Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        Sampler::temperature(0.8),
        Sampler::temperature(0.0),
    ];
    let inputs: Vec<SamplerRow<'_>> = rows
        .iter()
        .enumerate()
        .map(|(index, logits)| SamplerRow {
            logits,
            sampler: &samplers[index % samplers.len()],
        })
        .collect();
    let workers = SamplerWorkers::new(NonZeroUsize::new(3).unwrap()).unwrap();
    let expected: Vec<_> = inputs
        .iter()
        .map(|row| distribution(row.logits, row.sampler))
        .collect();
    for _ in 0..3 {
        assert_eq!(workers.distributions(&inputs), expected);
    }
}

#[test]
fn model_rows_near_binade_boundaries_match_reference_bits() {
    for boundary in [2.0_f64, 4.0] {
        for offset in [-0.00001, 0.00001] {
            let logits = binade_boundary_logits(boundary + offset);
            let (_, weights) = reference_scaled_distribution(&logits, 1.0).unwrap();
            let total = 1.0 / weights[0];
            assert_eq!(total < boundary, offset < 0.0);
            for sampler in [
                Sampler::temperature(1.0),
                Sampler::temperature(1.0).then(Truncation::TopP(0.999999)),
                Sampler::temperature(1.0).then(Truncation::TopK(NonZeroUsize::new(2048).unwrap())),
            ] {
                assert_reference_bits(&logits, &sampler);
            }
        }
    }
}

fn binade_boundary_logits(total: f64) -> Vec<f32> {
    let mut rng = SmallRng::seed_from_u64(0x6269_6e61_6465_7635);
    let mut row: Vec<f32> = (0..32_768)
        .map(|_| rng.random_range(-35.0..-20.0))
        .collect();
    let peak_count = total.floor() as usize;
    row[..peak_count].fill(0.0);
    row[peak_count] = (total - peak_count as f64).ln() as f32;
    row
}

#[test]
fn dense_rows_and_head_growth_match_reference_bits() {
    let mut rng = SmallRng::seed_from_u64(0x6772_6f77_6865_6164);
    let dense: Vec<f32> = (0..32_768).map(|_| rng.random_range(-1.0..=0.0)).collect();
    let spread: Vec<f32> = (0..32_768).map(|i| -(i as f32) * 0.001).collect();
    for logits in [&dense, &spread] {
        for sampler in [
            Sampler::temperature(0.8),
            Sampler::temperature(0.8).then(Truncation::TopP(0.999999)),
            Sampler::temperature(0.8).then(Truncation::TopK(NonZeroUsize::new(8192).unwrap())),
        ] {
            assert_reference_bits(logits, &sampler);
        }
    }
}

#[test]
fn head_grows_for_mass_and_count() {
    let logits: Vec<f32> = (0..32_768).map(|i| -(i as f32) * 0.001).collect();
    let mut scratch = SamplerScratch::default();
    for stage in [
        Truncation::TopP(0.999999),
        Truncation::TopK(NonZeroUsize::new(8192).unwrap()),
    ] {
        let head = scratch.fast_total(&logits, 0.8).unwrap();
        let initial = scratch.packed.len();
        assert!(initial < 8192);
        assert!(scratch.grow_for_stage(&logits, head, &stage).unwrap() >= 8192);
        assert!(scratch.packed.len() > initial);
        assert_reference_bits(&logits, &Sampler::temperature(0.8).then(stage));
    }
}

#[test]
fn workers_match_reference_bits_with_nested_parallel_rows() {
    let mut rng = SmallRng::seed_from_u64(0x7061_7261_6c6c_656c);
    let rows: Vec<Vec<f32>> = (0..7).map(|_| model_logits(&mut rng, 248_320)).collect();
    let samplers = [
        Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        Sampler::temperature(0.8).then(Truncation::TopK(NonZeroUsize::new(40).unwrap())),
        Sampler::temperature(0.8),
        Sampler::temperature(0.8).then(Truncation::Typical(0.9)),
        Sampler::temperature(0.8).then(Truncation::TopNSigma(2.0)),
        Sampler::temperature(0.8)
            .then(Truncation::TopP(0.999999))
            .then(Truncation::Typical(0.9)),
        Sampler::temperature(0.8).then(Truncation::Epsilon(0.001)),
    ];
    let inputs: Vec<_> = rows
        .iter()
        .zip(&samplers)
        .map(|(logits, sampler)| SamplerRow { logits, sampler })
        .collect();
    let expected: Vec<Vec<u64>> = inputs
        .iter()
        .map(|row| {
            reference_distribution(row.logits, row.sampler)
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect()
        })
        .collect();
    for threads in [1, 2, 5, 8] {
        let workers = SamplerWorkers::new(NonZeroUsize::new(threads).unwrap()).unwrap();
        for _ in 0..3 {
            for (actual, expected) in workers.distributions(&inputs).into_iter().zip(&expected) {
                let actual: Vec<_> = actual
                    .unwrap()
                    .probabilities()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                assert_eq!(&actual, expected, "worker count {threads}");
            }
        }
    }
}

#[test]
fn parallel_scratch_discards_cached_weights_after_fallback() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let mut logits = vec![-1.0; 65_537];
        logits[0] = 0.0;
        logits[65_536] = f32::MIN;
        for temperature in [0.8, f64::MIN_POSITIVE, 1e300, 0.8] {
            assert_reference_bits(
                &logits,
                &Sampler::temperature(temperature).then(Truncation::TopP(0.95)),
            );
        }
        logits[0] = f32::MAX;
        assert_reference_bits(
            &logits,
            &Sampler::temperature(f64::MIN_POSITIVE).then(Truncation::TopP(0.95)),
        );
        logits.fill(f32::NAN);
        assert_reference_bits(&logits, &Sampler::temperature(0.8));
        logits[100] = -0.0;
        logits[200] = 0.0;
        assert_reference_bits(&logits, &Sampler::temperature(0.8));
    });
}

#[test]
fn vocabulary_permutations_preserve_probability_bits() {
    use rand::seq::SliceRandom;
    let mut rng = SmallRng::seed_from_u64(0x7065_726d_7574_6573);
    let logits: Vec<f32> = (0..32_769).map(|i| -(i as f32) / 4096.0).collect();
    let samplers = [
        Sampler::temperature(0.8),
        Sampler::temperature(0.8).then(Truncation::TopK(NonZeroUsize::new(4000).unwrap())),
        Sampler::temperature(0.8)
            .then(Truncation::TopP(0.95))
            .then(Truncation::MinP(0.01)),
        Sampler::temperature(0.8).then(Truncation::TopA(0.3)),
        Sampler::temperature(0.8).then(Truncation::Epsilon(0.0001)),
        Sampler::temperature(0.8)
            .then(Truncation::Typical(0.9))
            .then(Truncation::Eta(0.0001)),
        Sampler::temperature(0.8).then(Truncation::TailFree(0.9)),
        Sampler::temperature(0.8).then(Truncation::TopNSigma(2.0)),
        Sampler::temperature(0.8).then(Truncation::MinK(3.0)),
    ];
    let mut permutation: Vec<_> = (0..logits.len()).collect();
    for sampler in samplers {
        let expected = distribution(&logits, &sampler).unwrap();
        for _ in 0..3 {
            permutation.shuffle(&mut rng);
            let shuffled: Vec<_> = permutation.iter().map(|i| logits[*i]).collect();
            let actual = distribution(&shuffled, &sampler).unwrap();
            for (new, old) in permutation.iter().enumerate() {
                assert_eq!(
                    actual.probabilities[new].to_bits(),
                    expected.probabilities[*old].to_bits(),
                    "{sampler:?}, token {old}"
                );
            }
            assert_reference_bits(&shuffled, &sampler);
        }
    }
}

#[test]
fn categorical_scan_uses_rounded_exact_prefixes() {
    let half_ulp = f64::EPSILON / 4.0;
    let probabilities = vec![0.5, half_ulp, half_ulp, 0.5 - 2.0 * half_ulp];
    let distribution = Distribution::from_probabilities(probabilities.clone()).unwrap();
    assert_eq!(distribution.probabilities(), probabilities);
    assert_eq!(select_with(&distribution, 0.5), Ok(2));
    assert_eq!(select_with(&distribution, 0.5_f64.next_up()), Ok(3));
    assert_eq!(select_with(&distribution, 1.0), Ok(3));
}

#[test]
fn logarithmic_truncation_chains_match_fp64_oracle() {
    let mut rng = SmallRng::seed_from_u64(0x6c6f_675f_6368_6169);
    for _ in 0..1_000 {
        let logits = random_logits(&mut rng, 64);
        let sampler = Sampler {
            temperature: Temperature::Scaled(0.8),
            truncations: vec![
                Truncation::Typical(0.9),
                Truncation::Eta(0.05),
                Truncation::Typical(0.7),
            ],
        };
        let actual = distribution(&logits, &sampler).unwrap();
        let expected = oracle_distribution(&logits, &sampler).unwrap();
        for (actual, expected) in actual.probabilities().iter().zip(&expected) {
            assert!((actual - expected).abs() <= 1e-12);
        }
        let uniform = rng.random::<f64>();
        assert_eq!(
            select_with(&actual, uniform).ok(),
            oracle_select(&expected, uniform)
        );
    }
}

fn mpfr_surprise(probability: f64) -> f64 {
    -rug::Float::with_val(53, probability).ln().to_f64()
}

fn mpfr_mirostat_candidates(source: &[f64], maximum: f64) -> Vec<f64> {
    let mut kept: Vec<_> = source
        .iter()
        .map(|&p| {
            if p > 0.0 && mpfr_surprise(p) <= maximum {
                p
            } else {
                0.0
            }
        })
        .collect();
    if kept.iter().all(|p| *p == 0.0) {
        let peak = source.iter().copied().fold(0.0_f64, f64::max);
        let index = source.iter().position(|p| *p == peak).unwrap();
        kept[index] = peak;
    }
    let sum = mpfr_sum(kept.iter().copied());
    for p in &mut kept {
        *p /= sum;
    }
    kept
}

#[test]
fn mirostat_chain_matches_mpfr_surprise_and_state_bits() {
    let target = Distribution::from_probabilities(vec![0.5, 0.25, 0.125, 0.1, 0.025]).unwrap();
    let config = MirostatConfig {
        target_surprise: 1.2,
        learning_rate: 0.15,
    };
    let mut state = MirostatState::new(config);
    let mut maximum = state.maximum_surprise();
    let rng = SamplerRng::new(0x6d69_726f_6c6f_6700);
    for position in 0..1_000 {
        let expected = mpfr_mirostat_candidates(target.probabilities(), maximum);
        let token = oracle_select(&expected, rng.uniform(position, Draw::Select)).unwrap();
        assert_eq!(state.select(&target, rng, position).unwrap(), token);
        maximum -= config.learning_rate
            * (mpfr_surprise(target.probability(token).unwrap()) - config.target_surprise);
        maximum = maximum.max(f64::EPSILON);
        assert_eq!(state.maximum_surprise().to_bits(), maximum.to_bits());
    }
}

#[test]
fn mirostat_filter_matches_mpfr_at_surprise_boundaries() {
    let peak = f64::from_bits(0x3fe1_9531_4f6b_5be2);
    let tail = 1.0 - peak;
    let source = [
        peak,
        tail * 0.5,
        tail * 0.25,
        tail * 0.125,
        tail * 0.125,
        0.0,
    ];
    let config = MirostatConfig {
        target_surprise: 1.2,
        learning_rate: 0.15,
    };
    for probability in &source[..5] {
        let boundary = mpfr_surprise(*probability).to_bits();
        for bits in boundary - 1..=boundary + 1 {
            let maximum = f64::from_bits(bits);
            let state = MirostatState::from_parts(config, maximum).unwrap();
            let (actual, _, _) = state.mirostat_candidates(&source);
            for (p, kept) in source.iter().zip(actual) {
                assert_eq!(kept > 0.0, *p > 0.0 && mpfr_surprise(*p) <= maximum);
            }
        }
    }
}

#[test]
fn mirostat_observed_surprise_matches_mpfr_at_rounding_boundary() {
    let peak = f64::from_bits(0x3fe1_9531_4f6b_5be2);
    let target = Distribution::from_probabilities(vec![peak, 1.0 - peak]).unwrap();
    let surprise = mpfr_surprise(peak);
    let config = MirostatConfig {
        target_surprise: surprise,
        learning_rate: 1.0,
    };
    let mut state = MirostatState::from_parts(config, surprise).unwrap();
    assert_eq!(state.select(&target, SamplerRng::new(0), 0).unwrap(), 0);
    assert_eq!(state.maximum_surprise().to_bits(), surprise.to_bits());
}

fn mpfr_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = rug::Float::new(2098);
    for value in values {
        sum += value;
    }
    sum.to_f64()
}

fn mpfr_entropy(probabilities: &[f64]) -> f64 {
    mpfr_sum(
        probabilities
            .iter()
            .copied()
            .filter(|p| *p > 0.0)
            .map(|p| p * mpfr_surprise(p)),
    )
}

fn assert_mpfr_truncation_bits(source: &[f64], stage: Truncation, expected_slots: &[usize]) {
    assert_eq!(mpfr_sum(source.iter().copied()), 1.0);
    let mut order = (0..source.len()).collect();
    let mut kept = source.to_vec();
    apply_truncation(&stage, &mut order, &mut kept).unwrap();
    assert_eq!(order, expected_slots);
    let total = mpfr_sum(expected_slots.iter().map(|&slot| source[slot]));
    let expected: Vec<_> = expected_slots
        .iter()
        .map(|&slot| {
            (rug::Float::with_val(53, source[slot]) / total)
                .to_f64()
                .to_bits()
        })
        .collect();
    let actual: Vec<_> = kept.into_iter().map(f64::to_bits).collect();
    assert_eq!(actual, expected);
}

#[test]
fn typical_mpfr_score_ties_keep_slot_order_and_probability_bits() {
    for bits in [
        [
            0x3fe3_27af_6d2f_0e48,
            0x3fd0_741f_3213_19b3,
            0x3fc2_7903_e71d_937a,
        ],
        [
            0x3fe3_4470_8223_674f,
            0x3fd0_8e51_0068_9608,
            0x3fc1_d19b_f6a1_36b4,
        ],
    ] {
        let probabilities = bits.map(f64::from_bits);
        let target = mpfr_entropy(&probabilities);
        assert_eq!(entropy(&probabilities).to_bits(), target.to_bits());
        let scores = probabilities.map(|p| (mpfr_surprise(p) - target).abs());
        assert_eq!(scores[0].to_bits(), scores[1].to_bits());
        assert!(scores[2] > scores[0]);
        for (mass, slots) in [
            (probabilities[0], &[0][..]),
            (probabilities[0].next_up(), &[0, 1][..]),
        ] {
            assert_eq!(typical_select(&probabilities, mass), slots);
            assert_mpfr_truncation_bits(&probabilities, Truncation::Typical(mass), slots);
        }
    }
}

#[test]
fn typical_mpfr_scores_one_ulp_apart_pin_kept_tokens_and_probability_bits() {
    let probabilities = [
        0x3fec_cccc_cccc_cccd,
        0x3fa9_9999_9999_999b,
        0x3fa9_9999_9999_9999,
    ]
    .map(f64::from_bits);
    let target = mpfr_entropy(&probabilities);
    assert_eq!(entropy(&probabilities).to_bits(), target.to_bits());
    let scores = probabilities.map(|p| (mpfr_surprise(p) - target).abs());
    assert!(scores[0] < scores[1]);
    assert_eq!(scores[1].next_up().to_bits(), scores[2].to_bits());
    for (mass, slots) in [
        (probabilities[0], &[0][..]),
        (probabilities[0].next_up(), &[0, 1][..]),
        (
            mpfr_sum(probabilities[..2].iter().copied()).next_up(),
            &[0, 1, 2][..],
        ),
    ] {
        assert_eq!(typical_select(&probabilities, mass), slots);
        assert_mpfr_truncation_bits(&probabilities, Truncation::Typical(mass), slots);
    }
}

#[test]
fn eta_mpfr_entropy_boundary_pins_kept_tokens_and_probability_bits() {
    let probabilities = [
        0x3fe0_d8bf_6f10_20f0,
        0x3fd1_80f0_6513_6982,
        0x3fc9_9b21_7998_a93c,
    ]
    .map(f64::from_bits);
    let target = mpfr_entropy(&probabilities);
    assert_eq!(entropy(&probabilities).to_bits(), target.to_bits());
    let exponential = rug::Float::with_val(53, -target).exp().to_f64();
    let boundary = f64::from_bits(0x3fe2_32b2_0072_f0c1);
    for (floor, offset, slots) in [
        (boundary.next_down(), -1, &[0, 1][..]),
        (boundary, 0, &[0, 1][..]),
        (boundary.next_up(), 1, &[0][..]),
    ] {
        let root = rug::Float::with_val(53, floor).sqrt().to_f64();
        let threshold = floor.min(root * exponential);
        assert!(threshold < floor);
        assert_eq!(
            threshold.to_bits(),
            probabilities[1].to_bits().wrapping_add_signed(offset)
        );
        assert_eq!(
            truncation_keep(&Truncation::Eta(floor), &probabilities),
            Some(slots.len())
        );
        assert_mpfr_truncation_bits(&probabilities, Truncation::Eta(floor), slots);
    }
}

#[test]
fn parallel_odd_chunks_match_reference_bits() {
    let mut rng = SmallRng::seed_from_u64(0x7061_7261_6c6c_656c);
    let mut rows: Vec<_> = [PARALLEL_THRESHOLD + 1, PARALLEL_THRESHOLD * 2 + 19]
        .into_iter()
        .map(|len| model_logits(&mut rng, len))
        .collect();
    rows.push(nonfinite_parallel_row(rows[1].clone()));
    for threads in [1, 2, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| check_parallel_rows(&rows));
    }
}

fn check_parallel_rows(rows: &[Vec<f32>]) {
    let samplers = [
        Sampler::temperature(0.8),
        Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        Sampler::temperature(0.8).then(Truncation::TopK(NonZeroUsize::new(40).unwrap())),
    ];
    for row in rows {
        for sampler in &samplers {
            assert_reference_bits(row, sampler);
        }
    }
}

fn nonfinite_parallel_row(mut row: Vec<f32>) -> Vec<f32> {
    let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    for (value, replacement) in row.iter_mut().step_by(17).zip(values.iter().cycle()) {
        *value = *replacement;
    }
    row
}

#[test]
fn mass_outside_support_is_directional_and_precedes_draw_rounding() {
    let row = |v| Distribution::from_probabilities(v).unwrap();
    let oracle = row(vec![0.5, 0.25, 0.25, 0.0]);
    let subject = row(vec![0.875, 0.0, 0.0, 0.125]);
    assert_eq!(subject.mass_outside_support(&oracle), Ok(0.125));
    assert_eq!(oracle.mass_outside_support(&subject), Ok(0.5));
    assert_eq!(oracle.mass_outside_support(&oracle), Ok(0.0));
    assert!(matches!(
        oracle.mass_outside_support(&row(vec![1.0])),
        Err(SamplerError::RowMismatch { .. })
    ));
    let tiny = 2.0_f64.powi(-55);
    let left = row(vec![1.0, tiny]);
    let right = row(vec![1.0, 0.0]);
    assert_eq!(left.mass_outside_support(&right), Ok(tiny));
    assert_eq!(same_seed_disagreement(&left, &right), Ok(0.0));
}

#[test]
fn same_seed_disagreement_can_be_large_at_small_total_variation() {
    let mut weights = vec![1.0; 1024];
    let uniform = Distribution::from_probabilities(weights.clone()).unwrap();
    weights[0] = 0.0;
    weights[1023] = 2.0;
    let shifted = Distribution::from_probabilities(weights).unwrap();
    assert_eq!(total_variation(&uniform, &shifted).unwrap(), 1.0 / 1024.0);
    assert_eq!(
        same_seed_disagreement(&uniform, &shifted).unwrap(),
        1023.0 / 1024.0
    );
    let single = Distribution::from_probabilities(vec![1.0]).unwrap();
    assert!(matches!(
        same_seed_disagreement(&uniform, &single),
        Err(SamplerError::RowMismatch { .. })
    ));
}

#[test]
fn same_seed_count_matches_direct_selection_over_the_draw_grid() {
    const GRID: u64 = 1 << 53;
    // Selection is monotone in the uniform draw for each fixed distribution.
    // Equal endpoints let the oracle skip a range without computing any CDF.
    fn count(a: &Distribution, b: &Distribution, first: u64, last: u64) -> u64 {
        let pair = |i: u64| {
            let u = i as f64 / GRID as f64;
            (select_with(a, u).unwrap(), select_with(b, u).unwrap())
        };
        let (x, y) = pair(first);
        if (x, y) == pair(last) {
            return if x == y { 0 } else { last - first + 1 };
        }
        let mid = (first + last) / 2;
        count(a, b, first, mid) + count(a, b, mid + 1, last)
    }

    let check = |a: Distribution, b: Distribution| {
        let expected = count(&a, &b, 0, GRID - 1) as f64 / GRID as f64;
        assert_eq!(same_seed_disagreement(&a, &b).unwrap(), expected);
        assert_eq!(same_seed_disagreement(&b, &a).unwrap(), expected);
        assert_eq!(same_seed_disagreement(&a, &a).unwrap(), 0.0);
    };
    let last = Distribution::from_probabilities(vec![0., 0., 1., 0.]).unwrap();
    for row in [
        [0., 1., 0., 0.],
        [f64::from_bits(1), 0., 1., 0.],
        [0.1, 0.2, 0.4, 0.3],
        [1.0, 6.0, 15.0, 0.0],
        [0.5, 2f64.powi(-53), 0.5, 0.],
    ] {
        check(
            Distribution::from_probabilities(row.to_vec()).unwrap(),
            last.clone(),
        );
    }
    let mut rng = SmallRng::seed_from_u64(42);
    for _ in 0..32 {
        let mut row = || {
            Distribution::from_probabilities(
                (0..6)
                    .map(|_| rng.random_range(0..1_000_000) as f64)
                    .collect(),
            )
            .unwrap()
        };
        check(row(), row());
    }
}

#[test]
fn sparse_draw_preserves_ties_errors_and_controller_state() {
    let mut rng = SmallRng::seed_from_u64(57);
    let stream = SamplerRng::new(235);
    let mut state = MirostatState::new(MirostatConfig {
        target_surprise: 1.5,
        learning_rate: 0.2,
    });
    for count in [
        0,
        1,
        19,
        129,
        INITIAL_HEAD - 1,
        INITIAL_HEAD,
        INITIAL_HEAD + 1,
    ] {
        let mut row = vec![f32::NEG_INFINITY; PARALLEL_THRESHOLD + 1];
        for i in 0..count {
            row[i * 31] = [0.0, -0.0, 2.0, -1000.0, 2.0][i % 5];
        }
        row[1] = f32::INFINITY;
        row[2] = f32::NAN;
        for pos in 0..12 {
            let sampler = match pos {
                0 => Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
                1 => Sampler::greedy(),
                2 => Sampler::temperature(0.0),
                3 => Sampler::temperature(1.0),
                _ => random_sampler(&mut rng, count.max(1)),
            };
            let draw = |values: &[f32]| select(&distribution(values, &sampler)?, stream, pos);
            assert_eq!(select_masked(&row, draw), draw(&row));
            let mut expected = state;
            let controlled = |values: &[f32], controller: &mut MirostatState| {
                controller.select(&distribution(values, &sampler)?, stream, pos)
            };
            assert_eq!(
                select_masked(&row, |values| controlled(values, &mut state)),
                controlled(&row, &mut expected)
            );
            assert_eq!(
                state.maximum_surprise().to_bits(),
                expected.maximum_surprise().to_bits()
            );
        }
    }
}
