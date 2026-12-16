use super::*;

pub(super) fn head_eligible(stages: &[Truncation]) -> bool {
    matches!(
        stages.first(),
        Some(
            Truncation::TopK(_)
                | Truncation::TopP(_)
                | Truncation::MinP(_)
                | Truncation::TopA(_)
                | Truncation::Epsilon(_)
        )
    ) && !stages
        .iter()
        .any(|stage| matches!(stage, Truncation::TopNSigma(_) | Truncation::MinK(_)))
}

pub(super) fn head_keep(first: &Truncation, kept: &[f64], count: usize) -> Option<usize> {
    if kept.is_empty() {
        return None;
    }
    match first {
        Truncation::TopK(k) => {
            let keep = k.get().min(count);
            (keep <= kept.len()).then_some(keep)
        }
        Truncation::TopP(mass) => {
            reached_mass(kept, *mass).or_else(|| (kept.len() == count).then_some(count))
        }
        Truncation::MinP(_) | Truncation::TopA(_) | Truncation::Epsilon(_) => {
            let keep = truncation_keep(first, kept)?;
            (keep < kept.len() || kept.len() == count).then_some(keep)
        }
        _ => None,
    }
}

/// Returns the first rounded exact prefix reaching `mass`, in kept order.
fn reached_mass(kept: &[f64], mass: f64) -> Option<usize> {
    let mut covered = ExactSum::new();
    for (slot, value) in kept.iter().enumerate() {
        covered.add(*value);
        if covered.round() >= mass {
            return Some(slot + 1);
        }
    }
    None
}

pub(super) fn apply_raw_truncations(
    logits: &[f32],
    order: &mut Vec<usize>,
    kept: &mut Vec<f64>,
    truncations: &[Truncation],
) -> Result<(), SamplerError> {
    let mut changed = false;
    for truncation in truncations {
        let keep = match truncation {
            Truncation::TopNSigma(sigmas) => top_n_sigma_keep(logits, order, *sigmas),
            Truncation::MinK(tau) => min_k_keep(logits, order, *tau),
            _ => continue,
        };
        order.truncate(keep.max(1));
        kept.truncate(order.len());
        changed = true;
    }
    if changed {
        renormalize(kept)?;
    }
    Ok(())
}

pub(super) fn apply_truncation(
    truncation: &Truncation,
    order: &mut Vec<usize>,
    kept: &mut Vec<f64>,
) -> Result<(), SamplerError> {
    if matches!(truncation, Truncation::TopNSigma(_) | Truncation::MinK(_)) {
        return Ok(());
    }
    if let Some(keep) = truncation_keep(truncation, kept) {
        let keep = keep.max(1);
        order.truncate(keep);
        kept.truncate(keep);
        renormalize(kept)?;
        return Ok(());
    }
    if let Truncation::Typical(mass) = truncation {
        let selected = typical_select(kept, *mass);
        let mut next_order = Vec::with_capacity(selected.len());
        let mut next_kept = Vec::with_capacity(selected.len());
        for slot in selected {
            next_order.push(order[slot]);
            next_kept.push(kept[slot]);
        }
        *order = next_order;
        *kept = next_kept;
        renormalize(kept)?;
    }
    Ok(())
}

pub(super) fn truncation_keep(truncation: &Truncation, kept: &[f64]) -> Option<usize> {
    match truncation {
        Truncation::TopK(count) => Some(count.get().min(kept.len())),
        Truncation::TopP(mass) => Some(prefix_reaching_mass(kept, *mass)),
        Truncation::MinP(fraction) => Some(threshold_keep(kept, fraction * kept[0])),
        Truncation::TopA(fraction) => Some(threshold_keep(kept, fraction * kept[0] * kept[0])),
        Truncation::Epsilon(floor) => Some(threshold_keep(kept, *floor)),
        Truncation::Eta(floor) => {
            let entropy = entropy(kept);
            Some(threshold_keep(
                kept,
                floor.min(floor.sqrt() * cr_exp(-entropy)),
            ))
        }
        Truncation::TailFree(share) => Some(tail_free_keep(kept, *share)),
        Truncation::TopNSigma(_) | Truncation::MinK(_) | Truncation::Typical(_) => None,
    }
}

pub(super) fn renormalize(kept: &mut [f64]) -> Result<(), SamplerError> {
    let total = kept.iter().copied().sum::<ExactSum>().round();
    if total <= 0.0 || !total.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    for value in kept {
        *value /= total;
    }
    Ok(())
}

/// Returns the entropy of a normalized distribution in nats.
pub(super) fn entropy(kept: &[f64]) -> f64 {
    kept.iter()
        .filter(|value| **value > 0.0)
        .map(|value| -value * cr_log(*value))
        .sum::<ExactSum>()
        .round()
}

/// Returns how many leading entries have probability at least `floor`.
///
/// The input is sorted descending, so the survivors are always a prefix.
fn threshold_keep(kept: &[f64], floor: f64) -> usize {
    kept.iter().take_while(|value| **value >= floor).count()
}

/// Returns the shortest rounded exact prefix reaching `mass`, in kept order.
fn prefix_reaching_mass(kept: &[f64], mass: f64) -> usize {
    let mut covered = ExactSum::new();
    for (count, value) in kept.iter().enumerate() {
        covered.add(*value);
        if covered.round() >= mass {
            return count + 1;
        }
    }
    kept.len()
}

/// Returns how many leading raw logits lie within `sigmas` of the highest.
///
/// Mean and variance sums run in the fixed descending-logit order.
///
/// The standard deviation is the population figure over the surviving
/// candidates, which is what llama.cpp computes. The paper's reference code
/// uses the sample figure over the whole vocabulary instead. At a vocabulary
/// this size the two differ by about four parts in a million, which no decode
/// run would notice but an exhaustive oracle would.
fn top_n_sigma_keep(logits: &[f32], order: &[usize], sigmas: f64) -> usize {
    if order.len() < 2 {
        return order.len();
    }
    let count = order.len() as f64;
    let mean: f64 = order
        .iter()
        .map(|index| f64::from(logits[*index]))
        .sum::<f64>()
        / count;
    let variance: f64 = order
        .iter()
        .map(|index| {
            let value = f64::from(logits[*index]) - mean;
            value * value
        })
        .sum::<f64>()
        / count;
    let deviation = variance.sqrt();
    if !deviation.is_finite() {
        return order.len();
    }
    let cut = f64::from(logits[order[0]]) - sigmas * deviation;
    order
        .iter()
        .take_while(|index| f64::from(logits[**index]) >= cut)
        .count()
        .max(1)
}

/// Returns the tail-free prefix length for share `z`, accumulating in kept order.
///
/// Position one is always kept and the last position is always dropped, which
/// is what the surviving reference implementation does. A row too short to
/// have a second difference keeps every candidate, because the criterion is
/// undefined there rather than maximally aggressive.
fn tail_free_keep(kept: &[f64], share: f64) -> usize {
    let count = kept.len();
    if count < 3 {
        return count;
    }
    let mut second = Vec::with_capacity(count - 2);
    let mut total = ExactSum::new();
    for slot in 0..count - 2 {
        let value = (kept[slot] - 2.0 * kept[slot + 1] + kept[slot + 2]).abs();
        total.add(value);
        second.push(value);
    }
    let total = total.round();
    if total <= 0.0 || !total.is_finite() {
        return count;
    }
    let mut covered = ExactSum::new();
    let mut keep = 1;
    for value in second {
        covered.add(value / total);
        // The comparison keeps equality, so a share of exactly `z` survives.
        if covered.round() <= share {
            keep += 1;
        } else {
            break;
        }
    }
    keep
}

/// Returns how many leading raw logits Min-k keeps for `tau`.
///
/// Logit arithmetic and rank comparisons run in the fixed descending-logit order.
///
/// Min-k, Ding et al. Finds the sharpest relative drop in the sorted logits,
/// weighting each gap by its rank so an early cliff wins, and falls back to a
/// rank proportional to the logit range when the row is nearly flat. Like
/// top-n-sigma it runs before temperature and is exactly temperature
/// invariant, because scaling every logit scales the gaps and the range alike.
fn min_k_keep(logits: &[f32], order: &[usize], tau: f64) -> usize {
    if order.len() < 2 {
        return order.len();
    }
    let highest = f64::from(logits[order[0]]);
    let lowest = f64::from(logits[order[order.len() - 1]]);
    let range = highest - lowest + 1e-8;
    if !range.is_finite() || range <= 0.0 {
        return order.len();
    }
    let mut cliff = 1;
    let mut best = f64::NEG_INFINITY;
    for rank in 1..order.len() {
        let gap = f64::from(logits[order[rank - 1]]) - f64::from(logits[order[rank]]);
        let weighted = (gap / range) / rank as f64;
        // Ties go to the lowest rank, so compare strictly.
        if weighted > best {
            best = weighted;
            cliff = rank;
        }
    }
    let fallback = (tau / range).floor();
    let fallback = if fallback.is_finite() && fallback >= 0.0 {
        (fallback as usize).min(order.len())
    } else {
        order.len()
    };
    cliff.max(fallback).clamp(1, order.len())
}

/// Returns the candidate slots locally typical sampling keeps, in descending
/// probability order. Cumulative mass follows ascending typicality score order.
pub(super) fn typical_select(kept: &[f64], mass: f64) -> Vec<usize> {
    let target = entropy(kept);
    let mut scored: Vec<(usize, f64)> = kept
        .iter()
        .enumerate()
        .map(|(slot, value)| (slot, ((-cr_log(*value)) - target).abs()))
        .collect();
    scored.sort_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut covered = ExactSum::new();
    let mut selected = Vec::new();
    for (slot, _) in scored {
        selected.push(slot);
        covered.add(kept[slot]);
        if covered.round() >= mass {
            break;
        }
    }
    // Restore descending probability order so the rest of the pipeline and the
    // token scan see the same convention as every other stage.
    selected.sort_unstable();
    selected
}
