use super::super::{finite, DraftArchitecture, DraftConfig, DraftError, DraftWeights};
use super::math;
use super::{DraftProposal, DraftRound};
use crate::{distribution, select_draft, Distribution, Sampler, SamplerRng};

pub(super) fn propose(
    config: &DraftConfig,
    weights: &DraftWeights,
    round: &DraftRound,
    sampler: &Sampler,
    rng: SamplerRng,
) -> Result<DraftProposal, DraftError> {
    sampler.validate()?;
    let mut predecessor = round.anchor;
    let mut tokens = Vec::with_capacity(round.rows - 1);
    let mut distributions = Vec::with_capacity(round.rows - 1);
    let hidden = config.dimensions.hidden;
    let vocabulary = config.dimensions.vocabulary;
    for row in 1..round.rows {
        let q = proposal_distribution(
            config,
            weights,
            &round.hidden[row * hidden..(row + 1) * hidden],
            &round.logits[row * vocabulary..(row + 1) * vocabulary],
            predecessor,
            sampler,
        )?;
        let position = round
            .cache
            .position
            .checked_add(row)
            .ok_or(DraftError::Overflow)?;
        predecessor = select_draft(&q, rng, position as u64)?;
        tokens.push(predecessor);
        distributions.push(q);
    }
    Ok(DraftProposal {
        tokens,
        distributions,
    })
}

pub(super) fn proposal_distribution(
    config: &DraftConfig,
    weights: &DraftWeights,
    hidden: &[f32],
    logits: &[f32],
    predecessor: u32,
    sampler: &Sampler,
) -> Result<Distribution, DraftError> {
    let DraftArchitecture::DFlash2(second) = config.architecture else {
        return Ok(distribution(logits, sampler)?);
    };
    let projected = math::linear(
        hidden,
        weights.get("candidate_selector.hidden_projection.weight"),
    )?;
    let predecessor_offset = predecessor as usize * second.selector_rank;
    let predecessor = &weights
        .get("candidate_selector.predecessor_codebook")
        .values[predecessor_offset..predecessor_offset + second.selector_rank];
    let successor = &weights.get("candidate_selector.successor_codebook").values;
    let candidates = top_k(logits, second.selector_top_k);
    let mut scores = vec![f32::NEG_INFINITY; logits.len()];
    for candidate in candidates {
        let offset = candidate * second.selector_rank;
        let adjustment = projected
            .iter()
            .zip(predecessor)
            .zip(&successor[offset..offset + second.selector_rank])
            .map(|((hidden, predecessor), successor)| hidden * predecessor * successor)
            .sum::<f32>();
        let score = logits[candidate] + adjustment;
        finite(&[score])?;
        scores[candidate] = score;
    }
    Ok(distribution(
        &scores,
        &Sampler {
            temperature: sampler.temperature,
            truncations: Vec::new(),
        },
    )?)
}

fn top_k(logits: &[f32], count: usize) -> Vec<usize> {
    let mut tokens = (0..logits.len()).collect::<Vec<_>>();
    // Torch leaves equal-logit candidate order unspecified. Token IDs break ties here.
    tokens.sort_unstable_by(|left, right| {
        logits[*right]
            .total_cmp(&logits[*left])
            .then_with(|| left.cmp(right))
    });
    tokens.truncate(count);
    tokens
}
