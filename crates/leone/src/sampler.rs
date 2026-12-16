//! Provides exact sampling and speculative verification.
//!
//! This module implements the `leone-sampler-2` definition.
//! Weight bits depend only on the inputs: CORE-MATH exp rounds correctly to binary64.
//! Exact fixed-point sums round once, so normalizers are independent of summation order.
//! CORE-MATH log makes Mirostat, typical, and eta platform independent for fixed
//! inputs, configuration, state, and random draws. Entropy also uses exact sums.
//! Top-n-sigma mean and variance retain fixed descending-logit summation order.
//! Prefix filters, tie rules, and token selection retain their specified scan orders.
//!
//! The speculative rule follows Leviathan et al. and Chen et al. Accept a
//! drafted token with probability `min(1, p(x) / q(x))`. On rejection, sample
//! from `normalize(max(p - q, 0))`. The emitted distribution then equals the
//! target distribution exactly, for any drafter.

use rayon::prelude::*;
use std::cell::RefCell;
use std::num::NonZeroUsize;
use thiserror::Error;

mod binned_sum;
pub(crate) mod cr_exp;
pub(crate) mod cr_log;
mod exact_sum;
mod scratch;
mod truncation;
use binned_sum::BinnedSum;
use cr_exp::{
    batch::{exp_batch, LANES},
    cr_exp,
};
use cr_log::cr_log;
use exact_sum::ExactSum;
use scratch::*;
use truncation::*;

/// An invalid sampler configuration or input.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SamplerError {
    #[error("logit row is empty")]
    EmptyRow,
    #[error("logit rows differ: target has {target} entries, draft has {draft}")]
    RowMismatch { target: usize, draft: usize },
    #[error("token {token} is outside a vocabulary of {vocab}")]
    TokenOutOfRange { token: u32, vocab: usize },
    #[error("temperature must be finite and greater than zero")]
    Temperature,
    #[error("the {stage} parameter is outside its valid range")]
    Truncation { stage: &'static str },
    #[error("every logit is non-finite, so no token can be sampled")]
    AllNaN,
    #[error("probabilities must be finite, nonnegative, and have positive mass")]
    InvalidDistribution,
    #[error("the Mirostat target must be finite and greater than zero")]
    MirostatTarget,
    #[error("the Mirostat state must be finite and greater than zero")]
    MirostatState,
    #[error("the Mirostat learning rate must be finite and in (0, 1]")]
    MirostatLearningRate,
    #[error("the sampler worker threads could not start")]
    Workers,
}

/// How logits are scaled before sampling.
///
/// `Greedy` is not temperature zero. It is a separate variant because dividing
/// by zero has no meaning, and because greedy needs no random draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Temperature {
    Greedy,
    Scaled(f64),
}

/// The purpose of one random draw.
///
/// Each purpose has its own stream at a given position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Draw {
    /// The uniform value compared against an acceptance ratio.
    Accept,
    /// The uniform value that selects a token from a distribution.
    Select,
    /// The independent uniform value that samples a proposal distribution.
    Draft,
}

/// A counter-based random stream for sampling.
///
/// A draw is a pure function of the seed, the position, and the purpose.
/// Rejecting a draft leaves later draws at their original positions.
/// Draft and target draws can still select different tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerRng {
    seed: u64,
}

impl SamplerRng {
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    pub const fn seed(self) -> u64 {
        self.seed
    }

    /// Returns a uniform value in `[0, 1)` for one position and purpose.
    pub const fn uniform(self, position: u64, draw: Draw) -> f64 {
        let purpose = match draw {
            Draw::Accept => 0x9e37_79b9_7f4a_7c15,
            Draw::Select => 0xbf58_476d_1ce4_e5b9,
            Draw::Draft => 0x94d0_49bb_1331_11eb,
        };
        let mixed = splitmix64(self.seed ^ splitmix64(position ^ purpose));
        // SplitMix64 permutes the seeds. Each grid point has 2^11 preimages.
        (mixed >> 11) as f64 / DRAW_COUNT as f64
    }
}

/// The fixed parameters for Mirostat v2.
///
/// `target_surprise` is measured in nats. `learning_rate` is in `(0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirostatConfig {
    target_surprise: f64,
    learning_rate: f64,
}

impl MirostatConfig {
    /// Checks one Mirostat v2 controller configuration.
    pub fn new(target_surprise: f64, learning_rate: f64) -> Result<Self, SamplerError> {
        if !target_surprise.is_finite() || target_surprise <= 0.0 {
            return Err(SamplerError::MirostatTarget);
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate > 1.0 {
            return Err(SamplerError::MirostatLearningRate);
        }
        Ok(Self {
            target_surprise,
            learning_rate,
        })
    }

    pub const fn target_surprise(self) -> f64 {
        self.target_surprise
    }

    pub const fn learning_rate(self) -> f64 {
        self.learning_rate
    }
}

/// The evolving scalar carried by a Mirostat v2 session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirostatState {
    config: MirostatConfig,
    maximum_surprise: f64,
}

impl MirostatState {
    /// Starts Mirostat v2 at twice the target surprise.
    pub fn new(config: MirostatConfig) -> Self {
        Self {
            config,
            maximum_surprise: 2.0 * config.target_surprise,
        }
    }

    /// Restores a checked Mirostat v2 state.
    pub fn from_parts(config: MirostatConfig, maximum_surprise: f64) -> Result<Self, SamplerError> {
        if !maximum_surprise.is_finite() || maximum_surprise <= 0.0 {
            return Err(SamplerError::MirostatState);
        }
        Ok(Self {
            config,
            maximum_surprise,
        })
    }

    pub const fn config(self) -> MirostatConfig {
        self.config
    }

    pub const fn maximum_surprise(self) -> f64 {
        self.maximum_surprise
    }
}

const DRAW_COUNT: u64 = 1 << 53;

const fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// One truncation stage in a sampling pipeline.
///
/// Every stage keeps the highest-probability token, so a pipeline can never
/// empty the candidate set. Stages run in the order the sampler lists them,
/// and each one sees the distribution the previous stage left, renormalized.
/// That rule matters for `Epsilon`, `Eta`, and `Typical`, whose thresholds are
/// absolute or entropy-based; the purely relative stages are unaffected by it.
///
/// `TopNSigma` and `MinK` run on the raw logits before temperature, which is
/// what makes them temperature-invariant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Truncation {
    /// Keeps the `k` highest-probability tokens.
    TopK(NonZeroUsize),
    /// Keeps the shortest descending prefix whose mass reaches `p`.
    ///
    /// Nucleus sampling, Holtzman et al. 2019.
    TopP(f64),
    /// Keeps tokens with probability at least `min_p` times the highest.
    ///
    /// Min-p, Nguyen et al.
    MinP(f64),
    /// Keeps tokens with probability at least `a` times the highest squared.
    ///
    /// Top-a. The square makes the cut sharper than min-p when the model is
    /// confident.
    TopA(f64),
    /// Keeps the head before the tail's second derivative flattens.
    ///
    /// Tail-free sampling. Takes first differences of the sorted
    /// probabilities, then absolute second differences, normalizes those to
    /// sum to one, and keeps the prefix whose cumulative share stays under
    /// `z`.
    TailFree(f64),
    /// Keeps the tokens whose surprise is closest to the distribution's
    /// entropy, until their mass reaches `p`.
    ///
    /// Locally typical sampling, Meister et al. Scores each token by
    /// `abs(-ln(p) - H)` and takes the lowest scores first, so it can drop the
    /// most probable token when that token is atypically certain.
    Typical(f64),
    /// Keeps tokens with probability at least `epsilon`.
    Epsilon(f64),
    /// Keeps tokens with probability at least `min(eta, sqrt(eta) * exp(-H))`.
    ///
    /// Eta sampling. The entropy term relaxes the floor when the model is
    /// uncertain.
    Eta(f64),
    /// Keeps the top `k` raw logits, with `k` found from the sharpest
    /// rank-weighted drop.
    ///
    /// Min-k, Ding et al. Runs before temperature and is exactly temperature
    /// invariant. `tau` sets the flat-row fallback and defaults to 3.0 in the
    /// reference implementation.
    MinK(f64),
    /// Keeps tokens whose raw logit is within `n` standard deviations of the
    /// highest raw logit.
    ///
    /// Top-n-sigma. Runs before temperature, so raising temperature changes
    /// how the survivors are weighted but not which tokens survive.
    TopNSigma(f64),
}

impl Truncation {
    fn validate(self) -> Result<(), SamplerError> {
        let value = match self {
            Self::TopK(_) => return Ok(()),
            Self::TopP(value)
            | Self::MinP(value)
            | Self::TopA(value)
            | Self::TailFree(value)
            | Self::Typical(value)
            | Self::Epsilon(value)
            | Self::Eta(value)
            | Self::MinK(value)
            | Self::TopNSigma(value) => value,
        };
        let ok = match self {
            Self::MinK(_) | Self::TopNSigma(_) => value.is_finite() && value >= 0.0,
            _ => value.is_finite() && value > 0.0 && value <= 1.0,
        };
        if ok {
            Ok(())
        } else {
            Err(SamplerError::Truncation { stage: self.name() })
        }
    }

    /// Returns the stage name used in errors and receipts.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TopK(_) | Self::TopP(_) | Self::MinP(_) | Self::TopA(_) | Self::TailFree(_) => {
                self.common_name()
            }
            Self::Typical(_)
            | Self::Epsilon(_)
            | Self::Eta(_)
            | Self::MinK(_)
            | Self::TopNSigma(_) => self.late_name(),
        }
    }

    const fn common_name(self) -> &'static str {
        match self {
            Self::TopK(_) => "top-k",
            Self::TopP(_) => "top-p",
            Self::MinP(_) => "min-p",
            Self::TopA(_) => "top-a",
            Self::TailFree(_) => "tail-free",
            _ => unreachable!(),
        }
    }

    const fn late_name(self) -> &'static str {
        match self {
            Self::Typical(_) => "typical",
            Self::Epsilon(_) => "epsilon",
            Self::Eta(_) => "eta",
            Self::MinK(_) => "min-k",
            Self::TopNSigma(_) => "top-n-sigma",
            _ => unreachable!(),
        }
    }
}

/// One sampling policy: a temperature and an ordered truncation pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampler {
    pub temperature: Temperature,
    pub truncations: Vec<Truncation>,
}

impl Sampler {
    /// Returns the policy that always takes the highest logit.
    pub const fn greedy() -> Self {
        Self {
            temperature: Temperature::Greedy,
            truncations: Vec::new(),
        }
    }

    /// Returns a policy with one temperature and no truncation.
    pub const fn temperature(value: f64) -> Self {
        Self {
            temperature: Temperature::Scaled(value),
            truncations: Vec::new(),
        }
    }

    /// Appends one truncation stage.
    pub fn then(mut self, truncation: Truncation) -> Self {
        self.truncations.push(truncation);
        self
    }

    /// Checks temperature and truncation parameters before evaluating logits.
    pub fn validate(&self) -> Result<(), SamplerError> {
        match self.temperature {
            Temperature::Greedy => {}
            Temperature::Scaled(value) => {
                if !value.is_finite() || value <= 0.0 {
                    return Err(SamplerError::Temperature);
                }
            }
        }
        for truncation in &self.truncations {
            truncation.validate()?;
        }
        Ok(())
    }
}

/// Reports whether a sampler uses positive finite temperature and device-supported stages.
pub fn device_eligible(sampler: &Sampler) -> bool {
    matches!(sampler.temperature, Temperature::Scaled(t) if t.is_finite() && t > 0.0)
        && sampler.truncations.iter().all(|stage| {
            matches!(
                stage,
                Truncation::TopK(_) | Truncation::TopP(_) | Truncation::MinP(_)
            )
        })
}

/// A sampling distribution over one vocabulary.
///
/// Entries outside the eligible set are exactly zero, and the eligible entries
/// sum to one. Storing the whole row keeps the speculative residual simple.
#[derive(Debug, Clone, PartialEq)]
pub struct Distribution {
    probabilities: Vec<f64>,
}

impl Distribution {
    /// Builds and normalizes one explicitly supplied categorical distribution.
    pub fn from_probabilities(mut probabilities: Vec<f64>) -> Result<Self, SamplerError> {
        if probabilities.is_empty()
            || probabilities
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(SamplerError::InvalidDistribution);
        }
        let total = probabilities.iter().copied().sum::<ExactSum>().round();
        if !total.is_finite() || total <= 0.0 {
            return Err(SamplerError::InvalidDistribution);
        }
        for probability in &mut probabilities {
            *probability /= total;
        }
        Ok(Self { probabilities })
    }

    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    pub fn len(&self) -> usize {
        self.probabilities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.probabilities.is_empty()
    }

    /// Sums the probability of tokens that have zero probability in `other`.
    ///
    /// Both distributions must use the same token IDs. This compares the
    /// probabilities before conversion to the sampler's finite draw grid.
    pub fn mass_outside_support(&self, other: &Self) -> Result<f64, SamplerError> {
        check_pair(self, other)?;
        Ok(self
            .probabilities
            .iter()
            .zip(&other.probabilities)
            .filter_map(|(&p, &q)| (q == 0.0).then_some(p))
            .sum::<ExactSum>()
            .round())
    }

    /// Returns the probability of one token.
    pub fn probability(&self, token: u32) -> Result<f64, SamplerError> {
        self.probabilities
            .get(token as usize)
            .copied()
            .ok_or(SamplerError::TokenOutOfRange {
                token,
                vocab: self.probabilities.len(),
            })
    }
}

impl MirostatState {
    /// Selects one token and updates the controller from its observed surprise.
    pub fn select(
        &mut self,
        target: &Distribution,
        rng: SamplerRng,
        position: u64,
    ) -> Result<u32, SamplerError> {
        if target.is_empty() {
            return Err(SamplerError::EmptyRow);
        }
        let (mut probabilities, highest, mut total) =
            self.mirostat_candidates(target.probabilities());
        if total == 0.0 {
            let (token, probability) = highest.ok_or(SamplerError::AllNaN)?;
            probabilities[token] = probability;
            total = probability;
        }
        for probability in &mut probabilities {
            *probability /= total;
        }
        let filtered = Distribution { probabilities };
        let token = select(&filtered, rng, position)?;
        let observed = -cr_log(target.probability(token)?);
        self.maximum_surprise -=
            self.config.learning_rate * (observed - self.config.target_surprise);
        self.maximum_surprise = self.maximum_surprise.max(f64::EPSILON);
        Ok(token)
    }

    fn mirostat_candidates(&self, source: &[f64]) -> (Vec<f64>, Option<(usize, f64)>, f64) {
        let mut probabilities = vec![0.0; source.len()];
        let mut highest = None;
        let mut total = ExactSum::new();
        for (token, probability) in source.iter().copied().enumerate() {
            if probability <= 0.0 {
                continue;
            }
            if highest.map(|(_, best)| probability > best).unwrap_or(true) {
                highest = Some((token, probability));
            }
            if -cr_log(probability) <= self.maximum_surprise {
                probabilities[token] = probability;
                total.add(probability);
            }
        }
        (probabilities, highest, total.round())
    }
}

/// Builds the distribution one sampler produces from one logit row.
///
/// Non-finite logits are excluded. A row without a finite value is an error.
///
/// CORE-MATH exp gives each weight platform-independent, correctly rounded bits.
/// Exact fixed-point sums round once, making every normalizer independent of summation order.
/// CORE-MATH log makes Mirostat, typical, and eta platform independent for fixed
/// inputs, configuration, state, and random draws. Entropy also uses exact sums.
/// Top-n-sigma mean and variance retain fixed descending-logit summation order.
/// Prefix filters, tie rules, and token selection retain their specified scan orders.
///
/// For maximum logit `m` and temperature `t`, each weight is
/// `cr_exp(f64(logit) / t - f64(m) / t)`. Each probability is `weight / S`,
/// where `S` is the exact weight sum rounded to nearest with ties to even.
pub fn distribution(logits: &[f32], sampler: &Sampler) -> Result<Distribution, SamplerError> {
    sampler.validate()?;
    if logits.is_empty() {
        return Err(SamplerError::EmptyRow);
    }
    if sampler.temperature == Temperature::Greedy {
        let best = argmax(logits).ok_or(SamplerError::AllNaN)?;
        let mut probabilities = vec![0.0; logits.len()];
        probabilities[best] = 1.0;
        return Ok(Distribution { probabilities });
    }
    // A Rayon wait may execute another row on this thread. Each active row
    // owns its buffers, and no RefCell borrow crosses a parallel section.
    let mut scratch = SAMPLER_SCRATCH.with(|pool| pool.borrow_mut().pop().unwrap_or_default());
    let result = scratch.distribution(logits, sampler);
    SAMPLER_SCRATCH.with(|pool| pool.borrow_mut().push(scratch));
    result
}

/// One logit row and the policy that samples it.
#[derive(Debug, Clone, Copy)]
pub struct SamplerRow<'a> {
    pub logits: &'a [f32],
    pub sampler: &'a Sampler,
}

/// A fixed pool of threads that build distributions for many rows at once.
///
/// The threads live as long as the pool. Each keeps its scratch buffers
/// between calls, so a step allocates only the returned probability rows.
#[derive(Debug)]
pub struct SamplerWorkers {
    pool: rayon::ThreadPool,
}

impl SamplerWorkers {
    /// Starts `threads` sampler threads.
    pub fn new(threads: NonZeroUsize) -> Result<Self, SamplerError> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .thread_name(|index| format!("leone-sampler-{index}"))
            .build()
            .map(|pool| Self { pool })
            .map_err(|_| SamplerError::Workers)
    }

    /// Returns [`distribution`] for every row, in row order.
    pub fn distributions(
        &self,
        rows: &[SamplerRow<'_>],
    ) -> Vec<Result<Distribution, SamplerError>> {
        self.pool.install(|| {
            rows.par_iter()
                .map(|row| distribution(row.logits, row.sampler))
                .collect()
        })
    }
}

fn scaled_temperature(temperature: Temperature) -> f64 {
    match temperature {
        Temperature::Scaled(value) => value,
        Temperature::Greedy => unreachable!("greedy returned above"),
    }
}

// Ascending IDs preserve both rank ties and the token-order CDF. If the
// support exceeds the scratch space, draw from the full masked row.
pub(crate) fn select_masked(
    logits: &[f32],
    draw: impl FnOnce(&[f32]) -> Result<u32, SamplerError>,
) -> Result<u32, SamplerError> {
    if logits.len() <= INITIAL_HEAD || logits.len() > u32::MAX as usize {
        return draw(logits);
    }
    let mut ids = [0; INITIAL_HEAD];
    let mut values = [0.0; INITIAL_HEAD];
    let mut count = 0;
    for (id, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        if count == ids.len() {
            return draw(logits);
        }
        ids[count] = id as u32;
        values[count] = value;
        count += 1;
    }
    if count == 0 {
        return draw(logits);
    }
    Ok(ids[draw(&values[..count])? as usize])
}

/// Returns the index of the highest logit, taking the lowest index on a tie.
///
/// Non-finite entries are skipped. Returns `None` without a finite entry.
pub fn argmax(logits: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, value) in logits.iter().copied().enumerate() {
        if !value.is_finite() {
            continue;
        }
        match best {
            Some((_, current)) if value <= current => {}
            _ => best = Some((index, value)),
        }
    }
    best.map(|(index, _)| index)
}

/// Draws one token from a distribution.
///
/// The scan is over the whole row in token order, so the same uniform value
/// always selects the same token.
pub fn select(
    distribution: &Distribution,
    rng: SamplerRng,
    position: u64,
) -> Result<u32, SamplerError> {
    select_with(distribution, rng.uniform(position, Draw::Select))
}

/// Draws one proposal token from a stream independent of target sampling.
pub fn select_draft(
    distribution: &Distribution,
    rng: SamplerRng,
    position: u64,
) -> Result<u32, SamplerError> {
    select_with(distribution, rng.uniform(position, Draw::Draft))
}

fn check_pair(left: &Distribution, right: &Distribution) -> Result<(), SamplerError> {
    if left.len() != right.len() {
        return Err(SamplerError::RowMismatch {
            target: left.len(),
            draft: right.len(),
        });
    }
    Ok(())
}

/// Returns the fraction of seeds where [`select`] chooses different tokens.
///
/// Both draws use the same position and token order. The result counts all
/// 2^53 uniform draws exactly for one pair of fixed distributions. Later
/// distributions can depend on earlier tokens.
pub fn same_seed_disagreement(
    left: &Distribution,
    right: &Distribution,
) -> Result<f64, SamplerError> {
    check_pair(left, right)?;
    if u32::try_from(left.len()).is_err() {
        return Err(SamplerError::InvalidDistribution);
    }
    // Token i matches on the intersection of its two half-open draw intervals.
    let mut overlap_start = 0;
    let mut matched = 0;
    for (a, b) in draw_ends(left).zip(draw_ends(right)) {
        matched += a.min(b).saturating_sub(overlap_start);
        overlap_start = a.max(b);
    }
    Ok((DRAW_COUNT - matched) as f64 / DRAW_COUNT as f64)
}

// select_with tests u < cumulative. The last positive mass absorbs any
// rounding gap before 1, including when the row ends in zeroes.
fn draw_ends(distribution: &Distribution) -> impl Iterator<Item = u64> + '_ {
    let row = distribution.probabilities();
    let last = row.iter().rposition(|&p| p > 0.0).expect("positive mass");
    let mut sum = ExactSum::new();
    let mut end = 0;
    row.iter().enumerate().map(move |(index, &p)| {
        if index == last {
            end = DRAW_COUNT;
        } else if p > 0.0 {
            sum.add(p);
            end = (sum.round().min(1.0) * DRAW_COUNT as f64).ceil() as u64;
        }
        end
    })
}

/// Returns the total-variation distance between two categorical distributions.
pub fn total_variation(left: &Distribution, right: &Distribution) -> Result<f64, SamplerError> {
    check_pair(left, right)?;
    Ok(0.5
        * left
            .probabilities()
            .iter()
            .zip(right.probabilities())
            .map(|(left, right)| (left - right).abs())
            .sum::<ExactSum>()
            .round())
}

/// Selects against rounded exact cumulative mass in token order.
pub(crate) fn select_with(distribution: &Distribution, uniform: f64) -> Result<u32, SamplerError> {
    let mut cumulative = ExactSum::new();
    let mut last_eligible = None;
    for (index, probability) in distribution.probabilities.iter().copied().enumerate() {
        if probability <= 0.0 {
            continue;
        }
        last_eligible = Some(index);
        cumulative.add(probability);
        if uniform < cumulative.round() {
            return Ok(index as u32);
        }
    }
    // Rounding can leave the cumulative sum slightly below the uniform value.
    // Falling back to the last eligible token keeps the draw inside the
    // support instead of failing.
    last_eligible
        .map(|index| index as u32)
        .ok_or(SamplerError::AllNaN)
}

/// The outcome of verifying one drafted token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The drafted token is kept.
    Accept,
    /// The drafted token is rejected and this token replaces it.
    Reject { token: u32 },
}

/// Verifies one drafted token against the target distribution.
///
/// `target` is the distribution the full model produces at this position and
/// `draft` is the distribution the drafter sampled from. The emitted
/// distribution equals `target` exactly, whatever the drafter proposed.
///
/// A rejection ends the drafted run: later drafted tokens were conditioned on
/// a token that is no longer there.
pub fn verify(
    target: &Distribution,
    draft: &Distribution,
    drafted: u32,
    rng: SamplerRng,
    position: u64,
) -> Result<Verdict, SamplerError> {
    if target.len() != draft.len() {
        return Err(SamplerError::RowMismatch {
            target: target.len(),
            draft: draft.len(),
        });
    }
    let target_probability = target.probability(drafted)?;
    let draft_probability = draft.probability(drafted)?;

    // A token the drafter could not have produced cannot be accepted. The
    // ratio is undefined, so this is an outright rejection.
    let accepted = if draft_probability > 0.0 {
        let ratio = target_probability / draft_probability;
        ratio >= 1.0 || rng.uniform(position, Draw::Accept) < ratio
    } else {
        false
    };
    if accepted {
        return Ok(Verdict::Accept);
    }

    let residual = correction_residual(target, draft)?;
    let token = select_with(&residual, rng.uniform(position, Draw::Select))?;
    Ok(Verdict::Reject { token })
}

/// Returns `normalize(max(target - draft, 0))`.
///
/// When the two distributions coincide, `max(target - draft, 0)` is zero.
/// That can only happen if the drafted token had zero target probability and
/// zero draft probability, so falling back to the target keeps the result in
/// support.
pub fn correction_residual(
    target: &Distribution,
    draft: &Distribution,
) -> Result<Distribution, SamplerError> {
    if target.len() != draft.len() {
        return Err(SamplerError::RowMismatch {
            target: target.len(),
            draft: draft.len(),
        });
    }
    let mut probabilities = Vec::with_capacity(target.len());
    let mut total = ExactSum::new();
    for (left, right) in target
        .probabilities
        .iter()
        .copied()
        .zip(draft.probabilities.iter().copied())
    {
        let value = (left - right).max(0.0);
        total.add(value);
        probabilities.push(value);
    }
    let total = total.round();
    if total <= 0.0 || !total.is_finite() {
        return Ok(target.clone());
    }
    for value in &mut probabilities {
        *value /= total;
    }
    Ok(Distribution { probabilities })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "sampler/cr_exp_tests.rs"]
mod cr_exp_tests;

#[cfg(test)]
#[path = "sampler/exact_sum_tests.rs"]
mod exact_sum_tests;

#[cfg(test)]
#[path = "sampler/cr_log_tests.rs"]
mod cr_log_tests;

#[cfg(test)]
#[path = "sampler/core_math_test_support.rs"]
mod core_math_test_support;
