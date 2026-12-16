use super::{bf16, check_layout, finite, finite_bf16, finite_output, input, output, CpuBuffer};
use crate::backend::{
    ConditionalSelectorInputs, ConditionalSelectorOutputs, SelectorShape, SelectorStep,
};
use crate::cpu::math;
use crate::{BackendError, BufferLayout};

pub(in crate::cpu) fn selector_top_k(
    logits: &CpuBuffer,
    ids: &mut CpuBuffer,
    unary: &mut CpuBuffer,
    shape: SelectorShape,
) -> Result<(), BackendError> {
    let logits = input(logits, shape.logits_layout())?;
    check_layout("selector support IDs", shape.ids_layout(), ids.layout)?;
    let ids = ids.u32_mut()?;
    let unary = output(unary, shape.sparse_layout())?;
    finite(logits)?;
    for ((row, ids), scores) in logits
        .chunks_exact(shape.vocabulary())
        .zip(ids.chunks_exact_mut(shape.top_k()))
        .zip(unary.chunks_exact_mut(shape.top_k()))
    {
        top_k_row(row, ids, scores);
    }
    Ok(())
}

fn top_k_row(logits: &[f32], ids: &mut [u32], scores: &mut [f32]) {
    ids.fill(u32::MAX);
    scores.fill(f32::NEG_INFINITY);
    for (token, score) in logits.iter().copied().enumerate() {
        let token = token as u32;
        if let Some(slot) = scores
            .iter()
            .zip(ids.iter())
            .position(|(old_score, old_token)| preferred(score, token, *old_score, *old_token))
        {
            let last = ids.len() - 1;
            ids.copy_within(slot..last, slot + 1);
            scores.copy_within(slot..last, slot + 1);
            ids[slot] = token;
            scores[slot] = score;
        }
    }
}

fn preferred(score: f32, token: u32, previous_score: f32, previous_token: u32) -> bool {
    score > previous_score || (score == previous_score && token < previous_token)
}

struct RowInputs<'a> {
    projected: &'a [f32],
    ids: &'a [u32],
    unary: &'a [f32],
    predecessor: &'a [u8],
    successors: &'a [u8],
}

impl<'a> RowInputs<'a> {
    fn new(
        inputs: ConditionalSelectorInputs<'a, CpuBuffer>,
        step: SelectorStep,
    ) -> Result<Self, BackendError> {
        let shape = step.shape();
        let projected = input(inputs.projected_hidden, shape.projected_layout())?;
        let ids = support_ids(inputs.support_ids, shape)?;
        let unary = input(inputs.unary_scores, shape.sparse_layout())?;
        let predecessor = predecessor_row(inputs.predecessor, inputs.predecessor_codebook, shape)?;
        let successors = codebook(inputs.successor_codebook, shape)?;
        let projected_start = step.row() * shape.rank();
        let support_start = step.row() * shape.top_k();
        Ok(Self {
            projected: &projected[projected_start..projected_start + shape.rank()],
            ids: &ids[support_start..support_start + shape.top_k()],
            unary: &unary[support_start..support_start + shape.top_k()],
            predecessor,
            successors,
        })
    }

    fn validate(&self, shape: SelectorShape) -> Result<(), BackendError> {
        finite(self.projected)?;
        finite(self.unary)?;
        finite_bf16(self.predecessor)?;
        for (index, token) in self.ids.iter().copied().enumerate() {
            if token as usize >= shape.vocabulary() || self.ids[..index].contains(&token) {
                return Err(selector_error(
                    "support IDs must be distinct vocabulary entries",
                ));
            }
            finite_bf16(self.successor(token))?;
        }
        Ok(())
    }

    fn successor(&self, token: u32) -> &[u8] {
        let width = self.projected.len() * 2;
        let start = token as usize * width;
        &self.successors[start..start + width]
    }

    fn score(&self, slot: usize) -> f32 {
        let mut adjustment = 0.0;
        for ((projected, predecessor), successor) in self
            .projected
            .iter()
            .zip(self.predecessor.chunks_exact(2))
            .zip(self.successor(self.ids[slot]).chunks_exact(2))
        {
            let conditioned = projected * bf16(predecessor);
            adjustment += conditioned * bf16(successor);
        }
        self.unary[slot] + adjustment
    }
}

fn support_ids(buffer: &CpuBuffer, shape: SelectorShape) -> Result<&[u32], BackendError> {
    check_layout("selector support IDs", shape.ids_layout(), buffer.layout)?;
    buffer.u32()
}

fn codebook(buffer: &CpuBuffer, shape: SelectorShape) -> Result<&[u8], BackendError> {
    check_layout(
        "selector BF16 codebook",
        shape.codebook_layout(),
        buffer.layout,
    )?;
    buffer.bytes()
}

fn predecessor_row<'a>(
    token: &CpuBuffer,
    weights: &'a CpuBuffer,
    shape: SelectorShape,
) -> Result<&'a [u8], BackendError> {
    check_layout("selector predecessor", BufferLayout::u32(1)?, token.layout)?;
    let token = token.u32()?[0] as usize;
    if token >= shape.vocabulary() {
        return Err(selector_error("predecessor token exceeds the vocabulary"));
    }
    let bytes = codebook(weights, shape)?;
    let start = token * shape.rank() * 2;
    Ok(&bytes[start..start + shape.rank() * 2])
}

pub(in crate::cpu) fn conditional_selector(
    inputs: ConditionalSelectorInputs<'_, CpuBuffer>,
    destination: ConditionalSelectorOutputs<'_, CpuBuffer>,
    step: SelectorStep,
) -> Result<(), BackendError> {
    let inputs = RowInputs::new(inputs, step)?;
    let shape = step.shape();
    let scores = output(destination.scores, shape.sparse_layout())?;
    let probabilities = output(destination.probabilities, shape.sparse_layout())?;
    inputs.validate(shape)?;
    let start = step.row() * shape.top_k();
    let scores = &mut scores[start..start + shape.top_k()];
    let probabilities = &mut probabilities[start..start + shape.top_k()];
    for (slot, score) in scores.iter_mut().enumerate() {
        *score = inputs.score(slot);
    }
    finite_output(scores)?;
    normalize(scores, probabilities, step.temperature());
    finite_output(probabilities)
}

fn normalize(scores: &[f32], probabilities: &mut [f32], temperature: f32) {
    let mut best = 0;
    for (index, score) in scores.iter().enumerate().skip(1) {
        if *score > scores[best] {
            best = index;
        }
    }
    if temperature == 0.0 {
        probabilities.fill(0.0);
        probabilities[best] = 1.0;
        return;
    }
    let mut mass = 0.0;
    for (score, probability) in scores.iter().zip(probabilities.iter_mut()) {
        *probability = math::exp((score - scores[best]) / temperature);
        mass += *probability;
    }
    for probability in probabilities {
        *probability /= mass;
    }
}

fn selector_error(detail: &'static str) -> BackendError {
    BackendError::operation("conditional selector", detail)
}
