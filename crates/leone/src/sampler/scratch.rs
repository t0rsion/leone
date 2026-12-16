use super::*;

pub(super) const INITIAL_HEAD: usize = 1024;
pub(super) const PARALLEL_THRESHOLD: usize = 32_768;
const PARALLEL_BUCKETS: usize = 4096;
const PARALLEL_KEY_SHIFT: u32 = 20;

#[derive(Default)]
pub(super) struct SamplerScratch {
    pub(super) order: Vec<usize>,
    pub(super) packed: Vec<u64>,
    radix: Vec<u64>,
    histogram: Vec<usize>,
    token_weights: Vec<f64>,
    weights: Vec<f64>,
    token_keys: Vec<u32>,
    weights_cached: bool,
    parallel_row: bool,
    chunks: Vec<SamplerChunk>,
}

pub(super) struct HeadTotal {
    pub(super) total: f64,
    count: usize,
    target: usize,
}

thread_local! {
    pub(super) static SAMPLER_SCRATCH: RefCell<Vec<SamplerScratch>> = const { RefCell::new(Vec::new()) };
}

impl SamplerScratch {
    pub(super) fn distribution(
        &mut self,
        logits: &[f32],
        sampler: &Sampler,
    ) -> Result<Distribution, SamplerError> {
        self.weights_cached = false;
        self.parallel_row = false;
        let temperature = scaled_temperature(sampler.temperature);
        if sampler.truncations.is_empty() || head_eligible(&sampler.truncations) {
            if let Some(result) =
                self.fast_distribution(logits, temperature, &sampler.truncations)?
            {
                return Ok(result);
            }
        }
        self.full_row(logits, temperature)?;
        apply_raw_truncations(
            logits,
            &mut self.order,
            &mut self.weights,
            &sampler.truncations,
        )?;
        self.finish(logits.len(), &sampler.truncations)
    }

    fn finish(
        &mut self,
        vocab: usize,
        stages: &[Truncation],
    ) -> Result<Distribution, SamplerError> {
        for stage in stages {
            apply_truncation(stage, &mut self.order, &mut self.weights)?;
        }
        let mut probabilities = vec![0.0_f64; vocab];
        for (index, weight) in self.order.iter().zip(&self.weights) {
            probabilities[*index] = *weight;
        }
        Ok(Distribution { probabilities })
    }

    fn fast_distribution(
        &mut self,
        logits: &[f32],
        temperature: f64,
        stages: &[Truncation],
    ) -> Result<Option<Distribution>, SamplerError> {
        let Some(head) = self.fast_total(logits, temperature) else {
            return Ok(None);
        };
        check_total(head.total)?;
        let Some(first) = stages.first() else {
            let probabilities = self.normalized_row(head.total);
            return Ok(Some(Distribution { probabilities }));
        };
        let Some(keep) = self.grow_for_stage(logits, head, first) else {
            return Ok(None);
        };
        self.order.clear();
        self.order.extend(
            self.packed
                .iter()
                .take(keep.max(1))
                .map(|entry| *entry as u32 as usize),
        );
        self.weights.truncate(self.order.len());
        renormalize(&mut self.weights)?;
        self.finish(logits.len(), &stages[1..]).map(Some)
    }

    pub(super) fn fast_total(&mut self, logits: &[f32], temperature: f64) -> Option<HeadTotal> {
        self.weights_cached = false;
        self.parallel_row = false;
        if logits.len() <= INITIAL_HEAD || logits.len() > u32::MAX as usize {
            return None;
        }
        if logits.len() > PARALLEL_THRESHOLD && rayon::current_num_threads() > 1 {
            return self.parallel_total(logits, temperature);
        }
        self.sequential_total(logits, temperature)
    }

    fn sequential_total(&mut self, logits: &[f32], temperature: f64) -> Option<HeadTotal> {
        let (count, total) = self.cache_row(logits, temperature)?;
        let target = INITIAL_HEAD.min(count);
        self.collect_head(logits, target, count);
        Some(HeadTotal {
            total: total.round(),
            count,
            target,
        })
    }

    fn cache_row(&mut self, logits: &[f32], temperature: f64) -> Option<(usize, ExactSum)> {
        let (count, maximum) = self.scan_histogram(logits);
        let highest = f64::from(maximum) / temperature;
        if !highest.is_finite() {
            return None;
        }
        let total = self.cache_weights(logits, temperature, highest);
        self.weights_cached = true;
        Some((count, total))
    }

    fn scan_histogram(&mut self, logits: &[f32]) -> (usize, f32) {
        self.histogram.resize(1 << 16, 0);
        self.histogram.fill(0);
        let histogram = self.histogram.as_mut_slice();
        let mut count = 0;
        let mut maximum = f32::NEG_INFINITY;
        for value in logits.iter().copied() {
            if value.is_finite() {
                count += 1;
                histogram[(descending_logit_key(value) >> 16) as usize] += 1;
                if value.total_cmp(&maximum).is_gt() {
                    maximum = value;
                }
            }
        }
        (count, maximum)
    }

    fn cache_weights(&mut self, logits: &[f32], temperature: f64, highest: f64) -> ExactSum {
        self.token_weights.resize(logits.len(), 0.0);
        cache_weight_batches(logits, &mut self.token_weights, temperature, highest);
        let mut total = BinnedSum::new();
        for weight in &self.token_weights {
            total.add(*weight);
        }
        total.exact()
    }

    fn collect_head(&mut self, logits: &[f32], target: usize, count: usize) {
        if self.parallel_row {
            return self.parallel_collect_head(target, count);
        }
        let boundary = head_boundary(&self.histogram, target);
        self.packed.clear();
        for (index, value) in logits.iter().copied().enumerate() {
            if value.is_finite() {
                let key = descending_logit_key(value);
                if key >> 16 <= boundary {
                    self.packed.push((u64::from(key) << 32) | index as u64);
                }
            }
        }
        self.sort_head(count);
    }

    pub(super) fn grow_for_stage(
        &mut self,
        logits: &[f32],
        mut head: HeadTotal,
        first: &Truncation,
    ) -> Option<usize> {
        loop {
            self.weights.clear();
            self.weights.extend(
                self.packed
                    .iter()
                    .map(|entry| self.token_weights[*entry as u32 as usize] / head.total),
            );
            let keep = head_keep(first, &self.weights, head.count);
            if keep.is_some() || self.packed.len() == head.count {
                return keep;
            }
            head.target = grow_head(head.target, head.count);
            self.collect_head(logits, head.target, head.count);
        }
    }

    fn normalized_row(&self, total: f64) -> Vec<f64> {
        if !self.parallel_row {
            self.token_weights
                .iter()
                .map(|weight| weight / total)
                .collect()
        } else {
            self.token_weights
                .par_iter()
                .with_min_len(4096)
                .map(|weight| weight / total)
                .collect()
        }
    }

    fn parallel_total(&mut self, logits: &[f32], temperature: f64) -> Option<HeadTotal> {
        let count = self.parallel_cache(logits, temperature)?;
        let mut total = ExactSum::new();
        for chunk in &self.chunks {
            total.merge(&chunk.total);
        }
        Some(HeadTotal {
            total: total.round(),
            count,
            target: INITIAL_HEAD.min(count),
        })
    }

    fn parallel_cache(&mut self, logits: &[f32], temperature: f64) -> Option<usize> {
        let (count, maximum) = self.parallel_scan(logits);
        let highest = f64::from(maximum) / temperature;
        if !highest.is_finite() {
            return None;
        }
        let boundary = parallel_boundary(&self.histogram, INITIAL_HEAD.min(count));
        let config = WeightPass {
            highest,
            temperature,
            boundary,
        };
        let chunk_len = self.chunk_len(logits.len());
        self.token_weights.resize(logits.len(), 0.0);
        logits
            .par_chunks(chunk_len)
            .zip(self.token_keys.par_chunks(chunk_len))
            .zip(self.token_weights.par_chunks_mut(chunk_len))
            .zip(self.chunks.par_iter_mut())
            .enumerate()
            .for_each(|(chunk, (((logits, keys), weights), scratch))| {
                scratch.cache(logits, keys, weights, chunk * chunk_len, &config);
            });
        self.weights_cached = true;
        self.assemble_head(count);
        Some(count)
    }

    fn parallel_scan(&mut self, logits: &[f32]) -> (usize, f32) {
        self.parallel_row = true;
        let parts = (rayon::current_num_threads() * 2).min(16);
        let chunk_len = logits.len().div_ceil(parts);
        self.token_keys.resize(logits.len(), u32::MAX);
        self.chunks
            .resize_with(logits.len().div_ceil(chunk_len), SamplerChunk::default);
        let (count, key) = logits
            .par_chunks(chunk_len)
            .zip(self.token_keys.par_chunks_mut(chunk_len))
            .zip(self.chunks.par_iter_mut())
            .map(|((logits, keys), scratch)| scratch.scan(logits, keys))
            .reduce(
                || (0, u32::MAX),
                |left, right| (left.0 + right.0, left.1.min(right.1)),
            );
        self.histogram.resize(PARALLEL_BUCKETS, 0);
        self.histogram.fill(0);
        for chunk in &self.chunks {
            for (total, count) in self.histogram.iter_mut().zip(&chunk.histogram) {
                *total += *count as usize;
            }
        }
        let bits = if key >> 31 == 1 {
            key
        } else {
            !key & 0x7fff_ffff
        };
        (count, f32::from_bits(bits))
    }

    fn parallel_collect_head(&mut self, target: usize, count: usize) {
        let boundary = parallel_boundary(&self.histogram, target);
        let chunk_len = self.chunk_len(self.token_keys.len());
        self.token_keys
            .par_chunks(chunk_len)
            .zip(self.chunks.par_iter_mut())
            .enumerate()
            .for_each(|(chunk, (keys, scratch))| {
                scratch.collect(keys, boundary, chunk * chunk_len);
            });
        self.assemble_head(count);
    }

    fn assemble_head(&mut self, count: usize) {
        self.packed.clear();
        for chunk in &self.chunks {
            self.packed.extend_from_slice(&chunk.head);
        }
        self.sort_head(count);
    }

    fn sort_head(&mut self, count: usize) {
        if self.packed.len() == count {
            radix_sort(&mut self.packed, &mut self.radix);
        } else {
            self.packed.sort_unstable();
        }
    }

    fn chunk_len(&self, len: usize) -> usize {
        len.div_ceil(self.chunks.len())
    }

    pub(super) fn full_row(
        &mut self,
        logits: &[f32],
        temperature: f64,
    ) -> Result<(), SamplerError> {
        self.full_order(logits, temperature)?;
        let highest =
            f64::from(logits[*self.order.first().ok_or(SamplerError::AllNaN)?]) / temperature;
        if !highest.is_finite() {
            return Err(SamplerError::AllNaN);
        }
        let cached = self.weights_cached;
        self.weights.clear();
        let mut total = ExactSum::new();
        for index in &self.order {
            let weight = if cached {
                self.token_weights[*index]
            } else {
                cr_exp(f64::from(logits[*index]) / temperature - highest)
            };
            total.add(weight);
            self.weights.push(weight);
        }
        normalize_weights(&mut self.weights, total.round())
    }

    fn full_order(&mut self, logits: &[f32], temperature: f64) -> Result<(), SamplerError> {
        self.order.clear();
        if logits.len() > u32::MAX as usize {
            self.order
                .extend((0..logits.len()).filter(|index| logits[*index].is_finite()));
            self.order.sort_unstable_by(|left, right| {
                f64::from(logits[*right])
                    .total_cmp(&f64::from(logits[*left]))
                    .then_with(|| left.cmp(right))
            });
            return Ok(());
        }
        self.pack_full_row(logits, temperature)?;
        self.order
            .extend(self.packed.iter().map(|entry| *entry as u32 as usize));
        Ok(())
    }

    fn pack_full_row(&mut self, logits: &[f32], temperature: f64) -> Result<(), SamplerError> {
        if !self.weights_cached
            && logits.len() > PARALLEL_THRESHOLD
            && rayon::current_num_threads() > 1
        {
            let count = self
                .parallel_cache(logits, temperature)
                .ok_or(SamplerError::AllNaN)?;
            if self.packed.len() == count {
                return Ok(());
            }
        }
        self.packed.clear();
        for (index, value) in logits.iter().copied().enumerate() {
            if value.is_finite() {
                self.packed
                    .push((u64::from(descending_logit_key(value)) << 32) | index as u64);
            }
        }
        radix_sort(&mut self.packed, &mut self.radix);
        Ok(())
    }
}

#[derive(Default)]
struct SamplerChunk {
    total: ExactSum,
    histogram: Vec<u32>,
    head: Vec<u64>,
}

struct WeightPass {
    highest: f64,
    temperature: f64,
    boundary: u32,
}

impl SamplerChunk {
    fn scan(&mut self, logits: &[f32], keys: &mut [u32]) -> (usize, u32) {
        self.histogram.resize(PARALLEL_BUCKETS, 0);
        self.histogram.fill(0);
        let histogram: &mut [u32; PARALLEL_BUCKETS] =
            self.histogram.as_mut_slice().try_into().unwrap();
        let mut maximum = u32::MAX;
        for (value, key) in logits.iter().zip(keys) {
            *key = if value.is_finite() {
                descending_logit_key(*value)
            } else {
                u32::MAX
            };
            maximum = maximum.min(*key);
            histogram[(*key >> PARALLEL_KEY_SHIFT) as usize] += 1;
        }
        // Finite f32 keys never occupy the last bucket. Its count excludes
        // NaNs and infinities without a branch in the histogram loop.
        (
            logits.len() - histogram[PARALLEL_BUCKETS - 1] as usize,
            maximum,
        )
    }

    fn cache(
        &mut self,
        logits: &[f32],
        keys: &[u32],
        weights: &mut [f64],
        offset: usize,
        config: &WeightPass,
    ) {
        self.head.clear();
        cache_weight_batches(logits, weights, config.temperature, config.highest);
        let mut total = BinnedSum::new();
        for (index, (key, weight)) in keys.iter().zip(weights).enumerate() {
            total.add(*weight);
            if *key <= config.boundary {
                self.head
                    .push((u64::from(*key) << 32) | (offset + index) as u64);
            }
        }
        self.total = total.exact();
    }

    fn collect(&mut self, keys: &[u32], boundary: u32, offset: usize) {
        self.head.clear();
        for (index, key) in keys.iter().copied().enumerate() {
            if key <= boundary {
                self.head
                    .push((u64::from(key) << 32) | (offset + index) as u64);
            }
        }
    }
}

fn weight_argument(value: f32, temperature: f64, highest: f64) -> f64 {
    if value.is_finite() {
        f64::from(value) / temperature - highest
    } else {
        f64::NEG_INFINITY
    }
}

fn cache_weight_batches(logits: &[f32], weights: &mut [f64], temperature: f64, highest: f64) {
    let (batches, tail) = logits.as_chunks::<LANES>();
    let (output, output_tail) = weights.as_chunks_mut::<LANES>();
    for (values, weights) in batches.iter().zip(output) {
        *weights = exp_batch(values.map(|value| weight_argument(value, temperature, highest)));
    }
    for (value, weight) in tail.iter().zip(output_tail) {
        *weight = cr_exp(weight_argument(*value, temperature, highest));
    }
}

fn parallel_boundary(histogram: &[usize], target: usize) -> u32 {
    (head_boundary(histogram, target) << PARALLEL_KEY_SHIFT) | ((1 << PARALLEL_KEY_SHIFT) - 1)
}

fn head_boundary(histogram: &[usize], target: usize) -> u32 {
    let mut covered = 0;
    for (bucket, count) in histogram.iter().enumerate() {
        covered += count;
        if covered >= target {
            return bucket as u32;
        }
    }
    unreachable!("the histogram contains every finite entry")
}

fn grow_head(target: usize, count: usize) -> usize {
    target.saturating_mul(4).min(count)
}

fn radix_sort(packed: &mut Vec<u64>, temporary: &mut Vec<u64>) {
    let mut low = [0_usize; 2048];
    let mut middle = [0_usize; 2048];
    let mut high = [0_usize; 1024];
    for entry in packed.iter() {
        low[((entry >> 32) & 2047) as usize] += 1;
        middle[((entry >> 43) & 2047) as usize] += 1;
        high[(entry >> 54) as usize] += 1;
    }
    temporary.resize(packed.len(), 0);
    radix_pass::<2048, 32>(packed, temporary, &low);
    radix_pass::<2048, 43>(packed, temporary, &middle);
    radix_pass::<1024, 54>(packed, temporary, &high);
}

fn radix_pass<const N: usize, const SHIFT: u32>(
    packed: &mut Vec<u64>,
    temporary: &mut Vec<u64>,
    counts: &[usize; N],
) {
    if counts.contains(&packed.len()) {
        return;
    }
    let mut remaining = temporary.as_mut_slice();
    let mut buckets: [_; N] = std::array::from_fn(|digit| {
        let (bucket, rest) = std::mem::take(&mut remaining).split_at_mut(counts[digit]);
        remaining = rest;
        bucket.iter_mut()
    });
    // Disjoint bucket iterators own exactly the slots counted for each digit.
    // Input order within each bucket preserves index ties across stable passes.
    for entry in packed.iter() {
        let digit = ((entry >> SHIFT) as usize) & (N - 1);
        *buckets[digit].next().expect("digit count matches input") = *entry;
    }
    std::mem::swap(packed, temporary);
}

fn descending_logit_key(value: f32) -> u32 {
    let bits = value.to_bits();
    // Complementing the total_cmp key makes ascending digits order values
    // descending. Stable passes preserve ascending indices, including ties.
    let ascending = if bits >> 31 == 1 {
        !bits
    } else {
        bits | 0x8000_0000
    };
    !ascending
}

fn normalize_weights(weights: &mut [f64], total: f64) -> Result<(), SamplerError> {
    check_total(total)?;
    for weight in weights {
        *weight /= total;
    }
    Ok(())
}

fn check_total(total: f64) -> Result<(), SamplerError> {
    if total <= 0.0 || !total.is_finite() {
        return Err(SamplerError::AllNaN);
    }
    Ok(())
}
