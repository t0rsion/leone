//! Counts exact host support and histogram candidate sizes in captured rows.
use leone::{distribution, Sampler, Truncation};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::Read;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const TEMPERATURE: f64 = 0.8;
const TOP_P: f64 = 0.95;
const INITIAL_TARGET: usize = 1024;
const KEY_SHIFT: u32 = 20;

struct RowCounts {
    kept: usize,
    candidates: usize,
    radix_head: usize,
    radix_shift: usize,
    radix_cut_bin: usize,
}

pub fn report() -> Result<()> {
    let path = std::env::var_os("LEONE_E4_LOGITS").ok_or("LEONE_E4_LOGITS is required")?;
    let mut file = std::fs::File::open(path)?;
    let bytes = 248320 * 4;
    let length = file.metadata()?.len() as usize;
    if length == 0 || !length.is_multiple_of(bytes) {
        return Err("captured logits must contain complete 248320-column FP32 rows".into());
    }
    let mut hash = Sha256::new();
    let mut row = vec![0; bytes];
    let mut kept = Vec::new();
    let mut candidates = Vec::new();
    let mut radix_heads = Vec::new();
    let mut radix_shifts = Vec::new();
    let mut radix_cut_bins = Vec::new();
    for _ in 0..length / bytes {
        file.read_exact(&mut row)?;
        hash.update(&row);
        let counts = row_counts(&row)?;
        kept.push(counts.kept);
        candidates.push(counts.candidates);
        radix_heads.push(counts.radix_head);
        radix_shifts.push(counts.radix_shift);
        radix_cut_bins.push(counts.radix_cut_bin);
    }
    let first_five = candidates[..5.min(candidates.len())].to_vec();
    let first_five_kept = kept[..5.min(kept.len())].to_vec();
    let first_five_radix = radix_heads[..5.min(radix_heads.len())].to_vec();
    let first_five_shift = radix_shifts[..5.min(radix_shifts.len())].to_vec();
    let first_five_bin = radix_cut_bins[..5.min(radix_cut_bins.len())].to_vec();
    let report = json!({"definition": "leone-sampler-2", "corpus_sha256": format!("{:x}", hash.finalize()), "rows": kept.len(),
        "temperature": TEMPERATURE, "top_p": TOP_P, "initial_target": INITIAL_TARGET,
        "key_shift": KEY_SHIFT, "kept": summary(&mut kept), "candidates": summary(&mut candidates),
        "radix_head": summary(&mut radix_heads), "radix_shift": summary(&mut radix_shifts),
        "radix_cut_bin": summary(&mut radix_cut_bins), "first_five_candidates": first_five,
        "first_five_kept": first_five_kept, "first_five_radix_head": first_five_radix,
        "first_five_radix_shift": first_five_shift, "first_five_radix_cut_bin": first_five_bin});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn row_counts(bytes: &[u8]) -> Result<RowCounts> {
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let sampler = Sampler::temperature(TEMPERATURE).then(Truncation::TopP(TOP_P));
    let probabilities = distribution(&values, &sampler)?;
    let kept_keys: Vec<_> = probabilities
        .probabilities()
        .iter()
        .enumerate()
        .filter(|(_, p)| **p > 0.0)
        .map(|(index, _)| descending_key(values[index]))
        .collect();
    let candidates = candidate_keys(&values, kept_keys.len());
    let radix = radix_head(&candidates, &kept_keys);
    Ok(RowCounts {
        kept: kept_keys.len(),
        candidates: candidates.len(),
        radix_head: radix.count,
        radix_shift: radix.shift,
        radix_cut_bin: radix.cut_bin,
    })
}

fn descending_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits >> 31 != 0 {
        bits
    } else {
        !(bits | 0x80000000)
    }
}

fn candidate_keys(values: &[f32], kept: usize) -> Vec<u32> {
    let mut histogram = [0_usize; 1 << (u32::BITS - KEY_SHIFT)];
    for &value in values.iter().filter(|value| value.is_finite()) {
        histogram[(descending_key(value) >> KEY_SHIFT) as usize] += 1;
    }
    let finite: usize = histogram.iter().sum();
    let mut target = INITIAL_TARGET.min(finite);
    loop {
        let boundary = histogram_boundary(&histogram, target);
        let keys: Vec<_> = values
            .iter()
            .filter(|value| value.is_finite())
            .map(|value| descending_key(*value))
            .filter(|key| (*key >> KEY_SHIFT) as usize <= boundary)
            .collect();
        if keys.len() >= kept || keys.len() == finite {
            return keys;
        }
        target = (target * 2).min(finite);
    }
}

fn histogram_boundary(histogram: &[usize], target: usize) -> usize {
    let mut count = 0;
    for (index, bucket) in histogram.iter().enumerate() {
        count += bucket;
        if count >= target {
            return index;
        }
    }
    histogram.len().saturating_sub(1)
}

struct RadixHead {
    count: usize,
    shift: usize,
    cut_bin: usize,
}

fn radix_head(candidates: &[u32], kept: &[u32]) -> RadixHead {
    if candidates.is_empty() || kept.is_empty() {
        return RadixHead {
            count: 0,
            shift: 0,
            cut_bin: 0,
        };
    }
    let minimum = *candidates.iter().min().unwrap();
    let maximum = *candidates.iter().max().unwrap();
    let cut_key = *kept.iter().max().unwrap();
    let bits = (maximum - minimum).leading_zeros();
    let shift = (32 - bits).saturating_sub(6) as usize;
    let cut_bin = ((cut_key - minimum) >> shift) as usize;
    let count = candidates
        .iter()
        .filter(|key| ((*key - minimum) >> shift) as usize <= cut_bin)
        .count();
    RadixHead {
        count,
        shift,
        cut_bin,
    }
}

fn summary(values: &mut [usize]) -> serde_json::Value {
    if values.is_empty() {
        return json!({"min": 0, "median": 0, "max": 0});
    }
    values.sort_unstable();
    json!({"min": values[0], "median": values[(values.len() - 1) / 2], "max": values[values.len() - 1]})
}
