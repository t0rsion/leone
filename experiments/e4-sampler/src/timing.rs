use crate::{
    cases::{self, Stage},
    input::{Options, Rows},
    reference, Result,
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, hint::black_box, num::NonZeroUsize, time::Instant};

pub const RULE: &str =
    "5 repetitions after 1 warmup; statistic: median per-row time; pass statistic: median of 5";
type Samples = BTreeMap<&'static str, Vec<Vec<u64>>>;

pub fn run(rows: &mut Rows, options: &Options) -> Result<Value> {
    if options.skip_timing {
        return Ok(json!({"skipped": true, "rule": RULE}));
    }
    let indices: Vec<usize> = (0..rows.count).step_by(options.timing_stride).collect();
    let workloads = [
        ("head_top_p", cases::gate()[0].fast()),
        ("head_top_k", cases::gate()[1].fast()),
        ("full_none", cases::at(0.8, vec![]).fast()),
        (
            "full_typical",
            cases::at(0.8, vec![Stage::Typical(0.95)]).fast(),
        ),
    ];
    let reference = cases::gate()[0].reference();
    let workers = leone::SamplerWorkers::new(NonZeroUsize::new(options.threads).unwrap())?;
    let groups = groups(&indices);
    let mut samples = Samples::new();
    for repetition in 0..=5 {
        single_repetition(
            rows,
            &indices,
            &workloads,
            &reference,
            repetition,
            &mut samples,
        )?;
        worker_repetition(
            rows,
            &groups,
            &workers,
            &workloads[0].1,
            repetition,
            &mut samples,
        )?;
    }
    let mut result = json!({"skipped": false, "rule": RULE, "row_indices": indices,
        "worker_step_row_indices": groups, "worker_threads": options.threads,
        "single_row_pool_threads": rayon::current_num_threads(),
        "single_row_rule": "leone::distribution on the calling thread; rows above 32,768 entries split across the global rayon pool",
        "worker_rule": "5 consecutive selected rows per step; final step wraps to the first selected row; statistic: median wall time per step"});
    for (name, samples) in samples {
        result[name] = statistics(samples);
    }
    let speedup = result["reference_top_p"]["median_ns"].as_f64().unwrap()
        / result["head_top_p"]["median_ns"].as_f64().unwrap();
    result["reference_top_p_speedup"] = json!(speedup);
    Ok(result)
}

fn single_repetition(
    rows: &mut Rows,
    indices: &[usize],
    workloads: &[(&'static str, leone::Sampler)],
    reference: &reference::Sampler,
    repetition: usize,
    samples: &mut Samples,
) -> Result<()> {
    for &index in indices {
        let logits = rows.read(index)?;
        for (name, sampler) in workloads {
            let ns = measure(|| leone::distribution(black_box(&logits), black_box(sampler)));
            record(samples, name, repetition, ns);
        }
        let ns = measure(|| reference::distribution(black_box(&logits), black_box(reference)));
        record(samples, "reference_top_p", repetition, ns);
    }
    Ok(())
}

fn groups(indices: &[usize]) -> Vec<Vec<usize>> {
    (0..indices.len())
        .step_by(5)
        .map(|start| {
            (0..5)
                .map(|i| indices[(start + i) % indices.len()])
                .collect()
        })
        .collect()
}

fn worker_repetition(
    rows: &mut Rows,
    groups: &[Vec<usize>],
    workers: &leone::SamplerWorkers,
    sampler: &leone::Sampler,
    repetition: usize,
    samples: &mut Samples,
) -> Result<()> {
    for group in groups {
        let logits = group
            .iter()
            .map(|&i| rows.read(i))
            .collect::<Result<Vec<_>>>()?;
        let batch: Vec<_> = logits
            .iter()
            .map(|row| leone::SamplerRow {
                logits: row,
                sampler,
            })
            .collect();
        let ns = measure(|| workers.distributions(black_box(&batch)));
        record(samples, "worker_step_5x_top_p", repetition, ns);
    }
    Ok(())
}

fn measure<T>(call: impl FnOnce() -> T) -> u64 {
    let start = Instant::now();
    let result = call();
    let elapsed = start.elapsed().as_nanos() as u64;
    black_box(&result);
    drop(result);
    elapsed
}

fn record(samples: &mut Samples, name: &'static str, repetition: usize, ns: u64) {
    if repetition != 0 {
        samples.entry(name).or_insert_with(|| vec![vec![]; 5])[repetition - 1].push(ns);
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

fn statistics(samples: Vec<Vec<u64>>) -> Value {
    let repetitions: Vec<f64> = samples
        .iter()
        .map(|s| median(&s.iter().map(|&n| n as f64).collect::<Vec<_>>()))
        .collect();
    let mut all: Vec<u64> = samples.iter().flatten().copied().collect();
    all.sort_unstable();
    let p99 = all[(99 * all.len()).div_ceil(100) - 1];
    json!({"samples_ns": samples, "repetition_medians_ns": repetitions, "median_ns": median(&repetitions),
        "minimum_ns": repetitions.iter().copied().reduce(f64::min), "maximum_ns": repetitions.iter().copied().reduce(f64::max),
        "p99_ns": p99, "p99_rule": "nearest rank over all samples"})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_use_repetition_medians_and_pooled_p99() {
        let samples = (1..=5).map(|n| vec![n, n + 10]).collect();
        let result = statistics(samples);
        assert_eq!(
            result["repetition_medians_ns"],
            json!([6.0, 7.0, 8.0, 9.0, 10.0])
        );
        assert_eq!(result["median_ns"], 8.0);
        assert_eq!(result["minimum_ns"], 6.0);
        assert_eq!(result["maximum_ns"], 10.0);
        assert_eq!(result["p99_ns"], 15);
    }
}
