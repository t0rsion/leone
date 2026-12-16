use crate::{
    cases::{self, Case},
    fp64, fuzz,
    input::{Options, Rows},
    reference, Result,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Counts {
    cases: u64,
    ok_pairs: u64,
    err_pairs: u64,
    pub mismatches: u64,
    first: Vec<Value>,
    families: BTreeMap<String, u64>,
    features: BTreeMap<String, u64>,
}

impl Counts {
    fn compare(&mut self, row: usize, logits: &[f32], case: &Case) {
        self.cases += 1;
        let fast = leone::distribution(logits, &case.fast());
        let reference = reference::reference_distribution(logits, &case.reference());
        let difference = match (fast, reference) {
            (Ok(a), Ok(b)) => {
                self.ok_pairs += 1;
                probabilities(a.probabilities(), &b)
            }
            (Err(a), Err(b)) => {
                self.err_pairs += 1;
                let (a, b) = (format!("{a:?}"), format!("{b:?}"));
                (a != b).then(|| json!({"kind": "error", "fast_error": a, "reference_error": b}))
            }
            (a, b) => Some(
                json!({"kind": "result_variant", "fast_error": a.err().map(|e| format!("{e:?}")), "reference_error": b.err().map(|e| format!("{e:?}"))}),
            ),
        };
        if let Some(mut difference) = difference {
            self.mismatches += 1;
            if self.first.len() < 20 {
                let fields = difference.as_object_mut().unwrap();
                for field in ["index", "fast_bits", "reference_bits"] {
                    fields.entry(field).or_insert(Value::Null);
                }
                difference["row"] = json!(row);
                difference["case"] = json!(case.label());
                self.first.push(difference);
            }
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.cases += other.cases;
        self.ok_pairs += other.ok_pairs;
        self.err_pairs += other.err_pairs;
        self.mismatches += other.mismatches;
        self.first.extend(other.first);
        self.first.sort_by_key(|v| v["row"].as_u64().unwrap());
        self.first.truncate(20);
        for (key, count) in other.families {
            *self.families.entry(key).or_default() += count;
        }
        for (key, count) in other.features {
            *self.features.entry(key).or_default() += count;
        }
        self
    }

    pub fn json(&self) -> Value {
        json!({"cases_compared": self.cases, "ok_pairs": self.ok_pairs, "err_pairs": self.err_pairs,
            "mismatches": self.mismatches, "first_mismatches": self.first,
            "family_counts": self.families, "feature_counts": self.features})
    }
}

fn probabilities(a: &[f64], b: &[f64]) -> Option<Value> {
    if a.len() != b.len() {
        let index = a.len().min(b.len());
        return Some(
            json!({"kind": "length", "index": index, "fast_length": a.len(), "reference_length": b.len(),
            "fast_bits": a.get(index).map(|v| v.to_bits()), "reference_bits": b.get(index).map(|v| v.to_bits())}),
        );
    }
    a.iter().zip(b).enumerate().find(|(_, (a, b))| a.to_bits() != b.to_bits()).map(|(i, (a, b))| {
        json!({"kind": "bits", "index": i, "fast_bits": a.to_bits(), "reference_bits": b.to_bits()})
    })
}

pub fn captured(rows: &mut Rows, options: &Options) -> Result<(Counts, Counts, fp64::Counts)> {
    let gate = cases::gate();
    let cross = cases::cross(options.vocab);
    let count = rows.count;
    (0..count)
        .map(|index| rows.read(index).map(|row| (index, row)))
        .par_bridge()
        .map(|row| compare_row(row, &gate, &cross, options.cross_stride))
        .try_reduce(
            || {
                (
                    Counts::default(),
                    Counts::default(),
                    fp64::Counts::default(),
                )
            },
            |a, b| Ok((a.0.merge(b.0), a.1.merge(b.1), a.2.merge(b.2))),
        )
}

fn compare_row(
    row: Result<(usize, Vec<f32>)>,
    gate: &[Case],
    cross: &[Case],
    stride: usize,
) -> Result<(Counts, Counts, fp64::Counts)> {
    let (index, logits) = row?;
    let mut g = Counts::default();
    let mut c = Counts::default();
    let mut oracle = fp64::Counts::default();
    for case in gate {
        g.compare(index, &logits, case);
        oracle.compare(&logits, case);
    }
    if index % stride == 0 {
        for case in cross {
            c.compare(index, &logits, case);
        }
    }
    Ok((g, c, oracle))
}

pub fn fuzz(count: usize) -> Counts {
    let mut rng = SmallRng::seed_from_u64(fuzz::SEED);
    let seeds: Vec<u64> = (0..count).map(|_| rng.random()).collect();
    seeds
        .into_par_iter()
        .enumerate()
        .map(|(index, seed)| {
            let (row, case, family, features) = fuzz::generate(seed);
            let mut counts = Counts::default();
            counts.compare(index, &row, &case);
            counts.families.insert(family.into(), 1);
            counts.features.extend(features.into_iter().map(|f| (f, 1)));
            for mismatch in &mut counts.first {
                mismatch["seed"] = json!(seed);
                mismatch["family"] = json!(family);
            }
            counts
        })
        .reduce(Counts::default, Counts::merge)
}

pub fn run(rows: &mut Rows, options: &Options) -> Result<(Value, Value, bool)> {
    // Exactness uses every CPU in the affinity mask; `--threads` sizes only
    // the timed sampler workers.
    let pool = rayon::ThreadPoolBuilder::new().build()?;
    let (gate, cross, oracle) = pool.install(|| captured(rows, options))?;
    let fuzz = pool.install(|| fuzz(options.fuzz_cases));
    let identical = gate.mismatches + cross.mismatches + fuzz.mismatches == 0;
    let value = json!({"gate": gate.json(), "cross": cross.json(), "fuzz": fuzz.json(),
        "fuzz_seed": fuzz::SEED,
        "fuzz_seed_rule": "SmallRng seeded from fuzz_seed draws one u64 seed per case; each case uses SmallRng seeded from its seed",
        "cross_stride": options.cross_stride,
        "fuzz_family_minimum_lengths": {"nan_mixed": 2, "negative_infinity_mixed": 2, "positive_infinity_mixed": 2, "signed_zeros": 3}});
    Ok((value, oracle.json(), identical))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_compare_bits_and_lengths() {
        assert!(probabilities(&[1.0], &[1.0]).is_none());
        let signed_zero = probabilities(&[0.0], &[-0.0]).unwrap();
        assert_eq!(signed_zero["kind"], "bits");
        assert_eq!(signed_zero["index"], 0);
        assert_eq!(signed_zero["fast_bits"], 0.0_f64.to_bits());
        assert_eq!(signed_zero["reference_bits"], (-0.0_f64).to_bits());
        let length = probabilities(&[1.0], &[]).unwrap();
        assert_eq!(length["kind"], "length");
        assert_eq!(length["index"], 0);
        assert!(length["reference_bits"].is_null());
    }

    #[test]
    fn errors_are_compared_and_counted() {
        let mut counts = Counts::default();
        counts.compare(0, &[1.0], &cases::at(0.0, vec![]));
        assert_eq!(counts.cases, 1);
        assert_eq!(counts.err_pairs, 1);
        assert_eq!(counts.mismatches, 0);
    }

    #[test]
    fn merge_keeps_earliest_mismatches() {
        let later = Counts {
            mismatches: 20,
            first: (20..40).map(|row| json!({"row": row})).collect(),
            ..Counts::default()
        };
        let earlier = Counts {
            mismatches: 20,
            first: (0..20).map(|row| json!({"row": row})).collect(),
            ..Counts::default()
        };
        let merged = later.merge(earlier);
        assert_eq!(merged.mismatches, 40);
        assert_eq!(merged.first.len(), 20);
        assert_eq!(merged.first[0]["row"], 0);
        assert_eq!(merged.first[19]["row"], 19);
    }
}
