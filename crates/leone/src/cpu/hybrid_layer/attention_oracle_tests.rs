use super::*;

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 43 + seed * 7) % 31) as f32 / 17.0 - 0.8)
        .collect()
}

fn rope_oracle(
    row: &[f32],
    rotary: usize,
    theta: f64,
    sections: [usize; 3],
    positions: [usize; 3],
) -> Vec<f64> {
    let half = rotary / 2;
    let mut axes = vec![0; half];
    for axis in [1, 2] {
        for pair in 0..sections[axis] {
            axes[axis + pair * 3] = axis;
        }
    }
    let mut result: Vec<_> = row.iter().map(|value| f64::from(*value)).collect();
    for pair in 0..half {
        let phase = positions[axes[pair]] as f64 * theta.powf(-((2 * pair) as f64) / rotary as f64);
        let left = f64::from(row[pair]);
        let right = f64::from(row[pair + half]);
        result[pair] = left * phase.cos() - right * phase.sin();
        result[pair + half] = left * phase.sin() + right * phase.cos();
    }
    result
}

fn near(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (f64::from(*actual) - expected).abs() < 4e-6,
            "actual={actual} expected={expected}"
        );
    }
}

#[test]
fn partial_interleaved_rotary_matches_fp64_and_preserves_tail_bits() {
    for (head, rotary, sections) in [(24, 6, [1, 1, 1]), (256, 64, [11, 11, 10])] {
        let mut backend = CpuBackend::new();
        let input = values(head * 3, 2);
        let mut output = allocate(&mut backend, input.len()).unwrap();
        output.f32_mut().unwrap().copy_from_slice(&input);
        let shape = PartialRotary::new(head, rotary, 10000000.0, sections).unwrap();
        shape.apply(&mut output, [4, 7, 13]).unwrap();
        for (actual, original) in output
            .f32()
            .unwrap()
            .chunks_exact(head)
            .zip(input.chunks_exact(head))
        {
            near(
                actual,
                &rope_oracle(original, rotary, 10000000.0, sections, [4, 7, 13]),
            );
            assert!(actual[rotary..]
                .iter()
                .zip(&original[rotary..])
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

fn fp64_attention(query: &[f32], keys: &[Vec<f32>], values: &[Vec<f32>]) -> Vec<f64> {
    let scale = (query.len() as f64).sqrt().recip();
    let mut weights: Vec<_> = keys
        .iter()
        .map(|row| {
            query
                .iter()
                .zip(row)
                .map(|(q, k)| f64::from(*q) * f64::from(*k))
                .sum::<f64>()
                * scale
        })
        .collect();
    let maximum = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for weight in &mut weights {
        *weight = (*weight - maximum).exp();
    }
    let total = weights.iter().sum::<f64>();
    (0..query.len())
        .map(|dimension| {
            weights
                .iter()
                .zip(values)
                .map(|(weight, row)| weight / total * f64::from(row[dimension]))
                .sum()
        })
        .collect()
}

fn oracle_rows(
    cache: &[f32],
    current: &[f32],
    shape: AttentionShape,
    head: usize,
    prefix: usize,
) -> Vec<Vec<f32>> {
    let width = shape.head_dim();
    let start = head * shape.max_context() * width;
    let mut rows: Vec<_> = cache[start..start + prefix * width]
        .chunks_exact(width)
        .map(<[f32]>::to_vec)
        .collect();
    rows.push(current[head * width..(head + 1) * width].to_vec());
    rows
}

#[test]
fn grouped_attention_with_candidate_row_matches_fp64() {
    let shape = AttentionShape::new(4, 2, 3, 5).unwrap();
    let keys = values(shape.cache_elements().unwrap(), 1);
    let cached_values = values(shape.cache_elements().unwrap(), 2);
    let key = values(shape.projected_kv_elements().unwrap(), 3);
    let value = values(shape.projected_kv_elements().unwrap(), 4);
    let query = values(shape.query_elements().unwrap(), 5);
    let rows = AttentionRows {
        shape,
        prefix: 3,
        keys: &keys,
        values: &cached_values,
        key: &key,
        value: &value,
    };
    for (head, query) in query.chunks_exact(shape.head_dim()).enumerate() {
        let mut output = vec![0.0; shape.head_dim()];
        rows.head(head / 2, query, &mut [0.0; 4], &mut output);
        let keys = oracle_rows(&keys, &key, shape, head / 2, 3);
        let values = oracle_rows(&cached_values, &value, shape, head / 2, 3);
        near(&output, &fp64_attention(query, &keys, &values));
    }
}
