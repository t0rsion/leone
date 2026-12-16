use leone::backend::{Backend, BufferLayout};
use rand::{rngs::SmallRng, Rng};

pub(crate) fn upload<B: Backend>(backend: &mut B, values: &[f32]) -> B::Buffer {
    let bytes = leone::test_support::f32_bytes(values);
    backend
        .upload(BufferLayout::f32(values.len()).unwrap(), &bytes)
        .unwrap()
}

pub(crate) fn read<B: Backend>(backend: &mut B, buffer: &B::Buffer, count: usize) -> Vec<f32> {
    let mut values = vec![0.0; count];
    backend.read_f32(buffer, &mut values).unwrap();
    values
}

pub(crate) fn random(rng: &mut SmallRng, count: usize, low: f32, high: f32) -> Vec<f32> {
    (0..count).map(|_| rng.random_range(low..=high)).collect()
}

pub(crate) fn max_scaled_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| {
            assert!(
                a.is_finite() && e.is_finite(),
                "non-finite comparison: {a} vs {e}"
            );
            (f64::from(a) - e).abs() / e.abs().max(1.0)
        })
        .fold(0.0, f64::max)
}

pub(crate) fn bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "element {i}: {a} vs {e}");
    }
}
