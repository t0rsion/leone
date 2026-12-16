use leone::backend::Rows;
use leone::{
    distribution, select, Backend, BufferLayout, CpuBackend, Draw, SampleRow, SampleStatus,
    Sampler, SamplerRng, Temperature, Truncation,
};

#[test]
fn samples_match_host_and_preserve_output_tail() {
    let mut backend = CpuBackend::new();
    let logits = [
        1.0_f32,
        2.0,
        2.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let bytes: Vec<_> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let input = backend
        .upload(BufferLayout::f32(6).unwrap(), &bytes)
        .unwrap();
    let mut output = backend.allocate(BufferLayout::u32(6).unwrap()).unwrap();
    backend.write_u32(&mut output, &[99; 6]).unwrap();
    let sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
    let rng = SamplerRng::new(77);
    let rows: Vec<_> = (0..2)
        .map(|i| SampleRow {
            sampler: &sampler,
            uniform: rng.uniform(i, Draw::Select),
        })
        .collect();
    backend
        .sample_rows(Rows::new(&input, 2, 3).unwrap(), &rows, &mut output, 0)
        .unwrap();
    let mut actual = [0; 6];
    backend.read_u32(&output, &mut actual).unwrap();
    let expected = select(&distribution(&logits[..3], &sampler).unwrap(), rng, 0).unwrap();
    assert_eq!(actual, [expected, 0, 0, 1, 99, 99]);
    assert_eq!(
        SampleStatus::from_code(actual[3]).unwrap(),
        SampleStatus::NoFiniteLogit
    );
    assert!(SampleStatus::from_code(3).is_err());
}

#[test]
fn rejects_ineligible_and_invalid_rows_before_writes() {
    let mut backend = CpuBackend::new();
    let input = backend.allocate(BufferLayout::f32(2).unwrap()).unwrap();
    let mut output = backend.allocate(BufferLayout::u32(4).unwrap()).unwrap();
    let eligible = Sampler::temperature(1.0);
    for sampler in [
        Sampler::greedy(),
        Sampler::temperature(0.0),
        Sampler::temperature(f64::NAN),
        Sampler::temperature(1.0).then(Truncation::Typical(0.5)),
        Sampler::temperature(1.0).then(Truncation::TopP(0.0)),
        Sampler::temperature(1.0).then(Truncation::MinP(0.0)),
    ] {
        backend.write_u32(&mut output, &[99; 4]).unwrap();
        let rows = [
            SampleRow {
                sampler: &eligible,
                uniform: 0.5,
            },
            SampleRow {
                sampler: &sampler,
                uniform: 0.5,
            },
        ];
        assert!(backend
            .sample_rows(Rows::new(&input, 2, 1).unwrap(), &rows, &mut output, 0)
            .is_err());
        let mut actual = [0; 4];
        backend.read_u32(&output, &mut actual).unwrap();
        assert_eq!(actual, [99; 4]);
    }
}

#[test]
fn scaled_maximum_overflow_has_no_finite_status() {
    let mut backend = CpuBackend::new();
    let input = backend
        .upload(BufferLayout::f32(1).unwrap(), &f32::MAX.to_le_bytes())
        .unwrap();
    let mut output = backend.allocate(BufferLayout::u32(2).unwrap()).unwrap();
    let sampler = Sampler {
        temperature: Temperature::Scaled(f64::MIN_POSITIVE),
        truncations: vec![],
    };
    backend
        .sample_rows(
            Rows::new(&input, 1, 1).unwrap(),
            &[SampleRow {
                sampler: &sampler,
                uniform: 0.0,
            }],
            &mut output,
            0,
        )
        .unwrap();
    let mut actual = [99; 2];
    backend.read_u32(&output, &mut actual).unwrap();
    assert_eq!(actual, [0, 1]);
}

#[test]
fn sample_rows_offset_preserves_sentinels_and_rejects_short_output() {
    let mut backend = CpuBackend::new();
    let logits = [0.0_f32, 0.0];
    let bytes: Vec<_> = logits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let input = backend
        .upload(BufferLayout::f32(logits.len()).unwrap(), &bytes)
        .unwrap();
    let sampler = Sampler::temperature(0.8);
    let row = SampleRow {
        sampler: &sampler,
        uniform: 0.25,
    };
    let offset = 3;
    let mut output = backend.allocate(BufferLayout::u32(7).unwrap()).unwrap();
    backend.write_u32(&mut output, &[99; 7]).unwrap();
    backend
        .sample_rows(
            Rows::new(&input, 1, 2).unwrap(),
            &[row],
            &mut output,
            offset,
        )
        .unwrap();
    let mut actual = [0; 7];
    backend.read_u32(&output, &mut actual).unwrap();
    assert_eq!(actual[..offset], [99, 99, 99]);
    assert_eq!(actual[offset + 2..], [99, 99]);
    assert_eq!(actual[offset], 0);
    assert_eq!(actual[offset + 1], SampleStatus::Sampled as u32);

    let mut short = backend
        .allocate(BufferLayout::u32(offset + 1).unwrap())
        .unwrap();
    let error = backend
        .sample_rows(Rows::new(&input, 1, 2).unwrap(), &[row], &mut short, offset)
        .unwrap_err();
    assert_eq!(
        error,
        leone::backend::BackendError::SizeMismatch {
            name: "row u32 buffer",
            expected: offset + 2,
            actual: offset + 1,
        }
    );
}
