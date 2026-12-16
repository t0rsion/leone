mod support;
use leone::backend::{fallback, Rows};
use leone::{
    Backend, BackendError, BufferLayout, CpuBackend, SampleRow, SampleStatus, Sampler, Truncation,
};
use leone_cuda::CudaBackend;
use std::error::Error;
use std::io::{Read, Seek, SeekFrom};
use std::num::NonZeroUsize;
use support::upload_f32 as upload;

#[path = "sampler_rows/corpus.rs"]
mod corpus;

type TestResult = Result<(), Box<dyn Error>>;

fn differential(
    gpu: &mut CudaBackend,
    cpu: &mut CpuBackend,
    logits: &[f32],
    width: usize,
    rows: &[SampleRow<'_>],
) -> TestResult {
    let actual = sample_words(gpu, logits, width, rows, false)?;
    let expected = sample_words(cpu, logits, width, rows, true)?;
    assert_eq!(actual, expected, "width={width}, policies={rows:?}");
    Ok(())
}

fn sample_words<B: Backend>(
    backend: &mut B,
    logits: &[f32],
    width: usize,
    rows: &[SampleRow<'_>],
    reference: bool,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let input = upload(backend, logits)?;
    let mut words = vec![0xdeadbeef; 2 * rows.len() + 2];
    let mut output = backend.allocate(BufferLayout::u32(words.len())?)?;
    backend.write_u32(&mut output, &words)?;
    let input = Rows::new(&input, rows.len(), width)?;
    if reference {
        fallback::sample_rows(backend, input, rows, &mut output, 0)?;
    } else {
        backend.sample_rows(input, rows, &mut output, 0)?;
    }
    backend.read_u32(&output, &mut words)?;
    assert_eq!(&words[2 * rows.len()..], &[0xdeadbeef; 2]);
    Ok(words)
}

#[test]
#[ignore = "requires CUDA; compares 20480 seeded rows with the CPU fallback"]
fn seeded_rows() -> TestResult {
    let mut gpu = CudaBackend::new(0)?;
    let mut cpu = CpuBackend::new();
    let mut seed = 0x61ef18a5b9532d77;
    for batch in 0..320 {
        let width = corpus::WIDTHS[if batch < 6 { batch } else { batch % 4 }];
        let policies: Vec<_> = (0..64)
            .map(|r| corpus::policy(batch * 64 + r, width))
            .collect();
        let rows: Vec<_> = policies
            .iter()
            .enumerate()
            .map(|(r, sampler)| SampleRow {
                sampler,
                uniform: corpus::uniform(batch + r),
            })
            .collect();
        let values: Vec<_> = (0..64)
            .flat_map(|r| corpus::logits(width, batch * 64 + r, &mut seed))
            .collect();
        differential(&mut gpu, &mut cpu, &values, width, &rows)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and LEONE_E4_LOGITS; checks every eighth captured row"]
fn captured_rows() -> TestResult {
    let (mut file, count) = captured_file()?;
    let width = 248320;
    let row_bytes = width * 4;
    let policies = captured_policies();
    let mut gpu = CudaBackend::new(0)?;
    let mut cpu = CpuBackend::new();
    let mut bytes = vec![0; row_bytes];
    for index in (0..count).step_by(8) {
        file.seek(SeekFrom::Start((index * row_bytes) as u64))?;
        file.read_exact(&mut bytes)?;
        let values: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for sampler in &policies {
            let rows: Vec<_> = (0..6)
                .map(|i| SampleRow {
                    sampler,
                    uniform: corpus::uniform(i),
                })
                .collect();
            differential(&mut gpu, &mut cpu, &values.repeat(rows.len()), width, &rows)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and LEONE_E4_LOGITS; runs two five-row calls for sanitizers"]
fn captured_rows_sanitizer() -> TestResult {
    let (mut file, count) = captured_file()?;
    assert!(count >= 5, "sanitizer workloads require five captured rows");
    let width = 248320;
    let mut bytes = vec![0; 5 * width * 4];
    file.read_exact(&mut bytes)?;
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut gpu = CudaBackend::new(0)?;
    let mut cpu = CpuBackend::new();
    for stage in [
        Truncation::TopP(0.95),
        Truncation::TopK(NonZeroUsize::new(40).unwrap()),
    ] {
        let sampler = Sampler::temperature(0.8).then(stage);
        let rows: Vec<_> = (0..5)
            .map(|i| SampleRow {
                sampler: &sampler,
                uniform: (i as f64 + 0.5) / 5.0,
            })
            .collect();
        differential(&mut gpu, &mut cpu, &values, width, &rows)?;
    }
    Ok(())
}

fn captured_file() -> Result<(std::fs::File, usize), Box<dyn Error>> {
    let path = std::env::var_os("LEONE_E4_LOGITS").expect(
        "LEONE_E4_LOGITS must name row-major little-endian f32 logits, 248320 values per row",
    );
    let file = std::fs::File::open(path)?;
    let length = file.metadata()?.len() as usize;
    let row_bytes = 248320 * 4;
    assert!(
        length > 0 && length.is_multiple_of(row_bytes),
        "LEONE_E4_LOGITS has incomplete or empty rows"
    );
    Ok((file, length / row_bytes))
}

fn captured_policies() -> [Sampler; 4] {
    let k = Truncation::TopK(NonZeroUsize::new(40).unwrap());
    let p = Truncation::TopP(0.95);
    let m = Truncation::MinP(0.05);
    [
        Sampler::temperature(0.8).then(p),
        Sampler::temperature(0.8).then(k),
        Sampler::temperature(0.8).then(m),
        Sampler::temperature(0.8).then(k).then(p).then(m),
    ]
}

#[test]
#[ignore = "requires CUDA; checks exact cumulative boundaries and large tied prefixes"]
fn cumulative_boundaries() -> TestResult {
    let mut gpu = CudaBackend::new(0)?;
    let mut cpu = CpuBackend::new();
    for width in [2, 1024, 32768, 248320] {
        let sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.5));
        let values = vec![0.0; width];
        let distribution = leone::distribution(&values, &sampler)?;
        let boundary = distribution.probabilities()[0];
        for uniform in [
            boundary,
            f64::from_bits(boundary.to_bits() - 1),
            f64::from_bits(boundary.to_bits() + 1),
        ] {
            differential(
                &mut gpu,
                &mut cpu,
                &values,
                width,
                &[SampleRow {
                    sampler: &sampler,
                    uniform,
                }],
            )?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA; checks the documented Host cap and validation before writes"]
fn host_cap_and_rejections() -> TestResult {
    let mut gpu = CudaBackend::new(0)?;
    let input = gpu.allocate(BufferLayout::f32(262145)?)?;
    let mut output = gpu.allocate(BufferLayout::u32(4)?)?;
    let sampler = Sampler::temperature(1.0);
    gpu.sample_rows(
        Rows::new(&input, 1, 262145)?,
        &[SampleRow {
            sampler: &sampler,
            uniform: 0.5,
        }],
        &mut output,
        0,
    )?;
    let mut words = [0; 4];
    gpu.read_u32(&output, &mut words)?;
    assert_eq!(&words[..2], &[0, SampleStatus::Host as u32]);
    rejection_checks(&mut gpu, &input, &mut output, &sampler)
}

#[test]
#[ignore = "requires CUDA; checks offset writes, sentinels, and short output validation"]
fn output_offset_preserves_sentinels_and_rejects_short_output() -> TestResult {
    let mut gpu = CudaBackend::new(0)?;
    let input = upload(&mut gpu, &[0.0, 0.0])?;
    let sampler = Sampler::temperature(0.8);
    let offset = 3;
    let words = offset_words(&mut gpu, &input, &sampler, offset)?;
    assert_offset_words(&words, offset);
    assert_short_output(&mut gpu, &input, &sampler, offset)?;
    Ok(())
}

fn offset_words(
    gpu: &mut CudaBackend,
    input: &leone_cuda::CudaBuffer,
    sampler: &Sampler,
    offset: usize,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let row = SampleRow {
        sampler,
        uniform: 0.25,
    };
    let mut output = gpu.allocate(BufferLayout::u32(7)?)?;
    gpu.write_u32(&mut output, &[99; 7])?;
    gpu.sample_rows(Rows::new(input, 1, 2)?, &[row], &mut output, offset)?;
    let mut words = [0; 7];
    gpu.read_u32(&output, &mut words)?;
    Ok(words.to_vec())
}

fn assert_offset_words(words: &[u32], offset: usize) {
    assert_eq!(&words[..offset], &[99, 99, 99]);
    assert_eq!(
        &words[offset..offset + 2],
        &[0, SampleStatus::Sampled as u32]
    );
    assert_eq!(&words[offset + 2..], &[99, 99]);
}

fn assert_short_output(
    gpu: &mut CudaBackend,
    input: &leone_cuda::CudaBuffer,
    sampler: &Sampler,
    offset: usize,
) -> TestResult {
    let row = SampleRow {
        sampler,
        uniform: 0.25,
    };
    let mut short = gpu.allocate(BufferLayout::u32(offset + 1)?)?;
    let error = gpu
        .sample_rows(Rows::new(input, 1, 2)?, &[row], &mut short, offset)
        .unwrap_err();
    assert_eq!(
        error,
        BackendError::SizeMismatch {
            name: "sample output",
            expected: offset + 2,
            actual: offset + 1,
        }
    );
    Ok(())
}

fn rejection_checks(
    gpu: &mut CudaBackend,
    input: &leone_cuda::CudaBuffer,
    output: &mut leone_cuda::CudaBuffer,
    sampler: &Sampler,
) -> TestResult {
    let mut words = [0; 4];
    for bad in [
        Sampler::greedy(),
        sampler.clone().then(Truncation::TopP(0.0)),
        sampler.clone().then(Truncation::MinP(0.0)),
    ] {
        gpu.write_u32(output, &[99; 4])?;
        let rows = [
            SampleRow {
                sampler,
                uniform: 0.0,
            },
            SampleRow {
                sampler: &bad,
                uniform: 0.0,
            },
        ];
        assert!(gpu
            .sample_rows(Rows::new(input, 2, 1)?, &rows, output, 0)
            .is_err());
        gpu.read_u32(output, &mut words)?;
        assert_eq!(words, [99; 4]);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA; checks scratch reuse and inline/external policy transitions"]
fn persistent_scratch() -> TestResult {
    let mut gpu = CudaBackend::new(0)?;
    let mut cpu = CpuBackend::new();
    let mut seed = 19;
    let values = corpus::logits(9 * 32768, 8, &mut seed);
    let (input, mut actual) = reuse_buffers(&mut gpu, &values)?;
    let (host, mut expected) = reuse_buffers(&mut cpu, &values)?;
    let sampler = Sampler::temperature(0.8).then(Truncation::TopK(NonZeroUsize::new(1).unwrap()));
    let mut warm = sampler.clone();
    warm.truncations.extend([Truncation::TopP(1.0); 63]);
    reuse_call(&mut gpu, &input, &mut actual, &warm, 9, 32768)?;
    let before = gpu.memory_accounting();
    for (rows, width) in [(1, 1), (8, 1024), (9, 2048), (5, 32768), (2, 2)] {
        reuse_pair(
            &mut gpu,
            &mut cpu,
            (&input, &host),
            (&mut actual, &mut expected),
            rows,
            width,
        )?;
        assert_eq!(gpu.memory_accounting(), before);
    }
    Ok(())
}

fn reuse_buffers<B: Backend>(
    backend: &mut B,
    values: &[f32],
) -> Result<(B::Buffer, B::Buffer), Box<dyn Error>> {
    Ok((
        upload(backend, values)?,
        backend.allocate(BufferLayout::u32(18)?)?,
    ))
}

fn reuse_call(
    backend: &mut CudaBackend,
    input: &leone_cuda::CudaBuffer,
    output: &mut leone_cuda::CudaBuffer,
    sampler: &Sampler,
    count: usize,
    width: usize,
) -> TestResult {
    let rows = vec![
        SampleRow {
            sampler,
            uniform: 0.5
        };
        count
    ];
    backend.sample_rows(Rows::new(input, count, width)?, &rows, output, 0)?;
    backend.synchronize()?;
    Ok(())
}

fn reuse_pair(
    gpu: &mut CudaBackend,
    cpu: &mut CpuBackend,
    inputs: (&leone_cuda::CudaBuffer, &leone::CpuBuffer),
    outputs: (&mut leone_cuda::CudaBuffer, &mut leone::CpuBuffer),
    count: usize,
    width: usize,
) -> TestResult {
    let sampler = Sampler::temperature(0.8)
        .then(Truncation::TopP(0.95))
        .then(Truncation::MinP(0.05));
    let rows = vec![
        SampleRow {
            sampler: &sampler,
            uniform: 0.5
        };
        count
    ];
    gpu.write_u32(outputs.0, &[99; 18])?;
    cpu.write_u32(outputs.1, &[99; 18])?;
    gpu.sample_rows(Rows::new(inputs.0, count, width)?, &rows, outputs.0, 0)?;
    fallback::sample_rows(cpu, Rows::new(inputs.1, count, width)?, &rows, outputs.1, 0)?;
    let mut actual = [0; 18];
    let mut expected = [0; 18];
    gpu.read_u32(outputs.0, &mut actual)?;
    cpu.read_u32(outputs.1, &mut expected)?;
    assert_eq!(actual, expected);
    Ok(())
}
