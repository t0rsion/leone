use super::*;
use leone::{distribution, SampleStatus};

#[path = "../../tests/sampler_rows/corpus.rs"]
mod corpus;
#[path = "../../../leone/src/sampler/cr_exp.rs"]
mod host_exp;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Returns the final nonzero kept list in token order through the production kernel.
fn debug_kept(
    context: &Context,
    stream: &Stream,
    logits: &[f32],
    row: SampleRow<'_>,
) -> crate::Result<(u32, Vec<(u32, u64)>)> {
    let input = context.copy_to_device(logits)?;
    let mut output = context.alloc(2)?;
    let mut debug = context.copy_to_device(&vec![0.0; logits.len()])?;
    let mut scratch = Scratch::new(context, logits.len(), 1)?;
    scratch.prepare(context, stream, logits.len(), &[row])?;
    sample_rows(
        stream,
        &input,
        &mut output,
        0,
        &mut scratch,
        Some(&mut debug),
    )?;
    stream.synchronize()?;
    let mut words = [0; 2];
    output.copy_to(&mut words)?;
    let mut probabilities = vec![0.0; logits.len()];
    debug.copy_to(&mut probabilities)?;
    Ok((words[1], kept(&probabilities)))
}

fn kept(probabilities: &[f64]) -> Vec<(u32, u64)> {
    probabilities
        .iter()
        .enumerate()
        .filter(|(_, p)| **p > 0.0)
        .map(|(i, p)| (i as u32, p.to_bits()))
        .collect()
}

#[test]
#[ignore = "requires CUDA; compares final kept probability bits with host distributions"]
fn final_kept_bits() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let mut seed = 0x61ef18a5b9532d77;
    for width in corpus::WIDTHS {
        for case in 0..120 {
            let values = corpus::logits(width, case, &mut seed);
            let sampler = corpus::policy(case, width);
            let row = SampleRow {
                sampler: &sampler,
                uniform: corpus::uniform(case),
            };
            let (status, actual) = debug_kept(&context, &stream, &values, row)?;
            match distribution(&values, &sampler) {
                Ok(expected) => {
                    assert_eq!(status, SampleStatus::Sampled as u32);
                    assert_eq!(
                        actual,
                        kept(expected.probabilities()),
                        "width={width}, case={case}"
                    );
                }
                Err(leone::SamplerError::AllNaN) => {
                    assert_eq!(status, SampleStatus::NoFiniteLogit as u32)
                }
                Err(error) => panic!("unexpected host error: {error}"),
            }
        }
    }
    Ok(())
}

fn check_exp(context: &Context, stream: &Stream, arguments: &[f64]) -> TestResult {
    let input = context.copy_to_device(arguments)?;
    let mut output = context.alloc(arguments.len())?;
    // SAFETY: Both buffers cover arguments.len() binary64 values on the stream device.
    check(
        unsafe {
            ffi::sampler::ie_sampler_exp(
                input.const_ptr(),
                output.mut_ptr(),
                arguments.len(),
                stream.raw(),
            )
        },
        "test sampler exp",
    )?;
    stream.synchronize()?;
    let mut actual = vec![0.0; arguments.len()];
    output.copy_to(&mut actual)?;
    for (&x, actual) in arguments.iter().zip(actual) {
        let expected = host_exp::cr_exp(x);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "exp({x:?}), bits={:016x}",
            x.to_bits()
        );
    }
    Ok(())
}

fn worst_cases() -> Vec<f64> {
    let fixture = include_str!("../../../leone/tests/fixtures/exp-worst-cases-subset.wc");
    let mut bits = 0_i128;
    fixture
        .lines()
        .map(|line| line.split('#').next().unwrap().trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            bits += i128::from_str_radix(line, 36).unwrap();
            f64::from_bits(u64::try_from(bits).unwrap())
        })
        .collect()
}

#[test]
#[ignore = "requires CUDA; checks 100000000 arguments, committed worst cases, and edges"]
fn cr_exp_bits() -> TestResult {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    check_exp(&context, &stream, &worst_cases())?;
    let edges = [
        -0.0,
        0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        -1000.0,
        -745.1332191019411,
        -708.3964185322641,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ];
    check_exp(&context, &stream, &edges)?;
    let mut seed = 0x348fea0d915c3e71;
    for _ in 0..100 {
        let arguments: Vec<_> = (0..1_000_000)
            .map(|_| {
                let unit = (corpus::random(&mut seed) >> 11) as f64 / (1_u64 << 53) as f64;
                -1000.0 * unit
            })
            .collect();
        check_exp(&context, &stream, &arguments)?;
    }
    Ok(())
}

#[test]
fn inline_policy_capacity_and_abi() {
    assert_eq!(std::mem::size_of::<Configuration>(), 784);
    assert_eq!(std::mem::size_of::<Policy>(), 32);
    assert_eq!(std::mem::size_of::<Stage>(), 16);
    let sampler = leone::Sampler::temperature(0.8).then(Truncation::TopP(0.95));
    let row = SampleRow {
        sampler: &sampler,
        uniform: 0.25,
    };
    assert!(inline_configuration(&[row; 8]).is_some());
    assert!(inline_configuration(&[row; 9]).is_none());
    let sampler = leone::Sampler {
        truncations: vec![Truncation::TopP(0.95); 33],
        ..sampler
    };
    assert!(inline_configuration(&[SampleRow {
        sampler: &sampler,
        ..row
    }])
    .is_none());
}

#[test]
fn external_encoding_preserves_bits_and_offsets() {
    let samplers = [
        leone::Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        leone::Sampler::temperature(1e300),
    ];
    let rows = [
        SampleRow {
            sampler: &samplers[0],
            uniform: f64::from_bits(1),
        },
        SampleRow {
            sampler: &samplers[1],
            uniform: 0.5,
        },
    ];
    let mut words = Vec::new();
    encode(&rows, &mut words);
    assert_eq!(words.len(), 10);
    assert_eq!(words[1].to_bits(), 1);
    assert_eq!(words[2].to_bits(), 0);
    assert_eq!(words[3].to_bits(), 1);
    assert_eq!(words[6].to_bits(), 1);
    assert_eq!(words[7].to_bits(), 0);
    assert_eq!(&words[8..], &[1.0, 0.95]);
}
