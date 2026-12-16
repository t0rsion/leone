use half::f16;
use leone::{DecodeExecution, KvCacheDtype, Runtime};
use leone_cuda::{
    dequantize_k_f16, repack_q4_k, Context, CudaBackend, DeviceBuffer, Event, QuantFormat,
    QuantizedMatrixShape, Stream,
};
use leone_gguf::ref_dequant;
use rand::{rngs::SmallRng, RngCore, SeedableRng};
use sha2::{Digest, Sha256};
use std::{error::Error, num::NonZeroUsize, path::Path};

type ProbeResult<T = ()> = Result<T, Box<dyn Error>>;

const INPUT_SEED: u64 = 81_752_743_498_077;

struct MicroConfig {
    shape: QuantizedMatrixShape,
    ring_bytes: usize,
    warmup_cycles: usize,
    timed_cycles: usize,
    repetitions: usize,
}

struct MicroBuffers {
    weights: Vec<DeviceBuffer<u8>>,
    output: DeviceBuffer<u16>,
}

struct MicroProbe {
    context: Context,
    stream: Stream,
    buffers: MicroBuffers,
    expected: Vec<u16>,
    input_sha256: String,
}

fn main() -> ProbeResult {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 7 {
        return Err("expected a mode and six probe arguments".into());
    }
    match args.first().map(String::as_str) {
        Some("micro") => micro(&args),
        Some("model") => model(&args),
        _ => Err("expected micro or model probe mode".into()),
    }
}

fn positive_values(args: &[String]) -> ProbeResult<Vec<usize>> {
    args.iter()
        .map(|value| {
            value
                .parse::<NonZeroUsize>()
                .map(NonZeroUsize::get)
                .map_err(Into::into)
        })
        .collect()
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn source_identity() -> String {
    format!(
        "\"kernel_sha256\":\"{}\",\"probe_sha256\":\"{}\",\"release\":{}",
        digest(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/ie_cuda_expanded.cu"
        ))),
        digest(include_bytes!("q4_prefill_conversion.rs")),
        !cfg!(debug_assertions),
    )
}

fn micro(args: &[String]) -> ProbeResult {
    let config = micro_config(args)?;
    let mut probe = prepare_micro(&config)?;
    warm_micro(&mut probe, &config)?;
    let samples = measure_micro(&probe.context, &probe.stream, &mut probe.buffers, &config)?;
    check_output(&probe.buffers.output, &probe.expected)?;
    print_micro(&config, &probe.buffers, &probe.input_sha256, &samples);
    Ok(())
}

fn micro_config(args: &[String]) -> ProbeResult<MicroConfig> {
    let values = positive_values(&args[1..])?;
    Ok(MicroConfig {
        shape: QuantizedMatrixShape::new(values[0], values[1], QuantFormat::Q4K)?,
        ring_bytes: values[2],
        warmup_cycles: values[3],
        timed_cycles: values[4],
        repetitions: values[5],
    })
}

fn prepare_micro(config: &MicroConfig) -> ProbeResult<MicroProbe> {
    let source = micro_input(config.shape);
    let input_sha256 = digest(&source);
    let expected = scalar_fp16(&source, config.shape)?;
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let buffers = micro_buffers(&context, &source, config)?;
    Ok(MicroProbe {
        context,
        stream,
        buffers,
        expected,
        input_sha256,
    })
}

fn warm_micro(probe: &mut MicroProbe, config: &MicroConfig) -> ProbeResult {
    launch_cycles(
        &probe.stream,
        &mut probe.buffers,
        config.shape,
        config.warmup_cycles,
    )?;
    probe.stream.synchronize()?;
    check_output(&probe.buffers.output, &probe.expected)
}

fn micro_input(shape: QuantizedMatrixShape) -> Vec<u8> {
    let mut source = vec![0; shape.bytes()];
    SmallRng::seed_from_u64(INPUT_SEED).fill_bytes(&mut source);
    for block in source.chunks_exact_mut(144) {
        block[..2].copy_from_slice(&0x2800_u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x2400_u16.to_le_bytes());
    }
    source
}

fn scalar_fp16(source: &[u8], shape: QuantizedMatrixShape) -> ProbeResult<Vec<u16>> {
    let mut expected = Vec::with_capacity(shape.rows() * shape.columns());
    for row in source.chunks_exact(shape.row_bytes()) {
        let values = ref_dequant::q4_k::dequant_row(row, shape.columns())?;
        expected.extend(
            values
                .into_iter()
                .map(|value| f16::from_f32(value).to_bits()),
        );
    }
    Ok(expected)
}

fn micro_buffers(
    context: &Context,
    source: &[u8],
    config: &MicroConfig,
) -> ProbeResult<MicroBuffers> {
    let repacked = repack_q4_k(source)?;
    let sets = config.ring_bytes.div_ceil(config.shape.bytes());
    let weights = (0..sets)
        .map(|_| context.copy_to_device(&repacked))
        .collect::<Result<_, _>>()?;
    let output = context.alloc(config.shape.rows() * config.shape.columns())?;
    Ok(MicroBuffers { weights, output })
}

fn launch_cycles(
    stream: &Stream,
    buffers: &mut MicroBuffers,
    shape: QuantizedMatrixShape,
    cycles: usize,
) -> ProbeResult {
    for _ in 0..cycles {
        for weights in &buffers.weights {
            dequantize_k_f16(stream, weights, &mut buffers.output, shape)?;
        }
    }
    Ok(())
}

fn measure_micro(
    context: &Context,
    stream: &Stream,
    buffers: &mut MicroBuffers,
    config: &MicroConfig,
) -> ProbeResult<Vec<f64>> {
    let launches = buffers.weights.len() * config.timed_cycles;
    let mut samples = Vec::with_capacity(config.repetitions);
    let mut start = Event::new(context)?;
    let mut end = Event::new(context)?;
    for _ in 0..config.repetitions {
        start.record(stream)?;
        launch_cycles(stream, buffers, config.shape, config.timed_cycles)?;
        end.record(stream)?;
        end.synchronize()?;
        samples.push(f64::from(Event::elapsed_ms(&start, &end)?) * 1_000.0 / launches as f64);
    }
    Ok(samples)
}

fn check_output(output: &DeviceBuffer<u16>, expected: &[u16]) -> ProbeResult {
    let mut observed = vec![0; expected.len()];
    output.copy_to(&mut observed)?;
    if let Some(index) = observed.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "FP16 oracle mismatch at {index}: {} != {}",
            observed[index], expected[index]
        )
        .into());
    }
    Ok(())
}

fn print_micro(config: &MicroConfig, buffers: &MicroBuffers, source_hash: &str, samples: &[f64]) {
    println!(
        "{{\"mode\":\"micro\",{},\"rows\":{},\"columns\":{},\"matrix_bytes\":{},\"ring_sets\":{},\"ring_bytes\":{},\"warmup_cycles\":{},\"timed_cycles\":{},\"input_sha256\":\"{}\",\"oracle\":\"gguf-scalar-fp16-bitwise\",\"oracle_values\":{},\"oracle_passed\":true,\"samples_us\":{:?}}}",
        source_identity(), config.shape.rows(), config.shape.columns(), config.shape.bytes(),
        buffers.weights.len(), buffers.weights.len() * config.shape.bytes(),
        config.warmup_cycles, config.timed_cycles, source_hash, buffers.output.len(), samples,
    );
}

fn model(args: &[String]) -> ProbeResult {
    let values = positive_values(&args[2..])?;
    let prompt = vec![1; values[0]];
    let decode = values[1];
    let warmups = values[2];
    let repetitions = values[3];
    let chunk = values[4];
    let mut runtime = Runtime::load(CudaBackend::new(0)?, Path::new(&args[1]))?;
    let mut transcript = None;
    let mut samples = Vec::with_capacity(repetitions);
    for repetition in 0..warmups + repetitions {
        let run = runtime.benchmark_decode_with_prefill_chunk(
            &prompt,
            decode,
            KvCacheDtype::F16,
            DecodeExecution::Graph,
            chunk,
        )?;
        if transcript
            .as_ref()
            .is_some_and(|previous| previous != &run.transcript_sha256)
        {
            return Err("model transcript changed between repetitions".into());
        }
        transcript = Some(run.transcript_sha256.clone());
        if repetition >= warmups {
            samples.push(run);
        }
    }
    print_model(&samples);
    Ok(())
}

fn print_model(samples: &[leone::DecodeBenchmarkRun]) {
    let run = &samples[0];
    let prefill: Vec<_> = samples
        .iter()
        .map(|run| run.prefill_duration.as_secs_f64() * 1_000.0)
        .collect();
    let ttft: Vec<_> = samples
        .iter()
        .map(|run| run.ttft_duration.as_secs_f64() * 1_000.0)
        .collect();
    let decode: Vec<_> = samples
        .iter()
        .map(|run| run.decode_duration.as_secs_f64() * 1_000.0)
        .collect();
    println!(
        "{{\"mode\":\"model\",{},\"prompt_tokens\":{},\"decode_evaluations\":{},\"transcript_sha256\":\"{}\",\"prefill_samples_ms\":{:?},\"ttft_samples_ms\":{:?},\"decode_samples_ms\":{:?}}}",
        source_identity(), run.prompt_tokens, run.decode_tokens, run.transcript_sha256,
        prefill, ttft, decode,
    );
}
