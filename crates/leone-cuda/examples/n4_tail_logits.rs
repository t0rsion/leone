mod gate_support;

use gate_support::{Arguments, GateResult};
use leone::{HybridTailLogitArm, HybridTailLogitReport, Runtime};
use leone_cuda::CudaBackend;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

const USAGE: &str = "n4_tail_logits --model PATH --tokens PATH --arm sequential|chunked \
    --output PATH [--tail-rows 512] [--kv-dtype f16]";

fn main() -> GateResult {
    let arguments = Arguments::read(
        &[
            "--model",
            "--tokens",
            "--arm",
            "--output",
            "--tail-rows",
            "--kv-dtype",
        ],
        USAGE,
    )?;
    let output = Path::new(arguments.required("--output")?);
    let sidecar = sidecar_path(output);
    if output.exists() || sidecar.exists() {
        return Err("output or sidecar already exists".into());
    }
    run(&arguments, output, &sidecar)
}

fn sidecar_path(output: &Path) -> PathBuf {
    let mut sidecar = output.as_os_str().to_os_string();
    sidecar.push(".json");
    sidecar.into()
}

fn arm(arguments: &Arguments) -> GateResult<HybridTailLogitArm> {
    match arguments.required("--arm")? {
        "sequential" => Ok(HybridTailLogitArm::Sequential),
        "chunked" => Ok(HybridTailLogitArm::Chunked),
        _ => Err("arm must be sequential or chunked".into()),
    }
}

fn run(arguments: &Arguments, output: &Path, sidecar: &Path) -> GateResult {
    let tokens = gate_support::read_tokens(Path::new(arguments.required("--tokens")?))?;
    let tail_rows = arguments.positive("--tail-rows", "512")?;
    let mut metadata = identity(arguments, tokens.len(), tail_rows)?;
    let (report, vocabulary) = evaluate(arguments, &tokens, tail_rows)?;
    validate_report(&report, tokens.len(), tail_rows, vocabulary)?;
    write_logits(output, &report.logits)?;
    finish_metadata(&mut metadata, &report, output, vocabulary)?;
    gate_support::write_json(sidecar, &metadata)
}

fn evaluate(
    arguments: &Arguments,
    tokens: &[u32],
    tail_rows: usize,
) -> GateResult<(HybridTailLogitReport, usize)> {
    let selected = arm(arguments)?;
    let dtype = arguments.kv_dtype()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, arguments.required("--model")?)?;
    let report = runtime.evaluate_hybrid_tail_logits(tokens, tail_rows, dtype, selected)?;
    Ok((report, runtime.vocab_size()))
}

fn identity(arguments: &Arguments, token_count: usize, tail_rows: usize) -> GateResult<Value> {
    Ok(json!({
        "schema": "leone.n4-tail-logits.v1",
        "quality": "unverified",
        "arm": arguments.required("--arm")?,
        "kv_dtype": arguments.value("--kv-dtype", "f16"),
        "tokens_sha256": gate_support::sha256(Path::new(arguments.required("--tokens")?))?,
        "token_count": token_count,
        "tail_rows": tail_rows,
        "model_sha256": gate_support::sha256(Path::new(arguments.required("--model")?))?,
        "binary_sha256": gate_support::sha256(&std::env::current_exe()?)?,
        "dtype": "f32le",
    }))
}

fn validate_report(
    report: &HybridTailLogitReport,
    tokens: usize,
    tail: usize,
    vocabulary: usize,
) -> GateResult {
    let expected = tail.checked_mul(vocabulary).ok_or("logit size overflow")?;
    let end = tokens.checked_sub(1).ok_or("empty token stream")?;
    let start = end.checked_sub(tail).ok_or("tail exceeds scored rows")?;
    if report.logits.len() != expected
        || report.scored_row_start != start
        || report.scored_row_end != end
    {
        return Err("runtime logit size or scored row range mismatch".into());
    }
    if report.logits.iter().any(|value| !value.is_finite()) {
        return Err("runtime returned non-finite logits".into());
    }
    Ok(())
}

fn partition_chunks(report: &HybridTailLogitReport) -> GateResult<(&[usize], &[usize])> {
    let mut rows = 0usize;
    let mut boundary = None;
    for (index, count) in report.chunk_sizes.iter().copied().enumerate() {
        if rows == report.scored_row_start {
            boundary = Some(index);
        }
        if count == 0 {
            return Err("runtime returned an empty chunk".into());
        }
        rows = rows.checked_add(count).ok_or("chunk row count overflow")?;
    }
    if rows != report.scored_row_end {
        return Err("runtime chunk sizes do not cover the scored inputs".into());
    }
    Ok(report
        .chunk_sizes
        .split_at(boundary.ok_or("missing prefix/tail boundary")?))
}

fn finish_metadata(
    metadata: &mut Value,
    report: &HybridTailLogitReport,
    output: &Path,
    vocabulary: usize,
) -> GateResult {
    let (prefix, tail) = partition_chunks(report)?;
    metadata["scored_row_range"] = json!([report.scored_row_start, report.scored_row_end - 1]);
    metadata["vocab_size"] = json!(vocabulary);
    metadata["prefill_method"] = json!(report.prefill_method.name());
    metadata["chunk_sizes"] = json!({"prefix": prefix, "tail": tail});
    metadata["wall_seconds"] = json!({"prefix": report.prefix_duration.as_secs_f64(), "tail": report.tail_duration.as_secs_f64()});
    metadata["output_sha256"] = json!(gate_support::sha256(output)?);
    metadata["output_bytes"] = json!(output.metadata()?.len());
    Ok(())
}

fn write_logits(path: &Path, logits: &[f32]) -> GateResult {
    let mut writer = BufWriter::with_capacity(262144, File::create_new(path)?);
    for value in logits {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    let expected = u64::try_from(logits.len())?
        .checked_mul(4)
        .ok_or("logit file size overflow")?;
    if writer.get_ref().metadata()?.len() != expected {
        return Err("written logit file size mismatch".into());
    }
    Ok(())
}
