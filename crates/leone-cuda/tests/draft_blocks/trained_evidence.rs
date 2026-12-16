use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn compare(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: (f64, f64),
) -> Value {
    assert_eq!(actual.len(), expected.len());
    let mut failures = 0;
    let mut max_absolute = 0.0_f64;
    let mut max_bound_ratio = 0.0_f64;
    for (&actual, &expected) in actual.iter().zip(expected) {
        let error = (f64::from(actual) - f64::from(expected)).abs();
        let bound = tolerance.0 + tolerance.1 * f64::from(expected).abs();
        if !error.is_finite() || error > bound {
            failures += 1;
        }
        max_absolute = max_absolute.max(error);
        max_bound_ratio = max_bound_ratio.max(error / bound);
    }
    json!({"name": name, "elements": actual.len(), "failures": failures,
        "max_absolute": max_absolute, "max_bound_ratio": max_bound_ratio,
        "tolerance": {"absolute": tolerance.0, "relative": tolerance.1}})
}

pub(super) fn block_checks(observed: &Observed, source: &Value, logits: &[f32]) -> [Value; 3] {
    [
        compare(
            "embeddings",
            &observed.embeddings,
            &values(&source["noise_embedding"]),
            HIDDEN_TOLERANCE,
        ),
        compare(
            "hidden",
            &observed.hidden,
            &values(&source["hidden"]),
            HIDDEN_TOLERANCE,
        ),
        compare(
            "full_vocabulary_q6_q8_1_logits",
            &observed.logits,
            logits,
            HEAD_TOLERANCE,
        ),
    ]
}

pub(super) fn record(
    case: &Case,
    hardware: &leone_cuda::CudaDeviceInfo,
    checks: &[Value],
    observed: &Observed,
) -> TestResult {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("trained-draft");
    std::fs::create_dir_all(&directory)?;
    let name = format!(
        "{}-cuda-{}",
        case.specification.name,
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    let hidden = write_values(&directory, &format!("{name}-hidden.f32"), &observed.hidden)?;
    let logits = write_values(&directory, &format!("{name}-logits.f32"), &observed.logits)?;
    let report = json!({
        "schema": "leone.dflash.trained-cuda-differential.v1", "quality": "unverified",
        "scope": "deterministic target features, trained drafter, and exact paired quantized target head",
        "device": {"name": hardware.name, "compute_major": hardware.compute_major, "compute_minor": hardware.compute_minor},
        "oracle": case.manifest, "checks": checks, "memory": observed.memory, "outputs": [hidden, logits],
    });
    let path = directory.join(format!("{name}.json"));
    std::fs::write(&path, serde_json::to_vec_pretty(&report)?)?;
    eprintln!("trained draft differential: {}", path.display());
    Ok(())
}

fn write_values(directory: &Path, name: &str, values: &[f32]) -> TestResult<Value> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(directory.join(name), &bytes)?;
    Ok(
        json!({"file": name, "bytes": bytes.len(), "sha256": format!("{:x}", Sha256::digest(&bytes))}),
    )
}
