use crate::{
    input::{Options, Rows},
    Result,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
};

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn git(args: &[&str]) -> Result<String> {
    let result = Command::new("git")
        .current_dir(root())
        .args(args)
        .output()?;
    if !result.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&result.stderr)
        )
        .into());
    }
    Ok(String::from_utf8(result.stdout)?.trim().into())
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub fn source() -> Result<Value> {
    // `git ls-files` enumerates the sampler sources, so a split of the module stays covered.
    let sampler_sources = git(&[
        "ls-files",
        "--",
        "crates/leone/src/sampler.rs",
        "crates/leone/src/sampler",
    ])?;
    let sampler_sources: Vec<&str> = sampler_sources.lines().collect();
    Ok(json!({"commit": git(&["rev-parse", "HEAD"])?,
        "dirty": !git(&["status", "--porcelain", "--", ".", ":(exclude)experiments", ":(exclude)receipts"])?.is_empty(),
        "sampler_sha256": sha256(&root().join("crates/leone/src/sampler.rs"))?,
        "sampler_sources_sha256": source_hashes(&sampler_sources)?,
        "harness_sources_sha256": source_hashes(&[
            "experiments/e4-sampler/build.rs", "experiments/e4-sampler/src/reference.rs",
            "experiments/e4-sampler/src/exact.rs", "experiments/e4-sampler/src/fp64.rs"
        ])?,
        "reference_commit": env!("E4_REFERENCE_COMMIT"), "reference_blob": env!("E4_REFERENCE_BLOB"), "rustc": env!("E4_RUSTC"),
        "reference_blobs": {
            "sampler.rs": env!("E4_REFERENCE_BLOB"),
            "sampler/cr_exp.rs": env!("E4_REFERENCE_CR_EXP_BLOB"),
            "sampler/cr_log.rs": env!("E4_REFERENCE_CR_LOG_BLOB"),
            "sampler/exact_sum.rs": env!("E4_REFERENCE_EXACT_SUM_BLOB"),
            "sampler/tests.rs": env!("E4_REFERENCE_TESTS_BLOB")
        }, "reference_entry_point": "reference_distribution" }))
}

fn source_hashes(paths: &[&str]) -> Result<Value> {
    let mut hashes = serde_json::Map::new();
    for path in paths {
        hashes.insert((*path).into(), json!(sha256(&root().join(path))?));
    }
    Ok(Value::Object(hashes))
}

pub fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn redact(value: Value) -> Value {
    match value {
        Value::String(s) if Path::new(&s).is_absolute() => json!(file_name(Path::new(&s))),
        Value::Array(a) => Value::Array(a.into_iter().map(redact).collect()),
        Value::Object(o) => Value::Object(
            o.into_iter()
                .map(|(k, v)| (redact_string(k), redact(v)))
                .collect(),
        ),
        other => other,
    }
}

fn redact_string(value: String) -> String {
    if Path::new(&value).is_absolute() {
        file_name(Path::new(&value))
    } else {
        value
    }
}

pub fn command() -> Value {
    json!(std::env::args().map(redact_string).collect::<Vec<_>>())
}

pub fn input(options: &Options, rows: &Rows) -> Result<Value> {
    let metadata: Value = serde_json::from_reader(File::open(&options.metadata)?)?;
    Ok(
        json!({"logits": file_name(&options.logits), "byte_length": rows.byte_length,
        "sha256": sha256(&options.logits)?, "rows": rows.count, "vocab": options.vocab,
        "capture_metadata": redact(metadata)}),
    )
}

fn field(path: &str, key: &str) -> Option<String> {
    fs::read_to_string(path)
        .ok()?
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim() == key)
        .map(|(_, value)| value.trim().into())
}

pub fn hardware() -> Value {
    json!({"cpu_model": field("/proc/cpuinfo", "model name"),
        "logical_cpu_count": fs::read_to_string("/proc/cpuinfo").ok().map(|s| s.lines().filter(|l| l.starts_with("processor\t")).count()),
        "affinity_list": field("/proc/self/status", "Cpus_allowed_list")})
}

pub fn clocks(hardware: &Value) -> Result<Value> {
    let Some(affinity) = hardware["affinity_list"].as_str() else {
        return Ok(Value::Null);
    };
    let mut values = serde_json::Map::new();
    for part in affinity.split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        for cpu in first.parse::<usize>()?..=last.parse::<usize>()? {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq");
            values.insert(cpu.to_string(), json!({
                "scaling_governor": fs::read_to_string(format!("{path}/scaling_governor")).ok().map(|v| v.trim().to_owned()),
                "scaling_cur_freq": fs::read_to_string(format!("{path}/scaling_cur_freq")).ok().and_then(|v| v.trim().parse::<u64>().ok())
            }));
        }
    }
    Ok(Value::Object(values))
}

pub fn verdict(identical: bool, timing: &Value) -> Value {
    let ms = |name: &str| timing[name]["median_ns"].as_f64().map(|ns| ns / 1e6);
    let (p, k) = (ms("head_top_p"), ms("head_top_k"));
    let head_pass = p.zip(k).map(|(p, k)| p < 0.5 && k < 0.5);
    let pass = if identical { head_pass } else { Some(false) };
    json!({"identical": identical, "head_top_p_median_ms": p, "head_top_k_median_ms": k,
        "head_target_ms": 0.5, "head_pass": head_pass, "full_none_median_ms": ms("full_none"),
        "full_typical_median_ms": ms("full_typical"), "pass": pass})
}

pub fn write(path: &Path, receipt: &Value) -> Result<()> {
    let mut file = File::create(path)?;
    serde_json::to_writer_pretty(&mut file, receipt)?;
    writeln!(file)?;
    Ok(())
}
