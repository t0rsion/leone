use crate::cli_args::{invalid_data_error as invalid, parse_flags, FlagCursor};
use crate::sampling_args::{SamplingArgs, SamplingCommand};
use leone::{distribution, same_seed_disagreement, total_variation, Sampler, Temperature};
use leone_gguf::model::ModelConfig;
use leone_gguf::qwen35::Qwen35Config;
use leone_gguf::{Gguf, MetadataArray, MetadataValue};
use leone_receipt::{sha256_file, ArtifactRef, QualityExecution, QualityPurpose};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug)]
struct QualityArgs {
    oracle: PathBuf,
    subject: PathBuf,
    tokens: PathBuf,
    oracle_model: PathBuf,
    subject_model: PathBuf,
    row_range: Option<(usize, usize)>,
    sampler: Option<Sampler>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct KldStats {
    mean: f64,
    p50: f64,
    p99: f64,
    max: f64,
    top1_agreement: f64,
    first: FirstDifferences,
    draws: Option<DrawStats>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct FirstDifferences {
    logit: Option<(usize, usize, u32, u32)>,
    top1: Option<(usize, usize, usize, f64, f64)>,
}

impl FirstDifferences {
    fn bits_match(&mut self, row: usize, left: &[f32], right: &[f32]) -> bool {
        let Some(token) = left
            .iter()
            .zip(right)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        else {
            return true;
        };
        self.logit
            .get_or_insert((row, token, left[token].to_bits(), right[token].to_bits()));
        false
    }

    fn top1_matches(&mut self, row: usize, left: &[f32], right: &[f32]) -> io::Result<bool> {
        let a = argmax(left)?;
        let b = argmax(right)?;
        if a != b {
            self.top1
                .get_or_insert_with(|| (row, a, b, margin(left, a), margin(right, b)));
        }
        Ok(a == b)
    }

    fn print(self) {
        if let Some((row, token, left, right)) = self.logit {
            println!("first logit difference: row {row}, token {token}, oracle {left:#010x}, subject {right:#010x}");
        } else {
            println!("first logit difference: none");
        }
        if let Some((row, left, right, a, b)) = self.top1 {
            println!("first top1 difference: row {row}, oracle {left} (margin {a}), subject {right} (margin {b})");
        } else {
            println!("first top1 difference: none");
        }
    }
}

fn margin(logits: &[f32], winner: usize) -> f64 {
    let second = logits[..winner]
        .iter()
        .chain(&logits[winner + 1..])
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    f64::from(logits[winner]) - f64::from(second)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RowScore {
    sum: f64,
    max: f64,
    max_row: usize,
}

impl RowScore {
    fn add(&mut self, row: usize, value: f64) {
        self.sum += value;
        if value > self.max {
            self.max = value;
            self.max_row = row;
        }
    }

    fn print(self, label: &str, count: usize) {
        println!("{label} mean: {}", self.sum / count as f64);
        println!("{label} max: {} at row {}", self.max, self.max_row);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct DrawStats {
    sum_tv: f64,
    disagreement: RowScore,
    subject_only: RowScore,
    oracle_only: RowScore,
}

impl DrawStats {
    fn add(
        &mut self,
        row: usize,
        oracle: &[f32],
        subject: &[f32],
        policy: &Sampler,
    ) -> Result<(), leone::SamplerError> {
        let left = distribution(oracle, policy)?;
        let right = distribution(subject, policy)?;
        self.sum_tv += total_variation(&left, &right)?;
        self.disagreement
            .add(row, same_seed_disagreement(&left, &right)?);
        self.subject_only
            .add(row, right.mass_outside_support(&left)?);
        self.oracle_only
            .add(row, left.mass_outside_support(&right)?);
        Ok(())
    }
}

pub(crate) fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    let (sample_count, stats) = measure_quality(&arguments)?;
    print_quality_stats(sample_count, stats);
    Ok(())
}

fn measure_quality(arguments: &QualityArgs) -> Result<(usize, KldStats), Box<dyn Error>> {
    let available_rows = token_count(&arguments.tokens)? - 1;
    let (first_row, sample_count) = scored_rows(arguments.row_range, available_rows)?;
    let vocab_size = paired_vocab(arguments)?;
    let stats = measure(
        &arguments.oracle,
        &arguments.subject,
        available_rows,
        first_row,
        sample_count,
        vocab_size,
        arguments.sampler.as_ref(),
    )?;
    Ok((sample_count, stats))
}

fn token_count(path: &Path) -> Result<usize, io::Error> {
    let bytes = fs::metadata(path)?.len();
    if bytes % 4 != 0 {
        return Err(invalid("token file size must be a multiple of four bytes"));
    }
    let count = usize::try_from(bytes / 4).map_err(|_| invalid("token count overflowed"))?;
    if count < 2 {
        return Err(invalid("quality needs at least two tokens"));
    }
    Ok(count)
}

fn scored_rows(
    range: Option<(usize, usize)>,
    available_rows: usize,
) -> Result<(usize, usize), io::Error> {
    let (first, last) = range.unwrap_or((0, available_rows - 1));
    if first > last || last >= available_rows {
        return Err(invalid("scored row range exceeds available logits"));
    }
    Ok((first, last - first + 1))
}

fn print_quality_stats(sample_count: usize, stats: KldStats) {
    println!("samples: {sample_count}");
    println!("KLD mean: {:.9} nats", stats.mean);
    println!("KLD p50:  {:.9} nats", stats.p50);
    println!("KLD p99:  {:.9} nats", stats.p99);
    println!("KLD max:  {:.9} nats", stats.max);
    println!("top1 agreement: {:.9}", stats.top1_agreement);
    stats.first.print();
    if let Some(draws) = stats.draws {
        println!(
            "sampler total variation mean: {}",
            draws.sum_tv / sample_count as f64
        );
        draws
            .disagreement
            .print("same-seed token disagreement", sample_count);
        draws
            .subject_only
            .print("subject mass outside oracle support", sample_count);
        draws
            .oracle_only
            .print("oracle mass outside subject support", sample_count);
    }
}

fn paired_vocab(arguments: &QualityArgs) -> Result<usize, Box<dyn Error>> {
    let oracle = Gguf::open(&arguments.oracle_model)?;
    let reference = model_vocab_size(&oracle)?;
    let subject = Gguf::open(&arguments.subject_model)?;
    let size = model_vocab_size(&subject)?;
    if reference != size {
        return Err(invalid(format!(
            "oracle vocab size {reference} differs from subject vocab size {size}"
        ))
        .into());
    }
    let size = usize::try_from(size)?;
    check_token_order(oracle.metadata(), subject.metadata(), size)?;
    Ok(size)
}

fn check_token_order(
    left: &std::collections::BTreeMap<String, MetadataValue>,
    right: &std::collections::BTreeMap<String, MetadataValue>,
    size: usize,
) -> Result<(), io::Error> {
    let key = "tokenizer.ggml.tokens";
    let Some(MetadataValue::Array(MetadataArray::String(tokens))) = left.get(key) else {
        return Err(invalid("quality comparison requires tokenizer.ggml.tokens"));
    };
    if tokens.len() != size || left.get(key) != right.get(key) {
        return Err(invalid(
            "token strings or token order differ between models",
        ));
    }
    Ok(())
}

fn model_vocab_size(gguf: &Gguf) -> Result<u64, Box<dyn Error>> {
    let metadata = gguf.metadata();
    if metadata
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        == Some("qwen35")
    {
        Qwen35Config::from_metadata(metadata)?;
        return qwen35_vocab_size(metadata);
    }
    Ok(ModelConfig::from_metadata(metadata)?.vocab_size)
}

fn qwen35_vocab_size(
    metadata: &std::collections::BTreeMap<String, MetadataValue>,
) -> Result<u64, Box<dyn Error>> {
    let Some(MetadataValue::Array(MetadataArray::String(tokens))) =
        metadata.get("tokenizer.ggml.tokens")
    else {
        return Err(invalid("Qwen3.5 tokenizer token array is missing").into());
    };
    if tokens.is_empty() {
        return Err(invalid("Qwen3.5 tokenizer token array is empty").into());
    }
    Ok(u64::try_from(tokens.len())?)
}

pub(crate) fn public_model_artifact(path: &Path) -> Result<ArtifactRef, Box<dyn Error>> {
    Ok(ArtifactRef {
        sha256: sha256_file(path)?,
        path: crate::public_artifact_path(path)?,
    })
}

pub(crate) fn quality_execution_for_backend(backend: &str) -> QualityExecution {
    QualityExecution {
        backend: backend.to_owned(),
        platform: build_platform().to_owned(),
        target: env!("LEONE_BUILD_TARGET").to_owned(),
        profile: env!("LEONE_BUILD_PROFILE").to_owned(),
        source_tree_dirty: env!("LEONE_SOURCE_DIRTY") == "true",
        source_commit: env!("LEONE_SOURCE_COMMIT").to_owned(),
        source_tree_sha256: Some(env!("LEONE_SOURCE_TREE_SHA256").to_owned()),
        purpose: Some(QualityPurpose::Gate),
    }
}

fn build_platform() -> &'static str {
    match env!("LEONE_BUILD_TARGET") {
        "x86_64-unknown-linux-gnu" => "linux-x86_64",
        "aarch64-apple-darwin" => "darwin-arm64",
        _ => "unknown",
    }
}

fn parse(arguments: &[String]) -> Result<QualityArgs, io::Error> {
    let mut parsed = QualityBuilder::default();
    parse_flags("quality", arguments, |flags| parsed.parse(flags))?;
    parsed.finish()
}

#[derive(Default)]
struct QualityBuilder {
    oracle: Option<PathBuf>,
    subject: Option<PathBuf>,
    tokens: Option<PathBuf>,
    oracle_model: Option<PathBuf>,
    subject_model: Option<PathBuf>,
    score_row_first: Option<usize>,
    score_row_last: Option<usize>,
    sampling: SamplingArgs,
}

impl QualityBuilder {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let target = match flags.name() {
            "--oracle" => &mut self.oracle,
            "--subject" => &mut self.subject,
            "--tokens" => &mut self.tokens,
            "--oracle-model" => &mut self.oracle_model,
            "--subject-model" => &mut self.subject_model,
            _ => return self.parse_scoring(flags),
        };
        *target = Some(flags.value()?.into());
        Ok(true)
    }

    fn parse_scoring(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let name = flags.name();
        let target = match name {
            "--score-row-first" => &mut self.score_row_first,
            "--score-row-last" => &mut self.score_row_last,
            "--temperature" | "--temp" | "--top-k" | "--top-p" | "--min-p" => {
                return flags.parse_sampling(&mut self.sampling, SamplingCommand::Generate);
            }
            _ => return Ok(false),
        };
        *target = Some(
            flags
                .value()?
                .parse()
                .map_err(|_| invalid(format!("{name} must be a nonnegative integer")))?,
        );
        Ok(true)
    }

    fn finish(self) -> Result<QualityArgs, io::Error> {
        Ok(QualityArgs {
            sampler: draw_policy(self.sampling.sampler)?,
            oracle: required(self.oracle, "--oracle")?,
            subject: required(self.subject, "--subject")?,
            tokens: required(self.tokens, "--tokens")?,
            oracle_model: required(self.oracle_model, "--oracle-model")?,
            subject_model: required(self.subject_model, "--subject-model")?,
            row_range: quality_row_range(self.score_row_first, self.score_row_last)?,
        })
    }
}

fn draw_policy(policy: Sampler) -> Result<Option<Sampler>, io::Error> {
    match policy.temperature {
        Temperature::Greedy if policy.truncations.is_empty() => Ok(None),
        Temperature::Greedy => Err(invalid("draw comparison requires --temperature")),
        Temperature::Scaled(_) => {
            policy
                .validate()
                .map_err(|error| invalid(error.to_string()))?;
            Ok(Some(policy))
        }
    }
}

fn quality_row_range(
    first: Option<usize>,
    last: Option<usize>,
) -> Result<Option<(usize, usize)>, io::Error> {
    match (first, last) {
        (None, None) => Ok(None),
        (Some(first), Some(last)) => Ok(Some((first, last))),
        _ => Err(invalid(
            "quality requires both --score-row-first and --score-row-last",
        )),
    }
}

fn measure(
    oracle_path: &Path,
    subject_path: &Path,
    available_rows: usize,
    first_row: usize,
    sample_count: usize,
    vocab_size: usize,
    sampler: Option<&Sampler>,
) -> Result<KldStats, io::Error> {
    if first_row
        .checked_add(sample_count)
        .is_none_or(|end| end > available_rows)
    {
        return Err(invalid("scored row range exceeds available logits"));
    }
    let row_bytes = measurement_row_bytes(sample_count, vocab_size)?;
    let expected_bytes = expected_artifact_bytes(available_rows, row_bytes)?;
    check_artifact_size(oracle_path, expected_bytes, "oracle")?;
    check_artifact_size(subject_path, expected_bytes, "subject")?;
    let RowStats {
        values,
        top1_matches,
        first,
        draws,
    } = measure_rows(
        oracle_path,
        subject_path,
        first_row,
        sample_count,
        vocab_size,
        row_bytes,
        sampler,
    )?;
    let mut sorted = values;
    sorted.sort_by(f64::total_cmp);
    let sum: f64 = sorted.iter().sum();
    Ok(KldStats {
        mean: sum / sample_count as f64,
        p50: percentile(&sorted, 0.50),
        p99: percentile(&sorted, 0.99),
        max: sorted[sample_count - 1],
        top1_agreement: top1_matches as f64 / sample_count as f64,
        first,
        draws: sampler.map(|_| draws),
    })
}

fn measurement_row_bytes(sample_count: usize, vocab_size: usize) -> Result<usize, io::Error> {
    if sample_count == 0 || vocab_size == 0 {
        return Err(invalid("KLD dimensions must be nonzero"));
    }
    vocab_size
        .checked_mul(4)
        .ok_or_else(|| invalid("logit row size overflowed"))
}

fn expected_artifact_bytes(sample_count: usize, row_bytes: usize) -> Result<u64, io::Error> {
    sample_count
        .checked_mul(row_bytes)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| invalid("logit artifact size overflowed"))
}

struct RowStats {
    values: Vec<f64>,
    top1_matches: usize,
    first: FirstDifferences,
    draws: DrawStats,
}

fn measure_rows(
    oracle_path: &Path,
    subject_path: &Path,
    first_row: usize,
    sample_count: usize,
    vocab_size: usize,
    row_bytes: usize,
    sampler: Option<&Sampler>,
) -> Result<RowStats, io::Error> {
    let first_byte = expected_artifact_bytes(first_row, row_bytes)?;
    let mut oracle = LogitRows::open(oracle_path, first_byte, vocab_size)?;
    let mut subject = LogitRows::open(subject_path, first_byte, vocab_size)?;
    let mut bytes = vec![0_u8; row_bytes];
    let zero = RowScore {
        sum: 0.0,
        max: 0.0,
        max_row: first_row,
    };
    let mut stats = RowStats {
        values: Vec::with_capacity(sample_count),
        top1_matches: 0,
        first: FirstDifferences::default(),
        draws: DrawStats {
            sum_tv: 0.0,
            disagreement: zero,
            subject_only: zero,
            oracle_only: zero,
        },
    };
    for position in 0..sample_count {
        let left = oracle.read(&mut bytes)?;
        let right = subject.read(&mut bytes)?;
        stats.observe(first_row + position, left, right, sampler)?;
        if (position + 1) % 128 == 0 {
            eprintln!(
                "computed KLD for {}/{} positions",
                position + 1,
                sample_count
            );
        }
    }
    Ok(stats)
}

impl RowStats {
    fn identical_row(&mut self, logits: &[f32], sampler: Option<&Sampler>) -> io::Result<()> {
        // Equal finite rows have zero divergence. The draw can still fail.
        if let Some(policy) = sampler {
            distribution(logits, policy).map_err(|error| invalid(error.to_string()))?;
        }
        self.values.push(0.0);
        self.top1_matches += 1;
        Ok(())
    }

    fn observe(
        &mut self,
        row: usize,
        left: &[f32],
        right: &[f32],
        sampler: Option<&Sampler>,
    ) -> Result<(), io::Error> {
        if self.first.bits_match(row, left, right) && left.iter().all(|x| x.is_finite()) {
            return self.identical_row(left, sampler);
        }
        self.values.push(position_kld(left, right)?);
        self.top1_matches += usize::from(self.first.top1_matches(row, left, right)?);
        if let Some(policy) = sampler {
            self.draws
                .add(row, left, right, policy)
                .map_err(|error| invalid(error.to_string()))?;
        }
        Ok(())
    }
}

struct LogitRows {
    file: File,
    row: Vec<f32>,
}

impl LogitRows {
    fn open(path: &Path, first_byte: u64, vocab: usize) -> io::Result<Self> {
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(first_byte))?;
        Ok(Self {
            file,
            row: vec![0.0; vocab],
        })
    }

    fn read(&mut self, bytes: &mut [u8]) -> io::Result<&[f32]> {
        self.file.read_exact(bytes)?;
        decode_f32(bytes, &mut self.row);
        Ok(&self.row)
    }
}

pub(crate) fn position_kld(oracle: &[f32], subject: &[f32]) -> Result<f64, io::Error> {
    let oracle_lse = logsumexp(oracle)?;
    let subject_lse = logsumexp(subject)?;
    let mut kld = 0.0_f64;
    for (&oracle_logit, &subject_logit) in oracle.iter().zip(subject) {
        if oracle_logit == f32::NEG_INFINITY {
            continue;
        }
        if !oracle_logit.is_finite() || !subject_logit.is_finite() {
            return Err(invalid("a scored logit is not finite"));
        }
        let log_p = f64::from(oracle_logit) - oracle_lse;
        let log_q = f64::from(subject_logit) - subject_lse;
        kld += log_p.exp() * (log_p - log_q);
    }
    if (-1e-12..=0.0).contains(&kld) {
        Ok(0.0)
    } else if !kld.is_finite() || kld < 0.0 {
        Err(invalid(format!("computed invalid KLD value {kld}")))
    } else {
        Ok(kld)
    }
}

pub(crate) fn logsumexp(values: &[f32]) -> Result<f64, io::Error> {
    if values.iter().any(|value| value.is_nan()) {
        return Err(invalid("logit row contains NaN"));
    }
    let maximum = values
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .ok_or_else(|| invalid("logit row is empty"))?;
    if !maximum.is_finite() {
        return Err(invalid("logit row has no finite value"));
    }
    let sum: f64 = values
        .iter()
        .map(|value| (f64::from(*value) - f64::from(maximum)).exp())
        .sum();
    Ok(f64::from(maximum) + sum.ln())
}

pub(crate) fn argmax(values: &[f32]) -> Result<usize, io::Error> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| !value.is_nan())
        .max_by(|(left_index, left), (right_index, right)| {
            left.partial_cmp(right)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| right_index.cmp(left_index))
        })
        .map(|(index, _)| index)
        .ok_or_else(|| invalid("logit row contains only NaN"))
}

pub(crate) fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let rank = percentile * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let fraction = rank - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

pub(crate) fn decode_f32(bytes: &[u8], output: &mut [f32]) {
    for (encoded, value) in bytes.chunks_exact(4).zip(output) {
        *value = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
    }
}

fn check_artifact_size(path: &Path, expected: u64, name: &str) -> Result<(), io::Error> {
    let actual = fs::metadata(path)?.len();
    if actual != expected {
        return Err(invalid(format!(
            "{name} artifact has {actual} bytes, expected {expected}"
        )));
    }
    Ok(())
}

fn required<T>(value: Option<T>, flag: &str) -> Result<T, io::Error> {
    value.ok_or_else(|| invalid(format!("quality requires {flag}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_args::test_flags;
    use std::io::Write;

    fn artifact(path: &Path, rows: &[[f32; 3]]) {
        let mut file = File::create(path).unwrap();
        for row in rows {
            for value in row {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
    }

    #[test]
    fn sampled_rows_require_the_same_token_ids() {
        let tokens = |pair: [&str; 2]| {
            std::collections::BTreeMap::from([(
                "tokenizer.ggml.tokens".into(),
                MetadataValue::Array(MetadataArray::String(pair.map(str::to_owned).to_vec())),
            )])
        };
        let left = tokens(["ab", "c"]);
        check_token_order(&left, &left, 2).unwrap();
        assert!(check_token_order(&left, &left, 3).is_err());
        assert!(check_token_order(&left, &tokens(["c", "ab"]), 2).is_err());
        assert!(check_token_order(&left, &tokens(["a", "bc"]), 2).is_err());
    }

    #[test]
    fn quality_checks_token_order_without_sampling_flags() {
        let oracle = crate::logit_digest::fixture::hybrid_model(Some(0));
        let subject = crate::logit_digest::fixture::hybrid_model(Some(1));
        let arguments = QualityArgs {
            oracle: PathBuf::new(),
            subject: PathBuf::new(),
            tokens: PathBuf::new(),
            oracle_model: oracle.path().to_owned(),
            subject_model: subject.path().to_owned(),
            row_range: None,
            sampler: None,
        };
        let error = paired_vocab(&arguments).expect_err("token order must be checked");
        assert!(error
            .to_string()
            .contains("token strings or token order differ"));
    }

    #[test]
    fn argmax_uses_the_lowest_token_for_numeric_ties() {
        assert_eq!(argmax(&[3.0, 3.0]).unwrap(), 0);
        assert_eq!(argmax(&[-0.0, 0.0]).unwrap(), 0);
        assert_eq!(argmax(&[0.0, -0.0]).unwrap(), 0);
    }

    #[test]
    fn sampled_comparison_respects_row_offsets_and_truncation() {
        let directory = tempfile::tempdir().unwrap();
        let oracle = directory.path().join("oracle.f32");
        let subject = directory.path().join("subject.f32");
        artifact(&oracle, &[[0.0, 1.0, 2.0]; 3]);
        artifact(
            &subject,
            &[[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 3.0, 2.0]],
        );
        let policy = leone::Sampler::temperature(0.8).then(leone::Truncation::TopP(0.2));
        let plain = measure(&oracle, &subject, 3, 1, 2, 3, None).unwrap();
        let stats = measure(&oracle, &subject, 3, 1, 2, 3, Some(&policy)).unwrap();
        assert_eq!(stats.mean, plain.mean);
        assert_eq!(stats.top1_agreement, plain.top1_agreement);
        assert!(plain.draws.is_none());
        let draws = stats.draws.unwrap();
        assert_eq!(draws.sum_tv / 2.0, 0.5);
        for score in [draws.disagreement, draws.subject_only, draws.oracle_only] {
            assert_eq!(score.sum / 2.0, 0.5);
            assert_eq!(score.max, 1.0);
            assert_eq!(score.max_row, 2);
        }
    }

    #[test]
    fn quality_accepts_only_defined_draw_policies() {
        let parse_with = |extra: &str| {
            let base = "--oracle a --subject b --oracle-model c --subject-model d --tokens e";
            parse(
                &format!("{base} {extra}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        assert!(parse_with("").unwrap().sampler.is_none());
        let sampler = parse_with("--temperature 0.8 --top-p 0.95")
            .unwrap()
            .sampler
            .unwrap();
        assert_eq!(
            sampler,
            leone::Sampler::temperature(0.8).then(leone::Truncation::TopP(0.95))
        );
        for args in [
            "--top-p 0.95",
            "--temp NaN",
            "--temp 0",
            "--temp 1 --top-p 2",
            "--seed 1",
            "--min-p 0.1",
        ] {
            assert!(parse_with(args).is_err(), "{args}");
        }
    }

    #[test]
    fn quality_flag_order_and_diagnostics() {
        let parsed = parse(&test_flags(
            "--oracle x --subject b --tokens e --oracle-model c --subject-model d \
             --oracle a --score-row-first 0 --temp 0.8 --score-row-last 5 --score-row-first 2",
        ))
        .unwrap();
        assert_eq!(parsed.oracle, Path::new("a"));
        assert_eq!(parsed.row_range, Some((2, 5)));
        assert_eq!(parsed.sampler, Some(Sampler::temperature(0.8)));

        for (args, message) in [
            ("--oracle-model", "command flag is missing its value"),
            ("--temperature", "command flag is missing its value"),
            ("--seed 1", "quality argument is invalid: --seed"),
            (
                "--score-row-first -1",
                "--score-row-first must be a nonnegative integer",
            ),
        ] {
            let error = parse(&test_flags(args)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{args}");
            assert_eq!(error.to_string(), message, "{args}");
        }
    }

    #[test]
    fn first_bit_change_and_first_top1_change_use_absolute_rows() {
        let directory = tempfile::tempdir().unwrap();
        let oracle = directory.path().join("oracle.f32");
        let subject = directory.path().join("subject.f32");
        artifact(&oracle, &[[3.0, 0.0, 3.0]; 4]);
        artifact(
            &subject,
            &[
                [0.0, 1.0, 0.0],
                [3.0, -0.0, 3.0],
                [1.0, 3.0, 2.5],
                [0.0, 0.0, 3.0],
            ],
        );
        let stats = measure(&oracle, &subject, 4, 1, 3, 3, None).unwrap();
        assert_eq!(stats.first.logit, Some((1, 1, 0, (-0.0f32).to_bits())));
        assert_eq!(stats.first.top1, Some((2, 0, 1, 0.0, 0.5)));
        assert_eq!(stats.top1_agreement, 1.0 / 3.0);
    }

    #[test]
    fn identical_rows_still_reject_invalid_logits_and_draws() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("self.f32");
        for row in [
            [0.0, f32::NAN, 0.0],
            [f32::NEG_INFINITY; 3],
            [f32::INFINITY; 3],
        ] {
            artifact(&path, &[row]);
            assert!(measure(&path, &path, 1, 0, 1, 3, None).is_err());
        }
        artifact(&path, &[[1.0, 2.0, 3.0]]);
        let invalid = Sampler::temperature(0.0);
        assert!(measure(&path, &path, 1, 0, 1, 3, Some(&invalid)).is_err());
    }

    #[test]
    fn self_kld_is_exactly_zero() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("self.f32");
        artifact(&path, &[[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]]);
        let stats = measure(&path, &path, 2, 0, 2, 3, None).unwrap();
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.max, 0.0);
        assert_eq!(stats.first, FirstDifferences::default());
        assert_eq!(stats.top1_agreement, 1.0);
    }

    #[test]
    fn constant_logit_shift_does_not_change_distribution() {
        let directory = tempfile::tempdir().unwrap();
        let oracle = directory.path().join("oracle.f32");
        let subject = directory.path().join("subject.f32");
        artifact(&oracle, &[[1.0, 2.0, 3.0]]);
        artifact(&subject, &[[11.0, 12.0, 13.0]]);
        let stats = measure(&oracle, &subject, 1, 0, 1, 3, None).unwrap();
        assert!(stats.first.logit.is_some());
        assert!(stats.first.top1.is_none());
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.top1_agreement, 1.0);
    }

    #[test]
    fn artifact_shape_must_match_tokens_and_vocab() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("short.f32");
        artifact(&path, &[[1.0, 2.0, 3.0]]);
        assert!(measure(&path, &path, 2, 0, 2, 3, None).is_err());
    }

    #[test]
    fn selected_rows_keep_full_input_artifact_size() {
        let directory = tempfile::tempdir().unwrap();
        let oracle = directory.path().join("oracle.f32");
        let subject = directory.path().join("subject.f32");
        artifact(
            &oracle,
            &[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        );
        artifact(
            &subject,
            &[[0.0, 0.0, 3.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        );
        let stats = measure(&oracle, &subject, 3, 1, 2, 3, None).unwrap();
        assert_eq!(stats.mean, 0.0);
        assert_eq!(stats.top1_agreement, 1.0);
        let per_position = measure_rows(&oracle, &subject, 1, 2, 3, 12, None)
            .unwrap()
            .values;
        assert_eq!(per_position, [0.0, 0.0]);
        assert!(measure(&oracle, &subject, 4, 1, 2, 3, None).is_err());
    }

    #[test]
    fn selected_rows_keep_per_position_order() {
        let directory = tempfile::tempdir().unwrap();
        let oracle = directory.path().join("oracle.f32");
        let subject = directory.path().join("subject.f32");
        artifact(
            &oracle,
            &[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
        );
        artifact(
            &subject,
            &[[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        );
        let stats = measure(&oracle, &subject, 3, 1, 2, 3, None).unwrap();
        let per_position = measure_rows(&oracle, &subject, 1, 2, 3, 12, None)
            .unwrap()
            .values;
        assert!(per_position[0] > 0.0);
        assert_eq!(per_position[1], 0.0);
        assert_eq!(stats.mean, per_position[0] / 2.0);
    }

    #[test]
    fn row_range_uses_full_input_positions() {
        assert_eq!(scored_rows(Some((7935, 8190)), 8191).unwrap(), (7935, 256));
        assert!(scored_rows(Some((7935, 8191)), 8191).is_err());
        assert!(quality_row_range(Some(7935), None).is_err());
    }

    #[test]
    fn qwen35_vocab_size_requires_a_nonempty_token_array() {
        let mut metadata = std::collections::BTreeMap::new();
        assert!(qwen35_vocab_size(&metadata).is_err());
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        );
        assert!(qwen35_vocab_size(&metadata).is_err());
        metadata.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(MetadataArray::String(vec!["a".to_owned(), "b".to_owned()])),
        );
        assert_eq!(qwen35_vocab_size(&metadata).unwrap(), 2);
    }

    #[test]
    fn public_model_artifact_drops_absolute_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.gguf");
        fs::write(&path, b"model").unwrap();
        let artifact = public_model_artifact(&path).unwrap();
        assert_eq!(
            crate::public_artifact_path(Path::new("/private/work/models/model.gguf")).unwrap(),
            "models/model.gguf"
        );
        assert_eq!(artifact.path, "models/model.gguf");
        assert_eq!(artifact.sha256, sha256_file(&path).unwrap());
    }
}
