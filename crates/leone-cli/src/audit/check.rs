mod history;

use super::*;
use crate::registry::ModelFile;
use leone::KvCacheDtype;
use serde_json::json;
use std::path::{Path, PathBuf};

pub(super) fn prepare(
    arguments: &[String],
) -> Result<(crate::backend_choice::BackendChoice, Command)> {
    let [flag, model, _, ..] = arguments else {
        return Err(invalid(
            "audit check requires -m <gguf|registry-id> and a directory or transcript files",
        )
        .into());
    };
    if flag != "-m" && flag != "--model" {
        return Err(
            invalid("audit check requires -m <gguf|registry-id> before the transcripts").into(),
        );
    }
    let model = ModelFile::resolve(Path::new(model))?;
    let (inputs, action) = transcripts(&model, &arguments[2..])?;
    let record = inputs.served_record().expect("bound transcript");
    let backend = crate::cli_args::parse_backend(&record.backend)?;
    crate::backend_choice::validate_compiled(backend).map_err(|_| {
        invalid(format!(
            "exact replay requires the recorded {} backend, which this build lacks",
            record.backend
        ))
    })?;
    Ok((
        backend,
        Command {
            model,
            inputs,
            action,
        },
    ))
}

fn transcripts(model: &ModelFile, paths: &[String]) -> Result<(AuditInputs, Action)> {
    let artifact = match model.verified_sha256() {
        Some(sha256) => ArtifactRef {
            sha256: sha256.to_owned(),
            path: crate::public_artifact_path(model.path())?,
        },
        None => crate::quality::public_model_artifact(model.path())?,
    };
    let mut rest = files(paths)?.into_iter();
    let first = rest
        .next()
        .ok_or_else(|| invalid(format!("{}: no .json files", paths[0])))?;
    Ok((first.load(artifact)?, Action::Check(rest)))
}

pub(super) struct File {
    path: PathBuf,
    indexed_sha256: Option<String>,
}

impl File {
    fn read(path: &Path) -> Result<Vec<u8>> {
        std::fs::read(path).map_err(|e| invalid(format!("{}: {e}", path.display())).into())
    }

    fn load(&self, model: ArtifactRef) -> Result<AuditInputs> {
        let data = Self::read(&self.path)?;
        let path = self.path.display();
        if self
            .indexed_sha256
            .as_ref()
            .is_some_and(|hash| *hash != sha256_bytes(&data))
        {
            return Err(invalid(format!("{path} changed after directory scan")).into());
        }
        bind(&data, model).map_err(|e| invalid(format!("{path}: {e}")).into())
    }
}

fn files(paths: &[String]) -> Result<Vec<File>> {
    if !paths.iter().any(|path| Path::new(path).is_dir()) {
        return Ok(paths
            .iter()
            .map(|path| File {
                path: path.into(),
                indexed_sha256: None,
            })
            .collect());
    }
    let [directory] = paths else {
        return Err(
            invalid("audit check accepts one directory or an ordered list of files").into(),
        );
    };
    history::order(directory)
}

fn bind(data: &[u8], model: ArtifactRef) -> Result<AuditInputs> {
    let transcript: AuditTranscript = serde_json::from_slice(data)?;
    let recorded = &transcript.execution_record.kv_dtype;
    let config = AuditConfig {
        kv: [KvCacheDtype::F16, KvCacheDtype::F32, KvCacheDtype::Q8]
            .into_iter()
            .find(|&kv| crate::kv_dtype_name(kv) == recorded)
            .ok_or_else(|| invalid(format!("KV dtype is invalid: {recorded}")))?,
        ..AuditConfig::served()
    };
    let inputs = AuditInputs::bind(
        transcript.response.clone(),
        None,
        Some(transcript),
        model,
        config,
    )?;
    let record = inputs.served_record().expect("bound transcript");
    if inputs.positions == 0 {
        return Err(invalid("audit check requires at least one generated token").into());
    }
    if record.seed != inputs.response.claim.seed {
        return Err(invalid("execution seed differs from the response").into());
    }
    let steps = record
        .decode
        .iter()
        .try_fold(0u64, |sum, run| sum.checked_add(run.steps));
    if steps != Some(inputs.response.claim.generated_tokens) {
        return Err(invalid("decode runs do not cover the generated tokens").into());
    }
    Ok(inputs)
}

pub(super) fn run<B: Backend>(
    runtime: &mut Runtime<B>,
    first: AuditInputs,
    rest: impl Iterator<Item = File>,
) -> Result<()> {
    let mut inputs = first;
    let mut subject = replay::ReplayState::new();
    let mut source = Prefix::Standalone;
    for file in rest {
        check(runtime, &inputs, &mut subject, source)?;
        let next = file.load(inputs.model.clone())?;
        let mut fresh = replay::ReplayState::new();
        // The last sampled token has no KV row. Compare only the evaluated prefix.
        let follows = continues(&inputs, &next, subject.session.evaluated_tokens());
        if file.indexed_sha256.is_some() && follows != (history::cached(&next.response.claim) > 0) {
            return Err(invalid(format!(
                "receipt {}: replayed prefix differs from the directory history",
                next.response.claim.receipt_id
            ))
            .into());
        }
        source = if !follows {
            runtime.discard_session(&mut subject.session)?;
            Prefix::Standalone
        } else if next.response.claim.session.replayed_tokens == 0 {
            fresh.session = subject.session;
            Prefix::Session
        } else {
            fresh.session.restore(subject.session.checkpoint());
            runtime.discard_session(&mut subject.session)?;
            Prefix::Checkpoint
        };
        inputs = next;
        subject = fresh;
    }
    check(runtime, &inputs, &mut subject, source)
}

#[derive(serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Prefix {
    Standalone,
    Session,
    Checkpoint,
}

impl Prefix {
    fn history_hint(&self, claim: &ResponseClaim, step: usize) -> String {
        let cached = history::cached(claim);
        if step == 0 && matches!(self, Self::Standalone) && cached > 0 {
            format!(
                ". Standalone replay rebuilt {cached} cached tokens. Include earlier turns for session {:?}",
                claim.session.session_id
            )
        } else {
            String::new()
        }
    }
}

pub(super) fn continues(previous: &AuditInputs, next: &AuditInputs, prefix: &[u32]) -> bool {
    let session = &next.response.claim.session;
    !previous.response.claim.cancelled
        && previous.response.public_key_ed25519 == next.response.public_key_ed25519
        && previous.response.claim.session.session_id == session.session_id
        && previous.config.kv == next.config.kv
        && !prefix.is_empty()
        && session.cached_tokens == prefix.len() as u64
        && session.reused_tokens.checked_add(session.replayed_tokens) == Some(session.cached_tokens)
        && next.prompt_tokens().starts_with(prefix)
}

impl AuditInputs {
    fn required_sampling<B: Backend>(
        &self,
        runtime: &Runtime<B>,
    ) -> Result<sampling::SamplingReplay> {
        self.sampling(runtime)?.ok_or_else(|| {
            let name = self
                .served_record()
                .and_then(|record| record.sampler.output_constraint.as_deref())
                .unwrap_or("unrecorded");
            invalid(format!("unknown output constraint: {name}")).into()
        })
    }
}

fn check<B: Backend>(
    runtime: &mut Runtime<B>,
    inputs: &AuditInputs,
    subject: &mut replay::ReplayState<B>,
    source: Prefix,
) -> Result<()> {
    let record = inputs.transcript.as_ref().expect("bound transcript");
    let mut sampling = inputs.required_sampling(runtime)?;
    let claim = &inputs.response.claim;
    while subject.advance_prompt(runtime, inputs)? {}
    let mut row = vec![0.0; runtime.vocab_size()];
    for step in 0..inputs.positions {
        let context = &inputs.tokens[..inputs.prompt + step];
        if step > 0 {
            subject.advance(runtime, context, inputs.config.kv, 1, 1)?;
        }
        runtime.read_session_logits(&subject.session, &mut row)?;
        check_row(runtime, record, &mut sampling, &row, context, step, &source)?;
    }
    println!(
        "{}",
        json!({
            "receipt_id": claim.receipt_id, "model_sha256": claim.model_sha256,
            "backend": record.execution_record.backend, "kv": record.execution_record.kv_dtype,
            "branch_group": claim.branch_group, "cancelled": claim.cancelled,
            "seed": claim.seed, "matched_tokens": inputs.positions, "matched_digests": inputs.positions,
            "quality": "unverified", "prefix_source": source,
        })
    );
    Ok(())
}

fn check_row<B: Backend>(
    runtime: &Runtime<B>,
    record: &AuditTranscript,
    sampling: &mut sampling::SamplingReplay,
    row: &[f32],
    context: &[u32],
    step: usize,
    source: &Prefix,
) -> Result<()> {
    let claim = &record.response.claim;
    let expected = record.generated_tokens[step];
    let actual = leone::digest::logit_digest_sha256_tree(row);
    let hex: String = actual.iter().map(|byte| format!("{byte:02x}")).collect();
    let mismatch = |detail: String| {
        let choice = claim.branch_group.as_ref().map_or(0, |b| b.choice);
        invalid(format!(
            "receipt {} choice {choice} step {step} (position {}): {detail}",
            claim.receipt_id,
            context.len(),
        ))
    };
    if hex != record.logit_digests[step] {
        let hint = source.history_hint(claim, step);
        return Err(mismatch(format!(
            "expected logit digest {}, replayed {hex}{hint}",
            record.logit_digests[step]
        ))
        .into());
    }
    let sampled = sampling
        .select(runtime, row, context)
        .map_err(|error| mismatch(error.to_string()))?;
    if sampled != expected {
        return Err(mismatch(format!(
            "expected token {expected}, replayed {sampled} with matching logit digest"
        ))
        .into());
    }
    Ok(())
}
