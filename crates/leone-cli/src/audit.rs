mod accounting;
mod args;
mod binding;
mod check;
mod job;
mod oracle;
mod record;
mod replay;
mod sampling;
#[cfg(test)]
pub(crate) mod tests;

use crate::cli_args::invalid_data_error as invalid;
pub(crate) use binding::{AuditConfig, AuditInputs, AuditPositions, ReferenceSource};
pub(crate) use job::AuditJob;
use leone::{Backend, GenerationSession, Runtime};
use leone_receipt::*;
use std::error::Error;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn hex_digest<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &mut GenerationSession<B>,
    transcript: &[u32],
    row: &[f32],
    kv: leone::KvCacheDtype,
    constrained: bool,
) -> Result<String> {
    let options = leone::GenerateOptions {
        kv_cache_dtype: kv,
        ..leone::GenerateOptions::greedy(1)
    };
    let recorded = !constrained && runtime.retained_session_ready(session, transcript, &options);
    if recorded {
        session.set_logit_digests(leone::LogitDigests::Enabled);
        runtime.sample_session_batch_retained(&mut [leone::BatchSession {
            session,
            transcript,
            options: &options,
        }])?;
    }
    // Divergence metrics need the raw row even when the runtime supplies its digest.
    Ok(
        crate::logit_digest::session_logit_digest(runtime, session, recorded, Some(row))?
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

pub(super) const HELP: &str =
    "Usage: leone audit check -m <gguf|registry-id> <directory> | <audit.json>...
Checks tokens and raw logit digests. A directory groups .json files by session.
Use an existing GGUF or a cached model from the built-in registry.
Pass individual files in turn order.
Prints one JSON line per match. Exits on the first mismatch. Writes no receipt.
Usage: leone audit -m <gguf> --receipt <response.json> --kind served-output|replay [options]
Reports scored, unscored, and out-of-scope positions
Wall time is measured. GPU time is typed unavailable with a reason.
  --transcript <json>          Bound audit transcript
  --tokens <json>              Full transcript token array for replay
  --reference sequential|oracle  Default sequential
  --oracle-logits <f32>        Full-vocabulary FP32 rows
  --oracle-tokens <path>       Little-endian u32 oracle token stream
  --oracle-metadata <json>     Oracle description, engine, commit, and dtype
  --kld-threshold <nats>       Default first top-1 disagreement
  --positions <n>             Generated positions, default all; cannot exceed total
  --backend cpu|cuda|metal     Build default backend
  --kv f16|f32|q8              Default f16
  --receipt-dir <dir>          Default receipts
";

enum Action {
    Quality(std::path::PathBuf),
    Check(std::vec::IntoIter<check::File>),
}

struct Command {
    model: crate::registry::ModelFile,
    inputs: AuditInputs,
    action: Action,
}

pub(crate) fn run(arguments: &[String]) -> Result<()> {
    let (backend, command) = if arguments.first().is_some_and(|s| s == "check") {
        check::prepare(&arguments[1..])?
    } else {
        let args = args::parse(arguments)?;
        crate::backend_choice::validate_compiled(args.backend)?;
        (
            args.backend,
            Command {
                inputs: args.bind()?,
                model: crate::registry::ModelFile::Local(args.model),
                action: Action::Quality(args.receipt_dir),
            },
        )
    };
    backend.run(command)
}

impl crate::backend_choice::BackendCommand for Command {
    fn execute<B: Backend>(self, backend: B) -> Result<()> {
        let mut runtime = Runtime::load(backend, self.model.path())?;
        match self.action {
            Action::Check(rest) => check::run(&mut runtime, self.inputs, rest),
            Action::Quality(dir) => quality(runtime, self.inputs, &dir),
        }
    }
}

fn quality<B: Backend>(
    mut runtime: Runtime<B>,
    inputs: AuditInputs,
    dir: &std::path::Path,
) -> Result<()> {
    let mut job = AuditJob::new(inputs);
    while !job.step(&mut runtime, 1)?.done {}
    let receipt = job.finish()?;
    let path = write_quality_receipt(dir, &receipt)?;
    let audit = receipt.audit.as_ref().expect("audit receipt");
    let total_generated = audit
        .total_generated_positions
        .ok_or_else(|| invalid("audit receipt lacks total generated positions"))?;
    let out_of_scope = audit
        .out_of_scope_positions
        .ok_or_else(|| invalid("audit receipt lacks out-of-scope positions"))?;
    println!(
        "kind={} outcome={} coverage=scored:{}/{} unscored:{} out-of-scope:{} digests={}/{} sampling={}/{} cost=wall:{:.3}ms gpu:{} first_crossing={} receipt={}",
        serde_json::to_value(audit.kind)?.as_str().unwrap(),
        serde_json::to_value(audit.outcome)?.as_str().unwrap(),
        audit.scored_positions,
        total_generated,
        audit.unscored_positions,
        out_of_scope,
        audit.digests.matched,
        audit.digests.compared,
        audit.sampling_check.checked,
        audit.sampling_check.mismatched,
        audit.wall_time_ms,
        gpu_cost(&audit.gpu_time_ms),
        audit
            .first_crossing_position
            .map_or_else(|| "none".into(), |p| p.to_string()),
        path.display()
    );
    Ok(())
}

fn gpu_cost(telemetry: &Telemetry<f64>) -> String {
    match telemetry {
        Telemetry::Measured { value } => format!("measured:{value:.3}ms"),
        Telemetry::Unavailable { reason } => format!("unavailable:{reason}"),
    }
}
