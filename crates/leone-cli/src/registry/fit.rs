use super::{invalid_input, DraftEntry, ModelEntry};
use leone::pretrained_draft::{device::DraftMemoryPlan, device::DraftPolicy, DraftConfig};
use leone::{
    inspect_dense_model_memory, inspect_hybrid_model_memory, DenseTargetMemoryPlan, HostStaging,
    HybridTargetMemoryPlan, KvCacheDtype,
};
use leone_receipt::sha256_bytes;
use serde_json::json;
use std::error::Error;
use std::fmt::Write;
use std::io;
use std::num::{NonZeroU64, NonZeroUsize};

#[derive(Clone, Copy)]
pub(super) struct Options {
    context: NonZeroUsize,
    feature_chunk: Option<NonZeroUsize>,
    verify_width: Option<NonZeroUsize>,
    budget: Option<NonZeroU64>,
    json: bool,
}

#[derive(Default)]
struct OptionValues {
    context: Option<NonZeroUsize>,
    feature_chunk: Option<NonZeroUsize>,
    verify_width: Option<NonZeroUsize>,
    budget: Option<NonZeroU64>,
    json: bool,
}

#[derive(Clone, Copy)]
pub(super) enum TargetInspection {
    HybridVerified {
        plan: HybridTargetMemoryPlan,
        metadata_host_peak_bytes: u64,
    },
    DenseVerified {
        plan: DenseTargetMemoryPlan,
        metadata_host_peak_bytes: u64,
    },
    NotCached,
    UnsupportedArtifact,
}

impl TargetInspection {
    fn status(self) -> &'static str {
        match self {
            Self::HybridVerified { .. } | Self::DenseVerified { .. } => "verified_cached",
            Self::NotCached => "not_cached",
            Self::UnsupportedArtifact => "unsupported_artifact",
        }
    }
}

#[derive(Clone, Copy)]
enum TargetKind {
    Hybrid,
    Dense,
}

impl TargetKind {
    fn from_sha256(sha256: &str) -> Option<Self> {
        match sha256 {
            "0683820a742ba2d7178cd2676204cd2dd36e3def8f014784638384b191e955b9"
            | "c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747" => {
                Some(Self::Hybrid)
            }
            "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785" => Some(Self::Dense),
            _ => None,
        }
    }
}

pub(super) fn inspect_available_target(
    model: &ModelEntry,
    draft: &DraftEntry,
    options: Options,
) -> Result<TargetInspection, Box<dyn Error>> {
    let (policy, _) = draft_plan(model, draft, options)?;
    let Some(kind) = TargetKind::from_sha256(&model.sha256) else {
        return Ok(TargetInspection::UnsupportedArtifact);
    };
    let Some(artifact) = super::cached_model(model)? else {
        return Ok(TargetInspection::NotCached);
    };
    let staging = HostStaging::unlimited();
    match kind {
        TargetKind::Hybrid => inspect_hybrid(artifact.path(), &staging, policy),
        TargetKind::Dense => inspect_dense(artifact.path(), &staging, policy),
    }
}

fn inspect_hybrid(
    path: &std::path::Path,
    staging: &HostStaging,
    policy: DraftPolicy,
) -> Result<TargetInspection, Box<dyn Error>> {
    let inspected = inspect_hybrid_model_memory(path, staging)?;
    let plan = inspected.plan(policy.context(), KvCacheDtype::F16, policy.block_rows())?;
    Ok(TargetInspection::HybridVerified {
        plan,
        metadata_host_peak_bytes: staging.snapshot().peak_owned_and_reserved_bytes,
    })
}

fn inspect_dense(
    path: &std::path::Path,
    staging: &HostStaging,
    policy: DraftPolicy,
) -> Result<TargetInspection, Box<dyn Error>> {
    let inspected = inspect_dense_model_memory(path, staging)?;
    let plan = inspected.plan(policy.context(), KvCacheDtype::F16)?;
    Ok(TargetInspection::DenseVerified {
        plan,
        metadata_host_peak_bytes: staging.snapshot().peak_owned_and_reserved_bytes,
    })
}

impl Options {
    pub(super) fn parse(arguments: &[String]) -> Result<Self, io::Error> {
        let mut values = OptionValues::default();
        let mut index = 0;
        while index < arguments.len() {
            if arguments[index] == "--json" {
                values.set_json()?;
                index += 1;
                continue;
            }
            let value = arguments
                .get(index + 1)
                .ok_or_else(|| invalid_input(format!("{} needs a value", arguments[index])))?;
            values.set_value(&arguments[index], value)?;
            index += 2;
        }
        values.finish()
    }
}

impl OptionValues {
    fn set_json(&mut self) -> Result<(), io::Error> {
        if self.json {
            return Err(invalid_input("--json may appear once"));
        }
        self.json = true;
        Ok(())
    }

    fn set_value(&mut self, name: &str, value: &str) -> Result<(), io::Error> {
        match name {
            "--context" => set_once(&mut self.context, positive_usize(value)?, name),
            "--feature-chunk" => set_once(&mut self.feature_chunk, positive_usize(value)?, name),
            "--verify-width" => set_once(&mut self.verify_width, positive_usize(value)?, name),
            "--budget-bytes" => set_once(&mut self.budget, positive_u64(value)?, name),
            _ => Err(invalid_input(format!("fit argument is invalid: {name}"))),
        }
    }

    fn finish(self) -> Result<Options, io::Error> {
        Ok(Options {
            context: self
                .context
                .ok_or_else(|| invalid_input("fit requires --context <tokens>"))?,
            feature_chunk: self.feature_chunk,
            verify_width: self.verify_width,
            budget: self.budget,
            json: self.json,
        })
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<(), io::Error> {
    if slot.replace(value).is_some() {
        return Err(invalid_input(format!("{name} may appear once")));
    }
    Ok(())
}

fn positive_usize(value: &str) -> Result<NonZeroUsize, io::Error> {
    value
        .parse::<usize>()
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| invalid_input("fit token counts must be positive integers"))
}

fn positive_u64(value: &str) -> Result<NonZeroU64, io::Error> {
    value
        .parse::<u64>()
        .ok()
        .and_then(NonZeroU64::new)
        .ok_or_else(|| invalid_input("fit budget must be a positive integer"))
}

pub(super) fn pinned_config(
    model: &ModelEntry,
    draft: &DraftEntry,
) -> Result<(&'static [u8], &'static str), io::Error> {
    let pin = match (model.sha256.as_str(), draft.sha256.as_str()) {
        (
            "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
            "c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080",
        ) => (
            include_bytes!("../../../../research/model_configs/qwen3-8b-dflash-config.json")
                .as_slice(),
            "9834d608c9ca53d5548b415471ae9e8ebc9aab6cedfc2a7af95b6bd097373102",
        ),
        (
            "0683820a742ba2d7178cd2676204cd2dd36e3def8f014784638384b191e955b9",
            "0a42274b32554f48de1faa0d42824e9c2ceda649c30ae0a731cddf410dd698c7",
        ) => (
            include_bytes!("../../../../research/model_configs/qwen3.5-9b-dflash-config.json")
                .as_slice(),
            "e68516cac920c0482d26858f21021a1ddd111069a685aa5aaa60ca2c41101bce",
        ),
        (
            "c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747",
            "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c",
        ) => (
            include_bytes!("../../../../research/model_configs/qwen3.8-27b-dflash2-config.json")
                .as_slice(),
            "873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980",
        ),
        _ => {
            return Err(invalid_input(
                "fit has no pinned configuration for this artifact pair",
            ))
        }
    };
    if sha256_bytes(pin.0) != pin.1 {
        return Err(invalid_input("pinned draft configuration SHA-256 differs"));
    }
    Ok(pin)
}

fn draft_plan(
    model: &ModelEntry,
    draft: &DraftEntry,
    options: Options,
) -> Result<(DraftPolicy, DraftMemoryPlan), io::Error> {
    let config = checked_draft_config(model, draft)?;
    let policy = selected_policy(&config, options)?;
    let plan = DraftMemoryPlan::new(&config, policy)
        .map_err(|error| invalid_input(format!("draft memory plan is invalid: {error}")))?;
    Ok((policy, plan))
}

fn checked_draft_config(model: &ModelEntry, draft: &DraftEntry) -> Result<DraftConfig, io::Error> {
    let (source, _) = pinned_config(model, draft)?;
    DraftConfig::from_json(source)
        .map_err(|error| invalid_input(format!("draft configuration is invalid: {error}")))
}

fn selected_policy(config: &DraftConfig, options: Options) -> Result<DraftPolicy, io::Error> {
    let defaults = DraftPolicy::default_for(config, options.context)
        .map_err(|error| invalid_input(format!("draft memory policy is invalid: {error}")))?;
    DraftPolicy::new(
        config,
        options.context,
        options.feature_chunk.unwrap_or(defaults.feature_chunk()),
        options.verify_width.unwrap_or(defaults.block_rows()),
    )
    .map_err(|error| invalid_input(format!("draft memory policy is invalid: {error}")))
}

pub(super) fn render(
    model: &ModelEntry,
    draft: &DraftEntry,
    options: Options,
    target: TargetInspection,
) -> Result<String, io::Error> {
    let (policy, plan) = draft_plan(model, draft, options)?;
    let draft_total = draft_total_bytes(plan)?;
    if options.json {
        return render_json(model, draft, options, policy, plan, draft_total, target);
    }
    render_human(model, draft, options, policy, plan, draft_total, target)
}

fn draft_total_bytes(plan: DraftMemoryPlan) -> Result<u64, io::Error> {
    let bytes = plan
        .resident_bytes()
        .map_err(|error| invalid_input(format!("draft memory sum is invalid: {error}")))?;
    u64::try_from(bytes).map_err(|_| invalid_input("draft resident plan exceeds u64 bytes"))
}

fn render_human(
    model: &ModelEntry,
    draft: &DraftEntry,
    options: Options,
    policy: DraftPolicy,
    plan: DraftMemoryPlan,
    draft_total: u64,
    target: TargetInspection,
) -> Result<String, io::Error> {
    let mut output = String::new();
    writeln!(output, "target: {}", model.id).unwrap();
    writeln!(output, "drafter: {}", draft.id).unwrap();
    writeln!(output, "context tokens: {}", options.context).unwrap();
    writeln!(output, "feature chunk tokens: {}", policy.feature_chunk()).unwrap();
    writeln!(output, "verify width tokens: {}", policy.block_rows()).unwrap();
    append_budget(&mut output, options.budget);
    append_artifact_bytes(&mut output, model, draft)?;
    append_draft_plan(&mut output, plan, draft_total);
    append_target_plan(&mut output, target);
    writeln!(output, "target resident uploaded weights: unknown").unwrap();
    writeln!(output, "target load peak and draft host staging: unknown").unwrap();
    writeln!(output, "backend workspace and free headroom: unknown").unwrap();
    append_status(&mut output, fit_status(options.budget, draft_total));
    Ok(output)
}

fn fit_status(budget: Option<NonZeroU64>, draft_total: u64) -> &'static str {
    match budget {
        Some(budget) if draft_total > budget.get() => "insufficient_drafter_bound",
        _ => "unresolved",
    }
}

fn append_status(output: &mut String, status: &str) {
    let label = if status == "insufficient_drafter_bound" {
        "insufficient budget for drafter alone"
    } else {
        "unresolved"
    };
    writeln!(output, "fit: {label}").unwrap();
}

fn append_budget(output: &mut String, budget: Option<NonZeroU64>) {
    match budget {
        Some(budget) => writeln!(output, "device budget bytes: {budget}").unwrap(),
        None => writeln!(output, "device budget bytes: unspecified").unwrap(),
    }
}

fn append_artifact_bytes(
    output: &mut String,
    model: &ModelEntry,
    draft: &DraftEntry,
) -> Result<(), io::Error> {
    let combined = combined_artifact_bytes(model, draft)?;
    if let (Some(target), Some(total)) = (model.size_bytes, combined) {
        writeln!(output, "target artifact bytes: {target}").unwrap();
        writeln!(output, "combined artifact bytes: {total}").unwrap();
    } else {
        writeln!(output, "target artifact bytes: unknown").unwrap();
    }
    writeln!(output, "drafter artifact bytes: {}", draft.size_bytes).unwrap();
    writeln!(
        output,
        "artifact bytes are disk sizes, not resident weights"
    )
    .unwrap();
    Ok(())
}

fn combined_artifact_bytes(
    model: &ModelEntry,
    draft: &DraftEntry,
) -> Result<Option<u64>, io::Error> {
    model
        .size_bytes
        .map(|size| {
            size.checked_add(draft.size_bytes)
                .ok_or_else(|| invalid_input("artifact size sum overflows"))
        })
        .transpose()
}

fn append_draft_plan(output: &mut String, plan: DraftMemoryPlan, total: u64) {
    for (label, bytes) in [
        ("draft source tensor bytes", plan.source_weights),
        (
            "draft resident weights estimate bytes",
            plan.resident_weights,
        ),
        (
            "draft committed feature KV estimate bytes",
            plan.committed_features,
        ),
        (
            "draft candidate feature KV estimate bytes",
            plan.candidate_features,
        ),
        ("draft activation scratch estimate bytes", plan.activations),
        ("draft block input estimate bytes", plan.block_inputs),
        ("draft rotary estimate bytes", plan.rotary),
    ] {
        writeln!(output, "{label}: {bytes}").unwrap();
    }
    writeln!(output, "draft resident plan bytes: {total}").unwrap();
    writeln!(
        output,
        "draft transient upload bound bytes: {}",
        plan.upload_peak
    )
    .unwrap();
}

fn append_target_plan(output: &mut String, target: TargetInspection) {
    writeln!(output, "target metadata inspection: {}", target.status()).unwrap();
    match target {
        TargetInspection::HybridVerified {
            plan,
            metadata_host_peak_bytes,
        } => append_hybrid_target_plan(output, plan, metadata_host_peak_bytes),
        TargetInspection::DenseVerified {
            plan,
            metadata_host_peak_bytes,
        } => append_dense_target_plan(output, plan, metadata_host_peak_bytes),
        TargetInspection::NotCached | TargetInspection::UnsupportedArtifact => {
            writeln!(output, "target state and scratch bytes: unknown").unwrap();
        }
    }
}

fn append_common_target_plan(output: &mut String, tensors: u64, staged: u64, host: u64, kv: u64) {
    for (label, bytes) in [
        ("target GGUF tensor payload bytes", tensors),
        ("target maximum staged tensor bytes", staged),
        ("target metadata inspection host peak bytes", host),
        ("target compact attention KV f16 bytes", kv),
    ] {
        writeln!(output, "{label}: {bytes}").unwrap();
    }
}

fn append_hybrid_target_plan(output: &mut String, plan: HybridTargetMemoryPlan, host: u64) {
    append_common_target_plan(
        output,
        plan.model_tensor_bytes,
        plan.max_single_tensor_staging_bytes,
        host,
        plan.compact_attention_kv_bytes,
    );
    for (label, bytes) in [
        ("target recurrent frame bytes", plan.recurrent_state_bytes),
        (
            "target ordinary warm recurrent bytes",
            plan.ordinary_warm_recurrent_bytes,
        ),
        (
            "target verifier block payload bytes",
            plan.block_payload.total_bytes,
        ),
        (
            "target ordinary scratch device bytes",
            plan.ordinary_scratch_device_bytes,
        ),
        (
            "target block activation device bytes",
            plan.block_activation_device_bytes,
        ),
    ] {
        writeln!(output, "{label}: {bytes}").unwrap();
    }
}

fn append_dense_target_plan(output: &mut String, plan: DenseTargetMemoryPlan, host: u64) {
    append_common_target_plan(
        output,
        plan.model_tensor_bytes,
        plan.max_single_tensor_staging_bytes,
        host,
        plan.compact_attention_kv_bytes,
    );
    writeln!(
        output,
        "target ordinary activation device bytes: {}",
        plan.ordinary_activation_device_bytes
    )
    .unwrap();
}

fn target_json(target: TargetInspection) -> serde_json::Value {
    let (hybrid, dense, metadata_host_peak_bytes) = match target {
        TargetInspection::HybridVerified {
            plan,
            metadata_host_peak_bytes,
        } => (Some(plan), None, Some(metadata_host_peak_bytes)),
        TargetInspection::DenseVerified {
            plan,
            metadata_host_peak_bytes,
        } => (None, Some(plan), Some(metadata_host_peak_bytes)),
        TargetInspection::NotCached | TargetInspection::UnsupportedArtifact => (None, None, None),
    };
    json!({
        "model_tensor_bytes": hybrid.map(|plan| plan.model_tensor_bytes).or(dense.map(|plan| plan.model_tensor_bytes)),
        "max_single_tensor_staging_bytes": hybrid.map(|plan| plan.max_single_tensor_staging_bytes).or(dense.map(|plan| plan.max_single_tensor_staging_bytes)),
        "metadata_inspection_host_peak_bytes": metadata_host_peak_bytes,
        "compact_attention_kv_f16_bytes": hybrid.map(|plan| plan.compact_attention_kv_bytes).or(dense.map(|plan| plan.compact_attention_kv_bytes)),
        "recurrent_state_bytes": hybrid.map(|plan| plan.recurrent_state_bytes),
        "ordinary_warm_recurrent_bytes": hybrid.map(|plan| plan.ordinary_warm_recurrent_bytes),
        "block_payload": hybrid.map(|plan| json!({
            "recurrent_candidate_bytes": plan.block_payload.recurrent_candidate_bytes,
            "private_kv_bytes": plan.block_payload.private_kv_bytes,
            "position_bytes": plan.block_payload.position_bytes,
            "total_bytes": plan.block_payload.total_bytes,
        })),
        "ordinary_scratch_device_bytes": hybrid.map(|plan| plan.ordinary_scratch_device_bytes),
        "block_activation_device_bytes": hybrid.map(|plan| plan.block_activation_device_bytes),
        "ordinary_activation_device_bytes": dense.map(|plan| plan.ordinary_activation_device_bytes),
        "resident_uploaded_weight_bytes": null,
        "load_peak_bytes": null,
    })
}

fn render_json(
    model: &ModelEntry,
    draft: &DraftEntry,
    options: Options,
    policy: DraftPolicy,
    plan: DraftMemoryPlan,
    draft_total: u64,
    target: TargetInspection,
) -> Result<String, io::Error> {
    let combined_artifact_bytes = combined_artifact_bytes(model, draft)?;
    let (_, config_sha256) = pinned_config(model, draft)?;
    let status = fit_status(options.budget, draft_total);
    let value = json!({
        "schema_version": 1,
        "scope": "metadata_plan_only",
        "runtime_admitted": false,
        "target": {
            "id": model.id,
            "artifact": model.artifact,
            "expected_sha256": model.sha256,
            "artifact_bytes": model.size_bytes,
        },
        "drafter": {
            "id": draft.id,
            "artifact": draft.artifact,
            "expected_sha256": draft.sha256,
            "config_expected_sha256": config_sha256,
            "artifact_bytes": draft.size_bytes,
        },
        "combined_artifact_bytes": combined_artifact_bytes,
        "policy": {
            "context_tokens": options.context.get(),
            "feature_chunk_tokens": policy.feature_chunk().get(),
            "verify_width_tokens": policy.block_rows().get(),
            "kv_dtype": "f16",
            "device_budget_bytes": options.budget.map(NonZeroU64::get),
        },
        "draft_estimate": {
            "source_tensor_bytes": plan.source_weights,
            "resident_weight_bytes": plan.resident_weights,
            "committed_feature_bytes": plan.committed_features,
            "candidate_feature_bytes": plan.candidate_features,
            "activation_scratch_bytes": plan.activations,
            "block_input_bytes": plan.block_inputs,
            "rotary_bytes": plan.rotary,
            "resident_plan_bytes": draft_total,
            "transient_upload_bound_bytes": plan.upload_peak,
        },
        "target_inspection": target.status(),
        "target_memory": target_json(target),
        "draft_host_staging_bytes": null,
        "backend_workspace_bytes": null,
        "free_headroom_bytes": null,
        "status": status,
    });
    serde_json::to_string_pretty(&value)
        .map(|mut text| {
            text.push('\n');
            text
        })
        .map_err(|error| invalid_input(format!("fit JSON could not be serialized: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::Registry;

    #[test]
    fn fit_options_require_positive_context() {
        assert!(Options::parse(&[]).is_err());
        assert!(Options::parse(&arguments("0", "8", "8", None)).is_err());
        assert!(Options::parse(&arguments("8192", "8", "8", None)).is_ok());
        assert!(Options::parse(&["--context".to_owned(), "8192".to_owned()]).is_ok());
        assert!(Options::parse(&arguments("8192", "8", "8", Some("0"))).is_err());
    }

    #[test]
    fn fit_defaults_share_the_production_draft_policy() {
        let registry = Registry::parse(super::super::BUILTIN_REGISTRY).unwrap();
        let model = registry.resolve("qwen3.5:9b").unwrap();
        let draft = registry.resolve_draft("qwen3.5:9b-dflash", model).unwrap();
        let defaults = Options::parse(&["--context".to_owned(), "8192".to_owned()]).unwrap();
        let (policy, _) = draft_plan(model, draft, defaults).unwrap();
        assert_eq!(policy.context().get(), 8192);
        assert_eq!(policy.feature_chunk(), policy.block_rows());
        let report = render(model, draft, defaults, TargetInspection::NotCached).unwrap();
        assert!(report.contains(&format!("feature chunk tokens: {}", policy.feature_chunk())));
        assert!(report.contains(&format!("verify width tokens: {}", policy.block_rows())));
    }

    #[test]
    fn dense_target_plan_keeps_unprobed_costs_unknown() {
        use leone::BackendProbeRequired;

        let plan = DenseTargetMemoryPlan {
            model_tensor_bytes: 101,
            max_single_tensor_staging_bytes: 22,
            compact_attention_kv_bytes: 33,
            ordinary_activation_device_bytes: 44,
            backend_workspace: BackendProbeRequired::DenseWorkspace,
            weight_upload_transient: BackendProbeRequired::WeightUploadTransient,
            device_headroom: BackendProbeRequired::DeviceHeadroom,
        };
        let target = TargetInspection::DenseVerified {
            plan,
            metadata_host_peak_bytes: 55,
        };
        assert_eq!(target.status(), "verified_cached");
        let value = target_json(target);
        assert_eq!(value["model_tensor_bytes"], 101);
        assert_eq!(value["compact_attention_kv_f16_bytes"], 33);
        assert_eq!(value["ordinary_activation_device_bytes"], 44);
        assert!(value["recurrent_state_bytes"].is_null());
        assert!(value["resident_uploaded_weight_bytes"].is_null());
    }

    #[test]
    fn pinned_draft_bounds_remain_distinct_from_joint_fit() {
        let registry = Registry::parse(super::super::BUILTIN_REGISTRY).unwrap();
        for (target, drafter) in [
            ("qwen3:8b", "qwen3:8b-dflash"),
            ("qwen3.5:9b", "qwen3.5:9b-dflash"),
            ("qwen3.8:27b", "qwen3.8:27b-dflash2"),
        ] {
            let model = registry.resolve(target).unwrap();
            let draft = registry.resolve_draft(drafter, model).unwrap();
            let options = Options::parse(&arguments("8192", "8", "8", None)).unwrap();
            let report = render(model, draft, options, TargetInspection::NotCached).unwrap();
            assert!(report.contains("draft resident plan bytes:"));
            assert!(report.contains("target state and scratch bytes: unknown"));
            assert!(report.ends_with("fit: unresolved\n"));
        }
    }

    #[test]
    fn insufficient_budget_rejects_from_draft_bound() {
        let registry = Registry::parse(super::super::BUILTIN_REGISTRY).unwrap();
        let model = registry.resolve("qwen3.5:9b").unwrap();
        let draft = registry.resolve_draft("qwen3.5:9b-dflash", model).unwrap();
        let options = Options::parse(&arguments("8192", "8", "8", Some("1024"))).unwrap();
        let report = render(model, draft, options, TargetInspection::NotCached).unwrap();
        assert!(report.ends_with("fit: insufficient budget for drafter alone\n"));
    }

    #[test]
    fn json_fit_binds_pair_and_keeps_target_costs_unknown() {
        let registry = Registry::parse(super::super::BUILTIN_REGISTRY).unwrap();
        let model = registry.resolve("qwen3.5:9b").unwrap();
        let draft = registry.resolve_draft("qwen3.5:9b-dflash", model).unwrap();
        let mut arguments = arguments("8192", "8", "8", Some("1024"));
        arguments.push("--json".to_owned());
        let report = render(
            model,
            draft,
            Options::parse(&arguments).unwrap(),
            TargetInspection::NotCached,
        )
        .unwrap();
        let value: serde_json::Value = serde_json::from_str(&report).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["scope"], "metadata_plan_only");
        assert_eq!(value["runtime_admitted"], false);
        assert_eq!(value["policy"]["kv_dtype"], "f16");
        assert_eq!(value["target"]["expected_sha256"], model.sha256);
        assert_eq!(value["drafter"]["expected_sha256"], draft.sha256);
        assert_eq!(
            value["drafter"]["config_expected_sha256"],
            "e68516cac920c0482d26858f21021a1ddd111069a685aa5aaa60ca2c41101bce"
        );
        assert_eq!(
            value["target_memory"]["resident_uploaded_weight_bytes"],
            serde_json::Value::Null
        );
        assert_eq!(value["target_inspection"], "not_cached");
        assert_eq!(value["status"], "insufficient_drafter_bound");
    }

    fn arguments(
        context: &str,
        feature_chunk: &str,
        verify_width: &str,
        budget: Option<&str>,
    ) -> Vec<String> {
        let mut values = vec![
            "--context".to_owned(),
            context.to_owned(),
            "--feature-chunk".to_owned(),
            feature_chunk.to_owned(),
            "--verify-width".to_owned(),
            verify_width.to_owned(),
        ];
        if let Some(budget) = budget {
            values.extend(["--budget-bytes".to_owned(), budget.to_owned()]);
        }
        values
    }
}
