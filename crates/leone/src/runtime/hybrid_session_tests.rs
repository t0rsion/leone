use super::scalar_admission_tests::tracked_bytes;
use super::*;
use crate::hybrid_sequence::HybridSequence;
use crate::model::hybrid_forward::{
    rows::{forward_rows, last_decode_shared_tokens, RowPlan, RowWorkspace},
    tests::{fixture_model, with_context_fixture, with_fixture},
};
use crate::{CpuBackend, ModelConfig, Tokenizer};
use leone_gguf::{Gguf, MetadataArray, MetadataValue};

mod context_limit;
mod evaluation;
mod generation;
mod memory;
mod prefill;
mod reservation;
mod shared_prefix;
mod snapshot;

fn fixture_tokenizer(vocabulary: usize) -> Tokenizer {
    let metadata = BTreeMap::from([
        (
            "tokenizer.ggml.model".into(),
            MetadataValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetadataValue::String("qwen2".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetadataValue::Array(MetadataArray::String(vec!["a".into(); vocabulary])),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetadataValue::Array(MetadataArray::Int32(vec![1; vocabulary])),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        ),
    ]);
    Tokenizer::from_metadata(&metadata).unwrap()
}

pub(super) fn fixture_runtime(gguf: &Gguf) -> Runtime<CpuBackend> {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let weights = fixture_model(&mut backend, gguf, &staging);
    let vocabulary = weights.token_embedding.shape.rows();
    let (hybrid, _) = weights.hybrid_layers().unwrap();
    let config = ModelConfig::from_qwen35(hybrid.descriptor(), vocabulary).unwrap();
    let tokenizer = fixture_tokenizer(vocabulary);
    let model = LoadedModel::from_test_parts(config, tokenizer, weights);
    let mut runtime = Runtime::from_model(backend, model);
    runtime.model_identity = ModelIdentity::new(&staging).unwrap();
    runtime.staging = staging;
    runtime
}

fn fixture_session(
    runtime: &mut Runtime<CpuBackend>,
    tokens: &[u32],
) -> GenerationSession<CpuBackend> {
    let (config, _) = runtime.model.weights.hybrid_layers().unwrap();
    let state = HybridSequence::new(
        &mut runtime.backend,
        config.slots(),
        config.attention_shape().unwrap(),
        config.attention_shape().unwrap().max_context(),
        config.recurrent_shape().unwrap(),
        KvCacheDtype::F32,
        runtime.staging.clone(),
    )
    .unwrap();
    let buffers = RowWorkspace::new(
        &mut runtime.backend,
        &runtime.model.weights,
        &runtime.staging,
        NonZeroUsize::MIN,
        crate::backend::LogitRows::All,
    )
    .unwrap();
    let mut session = GenerationSession::new();
    session.model_identity = Some(runtime.model_identity.clone());
    session.state = Some(SequenceState::Hybrid(state));
    session.activations = Some(SessionBuffers::Hybrid(Box::new(buffers)));
    advance(runtime, &mut session, tokens);
    session.prefill_boundary = tokens.len();
    session
}

fn advance(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    tokens: &[u32],
) {
    let Some(SequenceState::Hybrid(state)) = session.state.as_mut() else {
        panic!("hybrid state");
    };
    let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_mut() else {
        panic!("hybrid scratch");
    };
    for &token in tokens {
        forward_rows(
            &mut runtime.backend,
            &runtime.model.weights,
            RowPlan::Decode {
                sequences: &mut [&mut *state],
            },
            buffers,
            &[token],
        )
        .unwrap();
        session.evaluated_tokens.push(token);
        session.retained_logits_position = Some(state.position());
    }
}

fn fingerprint(
    runtime: &mut Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
) -> Vec<BufferSnapshot> {
    let Some(SequenceState::Hybrid(state)) = session.state.as_ref() else {
        panic!("hybrid state");
    };
    let mut buffers = Vec::new();
    buffers.push(
        runtime
            .backend
            .download_buffer(state.slab().buffer())
            .unwrap(),
    );
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let width = state.attention().shape.projected_kv_elements().unwrap();
    let dtype = state.attention().dtype;
    for span in state.attention().read_spans(0).unwrap() {
        let key = runtime.backend.download_buffer(span.key()).unwrap();
        let value = runtime.backend.download_buffer(span.value()).unwrap();
        let bytes = dtype.layout(span.token_count() * width).unwrap().bytes();
        keys.extend_from_slice(&key.bytes()[..bytes]);
        values.extend_from_slice(&value.bytes()[..bytes]);
    }
    if state.position() != 0 {
        let layout = dtype.layout(state.position() * width).unwrap();
        for bytes in [keys, values] {
            buffers.push(BufferSnapshot::new(layout, bytes).unwrap());
        }
    }
    buffers.push(
        runtime
            .backend
            .download_buffer(session.activations.as_ref().unwrap().logits())
            .unwrap(),
    );
    buffers
}

fn session_digest(
    runtime: &mut Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
) -> [u8; 32] {
    let mut logits = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(session, &mut logits).unwrap();
    crate::backend::fallback::logit_digest(&logits)
}

fn options(tokens: usize) -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        kv_cache_dtype: KvCacheDtype::F32,
        ..GenerateOptions::greedy(tokens)
    }
}

fn generate(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    prompt: &[u32],
    tokens: usize,
) -> GenerationResult {
    runtime
        .generate_session_tokens(session, prompt, options(tokens), |_| Ok(()), || false)
        .unwrap()
}

fn different_weights(runtime: &mut Runtime<CpuBackend>) {
    let layout = BufferLayout::f32(runtime.model.config.n_embd).unwrap();
    runtime.model.weights.output_norm = runtime.backend.allocate(layout).unwrap();
}

fn ready_prefill(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    prompt: &[u32],
) -> ReadyPrefill<CpuBackend> {
    let mut pending = runtime.begin_prefill(session, prompt, options(3)).unwrap();
    loop {
        assert!(session.is_empty());
        assert_eq!(pending.minimum_budget(), NonZeroUsize::MIN);
        pending = match runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || false)
            .unwrap()
        {
            PrefillProgress::Pending(next) => next,
            PrefillProgress::Ready(ready) => return ready,
            PrefillProgress::Cancelled(_) => panic!("uncancelled hybrid prefill"),
        };
    }
}

fn hybrid_service_policy() -> crate::scheduler::SchedulerPolicy {
    crate::scheduler::SchedulerPolicy {
        max_active_requests: 2,
        max_queued_requests: 2,
        max_batch_requests: 2,
        max_reserved_kv_bytes: 1 << 20,
        kv_bytes_per_token: 8,
        session_state_bytes: 0,
        request_memory: Default::default(),
        kv_page_tokens: 16,
        max_prompt_tokens: 64,
        max_output_tokens: 64,
        service_quantum_tokens: 1,
        prefill_chunk_tokens: 2,
        urgent_window_ns: 0,
        max_prefix_credit_tokens: 0,
    }
}

fn kv_live_bytes(runtime: &Runtime<CpuBackend>) -> u64 {
    runtime
        .backend
        .memory_accounting()
        .class(MemoryClass::KvCache)
        .live_bytes
}

fn kv_token_bytes(runtime: &Runtime<CpuBackend>) -> u64 {
    let (config, _) = runtime.model.weights.hybrid_layers().unwrap();
    let layers = config
        .slots()
        .iter()
        .filter(|slot| matches!(slot, crate::model::HybridLayerSlot::FullAttention { .. }))
        .count();
    let width = config
        .attention_shape()
        .unwrap()
        .projected_kv_elements()
        .unwrap();
    (2 * layers * KvCacheDtype::F32.layout(width).unwrap().bytes()) as u64
}

/// Hashes tokens and logit digests in call order, each token as 4 little-endian bytes.
fn transcript_sha256(transcripts: &[&[(u32, [u8; 32])]]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for &(token, digest) in transcripts.iter().copied().flatten() {
        hasher.update(token.to_le_bytes());
        hasher.update(digest);
    }
    format!("{:x}", hasher.finalize())
}

mod kv_admission;

fn batch_workspace(runtime: &mut Runtime<CpuBackend>, rows: usize) -> RowWorkspace<CpuBackend> {
    RowWorkspace::new(
        &mut runtime.backend,
        &runtime.model.weights,
        &runtime.staging,
        std::num::NonZeroUsize::new(rows).unwrap(),
        crate::backend::LogitRows::All,
    )
    .unwrap()
}
