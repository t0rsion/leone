use leone::tokenizer::Tokenizer;
use leone_gguf::{MetadataArray, MetadataValue};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Fixture {
    source: Source,
    gguf_source: GgufSource,
    gguf: Gguf,
    cases: Vec<Case>,
    added_marker_policy: Vec<AddedMarkerPolicy>,
    special_token_ids: BTreeMap<String, u32>,
    corpora: Vec<Corpus>,
    gguf_source_corpora: Vec<Corpus>,
}

#[derive(Deserialize)]
struct Source {
    sha256: BTreeMap<String, String>,
    config_eos_token_id: u32,
    tokenizer_eos_token_id: u32,
}

#[derive(Deserialize)]
struct GgufSource {
    sha256: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Gguf {
    header_sha256: String,
    model: String,
    pre: String,
    token_count: usize,
    merge_count: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    add_bos_token: bool,
    active_token_count: usize,
    added_token_types: Vec<i32>,
    padding_tokens: Vec<String>,
    padding_types: Vec<i32>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    text: String,
    normalized_text: String,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct AddedMarkerPolicy {
    text: String,
    hf_ids: Vec<u32>,
    added_ids: Vec<u32>,
    leone_policy: String,
}

#[derive(Deserialize)]
struct Corpus {
    path: String,
    sha256: String,
    add_special_tokens: bool,
    total_token_count: usize,
    prefix_token_count: usize,
    prefix_u32le_sha256: String,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn assert_source_files(
    directory: &Path,
    expected: &BTreeMap<String, String>,
) -> Result<(), Box<dyn Error>> {
    for (name, hash) in expected {
        assert_eq!(
            digest(&fs::read(directory.join(name))?),
            *hash,
            "source {name}"
        );
    }
    Ok(())
}

fn source_metadata(tokenizer_json: &Value, gguf: &Gguf) -> BTreeMap<String, MetadataValue> {
    let model = &tokenizer_json["model"];
    let vocab = model["vocab"].as_object().unwrap();
    let added = tokenizer_json["added_tokens"].as_array().unwrap();
    let mut tokens = vec![String::new(); gguf.token_count];
    let mut types = vec![1; tokens.len()];
    for (token, id) in vocab {
        let id = id.as_u64().unwrap() as usize;
        assert!(tokens[id].is_empty());
        tokens[id] = token.clone();
    }
    for entry in added {
        let id = entry["id"].as_u64().unwrap() as usize;
        assert!(tokens[id].is_empty());
        tokens[id] = entry["content"].as_str().unwrap().to_owned();
        types[id] = gguf.added_token_types[id - vocab.len()];
    }
    assert_eq!(vocab.len() + added.len(), gguf.active_token_count);
    for (index, token) in gguf.padding_tokens.iter().enumerate() {
        let id = gguf.active_token_count + index;
        tokens[id] = token.clone();
        types[id] = gguf.padding_types[index];
    }
    assert!(tokens.iter().all(|token| !token.is_empty()));
    let merges: Vec<String> = model["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(merges.len(), gguf.merge_count);
    BTreeMap::from([
        (
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String(gguf.model.clone()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String(gguf.pre.clone()),
        ),
        (
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(MetadataArray::String(tokens)),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(MetadataArray::Int32(types)),
        ),
        (
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(MetadataArray::String(merges)),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_owned(),
            MetadataValue::Uint32(gguf.bos_token_id),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::Uint32(gguf.eos_token_id),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_owned(),
            MetadataValue::Bool(gguf.add_bos_token),
        ),
    ])
}

fn assert_cases(tokenizer: &Tokenizer, cases: &[Case]) -> Result<(), Box<dyn Error>> {
    for case in cases {
        let actual = tokenizer.encode_piece(&case.text)?;
        assert_eq!(actual, case.ids, "case {}", case.name);
        assert_eq!(
            tokenizer.decode(&actual)?,
            case.normalized_text,
            "case {}",
            case.name
        );
    }
    Ok(())
}

fn assert_added_marker_policy(
    tokenizer: &Tokenizer,
    cases: &[AddedMarkerPolicy],
) -> Result<(), Box<dyn Error>> {
    for case in cases {
        assert_eq!(case.leone_policy, "plain_text");
        let actual = tokenizer.encode_piece(&case.text)?;
        assert_ne!(actual, case.hf_ids, "added marker {:?}", case.text);
        assert!(case.added_ids.iter().all(|id| !actual.contains(id)));
        assert_eq!(tokenizer.decode(&actual)?, case.text);
    }
    Ok(())
}

fn assert_added_tokens(
    tokenizer: &Tokenizer,
    source_json: &Value,
    gguf: &Gguf,
) -> Result<(), Box<dyn Error>> {
    for entry in source_json["added_tokens"].as_array().unwrap() {
        let id = entry["id"].as_u64().unwrap() as u32;
        let content = entry["content"].as_str().unwrap();
        assert_eq!(tokenizer.token_id(content)?, id);
        if gguf.added_token_types[id as usize - 248044] == 3 {
            assert!(tokenizer.token_bytes(id)?.is_empty());
        } else {
            assert_eq!(tokenizer.token_bytes(id)?, content.as_bytes());
        }
    }
    Ok(())
}

fn assert_corpora(tokenizer: &Tokenizer, corpora: &[Corpus]) -> Result<(), Box<dyn Error>> {
    for corpus in corpora {
        assert!(!corpus.add_special_tokens);
        let bytes = fs::read(root().join(&corpus.path))?;
        assert_eq!(digest(&bytes), corpus.sha256);
        let ids = tokenizer.encode_piece(std::str::from_utf8(&bytes)?)?;
        assert_eq!(
            ids.len(),
            corpus.total_token_count,
            "corpus {}",
            corpus.path
        );
        let prefix: Vec<u8> = ids[..corpus.prefix_token_count]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        assert_eq!(
            digest(&prefix),
            corpus.prefix_u32le_sha256,
            "corpus {}",
            corpus.path
        );
    }
    Ok(())
}

fn load_pinned_source() -> Result<(Fixture, Value), Box<dyn Error>> {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../fixtures/qwen35-tokenizer-parity.json"
    ))?;
    let source = root().join("models/Qwen3.5-9B-official-c2022362");
    assert_source_files(&source, &fixture.source.sha256)?;
    let gguf_source = root().join("models/Qwen3.8-27B-official-1d4bf0f2");
    assert_source_files(&gguf_source, &fixture.gguf_source.sha256)?;
    let header = root().join("research/model_configs/qwen3.8-27b-q4_k_m-gguf-header.json");
    assert_eq!(digest(&fs::read(header)?), fixture.gguf.header_sha256);
    assert_eq!(fixture.gguf.token_count, 248320);
    assert_eq!(fixture.source.config_eos_token_id, 248044);
    assert_eq!(fixture.source.tokenizer_eos_token_id, 248046);
    let source_json: Value =
        serde_json::from_slice(&fs::read(gguf_source.join("tokenizer.json"))?)?;
    Ok((fixture, source_json))
}

fn assert_special_tokens(
    tokenizer: &Tokenizer,
    source_json: &Value,
    fixture: &Fixture,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(tokenizer.bos_token(), Some(fixture.gguf.bos_token_id));
    assert_eq!(tokenizer.eos_token(), Some(fixture.gguf.eos_token_id));
    for (token, id) in &fixture.special_token_ids {
        assert_eq!(tokenizer.token_id(token)?, *id);
    }
    assert_added_tokens(tokenizer, source_json, &fixture.gguf)
}

#[test]
#[ignore = "requires pinned official Qwen3.5 tokenizer files"]
fn qwen35_text_cases_and_corpora_follow_pinned_oracle() -> Result<(), Box<dyn Error>> {
    let (fixture, source_json) = load_pinned_source()?;
    let metadata = source_metadata(&source_json, &fixture.gguf);
    let tokenizer = Tokenizer::from_metadata(&metadata)?;
    assert_special_tokens(&tokenizer, &source_json, &fixture)?;
    assert_eq!(tokenizer.len(), fixture.gguf.token_count);
    assert_cases(&tokenizer, &fixture.cases)?;
    assert_added_marker_policy(&tokenizer, &fixture.added_marker_policy)?;
    assert_corpora(&tokenizer, &fixture.corpora)?;
    assert_corpora(&tokenizer, &fixture.gguf_source_corpora)?;
    Ok(())
}

#[test]
#[ignore = "requires the protocol Qwen3.5 GGUF; set LEONE_SINGLE_STREAM_MODEL to its path"]
fn single_stream_prompt_matches_protocol() -> Result<(), Box<dyn Error>> {
    let protocol: Value = serde_json::from_slice(&fs::read(
        root().join("benchmarks/release-protocol-v2.json"),
    )?)?;
    let spec = &protocol["single_stream"];
    let model = std::env::var_os("LEONE_SINGLE_STREAM_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            root()
                .join("models")
                .join(spec["model"]["filename"].as_str().unwrap())
        });
    let gguf = leone_gguf::Gguf::open(model)?;
    let tokenizer = Tokenizer::from_metadata(gguf.metadata())?;
    let prompt = fs::read_to_string(root().join(spec["prompt_file"].as_str().unwrap()))?;
    assert!(prompt.len() < 100 * 1024);
    assert!(prompt.ends_with('\n'));
    assert!(fs::read_to_string(root().join("corpus/quality-long-v3.txt"))?.starts_with(&prompt));
    assert_eq!(digest(prompt.as_bytes()), spec["prompt_sha256"]);
    // Shell command substitution removes trailing newlines before generate tokenizes the prompt.
    let tokens = tokenizer.encode(prompt.trim_end_matches('\n'))?;
    assert_eq!(tokens.len() as u64, spec["prompt_tokens"].as_u64().unwrap());
    Ok(())
}
