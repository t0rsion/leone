use super::*;
use leone_gguf::{MetadataArray, MetadataValue};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Deserialize)]
struct Fixture {
    profiles: BTreeMap<String, ProfileFixture>,
}

#[derive(Deserialize)]
struct ProfileFixture {
    source: Source,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Source {
    directory: String,
    tokenizer_json_sha256: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<Message>,
    options: Options,
    cli: bool,
    rendered: String,
    token_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
struct Options {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
}

fn source_metadata(source: &Value) -> BTreeMap<String, MetadataValue> {
    let model = &source["model"];
    let vocab = model["vocab"].as_object().unwrap();
    let added = source["added_tokens"].as_array().unwrap();
    let mut tokens = vec![String::new(); vocab.len() + added.len()];
    let mut types = vec![1; tokens.len()];
    for (token, id) in vocab {
        tokens[id.as_u64().unwrap() as usize] = token.clone();
    }
    for entry in added {
        let id = entry["id"].as_u64().unwrap() as usize;
        tokens[id] = entry["content"].as_str().unwrap().to_owned();
        types[id] = 3;
    }
    assert!(tokens.iter().all(|token| !token.is_empty()));
    let merges = model["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|merge| merge.as_str().unwrap().to_owned())
        .collect();
    BTreeMap::from([
        (
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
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
            MetadataValue::Uint32(248044),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::Uint32(248046),
        ),
    ])
}

fn config(profile: &str) -> leone::ModelConfig {
    let (n_layer, n_head, n_embd) = match profile {
        "qwen35_9b" => (32, 16, 4096),
        "qwen38_27b" => (64, 24, 5120),
        _ => panic!("unknown pinned profile {profile}"),
    };
    leone::ModelConfig {
        architecture: leone::ModelArchitecture::Qwen35,
        n_layer,
        n_head,
        n_head_kv: 4,
        n_embd,
        n_ff: 12288,
        head_dim: 256,
        vocab_size: 248320,
        context_length: 8192,
        rope_theta: 1_000_000.0,
        rope_frequency_factors: None,
        rms_epsilon: 1e-6,
    }
}

fn turns(messages: &[Message]) -> Vec<Turn> {
    messages
        .iter()
        .map(|message| Turn {
            role: match message.role.as_str() {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                role => panic!("unsupported CLI fixture role {role}"),
            },
            content: message.content.clone(),
            reasoning_content: message.reasoning_content.clone(),
        })
        .collect()
}

fn args(options: &Options) -> ChatArgs {
    let mut flags = vec!["-m".to_owned(), "unused.gguf".to_owned()];
    if options.enable_thinking == Some(false) {
        flags.push("--no-thinking".to_owned());
    }
    if let Some(effort) = options.reasoning_effort.as_deref() {
        flags.extend(["--reasoning-effort".to_owned(), effort.to_owned()]);
    }
    parse(&flags).unwrap()
}

fn rendered(parts: Vec<PromptPart<'_>>) -> String {
    parts
        .into_iter()
        .map(|part| match part {
            PromptPart::Special(value) | PromptPart::Text(value) => value,
        })
        .collect()
}

fn assert_cli_cases(profile: &str, fixture: &ProfileFixture) -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source_bytes = fs::read(root.join(&fixture.source.directory).join("tokenizer.json"))?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&source_bytes)),
        fixture.source.tokenizer_json_sha256
    );
    let source: Value = serde_json::from_slice(&source_bytes)?;
    let tokenizer = Tokenizer::from_metadata(&source_metadata(&source))?;
    let config = config(profile);
    for case in fixture.cases.iter().filter(|case| case.cli) {
        let args = args(&case.options);
        validate_template_options(&config, &args)?;
        let turns = turns(&case.messages);
        let profile = Qwen35Profile::from_config(&config)?;
        let parts = qwen35_prompt_parts(
            &turns,
            profile,
            args.thinking,
            args.reasoning_effort.unwrap_or(ReasoningEffort::XHigh),
        );
        assert_eq!(
            rendered(parts),
            case.rendered,
            "{profile:?} {} rendering",
            case.name
        );
        assert_eq!(
            chat_prompt_tokens(&tokenizer, &config, &turns, &args)?,
            case.token_ids,
            "{profile:?} {} tokens",
            case.name
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned official Qwen3.5 tokenizer files"]
fn cli_prompt_matches_pinned_hugging_face_templates() -> Result<(), Box<dyn Error>> {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../../fixtures/qwen35-chat-template-parity.json"
    ))?;
    for (profile, cases) in &fixture.profiles {
        assert_cli_cases(profile, cases)?;
    }
    Ok(())
}

#[test]
fn qwen35_profile_rejects_unknown_shapes() {
    let mut known = config("qwen35_9b");
    assert_eq!(
        Qwen35Profile::from_config(&known).unwrap(),
        Qwen35Profile::NineB
    );
    known.n_layer = 4;
    assert!(Qwen35Profile::from_config(&known).is_err());
    known = config("qwen38_27b");
    assert_eq!(
        Qwen35Profile::from_config(&known).unwrap(),
        Qwen35Profile::TwentySevenB
    );
    known.vocab_size -= 1;
    assert!(Qwen35Profile::from_config(&known).is_err());
}

#[test]
fn reasoning_options_reject_incompatible_profiles() {
    let no_thinking_effort = args(&Options {
        enable_thinking: Some(false),
        reasoning_effort: Some("low".to_owned()),
    });
    assert!(validate_template_options(&config("qwen38_27b"), &no_thinking_effort).is_err());
    let effort = args(&Options {
        enable_thinking: None,
        reasoning_effort: Some("low".to_owned()),
    });
    assert!(validate_template_options(&config("qwen35_9b"), &effort).is_err());
    let mut qwen3 = config("qwen35_9b");
    qwen3.architecture = leone::ModelArchitecture::Qwen3;
    assert!(validate_template_options(&qwen3, &effort).is_err());
}

#[test]
fn assistant_turn_keeps_reasoning_separate_from_answer() {
    let turn = assistant_turn(
        "Add two and two.</think>\n\n4".to_owned(),
        leone::ModelArchitecture::Qwen35,
        true,
    );
    assert_eq!(turn.content, "4");
    assert_eq!(turn.reasoning_content.as_deref(), Some("Add two and two."));
    let turns = [
        Turn {
            role: Role::User,
            content: "What is 2 + 2?".to_owned(),
            reasoning_content: None,
        },
        turn,
        Turn {
            role: Role::User,
            content: "Thanks.".to_owned(),
            reasoning_content: None,
        },
    ];
    let parts = qwen35_prompt_parts(
        &turns,
        Qwen35Profile::TwentySevenB,
        false,
        ReasoningEffort::XHigh,
    );
    assert!(rendered(parts).contains("<think>\nAdd two and two.\n</think>\n\n4"));
}

#[test]
fn qwen35_chat_defaults_to_plain_decode_and_rejects_suffix_draft() {
    let ordinary = parse(&["-m".to_owned(), "unused.gguf".to_owned()]).unwrap();
    assert!(matches!(ordinary.speculation, Speculation::Adaptive(_)));
    assert_eq!(
        chat_speculation_for_architecture(leone::ModelArchitecture::Qwen35, ordinary.speculation)
            .unwrap(),
        Speculation::Disabled
    );
    assert_eq!(
        chat_speculation_for_architecture(leone::ModelArchitecture::Qwen3, ordinary.speculation)
            .unwrap(),
        ordinary.speculation
    );
    let explicit = parse(&[
        "-m".to_owned(),
        "unused.gguf".to_owned(),
        "--draft".to_owned(),
        "4".to_owned(),
    ])
    .unwrap();
    assert!(validate_template_options(&config("qwen35_9b"), &explicit).is_err());
}
