use super::*;
use leone_gguf::{MetadataArray, MetadataValue};
use serde::Deserialize;
use serde_json::json;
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
    messages: Vec<Value>,
    options: Value,
    rendered: String,
    token_ids: Vec<u32>,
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
        types[id] = if entry["special"].as_bool().unwrap() || (248060..=248065).contains(&id) {
            3
        } else {
            4
        };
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

fn config(profile: &str) -> ModelConfig {
    let (n_layer, n_head, n_embd) = match profile {
        "qwen35_9b" => (32, 16, 4096),
        "qwen38_27b" => (64, 24, 5120),
        _ => panic!("unknown pinned profile {profile}"),
    };
    ModelConfig {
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

fn request(case: &Case) -> ChatRequest {
    let mut messages = case.messages.clone();
    for message in &mut messages {
        if let Some(calls) = message["tool_calls"].as_array_mut() {
            for call in calls {
                call["id"] = json!("call_weather");
                let arguments = serde_json::to_string(&call["function"]["arguments"]).unwrap();
                call["function"]["arguments"] = json!(arguments);
            }
        }
        if message["role"] == "tool" {
            message["tool_call_id"] = json!("call_weather");
        }
    }
    let mut value = json!({"model": "leone", "messages": messages});
    for (key, option) in case.options.as_object().unwrap() {
        value[key] = option.clone();
    }
    serde_json::from_value(value).unwrap()
}

fn assert_profile_cases(
    profile: &str,
    cases: &ProfileFixture,
) -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source_bytes = fs::read(root.join(&cases.source.directory).join("tokenizer.json"))?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&source_bytes)),
        cases.source.tokenizer_json_sha256
    );
    let source: Value = serde_json::from_slice(&source_bytes)?;
    let tokenizer = Tokenizer::from_metadata(&source_metadata(&source))?;
    assert_tool_markers_decode(&tokenizer)?;
    let config = config(profile);
    for case in &cases.cases {
        let request = request(case);
        super::super::validate_chat_request(&request, "leone")?;
        let ids = super::super::request_prompt_tokens(&tokenizer, &config, &request)?;
        let rendered =
            super::super::template_text_from_tokens(&tokenizer, &TEMPLATE_MARKERS, &ids)?;
        assert_eq!(rendered, case.rendered, "{profile} {} rendering", case.name);
        assert_eq!(ids, case.token_ids, "{profile} {} tokens", case.name);
    }
    Ok(())
}

fn assert_tool_markers_decode(tokenizer: &Tokenizer) -> Result<(), Box<dyn std::error::Error>> {
    let pinned: Value = serde_json::from_str(include_str!(
        "../../../../fixtures/qwen35-tokenizer-parity.json"
    ))?;
    for marker in [
        TOOL_START,
        TOOL_END,
        RESPONSE_START,
        RESPONSE_END,
        THINK_START,
        THINK_END,
    ] {
        let token = tokenizer.token_id(marker)?;
        assert_eq!(
            pinned["gguf"]["added_token_types"][token as usize - 248044].as_i64(),
            Some(4)
        );
        assert_eq!(tokenizer.decode(&[token])?, marker);
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned official Qwen3.5 tokenizer files"]
fn server_messages_and_tools_match_pinned_hugging_face_cases(
) -> Result<(), Box<dyn std::error::Error>> {
    for document in [
        include_str!("../../../../fixtures/qwen35-chat-template-parity.json"),
        include_str!("../../../../fixtures/qwen35-server-template-parity.json"),
    ] {
        let fixture: Fixture = serde_json::from_str(document)?;
        for (profile, cases) in &fixture.profiles {
            assert_profile_cases(profile, cases)?;
        }
    }
    Ok(())
}

#[test]
fn qwen35_xml_tool_output_uses_declared_argument_type() {
    let tool: ToolDefinition = serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}
        }
    })).unwrap();
    let output = "thought</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";
    let calls = parse_generated_tool_calls(output, Some(&[tool]), None)
        .unwrap()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
        json!({"city": "Oslo", "days": 2})
    );
}

#[test]
fn qwen35_xml_tool_output_rejects_duplicate_and_unoffered_functions() {
    let tool: ToolDefinition =
        serde_json::from_value(json!({"type": "function", "function": {"name": "get_weather"}}))
            .unwrap();
    let duplicate = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=city>\nBergen\n</parameter>\n</function>\n</tool_call>";
    assert!(parse_generated_tool_calls(duplicate, Some(&[tool]), None).is_err());
    let unoffered = "<tool_call>\n<function=secret>\n</function>\n</tool_call>";
    assert!(parse_generated_tool_calls(unoffered, None, None).is_err());
}

#[test]
fn qwen35_xml_parser_accepts_hugging_face_tool_history() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../../fixtures/qwen35-chat-template-parity.json"
    ))
    .unwrap();
    for cases in fixture.profiles.values() {
        let case = cases
            .cases
            .iter()
            .find(|case| case.name == "tool_history")
            .unwrap();
        let request = request(case);
        let assistant = case
            .rendered
            .split_once("<|im_start|>assistant\n")
            .unwrap()
            .1
            .split_once("<|im_end|>")
            .unwrap()
            .0;
        let calls = parse_generated_tool_calls(
            assistant,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            json!({"city": "Oslo"})
        );
    }
}

#[test]
fn qwen35_xml_parser_accepts_pinned_scalar_tool_calls() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../../fixtures/qwen35-server-template-parity.json"
    ))
    .unwrap();
    for cases in fixture.profiles.values() {
        let case = cases
            .cases
            .iter()
            .find(|case| case.name == "scalar_tool_history_final")
            .unwrap();
        let request = request(case);
        let assistant = case
            .rendered
            .split_once("<|im_start|>assistant\n")
            .unwrap()
            .1
            .split_once("<|im_end|>")
            .unwrap()
            .0;
        let calls = parse_generated_tool_calls(
            assistant,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            json!({"empty": null, "flag": true})
        );
    }
}

#[test]
fn qwen35_profile_options_reject_ignored_fields() {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../../fixtures/qwen35-chat-template-parity.json"
    ))
    .unwrap();
    let case = &fixture.profiles["qwen35_9b"].cases[0];
    let mut request = request(case);
    request.preserve_thinking = Some(false);
    assert!(validate_profile_options(Qwen35Profile::NineB, &request).is_err());
    request.preserve_thinking = None;
    request.messages[0].reasoning_content = Some("ignored".to_owned());
    assert!(validate_profile_options(Qwen35Profile::NineB, &request).is_err());
}

#[test]
fn qwen35_tool_scalar_spelling_follows_each_official_template() {
    assert_eq!(
        argument_value(Qwen35Profile::NineB, &json!(true)).unwrap(),
        "True"
    );
    assert_eq!(
        argument_value(Qwen35Profile::NineB, &Value::Null).unwrap(),
        "None"
    );
    assert_eq!(
        argument_value(Qwen35Profile::TwentySevenB, &json!(true)).unwrap(),
        "true"
    );
    assert_eq!(
        argument_value(Qwen35Profile::TwentySevenB, &Value::Null).unwrap(),
        "null"
    );
}

#[test]
fn qwen35_warmup_is_a_strict_token_prefix_with_thinking_on_and_off() {
    let tokenizer = super::super::template::tests::fixture_tokenizer("qwen35");
    for profile in ["qwen35_9b", "qwen38_27b"] {
        for thinking in [true, false] {
            assert_warmup_prefix(&tokenizer, &config(profile), thinking);
        }
    }
}

fn assert_warmup_prefix(tokenizer: &Tokenizer, config: &ModelConfig, thinking: bool) {
    let mut request = super::super::template::tests::prefix_request();
    request.enable_thinking = Some(thinking);
    let prefix = super::super::request_prompt_tokens(tokenizer, config, &request).unwrap();
    for task in ["Task A", "Task B"] {
        let mut full = super::super::template::tests::task_request(&request, task);
        let tokens = super::super::request_prompt_tokens(tokenizer, config, &full).unwrap();
        assert!(prefix.len() < tokens.len());
        assert!(tokens.starts_with(&prefix));
        full.add_generation_prompt = Some(true);
        assert_eq!(
            tokens,
            super::super::request_prompt_tokens(tokenizer, config, &full).unwrap()
        );
    }
}

#[test]
fn qwen35_generation_prompt_preserves_pinned_system_and_tool_rendering() {
    let tokenizer = super::super::template::tests::fixture_tokenizer("qwen35");
    for document in [
        include_str!("../../../../fixtures/qwen35-chat-template-parity.json"),
        include_str!("../../../../fixtures/qwen35-server-template-parity.json"),
    ] {
        let fixture: Fixture = serde_json::from_str(document).unwrap();
        for (profile, cases) in fixture.profiles {
            for case in cases.cases {
                assert_generation_suffix(&tokenizer, &config(&profile), &case);
            }
        }
    }
}

fn assert_generation_suffix(tokenizer: &Tokenizer, config: &ModelConfig, case: &Case) {
    let mut request = request(case);
    let tokens = prompt_tokens(tokenizer, config, &request).unwrap();
    let rendered =
        super::super::template_text_from_tokens(tokenizer, &TEMPLATE_MARKERS, &tokens).unwrap();
    assert_eq!(rendered, case.rendered, "{}", case.name);
    if request
        .messages
        .last()
        .is_some_and(|message| message.role == "assistant")
    {
        return;
    }
    request.add_generation_prompt = Some(false);
    super::super::validate_chat_request(&request, "leone").unwrap();
    let prefix = prompt_tokens(tokenizer, config, &request).unwrap();
    assert!(tokens.starts_with(&prefix), "{}", case.name);
    let suffix = super::super::template_text_from_tokens(
        tokenizer,
        &TEMPLATE_MARKERS,
        &tokens[prefix.len()..],
    )
    .unwrap();
    let expected = if request.enable_thinking.unwrap_or(true) {
        "<|im_start|>assistant\n<think>\n"
    } else {
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    };
    assert_eq!(suffix, expected, "{}", case.name);
}
