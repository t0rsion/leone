use super::*;
use leone_gguf::MetadataValue;
use serde_json::json;

pub(crate) fn fixture_tokenizer(pre: &str) -> leone::Tokenizer {
    let bytes: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut tokens: Vec<String> = bytes
        .iter()
        .map(|byte| char::from(*byte).to_string())
        .collect();
    let missing = (0..=255).filter(|byte| !bytes.contains(byte)).count();
    tokens
        .extend((256..256 + missing as u32).map(|code| char::from_u32(code).unwrap().to_string()));
    tokens.extend(LLAMA_TEMPLATE_MARKERS.map(str::to_owned));
    tokens.extend(QWEN_TEMPLATE_MARKERS.map(str::to_owned));
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&cpu_fixture_support::bytes()).unwrap();
    let gguf = leone_gguf::Gguf::open(file.path()).unwrap();
    let mut metadata = gguf.metadata().clone();
    metadata.insert(
        "tokenizer.ggml.token_type".to_owned(),
        MetadataValue::Array(leone_gguf::MetadataArray::Int32(vec![1; tokens.len()])),
    );
    metadata.insert(
        "tokenizer.ggml.tokens".to_owned(),
        MetadataValue::Array(leone_gguf::MetadataArray::String(tokens)),
    );
    metadata.insert(
        "tokenizer.ggml.pre".to_owned(),
        MetadataValue::String(pre.to_owned()),
    );
    leone::Tokenizer::from_metadata(&metadata).unwrap()
}

pub(crate) fn prefix_request() -> ChatRequest {
    serde_json::from_value(json!({
        "model": "fixture",
        "messages": [
            {"role": "system", "content": "Shared rules."},
            {"role": "user", "content": "Shared repository context."}
        ],
        "add_generation_prompt": false
    }))
    .unwrap()
}

pub(crate) fn task_request(prefix: &ChatRequest, task: &str) -> ChatRequest {
    let mut full = prefix.clone();
    full.add_generation_prompt = None;
    full.messages.extend(
        serde_json::from_value::<Vec<Message>>(json!([
            {"role": "assistant", "content": "Ok."},
            {"role": "user", "content": task}
        ]))
        .unwrap(),
    );
    full
}

fn render_llama(tokenizer: &leone::Tokenizer, request: &ChatRequest) -> Vec<u32> {
    chat_tokens(
        tokenizer,
        leone::ModelArchitecture::Llama,
        &request.messages,
        request.tools.as_deref(),
        request.tool_choice.as_ref(),
        ChatTemplateOptions {
            mode: request.leone_template,
            add_generation_prompt: request.add_generation_prompt.unwrap_or(true),
        },
    )
    .unwrap()
}

#[test]
fn llama_warmup_is_a_strict_token_prefix_in_both_template_modes() {
    let tokenizer = fixture_tokenizer("llama-bpe");
    for mode in [ChatTemplateMode::Official, ChatTemplateMode::Legacy] {
        let mut request = prefix_request();
        request.leone_template = mode;
        let prefix = render_llama(&tokenizer, &request);
        for task in ["Task A", "Task B"] {
            let mut full = task_request(&request, task);
            let tokens = render_llama(&tokenizer, &full);
            assert!(prefix.len() < tokens.len());
            assert!(tokens.starts_with(&prefix));
            full.add_generation_prompt = Some(true);
            assert_eq!(tokens, render_llama(&tokenizer, &full));
        }
    }
}

#[test]
fn llama_generation_prompt_only_changes_the_suffix_with_or_without_tools() {
    let tokenizer = fixture_tokenizer("llama-bpe");
    for mode in [ChatTemplateMode::Official, ChatTemplateMode::Legacy] {
        for tools in [
            None,
            Some(
                serde_json::from_value(json!([
                    {"type": "function", "function": {"name": "weather"}}
                ]))
                .unwrap(),
            ),
        ] {
            let mut request = prefix_request();
            request.leone_template = mode;
            request.tools = tools;
            validate_chat_request(&request, "fixture").unwrap();
            let prefix = render_llama(&tokenizer, &request);
            request.add_generation_prompt = None;
            let tokens = render_llama(&tokenizer, &request);
            assert!(tokens.starts_with(&prefix));
            let suffix = template_text_from_tokens(
                &tokenizer,
                &LLAMA_TEMPLATE_MARKERS,
                &tokens[prefix.len()..],
            )
            .unwrap();
            assert_eq!(suffix, "<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
    }
}

#[test]
fn llama_default_rendering_matches_pinned_fixture_hashes() {
    let tokenizer = fixture_tokenizer("llama-bpe");
    for (mode, document) in [
        (
            ChatTemplateMode::Official,
            include_str!("../../../../fixtures/openai-chat-template-tokens.json"),
        ),
        (
            ChatTemplateMode::Legacy,
            include_str!("../../../../fixtures/openai-chat-template-leone.json"),
        ),
    ] {
        let fixture: Value = serde_json::from_str(document).unwrap();
        for case in fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|case| case["architecture"] == "llama3")
        {
            let mut request: ChatRequest = serde_json::from_value(json!({
                "model": "fixture", "messages": case["messages"],
                "tools": case["tools"], "tool_choice": case["tool_choice"]
            }))
            .unwrap();
            request.leone_template = mode;
            let tokens = render_llama(&tokenizer, &request);
            let rendered =
                template_text_from_tokens(&tokenizer, &LLAMA_TEMPLATE_MARKERS, &tokens).unwrap();
            assert_eq!(
                sha256_bytes(rendered.as_bytes()),
                case["rendered_sha256"],
                "{} {mode:?}",
                case["name"]
            );
        }
    }
}
