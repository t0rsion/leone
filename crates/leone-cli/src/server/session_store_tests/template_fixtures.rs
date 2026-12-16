use super::*;

#[derive(serde::Deserialize)]
struct TemplateFixtureDocument {
    schema_version: String,
    contract: String,
    generator: TemplateFixtureGenerator,
    architectures: BTreeMap<String, TemplateFixtureArchitecture>,
    cases: Vec<TemplateFixture>,
}

#[derive(serde::Deserialize)]
struct TemplateFixtureGenerator {
    path: String,
    engine: String,
    llama_cpp_commit: Option<String>,
    source: String,
    date_string: String,
}

#[derive(serde::Deserialize)]
struct TemplateFixtureArchitecture {
    model_source: String,
    model_sha256: String,
    template_source: String,
    template_sha256: String,
    embedded_template_sha256: String,
}

#[derive(serde::Deserialize)]
struct TemplateFixture {
    name: String,
    architecture: String,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    expected_tokens: Vec<u32>,
    token_count: usize,
    rendered_sha256: String,
}

#[derive(serde::Deserialize)]
struct LegacyTemplateFixtureDocument {
    cases: Vec<LegacyTemplateFixture>,
}

#[derive(serde::Deserialize)]
struct LegacyTemplateFixture {
    name: String,
    architecture: String,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    expected_tokens: Vec<u32>,
    token_count: usize,
}

#[test]
fn chat_template_fixtures_pin_independent_sources() {
    let fixture: TemplateFixtureDocument = serde_json::from_str(include_str!(
        "../../../../../fixtures/openai-chat-template-tokens.json"
    ))
    .expect("template fixtures");
    assert_eq!(
        fixture.schema_version,
        "leone.openai-chat-template-fixtures.v3"
    );
    assert_eq!(fixture.contract, "official-llama.cpp");
    assert_eq!(
        fixture.generator.path,
        "scripts/generate-openai-chat-template-fixtures.py"
    );
    assert!(fixture.generator.engine.contains("/apply-template"));
    assert_eq!(
        fixture.generator.llama_cpp_commit.as_deref(),
        Some(include_str!("../../../../../external/PINNED").trim())
    );
    assert!(fixture.generator.source.contains("tokenizer_config.json"));
    assert_eq!(fixture.generator.date_string, "26 Jul 2024");
    assert_eq!(fixture.cases.len(), 9);
    assert!(fixture
        .cases
        .iter()
        .any(|case| case.name == "llama_tool_history"));
    for case in &fixture.cases {
        assert!(fixture.architectures.contains_key(&case.architecture));
        assert!(!case.name.is_empty());
        assert_eq!(case.expected_tokens.len(), case.token_count);
        assert!(!case.expected_tokens.is_empty());
        assert_eq!(case.rendered_sha256.len(), 64);
    }
    for architecture in ["qwen3", "llama3"] {
        let source = fixture
            .architectures
            .get(architecture)
            .expect("architecture provenance");
        assert!(source.model_source.starts_with("https://huggingface.co/"));
        assert!(source.template_source.starts_with("https://"));
        let (model, template, embedded) = match architecture {
            "qwen3" => (
                "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
                "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
                "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361",
            ),
            "llama3" => (
                "1f33ad43d2b85b908ff06fe7002b69806a57359b9b2617ca27d7bdea428ae146",
                "9823dcfdc1121869029da45192238e85cf44f0b232a6d9dc20e4fe6f4242a14e",
                "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4",
            ),
            _ => unreachable!(),
        };
        assert_eq!(source.model_sha256, model);
        assert_eq!(source.template_sha256, template);
        assert_eq!(source.embedded_template_sha256, embedded);
    }
}

#[test]
#[ignore = "requires the pinned GGUF fixture models"]
fn leone_renderer_matches_its_pinned_tokenizers() {
    let model_dir = fixture_model_dir();
    let qwen = load_fixture_tokenizer(
        &model_dir.join("Qwen3-8B-Q4_K_M.gguf"),
        leone::ModelArchitecture::Qwen3,
    );
    let llama = load_fixture_tokenizer(
        &model_dir.join("Llama-3.2-1B-Instruct-f16.gguf"),
        leone::ModelArchitecture::Llama,
    );
    let fixture: TemplateFixtureDocument = serde_json::from_str(include_str!(
        "../../../../../fixtures/openai-chat-template-leone.json"
    ))
    .expect("template fixtures");
    assert_eq!(fixture.contract, "leone-v0.4-legacy-renderer");
    for case in fixture.cases {
        let (tokenizer, architecture) = match case.architecture.as_str() {
            "qwen3" => (&qwen, leone::ModelArchitecture::Qwen3),
            "llama3" => (&llama, leone::ModelArchitecture::Llama),
            architecture => panic!("unknown fixture architecture {architecture}"),
        };
        let actual = chat_tokens(
            tokenizer,
            architecture,
            &case.messages,
            case.tools.as_deref(),
            case.tool_choice.as_ref(),
            ChatTemplateMode::Legacy,
        )
        .expect("render template");
        assert_eq!(actual, case.expected_tokens, "{} template", case.name);
    }
}

#[test]
#[ignore = "requires the pinned GGUF fixture models"]
fn legacy_renderer_matches_independent_reasoning_history() {
    let model_dir = fixture_model_dir();
    let qwen = load_fixture_tokenizer(
        &model_dir.join("Qwen3-8B-Q4_K_M.gguf"),
        leone::ModelArchitecture::Qwen3,
    );
    let fixture: LegacyTemplateFixtureDocument = serde_json::from_str(include_str!(
        "../../../../../fixtures/openai-chat-template-legacy-reasoning.json"
    ))
    .expect("template fixtures");
    for name in ["qwen_reasoning_history", "qwen_reasoning_markers_history"] {
        let case = fixture
            .cases
            .iter()
            .find(|case| case.name == name)
            .unwrap_or_else(|| panic!("missing {name} fixture"));
        assert_eq!(case.architecture, "qwen3", "{name} architecture");
        let actual = chat_tokens(
            &qwen,
            leone::ModelArchitecture::Qwen3,
            &case.messages,
            case.tools.as_deref(),
            case.tool_choice.as_ref(),
            ChatTemplateMode::Legacy,
        )
        .expect("render reasoning history");
        assert_eq!(actual.len(), case.token_count, "{name} count");
        assert_eq!(actual, case.expected_tokens, "{name} template");
    }
}

#[test]
#[ignore = "requires the pinned GGUF fixture models"]
fn official_renderer_matches_independent_fixture() {
    let model_dir = fixture_model_dir();
    let qwen = load_fixture_tokenizer(
        &model_dir.join("Qwen3-8B-Q4_K_M.gguf"),
        leone::ModelArchitecture::Qwen3,
    );
    let llama = load_fixture_tokenizer(
        &model_dir.join("Llama-3.2-1B-Instruct-f16.gguf"),
        leone::ModelArchitecture::Llama,
    );
    let fixture: TemplateFixtureDocument = serde_json::from_str(include_str!(
        "../../../../../fixtures/openai-chat-template-tokens.json"
    ))
    .expect("template fixtures");
    for case in fixture.cases {
        let (tokenizer, architecture) = match case.architecture.as_str() {
            "qwen3" => (&qwen, leone::ModelArchitecture::Qwen3),
            "llama3" => (&llama, leone::ModelArchitecture::Llama),
            architecture => panic!("unknown fixture architecture {architecture}"),
        };
        let actual = chat_tokens(
            tokenizer,
            architecture,
            &case.messages,
            case.tools.as_deref(),
            case.tool_choice.as_ref(),
            ChatTemplateMode::Official,
        )
        .expect("render official template");
        assert_eq!(actual, case.expected_tokens, "{} template", case.name);
    }
}

fn fixture_model_dir() -> PathBuf {
    std::env::var_os("LEONE_CHAT_FIXTURE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join("models")
        })
}

fn load_fixture_tokenizer(path: &Path, architecture: leone::ModelArchitecture) -> leone::Tokenizer {
    let gguf = leone_gguf::Gguf::open(path).expect("fixture model");
    let model_architecture = match gguf.metadata().get("general.architecture") {
        Some(leone_gguf::MetadataValue::String(value)) => value,
        _ => panic!("fixture model architecture metadata"),
    };
    let expected = match architecture {
        leone::ModelArchitecture::Qwen3 => "qwen3",
        leone::ModelArchitecture::Llama => "llama",
        leone::ModelArchitecture::Qwen35 => "qwen35",
    };
    assert_eq!(model_architecture, expected);
    leone::Tokenizer::from_metadata(gguf.metadata()).expect("fixture tokenizer")
}
