use super::*;
use leone_gguf::{MetadataArray, MetadataValue};

fn split_byte_tokenizer() -> leone::Tokenizer {
    let tokens = ["ðŁ", "§", "ª", "<|im_start|>", "Ã", "©", "â", "Ĥ", "¬"];
    let metadata = BTreeMap::from([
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
            MetadataValue::Array(MetadataArray::String(
                tokens.into_iter().map(str::to_owned).collect(),
            )),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(MetadataArray::Int32(vec![1, 1, 1, 3, 1, 1, 1, 1, 1])),
        ),
        (
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        ),
    ]);
    leone::Tokenizer::from_metadata(&metadata).expect("split-byte tokenizer")
}

#[test]
fn template_rendering_joins_split_utf8_before_decoding() {
    let tokenizer = split_byte_tokenizer();
    let text = template_text_from_tokens(&tokenizer, &[IM_START], &[3, 0, 1, 2, 4, 5, 6, 7, 8, 3])
        .expect("render split-byte characters");
    assert_eq!(text, "<|im_start|>🧪é€<|im_start|>");
}

#[test]
fn template_rendering_rejects_incomplete_or_interrupted_utf8() {
    let tokenizer = split_byte_tokenizer();
    for tokens in [vec![0, 1], vec![4], vec![6, 7], vec![0, 3, 1, 2], vec![99]] {
        assert!(template_text_from_tokens(&tokenizer, &[IM_START], &tokens).is_err());
    }
}

#[test]
fn template_rendering_keeps_marker_identity_and_empty_text() {
    let tokenizer = split_byte_tokenizer();
    assert_eq!(
        template_text_from_tokens(&tokenizer, &[IM_START], &[]).unwrap(),
        ""
    );
    assert_eq!(
        template_text_from_tokens(&tokenizer, &[IM_START], &[3, 3]).unwrap(),
        "<|im_start|><|im_start|>"
    );
    assert_eq!(
        template_text_from_tokens(&tokenizer, &[], &[3, 0, 1, 2]).unwrap(),
        "🧪"
    );
}

#[test]
fn tool_json_spacing_preserves_unicode_and_string_escapes() {
    let compact = r#"{"description":"Météo <Oslo> & ☀️","nested":{"city":"東京","quoted":"é, \"x:y\"","escaped":"\\🧪"},"count":2}"#;
    let expected = r#"{"description": "Météo <Oslo> & ☀️", "nested": {"city": "東京", "quoted": "é, \"x:y\"", "escaped": "\\🧪"}, "count": 2}"#;
    let rendered = spaced_json_text(compact);
    assert_eq!(rendered, expected);
    let value: Value = serde_json::from_str(compact).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&rendered).unwrap(), value);
    assert_eq!(
        serde_json::from_str::<Value>(&spaced_json_value(&value).unwrap()).unwrap(),
        value
    );
}
