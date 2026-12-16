use serde_json::{json, Value};

/// The completion fields every chunk repeats.
#[derive(Clone, Copy)]
pub(super) struct ChunkHeader<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
}

/// Builds one `chat.completion.chunk` value for choice `index`.
pub(super) fn chunk(
    header: ChunkHeader<'_>,
    index: usize,
    delta: Value,
    finish_reason: Value,
) -> Value {
    let mut value = empty_chunk(header, Value::Null);
    value["choices"] = json!([{"index": index, "delta": delta, "finish_reason": finish_reason}]);
    value
}

/// Builds one `chat.completion.chunk` value without choices.
pub(super) fn empty_chunk(header: ChunkHeader<'_>, usage: Value) -> Value {
    json!({
        "id": header.id,
        "object": "chat.completion.chunk",
        "created": header.created,
        "model": header.model,
        "choices": [],
        "usage": usage
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> ChunkHeader<'static> {
        ChunkHeader {
            id: "chatcmpl-1",
            created: 123,
            model: "model",
        }
    }

    fn assert_chunk_bytes(value: Value, sorted: &str, ordered: &str) {
        let probe = json!({"z": 0, "a": 0});
        let expected = if probe.as_object().unwrap().keys().next().unwrap() == "z" {
            ordered
        } else {
            sorted
        };
        assert_eq!(serde_json::to_vec(&value).unwrap(), expected.as_bytes());
    }

    #[test]
    fn content_chunk_bytes() {
        let value = chunk(header(), 0, json!({"content": "hello"}), Value::Null);
        assert_chunk_bytes(
            value,
            r#"{"choices":[{"delta":{"content":"hello"},"finish_reason":null,"index":0}],"created":123,"id":"chatcmpl-1","model":"model","object":"chat.completion.chunk","usage":null}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"model","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}],"usage":null}"#,
        );
    }

    #[test]
    fn role_chunk_bytes() {
        let value = chunk(header(), 0, json!({"role": "assistant"}), Value::Null);
        assert_chunk_bytes(
            value,
            r#"{"choices":[{"delta":{"role":"assistant"},"finish_reason":null,"index":0}],"created":123,"id":"chatcmpl-1","model":"model","object":"chat.completion.chunk","usage":null}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"model","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}],"usage":null}"#,
        );
    }

    #[test]
    fn terminal_chunk_bytes() {
        let mut value = chunk(header(), 0, json!({}), json!("stop"));
        value["leone_telemetry"] = json!({"tokens": 1});
        value["leone_receipt"] = json!({"schema_version": 1});
        assert_chunk_bytes(
            value,
            r#"{"choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":123,"id":"chatcmpl-1","leone_receipt":{"schema_version":1},"leone_telemetry":{"tokens":1},"model":"model","object":"chat.completion.chunk","usage":null}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null,"leone_telemetry":{"tokens":1},"leone_receipt":{"schema_version":1}}"#,
        );
    }

    #[test]
    fn tool_call_chunk_bytes() {
        let value = chunk(
            header(),
            0,
            json!({"tool_calls": [{
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{\"city\":\"Oslo\"}"}
            }]}),
            Value::Null,
        );
        assert_chunk_bytes(
            value,
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{\"city\":\"Oslo\"}","name":"lookup"},"id":"call_1","index":0,"type":"function"}]},"finish_reason":null,"index":0}],"created":123,"id":"chatcmpl-1","model":"model","object":"chat.completion.chunk","usage":null}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"model","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Oslo\"}"}}]},"finish_reason":null}],"usage":null}"#,
        );
    }
}
