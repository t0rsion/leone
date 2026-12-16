use super::*;

#[cfg(test)]
pub(super) fn validate_chat_request(
    request: &ChatRequest,
    model_id: &str,
) -> Result<(), io::Error> {
    validate_chat_request_with_registry_id(request, model_id, None)
}

pub(super) fn validate_chat_request_with_registry_id(
    request: &ChatRequest,
    model_id: &str,
    registry_model_id: Option<&str>,
) -> Result<(), io::Error> {
    validate_chat_identity(request, model_id, registry_model_id)?;
    validate_chat_messages(request)?;
    validate_ignore_eos(request)?;
    validate_chat_tools(request)?;
    validate_chat_sampling(request)?;
    validate_stream_options(request)?;
    sampler(request)?;
    penalties(request)?;
    validate_chat_stop(request)?;
    Ok(())
}

fn validate_chat_messages(request: &ChatRequest) -> Result<(), io::Error> {
    validate_messages(&request.messages)?;
    if request.add_generation_prompt == Some(false)
        && request
            .messages
            .last()
            .is_some_and(|message| message.role == "assistant")
    {
        return Err(invalid_data(
            "add_generation_prompt=false requires a final non-assistant message; use the default for assistant continuation",
        ));
    }
    Ok(())
}

fn validate_ignore_eos(request: &ChatRequest) -> Result<(), io::Error> {
    if !request.ignore_eos {
        return Ok(());
    }
    let constrained_response = request
        .response_format
        .as_ref()
        .and_then(|format| format.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "json_object" | "json_schema"));
    let forced_tool = request
        .tool_choice
        .as_ref()
        .is_some_and(tool_choice_needs_function);
    if constrained_response || forced_tool {
        return Err(invalid_data(
            "ignore_eos is not supported with constrained output",
        ));
    }
    Ok(())
}

fn validate_chat_stop(request: &ChatRequest) -> Result<(), io::Error> {
    let stop_sequences = request_stop_sequences(request)?;
    if request.tools.is_some() && !stop_sequences.is_empty() {
        return Err(invalid_data("stop cannot be combined with tools"));
    }
    Ok(())
}

pub(super) fn effective_tool_mode(request: &ChatRequest) -> bool {
    request.tools.as_deref().is_some_and(|tools| {
        !tools.is_empty() && request.tool_choice.as_ref().and_then(Value::as_str) != Some("none")
    })
}

fn validate_messages(messages: &[Message]) -> Result<(), io::Error> {
    let mut pending_calls = BTreeMap::new();
    let mut seen_call_ids = std::collections::BTreeSet::new();
    for message in messages {
        let role = validated_message_role(&message.role)?;
        if role == "tool" {
            validate_tool_message_order(message, &mut pending_calls)?;
        } else {
            if !pending_calls.is_empty() {
                return Err(invalid_data(
                    "assistant tool calls require matching tool messages before the next message",
                ));
            }
            validate_message(message)?;
            if role == "assistant" {
                register_assistant_tool_calls(message, &mut pending_calls, &mut seen_call_ids)?;
            }
        }
    }
    if !pending_calls.is_empty() {
        return Err(invalid_data(
            "assistant tool calls require matching tool messages",
        ));
    }
    Ok(())
}

fn register_assistant_tool_calls(
    message: &Message,
    pending_calls: &mut BTreeMap<String, String>,
    seen_call_ids: &mut std::collections::BTreeSet<String>,
) -> Result<(), io::Error> {
    let Some(calls) = message.tool_calls.as_ref() else {
        return Ok(());
    };
    for call in calls {
        if !seen_call_ids.insert(call.id.clone()) {
            return Err(invalid_data("assistant tool call ids must be unique"));
        }
        pending_calls.insert(call.id.clone(), call.function.name.clone());
    }
    Ok(())
}

fn validate_tool_message_order(
    message: &Message,
    pending_calls: &mut BTreeMap<String, String>,
) -> Result<(), io::Error> {
    validate_message(message)?;
    let id = message
        .tool_call_id
        .as_deref()
        .ok_or_else(|| invalid_data("a tool message requires tool_call_id"))?;
    let Some(expected_name) = pending_calls.remove(id) else {
        return Err(invalid_data(
            "tool message tool_call_id has no matching call",
        ));
    };
    if message
        .name
        .as_deref()
        .is_some_and(|name| name != expected_name)
    {
        return Err(invalid_data("tool message name does not match tool call"));
    }
    Ok(())
}

fn validate_message_response_fields(message: &Message) -> Result<(), io::Error> {
    for (field, value) in [
        ("refusal", message.refusal.as_ref()),
        ("annotations", message.annotations.as_ref()),
        ("audio", message.audio.as_ref()),
        ("function_call", message.function_call.as_ref()),
    ] {
        if value.is_some_and(|value| !value.is_null()) {
            return Err(invalid_data(format!(
                "message.{field} is response-only and must be null"
            )));
        }
    }
    Ok(())
}

fn validate_message(message: &Message) -> Result<(), io::Error> {
    let role = validated_message_role(&message.role)?;
    validate_message_response_fields(message)?;
    validate_message_fields(message, role)?;
    match role {
        "assistant" => validate_assistant_message(message),
        "tool" => validate_tool_message(message),
        _ => Ok(()),
    }
}

fn validated_message_role(role: &str) -> Result<&'static str, io::Error> {
    match role {
        "system" | "developer" => Ok("system"),
        "user" => Ok("user"),
        "assistant" => Ok("assistant"),
        "tool" => Ok("tool"),
        _ => Err(invalid_data("message role is not supported")),
    }
}

fn validate_message_fields(message: &Message, role: &str) -> Result<(), io::Error> {
    if message.name.is_some() && role != "tool" {
        return Err(invalid_data(
            "message name is supported only for tool messages",
        ));
    }
    if message.tool_calls.is_some() && role != "assistant" {
        return Err(invalid_data(
            "tool_calls are supported only for assistant messages",
        ));
    }
    if message.tool_call_id.is_some() && role != "tool" {
        return Err(invalid_data(
            "tool_call_id is supported only for tool messages",
        ));
    }
    Ok(())
}

fn validate_assistant_message(message: &Message) -> Result<(), io::Error> {
    let Some(calls) = &message.tool_calls else {
        return if message.content.is_null() {
            Err(invalid_data(
                "assistant content is required without tool_calls",
            ))
        } else {
            Ok(())
        };
    };
    if calls.is_empty() {
        return Err(invalid_data("assistant tool_calls must not be empty"));
    }
    for call in calls {
        validate_request_tool_call(call)?;
    }
    Ok(())
}

fn validate_tool_message(message: &Message) -> Result<(), io::Error> {
    if message.tool_call_id.as_deref().is_none_or(str::is_empty) {
        return Err(invalid_data("a tool message requires tool_call_id"));
    }
    Ok(())
}

fn validate_request_tool_call(call: &RequestToolCall) -> Result<(), io::Error> {
    if call.id.is_empty() {
        return Err(invalid_data("assistant tool calls require id"));
    }
    if call.kind != "function" {
        return Err(invalid_data("assistant tool calls must be functions"));
    }
    validate_function_name(&call.function.name)?;
    parse_request_tool_arguments(&call.function.arguments)
        .map(|_| ())
        .map_err(|error| invalid_data(error.to_string()))
}

fn validate_function_name(name: &str) -> Result<(), io::Error> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(invalid_data(
            "tool function names must use 1 to 64 ASCII letters, digits, underscores, or hyphens",
        ));
    }
    Ok(())
}

fn validate_stream_options(request: &ChatRequest) -> Result<(), io::Error> {
    if let Some(options) = &request.stream_options {
        if !request.stream {
            return Err(invalid_data("stream_options requires stream=true"));
        }
        let _ = options.include_usage;
    }
    Ok(())
}

fn validate_chat_identity(
    request: &ChatRequest,
    model_id: &str,
    registry_model_id: Option<&str>,
) -> Result<(), io::Error> {
    if request.model != model_id
        && request.model != "leone"
        && registry_model_id != Some(request.model.as_str())
    {
        return Err(invalid_data(format!(
            "model {:?} is not served; use {model_id:?}",
            request.model
        )));
    }
    if request.messages.is_empty() {
        return Err(invalid_data("messages must not be empty"));
    }
    Ok(())
}

fn validate_chat_tools(request: &ChatRequest) -> Result<(), io::Error> {
    validate_tools(request)?;
    let response_constraint = response_constraint(request.response_format.as_ref())?;
    if response_constraint == Some(OutputConstraint::JsonObject) && effective_tool_mode(request) {
        return Err(invalid_data(
            "response_format json_object cannot be combined with function tools",
        ));
    }
    if request.logprobs.unwrap_or(false) || request.top_logprobs.is_some() {
        return Err(invalid_data("logprobs are not in the stable subset"));
    }
    Ok(())
}

pub(super) fn validate_chat_sampling(request: &ChatRequest) -> Result<(), io::Error> {
    if request.max_tokens.is_some() && request.max_completion_tokens.is_some() {
        return Err(invalid_data(
            "set max_tokens or max_completion_tokens, not both",
        ));
    }
    if request.mirostat_tau.is_some() != request.mirostat_eta.is_some() {
        return Err(invalid_data(
            "mirostat_tau and mirostat_eta must be set together",
        ));
    }
    if request.mirostat_tau.is_some() && request.draft_tokens.is_some() {
        return Err(invalid_data(
            "Mirostat cannot be combined with draft_tokens",
        ));
    }
    if request.mirostat_tau.is_some() && request.adaptive_speculation == Some(true) {
        return Err(invalid_data(
            "Mirostat cannot be combined with adaptive_speculation",
        ));
    }
    Ok(())
}

fn validate_tools(request: &ChatRequest) -> Result<(), io::Error> {
    let Some(tools) = request.tools.as_deref() else {
        if request.tool_choice.is_some() {
            return Err(invalid_data("tool_choice requires tools"));
        }
        return Ok(());
    };
    let names = validate_tool_definitions(tools)?;
    validate_tool_choice(request.tool_choice.as_ref(), &names)
}

fn validate_tool_definitions(
    tools: &[ToolDefinition],
) -> Result<std::collections::BTreeSet<&str>, io::Error> {
    let mut names = std::collections::BTreeSet::new();
    for tool in tools {
        if tool.kind != "function" {
            return Err(invalid_data("every tool type must be function"));
        }
        validate_function_name(&tool.function.name)?;
        if !names.insert(tool.function.name.as_str()) {
            return Err(invalid_data(
                "tool function names must be nonempty and unique",
            ));
        }
        if tool
            .function
            .parameters
            .as_ref()
            .is_some_and(|value| !value.is_object())
        {
            return Err(invalid_data(
                "tool function parameters must be one JSON object",
            ));
        }
        if tool.function.strict == Some(true) {
            return Err(invalid_data(
                "tool function strict=true is unsupported by the stable subset",
            ));
        }
    }
    Ok(names)
}

fn validate_tool_choice(
    choice: Option<&Value>,
    names: &std::collections::BTreeSet<&str>,
) -> Result<(), io::Error> {
    let Some(choice) = choice else {
        return Ok(());
    };
    match choice {
        Value::String(value) => validate_tool_choice_string(value)?,
        Value::Object(object) => validate_named_tool_choice(object, names)?,
        _ => return Err(invalid_data("tool_choice is invalid")),
    }
    if names.is_empty() && tool_choice_needs_function(choice) {
        return Err(invalid_data(
            "tool_choice requires at least one function tool",
        ));
    }
    Ok(())
}

fn validate_tool_choice_string(value: &str) -> Result<(), io::Error> {
    if matches!(value, "auto" | "none" | "required") {
        Ok(())
    } else {
        Err(invalid_data("tool_choice is invalid"))
    }
}

fn validate_named_tool_choice(
    object: &serde_json::Map<String, Value>,
    names: &std::collections::BTreeSet<&str>,
) -> Result<(), io::Error> {
    reject_unknown_keys(object, &["type", "function"], "tool_choice")?;
    let function = object
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid_data("named tool_choice requires function.name"))?;
    reject_unknown_keys(function, &["name"], "tool_choice.function")?;
    let name = object
        .get("function")
        .and_then(Value::as_object)
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_data("named tool_choice requires function.name"))?;
    if object.get("type").and_then(Value::as_str) != Some("function") || !names.contains(name) {
        return Err(invalid_data(
            "named tool_choice does not match a function tool",
        ));
    }
    Ok(())
}

fn reject_unknown_keys(
    object: &serde_json::Map<String, Value>,
    allowed: &[&str],
    field: &str,
) -> Result<(), io::Error> {
    if object.keys().any(|key| !allowed.contains(&key.as_str())) {
        return Err(invalid_data(format!("{field} contains an unknown field")));
    }
    Ok(())
}

pub(super) fn tool_choice_needs_function(choice: &Value) -> bool {
    matches!(choice, Value::String(value) if value == "required")
        || matches!(choice, Value::Object(_))
}

pub(super) fn response_constraint(
    value: Option<&Value>,
) -> Result<Option<OutputConstraint>, io::Error> {
    let Some(value) = value else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or_else(|| invalid_data("response_format must be one object"))?;
    reject_unknown_keys(object, &["type"], "response_format")?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_data("response_format.type must be one string"))?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(OutputConstraint::JsonObject)),
        _ => Err(invalid_data(format!(
            "response_format.type {kind:?} is not supported; use text or json_object"
        ))),
    }
}

pub(super) fn sampler(request: &ChatRequest) -> Result<Sampler, io::Error> {
    let temperature = request.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(invalid_data("temperature must be finite and in [0, 2]"));
    }
    let mut sampler = Sampler {
        temperature: if temperature == 0.0 {
            Temperature::Greedy
        } else {
            Temperature::Scaled(temperature)
        },
        truncations: Vec::new(),
    };
    if let Some(value) = request.top_k {
        let count =
            NonZeroUsize::new(value).ok_or_else(|| invalid_data("top_k must be nonzero"))?;
        sampler.truncations.push(Truncation::TopK(count));
    }
    append_probability_truncations(&mut sampler, request);
    sampler
        .validate()
        .map_err(|error| invalid_data(error.to_string()))?;
    Ok(sampler)
}

fn append_probability_truncations(sampler: &mut Sampler, request: &ChatRequest) {
    let stages = [
        request.top_p.map(Truncation::TopP),
        request.min_p.map(Truncation::MinP),
        request.top_a.map(Truncation::TopA),
        request.tfs_z.map(Truncation::TailFree),
        request.typical_p.map(Truncation::Typical),
    ];
    sampler.truncations.extend(stages.into_iter().flatten());
}

pub(super) fn penalties(request: &ChatRequest) -> Result<Penalties, io::Error> {
    let presence = request.presence_penalty.unwrap_or(0.0);
    let frequency = request.frequency_penalty.unwrap_or(0.0);
    let repetition = request.repetition_penalty.unwrap_or(1.0);
    validate_openai_penalty(presence, "presence_penalty")?;
    validate_openai_penalty(frequency, "frequency_penalty")?;
    if !repetition.is_finite() || repetition <= 0.0 {
        return Err(invalid_data(
            "repetition_penalty must be finite and greater than zero",
        ));
    }
    let mut penalties = Penalties::none();
    penalties.presence = presence;
    penalties.frequency = frequency;
    penalties.repetition = repetition;
    penalties.window = PenaltyWindow::from_optional(request.repetition_window);
    Ok(penalties)
}

fn validate_openai_penalty(value: f64, name: &str) -> Result<(), io::Error> {
    if !value.is_finite() || !(-2.0..=2.0).contains(&value) {
        return Err(invalid_data(format!(
            "{name} must be finite and in [-2, 2]"
        )));
    }
    Ok(())
}

pub(super) fn mirostat(request: &ChatRequest) -> Result<Option<MirostatConfig>, io::Error> {
    request
        .mirostat_tau
        .zip(request.mirostat_eta)
        .map(|(target, learning)| {
            MirostatConfig::new(target, learning).map_err(|error| invalid_data(error.to_string()))
        })
        .transpose()
}

pub(super) fn speculation(request: &ChatRequest) -> Result<Speculation, io::Error> {
    if request.draft_tokens.is_some() && request.adaptive_speculation == Some(true) {
        return Err(invalid_data(
            "draft_tokens and adaptive_speculation cannot be combined",
        ));
    }
    if request.mirostat_tau.is_some() {
        return Ok(Speculation::Disabled);
    }
    let Some(width) = request.draft_tokens else {
        if request.adaptive_speculation != Some(true) {
            return Ok(Speculation::Disabled);
        }
        return Ok(Speculation::Adaptive(AdaptiveDrafter::new(
            AdaptiveDrafterConfig::default(),
        )));
    };
    let proposal = NonZeroUsize::new(width)
        .filter(|value| value.get() <= 7)
        .ok_or_else(|| invalid_data("draft_tokens must be in [1, 7]"))?;
    Ok(Speculation::Suffix(
        SuffixDrafter::new(
            NonZeroUsize::new(16).expect("sixteen is nonzero"),
            NonZeroUsize::new(4).expect("four is nonzero"),
            proposal,
        )
        .map_err(|error| invalid_data(error.to_string()))?,
    ))
}

pub(super) fn request_stop_sequences(request: &ChatRequest) -> Result<Vec<Vec<u8>>, io::Error> {
    let Some(value) = request.stop.as_ref() else {
        return Ok(Vec::new());
    };
    let values = stop_values(value)?;
    if values.iter().any(String::is_empty) {
        return Err(invalid_data("stop sequences must not be empty"));
    }
    Ok(values.into_iter().map(String::into_bytes).collect())
}

pub(super) const MAX_STOP_BYTES: usize = 4096;

fn stop_values(value: &Value) -> Result<Vec<String>, io::Error> {
    let values = parse_stop_values(value)?;
    validate_stop_bytes(&values)?;
    Ok(values)
}

fn parse_stop_values(value: &Value) -> Result<Vec<String>, io::Error> {
    match value {
        Value::String(sequence) => Ok(vec![sequence.clone()]),
        Value::Array(values) => {
            if values.len() > 4 {
                return Err(invalid_data("stop supports at most four sequences"));
            }
            Ok(values
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| invalid_data("stop array entries must be strings"))
                })
                .collect::<Result<Vec<_>, _>>()?)
        }
        _ => Err(invalid_data(
            "stop must be one string or an array of strings",
        )),
    }
}

fn validate_stop_bytes(values: &[String]) -> Result<(), io::Error> {
    values
        .iter()
        .try_fold(0_usize, |total, value| {
            if value.is_empty() {
                return Err(invalid_data("stop sequences must be nonempty"));
            }
            total
                .checked_add(value.len())
                .filter(|total| *total <= MAX_STOP_BYTES)
                .ok_or_else(|| invalid_data("stop sequences exceed 4096 bytes"))
        })
        .map(|_| ())
}
