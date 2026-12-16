use super::{
    generated_tool_call, message_text, official_tools, parse_request_tool_arguments,
    spaced_json_value, validate_generated_tool_name, ChatRequest, GeneratedToolCall, Message,
    RequestToolCall, ToolDefinition,
};
use crate::qwen35_template::{Qwen35Profile, ReasoningEffort};
use leone::{ModelConfig, RuntimeError, Tokenizer};
use serde_json::{Map, Value};
use std::io;

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";
const RESPONSE_START: &str = "<tool_response>";
const RESPONSE_END: &str = "</tool_response>";
const TEMPLATE_MARKERS: [&str; 8] = [
    IM_START,
    IM_END,
    THINK_START,
    THINK_END,
    TOOL_START,
    TOOL_END,
    RESPONSE_START,
    RESPONSE_END,
];

const TOOL_INSTRUCTION: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOL_INSTRUCTION_END: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

struct PromptBuilder<'a> {
    tokenizer: &'a Tokenizer,
    tokens: Vec<u32>,
    pending: String,
}

impl<'a> PromptBuilder<'a> {
    fn new(tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            pending: String::new(),
        }
    }

    fn text(&mut self, text: &str) {
        self.pending.push_str(text);
    }

    fn special(&mut self, marker: &str) -> Result<(), RuntimeError> {
        self.flush()?;
        self.tokens.push(self.tokenizer.token_id(marker)?);
        Ok(())
    }

    fn static_template(&mut self, text: &str) -> Result<(), RuntimeError> {
        let mut remaining = text;
        while !remaining.is_empty() {
            let next = TEMPLATE_MARKERS
                .iter()
                .filter_map(|marker| remaining.find(marker).map(|offset| (offset, *marker)))
                .min_by_key(|(offset, marker)| (*offset, marker.len()));
            let Some((offset, marker)) = next else {
                self.text(remaining);
                break;
            };
            self.text(&remaining[..offset]);
            self.special(marker)?;
            remaining = &remaining[offset + marker.len()..];
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), RuntimeError> {
        if !self.pending.is_empty() {
            self.tokens
                .extend(self.tokenizer.encode_piece(&self.pending)?);
            self.pending.clear();
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<u32>, RuntimeError> {
        self.flush()?;
        Ok(self.tokens)
    }
}

pub(super) fn prompt_tokens(
    tokenizer: &Tokenizer,
    config: &ModelConfig,
    request: &ChatRequest,
) -> Result<Vec<u32>, RuntimeError> {
    let profile = Qwen35Profile::from_config(config).map_err(RuntimeError::token_callback)?;
    validate_profile_options(profile, request)?;
    let thinking = request.enable_thinking.unwrap_or(true);
    let effort = reasoning_effort(profile, thinking, request.reasoning_effort.as_deref())?;
    let tools = official_tools(request.tools.as_deref(), request.tool_choice.as_ref());
    let last_query = last_query_index(&request.messages)?;
    let mut builder = PromptBuilder::new(tokenizer);
    append_system(
        &mut builder,
        profile,
        thinking,
        effort,
        tools,
        &request.messages,
    )?;
    append_messages(
        &mut builder,
        profile,
        request.preserve_thinking.unwrap_or(true),
        last_query,
        &request.messages,
    )?;
    if request.add_generation_prompt.unwrap_or(true) {
        append_suffix(&mut builder, thinking)?;
    }
    builder.finish()
}

fn validate_profile_options(
    profile: Qwen35Profile,
    request: &ChatRequest,
) -> Result<(), RuntimeError> {
    if profile == Qwen35Profile::NineB && request.preserve_thinking.is_some() {
        return Err(RuntimeError::token_callback(
            "preserve_thinking requires Qwen3.8-27B",
        ));
    }
    if request
        .messages
        .iter()
        .any(|message| message.reasoning_content.is_some() && message.role != "assistant")
    {
        return Err(RuntimeError::token_callback(
            "reasoning_content requires an assistant message",
        ));
    }
    Ok(())
}

fn reasoning_effort(
    profile: Qwen35Profile,
    thinking: bool,
    value: Option<&str>,
) -> Result<ReasoningEffort, RuntimeError> {
    if value.is_some() && profile != Qwen35Profile::TwentySevenB {
        return Err(RuntimeError::token_callback(
            "reasoning_effort requires Qwen3.8-27B",
        ));
    }
    if value.is_some() && !thinking {
        return Err(RuntimeError::token_callback(
            "reasoning_effort requires enable_thinking=true",
        ));
    }
    value
        .map(ReasoningEffort::parse)
        .transpose()
        .map_err(RuntimeError::token_callback)
        .map(|effort| effort.unwrap_or(ReasoningEffort::XHigh))
}

fn content(message: &Message) -> Result<String, RuntimeError> {
    if message.content.is_null() {
        return Ok(String::new());
    }
    message_text(&message.content)
}

fn last_query_index(messages: &[Message]) -> Result<usize, RuntimeError> {
    messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, message)| {
            if message.role != "user" {
                return None;
            }
            match content(message) {
                Ok(text) if !tool_response_wrapper(text.trim()) => Some(Ok(index)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            }
        })
        .unwrap_or_else(|| {
            Err(RuntimeError::token_callback(
                "Qwen3.5 chat requires a user query",
            ))
        })
}

fn tool_response_wrapper(content: &str) -> bool {
    content.starts_with(RESPONSE_START) && content.ends_with(RESPONSE_END)
}

fn append_system(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    thinking: bool,
    effort: ReasoningEffort,
    tools: Option<&[ToolDefinition]>,
    messages: &[Message],
) -> Result<(), RuntimeError> {
    let system = messages.first().filter(|message| is_system(message));
    let system_text = system.map(content).transpose()?.unwrap_or_default();
    let system_text = system_text.trim();
    let instruction = thinking
        .then(|| profile.reasoning_instruction(effort))
        .flatten();
    match tools {
        Some(tools) => append_tool_system(builder, instruction, system_text, tools),
        None => append_plain_system(builder, profile, system.is_some(), instruction, system_text),
    }
}

fn append_plain_system(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    provided: bool,
    instruction: Option<&str>,
    system_text: &str,
) -> Result<(), RuntimeError> {
    if !provided && instruction.is_none() {
        return Ok(());
    }
    if profile == Qwen35Profile::TwentySevenB && system_text.is_empty() && instruction.is_none() {
        return Ok(());
    }
    builder.special(IM_START)?;
    builder.text("system\n");
    if let Some(instruction) = instruction {
        builder.text(instruction);
        if !system_text.is_empty() {
            builder.text("\n\n");
        }
    }
    builder.text(system_text);
    builder.special(IM_END)?;
    builder.text("\n");
    Ok(())
}

fn append_tool_system(
    builder: &mut PromptBuilder<'_>,
    instruction: Option<&str>,
    system: &str,
    tools: &[ToolDefinition],
) -> Result<(), RuntimeError> {
    builder.special(IM_START)?;
    builder.text("system\n");
    if let Some(instruction) = instruction {
        builder.text(instruction);
        builder.text("\n\n");
    }
    builder.static_template(TOOL_INSTRUCTION)?;
    append_tool_definitions(builder, tools)?;
    builder.static_template(TOOL_INSTRUCTION_END)?;
    if !system.is_empty() {
        builder.text("\n\n");
        builder.text(system);
    }
    builder.special(IM_END)?;
    builder.text("\n");
    Ok(())
}

fn append_tool_definitions(
    builder: &mut PromptBuilder<'_>,
    tools: &[ToolDefinition],
) -> Result<(), RuntimeError> {
    for tool in tools {
        let value = serde_json::to_value(tool)
            .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
        builder.text("\n");
        builder.text(&spaced_json_value(&value)?);
    }
    Ok(())
}

fn is_system(message: &Message) -> bool {
    matches!(message.role.as_str(), "system" | "developer")
}

fn append_messages(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    preserve_thinking: bool,
    last_query: usize,
    messages: &[Message],
) -> Result<(), RuntimeError> {
    let mut index = usize::from(messages.first().is_some_and(is_system));
    while index < messages.len() {
        let message = &messages[index];
        match message.role.as_str() {
            "user" => append_user(builder, message)?,
            "assistant" => append_assistant(
                builder,
                profile,
                preserve_thinking,
                index > last_query,
                message,
            )?,
            "tool" => {
                index = append_tool_group(builder, messages, index)?;
                continue;
            }
            _ => {
                return Err(RuntimeError::token_callback(
                    "Qwen3.5 system message must be first",
                ))
            }
        }
        index += 1;
    }
    Ok(())
}

fn append_user(builder: &mut PromptBuilder<'_>, message: &Message) -> Result<(), RuntimeError> {
    builder.special(IM_START)?;
    builder.text("user\n");
    builder.text(content(message)?.trim());
    builder.special(IM_END)?;
    builder.text("\n");
    Ok(())
}

fn assistant_content(
    profile: Qwen35Profile,
    message: &Message,
) -> Result<(String, String), RuntimeError> {
    let mut rendered = content(message)?.trim().to_owned();
    let mut reasoning = message.reasoning_content.clone().unwrap_or_default();
    if profile == Qwen35Profile::NineB && message.reasoning_content.is_none() {
        if let Some((before, _)) = rendered.split_once(THINK_END) {
            reasoning = before
                .trim_end_matches('\n')
                .rsplit_once(THINK_START)
                .map_or(before, |(_, after)| after)
                .trim_start_matches('\n')
                .to_owned();
            rendered = rendered
                .rsplit_once(THINK_END)
                .unwrap()
                .1
                .trim_start_matches('\n')
                .to_owned();
        }
    }
    Ok((rendered, reasoning.trim().to_owned()))
}

fn append_assistant(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    preserve_thinking: bool,
    after_query: bool,
    message: &Message,
) -> Result<(), RuntimeError> {
    let (content, reasoning) = assistant_content(profile, message)?;
    builder.special(IM_START)?;
    builder.text("assistant\n");
    if after_query || (profile == Qwen35Profile::TwentySevenB && preserve_thinking) {
        builder.special(THINK_START)?;
        builder.text("\n");
        builder.text(&reasoning);
        builder.text("\n");
        builder.special(THINK_END)?;
        builder.text("\n\n");
    }
    builder.text(&content);
    append_assistant_tool_calls(builder, profile, &content, message.tool_calls.as_deref())?;
    builder.special(IM_END)?;
    builder.text("\n");
    Ok(())
}

fn append_assistant_tool_calls(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    content: &str,
    calls: Option<&[RequestToolCall]>,
) -> Result<(), RuntimeError> {
    let Some(calls) = calls else {
        return Ok(());
    };
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            builder.text("\n");
        } else if !content.is_empty() {
            builder.text("\n\n");
        }
        append_tool_call(builder, profile, call)?;
    }
    Ok(())
}

fn append_tool_call(
    builder: &mut PromptBuilder<'_>,
    profile: Qwen35Profile,
    call: &RequestToolCall,
) -> Result<(), RuntimeError> {
    builder.special(TOOL_START)?;
    builder.text("\n<function=");
    builder.text(&call.function.name);
    builder.text(">\n");
    let arguments = parse_request_tool_arguments(&call.function.arguments)?;
    for (name, value) in arguments.as_object().unwrap() {
        validate_parameter_name(name)?;
        builder.text("<parameter=");
        builder.text(name);
        builder.text(">\n");
        builder.text(&argument_value(profile, value)?);
        builder.text("\n</parameter>\n");
    }
    builder.text("</function>\n");
    builder.special(TOOL_END)?;
    Ok(())
}

fn validate_parameter_name(name: &str) -> Result<(), RuntimeError> {
    if name.is_empty()
        || name
            .bytes()
            .any(|byte| matches!(byte, b'>' | b'<' | b'\n' | b'\r'))
    {
        return Err(RuntimeError::token_callback(
            "tool parameter name is invalid for Qwen3.5 XML",
        ));
    }
    Ok(())
}

fn argument_value(profile: Qwen35Profile, value: &Value) -> Result<String, RuntimeError> {
    match value {
        Value::String(text) => Ok(text.clone()),
        Value::Object(_) | Value::Array(_) => spaced_json_value(value),
        Value::Bool(value) if profile == Qwen35Profile::NineB => {
            Ok(if *value { "True" } else { "False" }.to_owned())
        }
        Value::Null if profile == Qwen35Profile::NineB => Ok("None".to_owned()),
        _ => Ok(value.to_string()),
    }
}

fn append_tool_group(
    builder: &mut PromptBuilder<'_>,
    messages: &[Message],
    mut index: usize,
) -> Result<usize, RuntimeError> {
    builder.special(IM_START)?;
    builder.text("user");
    while index < messages.len() && messages[index].role == "tool" {
        builder.text("\n");
        builder.special(RESPONSE_START)?;
        builder.text("\n");
        builder.text(content(&messages[index])?.trim());
        builder.text("\n");
        builder.special(RESPONSE_END)?;
        index += 1;
    }
    builder.special(IM_END)?;
    builder.text("\n");
    Ok(index)
}

fn append_suffix(builder: &mut PromptBuilder<'_>, thinking: bool) -> Result<(), RuntimeError> {
    builder.special(IM_START)?;
    builder.text("assistant\n");
    builder.special(THINK_START)?;
    if thinking {
        builder.text("\n");
    } else {
        builder.text("\n\n");
        builder.special(THINK_END)?;
        builder.text("\n\n");
    }
    Ok(())
}

pub(super) fn parse_generated_tool_calls(
    content: &str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<Option<Vec<GeneratedToolCall>>, io::Error> {
    let Some(start) = content.find(TOOL_START) else {
        return Ok(None);
    };
    let mut remaining = &content[start..];
    let mut calls = Vec::new();
    while !remaining.is_empty() {
        let (call, rest) = parse_xml_call(remaining, offered, choice)?;
        calls.push(call);
        remaining = rest.trim();
    }
    Ok(Some(calls))
}

fn parse_xml_call<'a>(
    source: &'a str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<(GeneratedToolCall, &'a str), io::Error> {
    let body = source
        .strip_prefix("<tool_call>\n<function=")
        .ok_or_else(|| invalid_xml("tool call must start with <tool_call> and <function>"))?;
    let (name, body) = body
        .split_once(">\n")
        .ok_or_else(|| invalid_xml("tool function name is incomplete"))?;
    validate_generated_tool_name(name, offered, choice)?;
    let (arguments, body) = parse_xml_parameters(body, name, offered)?;
    let rest = body
        .strip_prefix("</function>\n</tool_call>")
        .ok_or_else(|| invalid_xml("tool call closing tags are invalid"))?;
    Ok((
        generated_tool_call(name.to_owned(), Value::Object(arguments))?,
        rest,
    ))
}

fn parse_xml_parameters<'a>(
    mut body: &'a str,
    name: &str,
    offered: Option<&[ToolDefinition]>,
) -> Result<(Map<String, Value>, &'a str), io::Error> {
    let mut arguments = Map::new();
    while let Some(rest) = body.strip_prefix("<parameter=") {
        let (key, rest) = rest
            .split_once(">\n")
            .ok_or_else(|| invalid_xml("tool parameter name is incomplete"))?;
        validate_xml_parameter_name(key)?;
        let (raw, rest) = rest
            .split_once("\n</parameter>\n")
            .ok_or_else(|| invalid_xml("tool parameter closing tag is missing"))?;
        let value = parse_xml_value(raw, parameter_type(offered, name, key))?;
        if arguments.insert(key.to_owned(), value).is_some() {
            return Err(invalid_xml("tool parameter names must be unique"));
        }
        body = rest;
    }
    Ok((arguments, body))
}

fn parameter_type<'a>(
    offered: Option<&'a [ToolDefinition]>,
    name: &str,
    key: &str,
) -> Option<&'a str> {
    offered?
        .iter()
        .find(|tool| tool.function.name == name)?
        .function
        .parameters
        .as_ref()?
        .get("properties")?
        .get(key)?
        .get("type")?
        .as_str()
}

fn parse_xml_value(raw: &str, kind: Option<&str>) -> Result<Value, io::Error> {
    if kind == Some("string") {
        return Ok(Value::String(raw.to_owned()));
    }
    if let Some(value) = python_scalar(raw, kind) {
        return Ok(value);
    }
    let parsed = serde_json::from_str::<Value>(raw);
    let value = match parsed {
        Ok(value) => value,
        Err(_) if kind.is_none() => return Ok(Value::String(raw.to_owned())),
        Err(_) => return Err(invalid_xml("tool parameter does not match its JSON type")),
    };
    if !matches_parameter_type(&value, kind) {
        return Err(invalid_xml("tool parameter does not match its JSON type"));
    }
    Ok(value)
}

fn python_scalar(raw: &str, kind: Option<&str>) -> Option<Value> {
    match (kind, raw) {
        (Some("boolean"), "True") => Some(Value::Bool(true)),
        (Some("boolean"), "False") => Some(Value::Bool(false)),
        (Some("null"), "None") => Some(Value::Null),
        _ => None,
    }
}

fn matches_parameter_type(value: &Value, kind: Option<&str>) -> bool {
    match kind {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        Some("null") => value.is_null(),
        None => true,
        _ => false,
    }
}

fn validate_xml_parameter_name(name: &str) -> Result<(), io::Error> {
    if name.is_empty()
        || name
            .bytes()
            .any(|byte| matches!(byte, b'>' | b'<' | b'\n' | b'\r'))
    {
        return Err(invalid_xml("tool parameter name is invalid"));
    }
    Ok(())
}

fn invalid_xml(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
#[path = "qwen35_chat_tests.rs"]
mod tests;
