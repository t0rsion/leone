use super::*;

pub(super) const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const LLAMA_BEGIN: &str = "<|begin_of_text|>";
const LLAMA_HEADER_END: &str = "<|end_header_id|>";
const LLAMA_EOT: &str = "<|eot_id|>";
const QWEN_TEMPLATE_MARKERS: [&str; 8] = [
    IM_START,
    IM_END,
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];
const LLAMA_TEMPLATE_MARKERS: [&str; 4] =
    [LLAMA_BEGIN, LLAMA_HEADER_START, LLAMA_HEADER_END, LLAMA_EOT];

#[derive(Clone, Copy)]
pub(super) struct ChatTemplateOptions {
    pub mode: ChatTemplateMode,
    pub add_generation_prompt: bool,
}

impl From<ChatTemplateMode> for ChatTemplateOptions {
    fn from(mode: ChatTemplateMode) -> Self {
        Self {
            mode,
            add_generation_prompt: true,
        }
    }
}

pub(super) fn chat_tokens(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    options: impl Into<ChatTemplateOptions>,
) -> Result<Vec<u32>, RuntimeError> {
    let options = options.into();
    if architecture == leone::ModelArchitecture::Qwen35 {
        return Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED));
    }
    if options.mode == ChatTemplateMode::Official {
        if architecture == leone::ModelArchitecture::Llama {
            validate_official_llama_tool_history(messages)?;
        }
        return chat_tokens_official(
            tokenizer,
            architecture,
            messages,
            tools,
            tool_choice,
            options,
        );
    }
    let mut tokens = Vec::new();
    append_chat_prefix(tokenizer, architecture, &mut tokens)?;
    let tool_prompt = tool_system_prompt(tools, tool_choice)?;
    append_chat_messages_with_tools(
        tokenizer,
        architecture,
        messages,
        tool_prompt.as_deref(),
        &mut tokens,
    )?;
    if options.add_generation_prompt {
        append_chat_suffix_if_needed(tokenizer, architecture, messages, &mut tokens)?;
    }
    Ok(tokens)
}

pub(super) fn validate_official_llama_tool_history(
    messages: &[Message],
) -> Result<(), RuntimeError> {
    if messages.iter().any(|message| {
        message.role == "assistant"
            && message
                .tool_calls
                .as_ref()
                .is_some_and(|calls| calls.len() != 1)
    }) {
        return Err(RuntimeError::token_callback(
            "official Llama templates support one tool call per assistant message",
        ));
    }
    Ok(())
}

fn chat_tokens_official(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    options: ChatTemplateOptions,
) -> Result<Vec<u32>, RuntimeError> {
    let rendered = match architecture {
        leone::ModelArchitecture::Qwen3 => {
            chat_tokens_official_qwen(tokenizer, messages, tools, tool_choice, options)
        }
        leone::ModelArchitecture::Llama => {
            chat_tokens_official_llama(tokenizer, messages, tools, tool_choice, options)
        }
        leone::ModelArchitecture::Qwen35 => {
            Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED))
        }
    }?;
    canonicalize_template_tokens(tokenizer, architecture, &rendered)
}

fn canonicalize_template_tokens(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    tokens: &[u32],
) -> Result<Vec<u32>, RuntimeError> {
    let markers = template_markers(architecture)?;
    let rendered = template_text_from_tokens(tokenizer, markers, tokens)?;
    encode_template_text(tokenizer, markers, &rendered)
}

fn template_markers(
    architecture: leone::ModelArchitecture,
) -> Result<&'static [&'static str], RuntimeError> {
    match architecture {
        leone::ModelArchitecture::Qwen3 => Ok(&QWEN_TEMPLATE_MARKERS),
        leone::ModelArchitecture::Llama => Ok(&LLAMA_TEMPLATE_MARKERS),
        leone::ModelArchitecture::Qwen35 => {
            Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED))
        }
    }
}

pub(super) fn template_text_from_tokens(
    tokenizer: &leone::Tokenizer,
    markers: &[&str],
    tokens: &[u32],
) -> Result<String, RuntimeError> {
    let mut rendered = Vec::new();
    let mut piece = Vec::new();
    for token in tokens {
        let marker = markers
            .iter()
            .find(|marker| tokenizer.token_id(marker).ok() == Some(*token));
        let bytes = match marker {
            Some(marker) => marker.as_bytes(),
            None => {
                tokenizer.token_bytes_into(*token, &mut piece)?;
                piece.as_slice()
            }
        };
        rendered
            .try_reserve(bytes.len())
            .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
        rendered.extend_from_slice(bytes);
    }
    String::from_utf8(rendered).map_err(|error| RuntimeError::token_callback(error.to_string()))
}

fn encode_template_text(
    tokenizer: &leone::Tokenizer,
    markers: &[&str],
    mut rendered: &str,
) -> Result<Vec<u32>, RuntimeError> {
    let mut tokens = Vec::new();
    while !rendered.is_empty() {
        let next = markers
            .iter()
            .filter_map(|marker| rendered.find(marker).map(|offset| (offset, *marker)))
            .min_by_key(|(offset, marker)| (*offset, marker.len()));
        let Some((offset, marker)) = next else {
            tokens.extend(tokenizer.encode_piece(rendered)?);
            break;
        };
        if offset > 0 {
            tokens.extend(tokenizer.encode_piece(&rendered[..offset])?);
        }
        tokens.push(tokenizer.token_id(marker)?);
        rendered = &rendered[offset + marker.len()..];
    }
    Ok(tokens)
}

pub(super) fn official_tools<'a>(
    tools: Option<&'a [ToolDefinition]>,
    tool_choice: Option<&Value>,
) -> Option<&'a [ToolDefinition]> {
    tools.filter(|tools| !tools.is_empty() && tool_choice.and_then(Value::as_str) != Some("none"))
}

fn chat_tokens_official_qwen(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    options: ChatTemplateOptions,
) -> Result<Vec<u32>, RuntimeError> {
    let mut tokens = Vec::new();
    let tools = official_tools(tools, tool_choice);
    let index = append_official_qwen_prefix(tokenizer, messages, tools, tool_choice, &mut tokens)?;
    append_official_qwen_messages(tokenizer, messages, index, &mut tokens)?;
    if options.add_generation_prompt {
        append_official_qwen_suffix(tokenizer, messages, &mut tokens)?;
    }
    Ok(tokens)
}

fn append_official_qwen_prefix(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    tokens: &mut Vec<u32>,
) -> Result<usize, RuntimeError> {
    if let Some(tools) = tools {
        append_qwen_tool_system(tokenizer, messages, tools, tool_choice, tokens)?;
        return Ok(usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == "system"),
        ));
    }
    if messages
        .first()
        .is_some_and(|message| message.role == "system")
    {
        append_regular_chat_message(
            tokenizer,
            leone::ModelArchitecture::Qwen3,
            &messages[0],
            tokens,
        )?;
        return Ok(1);
    }
    Ok(0)
}

fn append_official_qwen_suffix(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    if messages
        .last()
        .is_some_and(|message| message.role == "assistant")
    {
        return Ok(());
    }
    append_chat_suffix(tokenizer, leone::ModelArchitecture::Qwen3, tokens)
}

fn append_qwen_tool_system(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tools: &[ToolDefinition],
    tool_choice: Option<&Value>,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let mut prompt = String::new();
    if let Some(message) = messages.first().filter(|message| message.role == "system") {
        prompt.push_str(&message_text(&message.content)?);
        prompt.push_str("\n\n");
    }
    prompt.push_str(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
    );
    prompt.push_str(
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for tool in tools {
        prompt.push('\n');
        prompt
            .push_str(&spaced_json_value(&serde_json::to_value(tool).map_err(
                |error| RuntimeError::token_callback(error.to_string()),
            )?)?);
    }
    prompt.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    append_tool_choice_instruction(&mut prompt, tool_choice)?;
    append_qwen_message(tokenizer, tokens, "system", &prompt)
}

fn append_official_qwen_messages(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    mut index: usize,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    while index < messages.len() {
        index = append_official_qwen_message(tokenizer, messages, index, tokens)?;
    }
    Ok(())
}

fn append_official_qwen_message(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    index: usize,
    tokens: &mut Vec<u32>,
) -> Result<usize, RuntimeError> {
    let message = &messages[index];
    let role = message_role(message)?;
    if role == "tool" {
        return append_official_qwen_tool_group(tokenizer, messages, index, tokens);
    }
    if role == "assistant" {
        append_official_qwen_assistant_message(
            tokenizer,
            message,
            index + 1 == messages.len(),
            tokens,
        )?;
    } else {
        let content = message_text(&message.content)?;
        append_qwen_message(tokenizer, tokens, role, &content)?;
    }
    Ok(index + 1)
}

fn append_official_qwen_assistant_message(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    continuation: bool,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    if continuation && message.tool_calls.is_none() {
        return append_official_qwen_continuation(tokenizer, message, tokens);
    }
    if message.tool_calls.is_some() {
        return append_official_qwen_tool_calls(tokenizer, message, tokens);
    }
    let content = message_text(&message.content)?;
    append_qwen_message(tokenizer, tokens, "assistant", &content)
}

fn append_official_qwen_tool_group(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    mut index: usize,
    tokens: &mut Vec<u32>,
) -> Result<usize, RuntimeError> {
    tokens.push(tokenizer.token_id(IM_START)?);
    tokens.extend(tokenizer.encode_piece("user")?);
    while index < messages.len() && message_role(&messages[index])? == "tool" {
        append_official_qwen_tool_result(tokenizer, &messages[index], tokens)?;
        index += 1;
    }
    tokens.push(tokenizer.token_id(IM_END)?);
    tokens.extend(tokenizer.encode_piece("\n")?);
    Ok(index)
}

fn append_official_qwen_tool_result(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let content = message_text(&message.content)?;
    tokens.extend(tokenizer.encode_piece("\n<tool_response>\n")?);
    append_qwen_content(tokenizer, tokens, &content)?;
    tokens.extend(tokenizer.encode_piece("\n</tool_response>")?);
    Ok(())
}

fn append_official_qwen_continuation(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let content = message_text(&message.content)?;
    tokens.push(tokenizer.token_id(IM_START)?);
    tokens.extend(tokenizer.encode_piece("assistant\n")?);
    tokens.push(tokenizer.token_id("<think>")?);
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    tokens.push(tokenizer.token_id("</think>")?);
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    append_qwen_content(tokenizer, tokens, content.trim_start_matches('\n'))
}

fn append_official_qwen_tool_calls(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let content = if message.content.is_null() {
        String::new()
    } else {
        message_text(&message.content)?
    };
    let rendered =
        render_official_tool_calls(&content, message.tool_calls.as_deref().unwrap_or(&[]))?;
    append_qwen_message(tokenizer, tokens, "assistant", &rendered)
}

fn chat_tokens_official_llama(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    options: ChatTemplateOptions,
) -> Result<Vec<u32>, RuntimeError> {
    let mut tokens = Vec::new();
    let tools = official_tools(tools, tool_choice);
    append_llama_official_system(tokenizer, messages, tools, &mut tokens)?;
    let mut index = usize::from(
        messages
            .first()
            .is_some_and(|message| message.role == "system"),
    );
    if tools.is_some() {
        index = append_llama_official_first_user(
            tokenizer,
            messages,
            index,
            tools,
            tool_choice,
            &mut tokens,
        )?;
    }
    append_official_llama_messages(tokenizer, messages, index, &mut tokens)?;
    if options.add_generation_prompt
        && messages
            .last()
            .is_none_or(|message| message.role != "assistant")
    {
        append_llama_generation_prompt(tokenizer, &mut tokens)?;
    }
    Ok(tokens)
}

fn append_llama_official_system(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    append_llama_header(tokenizer, tokens, "system")?;
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    if tools.is_some() {
        tokens.extend(tokenizer.encode_piece("Environment: ipython\n")?);
    }
    tokens.extend(tokenizer.encode_piece("Cutting Knowledge Date: December 2023\n")?);
    tokens.extend(tokenizer.encode_piece("Today Date: 26 Jul 2024\n\n")?);
    append_llama_official_system_message(tokenizer, messages, tokens)?;
    tokens.push(tokenizer.token_id(LLAMA_EOT)?);
    Ok(())
}

fn append_llama_official_system_message(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    if let Some(message) = messages.first().filter(|message| message.role == "system") {
        tokens.extend(tokenizer.encode_piece(message_text(&message.content)?.trim())?);
    }
    Ok(())
}

fn append_llama_official_first_user(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    index: usize,
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
    tokens: &mut Vec<u32>,
) -> Result<usize, RuntimeError> {
    let Some(tools) = tools else {
        return Ok(index);
    };
    let Some(message) = messages.get(index).filter(|message| message.role == "user") else {
        return Err(RuntimeError::token_callback(
            "official Llama templates require a user message when tools are present",
        ));
    };
    append_llama_header(tokenizer, tokens, "user")?;
    append_llama_official_tool_instruction(tokenizer, tools, tool_choice, tokens)?;
    tokens.extend(tokenizer.encode_piece(message_text(&message.content)?.trim())?);
    tokens.push(tokenizer.token_id(LLAMA_EOT)?);
    Ok(index + 1)
}

fn append_llama_official_tool_instruction(
    tokenizer: &leone::Tokenizer,
    tools: &[ToolDefinition],
    tool_choice: Option<&Value>,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    tokens.extend(tokenizer.encode_piece("\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n")?);
    tokens.extend(tokenizer.encode_piece("Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n")?);
    for tool in tools
        .iter()
        .filter(|tool| named_tool_choice(tool_choice).is_none_or(|name| tool.function.name == name))
    {
        tokens.extend(tokenizer.encode_piece(&pretty_tool_definition(tool)?)?);
        tokens.extend(tokenizer.encode_piece("\n\n")?);
    }
    Ok(())
}

fn append_official_llama_messages(
    tokenizer: &leone::Tokenizer,
    messages: &[Message],
    mut index: usize,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    while index < messages.len() {
        append_official_llama_message(
            tokenizer,
            &messages[index],
            index + 1 == messages.len(),
            tokens,
        )?;
        index += 1;
    }
    Ok(())
}

fn append_official_llama_message(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    continuation: bool,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let role = message_role(message)?;
    if role == "assistant" && message.tool_calls.is_some() {
        append_llama_official_tool_call(tokenizer, message, tokens)
    } else if role == "tool" {
        append_llama_official_tool_result(tokenizer, message, tokens)
    } else if continuation && role == "assistant" {
        append_llama_official_continuation(tokenizer, message, tokens)
    } else {
        append_llama_message(
            tokenizer,
            tokens,
            role,
            message_text(&message.content)?.trim(),
        )
    }
}

fn append_llama_official_continuation(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    append_llama_header(tokenizer, tokens, "assistant")?;
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    tokens.extend(tokenizer.encode_piece(message_text(&message.content)?.trim())?);
    Ok(())
}

fn append_llama_official_tool_call(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let calls = message.tool_calls.as_deref().unwrap_or(&[]);
    if calls.len() != 1 {
        return Err(RuntimeError::token_callback(
            "official Llama templates support one tool call",
        ));
    }
    let call = &calls[0];
    let arguments = parse_request_tool_arguments(&call.function.arguments)?;
    let rendered = format!(
        "{{\"name\": {}, \"parameters\": {}}}",
        serde_json::to_string(&call.function.name)
            .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
        spaced_json_value(&arguments)?
    );
    append_llama_header(tokenizer, tokens, "assistant")?;
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    tokens.extend(tokenizer.encode_piece(&rendered)?);
    tokens.push(tokenizer.token_id(LLAMA_EOT)?);
    Ok(())
}

fn append_llama_official_tool_result(
    tokenizer: &leone::Tokenizer,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    append_llama_header(tokenizer, tokens, "ipython")?;
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    let content = message_text(&message.content)?;
    let quoted = serde_json::to_string(&content)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    tokens.extend(tokenizer.encode_piece(&quoted)?);
    tokens.push(tokenizer.token_id(LLAMA_EOT)?);
    Ok(())
}

fn append_llama_header(
    tokenizer: &leone::Tokenizer,
    tokens: &mut Vec<u32>,
    role: &str,
) -> Result<(), RuntimeError> {
    tokens.push(tokenizer.token_id(LLAMA_HEADER_START)?);
    tokens.extend(tokenizer.encode_piece(role)?);
    tokens.push(tokenizer.token_id(LLAMA_HEADER_END)?);
    Ok(())
}

fn append_llama_generation_prompt(
    tokenizer: &leone::Tokenizer,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    append_llama_header(tokenizer, tokens, "assistant")?;
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    Ok(())
}

fn pretty_tool_definition(tool: &ToolDefinition) -> Result<String, RuntimeError> {
    let value = serde_json::to_value(tool)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    pretty_official_json(&value)
}

fn pretty_official_json(value: &Value) -> Result<String, RuntimeError> {
    let mut rendered = String::new();
    append_pretty_official_json(value, 0, &mut rendered)?;
    Ok(rendered)
}

fn append_pretty_official_json(
    value: &Value,
    level: usize,
    rendered: &mut String,
) -> Result<(), RuntimeError> {
    match value {
        Value::Object(object) => append_pretty_official_object(object, level, rendered)?,
        Value::Array(values) => append_pretty_official_array(values, level, rendered)?,
        _ => append_pretty_official_scalar(value, rendered)?,
    }
    Ok(())
}

fn append_pretty_official_object(
    object: &serde_json::Map<String, Value>,
    level: usize,
    rendered: &mut String,
) -> Result<(), RuntimeError> {
    let mut keys = object.keys().collect::<Vec<_>>();
    keys.sort_by_key(|key| official_json_key_order(key));
    rendered.push('{');
    for (index, key) in keys.iter().enumerate() {
        if index == 0 {
            rendered.push('\n');
        }
        append_json_indent(rendered, level + 1);
        rendered.push_str(
            &serde_json::to_string(key)
                .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
        );
        rendered.push_str(": ");
        append_pretty_official_json(&object[*key], level + 1, rendered)?;
        if index + 1 < keys.len() {
            rendered.push_str(",\n");
        } else {
            rendered.push('\n');
        }
    }
    if !keys.is_empty() {
        append_json_indent(rendered, level);
    }
    rendered.push('}');
    Ok(())
}

fn append_pretty_official_array(
    values: &[Value],
    level: usize,
    rendered: &mut String,
) -> Result<(), RuntimeError> {
    rendered.push('[');
    for (index, value) in values.iter().enumerate() {
        if index == 0 {
            rendered.push('\n');
        }
        append_json_indent(rendered, level + 1);
        append_pretty_official_json(value, level + 1, rendered)?;
        if index + 1 < values.len() {
            rendered.push_str(",\n");
        } else {
            rendered.push('\n');
        }
    }
    if !values.is_empty() {
        append_json_indent(rendered, level);
    }
    rendered.push(']');
    Ok(())
}

fn append_pretty_official_scalar(value: &Value, rendered: &mut String) -> Result<(), RuntimeError> {
    rendered.push_str(
        &serde_json::to_string(value)
            .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
    );
    Ok(())
}

fn append_json_indent(rendered: &mut String, level: usize) {
    for _ in 0..level {
        rendered.push_str("    ");
    }
}

pub(super) fn spaced_json_value(value: &Value) -> Result<String, RuntimeError> {
    Ok(spaced_json_text(&official_json(value)?))
}

fn official_json(value: &Value) -> Result<String, RuntimeError> {
    match value {
        Value::Object(object) => official_json_object(object),
        Value::Array(values) => official_json_array(values),
        _ => official_json_scalar(value),
    }
}

fn official_json_object(object: &serde_json::Map<String, Value>) -> Result<String, RuntimeError> {
    let mut keys = object.keys().collect::<Vec<_>>();
    keys.sort_by_key(|key| official_json_key_order(key));
    let fields = keys
        .iter()
        .map(|key| {
            Ok(format!(
                "{}:{}",
                serde_json::to_string(key)
                    .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
                official_json(&object[*key])?
            ))
        })
        .collect::<Result<Vec<_>, RuntimeError>>()?;
    Ok(format!("{{{}}}", fields.join(",")))
}

fn official_json_array(values: &[Value]) -> Result<String, RuntimeError> {
    let values = values
        .iter()
        .map(official_json)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", values.join(",")))
}

fn official_json_scalar(value: &Value) -> Result<String, RuntimeError> {
    serde_json::to_string(value).map_err(|error| RuntimeError::token_callback(error.to_string()))
}

fn official_json_key_order(key: &str) -> (u8, &str) {
    let rank = match key {
        "type" => 0,
        "function" => 1,
        "name" => 0,
        "description" => 1,
        "parameters" => 2,
        "properties" => 1,
        "required" => 2,
        _ => 3,
    };
    (rank, key)
}

fn append_chat_suffix_if_needed(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let continues_assistant = messages
        .last()
        .is_some_and(|message| matches!(message_role(message), Ok("assistant")));
    if continues_assistant {
        return Ok(());
    }
    append_chat_suffix(tokenizer, architecture, tokens)
}

fn append_chat_prefix(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    if architecture == leone::ModelArchitecture::Llama {
        tokens.push(tokenizer.token_id(LLAMA_BEGIN)?);
    }
    Ok(())
}

fn append_chat_messages(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let mut index = 0;
    while index < messages.len() {
        index = append_chat_message_at(tokenizer, architecture, messages, index, tokens)?;
    }
    Ok(())
}

fn append_chat_message_at(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    index: usize,
    tokens: &mut Vec<u32>,
) -> Result<usize, RuntimeError> {
    if message_role(&messages[index])? == "tool" {
        return append_tool_message_group(tokenizer, architecture, messages, tokens, index);
    }
    let message = &messages[index];
    if index + 1 == messages.len()
        && message_role(message)? == "assistant"
        && message.tool_calls.is_none()
    {
        append_assistant_continuation(tokenizer, architecture, message, tokens)?;
    } else {
        append_regular_chat_message(tokenizer, architecture, message, tokens)?;
    }
    Ok(index + 1)
}

fn append_assistant_continuation(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let content = render_message_content(message, "assistant")?;
    match architecture {
        leone::ModelArchitecture::Qwen3 => {
            append_qwen_assistant_continuation(tokenizer, &content, tokens)?
        }
        leone::ModelArchitecture::Llama => {
            append_llama_assistant_continuation(tokenizer, &content, tokens)?
        }
        leone::ModelArchitecture::Qwen35 => {
            return Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED));
        }
    }
    Ok(())
}

fn append_qwen_assistant_continuation(
    tokenizer: &leone::Tokenizer,
    content: &str,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    tokens.push(tokenizer.token_id(IM_START)?);
    tokens.extend(tokenizer.encode_piece("assistant\n")?);
    append_qwen_content(tokenizer, tokens, content)
}

fn append_llama_assistant_continuation(
    tokenizer: &leone::Tokenizer,
    content: &str,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    tokens.push(tokenizer.token_id(LLAMA_HEADER_START)?);
    tokens.extend(tokenizer.encode_piece("assistant")?);
    tokens.push(tokenizer.token_id(LLAMA_HEADER_END)?);
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    tokens.extend(tokenizer.encode_piece(content)?);
    Ok(())
}

fn append_tool_message_group(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tokens: &mut Vec<u32>,
    mut index: usize,
) -> Result<usize, RuntimeError> {
    let mut results = Vec::new();
    while index < messages.len() && message_role(&messages[index])? == "tool" {
        results.push(render_message_content(&messages[index], "tool")?);
        index += 1;
    }
    let content = results.join("\n");
    append_chat_message(tokenizer, architecture, tokens, "user", &content)?;
    Ok(index)
}

fn append_regular_chat_message(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    message: &Message,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let role = message_role(message)?;
    if message.name.is_some() && role != "tool" {
        return Err(RuntimeError::token_callback(
            "message names are supported only for tool results",
        ));
    }
    let rendered = render_message_content(message, role)?;
    append_chat_message(tokenizer, architecture, tokens, role, &rendered)
}

fn append_chat_messages_with_tools(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    messages: &[Message],
    tool_prompt: Option<&str>,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    let Some(tool_prompt) = tool_prompt else {
        return append_chat_messages(tokenizer, architecture, messages, tokens);
    };
    if let Some(first) = messages.first() {
        if message_role(first)? == "system" {
            if first.name.is_some() {
                return Err(RuntimeError::token_callback(
                    "message names are supported only for tool results",
                ));
            }
            let content = render_message_content(first, "system")?;
            let combined = format!("{content}\n\n{tool_prompt}");
            append_chat_message(tokenizer, architecture, tokens, "system", &combined)?;
            return append_chat_messages(tokenizer, architecture, &messages[1..], tokens);
        }
    }
    append_chat_message(tokenizer, architecture, tokens, "system", tool_prompt)?;
    append_chat_messages(tokenizer, architecture, messages, tokens)
}

fn message_role(message: &Message) -> Result<&'static str, RuntimeError> {
    match message.role.as_str() {
        "system" | "developer" => Ok("system"),
        "user" => Ok("user"),
        "assistant" => Ok("assistant"),
        "tool" => Ok("tool"),
        _ => Err(RuntimeError::token_callback(format!(
            "message role {:?} is not supported",
            message.role
        ))),
    }
}

pub(super) fn render_message_content(
    message: &Message,
    role: &str,
) -> Result<String, RuntimeError> {
    let content =
        if role == "assistant" && message.tool_calls.is_some() && message.content.is_null() {
            String::new()
        } else {
            message_text(&message.content)?
        };
    if role == "tool" {
        if message.tool_call_id.as_deref().unwrap_or("").is_empty() {
            return Err(RuntimeError::token_callback(
                "a tool message requires tool_call_id",
            ));
        }
        return Ok(format!("<tool_response>\n{content}\n</tool_response>"));
    }
    if role == "assistant" && message.tool_calls.is_some() {
        return render_request_tool_calls(&content, message.tool_calls.as_deref().unwrap_or(&[]));
    }
    Ok(content)
}

fn append_chat_suffix(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    tokens: &mut Vec<u32>,
) -> Result<(), RuntimeError> {
    match architecture {
        leone::ModelArchitecture::Qwen3 => {
            tokens.push(tokenizer.token_id(IM_START)?);
            tokens.extend(tokenizer.encode_piece("assistant")?);
            tokens.extend(tokenizer.encode_piece("\n")?);
        }
        leone::ModelArchitecture::Llama => {
            append_llama_header(tokenizer, tokens, "assistant")?;
            tokens.extend(tokenizer.encode_piece("\n\n")?);
        }
        leone::ModelArchitecture::Qwen35 => {
            return Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED));
        }
    }
    Ok(())
}

pub(super) fn message_text(content: &Value) -> Result<String, RuntimeError> {
    if let Some(text) = content.as_str() {
        return Ok(text.to_owned());
    }
    let parts: Vec<ContentPart> = serde_json::from_value(content.clone())
        .map_err(|_| RuntimeError::token_callback("message content parts are invalid"))?;
    let mut text = String::new();
    for part in parts {
        match part {
            ContentPart::Text { text: part } => text.push_str(&part),
            ContentPart::ImageUrl { image_url } => {
                let input = leone::ImageInput::new(image_url.url, image_url.detail.as_deref())
                    .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
                return Err(RuntimeError::token_callback(format!(
                    "this model has no vision backend ({:?}, {:?})",
                    input.source(),
                    input.detail()
                )));
            }
        }
    }
    Ok(text)
}

fn append_chat_message(
    tokenizer: &leone::Tokenizer,
    architecture: leone::ModelArchitecture,
    tokens: &mut Vec<u32>,
    role: &str,
    content: &str,
) -> Result<(), RuntimeError> {
    match architecture {
        leone::ModelArchitecture::Qwen3 => append_qwen_message(tokenizer, tokens, role, content)?,
        leone::ModelArchitecture::Llama => append_llama_message(tokenizer, tokens, role, content)?,
        leone::ModelArchitecture::Qwen35 => {
            return Err(RuntimeError::token_callback(QWEN35_MODEL_TEMPLATE_REQUIRED));
        }
    }
    Ok(())
}

fn append_qwen_message(
    tokenizer: &leone::Tokenizer,
    tokens: &mut Vec<u32>,
    role: &str,
    content: &str,
) -> Result<(), RuntimeError> {
    tokens.push(tokenizer.token_id(IM_START)?);
    tokens.extend(tokenizer.encode_piece(role)?);
    tokens.extend(tokenizer.encode_piece("\n")?);
    append_qwen_content(tokenizer, tokens, content)?;
    tokens.push(tokenizer.token_id(IM_END)?);
    tokens.extend(tokenizer.encode_piece("\n")?);
    Ok(())
}

const QWEN_MARKERS: [&str; 6] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

fn append_qwen_content(
    tokenizer: &leone::Tokenizer,
    tokens: &mut Vec<u32>,
    content: &str,
) -> Result<(), RuntimeError> {
    let mut remaining = content;
    while !remaining.is_empty() {
        let Some((offset, marker)) = QWEN_MARKERS
            .iter()
            .filter_map(|marker| remaining.find(marker).map(|offset| (offset, *marker)))
            .min_by_key(|(offset, _)| *offset)
        else {
            tokens.extend(tokenizer.encode_piece(remaining)?);
            break;
        };
        if offset > 0 {
            tokens.extend(tokenizer.encode_piece(&remaining[..offset])?);
        }
        tokens.push(tokenizer.token_id(marker)?);
        remaining = &remaining[offset + marker.len()..];
    }
    Ok(())
}

fn append_llama_message(
    tokenizer: &leone::Tokenizer,
    tokens: &mut Vec<u32>,
    role: &str,
    content: &str,
) -> Result<(), RuntimeError> {
    tokens.push(tokenizer.token_id(LLAMA_HEADER_START)?);
    tokens.extend(tokenizer.encode_piece(role)?);
    tokens.push(tokenizer.token_id(LLAMA_HEADER_END)?);
    tokens.extend(tokenizer.encode_piece("\n\n")?);
    tokens.extend(tokenizer.encode_piece(content)?);
    tokens.push(tokenizer.token_id(LLAMA_EOT)?);
    Ok(())
}

pub(super) fn tool_system_prompt(
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&Value>,
) -> Result<Option<String>, RuntimeError> {
    let Some(tools) = tools else {
        return Ok(None);
    };
    if tools.is_empty() || tool_choice.and_then(Value::as_str) == Some("none") {
        return Ok(None);
    }
    let definitions = tools
        .iter()
        .map(render_tool_definition)
        .collect::<Result<Vec<_>, _>>()?
        .join("\n");
    let mut prompt = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
    );
    prompt.push_str(
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    prompt.push('\n');
    prompt.push_str(&definitions);
    prompt.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    append_tool_choice_instruction(&mut prompt, tool_choice)?;
    Ok(Some(prompt))
}

fn render_tool_definition(tool: &ToolDefinition) -> Result<String, RuntimeError> {
    let value = serde_json::to_value(tool)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    spaced_json(&value)
}

fn spaced_json(value: &Value) -> Result<String, RuntimeError> {
    let compact = serde_json::to_string(value)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    Ok(spaced_json_text(&compact))
}

pub(super) fn spaced_json_text(compact: &str) -> String {
    let mut rendered = String::with_capacity(compact.len() + compact.len() / 8);
    let mut in_string = false;
    let mut escaped = false;
    for character in compact.chars() {
        append_spaced_json_char(&mut rendered, &mut in_string, &mut escaped, character);
    }
    rendered
}

fn append_spaced_json_char(
    rendered: &mut String,
    in_string: &mut bool,
    escaped: &mut bool,
    character: char,
) {
    if *in_string {
        rendered.push(character);
        update_json_string_state(in_string, escaped, character);
        return;
    }
    match character {
        '"' => {
            *in_string = true;
            rendered.push('"');
        }
        ':' => rendered.push_str(": "),
        ',' => rendered.push_str(", "),
        character => rendered.push(character),
    }
}

fn update_json_string_state(in_string: &mut bool, escaped: &mut bool, character: char) {
    if *escaped {
        *escaped = false;
    } else if character == '\\' {
        *escaped = true;
    } else if character == '"' {
        *in_string = false;
    }
}

fn append_tool_choice_instruction(
    prompt: &mut String,
    choice: Option<&Value>,
) -> Result<(), RuntimeError> {
    match choice {
        Some(Value::String(value)) if value == "required" => {
            prompt.push_str("\n\nYou must call one of the provided functions.");
        }
        Some(Value::Object(object)) => append_named_tool_instruction(prompt, object)?,
        _ => {}
    }
    Ok(())
}

fn append_named_tool_instruction(
    prompt: &mut String,
    choice: &serde_json::Map<String, Value>,
) -> Result<(), RuntimeError> {
    let name = choice
        .get("function")
        .and_then(Value::as_object)
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .ok_or_else(|| RuntimeError::token_callback("named tool_choice requires function.name"))?;
    prompt.push_str("\n\nYou must call only ");
    prompt.push_str(
        &serde_json::to_string(name)
            .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
    );
    prompt.push('.');
    Ok(())
}

pub(super) fn render_request_tool_calls(
    content: &str,
    calls: &[RequestToolCall],
) -> Result<String, RuntimeError> {
    let mut rendered = content.to_owned();
    for call in calls {
        if !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str(&render_request_tool_call(call)?);
    }
    Ok(rendered)
}

fn render_request_tool_call(call: &RequestToolCall) -> Result<String, RuntimeError> {
    if call.kind != "function" || call.function.name.is_empty() {
        return Err(RuntimeError::token_callback(
            "assistant tool calls must name one function",
        ));
    }
    let arguments = parse_request_tool_arguments(&call.function.arguments)?;
    let name = serde_json::to_string(&call.function.name)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    let arguments = serde_json::to_string(&arguments)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    Ok(format!(
        "<tool_call>\n{{\"name\": {name}, \"arguments\": {arguments}}}\n</tool_call>"
    ))
}

fn render_official_tool_calls(
    content: &str,
    calls: &[RequestToolCall],
) -> Result<String, RuntimeError> {
    let mut rendered = content.to_owned();
    for call in calls {
        if !rendered.is_empty() {
            rendered.push('\n');
        }
        if call.kind != "function" || call.function.name.is_empty() {
            return Err(RuntimeError::token_callback(
                "assistant tool calls must name one function",
            ));
        }
        let arguments = parse_request_tool_arguments(&call.function.arguments)?;
        rendered.push_str("<tool_call>\n{\"name\": ");
        rendered.push_str(
            &serde_json::to_string(&call.function.name)
                .map_err(|error| RuntimeError::token_callback(error.to_string()))?,
        );
        rendered.push_str(", \"arguments\": ");
        rendered.push_str(&spaced_json(&arguments)?);
        rendered.push_str("}\n</tool_call>");
    }
    Ok(rendered)
}

#[cfg(test)]
#[path = "template_tests.rs"]
pub(super) mod tests;
