use super::*;

const MAX_JSON_NODES: usize = 32 * 1024;
const MAX_JSON_DEPTH: usize = 64;
pub(super) fn parse_generated_tool_calls(
    content: &str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<Option<Vec<GeneratedToolCall>>, io::Error> {
    let mut remaining = content.trim();
    if remaining.starts_with('{') {
        if !native_tool_mode(offered, choice) {
            return Ok(None);
        }
        return parse_native_generated_tool_call(remaining, offered, choice);
    }
    if remaining.starts_with("<tool_call>") {
        let mut calls = Vec::new();
        while !remaining.is_empty() {
            let (call, rest) = parse_generated_tool_call(remaining, offered, choice)?;
            calls.push(call);
            remaining = rest;
        }
        return Ok(Some(calls));
    }
    Ok(None)
}

fn native_tool_mode(offered: Option<&[ToolDefinition]>, choice: Option<&Value>) -> bool {
    offered.is_some_and(|tools| !tools.is_empty()) && choice.and_then(Value::as_str) != Some("none")
}

fn parse_native_generated_tool_call(
    content: &str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<Option<Vec<GeneratedToolCall>>, io::Error> {
    let forced = choice.is_some_and(tool_choice_needs_function);
    let Some(value) = parse_native_generated_value(content, forced)? else {
        return Ok(None);
    };
    let Some(object) = value.as_object() else {
        return Ok(None);
    };
    if !native_tool_envelope_is_actionable(object, forced)? {
        return Ok(None);
    }
    let name = generated_tool_name(&value, offered, choice)?;
    let arguments = generated_tool_arguments(&value)?;
    Ok(Some(vec![generated_tool_call(name, arguments)?]))
}

fn parse_native_generated_value(content: &str, forced: bool) -> Result<Option<Value>, io::Error> {
    if let Err(error) = reject_duplicate_json_keys(content.as_bytes()) {
        if forced {
            return Err(invalid_data(format!(
                "tool call output has invalid JSON: {error}"
            )));
        }
        return Ok(None);
    }
    match serde_json::from_str(content) {
        Ok(value) => Ok(Some(value)),
        Err(_error) if !forced => Ok(None),
        Err(error) => Err(invalid_data(format!(
            "tool call output is invalid JSON: {error}"
        ))),
    }
}

fn native_tool_envelope_is_actionable(
    object: &serde_json::Map<String, Value>,
    forced: bool,
) -> Result<bool, io::Error> {
    let has_name = object
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| !name.is_empty());
    let has_arguments = object.contains_key("arguments") || object.contains_key("parameters");
    if !has_name || !has_arguments {
        return reject_native_tool_envelope(
            forced,
            "forced tool choice requires one name and one arguments object",
        );
    }
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "name" | "arguments" | "parameters"))
    {
        return reject_native_tool_envelope(forced, "tool call output contains an unknown field");
    }
    Ok(true)
}

fn reject_native_tool_envelope(forced: bool, message: &str) -> Result<bool, io::Error> {
    if forced {
        Err(invalid_data(message))
    } else {
        Ok(false)
    }
}

fn parse_generated_tool_call<'a>(
    remaining: &'a str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<(GeneratedToolCall, &'a str), io::Error> {
    let body = remaining
        .strip_prefix("<tool_call>")
        .ok_or_else(|| invalid_data("tool call output contains text outside its tags"))?;
    let end = body
        .find("</tool_call>")
        .ok_or_else(|| invalid_data("tool call output is missing </tool_call>"))?;
    let (name, arguments) = parse_generated_tool_fields(body, end, offered, choice)?;
    let rest = body[end + "</tool_call>".len()..].trim();
    let call = generated_tool_call(name, arguments)?;
    Ok((call, rest))
}

pub(super) fn generated_tool_call(
    name: String,
    arguments: Value,
) -> Result<GeneratedToolCall, io::Error> {
    Ok(GeneratedToolCall {
        id: format!("call_{}", Uuid::new_v4().simple()),
        kind: "function",
        function: GeneratedToolCallFunction {
            name,
            arguments: serde_json::to_string(&arguments).map_err(invalid_json)?,
        },
    })
}

fn parse_generated_tool_fields(
    body: &str,
    end: usize,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<(String, Value), io::Error> {
    let value = parse_generated_tool_value(body, end)?;
    let name = generated_tool_name(&value, offered, choice)?;
    let arguments = generated_tool_arguments(&value)?;
    Ok((name, arguments))
}

fn parse_generated_tool_value(body: &str, end: usize) -> Result<Value, io::Error> {
    let value = body[..end].trim();
    reject_duplicate_json_keys(value.as_bytes())?;
    serde_json::from_str(value).map_err(invalid_json)
}

fn generated_tool_name(
    value: &Value,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<String, io::Error> {
    let name = generated_tool_name_field(value)?;
    validate_generated_tool_name(name, offered, choice)?;
    Ok(name.to_owned())
}

fn generated_tool_name_field(value: &Value) -> Result<&str, io::Error> {
    value
        .as_object()
        .ok_or_else(|| invalid_data("tool call output must be one JSON object"))?
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| invalid_data("tool call output requires one function name"))
}

pub(super) fn validate_generated_tool_name(
    name: &str,
    offered: Option<&[ToolDefinition]>,
    choice: Option<&Value>,
) -> Result<(), io::Error> {
    if !offered.is_some_and(|tools| tools.iter().any(|tool| tool.function.name == name)) {
        return Err(invalid_data(format!(
            "tool call output names an unoffered function: {name}"
        )));
    }
    validate_named_generated_tool_name(name, choice)
}

fn validate_named_generated_tool_name(name: &str, choice: Option<&Value>) -> Result<(), io::Error> {
    if let Some(selected) = named_tool_choice(choice) {
        if selected != name {
            return Err(invalid_data(format!(
                "tool call output does not match named tool_choice: {selected}"
            )));
        }
    }
    Ok(())
}

pub(super) fn named_tool_choice(choice: Option<&Value>) -> Option<&str> {
    choice
        .and_then(Value::as_object)
        .and_then(|object| object.get("function"))
        .and_then(Value::as_object)
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
}

pub(super) fn validate_generated_tool_choice(
    choice: Option<&Value>,
    has_tool_calls: bool,
) -> Result<(), io::Error> {
    match choice {
        Some(Value::String(value)) if value == "none" && has_tool_calls => {
            Err(invalid_data("tool_choice none forbids tool calls"))
        }
        Some(Value::String(value)) if value == "required" && !has_tool_calls => {
            Err(invalid_data("tool_choice required needs a tool call"))
        }
        Some(Value::Object(_)) if !has_tool_calls => {
            Err(invalid_data("named tool_choice needs a tool call"))
        }
        _ => Ok(()),
    }
}

fn generated_tool_arguments(value: &Value) -> Result<Value, io::Error> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid_data("tool call output must be one JSON object"))?;
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "name" | "arguments" | "parameters"))
    {
        return Err(invalid_data("tool call output contains an unknown field"));
    }
    let mut fields = object
        .iter()
        .filter(|(key, _)| matches!(key.as_str(), "arguments" | "parameters"));
    let Some((_, arguments)) = fields.next() else {
        return Err(invalid_data(
            "tool call output requires arguments or parameters",
        ));
    };
    if fields.next().is_some() {
        return Err(invalid_data(
            "tool call output must use one arguments field",
        ));
    }
    if !arguments.is_object() {
        return Err(invalid_data("tool call arguments must be one JSON object"));
    }
    Ok(arguments.clone())
}

pub(super) fn reject_duplicate_json_keys(body: &[u8]) -> Result<(), io::Error> {
    let mut deserializer = serde_json::Deserializer::from_slice(body);
    Deserializer::deserialize_any(&mut deserializer, DuplicateJsonVisitor::new())
        .map_err(invalid_json)?;
    deserializer.end().map_err(invalid_json)
}

struct DuplicateJsonVisitor {
    nodes: Rc<Cell<usize>>,
    depth: usize,
}

impl DuplicateJsonVisitor {
    fn new() -> Self {
        Self {
            nodes: Rc::new(Cell::new(0)),
            depth: 0,
        }
    }

    fn claim<E: de::Error>(&self) -> Result<(), E> {
        let nodes = self.nodes.get();
        if nodes >= MAX_JSON_NODES {
            return Err(E::custom("JSON input exceeds the node limit"));
        }
        self.nodes.set(nodes + 1);
        Ok(())
    }

    fn child(&self) -> Self {
        Self {
            nodes: Rc::clone(&self.nodes),
            depth: self.depth + 1,
        }
    }
}

impl<'de> Visitor<'de> for DuplicateJsonVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("one JSON value")
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.claim()?;
        Ok(())
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.claim()?;
        if self.depth >= MAX_JSON_DEPTH {
            return Err(de::Error::custom("JSON input exceeds the depth limit"));
        }
        while sequence
            .next_element_seed(DuplicateJsonSeed {
                visitor: self.child(),
            })?
            .is_some()
        {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.claim()?;
        if self.depth >= MAX_JSON_DEPTH {
            return Err(de::Error::custom("JSON input exceeds the depth limit"));
        }
        let mut keys = std::collections::BTreeSet::new();
        loop {
            self.claim()?;
            let Some(key) = map.next_key::<String>()? else {
                break;
            };
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate JSON field {key:?}")));
            }
            map.next_value_seed(DuplicateJsonSeed {
                visitor: self.child(),
            })?;
        }
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

struct DuplicateJsonSeed {
    visitor: DuplicateJsonVisitor,
}

impl<'de> DeserializeSeed<'de> for DuplicateJsonSeed {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self.visitor)
    }
}
