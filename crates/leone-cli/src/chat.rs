use crate::backend_choice::{default_backend, validate_compiled, BackendChoice};
use crate::cli_args::{invalid_data_error as invalid_data, parse_flags, DecodeFlags, FlagCursor};
use crate::qwen35_template::{Qwen35Profile, ReasoningEffort};
use crate::sampling_args::{build_speculation, SamplingCommand};
use crate::utf8_stream::Utf8Stream;
use leone::{
    Backend, DecodeProfileMode, GenerateOptions, GenerationTermination, KvCacheDtype, LogitCapture,
    Penalties, Runtime, RuntimeError, Sampler, Speculation, Tokenizer,
};
use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const DEFAULT_MAX_TOKENS: usize = 512;
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const LLAMA_BEGIN: &str = "<|begin_of_text|>";
const LLAMA_HEADER_START: &str = "<|start_header_id|>";
const LLAMA_HEADER_END: &str = "<|end_header_id|>";
const LLAMA_EOT: &str = "<|eot_id|>";

#[derive(Debug, PartialEq)]
struct ChatArgs {
    model: PathBuf,
    tokens: usize,
    backend: BackendChoice,
    eager_decode: bool,
    kv_cache_dtype: Option<KvCacheDtype>,
    sampler: Sampler,
    penalties: Penalties,
    seed: u64,
    speculation: Speculation,
    plan: Option<PathBuf>,
    thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
}

impl Role {
    const fn name(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Turn {
    role: Role,
    content: String,
    reasoning_content: Option<String>,
}

enum PromptPart<'a> {
    Special(&'static str),
    Text(&'a str),
}

pub fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    validate_options(&arguments)?;
    arguments.backend.run(ChatCommand {
        arguments,
        interrupted: crate::install_interrupt_handler()?,
    })
}

pub(crate) fn preflight(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    validate_options(&arguments)?;
    Ok(())
}

fn validate_options(arguments: &ChatArgs) -> Result<(), io::Error> {
    validate_compiled(arguments.backend)?;
    crate::backend_choice::validate_kv_dtype(
        arguments.backend,
        arguments.kv_cache_dtype.unwrap_or(KvCacheDtype::F16),
    )?;
    if arguments.plan.is_some() && arguments.backend != BackendChoice::Cuda {
        return Err(invalid_data("--plan requires the CUDA backend"));
    }
    Ok(())
}

struct ChatCommand {
    arguments: ChatArgs,
    interrupted: Arc<AtomicBool>,
}

fn parse(arguments: &[String]) -> io::Result<ChatArgs> {
    let mut parsed = ChatFlags::default();
    parse_flags("chat", arguments, |flags| parsed.parse(flags))?;
    let common = parsed.common;
    Ok(ChatArgs {
        model: common
            .model
            .ok_or_else(|| invalid_data("chat requires -m <gguf>"))?,
        tokens: common.tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        backend: common.backend.unwrap_or_else(default_backend),
        eager_decode: common.eager_decode,
        kv_cache_dtype: common.kv_cache_dtype,
        sampler: common.sampling.sampler,
        penalties: common.sampling.penalties,
        seed: common.sampling.seed,
        speculation: build_speculation(common.draft, !parsed.no_draft)?,
        plan: common.plan,
        thinking: !parsed.no_thinking,
        reasoning_effort: parsed.reasoning_effort,
    })
}

#[derive(Default)]
struct ChatFlags {
    common: DecodeFlags,
    no_draft: bool,
    no_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
}

impl ChatFlags {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--no-draft" => self.no_draft = true,
            "--no-thinking" => self.no_thinking = true,
            "--reasoning-effort" => {
                self.reasoning_effort = Some(ReasoningEffort::parse(flags.value()?)?)
            }
            _ => return self.common.parse(flags, SamplingCommand::Chat),
        }
        Ok(true)
    }
}

impl crate::backend_choice::BackendCommand for ChatCommand {
    fn execute<B: Backend>(self, backend: B) -> Result<(), Box<dyn Error>> {
        let Self {
            arguments,
            interrupted,
        } = self;
        #[cfg(feature = "cuda")]
        let execution_plan = crate::execution_plan::load_optional(
            arguments.plan.as_deref(),
            &arguments.model,
            backend.name(),
            None,
            arguments.kv_cache_dtype,
            arguments.eager_decode,
        )?;
        let mut runtime = Runtime::load(backend, &arguments.model)?;
        let mut stdout = io::stdout().lock();
        let architecture = runtime.model().config().architecture;
        validate_template_options(runtime.model().config(), &arguments)?;
        writeln!(
            stdout,
            "Leone {} chat. Use /clear to reset or /exit to quit.",
            architecture.name()
        )?;
        run_chat_loop(
            &mut runtime,
            &arguments,
            |_options| {
                #[cfg(feature = "cuda")]
                if let Some(plan) = execution_plan.as_ref() {
                    plan.apply(_options);
                }
            },
            &interrupted,
            architecture,
            &mut stdout,
        )
    }
}

fn validate_template_options(
    config: &leone::ModelConfig,
    arguments: &ChatArgs,
) -> Result<(), io::Error> {
    if config.architecture != leone::ModelArchitecture::Qwen35 {
        if !arguments.thinking || arguments.reasoning_effort.is_some() {
            return Err(invalid_data(
                "Qwen3.5 reasoning options require a Qwen3.5 model",
            ));
        }
        return Ok(());
    }
    let profile = Qwen35Profile::from_config(config)?;
    if arguments.reasoning_effort.is_some() && profile != Qwen35Profile::TwentySevenB {
        return Err(invalid_data("--reasoning-effort requires Qwen3.8-27B"));
    }
    if arguments.reasoning_effort.is_some() && !arguments.thinking {
        return Err(invalid_data("--reasoning-effort requires thinking"));
    }
    chat_speculation_for_architecture(config.architecture, arguments.speculation)?;
    Ok(())
}

fn chat_speculation_for_architecture(
    architecture: leone::ModelArchitecture,
    requested: Speculation,
) -> Result<Speculation, io::Error> {
    if architecture != leone::ModelArchitecture::Qwen35 {
        return Ok(requested);
    }
    match requested {
        Speculation::Disabled | Speculation::Adaptive(_) => Ok(Speculation::Disabled),
        Speculation::Suffix(_) => Err(invalid_data(
            "Qwen3.5 chat does not support --draft until hybrid verification is available",
        )),
        Speculation::Correctable(_) => Err(invalid_data(
            "Qwen3.5 chat does not support correctable drafting",
        )),
    }
}

fn run_chat_loop<B: Backend, W: Write, F: Fn(&mut GenerateOptions)>(
    runtime: &mut Runtime<B>,
    arguments: &ChatArgs,
    apply_plan: F,
    interrupted: &Arc<AtomicBool>,
    architecture: leone::ModelArchitecture,
    stdout: &mut W,
) -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut turns = Vec::new();
    let mut input = String::new();
    loop {
        let Some(message) = read_chat_input(&stdin, stdout, &mut input)? else {
            break;
        };
        match classify_chat_input(message, &mut turns, stdout)? {
            ChatInput::Continue => continue,
            ChatInput::Exit => break,
            ChatInput::Message(message) => run_chat_turn(
                runtime,
                ChatTurnContext {
                    arguments,
                    interrupted,
                    architecture,
                    turns: &mut turns,
                    message: &message,
                },
                |options| apply_plan(options),
                stdout,
            )?,
        }
    }
    Ok(())
}

enum ChatInput {
    Continue,
    Exit,
    Message(String),
}

struct ChatTurnContext<'a> {
    arguments: &'a ChatArgs,
    interrupted: &'a Arc<AtomicBool>,
    architecture: leone::ModelArchitecture,
    turns: &'a mut Vec<Turn>,
    message: &'a str,
}

fn read_chat_input<W: Write>(
    stdin: &io::Stdin,
    stdout: &mut W,
    input: &mut String,
) -> Result<Option<String>, Box<dyn Error>> {
    write!(stdout, "You: ")?;
    stdout.flush()?;
    input.clear();
    if stdin.read_line(input)? == 0 {
        writeln!(stdout)?;
        return Ok(None);
    }
    Ok(Some(input.trim_end_matches(['\r', '\n']).to_owned()))
}

fn classify_chat_input<W: Write>(
    message: String,
    turns: &mut Vec<Turn>,
    stdout: &mut W,
) -> Result<ChatInput, Box<dyn Error>> {
    match message.as_str() {
        "" => Ok(ChatInput::Continue),
        "/exit" => Ok(ChatInput::Exit),
        "/clear" => {
            turns.clear();
            writeln!(stdout, "Conversation cleared.")?;
            Ok(ChatInput::Continue)
        }
        _ => Ok(ChatInput::Message(message)),
    }
}

fn run_chat_turn<B: Backend, W: Write, F: FnOnce(&mut GenerateOptions)>(
    runtime: &mut Runtime<B>,
    context: ChatTurnContext<'_>,
    apply_plan: F,
    stdout: &mut W,
) -> Result<(), Box<dyn Error>> {
    let ChatTurnContext {
        arguments,
        interrupted,
        architecture,
        turns,
        message,
    } = context;
    turns.push(Turn {
        role: Role::User,
        content: message.to_owned(),
        reasoning_content: None,
    });
    let capacity = runtime.model().config().context_length;
    let Some(prompt_tokens) = prompt_for_turn(runtime, arguments, turns, capacity, stdout)? else {
        turns.pop();
        return Ok(());
    };
    let remaining = capacity
        .checked_sub(prompt_tokens.len())
        .and_then(|positions| positions.checked_add(1))
        .ok_or_else(|| invalid_data("chat context length overflowed"))?;
    let mut options = chat_options(runtime, arguments, remaining)?;
    apply_plan(&mut options);
    let (response, termination) =
        generate_chat_response(runtime, &prompt_tokens, options, interrupted, stdout)?;
    if termination == GenerationTermination::Cancelled && response.is_empty() {
        turns.pop();
        return Ok(());
    }
    turns.push(assistant_turn(response, architecture, arguments.thinking));
    Ok(())
}

fn assistant_turn(
    response: String,
    architecture: leone::ModelArchitecture,
    thinking: bool,
) -> Turn {
    if architecture == leone::ModelArchitecture::Qwen35 && thinking {
        if let Some((reasoning, content)) = response.split_once(THINK_END) {
            return Turn {
                role: Role::Assistant,
                content: content.trim_start_matches('\n').to_owned(),
                reasoning_content: Some(reasoning.trim().to_owned()),
            };
        }
    }
    Turn {
        role: Role::Assistant,
        content: response,
        reasoning_content: None,
    }
}

fn prompt_for_turn<B: Backend, W: Write>(
    runtime: &Runtime<B>,
    arguments: &ChatArgs,
    turns: &[Turn],
    capacity: usize,
    stdout: &mut W,
) -> Result<Option<Vec<u32>>, Box<dyn Error>> {
    let prompt_tokens = chat_prompt_tokens(
        runtime.model().tokenizer(),
        runtime.model().config(),
        turns,
        arguments,
    )?;
    if prompt_tokens.len() > capacity {
        writeln!(
            stdout,
            "Conversation needs {} positions but the model supports {capacity}. Use /clear.",
            prompt_tokens.len()
        )?;
        return Ok(None);
    }
    Ok(Some(prompt_tokens))
}

fn chat_options<B: Backend>(
    runtime: &Runtime<B>,
    arguments: &ChatArgs,
    remaining: usize,
) -> Result<GenerateOptions, io::Error> {
    let mut options = GenerateOptions::greedy(arguments.tokens.min(remaining));
    options.logit_capture = LogitCapture::Disabled;
    options.decode_profile = DecodeProfileMode::Disabled;
    options.decode_execution = crate::decode_execution_for_runtime(runtime, arguments.eager_decode);
    options.kv_cache_dtype = arguments.kv_cache_dtype.unwrap_or(KvCacheDtype::F16);
    options.sampler = arguments.sampler.clone();
    options.penalties = arguments.penalties.clone();
    options.seed = arguments.seed;
    options.speculation = chat_speculation_for_architecture(
        runtime.model().config().architecture,
        arguments.speculation,
    )?;
    Ok(options)
}

fn generate_chat_response<B: Backend, W: Write>(
    runtime: &mut Runtime<B>,
    prompt_tokens: &[u32],
    options: GenerateOptions,
    interrupted: &Arc<AtomicBool>,
    stdout: &mut W,
) -> Result<(String, GenerationTermination), Box<dyn Error>> {
    interrupted.store(false, Ordering::Relaxed);
    write!(stdout, "Assistant: ")?;
    stdout.flush()?;
    let mut stream = Utf8Stream::default();
    let mut response = String::new();
    let result = runtime.generate_tokens(
        prompt_tokens,
        options,
        |token| {
            write_chat_text(stdout, &mut response, stream.push(&token.bytes))
                .and_then(|()| stdout.flush())
                .map_err(RuntimeError::token_callback)
        },
        || interrupted.load(Ordering::Relaxed),
    )?;
    write_chat_text(stdout, &mut response, stream.finish())?;
    writeln!(stdout)?;
    stdout.flush()?;
    Ok((response, result.termination))
}

fn write_chat_text(
    stdout: &mut impl Write,
    response: &mut String,
    pieces: Vec<String>,
) -> io::Result<()> {
    let start = response.len();
    response.extend(pieces);
    stdout.write_all(&response.as_bytes()[start..])
}

fn chat_prompt_tokens(
    tokenizer: &Tokenizer,
    config: &leone::ModelConfig,
    turns: &[Turn],
    arguments: &ChatArgs,
) -> Result<Vec<u32>, RuntimeError> {
    let parts = match config.architecture {
        leone::ModelArchitecture::Qwen3 => qwen3_prompt_parts(turns),
        leone::ModelArchitecture::Qwen35 => {
            let profile =
                Qwen35Profile::from_config(config).map_err(RuntimeError::token_callback)?;
            qwen35_prompt_parts(
                turns,
                profile,
                arguments.thinking,
                arguments.reasoning_effort.unwrap_or(ReasoningEffort::XHigh),
            )
        }
        leone::ModelArchitecture::Llama => llama3_prompt_parts(turns),
    };
    prompt_tokens(tokenizer, parts)
}

fn prompt_tokens(
    tokenizer: &Tokenizer,
    parts: Vec<PromptPart<'_>>,
) -> Result<Vec<u32>, RuntimeError> {
    let mut tokens = Vec::new();
    for part in parts {
        match part {
            PromptPart::Special(value) => tokens.push(tokenizer.token_id(value)?),
            PromptPart::Text(value) => tokens.extend(tokenizer.encode_piece(value)?),
        }
    }
    Ok(tokens)
}

fn llama3_prompt_parts(turns: &[Turn]) -> Vec<PromptPart<'_>> {
    let mut parts = Vec::with_capacity(turns.len() * 7 + 5);
    parts.push(PromptPart::Special(LLAMA_BEGIN));
    for turn in turns {
        parts.push(PromptPart::Special(LLAMA_HEADER_START));
        parts.push(PromptPart::Text(turn.role.name()));
        parts.push(PromptPart::Special(LLAMA_HEADER_END));
        parts.push(PromptPart::Text("\n\n"));
        parts.push(PromptPart::Text(&turn.content));
        parts.push(PromptPart::Special(LLAMA_EOT));
    }
    parts.push(PromptPart::Special(LLAMA_HEADER_START));
    parts.push(PromptPart::Text(Role::Assistant.name()));
    parts.push(PromptPart::Special(LLAMA_HEADER_END));
    parts.push(PromptPart::Text("\n\n"));
    parts
}

fn qwen3_prompt_parts(turns: &[Turn]) -> Vec<PromptPart<'_>> {
    let mut parts = Vec::with_capacity(turns.len() * 6 + 3);
    for turn in turns {
        parts.push(PromptPart::Special(IM_START));
        parts.push(PromptPart::Text(turn.role.name()));
        parts.push(PromptPart::Text("\n"));
        parts.push(PromptPart::Text(&turn.content));
        parts.push(PromptPart::Special(IM_END));
        parts.push(PromptPart::Text("\n"));
    }
    parts.push(PromptPart::Special(IM_START));
    parts.push(PromptPart::Text(Role::Assistant.name()));
    parts.push(PromptPart::Text("\n"));
    parts
}

fn qwen35_prompt_parts(
    turns: &[Turn],
    profile: Qwen35Profile,
    thinking: bool,
    effort: ReasoningEffort,
) -> Vec<PromptPart<'_>> {
    let mut parts = Vec::with_capacity(turns.len() * 12 + 12);
    if thinking {
        if let Some(instruction) = profile.reasoning_instruction(effort) {
            parts.extend([
                PromptPart::Special(IM_START),
                PromptPart::Text("system\n"),
                PromptPart::Text(instruction),
                PromptPart::Special(IM_END),
                PromptPart::Text("\n"),
            ]);
        }
    }
    for turn in turns {
        parts.push(PromptPart::Special(IM_START));
        parts.push(PromptPart::Text(turn.role.name()));
        parts.push(PromptPart::Text("\n"));
        if turn.role == Role::Assistant && profile.preserves_prior_reasoning() {
            parts.push(PromptPart::Special(THINK_START));
            parts.push(PromptPart::Text("\n"));
            parts.push(PromptPart::Text(
                turn.reasoning_content.as_deref().unwrap_or(""),
            ));
            parts.push(PromptPart::Text("\n"));
            parts.push(PromptPart::Special(THINK_END));
            parts.push(PromptPart::Text("\n\n"));
        }
        parts.push(PromptPart::Text(turn.content.trim()));
        parts.push(PromptPart::Special(IM_END));
        parts.push(PromptPart::Text("\n"));
    }
    parts.extend([
        PromptPart::Special(IM_START),
        PromptPart::Text("assistant\n"),
        PromptPart::Special(THINK_START),
    ]);
    if thinking {
        parts.push(PromptPart::Text("\n"));
    } else {
        parts.push(PromptPart::Text("\n\n"));
        parts.push(PromptPart::Special(THINK_END));
        parts.push(PromptPart::Text("\n\n"));
    }
    parts
}

#[cfg(test)]
#[path = "chat/qwen35_tests.rs"]
mod qwen35_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use leone::{AdaptiveDrafter, AdaptiveDrafterConfig};

    fn split_byte_chat_runtime() -> Runtime<leone::CpuBackend> {
        let mut tokens = vec!["z".to_owned(); 256];
        for (token, piece) in tokens.iter_mut().zip([
            "Ã", "Ċ", IM_START, IM_END, "ï", "¿", "½", "x", "u", "s", "e", "r", "a", "i", "t", "n",
        ]) {
            *token = piece.to_owned();
        }
        let mut model = tempfile::NamedTempFile::new().unwrap();
        model
            .write_all(&leone::test_support::cpu_fixture::bytes_with_tokens(
                &tokens,
            ))
            .unwrap();
        Runtime::load(leone::CpuBackend::new(), model.path()).unwrap()
    }

    #[test]
    fn chat_flags_keep_explicit_draft_and_repeated_scalars() {
        let args = crate::cli_args::test_flags(
            "-m first --draft 2 --no-draft --no-thinking --model last --seed 4 --seed 9",
        );
        let parsed = parse(&args).unwrap();
        assert_eq!(parsed.model, PathBuf::from("last"));
        assert_eq!(parsed.seed, 9);
        assert!(!parsed.thinking);
        assert!(matches!(parsed.speculation, Speculation::Suffix(_)));
    }

    #[test]
    fn chat_flags_reject_the_first_invalid_value() {
        let error = parse(&["-n", "0", "--tokens", "1"].map(str::to_owned)).unwrap_err();
        assert_eq!(error.to_string(), "chat token count must be nonzero");
        let error = parse(&["--adaptive-draft".to_owned()]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "chat argument is invalid: --adaptive-draft"
        );
    }

    #[test]
    fn chat_text_keeps_a_truncated_character_in_the_next_turn() {
        let mut runtime = split_byte_chat_runtime();
        let arguments =
            parse(&["-m", "model.gguf", "-n", "1", "--no-draft"].map(str::to_owned)).unwrap();
        let interrupted = Arc::new(AtomicBool::new(false));
        let architecture = leone::ModelArchitecture::Qwen3;
        let mut turns = Vec::new();
        let mut stdout = Vec::new();

        for _ in 0..2 {
            run_chat_turn(
                &mut runtime,
                ChatTurnContext {
                    arguments: &arguments,
                    interrupted: &interrupted,
                    architecture,
                    turns: &mut turns,
                    message: "x",
                },
                |_| {},
                &mut stdout,
            )
            .unwrap();
            assert_eq!(turns.last().unwrap().content, "\u{fffd}");
        }
        assert_eq!(turns.len(), 4);
        assert_eq!(
            stdout,
            "Assistant: \u{fffd}\nAssistant: \u{fffd}\n".as_bytes()
        );
        let tokenizer = runtime.model().tokenizer();
        assert_eq!(tokenizer.token_bytes(0).unwrap(), [0xc3]);
        assert!(tokenizer.decode(&[0]).is_err());
    }

    #[test]
    fn chat_text_matches_lossy_utf8_at_every_chunk_split() {
        let samples = [
            "é€🧪".as_bytes(),
            "\u{fffd}é".as_bytes(),
            b"\x80\xe2\x82(X\xf0\x9f\xa7",
            b"X\xe0\x80\x80\xff\xc3",
        ];
        for sample in samples {
            for end in 0..=sample.len() {
                let bytes = &sample[..end];
                let expected = String::from_utf8_lossy(bytes);
                for cuts in 0..(1usize << end.saturating_sub(1)) {
                    let mut stream = Utf8Stream::default();
                    let mut response = String::new();
                    let mut stdout = Vec::new();
                    let mut start = 0;
                    for cut in 1..end {
                        if cuts & (1 << (cut - 1)) != 0 {
                            write_chat_text(
                                &mut stdout,
                                &mut response,
                                stream.push(&bytes[start..cut]),
                            )
                            .unwrap();
                            write_chat_text(&mut stdout, &mut response, stream.push(&[])).unwrap();
                            start = cut;
                        }
                    }
                    write_chat_text(&mut stdout, &mut response, stream.push(&bytes[start..]))
                        .unwrap();
                    write_chat_text(&mut stdout, &mut response, stream.finish()).unwrap();
                    assert!(stream.finish().is_empty());
                    assert_eq!(response, expected, "{bytes:?} with cuts {cuts:b}");
                    assert_eq!(stdout, expected.as_bytes(), "{bytes:?} with cuts {cuts:b}");
                }
            }
        }
    }

    #[test]
    fn chat_text_writes_the_complete_prefix_immediately() {
        let mut stream = Utf8Stream::default();
        let mut response = String::new();
        let mut stdout = Vec::new();
        write_chat_text(&mut stdout, &mut response, stream.push(b"ready\xc3")).unwrap();
        assert_eq!(stdout, b"ready");
        write_chat_text(&mut stdout, &mut response, stream.push(b"\xa9")).unwrap();
        assert_eq!(stdout, "readyé".as_bytes());
        assert_eq!(response, "readyé");
    }

    #[test]
    fn chat_text_propagates_a_failed_final_write() {
        let mut runtime = split_byte_chat_runtime();
        let prompt = runtime.model().tokenizer().encode_piece("x").unwrap();
        let interrupted = Arc::new(AtomicBool::new(false));
        let mut bytes = [0; b"Assistant: ".len()];
        let mut stdout = io::Cursor::new(bytes.as_mut_slice());
        let error = generate_chat_response(
            &mut runtime,
            &prompt,
            GenerateOptions::greedy(1),
            &interrupted,
            &mut stdout,
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::WriteZero
        );
        assert_eq!(&bytes, b"Assistant: ");
    }

    #[test]
    fn chat_text_commits_only_visible_cancelled_replies() {
        struct InterruptOnFlush<'a> {
            bytes: Vec<u8>,
            interrupted: &'a AtomicBool,
            remaining: usize,
        }

        impl Write for InterruptOnFlush<'_> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.bytes.write(buf)
            }

            fn flush(&mut self) -> io::Result<()> {
                if self.remaining == 1 {
                    self.interrupted.store(true, Ordering::Relaxed);
                }
                self.remaining = self.remaining.saturating_sub(1);
                Ok(())
            }
        }

        let mut runtime = split_byte_chat_runtime();
        let arguments =
            parse(&["-m", "model.gguf", "-n", "2", "--no-draft"].map(str::to_owned)).unwrap();
        let interrupted = Arc::new(AtomicBool::new(false));
        for (remaining, text, num_turns) in [(1, "", 0), (2, "\u{fffd}", 2)] {
            let mut stdout = InterruptOnFlush {
                bytes: Vec::new(),
                interrupted: &interrupted,
                remaining,
            };
            let mut turns = Vec::new();
            run_chat_turn(
                &mut runtime,
                ChatTurnContext {
                    arguments: &arguments,
                    interrupted: &interrupted,
                    architecture: leone::ModelArchitecture::Qwen3,
                    turns: &mut turns,
                    message: "x",
                },
                |_| {},
                &mut stdout,
            )
            .unwrap();
            assert_eq!(stdout.bytes, format!("Assistant: {text}\n").as_bytes());
            assert_eq!(turns.len(), num_turns);
            assert_eq!(
                turns.last().map(|turn| turn.content.as_str()),
                (!text.is_empty()).then_some(text)
            );
        }
    }

    #[test]
    fn explicit_chat_draft_overrides_the_adaptive_default() {
        let arguments = ["-m", "model.gguf", "--draft", "2"].map(str::to_owned);
        assert!(matches!(
            parse(&arguments).unwrap().speculation,
            Speculation::Suffix(_)
        ));
        let arguments = ["-m", "model.gguf", "--no-draft"].map(str::to_owned);
        assert_eq!(
            parse(&arguments).unwrap().speculation,
            Speculation::Disabled
        );
    }

    #[test]
    fn renders_the_qwen3_no_tools_template() {
        let turns = [
            Turn {
                role: Role::User,
                content: "Hello".to_owned(),
                reasoning_content: None,
            },
            Turn {
                role: Role::Assistant,
                content: "Hi".to_owned(),
                reasoning_content: None,
            },
            Turn {
                role: Role::User,
                content: "Continue".to_owned(),
                reasoning_content: None,
            },
        ];
        let rendered = qwen3_prompt_parts(&turns)
            .into_iter()
            .map(|part| match part {
                PromptPart::Special(value) | PromptPart::Text(value) => value,
            })
            .collect::<String>();
        assert_eq!(
            rendered,
            "<|im_start|>user\nHello<|im_end|>\n\
             <|im_start|>assistant\nHi<|im_end|>\n\
             <|im_start|>user\nContinue<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn renders_the_llama3_no_tools_template() {
        let turns = [Turn {
            role: Role::User,
            content: "Hello".to_owned(),
            reasoning_content: None,
        }];
        let rendered = llama3_prompt_parts(&turns)
            .into_iter()
            .map(|part| match part {
                PromptPart::Special(value) | PromptPart::Text(value) => value,
            })
            .collect::<String>();
        assert_eq!(
            rendered,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n\
             Hello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn parses_chat_defaults() {
        let parsed = parse(&["-m".to_owned(), "model.gguf".to_owned()]).unwrap();
        assert_eq!(parsed.model, PathBuf::from("model.gguf"));
        assert_eq!(parsed.tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(parsed.backend, default_backend());
        assert_eq!(parsed.kv_cache_dtype, None);
        assert_eq!(parsed.sampler, Sampler::greedy());
        assert_eq!(parsed.penalties, Penalties::none());
        assert_eq!(parsed.seed, 0);
        assert_eq!(
            parsed.speculation,
            Speculation::Adaptive(AdaptiveDrafter::new(AdaptiveDrafterConfig::default()))
        );
        assert!(!parsed.eager_decode);
        assert!(parsed.thinking);
        assert_eq!(parsed.reasoning_effort, None);
    }

    #[test]
    fn rejects_zero_generation_length() {
        assert!(parse(&[
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "-n".to_owned(),
            "0".to_owned(),
        ])
        .is_err());
    }

    #[test]
    fn chat_preserves_explicit_plan_flags() {
        let parsed =
            parse(&["-m", "model.gguf", "--kv", "f16", "--eager-decode"].map(str::to_owned))
                .expect("chat arguments with plan flags");
        assert_eq!(parsed.kv_cache_dtype, Some(KvCacheDtype::F16));
        assert!(parsed.eager_decode);
    }
}
