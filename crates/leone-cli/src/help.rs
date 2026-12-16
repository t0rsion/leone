use super::{
    audit, bench_branches, default_backend, sessions, BackendChoice, DEFAULT_PREFILL_CHUNK_TOKENS,
    VERSION,
};
use std::fmt;
use std::io::{self, Write};

const QUALITY_USAGE: &str = "quality --oracle <f32> --subject <f32> --tokens <u32le> --oracle-model <gguf> --subject-model <gguf> [--score-row-first <i> --score-row-last <i>] [--temperature <t> [--top-p <p>] [--top-k <k>] [--min-p <p>]]";

pub(super) fn dispatch_subcommand_help(arguments: &[String]) -> bool {
    let Some((command, rest)) = arguments.split_first() else {
        return false;
    };
    let Some(help_index) = rest
        .iter()
        .position(|argument| argument == "--help" || argument == "-h")
    else {
        return false;
    };
    let subcommand = rest[..help_index].first().map(String::as_str);
    match (command.as_str(), subcommand) {
        ("bench", Some("branches")) => print_text(format_args!("{}", bench_branches::HELP)),
        ("inspect", Some("plan")) => print_usage(
            "inspect plan <json>",
            "Validate and show a CUDA execution plan",
        ),
        (command, _) => return dispatch_primary_help(command),
    }
    true
}

fn dispatch_primary_help(command: &str) -> bool {
    match command {
        "chat" => print_chat_help(),
        "doctor" => print_doctor_help(),
        "serve" => print_serve_help(),
        "sessions" => print_text(format_args!("{}", sessions::HELP)),
        "generate" => print_generate_help(),
        "eval" => print_eval_help(),
        "run" => print_run_help(),
        "audit" => print_text(format_args!("{}", audit::HELP)),
        _ => return dispatch_usage_help(command),
    }
    true
}

fn dispatch_usage_help(command: &str) -> bool {
    let entries = [
        (
            "pull",
            "pull <model> [--drafter <name>] [--registry <toml>]",
            "Download SHA-checked registry artifacts",
        ),
        (
            "fit",
            "fit <model> --drafter <name> --context <tokens> [--feature-chunk <tokens>] [--verify-width <tokens>] [--budget-bytes <bytes>] [--json] [--registry <toml>]",
            "Report the draft memory plan and unresolved target costs",
        ),
        (
            "models",
            "models [--local] [--registry <toml>]",
            "List registry models or show local cache status with --local",
        ),
        (
            "quality",
            QUALITY_USAGE,
            "Compare raw logits. With --temperature, also compare draws at each fixed position",
        ),
        (
            "tune",
            "tune -m <gguf> [--out <json>] [options]",
            "Search CUDA execution plan candidates",
        ),
        ("inspect", "inspect plan <json>", "Inspect a CUDA execution plan"),
        (
            "receipt",
            "receipt verify-response <json>",
            "Verify a signed response receipt",
        ),
        ("gguf", "gguf inspect <file>", "Inspect GGUF metadata and tensor storage"),
        ("bench", "bench [options]", "Measure the CUDA benchmark workload"),
    ];
    let Some((_, usage, description)) = entries.into_iter().find(|(name, _, _)| *name == command)
    else {
        return false;
    };
    print_usage(usage, description);
    true
}

fn print_usage(usage: &str, description: &str) {
    print_text(format_args!("Usage: leone {usage}\n{description}.\n"));
}

fn print_text(text: fmt::Arguments<'_>) {
    match io::stdout().lock().write_fmt(text) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => {}
        Err(error) => panic!("failed printing to stdout: {error}"),
    }
}

fn print_chat_help() {
    let backend = default_backend_name();
    print_text(format_args!(
        "Usage: leone chat -m <gguf> [options]
Run an interactive text chat.
  -m, --model <gguf>    Load the model
  -n, --tokens <n>      Set the maximum response length. Default: 512
  --backend cuda|cpu|metal  Select the execution backend. Default: {backend}
  --eager-decode       Disable decode graph replay
  --no-thinking        Close Qwen3.5 reasoning before the response
  --reasoning-effort xhigh|medium|low  Set Qwen3.8-27B reasoning effort
  --kv q8|f16|f32      Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>        Load a CUDA execution plan. CUDA backend only
  --temp, --temperature <t> Scale logits by 1/t
  --seed <n>           Seed the sampler. Default: 0
  --top-k <n>          Keep the n highest-probability tokens
  --top-p <p>          Keep the smallest set covering mass p
  --min-p <p>          Keep tokens above p times the highest
  --top-a <a>          Keep tokens above a times the highest squared
  --tfs <z>            Tail-free sampling
  --typical <p>        Locally typical sampling
  --epsilon <e>        Keep tokens above a probability floor
  --eta <e>            Use an entropy-relaxed probability floor
  --min-k <tau>        Keep raw logits at the sharpest drop
  --top-n-sigma <n>    Keep raw logits within n deviations
  --repeat-penalty <r> Apply repetition scaling to seen logits
  --presence-penalty <p> Subtract once from any seen token
  --frequency-penalty <f> Subtract once per earlier occurrence
  --penalty-window <n> Tokens of history considered
  --dry-multiplier <m> Enable the repeated-suffix penalty
  --dry-base <b>      Set DRY growth per matching token
  --dry-allowed-length <n> Set the free match length
  --dry-window <n>    Set the history searched by DRY
  --draft <n>         Propose n tokens per step by suffix match
  --adaptive-draft    Select a proposal from measured rounds
  --no-draft          Disable adaptive speculation
"
    ));
}

fn print_run_help() {
    print_text(format_args!(
        "Usage: leone run <model> [--serve] [options]
Run a registry model.
  --registry <toml>   Select a model registry
  --drafter <name>    Select a trained drafter (execution unavailable)
  --serve             Start the local OpenAI-compatible server
  Without --serve, options match `leone chat --help`.
  With --serve, options match `leone serve --help`.
  The selected registry entry supplies the verified model path.
"
    ));
}

fn print_doctor_help() {
    print_text(format_args!(
        "Usage: leone doctor [-m <gguf>] [--backend cpu|cuda|metal] [--probe]
Check platform, backend, and model metadata.
  -m, --model <gguf>    Inspect model metadata
  --backend cpu|cuda|metal  Select the probe backend
  --probe               Load model weights with the selected backend
"
    ));
}

fn print_serve_help() {
    let backend = default_backend_name();
    print_text(format_args!(
        "Usage: leone serve -m <gguf> [options]
Start the local OpenAI-compatible server.
  --backend cuda|cpu|metal  Select the execution backend. Default: {backend}
  --bind <address>      Listen address. Default: 127.0.0.1:8080
  --sessions <n>        Limit for each: admitted requests and resident idle sessions. Default: 2
  --context-limit <n>   Per-session context bound
  --prefill-chunk <n>   Prompt tokens per scheduler chunk
  --batch-size <n>      Maximum requests per decode pass. Default: min(8, backend maximum)
  --hibernated-sessions <n> Maximum host sessions. Default: 8
  --kv q8|f16|f32       Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>         Load a CUDA execution plan. CUDA backend only
  --receipt-dir <path>  Enable signed response receipts in <path>. Default: off
  --audit-digests       Bind each choice to per-token logit digests. Requires receipts. Serial decode copies logits to the host
  --signing-key <path> Enable receipts signed by this 32-byte Ed25519 key file
  --session-store <path> Persist model-bound session replay state. Hashes the model at startup
  --memory-budget-bytes <auto|bytes>  Backend allocation limit
  --host-memory-budget-bytes <auto|bytes>  Host snapshot limit
  --kv-reservation-budget-bytes <auto|bytes>  Logical KV limit
  --allow-remote        Permit a non-loopback listen address
  --max-connections <n> Bound socket workers. Default: 64
  --max-connections-per-client <n> Bound one client IP. Default: 4
  --max-pending-requests <n> Bound the engine request queue. Default: 64
  --max-output-bytes <n> Bound each response queue. Default: 262144
  --request-timeout-ms <n> Bound request and service time. Default: 30000
  --cors-origin <origin> Allow one explicit browser origin. Repeatable
  --proxy-origin <origin> Allow the origin at a trusted proxy boundary
  --trusted-proxy <ip> Trust X-Forwarded-For from one proxy IP. Repeatable
"
    ));
}

fn print_generate_help() {
    let backend = default_backend_name();
    print_text(format_args!(
        "Usage: leone generate -m <gguf|registry-id> -p <prompt> -n <tokens> [options]
Generate text from a raw prompt without a chat template.
Registry IDs require a cached model. Run leone pull <registry-id> first.
  --backend cuda|cpu|metal  Select the execution backend. Default: {backend}
  --json-object         Write one JSON object to stdout. Requires a positive -n and no drafting.
                        An incomplete object leaves stdout empty and returns an error.
  --profile-decode      Profile CUDA steady-state decode. CUDA backend only
  --eager-decode        Disable decode graph replay
  --kv q8|f16|f32       Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>         Load a CUDA execution plan. CUDA backend only
  --debug-tokens <file> Write generated token IDs as JSON
  --debug-logits <file> Write the top five logits for each token
  --seed <n>            Seed the sampler. Default: 0
  --draft <n>           Propose n tokens per step by suffix match
  --adaptive-draft     Select a point proposal and width from measured rounds
  --correctable         Select a distribution proposal and width from measured rounds
  --temp <t>            Scale logits by 1/t
  --top-k <n>           Keep the n highest-probability tokens
  --top-p <p>           Keep the smallest set covering mass p
  --repeat-penalty <r>  Apply sign-aware scaling to seen logits
  --presence-penalty <p> Subtract once from any seen token
  --frequency-penalty <f> Subtract once per earlier occurrence
"
    ));
}

fn print_eval_help() {
    print_text(format_args!(
        "Usage: leone eval -m <gguf> (--corpus <text> --token-limit <n>|--tokens <bin>) [options]
Evaluate model logits.
  --backend cuda|cpu|metal|cpu-q8_1  Select the execution backend
  --tokens-out <file>   Write token IDs
  --logits <file>       Write logits
  --metadata <file>     Write execution and artifact metadata
  --window <tokens>     Set the overlapping evaluation window. Default: 512
  --position-limit <n>  Score only the first n positions from --tokens
  --prefill-chunk <n>   Set the chunk size for corpus evaluation
"
    ));
}

pub(super) fn print_version() {
    println!("leone {VERSION}");
}

fn default_backend_name() -> &'static str {
    match default_backend() {
        BackendChoice::Cpu => "cpu",
        BackendChoice::Cuda => "cuda",
        BackendChoice::Metal => "metal",
    }
}

pub(super) fn print_help() {
    let backend = default_backend_name();
    print_text(format_args!(
        "leone {VERSION}

Usage:
  leone --build-info    Print source provenance for this executable
  leone
  leone chat -m <gguf> [options]
  leone doctor [-m <gguf>] [--backend cpu|cuda|metal] [--probe]
  leone pull <model> [--drafter <name>] [--registry <toml>]
  leone run <model> [--serve] [options]
  leone fit <model> --drafter <name> --context <tokens> --feature-chunk <tokens> --verify-width <tokens> [--json]
  leone models [--local] [--registry <toml>]
  leone serve -m <gguf> [options]
  leone sessions inspect|forget <id> [--server <address>]
  leone generate -m <gguf|registry-id> -p <prompt> -n <tokens> [options]
  leone eval -m <gguf> (--corpus <text> --token-limit <n>|--tokens <bin>) [options]
  leone audit check -m <gguf|registry-id> <directory> | <audit.json>...
  leone audit -m <gguf> --receipt <json> --kind served-output|replay [options]
  leone {QUALITY_USAGE}
  leone tune -m <gguf> [--out <json>] [options]
  leone inspect plan <json>
  leone bench branches -m <gguf> [--backend cuda|cpu|metal] [options]
  leone bench [--prefill-context <tokens>] [options]
  leone receipt verify-response <json>
  leone gguf inspect <file>

Chat options:
  -n, --tokens <n>     Set the maximum response length. Default: 512
  --backend cuda|cpu|metal   Select the execution backend. Default: {backend}
  --eager-decode       Disable decode graph replay
  --kv q8|f16|f32      Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>         Load a CUDA execution plan. CUDA backend only

Serve options:
  --backend cuda|cpu|metal  Select the execution backend. Default: {backend}
  --bind <address>      Listen address. Default: 127.0.0.1:8080
  --sessions <n>        Limit for each: admitted requests and resident idle sessions. Default: 2
  --context-limit <n>   Per-session context bound. Default: model context.
  --prefill-chunk <n>   Prompt tokens per scheduler chunk. Default: plan or 4096.
  --batch-size <n>      Maximum requests per decode pass. Default: min(8, backend maximum)
  --hibernated-sessions <n> Maximum host sessions. Default: 8
  --memory-budget-bytes <auto|bytes>  Backend allocation limit
  --host-memory-budget-bytes <auto|bytes>  Host snapshot limit
  --kv-reservation-budget-bytes <auto|bytes>  Logical KV limit
  --kv q8|f16|f32      Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>         Load a CUDA execution plan. CUDA backend only
  --receipt-dir <path> Enable signed response receipts in <path>. Default: off
  --signing-key <path> Enable receipts signed by this 32-byte Ed25519 key file
  --session-store <path> Persist model-bound session replay state
  --allow-remote        Permit a non-loopback listen address
  --max-connections <n> Bound socket workers. Default: 64
  --max-connections-per-client <n> Bound one client IP. Default: 4
  --max-pending-requests <n> Bound engine request queue. Default: 64
  --max-output-bytes <n> Bound each response queue. Default: 262144
  --request-timeout-ms <n> Bound request read, write, and service time. Default: 30000
  --cors-origin <origin> Allow one explicit browser origin. Repeatable
  --proxy-origin <origin> Allow the origin at a configured trusted proxy boundary
  --trusted-proxy <ip> Trust X-Forwarded-For from one proxy IP. Repeatable

Generate options:
  --backend cuda|cpu|metal    Select the execution backend. Default: {backend}
  --json-object         Write one complete JSON object to stdout
  --profile-decode      Profile CUDA steady-state decode. CUDA backend only
  --eager-decode        Disable decode graph replay
  --kv q8|f16|f32       Select KV cache storage. Metal supports f16 only. Default: f16
  --plan <json>          Load a CUDA execution plan. CUDA backend only
  --debug-tokens <file> Write generated token IDs as JSON
  --debug-logits <file> Write the top five logits for each token
  --seed <n>            Seed the sampler. Default: 0
  --draft <n>           Propose n tokens per step by suffix match
  --adaptive-draft      Select a point proposal and width from measured rounds
  --correctable         Select a distribution proposal and width from measured rounds

Sampling options. Truncation stages apply in the order given:
  --temp <t>            Scale logits by 1/t. Default: greedy
  --top-k <n>           Keep the n highest-probability tokens
  --top-p <p>           Keep the smallest set covering mass p
  --min-p <m>           Keep tokens above m times the highest
  --top-a <a>           Keep tokens above a times the highest squared
  --tfs <z>             Tail-free sampling on the second derivative
  --typical <p>         Locally typical sampling to mass p
  --epsilon <e>         Keep tokens with probability at least e
  --eta <e>             Entropy-relaxed probability floor
  --min-k <tau>         Keep the top k raw logits at the sharpest drop
  --top-n-sigma <n>     Keep raw logits within n deviations of the peak


Penalty options. These rewrite logits from the decode history,
before any truncation stage:
  --repeat-penalty <r>  Apply sign-aware scaling to seen logits. 1.0 is off
  --presence-penalty <p> Subtract once from any seen token
  --frequency-penalty <f> Subtract once per earlier occurrence
  --penalty-window <n>  Tokens considered. Zero disables. Default: 64
  --dry-multiplier <m>  Enable the repeated-suffix penalty. 0.0 is off
  --dry-base <b>        Growth per token of match. Default: 1.75
  --dry-allowed-length <n> Free match length. Default: 2
  --dry-window <n>      Tokens of history searched. Default: 64

Temperature applies before every stage except --min-k and
--top-n-sigma, which read the raw logits and are temperature invariant.

Bench options:
  --prefill-context <n> Measure TTFT for an additional prompt length
  --prefill-chunk <n>   Set the position block size. Default: {DEFAULT_PREFILL_CHUNK_TOKENS}.
                        Lower it when memory is tight: the workspace
                        grows with the block and with the prompt.
  --eager-decode        Disable decode graph replay
  --kv q8|f16|f32       Select KV cache storage. Default: f16

Eval options:
  --tokens-out <file>   Write shared little-endian u32 token IDs
  --logits <file>       Write row-major little-endian f32 logits
  --metadata <file>     Write execution and artifact metadata
  --backend cuda|cpu|metal|cpu-q8_1
                         Select the execution backend. Default: {backend}
  --window <tokens>     Set the overlapping evaluation window. Default: 512
  --position-limit <n> Score only the first n positions from --tokens
"
    ));
}
