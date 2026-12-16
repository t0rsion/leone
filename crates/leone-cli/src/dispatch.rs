use super::*;

type Command = fn(&[String]) -> Result<(), Box<dyn Error>>;

/// Commands that receive every argument after their name.
const COMMANDS: [(&str, Command); 13] = [
    ("chat", chat::run),
    ("doctor", doctor::run),
    ("sessions", sessions::run),
    ("audit", audit::run),
    ("pull", registry::pull),
    ("run", registry::run),
    ("fit", registry::fit),
    ("models", registry::list),
    ("serve", server::run),
    ("eval", eval::run),
    ("quality", quality::run),
    ("tune", dispatch_tune),
    ("generate", |rest| generate_text(parse_generate(rest)?)),
];

pub(super) fn dispatch(arguments: &[String]) -> Result<bool, Box<dyn Error>> {
    if dispatch_display(arguments) || dispatch_subcommand_help(arguments) {
        return Ok(true);
    }
    let [command, rest @ ..] = arguments else {
        return Ok(false);
    };
    if let Some((_, run)) = COMMANDS.iter().find(|(name, _)| *name == command.as_str()) {
        run(rest)?;
        return Ok(true);
    }
    dispatch_subcommand(command, rest)
}

fn dispatch_subcommand(command: &str, rest: &[String]) -> Result<bool, Box<dyn Error>> {
    let result = match (command, rest) {
        ("inspect", [plan, options @ ..]) if plan == "plan" => dispatch_plan_inspection(options),
        ("gguf", [inspect, path]) if inspect == "inspect" => inspect_gguf(Path::new(path)),
        ("bench", [branches, options @ ..]) if branches == "branches" => {
            bench_branches::run(options)
        }
        ("bench", options) => dispatch_bench(options),
        ("receipt", [verify, path]) if verify == "verify-response" => {
            server::verify_response_receipt(Path::new(path))
        }
        _ => return Ok(false),
    };
    result?;
    Ok(true)
}

fn dispatch_display(arguments: &[String]) -> bool {
    if arguments.is_empty() {
        print_version();
        return true;
    }
    let [argument] = arguments else {
        return false;
    };
    dispatch_display_flag(argument)
}

fn dispatch_display_flag(argument: &str) -> bool {
    match argument {
        "--version" | "-V" => print_version(),
        "--help" | "-h" => print_help(),
        "--build-info" => build_info::print(),
        _ => return false,
    }
    true
}

#[cfg(feature = "cuda")]
fn dispatch_tune(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    execution_plan::tune(arguments)
}

#[cfg(not(feature = "cuda"))]
fn dispatch_tune(_arguments: &[String]) -> Result<(), Box<dyn Error>> {
    Err(invalid_data("tune requires a CUDA-enabled build").into())
}

#[cfg(feature = "cuda")]
fn dispatch_plan_inspection(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    execution_plan::inspect(arguments)
}

#[cfg(not(feature = "cuda"))]
fn dispatch_plan_inspection(_arguments: &[String]) -> Result<(), Box<dyn Error>> {
    Err(invalid_data("inspect plan requires a CUDA-enabled build").into())
}

#[cfg(feature = "cuda")]
fn dispatch_bench(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    run_bench(parse_bench(arguments)?)
}

#[cfg(not(feature = "cuda"))]
fn dispatch_bench(_arguments: &[String]) -> Result<(), Box<dyn Error>> {
    Err(invalid_data("bench requires a CUDA-enabled build").into())
}
