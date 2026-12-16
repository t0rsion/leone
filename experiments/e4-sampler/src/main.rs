mod cases;
mod exact;
mod fp64;
mod fuzz;
mod input;
mod receipt;
mod reference;
mod timing;

use serde_json::json;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn run() -> Result<bool> {
    let options = input::Options::parse()?;
    let mut rows = input::Rows::open(&options)?;
    let receipt = assemble(&options, &mut rows)?;
    receipt::write(&options.out, &receipt)?;
    println!(
        "E4 receipt: {}\n{}",
        receipt::file_name(&options.out),
        serde_json::to_string(&receipt["verdict"])?
    );
    Ok(receipt["verdict"]["identical"].as_bool().unwrap()
        && receipt["fp64_oracle"]["pass"].as_bool().unwrap())
}

fn assemble(options: &input::Options, rows: &mut input::Rows) -> Result<serde_json::Value> {
    let source = receipt::source()?;
    let input = receipt::input(options, rows)?;
    let hardware = receipt::hardware();
    let (exactness, fp64_oracle, identical) = exact::run(rows, options)?;
    let before = receipt::clocks(&hardware)?;
    let timing = timing::run(rows, options)?;
    let after = receipt::clocks(&hardware)?;
    let mut verdict = receipt::verdict(identical, &timing);
    verdict["fp64_oracle_pass"] = fp64_oracle["pass"].clone();
    if fp64_oracle["pass"] == false {
        verdict["pass"] = json!(false);
    }
    let result = json!({"schema": "leone-v0.5-experiment-e4-1", "experiment": "E4",
        "command": receipt::command(), "source": source, "hardware": hardware,
        "clocks": {"before": before, "after": after}, "input": input,
        "exactness": exactness, "fp64_oracle": fp64_oracle,
        "timing": timing, "verdict": verdict});
    Ok(result)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("e4-sampler: {error}");
            std::process::exit(2);
        }
    }
}
