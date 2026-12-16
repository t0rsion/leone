use std::{env, fs, path::Path, process::Command};

const REFERENCE_COMMIT: &str = "5b6d8736";

fn output(command: &mut Command) -> String {
    let result = command.output().expect("could not run build command");
    assert!(
        result.status.success(),
        "{command:?} failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).expect("build command output is not UTF-8")
}

fn extract(root: &Path, file: &str, variable: &str) -> String {
    let object = format!("{REFERENCE_COMMIT}:crates/leone/src/{file}");
    let source = output(
        Command::new("git")
            .current_dir(root)
            .args(["show", &object]),
    );
    let blob = output(
        Command::new("git")
            .current_dir(root)
            .args(["rev-parse", &object]),
    );
    println!("cargo:rustc-env={variable}={}", blob.trim());
    source
}

fn function<'a>(source: &'a str, name: &str) -> &'a str {
    let start = source
        .find(&format!("\nfn {name}("))
        .expect("missing pinned function")
        + 1;
    let end = source[start..].find("\n}\n").expect("missing function end") + start + 3;
    &source[start..end]
}

fn references(tests: &str) -> String {
    let mut result = String::new();
    for name in ["reference_distribution", "reference_scaled_distribution"] {
        result.push_str("pub ");
        result.push_str(function(tests, name));
    }
    for line in tests.lines().filter(|line| line.starts_with("fn oracle_")) {
        let name = line.strip_prefix("fn ").unwrap().split('(').next().unwrap();
        result.push_str("pub ");
        let extracted = function(tests, name);
        if name == "oracle_order" {
            result.push_str(&extracted.replacen(
                "fn oracle_order(",
                "fn oracle_selection_order(",
                1,
            ));
        } else {
            result.push_str(extracted);
        }
    }
    let tolerance = tests
        .split_once("if worst > ")
        .expect("missing FP64 tolerance")
        .1
        .split_whitespace()
        .next()
        .unwrap();
    tolerance.parse::<f64>().expect("invalid FP64 tolerance");
    result.push_str(&format!("pub const FP64_TOLERANCE: f64 = {tolerance};\n"));
    result
}

fn sampler_module(source: &str, out: &Path) -> String {
    let source = source.split("\n#[cfg(test)]").next().unwrap();
    let mut source = source
        .split_inclusive('\n')
        .filter(|line| !line.starts_with("//!"))
        .collect::<String>();
    for module in ["cr_exp", "cr_log", "exact_sum"] {
        source = source.replace(
            &format!("mod {module};"),
            &format!(
                "#[path = {:?}]\nmod {module};",
                out.join(format!("{module}.rs"))
            ),
        );
    }
    source
}

fn main() {
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap();
    let root = Path::new(&manifest).join("../..");
    let out = env::var("OUT_DIR").unwrap();
    let out = Path::new(&out);
    let sampler = extract(&root, "sampler.rs", "E4_REFERENCE_BLOB");
    let tests = extract(&root, "sampler/tests.rs", "E4_REFERENCE_TESTS_BLOB");
    for (module, variable) in [
        ("cr_exp", "E4_REFERENCE_CR_EXP_BLOB"),
        ("cr_log", "E4_REFERENCE_CR_LOG_BLOB"),
        ("exact_sum", "E4_REFERENCE_EXACT_SUM_BLOB"),
    ] {
        let source = extract(&root, &format!("sampler/{module}.rs"), variable);
        fs::write(out.join(format!("{module}.rs")), source).unwrap();
    }
    let source = sampler_module(&sampler, out) + &references(&tests);
    fs::write(out.join("reference_sampler.rs"), source).unwrap();
    let rustc = output(Command::new(env::var("RUSTC").expect("RUSTC is missing")).arg("-V"));
    println!("cargo:rustc-env=E4_REFERENCE_COMMIT={REFERENCE_COMMIT}");
    println!("cargo:rustc-env=E4_RUSTC={}", rustc.trim());
    println!("cargo:rerun-if-changed=build.rs");
}
