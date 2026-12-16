use crate::cli_args::{flag_value, invalid_data_error};
use leone::{
    AdaptiveDrafter, AdaptiveDrafterConfig, Penalties, PenaltyWindow, Sampler, Speculation,
    SuffixDrafter, Temperature, Truncation,
};
use std::io;
use std::num::NonZeroUsize;

#[derive(Debug)]
pub(crate) struct SamplingArgs {
    pub(crate) sampler: Sampler,
    pub(crate) penalties: Penalties,
    pub(crate) seed: u64,
}

impl Default for SamplingArgs {
    fn default() -> Self {
        Self {
            sampler: Sampler::greedy(),
            penalties: Penalties::none(),
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum SamplingCommand {
    Chat,
    Generate,
}

pub(crate) fn parse_sampling(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
    command: SamplingCommand,
) -> Result<bool, io::Error> {
    Ok(parse_sampling_control(parsed, arguments, index)?
        || parse_truncation(parsed, arguments, index, command)?
        || parse_penalties(parsed, arguments, index)?)
}

pub(crate) fn parse_draft_flag(
    draft: &mut Option<NonZeroUsize>,
    arguments: &[String],
    index: &mut usize,
    command: SamplingCommand,
) -> Result<bool, io::Error> {
    if arguments[*index] != "--draft" {
        return Ok(false);
    }
    *draft = Some(parse_positive_count(
        flag_value(arguments, index)?,
        "draft length",
        command,
    )?);
    Ok(true)
}

fn parse_positive_count(
    value: &str,
    label: &str,
    command: SamplingCommand,
) -> Result<NonZeroUsize, io::Error> {
    let count = value
        .parse::<usize>()
        .map_err(|_| invalid_data_error(format!("{label} is invalid: {value}")))?;
    NonZeroUsize::new(count).ok_or_else(|| match command {
        SamplingCommand::Chat => invalid_data_error(format!("{label} is invalid: {value}")),
        SamplingCommand::Generate => {
            invalid_data_error(format!("{label} must be greater than zero"))
        }
    })
}

pub(crate) fn build_speculation(
    draft: Option<NonZeroUsize>,
    adaptive_draft: bool,
) -> Result<Speculation, io::Error> {
    match draft {
        Some(proposal) => SuffixDrafter::new(
            NonZeroUsize::new(16).expect("sixteen is nonzero"),
            NonZeroUsize::new(4).expect("four is nonzero"),
            proposal,
        )
        .map(Speculation::Suffix)
        .map_err(|error| invalid_data_error(error.to_string())),
        None if adaptive_draft => Ok(Speculation::Adaptive(AdaptiveDrafter::new(
            AdaptiveDrafterConfig::default(),
        ))),
        None => Ok(Speculation::Disabled),
    }
}

fn parse_sampling_control(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    if parse_temperature(parsed, arguments, index)? {
        return Ok(true);
    }
    parse_seed(parsed, arguments, index)
}

fn parse_temperature(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    if arguments[*index] != "--temp" && arguments[*index] != "--temperature" {
        return Ok(false);
    }
    parsed.sampler.temperature = Temperature::Scaled(parse_f64(arguments, index, "--temp")?);
    Ok(true)
}

fn parse_seed(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    if arguments[*index] != "--seed" {
        return Ok(false);
    }
    let value = flag_value(arguments, index)?;
    parsed.seed = value
        .parse()
        .map_err(|_| invalid_data_error(format!("seed is invalid: {value}")))?;
    Ok(true)
}

fn parse_truncation(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
    command: SamplingCommand,
) -> Result<bool, io::Error> {
    let flag = arguments[*index].as_str();
    let truncation = if flag == "--top-k" {
        Truncation::TopK(parse_positive_count(
            flag_value(arguments, index)?,
            "top-k",
            command,
        )?)
    } else {
        let Some(constructor) = truncation_constructor(flag) else {
            return Ok(false);
        };
        constructor(parse_f64(arguments, index, flag)?)
    };
    parsed.sampler.truncations.push(truncation);
    Ok(true)
}

fn truncation_constructor(flag: &str) -> Option<fn(f64) -> Truncation> {
    match flag {
        "--top-p" => Some(Truncation::TopP),
        "--min-p" => Some(Truncation::MinP),
        "--top-a" => Some(Truncation::TopA),
        "--min-k" => Some(Truncation::MinK),
        "--top-n-sigma" => Some(Truncation::TopNSigma),
        "--tfs" => Some(Truncation::TailFree),
        "--typical" => Some(Truncation::Typical),
        "--epsilon" => Some(Truncation::Epsilon),
        "--eta" => Some(Truncation::Eta),
        _ => None,
    }
}

fn parse_penalties(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    Ok(parse_penalty_values(parsed, arguments, index)?
        || parse_penalty_window(parsed, arguments, index)?
        || parse_dry_sizes(parsed, arguments, index)?)
}

fn parse_penalty_values(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    let flag = arguments[*index].as_str();
    let field = match flag {
        "--repeat-penalty" => &mut parsed.penalties.repetition,
        "--presence-penalty" => &mut parsed.penalties.presence,
        "--frequency-penalty" => &mut parsed.penalties.frequency,
        "--dry-multiplier" => &mut parsed.penalties.dry.multiplier,
        "--dry-base" => &mut parsed.penalties.dry.base,
        _ => return Ok(false),
    };
    *field = parse_f64(arguments, index, flag)?;
    Ok(true)
}

fn parse_penalty_window(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    if arguments[*index] != "--penalty-window" {
        return Ok(false);
    }
    let value = flag_value(arguments, index)?;
    let value = value
        .parse()
        .map_err(|_| invalid_data_error(format!("penalty window is invalid: {value}")))?;
    parsed.penalties.window = PenaltyWindow::from_size(value);
    Ok(true)
}

fn parse_dry_sizes(
    parsed: &mut SamplingArgs,
    arguments: &[String],
    index: &mut usize,
) -> Result<bool, io::Error> {
    let (field, label) = match arguments[*index].as_str() {
        "--dry-allowed-length" => (
            &mut parsed.penalties.dry.allowed_length,
            "DRY allowed length",
        ),
        "--dry-window" => (&mut parsed.penalties.dry.window, "DRY window"),
        _ => return Ok(false),
    };
    let value = flag_value(arguments, index)?;
    *field = value
        .parse()
        .map_err(|_| invalid_data_error(format!("{label} is invalid: {value}")))?;
    Ok(true)
}

fn parse_f64(arguments: &[String], index: &mut usize, flag: &str) -> Result<f64, io::Error> {
    let value = flag_value(arguments, index)?;
    let parsed = value
        .parse::<f64>()
        .map_err(|_| invalid_data_error(format!("{flag} is invalid: {value}")))?;
    if !parsed.is_finite() {
        return Err(invalid_data_error(format!(
            "{flag} must be finite: {value}"
        )));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_preserves_truncation_order_and_penalty_fields() {
        let values = arguments(&[
            "--min-p",
            "0.1",
            "--top-k",
            "2",
            "--temp",
            "0.8",
            "--seed",
            "42",
            "--repeat-penalty",
            "1.2",
            "--dry-base",
            "1.5",
            "--dry-window",
            "64",
        ]);
        let mut parsed = SamplingArgs::default();
        let mut index = 0;
        while index < values.len() {
            assert!(
                parse_sampling(&mut parsed, &values, &mut index, SamplingCommand::Chat).unwrap()
            );
            index += 1;
        }
        assert_eq!(parsed.sampler.temperature, Temperature::Scaled(0.8));
        assert_eq!(
            parsed.sampler.truncations,
            vec![
                Truncation::MinP(0.1),
                Truncation::TopK(NonZeroUsize::new(2).unwrap())
            ]
        );
        assert_eq!(parsed.seed, 42);
        assert_eq!(parsed.penalties.repetition, 1.2);
        assert_eq!(parsed.penalties.dry.base, 1.5);
        assert_eq!(parsed.penalties.dry.window, 64);
    }

    #[test]
    fn preserves_command_specific_draft_errors() {
        assert_eq!(
            parse_positive_count("0", "draft length", SamplingCommand::Chat)
                .unwrap_err()
                .to_string(),
            "draft length is invalid: 0"
        );
        assert_eq!(
            parse_positive_count("0", "draft length", SamplingCommand::Generate)
                .unwrap_err()
                .to_string(),
            "draft length must be greater than zero"
        );
    }

    fn arguments(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn preserves_command_specific_top_k_errors() {
        let mut chat = SamplingArgs::default();
        let chat_error = parse_sampling(
            &mut chat,
            &arguments(&["--top-k", "0"]),
            &mut 0,
            SamplingCommand::Chat,
        )
        .expect_err("chat accepts only positive top-k values");
        assert_eq!(chat_error.to_string(), "top-k is invalid: 0");

        let mut generate = SamplingArgs::default();
        let generate_error = parse_sampling(
            &mut generate,
            &arguments(&["--top-k", "0"]),
            &mut 0,
            SamplingCommand::Generate,
        )
        .expect_err("generate accepts only positive top-k values");
        assert_eq!(
            generate_error.to_string(),
            "top-k must be greater than zero"
        );
    }
}
