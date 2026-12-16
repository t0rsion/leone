use crate::backend_choice::BackendChoice;
use crate::sampling_args::{parse_draft_flag, parse_sampling, SamplingArgs, SamplingCommand};
#[cfg(any(feature = "cuda", test))]
use leone::DecodeExecution;
use leone::KvCacheDtype;
use std::io;
use std::num::NonZeroUsize;
use std::path::PathBuf;

pub(crate) fn flag_value<'a>(
    arguments: &'a [String],
    index: &mut usize,
) -> Result<&'a str, io::Error> {
    *index += 1;
    arguments.get(*index).map(String::as_str).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "command flag is missing its value",
        )
    })
}

pub(crate) fn parse_kv_dtype(value: &str) -> Result<KvCacheDtype, io::Error> {
    match value {
        "q8" => Ok(KvCacheDtype::Q8),
        "f16" => Ok(KvCacheDtype::F16),
        "f32" => Ok(KvCacheDtype::F32),
        value => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("KV dtype is invalid: {value}"),
        )),
    }
}

pub(crate) struct FlagCursor<'a> {
    arguments: &'a [String],
    index: usize,
}

impl<'a> FlagCursor<'a> {
    pub(crate) fn name(&self) -> &'a str {
        &self.arguments[self.index]
    }

    pub(crate) fn value(&mut self) -> io::Result<&'a str> {
        flag_value(self.arguments, &mut self.index)
    }

    pub(crate) fn parse_value<T: std::str::FromStr>(&mut self, name: &str) -> io::Result<T> {
        let value = self.value()?;
        value
            .parse()
            .map_err(|_| invalid_data_error(format!("{name} is invalid: {value}")))
    }

    pub(crate) fn parse_sampling(
        &mut self,
        sampling: &mut SamplingArgs,
        command: SamplingCommand,
    ) -> io::Result<bool> {
        parse_sampling(sampling, self.arguments, &mut self.index, command)
    }
}

/// Parses flags in order. A handler returns false before consuming an unknown flag's value.
pub(crate) fn parse_flags(
    command: &str,
    arguments: &[String],
    parse: impl FnMut(&mut FlagCursor<'_>) -> io::Result<bool>,
) -> io::Result<()> {
    parse_flags_with_error(
        arguments,
        |name| invalid_data_error(format!("{command} argument is invalid: {name}")),
        parse,
    )
}

pub(crate) fn parse_flags_with_error(
    arguments: &[String],
    unknown_flag: impl FnOnce(&str) -> io::Error,
    mut parse: impl FnMut(&mut FlagCursor<'_>) -> io::Result<bool>,
) -> io::Result<()> {
    let mut flags = FlagCursor {
        arguments,
        index: 0,
    };
    while flags.index < arguments.len() {
        let name = flags.name();
        if !parse(&mut flags)? {
            return Err(unknown_flag(name));
        }
        flags.index += 1;
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct DecodeFlags {
    pub(crate) model: Option<PathBuf>,
    pub(crate) backend: Option<BackendChoice>,
    pub(crate) tokens: Option<usize>,
    pub(crate) kv_cache_dtype: Option<KvCacheDtype>,
    pub(crate) eager_decode: bool,
    pub(crate) plan: Option<PathBuf>,
    pub(crate) sampling: SamplingArgs,
    pub(crate) draft: Option<NonZeroUsize>,
}

impl DecodeFlags {
    pub(crate) fn parse(
        &mut self,
        flags: &mut FlagCursor<'_>,
        command: SamplingCommand,
    ) -> io::Result<bool> {
        match flags.name() {
            "-m" | "--model" => self.model = Some(flags.value()?.into()),
            "--plan" => self.plan = Some(flags.value()?.into()),
            "--eager-decode" => self.eager_decode = true,
            "-n" | "--tokens" => self.tokens = Some(parse_token_count(flags, command)?),
            _ => return self.parse_runtime(flags, command),
        }
        Ok(true)
    }

    fn parse_runtime(
        &mut self,
        flags: &mut FlagCursor<'_>,
        command: SamplingCommand,
    ) -> io::Result<bool> {
        match flags.name() {
            "--kv" => self.kv_cache_dtype = Some(parse_kv_dtype(flags.value()?)?),
            "--backend" => self.backend = Some(parse_backend(flags.value()?)?),
            _ => return self.parse_sampling(flags, command),
        }
        Ok(true)
    }

    fn parse_sampling(
        &mut self,
        flags: &mut FlagCursor<'_>,
        command: SamplingCommand,
    ) -> io::Result<bool> {
        Ok(flags.parse_sampling(&mut self.sampling, command)?
            || parse_draft_flag(&mut self.draft, flags.arguments, &mut flags.index, command)?)
    }
}

fn parse_token_count(flags: &mut FlagCursor<'_>, command: SamplingCommand) -> io::Result<usize> {
    let label = match command {
        SamplingCommand::Chat => "chat token count",
        SamplingCommand::Generate => "generation token count",
    };
    let tokens = flags.parse_value(label)?;
    if tokens == 0 && matches!(command, SamplingCommand::Chat) {
        return Err(invalid_data_error("chat token count must be nonzero"));
    }
    Ok(tokens)
}

pub(crate) fn parse_backend(value: &str) -> Result<BackendChoice, io::Error> {
    match value {
        "cuda" => Ok(BackendChoice::Cuda),
        "cpu" => Ok(BackendChoice::Cpu),
        "metal" => Ok(BackendChoice::Metal),
        value => Err(invalid_data_error(format!("backend is invalid: {value}"))),
    }
}

pub(crate) fn invalid_data_error(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(crate) fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn validate_plan_flags(
    requested_kv: Option<KvCacheDtype>,
    eager_decode: bool,
    planned_kv: KvCacheDtype,
    planned_decode: DecodeExecution,
) -> Result<(), io::Error> {
    let remedy = "Use a matching --plan, or omit --plan and unset LEONE_PLAN.";
    if let Some(kv) = requested_kv.filter(|&kv| kv != planned_kv) {
        return Err(invalid_data_error(format!(
            "--kv {kv:?} conflicts with execution plan KV type {planned_kv:?}. {remedy}"
        )));
    }
    if eager_decode && planned_decode == DecodeExecution::Graph {
        return Err(invalid_data_error(format!(
            "--eager-decode conflicts with graph decode in the execution plan. {remedy}"
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn test_flags(command: &str) -> Vec<String> {
    command
        .split_ascii_whitespace()
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_accept_absent_or_matching_flags() {
        assert!(validate_plan_flags(None, false, KvCacheDtype::Q8, DecodeExecution::Graph).is_ok());
        assert!(validate_plan_flags(
            Some(KvCacheDtype::F16),
            true,
            KvCacheDtype::F16,
            DecodeExecution::Eager
        )
        .is_ok());
    }

    #[test]
    fn plans_reject_conflicts_with_the_flag_and_resolution() {
        let conflicts = [
            (Some(KvCacheDtype::F16), false, "--kv F16"),
            (None, true, "--eager-decode"),
        ];
        for (requested_kv, eager_decode, flag) in conflicts {
            let error = validate_plan_flags(
                requested_kv,
                eager_decode,
                KvCacheDtype::Q8,
                DecodeExecution::Graph,
            )
            .expect_err("explicit flag conflicts with the plan");
            let message = error.to_string();
            assert!(message.starts_with(flag), "{message}");
            assert!(message.contains("matching --plan"), "{message}");
            assert!(message.contains("unset LEONE_PLAN"), "{message}");
        }
    }
}
