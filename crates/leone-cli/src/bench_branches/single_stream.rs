use super::Result;
use crate::cli_args::invalid_input;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SingleStreamPath {
    StepCalls,
    RunCall,
    BatchWidthOne,
}

impl SingleStreamPath {
    pub const ALL: [Self; 3] = [Self::StepCalls, Self::RunCall, Self::BatchWidthOne];

    pub fn name(self) -> &'static str {
        match self {
            Self::StepCalls => "step-calls",
            Self::RunCall => "run-call",
            Self::BatchWidthOne => "batch-width-one",
        }
    }
}

impl std::str::FromStr for SingleStreamPath {
    type Err = Box<dyn std::error::Error>;
    fn from_str(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|path| path.name() == name)
            .ok_or_else(|| invalid_input(format!("unknown single-stream path: {name}")).into())
    }
}
