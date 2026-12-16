use crate::reference;
use std::num::NonZeroUsize;

#[derive(Clone, Debug)]
pub enum Stage {
    TopK(usize),
    TopP(f64),
    MinP(f64),
    TopA(f64),
    Epsilon(f64),
    Eta(f64),
    Typical(f64),
    TailFree(f64),
    TopNSigma(f64),
    MinK(f64),
}

#[derive(Clone, Debug)]
pub struct Case {
    pub temperature: Option<f64>,
    pub stages: Vec<Stage>,
}

macro_rules! mapping {
    ($name:ident, $late:ident, $sampler:ident) => {
        fn $name(stage: &Stage) -> $sampler::Truncation {
            use $sampler::Truncation as T;
            match *stage {
                Stage::TopK(k) => T::TopK(NonZeroUsize::new(k).unwrap()),
                Stage::TopP(p) => T::TopP(p),
                Stage::MinP(p) => T::MinP(p),
                Stage::TopA(p) => T::TopA(p),
                Stage::Epsilon(p) => T::Epsilon(p),
                _ => $late(stage),
            }
        }
        fn $late(stage: &Stage) -> $sampler::Truncation {
            use $sampler::Truncation as T;
            match *stage {
                Stage::Eta(p) => T::Eta(p),
                Stage::Typical(p) => T::Typical(p),
                Stage::TailFree(p) => T::TailFree(p),
                Stage::TopNSigma(p) => T::TopNSigma(p),
                Stage::MinK(p) => T::MinK(p),
                _ => unreachable!(),
            }
        }
    };
}

mapping!(fast_stage, fast_late, leone);
mapping!(reference_stage, reference_late, reference);

impl Case {
    pub fn fast(&self) -> leone::Sampler {
        leone::Sampler {
            temperature: self
                .temperature
                .map_or(leone::Temperature::Greedy, leone::Temperature::Scaled),
            truncations: self.stages.iter().map(fast_stage).collect(),
        }
    }

    pub fn reference(&self) -> reference::Sampler {
        reference::Sampler {
            temperature: self.temperature.map_or(
                reference::Temperature::Greedy,
                reference::Temperature::Scaled,
            ),
            truncations: self.stages.iter().map(reference_stage).collect(),
        }
    }

    pub fn label(&self) -> String {
        format!("{self:?}")
    }
}

pub fn at(temperature: f64, stages: Vec<Stage>) -> Case {
    Case {
        temperature: Some(temperature),
        stages,
    }
}

pub fn gate() -> Vec<Case> {
    vec![
        at(0.8, vec![Stage::TopP(0.95)]),
        at(0.8, vec![Stage::TopK(40)]),
    ]
}

pub fn cross(vocab: usize) -> Vec<Case> {
    let temperatures = [
        0.1,
        0.25,
        0.5,
        0.8,
        1.0,
        1.5,
        2.0,
        f64::MIN_POSITIVE,
        1e-300,
        1e300,
        f64::MAX,
    ];
    let mut cases = vec![Case {
        temperature: None,
        stages: vec![],
    }];
    for temperature in temperatures {
        cases.extend(
            chains(vocab)
                .into_iter()
                .map(|stages| at(temperature, stages)),
        );
    }
    cases
}

fn chains(vocab: usize) -> Vec<Vec<Stage>> {
    use Stage::*;
    vec![
        vec![],
        vec![TopP(0.95)],
        vec![TopP(0.999999)],
        vec![TopP(0.1)],
        vec![TopK(1)],
        vec![TopK(40)],
        vec![TopK(vocab)],
        vec![TopK(vocab + 7)],
        vec![MinP(0.05)],
        vec![TopA(0.2)],
        vec![Epsilon(3e-4)],
        vec![Eta(9e-4)],
        vec![Typical(0.95)],
        vec![TailFree(0.95)],
        vec![TopNSigma(1.0)],
        vec![MinK(3.0)],
        vec![TopP(0.9), TopNSigma(1.5)],
        vec![TopK(40), Typical(0.9), MinP(0.1)],
        vec![MinP(0.05), TopP(0.9)],
        vec![TopP(0.9), Eta(9e-4)],
        vec![Epsilon(1e-4), TailFree(0.9), MinK(3.0)],
        vec![TopA(0.1), TopK(20)],
    ]
}
