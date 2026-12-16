use super::*;

struct BatchOracleState<B: leone::Backend> {
    session: GenerationSession<B>,
    transcript: Vec<u32>,
    options: GenerateOptions,
    output: Vec<u32>,
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Qwen3 Q4_K_M model"]
fn request_batch_matches_isolated_greedy_and_stochastic_streams() -> TestResult {
    request_batch_model_oracle(model_path())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Llama 3.2 Q4_K_M model"]
fn llama_request_batch_matches_isolated_streams() -> TestResult {
    request_batch_model_oracle(llama_model_path())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU and the Llama 3.2 Q4_K_M model"]
fn greedy_request_batch_matches_isolated_streams_with_eager_and_graph_decode() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, llama_model_path())?;
    let prompts = [
        "Define an invariant in one sentence.",
        "Name two properties of exact sampling.",
    ]
    .iter()
    .map(|prompt| runtime.model().tokenizer().encode(prompt))
    .collect::<Result<Vec<_>, _>>()?;
    let mut options = vec![GenerateOptions::greedy(12); prompts.len()];
    for option in &mut options {
        option.decode_execution = DecodeExecution::Eager;
    }
    let expected = isolated_batch_oracle(&mut runtime, &prompts, &options)?;
    for execution in [DecodeExecution::Eager, DecodeExecution::Graph] {
        for option in &mut options {
            option.decode_execution = execution;
        }
        let actual = run_request_batch(&mut runtime, &prompts, &options, &expected)?;
        assert_eq!(actual, expected);
    }
    Ok(())
}

fn request_batch_model_oracle(path: PathBuf) -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, path)?;
    let prompts = [
        "Define an invariant in one sentence.",
        "Name two properties of exact sampling.",
        "Explain bounded admission briefly.",
    ];
    let mut options = vec![GenerateOptions::greedy(12); prompts.len()];
    for option in &mut options {
        option.decode_execution = DecodeExecution::Eager;
    }
    options[1].sampler = Sampler::temperature(0.8);
    options[1].seed = 41;
    options[2].sampler = Sampler::temperature(1.1);
    options[2].seed = 97;
    let prompt_tokens = prompts
        .iter()
        .map(|prompt| runtime.model().tokenizer().encode(prompt))
        .collect::<Result<Vec<_>, _>>()?;
    let expected = isolated_batch_oracle(&mut runtime, &prompt_tokens, &options)?;
    let actual = run_request_batch(&mut runtime, &prompt_tokens, &options, &expected)?;
    assert_eq!(actual, expected);
    Ok(())
}

fn isolated_batch_oracle<B: leone::Backend>(
    runtime: &mut Runtime<B>,
    prompts: &[Vec<u32>],
    options: &[GenerateOptions],
) -> TestResult<Vec<Vec<u32>>> {
    let mut expected = Vec::with_capacity(prompts.len());
    for (prompt, option) in prompts.iter().zip(options) {
        let mut session = GenerationSession::new();
        let result = runtime.generate_session_tokens(
            &mut session,
            prompt,
            option.clone(),
            |_| Ok(()),
            || false,
        )?;
        expected.push(result.tokens);
    }
    Ok(expected)
}

fn run_request_batch<B: leone::Backend>(
    runtime: &mut Runtime<B>,
    prompts: &[Vec<u32>],
    options: &[GenerateOptions],
    expected: &[Vec<u32>],
) -> TestResult<Vec<Vec<u32>>> {
    let mut states = prompts
        .iter()
        .zip(options)
        .map(|(prompt, option)| BatchOracleState {
            session: GenerationSession::new(),
            transcript: prompt.clone(),
            options: option.clone(),
            output: Vec::new(),
        })
        .collect::<Vec<_>>();
    initialize_batch(runtime, &mut states)?;
    while states
        .iter()
        .zip(expected)
        .any(|(state, expected)| state.output.len() < expected.len())
    {
        advance_batch(runtime, &mut states, expected)?;
    }
    Ok(states.into_iter().map(|state| state.output).collect())
}

fn initialize_batch<B: leone::Backend>(
    runtime: &mut Runtime<B>,
    states: &mut [BatchOracleState<B>],
) -> TestResult {
    for state in states {
        let mut first = state.options.clone();
        first.max_tokens = 1;
        let result = runtime.generate_session_tokens(
            &mut state.session,
            &state.transcript,
            first,
            |_| Ok(()),
            || false,
        )?;
        state.transcript.extend_from_slice(&result.tokens);
        state.output.extend(result.tokens);
    }
    Ok(())
}

fn advance_batch<B: leone::Backend>(
    runtime: &mut Runtime<B>,
    states: &mut [BatchOracleState<B>],
    expected: &[Vec<u32>],
) -> TestResult {
    let active = states
        .iter()
        .zip(expected)
        .map(|(state, expected)| state.output.len() < expected.len())
        .collect::<Vec<_>>();
    let mut inputs = states
        .iter_mut()
        .zip(&active)
        .filter(|(_, active)| **active)
        .map(|(state, _)| BatchSession {
            session: &mut state.session,
            transcript: &state.transcript,
            options: &state.options,
        })
        .collect::<Vec<_>>();
    let tokens = runtime.generate_session_batch_token(&mut inputs)?;
    drop(inputs);
    let mut tokens = tokens.into_iter();
    for (state, active) in states.iter_mut().zip(active) {
        if active {
            let token = tokens.next().expect("one token per active session");
            state.transcript.push(token.id);
            state.output.push(token.id);
        }
    }
    assert!(tokens.next().is_none());
    Ok(())
}
