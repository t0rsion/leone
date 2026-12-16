use super::*;

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn argmax_matches_greedy_oracle_over_real_vocab() -> TestResult {
    let mut values = random_f32(151_936, 0x6172_676d_6178_766f, -10.0..10.0);
    values[0] = f32::NAN;
    values[17] = 100.0;
    values[149_000] = 100.0;
    let actual = run_argmax(&values)?;
    let expected = argmax_expected(&values);
    assert_eq!(actual, expected);
    eprintln!("argmax index {}, error 0", actual);
    Ok(())
}

fn run_argmax(values: &[f32]) -> TestResult<u32> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let input = context.copy_to_device(values)?;
    let mut output = context.alloc(1)?;
    let mut scratch = ArgmaxScratch::new(&context, values.len())?;
    argmax(&stream, &input, &mut output, &mut scratch)?;
    stream.synchronize()?;
    let mut actual = [0_u32];
    output.copy_to(&mut actual)?;
    Ok(actual[0])
}

fn argmax_expected(values: &[f32]) -> u32 {
    let maximum = values
        .iter()
        .copied()
        .map(f64::from)
        .filter(|value| value.is_finite())
        .reduce(f64::max);
    maximum
        .and_then(|maximum| values.iter().position(|value| f64::from(*value) == maximum))
        .map(|index| u32::try_from(index).unwrap())
        .unwrap_or(u32::MAX)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn argmax_matches_fp64_oracle_for_non_finite_values_and_signed_zero() -> TestResult {
    for values in [
        vec![f32::NAN; 257],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY; 1025],
        vec![f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
        vec![f32::NAN, f32::INFINITY, -3.0, f32::NEG_INFINITY, -3.0],
        vec![-0.0, 0.0, -0.0, 0.0],
        vec![0.0, -0.0, 0.0, -0.0],
    ] {
        assert_eq!(run_argmax(&values)?, argmax_expected(&values));
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn argmax_matches_fp64_oracle_at_reduction_tails() -> TestResult {
    for elements in [255, 256, 257, 1023, 1024, 1025, 1378] {
        let mut values = vec![f32::NAN; elements];
        values[0] = f32::INFINITY;
        values[elements - 1] = 7.0;
        assert_eq!(run_argmax(&values)?, argmax_expected(&values));
        values[11] = 7.0;
        assert_eq!(run_argmax(&values)?, argmax_expected(&values));
    }
    Ok(())
}
