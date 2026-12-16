use super::*;

struct Case {
    shape: BlockAttentionShape,
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

struct Features<B: Backend> {
    buffers: Option<(B::Buffer, B::Buffer)>,
    rows: usize,
    wrapped: bool,
}

impl<B: Backend> Features<B> {
    fn new(backend: &mut B, case: &Case, wrapped: bool) -> TestResult<Self> {
        let rows = case.shape.query_start();
        let buffers = if rows == 0 {
            None
        } else {
            let width = case.shape.kv_width();
            Some((
                upload(
                    backend,
                    &physical(&case.keys[..rows * width], width, wrapped),
                )?,
                upload(
                    backend,
                    &physical(&case.values[..rows * width], width, wrapped),
                )?,
            ))
        };
        Ok(Self {
            buffers,
            rows,
            wrapped,
        })
    }

    fn view(&self) -> TestResult<FeatureKvView<'_, B::Buffer>> {
        let Some((keys, values)) = &self.buffers else {
            return Ok(FeatureKvView::Empty);
        };
        let capacity = self.rows + 2;
        if self.wrapped {
            Ok(FeatureKvView::Wrapped {
                first: DraftKvSpan::new(
                    keys,
                    values,
                    DraftKvRange::new(0, 3, capacity - 3, capacity)?,
                ),
                second: DraftKvSpan::new(
                    keys,
                    values,
                    DraftKvRange::new(3, self.rows - 3, 1, capacity)?,
                ),
            })
        } else {
            Ok(FeatureKvView::Contiguous(DraftKvSpan::new(
                keys,
                values,
                DraftKvRange::new(0, self.rows, 1, capacity)?,
            )))
        }
    }
}

fn physical(values: &[f32], width: usize, wrapped: bool) -> Vec<f32> {
    // Unmapped capacity contains NaNs. Only committed rows are arithmetic inputs.
    let mut output = vec![f32::NAN; values.len() + 2 * width];
    if wrapped {
        let end = output.len() - 3 * width;
        output[end..].copy_from_slice(&values[..3 * width]);
        output[width..width + values.len() - 3 * width].copy_from_slice(&values[3 * width..]);
    } else {
        output[width..width + values.len()].copy_from_slice(values);
    }
    output
}

struct Buffers<B: Backend> {
    query: B::Buffer,
    noise_keys: B::Buffer,
    noise_values: B::Buffer,
    features: Features<B>,
    output: B::Buffer,
}

impl<B: Backend> Buffers<B> {
    fn new(backend: &mut B, case: &Case, wrapped: bool) -> TestResult<Self> {
        let noise = case.shape.query_start() * case.shape.kv_width();
        Ok(Self {
            query: upload(backend, &case.query)?,
            noise_keys: upload(backend, &case.keys[noise..])?,
            noise_values: upload(backend, &case.values[noise..])?,
            features: Features::new(backend, case, wrapped)?,
            output: backend.allocate(case.shape.query_layout())?,
        })
    }
}

fn execute<B: Backend>(backend: &mut B, case: &Case, wrapped: bool) -> TestResult<Vec<f32>> {
    let plan = plan(backend, case.shape.head_dim(), case.shape.rows())?;
    let mut buffers = Buffers::new(backend, case, wrapped)?;
    let before = allocation_limit(backend)?;
    backend.block_attention(
        &plan,
        BlockAttentionInputs {
            query: &buffers.query,
            features: buffers.features.view()?,
            noise_keys: &buffers.noise_keys,
            noise_values: &buffers.noise_values,
        },
        &mut buffers.output,
        case.shape,
    )?;
    let actual = read(backend, &buffers.output)?;
    assert_eq!(backend.memory_accounting(), before);
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    Ok(actual)
}

fn mask(component: &Value) -> BlockAttentionMask {
    let causal = component["causal"].as_bool().unwrap();
    match component["window"].as_u64() {
        Some(window) => BlockAttentionMask::Sliding {
            causal,
            window: NonZeroUsize::new(window as usize).unwrap(),
        },
        None => BlockAttentionMask::Full { causal },
    }
}

pub(crate) fn draft_attention_matches_pinned_masks_and_wrapped_features<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let fixture: Value = serde_json::from_str(COMPONENTS)?;
    for component in fixture["attention"].as_array().unwrap() {
        let case = Case {
            shape: BlockAttentionShape::new(
                count(&component["query"]["shape"][1]),
                count(&component["keys"]["shape"][1]),
                count(&component["query"]["shape"][3]),
                count(&component["query_start"]),
                count(&component["query"]["shape"][2]),
                mask(component),
            )?,
            query: token_major(&component["query"]),
            keys: token_major(&component["keys"]),
            values: token_major(&component["values"]),
        };
        let actual = execute(backend, &case, false)?;
        assert_eq!(count(&component["output"]["shape"][1]), case.shape.rows());
        close(&actual, &floats(&component["output"]));
        assert_eq!(actual, execute(backend, &case, true)?);
    }
    Ok(())
}

pub(crate) fn draft_attention_matches_fp64_at_real_heads_and_dimension_tails<B: Backend>(
    backend: &mut B,
) -> TestResult {
    for (heads, kv_heads, width, start, rows) in
        [(32, 8, 128, 257, 11), (2, 1, 258, 11, 3), (1, 1, 2, 0, 1)]
    {
        for causal in [false, true] {
            for window in [None, NonZeroUsize::new(4)] {
                let mask = match window {
                    Some(window) => BlockAttentionMask::Sliding { causal, window },
                    None => BlockAttentionMask::Full { causal },
                };
                let shape = BlockAttentionShape::new(heads, kv_heads, width, start, rows, mask)?;
                scalar_case(backend, shape)?;
            }
        }
    }
    Ok(())
}

fn scalar_case<B: Backend>(backend: &mut B, shape: BlockAttentionShape) -> TestResult {
    let case = Case {
        query: samples(shape.query_layout().elements(), 3),
        keys: samples((shape.query_start() + shape.rows()) * shape.kv_width(), 5),
        values: samples((shape.query_start() + shape.rows()) * shape.kv_width(), 7),
        shape,
    };
    let actual = execute(backend, &case, false)?;
    close(&actual, &oracle(&case));
    if shape.query_start() > 3 {
        assert_eq!(actual, execute(backend, &case, true)?);
    }
    Ok(())
}

fn oracle_visible(mask: BlockAttentionMask, query: usize, key: usize) -> bool {
    let (causal, window) = match mask {
        BlockAttentionMask::Full { causal } => (causal, usize::MAX),
        BlockAttentionMask::Sliding { causal, window } => (causal, window.get()),
    };
    let allowed_future = !causal || key <= query;
    allowed_future && (query as i128 - key as i128).unsigned_abs() < window as u128
}

fn oracle(case: &Case) -> Vec<f32> {
    case.query
        .chunks_exact(case.shape.head_dim())
        .enumerate()
        .flat_map(|(index, query)| {
            let position = case.shape.query_start() + index / case.shape.query_heads();
            let kv_head = (index % case.shape.query_heads())
                / (case.shape.query_heads() / case.shape.kv_heads());
            oracle_head(case, query, position, kv_head * case.shape.head_dim())
        })
        .collect()
}

fn oracle_head(case: &Case, query: &[f32], position: usize, offset: usize) -> Vec<f32> {
    let scores: Vec<_> = case
        .keys
        .chunks_exact(case.shape.kv_width())
        .enumerate()
        .map(|(key_position, key)| {
            if !oracle_visible(case.shape.mask(), position, key_position) {
                return f64::NEG_INFINITY;
            }
            query
                .iter()
                .zip(&key[offset..offset + query.len()])
                .map(|(&q, &k)| f64::from(q) * f64::from(k))
                .sum::<f64>()
                / (query.len() as f64).sqrt()
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let probabilities: Vec<_> = scores.iter().map(|value| (value - maximum).exp()).collect();
    let mass: f64 = probabilities.iter().sum();
    (0..query.len())
        .map(|column| {
            case.values
                .chunks_exact(case.shape.kv_width())
                .zip(&probabilities)
                .map(|(value, probability)| f64::from(value[offset + column]) * probability / mass)
                .sum::<f64>() as f32
        })
        .collect()
}
