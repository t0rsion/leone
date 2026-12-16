use leone::backend::{
    HeadLayout, HeadOrder, RecurrentRowInputs, RecurrentRows, RecurrentShape, RecurrentSlabLayout,
    Rows, RowsMut,
};
use leone::{
    Backend, BufferLayout, CpuBackend, GatedDeltaShape, QuantFormat, QuantMatrix, VectorShape,
};
use leone_cuda::CudaBackend;
use leone_gguf::{GgmlType, Gguf};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroUsize;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;
type Trace = BTreeMap<String, Vec<f32>>;

struct Run<'a, B: Backend> {
    backend: B,
    model: &'a Gguf,
    trace: Trace,
}

impl<'a, B: Backend> Run<'a, B> {
    fn new(backend: B, model: &'a Gguf) -> Self {
        Self {
            backend,
            model,
            trace: Trace::new(),
        }
    }

    fn allocate(&mut self, elements: usize) -> Result<B::Buffer> {
        Ok(self.backend.allocate(BufferLayout::f32(elements)?)?)
    }

    fn zeroed(&mut self, elements: usize) -> Result<B::Buffer> {
        Ok(self
            .backend
            .upload(BufferLayout::f32(elements)?, &vec![0; elements * 4])?)
    }

    fn record(&mut self, name: &str, values: &B::Buffer) -> Result {
        let snapshot = self.backend.download_buffer(values)?;
        let values = snapshot
            .bytes()
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        self.trace.insert(name.to_owned(), values);
        Ok(())
    }

    fn vector(&mut self, name: &str) -> Result<B::Buffer> {
        let tensor = self.model.tensor(name).ok_or("missing vector")?;
        assert_eq!(tensor.dtype, GgmlType::F32);
        let bytes = self.model.tensor_data(name)?;
        Ok(self
            .backend
            .upload(BufferLayout::f32(bytes.len() / 4)?, &bytes)?)
    }

    fn matrix(&mut self, name: &str) -> Result<(B::Buffer, QuantMatrix)> {
        let tensor = self.model.tensor(name).ok_or("missing matrix")?;
        let format = match tensor.dtype {
            GgmlType::Q4_K => QuantFormat::Q4K,
            GgmlType::Q6_K => QuantFormat::Q6K,
            GgmlType::Q8_0 => QuantFormat::Q8Zero,
            _ => return Err("unsupported diagnostic matrix".into()),
        };
        let shape = QuantMatrix::new(tensor.shape[1] as usize, tensor.shape[0] as usize, format)?;
        let bytes = self.model.tensor_data(name)?;
        Ok((self.backend.upload(shape.layout()?, &bytes)?, shape))
    }

    fn project(&mut self, name: &str, input: &B::Buffer) -> Result<B::Buffer> {
        let (weights, shape) = self.matrix(name)?;
        let mut output = self.allocate(shape.rows())?;
        self.backend.gemv(&weights, input, &mut output, shape)?;
        self.record(name, &output)?;
        Ok(output)
    }

    fn norm(&mut self, name: &str, input: &B::Buffer) -> Result<B::Buffer> {
        let weight = self.vector(name)?;
        let mut output = self.allocate(4096)?;
        self.backend.rms_norm(
            input,
            &weight,
            &mut output,
            VectorShape::new(1, 4096)?,
            1e-6,
        )?;
        self.record(name, &output)?;
        Ok(output)
    }

    fn embedding(&mut self) -> Result<B::Buffer> {
        let (weights, shape) = self.matrix("token_embd.weight")?;
        let token = self
            .backend
            .upload(BufferLayout::u32(1)?, &2229_u32.to_le_bytes())?;
        let mut output = self.allocate(shape.columns())?;
        self.backend
            .embed_gather(&weights, &token, &mut output, shape)?;
        self.record("embedding", &output)?;
        Ok(output)
    }

    fn execute(mut self) -> Result<Trace> {
        let hidden = self.embedding()?;
        let normalized = self.norm("blk.0.attn_norm.weight", &hidden)?;
        let mixed = self.recurrent(&normalized)?;
        let mut residual = self.allocate(4096)?;
        self.backend.residual_add(&hidden, &mixed, &mut residual)?;
        self.record("post_attention", &residual)?;
        self.ffn(&residual)?;
        Ok(self.trace)
    }

    fn recurrent(&mut self, input: &B::Buffer) -> Result<B::Buffer> {
        let shape = GatedDeltaShape::new(16, 32, 128, 128)?;
        let layout = HeadLayout::new(shape, HeadOrder::GgufTiled)?;
        let qkv = self.project("blk.0.attn_qkv.weight", input)?;
        let gate = self.project("blk.0.attn_gate.weight", input)?;
        let output = self.recurrent_row(input, &qkv, layout)?;
        self.finish_recurrent(&output, &gate)
    }

    fn recurrent_row(
        &mut self,
        input: &B::Buffer,
        qkv: &B::Buffer,
        layout: HeadLayout,
    ) -> Result<B::Buffer> {
        let shape = layout.delta();
        let convolution = self.vector("blk.0.ssm_conv1d.weight")?;
        let alpha = self.project("blk.0.ssm_alpha.weight", input)?;
        let beta = self.project("blk.0.ssm_beta.weight", input)?;
        let negative_exp_a = self.vector("blk.0.ssm_a")?;
        let dt_bias = self.vector("blk.0.ssm_dt.bias")?;
        self.recurrent_output(
            RecurrentRowInputs {
                qkv: Rows::new(qkv, 1, layout.packed_qkv_elements())?,
                alpha: Rows::new(&alpha, 1, shape.value_heads())?,
                beta: Rows::new(&beta, 1, shape.value_heads())?,
                convolution: &convolution,
                negative_exp_a: &negative_exp_a,
                dt_bias: &dt_bias,
            },
            layout,
        )
    }

    fn recurrent_output(
        &mut self,
        inputs: RecurrentRowInputs<'_, B::Buffer>,
        layout: HeadLayout,
    ) -> Result<B::Buffer> {
        let shape = layout.delta();
        let slab = RecurrentSlabLayout::new(RecurrentShape::new(shape, 4)?, 1)?;
        let mut state = self.zeroed(slab.elements())?;
        let mut output = self.allocate(shape.value_elements())?;
        self.backend.recurrent_rows(
            inputs,
            &mut [RecurrentRows {
                state: &mut state,
                layer: 0,
                first_row: 0,
                rows: NonZeroUsize::new(1).unwrap(),
            }],
            RowsMut::new(&mut output, 1, shape.value_elements())?,
            slab,
            layout,
        )?;
        self.record("recurrent", &output)?;
        Ok(output)
    }

    fn finish_recurrent(&mut self, output: &B::Buffer, gate: &B::Buffer) -> Result<B::Buffer> {
        let norm = self.vector("blk.0.ssm_norm.weight")?;
        let mut gated = self.allocate(4096)?;
        self.backend.gated_rms_norm(
            output,
            gate,
            &norm,
            &mut gated,
            VectorShape::new(32, 128)?,
            1e-6,
        )?;
        self.record("gated", &gated)?;
        self.project("blk.0.ssm_out.weight", &gated)
    }

    fn ffn(&mut self, residual: &B::Buffer) -> Result {
        let normalized = self.norm("blk.0.post_attention_norm.weight", residual)?;
        let activated = self.ffn_activation(&normalized)?;
        let (weights, shape) = self.matrix("blk.0.ffn_down.weight")?;
        let mut output = self.allocate(shape.rows())?;
        self.backend
            .gemv_residual(&weights, &activated, residual, &mut output, shape)?;
        self.record("layer_output", &output)
    }

    fn ffn_activation(&mut self, normalized: &B::Buffer) -> Result<B::Buffer> {
        let (gate_weights, gate_shape) = self.matrix("blk.0.ffn_gate.weight")?;
        let (up_weights, up_shape) = self.matrix("blk.0.ffn_up.weight")?;
        let mut gate = self.allocate(gate_shape.rows())?;
        let mut up = self.allocate(up_shape.rows())?;
        let mut activated = self.allocate(gate_shape.rows())?;
        self.backend.gemv_pair_swiglu(
            &gate_weights,
            gate_shape,
            &up_weights,
            up_shape,
            normalized,
            &mut gate,
            &mut up,
            &mut activated,
        )?;
        self.record("ffn_gate", &gate)?;
        self.record("ffn_up", &up)?;
        self.record("ffn_swiglu", &activated)?;
        Ok(activated)
    }
}

fn compare(name: &str, cpu: &[f32], cuda: &[f32]) -> Value {
    assert_eq!(cpu.len(), cuda.len());
    let errors: Vec<_> = cpu
        .iter()
        .zip(cuda)
        .map(|(cpu, cuda)| f64::from(*cpu) - f64::from(*cuda))
        .collect();
    let maximum = errors
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .unwrap()
        .0;
    json!({"name": name, "elements": cpu.len(), "maximum_absolute": errors[maximum].abs(),
        "cpu_finite": cpu.iter().all(|x| x.is_finite()),
        "cuda_finite": cuda.iter().all(|x| x.is_finite()),
        "rms_error": (errors.iter().map(|x| x * x).sum::<f64>() / errors.len() as f64).sqrt(),
        "maximum_index": maximum, "cpu_at_maximum": cpu[maximum], "cuda_at_maximum": cuda[maximum],
        "cpu_maximum": cpu.iter().map(|x| x.abs()).fold(0.0_f32, f32::max),
        "cuda_maximum": cuda.iter().map(|x| x.abs()).fold(0.0_f32, f32::max)})
}

#[test]
#[ignore = "requires the trained 9B GGUF and an idle CUDA device"]
fn first_trained_layer_diagnostic() -> Result {
    let path = std::env::var("LEONE_CUDA_DIAGNOSTIC_MODEL")?;
    let output = std::env::var("LEONE_CUDA_DIAGNOSTIC_OUTPUT")?;
    let model = Gguf::open(&path)?;
    let cpu = Run::new(CpuBackend::with_q8_1_activations(), &model).execute()?;
    let cuda = Run::new(CudaBackend::new(0)?, &model).execute()?;
    let rows: Vec<_> = cpu
        .iter()
        .map(|(name, values)| compare(name, values, &cuda[name]))
        .collect();
    let record = json!({"schema": "leone.hybrid-first-layer-diagnostic.v1", "token_id": 2229,
        "cpu_activations": "q8_1", "comparisons": rows});
    let text = serde_json::to_string_pretty(&record)?;
    std::fs::write(output, &text)?;
    println!("{text}");
    Ok(())
}
