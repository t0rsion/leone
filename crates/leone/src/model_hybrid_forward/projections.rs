//! Dispatches workspace rows directly or stages exact-length GEMM groups.
use super::super::HybridPlan;
use super::{allocate, copy_rows};
use crate::model::{
    hybrid::{HybridLayer, HybridMixer},
    ModelWeights, OutputWeight, QuantWeight,
};
use crate::{Backend, BackendError, QuantMatrix};

#[derive(Debug)]
struct Group<B: Backend> {
    input: B::Buffer,
    output: B::Buffer,
    paired: B::Buffer,
}

#[derive(Debug)]
struct MatrixWork<B: Backend> {
    shape: QuantMatrix,
    groups: Vec<Group<B>>,
}

#[derive(Debug)]
pub(super) struct Projections<B: Backend> {
    pub(super) prefill: bool,
    capacity: usize,
    swiglu_width: usize,
    matrices: Vec<MatrixWork<B>>,
    swiglu: Vec<(B::Buffer, B::Buffer, B::Buffer)>,
}

impl<B: Backend> Projections<B> {
    pub(super) fn new(
        backend: &mut B,
        weights: &ModelWeights<B>,
        layers: &[HybridLayer<B>],
        plan: HybridPlan,
        capacity: usize,
    ) -> Result<Self, BackendError> {
        let mut shapes = layer_matrix_shapes(layers);
        shapes.push(output_weight(weights).shape);
        let matrices = admit_matrices(backend, &shapes, capacity)?;
        let swiglu = allocate_swiglu(backend, capacity, plan.feed_forward)?;
        Ok(Self {
            prefill: false,
            capacity,
            swiglu_width: plan.feed_forward,
            matrices,
            swiglu,
        })
    }

    pub(super) fn fork(
        &self,
        backend: &mut B,
        plan: HybridPlan,
        capacity: usize,
    ) -> Result<Self, BackendError> {
        let mut matrices = Vec::new();
        for matrix in &self.matrices {
            matrices.push(MatrixWork::new(backend, matrix.shape, capacity)?);
        }
        let swiglu = allocate_swiglu(backend, capacity, plan.feed_forward)?;
        Ok(Self {
            prefill: false,
            capacity,
            swiglu_width: plan.feed_forward,
            matrices,
            swiglu,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_from(
        &mut self,
        backend: &mut B,
        weight: &QuantWeight<B>,
        input: &B::Buffer,
        output: &mut B::Buffer,
        rows: usize,
        first: usize,
    ) -> Result<(), BackendError> {
        self.dispatch(
            backend,
            [(input, weight.shape.columns())],
            [(output, weight.shape.rows())],
            rows,
            first,
            |backend, [input], [output], count, _| {
                backend.gemm_rows(&weight.buffer, input, output, weight.shape, count)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pair(
        &mut self,
        backend: &mut B,
        first: &QuantWeight<B>,
        second: &QuantWeight<B>,
        input: &B::Buffer,
        first_output: &mut B::Buffer,
        second_output: &mut B::Buffer,
        rows: usize,
    ) -> Result<(), BackendError> {
        if self.prefill {
            backend.prefill_gemm(&first.buffer, input, first_output, first.shape, rows)?;
            return backend.prefill_gemm(&second.buffer, input, second_output, second.shape, rows);
        }
        self.dispatch(
            backend,
            [(input, first.shape.columns())],
            [
                (first_output, first.shape.rows()),
                (second_output, second.shape.rows()),
            ],
            rows,
            0,
            |backend, [input], [a, b], count, direct| {
                let run = if direct {
                    B::gemm_rows_pair_prepared
                } else {
                    B::gemm_rows_pair
                };
                run(
                    backend,
                    &first.buffer,
                    &second.buffer,
                    input,
                    a,
                    b,
                    first.shape,
                    second.shape,
                    count,
                )
            },
        )
    }

    pub(super) fn triple(
        &mut self,
        backend: &mut B,
        weights: [&QuantWeight<B>; 3],
        input: &B::Buffer,
        outputs: [&mut B::Buffer; 3],
        rows: usize,
    ) -> Result<(), BackendError> {
        if self.prefill {
            for (weight, output) in weights.into_iter().zip(outputs) {
                backend.prefill_gemm(&weight.buffer, input, output, weight.shape, rows)?;
            }
            return Ok(());
        }
        let [a, b, c] = weights;
        let [x, y, z] = outputs;
        self.dispatch(
            backend,
            [(input, a.shape.columns())],
            [
                (x, a.shape.rows()),
                (y, b.shape.rows()),
                (z, c.shape.rows()),
            ],
            rows,
            0,
            |backend, [input], [x, y, z], count, direct| {
                let run = if direct {
                    B::gemm_rows_triple_prepared
                } else {
                    B::gemm_rows_triple
                };
                run(
                    backend, &a.buffer, &b.buffer, &c.buffer, input, x, y, z, a.shape, b.shape,
                    c.shape, count,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn residual(
        &mut self,
        backend: &mut B,
        weight: &QuantWeight<B>,
        input: &B::Buffer,
        residual: &B::Buffer,
        output: &mut B::Buffer,
        scratch: &mut B::Buffer,
        rows: usize,
        input_prepared: bool,
    ) -> Result<(), BackendError> {
        if self.prefill {
            backend.prefill_gemm(&weight.buffer, input, scratch, weight.shape, rows)?;
            return backend.residual_add(scratch, residual, output);
        }
        self.dispatch(
            backend,
            [
                (input, weight.shape.columns()),
                (residual, weight.shape.rows()),
            ],
            [(output, weight.shape.rows())],
            rows,
            0,
            |backend, [input, residual], [output], count, direct| {
                let run = if direct && input_prepared {
                    B::gemm_rows_residual_prepared
                } else {
                    B::gemm_rows_residual
                };
                run(
                    backend,
                    &weight.buffer,
                    input,
                    residual,
                    output,
                    weight.shape,
                    count,
                )
            },
        )
    }

    pub(super) fn swiglu(
        &mut self,
        backend: &mut B,
        gate: &B::Buffer,
        up: &B::Buffer,
        output: &mut B::Buffer,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        if self.prefill {
            return backend.swiglu(gate, up, output);
        }
        self.dispatch(
            backend,
            [(gate, width), (up, width)],
            [(output, width)],
            rows,
            0,
            |backend, [gate, up], [output], count, _| {
                backend.gemm_rows_swiglu(gate, up, output, width, count)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<const I: usize, const O: usize>(
        &mut self,
        backend: &mut B,
        inputs: [(&B::Buffer, usize); I],
        outputs: [(&mut B::Buffer, usize); O],
        rows: usize,
        first: usize,
        mut run: impl FnMut(
            &mut B,
            [&B::Buffer; I],
            [&mut B::Buffer; O],
            usize,
            bool,
        ) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        if rows == self.capacity && rows <= 8 && first == 0 {
            return run(
                backend,
                inputs.map(|(buffer, _)| buffer),
                outputs.map(|(buffer, _)| buffer),
                rows,
                true,
            );
        }
        self.dispatch_staged(backend, inputs, outputs, rows, first, run)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_staged<const I: usize, const O: usize>(
        &mut self,
        backend: &mut B,
        inputs: [(&B::Buffer, usize); I],
        mut outputs: [(&mut B::Buffer, usize); O],
        rows: usize,
        first: usize,
        mut run: impl FnMut(
            &mut B,
            [&B::Buffer; I],
            [&mut B::Buffer; O],
            usize,
            bool,
        ) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        // GEMM arithmetic is row-independent, so grouping cannot change a row's bits.
        for start in (0..rows).step_by(8) {
            let count = (rows - start).min(8);
            self.dispatch_group(
                backend,
                &inputs,
                &mut outputs,
                count,
                first,
                start,
                &mut run,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_group<const I: usize, const O: usize>(
        &mut self,
        backend: &mut B,
        inputs: &[(&B::Buffer, usize); I],
        outputs: &mut [(&mut B::Buffer, usize); O],
        count: usize,
        first: usize,
        start: usize,
        run: &mut impl FnMut(
            &mut B,
            [&B::Buffer; I],
            [&mut B::Buffer; O],
            usize,
            bool,
        ) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        let mut pool = self.staging(count);
        let mut staged_inputs = take_buffers(&mut pool, inputs.map(|(_, width)| width))?;
        let mut staged_outputs = take_buffers(&mut pool, std::array::from_fn(|i| outputs[i].1))?;
        for ((source, width), target) in inputs.iter().zip(staged_inputs.iter_mut()) {
            copy_rows(backend, source, target, count, *width, first + start, 0)?;
        }
        run(
            backend,
            staged_inputs.map(|buffer| &*buffer),
            staged_outputs.each_mut().map(|buffer| &mut **buffer),
            count,
            false,
        )?;
        unstage_outputs(backend, &staged_outputs, outputs, count, start)
    }

    fn staging(&mut self, count: usize) -> Vec<(usize, Option<&mut B::Buffer>)> {
        let mut buffers = Vec::new();
        for matrix in &mut self.matrices {
            let group = &mut matrix.groups[count - 1];
            buffers.extend([
                (matrix.shape.columns(), Some(&mut group.input)),
                (matrix.shape.rows(), Some(&mut group.output)),
                (matrix.shape.rows(), Some(&mut group.paired)),
            ]);
        }
        let (gate, up, output) = &mut self.swiglu[count - 1];
        let width = self.swiglu_width;
        buffers.extend([
            (width, Some(gate)),
            (width, Some(up)),
            (width, Some(output)),
        ]);
        buffers
    }
}

fn unstage_outputs<B: Backend, const O: usize>(
    backend: &mut B,
    staged: &[&mut B::Buffer; O],
    outputs: &mut [(&mut B::Buffer, usize); O],
    count: usize,
    start: usize,
) -> Result<(), BackendError> {
    for (source, (target, width)) in staged.iter().zip(outputs.iter_mut()) {
        copy_rows(backend, source, target, count, *width, 0, start)?;
    }
    Ok(())
}

fn take_buffers<'a, T, const N: usize>(
    pool: &mut [(usize, Option<&'a mut T>)],
    widths: [usize; N],
) -> Result<[&'a mut T; N], BackendError> {
    let mut buffers = Vec::with_capacity(N);
    for width in widths {
        let (_, buffer) = pool
            .iter_mut()
            .find(|(size, buffer)| *size == width && buffer.is_some())
            .ok_or_else(|| {
                BackendError::operation("stage hybrid rows", "width was not admitted")
            })?;
        buffers.push(buffer.take().unwrap());
    }
    buffers
        .try_into()
        .map_err(|_| BackendError::operation("stage hybrid rows", "buffer count differs"))
}

impl<B: Backend> MatrixWork<B> {
    fn new(backend: &mut B, shape: QuantMatrix, capacity: usize) -> Result<Self, BackendError> {
        let mut groups = Vec::new();
        for count in 1..=capacity.min(8) {
            backend.prepare_gemm_rows(shape, count)?;
            groups.push(Group {
                input: allocate(backend, count, shape.columns())?,
                output: allocate(backend, count, shape.rows())?,
                paired: allocate(backend, count, shape.rows())?,
            });
        }
        Ok(Self { shape, groups })
    }
}

pub(super) fn layer_matrix_shapes<B: Backend>(layers: &[HybridLayer<B>]) -> Vec<QuantMatrix> {
    let mut shapes = Vec::new();
    for layer in layers {
        shapes.extend([
            layer.ffn_gate.shape,
            layer.ffn_up.shape,
            layer.ffn_down.shape,
        ]);
        mixer_shapes(&layer.mixer, &mut shapes);
    }
    shapes
}

fn mixer_shapes<B: Backend>(mixer: &HybridMixer<B>, shapes: &mut Vec<QuantMatrix>) {
    match mixer {
        HybridMixer::Recurrent {
            qkv,
            gate,
            alpha,
            beta,
            output,
            ..
        } => shapes.extend([qkv.shape, gate.shape, alpha.shape, beta.shape, output.shape]),
        HybridMixer::FullAttention {
            query_gate,
            key,
            value,
            output,
            ..
        } => shapes.extend([query_gate.shape, key.shape, value.shape, output.shape]),
    }
}

pub(super) fn output_weight<B: Backend>(weights: &ModelWeights<B>) -> &QuantWeight<B> {
    match &weights.output {
        OutputWeight::Separate(weight) => weight,
        OutputWeight::Tied => &weights.token_embedding,
    }
}

fn admit_matrices<B: Backend>(
    backend: &mut B,
    shapes: &[QuantMatrix],
    capacity: usize,
) -> Result<Vec<MatrixWork<B>>, BackendError> {
    let mut matrices = Vec::new();
    for &shape in shapes {
        for count in 1..=capacity.min(8) {
            backend.prepare_gemm_rows(shape, count)?;
        }
        if !matrices
            .iter()
            .any(|m: &MatrixWork<B>| same_dimensions(m.shape, shape))
        {
            matrices.push(MatrixWork::new(backend, shape, capacity)?);
        }
    }
    Ok(matrices)
}
fn same_dimensions(a: QuantMatrix, b: QuantMatrix) -> bool {
    a.rows() == b.rows() && a.columns() == b.columns()
}
type SwigluBuffers<B> = Vec<(
    <B as Backend>::Buffer,
    <B as Backend>::Buffer,
    <B as Backend>::Buffer,
)>;
fn allocate_swiglu<B: Backend>(
    backend: &mut B,
    capacity: usize,
    width: usize,
) -> Result<SwigluBuffers<B>, BackendError> {
    let mut buffers = Vec::new();
    for count in 1..=capacity.min(8) {
        buffers.push((
            allocate(backend, count, width)?,
            allocate(backend, count, width)?,
            allocate(backend, count, width)?,
        ));
    }
    Ok(buffers)
}
