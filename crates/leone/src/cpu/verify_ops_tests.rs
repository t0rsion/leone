use super::*;
use crate::test_support::f32_bytes;
use crate::{Backend, BufferLayout};
use leone_gguf::ref_dequant;

fn reference_block(format: QuantFormat, bytes: &[u8]) -> Vec<f32> {
    match format {
        QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(bytes, 256),
        QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(bytes, 256),
        QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(bytes, 32),
    }
    .unwrap()
}

fn scale_offset(format: QuantFormat) -> usize {
    match format {
        QuantFormat::Q6K => 208,
        QuantFormat::Q4K | QuantFormat::Q8Zero => 0,
    }
}

fn set_scale(block: &mut [u8], offset: usize, value: f32) {
    block[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}

fn packed_weights(shape: QuantMatrix) -> Vec<u8> {
    let mut packed = vec![0_u8; shape.layout().unwrap().bytes()];
    for (index, block) in packed
        .chunks_exact_mut(shape.format().block_bytes())
        .enumerate()
    {
        for (offset, byte) in block.iter_mut().enumerate() {
            *byte = (index * 31 + offset * 13) as u8;
        }
        set_scale(block, scale_offset(shape.format()), 0.5);
        if shape.format() == QuantFormat::Q4K {
            set_scale(block, 2, -0.25);
        }
    }
    packed
}

fn reference_product(
    packed: &[u8],
    input: &[f32],
    shape: QuantMatrix,
    positions: usize,
) -> Vec<f32> {
    let mut output = vec![0.0_f32; positions * shape.rows()];
    for (row, weight_row) in packed.chunks_exact(shape.row_bytes().unwrap()).enumerate() {
        let decoded = weight_row
            .chunks_exact(shape.format().block_bytes())
            .flat_map(|block| reference_block(shape.format(), block))
            .collect::<Vec<_>>();
        for position in 0..positions {
            output[position * shape.rows() + row] = decoded
                .iter()
                .zip(&input[position * shape.columns()..][..shape.columns()])
                .fold(0.0_f32, |sum, (weight, value)| weight.mul_add(*value, sum));
        }
    }
    output
}

#[test]
fn every_uniform_payload_code_matches_scalar_decoder() {
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        for code in u8::MIN..=u8::MAX {
            let mut block = vec![code; format.block_bytes()];
            set_scale(&mut block, scale_offset(format), 0.5);
            if format == QuantFormat::Q4K {
                set_scale(&mut block, 2, -0.25);
            }
            let mut decoded = [0.0_f32; 256];
            decode_block(format, &block, &mut decoded);
            assert_eq!(
                &decoded[..format.block_elements()],
                reference_block(format, &block),
                "format {format:?}, payload code {code}"
            );
        }
    }
}

fn q4_code(scales: &mut [u8], index: usize, code: u8, minimum: bool) {
    if index < 4 {
        let offset = index + usize::from(minimum) * 4;
        scales[offset] = code;
    } else if minimum {
        scales[index + 4] = (scales[index + 4] & 0x0f) | ((code & 0x0f) << 4);
        scales[index] = (scales[index] & 0x3f) | ((code >> 4) << 6);
    } else {
        scales[index + 4] = (scales[index + 4] & 0xf0) | (code & 0x0f);
        scales[index - 4] = (scales[index - 4] & 0x3f) | ((code >> 4) << 6);
    }
}

#[test]
fn every_q4_scale_and_minimum_code_matches_scalar_decoder() {
    for minimum in [false, true] {
        for index in 0..8 {
            for code in 0..64_u8 {
                let mut block = [0_u8; 144];
                block[16..].fill(0x11);
                set_scale(&mut block, 0, 0.5);
                set_scale(&mut block, 2, 0.25);
                q4_code(&mut block[4..16], index, code, minimum);
                let mut decoded = [0.0_f32; 256];
                decode_block(QuantFormat::Q4K, &block, &mut decoded);
                assert_eq!(
                    decoded,
                    reference_block(QuantFormat::Q4K, &block).as_slice()
                );
                let expected = if minimum {
                    -0.25 * f32::from(code)
                } else {
                    0.5 * f32::from(code)
                };
                assert_eq!(decoded[index * 32], expected);
            }
        }
    }
}

fn q6_block(quant_code: u8, scale_code: u8) -> [u8; 210] {
    let mut block = [0_u8; 210];
    let low = quant_code & 0x0f;
    let high = quant_code >> 4;
    block[..128].fill(low | (low << 4));
    block[128..192].fill(high * 0x55);
    block[192..208].fill(scale_code);
    set_scale(&mut block, 208, 0.5);
    block
}

#[test]
fn every_q6_quant_and_signed_scale_code_matches_scalar_decoder() {
    for quant_code in 0..64_u8 {
        let block = q6_block(quant_code, 1);
        let mut decoded = [0.0_f32; 256];
        decode_block(QuantFormat::Q6K, &block, &mut decoded);
        assert_eq!(
            decoded,
            reference_block(QuantFormat::Q6K, &block).as_slice()
        );
        let expected = 0.5 * f32::from(i16::from(quant_code) - 32);
        assert!(decoded.iter().all(|value| *value == expected));
    }
    for scale_code in u8::MIN..=u8::MAX {
        let block = q6_block(33, scale_code);
        let mut decoded = [0.0_f32; 256];
        decode_block(QuantFormat::Q6K, &block, &mut decoded);
        assert_eq!(
            decoded,
            reference_block(QuantFormat::Q6K, &block).as_slice()
        );
        let expected = 0.5 * f32::from(scale_code as i8);
        assert!(decoded.iter().all(|value| *value == expected));
    }
}

#[test]
fn batch_gemv_and_residual_match_scalar_decoder() {
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        let shape = QuantMatrix::new(3, 2 * format.block_elements(), format).unwrap();
        let packed = packed_weights(shape);
        let positions = 3;
        let values = (0..positions * shape.columns())
            .map(|index| (index as f32 - 109.0) / 128.0)
            .collect::<Vec<_>>();
        let residual_values = (0..positions * shape.rows())
            .map(|index| index as f32 / 16.0)
            .collect::<Vec<_>>();
        let mut backend = super::super::CpuBackend::new();
        let weights = backend.upload(shape.layout().unwrap(), &packed).unwrap();
        let input = backend
            .upload(
                BufferLayout::f32(values.len()).unwrap(),
                &f32_bytes(&values),
            )
            .unwrap();
        let residual = backend
            .upload(
                BufferLayout::f32(residual_values.len()).unwrap(),
                &f32_bytes(&residual_values),
            )
            .unwrap();
        let mut output = backend
            .allocate(BufferLayout::f32(positions * shape.rows()).unwrap())
            .unwrap();
        assert!(backend.verify_supported());
        assert_eq!(
            backend.gemm_rows_scratch_bytes(shape, positions).unwrap(),
            0
        );
        backend.prepare_gemm_rows(shape, positions).unwrap();
        let accounting = backend.memory_accounting();
        backend.fail_allocations_after(0);
        backend
            .gemm_rows(&weights, &input, &mut output, shape, positions)
            .unwrap();
        assert_eq!(backend.memory_accounting(), accounting);
        let expected = reference_product(&packed, &values, shape, positions);
        assert_eq!(output.f32().unwrap(), expected);
        backend
            .gemm_rows_residual(&weights, &input, &residual, &mut output, shape, positions)
            .unwrap();
        let expected = expected
            .iter()
            .zip(residual_values)
            .map(|(product, residual)| product + residual)
            .collect::<Vec<_>>();
        assert_eq!(output.f32().unwrap(), expected);
        assert_eq!(backend.memory_accounting(), accounting);
    }
}

#[test]
fn single_gemv_matches_scalar_decoder_for_every_supported_format() {
    for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
        let shape = QuantMatrix::new(3, 2 * format.block_elements(), format).unwrap();
        let packed = packed_weights(shape);
        let values = (0..shape.columns())
            .map(|index| (index as f32 - 37.0) / 64.0)
            .collect::<Vec<_>>();
        let mut backend = super::super::CpuBackend::new();
        let weights = backend.upload(shape.layout().unwrap(), &packed).unwrap();
        let input = backend
            .upload(
                BufferLayout::f32(values.len()).unwrap(),
                &f32_bytes(&values),
            )
            .unwrap();
        let mut output = backend
            .allocate(BufferLayout::f32(shape.rows()).unwrap())
            .unwrap();
        backend.gemv(&weights, &input, &mut output, shape).unwrap();
        let expected = reference_product(&packed, &values, shape, 1);
        assert_eq!(output.f32().unwrap(), expected.as_slice());
    }
}

#[test]
fn diagnostic_q8_1_verifier_matches_scalar_quantized_input() {
    let format = QuantFormat::Q4K;
    let shape = QuantMatrix::new(2, format.block_elements(), format).unwrap();
    let packed = packed_weights(shape);
    let values = (0..2 * shape.columns())
        .map(|index| (index as f32 - 37.0) / 31.0)
        .collect::<Vec<_>>();
    let quantized = super::super::emulate_q8_1(&values);
    let mut backend = super::super::CpuBackend::with_q8_1_activations();
    let weights = backend.upload(shape.layout().unwrap(), &packed).unwrap();
    let input = backend
        .upload(
            BufferLayout::f32(values.len()).unwrap(),
            &f32_bytes(&values),
        )
        .unwrap();
    let mut output = backend.allocate(BufferLayout::f32(4).unwrap()).unwrap();
    backend
        .gemm_rows(&weights, &input, &mut output, shape, 2)
        .unwrap();
    assert_eq!(
        output.f32().unwrap(),
        reference_product(&packed, &quantized, shape, 2)
    );
}

#[test]
fn preparation_rejects_unadmitted_widths_and_overflow() {
    let mut backend = super::super::CpuBackend::new();
    let shape = QuantMatrix::new(1, 256, QuantFormat::Q4K).unwrap();
    for positions in [0, 9] {
        assert!(backend.gemm_rows_scratch_bytes(shape, positions).is_err());
        assert!(backend.prepare_gemm_rows(shape, positions).is_err());
    }
    let wide = QuantMatrix::new(1, usize::MAX - 255, QuantFormat::Q4K).unwrap();
    assert!(matches!(
        backend.prepare_gemm_rows(wide, 2),
        Err(BackendError::SizeOverflow { .. })
    ));
}

#[test]
fn invalid_residual_preserves_verifier_output() {
    let shape = QuantMatrix::new(1, 32, QuantFormat::Q8Zero).unwrap();
    let mut backend = super::super::CpuBackend::new();
    let weights = backend
        .upload(shape.layout().unwrap(), &packed_weights(shape))
        .unwrap();
    let input = backend
        .upload(BufferLayout::f32(64).unwrap(), &f32_bytes(&[1.0; 64]))
        .unwrap();
    let residual = backend
        .upload(BufferLayout::f32(1).unwrap(), &f32_bytes(&[1.0]))
        .unwrap();
    let mut output = backend
        .upload(BufferLayout::f32(2).unwrap(), &f32_bytes(&[7.0, 9.0]))
        .unwrap();
    assert!(matches!(
        backend.gemm_rows_residual(&weights, &input, &residual, &mut output, shape, 2),
        Err(BackendError::SizeMismatch { .. })
    ));
    assert_eq!(output.f32().unwrap(), [7.0, 9.0]);
}
