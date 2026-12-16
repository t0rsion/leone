use half::f16;
use leone_cuda::{
    dequantize_k_f16, repack_q4_k, Context, QuantFormat, QuantizedMatrixShape, Stream,
};
use leone_gguf::ref_dequant;
use std::error::Error;

type TestResult = Result<(), Box<dyn Error>>;

fn q4_block(code: u8, scale: u8, minimum: u8) -> [u8; 144] {
    let mut block = [0; 144];
    block[..2].copy_from_slice(&0x3555_u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x2aaa_u16.to_le_bytes());
    for group in 0..8 {
        let d = scale.wrapping_add(group as u8 * 7) & 63;
        let m = minimum.wrapping_add(group as u8 * 11) & 63;
        pack_scale_min(&mut block[4..16], group, d, m);
    }
    for (index, byte) in block[16..].iter_mut().enumerate() {
        let low = code.wrapping_add(index as u8) & 15;
        let high = code.wrapping_add((index * 3 + index / 32) as u8) & 15;
        *byte = low | (high << 4);
    }
    block
}

fn pack_scale_min(packed: &mut [u8], group: usize, scale: u8, minimum: u8) {
    if group < 4 {
        packed[group] |= scale;
        packed[group + 4] |= minimum;
    } else {
        packed[group - 4] |= (scale >> 4) << 6;
        packed[group] |= (minimum >> 4) << 6;
        packed[group + 4] |= (scale & 15) | ((minimum & 15) << 4);
    }
}

fn assert_fp16_oracle(source: &[u8]) -> TestResult {
    let blocks = source.len() / 144;
    let shape = QuantizedMatrixShape::new(blocks, 256, QuantFormat::Q4K)?;
    let expected = ref_dequant::q4_k::dequant_row(source, blocks * 256)?;
    let observed = gpu_output(source, shape)?;
    for (index, (actual, expected)) in observed.into_iter().zip(expected).enumerate() {
        assert_eq!(
            actual,
            f16::from_f32(expected).to_bits(),
            "FP16 value {index}"
        );
    }
    Ok(())
}

fn gpu_output(source: &[u8], shape: QuantizedMatrixShape) -> Result<Vec<u16>, Box<dyn Error>> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let weights = context.copy_to_device(&repack_q4_k(source)?)?;
    let mut output = context.alloc::<u16>(shape.rows() * shape.columns())?;
    dequantize_k_f16(&stream, &weights, &mut output, shape)?;
    stream.synchronize()?;
    let mut observed = vec![0; output.len()];
    output.copy_to(&mut observed)?;
    Ok(observed)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q4_prefill_dequant_exhaustive_codes_scales_and_minima() -> TestResult {
    let mut source = Vec::with_capacity(16 * 64 * 64 * 144);
    for code in 0..16 {
        for scale in 0..64 {
            for minimum in 0..64 {
                source.extend_from_slice(&q4_block(code, scale, minimum));
            }
        }
    }
    assert_fp16_oracle(&source)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q4_prefill_dequant_finite_global_scale_edges() -> TestResult {
    let edges = [
        0x0000_u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff,
        0xfbff,
    ];
    let mut source = Vec::new();
    for d in edges {
        for dmin in edges {
            let mut block = q4_block(9, 63, 63);
            block[..2].copy_from_slice(&d.to_le_bytes());
            block[2..4].copy_from_slice(&dmin.to_le_bytes());
            source.extend_from_slice(&block);
        }
    }
    assert_fp16_oracle(&source)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn q4_prefill_dequant_partial_ctas() -> TestResult {
    for blocks in [1, 2, 3, 4, 5, 7, 8, 9] {
        let source: Vec<_> = (0..blocks)
            .flat_map(|index| q4_block(index, index * 5, index * 3))
            .collect();
        assert_fp16_oracle(&source)?;
    }
    Ok(())
}

#[test]
fn q4_fixture_fields_match_scalar_values() -> TestResult {
    for (code, scale, minimum) in [(0, 0, 0), (15, 63, 63), (7, 32, 17)] {
        let block = q4_block(code, scale, minimum);
        let decoded = ref_dequant::q4_k::dequant_row(&block, 256)?;
        for (index, actual) in decoded.into_iter().enumerate() {
            let expected = fixture_value(index, code, scale, minimum);
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

fn fixture_value(index: usize, code: u8, scale: u8, minimum: u8) -> f32 {
    let group = index / 32;
    let byte = index / 64 * 32 + index % 32;
    let shift = if group.is_multiple_of(2) {
        byte
    } else {
        byte * 3 + byte / 32
    };
    let quant = code.wrapping_add(shift as u8) & 15;
    let scale = scale.wrapping_add(group as u8 * 7) & 63;
    let minimum = minimum.wrapping_add(group as u8 * 11) & 63;
    let d = f16::from_bits(0x3555).to_f32() * f32::from(scale);
    let m = f16::from_bits(0x2aaa).to_f32() * f32::from(minimum);
    d * f32::from(quant) - m
}
