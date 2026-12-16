use super::*;

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn raw_snapshot_bytes_round_trip_without_typed_host_copy() -> TestResult {
    let context = Context::new(0)?;
    let f16_bits = [0x0001_u16, 0x7e00, 0x8000, 0xffff];
    raw_device_bytes_round_trip(&context, &f16_bits)?;

    let mut backend = CudaBackend::new(0)?;
    backend_raw_snapshot_round_trip(&mut backend, &f16_bits)?;
    Ok(())
}

fn raw_device_bytes_round_trip(context: &Context, f16_bits: &[u16]) -> TestResult {
    let device = context.copy_to_device(f16_bits)?;
    let mut bytes = vec![0_u8; f16_bits.len() * 2];
    device.copy_bytes_to(&mut bytes)?;
    let expected: Vec<u8> = f16_bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(bytes, expected);
    assert!(device
        .copy_bytes_to(&mut vec![0_u8; bytes.len() - 1])
        .is_err());
    Ok(())
}

fn backend_raw_snapshot_round_trip(backend: &mut CudaBackend, f16_bits: &[u16]) -> TestResult {
    let expected: Vec<u8> = f16_bits
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    for (layout, source) in [
        (BufferLayout::f16(f16_bits.len())?, expected),
        (
            BufferLayout::f32(2)?,
            [f32::from_bits(0x7fc0_0001), -0.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
        (
            BufferLayout::u32(2)?,
            [0x0123_4567_u32, 0x89ab_cdef]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        ),
    ] {
        let buffer = backend.upload(layout, &source)?;
        assert_eq!(backend.download_buffer(&buffer)?.bytes(), source.as_slice());
    }
    Ok(())
}
