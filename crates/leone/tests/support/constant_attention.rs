use half::f16;
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, KvReadSpan, KvReadView, Position,
};

pub fn check_long_uniform_attention<B: Backend>(backend: &mut B) -> Result<(), BackendError> {
    let tokens = 8193;
    let shape = AttentionShape::new(1, 1, 64, tokens)?;
    let query_layout = BufferLayout::f32(shape.query_elements()?)?;
    let cache_layout = BufferLayout::f16(shape.cache_elements()?)?;
    let zeros = vec![0; query_layout.bytes()];
    let query = backend.upload(query_layout, &zeros)?;
    let mut output = backend.upload(query_layout, &zeros)?;
    let key = backend.upload(cache_layout, &vec![0; cache_layout.bytes()])?;
    let ones = f16::from_f32(1.0).to_bits().to_le_bytes();
    let value = backend.upload(cache_layout, &ones.repeat(cache_layout.elements()))?;
    let spans = [KvReadSpan::new(&key, &value, 0, tokens, tokens)?];
    let cache = KvReadView::new(&spans)?;
    backend.attention_decode_spans(
        &query,
        cache,
        &mut output,
        shape,
        Position::Host(tokens - 1),
    )?;
    backend.synchronize()?;

    let mut actual = vec![f32::NAN; shape.query_elements()?];
    backend.read_f32(&output, &mut actual)?;
    // The numerator for unit values equals the softmax denominator.
    for (index, value) in actual.into_iter().enumerate() {
        assert!(
            (value - 1.0).abs() <= 1e-5,
            "lane {index} with {tokens} visible keys: expected 1, got {value}"
        );
    }
    Ok(())
}
