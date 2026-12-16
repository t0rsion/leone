use leone::backend::{DecodeRow, DecodeRows, Rows, RowsMut};
use leone::{
    AttentionDecodeRow, AttentionShape, Backend, BackendError, BufferLayout, KvReadSpan,
    KvReadView, Position,
};

#[derive(Clone, Copy, Debug)]
pub enum PositionKind {
    Host,
    Device,
}

use PositionKind::{Device, Host};

// Shape capacity, mapped tokens, position kind, zero-based position.
pub type Case = (usize, usize, PositionKind, usize);

pub const CAPACITY_BOUND_CASES: &[Case] = &[
    (256, 64, Device, 256),
    (256, 64, Device, 257),
    (256, 64, Host, 256),
    (256, 64, Host, 257),
    (128, 64, Device, 128),
    (128, 64, Host, 128),
    (64, 64, Device, 64),
    (64, 64, Host, 64),
];

pub const MAPPED_BOUND_CASES: &[Case] = &[
    (256, 64, Host, 64),
    (256, 64, Host, 65),
    (256, 64, Host, 255),
    (256, 64, Device, 64),
    (256, 64, Device, 65),
    (256, 64, Device, 255),
    (128, 48, Host, 48),
    (128, 48, Device, 48),
];

fn expected_error((capacity, mapped, _, position): Case) -> BackendError {
    BackendError::PositionOutOfBounds {
        position,
        max_context: if position >= capacity {
            capacity
        } else {
            mapped
        },
    }
}

pub fn check_cases<B: Backend>(backend: &mut B, cases: &[Case]) -> Result<(), BackendError> {
    for &case in cases {
        // CUDA uses canonical rows at every span count. Metal uses direct reads
        // through four spans and gathered reads above four.
        for span_count in [1, 4, 5, 32, 33] {
            check_case(backend, case, span_count)?;
        }
    }
    Ok(())
}

fn check_case<B: Backend>(
    backend: &mut B,
    case: Case,
    span_count: usize,
) -> Result<(), BackendError> {
    let (capacity, mapped, kind, position) = case;
    let shape = AttentionShape::new(4, 1, 128, capacity)?;
    let span_capacity = capacity - span_count + 1;
    let buffers = Buffers::new(backend, shape, span_capacity, position)?;
    let spans = read_spans(
        &buffers.key,
        &buffers.value,
        mapped,
        span_capacity,
        span_count,
    )?;
    let cache = KvReadView::new(&spans)?;
    assert_eq!(cache.mapped_tokens(), mapped);
    let position = match kind {
        Host => Position::Host(position),
        Device => Position::Device(&buffers.position),
    };
    for rows in [false, true] {
        let mut output = backend.allocate(buffers.output_layout)?;
        let result = decode(
            backend,
            AttentionDecodeRow {
                query: &buffers.query,
                cache,
                output: &mut output,
                shape,
                position,
            },
            rows,
        );
        let completion = backend.synchronize();
        assert_eq!(
            result.and(completion),
            Err(expected_error(case)),
            "case={case:?}, spans={span_count}, rows={rows}"
        );
    }
    Ok(())
}

struct Buffers<T> {
    key: T,
    value: T,
    query: T,
    position: T,
    output_layout: BufferLayout,
}

impl<T> Buffers<T> {
    fn new<B: Backend<Buffer = T>>(
        backend: &mut B,
        shape: AttentionShape,
        span_capacity: usize,
        position: usize,
    ) -> Result<Self, BackendError> {
        let layout = BufferLayout::f16(span_capacity * shape.projected_kv_elements()?)?;
        let bytes = vec![0; layout.bytes()];
        let key = backend.upload(layout, &bytes)?;
        let value = backend.upload(layout, &bytes)?;
        let output_layout = BufferLayout::f32(shape.query_elements()?)?;
        let query = backend.upload(output_layout, &vec![0; output_layout.bytes()])?;
        let position = backend.upload(BufferLayout::u32(1)?, &(position as u32).to_le_bytes())?;
        Ok(Self {
            key,
            value,
            query,
            position,
            output_layout,
        })
    }
}

fn decode<B: Backend>(
    backend: &mut B,
    row: AttentionDecodeRow<'_, B::Buffer>,
    rows: bool,
) -> Result<(), BackendError> {
    if rows {
        let width = row.shape.query_elements()?;
        backend.attention_decode_rows(DecodeRows {
            query: Rows::new(row.query, 1, width)?,
            output: RowsMut::new(row.output, 1, width)?,
            rows: &[DecodeRow {
                cache: row.cache,
                position: row.position,
            }],
            shared_tokens: 0,
            shape: row.shape,
        })
    } else {
        backend.attention_decode_spans(row.query, row.cache, row.output, row.shape, row.position)
    }
}

fn read_spans<'a, T>(
    key: &'a T,
    value: &'a T,
    mapped: usize,
    capacity: usize,
    span_count: usize,
) -> Result<Vec<KvReadSpan<'a, T>>, BackendError> {
    (0..span_count)
        .map(|start| {
            let tokens = if start + 1 == span_count {
                mapped - start
            } else {
                1
            };
            KvReadSpan::new(key, value, start, tokens, capacity)
        })
        .collect()
}
