use std::io::Write;

const HEADER_BYTES: usize = 24;
const ALIGNMENT: usize = 32;

/// Writes the synthetic Qwen3.5 GGUF fixture with a selected message end token.
pub(crate) fn hybrid_model(stop_token: Option<u32>) -> tempfile::NamedTempFile {
    let bytes = fixture_bytes(stop_token);
    let mut file = tempfile::NamedTempFile::new().expect("Qwen3.5 GGUF fixture");
    file.write_all(&bytes).expect("write Qwen3.5 GGUF fixture");
    file
}

fn fixture_bytes(stop_token: Option<u32>) -> Vec<u8> {
    let source = decode_hex(include_str!(
        "../../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex"
    ));
    let tensor_count = read_u64(&source, 8);
    let metadata_count = read_u64(&source, 16);
    let metadata_end = metadata_end(&source, metadata_count);
    let descriptor_end = tensor_descriptor_end(&source, metadata_end, tensor_count);
    let data_start = align_up(descriptor_end);
    let metadata = rewrite_metadata(&source, metadata_count, stop_token.unwrap_or(7));
    let descriptors = &source[metadata_end..descriptor_end];
    let data = &source[data_start..];
    let mut output = source[..HEADER_BYTES].to_vec();
    output[16..24].copy_from_slice(&(metadata_count + 2).to_le_bytes());
    output.extend_from_slice(&metadata);
    output.extend_from_slice(descriptors);
    output.resize(align_up(output.len()), 0);
    output.extend_from_slice(data);
    output
}

fn decode_hex(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks_exact(2)
        .map(|digits| {
            u8::from_str_radix(std::str::from_utf8(digits).expect("fixture hex"), 16)
                .expect("fixture hex digit")
        })
        .collect()
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("u32 in fixture"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("u64 in fixture"),
    )
}

fn read_string(bytes: &[u8], offset: usize) -> (&str, usize) {
    let length = usize::try_from(read_u64(bytes, offset)).expect("fixture string length");
    let start = offset + 8;
    let end = start + length;
    (
        std::str::from_utf8(&bytes[start..end]).expect("fixture metadata key"),
        end,
    )
}

fn metadata_end(bytes: &[u8], count: u64) -> usize {
    let mut offset = HEADER_BYTES;
    for _ in 0..count {
        let (_, value) = read_string(bytes, offset);
        let kind = read_u32(bytes, value);
        offset = skip_value(bytes, value + 4, kind);
    }
    offset
}

fn tensor_descriptor_end(bytes: &[u8], metadata_end: usize, count: u64) -> usize {
    let mut offset = metadata_end;
    for _ in 0..count {
        let (_, after_name) = read_string(bytes, offset);
        let dimensions = usize::try_from(read_u32(bytes, after_name)).expect("fixture dimensions");
        offset = after_name + 4 + dimensions * 8 + 4 + 8;
    }
    offset
}

fn skip_value(bytes: &[u8], mut offset: usize, kind: u32) -> usize {
    match kind {
        0 | 1 | 7 => offset + 1,
        2 | 3 => offset + 2,
        4..=6 => offset + 4,
        10..=12 => offset + 8,
        8 => read_string(bytes, offset).1,
        9 => {
            let element_kind = read_u32(bytes, offset);
            let count = read_u64(bytes, offset + 4);
            offset += 12;
            for _ in 0..count {
                offset = skip_value(bytes, offset, element_kind);
            }
            offset
        }
        _ => panic!("unsupported GGUF metadata type {kind}"),
    }
}

fn rewrite_metadata(bytes: &[u8], count: u64, stop_token: u32) -> Vec<u8> {
    let mut offset = HEADER_BYTES;
    let mut metadata = Vec::new();
    let mut vocabulary = None;
    for _ in 0..count {
        let entry_start = offset;
        let (key, after_key) = read_string(bytes, offset);
        let kind = read_u32(bytes, after_key);
        let value_start = after_key + 4;
        let entry_end = skip_value(bytes, value_start, kind);
        match key {
            "tokenizer.ggml.tokens" => {
                let count = array_count(bytes, value_start);
                set_vocabulary(&mut vocabulary, count);
                write_tokens(&mut metadata, count, stop_token);
            }
            "tokenizer.ggml.token_type" => {
                let count = vocabulary.unwrap_or_else(|| array_count(bytes, value_start));
                set_vocabulary(&mut vocabulary, count);
                write_token_types(&mut metadata, count, stop_token);
            }
            _ => metadata.extend_from_slice(&bytes[entry_start..entry_end]),
        }
        offset = entry_end;
    }
    let vocabulary = vocabulary.expect("Qwen3.5 tokenizer vocabulary");
    assert!(
        (stop_token as usize) < vocabulary,
        "stop token is in vocabulary"
    );
    let other_stop = if stop_token == 0 { 1 } else { 0 };
    assert!(
        other_stop < vocabulary,
        "Qwen3.5 vocabulary has two stop tokens"
    );
    write_u32_entry(&mut metadata, "tokenizer.ggml.eos_token_id", stop_token);
    write_string_entry(&mut metadata, "general.name", "fixture");
    metadata
}

fn array_count(bytes: &[u8], value_start: usize) -> usize {
    usize::try_from(read_u64(bytes, value_start + 4)).expect("fixture array length")
}

fn set_vocabulary(vocabulary: &mut Option<usize>, count: usize) {
    if let Some(previous) = vocabulary {
        assert_eq!(*previous, count, "fixture tokenizer arrays differ");
    } else {
        *vocabulary = Some(count);
    }
}

fn write_tokens(bytes: &mut Vec<u8>, count: usize, stop_token: u32) {
    put_string(bytes, "tokenizer.ggml.tokens");
    write_u32(bytes, 9);
    write_u32(bytes, 8);
    write_u64(bytes, count as u64);
    let other_stop = if stop_token == 0 { 1 } else { 0 };
    for token in 0..count {
        let value = if token == stop_token as usize {
            "<|im_end|>".to_owned()
        } else if token == other_stop {
            "<|endoftext|>".to_owned()
        } else {
            format!("synthetic_{token}")
        };
        put_string(bytes, &value);
    }
}

fn write_token_types(bytes: &mut Vec<u8>, count: usize, stop_token: u32) {
    put_string(bytes, "tokenizer.ggml.token_type");
    write_u32(bytes, 9);
    write_u32(bytes, 5);
    write_u64(bytes, count as u64);
    let other_stop = if stop_token == 0 { 1 } else { 0 };
    for token in 0..count {
        let kind = if token == stop_token as usize || token == other_stop {
            3
        } else {
            1
        };
        write_u32(bytes, kind);
    }
}

fn write_u32_entry(bytes: &mut Vec<u8>, key: &str, value: u32) {
    put_string(bytes, key);
    write_u32(bytes, 4);
    write_u32(bytes, value);
}

fn write_string_entry(bytes: &mut Vec<u8>, key: &str, value: &str) {
    put_string(bytes, key);
    write_u32(bytes, 8);
    put_string(bytes, value);
}

fn put_string(bytes: &mut Vec<u8>, value: &str) {
    write_u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}

fn write_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn align_up(value: usize) -> usize {
    value.next_multiple_of(ALIGNMENT)
}
