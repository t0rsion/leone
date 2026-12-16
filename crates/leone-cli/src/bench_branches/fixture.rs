use std::path::Path;

fn string(value: &str) -> Vec<u8> {
    let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(value.as_bytes());
    bytes
}

fn tokens() -> Vec<u8> {
    let mut bytes = 8_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&256_u64.to_le_bytes());
    let mut extra = 256;
    for byte in 0..256 {
        let code = if (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte)
        {
            byte
        } else {
            extra += 1;
            extra - 1
        };
        bytes.extend(string(&char::from_u32(code).unwrap().to_string()));
    }
    bytes
}

fn token_types() -> Vec<u8> {
    let mut bytes = 5_u32.to_le_bytes().to_vec();
    bytes.extend_from_slice(&256_u64.to_le_bytes());
    for _ in 0..256 {
        bytes.extend_from_slice(&1_i32.to_le_bytes());
    }
    bytes
}

fn metadata(context_length: u32) -> Vec<(&'static str, u32, Vec<u8>)> {
    let mut values = vec![
        ("general.architecture", 8, string("llama")),
        (
            "llama.rope.freq_base",
            6,
            10000.0_f32.to_le_bytes().to_vec(),
        ),
        ("tokenizer.ggml.model", 8, string("gpt2")),
        ("tokenizer.ggml.pre", 8, string("llama-bpe")),
        ("tokenizer.ggml.tokens", 9, tokens()),
        ("tokenizer.ggml.token_type", 9, token_types()),
        (
            "tokenizer.ggml.merges",
            9,
            [8_u32.to_le_bytes().as_slice(), &0_u64.to_le_bytes()].concat(),
        ),
        (
            "llama.attention.layer_norm_rms_epsilon",
            6,
            0.00001_f32.to_le_bytes().to_vec(),
        ),
    ];
    for (name, value) in [
        ("llama.block_count", 1_u32),
        ("llama.attention.head_count", 1),
        ("llama.attention.head_count_kv", 1),
        ("llama.embedding_length", 32),
        ("llama.feed_forward_length", 32),
        ("llama.vocab_size", 256),
        ("llama.context_length", context_length),
        ("llama.attention.key_length", 32),
    ] {
        values.push((name, 4, value.to_le_bytes().to_vec()));
    }
    values
}

fn tensor_shapes() -> Vec<(&'static str, Vec<u64>)> {
    let mut tensors = vec![
        ("token_embd.weight", vec![32, 256]),
        ("output.weight", vec![32, 256]),
    ];
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ] {
        tensors.push((name, vec![32, 32]));
    }
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        tensors.push((name, vec![32]));
    }
    tensors
}

pub(crate) fn write_model(path: &Path) {
    write_model_with_context(path, 64);
}

/// Writes the one-layer dense fixture with a `context_length` model context.
pub(crate) fn write_model_with_context(path: &Path, context_length: u32) {
    let metadata = metadata(context_length);
    let tensors = tensor_shapes();
    let mut file = b"GGUF".to_vec();
    file.extend_from_slice(&3_u32.to_le_bytes());
    file.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, kind, value) in metadata {
        file.extend(string(key));
        file.extend_from_slice(&kind.to_le_bytes());
        file.extend(value);
    }
    let mut data = Vec::new();
    for (name, shape) in tensors {
        file.extend(string(name));
        file.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for dimension in &shape {
            file.extend_from_slice(&dimension.to_le_bytes());
        }
        let dtype = if shape.len() == 1 { 0_u32 } else { 8 };
        file.extend_from_slice(&dtype.to_le_bytes());
        file.extend_from_slice(&(data.len() as u64).to_le_bytes());
        tensor_data(&shape, &mut data);
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

fn tensor_data(shape: &[u64], data: &mut Vec<u8>) {
    if shape.len() == 1 {
        for _ in 0..shape[0] {
            data.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        return;
    }
    for block in 0..shape.iter().product::<u64>() / 32 {
        data.extend_from_slice(&0x2000_u16.to_le_bytes());
        for index in 0..32 {
            data.push((((block * 32 + index) % 17) as i8 - 8) as u8);
        }
    }
}
