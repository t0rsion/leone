use super::*;

pub(super) fn inspect_gguf(path: &Path) -> Result<(), Box<dyn Error>> {
    let gguf = Gguf::open(path)?;
    let inspection = inspect_gguf_model(&gguf)?;
    let by_dtype = tensor_dtype_bytes(&gguf)?;
    let by_class = tensor_class_bytes(&gguf)?;
    print_gguf_summary(path, &gguf, &inspection);
    print_tensor_storage(by_dtype);
    print_tensor_classes(&by_class);
    Ok(())
}

fn tensor_dtype_bytes(gguf: &Gguf) -> Result<BTreeMap<GgmlType, (u64, u64)>, io::Error> {
    let mut by_dtype: BTreeMap<GgmlType, (u64, u64)> = BTreeMap::new();
    for tensor in gguf.tensors() {
        let entry = by_dtype.entry(tensor.dtype).or_default();
        entry.0 = entry
            .0
            .checked_add(1)
            .ok_or_else(|| invalid_data("dtype tensor count overflowed"))?;
        entry.1 = entry
            .1
            .checked_add(tensor.n_bytes)
            .ok_or_else(|| invalid_data("dtype byte total overflowed"))?;
    }
    Ok(by_dtype)
}

fn print_gguf_summary(path: &Path, gguf: &Gguf, inspection: &GgufInspection) {
    println!("GGUF summary");
    println!("  file                 {}", path.display());
    println!("  version              {}", gguf.version());
    println!("  alignment            {}", gguf.alignment());
    println!("  metadata entries     {}", gguf.metadata().len());
    println!("  tensors              {}", gguf.tensors().len());
    match inspection {
        GgufInspection::Text(model) => {
            print_checked_text_summary(model);
            match model.tensor_layout_status(gguf.tensors()) {
                Ok(status) => println!("  tensor layout        {status}"),
                Err(error) => println!("  tensor layout        unsupported ({error})"),
            }
        }
        GgufInspection::MetadataOnly(architecture) => {
            println!("  architecture         {}", architecture.architecture);
            print_architecture_support(architecture);
            println!("  text config          unavailable (text runtime unsupported)");
            println!(
                "  load readiness       metadata-only (weights and tensor layout not checked)"
            );
        }
    }
}

fn print_checked_text_summary(model: &CheckedTextConfig) {
    match model {
        CheckedTextConfig::Dense(config) => print_dense_summary(config),
        CheckedTextConfig::Hybrid(config) => print_hybrid_summary(config),
    }
}

fn print_dense_summary(model: &ModelConfig) {
    println!("  architecture         {}", model.architecture);
    let architecture = leone_gguf::architecture_support(&model.architecture);
    print_architecture_support(&architecture);
    println!("  text config          checked");
    println!("  layers               {}", model.n_layer);
    println!("  embedding length     {}", model.n_embd);
    println!("  feed-forward length  {}", model.n_ff);
    println!("  attention heads      {}", model.n_head);
    println!("  KV heads             {}", model.n_head_kv);
    println!("  context length       {}", model.context_length);
    println!("  vocabulary size      {}", model.vocab_size);
    println!("  tokenizer            {}", model.tokenizer.model);
    println!("  RoPE theta           {}", model.rope_theta);
    print_rope_fields(model);
}

fn print_hybrid_summary(model: &leone_gguf::qwen35::Qwen35Config) {
    let dimensions = model.dimensions();
    let architecture = leone_gguf::architecture_support("qwen35");
    println!("  architecture         qwen35");
    print_architecture_support(&architecture);
    println!("  text config          checked");
    println!("  layers               {}", model.slots().len());
    println!("  embedding length     {}", dimensions.hidden);
    println!("  feed-forward length  {}", dimensions.feed_forward);
    println!("  attention heads      {}", dimensions.attention_heads);
    println!("  KV heads             {}", dimensions.attention_kv_heads);
    println!("  context length       {}", dimensions.context_length);
    println!("  RoPE theta           {}", dimensions.rope_theta);
    println!("  RMS epsilon          {}", dimensions.rms_epsilon);
}

fn print_architecture_support(architecture: &ArchitectureSupport) {
    println!("  architecture class   {}", architecture.class.name());
    println!("  metadata probe       {}", architecture.metadata_probe);
}

fn print_rope_fields(model: &ModelConfig) {
    match &model.rope_scaling {
        Some(scaling) => println!(
            "  RoPE scaling         {}",
            scaling.kind.as_deref().unwrap_or("fields present")
        ),
        None => println!("  RoPE scaling         not present"),
    }
    println!("  RMS epsilon          {}", model.rms_eps);
    match model.head_dim {
        Some(head_dim) => println!("  head dimension       {head_dim}"),
        None => println!("  head dimension       not present"),
    }
}

fn print_tensor_storage(by_dtype: BTreeMap<GgmlType, (u64, u64)>) {
    println!();
    println!("Tensor storage by dtype");
    println!(
        "  {:<10} {:>8} {:>16} {:>8}",
        "dtype", "tensors", "bytes", "scalar"
    );
    for (dtype, (count, bytes)) in by_dtype {
        let support = leone_gguf::quantization_support(dtype);
        println!(
            "  {:<10} {:>8} {:>16} {:>8}",
            dtype,
            count,
            bytes,
            support.is_some_and(|value| value.scalar_oracle),
        );
    }
}

fn print_tensor_classes(by_class: &BTreeMap<TensorClass, u64>) {
    println!();
    println!("weights_resident_bytes_by_class");
    println!("  {:<10} {:>16}", "class", "bytes");
    for class in TensorClass::all() {
        println!("  {:<10} {:>16}", class.name(), by_class[&class]);
    }
}

fn tensor_class_bytes(gguf: &Gguf) -> Result<BTreeMap<TensorClass, u64>, io::Error> {
    let mut totals = TensorClass::zero_map();
    for tensor in gguf.tensors() {
        let class = TensorClass::from_gguf_name(&tensor.name);
        let total = totals[&class]
            .checked_add(tensor.n_bytes)
            .ok_or_else(|| invalid_data(format!("{class:?} tensor byte total overflowed")))?;
        totals.insert(class, total);
    }
    Ok(totals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_inspect_reads_metadata_only_architectures_from_parsed_fixtures() {
        for architecture in ["qwen3moe", "qwen3vl", "qwen3next"] {
            let fixture = minimal_metadata_only_gguf(architecture);
            inspect_gguf(fixture.path()).expect("metadata-only GGUF inspection");
            let gguf = Gguf::open(fixture.path()).expect("parsed GGUF fixture");
            assert_eq!(gguf.tensors().len(), 1);
            assert!(ModelConfig::from_metadata(gguf.metadata()).is_err());
            let GgufInspection::MetadataOnly(support) =
                inspect_gguf_model(&gguf).expect("metadata-only support report")
            else {
                panic!("metadata-only architecture entered the runtime parser");
            };
            assert_eq!(support.architecture, architecture);
            assert!(support.metadata_probe);
            assert_ne!(support.class, leone_gguf::ArchitectureClass::DenseGqa);
        }
    }

    #[test]
    fn gguf_inspect_rejects_unknown_llama_prefix() {
        let fixture = minimal_metadata_only_gguf("llama4");
        let gguf = Gguf::open(fixture.path()).expect("parsed GGUF fixture");
        let error = inspect_gguf_model(&gguf)
            .err()
            .expect("unsupported architecture must fail");
        assert!(error.to_string().contains("text runtime architecture"));
    }

    fn minimal_metadata_only_gguf(architecture: &str) -> tempfile::NamedTempFile {
        use std::io::Write as _;

        let mut file = tempfile::NamedTempFile::new().expect("temporary GGUF");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        append_gguf_string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&(leone_gguf::ValueType::String as u32).to_le_bytes());
        append_gguf_string(&mut bytes, architecture);
        append_gguf_string(&mut bytes, "token_embedding");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&leone_gguf::GgmlType::F32.code().to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend_from_slice(&[0; 4]);
        file.write_all(&bytes).expect("write GGUF");
        file.flush().expect("flush GGUF");
        file
    }

    fn append_gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
}
