use leone::KvCacheDtype;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    error::Error,
    fs::File,
    io::{BufReader, Read, Write},
    num::NonZeroUsize,
    path::Path,
};

pub type GateResult<T = ()> = Result<T, Box<dyn Error>>;

pub struct Arguments(BTreeMap<String, String>);

impl Arguments {
    pub fn read(allowed: &[&str], usage: &str) -> GateResult<Self> {
        let mut arguments = BTreeMap::new();
        let mut source = std::env::args().skip(1);
        while let Some(key) = source.next() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!("unknown argument {key}; {usage}").into());
            }
            let value = source
                .next()
                .ok_or_else(|| format!("missing value for {key}"))?;
            if arguments.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate argument {key}").into());
            }
        }
        Ok(Self(arguments))
    }

    pub fn required(&self, name: &str) -> GateResult<&str> {
        self.0
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| format!("missing {name}").into())
    }

    pub fn value<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.0.get(name).map_or(default, String::as_str)
    }

    pub fn positive(&self, name: &str, default: &str) -> GateResult<usize> {
        Ok(self.value(name, default).parse::<NonZeroUsize>()?.get())
    }

    pub fn kv_dtype(&self) -> GateResult<KvCacheDtype> {
        match self.value("--kv-dtype", "f16") {
            "f16" => Ok(KvCacheDtype::F16),
            "f32" => Ok(KvCacheDtype::F32),
            "q8" => Ok(KvCacheDtype::Q8),
            _ => Err("KV dtype must be f16, f32, or q8".into()),
        }
    }
}

pub fn read_tokens(path: &Path) -> GateResult<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("token file must contain nonempty u32 little-endian data".into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

pub fn sha256(path: &Path) -> GateResult<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buffer[..count]);
    }
}

pub fn write_json(path: &Path, value: &Value) -> GateResult {
    let mut file = File::create_new(path)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}
