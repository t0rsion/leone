use crate::Result;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

pub struct Options {
    pub logits: PathBuf,
    pub metadata: PathBuf,
    pub out: PathBuf,
    pub vocab: usize,
    pub cross_stride: usize,
    pub fuzz_cases: usize,
    pub timing_stride: usize,
    pub threads: usize,
    pub skip_timing: bool,
}

impl Options {
    pub fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mut values = BTreeMap::new();
        let mut skip_timing = false;
        while let Some(flag) = args.next() {
            if flag == "--skip-timing" {
                skip_timing = true;
                continue;
            }
            let value = args.next().ok_or(format!("missing value for {flag}"))?;
            if values.insert(flag.clone(), value).is_some() {
                return Err(format!("duplicate option {flag}").into());
            }
        }
        let options = Self::from_values(&mut values, skip_timing)?;
        if !values.is_empty() {
            return Err(format!("unknown options: {:?}", values.keys()).into());
        }
        Ok(options)
    }

    fn from_values(values: &mut BTreeMap<String, String>, skip_timing: bool) -> Result<Self> {
        Ok(Self {
            logits: required(values, "--logits")?.into(),
            metadata: required(values, "--capture-metadata")?.into(),
            out: required(values, "--out")?.into(),
            vocab: positive(required(values, "--vocab")?)?,
            cross_stride: positive(values.remove("--cross-stride").unwrap_or("1".into()))?,
            fuzz_cases: values
                .remove("--fuzz-cases")
                .unwrap_or("1000000".into())
                .parse()?,
            timing_stride: positive(values.remove("--timing-stride").unwrap_or("32".into()))?,
            threads: positive(values.remove("--threads").unwrap_or("5".into()))?,
            skip_timing,
        })
    }
}

fn required(values: &mut BTreeMap<String, String>, key: &str) -> Result<String> {
    values
        .remove(key)
        .ok_or_else(|| format!("missing {key}").into())
}

fn positive(value: String) -> Result<usize> {
    let number = value.parse()?;
    if number == 0 {
        return Err("vocab, strides, and threads must be positive".into());
    }
    Ok(number)
}

pub struct Rows {
    file: File,
    bytes: Vec<u8>,
    pub count: usize,
    pub byte_length: u64,
}

impl Rows {
    pub fn open(options: &Options) -> Result<Self> {
        let file = File::open(&options.logits)?;
        let byte_length = file.metadata()?.len();
        let width = options
            .vocab
            .checked_mul(4)
            .ok_or("vocab overflows row width")?;
        options
            .vocab
            .checked_add(7)
            .ok_or("vocab overflows top-k")?;
        if byte_length == 0 || byte_length % width as u64 != 0 {
            return Err("logits must contain complete, nonempty rows".into());
        }
        Ok(Self {
            file,
            bytes: vec![0; width],
            count: usize::try_from(byte_length / width as u64)?,
            byte_length,
        })
    }

    pub fn read(&mut self, index: usize) -> Result<Vec<f32>> {
        self.file
            .seek(SeekFrom::Start(index as u64 * self.bytes.len() as u64))?;
        self.file.read_exact(&mut self.bytes)?;
        Ok(self
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
}
