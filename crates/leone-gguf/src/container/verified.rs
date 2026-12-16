use super::{Gguf, TensorInfo};
use crate::alloc::{AllocationBudget, AllocationGuard, AllocationReservation};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::Mutex;

const SCAN_BYTES: usize = 64 * 1024;
const TOKENIZER_KEYS: [&str; 6] = [
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.tokens",
];

/// Hashes parser-consumed bytes when verified loading is enabled.
pub(super) struct TrackingRead<R> {
    source: R,
    prefix: Option<Sha256>,
    value: Option<Sha256>,
}

impl<R> TrackingRead<R> {
    pub(super) fn new(source: R, verified: bool) -> Self {
        Self {
            source,
            prefix: verified.then(Sha256::new),
            value: None,
        }
    }

    pub(super) fn tracks_identity(&self) -> bool {
        self.prefix.is_some()
    }

    pub(super) fn start_value(&mut self) {
        self.value = Some(Sha256::new());
    }

    pub(super) fn finish_value(&mut self) -> [u8; 32] {
        self.value
            .take()
            .expect("started metadata value")
            .finalize()
            .into()
    }

    pub(super) fn finish(self) -> Option<[u8; 32]> {
        self.prefix.map(|prefix| prefix.finalize().into())
    }
}

impl<R: Read> Read for TrackingRead<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let count = self.source.read(bytes)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.update(&bytes[..count]);
        }
        if let Some(value) = &mut self.value {
            value.update(&bytes[..count]);
        }
        Ok(count)
    }
}

/// Matches common_oracle's sorted `key=sha256(raw value bytes)` tokenizer digest.
pub(super) struct CoreTokenizerHashes {
    values: [Option<[u8; 32]>; TOKENIZER_KEYS.len()],
}

impl CoreTokenizerHashes {
    pub(super) fn new() -> Self {
        Self {
            values: [None; TOKENIZER_KEYS.len()],
        }
    }

    pub(super) fn contains(key: &str) -> bool {
        TOKENIZER_KEYS.contains(&key)
    }

    pub(super) fn record(&mut self, key: &str, digest: [u8; 32]) {
        if let Some(index) = TOKENIZER_KEYS.iter().position(|name| *name == key) {
            self.values[index] = Some(digest);
        }
    }

    pub(super) fn finish(self) -> Option<[u8; 32]> {
        self.values[TOKENIZER_KEYS.len() - 1]?;
        let mut digest = Sha256::new();
        for (key, value) in TOKENIZER_KEYS.into_iter().zip(self.values) {
            if let Some(value) = value {
                digest.update(key.as_bytes());
                digest.update(b"=");
                digest.update(hex(&value));
                digest.update(b"\n");
            }
        }
        Some(digest.finalize().into())
    }
}

fn hex(bytes: &[u8; 32]) -> [u8; 64] {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0; 64];
    for (index, byte) in bytes.iter().enumerate() {
        output[index * 2] = DIGITS[usize::from(byte >> 4)];
        output[index * 2 + 1] = DIGITS[usize::from(byte & 15)];
    }
    output
}

/// Binds a full-file digest to the parser prefix and each complete tensor read.
#[derive(Debug)]
pub struct VerifiedGgufIdentity {
    artifact_sha256: [u8; 32],
    tokenizer_sha256: [u8; 32],
    file_bytes: u64,
}

impl VerifiedGgufIdentity {
    pub const fn artifact_sha256(&self) -> [u8; 32] {
        self.artifact_sha256
    }

    pub const fn tokenizer_sha256(&self) -> [u8; 32] {
        self.tokenizer_sha256
    }

    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }
}

#[derive(Debug)]
pub(super) struct VerifiedReadAudit {
    digests: Mutex<Vec<Option<[u8; 32]>>>,
    _allocation: Option<Box<dyn AllocationGuard>>,
}

impl VerifiedReadAudit {
    pub(super) fn new(count: usize, budget: &dyn AllocationBudget) -> Result<Self> {
        let bytes = allocation_bytes::<Option<[u8; 32]>>(count)?;
        let reservation = (bytes != 0)
            .then(|| budget.reserve(bytes, "verified tensor digests"))
            .transpose()?;
        let mut digests = Vec::new();
        digests
            .try_reserve_exact(count)
            .map_err(|_| Error::Allocation {
                what: "verified tensor digests",
                count,
            })?;
        digests.resize(count, None);
        Ok(Self {
            digests: Mutex::new(digests),
            _allocation: reservation
                .map(|reservation| reservation.commit())
                .transpose()?,
        })
    }

    pub(super) fn record(&self, index: usize, bytes: &[u8]) -> Result<()> {
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        let mut entries = self
            .digests
            .lock()
            .map_err(|_| Error::ChangedDuringVerifiedRead)?;
        match entries[index] {
            Some(previous) if previous != digest => Err(Error::ChangedDuringVerifiedRead),
            _ => {
                entries[index] = Some(digest);
                Ok(())
            }
        }
    }
}

struct ScanSpan {
    start: u64,
    end: u64,
    expected: [u8; 32],
}

struct ScanSpans {
    entries: Vec<ScanSpan>,
    _allocation: Option<Box<dyn AllocationGuard>>,
}

fn allocation_bytes<T>(count: usize) -> Result<u64> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::IntegerOverflow("verified scan allocation"))?;
    u64::try_from(bytes).map_err(|_| Error::IntegerOverflow("verified scan allocation"))
}

fn span(tensor: &TensorInfo, data_offset: u64, expected: [u8; 32]) -> Result<ScanSpan> {
    let start = data_offset
        .checked_add(tensor.offset)
        .ok_or(Error::IntegerOverflow("verified tensor offset"))?;
    let end = start
        .checked_add(tensor.n_bytes)
        .ok_or(Error::IntegerOverflow("verified tensor end"))?;
    Ok(ScanSpan {
        start,
        end,
        expected,
    })
}

fn reserve_spans(
    count: usize,
    budget: &dyn AllocationBudget,
) -> Result<Option<Box<dyn AllocationReservation>>> {
    let bytes = allocation_bytes::<ScanSpan>(count)?;
    Ok((bytes != 0)
        .then(|| budget.reserve(bytes, "verified tensor spans"))
        .transpose()?)
}

fn collect_spans(gguf: &Gguf) -> Result<Vec<ScanSpan>> {
    let audit = gguf.audit.as_ref().ok_or(Error::IncompleteVerifiedRead)?;
    let entries = audit
        .digests
        .lock()
        .map_err(|_| Error::ChangedDuringVerifiedRead)?;
    let count = gguf.tensors.len();
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation {
            what: "verified tensor spans",
            count,
        })?;
    for (tensor, digest) in gguf.tensors.iter().zip(entries.iter()) {
        result.push(span(
            tensor,
            gguf.data_offset,
            digest.ok_or(Error::IncompleteVerifiedRead)?,
        )?);
    }
    result.sort_unstable_by_key(|entry| entry.start);
    Ok(result)
}

fn spans(gguf: &Gguf, budget: &dyn AllocationBudget) -> Result<ScanSpans> {
    let reservation = reserve_spans(gguf.tensors.len(), budget)?;
    let entries = collect_spans(gguf)?;
    let allocation = reservation
        .map(|reservation| reservation.commit())
        .transpose()?;
    Ok(ScanSpans {
        entries,
        _allocation: allocation,
    })
}

struct ScanDigests {
    full: Sha256,
    prefix: Sha256,
    prefix_len: u64,
}

impl ScanDigests {
    fn update(&mut self, offset: u64, bytes: &[u8]) {
        self.full.update(bytes);
        if offset < self.prefix_len {
            let count = usize::try_from((self.prefix_len - offset).min(bytes.len() as u64))
                .expect("count does not exceed the input slice");
            self.prefix.update(&bytes[..count]);
        }
    }
}

fn scan_range(
    gguf: &Gguf,
    start: u64,
    end: u64,
    buffer: &mut [u8],
    digests: &mut ScanDigests,
    mut tensor: Option<&mut Sha256>,
) -> Result<()> {
    let mut offset = start;
    while offset < end {
        let count = usize::try_from((end - offset).min(buffer.len() as u64))
            .expect("count does not exceed the scan buffer");
        gguf.source.read_into(offset, &mut buffer[..count])?;
        digests.update(offset, &buffer[..count]);
        if let Some(digest) = tensor.as_deref_mut() {
            digest.update(&buffer[..count]);
        }
        offset += count as u64;
    }
    Ok(())
}

fn scan_buffer(budget: &dyn AllocationBudget) -> Result<(Vec<u8>, Box<dyn AllocationGuard>)> {
    let reservation = budget.reserve(SCAN_BYTES as u64, "verified scan buffer")?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(SCAN_BYTES)
        .map_err(|_| Error::Allocation {
            what: "verified scan buffer",
            count: SCAN_BYTES,
        })?;
    buffer.resize(SCAN_BYTES, 0);
    Ok((buffer, reservation.commit()?))
}

fn scan_checked_tensor(
    gguf: &Gguf,
    entry: &ScanSpan,
    offset: u64,
    buffer: &mut [u8],
    digests: &mut ScanDigests,
) -> Result<()> {
    scan_range(gguf, offset, entry.start, buffer, digests, None)?;
    let mut tensor = Sha256::new();
    scan_range(
        gguf,
        entry.start,
        entry.end,
        buffer,
        digests,
        Some(&mut tensor),
    )?;
    if <[u8; 32]>::from(tensor.finalize()) != entry.expected {
        return Err(Error::ChangedDuringVerifiedRead);
    }
    Ok(())
}

fn scan_tensors(
    gguf: &Gguf,
    spans: &[ScanSpan],
    buffer: &mut [u8],
    digests: &mut ScanDigests,
) -> Result<()> {
    let mut offset = 0;
    for entry in spans {
        scan_checked_tensor(gguf, entry, offset, buffer, digests)?;
        offset = entry.end;
    }
    scan_range(gguf, offset, gguf.source.len(), buffer, digests, None)
}

fn scan_artifact(gguf: &Gguf, spans: &[ScanSpan], buffer: &mut [u8]) -> Result<[u8; 32]> {
    let parsed_prefix_sha256 = gguf
        .parsed_prefix_sha256
        .ok_or(Error::IncompleteVerifiedRead)?;
    if !gguf.source.still_same_length()? {
        return Err(Error::ChangedDuringVerifiedRead);
    }
    let mut digests = ScanDigests {
        full: Sha256::new(),
        prefix: Sha256::new(),
        prefix_len: gguf.parsed_prefix_len,
    };
    scan_tensors(gguf, spans, buffer, &mut digests)?;
    if !gguf.source.still_same_length()?
        || <[u8; 32]>::from(digests.prefix.finalize()) != parsed_prefix_sha256
    {
        return Err(Error::ChangedDuringVerifiedRead);
    }
    Ok(digests.full.finalize().into())
}

impl Gguf {
    /// Hashes one same-descriptor scan after checking parsed and tensor-read bytes.
    pub fn verified_identity(&self, budget: &dyn AllocationBudget) -> Result<VerifiedGgufIdentity> {
        let tokenizer_sha256 = self.tokenizer_sha256.ok_or(Error::IncompleteVerifiedRead)?;
        let spans = spans(self, budget)?;
        let (mut buffer, _scan_allocation) = scan_buffer(budget)?;
        Ok(VerifiedGgufIdentity {
            artifact_sha256: scan_artifact(self, &spans.entries, &mut buffer)?,
            tokenizer_sha256,
            file_bytes: self.source.len(),
        })
    }
}
