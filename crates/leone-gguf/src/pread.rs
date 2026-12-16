//! Provides read-only file access without a memory map.
//!
//! Metadata is read once through a buffered clone. Tensor data uses positional
//! reads, so callers can read independent ranges without a shared file cursor.
//! Each requested range is copied. A memory map requires that the file not
//! be truncated while the map is live.

use crate::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

#[derive(Debug)]
pub(crate) struct ReadOnlyFile {
    file: File,
    len: u64,
}

impl ReadOnlyFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    pub(crate) fn try_clone(&self) -> Result<File> {
        Ok(self.file.try_clone()?)
    }

    pub(crate) const fn len(&self) -> u64 {
        self.len
    }

    pub(crate) fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(len)
            .ok_or(Error::IntegerOverflow("tensor range"))?;
        if end > self.len {
            return Err(Error::TensorOutOfBounds {
                tensor: "requested range".to_owned(),
            });
        }
        let len = usize::try_from(len).map_err(|_| Error::IntegerOverflow("tensor length"))?;
        let mut bytes = allocate_bytes(len, "tensor bytes")?;
        self.file.read_exact_at(&mut bytes, offset)?;
        Ok(bytes)
    }

    pub(crate) fn read_into(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or(Error::IntegerOverflow("verified file range"))?;
        if end > self.len {
            return Err(Error::ChangedDuringVerifiedRead);
        }
        self.file.read_exact_at(bytes, offset)?;
        Ok(())
    }

    pub(crate) fn still_same_length(&self) -> Result<bool> {
        Ok(self.file.metadata()?.len() == self.len)
    }
}

fn allocate_bytes(len: usize, what: &'static str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::Allocation { what, count: len })?;
    bytes.resize(len, 0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_tensor_buffer_returns_allocation_error() {
        assert!(matches!(
            allocate_bytes(usize::MAX, "tensor bytes"),
            Err(Error::Allocation {
                what: "tensor bytes",
                count: usize::MAX,
            })
        ));
    }
}
