//! SHA-256 helpers and the per-row logit digest.

use sha2::{Digest, Sha256};

/// The identifier for the per-row logit digest definition.
///
/// Leaves hash `0x00 || chunk` for consecutive 4 KiB chunks of little-endian FP32 bytes.
/// The row hashes `0x01 || ordered leaf digests`, without a vocabulary-size prefix.
pub const LOGIT_DIGEST_DEFINITION: &str = "sha256-tree-4k-1";

/// Returns the lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Returns the `sha256-tree-4k-1` digest of a row's little-endian FP32 bytes.
///
/// Leaves hash `0x00 || chunk` for consecutive 4 KiB chunks, including a shorter final chunk.
/// The row hashes `0x01 || ordered leaf digests`; an empty row hashes only `0x01`.
/// Device backends compute the same digest; see [`crate::Backend::logit_digest_rows`].
pub fn logit_digest_sha256_tree(row: &[f32]) -> [u8; 32] {
    let mut root = Sha256::new();
    root.update([1]);
    for chunk in row.chunks(1024) {
        let mut leaf = Sha256::new();
        leaf.update([0]);
        for value in chunk {
            leaf.update(value.to_le_bytes());
        }
        root.update(leaf.finalize());
    }
    root.finalize().into()
}

pub(crate) fn logit_digest_from_words(words: &[u32; 8]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (out, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *out = word.to_le_bytes();
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_matches_fips_180_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    fn independent_digest(row: &[f32]) -> [u8; 32] {
        let bytes: Vec<u8> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
        let mut root_bytes = vec![0x01];
        for chunk in bytes.chunks(4096) {
            let leaf_bytes = [b"\x00".as_slice(), chunk].concat();
            root_bytes.extend_from_slice(&Sha256::digest(leaf_bytes));
        }
        Sha256::digest(root_bytes).into()
    }

    #[test]
    fn chunk_boundary_vectors_match_independent_computation() {
        for (length, expected) in VECTORS {
            let row: Vec<f32> = (0..length)
                .map(|index| (index as f32 - 512.0) / 8.0)
                .collect();
            let digest = logit_digest_sha256_tree(&row);
            assert_eq!(digest, independent_digest(&row), "length {length}");
            let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(hex, expected, "length {length}");
        }
    }

    #[test]
    fn preserves_signed_zero_and_nan_payload_bits() {
        let row = [
            0,
            0x8000_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0001,
            0x7fc0_0002,
        ]
        .map(f32::from_bits);
        assert_eq!(logit_digest_sha256_tree(&row), independent_digest(&row));
        assert_ne!(
            logit_digest_sha256_tree(&[row[0]]),
            logit_digest_sha256_tree(&[row[1]])
        );
        assert_ne!(
            logit_digest_sha256_tree(&[row[4]]),
            logit_digest_sha256_tree(&[row[5]])
        );
    }

    // Python hashlib pins supplement the independent byte-oriented SHA-256 computation.
    const VECTORS: [(usize, &str); 5] = [
        (
            0,
            "4bf5122f344554c53bde2ebb8cd2b7e3d1600ad631c385a5d7cce23c7785459a",
        ),
        (
            17,
            "6df5daea9083e403905251280e2cc013423cf58a1d99f0a764afe5b9f2199cc0",
        ),
        (
            1024,
            "8969dc4594847ef59b6c4399683013b1d11473d1141d26160b71e298d0aac8e0",
        ),
        (
            1025,
            "368590e012e549fc824990eb9486e69026422a04a02262456171beb30c10f1d4",
        ),
        (
            248320,
            "0e66974cea7b5c0661a9f9d866d8e4d95b79eca1e385642f6e819240869d6fda",
        ),
    ];
}
