use super::*;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OracleMetadata {
    description: String,
    engine: EngineRef,
    dtype: String,
}

pub(super) struct OracleRows {
    reader: BufReader<File>,
    rows: usize,
    row_bytes: usize,
    pub metadata: Oracle,
}

impl OracleRows {
    pub fn open(source: &ReferenceSource, transcript: &[u32]) -> Result<Option<Self>> {
        let ReferenceSource::Oracle {
            logits,
            tokens,
            metadata,
        } = source
        else {
            return Ok(None);
        };
        let provenance = read_metadata(metadata)?;
        let artifact_sha256 = sha256_file(logits)?;
        let encoded = std::fs::read(tokens)?;
        if encoded.len() % 4 != 0 || encoded.len() < 4 {
            return Err(
                invalid("oracle token artifact must contain little-endian u32 tokens").into(),
            );
        }
        let tokens: Vec<_> = encoded
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if !transcript.starts_with(&tokens) {
            return Err(
                invalid("oracle token stream binding differs from transcript prefix").into(),
            );
        }
        Ok(Some(Self {
            reader: BufReader::new(File::open(logits)?),
            rows: tokens.len() - 1,
            row_bytes: 0,
            metadata: Oracle {
                description: provenance.description,
                artifact_sha256,
                engine: provenance.engine,
                dtype: provenance.dtype,
            },
        }))
    }

    pub fn validate_dimensions(&mut self, vocab: usize) -> Result<()> {
        let row_bytes = vocab
            .checked_mul(4)
            .ok_or_else(|| invalid("oracle row size overflowed"))?;
        let bytes = self
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| invalid("oracle artifact dimensions overflowed"))?;
        if self.reader.get_ref().metadata()?.len() != bytes as u64 {
            return Err(invalid(
                "oracle logit artifact size differs from token stream and vocabulary",
            )
            .into());
        }
        self.row_bytes = row_bytes;
        Ok(())
    }

    pub(super) fn host_bytes(&self) -> Result<usize> {
        let metadata = serde_json::to_vec(&self.metadata)?.len();
        self.reader
            .capacity()
            .checked_add(metadata)
            .ok_or_else(|| invalid("oracle host memory size overflowed").into())
    }

    pub fn read(&mut self, row: usize, output: &mut [f32]) -> Result<bool> {
        if row >= self.rows {
            return Ok(false);
        }
        self.reader
            .seek(SeekFrom::Start((row * self.row_bytes) as u64))?;
        let mut bytes = [0; 4096];
        for chunk in output.chunks_mut(bytes.len() / 4) {
            let encoded = &mut bytes[..chunk.len() * 4];
            self.reader.read_exact(encoded)?;
            crate::quality::decode_f32(encoded, chunk);
        }
        Ok(true)
    }
}

fn read_metadata(path: &Path) -> Result<OracleMetadata> {
    let bytes = std::fs::read(path).map_err(|error| {
        invalid(format!(
            "oracle metadata binding cannot read {}: {error}",
            path.display()
        ))
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|error| invalid(format!("oracle metadata binding is invalid: {error}")))
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_metadata_supplies_provenance_and_rejects_unknown_fields() {
        let root = tempfile::tempdir().unwrap();
        let logits = root.path().join("oracle.f32");
        let tokens = root.path().join("oracle.tokens");
        let metadata = root.path().join("oracle.json");
        std::fs::write(&logits, [0_u8, 1, 2, 3]).unwrap();
        std::fs::write(&tokens, 1_u32.to_le_bytes()).unwrap();
        std::fs::write(
            &metadata,
            br#"{"description":"reference run","engine":{"name":"llama.cpp","git_commit":"abc123"},"dtype":"bf16"}"#,
        )
        .unwrap();

        let source = ReferenceSource::Oracle {
            logits: logits.clone(),
            tokens,
            metadata,
        };
        let rows = OracleRows::open(&source, &[1]).unwrap().unwrap();
        assert_eq!(rows.metadata.description, "reference run");
        assert_eq!(rows.metadata.engine.name, "llama.cpp");
        assert_eq!(rows.metadata.engine.git_commit, "abc123");
        assert_eq!(rows.metadata.dtype, "bf16");
        assert_eq!(rows.metadata.artifact_sha256, sha256_file(&logits).unwrap());
        assert_eq!(
            rows.host_bytes().unwrap(),
            rows.reader.capacity() + serde_json::to_vec(&rows.metadata).unwrap().len()
        );

        let invalid_metadata = root.path().join("invalid.json");
        std::fs::write(
            &invalid_metadata,
            br#"{"description":"reference run","engine":{"name":"llama.cpp","git_commit":"abc123"},"dtype":"bf16","artifact_sha256":"00"}"#,
        )
        .unwrap();
        let source = ReferenceSource::Oracle {
            logits,
            tokens: root.path().join("oracle.tokens"),
            metadata: invalid_metadata,
        };
        let error = match OracleRows::open(&source, &[1]) {
            Ok(_) => panic!("unknown oracle metadata field was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("unknown field"));

        let nested_invalid_metadata = root.path().join("nested-invalid.json");
        std::fs::write(
            &nested_invalid_metadata,
            br#"{"description":"reference run","engine":{"name":"llama.cpp","git_commit":"abc123","extra":true},"dtype":"bf16"}"#,
        )
        .unwrap();
        let source = ReferenceSource::Oracle {
            logits: root.path().join("oracle.f32"),
            tokens: root.path().join("oracle.tokens"),
            metadata: nested_invalid_metadata,
        };
        assert!(OracleRows::open(&source, &[1]).is_err());

        let source = ReferenceSource::Oracle {
            logits: root.path().join("oracle.f32"),
            tokens: root.path().join("oracle.tokens"),
            metadata: root.path().join("missing.json"),
        };
        let error = match OracleRows::open(&source, &[1]) {
            Ok(_) => panic!("missing oracle metadata was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("oracle metadata binding"));
    }
}
