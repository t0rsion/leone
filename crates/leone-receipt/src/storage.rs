use crate::schema::filename_timestamp;
use crate::{AuditKind, QualityReceipt, ResponseReceipt, Result};
use jiff::{tz::Offset, Timestamp};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const INDEX_HEADER: &str =
    "# Receipt index\n\n| Date | Kind | Receipt ID | Headline |\n|---|---|---|---|\n";

/// Writes a quality receipt and appends its metric or audit headline to `INDEX.md`.
pub fn write_quality_receipt(
    receipts_dir: impl AsRef<Path>,
    receipt: &QualityReceipt,
) -> Result<PathBuf> {
    let headline = quality_headline(receipt);
    write_receipt(
        receipts_dir.as_ref(),
        "quality",
        receipt.receipt_id,
        receipt.created_utc,
        &headline,
        &receipt.to_json()?,
    )
}

fn quality_headline(receipt: &QualityReceipt) -> String {
    match (
        &receipt.audit,
        &receipt.metrics,
        &receipt.batch_invariance,
        &receipt.branch_equivalence,
    ) {
        (Some(audit), _, None, None) => {
            let kind = match audit.kind {
                AuditKind::ServedOutput => "served-output",
                AuditKind::Replay => "replay",
            };
            let position = audit
                .first_crossing_position
                .map_or_else(|| "none".to_owned(), |position| position.to_string());
            format!(
                "{kind} audit: {}/{} digests matched, first crossing {position}",
                audit.digests.matched, audit.digests.compared
            )
        }
        (None, Some(metrics), None, None) => format!("{:.6} mean KLD nats", metrics.kld.mean),
        (None, None, Some(metric), None) => format!(
            "{} mismatching floats over {} comparisons",
            metric.mismatching_floats, metric.compared_floats
        ),
        (None, None, None, Some(metric)) => format!(
            "{} mismatching rows over {} branch rows",
            metric.mismatching_rows, metric.compared_rows
        ),
        _ => "invalid quality metric selection".to_owned(),
    }
}

/// Writes a signed served-response receipt and appends it to `INDEX.md`.
pub fn write_response_receipt(
    receipts_dir: impl AsRef<Path>,
    receipt: &ResponseReceipt,
) -> Result<PathBuf> {
    write_receipt(
        receipts_dir.as_ref(),
        "response",
        receipt.claim.receipt_id,
        receipt.claim.created_utc,
        &format!("{} served tokens", receipt.claim.generated_tokens),
        &receipt.to_json()?,
    )
}

fn write_receipt(
    receipts_dir: &Path,
    kind: &str,
    receipt_id: uuid::Uuid,
    created_utc: Timestamp,
    headline: &str,
    json: &[u8],
) -> Result<PathBuf> {
    fs::create_dir_all(receipts_dir)?;
    let short_id = &receipt_id.simple().to_string()[..8];
    let filename = format!("{}-{kind}-{short_id}.json", filename_timestamp(created_utc));
    let path = receipts_dir.join(filename);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    file.write_all(json)?;

    let index_path = receipts_dir.join("INDEX.md");
    let needs_header = index_path
        .metadata()
        .map(|metadata| metadata.len() == 0)
        .unwrap_or(true);
    let mut index = OpenOptions::new()
        .create(true)
        .append(true)
        .open(index_path)?;
    if needs_header {
        index.write_all(INDEX_HEADER.as_bytes())?;
    }
    let date = Offset::UTC.to_datetime(created_utc);
    writeln!(
        index,
        "| {:04}-{:02}-{:02} | {kind} | `{receipt_id}` | {headline} |",
        date.year(),
        date.month(),
        date.day()
    )?;
    Ok(path)
}

/// Writes an audit transcript exclusively without adding an index row.
pub fn write_audit_transcript(
    receipts_dir: impl AsRef<Path>,
    record: &crate::AuditTranscript,
) -> Result<PathBuf> {
    let bytes = record.to_json()?;
    let directory = receipts_dir.as_ref().join("audit");
    fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{}.json", record.response.claim.receipt_id));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    file.write_all(&bytes)?;
    Ok(path)
}

/// Reads and validates the audit transcript for one receipt ID.
pub fn read_audit_transcript(
    receipts_dir: impl AsRef<Path>,
    receipt_id: uuid::Uuid,
) -> Result<crate::AuditTranscript> {
    let path = receipts_dir
        .as_ref()
        .join("audit")
        .join(format!("{receipt_id}.json"));
    let record = crate::AuditTranscript::from_json(&fs::read(path)?)?;
    if record.response.claim.receipt_id != receipt_id {
        return Err(crate::Error::validation(
            "audit transcript receipt ID differs",
        ));
    }
    Ok(record)
}
