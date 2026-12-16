use super::*;

pub(in crate::server) fn recovery_lease_bound_for_root(root: &Path) -> io::Result<u64> {
    let root_bytes = u64::try_from(root.as_os_str().len())
        .map_err(|_| invalid_data("session store path is too large"))?;
    let fixed = u64::try_from(
        std::mem::size_of::<SessionReferenceLease>()
            .saturating_add(std::mem::size_of::<RecoverySlot>())
            .saturating_add(std::mem::size_of::<(String, SessionReferenceLease)>()),
    )
    .map_err(|_| invalid_data("session reference lease size does not fit a byte bound"))?;
    let path_bytes = checked_bound_add(root_bytes, 128, "session reference path bound overflowed")?;
    let path_bound = checked_bound_mul(path_bytes, 2, "session reference path bound overflowed")?;
    let all_paths = checked_bound_mul(path_bound, 4, "session reference lease bound overflowed")?;
    let fixed = checked_bound_add(fixed, 64, "session reference lease bound overflowed")?;
    checked_bound_add(fixed, all_paths, "session reference lease bound overflowed")
}

fn checked_bound_add(left: u64, right: u64, message: &'static str) -> io::Result<u64> {
    left.checked_add(right).ok_or_else(|| invalid_data(message))
}

fn checked_bound_mul(left: u64, right: u64, message: &'static str) -> io::Result<u64> {
    left.checked_mul(right).ok_or_else(|| invalid_data(message))
}

pub(in crate::server) fn recovery_table_bound(limit: usize) -> Result<u64, Box<dyn Error>> {
    let count = u64::try_from(limit)
        .map_err(|_| invalid_data("session recovery limit does not fit a byte bound"))?;
    if count == 0 {
        return Ok(0);
    }
    let entry = u64::try_from(std::mem::size_of::<(String, SessionReferenceLease)>())
        .map_err(|_| invalid_data("session recovery entry does not fit a byte bound"))?;
    let bytes = checked_bound_mul(count, entry, "session recovery table size overflowed")?;
    Ok(checked_bound_add(
        bytes,
        64,
        "session recovery table size overflowed",
    )?)
}

pub(in crate::server) fn persisted_cache_table_bound(limit: usize) -> Result<u64, Box<dyn Error>> {
    let count = u64::try_from(limit)
        .map_err(|_| invalid_data("persisted cache limit does not fit a byte bound"))?;
    if count == 0 {
        return Ok(0);
    }
    let bytes = checked_bound_mul(
        count,
        PERSISTED_ARCHIVE_TABLE_ENTRY_BYTES,
        "persisted cache table size overflowed",
    )?;
    Ok(checked_bound_add(
        bytes,
        128,
        "persisted cache table size overflowed",
    )?)
}

pub(in crate::server) fn session_archive_json_bound(
    token_count: usize,
) -> Result<u64, Box<dyn Error>> {
    leone::SessionArchive::max_json_len(token_count)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| invalid_data("session archive JSON size overflowed").into())
}

/// Bounds the host bytes one persist holds: the checkpoint clone, the serialization buffer,
/// and scratch for the digest and file names.
///
/// The clone holds at most `token_count` tokens and `token_count` prefill chunk sizes, because
/// every recorded chunk is nonzero and the chunks sum to at most the token count.
pub(in crate::server) fn session_archive_persist_bound(
    token_count: usize,
) -> Result<u64, Box<dyn Error>> {
    let per_token = std::mem::size_of::<u32>() + std::mem::size_of::<usize>();
    let checkpoint_bytes = u64::try_from(token_count)
        .ok()
        .and_then(|count| count.checked_mul(per_token as u64))
        .ok_or_else(|| invalid_data("session archive checkpoint size overflowed"))?;
    checkpoint_bytes
        .checked_add(session_archive_json_bound(token_count)?)
        .and_then(|bytes| bytes.checked_add(SESSION_ARCHIVE_FIXED_BYTES))
        .ok_or_else(|| invalid_data("session archive storage size overflowed").into())
}

pub(in crate::server) fn session_archive_restore_bound(
    serialized_bytes: u64,
) -> Result<u64, Box<dyn Error>> {
    let decoded_tokens = serialized_bytes
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| invalid_data("session archive token storage size overflowed"))?;
    let replay_copies = decoded_tokens
        .checked_mul(2)
        .ok_or_else(|| invalid_data("session archive replay size overflowed"))?;
    SESSION_ARCHIVE_FIXED_BYTES
        .checked_add(replay_copies)
        .ok_or_else(|| invalid_data("session archive restore size overflowed").into())
}

pub(in crate::server) fn stored_archive_metadata_bound(
    session_id: &str,
    archive: &StoredArchive,
) -> Result<u64, Box<dyn Error>> {
    let digest = u64::try_from(archive.blob_sha256.len())
        .map_err(|_| invalid_data("session digest length does not fit a byte bound"))?;
    stored_archive_metadata_bound_parts(session_id, digest)
}

pub(in crate::server) fn stored_archive_metadata_bound_for_id(
    session_id: &str,
) -> Result<u64, Box<dyn Error>> {
    stored_archive_metadata_bound_parts(session_id, 64)
}

fn stored_archive_metadata_bound_parts(
    session_id: &str,
    digest_bytes: u64,
) -> Result<u64, Box<dyn Error>> {
    let session_id = u64::try_from(session_id.len())
        .map_err(|_| invalid_data("session ID length does not fit a byte bound"))?;
    SESSION_ARCHIVE_FIXED_BYTES
        .checked_add(STORED_ARCHIVE_METADATA_FIXED_BYTES)
        .and_then(|bytes| bytes.checked_add(session_id))
        .and_then(|bytes| bytes.checked_add(digest_bytes))
        .ok_or_else(|| invalid_data("session archive metadata size overflowed").into())
}

pub(in crate::server) fn startup_archive_transition_bound(
    count: usize,
) -> Result<u64, Box<dyn Error>> {
    let count = u64::try_from(count)
        .map_err(|_| invalid_data("session archive count does not fit a byte bound"))?;
    let vector_entry = u64::try_from(std::mem::size_of::<LoadedSessionArchive>())
        .map_err(|_| invalid_data("session archive vector entry does not fit a byte bound"))?;
    Ok(checked_bound_mul(
        count,
        vector_entry,
        "session archive vector size overflowed",
    )?)
}
