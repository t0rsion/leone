use super::*;

pub(super) fn count_session_archive_entries(
    root: &Path,
    limit: usize,
) -> Result<usize, Box<dyn Error>> {
    if limit == 0 {
        return Ok(0);
    }
    let scan_limit = limit
        .checked_add(1)
        .ok_or_else(|| invalid_data("session archive count overflowed"))?;
    count_session_archive_entries_to(root, scan_limit)
}

fn count_session_archive_entries_to(
    root: &Path,
    scan_limit: usize,
) -> Result<usize, Box<dyn Error>> {
    let mut count = 0_usize;
    for entry in fs::read_dir(root.join("refs"))? {
        let entry = entry?;
        if !is_session_archive_entry(&entry)? {
            continue;
        }
        count = count
            .checked_add(1)
            .ok_or_else(|| invalid_data("session archive count overflowed"))?;
        if count == scan_limit {
            break;
        }
    }
    Ok(count)
}

fn is_session_archive_entry(entry: &std::fs::DirEntry) -> io::Result<bool> {
    Ok(entry.file_type()?.is_file() && !is_temporary_reference(&entry.file_name()))
}

pub(super) fn load_session_archives(
    store: &SessionStore,
    cache_limit: usize,
    capacity: usize,
) -> Result<(Vec<LoadedSessionArchive>, u64), Box<dyn Error>> {
    if cache_limit == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut cached = Vec::new();
    cached.try_reserve_exact(capacity).map_err(|error| {
        invalid_data(format!("session archive table allocation failed: {error}"))
    })?;
    let mut clock = 0;
    for entry in fs::read_dir(store.root.join("refs"))? {
        let entry = entry?;
        let Some(loaded) = load_session_archive_entry(&entry, &store.host)? else {
            continue;
        };
        clock = clock.max(loaded.archive.last_used);
        cache_session_archive(&mut cached, cache_limit, loaded);
    }
    Ok((cached, clock))
}

fn load_session_archive_entry(
    entry: &std::fs::DirEntry,
    host: &HostMemoryLedger,
) -> Result<Option<LoadedSessionArchive>, Box<dyn Error>> {
    if !entry.file_type()?.is_file() || is_temporary_reference(&entry.file_name()) {
        return Ok(None);
    }
    Ok(Some(load_session_metadata(entry, host)?))
}

fn cache_session_archive(
    cached: &mut Vec<LoadedSessionArchive>,
    cache_limit: usize,
    loaded: LoadedSessionArchive,
) {
    if cache_limit == 0 {
        return;
    }
    if cached.len() < cache_limit {
        cached.push(loaded);
        return;
    }
    let Some(oldest) = cached
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| archive_order(left).cmp(&archive_order(right)))
        .map(|(index, _)| index)
    else {
        return;
    };
    if archive_order(&loaded) > archive_order(&cached[oldest]) {
        cached[oldest] = loaded;
    }
}

fn archive_order(archive: &LoadedSessionArchive) -> (u64, &str) {
    (archive.archive.last_used, &archive.session_id)
}

fn is_temporary_reference(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .is_some_and(|name| name.starts_with('.') && name.ends_with(".tmp"))
}

#[cfg(test)]
pub(in crate::server) fn read_session_reference(
    path: &Path,
    session_id: &str,
) -> Result<SessionReference, Box<dyn Error>> {
    let bytes = read_bounded_regular_file(path, MAX_SESSION_REFERENCE_BYTES)?;
    let reference: SessionReference = serde_json::from_slice(&bytes).map_err(invalid_json)?;
    validate_session_reference(path, &reference)?;
    if reference.session_id != session_id {
        return Err(invalid_data("session reference ID does not match its request").into());
    }
    Ok(reference)
}

pub(super) fn read_session_reference_charged(
    path: &Path,
    session_id: &str,
    host: &HostMemoryLedger,
) -> Result<LoadedSessionReference, Box<dyn Error>> {
    let loaded = read_stored_session_reference_charged(path, host)?;
    let reference = &loaded.reference;
    if reference.session_id != session_id {
        return Err(invalid_data("session reference ID does not match its request").into());
    }
    Ok(loaded)
}

pub(in crate::server) fn read_stored_session_reference_charged(
    path: &Path,
    host: &HostMemoryLedger,
) -> io::Result<LoadedSessionReference> {
    let bytes = read_bounded_regular_file_charged(path, MAX_SESSION_REFERENCE_BYTES, host)?;
    parse_session_reference_charged(path, &bytes.bytes, host)
}

fn parse_session_reference_charged(
    path: &Path,
    bytes: &[u8],
    host: &HostMemoryLedger,
) -> io::Result<LoadedSessionReference> {
    let allocation = host
        .allocate(SESSION_REFERENCE_PARSE_BYTES)
        .map_err(|error| session_store_memory_error("session reference parse memory", error))?;
    let reference: SessionReference = serde_json::from_slice(bytes).map_err(invalid_json)?;
    validate_session_reference(path, &reference)?;
    Ok(LoadedSessionReference {
        reference,
        _allocation: allocation,
    })
}

fn load_session_metadata(
    entry: &std::fs::DirEntry,
    host: &HostMemoryLedger,
) -> Result<LoadedSessionArchive, Box<dyn Error>> {
    let path = entry.path();
    let bytes = read_bounded_regular_file_charged(&path, MAX_SESSION_REFERENCE_BYTES, host)?;
    let loaded = parse_session_reference_charged(&path, &bytes.bytes, host)?;
    drop(bytes);
    let LoadedSessionReference {
        reference,
        _allocation: reference_allocation,
    } = loaded;
    let session_id = reference.session_id;
    let archive = StoredArchive {
        blob_sha256: reference.blob_sha256,
        last_used: reference.last_used,
    };
    let allocation = host
        .allocate(stored_archive_metadata_bound(&session_id, &archive)?)
        .map_err(|error| session_store_memory_error("session archive metadata", error))?;
    drop(reference_allocation);
    Ok(LoadedSessionArchive {
        session_id,
        archive,
        allocation,
    })
}

fn validate_session_reference(path: &Path, reference: &SessionReference) -> io::Result<()> {
    if reference.schema_version != SessionStore::REFERENCE_SCHEMA_VERSION {
        let store = path.parent().and_then(Path::parent).unwrap_or(path);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            SessionStoreFormat {
                store: store.to_owned(),
                found: reference.schema_version,
                expected: SessionStore::REFERENCE_SCHEMA_VERSION,
            },
        ));
    }
    if reference.blob_sha256.len() != 64
        || !reference
            .blob_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(invalid_data("session reference blob digest is invalid"));
    }
    validate_session_identifier("stored session_id", &reference.session_id)?;
    let key = sha256_bytes(reference.session_id.as_bytes());
    let expected_name = format!("{key}.json");
    let valid_name = path
        .file_name()
        .map(|name| {
            name == std::ffi::OsStr::new(&expected_name)
                || quarantine_reference_name(name).is_ok_and(|name| name.key == key)
        })
        .unwrap_or(false);
    if !valid_name {
        return Err(invalid_data(format!(
            "session reference name does not match its session ID: {}",
            path.display()
        )));
    }
    Ok(())
}

pub(super) fn load_session_blob(
    store: &SessionStore,
    reference: &SessionReference,
    limit: u64,
) -> Result<ChargedBytes, Box<dyn Error>> {
    Ok(read_validated_session_blob(
        &store.root.join("blobs"),
        reference,
        limit,
        &store.host,
    )?)
}

pub(super) fn read_validated_session_blob(
    blobs_dir: &Path,
    reference: &SessionReference,
    archive_limit: u64,
    host: &HostMemoryLedger,
) -> io::Result<ChargedBytes> {
    let blob_path = blobs_dir.join(format!("{}.json", reference.blob_sha256));
    let blob = read_bounded_regular_file_charged(&blob_path, archive_limit, host)?;
    if sha256_bytes(&blob.bytes) != reference.blob_sha256 {
        return Err(invalid_data(format!(
            "session blob digest does not match its name: {}",
            blob_path.display()
        )));
    }
    Ok(blob)
}

fn regular_file_length(path: &Path, limit: u64) -> io::Result<u64> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        return Err(invalid_data("session store entry is not a regular file"));
    }
    if metadata.len() > limit {
        return Err(invalid_data(
            "session store entry exceeds its configured size",
        ));
    }
    Ok(metadata.len())
}

pub(super) fn read_bounded_regular_file(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    regular_file_length(path, limit)?;
    let mut file = File::open(path)?;
    read_bounded_file(&mut file, limit)
}

pub(super) fn read_bounded_regular_file_charged(
    path: &Path,
    limit: u64,
    host: &HostMemoryLedger,
) -> io::Result<ChargedBytes> {
    let allocation = host
        .allocate(limit)
        .map_err(|error| session_store_memory_error("session store read memory", error))?;
    let bytes = read_bounded_regular_file(path, limit)?;
    Ok(ChargedBytes {
        bytes,
        _allocation: allocation,
    })
}

fn read_bounded_file(file: &mut File, limit: u64) -> io::Result<Vec<u8>> {
    let capacity = bounded_file_capacity(file, limit)?;
    let mut bytes = bounded_read_buffer(capacity)?;
    Read::by_ref(file).take(limit).read_to_end(&mut bytes)?;
    reject_bounded_read_overflow(file, bytes.len(), limit)?;
    Ok(bytes)
}

fn bounded_file_capacity(file: &File, limit: u64) -> io::Result<usize> {
    let metadata = file.metadata()?;
    if !metadata.file_type().is_file() {
        return Err(invalid_data("session store entry is not a regular file"));
    }
    if metadata.len() > limit {
        return Err(invalid_data(
            "session store entry exceeds its configured size",
        ));
    }
    usize::try_from(limit)
        .map_err(|_| invalid_data("session store size limit does not fit memory capacity"))
}

fn bounded_read_buffer(capacity: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|error| io::Error::other(format!("session store read capacity: {error}")))?;
    Ok(bytes)
}

fn reject_bounded_read_overflow(file: &mut File, bytes: usize, limit: u64) -> io::Result<()> {
    let bytes =
        u64::try_from(bytes).map_err(|_| invalid_data("session store entry is too large"))?;
    if bytes != limit {
        return Ok(());
    }
    let mut extra = [0_u8; 1];
    if file.read(&mut extra)? != 0 {
        return Err(invalid_data(
            "session store entry exceeds its configured size",
        ));
    }
    Ok(())
}
