use super::*;

#[cfg(unix)]
pub(in crate::server) fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
pub(in crate::server) fn sync_directory(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub(in crate::server) fn write_session_blob(
    path: &Path,
    blob: &[u8],
    host: &HostMemoryLedger,
) -> Result<(), Box<dyn Error>> {
    write_session_blob_with_host(
        path,
        blob,
        &write_new_session_blob,
        &sync_directory,
        Some(host),
    )
}

#[cfg(test)]
pub(in crate::server) fn write_session_blob_with<W, S>(
    path: &Path,
    blob: &[u8],
    write: &W,
    sync: &S,
) -> Result<(), Box<dyn Error>>
where
    W: Fn(File, &[u8]) -> io::Result<()>,
    S: Fn(&Path) -> io::Result<()>,
{
    write_session_blob_with_host(path, blob, write, sync, None)
}

fn write_session_blob_with_host<W, S>(
    path: &Path,
    blob: &[u8],
    write: &W,
    sync: &S,
    host: Option<&HostMemoryLedger>,
) -> Result<(), Box<dyn Error>>
where
    W: Fn(File, &[u8]) -> io::Result<()>,
    S: Fn(&Path) -> io::Result<()>,
{
    let directory = path
        .parent()
        .ok_or_else(|| invalid_data("session blob path has no parent directory"))?;
    if sync_existing_session_blob(path, blob, directory, sync, host)? {
        return Ok(());
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| invalid_data("session blob name is not UTF-8"))?;
    let temporary = directory.join(format!(".{name}.{}.tmp", Uuid::new_v4().simple()));
    let result = publish_session_blob(path, &temporary, blob, write, sync, host);
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
        let _ = sync(directory);
    }
    result
}

fn sync_existing_session_blob<S>(
    path: &Path,
    blob: &[u8],
    directory: &Path,
    sync: &S,
    host: Option<&HostMemoryLedger>,
) -> Result<bool, Box<dyn Error>>
where
    S: Fn(&Path) -> io::Result<()>,
{
    match fs::symlink_metadata(path) {
        Ok(_) => {
            verify_existing_session_blob_with_host(path, blob, host)?;
            sync(directory)?;
            Ok(true)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn publish_session_blob<W, S>(
    path: &Path,
    temporary: &Path,
    blob: &[u8],
    write: &W,
    sync: &S,
    host: Option<&HostMemoryLedger>,
) -> Result<(), Box<dyn Error>>
where
    W: Fn(File, &[u8]) -> io::Result<()>,
    S: Fn(&Path) -> io::Result<()>,
{
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(temporary)?;
    write(file, blob)?;
    match fs::hard_link(temporary, path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            verify_existing_session_blob_with_host(path, blob, host)?;
        }
        Err(error) => return Err(error.into()),
    }
    fs::remove_file(temporary)?;
    sync(
        path.parent()
            .expect("temporary and canonical blob share a parent"),
    )?;
    Ok(())
}

pub(in crate::server) fn write_new_session_blob(mut file: File, blob: &[u8]) -> io::Result<()> {
    file.write_all(blob)?;
    file.sync_all()
}

fn verify_existing_session_blob_with_host(
    path: &Path,
    blob: &[u8],
    host: Option<&HostMemoryLedger>,
) -> Result<(), Box<dyn Error>> {
    let limit = u64::try_from(blob.len())
        .map_err(|_| invalid_data("session blob length does not fit a byte bound"))?;
    let existing = match host {
        Some(host) => read_bounded_regular_file_charged(path, limit, host)?.bytes,
        None => read_bounded_regular_file(path, limit)?,
    };
    if existing != blob {
        return Err(invalid_data(format!("session blob collision at {}", path.display())).into());
    }
    Ok(())
}

#[cfg(test)]
pub(in crate::server) fn write_session_reference(
    store: &SessionStore,
    session_id: &str,
    blob_sha256: &str,
    last_used: u64,
) -> Result<(), Box<dyn Error>> {
    write_session_reference_with_sync(store, session_id, blob_sha256, last_used, &sync_directory)
}

pub(super) fn write_session_reference_with_sync<F>(
    store: &SessionStore,
    session_id: &str,
    blob_sha256: &str,
    last_used: u64,
    sync: &F,
) -> Result<(), Box<dyn Error>>
where
    F: Fn(&Path) -> io::Result<()>,
{
    let reference = SessionReference {
        schema_version: SessionStore::REFERENCE_SCHEMA_VERSION,
        session_id: session_id.to_owned(),
        blob_sha256: blob_sha256.to_owned(),
        last_used,
    };
    let key = sha256_bytes(session_id.as_bytes());
    let path = store.root.join("refs").join(format!("{key}.json"));
    let temporary = store
        .root
        .join("refs")
        .join(format!(".{key}.{}.tmp", Uuid::new_v4().simple()));
    let bytes = serde_json::to_vec(&reference)?;
    let result = (|| -> Result<(), Box<dyn Error>> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        sync(&store.root.join("refs"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}
