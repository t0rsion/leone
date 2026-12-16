use super::*;

pub(super) fn discard_reference_may_exist(
    reference: &Path,
    allow_owner_held_without_slot: bool,
) -> io::Result<bool> {
    match regular_reference_exists(reference) {
        Ok(exists) => Ok(exists),
        Err(_) if allow_owner_held_without_slot => Ok(true),
        Err(error) => Err(error),
    }
}

pub(in crate::server) fn regular_reference_exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_file() => Ok(true),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "session reference is not a regular file",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

pub(super) fn require_directory(path: &Path, label: &str) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_dir() => Ok(()),
        Ok(_) => Err(io::Error::new(io::ErrorKind::InvalidData, label)),
        Err(error) => Err(error),
    }
}

pub(super) fn move_reference_to_quarantine(
    reference: &Path,
    quarantine: &Path,
) -> io::Result<bool> {
    match fs::rename(reference, quarantine) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            if regular_reference_exists(reference)? {
                Err(error)
            } else {
                Ok(false)
            }
        }
        Err(error) => Err(error),
    }
}

pub(super) fn recover_quarantined_references(
    root: &Path,
    archive_limit: u64,
    host: &HostMemoryLedger,
) -> io::Result<()> {
    let refs_dir = root.join("refs");
    let quarantine_dir = root.join("quarantine");
    let blobs_dir = root.join("blobs");
    recover_quarantine_intent(
        SessionReferenceIntent::Discard,
        &blobs_dir,
        &refs_dir,
        &quarantine_dir,
        archive_limit,
        host,
    )?;
    recover_quarantine_intent(
        SessionReferenceIntent::Superseded,
        &blobs_dir,
        &refs_dir,
        &quarantine_dir,
        archive_limit,
        host,
    )?;
    recover_quarantine_intent(
        SessionReferenceIntent::Restore,
        &blobs_dir,
        &refs_dir,
        &quarantine_dir,
        archive_limit,
        host,
    )?;
    sync_directory(&refs_dir)?;
    sync_directory(&quarantine_dir)
}

fn recover_quarantine_intent(
    intent: SessionReferenceIntent,
    blobs_dir: &Path,
    refs_dir: &Path,
    quarantine_dir: &Path,
    archive_limit: u64,
    host: &HostMemoryLedger,
) -> io::Result<()> {
    let context = RecoveryContext {
        blobs_dir,
        refs_dir,
        quarantine_dir,
        archive_limit,
        host,
    };
    while let Some((quarantine, key)) = find_quarantine_intent(quarantine_dir, intent)? {
        let loaded = read_stored_session_reference_charged(&quarantine, host)?;
        let quarantined = &loaded.reference;
        match intent {
            SessionReferenceIntent::Discard => {
                recover_discarded_reference(
                    &key,
                    &quarantine,
                    context.refs_dir,
                    context.quarantine_dir,
                )?;
            }
            SessionReferenceIntent::Superseded => {
                recover_superseded_reference(quarantined, &quarantine, &key, &context)?
            }
            SessionReferenceIntent::Restore => {
                recover_restorable_reference(quarantined, &quarantine, &key, &context)?
            }
        }
    }
    Ok(())
}

fn find_quarantine_intent(
    quarantine_dir: &Path,
    intent: SessionReferenceIntent,
) -> io::Result<Option<(PathBuf, String)>> {
    for entry in fs::read_dir(quarantine_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(invalid_data(
                "session quarantine contains a non-regular entry",
            ));
        }
        let name = quarantine_reference_name(entry.file_name().as_ref())?;
        if name.intent == intent {
            return Ok(Some((entry.path(), name.key)));
        }
    }
    Ok(None)
}

fn recover_restorable_reference(
    quarantined: &SessionReference,
    quarantine: &Path,
    key: &str,
    context: &RecoveryContext<'_>,
) -> io::Result<()> {
    let reference = context.refs_dir.join(format!("{key}.json"));
    if regular_reference_exists(&reference)? {
        return reconcile_existing_reference(
            &reference,
            quarantined,
            quarantine,
            context.blobs_dir,
            context.quarantine_dir,
            context.archive_limit,
            context.host,
        );
    }
    restore_missing_reference(
        quarantine,
        &reference,
        context.refs_dir,
        context.quarantine_dir,
    )
}

fn recover_superseded_reference(
    quarantined: &SessionReference,
    quarantine: &Path,
    key: &str,
    context: &RecoveryContext<'_>,
) -> io::Result<()> {
    let reference = context.refs_dir.join(format!("{key}.json"));
    if !regular_reference_exists(&reference)? {
        return Err(invalid_data(
            "superseded session reference is missing its replacement",
        ));
    }
    reconcile_existing_reference(
        &reference,
        quarantined,
        quarantine,
        context.blobs_dir,
        context.quarantine_dir,
        context.archive_limit,
        context.host,
    )
}

fn reconcile_existing_reference(
    reference: &Path,
    quarantined: &SessionReference,
    quarantine: &Path,
    blobs_dir: &Path,
    quarantine_dir: &Path,
    archive_limit: u64,
    host: &HostMemoryLedger,
) -> io::Result<()> {
    let active = read_stored_session_reference_charged(reference, host)?;
    if active.reference.session_id != quarantined.session_id
        || active.reference.last_used < quarantined.last_used
    {
        return Err(invalid_data(
            "session quarantine conflicts with its reference",
        ));
    }
    let _ = read_validated_session_blob(blobs_dir, &active.reference, archive_limit, host)?;
    fs::remove_file(quarantine)?;
    sync_directory(quarantine_dir)
}

fn recover_discarded_reference(
    key: &str,
    discard: &Path,
    refs_dir: &Path,
    quarantine_dir: &Path,
) -> io::Result<()> {
    let reference = refs_dir.join(format!("{key}.json"));
    remove_regular_reference(&reference, refs_dir)?;
    remove_other_quarantined_references(key, discard, quarantine_dir)?;
    remove_regular_reference(discard, quarantine_dir)
}

fn remove_other_quarantined_references(
    key: &str,
    discard: &Path,
    quarantine_dir: &Path,
) -> io::Result<()> {
    for entry in fs::read_dir(quarantine_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            return Err(invalid_data(
                "session quarantine contains a non-regular entry",
            ));
        }
        let name = quarantine_reference_name(entry.file_name().as_ref())?;
        let path = entry.path();
        if name.key == key && path != discard {
            fs::remove_file(path)?;
        }
    }
    sync_directory(quarantine_dir)
}

fn remove_regular_reference(path: &Path, directory: &Path) -> io::Result<()> {
    if regular_reference_exists(path)? {
        fs::remove_file(path)?;
    }
    sync_directory(directory)
}

fn restore_missing_reference(
    quarantine: &Path,
    reference: &Path,
    refs_dir: &Path,
    quarantine_dir: &Path,
) -> io::Result<()> {
    fs::rename(quarantine, reference)?;
    sync_directory(refs_dir)?;
    sync_directory(quarantine_dir)
}

pub(super) struct QuarantineReferenceName {
    pub(super) key: String,
    intent: SessionReferenceIntent,
}

pub(super) fn quarantine_reference_name(
    name: &std::ffi::OsStr,
) -> io::Result<QuarantineReferenceName> {
    let Some(name) = name.to_str() else {
        return Err(invalid_data("session quarantine name is not UTF-8"));
    };
    let Some(base) = name.strip_suffix(".json") else {
        return Err(invalid_data("session quarantine name is invalid"));
    };
    let (base, intent) = if let Some(base) = base.strip_suffix(".restore") {
        (base, SessionReferenceIntent::Restore)
    } else if let Some(base) = base.strip_suffix(".superseded") {
        (base, SessionReferenceIntent::Superseded)
    } else if let Some(base) = base.strip_suffix(".discard") {
        (base, SessionReferenceIntent::Discard)
    } else {
        (base, SessionReferenceIntent::Restore)
    };
    let Some((key, nonce)) = base.split_once('-') else {
        return Err(invalid_data("session quarantine name is invalid"));
    };
    if key.len() != 64 || !key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid_data("session quarantine identity is invalid"));
    }
    if nonce.len() != 32 || !nonce.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid_data("session quarantine nonce is invalid"));
    }
    Ok(QuarantineReferenceName {
        key: key.to_owned(),
        intent,
    })
}
