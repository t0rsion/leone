use super::*;

mod bounds;
mod quarantine;
mod reads;
mod writes;

pub(super) use bounds::*;
pub(super) use quarantine::*;
pub(super) use reads::*;
pub(super) use writes::*;

pub(super) const MAX_SESSION_REFERENCE_BYTES: u64 = MAX_BODY_BYTES as u64;
// Serde can retain unescape scratch beside both owned reference strings.
pub(super) const SESSION_REFERENCE_PARSE_BYTES: u64 = MAX_SESSION_REFERENCE_BYTES * 4 + 512;
#[cfg(test)]
pub(super) const DEFAULT_SESSION_ARCHIVE_BYTES: u64 = MAX_BODY_BYTES as u64;
const SESSION_ARCHIVE_FIXED_BYTES: u64 = 512;
const STORED_ARCHIVE_METADATA_FIXED_BYTES: u64 = 64;
const PERSISTED_ARCHIVE_TABLE_ENTRY_BYTES: u64 =
    std::mem::size_of::<(String, PersistedArchiveEntry)>() as u64;
pub(super) struct StoredSession<B: Backend> {
    pub(super) generation: GenerationSession<B>,
    pub(super) metadata_allocation: Option<ResidentMetadataLease>,
    pub(super) reference_lease: Option<SessionReferenceLease>,
    pub(super) last_used: u64,
}

pub(super) struct ResidentMetadataLease {
    allocations: Vec<MemoryAllocation>,
}

impl ResidentMetadataLease {
    pub(super) fn single(allocation: MemoryAllocation) -> Self {
        Self {
            allocations: vec![allocation],
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.allocations
            .iter()
            .map(MemoryAllocation::bytes)
            .fold(0, u64::saturating_add)
    }

    pub(super) fn append(&mut self, allocation: MemoryAllocation) -> Result<(), RuntimeError> {
        self.allocations.try_reserve(1).map_err(|error| {
            RuntimeError::Backend(BackendError::operation(
                "grow resident metadata lease",
                error,
            ))
        })?;
        self.allocations.push(allocation);
        Ok(())
    }
}

pub(super) struct StoredHibernation {
    pub(super) generation: HibernatedSession,
    pub(super) host_allocation: MemoryAllocation,
    pub(super) metadata_bytes: u64,
    pub(super) reference_lease: Option<SessionReferenceLease>,
    pub(super) last_used: u64,
}

#[derive(Debug, Clone)]
pub(super) struct StoredArchive {
    pub(super) blob_sha256: String,
    pub(super) last_used: u64,
}

#[derive(Debug)]
pub(super) struct PersistedArchiveEntry {
    pub(super) archive: StoredArchive,
    pub(super) _allocation: MemoryAllocation,
}

impl Deref for PersistedArchiveEntry {
    type Target = StoredArchive;

    fn deref(&self) -> &Self::Target {
        &self.archive
    }
}

#[derive(Debug)]
struct ChargedBytes {
    bytes: Vec<u8>,
    _allocation: MemoryAllocation,
}

#[derive(Debug)]
pub(super) struct LoadedSessionReference {
    reference: SessionReference,
    _allocation: MemoryAllocation,
}

#[derive(Debug)]
pub(super) struct LoadedSessionArchive {
    pub(super) session_id: String,
    pub(super) archive: StoredArchive,
    pub(super) allocation: MemoryAllocation,
}

#[derive(Debug)]
pub(super) struct PersistedArchiveReservation {
    pub(super) _allocation: MemoryAllocation,
    pub(super) serialized_bytes: u64,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SessionReference {
    pub(super) schema_version: u32,
    pub(super) session_id: String,
    pub(super) blob_sha256: String,
    pub(super) last_used: u64,
}

#[derive(Debug)]
pub(super) struct SessionReferenceLease {
    reference: PathBuf,
    pub(super) quarantine: SessionReferenceQuarantinePaths,
    blobs_dir: PathBuf,
    refs_dir: PathBuf,
    quarantine_dir: PathBuf,
    archive_limit: u64,
    pub(super) state: SessionReferenceLeaseState,
    pub(super) discard_requested: bool,
    pub(super) namespace_sync_pending: bool,
    recovery_slot: Option<RecoverySlot>,
    _metadata_allocation: Option<MemoryAllocation>,
    host: HostMemoryLedger,
}

impl SessionReferenceLease {
    pub(super) fn allocation_scope<'a>(
        &'a mut self,
        context: &'a AllocationContext,
    ) -> leone::AllocationScope<'a, SessionReferenceLease> {
        context
            .enter(self, replace_lease_allocation_context)
            .expect("session reference lease context replacement cannot fail")
    }
}

fn replace_lease_allocation_context(
    lease: &mut SessionReferenceLease,
    context: AllocationContext,
) -> Result<AllocationContext, BackendError> {
    Ok(lease.host.replace_allocation_context(context))
}

#[derive(Debug)]
pub(super) struct SessionReferenceQuarantinePaths {
    pub(super) restore: PathBuf,
    pub(super) superseded: PathBuf,
    pub(super) discard: PathBuf,
}

fn session_reference_quarantine_paths(
    quarantine_dir: &Path,
    key: &str,
) -> SessionReferenceQuarantinePaths {
    let quarantine_id = format!("{key}-{}", Uuid::new_v4().simple());
    SessionReferenceQuarantinePaths {
        restore: quarantine_dir.join(format!(
            "{quarantine_id}.{}.json",
            SessionReferenceIntent::Restore.suffix()
        )),
        superseded: quarantine_dir.join(format!(
            "{quarantine_id}.{}.json",
            SessionReferenceIntent::Superseded.suffix()
        )),
        discard: quarantine_dir.join(format!(
            "{quarantine_id}.{}.json",
            SessionReferenceIntent::Discard.suffix()
        )),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SessionReferenceLeaseState {
    Restore,
    Active,
    Superseded,
    Discard,
    Removed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionReferenceIntent {
    Restore,
    Superseded,
    Discard,
}

impl SessionReferenceIntent {
    const fn suffix(self) -> &'static str {
        match self {
            Self::Restore => "restore",
            Self::Superseded => "superseded",
            Self::Discard => "discard",
        }
    }
}

#[derive(Debug)]
pub(super) struct RecoverySlot {
    count: Arc<Mutex<usize>>,
    _allocation: Option<MemoryAllocation>,
}

#[derive(Debug, thiserror::Error)]
#[error("session reference recovery capacity is full")]
pub(super) struct SessionRecoveryCapacity;

#[derive(Debug, thiserror::Error)]
#[error("session memory capacity is full")]
pub(super) struct SessionMemoryCapacity;

/// A session store whose references this build does not read.
///
/// Reference schema 1 points at session archive schema 1, which has no prompt chunk layout.
#[derive(Debug, thiserror::Error)]
#[error(
    "session store {} uses format {found}, and this build reads format {expected}: the session \
     archive format changed. Move the store aside to start an empty one",
    store.display()
)]
pub(super) struct SessionStoreFormat {
    pub(super) store: PathBuf,
    pub(super) found: u32,
    pub(super) expected: u32,
}

impl Drop for RecoverySlot {
    fn drop(&mut self) {
        let mut count = self.count.lock().unwrap_or_else(|error| error.into_inner());
        *count = count.checked_sub(1).expect("recovery slot count underflow");
    }
}

impl SessionReferenceLease {
    pub(super) fn discard_pending(&self) -> bool {
        self.discard_requested || self.state == SessionReferenceLeaseState::Discard
    }

    pub(super) fn has_recovery_slot(&self) -> bool {
        self.recovery_slot.is_some()
    }

    pub(super) fn active_path(&self) -> &Path {
        match self.state {
            SessionReferenceLeaseState::Restore => &self.quarantine.restore,
            SessionReferenceLeaseState::Active
            | SessionReferenceLeaseState::Superseded
            | SessionReferenceLeaseState::Removed => &self.reference,
            SessionReferenceLeaseState::Discard => &self.quarantine.discard,
        }
    }

    pub(super) fn restore(&mut self) -> io::Result<()> {
        self.restore_with_sync(&sync_directory)
    }

    pub(super) fn restore_with_sync<F>(&mut self, sync: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        if self.discard_requested {
            return Err(io::Error::other("session reference discard is pending"));
        }
        self.transition_restore_state(sync)?;
        if self.state == SessionReferenceLeaseState::Removed {
            return Ok(());
        }
        self.sync_pending_namespaces(sync)
    }

    fn transition_restore_state<F>(&mut self, sync: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        match self.state {
            SessionReferenceLeaseState::Restore => self.activate_or_retire_restore(sync),
            SessionReferenceLeaseState::Active => Ok(()),
            SessionReferenceLeaseState::Superseded => {
                self.retire_with_sync_and_remove(sync, &|path| fs::remove_file(path))
            }
            SessionReferenceLeaseState::Discard | SessionReferenceLeaseState::Removed => Err(
                io::Error::other("session reference lease cannot be restored"),
            ),
        }
    }

    fn activate_or_retire_restore<F>(&mut self, sync: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        if self.active_supersedes_restore()? {
            return self.retire_with_sync_and_remove(sync, &|path| fs::remove_file(path));
        }
        fs::rename(&self.quarantine.restore, &self.reference)?;
        self.state = SessionReferenceLeaseState::Active;
        self.namespace_sync_pending = true;
        Ok(())
    }

    fn active_supersedes_restore(&self) -> io::Result<bool> {
        if self.state != SessionReferenceLeaseState::Restore
            || !regular_reference_exists(&self.reference)?
        {
            return Ok(false);
        }
        let active = read_stored_session_reference_charged(&self.reference, &self.host)?;
        let quarantined =
            read_stored_session_reference_charged(&self.quarantine.restore, &self.host)?;
        if active.reference.session_id != quarantined.reference.session_id
            || active.reference.last_used < quarantined.reference.last_used
        {
            return Err(invalid_data(
                "session quarantine conflicts with its reference",
            ));
        }
        let _ = read_validated_session_blob(
            &self.blobs_dir,
            &active.reference,
            self.archive_limit,
            &self.host,
        )?;
        Ok(true)
    }

    pub(super) fn retire(&mut self) -> io::Result<()> {
        self.retire_with_remove(&|path| fs::remove_file(path))
    }

    pub(super) fn retire_with_remove<F>(&mut self, remove: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        self.retire_with_sync_and_remove(&sync_directory, remove)
    }

    fn retire_with_sync_and_remove<S, F>(&mut self, sync: &S, remove: &F) -> io::Result<()>
    where
        S: Fn(&Path) -> io::Result<()>,
        F: Fn(&Path) -> io::Result<()>,
    {
        if !self.prepare_retire(sync)? {
            return Ok(());
        }
        self.sync_pending_namespaces(sync)?;
        Self::remove_path(&self.quarantine.superseded, &self.quarantine_dir, remove)?;
        self.state = SessionReferenceLeaseState::Removed;
        self.recovery_slot.take();
        Ok(())
    }

    fn prepare_retire<S>(&mut self, sync: &S) -> io::Result<bool>
    where
        S: Fn(&Path) -> io::Result<()>,
    {
        if self.discard_requested {
            return Err(io::Error::other("session reference discard is pending"));
        }
        match self.state {
            SessionReferenceLeaseState::Restore => {
                fs::rename(&self.quarantine.restore, &self.quarantine.superseded)?;
                self.state = SessionReferenceLeaseState::Superseded;
                self.namespace_sync_pending = true;
                Ok(true)
            }
            SessionReferenceLeaseState::Active => self.finish_active_retire(sync),
            SessionReferenceLeaseState::Superseded => Ok(true),
            SessionReferenceLeaseState::Removed => Ok(false),
            SessionReferenceLeaseState::Discard => Err(io::Error::other(
                "discarded session reference cannot be superseded",
            )),
        }
    }

    fn finish_active_retire<S>(&mut self, sync: &S) -> io::Result<bool>
    where
        S: Fn(&Path) -> io::Result<()>,
    {
        self.sync_pending_namespaces(sync)?;
        self.state = SessionReferenceLeaseState::Removed;
        self.recovery_slot.take();
        Ok(false)
    }

    fn requarantine_with_sync<S>(&mut self, sync: &S) -> io::Result<()>
    where
        S: Fn(&Path) -> io::Result<()>,
    {
        if self.state != SessionReferenceLeaseState::Active {
            return Err(io::Error::other("session reference is not active"));
        }
        self.sync_pending_namespaces(sync)?;
        if !move_reference_to_quarantine(&self.reference, &self.quarantine.restore)? {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "active session reference disappeared",
            ));
        }
        self.state = SessionReferenceLeaseState::Restore;
        self.namespace_sync_pending = true;
        self.sync_pending_namespaces(sync)
    }

    pub(super) fn discard(&mut self) -> io::Result<()> {
        self.discard_with_remove(&|path| fs::remove_file(path))
    }

    pub(super) fn discard_with_remove<F>(&mut self, remove: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        if self.state == SessionReferenceLeaseState::Removed {
            return Ok(());
        }
        self.discard_requested = true;
        self.mark_discard_intent()?;
        self.sync_pending_namespaces(&sync_directory)?;
        Self::remove_path(&self.reference, &self.refs_dir, remove)?;
        Self::remove_path(&self.quarantine.discard, &self.quarantine_dir, remove)?;
        self.state = SessionReferenceLeaseState::Removed;
        self.discard_requested = false;
        self.recovery_slot.take();
        Ok(())
    }

    fn mark_discard_intent(&mut self) -> io::Result<()> {
        let source = match self.state {
            SessionReferenceLeaseState::Restore => Some(&self.quarantine.restore),
            SessionReferenceLeaseState::Active => Some(&self.reference),
            SessionReferenceLeaseState::Superseded => Some(&self.quarantine.superseded),
            SessionReferenceLeaseState::Discard | SessionReferenceLeaseState::Removed => None,
        };
        if let Some(source) = source {
            fs::rename(source, &self.quarantine.discard)?;
            self.state = SessionReferenceLeaseState::Discard;
            self.namespace_sync_pending = true;
        }
        Ok(())
    }

    fn sync_pending_namespaces<F>(&mut self, sync: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        if !self.namespace_sync_pending {
            return Ok(());
        }
        sync(&self.refs_dir)?;
        sync(&self.quarantine_dir)?;
        self.namespace_sync_pending = false;
        Ok(())
    }

    fn remove_path<F>(path: &Path, directory: &Path, remove: &F) -> io::Result<()>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        match remove(path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        sync_directory(directory)
    }
}

fn recovery_lease_action(lease: &SessionReferenceLease) -> io::Result<RecoveryLeaseAction> {
    if lease.discard_requested {
        return Ok(RecoveryLeaseAction::Discard);
    }
    match lease.state {
        SessionReferenceLeaseState::Restore if lease.active_supersedes_restore()? => {
            Ok(RecoveryLeaseAction::Supersede)
        }
        SessionReferenceLeaseState::Restore => Ok(RecoveryLeaseAction::Restore),
        SessionReferenceLeaseState::Active => Ok(RecoveryLeaseAction::Requarantine),
        SessionReferenceLeaseState::Superseded => Ok(RecoveryLeaseAction::Supersede),
        SessionReferenceLeaseState::Discard => Ok(RecoveryLeaseAction::Discard),
        SessionReferenceLeaseState::Removed => Ok(RecoveryLeaseAction::CheckActive),
    }
}

/// Stores references with an atomic namespace move for quarantine.
///
/// Unix moves sync the `refs` and `quarantine` directories before reporting
/// success. A failed cleanup leaves the reference outside the autoload
/// namespace. Other platforms retain atomic namespace moves without a crash
/// durability guarantee from directory syncing.
#[derive(Debug)]
pub(super) struct SessionStore {
    pub(super) root: PathBuf,
    host: HostMemoryLedger,
    pub(super) recovery: Arc<Mutex<RecoveryTable>>,
    pub(super) recovery_slots: Arc<Mutex<usize>>,
    _recovery_table_allocation: Option<MemoryAllocation>,
    recovery_limit: usize,
    archive_limit: u64,
    pub(super) startup_archive_transition: Option<MemoryAllocation>,
}

type SessionStoreOpen = (SessionStore, Vec<LoadedSessionArchive>, u64);
type SessionMetadataSource = (PathBuf, Option<SessionReferenceLease>);

enum RecoveryLeaseResolution {
    Restorable(Box<SessionReferenceLease>),
    CheckActive,
    Missing,
}

enum RecoveryLeaseAction {
    Restore,
    Requarantine,
    Supersede,
    Discard,
    CheckActive,
}

enum RecoveryLeaseOutcome {
    Restorable,
    CheckActive,
    Missing,
}

struct RecoveryContext<'a> {
    blobs_dir: &'a Path,
    refs_dir: &'a Path,
    quarantine_dir: &'a Path,
    archive_limit: u64,
    host: &'a HostMemoryLedger,
}

fn resolve_recovery_action<F>(
    lease: &mut SessionReferenceLease,
    sync: &F,
) -> io::Result<RecoveryLeaseOutcome>
where
    F: Fn(&Path) -> io::Result<()>,
{
    match recovery_lease_action(lease) {
        Ok(RecoveryLeaseAction::Restore) => finish_restorable_recovery(lease, sync),
        Ok(RecoveryLeaseAction::Requarantine) => finish_active_recovery(lease, sync),
        Ok(RecoveryLeaseAction::Supersede) => finish_superseded_recovery(lease, sync),
        Ok(RecoveryLeaseAction::Discard) => finish_discard_recovery(lease),
        Ok(RecoveryLeaseAction::CheckActive) => Ok(RecoveryLeaseOutcome::CheckActive),
        Err(error) => Err(error),
    }
}

fn resolve_recovery_action_with_context<F>(
    lease: &mut SessionReferenceLease,
    sync: &F,
    context: AllocationContext,
) -> io::Result<RecoveryLeaseOutcome>
where
    F: Fn(&Path) -> io::Result<()>,
{
    with_lease_context(lease, context, |lease| resolve_recovery_action(lease, sync))
}

fn with_lease_context<T, F>(
    lease: &mut SessionReferenceLease,
    context: AllocationContext,
    action: F,
) -> io::Result<T>
where
    F: FnOnce(&mut SessionReferenceLease) -> io::Result<T>,
{
    let mut scope = lease.allocation_scope(&context);
    action(&mut scope)
}

fn finish_restorable_recovery<F>(
    lease: &mut SessionReferenceLease,
    sync: &F,
) -> io::Result<RecoveryLeaseOutcome>
where
    F: Fn(&Path) -> io::Result<()>,
{
    lease.sync_pending_namespaces(sync)?;
    Ok(RecoveryLeaseOutcome::Restorable)
}

fn finish_active_recovery<F>(
    lease: &mut SessionReferenceLease,
    sync: &F,
) -> io::Result<RecoveryLeaseOutcome>
where
    F: Fn(&Path) -> io::Result<()>,
{
    lease.requarantine_with_sync(sync)?;
    Ok(RecoveryLeaseOutcome::Restorable)
}

fn finish_superseded_recovery<F>(
    lease: &mut SessionReferenceLease,
    sync: &F,
) -> io::Result<RecoveryLeaseOutcome>
where
    F: Fn(&Path) -> io::Result<()>,
{
    lease.retire_with_sync_and_remove(sync, &|path| fs::remove_file(path))?;
    Ok(RecoveryLeaseOutcome::CheckActive)
}

fn finish_discard_recovery(lease: &mut SessionReferenceLease) -> io::Result<RecoveryLeaseOutcome> {
    lease.discard()?;
    Ok(RecoveryLeaseOutcome::Missing)
}

#[derive(Debug)]
pub(super) struct BoundedTable<K, V> {
    pub(super) entries: Vec<(K, V)>,
    limit: usize,
}

impl<K, V> BoundedTable<K, V> {
    pub(super) fn with_capacity(limit: usize) -> Result<Self, Box<dyn Error>> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(limit)?;
        if entries.capacity() != limit {
            return Err(invalid_data("bounded table allocation exceeded its limit").into());
        }
        Ok(Self { entries, limit })
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    pub(super) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.entries
            .iter()
            .find(|(entry, _)| entry.borrow() == key)
            .map(|(_, value)| value)
    }

    pub(super) fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.get(key).is_some()
    }

    pub(super) fn can_insert<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.contains_key(key) || self.entries.len() < self.limit
    }

    pub(super) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        self.remove_entry(key).map(|(_, value)| value)
    }

    fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        let index = self
            .entries
            .iter()
            .position(|(entry, _)| entry.borrow() == key)?;
        Some(self.entries.swap_remove(index))
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Result<Option<V>, (K, V)>
    where
        K: Eq,
    {
        if let Some((_, entry)) = self.entries.iter_mut().find(|(entry, _)| *entry == key) {
            return Ok(Some(std::mem::replace(entry, value)));
        }
        if self.entries.len() >= self.limit {
            return Err((key, value));
        }
        self.entries.push((key, value));
        Ok(None)
    }
}

pub(super) type RecoveryTable = BoundedTable<String, SessionReferenceLease>;

fn allocate_recovery_table(
    host: &HostMemoryLedger,
    cache_limit: usize,
) -> Result<(RecoveryTable, Option<MemoryAllocation>), Box<dyn Error>> {
    let allocation = if cache_limit == 0 {
        None
    } else {
        Some(
            host.allocate(recovery_table_bound(cache_limit)?)
                .map_err(|error| io::Error::other(format!("session recovery table: {error}")))?,
        )
    };
    let table = RecoveryTable::with_capacity(cache_limit).map_err(|error| {
        invalid_data(format!("session recovery table allocation failed: {error}"))
    })?;
    Ok((table, allocation))
}

fn reserve_startup_archive_transition(
    store: &mut SessionStore,
    capacity: usize,
) -> Result<(), Box<dyn Error>> {
    if capacity != 0 {
        let bytes = startup_archive_transition_bound(capacity)?;
        store.startup_archive_transition = Some(store.host.allocate(bytes)?);
    }
    Ok(())
}

impl SessionStore {
    /// Changes with the session archive schema, so startup refuses a store before a restore
    /// reads an old archive. Version 2 references point at archive schema 2.
    pub(super) const REFERENCE_SCHEMA_VERSION: u32 = 2;

    pub(super) fn replace_allocation_context(
        &mut self,
        context: AllocationContext,
    ) -> AllocationContext {
        self.host.replace_allocation_context(context)
    }

    fn detached_host(&self) -> HostMemoryLedger {
        let mut host = self.host.clone();
        host.replace_allocation_context(AllocationContext::default());
        host
    }

    #[cfg(test)]
    pub(super) fn open(
        root: PathBuf,
        cache_limit: usize,
    ) -> Result<SessionStoreOpen, Box<dyn Error>> {
        let host = HostMemoryLedger::new(NonZeroU64::new(u64::MAX).expect("nonzero host limit"));
        Self::open_with_archive_limit_and_host(
            root,
            cache_limit,
            DEFAULT_SESSION_ARCHIVE_BYTES,
            host,
        )
    }

    #[cfg(test)]
    pub(super) fn open_with_archive_limit(
        root: PathBuf,
        cache_limit: usize,
        archive_limit: u64,
    ) -> Result<SessionStoreOpen, Box<dyn Error>> {
        let host = HostMemoryLedger::new(NonZeroU64::new(u64::MAX).expect("nonzero host limit"));
        Self::open_with_archive_limit_and_host(root, cache_limit, archive_limit, host)
    }

    pub(super) fn open_with_archive_limit_and_host(
        root: PathBuf,
        cache_limit: usize,
        archive_limit: u64,
        host: HostMemoryLedger,
    ) -> Result<SessionStoreOpen, Box<dyn Error>> {
        fs::create_dir_all(root.join("blobs"))?;
        fs::create_dir_all(root.join("refs"))?;
        fs::create_dir_all(root.join("quarantine"))?;
        recover_quarantined_references(&root, archive_limit, &host)?;
        let (recovery, recovery_table_allocation) = allocate_recovery_table(&host, cache_limit)?;
        let mut store = Self {
            root,
            host,
            recovery: Arc::new(Mutex::new(recovery)),
            recovery_slots: Arc::new(Mutex::new(0)),
            _recovery_table_allocation: recovery_table_allocation,
            recovery_limit: cache_limit,
            archive_limit,
            startup_archive_transition: None,
        };
        let capacity = count_session_archive_entries(&store.root, cache_limit)?;
        reserve_startup_archive_transition(&mut store, capacity)?;
        let (archives, clock) = load_session_archives(&store, cache_limit, capacity)?;
        Ok((store, archives, clock))
    }

    #[cfg(test)]
    pub(super) fn acquire_recovery_slot(&self) -> io::Result<RecoverySlot> {
        let bytes = recovery_lease_bound_for_root(&self.root)?;
        let allocation = self.host.allocate(bytes).map_err(recovery_memory_error)?;
        self.acquire_recovery_slot_with_allocation(allocation)
            .map_err(|(error, _allocation)| error)
    }

    fn acquire_recovery_slot_with_allocation(
        &self,
        allocation: MemoryAllocation,
    ) -> Result<RecoverySlot, (io::Error, MemoryAllocation)> {
        let mut count = self
            .recovery_slots
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if *count >= self.recovery_limit {
            return Err((io::Error::other(SessionRecoveryCapacity), allocation));
        }
        *count += 1;
        Ok(RecoverySlot {
            count: Arc::clone(&self.recovery_slots),
            _allocation: Some(allocation),
        })
    }

    pub(super) fn persist(
        &self,
        session_id: &str,
        model_sha256: &str,
        checkpoint: leone::GenerationCheckpoint,
        last_used: u64,
    ) -> Result<StoredArchive, Box<dyn Error>> {
        self.persist_with_reference_sync(
            session_id,
            model_sha256,
            checkpoint,
            last_used,
            &sync_directory,
        )
    }

    pub(super) fn persist_with_reference_sync<F>(
        &self,
        session_id: &str,
        model_sha256: &str,
        checkpoint: leone::GenerationCheckpoint,
        last_used: u64,
        sync: &F,
    ) -> Result<StoredArchive, Box<dyn Error>>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        let archive = leone::SessionArchive::from_checkpoint(model_sha256, checkpoint)?;
        let blob = archive.to_json()?;
        let blob_sha256 = sha256_bytes(&blob);
        let blob_path = self.root.join("blobs").join(format!("{blob_sha256}.json"));
        write_session_blob(&blob_path, &blob, &self.host)?;
        write_session_reference_with_sync(self, session_id, &blob_sha256, last_used, sync)?;
        Ok(StoredArchive {
            blob_sha256,
            last_used,
        })
    }

    pub(super) fn lease_reference(
        &self,
        session_id: &str,
    ) -> io::Result<Option<SessionReferenceLease>> {
        self.lease_reference_with_sync(session_id, &sync_directory)
    }

    pub(super) fn lease_reference_for_discard(
        &self,
        session_id: &str,
        allow_owner_held_without_slot: bool,
    ) -> io::Result<Option<SessionReferenceLease>> {
        if let Some(mut lease) = self.take_recovery_lease(session_id) {
            lease.discard_requested = true;
            return Ok(Some(lease));
        }
        let metadata_allocation = self.allocate_recovery_metadata()?;
        let key = sha256_bytes(session_id.as_bytes());
        let refs_dir = self.root.join("refs");
        let quarantine_dir = self.root.join("quarantine");
        let reference = refs_dir.join(format!("{key}.json"));
        if !discard_reference_may_exist(&reference, allow_owner_held_without_slot)? {
            return Ok(None);
        }
        let quarantine = session_reference_quarantine_paths(&quarantine_dir, &key);
        let (recovery_slot, metadata_allocation) = match self
            .acquire_recovery_slot_with_allocation(metadata_allocation)
        {
            Ok(slot) => (Some(slot), None),
            Err((_error, allocation)) if allow_owner_held_without_slot => (None, Some(allocation)),
            Err((error, _allocation)) => return Err(error),
        };
        Ok(Some(SessionReferenceLease {
            reference,
            quarantine,
            blobs_dir: self.root.join("blobs"),
            refs_dir,
            quarantine_dir,
            archive_limit: self.archive_limit,
            state: SessionReferenceLeaseState::Active,
            discard_requested: true,
            namespace_sync_pending: false,
            recovery_slot,
            _metadata_allocation: metadata_allocation,
            host: self.detached_host(),
        }))
    }

    fn allocate_recovery_metadata(&self) -> io::Result<MemoryAllocation> {
        self.host
            .allocate(recovery_lease_bound_for_root(&self.root)?)
            .map_err(recovery_memory_error)
    }

    pub(super) fn lease_reference_with_sync<F>(
        &self,
        session_id: &str,
        sync: &F,
    ) -> io::Result<Option<SessionReferenceLease>>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        match self.resolve_recovery_lease_with_sync(session_id, sync)? {
            RecoveryLeaseResolution::Restorable(lease) => return Ok(Some(*lease)),
            RecoveryLeaseResolution::Missing => return Ok(None),
            RecoveryLeaseResolution::CheckActive => {}
        }
        self.lease_active_reference_with_sync(session_id, sync)
    }

    fn lease_active_reference_with_sync<F>(
        &self,
        session_id: &str,
        sync: &F,
    ) -> io::Result<Option<SessionReferenceLease>>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        let Some(mut lease) = self.prepare_active_reference_lease(session_id)? else {
            return Ok(None);
        };
        let context = self.host.allocation_context();
        if let Err(error) = with_lease_context(&mut lease, context.clone(), |lease| {
            lease.sync_pending_namespaces(sync)
        }) {
            let _ = with_lease_context(&mut lease, context, |lease| lease.restore_with_sync(sync));
            let mut lease = Some(lease);
            self.retain_recovery_lease(session_id, &mut lease)?;
            return Err(error);
        }
        Ok(Some(lease))
    }

    fn prepare_active_reference_lease(
        &self,
        session_id: &str,
    ) -> io::Result<Option<SessionReferenceLease>> {
        let recovery_allocation = self.allocate_recovery_metadata()?;
        let key = sha256_bytes(session_id.as_bytes());
        let refs_dir = self.root.join("refs");
        let quarantine_dir = self.root.join("quarantine");
        let reference = refs_dir.join(format!("{key}.json"));
        if !regular_reference_exists(&reference)? {
            return Ok(None);
        }
        let recovery_slot = match self.acquire_recovery_slot_with_allocation(recovery_allocation) {
            Ok(slot) => slot,
            Err((error, _allocation)) => return Err(error),
        };
        require_directory(&quarantine_dir, "session quarantine path")?;
        let quarantine = session_reference_quarantine_paths(&quarantine_dir, &key);
        if !move_reference_to_quarantine(&reference, &quarantine.restore)? {
            return Ok(None);
        }
        Ok(Some(SessionReferenceLease {
            reference,
            quarantine,
            blobs_dir: self.root.join("blobs"),
            refs_dir,
            quarantine_dir,
            archive_limit: self.archive_limit,
            state: SessionReferenceLeaseState::Restore,
            discard_requested: false,
            namespace_sync_pending: true,
            recovery_slot: Some(recovery_slot),
            _metadata_allocation: None,
            host: self.detached_host(),
        }))
    }

    pub(super) fn retain_recovery_lease(
        &self,
        session_id: &str,
        lease: &mut Option<SessionReferenceLease>,
    ) -> io::Result<()> {
        // Taking a retained lease keeps its recovery slot, so its table slot remains available.
        let Some(value) = lease.take() else {
            return Ok(());
        };
        let mut recovery = self
            .recovery
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let key = sha256_bytes(session_id.as_bytes());
        if recovery.contains_key(&key) || recovery.len() >= self.recovery_limit {
            *lease = Some(value);
            return Err(io::Error::other("session recovery table is full"));
        }
        if let Err((_key, value)) = recovery.insert(key, value) {
            *lease = Some(value);
            return Err(io::Error::other("session recovery table is full"));
        }
        Ok(())
    }

    pub(super) fn take_recovery_lease(&self, session_id: &str) -> Option<SessionReferenceLease> {
        let mut recovery = self
            .recovery
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        recovery.remove(&sha256_bytes(session_id.as_bytes()))
    }

    fn resolve_recovery_lease(&self, session_id: &str) -> io::Result<RecoveryLeaseResolution> {
        self.resolve_recovery_lease_with_sync(session_id, &sync_directory)
    }

    fn resolve_recovery_lease_with_sync<F>(
        &self,
        session_id: &str,
        sync: &F,
    ) -> io::Result<RecoveryLeaseResolution>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        let Some(mut lease) = self.take_recovery_lease(session_id) else {
            return Ok(RecoveryLeaseResolution::CheckActive);
        };
        let context = self.host.allocation_context();
        let outcome = match resolve_recovery_action_with_context(&mut lease, sync, context) {
            Ok(outcome) => outcome,
            Err(error) => {
                let mut lease = Some(lease);
                self.retain_recovery_lease(session_id, &mut lease)?;
                return Err(error);
            }
        };
        match outcome {
            RecoveryLeaseOutcome::Restorable => {
                Ok(RecoveryLeaseResolution::Restorable(Box::new(lease)))
            }
            RecoveryLeaseOutcome::CheckActive => Ok(RecoveryLeaseResolution::CheckActive),
            RecoveryLeaseOutcome::Missing => Ok(RecoveryLeaseResolution::Missing),
        }
    }

    #[cfg(test)]
    pub(super) fn load_metadata(
        &self,
        session_id: &str,
    ) -> Result<Option<StoredArchive>, Box<dyn Error>> {
        Ok(self
            .load_metadata_with_allocation(session_id)?
            .map(|loaded| loaded.archive))
    }

    pub(super) fn load_metadata_with_allocation(
        &self,
        session_id: &str,
    ) -> Result<Option<LoadedSessionArchive>, Box<dyn Error>> {
        let Some((path, lease)) = self.metadata_source(session_id)? else {
            return Ok(None);
        };
        let result = self.load_metadata_at_path(session_id, &path);
        if let Some(lease) = lease {
            let mut lease = Some(lease);
            self.retain_recovery_lease(session_id, &mut lease)?;
        }
        result
    }

    fn metadata_source(
        &self,
        session_id: &str,
    ) -> Result<Option<SessionMetadataSource>, Box<dyn Error>> {
        Ok(match self.resolve_recovery_lease(session_id)? {
            RecoveryLeaseResolution::Restorable(lease) => {
                Some((lease.active_path().to_owned(), Some(*lease)))
            }
            RecoveryLeaseResolution::CheckActive => Some((self.reference_path(session_id), None)),
            RecoveryLeaseResolution::Missing => None,
        })
    }

    pub(super) fn load_metadata_at_path(
        &self,
        session_id: &str,
        path: &Path,
    ) -> Result<Option<LoadedSessionArchive>, Box<dyn Error>> {
        if !regular_reference_exists(path)? {
            return Ok(None);
        }
        let LoadedSessionReference {
            reference,
            _allocation: reference_allocation,
        } = read_session_reference_charged(path, session_id, &self.host)?;
        let archive = StoredArchive {
            blob_sha256: reference.blob_sha256,
            last_used: reference.last_used,
        };
        let allocation = self.allocate_archive_metadata(session_id, &archive)?;
        drop(reference_allocation);
        Ok(Some(LoadedSessionArchive {
            session_id: session_id.to_owned(),
            allocation,
            archive,
        }))
    }

    fn allocate_archive_metadata(
        &self,
        session_id: &str,
        archive: &StoredArchive,
    ) -> Result<MemoryAllocation, Box<dyn Error>> {
        let bytes = stored_archive_metadata_bound(session_id, archive)?;
        self.host
            .allocate(bytes)
            .map_err(|error| session_store_memory_error("session archive metadata", error))
            .map_err(Into::into)
    }

    pub(super) fn has_reference(&self, session_id: &str) -> Result<bool, Box<dyn Error>> {
        Ok(self.load_metadata_with_allocation(session_id)?.is_some())
    }

    #[cfg(test)]
    pub(super) fn load_archive(
        &self,
        session_id: &str,
        stored: &StoredArchive,
        lease: Option<&SessionReferenceLease>,
        model_sha256: &str,
    ) -> Result<leone::SessionArchive, Box<dyn Error>> {
        let blob_limit = self.archive_size(stored)?;
        self.load_archive_with_limit(session_id, stored, lease, model_sha256, blob_limit)
    }

    pub(super) fn load_archive_with_limit(
        &self,
        session_id: &str,
        stored: &StoredArchive,
        lease: Option<&SessionReferenceLease>,
        model_sha256: &str,
        blob_limit: u64,
    ) -> Result<leone::SessionArchive, Box<dyn Error>> {
        let path = lease
            .map(|lease| lease.active_path().to_owned())
            .unwrap_or_else(|| self.reference_path(session_id));
        let loaded = read_session_reference_charged(&path, session_id, &self.host)?;
        if loaded.reference.blob_sha256 != stored.blob_sha256 {
            return Err(invalid_data("the persisted session reference changed").into());
        }
        let blob = load_session_blob(self, &loaded.reference, blob_limit)?;
        Ok(leone::SessionArchive::from_json(&blob.bytes, model_sha256)?)
    }

    /// Returns the largest archive blob, in bytes, that this store reads.
    pub(super) const fn archive_limit(&self) -> u64 {
        self.archive_limit
    }

    pub(super) fn archive_size(&self, stored: &StoredArchive) -> io::Result<u64> {
        let path = self
            .root
            .join("blobs")
            .join(format!("{}.json", stored.blob_sha256));
        let metadata = fs::symlink_metadata(&path)?;
        if !metadata.file_type().is_file() {
            return Err(invalid_data("session blob is not a regular file"));
        }
        if metadata.len() > self.archive_limit {
            return Err(invalid_data("session archive exceeds the configured size"));
        }
        Ok(metadata.len())
    }

    pub(super) fn reference_path(&self, session_id: &str) -> PathBuf {
        let key = sha256_bytes(session_id.as_bytes());
        self.root.join("refs").join(format!("{key}.json"))
    }
}

fn recovery_memory_error(error: MemoryError) -> io::Error {
    session_store_memory_error("session reference recovery memory", error)
}

fn session_store_memory_error(context: &str, error: MemoryError) -> io::Error {
    if matches!(&error, MemoryError::BudgetExceeded { .. }) {
        io::Error::other(SessionMemoryCapacity)
    } else {
        io::Error::other(format!("{context}: {error}"))
    }
}
