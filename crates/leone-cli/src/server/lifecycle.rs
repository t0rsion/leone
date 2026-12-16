use super::*;

/// Reports what [`Server::retain_failed_session`] did with a session whose request failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FailedSessionRetention {
    /// The session is resident again under its id.
    Retained,
    /// The session held no device state or token history, so it was dropped.
    ///
    /// A request that fails before its first prefill commits leaves its cold session empty.
    /// The next request with the same id starts a new cold session.
    SkippedEmpty,
}

impl<B: Backend> ChatTask<B> {
    pub(super) fn cancelled_before_prefill_commit(&self, status: RequestStatus) -> bool {
        status == RequestStatus::Cancelled
            && self.client_cancelled
            && !self.deadline_expired
            && self.request_replay.is_none()
    }

    pub(super) fn write_prefill_cancellation(&mut self) -> io::Result<()> {
        if self.stream.is_cancelled() || !self.stream.begin_terminal_response() {
            return Ok(());
        }
        http::write_prefill_cancellation(
            &mut self.stream,
            self.headers_written,
            self.cors_origin.as_deref(),
        )
    }
}

impl<B: Backend> Server<B> {
    /// Returns the served model's SHA-256 or an error when startup did not compute it.
    pub(super) fn bound_model_sha256(&self) -> io::Result<&str> {
        self.model_sha256
            .as_deref()
            .ok_or_else(|| invalid_data("the served model SHA-256 was not computed"))
    }

    pub(super) fn resident_metadata_requirement(
        &self,
        generation: &GenerationSession<B>,
        context_tokens: usize,
    ) -> Result<u64, RuntimeError> {
        let bound = self.runtime.resident_metadata_bound(context_tokens)?;
        if generation.evaluated_tokens().is_empty() {
            return Ok(bound);
        }
        Ok(bound.max(self.runtime.hibernation_metadata_bytes(generation)?))
    }

    pub(super) fn allocate_resident_metadata(
        &self,
        context_tokens: usize,
    ) -> Result<ResidentMetadataLease, RuntimeError> {
        let bytes = self.runtime.resident_metadata_bound(context_tokens)?;
        let allocation = self
            .memory
            .reserve_host(bytes)?
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        Ok(ResidentMetadataLease::single(allocation))
    }

    pub(super) fn ensure_resident_metadata(
        &self,
        stored: &mut StoredSession<B>,
        context_tokens: usize,
    ) -> Result<(), RuntimeError> {
        let required = self.resident_metadata_requirement(&stored.generation, context_tokens)?;
        let current = stored
            .metadata_allocation
            .as_ref()
            .map_or(0, ResidentMetadataLease::bytes);
        if required <= current {
            return Ok(());
        }
        let additional = required
            .checked_sub(current)
            .ok_or(RuntimeError::SizeOverflow)?;
        let replacement = self
            .memory
            .reserve_host(additional)?
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        match stored.metadata_allocation.as_mut() {
            Some(lease) => lease.append(replacement),
            None => {
                stored.metadata_allocation = Some(ResidentMetadataLease::single(replacement));
                Ok(())
            }
        }
    }

    pub(super) fn discard_session(&mut self, session_id: &str) -> Result<(), Box<dyn Error>> {
        self.retire_resident_session(session_id)?;
        let held_lease = self.take_session_reference_lease(session_id);
        self.discard_session_with_reference(session_id, held_lease)
    }

    fn retire_resident_session(&mut self, session_id: &str) -> Result<(), Box<dyn Error>> {
        if let Some(stored) = self.sessions.get_mut(session_id) {
            if !stored.generation.is_empty() {
                self.runtime.discard_session(&mut stored.generation)?;
            }
        }
        Ok(())
    }

    pub(super) fn discard_stored_session(
        &mut self,
        session_id: &str,
        stored: &mut StoredSession<B>,
    ) -> Result<(), Box<dyn Error>> {
        self.runtime.discard_session(&mut stored.generation)?;
        let held_lease = stored.reference_lease.take();
        self.discard_session_with_reference(session_id, held_lease)
    }

    fn discard_session_with_reference(
        &mut self,
        session_id: &str,
        held_lease: Option<SessionReferenceLease>,
    ) -> Result<(), Box<dyn Error>> {
        let reference_lease = if held_lease.is_some() {
            held_lease
        } else {
            match self.current_reference_lease_for_discard(session_id) {
                Ok(lease) => lease,
                Err(error) => {
                    self.remove_session_state(session_id)?;
                    return Err(error);
                }
            }
        };
        self.discard_leased_session(session_id, reference_lease)
    }

    fn current_reference_lease_for_discard(
        &self,
        session_id: &str,
    ) -> Result<Option<SessionReferenceLease>, Box<dyn Error>> {
        let Some(store) = self.session_store.as_ref() else {
            return Ok(None);
        };
        let owner_held =
            self.sessions.contains_key(session_id) || self.hibernated.contains_key(session_id);
        store
            .lease_reference_for_discard(session_id, owner_held)
            .map_err(|error| {
                session_persistence_error(
                    SessionFailureEffect::Quarantine,
                    "lease persisted session reference for discard",
                    error,
                )
                .into()
            })
    }

    pub(super) fn retain_reference_recovery(
        &self,
        session_id: &str,
        reference_lease: &mut Option<SessionReferenceLease>,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(store) = self.session_store.as_ref() {
            store
                .retain_recovery_lease(session_id, reference_lease)
                .map_err(|error| {
                    session_persistence_error(
                        SessionFailureEffect::Unchanged,
                        "retain persisted session reference",
                        error,
                    )
                })?;
        }
        Ok(())
    }

    fn take_session_reference_lease(&mut self, session_id: &str) -> Option<SessionReferenceLease> {
        if let Some(stored) = self.sessions.get_mut(session_id) {
            if stored.reference_lease.is_some() {
                return stored.reference_lease.take();
            }
        }
        self.hibernated
            .get_mut(session_id)
            .and_then(|stored| stored.reference_lease.take())
    }

    fn discard_leased_session(
        &mut self,
        session_id: &str,
        mut reference_lease: Option<SessionReferenceLease>,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(lease) = reference_lease.as_mut() {
            if let Err(error) = lease.discard() {
                let lease = reference_lease.take().expect("lease exists");
                if lease.has_recovery_slot() {
                    if let Some(store) = self.session_store.as_ref() {
                        let mut lease = Some(lease);
                        if let Err(retain_error) =
                            store.retain_recovery_lease(session_id, &mut lease)
                        {
                            let retained = self.retain_owner_held_discard(
                                session_id,
                                lease.take().expect("recovery lease is present"),
                            )?;
                            assert!(retained, "a recovery lease has a bounded owner");
                            return Err(retain_error.into());
                        }
                    } else {
                        unreachable!("a recovery lease requires a session store");
                    }
                    self.remove_session_state(session_id)?;
                } else {
                    let retained = self.retain_owner_held_discard(session_id, lease)?;
                    assert!(retained, "a no-slot discard lease has a bounded owner");
                }
                return Err(session_persistence_error(
                    SessionFailureEffect::Quarantine,
                    "quarantine persisted session reference",
                    error,
                )
                .into());
            }
        }
        self.remove_session_state(session_id)?;
        Ok(())
    }

    fn retain_owner_held_discard(
        &mut self,
        session_id: &str,
        lease: SessionReferenceLease,
    ) -> Result<bool, Box<dyn Error>> {
        if let Some(stored) = self.sessions.get_mut(session_id) {
            stored.reference_lease = Some(lease);
            self.runtime.discard_session(&mut stored.generation)?;
        } else if let Some(stored) = self.hibernated.get_mut(session_id) {
            stored.reference_lease = Some(lease);
        } else {
            return Ok(false);
        }
        self.persisted.remove(session_id);
        Ok(true)
    }

    pub(super) fn session_discard_pending(&self, session_id: &str) -> bool {
        self.sessions
            .get(session_id)
            .and_then(|stored| stored.reference_lease.as_ref())
            .or_else(|| {
                self.hibernated
                    .get(session_id)
                    .and_then(|stored| stored.reference_lease.as_ref())
            })
            .is_some_and(SessionReferenceLease::discard_pending)
    }

    fn require_session_cleanup_complete(
        &self,
        session_id: &str,
        message: &'static str,
    ) -> Result<(), Box<dyn Error>> {
        if self.session_discard_pending(session_id) {
            return Err(invalid_data(message).into());
        }
        Ok(())
    }

    fn remove_session_state(&mut self, session_id: &str) -> Result<(), Box<dyn Error>> {
        self.retire_resident_session(session_id)?;
        self.sessions.remove(session_id);
        let removed_hibernation = self.hibernated.remove(session_id);
        if let Some(removed) = removed_hibernation {
            release_hibernation(removed);
        }
        self.persisted.remove(session_id);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn cache_persisted_archive(
        &mut self,
        session_id: String,
        archive: StoredArchive,
    ) -> Result<(), Box<dyn Error>> {
        if self.persisted_cache_limit == 0 {
            return Ok(());
        }
        let bytes = stored_archive_metadata_bound(&session_id, &archive)?;
        let allocation = self
            .memory
            .reserve_host(bytes)?
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        self.cache_persisted_archive_with_allocation(session_id, archive, allocation)
    }

    pub(super) fn cache_persisted_archive_with_allocation(
        &mut self,
        session_id: String,
        archive: StoredArchive,
        allocation: MemoryAllocation,
    ) -> Result<(), Box<dyn Error>> {
        if self.persisted_cache_limit == 0 {
            drop(allocation);
            return Ok(());
        }
        let is_replacement = self.persisted.contains_key(&session_id);
        if !is_replacement && self.persisted.len() == self.persisted_cache_limit {
            let oldest = self
                .persisted
                .iter()
                .min_by_key(|(_, archive)| archive.last_used)
                .map(|(session_id, _)| session_id.clone())
                .expect("a full persisted cache has an entry");
            self.persisted.remove(&oldest);
        }
        if !self.persisted.can_insert(&session_id) {
            drop(allocation);
            return Err(invalid_data("persisted archive table is full").into());
        }
        let entry = PersistedArchiveEntry {
            archive,
            _allocation: allocation,
        };
        if let Some(previous) = self
            .persisted
            .insert(session_id, entry)
            .map_err(|(_, _)| invalid_data("persisted archive table is full"))?
        {
            drop(previous);
        }
        Ok(())
    }

    pub(super) fn persisted_metadata(
        &mut self,
        session_id: &str,
    ) -> Result<Option<StoredArchive>, Box<dyn Error>> {
        if self.session_discard_pending(session_id) {
            return Err(invalid_data("session cleanup is pending").into());
        }
        if let Some(archive) = self.persisted.get(session_id) {
            return Ok(Some(archive.archive.clone()));
        }
        let Some(store) = self.session_store.as_ref() else {
            return Ok(None);
        };
        let Some(loaded) = store.load_metadata_with_allocation(session_id)? else {
            return Ok(None);
        };
        let archive = loaded.archive.clone();
        self.cache_persisted_archive_with_allocation(
            loaded.session_id,
            loaded.archive,
            loaded.allocation,
        )?;
        Ok(Some(archive))
    }

    pub(super) fn has_persisted_session(&self, session_id: &str) -> Result<bool, Box<dyn Error>> {
        if self.session_discard_pending(session_id) {
            return Err(invalid_data("session cleanup is pending").into());
        }
        if self.persisted.contains_key(session_id) {
            return Ok(true);
        }
        match self.session_store.as_ref() {
            Some(store) => store.has_reference(session_id),
            None => Ok(false),
        }
    }

    fn load_persisted_archive(
        &self,
        session_id: &str,
        stored: &StoredArchive,
        reference_lease: Option<&SessionReferenceLease>,
        serialized_bytes: u64,
    ) -> Result<leone::SessionArchive, Box<dyn Error>> {
        let store = self
            .session_store
            .as_ref()
            .ok_or_else(|| invalid_data("the session store is unavailable"))?;
        let archive = store.load_archive_with_limit(
            session_id,
            stored,
            reference_lease,
            self.bound_model_sha256()?,
            serialized_bytes,
        )?;
        if archive.evaluated_tokens().len() > self.context_limit {
            return Err(invalid_data("session archive exceeds the model context limit").into());
        }
        Ok(archive)
    }

    pub(super) fn reserve_persisted_archive(
        &self,
        stored: &StoredArchive,
    ) -> Result<PersistedArchiveReservation, Box<dyn Error>> {
        let store = self
            .session_store
            .as_ref()
            .ok_or_else(|| invalid_data("the session store is unavailable"))?;
        let serialized_bytes = store.archive_size(stored)?;
        let bytes = session_archive_restore_bound(serialized_bytes)?;
        let allocation = self
            .memory
            .reserve_host(bytes)?
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        Ok(PersistedArchiveReservation {
            _allocation: allocation,
            serialized_bytes,
        })
    }

    fn attach_session_reference(
        &self,
        session_id: &str,
        stored: &mut StoredSession<B>,
    ) -> Result<(), Box<dyn Error>> {
        if stored.reference_lease.is_none() {
            stored.reference_lease = self.lease_session_reference(session_id)?;
        }
        Ok(())
    }

    pub(super) fn lease_session(
        &mut self,
        plan: &ChatPlan,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        let context_tokens = request_metadata_context(plan)?;
        match &plan.source {
            ChatPlanSource::ExplicitFork { parent_id } => {
                return self.lease_available_fork_session(parent_id, context_tokens);
            }
            ChatPlanSource::PrefixReuse { source_id } => {
                return self.lease_prefix_reuse(source_id, context_tokens);
            }
            ChatPlanSource::Continue => {}
        }
        self.lease_continue_session(&plan.session_id, context_tokens)
    }

    pub(super) fn lease_continue_session(
        &mut self,
        session_id: &str,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        if self.session_discard_pending(session_id) {
            self.discard_session(session_id)?;
            return self.new_cold_session(context_tokens);
        }
        if let Some(stored) = self.sessions.remove(session_id) {
            return self.attach_resident_session(session_id, stored, context_tokens);
        }
        if self.hibernated.contains_key(session_id) {
            let stored = self.wake_hibernated_session(session_id, context_tokens)?;
            return self.attach_resident_session(session_id, stored, context_tokens);
        }
        if let Some(archive) = self.persisted_metadata(session_id)? {
            return self.restore_persisted_continuation(session_id, archive, context_tokens);
        }
        self.new_cold_session(context_tokens)
    }

    fn new_cold_session(&self, context_tokens: usize) -> Result<StoredSession<B>, Box<dyn Error>> {
        Ok(StoredSession {
            generation: GenerationSession::new(),
            metadata_allocation: Some(self.allocate_resident_metadata(context_tokens)?),
            reference_lease: None,
            last_used: 0,
        })
    }

    pub(super) fn restore_persisted_continuation(
        &mut self,
        session_id: &str,
        archive: StoredArchive,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        let (checkpoint, archive_reservation, mut reference_lease) =
            self.load_persisted_checkpoint(session_id, &archive)?;
        let metadata_context = context_tokens.max(checkpoint.evaluated_tokens().len());
        let metadata_allocation = match self.allocate_resident_metadata(metadata_context) {
            Ok(allocation) => allocation,
            Err(error) => {
                drop(checkpoint);
                drop(archive_reservation);
                return Err(restore_reference_after_load_error(
                    self,
                    session_id,
                    &mut reference_lease,
                    error.into(),
                ));
            }
        };
        let mut generation = GenerationSession::new();
        generation.restore(checkpoint);
        drop(archive_reservation);
        Ok(StoredSession {
            generation,
            metadata_allocation: Some(metadata_allocation),
            reference_lease,
            last_used: archive.last_used,
        })
    }

    fn attach_resident_session(
        &mut self,
        session_id: &str,
        mut stored: StoredSession<B>,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        match self
            .attach_session_reference(session_id, &mut stored)
            .and_then(|()| {
                self.ensure_resident_metadata(&mut stored, context_tokens)
                    .map_err(Into::into)
            }) {
            Ok(()) => Ok(stored),
            Err(error) => {
                self.sessions.insert(session_id.to_owned(), stored);
                Err(error)
            }
        }
    }

    pub(super) fn lease_prefix_reuse(
        &mut self,
        source_id: &str,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        self.require_session_cleanup_complete(
            source_id,
            "the prefix reuse source cleanup is pending",
        )?;
        let source_context = self
            .sessions
            .get(source_id)
            .ok_or_else(|| invalid_data("the prefix reuse source is no longer resident"))?
            .generation
            .evaluated_tokens()
            .len();
        let metadata_allocation =
            self.allocate_resident_metadata(context_tokens.max(source_context))?;
        let generation = {
            let source = self
                .sessions
                .get(source_id)
                .ok_or_else(|| invalid_data("the prefix reuse source is no longer resident"))?;
            self.runtime.reuse_prefix_session(&source.generation)?
        };
        Ok(StoredSession {
            generation,
            metadata_allocation: Some(metadata_allocation),
            reference_lease: None,
            last_used: 0,
        })
    }

    fn lease_fork_session(
        &mut self,
        parent_id: &str,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        self.wake_fork_parent(parent_id, context_tokens)?;
        let (generation, metadata_allocation) = match self.sessions.get(parent_id) {
            Some(parent) => {
                let parent_context = parent.generation.evaluated_tokens().len();
                let metadata_allocation =
                    self.allocate_resident_metadata(context_tokens.max(parent_context))?;
                let generation = self.runtime.fork_session(&parent.generation)?;
                (generation, metadata_allocation)
            }
            None => {
                let parent = self
                    .persisted_metadata(parent_id)?
                    .ok_or_else(|| invalid_data("the fork parent session does not exist"))?;
                self.restore_persisted_fork(parent_id, &parent, context_tokens)?
            }
        };
        Ok(StoredSession {
            generation,
            metadata_allocation: Some(metadata_allocation),
            reference_lease: None,
            last_used: 0,
        })
    }

    pub(super) fn lease_available_fork_session(
        &mut self,
        parent_id: &str,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        self.require_session_cleanup_complete(
            parent_id,
            "the fork parent session cleanup is pending",
        )?;
        self.lease_fork_session(parent_id, context_tokens)
    }

    pub(super) fn restore_persisted_fork(
        &mut self,
        parent_id: &str,
        parent: &StoredArchive,
        context_tokens: usize,
    ) -> Result<(GenerationSession<B>, ResidentMetadataLease), Box<dyn Error>> {
        let (checkpoint, metadata, _archive_reservation) =
            self.prepare_persisted_fork(parent_id, parent, context_tokens)?;
        let mut generation = GenerationSession::<B>::new();
        generation.restore(checkpoint);
        Ok((generation, metadata))
    }

    pub(super) fn prepare_persisted_fork(
        &self,
        parent_id: &str,
        parent: &StoredArchive,
        context_tokens: usize,
    ) -> Result<
        (
            leone::GenerationCheckpoint,
            ResidentMetadataLease,
            PersistedArchiveReservation,
        ),
        Box<dyn Error>,
    > {
        let (checkpoint, archive_reservation, mut reference_lease) =
            self.load_persisted_checkpoint(parent_id, parent)?;
        if let Err(error) = self.restore_loaded_reference(&mut reference_lease) {
            drop(checkpoint);
            drop(archive_reservation);
            self.retain_reference_recovery(parent_id, &mut reference_lease)?;
            return Err(error);
        }
        let metadata_context = context_tokens.max(checkpoint.evaluated_tokens().len());
        let metadata = self.allocate_resident_metadata(metadata_context)?;
        Ok((checkpoint, metadata, archive_reservation))
    }

    fn wake_fork_parent(
        &mut self,
        parent_id: &str,
        context_tokens: usize,
    ) -> Result<(), Box<dyn Error>> {
        if !self.hibernated.contains_key(parent_id) {
            return Ok(());
        }
        // Waking first releases the parent's host snapshot for the displaced resident.
        let mut parent = self.wake_hibernated_session(parent_id, context_tokens)?;
        self.clock = self.clock.saturating_add(1);
        parent.last_used = self.clock;
        if let Err(error) = self.insert_session(parent_id.to_owned(), parent) {
            if self.sessions.len() > self.max_sessions && budget_error(&error).is_some() {
                self.hibernate_resident(parent_id.to_owned())?;
            }
            return Err(error.into());
        }
        Ok(())
    }

    fn wake_hibernated_session(
        &mut self,
        session_id: &str,
        context_tokens: usize,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        if !self.hibernated.contains_key(session_id) {
            return Err(invalid_data("the hibernated session does not exist").into());
        }
        let reservation = self.wake_metadata_reservation(session_id, context_tokens)?;
        let reference_lease = self.take_hibernation_reference(session_id)?;
        match self.wake_generation(session_id) {
            Ok((generation, last_used)) => self.finish_wake(
                session_id,
                generation,
                last_used,
                reservation,
                reference_lease,
            ),
            Err(error) => self.finish_wake_error(session_id, error, reservation, reference_lease),
        }
    }

    fn take_hibernation_reference(
        &mut self,
        session_id: &str,
    ) -> Result<Option<SessionReferenceLease>, Box<dyn Error>> {
        if let Some(stored) = self.hibernated.get_mut(session_id) {
            if stored.reference_lease.is_some() {
                return Ok(stored.reference_lease.take());
            }
        }
        self.lease_session_reference(session_id)
    }

    fn retain_hibernation_reference(
        &mut self,
        session_id: &str,
        reference_lease: Option<SessionReferenceLease>,
    ) {
        if let Some(reference_lease) = reference_lease {
            if let Some(stored) = self.hibernated.get_mut(session_id) {
                stored.reference_lease = Some(reference_lease);
            }
        }
    }

    fn wake_metadata_reservation(
        &self,
        session_id: &str,
        context_tokens: usize,
    ) -> Result<MemoryReservation, Box<dyn Error>> {
        let stored = self.hibernated.get(session_id).ok_or_else(|| {
            RuntimeError::Backend(BackendError::operation(
                "wake hibernated session",
                "the hibernated session disappeared",
            ))
        })?;
        let bytes = self
            .runtime
            .wake_metadata_bytes(&stored.generation)?
            .max(self.runtime.resident_metadata_bound(context_tokens)?);
        self.memory.reserve_host(bytes).map_err(Into::into)
    }

    pub(super) fn lease_session_reference(
        &self,
        session_id: &str,
    ) -> Result<Option<SessionReferenceLease>, Box<dyn Error>> {
        let Some(store) = self.session_store.as_ref() else {
            return Ok(None);
        };
        store
            .lease_reference(session_id)
            .map_err(session_reference_lease_error)
    }

    fn wake_generation(
        &mut self,
        session_id: &str,
    ) -> Result<(GenerationSession<B>, u64), RuntimeError> {
        let stored = self.hibernated.get(session_id).ok_or_else(|| {
            RuntimeError::Backend(BackendError::operation(
                "wake hibernated session",
                "the hibernated session disappeared",
            ))
        })?;
        let last_used = stored.last_used;
        let generation = self.runtime.wake_session(&stored.generation)?;
        Ok((generation, last_used))
    }

    fn finish_wake(
        &mut self,
        session_id: &str,
        generation: GenerationSession<B>,
        last_used: u64,
        reservation: MemoryReservation,
        mut reference_lease: Option<SessionReferenceLease>,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        if let Err(error) = self.restore_loaded_reference(&mut reference_lease) {
            self.retain_hibernation_reference(session_id, reference_lease);
            drop(generation);
            drop(reservation);
            return Err(error);
        }
        let metadata_allocation = reservation
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        let stored = self
            .hibernated
            .remove(session_id)
            .ok_or_else(|| invalid_data("the hibernated session disappeared"))?;
        release_hibernation(stored);
        Ok(StoredSession {
            generation,
            metadata_allocation: Some(ResidentMetadataLease::single(metadata_allocation)),
            reference_lease: None,
            last_used,
        })
    }

    fn restore_loaded_reference(
        &self,
        reference_lease: &mut Option<SessionReferenceLease>,
    ) -> Result<(), Box<dyn Error>> {
        let context = self.memory.host.allocation_context();
        restore_loaded_reference_with_context(reference_lease, context)
    }

    fn restore_hibernation_reference(
        &self,
        reference_lease: &mut Option<SessionReferenceLease>,
    ) -> Result<(), RuntimeError> {
        self.restore_hibernation_reference_with_sync(reference_lease, &sync_directory)
    }

    fn restore_hibernation_reference_with_sync<F>(
        &self,
        reference_lease: &mut Option<SessionReferenceLease>,
        sync: &F,
    ) -> Result<(), RuntimeError>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        let context = self.memory.host.allocation_context();
        restore_hibernation_reference_with_context(reference_lease, &context, sync)
    }

    fn finish_wake_error(
        &mut self,
        session_id: &str,
        error: RuntimeError,
        reservation: MemoryReservation,
        mut reference_lease: Option<SessionReferenceLease>,
    ) -> Result<StoredSession<B>, Box<dyn Error>> {
        drop(reservation);
        if error.session_failure_effect() == Some(SessionFailureEffect::Quarantine) {
            self.discard_leased_session(session_id, reference_lease)?;
            return Err(error.into());
        }
        if let Err(persistence_error) = self.restore_loaded_reference(&mut reference_lease) {
            self.retain_hibernation_reference(session_id, reference_lease);
            return Err(persistence_error);
        }
        Err(error.into())
    }

    fn load_persisted_checkpoint(
        &self,
        session_id: &str,
        stored: &StoredArchive,
    ) -> Result<
        (
            leone::GenerationCheckpoint,
            PersistedArchiveReservation,
            Option<SessionReferenceLease>,
        ),
        Box<dyn Error>,
    > {
        let mut reference_lease = self.lease_session_reference(session_id)?;
        let loaded: Result<_, Box<dyn Error>> = (|| {
            let archive_reservation = self.reserve_persisted_archive(stored)?;
            let archive = self.load_persisted_archive(
                session_id,
                stored,
                reference_lease.as_ref(),
                archive_reservation.serialized_bytes,
            )?;
            Ok((archive.checkpoint()?, archive_reservation))
        })();
        let (checkpoint, archive_reservation) = loaded.map_err(|error| {
            restore_reference_after_load_error(self, session_id, &mut reference_lease, error)
        })?;
        Ok((checkpoint, archive_reservation, reference_lease))
    }

    pub(super) fn finish_scheduled_chat(
        &mut self,
        task: ChatTask<B>,
        status: RequestStatus,
    ) -> Result<(), Box<dyn Error>> {
        if task.branches.is_some() {
            return finish_branch_group(self, task, status);
        }
        if status == RequestStatus::DeadlineExpired || task.deadline_expired {
            return self.finish_deadline_task(task);
        }
        if task.disconnected {
            return self.finish_disconnected_task(task);
        }
        if task.failure.is_some() {
            return self.finish_failed_task(task);
        }
        if task.cancelled_before_prefill_commit(status) {
            return self.finish_cancelled_prefill(task);
        }
        self.finish_generated_task(task, status)
    }

    fn finish_cancelled_prefill(&mut self, mut task: ChatTask<B>) -> Result<(), Box<dyn Error>> {
        if let Err(error) = self.discard_stored_session(&task.session_id, &mut task.stored) {
            eprintln!(
                "cancelled request session cleanup failed for {}: {error}",
                task.session_id
            );
        }
        task.write_prefill_cancellation().map_err(Into::into)
    }

    pub(super) fn finish_deadline_task(
        &mut self,
        mut task: ChatTask<B>,
    ) -> Result<(), Box<dyn Error>> {
        if let Err(error) = self.discard_stored_session(&task.session_id, &mut task.stored) {
            eprintln!(
                "request deadline session cleanup failed for {}: {error}",
                task.session_id
            );
        }
        if !task.stream.begin_terminal_response() {
            return Ok(());
        }
        write_stream_error(
            &mut task.stream,
            task.headers_written,
            408,
            "the request deadline expired",
            task.cors_origin,
        )
        .map_err(Into::into)
    }

    pub(super) fn finish_disconnected_task(
        &mut self,
        mut task: ChatTask<B>,
    ) -> Result<(), Box<dyn Error>> {
        self.discard_stored_session(&task.session_id, &mut task.stored)?;
        Ok(())
    }

    pub(super) fn finish_failed_task(
        &mut self,
        mut task: ChatTask<B>,
    ) -> Result<(), Box<dyn Error>> {
        let error = task.failure.take().expect("failure was checked");
        if task.failure_effect == Some(SessionFailureEffect::Unchanged) {
            if let Err(retain_error) =
                self.retain_failed_session(task.session_id.clone(), task.stored)
            {
                eprintln!(
                    "failed request session retention failed for {}: {retain_error}",
                    task.session_id
                );
            }
        } else if let Err(cleanup_error) =
            self.discard_stored_session(&task.session_id, &mut task.stored)
        {
            eprintln!(
                "failed request session cleanup failed for {}: {cleanup_error}",
                task.session_id
            );
        }
        if !task.stream.begin_terminal_response() {
            return Ok(());
        }
        write_stream_error(
            &mut task.stream,
            task.headers_written,
            500,
            &error,
            task.cors_origin,
        )
        .map_err(Into::into)
    }

    fn finish_generated_task(
        &mut self,
        mut task: ChatTask<B>,
        status: RequestStatus,
    ) -> Result<(), Box<dyn Error>> {
        if let Err(error) = flush_task_pending(&mut task, &self.model_id) {
            eprintln!("response stream flush failed: {error}");
            return self.finish_disconnected_task(task);
        }
        let generated = ChatGeneration::take_from(&mut task, status != RequestStatus::Finished);
        let mut stored = Some(task.stored);
        if task.stream.is_cancelled() || !task.stream.begin_terminal_response() {
            if let Err(error) = self.discard_stored_session(
                &task.session_id,
                stored.as_mut().expect("response session is present"),
            ) {
                eprintln!(
                    "response session cleanup failed for {}: {error}",
                    task.session_id
                );
            }
            return Ok(());
        }
        let context = ChatResponseContext {
            output: ChoiceOutput::default(),
            request: &task.request,
            session_id: task.session_id,
            completion_id: task.completion_id,
            created: task.created,
            request_sha256: task.request_sha256,
            seed: task.options.seed,
            model_id: self.model_id.clone(),
            cors_origin: task.cors_origin,
        };
        let mut response = ResponseWriter::new(&mut task.stream, &mut task.headers_written);
        match finish_choice_response(
            self,
            &mut response,
            &context,
            &mut task.streamed,
            &mut stored,
            &generated,
        ) {
            Ok(_) => Ok(()),
            Err(error) => self.finish_generated_response_error(
                error,
                context,
                task.headers_written,
                &mut stored,
                &mut task.stream,
            ),
        }
    }

    fn finish_generated_response_error(
        &mut self,
        error: Box<dyn Error>,
        context: ChatResponseContext<'_>,
        started: bool,
        stored: &mut Option<StoredSession<B>>,
        stream: &mut OutputSink,
    ) -> Result<(), Box<dyn Error>> {
        eprintln!("response finalization failed: {error}");
        self.resolve_response_session_error(&context.session_id, stored, error.as_ref());
        if !context.request.stream && started {
            stream.cancel();
            return Err(error);
        }
        if error.is::<InvalidGeneratedResponse>() {
            write_stream_error(
                stream,
                started,
                400,
                &error.to_string(),
                context.cors_origin,
            )?;
        } else {
            write_stream_error(
                stream,
                started,
                500,
                RESPONSE_FINALIZATION_ERROR,
                context.cors_origin,
            )?;
        }
        Ok(())
    }

    pub(super) fn resolve_response_session_error(
        &mut self,
        session_id: &str,
        stored: &mut Option<StoredSession<B>>,
        error: &(dyn Error + 'static),
    ) {
        if preserves_session_on_failure(error) {
            if let Some(stored) = stored.take() {
                if let Err(retain_error) = self.retain_failed_session(session_id.to_owned(), stored)
                {
                    eprintln!("response session retention failed for {session_id}: {retain_error}");
                }
            }
        } else if let Some(stored) = stored.as_mut() {
            if let Err(cleanup_error) = self.discard_stored_session(session_id, stored) {
                eprintln!("response session cleanup failed for {session_id}: {cleanup_error}");
            }
        } else {
            discard_response_session(self, session_id);
        }
    }

    pub(super) fn select_session(
        &self,
        prompt: &[u32],
        options: &GenerateOptions,
    ) -> Result<Option<String>, RuntimeError> {
        let best = self.sessions.iter().try_fold(
            None,
            |best: Option<(&String, usize, u64)>,
             (id, session)|
             -> Result<Option<(&String, usize, u64)>, RuntimeError> {
                if session
                    .reference_lease
                    .as_ref()
                    .is_some_and(SessionReferenceLease::discard_pending)
                {
                    return Ok(best);
                }
                let reused =
                    self.runtime
                        .reusable_prefill_tokens(&session.generation, prompt, options)?;
                if reused == 0 {
                    return Ok(best);
                }
                let candidate = (reused, session.last_used, id.as_str());
                let replace = best.is_none_or(|(best_id, best_reused, best_last_used)| {
                    prefix_candidate_is_better(
                        candidate,
                        (best_reused, best_last_used, best_id.as_str()),
                    )
                });
                Ok(if replace {
                    Some((id, reused, session.last_used))
                } else {
                    best
                })
            },
        )?;
        Ok(best.map(|(id, _, _)| id.clone()))
    }

    pub(super) fn insert_session(
        &mut self,
        id: String,
        session: StoredSession<B>,
    ) -> Result<(), RuntimeError> {
        self.insert_session_untrimmed(id, session)?;
        self.trim_sessions_to_capacity()
    }

    /// Retains a session without hibernating any session, so the resident count can exceed `max_sessions`.
    ///
    /// The caller runs [`Self::trim_sessions_to_capacity`] afterward.
    pub(super) fn insert_session_untrimmed(
        &mut self,
        id: String,
        mut session: StoredSession<B>,
    ) -> Result<(), RuntimeError> {
        let context_tokens = session.generation.evaluated_tokens().len();
        let metadata_result = self.ensure_resident_metadata(&mut session, context_tokens);
        self.sessions.insert(id, session);
        metadata_result
    }

    /// Hibernates resident sessions above `max_sessions`, then evicts hibernated sessions above their limit.
    ///
    /// Hibernation copies the whole KV cache to the host, so a long context takes seconds.
    pub(super) fn trim_sessions_to_capacity(&mut self) -> Result<(), RuntimeError> {
        self.hibernate_until_capacity()?;
        self.evict_hibernated_until_limit()
    }

    pub(super) fn retain_failed_session(
        &mut self,
        id: String,
        session: StoredSession<B>,
    ) -> Result<FailedSessionRetention, RuntimeError> {
        self.retain_failed_session_with_sync(id, session, &sync_directory)
    }

    /// Makes a session resident again after its request failed and left it unchanged.
    ///
    /// An empty session is dropped with [`FailedSessionRetention::SkippedEmpty`]. It has no
    /// live device state, so residency would later fail to hibernate it.
    pub(super) fn retain_failed_session_with_sync<F>(
        &mut self,
        id: String,
        mut session: StoredSession<B>,
        sync: &F,
    ) -> Result<FailedSessionRetention, RuntimeError>
    where
        F: Fn(&Path) -> io::Result<()>,
    {
        self.persisted.remove(&id);
        if let Err(error) =
            self.restore_hibernation_reference_with_sync(&mut session.reference_lease, sync)
        {
            self.sessions.insert(id, session);
            return Err(error);
        }
        if session.generation.is_empty() {
            return Ok(FailedSessionRetention::SkippedEmpty);
        }
        self.clock = self.clock.saturating_add(1);
        session.last_used = self.clock;
        self.insert_session(id, session)?;
        Ok(FailedSessionRetention::Retained)
    }

    pub(super) fn hibernate_until_capacity(&mut self) -> Result<(), RuntimeError> {
        while self.sessions.len() > self.max_sessions {
            match self.hibernate_oldest() {
                Ok(()) => {}
                Err(error) if self.can_reclaim_snapshot(&[], &error) => {
                    if !self.discard_oldest_hibernated()? {
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub(super) fn evict_hibernated_until_limit(&mut self) -> Result<(), RuntimeError> {
        self.evict_hibernated_except(&[])
    }

    /// Discards the oldest hibernated sessions outside `protected` while above the limit.
    fn evict_hibernated_except(&mut self, protected: &[String]) -> Result<(), RuntimeError> {
        while self.hibernated.len() > self.max_hibernated_sessions {
            if !self.discard_oldest_hibernated_except(protected)? {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn discard_oldest_hibernated(&mut self) -> Result<bool, RuntimeError> {
        self.discard_oldest_hibernated_except(&[])
    }

    /// Discards the least recently used hibernated session outside `protected`.
    fn discard_oldest_hibernated_except(
        &mut self,
        protected: &[String],
    ) -> Result<bool, RuntimeError> {
        let Some(oldest) = self
            .hibernated
            .iter()
            .filter(|(id, _)| !protected.contains(id))
            .min_by_key(|(_, session)| session.last_used)
            .map(|(id, _)| id.clone())
        else {
            return Ok(false);
        };
        if self.retry_pending_session_cleanup(&oldest)? {
            return Ok(true);
        }
        let context = self.memory.host.allocation_context();
        if let Some(stored) = self.hibernated.get_mut(&oldest) {
            restore_hibernation_reference_with_context(
                &mut stored.reference_lease,
                &context,
                &sync_directory,
            )?;
        }
        let removed = self.hibernated.remove(&oldest);
        if let Some(removed) = removed {
            release_hibernation(removed);
        }
        Ok(true)
    }

    pub(super) fn hibernate_oldest(&mut self) -> Result<(), RuntimeError> {
        let Some(oldest) = self
            .sessions
            .iter()
            .min_by_key(|(_, session)| session.last_used)
            .map(|(id, _)| id.clone())
        else {
            return Ok(());
        };
        self.hibernate_resident(oldest)
    }

    /// Moves one resident session out of device memory.
    ///
    /// A session with pending cleanup is discarded. On macOS an idle persisted session is
    /// retired instead of copied to host memory.
    fn hibernate_resident(&mut self, session_id: String) -> Result<(), RuntimeError> {
        if self.retry_pending_session_cleanup(&session_id)? {
            return Ok(());
        }
        if self.discard_idle_session(&session_id)? || self.release_offline_resident(&session_id)? {
            return Ok(());
        }
        let Some(stored) = self.sessions.remove(&session_id) else {
            return Ok(());
        };
        self.hibernate_stored(session_id, stored)
    }

    /// Drops the resident slot of a session without live device state when that loses nothing.
    ///
    /// Such a session holds no device memory. An empty session has no state, and a restored
    /// checkpoint stays in the session store, so the next request replays it from there.
    fn release_offline_resident(&mut self, session_id: &str) -> Result<bool, RuntimeError> {
        let Some(stored) = self.sessions.get(session_id) else {
            return Ok(false);
        };
        if stored.generation.has_live_state() {
            return Ok(false);
        }
        let kept = stored.generation.is_empty()
            || self.has_persisted_session(session_id).map_err(|error| {
                RuntimeError::Backend(BackendError::operation(
                    "inspect persisted session before release",
                    error,
                ))
            })?;
        Ok(kept && self.sessions.remove(session_id).is_some())
    }

    pub(super) fn request_context(&self, request_id: RequestId) -> AllocationContext {
        self.memory
            .session_memory
            .reservation(request_id)
            .map(|owner| owner.allocation_context())
            .unwrap_or_default()
    }

    fn can_reclaim_snapshot(&self, protected: &[String], error: &RuntimeError) -> bool {
        budget_error(error).is_some_and(|error| self.can_reclaim_host(protected, error))
    }

    // The hybrid snapshot charges its payload separately from the outer
    // lease. The record covers both payloads, excluding container metadata.
    fn can_reclaim_host(&self, protected: &[String], error: &MemoryError) -> bool {
        let MemoryError::BudgetExceeded {
            requested,
            budget,
            owned,
            reserved,
        } = *error
        else {
            return false;
        };
        let available = budget.saturating_sub(owned).saturating_sub(reserved);
        let reclaimable = self
            .hibernated
            .iter()
            .filter(|(id, _)| !protected.contains(id))
            .map(|(_, stored)| {
                stored
                    .generation
                    .record()
                    .host_bytes
                    .saturating_add(stored.metadata_bytes)
            })
            .fold(available, u64::saturating_add);
        requested <= reclaimable
    }

    /// Holds the physical host capacity for forks and checkpoints before leasing the source.
    pub(super) fn reserve_admitted_metadata(
        &mut self,
        plan: &ChatPlan,
        reservation: &SessionMemoryReservation,
        bytes: u64,
    ) -> io::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let protected = plan_source_ids(plan);
        loop {
            match reservation.reserve_host(self.memory.host.tracker(), bytes) {
                Err(error) if self.can_reclaim_host(&protected, &error) => {
                    if !self
                        .discard_oldest_hibernated_except(&protected)
                        .map_err(io::Error::other)?
                    {
                        return Err(io::Error::other(error));
                    }
                }
                result => return result.map_err(io::Error::other),
            }
        }
    }

    /// Hibernates `session_id` to make device room for an admission.
    ///
    /// Retry only if evicting unprotected snapshots could free enough host memory.
    /// The admission promise depends on the hibernated state of protected sessions.
    pub(super) fn hibernate_for_admission(
        &mut self,
        session_id: &str,
        protected: &[String],
    ) -> Result<(), RuntimeError> {
        loop {
            match self.hibernate_resident(session_id.to_owned()) {
                Err(error) if self.can_reclaim_snapshot(protected, &error) => {
                    if !self.discard_oldest_hibernated_except(protected)? {
                        return Err(error);
                    }
                }
                result => {
                    result?;
                    return self.evict_hibernated_except(protected);
                }
            }
        }
    }

    fn retry_pending_session_cleanup(&mut self, session_id: &str) -> Result<bool, RuntimeError> {
        if !self.session_discard_pending(session_id) {
            return Ok(false);
        }
        self.discard_session(session_id).map_err(|error| {
            RuntimeError::Backend(BackendError::operation(
                "retry pending session cleanup",
                error,
            ))
        })?;
        Ok(true)
    }

    /// Copies `stored` to a host snapshot charged to the host ledger alone.
    ///
    /// A snapshot outlives the request whose completion triggers it, so neither that
    /// request's owner nor the session's own owner carries its bytes.
    pub(super) fn hibernate_stored(
        &mut self,
        oldest: String,
        stored: StoredSession<B>,
    ) -> Result<(), RuntimeError> {
        let unowned = AllocationContext::unowned();
        let mut server = unowned
            .enter(self, ServerExecutor::<B>::replace_allocation_contexts)
            .map_err(RuntimeError::Backend)?;
        server.hibernate_stored_unowned(oldest, stored)
    }

    fn hibernate_stored_unowned(
        &mut self,
        oldest: String,
        mut stored: StoredSession<B>,
    ) -> Result<(), RuntimeError> {
        let (reservation, metadata_bytes) = match self.prepare_hibernation(&oldest, &mut stored) {
            Ok(reservation) => reservation,
            Err(error) => {
                self.sessions.insert(oldest, stored);
                return Err(error);
            }
        };
        let captured = self.capture_hibernated(oldest.clone(), stored, reservation);
        let (generation, host_allocation, last_used, mut reference_lease) = match captured {
            Ok(captured) => captured,
            Err(error) => {
                self.restore_failed_hibernation_reference(&oldest, &error)?;
                return Err(error);
            }
        };
        self.store_hibernated(
            oldest,
            generation,
            host_allocation,
            metadata_bytes,
            last_used,
            &mut reference_lease,
        )?;
        Ok(())
    }

    fn store_hibernated(
        &mut self,
        session_id: String,
        generation: HibernatedSession,
        host_allocation: MemoryAllocation,
        metadata_bytes: u64,
        last_used: u64,
        reference_lease: &mut Option<SessionReferenceLease>,
    ) -> Result<(), RuntimeError> {
        if let Err(error) = self.restore_hibernation_reference(reference_lease) {
            self.hibernated.insert(
                session_id,
                StoredHibernation {
                    generation,
                    host_allocation,
                    metadata_bytes,
                    reference_lease: reference_lease.take(),
                    last_used,
                },
            );
            return Err(error);
        }
        self.hibernated.insert(
            session_id,
            StoredHibernation {
                generation,
                host_allocation,
                metadata_bytes,
                reference_lease: None,
                last_used,
            },
        );
        self.metrics.session_hibernated();
        Ok(())
    }

    fn prepare_hibernation(
        &self,
        session_id: &str,
        stored: &mut StoredSession<B>,
    ) -> Result<(MemoryReservation, u64), RuntimeError> {
        let result = self.hibernation_reservation(&stored.generation)?;
        if stored.reference_lease.is_none() {
            stored.reference_lease = self.lease_hibernation_reference(session_id)?;
        }
        Ok(result)
    }

    fn restore_failed_hibernation_reference(
        &mut self,
        session_id: &str,
        error: &RuntimeError,
    ) -> Result<(), RuntimeError> {
        if error.session_failure_effect() == Some(SessionFailureEffect::Quarantine) {
            return Ok(());
        }
        let context = self.memory.host.allocation_context();
        if let Some(stored) = self.sessions.get_mut(session_id) {
            restore_hibernation_reference_with_context(
                &mut stored.reference_lease,
                &context,
                &sync_directory,
            )?;
        }
        Ok(())
    }

    fn hibernation_reservation(
        &self,
        generation: &GenerationSession<B>,
    ) -> Result<(MemoryReservation, u64), RuntimeError> {
        let (bytes, metadata_bytes) = hibernation_host_bytes(&self.runtime, generation)?;
        self.runtime.check_hibernation_staging(generation, bytes)?;
        let reservation = self.memory.reserve_host(bytes)?;
        Ok((reservation, metadata_bytes))
    }

    fn lease_hibernation_reference(
        &self,
        session_id: &str,
    ) -> Result<Option<SessionReferenceLease>, RuntimeError> {
        let Some(store) = self.session_store.as_ref() else {
            return Ok(None);
        };
        store.lease_reference(session_id).map_err(|error| {
            session_persistence_error(
                SessionFailureEffect::Unchanged,
                "lease persisted session reference",
                error,
            )
        })
    }

    fn capture_hibernated(
        &mut self,
        oldest: String,
        mut stored: StoredSession<B>,
        reservation: MemoryReservation,
    ) -> Result<
        (
            HibernatedSession,
            MemoryAllocation,
            u64,
            Option<SessionReferenceLease>,
        ),
        RuntimeError,
    > {
        let generation = match self.runtime.hibernate_session(&mut stored.generation) {
            Ok(generation) => generation,
            Err(error) => {
                drop(reservation);
                if error.session_failure_effect() != Some(SessionFailureEffect::Quarantine) {
                    self.sessions.insert(oldest, stored);
                    return Err(error);
                }
                let reference_lease = stored.reference_lease.take();
                self.discard_leased_session(&oldest, reference_lease)
                    .map_err(|persistence_error| {
                        RuntimeError::Backend(BackendError::operation(
                            "quarantine persisted session",
                            persistence_error,
                        ))
                    })?;
                self.runtime.discard_session(&mut stored.generation)?;
                return Err(error);
            }
        };
        let host_allocation = reservation
            .commit()
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))?;
        let reference_lease = stored.reference_lease.take();
        Ok((
            generation,
            host_allocation,
            stored.last_used,
            reference_lease,
        ))
    }

    pub(super) fn discard_idle_session(&mut self, session_id: &str) -> Result<bool, RuntimeError> {
        #[cfg(target_os = "macos")]
        {
            // A host copy uses the same unified pool on macOS, so replay needs a persisted checkpoint.
            let persisted = self.has_persisted_session(session_id).map_err(|error| {
                RuntimeError::SessionFailure {
                    effect: SessionFailureEffect::Unchanged,
                    source: Box::new(RuntimeError::Backend(BackendError::operation(
                        "inspect persisted session before retirement",
                        error,
                    ))),
                }
            })?;
            if !persisted {
                return Ok(false);
            }
            if self.sessions.contains_key(session_id) {
                self.retire_resident_session(session_id).map_err(|error| {
                    RuntimeError::Backend(BackendError::operation(
                        "retire idle session graph",
                        error,
                    ))
                })?;
            }
            Ok(self.sessions.remove(session_id).is_some())
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = session_id;
            Ok(false)
        }
    }
}

fn hibernation_host_bytes<B: Backend>(
    runtime: &Runtime<B>,
    source: &GenerationSession<B>,
) -> Result<(u64, u64), RuntimeError> {
    let payload_bytes = runtime.hibernation_bytes(source)?;
    let metadata_bytes = runtime.hibernation_metadata_bytes(source)?;
    let total_bytes = payload_bytes
        .checked_add(metadata_bytes)
        .ok_or(RuntimeError::SizeOverflow)?;
    Ok((total_bytes, metadata_bytes))
}

pub(super) fn session_persistence_error(
    effect: SessionFailureEffect,
    operation: &'static str,
    error: io::Error,
) -> RuntimeError {
    RuntimeError::SessionFailure {
        effect,
        source: Box::new(RuntimeError::Backend(BackendError::operation(
            operation, error,
        ))),
    }
}

fn session_reference_lease_error(error: io::Error) -> Box<dyn Error> {
    if error
        .get_ref()
        .is_some_and(|source| source.is::<SessionRecoveryCapacity>())
    {
        return Box::new(SessionRecoveryCapacity);
    }
    if io_session_capacity_error(&error) {
        return Box::new(SessionMemoryCapacity);
    }
    Box::new(session_persistence_error(
        SessionFailureEffect::Unchanged,
        "lease persisted session reference",
        error,
    ))
}

pub(super) fn unchanged_runtime_error(error: RuntimeError) -> RuntimeError {
    RuntimeError::SessionFailure {
        effect: SessionFailureEffect::Unchanged,
        source: Box::new(error),
    }
}

fn restore_hibernation_reference_with_context<F>(
    reference_lease: &mut Option<SessionReferenceLease>,
    context: &AllocationContext,
    sync: &F,
) -> Result<(), RuntimeError>
where
    F: Fn(&Path) -> io::Result<()>,
{
    let Some(lease) = reference_lease.as_mut() else {
        return Ok(());
    };
    let result = {
        let mut scope = lease.allocation_scope(context);
        scope.restore_with_sync(sync)
    };
    result.map_err(|error| {
        session_persistence_error(
            SessionFailureEffect::Unchanged,
            "restore persisted session reference",
            error,
        )
    })?;
    reference_lease.take();
    Ok(())
}

#[cfg(test)]
pub(super) fn restore_hibernation_reference(
    reference_lease: &mut Option<SessionReferenceLease>,
) -> Result<(), RuntimeError> {
    restore_hibernation_reference_with_context(
        reference_lease,
        &AllocationContext::default(),
        &sync_directory,
    )
}

#[cfg(test)]
pub(super) fn restore_loaded_reference(
    reference_lease: &mut Option<SessionReferenceLease>,
) -> Result<(), Box<dyn Error>> {
    restore_loaded_reference_with_context(reference_lease, AllocationContext::default())
}

fn restore_loaded_reference_with_context(
    reference_lease: &mut Option<SessionReferenceLease>,
    context: AllocationContext,
) -> Result<(), Box<dyn Error>> {
    if let Some(lease) = reference_lease.as_mut() {
        let result = {
            let mut scope = lease.allocation_scope(&context);
            scope.restore()
        };
        result.map_err(|error| {
            session_persistence_error(
                SessionFailureEffect::Unchanged,
                "restore persisted session reference",
                error,
            )
        })?;
    }
    reference_lease.take();
    Ok(())
}

fn restore_reference_after_load_error<B: Backend>(
    server: &Server<B>,
    session_id: &str,
    reference_lease: &mut Option<SessionReferenceLease>,
    error: Box<dyn Error>,
) -> Box<dyn Error> {
    if let Err(persistence_error) = server.restore_loaded_reference(reference_lease) {
        if let Err(retain_error) = server.retain_reference_recovery(session_id, reference_lease) {
            return retain_error;
        }
        return persistence_error;
    }
    error
}

pub(super) fn budget_error(error: &RuntimeError) -> Option<&MemoryError> {
    match error {
        RuntimeError::Backend(BackendError::Memory(error @ MemoryError::BudgetExceeded { .. }))
        | RuntimeError::HybridState(leone::HybridStateError::Backend(BackendError::Memory(
            error @ MemoryError::BudgetExceeded { .. },
        ))) => Some(error),
        _ => None,
    }
}

pub(super) fn release_hibernation(stored: StoredHibernation) {
    debug_assert_eq!(
        stored
            .generation
            .external_payload_bytes()
            .checked_add(stored.metadata_bytes),
        Some(stored.host_allocation.bytes())
    );
    drop(stored);
}

pub(super) fn discard_response_session<B: Backend>(server: &mut Server<B>, session_id: &str) {
    if let Err(error) = server.discard_session(session_id) {
        eprintln!("response session cleanup failed for {session_id}: {error}");
    }
}

pub(super) fn preserves_session_on_failure(error: &(dyn Error + 'static)) -> bool {
    error
        .downcast_ref::<RuntimeError>()
        .and_then(RuntimeError::session_failure_effect)
        == Some(SessionFailureEffect::Unchanged)
}
