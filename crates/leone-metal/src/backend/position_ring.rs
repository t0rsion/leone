//! Retains immutable position uploads until their consuming submissions complete.
use super::*;

const SLOTS: usize = 8;
pub(super) const BYTES: usize = SLOTS * RESEARCH_BATCH_SIZE * size_of::<u32>();

pub(super) struct PositionRing {
    buffers: Vec<MetalBuffer>,
    state: SlotState,
}

#[derive(Default)]
struct SlotState {
    current: Option<usize>,
    next: usize,
    values: [u32; RESEARCH_BATCH_SIZE],
    rows: usize,
}

impl SlotState {
    fn select(&self, positions: &[u32]) -> (usize, bool) {
        if let Some(current) = self.current {
            if positions == &self.values[..self.rows] {
                return (current, false);
            }
        }
        (self.next, true)
    }

    fn uploaded(&mut self, slot: usize, positions: &[u32]) {
        self.values[..positions.len()].copy_from_slice(positions);
        self.rows = positions.len();
        self.current = Some(slot);
        self.next = (slot + 1) % SLOTS;
    }
}

impl PositionRing {
    pub(super) fn new(backend: &mut MetalBackend) -> Result<Self, BackendError> {
        let layout = BufferLayout::u32(RESEARCH_BATCH_SIZE)?;
        Ok(Self {
            buffers: backend.allocate_precharged(&[layout; SLOTS], MemoryClass::BackendScratch)?,
            state: SlotState::default(),
        })
    }

    pub(super) fn stage(&mut self, positions: &[usize]) -> Result<MetalBuffer, BackendError> {
        let values = position_words(positions)?;
        let values = &values[..positions.len()];
        let (slot, upload) = self.state.select(values);
        let buffer = &self.buffers[slot];
        if upload {
            let mut bytes = [0; RESEARCH_BATCH_SIZE * size_of::<u32>()];
            for (word, value) in bytes.chunks_exact_mut(4).zip(values) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            // The bridge retains each slot's last command buffer, including uses
            // of a cached list. Recycling waits only for that submission.
            buffer
                .handle
                .write_tracked(&bytes)
                .map_err(|error| BackendError::operation("stage Metal row positions", error))?;
            self.state.uploaded(slot, values);
        }
        Ok(buffer.shared_handle())
    }
}

fn position_words(positions: &[usize]) -> Result<[u32; RESEARCH_BATCH_SIZE], BackendError> {
    if positions.len() > RESEARCH_BATCH_SIZE {
        return Err(BackendError::SizeMismatch {
            name: "Metal position ring rows",
            expected: RESEARCH_BATCH_SIZE,
            actual: positions.len(),
        });
    }
    let mut values = [0; RESEARCH_BATCH_SIZE];
    for (word, &position) in values.iter_mut().zip(positions) {
        *word = as_u32("head norm position", position)?;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_positions_reuse_the_slot_across_calls() {
        let mut state = SlotState::default();
        let positions = [7, 7, 1, 19, 3];
        assert_eq!(state.select(&positions), (0, true));
        state.uploaded(0, &positions);
        for _ in 0..32 {
            assert_eq!(state.select(&positions), (0, false));
        }
        assert_eq!(state.select(&positions[..4]), (1, true));
        assert_eq!(state.select(&[7, 1, 7, 19, 3]), (1, true));
    }

    #[test]
    fn wrap_selects_old_slots_without_publishing_an_unfinished_upload() {
        let mut state = SlotState::default();
        for call in 0..SLOTS * 3 {
            let positions = [call as u32];
            let slot = call % SLOTS;
            assert_eq!(state.select(&positions), (slot, true));
            assert_eq!(state.select(&positions), (slot, true));
            state.uploaded(slot, &positions);
            assert_eq!(state.select(&positions), (slot, false));
        }
    }

    #[test]
    fn position_words_check_capacity_and_u32_conversion() {
        let positions = [3, 3, 99, 0, 18, 4, 1024, u32::MAX as usize];
        assert_eq!(
            position_words(&positions).unwrap(),
            positions.map(|p| p as u32)
        );
        assert!(position_words(&[0; RESEARCH_BATCH_SIZE + 1]).is_err());
        if usize::BITS > u32::BITS {
            assert!(position_words(&[usize::MAX]).is_err());
        }
    }
}
