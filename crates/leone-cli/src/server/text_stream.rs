#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChatStop {
    ToolHeader,
    // Count the marker and any trailing bytes in the terminal token.
    Sequence { hidden_bytes: usize },
}

fn find_stop_position(bytes: &[u8], sequences: &[Vec<u8>]) -> Option<usize> {
    sequences
        .iter()
        .filter_map(|sequence| {
            bytes
                .windows(sequence.len())
                .position(|window| window == sequence)
        })
        .min()
}

#[derive(Debug)]
pub(super) struct StopMatcher {
    sequences: Vec<Vec<u8>>,
    pending: Vec<u8>,
    reason: Option<ChatStop>,
}

impl StopMatcher {
    pub(super) fn new(sequences: Vec<Vec<u8>>) -> Self {
        Self {
            sequences,
            pending: Vec::new(),
            reason: None,
        }
    }

    pub(super) fn has_sequences(&self) -> bool {
        !self.sequences.is_empty()
    }

    pub(super) fn push(&mut self, bytes: &[u8]) -> Vec<u8> {
        if self.hit() {
            return Vec::new();
        }
        self.pending.extend_from_slice(bytes);
        if let Some(position) = find_stop_position(&self.pending, &self.sequences) {
            self.reason = Some(ChatStop::Sequence {
                hidden_bytes: self.pending.len() - position,
            });
            let safe = self.pending[..position].to_vec();
            self.pending.clear();
            return safe;
        }
        let hold = self
            .sequences
            .iter()
            .map(|sequence| suffix_prefix_length(&self.pending, sequence))
            .max()
            .unwrap_or(0);
        let safe_len = self.pending.len().saturating_sub(hold);
        self.pending.drain(..safe_len).collect()
    }

    pub(super) fn finish(&mut self) -> Vec<u8> {
        if self.hit() {
            self.pending.clear();
            Vec::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }

    pub(super) const fn hit(&self) -> bool {
        self.reason.is_some()
    }

    pub(super) const fn reason(&self) -> Option<ChatStop> {
        self.reason
    }

    pub(super) fn stop_at_header(&mut self) {
        self.reason = Some(ChatStop::ToolHeader);
    }
}

fn suffix_prefix_length(bytes: &[u8], sequence: &[u8]) -> usize {
    (1..sequence.len())
        .rev()
        .find(|length| bytes.ends_with(&sequence[..*length]))
        .unwrap_or(0)
}
