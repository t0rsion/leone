/// Selects one batched decode attention path in a GPU backend.
///
/// Each backend sets its own row limit per path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionBatchPath {
    /// Runs span decode attention once per row.
    PerRow,
    /// Runs the native batch kernel with one group per row over a canonical
    /// tile table.
    FixedTilePerRow,
    /// Shares common prefix tile reads without the canonical tile reduction
    /// order.
    SharedReadUnconstrained,
    /// Shares common prefix tile reads with the canonical tile reduction order.
    SharedReadFixedReduction,
}

impl AttentionBatchPath {
    /// Returns the path identifier used by research manifests.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PerRow => "per_row",
            Self::FixedTilePerRow => "fixed_tile_per_row",
            Self::SharedReadUnconstrained => "shared_read_unconstrained",
            Self::SharedReadFixedReduction => "shared_read_fixed_reduction",
        }
    }

    /// Returns true for every path except `PerRow`.
    pub const fn uses_native_kernel(self) -> bool {
        !matches!(self, Self::PerRow)
    }

    /// Returns true for the two shared-read paths.
    pub const fn uses_shared_reads(self) -> bool {
        matches!(
            self,
            Self::SharedReadUnconstrained | Self::SharedReadFixedReduction
        )
    }

    /// Returns true for `FixedTilePerRow` and `SharedReadFixedReduction`.
    pub const fn fixed_reduction(self) -> bool {
        matches!(self, Self::FixedTilePerRow | Self::SharedReadFixedReduction)
    }
}

/// Counts batched decode dispatches and row groups for one GPU backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AttentionBatchStats {
    /// Number of batch attention calls.
    pub dispatches: usize,
    /// Number of rows submitted to those calls.
    pub rows: usize,
    /// Number of row groups launched by the selected path. `PerRow` launches
    /// none.
    pub groups: usize,
    /// Number of row groups containing more than one row.
    pub multi_row_groups: usize,
}

impl AttentionBatchStats {
    /// Adds one dispatch with its row and group counts. Every field saturates.
    pub fn record_dispatch(&mut self, rows: usize, groups: usize, multi_row_groups: usize) {
        self.dispatches = self.dispatches.saturating_add(1);
        self.rows = self.rows.saturating_add(rows);
        self.groups = self.groups.saturating_add(groups);
        self.multi_row_groups = self.multi_row_groups.saturating_add(multi_row_groups);
    }
}
