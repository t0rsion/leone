use super::*;

/// Retains the newest values while exposing every eviction in the snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundedHistory<T> {
    capacity: usize,
    values: VecDeque<T>,
    pub(super) dropped_count: u64,
    total_count: u64,
}

impl<T> BoundedHistory<T> {
    /// Creates an empty history with a fixed positive capacity.
    pub fn new(capacity: usize) -> Result<Self, MetricsError> {
        if capacity == 0 {
            return Err(MetricsError::ZeroCapacity {
                field: "history capacity",
            });
        }
        let mut values = VecDeque::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| MetricsError::AllocationFailed {
                field: "history capacity",
            })?;
        Ok(Self {
            capacity,
            values,
            dropped_count: 0,
            total_count: 0,
        })
    }

    /// Appends a value and reports whether the oldest value was evicted.
    pub fn push(&mut self, value: T) -> Result<bool, MetricsError> {
        self.can_push()?;
        Ok(self.push_validated(value))
    }

    pub(super) fn push_validated(&mut self, value: T) -> bool {
        let evicted = self.values.len() == self.capacity;
        if evicted {
            self.values.pop_front();
        }
        self.values.push_back(value);
        self.dropped_count += u64::from(evicted);
        self.total_count += 1;
        evicted
    }

    pub(super) fn can_push(&self) -> Result<(), MetricsError> {
        self.total_count
            .checked_add(1)
            .ok_or(MetricsError::CounterOverflow)?;
        if self.values.len() == self.capacity {
            self.dropped_count
                .checked_add(1)
                .ok_or(MetricsError::CounterOverflow)?;
        }
        Ok(())
    }

    /// Returns the fixed retention capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns retained values in timestamp or insertion order.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.values.iter()
    }

    /// Returns the number of retained values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns whether no values remain retained.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the number of values evicted since creation.
    pub fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    /// Returns the count of all accepted values, including evicted values.
    pub fn sample_count(&self) -> u64 {
        self.total_count
    }

    pub fn is_truncated(&self) -> bool {
        self.dropped_count != 0
    }
}

impl<T: Serialize> Serialize for BoundedHistory<T> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("BoundedHistory", 4)?;
        state.serialize_field(
            "capacity",
            &u64::try_from(self.capacity).map_err(serde::ser::Error::custom)?,
        )?;
        state.serialize_field("values", &self.values)?;
        state.serialize_field("dropped_count", &self.dropped_count)?;
        state.serialize_field("sample_count", &self.total_count)?;
        state.end()
    }
}

/// Returns the linear-interpolation quantile for retained observations.
pub(super) fn linear_quantile(values: &[f64], probability: f64) -> Option<f64> {
    if values.is_empty() || !(0.0..=1.0).contains(&probability) {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    if ordered.len() == 1 {
        return ordered.first().copied();
    }
    let position = (ordered.len() - 1) as f64 * probability;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(ordered.len() - 1);
    let fraction = position - lower as f64;
    Some(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)
}

/// Summarizes one bounded latency series.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LatencySummary {
    pub sample_count: u64,
    pub retained_sample_count: u64,
    pub dropped_sample_count: u64,
    pub p95_ns: Measurement<f64>,
    pub samples: BoundedHistory<u64>,
}

impl LatencySummary {
    pub(super) fn from_history(history: &BoundedHistory<u64>) -> Self {
        let p95_ns = if history.values.is_empty() {
            Measurement::unavailable("no_samples")
        } else if history.is_truncated() {
            Measurement::unavailable("latency_history_truncated")
        } else {
            let values: Vec<_> = history.values.iter().map(|value| *value as f64).collect();
            match linear_quantile(&values, 0.95) {
                Some(value) => Measurement::observed(value),
                None => Measurement::unavailable("quantile_unavailable"),
            }
        };
        Self {
            sample_count: history.total_count,
            retained_sample_count: history.values.len() as u64,
            dropped_sample_count: history.dropped_count,
            p95_ns,
            samples: history.clone(),
        }
    }
}
