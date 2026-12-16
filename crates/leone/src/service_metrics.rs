//! Collects bounded, backend-neutral service measurements.
//!
//! Callers supply timestamps from one process-monotonic clock domain. The
//! snapshot names that domain so a receipt cannot mix client and engine clocks.

use std::collections::{BTreeMap, VecDeque};

use serde::{ser::SerializeStruct, Deserialize, Serialize, Serializer};
use thiserror::Error;

use crate::backend::measurement::DEFAULT_REASON_BYTES;
pub use crate::backend::measurement::{Measurement, MeasurementStatus};

mod history;
pub use history::{BoundedHistory, LatencySummary};

/// Identifies the schema written by [`ServiceMetrics::snapshot`].
pub const SERVICE_METRICS_SCHEMA_VERSION: u32 = 1;
const DEFAULT_HISTORY_CAPACITY: usize = 1024;
const DEFAULT_LATENCY_CAPACITY: usize = 4096;
const DEFAULT_OUTCOME_KINDS: usize = 64;
const DEFAULT_IDENTIFIER_BYTES: usize = 256;
const DEFAULT_MEMORY_CLASSES: usize = 32;
const MAX_ACTIVE_REQUESTS: usize = 65_536;
const MAX_OUTCOME_KINDS: usize = 4_096;
const MAX_TEXT_BYTES: usize = 4_096;
const MAX_MEMORY_CLASSES: usize = 256;
const MAX_TOTAL_HISTORY_ENTRIES: usize = 1_000_000;
const QUANTILE_DEFINITION: &str =
    "linear interpolation between adjacent sorted observations at h=(n-1)p";
const CLOCK_DOMAIN: &str = "caller_monotonic_ns";
const SCHEDULER_RESERVATION_DEFINITION: &str =
    "reserved_bytes is the total scheduler reservation at each sample";

/// Reports an invalid bounded collector operation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MetricsError {
    #[error("{field} must be nonzero")]
    ZeroCapacity { field: &'static str },
    #[error("request {0} is already active")]
    DuplicateRequest(String),
    #[error("request {0} is not active")]
    UnknownRequest(String),
    #[error("request {request_id} timestamp {at_ns} precedes {previous_ns}")]
    TimestampReversed {
        request_id: String,
        at_ns: u64,
        previous_ns: u64,
    },
    #[error("active request capacity is full")]
    RequestCapacity,
    #[error("{field} is longer than {max_bytes} bytes")]
    FieldTooLong {
        field: &'static str,
        max_bytes: usize,
    },
    #[error("{field} has too many entries")]
    EntryCapacity { field: &'static str },
    #[error("{field} timestamp {at_ns} precedes {previous_ns}")]
    ObservationTimestampReversed {
        field: &'static str,
        at_ns: u64,
        previous_ns: u64,
    },
    #[error("{field} could not reserve bounded history capacity")]
    AllocationFailed { field: &'static str },
    #[error("metrics counter overflowed")]
    CounterOverflow,
    #[error("{field} exceeds the maximum bound of {max}")]
    CapacityTooLarge { field: &'static str, max: usize },
    #[error("token batch count must be nonzero")]
    EmptyTokenBatch,
}

/// Sets the bounds for retained request and sample history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricsConfig {
    pub max_in_flight_requests: usize,
    pub max_request_history: usize,
    pub max_latency_samples: usize,
    pub max_observation_history: usize,
    pub max_outcome_kinds: usize,
    pub max_identifier_bytes: usize,
    pub max_reason_bytes: usize,
    pub max_memory_classes: usize,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            max_in_flight_requests: DEFAULT_HISTORY_CAPACITY,
            max_request_history: DEFAULT_HISTORY_CAPACITY,
            max_latency_samples: DEFAULT_LATENCY_CAPACITY,
            max_observation_history: DEFAULT_HISTORY_CAPACITY,
            max_outcome_kinds: DEFAULT_OUTCOME_KINDS,
            max_identifier_bytes: DEFAULT_IDENTIFIER_BYTES,
            max_reason_bytes: DEFAULT_REASON_BYTES,
            max_memory_classes: DEFAULT_MEMORY_CLASSES,
        }
    }
}

impl MetricsConfig {
    fn validate(self) -> Result<Self, MetricsError> {
        let fields = [
            (self.max_in_flight_requests, "max_in_flight_requests"),
            (self.max_request_history, "max_request_history"),
            (self.max_latency_samples, "max_latency_samples"),
            (self.max_observation_history, "max_observation_history"),
            (self.max_outcome_kinds, "max_outcome_kinds"),
            (self.max_identifier_bytes, "max_identifier_bytes"),
            (self.max_reason_bytes, "max_reason_bytes"),
            (self.max_memory_classes, "max_memory_classes"),
        ];
        if let Some((_, field)) = fields.into_iter().find(|(value, _)| *value == 0) {
            return Err(MetricsError::ZeroCapacity { field });
        }
        validate_capacity(
            self.max_in_flight_requests,
            MAX_ACTIVE_REQUESTS,
            "max_in_flight_requests",
        )?;
        validate_capacity(
            self.max_outcome_kinds,
            MAX_OUTCOME_KINDS,
            "max_outcome_kinds",
        )?;
        validate_capacity(
            self.max_identifier_bytes,
            MAX_TEXT_BYTES,
            "max_identifier_bytes",
        )?;
        validate_capacity(self.max_reason_bytes, MAX_TEXT_BYTES, "max_reason_bytes")?;
        validate_capacity(
            self.max_memory_classes,
            MAX_MEMORY_CLASSES,
            "max_memory_classes",
        )?;
        validate_total_history(self)?;
        Ok(self)
    }
}

fn validate_capacity(value: usize, max: usize, field: &'static str) -> Result<(), MetricsError> {
    if value > max {
        return Err(MetricsError::CapacityTooLarge { field, max });
    }
    Ok(())
}

fn validate_total_history(config: MetricsConfig) -> Result<(), MetricsError> {
    let total = config
        .max_request_history
        .checked_add(config.max_latency_samples.saturating_mul(3))
        .and_then(|value| value.checked_add(config.max_observation_history.saturating_mul(6)))
        .ok_or(MetricsError::AllocationFailed {
            field: "total history capacity",
        })?;
    if total > MAX_TOTAL_HISTORY_ENTRIES {
        return Err(MetricsError::AllocationFailed {
            field: "total history capacity",
        });
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct ActiveRequest {
    started_ns: u64,
    first_token_ns: Option<u64>,
    last_token_ns: Option<u64>,
    token_count: u64,
}

/// Stores one completed request outcome and its request-level timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestMetric {
    pub request_id: String,
    pub outcome: String,
    pub token_count: u64,
    pub ttft_ns: Measurement<u64>,
    pub completion_latency_ns: Measurement<u64>,
}

/// Stores one physical allocation snapshot by backend-neutral class name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalBytesSample {
    pub at_ns: u64,
    pub bytes_by_class: BTreeMap<String, u64>,
}

/// Stores one scheduler reservation snapshot separately from physical bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchedulerReservationSample {
    pub at_ns: u64,
    pub request_id: Option<String>,
    pub reserved_bytes: u64,
}

/// Stores process memory fields with explicit unavailable values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessMemorySample {
    pub at_ns: u64,
    pub resident_bytes: Measurement<u64>,
    pub virtual_bytes: Measurement<u64>,
}

/// Stores system memory fields with explicit unavailable values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemMemorySample {
    pub at_ns: u64,
    pub used_bytes: Measurement<u64>,
    pub available_bytes: Measurement<u64>,
}

/// Stores cancellation and slow-client observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestControlSample {
    pub request_id: String,
    pub latency_ns: Measurement<u64>,
    pub reason: String,
}

/// A bounded service metrics snapshot suitable for a structured receipt.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ServiceMetricsSnapshot {
    pub schema_version: u32,
    pub request_count: u64,
    pub active_request_count: u64,
    pub active_request_capacity: u64,
    pub outcomes: BTreeMap<String, u64>,
    pub requests: BoundedHistory<RequestMetric>,
    pub ttft: LatencySummary,
    pub inter_token_latency: LatencySummary,
    pub fork_latency: LatencySummary,
    pub cancellation: BoundedHistory<RequestControlSample>,
    pub slow_client: BoundedHistory<RequestControlSample>,
    pub physical_bytes: BoundedHistory<PhysicalBytesSample>,
    pub scheduler_reservations: BoundedHistory<SchedulerReservationSample>,
    pub process_memory: BoundedHistory<ProcessMemorySample>,
    pub system_memory: BoundedHistory<SystemMemorySample>,
    pub physical_bytes_peak_by_class: BTreeMap<String, u64>,
    pub scheduler_reservation_peak_bytes: Measurement<u64>,
    /// The sample with the most resident bytes, or most virtual bytes if no resident value was observed.
    pub process_memory_peak: ProcessMemorySample,
    /// The sample with the most used bytes, or least available bytes if no used value was observed.
    pub system_memory_peak: SystemMemorySample,
    pub quantile_definition: &'static str,
    pub clock_domain: &'static str,
    pub scheduler_reservation_definition: &'static str,
}

/// Collects bounded service metrics without depending on a transport backend.
#[derive(Debug)]
pub struct ServiceMetrics {
    max_in_flight_requests: usize,
    max_outcome_kinds: usize,
    max_identifier_bytes: usize,
    max_reason_bytes: usize,
    max_memory_classes: usize,
    active: BTreeMap<String, ActiveRequest>,
    request_count: u64,
    outcomes: BTreeMap<String, u64>,
    requests: BoundedHistory<RequestMetric>,
    ttft: BoundedHistory<u64>,
    inter_token_latency: BoundedHistory<u64>,
    fork_latency: BoundedHistory<u64>,
    cancellation: BoundedHistory<RequestControlSample>,
    slow_client: BoundedHistory<RequestControlSample>,
    physical_bytes: BoundedHistory<PhysicalBytesSample>,
    scheduler_reservations: BoundedHistory<SchedulerReservationSample>,
    process_memory: BoundedHistory<ProcessMemorySample>,
    system_memory: BoundedHistory<SystemMemorySample>,
    last_physical_bytes_ns: Option<u64>,
    last_scheduler_reservation_ns: Option<u64>,
    last_process_memory_ns: Option<u64>,
    last_system_memory_ns: Option<u64>,
    physical_bytes_peak_by_class: BTreeMap<String, u64>,
    scheduler_reservation_peak_bytes: Option<u64>,
    process_memory_peak: ProcessMemorySample,
    system_memory_peak: SystemMemorySample,
}

type MetricsHistories = (
    BoundedHistory<RequestMetric>,
    BoundedHistory<u64>,
    BoundedHistory<u64>,
    BoundedHistory<u64>,
    BoundedHistory<RequestControlSample>,
    BoundedHistory<RequestControlSample>,
    BoundedHistory<PhysicalBytesSample>,
    BoundedHistory<SchedulerReservationSample>,
    BoundedHistory<ProcessMemorySample>,
    BoundedHistory<SystemMemorySample>,
);
type LatencyHistories = (
    BoundedHistory<u64>,
    BoundedHistory<u64>,
    BoundedHistory<u64>,
);
type ObservationHistories = (
    BoundedHistory<RequestControlSample>,
    BoundedHistory<RequestControlSample>,
    BoundedHistory<PhysicalBytesSample>,
    BoundedHistory<SchedulerReservationSample>,
    BoundedHistory<ProcessMemorySample>,
    BoundedHistory<SystemMemorySample>,
);

impl ServiceMetrics {
    /// Creates a collector with fixed bounds for active requests and history.
    pub fn new(config: MetricsConfig) -> Result<Self, MetricsError> {
        let config = config.validate()?;
        let (
            requests,
            ttft,
            inter_token_latency,
            fork_latency,
            cancellation,
            slow_client,
            physical_bytes,
            scheduler_reservations,
            process_memory,
            system_memory,
        ) = histories(config)?;
        Ok(Self {
            max_in_flight_requests: config.max_in_flight_requests,
            max_outcome_kinds: config.max_outcome_kinds,
            max_identifier_bytes: config.max_identifier_bytes,
            max_reason_bytes: config.max_reason_bytes,
            max_memory_classes: config.max_memory_classes,
            active: BTreeMap::new(),
            request_count: 0,
            outcomes: BTreeMap::new(),
            requests,
            ttft,
            inter_token_latency,
            fork_latency,
            cancellation,
            slow_client,
            physical_bytes,
            scheduler_reservations,
            process_memory,
            system_memory,
            last_physical_bytes_ns: None,
            last_scheduler_reservation_ns: None,
            last_process_memory_ns: None,
            last_system_memory_ns: None,
            physical_bytes_peak_by_class: BTreeMap::new(),
            scheduler_reservation_peak_bytes: None,
            process_memory_peak: empty_process_memory(),
            system_memory_peak: empty_system_memory(),
        })
    }

    /// Starts timing for one request while enforcing the active bound.
    pub fn request_started(
        &mut self,
        request_id: impl Into<String>,
        at_ns: u64,
    ) -> Result<(), MetricsError> {
        let request_id = request_id.into();
        validate_text(&request_id, self.max_identifier_bytes, "request_id")?;
        if self.active.contains_key(&request_id) {
            return Err(MetricsError::DuplicateRequest(request_id));
        }
        if self.active.len() >= self.max_in_flight_requests {
            return Err(MetricsError::RequestCapacity);
        }
        self.active.insert(
            request_id,
            ActiveRequest {
                started_ns: at_ns,
                first_token_ns: None,
                last_token_ns: None,
                token_count: 0,
            },
        );
        Ok(())
    }

    /// Records an outcome that has no request timing, such as admission rejection.
    pub fn outcome_observed(&mut self, outcome: impl Into<String>) -> Result<(), MetricsError> {
        let outcome = outcome.into();
        self.preflight_outcome(&outcome)?;
        let next_request_count = self
            .request_count
            .checked_add(1)
            .ok_or(MetricsError::CounterOverflow)?;
        let count = self.outcomes.entry(outcome).or_default();
        *count = count.checked_add(1).ok_or(MetricsError::CounterOverflow)?;
        self.request_count = next_request_count;
        Ok(())
    }

    /// Returns the number of requests with active timing state.
    pub fn active_request_count(&self) -> usize {
        self.active.len()
    }

    /// Records one observed token boundary and updates TTFT and ITL samples.
    pub fn token_observed(&mut self, request_id: &str, at_ns: u64) -> Result<(), MetricsError> {
        validate_text(request_id, self.max_identifier_bytes, "request_id")?;
        let state = active_request(&self.active, request_id)?;
        let (was_first, interval) = token_delta(request_id, state, at_ns)?;
        record_latency_sample(
            was_first,
            interval,
            &mut self.ttft,
            &mut self.inter_token_latency,
        )?;
        let state = self
            .active
            .get_mut(request_id)
            .ok_or_else(|| MetricsError::UnknownRequest(request_id.to_owned()))?;
        commit_token_delta(state, at_ns);
        Ok(())
    }

    /// Records a token batch without inventing boundaries between its tokens.
    pub fn token_batch_observed(
        &mut self,
        request_id: &str,
        at_ns: u64,
        token_count: u64,
    ) -> Result<(), MetricsError> {
        if token_count == 0 {
            return Err(MetricsError::EmptyTokenBatch);
        }
        validate_text(request_id, self.max_identifier_bytes, "request_id")?;
        let state = active_request(&self.active, request_id)?;
        let (first, ttft_ns, next_count) =
            token_batch_delta(request_id, state, at_ns, token_count)?;
        if first {
            self.ttft.can_push()?;
        }
        let state = self
            .active
            .get_mut(request_id)
            .ok_or_else(|| MetricsError::UnknownRequest(request_id.to_owned()))?;
        commit_token_batch(state, at_ns, next_count, first);
        if first {
            self.ttft.push_validated(ttft_ns);
        }
        Ok(())
    }

    /// Completes one request and records its outcome and request-level metrics.
    pub fn request_finished(
        &mut self,
        request_id: &str,
        completed_at_ns: Option<u64>,
        outcome: impl Into<String>,
    ) -> Result<(), MetricsError> {
        validate_text(request_id, self.max_identifier_bytes, "request_id")?;
        let state = active_request(&self.active, request_id)?;
        let state_copy = state.clone();
        let outcome = outcome.into();
        self.preflight_outcome(&outcome)?;
        let completion_latency_ns = completion_latency(request_id, state, completed_at_ns)?;
        self.requests.can_push()?;
        let ttft_ns = request_ttft(&state_copy);
        self.commit_outcome(outcome.clone());
        self.requests.push_validated(RequestMetric {
            request_id: request_id.to_owned(),
            outcome,
            token_count: state_copy.token_count,
            ttft_ns,
            completion_latency_ns,
        });
        self.active.remove(request_id);
        Ok(())
    }

    /// Records one measured device or host session fork latency.
    pub fn fork_observed(&mut self, latency_ns: u64) -> Result<(), MetricsError> {
        self.fork_latency.can_push()?;
        self.fork_latency.push_validated(latency_ns);
        Ok(())
    }

    /// Records cancellation latency. Missing completion timing stays explicit.
    pub fn cancellation_observed(
        &mut self,
        request_id: impl Into<String>,
        requested_at_ns: u64,
        completed_at_ns: Option<u64>,
        reason: impl Into<String>,
    ) -> Result<(), MetricsError> {
        let request_id = request_id.into();
        let reason = reason.into();
        validate_text(&request_id, self.max_identifier_bytes, "request_id")?;
        validate_text(&reason, self.max_reason_bytes, "reason")?;
        let latency_ns = match completed_at_ns {
            Some(at_ns) if at_ns >= requested_at_ns => {
                Measurement::observed(at_ns - requested_at_ns)
            }
            Some(at_ns) => {
                return Err(MetricsError::TimestampReversed {
                    request_id,
                    at_ns,
                    previous_ns: requested_at_ns,
                });
            }
            None => Measurement::unavailable("cancellation_completion_unavailable"),
        };
        self.cancellation.can_push()?;
        self.cancellation.push_validated(RequestControlSample {
            request_id,
            latency_ns,
            reason,
        });
        Ok(())
    }

    /// Records cancellation when the request timestamp is unavailable.
    pub fn cancellation_unavailable(
        &mut self,
        request_id: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<(), MetricsError> {
        let request_id = request_id.into();
        let reason = reason.into();
        validate_text(&request_id, self.max_identifier_bytes, "request_id")?;
        validate_text(&reason, self.max_reason_bytes, "reason")?;
        self.cancellation.can_push()?;
        self.cancellation.push_validated(RequestControlSample {
            request_id,
            latency_ns: Measurement::unavailable("cancellation_request_time_unavailable"),
            reason,
        });
        Ok(())
    }

    /// Records a slow-client observation. Missing drain timing stays explicit.
    pub fn slow_client_observed(
        &mut self,
        request_id: impl Into<String>,
        blocked_ns: Option<u64>,
        reason: impl Into<String>,
    ) -> Result<(), MetricsError> {
        let request_id = request_id.into();
        let reason = reason.into();
        validate_text(&request_id, self.max_identifier_bytes, "request_id")?;
        validate_text(&reason, self.max_reason_bytes, "reason")?;
        self.slow_client.can_push()?;
        self.slow_client.push_validated(RequestControlSample {
            request_id,
            latency_ns: blocked_ns
                .map(Measurement::observed)
                .unwrap_or_else(|| Measurement::unavailable("slow_client_timing_unavailable")),
            reason,
        });
        Ok(())
    }

    /// Records backend-neutral physical bytes by allocation class.
    pub fn physical_bytes_observed(
        &mut self,
        at_ns: u64,
        bytes_by_class: BTreeMap<String, u64>,
    ) -> Result<(), MetricsError> {
        self.validate_observation_timestamp("physical_bytes", at_ns, self.last_physical_bytes_ns)?;
        self.validate_memory_classes(&bytes_by_class)?;
        self.physical_bytes.can_push()?;
        for (class, bytes) in &bytes_by_class {
            let peak = self
                .physical_bytes_peak_by_class
                .entry(class.clone())
                .or_insert(0);
            *peak = (*peak).max(*bytes);
        }
        self.physical_bytes.push_validated(PhysicalBytesSample {
            at_ns,
            bytes_by_class,
        });
        self.last_physical_bytes_ns = Some(at_ns);
        Ok(())
    }

    /// Records scheduler reservation bytes independently of physical bytes.
    pub fn scheduler_reservation_observed(
        &mut self,
        at_ns: u64,
        request_id: Option<String>,
        reserved_bytes: u64,
    ) -> Result<(), MetricsError> {
        self.validate_observation_timestamp(
            "scheduler_reservation",
            at_ns,
            self.last_scheduler_reservation_ns,
        )?;
        if let Some(request_id) = request_id.as_deref() {
            validate_text(request_id, self.max_identifier_bytes, "request_id")?;
        }
        self.scheduler_reservations.can_push()?;
        self.scheduler_reservation_peak_bytes = Some(
            self.scheduler_reservation_peak_bytes
                .unwrap_or(0)
                .max(reserved_bytes),
        );
        self.scheduler_reservations
            .push_validated(SchedulerReservationSample {
                at_ns,
                request_id,
                reserved_bytes,
            });
        self.last_scheduler_reservation_ns = Some(at_ns);
        Ok(())
    }

    /// Records process memory. `None` means the source did not report a field.
    pub fn process_memory_observed(
        &mut self,
        at_ns: u64,
        resident_bytes: Option<u64>,
        virtual_bytes: Option<u64>,
    ) -> Result<(), MetricsError> {
        self.validate_observation_timestamp("process_memory", at_ns, self.last_process_memory_ns)?;
        self.process_memory.can_push()?;
        let sample = ProcessMemorySample {
            at_ns,
            resident_bytes: optional_measurement(resident_bytes, "process_resident_unavailable"),
            virtual_bytes: optional_measurement(virtual_bytes, "process_virtual_unavailable"),
        };
        self.process_memory_peak = peak_process_memory(&self.process_memory_peak, &sample);
        self.process_memory
            .push_validated(ProcessMemorySample { ..sample });
        self.last_process_memory_ns = Some(at_ns);
        Ok(())
    }

    /// Records system memory. `None` means the source did not report a field.
    pub fn system_memory_observed(
        &mut self,
        at_ns: u64,
        used_bytes: Option<u64>,
        available_bytes: Option<u64>,
    ) -> Result<(), MetricsError> {
        self.validate_observation_timestamp("system_memory", at_ns, self.last_system_memory_ns)?;
        self.system_memory.can_push()?;
        let sample = SystemMemorySample {
            at_ns,
            used_bytes: optional_measurement(used_bytes, "system_used_unavailable"),
            available_bytes: optional_measurement(available_bytes, "system_available_unavailable"),
        };
        self.system_memory_peak = peak_system_memory(&self.system_memory_peak, &sample);
        self.system_memory
            .push_validated(SystemMemorySample { ..sample });
        self.last_system_memory_ns = Some(at_ns);
        Ok(())
    }

    /// Builds a bounded structured snapshot and reports retained-history loss.
    pub fn snapshot(&self) -> ServiceMetricsSnapshot {
        ServiceMetricsSnapshot {
            schema_version: SERVICE_METRICS_SCHEMA_VERSION,
            request_count: self.request_count,
            active_request_count: self.active.len() as u64,
            active_request_capacity: self.max_in_flight_requests as u64,
            outcomes: self.outcomes.clone(),
            requests: self.requests.clone(),
            ttft: LatencySummary::from_history(&self.ttft),
            inter_token_latency: LatencySummary::from_history(&self.inter_token_latency),
            fork_latency: LatencySummary::from_history(&self.fork_latency),
            cancellation: self.cancellation.clone(),
            slow_client: self.slow_client.clone(),
            physical_bytes: self.physical_bytes.clone(),
            scheduler_reservations: self.scheduler_reservations.clone(),
            process_memory: self.process_memory.clone(),
            system_memory: self.system_memory.clone(),
            physical_bytes_peak_by_class: self.physical_bytes_peak_by_class.clone(),
            scheduler_reservation_peak_bytes: self
                .scheduler_reservation_peak_bytes
                .map(Measurement::observed)
                .unwrap_or_else(|| Measurement::unavailable("scheduler_reservation_unavailable")),
            process_memory_peak: self.process_memory_peak.clone(),
            system_memory_peak: self.system_memory_peak.clone(),
            quantile_definition: QUANTILE_DEFINITION,
            clock_domain: CLOCK_DOMAIN,
            scheduler_reservation_definition: SCHEDULER_RESERVATION_DEFINITION,
        }
    }

    fn preflight_outcome(&self, outcome: &str) -> Result<(), MetricsError> {
        validate_text(outcome, self.max_reason_bytes, "outcome")?;
        self.request_count
            .checked_add(1)
            .ok_or(MetricsError::CounterOverflow)?;
        match self.outcomes.get(outcome) {
            Some(count) => {
                count.checked_add(1).ok_or(MetricsError::CounterOverflow)?;
            }
            None if self.outcomes.len() >= self.max_outcome_kinds => {
                return Err(MetricsError::EntryCapacity { field: "outcomes" });
            }
            None => {}
        }
        Ok(())
    }

    fn commit_outcome(&mut self, outcome: String) {
        let count = self.outcomes.entry(outcome).or_default();
        *count += 1;
        self.request_count += 1;
    }

    fn validate_memory_classes(&self, values: &BTreeMap<String, u64>) -> Result<(), MetricsError> {
        if values.len() > self.max_memory_classes {
            return Err(MetricsError::EntryCapacity {
                field: "physical_bytes_by_class",
            });
        }
        let new_classes = values
            .keys()
            .filter(|class| !self.physical_bytes_peak_by_class.contains_key(*class))
            .count();
        if self.physical_bytes_peak_by_class.len() + new_classes > self.max_memory_classes {
            return Err(MetricsError::EntryCapacity {
                field: "physical_bytes_peak_by_class",
            });
        }
        for class in values.keys() {
            validate_text(class, self.max_reason_bytes, "memory_class")?;
        }
        Ok(())
    }

    fn validate_observation_timestamp(
        &self,
        field: &'static str,
        at_ns: u64,
        previous_ns: Option<u64>,
    ) -> Result<(), MetricsError> {
        if let Some(previous_ns) = previous_ns {
            if at_ns < previous_ns {
                return Err(MetricsError::ObservationTimestampReversed {
                    field,
                    at_ns,
                    previous_ns,
                });
            }
        }
        Ok(())
    }
}

fn optional_measurement(value: Option<u64>, reason: &'static str) -> Measurement<u64> {
    value
        .map(Measurement::observed)
        .unwrap_or_else(|| Measurement::unavailable(reason))
}

fn validate_text(value: &str, max_bytes: usize, field: &'static str) -> Result<(), MetricsError> {
    if value.len() > max_bytes {
        return Err(MetricsError::FieldTooLong { field, max_bytes });
    }
    Ok(())
}

fn history<T>(capacity: usize) -> Result<BoundedHistory<T>, MetricsError> {
    BoundedHistory::new(capacity)
}

fn active_request<'a>(
    active: &'a BTreeMap<String, ActiveRequest>,
    request_id: &str,
) -> Result<&'a ActiveRequest, MetricsError> {
    active
        .get(request_id)
        .ok_or_else(|| MetricsError::UnknownRequest(request_id.to_owned()))
}

fn histories(config: MetricsConfig) -> Result<MetricsHistories, MetricsError> {
    let requests = history(config.max_request_history)?;
    let (ttft, inter_token_latency, fork_latency) = latency_histories(config)?;
    let (
        cancellation,
        slow_client,
        physical_bytes,
        scheduler_reservations,
        process_memory,
        system_memory,
    ) = observation_histories(config)?;
    Ok((
        requests,
        ttft,
        inter_token_latency,
        fork_latency,
        cancellation,
        slow_client,
        physical_bytes,
        scheduler_reservations,
        process_memory,
        system_memory,
    ))
}

fn latency_histories(config: MetricsConfig) -> Result<LatencyHistories, MetricsError> {
    Ok((
        history(config.max_latency_samples)?,
        history(config.max_latency_samples)?,
        history(config.max_latency_samples)?,
    ))
}

fn observation_histories(config: MetricsConfig) -> Result<ObservationHistories, MetricsError> {
    Ok((
        history(config.max_observation_history)?,
        history(config.max_observation_history)?,
        history(config.max_observation_history)?,
        history(config.max_observation_history)?,
        history(config.max_observation_history)?,
        history(config.max_observation_history)?,
    ))
}

fn empty_process_memory() -> ProcessMemorySample {
    ProcessMemorySample {
        at_ns: 0,
        resident_bytes: Measurement::unavailable("process_resident_unavailable"),
        virtual_bytes: Measurement::unavailable("process_virtual_unavailable"),
    }
}

fn empty_system_memory() -> SystemMemorySample {
    SystemMemorySample {
        at_ns: 0,
        used_bytes: Measurement::unavailable("system_used_unavailable"),
        available_bytes: Measurement::unavailable("system_available_unavailable"),
    }
}

fn token_delta(
    request_id: &str,
    state: &ActiveRequest,
    at_ns: u64,
) -> Result<(bool, u64), MetricsError> {
    let was_first = state.last_token_ns.is_none();
    let previous_ns = state.last_token_ns.unwrap_or(state.started_ns);
    if at_ns < previous_ns {
        return Err(MetricsError::TimestampReversed {
            request_id: request_id.to_owned(),
            at_ns,
            previous_ns,
        });
    }
    state
        .token_count
        .checked_add(1)
        .ok_or(MetricsError::CounterOverflow)?;
    Ok((was_first, at_ns - previous_ns))
}

fn token_batch_delta(
    request_id: &str,
    state: &ActiveRequest,
    at_ns: u64,
    token_count: u64,
) -> Result<(bool, u64, u64), MetricsError> {
    let previous_ns = state.last_token_ns.unwrap_or(state.started_ns);
    if at_ns < previous_ns {
        return Err(MetricsError::TimestampReversed {
            request_id: request_id.to_owned(),
            at_ns,
            previous_ns,
        });
    }
    let next_count = state
        .token_count
        .checked_add(token_count)
        .ok_or(MetricsError::CounterOverflow)?;
    Ok((
        state.last_token_ns.is_none(),
        at_ns - state.started_ns,
        next_count,
    ))
}

fn record_latency_sample(
    first: bool,
    interval: u64,
    ttft: &mut BoundedHistory<u64>,
    inter_token_latency: &mut BoundedHistory<u64>,
) -> Result<(), MetricsError> {
    let history = if first { ttft } else { inter_token_latency };
    history.can_push()?;
    history.push_validated(interval);
    Ok(())
}

fn commit_token_delta(state: &mut ActiveRequest, at_ns: u64) {
    if state.last_token_ns.is_none() {
        state.first_token_ns = Some(at_ns);
    }
    state.last_token_ns = Some(at_ns);
    state.token_count += 1;
}

fn commit_token_batch(state: &mut ActiveRequest, at_ns: u64, next_count: u64, first: bool) {
    if first {
        state.first_token_ns = Some(at_ns);
    }
    state.last_token_ns = Some(at_ns);
    state.token_count = next_count;
}

fn completion_latency(
    request_id: &str,
    state: &ActiveRequest,
    completed_at_ns: Option<u64>,
) -> Result<Measurement<u64>, MetricsError> {
    let minimum_ns = state.last_token_ns.unwrap_or(state.started_ns);
    match completed_at_ns {
        Some(at_ns) if at_ns >= minimum_ns => Ok(Measurement::observed(at_ns - state.started_ns)),
        Some(at_ns) => Err(MetricsError::TimestampReversed {
            request_id: request_id.to_owned(),
            at_ns,
            previous_ns: minimum_ns,
        }),
        None => Ok(Measurement::unavailable("completion_timestamp_unavailable")),
    }
}

fn request_ttft(state: &ActiveRequest) -> Measurement<u64> {
    state
        .first_token_ns
        .map(|at_ns| Measurement::observed(at_ns - state.started_ns))
        .unwrap_or_else(|| Measurement::unavailable("no_token_observed"))
}

fn peak_process_memory(
    current: &ProcessMemorySample,
    candidate: &ProcessMemorySample,
) -> ProcessMemorySample {
    let replace = match (
        current.resident_bytes.value(),
        candidate.resident_bytes.value(),
    ) {
        (None, None) => candidate.virtual_bytes.value() > current.virtual_bytes.value(),
        (current, candidate) => candidate > current,
    };
    if replace {
        candidate.clone()
    } else {
        current.clone()
    }
}

fn peak_system_memory(
    current: &SystemMemorySample,
    candidate: &SystemMemorySample,
) -> SystemMemorySample {
    let replace = match (current.used_bytes.value(), candidate.used_bytes.value()) {
        (None, None) => match (
            current.available_bytes.value(),
            candidate.available_bytes.value(),
        ) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(current), Some(candidate)) => candidate < current,
        },
        (current, candidate) => candidate > current,
    };
    if replace {
        candidate.clone()
    } else {
        current.clone()
    }
}

#[cfg(test)]
mod tests;
