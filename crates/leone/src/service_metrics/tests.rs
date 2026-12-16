use super::history::linear_quantile;
use super::*;

fn config() -> MetricsConfig {
    MetricsConfig {
        max_in_flight_requests: 2,
        max_request_history: 2,
        max_latency_samples: 3,
        max_observation_history: 2,
        max_outcome_kinds: 4,
        max_identifier_bytes: 32,
        max_reason_bytes: 32,
        max_memory_classes: 4,
    }
}

#[test]
fn linear_quantile_uses_interpolation() {
    assert_eq!(linear_quantile(&[1.0, 2.0, 4.0, 8.0], 0.5), Some(3.0));
    assert_eq!(linear_quantile(&[], 0.95), None);
}

#[test]
fn metrics_keep_outcomes_and_missing_values_explicit() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.request_started("done", 10).unwrap();
    metrics.token_observed("done", 20).unwrap();
    metrics.token_observed("done", 30).unwrap();
    metrics
        .request_finished("done", Some(40), "completed")
        .unwrap();
    metrics.request_started("cancelled", 50).unwrap();
    metrics
        .request_finished("cancelled", None, "cancelled")
        .unwrap();
    metrics.outcome_observed("rejected").unwrap();
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.outcomes["completed"], 1);
    assert_eq!(snapshot.outcomes["cancelled"], 1);
    assert_eq!(snapshot.outcomes["rejected"], 1);
    assert_eq!(
        snapshot
            .requests
            .values()
            .nth(1)
            .expect("request retained")
            .ttft_ns
            .status(),
        MeasurementStatus::Unavailable
    );
    assert_eq!(
        snapshot
            .requests
            .values()
            .nth(1)
            .expect("request retained")
            .completion_latency_ns
            .status(),
        MeasurementStatus::Unavailable
    );
    assert_eq!(snapshot.ttft.p95_ns.value(), Some(&10.0));
}

#[test]
fn bounded_history_reports_evictions() {
    let mut history = BoundedHistory::new(2).unwrap();
    history.push(1).unwrap();
    history.push(2).unwrap();
    assert!(history.push(3).unwrap());
    assert_eq!(history.dropped_count(), 1);
    assert_eq!(history.values().copied().collect::<Vec<_>>(), vec![2, 3]);
}

#[test]
fn physical_and_scheduler_bytes_are_separate() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .physical_bytes_observed(1, BTreeMap::from([(String::from("kv_cache"), 64)]))
        .unwrap();
    metrics
        .scheduler_reservation_observed(1, Some(String::from("r")), 128)
        .unwrap();
    let snapshot = metrics.snapshot();
    assert_eq!(
        snapshot
            .physical_bytes
            .values()
            .next()
            .expect("sample retained")
            .bytes_by_class["kv_cache"],
        64
    );
    assert_eq!(
        snapshot
            .scheduler_reservations
            .values()
            .next()
            .expect("sample retained")
            .reserved_bytes,
        128
    );
}

#[test]
fn reversed_token_timestamp_is_rejected() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.request_started("r", 10).unwrap();
    metrics.token_observed("r", 20).unwrap();
    assert!(matches!(
        metrics.token_observed("r", 19),
        Err(MetricsError::TimestampReversed { .. })
    ));
}

#[test]
fn token_batch_records_count_and_ttft_without_itl_boundaries() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.request_started("r", 10).unwrap();
    metrics.token_batch_observed("r", 20, 4).unwrap();
    metrics.token_batch_observed("r", 30, 2).unwrap();
    metrics
        .request_finished("r", Some(40), "completed")
        .unwrap();
    let snapshot = metrics.snapshot();
    let request = snapshot.requests.values().next().expect("request retained");
    assert_eq!(request.token_count, 6);
    assert_eq!(
        snapshot.ttft.samples.values().copied().collect::<Vec<_>>(),
        vec![10]
    );
    assert!(snapshot.inter_token_latency.samples.is_empty());
}

#[test]
fn cancellation_without_request_time_is_explicitly_unavailable() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .cancellation_unavailable("r", "disconnect_not_timestamped")
        .unwrap();
    let snapshot = metrics.snapshot();
    let sample = snapshot
        .cancellation
        .values()
        .next()
        .expect("cancellation retained");
    assert_eq!(sample.latency_ns.status(), MeasurementStatus::Unavailable);
}

#[test]
fn config_rejects_unbounded_map_and_text_limits() {
    let mut oversized = config();
    oversized.max_outcome_kinds = usize::MAX;
    assert!(matches!(
        ServiceMetrics::new(oversized),
        Err(MetricsError::CapacityTooLarge { .. })
    ));
    let mut oversized_text = config();
    oversized_text.max_reason_bytes = usize::MAX;
    assert!(matches!(
        ServiceMetrics::new(oversized_text),
        Err(MetricsError::CapacityTooLarge { .. })
    ));
}

#[test]
fn completion_before_last_token_is_rejected_without_removing_request() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.request_started("r", 10).unwrap();
    metrics.token_observed("r", 100).unwrap();
    assert!(matches!(
        metrics.request_finished("r", Some(20), "completed"),
        Err(MetricsError::TimestampReversed { .. })
    ));
    assert_eq!(metrics.active_request_count(), 1);
}

#[test]
fn observation_series_reject_decreasing_timestamps() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .physical_bytes_observed(100, BTreeMap::new())
        .unwrap();
    assert!(matches!(
        metrics.physical_bytes_observed(99, BTreeMap::new()),
        Err(MetricsError::ObservationTimestampReversed { .. })
    ));
}

#[test]
fn bounded_history_preflights_counter_before_eviction() {
    let mut history = BoundedHistory::new(1).unwrap();
    history.push(7).unwrap();
    history.dropped_count = u64::MAX;
    assert!(matches!(
        history.push(8),
        Err(MetricsError::CounterOverflow)
    ));
    assert_eq!(history.values().copied().collect::<Vec<_>>(), vec![7]);
}

#[test]
fn huge_history_capacity_returns_an_error() {
    assert!(BoundedHistory::<u8>::new(usize::MAX).is_err());
}

#[test]
fn invalid_measurement_shape_is_rejected() {
    let invalid = r#"{"value":7,"status":"unavailable","reason":null}"#;
    assert!(serde_json::from_str::<Measurement<u64>>(invalid).is_err());
}

#[test]
fn latency_samples_and_peaks_survive_history_eviction() {
    let mut metrics = ServiceMetrics::new(MetricsConfig {
        max_in_flight_requests: 2,
        max_request_history: 2,
        max_latency_samples: 1,
        max_observation_history: 1,
        max_outcome_kinds: 4,
        max_identifier_bytes: 32,
        max_reason_bytes: 32,
        max_memory_classes: 4,
    })
    .unwrap();
    metrics.request_started("a", 0).unwrap();
    metrics.token_observed("a", 10).unwrap();
    metrics
        .request_finished("a", Some(10), "completed")
        .unwrap();
    metrics.request_started("b", 20).unwrap();
    metrics.token_observed("b", 30).unwrap();
    metrics
        .request_finished("b", Some(30), "completed")
        .unwrap();
    metrics
        .physical_bytes_observed(1, BTreeMap::from([(String::from("kv"), 10)]))
        .unwrap();
    metrics
        .physical_bytes_observed(2, BTreeMap::from([(String::from("kv"), 20)]))
        .unwrap();
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.ttft.sample_count, 2);
    assert_eq!(
        snapshot.ttft.samples.values().copied().collect::<Vec<_>>(),
        vec![10]
    );
    assert_eq!(snapshot.physical_bytes_peak_by_class["kv"], 20);
}

#[test]
fn memory_peak_timestamp_stays_with_latest_peak_update() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .process_memory_observed(10, Some(100), Some(200))
        .unwrap();
    metrics
        .process_memory_observed(20, Some(50), Some(150))
        .unwrap();
    metrics
        .system_memory_observed(10, Some(300), Some(400))
        .unwrap();
    metrics
        .system_memory_observed(20, Some(250), Some(350))
        .unwrap();
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.process_memory_peak.at_ns, 10);
    assert_eq!(snapshot.system_memory_peak.at_ns, 10);
}

#[test]
fn memory_peak_keeps_one_observed_sample() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .process_memory_observed(10, Some(100), Some(200))
        .unwrap();
    metrics
        .process_memory_observed(20, Some(50), Some(300))
        .unwrap();
    metrics
        .system_memory_observed(30, Some(200), Some(800))
        .unwrap();
    metrics
        .system_memory_observed(40, Some(100), Some(900))
        .unwrap();
    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.process_memory_peak.at_ns, 10);
    assert_eq!(
        snapshot.process_memory_peak.resident_bytes.value(),
        Some(&100)
    );
    assert_eq!(
        snapshot.process_memory_peak.virtual_bytes.value(),
        Some(&200)
    );
    assert_eq!(snapshot.system_memory_peak.at_ns, 30);
    assert_eq!(snapshot.system_memory_peak.used_bytes.value(), Some(&200));
    assert_eq!(
        snapshot.system_memory_peak.available_bytes.value(),
        Some(&800)
    );
}

#[test]
fn process_peak_never_compares_resident_bytes_with_virtual_bytes() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .process_memory_observed(10, None, Some(1_000))
        .unwrap();
    metrics
        .process_memory_observed(20, Some(100), Some(2_000))
        .unwrap();
    let peak = metrics.snapshot().process_memory_peak;
    assert_eq!(peak.at_ns, 20);
    assert_eq!(peak.resident_bytes.value(), Some(&100));
    assert_eq!(peak.virtual_bytes.value(), Some(&2_000));

    metrics
        .process_memory_observed(30, None, Some(3_000))
        .unwrap();
    metrics.process_memory_observed(40, None, None).unwrap();
    assert_eq!(metrics.snapshot().process_memory_peak, peak);
}

#[test]
fn process_peak_uses_virtual_bytes_only_without_resident_observations() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.process_memory_observed(10, None, None).unwrap();
    metrics
        .process_memory_observed(20, None, Some(200))
        .unwrap();
    metrics
        .process_memory_observed(30, None, Some(100))
        .unwrap();
    let peak = metrics.snapshot().process_memory_peak;
    assert_eq!(peak.at_ns, 20);
    assert_eq!(peak.resident_bytes.status(), MeasurementStatus::Unavailable);
    assert_eq!(peak.virtual_bytes.value(), Some(&200));
}

#[test]
fn system_peak_prefers_used_bytes_over_available_only_observations() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics
        .system_memory_observed(10, None, Some(1_000))
        .unwrap();
    metrics
        .system_memory_observed(20, Some(100), Some(2_000))
        .unwrap();
    let peak = metrics.snapshot().system_memory_peak;
    assert_eq!(peak.at_ns, 20);
    assert_eq!(peak.used_bytes.value(), Some(&100));
    assert_eq!(peak.available_bytes.value(), Some(&2_000));

    metrics.system_memory_observed(30, None, Some(1)).unwrap();
    metrics.system_memory_observed(40, None, None).unwrap();
    assert_eq!(metrics.snapshot().system_memory_peak, peak);
}

#[test]
fn system_peak_selects_least_available_bytes_when_used_is_unavailable() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.system_memory_observed(10, None, None).unwrap();
    metrics.system_memory_observed(20, None, Some(200)).unwrap();
    metrics.system_memory_observed(30, None, Some(100)).unwrap();
    metrics.system_memory_observed(40, None, Some(300)).unwrap();
    let peak = metrics.snapshot().system_memory_peak;
    assert_eq!(peak.at_ns, 30);
    assert_eq!(peak.used_bytes.status(), MeasurementStatus::Unavailable);
    assert_eq!(peak.available_bytes.value(), Some(&100));
}

#[test]
fn serialized_latency_history_reproduces_sample_count_and_values() {
    let mut metrics = ServiceMetrics::new(config()).unwrap();
    metrics.request_started("r", 0).unwrap();
    metrics.token_observed("r", 10).unwrap();
    metrics.token_observed("r", 20).unwrap();
    let value = serde_json::to_value(metrics.snapshot()).unwrap();
    let history = &value["ttft"]["samples"];
    assert_eq!(history["sample_count"], 1);
    assert_eq!(history["values"], serde_json::json!([10]));
    assert_eq!(value["quantile_definition"], QUANTILE_DEFINITION);
    assert_eq!(value["clock_domain"], CLOCK_DOMAIN);
}
