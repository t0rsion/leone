use super::*;

fn nz(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).expect("test value is nonzero")
}

fn host(available_bytes: u64) -> HostMemoryObservation {
    HostMemoryObservation::Available {
        total_bytes: available_bytes.max(1),
        available_bytes,
        source: HostMemorySource::LinuxMeminfo,
        semantics: HostMemorySemantics::KernelAvailableEstimate,
    }
}

fn discrete_inputs(
    backend: BackendCapacityObservation,
    backend_owned_bytes: u64,
    host_owned_bytes: u64,
) -> ServiceMemoryInputs {
    ServiceMemoryInputs {
        topology: MemoryTopology::Discrete,
        backend,
        host: host(200),
        backend_owned_bytes,
        host_owned_bytes,
    }
}

#[test]
fn requests_are_finite_and_parse_auto() {
    assert_eq!(BudgetRequest::parse("auto"), Ok(BudgetRequest::Auto));
    assert_eq!(BudgetRequest::parse("32"), Ok(BudgetRequest::Bytes(nz(32))));
    assert_eq!(BudgetRequest::parse("0"), Err(BudgetRequestError::Zero));
    assert_eq!(
        BudgetRequest::parse("none"),
        Err(BudgetRequestError::InvalidNumber)
    );
}

#[test]
fn four_fifths_handles_large_values_without_multiplication_overflow() {
    let value = u64::MAX - 1;
    let expected = (value / AUTO_HEADROOM_DENOMINATOR) * AUTO_HEADROOM_NUMERATOR
        + (value % AUTO_HEADROOM_DENOMINATOR) * AUTO_HEADROOM_NUMERATOR / AUTO_HEADROOM_DENOMINATOR;
    assert_eq!(four_fifths(value, "test"), Ok(expected));
}

#[test]
fn unavailable_backend_requires_an_explicit_finite_limit() {
    let inputs = discrete_inputs(
        BackendCapacityObservation::Unavailable {
            reason: ObservationUnavailable::SourceUnavailable,
        },
        0,
        0,
    );
    let error = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap_err();
    assert_eq!(
        error,
        MemoryPolicyError::MissingObservation {
            pool: "backend",
            reason: ObservationUnavailable::SourceUnavailable,
        }
    );
    let args = ServiceBudgetArgs {
        memory: BudgetRequest::Bytes(nz(64)),
        ..ServiceBudgetArgs::default()
    };
    let policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(policy.pools().combined_bytes(), nz(64));
}

#[test]
fn unavailable_host_requires_an_explicit_host_limit() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Discrete,
        backend: BackendCapacityObservation::Discrete {
            total_bytes: 200,
            available_bytes: 100,
        },
        host: HostMemoryObservation::Unavailable {
            reason: ObservationUnavailable::UnsupportedPlatform,
        },
        backend_owned_bytes: 0,
        host_owned_bytes: 0,
    };
    let policy = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap_err();
    assert_eq!(
        policy,
        MemoryPolicyError::MissingObservation {
            pool: "host",
            reason: ObservationUnavailable::UnsupportedPlatform,
        }
    );
    let args = ServiceBudgetArgs {
        host: BudgetRequest::Bytes(nz(32)),
        ..ServiceBudgetArgs::default()
    };
    let policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(policy.pools().host_bytes(), nz(32));
}

#[test]
fn explicit_backend_override_is_checked_against_observed_capacity() {
    let inputs = discrete_inputs(
        BackendCapacityObservation::Discrete {
            total_bytes: 1_000,
            available_bytes: 100,
        },
        10,
        20,
    );
    let args = ServiceBudgetArgs {
        memory: BudgetRequest::Bytes(nz(50)),
        ..ServiceBudgetArgs::default()
    };
    let policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(policy.pools().combined_bytes(), nz(50));
}

#[test]
fn observed_total_caps_auto_and_explicit_limits() {
    let inputs = discrete_inputs(
        BackendCapacityObservation::Discrete {
            total_bytes: 100,
            available_bytes: 60,
        },
        80,
        0,
    );
    let policy = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap();
    assert_eq!(policy.pools().combined_bytes(), nz(100));
    let args = ServiceBudgetArgs {
        memory: BudgetRequest::Bytes(nz(120)),
        ..ServiceBudgetArgs::default()
    };
    assert_eq!(
        resolve_policy(args, inputs),
        Err(MemoryPolicyError::ExplicitExceedsObserved {
            field: "backend",
            requested: 120,
            maximum: 100,
        })
    );
}

#[test]
fn shared_policy_caps_host_limit_and_allows_guidance_override() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Unified,
        backend: BackendCapacityObservation::Recommended {
            working_set_bytes: 500,
            current_allocated_bytes: 10,
            unified_memory: true,
        },
        host: host(1_000),
        backend_owned_bytes: 20,
        host_owned_bytes: 30,
    };
    let auto = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap();
    assert_eq!(
        auto.pools(),
        ServiceMemoryPools::Shared {
            combined_bytes: nz(400),
            host_bytes: nz(400),
        }
    );
    let args = ServiceBudgetArgs {
        memory: BudgetRequest::Bytes(nz(700)),
        ..ServiceBudgetArgs::default()
    };
    let override_policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(override_policy.pools().combined_bytes(), nz(700));
    assert_eq!(override_policy.pools().host_bytes(), nz(700));
}

#[test]
fn shared_policy_builds_one_parent_for_host_and_backend_children() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Unified,
        backend: BackendCapacityObservation::Recommended {
            working_set_bytes: 500,
            current_allocated_bytes: 10,
            unified_memory: true,
        },
        host: host(1_000),
        backend_owned_bytes: 20,
        host_owned_bytes: 30,
    };
    let policy = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap();
    let root = MemoryTrackerRoot::new(policy.shared_budget().unwrap());
    let host = HostMemoryLedger::child(policy.host_budget(), root.clone());
    let device = MemoryTracker::child(
        MemoryBudget::Bytes(policy.pools().combined_bytes()),
        root.clone(),
    );
    let host_allocation = host.allocate(200).unwrap();
    let device_allocation = device.allocate(MemoryClass::ModelWeight, 200).unwrap();
    assert!(matches!(
        host.reserve(1),
        Err(MemoryError::BudgetExceeded { budget: 400, .. })
    ));
    drop(device_allocation);
    drop(host_allocation);
    assert_eq!(root.owned_bytes(), 0);
}

#[test]
fn working_set_guidance_is_advisory_for_explicit_limits() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Unified,
        backend: BackendCapacityObservation::Recommended {
            working_set_bytes: 50,
            current_allocated_bytes: 80,
            unified_memory: true,
        },
        host: host(1_000),
        backend_owned_bytes: 10,
        host_owned_bytes: 20,
    };
    let args = ServiceBudgetArgs {
        memory: BudgetRequest::Bytes(nz(100)),
        ..ServiceBudgetArgs::default()
    };
    let policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(policy.pools().combined_bytes(), nz(100));
}

#[test]
fn automatic_guidance_below_owned_bytes_is_rejected() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Unified,
        backend: BackendCapacityObservation::Recommended {
            working_set_bytes: 50,
            current_allocated_bytes: 80,
            unified_memory: true,
        },
        host: host(1_000),
        backend_owned_bytes: 50,
        host_owned_bytes: 20,
    };
    assert_eq!(
        resolve_policy(ServiceBudgetArgs::default(), inputs),
        Err(MemoryPolicyError::ResolvedBelowOwned {
            field: "backend",
            limit: 40,
            owned: 70,
        })
    );
}

#[test]
fn cpu_combined_limit_is_independent_of_host_subquota() {
    let inputs = ServiceMemoryInputs {
        topology: MemoryTopology::Cpu,
        backend: BackendCapacityObservation::Cpu,
        host: HostMemoryObservation::Available {
            total_bytes: 1_000,
            available_bytes: 900,
            source: HostMemorySource::LinuxMeminfo,
            semantics: HostMemorySemantics::KernelAvailableEstimate,
        },
        backend_owned_bytes: 100,
        host_owned_bytes: 20,
    };
    let args = ServiceBudgetArgs {
        host: BudgetRequest::Bytes(nz(30)),
        ..ServiceBudgetArgs::default()
    };
    let policy = resolve_policy(args, inputs).unwrap();
    assert_eq!(policy.pools().combined_bytes(), nz(840));
    assert_eq!(policy.pools().host_bytes(), nz(30));
}

#[test]
fn policy_rejects_checked_baseline_overflow() {
    let inputs = discrete_inputs(
        BackendCapacityObservation::Discrete {
            total_bytes: u64::MAX,
            available_bytes: 1,
        },
        u64::MAX,
        0,
    );
    let error = resolve_policy(ServiceBudgetArgs::default(), inputs).unwrap_err();
    assert_eq!(error, MemoryPolicyError::Overflow { field: "backend" });
}

#[test]
fn kv_reservation_cannot_enlarge_physical_capacity() {
    let error = resolve_kv_reservation(
        BudgetRequest::Bytes(nz(50)),
        payload(4, 0),
        10,
        2,
        100,
        60,
        30,
    )
    .unwrap_err();
    assert_eq!(
        error,
        MemoryPolicyError::KvReservationExceedsLimit {
            requested: 50,
            limit: 10,
        }
    );
}

#[test]
fn kv_reservation_includes_each_sessions_state_metadata_and_workspace() {
    let session = SessionPayload {
        metadata_bytes: 7,
        copies: 2,
        request_workspace_bytes: 30,
        ..payload(4, 12)
    };
    let reservation =
        resolve_kv_reservation(BudgetRequest::Auto, session, 10, 2, 1_000, 0, 0).unwrap();
    let copy = 12 + 7 + leone::session_position_bytes().unwrap();
    assert_eq!(reservation.get(), (4 * 10 + 2 * copy + 30) * 2);
}

fn payload(kv_bytes_per_token: u64, state_bytes: u64) -> SessionPayload {
    SessionPayload {
        kv_bytes_per_token,
        state_bytes,
        kv_page_tokens: 1,
        copies: 1,
        ..SessionPayload::default()
    }
}

#[test]
fn session_state_reservation_overflow_is_typed() {
    assert_eq!(
        resolve_kv_reservation(
            BudgetRequest::Auto,
            payload(4, u64::MAX),
            10,
            2,
            u64::MAX,
            0,
            0
        ),
        Err(MemoryPolicyError::Overflow {
            field: "session state reservation"
        })
    );
}

#[test]
fn kv_reservation_overflow_is_typed() {
    assert_eq!(
        resolve_kv_reservation(
            BudgetRequest::Auto,
            payload(u64::MAX, 0),
            2,
            1,
            u64::MAX,
            0,
            0
        ),
        Err(MemoryPolicyError::Overflow {
            field: "KV reservation",
        })
    );
}

#[test]
fn host_copy_denial_rolls_back_pending_bytes() {
    let ledger = HostMemoryLedger::new(nz(64));
    let source = ledger.allocate(40).unwrap();
    let destination = ledger.reserve(24).unwrap();
    assert!(matches!(
        ledger.reserve(1),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    drop(destination);
    assert_eq!(ledger.snapshot().reserved_bytes, 0);
    assert_eq!(ledger.snapshot().live_bytes, 40);
    let retry = ledger.allocate(24).unwrap();
    assert_eq!(ledger.snapshot().live_bytes, 64);
    drop(retry);
    drop(source);
    assert_eq!(ledger.snapshot().live_bytes, 0);
}

#[test]
fn host_limit_change_rejects_owned_bytes_atomically() {
    let ledger = HostMemoryLedger::new(nz(64));
    let allocation = ledger.allocate(32).unwrap();
    assert_eq!(
        ledger.set_limit(nz(16)),
        Err(MemoryError::BudgetBelowOwned {
            budget: 16,
            owned: 32,
            reserved: 0,
        })
    );
    assert_eq!(ledger.snapshot().budget, MemoryBudget::Bytes(nz(64)));
    drop(allocation);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_meminfo_parser_never_uses_mapped_bytes() {
    let observation = parse_linux_meminfo(
        "MemTotal:       100 kB\nMemAvailable:    40 kB\nMapped:          99 kB\n",
    );
    assert_eq!(
        observation,
        HostMemoryObservation::Available {
            total_bytes: 102_400,
            available_bytes: 40_960,
            source: HostMemorySource::LinuxMeminfo,
            semantics: HostMemorySemantics::KernelAvailableEstimate,
        }
    );
}

#[cfg(target_os = "macos")]
#[test]
fn mac_vm_stat_parser_records_page_size_and_file_backed_estimate() {
    let contents = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 10.\nPages speculative: 3.\nFile-backed pages: 20.\n";
    assert_eq!(parse_vm_stat_page_size(contents), Some(4096));
    assert_eq!(parse_vm_stat(contents), Some((10, Some(20))));
}
