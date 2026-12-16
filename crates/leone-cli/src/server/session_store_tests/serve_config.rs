use super::*;

#[test]
fn serve_flags_preserve_repeated_origins_and_reject_unknown_flags() {
    let args = crate::cli_args::test_flags(
        "-m model --backend cpu --cors-origin https://one.test \
            --cors-origin https://two.test --allow-remote",
    );
    let parsed = parse(&args).unwrap();
    assert!(parsed.allow_remote);
    assert_eq!(
        parsed.cors_origins,
        ["https://one.test", "https://two.test"]
    );
    let error = parse(&["--eager-decode".to_owned()]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "serve argument is invalid: --eager-decode"
    );
}

#[test]
fn metal_choice_reads_unbounded_capacity_as_unavailable() {
    let observation =
        observe_backend_capacity(&mut CpuBackend::new(), BackendChoice::Metal).expect("observe");

    assert_eq!(
        observation,
        BackendCapacityObservation::Unavailable {
            reason: ObservationUnavailable::SourceUnavailable
        }
    );
}

#[test]
fn scheduler_uses_resolved_logical_kv_budget() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.memory.logical_kv_reservation = 1 << 20;
    let policy = server_scheduler_policy(&server, 8, 4).expect("scheduler policy");
    assert_eq!(policy.max_reserved_kv_bytes, 1 << 20);
}

#[test]
fn serve_batch_size_is_bounded_and_nonzero() {
    let defaults = parse(&["-m".to_owned(), "model.gguf".to_owned()]).expect("defaults");
    assert_eq!(defaults.batch_size, None);

    let explicit = parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--batch-size".to_owned(),
        "5".to_owned(),
    ])
    .expect("explicit batch size");
    assert_eq!(explicit.batch_size, Some(5));

    assert!(parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--batch-size".to_owned(),
        "0".to_owned(),
    ])
    .is_err());
}

#[test]
fn serve_batch_size_rejects_backend_overflow_before_dispatch() {
    let cuda_limit = NonZeroUsize::new(8).expect("8 is nonzero");
    assert!(validate_backend_batch_size(8, cuda_limit).is_ok());
    assert_eq!(
        resolve_backend_batch_size(Some(5), cuda_limit).expect("batch size 5 is accepted"),
        5
    );
    let error = resolve_backend_batch_size(Some(9), cuda_limit).expect_err("batch size overflow");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(error.to_string(), "batch size 9 exceeds backend maximum 8");
    let cpu_limit = NonZeroUsize::new(1).expect("1 is nonzero");
    assert!(validate_backend_batch_size(2, cpu_limit).is_err());
}

#[test]
fn serve_batch_size_is_resolved_after_model_load() {
    let root = test_server_root("serve-batch-size-order");
    let arguments = parse(&[
        "-m".to_owned(),
        root.join("missing.gguf").display().to_string(),
        "--backend".to_owned(),
        "cpu".to_owned(),
        "--batch-size".to_owned(),
        "2".to_owned(),
    ])
    .expect("serve arguments");
    let binding = test_serve_binding(&arguments);
    let error = match build_serve_setup(CpuBackend::new(), arguments, binding, test_server_memory())
    {
        Ok(_) => panic!("missing model must fail"),
        Err(error) => error,
    };
    assert!(matches!(
        error.downcast_ref::<RuntimeError>(),
        Some(RuntimeError::Model(_))
    ));
    remove_test_server_root(root);
}

#[test]
fn serve_batch_size_defaults_to_backend_capacity() {
    let cuda_limit = NonZeroUsize::new(8).expect("8 is nonzero");
    assert_eq!(
        resolve_backend_batch_size(None, cuda_limit).expect("cuda default"),
        8
    );
    let cpu_limit = NonZeroUsize::new(1).expect("1 is nonzero");
    assert_eq!(
        resolve_backend_batch_size(None, cpu_limit).expect("cpu default"),
        1
    );
    assert!(resolve_backend_batch_size(Some(8), cpu_limit).is_err());
    assert_eq!(
        resolve_backend_batch_size(Some(1), cpu_limit).expect("explicit cpu size"),
        1
    );
}

#[test]
fn serve_preserves_explicit_kv() {
    let defaults = parse(&["-m", "model.gguf"].map(str::to_owned)).expect("serve arguments");
    assert_eq!(defaults.kv_cache_dtype, None);

    let explicit = parse(&["-m", "model.gguf", "--kv", "f16"].map(str::to_owned))
        .expect("serve arguments with --kv");
    assert_eq!(explicit.kv_cache_dtype, Some(KvCacheDtype::F16));
}

#[test]
fn serve_prefill_chunk_override_is_positive() {
    let parsed = parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--prefill-chunk".to_owned(),
        "128".to_owned(),
    ])
    .expect("prefill chunk");
    assert_eq!(parsed.prefill_chunk_tokens, Some(128));
    assert!(parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--prefill-chunk".to_owned(),
        "0".to_owned(),
    ])
    .is_err());
}

#[test]
fn service_memory_budgets_accept_auto_and_positive_bytes() {
    let parsed = parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--memory-budget-bytes".to_owned(),
        "auto".to_owned(),
        "--host-memory-budget-bytes".to_owned(),
        "4096".to_owned(),
        "--kv-reservation-budget-bytes".to_owned(),
        "2048".to_owned(),
    ])
    .expect("service memory budgets");
    assert_eq!(parsed.memory_budget, BudgetRequest::Auto);
    assert_eq!(
        parsed.host_memory_budget,
        BudgetRequest::Bytes(std::num::NonZeroU64::new(4096).unwrap())
    );
    assert_eq!(
        parsed.kv_reservation_budget,
        BudgetRequest::Bytes(std::num::NonZeroU64::new(2048).unwrap())
    );
    assert!(parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--memory-budget-bytes".to_owned(),
        "0".to_owned(),
    ])
    .is_err());
}

fn explicit_service_memory_policy(
    topology: PolicyMemoryTopology,
    backend: BackendCapacityObservation,
    backend_owned_bytes: u64,
) -> ServiceMemoryPolicy {
    let limit = NonZeroU64::new(64).expect("test memory limit");
    resolve_policy(
        ServiceBudgetArgs {
            memory: BudgetRequest::Bytes(limit),
            host: BudgetRequest::Bytes(limit),
            kv_reservation: BudgetRequest::Auto,
        },
        ServiceMemoryInputs {
            topology,
            backend,
            host: HostMemoryObservation::Available {
                total_bytes: 1 << 20,
                available_bytes: 1 << 19,
                source: HostMemorySource::LinuxMeminfo,
                semantics: HostMemorySemantics::KernelAvailableEstimate,
            },
            backend_owned_bytes,
            host_owned_bytes: 0,
        },
    )
    .expect("test service memory policy")
}

#[test]
fn discrete_service_budget_updates_existing_backend_tracker() {
    let mut backend = CpuBackend::new();
    let buffer = backend
        .allocate(leone::BufferLayout::f32(4).expect("test buffer layout"))
        .expect("test backend allocation");
    let before = backend.memory_accounting();
    let root_before = backend.memory_tracker_root();
    let policy = explicit_service_memory_policy(
        PolicyMemoryTopology::Discrete,
        BackendCapacityObservation::Discrete {
            total_bytes: 1 << 20,
            available_bytes: 1 << 19,
        },
        before.live_bytes,
    );
    let host = install_service_memory_trackers(&mut backend, policy)
        .expect("install discrete service memory");
    let budget = MemoryBudget::limited(64).expect("test budget");
    let mut expected = before.clone();
    expected.budget = budget;
    assert_eq!(backend.memory_accounting(), expected);
    assert_eq!(
        backend.memory_tracker_root().owned_bytes(),
        root_before.owned_bytes()
    );
    assert_eq!(backend.memory_tracker_root().budget(), budget);
    assert_eq!(root_before.budget(), budget);
    assert_eq!(host.snapshot().budget, budget);

    let unchanged = backend.memory_accounting();
    assert!(matches!(
        backend.set_memory_budget(MemoryBudget::limited(8).expect("small budget")),
        Err(BackendError::Memory(MemoryError::BudgetBelowOwned { .. }))
    ));
    assert_eq!(backend.memory_accounting(), unchanged);
    drop((host, buffer));
    assert_eq!(root_before.owned_bytes(), 0);
}

#[test]
fn shared_service_budget_keeps_backend_and_host_on_one_root() {
    let mut backend = CpuBackend::new();
    let policy = explicit_service_memory_policy(
        PolicyMemoryTopology::Cpu,
        BackendCapacityObservation::Cpu,
        0,
    );
    let host = install_service_memory_trackers(&mut backend, policy)
        .expect("install shared service memory");
    let budget = MemoryBudget::limited(64).expect("test budget");
    assert_eq!(backend.memory_tracker_root().budget(), budget);
    assert_eq!(host.root().budget(), budget);

    let backend_buffer = backend
        .allocate(leone::BufferLayout::f32(4).expect("test buffer layout"))
        .expect("test backend allocation");
    let host_allocation = host.allocate(16).expect("test host allocation");
    assert_eq!(backend.memory_accounting().live_bytes, 16);
    assert_eq!(host.snapshot().live_bytes, 16);
    assert_eq!(backend.memory_tracker_root().owned_bytes(), 32);
    drop((backend_buffer, host_allocation, host));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_startup_memory_preparation_keeps_constructor_tracker() {
    let mut backend = CudaBackend::new(0).expect("create CUDA backend");
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cuda,
        ServiceBudgetArgs::default(),
    )
    .expect("prepare CUDA service memory");
    assert_eq!(
        backend.memory_tracker_root().owned_bytes(),
        backend.memory_accounting().live_bytes
    );
    drop(memory);
}
