use super::*;
use crate::server::session_store_tests::observed_cpu::ObservedCpuBackend;

fn observed_service(root: &Path, model: &Path, quantum: u32) -> ChatService<ObservedCpuBackend> {
    let runtime = Runtime::load(ObservedCpuBackend::new(), model).unwrap();
    let mut server = fixture_server(runtime);
    server.receipt_signer = Some(ReceiptSigner::new(
        root.join("receipts"),
        SigningKey::from_bytes(&[0; 32]),
    ));
    server.max_choices = NonZeroUsize::new(5).unwrap();
    let mut policy = server_scheduler_policy(&server, 8, 5).unwrap();
    policy.service_quantum_tokens = quantum;
    ScheduledService::new(policy, test_server_executor_from_server(server)).unwrap()
}

fn decode_plan(n: usize, max_tokens: usize) -> ChatPlan {
    let mut plan = group_plan(n, true, "parent", &[1, 2, 3, 4]);
    plan.options.max_tokens = max_tokens;
    plan
}

fn step_widths(service: &ChatService<ObservedCpuBackend>) -> &[usize] {
    &service.executor().server.runtime.backend().widths
}

fn prefill(service: &mut ChatService<ObservedCpuBackend>) {
    let quanta = service.tick_batch(scheduler_now_ns()).unwrap();
    assert!(!quanta.is_empty());
    assert!(quanta.iter().all(|q| q.kind == DispatchKind::Prefill));
}

#[test]
fn five_choices_decode_whole_width_steps() {
    let root = test_server_root("branch-whole-width");
    let model = cpu_fixture_model(&root);
    let mut service = observed_service(&root, &model, 4);
    let plan = decode_plan(5, 12);
    let mut chat = admit_group_plan(&mut service, plan);
    prefill(&mut service);
    let before = step_widths(&service).len();
    while service.has_runnable_requests() {
        let quanta = service.tick_batch(scheduler_now_ns()).unwrap();
        assert_eq!(quanta.len(), 1);
        assert_eq!(quanta[0].tokens.len(), 4 * 5);
    }
    assert_eq!(service.output(chat.request_id).unwrap().len(), 12 * 5);
    assert_eq!(&step_widths(&service)[before..], vec![5; 11]);
    assert!(read_test_response(&mut chat.client).contains("[DONE]"));
    remove_test_server_root(root);
}

fn early_stop_plan(model: &Path) -> (ChatPlan, Vec<usize>) {
    let mut runtime = Runtime::load(CpuBackend::new(), model).unwrap();
    for seed in 0..256 {
        let mut plan = decode_plan(5, 16);
        plan.options.seed = seed;
        let lengths = choice_lengths(&mut runtime, &plan);
        if lengths.iter().copied().min().unwrap() < 8 && lengths.contains(&16) {
            return (plan, lengths);
        }
    }
    panic!("fixture has no early stop with a surviving choice");
}

fn choice_lengths(runtime: &mut Runtime<CpuBackend>, plan: &ChatPlan) -> Vec<usize> {
    (0..5)
        .map(|choice| {
            let mut options = plan.options.clone();
            options.seed += choice;
            isolated_cpu_tokens(runtime, &plan.prompt_tokens, &options).len()
        })
        .collect()
}

#[test]
fn five_choices_keep_whole_widths_after_early_stop_and_bound_steps() {
    let root = test_server_root("branch-early-stop-width");
    let model = ignore_eos::fixture();
    let (plan, lengths) = early_stop_plan(model.path());
    let mut service = observed_service(&root, model.path(), 2);
    let mut chat = admit_group_plan(&mut service, plan);
    prefill(&mut service);
    let before = step_widths(&service).len();
    while service.has_runnable_requests() {
        let start = step_widths(&service).len();
        service.tick_batch(scheduler_now_ns()).unwrap();
        assert!(step_widths(&service).len() - start <= 2);
    }
    let expected: Vec<_> = (1..16)
        .map(|position| lengths.iter().filter(|&&length| length > position).count())
        .collect();
    assert!(expected.iter().any(|&width| width < 5));
    assert_eq!(&step_widths(&service)[before..], expected);
    assert_eq!(
        service.output(chat.request_id).unwrap().len(),
        lengths.iter().sum::<usize>()
    );
    assert!(read_test_response(&mut chat.client).contains("[DONE]"));
    remove_test_server_root(root);
}

#[test]
fn five_choice_group_does_not_starve_single_token_arrivals() {
    let root = test_server_root("branch-single-fairness");
    let model = cpu_fixture_model(&root);
    let mut service = observed_service(&root, &model, 4);
    let mut group = admit_group_plan(&mut service, decode_plan(5, 20));
    let mut single_plan = decode_plan(1, 20);
    single_plan.session_id = "single".to_owned();
    let mut single = admit_group_plan(&mut service, single_plan);
    prefill(&mut service);
    let mut group_steps = 0;
    let mut single_arrivals = 0;
    while service.has_runnable_requests() {
        let quanta = service.tick_batch(scheduler_now_ns()).unwrap();
        for quantum in quanta {
            if quantum.completion.request_id == group.request_id {
                assert_eq!(quantum.tokens.len() % 5, 0);
                group_steps += quantum.tokens.len() / 5;
            } else {
                assert_eq!(quantum.completion.request_id, single.request_id);
                assert!(group_steps <= 4);
                assert!(!quantum.tokens.is_empty());
                single_arrivals += quantum.tokens.len();
                group_steps = 0;
            }
        }
    }
    assert_eq!(single_arrivals, 20);
    assert_eq!(service.output(group.request_id).unwrap().len(), 5 * 20);
    assert!(read_test_response(&mut single.client).contains("[DONE]"));
    assert!(read_test_response(&mut group.client).contains("[DONE]"));
    remove_test_server_root(root);
}
