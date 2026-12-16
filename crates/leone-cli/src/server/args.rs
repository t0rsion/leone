use super::*;

#[derive(Debug)]
pub(super) struct ServeArgs {
    pub(super) model: PathBuf,
    pub(super) bind: SocketAddr,
    pub(super) sessions: usize,
    pub(super) batch_size: Option<usize>,
    pub(super) hibernated_sessions: usize,
    pub(super) backend: BackendChoice,
    pub(super) kv_cache_dtype: Option<KvCacheDtype>,
    pub(super) audit_digests: bool,
    /// `None` unless `--receipt-dir` or `--signing-key` is given.
    pub(super) receipts: Option<ReceiptConfig>,
    pub(super) session_store: Option<PathBuf>,
    pub(super) allow_remote: bool,
    pub(super) plan: Option<PathBuf>,
    pub(super) prefill_chunk_tokens: Option<usize>,
    pub(super) context_limit: Option<usize>,
    pub(super) memory_budget: BudgetRequest,
    pub(super) host_memory_budget: BudgetRequest,
    pub(super) kv_reservation_budget: BudgetRequest,
    pub(super) max_connections: usize,
    pub(super) max_connections_per_client: usize,
    pub(super) max_pending_requests: usize,
    pub(super) max_output_bytes: usize,
    pub(super) request_timeout_ms: u64,
    pub(super) cors_origins: Vec<String>,
    pub(super) proxy_origin: Option<String>,
    pub(super) trusted_proxy_ips: Vec<IpAddr>,
}

/// The response receipt directory and the Ed25519 key file that signs receipts.
#[derive(Debug)]
pub(super) struct ReceiptConfig {
    pub(super) directory: PathBuf,
    pub(super) signing_key: PathBuf,
}

pub(super) fn parse(arguments: &[String]) -> io::Result<ServeArgs> {
    let mut parsed = ServeArgsBuilder::new();
    parse_flags("serve", arguments, |flags| parsed.parse(flags))?;
    parsed.finish()
}

struct ServeArgsBuilder {
    model: Option<PathBuf>,
    bind: SocketAddr,
    sessions: usize,
    batch_size: Option<usize>,
    hibernated_sessions: usize,
    backend: BackendChoice,
    kv_cache_dtype: Option<KvCacheDtype>,
    audit_digests: bool,
    receipts: Option<PathBuf>,
    signing_key: Option<PathBuf>,
    session_store: Option<PathBuf>,
    allow_remote: bool,
    plan: Option<PathBuf>,
    prefill_chunk_tokens: Option<usize>,
    context_limit: Option<usize>,
    memory_budget: BudgetRequest,
    host_memory_budget: BudgetRequest,
    kv_reservation_budget: BudgetRequest,
    max_connections: usize,
    max_connections_per_client: usize,
    max_pending_requests: usize,
    max_output_bytes: usize,
    request_timeout_ms: u64,
    cors_origins: Vec<String>,
    proxy_origin: Option<String>,
    trusted_proxy_ips: Vec<IpAddr>,
}

impl ServeArgsBuilder {
    fn new() -> Self {
        Self {
            model: None,
            bind: DEFAULT_BIND
                .parse::<SocketAddr>()
                .expect("default bind is valid"),
            sessions: 2,
            batch_size: None,
            hibernated_sessions: 8,
            backend: default_backend(),
            kv_cache_dtype: None,
            audit_digests: false,
            receipts: None,
            signing_key: None,
            session_store: None,
            allow_remote: false,
            plan: None,
            prefill_chunk_tokens: None,
            context_limit: None,
            memory_budget: BudgetRequest::Auto,
            host_memory_budget: BudgetRequest::Auto,
            kv_reservation_budget: BudgetRequest::Auto,
            max_connections: 64,
            max_connections_per_client: 4,
            max_pending_requests: 64,
            max_output_bytes: 256 * 1024,
            request_timeout_ms: 30_000,
            cors_origins: Vec::new(),
            proxy_origin: None,
            trusted_proxy_ips: Vec::new(),
        }
    }

    fn finish(self) -> Result<ServeArgs, io::Error> {
        validate_serve_backend_options(self.backend, self.plan.is_some())?;
        validate_kv_dtype(
            self.backend,
            self.kv_cache_dtype.unwrap_or(KvCacheDtype::F16),
        )?;
        let receipts = receipt_config(self.receipts, self.signing_key)?;
        if self.audit_digests && receipts.is_none() {
            return Err(invalid_data("--audit-digests requires --receipt-dir"));
        }
        Ok(ServeArgs {
            model: self
                .model
                .ok_or_else(|| invalid_data("serve requires -m <gguf>"))?,
            bind: self.bind,
            sessions: self.sessions,
            batch_size: self.batch_size,
            hibernated_sessions: self.hibernated_sessions,
            backend: self.backend,
            kv_cache_dtype: self.kv_cache_dtype,
            audit_digests: self.audit_digests,
            receipts,
            session_store: self.session_store,
            allow_remote: self.allow_remote,
            plan: self.plan,
            prefill_chunk_tokens: self.prefill_chunk_tokens,
            context_limit: self.context_limit,
            memory_budget: self.memory_budget,
            host_memory_budget: self.host_memory_budget,
            kv_reservation_budget: self.kv_reservation_budget,
            max_connections: self.max_connections,
            max_connections_per_client: self.max_connections_per_client,
            max_pending_requests: self.max_pending_requests,
            max_output_bytes: self.max_output_bytes,
            request_timeout_ms: self.request_timeout_ms,
            cors_origins: self.cors_origins,
            proxy_origin: self.proxy_origin,
            trusted_proxy_ips: self.trusted_proxy_ips,
        })
    }
}

/// Enables receipts when either flag is given; the other takes its default.
fn receipt_config(
    directory: Option<PathBuf>,
    signing_key: Option<PathBuf>,
) -> Result<Option<ReceiptConfig>, io::Error> {
    if directory.is_none() && signing_key.is_none() {
        return Ok(None);
    }
    let signing_key = match signing_key {
        Some(path) => path,
        None => default_key_path()?,
    };
    Ok(Some(ReceiptConfig {
        directory: directory.unwrap_or_else(|| PathBuf::from("receipts")),
        signing_key,
    }))
}

fn validate_serve_backend_options(backend: BackendChoice, has_plan: bool) -> Result<(), io::Error> {
    if has_plan && backend != BackendChoice::Cuda {
        return Err(invalid_data("--plan requires the CUDA backend"));
    }
    validate_compiled(backend)
}

impl ServeArgsBuilder {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--audit-digests" => self.audit_digests = true,
            "--allow-remote" => self.allow_remote = true,
            "--backend" => self.backend = crate::cli_args::parse_backend(flags.value()?)?,
            "--kv" => self.kv_cache_dtype = Some(crate::cli_args::parse_kv_dtype(flags.value()?)?),
            _ => return self.parse_path(flags),
        }
        Ok(true)
    }

    fn parse_path(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let target = match flags.name() {
            "-m" | "--model" => &mut self.model,
            "--receipt-dir" => &mut self.receipts,
            "--signing-key" => &mut self.signing_key,
            "--session-store" => &mut self.session_store,
            "--plan" => &mut self.plan,
            _ => return self.parse_count(flags),
        };
        *target = Some(flags.value()?.into());
        Ok(true)
    }

    fn parse_count(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, name) = match flags.name() {
            "--sessions" => (&mut self.sessions, "sessions"),
            "--hibernated-sessions" => (&mut self.hibernated_sessions, "hibernated sessions"),
            "--max-connections" => (&mut self.max_connections, "max connections"),
            "--max-connections-per-client" => (
                &mut self.max_connections_per_client,
                "max connections per client",
            ),
            "--max-pending-requests" => (&mut self.max_pending_requests, "max pending requests"),
            "--max-output-bytes" => (&mut self.max_output_bytes, "max output bytes"),
            _ => return self.parse_optional_count(flags),
        };
        *target = parse_positive_serve_value(flags.value()?, name)?;
        Ok(true)
    }

    fn parse_optional_count(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, name) = match flags.name() {
            "--batch-size" => (&mut self.batch_size, "batch size"),
            "--prefill-chunk" => (&mut self.prefill_chunk_tokens, "prefill chunk"),
            "--context-limit" => (&mut self.context_limit, "context limit"),
            _ => return self.parse_budget(flags),
        };
        *target = Some(parse_positive_serve_value(flags.value()?, name)?);
        Ok(true)
    }

    fn parse_budget(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, label) = match flags.name() {
            "--memory-budget-bytes" => (&mut self.memory_budget, "memory budget"),
            "--host-memory-budget-bytes" => (&mut self.host_memory_budget, "host memory budget"),
            "--kv-reservation-budget-bytes" => {
                (&mut self.kv_reservation_budget, "KV reservation budget")
            }
            _ => return self.parse_transport(flags),
        };
        *target = BudgetRequest::parse(flags.value()?)
            .map_err(|error| invalid_data(format!("{label} is invalid: {error}")))?;
        Ok(true)
    }

    fn parse_transport(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--bind" => {
                self.bind = flags.parse_value("bind address")?;
            }
            "--request-timeout-ms" => {
                self.request_timeout_ms = flags
                    .value()?
                    .parse::<std::num::NonZeroU64>()
                    .map_err(|_| invalid_data("request timeout must be nonzero"))?
                    .get();
            }
            "--trusted-proxy" => {
                let address = flags.parse_value("trusted proxy IP")?;
                self.trusted_proxy_ips.push(address);
            }
            _ => return self.parse_origin(flags),
        }
        Ok(true)
    }

    fn parse_origin(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--cors-origin" => self
                .cors_origins
                .push(explicit_origin(flags.value()?, "CORS origin")?),
            "--proxy-origin" => {
                self.proxy_origin = Some(explicit_origin(flags.value()?, "proxy origin")?);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn parse_positive_serve_value(value: &str, name: &str) -> Result<usize, io::Error> {
    value
        .parse()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| invalid_data(format!("{name} must be nonzero")))
}

fn explicit_origin(value: &str, label: &str) -> Result<String, io::Error> {
    if value.is_empty() || value == "*" || value.bytes().any(|byte| byte <= b' ' || byte == 0x7f) {
        return Err(invalid_data(format!("{label} must be explicit")));
    }
    Ok(value.to_owned())
}

pub(super) fn load_or_create_key(path: &Path) -> Result<SigningKey, io::Error> {
    if path.exists() {
        return read_signing_key(path);
    }
    create_signing_key(path)
}

fn read_signing_key(path: &Path) -> Result<SigningKey, io::Error> {
    let bytes = fs::read(path)?;
    let seed: [u8; 32] = bytes
        .try_into()
        .map_err(|_| invalid_data("Ed25519 key file must contain exactly 32 bytes"))?;
    Ok(SigningKey::from_bytes(&seed))
}

fn create_signing_key(path: &Path) -> Result<SigningKey, io::Error> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut seed = [0_u8; 32];
    fs::File::open("/dev/urandom")?.read_exact(&mut seed)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)?.write_all(&seed)?;
    Ok(SigningKey::from_bytes(&seed))
}

fn default_key_path() -> Result<PathBuf, io::Error> {
    let home = std::env::var_os("HOME")
        .ok_or_else(|| invalid_data("HOME is not set; pass --signing-key"))?;
    Ok(PathBuf::from(home).join(".config/leone/response.key"))
}
