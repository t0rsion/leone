mod fit;

use crate::cli_args::invalid_input;
use leone_receipt::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::error::Error;
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BUILTIN_REGISTRY: &str = include_str!("../assets/models.toml");

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    schema_version: u32,
    models: Vec<ModelEntry>,
    #[serde(default)]
    drafts: Vec<DraftEntry>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelEntry {
    id: String,
    aliases: Vec<String>,
    artifact: String,
    url: String,
    sha256: String,
    #[serde(default)]
    size_bytes: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct DraftEntry {
    id: String,
    aliases: Vec<String>,
    target: String,
    target_sha256: String,
    artifact: String,
    url: String,
    sha256: String,
    size_bytes: u64,
}

impl DraftEntry {
    fn artifact_entry(&self) -> ModelEntry {
        ModelEntry {
            id: self.id.clone(),
            aliases: self.aliases.clone(),
            artifact: self.artifact.clone(),
            url: self.url.clone(),
            sha256: self.sha256.clone(),
            size_bytes: Some(self.size_bytes),
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct PartialIdentity {
    url_sha256: String,
    sha256: String,
}

struct PullLock {
    _file: File,
    mode: LockMode,
}

impl Drop for PullLock {
    fn drop(&mut self) {
        // A concurrent child can retain the file description between fork and exec.
        let _ = self._file.unlock();
    }
}

enum LockMode {
    Shared,
    Exclusive,
}

pub(crate) struct VerifiedArtifact {
    path: PathBuf,
    sha256: String,
    registry_id: String,
    _lease: PullLock,
}

impl VerifiedArtifact {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn cli_path(&self) -> Result<&str, io::Error> {
        self.path
            .to_str()
            .ok_or_else(|| invalid_input("model cache path must contain valid UTF-8 for run"))
    }

    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(crate) fn registry_id(&self) -> &str {
        &self.registry_id
    }
}

pub fn pull(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (name, registry_path, mut rest) = parse_target(arguments)?;
    let drafter = take_drafter(&mut rest)?;
    if !rest.is_empty() {
        return Err(invalid_input(format!("pull argument is invalid: {}", rest[0])).into());
    }
    let registry = load_registry(registry_path.as_deref())?;
    let model = registry.resolve(&name)?;
    let draft = selected_draft(&registry, model, drafter.as_deref())?;
    let artifact = ensure_model(model)?;
    print_pair_ready(&artifact, draft)
}

fn print_pair_ready(
    artifact: &VerifiedArtifact,
    draft: Option<&DraftEntry>,
) -> Result<(), Box<dyn Error>> {
    if let Some(draft) = draft {
        let entry = draft.artifact_entry();
        let draft_artifact = ensure_model(&entry)?;
        println!("ready target: {}", artifact.path().display());
        println!("ready drafter: {}", draft_artifact.path().display());
    } else {
        println!("ready: {}", artifact.path().display());
    }
    Ok(())
}

fn selected_draft<'a>(
    registry: &'a Registry,
    model: &ModelEntry,
    name: Option<&str>,
) -> Result<Option<&'a DraftEntry>, io::Error> {
    name.map(|name| registry.resolve_draft(name, model))
        .transpose()
}

pub fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (name, registry_path, mut rest) = parse_target(arguments)?;
    let drafter = take_drafter(&mut rest)?;
    let serve = take_serve(&mut rest);
    reject_model_override(&rest)?;
    let registry = load_registry(registry_path.as_deref())?;
    let model = registry.resolve(&name)?;
    reject_unavailable_run_drafter(&registry, model, drafter.as_deref())?;
    preflight_run(&rest, serve)?;
    let artifact = ensure_model(model)?;
    dispatch_verified_run(&artifact, rest, serve)
}

fn take_serve(arguments: &mut Vec<String>) -> bool {
    if let Some(index) = arguments.iter().position(|argument| argument == "--serve") {
        arguments.remove(index);
        return true;
    }
    false
}

fn dispatch_verified_run(
    artifact: &VerifiedArtifact,
    arguments: Vec<String>,
    serve: bool,
) -> Result<(), Box<dyn Error>> {
    let mut resolved = vec!["-m".to_owned(), artifact.cli_path()?.to_owned()];
    resolved.extend(arguments);
    if serve {
        crate::server::run_verified(&resolved, artifact)
    } else {
        crate::chat::run(&resolved)
    }
}

fn reject_unavailable_run_drafter(
    registry: &Registry,
    model: &ModelEntry,
    name: Option<&str>,
) -> Result<(), io::Error> {
    if let Some(name) = name {
        registry.resolve_draft(name, model)?;
        return Err(invalid_input(
            "trained draft execution is unavailable in run; use pull to cache the verified pair",
        ));
    }
    Ok(())
}

fn preflight_run(arguments: &[String], serve: bool) -> Result<(), Box<dyn Error>> {
    let mut resolved = vec!["-m".to_owned(), "leone-run-preflight-model.gguf".to_owned()];
    resolved.extend(arguments.iter().cloned());
    if serve {
        crate::server::preflight(&resolved)
    } else {
        crate::chat::preflight(&resolved)
    }
}

pub fn list(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (registry_path, local) = parse_models_options(arguments)?;
    let registry = load_registry(registry_path.as_deref())?;
    if local {
        return list_local(&registry);
    }
    for model in &registry.models {
        let (source, _) = model.url.split_once("://").expect("validated registry URL");
        println!(
            "{}\t{}\t{}\t{source}",
            model.id, model.artifact, model.sha256
        );
    }
    for draft in &registry.drafts {
        println!(
            "draft\t{}\t{}\t{}\ttarget={}",
            draft.id, draft.artifact, draft.sha256, draft.target
        );
    }
    Ok(())
}

fn list_local(registry: &Registry) -> Result<(), Box<dyn Error>> {
    let root = data_home()?;
    println!("id\tstate\tbytes\tpath");
    for model in &registry.models {
        print_local_rows(&model.id, &root, model)?;
    }
    for draft in &registry.drafts {
        let model = draft.artifact_entry();
        print_local_rows(&format!("draft:{}", draft.id), &root, &model)?;
    }
    Ok(())
}

fn print_local_rows(id: &str, root: &Path, model: &ModelEntry) -> Result<(), io::Error> {
    let path = model_cache_path(root, model);
    let partial = partial_path(&path);
    let mut found = false;
    if let Some(bytes) = cache_file_len(&path, "model artifact")? {
        println!("{id}\tpresent\t{bytes}\t{}", path.display());
        found = true;
    }
    if let Some(bytes) = cache_file_len(&partial, "partial download")? {
        println!("{id}\tpartial\t{bytes}\t{}", partial.display());
        found = true;
    }
    if !found {
        println!("{id}\tmissing\t-\t-");
    }
    Ok(())
}

pub fn fit(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (name, registry_path, mut rest) = parse_target(arguments)?;
    let draft_name = take_drafter(&mut rest)?
        .ok_or_else(|| invalid_input("fit requires --drafter <registry name>"))?;
    let options = fit::Options::parse(&rest)?;
    let registry = load_registry(registry_path.as_deref())?;
    let model = registry.resolve(&name)?;
    let draft = registry.resolve_draft(&draft_name, model)?;
    let target = fit::inspect_available_target(model, draft, options)?;
    print!("{}", fit::render(model, draft, options, target)?);
    Ok(())
}

impl Registry {
    fn parse(source: &str) -> Result<Self, io::Error> {
        let registry: Self = toml::from_str(source)
            .map_err(|error| invalid_input(format!("model registry is invalid: {error}")))?;
        registry.validate()?;
        Ok(registry)
    }

    fn validate(&self) -> Result<(), io::Error> {
        validate_registry_header(self)?;
        let mut names = BTreeSet::new();
        self.models
            .iter()
            .try_for_each(|model| validate_model(model, &mut names))?;
        self.drafts
            .iter()
            .try_for_each(|draft| self.validate_draft(draft, &mut names))
    }

    fn resolve(&self, name: &str) -> Result<&ModelEntry, io::Error> {
        self.find_model(name)
            .ok_or_else(|| invalid_input(format!("model {name:?} is not in the selected registry")))
    }

    fn find_model(&self, name: &str) -> Option<&ModelEntry> {
        self.models
            .iter()
            .find(|model| model.id == name || model.aliases.iter().any(|alias| alias == name))
    }

    fn resolve_draft(&self, name: &str, model: &ModelEntry) -> Result<&DraftEntry, io::Error> {
        let draft = self
            .drafts
            .iter()
            .find(|draft| draft.id == name || draft.aliases.iter().any(|alias| alias == name))
            .ok_or_else(|| {
                invalid_input(format!("drafter {name:?} is not in the selected registry"))
            })?;
        if draft.target != model.id || draft.target_sha256 != model.sha256 {
            return Err(invalid_input(format!(
                "incompatible_pair: drafter {} is incompatible with target {}",
                draft.id, model.id
            )));
        }
        Ok(draft)
    }

    fn validate_draft(
        &self,
        draft: &DraftEntry,
        names: &mut BTreeSet<String>,
    ) -> Result<(), io::Error> {
        validate_model(&draft.artifact_entry(), names)?;
        if draft.size_bytes == 0 {
            return Err(invalid_input("drafter size_bytes must be positive"));
        }
        let target = self.resolve(&draft.target)?;
        if target.sha256 != draft.target_sha256 {
            return Err(invalid_input(
                "drafter target SHA-256 differs from registry target",
            ));
        }
        Ok(())
    }
}

fn validate_registry_header(registry: &Registry) -> Result<(), io::Error> {
    if registry.schema_version != 1 {
        return Err(invalid_input(format!(
            "model registry schema {} is unsupported",
            registry.schema_version
        )));
    }
    if registry.models.is_empty() {
        return Err(invalid_input(
            "model registry must contain at least one model",
        ));
    }
    Ok(())
}

fn validate_model(model: &ModelEntry, names: &mut BTreeSet<String>) -> Result<(), io::Error> {
    if model.id.is_empty() || !names.insert(model.id.clone()) {
        return Err(invalid_input(
            "model registry identifiers must be nonempty and unique",
        ));
    }
    for alias in &model.aliases {
        if alias.is_empty() || !names.insert(alias.clone()) {
            return Err(invalid_input(
                "model registry aliases must be nonempty and unique",
            ));
        }
    }
    validate_model_artifact(model)?;
    validate_model_url(model)
}

fn validate_model_artifact(model: &ModelEntry) -> Result<(), io::Error> {
    let artifact = Path::new(&model.artifact);
    if artifact.file_name() != Some(OsStr::new(&model.artifact)) {
        return Err(invalid_input("model artifact must be one file name"));
    }
    if !valid_sha256(&model.sha256) {
        return Err(invalid_input(
            "model SHA-256 must be 64 lowercase hexadecimal digits",
        ));
    }
    if model.size_bytes == Some(0) {
        return Err(invalid_input("model size_bytes must be positive"));
    }
    Ok(())
}

fn validate_model_url(model: &ModelEntry) -> Result<(), io::Error> {
    if !model.url.starts_with("https://")
        && !model.url.starts_with("http://")
        && !model.url.starts_with("file://")
        && !model.url.starts_with("local://")
    {
        return Err(invalid_input(
            "model URL must use https, http, file, or local",
        ));
    }
    if let Some(name) = model.url.strip_prefix("local://") {
        if name != model.artifact {
            return Err(invalid_input("local model URL must name its artifact"));
        }
    }
    Ok(())
}

fn load_registry(path: Option<&Path>) -> Result<Registry, io::Error> {
    match path {
        Some(path) => Registry::parse(&fs::read_to_string(path)?),
        None => Registry::parse(BUILTIN_REGISTRY),
    }
}

fn ensure_model(model: &ModelEntry) -> Result<VerifiedArtifact, Box<dyn Error>> {
    let paths = prepare_model_paths(model)?;
    ensure_locked_model_at_lock(model, &paths.destination, &paths.lock)
}

/// A local GGUF or a verified registry file with a shared cache lock.
pub(crate) enum ModelFile {
    Local(PathBuf),
    Cached(VerifiedArtifact),
}

impl ModelFile {
    pub(crate) fn resolve(path: &Path) -> Result<Self, Box<dyn Error>> {
        // A dangling symlink still names a local file.
        if !fs::symlink_metadata(path).is_err_and(|error| error.kind() == io::ErrorKind::NotFound) {
            return Ok(Self::Local(path.to_owned()));
        }
        let registry = load_registry(None)?;
        let Some(model) = path.to_str().and_then(|name| registry.find_model(name)) else {
            return Ok(Self::Local(path.to_owned()));
        };
        let artifact = cached_model(model)?.ok_or_else(|| {
            invalid_input(format!(
                "model {:?} is missing from the cache. Run `leone pull {}`.",
                model.id, model.id
            ))
        })?;
        Ok(Self::Cached(artifact))
    }

    pub(crate) fn path(&self) -> &Path {
        match self {
            Self::Local(path) => path,
            Self::Cached(artifact) => artifact.path(),
        }
    }

    pub(crate) fn verified_sha256(&self) -> Option<&str> {
        match self {
            Self::Local(_) => None,
            Self::Cached(artifact) => Some(artifact.sha256()),
        }
    }
}

fn cached_model(model: &ModelEntry) -> Result<Option<VerifiedArtifact>, Box<dyn Error>> {
    cached_model_at(model, &data_home()?)
}

fn cached_model_at(
    model: &ModelEntry,
    root: &Path,
) -> Result<Option<VerifiedArtifact>, Box<dyn Error>> {
    let path = model_cache_path(root, model);
    if !cache_file_state(&path, "model artifact")? {
        return Ok(None);
    }
    let namespace = root.join("models-v04");
    let lease = acquire_cached_lock(&digest_lock_path(&namespace, model))?;
    let Some(size) = cache_file_len(&path, "model artifact")? else {
        return Ok(None);
    };
    if model.size_bytes.is_some_and(|expected| size != expected) {
        return Err(invalid_input("cached model size differs from registry").into());
    }
    if sha256_file(&path)? != model.sha256 {
        return Err(invalid_input("cached model SHA-256 differs from registry").into());
    }
    Ok(Some(VerifiedArtifact {
        path,
        sha256: model.sha256.clone(),
        registry_id: model.id.clone(),
        _lease: lease,
    }))
}

struct ModelPaths {
    destination: PathBuf,
    lock: PathBuf,
}

fn prepare_model_paths(model: &ModelEntry) -> Result<ModelPaths, io::Error> {
    let root = data_home()?;
    fs::create_dir_all(&root)?;
    let namespace = root.join("models-v04");
    ensure_directory(&namespace, "model cache namespace")?;
    let lock_namespace = namespace.join(".locks");
    ensure_directory(&lock_namespace, "model lock namespace")?;
    let directory = namespace.join(&model.sha256);
    ensure_directory(&directory, "model cache digest directory")?;
    Ok(ModelPaths {
        destination: model_cache_path(&root, model),
        lock: digest_lock_path(&namespace, model),
    })
}

fn model_cache_path(root: &Path, model: &ModelEntry) -> PathBuf {
    root.join("models-v04")
        .join(&model.sha256)
        .join(&model.artifact)
}

fn digest_lock_path(namespace: &Path, model: &ModelEntry) -> PathBuf {
    namespace
        .join(".locks")
        .join(format!("{}.lock", model.sha256))
}

fn ensure_directory(path: &Path, label: &str) -> Result<(), io::Error> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(invalid_input(format!("{label} must not be a symlink")))
        }
        Ok(metadata) if !metadata.is_dir() => {
            Err(invalid_input(format!("{label} must be a directory")))
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::create_dir(path).map_err(|error| {
                invalid_input(format!("cannot create {label} {}: {error}", path.display()))
            })
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
fn ensure_locked_model(
    model: &ModelEntry,
    destination: &Path,
) -> Result<VerifiedArtifact, Box<dyn Error>> {
    let namespace = destination
        .parent()
        .ok_or_else(|| invalid_input("model destination has no parent"))?;
    let lock_namespace = namespace.join(".locks");
    ensure_directory(&lock_namespace, "model lock namespace")?;
    let lock_path = digest_lock_path(namespace, model);
    ensure_locked_model_at_lock(model, destination, &lock_path)
}

fn ensure_locked_model_at_lock(
    model: &ModelEntry,
    destination: &Path,
    lock_path: &Path,
) -> Result<VerifiedArtifact, Box<dyn Error>> {
    if let Some(artifact) = verified_destination_with_shared_lock(model, destination, lock_path)? {
        return Ok(artifact);
    }
    ensure_model_with_exclusive_lock(model, destination, lock_path)
}

fn ensure_model_with_exclusive_lock(
    model: &ModelEntry,
    destination: &Path,
    lock_path: &Path,
) -> Result<VerifiedArtifact, Box<dyn Error>> {
    let lock = acquire_lock(lock_path, LockMode::Exclusive)?;
    if verified_destination(model, destination, &lock)?.is_some() {
        drop(lock);
        return verified_destination_with_shared_lock(model, destination, lock_path)?
            .ok_or_else(|| invalid_input("model artifact changed during verification").into());
    }
    let partial = partial_path(destination);
    ensure_partial(model, &partial)?;
    install_verified_partial(model, &partial, destination)?;
    drop(lock);
    verified_destination_with_shared_lock(model, destination, lock_path)?
        .ok_or_else(|| invalid_input("model artifact changed after installation").into())
}

fn verified_destination_with_shared_lock(
    model: &ModelEntry,
    destination: &Path,
    lock_path: &Path,
) -> Result<Option<VerifiedArtifact>, Box<dyn Error>> {
    let lock = acquire_lock(lock_path, LockMode::Shared)?;
    let Some(path) = verified_destination(model, destination, &lock)? else {
        return Ok(None);
    };
    print_verified(model, &path);
    Ok(Some(VerifiedArtifact {
        path,
        sha256: model.sha256.clone(),
        registry_id: model.id.clone(),
        _lease: lock,
    }))
}

fn verified_destination(
    model: &ModelEntry,
    destination: &Path,
    lock: &PullLock,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if !cache_file_state(destination, "model artifact")? {
        return Ok(None);
    }
    let actual = sha256_file(destination)?;
    if actual == model.sha256 {
        return Ok(Some(destination.to_owned()));
    }
    if matches!(lock.mode, LockMode::Shared) {
        return Ok(None);
    }
    let quarantine = quarantine_path(destination, &actual);
    fs::rename(destination, &quarantine)?;
    eprintln!(
        "quarantined: {} (found sha256 {})",
        quarantine.display(),
        actual
    );
    Ok(None)
}

fn is_verified(model: &ModelEntry, path: &Path) -> Result<bool, Box<dyn Error>> {
    if model
        .size_bytes
        .is_some_and(|expected| fs::metadata(path).is_ok_and(|actual| actual.len() != expected))
    {
        return Ok(false);
    }
    Ok(sha256_file(path)? == model.sha256)
}

fn ensure_partial(model: &ModelEntry, partial: &Path) -> Result<(), Box<dyn Error>> {
    let partial_exists = cache_file_state(partial, "partial download")?;
    if partial_exists && partial_identity_matches(model, partial)? && is_verified(model, partial)? {
        return Ok(());
    }
    prepare_partial(model, partial)?;
    download_and_verify(model, partial)
}

fn prepare_partial(model: &ModelEntry, partial: &Path) -> Result<(), io::Error> {
    let identity = partial_identity_path(partial);
    let kept = prepare_partial_file(model, partial)?;
    if !kept {
        remove_if_present(&identity)?;
    }
    let value = PartialIdentity {
        url_sha256: sha256_bytes(model.url.as_bytes()),
        sha256: model.sha256.clone(),
    };
    let bytes = serde_json::to_vec(&value)
        .map_err(|error| invalid_input(format!("cannot record partial identity: {error}")))?;
    write_private_file(&identity, &bytes, "partial identity")
}

fn prepare_partial_file(model: &ModelEntry, partial: &Path) -> Result<bool, io::Error> {
    if !cache_file_state(partial, "partial download")? {
        create_private_file(partial, "partial download")?;
        return Ok(false);
    }
    if partial_identity_matches(model, partial)? {
        return Ok(true);
    }
    remove_if_present(partial)?;
    create_private_file(partial, "partial download")?;
    Ok(false)
}

fn partial_identity_matches(model: &ModelEntry, partial: &Path) -> Result<bool, io::Error> {
    let identity = partial_identity_path(partial);
    if !cache_file_state(&identity, "partial identity")? {
        return Ok(false);
    }
    let bytes = fs::read(identity)?;
    let Ok(value) = serde_json::from_slice::<PartialIdentity>(&bytes) else {
        return Ok(false);
    };
    Ok(value.url_sha256 == sha256_bytes(model.url.as_bytes()) && value.sha256 == model.sha256)
}

fn partial_identity_path(partial: &Path) -> PathBuf {
    partial.with_extension(format!("{}.meta", extension(partial)))
}

fn remove_if_present(path: &Path) -> Result<(), io::Error> {
    if !cache_file_state(path, "cache entry")? {
        return Ok(());
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn cache_file_state(path: &Path, label: &str) -> Result<bool, io::Error> {
    cache_file_len(path, label).map(|length| length.is_some())
}

fn cache_file_len(path: &Path, label: &str) -> Result<Option<u64>, io::Error> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(invalid_input(format!("{label} must not be a symlink")))
        }
        Ok(metadata) if !metadata.is_file() => {
            Err(invalid_input(format!("{label} must be a regular file")))
        }
        Ok(metadata) => Ok(Some(metadata.len())),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn create_private_file(path: &Path, label: &str) -> Result<(), io::Error> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    options.open(path).map(|_| ()).map_err(|error| {
        invalid_input(format!("cannot create {label} {}: {error}", path.display()))
    })
}

fn write_private_file(path: &Path, bytes: &[u8], label: &str) -> Result<(), io::Error> {
    if cache_file_state(path, label)? {
        let mut options = OpenOptions::new();
        options.write(true).truncate(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(path)?;
        file.write_all(bytes)
    } else {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(path)?;
        file.write_all(bytes)
    }
}

fn download_and_verify(model: &ModelEntry, partial: &Path) -> Result<(), Box<dyn Error>> {
    cache_file_state(partial, "partial download")?;
    if model.url.starts_with("local://") {
        copy_local_source(model, &local_source_path(model)?, partial)?;
    } else if let Some(source) = model.url.strip_prefix("file://") {
        copy_local_source(model, Path::new(source), partial)?;
    } else {
        return download_remote(model, partial);
    }
    verify_download(model, partial)
}

fn local_source_path(model: &ModelEntry) -> Result<PathBuf, io::Error> {
    let root = std::env::var_os("LEONE_MODEL_SOURCE_DIR").ok_or_else(|| {
        invalid_input(format!(
            "{} needs a local file. Set LEONE_MODEL_SOURCE_DIR to the directory containing {} (SHA-256 {}).",
            model.id, model.artifact, model.sha256
        ))
    })?;
    let directory = nonempty_path(root, "LEONE_MODEL_SOURCE_DIR")?;
    let source = directory.join(&model.artifact);
    if !cache_file_state(&source, "local model source")? {
        return Err(invalid_input(format!(
            "local model source {} is missing",
            source.display()
        )));
    }
    Ok(source)
}

fn copy_local_source(
    model: &ModelEntry,
    source: &Path,
    partial: &Path,
) -> Result<(), Box<dyn Error>> {
    let (mut input, source_bytes) = checked_local_source(model, source)?;
    let mut output = OpenOptions::new().read(true).write(true).open(partial)?;
    reject_identical_local_files(&input, &output)?;
    let partial_bytes = output.metadata()?.len();
    let resume = local_resume_offset(&mut input, &mut output, source_bytes, partial_bytes)?;
    report_local_copy_start(&model.url, resume);
    io::copy(&mut input, &mut output)?;
    Ok(())
}

fn checked_local_source(model: &ModelEntry, source: &Path) -> Result<(File, u64), io::Error> {
    if !cache_file_state(source, "local model source")? {
        return Err(invalid_input("local model source is missing"));
    }
    let input = File::open(source)?;
    let source_bytes = input.metadata()?.len();
    if model
        .size_bytes
        .is_some_and(|expected| expected != source_bytes)
    {
        return Err(invalid_input(
            "local model source size differs from registry",
        ));
    }
    Ok((input, source_bytes))
}

fn reject_identical_local_files(source: &File, partial: &File) -> Result<(), io::Error> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let source = source.metadata()?;
        let partial = partial.metadata()?;
        if source.dev() == partial.dev() && source.ino() == partial.ino() {
            return Err(invalid_input(
                "local model source and partial file are identical",
            ));
        }
    }
    Ok(())
}

fn local_resume_offset(
    source: &mut File,
    partial: &mut File,
    source_bytes: u64,
    partial_bytes: u64,
) -> Result<u64, io::Error> {
    if partial_bytes <= source_bytes && local_prefix_matches(source, partial, partial_bytes)? {
        source.seek(SeekFrom::Start(partial_bytes))?;
        partial.seek(SeekFrom::Start(partial_bytes))?;
        return Ok(partial_bytes);
    }
    source.rewind()?;
    partial.set_len(0)?;
    partial.rewind()?;
    Ok(0)
}

fn local_prefix_matches(
    source: &mut File,
    partial: &mut File,
    bytes: u64,
) -> Result<bool, io::Error> {
    const CHUNK: usize = 64 * 1024;
    let mut source_buffer = [0_u8; CHUNK];
    let mut partial_buffer = [0_u8; CHUNK];
    let mut remaining = bytes;
    while remaining > 0 {
        let count = remaining.min(CHUNK as u64) as usize;
        source.read_exact(&mut source_buffer[..count])?;
        partial.read_exact(&mut partial_buffer[..count])?;
        if source_buffer[..count] != partial_buffer[..count] {
            return Ok(false);
        }
        remaining -= count as u64;
    }
    Ok(true)
}

fn report_local_copy_start(url: &str, offset: u64) {
    let action = if offset == 0 {
        "copying local model"
    } else {
        "resuming local model copy"
    };
    eprintln!(
        "{action}: source {}, starting at {offset} bytes",
        redacted_url(url)
    );
}

fn report_download_start(url: &str, offset: u64) {
    let action = if offset == 0 {
        "downloading model"
    } else {
        "resuming model download"
    };
    eprintln!(
        "{action}: source {}, starting at {offset} bytes",
        redacted_url(url)
    );
}

fn download_remote(model: &ModelEntry, partial: &Path) -> Result<(), Box<dyn Error>> {
    let offset = fs::metadata(partial)?.len();
    report_download_start(&model.url, offset);
    let result = run_curl(&model.url, partial);
    if offset == 0 {
        result?;
    } else {
        match result {
            Ok(()) if is_verified(model, partial)? => return Ok(()),
            Ok(()) => retry_empty_download(model, partial)?,
            Err(error) => retry_empty_download(model, partial).map_err(|retry| {
                let details = format!("{error}; retry: {retry}");
                invalid_input(format!(
                    "download failed after resume retry: {}",
                    bound_download_diagnostic(&details)
                ))
            })?,
        }
    }
    verify_download(model, partial)
}

fn retry_empty_download(model: &ModelEntry, partial: &Path) -> Result<(), Box<dyn Error>> {
    remove_if_present(partial)?;
    create_private_file(partial, "partial download")?;
    report_download_start(&model.url, 0);
    run_curl(&model.url, partial)
}

fn run_curl(url: &str, partial: &Path) -> Result<(), Box<dyn Error>> {
    let output = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--retry",
            "3",
            "--silent",
            "--continue-at",
            "-",
            "--output",
        ])
        .arg(partial)
        .args(["--write-out", "%{http_code}"])
        .arg(url)
        .stderr(Stdio::null())
        .output()
        .map_err(|error| {
            let detail = bound_download_diagnostic(&error.to_string());
            invalid_input(format!(
                "download failed: source {}; could not start curl: {}",
                redacted_url(url),
                detail
            ))
        })?;
    if !output.status.success() {
        let diagnostic = curl_failure_diagnostic(output.status.code(), &output.stdout);
        return Err(invalid_input(format!(
            "download failed: source {}; curl {}; {diagnostic}",
            redacted_url(url),
            output.status
        ))
        .into());
    }
    Ok(())
}

const MAX_DOWNLOAD_DIAGNOSTIC_BYTES: usize = 512;

fn bound_download_diagnostic(text: &str) -> String {
    let mut diagnostic = String::new();
    for character in text.chars() {
        if diagnostic.len() + character.len_utf8() > MAX_DOWNLOAD_DIAGNOSTIC_BYTES {
            diagnostic.push_str("...");
            break;
        }
        diagnostic.push(character);
    }
    diagnostic
}

fn curl_failure_diagnostic(exit_code: Option<i32>, stdout: &[u8]) -> String {
    let category = curl_failure_category(exit_code);
    match parse_http_status(stdout) {
        Some(status) => format!("{category} with HTTP status {status}"),
        None => category,
    }
}

fn curl_failure_category(exit_code: Option<i32>) -> String {
    match exit_code {
        Some(6) => "could not resolve the source host",
        Some(7) => "could not connect to the source",
        Some(22) => "the HTTP request failed",
        Some(23 | 26) => "could not read or write the model file",
        Some(28) => "the download timed out",
        Some(35 | 51 | 60) => "the TLS connection failed",
        Some(code) => return format!("curl exit code {code}"),
        None => "curl terminated without an exit code",
    }
    .to_owned()
}

fn parse_http_status(stdout: &[u8]) -> Option<u16> {
    std::str::from_utf8(stdout)
        .ok()?
        .trim()
        .parse::<u16>()
        .ok()
        .filter(|status| (100..=599).contains(status))
}

fn verify_download(model: &ModelEntry, partial: &Path) -> Result<(), Box<dyn Error>> {
    if let Some(expected) = model.size_bytes {
        let actual = fs::metadata(partial)?.len();
        if actual != expected {
            return Err(invalid_input(format!(
                "downloaded model has {actual} bytes, expected {expected}"
            ))
            .into());
        }
    }
    let actual = sha256_file(partial)?;
    if actual == model.sha256 {
        return Ok(());
    }
    let quarantine = quarantine_path(partial, &actual);
    fs::rename(partial, &quarantine)?;
    remove_if_present(&partial_identity_path(partial))?;
    Err(invalid_input(format!(
        "downloaded model has sha256 {actual}, expected {}. The invalid file is {}",
        model.sha256,
        quarantine.display()
    ))
    .into())
}

fn install_verified_partial(
    model: &ModelEntry,
    partial: &Path,
    destination: &Path,
) -> Result<(), Box<dyn Error>> {
    let rename_error = match fs::rename(partial, destination) {
        Ok(()) => return remove_partial_identity(partial),
        Err(error) => error,
    };
    recover_install_error(model, partial, destination, rename_error)
}

fn recover_install_error(
    model: &ModelEntry,
    partial: &Path,
    destination: &Path,
    rename_error: io::Error,
) -> Result<(), Box<dyn Error>> {
    if !cache_file_state(destination, "model artifact")? {
        return Err(rename_error.into());
    }
    let actual = sha256_file(destination)?;
    if actual == model.sha256 {
        return remove_partial_files(partial);
    }
    let quarantine = quarantine_path(destination, &actual);
    fs::rename(destination, &quarantine)?;
    fs::rename(partial, destination).map_err(|error| {
        invalid_input(format!(
            "cannot install verified model at {} after rename failed ({rename_error}): {error}",
            destination.display()
        ))
    })?;
    remove_partial_identity(partial)
}

fn remove_partial_identity(partial: &Path) -> Result<(), Box<dyn Error>> {
    remove_if_present(&partial_identity_path(partial))?;
    Ok(())
}

fn remove_partial_files(partial: &Path) -> Result<(), Box<dyn Error>> {
    remove_if_present(partial)?;
    remove_partial_identity(partial)
}

fn print_verified(model: &ModelEntry, path: &Path) {
    println!("model: {}", model.id);
    println!("artifact: {}", path.display());
    println!("sha256: {}", model.sha256);
    println!("source: {}", redacted_url(&model.url));
}

fn redacted_url(url: &str) -> String {
    let without_fragment = url.split('#').next().unwrap_or(url);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);
    let Some(scheme_end) = without_query.find("://") else {
        return without_query.to_owned();
    };
    let authority_start = scheme_end + 3;
    let rest = &without_query[authority_start..];
    let path_start = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..path_start];
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    format!(
        "{}://{}{}",
        &without_query[..scheme_end],
        host,
        &rest[path_start..]
    )
}

fn acquire_lock(path: &Path, mode: LockMode) -> Result<PullLock, io::Error> {
    cache_file_state(path, "lock file")?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    lock_file(path, file, mode)
}

fn acquire_cached_lock(path: &Path) -> Result<PullLock, io::Error> {
    if !cache_file_state(path, "model lock")? {
        return Err(invalid_input(
            "cached model lock is missing. Run `leone pull` for this model.",
        ));
    }
    lock_file(path, File::open(path)?, LockMode::Shared)
}

fn lock_file(path: &Path, file: File, mode: LockMode) -> Result<PullLock, io::Error> {
    let result = match mode {
        LockMode::Shared => file.try_lock_shared(),
        LockMode::Exclusive => file.try_lock(),
    };
    result.map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => {
            invalid_input(format!("another pull holds {}", path.display()))
        }
        std::fs::TryLockError::Error(error) => error,
    })?;
    Ok(PullLock { _file: file, mode })
}

fn data_home() -> Result<PathBuf, io::Error> {
    if let Some(path) = std::env::var_os("LEONE_HOME") {
        return nonempty_path(path, "LEONE_HOME");
    }
    if let Some(path) = std::env::var_os("XDG_DATA_HOME") {
        return Ok(nonempty_path(path, "XDG_DATA_HOME")?.join("leone"));
    }
    let home = std::env::var_os("HOME").ok_or_else(|| {
        invalid_input("HOME is not set; set LEONE_HOME to an explicit data directory")
    })?;
    Ok(nonempty_path(home, "HOME")?.join(".local/share/leone"))
}

fn nonempty_path(value: std::ffi::OsString, name: &str) -> Result<PathBuf, io::Error> {
    if value.is_empty() {
        return Err(invalid_input(format!("{name} must not be empty")));
    }
    Ok(PathBuf::from(value))
}

fn parse_target(arguments: &[String]) -> Result<(String, Option<PathBuf>, Vec<String>), io::Error> {
    let name = arguments
        .first()
        .filter(|value| !value.starts_with('-'))
        .ok_or_else(|| invalid_input("a model name is required"))?
        .clone();
    let mut registry = None;
    let mut rest = Vec::new();
    let mut index = 1;
    while index < arguments.len() {
        if arguments[index] == "--registry" {
            index += 1;
            let path = arguments
                .get(index)
                .ok_or_else(|| invalid_input("--registry needs a TOML path"))?;
            registry = Some(PathBuf::from(path));
        } else {
            rest.push(arguments[index].clone());
        }
        index += 1;
    }
    Ok((name, registry, rest))
}

fn take_drafter(arguments: &mut Vec<String>) -> Result<Option<String>, io::Error> {
    let mut name = None;
    let mut index = 0;
    while index < arguments.len() {
        if arguments[index] != "--drafter" {
            index += 1;
            continue;
        }
        if name.is_some() {
            return Err(invalid_input("--drafter may appear once"));
        }
        let value = arguments
            .get(index + 1)
            .filter(|value| !value.is_empty() && !value.starts_with('-'))
            .ok_or_else(|| invalid_input("--drafter needs a registry name"))?
            .clone();
        arguments.drain(index..=index + 1);
        name = Some(value);
    }
    Ok(name)
}

fn parse_models_options(arguments: &[String]) -> Result<(Option<PathBuf>, bool), io::Error> {
    let mut registry = None;
    let mut local = false;
    let mut values = arguments.iter();
    while let Some(argument) = values.next() {
        match argument.as_str() {
            "--local" if !local => local = true,
            "--registry" if registry.is_none() => {
                let path = values
                    .next()
                    .filter(|value| !value.starts_with('-'))
                    .ok_or_else(|| invalid_input("--registry needs a TOML path"))?;
                registry = Some(PathBuf::from(path));
            }
            "--local" | "--registry" => {
                return Err(invalid_input(format!("{argument} may appear once")));
            }
            _ => return Err(invalid_input("models accepts --local and --registry")),
        }
    }
    Ok((registry, local))
}

fn reject_model_override(arguments: &[String]) -> Result<(), io::Error> {
    if arguments
        .iter()
        .any(|argument| matches!(argument.as_str(), "-m" | "--model"))
    {
        return Err(invalid_input("run supplies the verified model path"));
    }
    Ok(())
}

fn quarantine_path(path: &Path, digest: &str) -> PathBuf {
    let file = path.file_name().and_then(OsStr::to_str).unwrap_or("model");
    let prefix = digest.get(..12).unwrap_or(digest);
    let mut candidate = path.with_file_name(format!("{file}.invalid-{prefix}"));
    let mut counter = 1_u64;
    while candidate.exists() {
        candidate = path.with_file_name(format!("{file}.invalid-{prefix}-{counter}"));
        counter = counter.saturating_add(1);
    }
    candidate
}

fn extension(path: &Path) -> &str {
    path.extension().and_then(OsStr::to_str).unwrap_or("model")
}

fn partial_path(path: &Path) -> PathBuf {
    path.with_extension(format!("{}.part", extension(path)))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests;
