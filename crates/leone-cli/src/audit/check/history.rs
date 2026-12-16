use super::*;
use std::collections::BTreeMap;

fn json_files(directory: &str) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|s| s == "json") && entry.file_type()?.is_file() {
            paths.push(path);
        }
    }
    paths.sort_unstable();
    Ok(paths)
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    signer: String,
    session: String,
    kv: String,
    count: usize,
    sha256: String,
}

type Turn = (Option<Key>, File);

pub(super) fn cached(claim: &ResponseClaim) -> u64 {
    // A branch inherits its parent's prompt before its own session starts.
    if claim.branch_group.is_some() {
        0
    } else {
        claim.session.cached_tokens
    }
}

fn prefixes(data: &[u8]) -> Result<(Option<Key>, Option<Key>)> {
    let record = AuditTranscript::from_json(data)?;
    let claim = record.response.claim;
    let key = |tokens: &[u32]| Key {
        signer: record.response.public_key_ed25519.clone(),
        session: claim.session.session_id.clone(),
        kv: record.execution_record.kv_dtype.clone(),
        count: tokens.len(),
        sha256: token_stream_sha256(tokens),
    };
    let mut tokens = record.prompt_tokens;
    let count = usize::try_from(cached(&claim))?;
    let prefix = tokens
        .get(..count)
        .ok_or_else(|| invalid("cached prefix exceeds prompt"))?;
    let before = (count > 0).then(|| key(prefix));
    // The final sample has no evaluated row in the session.
    tokens.extend(record.generated_tokens);
    tokens.pop();
    let after = (!claim.cancelled).then(|| key(&tokens));
    Ok((before, after))
}

fn ambiguous(a: &Path, b: &Path) -> Box<dyn Error> {
    invalid(format!(
        "ambiguous session history in {} and {}. Pass files in turn order",
        a.display(),
        b.display()
    ))
    .into()
}

pub(super) fn order(directory: &str) -> Result<Vec<File>> {
    let mut roots = Vec::new();
    let mut parents = BTreeMap::<_, Vec<_>>::new();
    let mut children = BTreeMap::new();
    for path in json_files(directory)? {
        let data = File::read(&path)?;
        let (before, after) =
            prefixes(&data).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        if let Some(key) = &after {
            parents.entry(key.clone()).or_default().push(path.clone());
        }
        let file = File {
            path: path.clone(),
            indexed_sha256: Some(sha256_bytes(&data)),
        };
        if let Some(key) = before {
            if let Some((_, previous)) = children.insert(key, (after, file)) {
                return Err(ambiguous(&previous.path, &path));
            }
        } else {
            roots.push((after, file));
        }
    }
    chains(roots, parents, children)
}

fn chains(
    mut roots: Vec<Turn>,
    parents: BTreeMap<Key, Vec<PathBuf>>,
    mut children: BTreeMap<Key, Turn>,
) -> Result<Vec<File>> {
    for (key, (_, file)) in &children {
        match parents.get(key).map(Vec::as_slice) {
            Some([_]) => (),
            Some([a, b, ..]) => return Err(ambiguous(a, b)),
            _ => {
                return Err(invalid(format!(
                    "{}: missing history for {} cached tokens. Include earlier turns or pass files in turn order",
                    file.path.display(), key.count
                )).into());
            }
        }
    }
    roots.sort_by(|(a, first), (b, second)| {
        (a, &first.indexed_sha256).cmp(&(b, &second.indexed_sha256))
    });
    let mut files = Vec::new();
    for root in roots {
        let mut turn = Some(root);
        while let Some((after, file)) = turn {
            files.push(file);
            turn = after.and_then(|key| children.remove(&key));
        }
    }
    if !children.is_empty() {
        return Err(invalid("cyclic session history. Pass files in turn order").into());
    }
    Ok(files)
}
