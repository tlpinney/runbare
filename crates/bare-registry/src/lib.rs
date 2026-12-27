pub mod hf;
pub mod hf_push;
pub mod oci;
pub mod oci_push;

use anyhow::{Context, Result, bail};
use bare_spec::{
    ImageRecord, ImageRef, Platform, PullEvent, PullRequest, PushRequest, PushResponse,
};
use bare_store::Store;
use futures_util::{StreamExt, TryStreamExt};
use reqwest::{Client, Url, header};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc::UnboundedSender;

pub type ProgressTx = UnboundedSender<PullEvent>;

pub(crate) fn emit(tx: Option<&ProgressTx>, ev: PullEvent) {
    if let Some(tx) = tx {
        let _ = tx.send(ev);
    }
}

/// Unified image puller/pusher dispatching across `hf://` and `oci://` registries.
pub struct RegistryClient {
    http: Client,
}

impl RegistryClient {
    pub fn new() -> Result<Self> {
        let http = Client::builder()
            .user_agent(concat!("bared/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self { http })
    }

    pub async fn pull(&self, store: &Store, req: &PullRequest) -> Result<ImageRecord> {
        self.pull_with_progress(store, req, None).await
    }

    pub async fn pull_with_progress(
        &self,
        store: &Store,
        req: &PullRequest,
        progress: Option<ProgressTx>,
    ) -> Result<ImageRecord> {
        let parsed = ImageRef::parse(&req.reference)?;
        let target_platform = match &req.platform {
            Some(p) => Platform::parse(p)?,
            None => Platform::current(),
        };

        emit(
            progress.as_ref(),
            PullEvent::Status {
                message: format!("resolving {} ({})", parsed.canonical(), target_platform),
            },
        );

        match parsed {
            ImageRef::Hf {
                ref repo_id,
                ref revision,
                ref file_or_quant,
            } => {
                hf::pull_hf(
                    &self.http,
                    store,
                    &parsed.canonical(),
                    repo_id,
                    revision,
                    file_or_quant.as_deref(),
                    &target_platform,
                    req.kernel_path.as_deref(),
                    req.model_arch.as_deref(),
                    progress.as_ref(),
                )
                .await
            }
            ImageRef::Oci {
                ref registry,
                ref repository,
                ref reference,
            } => {
                oci::pull_oci(
                    &self.http,
                    store,
                    &parsed.canonical(),
                    registry,
                    repository,
                    reference,
                    &target_platform,
                    progress.as_ref(),
                )
                .await
            }
            ImageRef::Local { .. } => {
                bail!(
                    "cannot pull local reference '{}'; use `bare import` instead",
                    req.reference
                )
            }
        }
    }

    pub async fn push(&self, store: &Store, req: &PushRequest) -> Result<PushResponse> {
        if req.sources.is_empty() {
            bail!("push requires at least one source image reference");
        }
        let dest = ImageRef::parse(&req.destination)?;
        match dest {
            ImageRef::Hf {
                ref repo_id,
                ref revision,
                ..
            } => {
                hf_push::push_hf(
                    &self.http,
                    store,
                    &req.sources,
                    repo_id,
                    revision,
                    req.merge,
                    req.readme.as_deref(),
                )
                .await
            }
            ImageRef::Oci {
                ref registry,
                ref repository,
                ref reference,
            } => {
                oci_push::push_oci(
                    &self.http,
                    store,
                    &req.sources,
                    registry,
                    repository,
                    reference,
                    req.merge,
                )
                .await
            }
            ImageRef::Local { .. } => {
                bail!(
                    "cannot push to local reference '{}'; use hf://org/repo or oci://registry/repo:tag",
                    req.destination
                )
            }
        }
    }
}

pub(crate) fn oci_scheme(registry: &str) -> &'static str {
    if registry.starts_with("127.0.0.1") || registry.starts_with("localhost") {
        "http"
    } else {
        "https"
    }
}

/// Stream an HTTP response directly to a temp file inside `store.tmp_dir()`,
/// computing SHA-256 on the fly and committing atomically into the CAS.
pub(crate) async fn stream_response_to_cas(
    resp: reqwest::Response,
    store: &Store,
    expected_digest: Option<&str>,
    label: &str,
    expected_size: Option<u64>,
    progress: Option<&ProgressTx>,
) -> Result<(String, u64, PathBuf)> {
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        bail!("HTTP {status} while downloading blob: {body}");
    }

    let total_size = expected_size
        .filter(|&s| s > 0)
        .or_else(|| resp.content_length())
        .unwrap_or(0);
    let dig_label = expected_digest.unwrap_or("").to_string();

    emit(
        progress,
        PullEvent::Layer {
            label: label.to_string(),
            digest: dig_label.clone(),
            downloaded: 0,
            total: total_size,
            cached: false,
            done: false,
        },
    );

    let tmp_name = format!("dl-{}.part", uuid_hex());
    let tmp_path = store.tmp_dir().join(tmp_name);
    let mut file = tokio::fs::File::create(&tmp_path).await?;
    let mut stream = resp.bytes_stream();
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        if progress.is_some() && last_emit.elapsed() >= Duration::from_millis(80) {
            emit(
                progress,
                PullEvent::Layer {
                    label: label.to_string(),
                    digest: dig_label.clone(),
                    downloaded,
                    total: total_size.max(downloaded),
                    cached: false,
                    done: false,
                },
            );
            last_emit = Instant::now();
        }
    }
    file.flush().await?;
    drop(file);

    let digest = format!("sha256:{}", hex::encode(hasher.finalize()));
    let final_path = store.commit_temp_file(&tmp_path, &digest, expected_digest)?;
    emit(
        progress,
        PullEvent::Layer {
            label: label.to_string(),
            digest: digest.clone(),
            downloaded,
            total: total_size.max(downloaded),
            cached: false,
            done: true,
        },
    );
    Ok((digest, downloaded, final_path))
}

const DEFAULT_PARALLEL_CONCURRENCY: usize = 8;
const DEFAULT_CHUNK_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB
const MIN_PARALLEL_BYTES: u64 = 32 * 1024 * 1024;  // fall back to single stream below 32 MiB

fn parallel_concurrency() -> usize {
    std::env::var("BARE_PULL_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|n| n.clamp(1, 32))
        .unwrap_or(DEFAULT_PARALLEL_CONCURRENCY)
}

fn parallel_chunk_bytes() -> u64 {
    std::env::var("BARE_PULL_CHUNK_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb.clamp(1, 128) * 1024 * 1024)
        .unwrap_or(DEFAULT_CHUNK_BYTES)
}

struct ResolvedRangeTarget {
    final_url: Url,
    send_auth: bool,
    total_size: u64,
    accepts_ranges: bool,
}

/// Resolve up to 5 HTTP redirects with `HEAD`, stripping `Authorization` if the
/// redirect crosses to a different host (e.g. `huggingface.co` -> signed CDN/S3 URL).
async fn resolve_range_target(
    url: &str,
    auth_bearer: Option<&str>,
) -> Result<Option<ResolvedRangeTarget>> {
    let no_redir = Client::builder()
        .user_agent(concat!("bared/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;

    let orig_url = Url::parse(url)?;
    let orig_host = orig_url.host_str().map(str::to_ascii_lowercase);
    let mut cur_url = orig_url;

    for _ in 0..=5 {
        let same_host = cur_url.host_str().map(str::to_ascii_lowercase) == orig_host;
        let mut req = no_redir.head(cur_url.clone());
        if same_host
            && let Some(tok) = auth_bearer
        {
            req = req.bearer_auth(tok);
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(_) => return Ok(None),
        };

        if resp.status().is_redirection() {
            let Some(loc) = resp.headers().get(header::LOCATION) else {
                return Ok(None);
            };
            let loc_str = loc.to_str().unwrap_or_default();
            cur_url = cur_url.join(loc_str)?;
            continue;
        }

        if !resp.status().is_success() {
            return Ok(None);
        }

        let total_size = resp
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let accepts_ranges = resp
            .headers()
            .get(header::ACCEPT_RANGES)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_ascii_lowercase().contains("bytes"))
            .unwrap_or(false);

        return Ok(Some(ResolvedRangeTarget {
            final_url: cur_url,
            send_auth: same_host && auth_bearer.is_some(),
            total_size,
            accepts_ranges,
        }));
    }

    Ok(None)
}

#[cfg(unix)]
fn write_chunk_at(file: &std::fs::File, data: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(data, offset)
}

#[cfg(not(unix))]
fn write_chunk_at(file: &std::fs::File, data: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(data)
}

/// Download a URL into the CAS, automatically using parallel HTTP `Range`
/// requests + pre-allocated `pwrite` when the server advertises `Accept-Ranges: bytes`
/// and the blob is large enough. Falls back transparently to single-stream download.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn download_url_to_cas(
    http: &Client,
    url: &str,
    auth_bearer: Option<&str>,
    store: &Store,
    expected_digest: Option<&str>,
    label: &str,
    expected_size: Option<u64>,
    progress: Option<&ProgressTx>,
) -> Result<(String, u64, PathBuf)> {
    download_url_to_cas_with_threshold(
        http,
        url,
        auth_bearer,
        store,
        expected_digest,
        label,
        expected_size,
        progress,
        MIN_PARALLEL_BYTES,
        parallel_chunk_bytes(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn download_url_to_cas_with_threshold(
    http: &Client,
    url: &str,
    auth_bearer: Option<&str>,
    store: &Store,
    expected_digest: Option<&str>,
    label: &str,
    expected_size: Option<u64>,
    progress: Option<&ProgressTx>,
    min_parallel_bytes: u64,
    chunk_bytes: u64,
) -> Result<(String, u64, PathBuf)> {
    let concurrency = parallel_concurrency();
    if concurrency > 1
        && let Some(target) = resolve_range_target(url, auth_bearer).await?
        && target.accepts_ranges
        && target.total_size >= min_parallel_bytes
    {
        let done = download_range_parallel_to_cas(
            http,
            &target,
            auth_bearer,
            store,
            expected_digest,
            label,
            progress,
            concurrency,
            chunk_bytes,
        )
        .await?;
        if let Some(done) = done {
            return Ok(done);
        }
    }

    // Fallback: single-stream GET (handles small files or servers without Range support).
    let mut req = http.get(url);
    if let Some(tok) = auth_bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    stream_response_to_cas(resp, store, expected_digest, label, expected_size, progress).await
}

/// Why a single `Range` request could not be used.
enum RangeError {
    /// The server does not honour ranges correctly; the whole file must be
    /// fetched with a single plain GET instead.
    Unsupported(String),
    /// Transient failure; the chunk may be requested again.
    Retry {
        error: anyhow::Error,
        wait: Option<Duration>,
    },
    Fatal(anyhow::Error),
}

/// Parse `Content-Range: bytes <start>-<end>/<total>`. An unknown total (`*`) is
/// rejected because the file size could not be checked.
fn parse_content_range(value: &str) -> Option<(u64, u64, u64)> {
    let (unit, rest) = value.trim().split_once(' ')?;
    if !unit.eq_ignore_ascii_case("bytes") {
        return None;
    }
    let (range, total) = rest.trim().split_once('/')?;
    let (start, end) = range.split_once('-')?;
    Some((
        start.trim().parse().ok()?,
        end.trim().parse().ok()?,
        total.trim().parse().ok()?,
    ))
}

/// Fetch one inclusive byte range into `file`. Requires `206` with a matching
/// `Content-Range`, and never writes outside the requested range.
async fn fetch_range(
    http: &Client,
    url: &Url,
    bearer: Option<&str>,
    file: &Arc<std::fs::File>,
    (start, end): (u64, u64),
    total_size: u64,
    on_bytes: &(dyn Fn(u64) + Sync),
) -> std::result::Result<(), RangeError> {
    let retry = |error: anyhow::Error| RangeError::Retry { error, wait: None };
    let mut req = http
        .get(url.clone())
        .header(header::RANGE, format!("bytes={start}-{end}"));
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await.map_err(|e| retry(e.into()))?;

    let status = resp.status();
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
        let wait = resp
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .map(|secs| Duration::from_secs(secs.min(15)));
        return Err(RangeError::Retry {
            error: anyhow::anyhow!("HTTP {status} for bytes {start}-{end}"),
            wait,
        });
    }
    if status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(RangeError::Unsupported(format!(
            "HTTP {status} instead of 206"
        )));
    }
    if status != reqwest::StatusCode::PARTIAL_CONTENT {
        let body = resp.text().await.unwrap_or_default();
        return Err(RangeError::Fatal(anyhow::anyhow!(
            "HTTP {status} while fetching bytes {start}-{end}: {body}"
        )));
    }

    let content_range = resp
        .headers()
        .get(header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if parse_content_range(content_range) != Some((start, end, total_size)) {
        return Err(RangeError::Unsupported(format!(
            "requested bytes {start}-{end}/{total_size}, got Content-Range '{content_range}'"
        )));
    }

    let expected_len = end - start + 1;
    let mut written: u64 = 0;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| retry(e.into()))?;
        let len = chunk.len() as u64;
        if written + len > expected_len {
            return Err(RangeError::Unsupported(format!(
                "server sent more than the {expected_len} bytes requested"
            )));
        }
        let file = Arc::clone(file);
        let offset = start + written;
        tokio::task::spawn_blocking(move || write_chunk_at(&file, &chunk, offset))
            .await
            .map_err(|e| RangeError::Fatal(e.into()))?
            .map_err(|e| RangeError::Fatal(e.into()))?;
        written += len;
        on_bytes(len);
    }
    if written != expected_len {
        return Err(retry(anyhow::anyhow!(
            "short range read for bytes {start}-{end}: expected {expected_len}, got {written}"
        )));
    }
    Ok(())
}

/// Returns `Ok(None)` when the server does not honour ranges correctly, in which
/// case nothing is committed and the caller must download the file whole.
#[allow(clippy::too_many_arguments)]
async fn download_range_parallel_to_cas(
    http: &Client,
    target: &ResolvedRangeTarget,
    auth_bearer: Option<&str>,
    store: &Store,
    expected_digest: Option<&str>,
    label: &str,
    progress: Option<&ProgressTx>,
    concurrency: usize,
    chunk_bytes: u64,
) -> Result<Option<(String, u64, PathBuf)>> {
    let total_size = target.total_size;
    let dig_label = expected_digest.unwrap_or("").to_string();

    tracing::info!(
        label,
        total_size,
        concurrency,
        chunk_mb = chunk_bytes / (1024 * 1024),
        "starting parallel HTTP Range download"
    );

    emit(
        progress,
        PullEvent::Layer {
            label: label.to_string(),
            digest: dig_label.clone(),
            downloaded: 0,
            total: total_size,
            cached: false,
            done: false,
        },
    );

    let tmp_path = store.tmp_dir().join(format!("dl-{}.part", uuid_hex()));
    let std_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)
        .with_context(|| format!("create temp file {}", tmp_path.display()))?;
    std_file
        .set_len(total_size)
        .with_context(|| format!("pre-allocate {} bytes at {}", total_size, tmp_path.display()))?;
    let file = Arc::new(std_file);

    let mut ranges = Vec::new();
    let mut start: u64 = 0;
    while start < total_size {
        let end = (start + chunk_bytes - 1).min(total_size - 1);
        ranges.push((start, end));
        start = end + 1;
    }

    let downloaded = Arc::new(AtomicU64::new(0));
    let last_emit = Arc::new(std::sync::Mutex::new(Instant::now()));
    let final_url = target.final_url.clone();
    let bearer = if target.send_auth {
        auth_bearer.map(ToOwned::to_owned)
    } else {
        None
    };

    let fetch_res = futures_util::stream::iter(ranges)
        .map(|(range_start, range_end)| {
            let http = http.clone();
            let url = final_url.clone();
            let bearer = bearer.clone();
            let file = Arc::clone(&file);
            let downloaded = Arc::clone(&downloaded);
            let last_emit = Arc::clone(&last_emit);
            let progress = progress.cloned();
            let label = label.to_string();
            let dig_label = dig_label.clone();

            async move {
                let mut attempt = 0u32;
                loop {
                    let chunk_bytes = AtomicU64::new(0);
                    let on_bytes = |len: u64| {
                        chunk_bytes.fetch_add(len, Ordering::Relaxed);
                        let total_dl = downloaded.fetch_add(len, Ordering::Relaxed) + len;
                        let Some(ref tx) = progress else { return };
                        {
                            let mut guard = last_emit.lock().unwrap();
                            if guard.elapsed() < Duration::from_millis(80) {
                                return;
                            }
                            *guard = Instant::now();
                        }
                        emit(
                            Some(tx),
                            PullEvent::Layer {
                                label: label.clone(),
                                digest: dig_label.clone(),
                                downloaded: total_dl,
                                total: total_size,
                                cached: false,
                                done: false,
                            },
                        );
                    };
                    let res = fetch_range(
                        &http,
                        &url,
                        bearer.as_deref(),
                        &file,
                        (range_start, range_end),
                        total_size,
                        &on_bytes,
                    )
                    .await;
                    match res {
                        Err(RangeError::Retry { error, wait }) if attempt < 3 => {
                            downloaded
                                .fetch_sub(chunk_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
                            tracing::warn!(attempt, %error, "retrying range chunk");
                            let backoff = Duration::from_millis(250 * (1 << attempt));
                            tokio::time::sleep(wait.unwrap_or(backoff)).await;
                            attempt += 1;
                        }
                        other => return other,
                    }
                }
            }
        })
        .buffer_unordered(concurrency)
        .try_collect::<Vec<()>>()
        .await;

    drop(file);
    if let Err(e) = fetch_res {
        let _ = std::fs::remove_file(&tmp_path);
        return match e {
            RangeError::Unsupported(reason) => {
                tracing::warn!(label, %reason, "range download unusable; using a single download");
                Ok(None)
            }
            RangeError::Retry { error, .. } | RangeError::Fatal(error) => Err(error),
        };
    }

    // Compute SHA-256 sequentially over the completed NVMe/page-cache file.
    let hash_path = tmp_path.clone();
    let digest = tokio::task::spawn_blocking(move || -> Result<String> {
        let mut f = std::fs::File::open(&hash_path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
    })
    .await??;

    let final_path = store.commit_temp_file(&tmp_path, &digest, expected_digest)?;
    emit(
        progress,
        PullEvent::Layer {
            label: label.to_string(),
            digest: digest.clone(),
            downloaded: total_size,
            total: total_size,
            cached: false,
            done: true,
        },
    );
    Ok(Some((digest, total_size, final_path)))
}

fn uuid_hex() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{now:x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, Method, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;

    const LEN: usize = 512 * 1024;
    const CHUNK: u64 = 64 * 1024;

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Correct,
        IgnoresRange,
        WrongOffset,
        WrongTotal,
        TooLong,
        FlakyOnce,
    }

    struct Srv {
        data: Vec<u8>,
        mode: Mode,
        ranged: AtomicU64,
        plain: AtomicU64,
    }

    async fn blob(State(srv): State<Arc<Srv>>, method: Method, headers: HeaderMap) -> Response {
        let len = srv.data.len();
        let whole = || {
            Response::builder()
                .header(header::ACCEPT_RANGES, "bytes")
                .header(header::CONTENT_LENGTH, len)
                .body(Body::from(srv.data.clone()))
                .unwrap()
        };
        if method == Method::HEAD {
            return whole();
        }
        let Some((start, end)) = headers
            .get(header::RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("bytes=")?.split_once('-'))
            .map(|(s, e)| (s.parse::<usize>().unwrap(), e.parse::<usize>().unwrap()))
        else {
            srv.plain.fetch_add(1, Ordering::SeqCst);
            return whole();
        };
        let nth = srv.ranged.fetch_add(1, Ordering::SeqCst);
        let partial = |s: usize, e: usize, total: usize, body: Vec<u8>| {
            Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::CONTENT_RANGE, format!("bytes {s}-{e}/{total}"))
                .body(Body::from(body))
                .unwrap()
        };
        let good = srv.data[start..=end].to_vec();
        match srv.mode {
            Mode::IgnoresRange => whole(),
            // Right size, wrong place: always serves the start of the file.
            Mode::WrongOffset => partial(0, end - start, len, srv.data[..=end - start].to_vec()),
            Mode::WrongTotal => partial(start, end, len + 1, good),
            Mode::TooLong => partial(start, end, len, [good, vec![0xff; 100]].concat()),
            Mode::FlakyOnce if nth == 0 => StatusCode::SERVICE_UNAVAILABLE.into_response(),
            Mode::Correct | Mode::FlakyOnce => partial(start, end, len, good),
        }
    }

    /// Download without an expected digest, so nothing but the range checks can
    /// catch bad data. Returns `(range requests, plain requests)`.
    async fn check(mode: Mode) -> (u64, u64) {
        // Every 4-byte word is unique, so misplaced chunks always change the data.
        let data: Vec<u8> = (0..(LEN / 4) as u32).flat_map(u32::to_le_bytes).collect();
        let srv = Arc::new(Srv {
            data,
            mode,
            ranged: AtomicU64::new(0),
            plain: AtomicU64::new(0),
        });
        let app = Router::new()
            .route("/blob", get(blob))
            .with_state(Arc::clone(&srv));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/blob", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let (digest, size, path) = download_url_to_cas_with_threshold(
            &Client::new(),
            &url,
            Some("secret-token"),
            &store,
            None,
            "test.gguf",
            None,
            None,
            CHUNK,
            CHUNK,
        )
        .await
        .unwrap();

        assert!(std::fs::read(path).unwrap() == srv.data, "content differs");
        assert_eq!(size, LEN as u64);
        assert_eq!(
            digest,
            format!("sha256:{}", hex::encode(Sha256::digest(&srv.data)))
        );
        assert_eq!(std::fs::read_dir(store.tmp_dir()).unwrap().count(), 0);
        (
            srv.ranged.load(Ordering::SeqCst),
            srv.plain.load(Ordering::SeqCst),
        )
    }

    #[tokio::test]
    async fn parallel_download_reassembles_many_chunks() {
        assert_eq!(check(Mode::Correct).await, (LEN as u64 / CHUNK, 0));
    }

    #[tokio::test]
    async fn transient_error_retries_only_that_chunk() {
        assert_eq!(check(Mode::FlakyOnce).await, (LEN as u64 / CHUNK + 1, 0));
    }

    #[tokio::test]
    async fn bad_range_servers_fall_back_to_one_plain_download() {
        for mode in [
            Mode::IgnoresRange,
            Mode::WrongOffset,
            Mode::WrongTotal,
            Mode::TooLong,
        ] {
            let (ranged, plain) = check(mode).await;
            assert_eq!(plain, 1);
            // No chunk may be retried against a server that mishandles ranges.
            assert!(ranged <= LEN as u64 / CHUNK, "{ranged} range requests");
        }
    }

    #[test]
    fn content_range_parsing_is_strict() {
        assert_eq!(parse_content_range("bytes 5-9/100"), Some((5, 9, 100)));
        for bad in ["", "bytes 5-9/*", "bytes */100", "items 5-9/100", "5-9/100"] {
            assert_eq!(parse_content_range(bad), None, "{bad}");
        }
    }
}
