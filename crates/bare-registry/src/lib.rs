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
) -> Result<(String, u64, PathBuf)> {
    let concurrency = parallel_concurrency();
    if concurrency > 1
        && let Some(target) = resolve_range_target(url, auth_bearer).await?
        && target.accepts_ranges
        && target.total_size >= min_parallel_bytes
    {
        return download_range_parallel_to_cas(
            http,
            &target,
            auth_bearer,
            store,
            expected_digest,
            label,
            progress,
            concurrency,
            parallel_chunk_bytes(),
        )
        .await;
    }

    // Fallback: single-stream GET (handles small files or servers without Range support).
    let mut req = http.get(url);
    if let Some(tok) = auth_bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    stream_response_to_cas(resp, store, expected_digest, label, expected_size, progress).await
}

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
) -> Result<(String, u64, PathBuf)> {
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
                let expected_len = range_end - range_start + 1;
                let range_hdr = format!("bytes={range_start}-{range_end}");

                for attempt in 0..4u32 {
                    let mut req = http.get(url.clone()).header(header::RANGE, &range_hdr);
                    if let Some(ref tok) = bearer {
                        req = req.bearer_auth(tok);
                    }
                    let resp = match req.send().await {
                        Ok(r) => r,
                        Err(e) if attempt < 3 => {
                            tokio::time::sleep(Duration::from_millis(250 * (1 << attempt))).await;
                            tracing::warn!(attempt, %e, "retrying range chunk");
                            continue;
                        }
                        Err(e) => return Err(anyhow::Error::from(e)),
                    };

                    let status = resp.status();
                    if (status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error())
                        && attempt < 3
                    {
                        let wait_secs = resp
                            .headers()
                            .get(header::RETRY_AFTER)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.parse::<u64>().ok())
                            .unwrap_or(1 << attempt)
                            .min(15);
                        tokio::time::sleep(Duration::from_secs(wait_secs)).await;
                        continue;
                    }

                    if status != reqwest::StatusCode::PARTIAL_CONTENT && !status.is_success() {
                        let body = resp.text().await.unwrap_or_default();
                        bail!("HTTP {status} while fetching {range_hdr}: {body}");
                    }

                    let mut offset = range_start;
                    let mut written: u64 = 0;
                    let mut stream = resp.bytes_stream();
                    while let Some(chunk) = stream.next().await {
                        let chunk = chunk?;
                        let len = chunk.len() as u64;
                        let f_clone = Arc::clone(&file);
                        let write_off = offset;
                        tokio::task::spawn_blocking(move || {
                            write_chunk_at(&f_clone, &chunk, write_off)
                        })
                        .await??;
                        offset += len;
                        written += len;

                        let total_dl = downloaded.fetch_add(len, Ordering::Relaxed) + len;
                        if let Some(ref tx) = progress {
                            let should_emit = {
                                let mut guard = last_emit.lock().unwrap();
                                if guard.elapsed() >= Duration::from_millis(80) {
                                    *guard = Instant::now();
                                    true
                                } else {
                                    false
                                }
                            };
                            if should_emit {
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
                            }
                        }
                    }

                    if written != expected_len {
                        if attempt < 3 {
                            downloaded.fetch_sub(written, Ordering::Relaxed);
                            tokio::time::sleep(Duration::from_millis(250 * (1 << attempt))).await;
                            continue;
                        }
                        bail!(
                            "short range read for {range_hdr}: expected {expected_len}, got {written}"
                        );
                    }
                    return Ok::<(), anyhow::Error>(());
                }

                bail!("exhausted retries for {range_hdr}")
            }
        })
        .buffer_unordered(concurrency)
        .try_collect::<Vec<()>>()
        .await;

    drop(file);
    if let Err(e) = fetch_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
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
    Ok((digest, total_size, final_path))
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
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;

    #[tokio::test]
    async fn parallel_range_download_matches_sha256() {
        let payload: Vec<u8> = (0..(512 * 1024)).map(|i| (i % 251) as u8).collect();
        let expected_sha = format!("sha256:{}", hex::encode(Sha256::digest(&payload)));
        let state = Arc::new(payload);

        let app = Router::new()
            .route(
                "/blob",
                get(|State(data): State<Arc<Vec<u8>>>, headers: HeaderMap| async move {
                    let len = data.len();
                    if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                        && let Some(spec) = range_val.strip_prefix("bytes=")
                        && let Some((s, e)) = spec.split_once('-')
                    {
                        let start: usize = s.parse().unwrap();
                        let end: usize = e.parse::<usize>().unwrap().min(len - 1);
                        let slice = data[start..=end].to_vec();
                        return Response::builder()
                            .status(StatusCode::PARTIAL_CONTENT)
                            .header(header::ACCEPT_RANGES, "bytes")
                            .header(header::CONTENT_LENGTH, slice.len().to_string())
                            .header(
                                header::CONTENT_RANGE,
                                format!("bytes {start}-{end}/{len}"),
                            )
                            .body(Body::from(slice))
                            .unwrap();
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::ACCEPT_RANGES, "bytes")
                        .header(header::CONTENT_LENGTH, len.to_string())
                        .body(Body::from((*data).clone()))
                        .unwrap()
                        .into_response()
                }),
            )
            .with_state(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let tmp = tempfile::tempdir().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let http = Client::new();
        let url = format!("http://{addr}/blob");

        let (digest, size, path) = download_url_to_cas_with_threshold(
            &http,
            &url,
            Some("secret-token"),
            &store,
            Some(&expected_sha),
            "test.gguf",
            None,
            None,
            64 * 1024, // trigger parallel range path on 512 KiB test blob
        )
        .await
        .unwrap();

        assert_eq!(digest, expected_sha);
        assert_eq!(size, 512 * 1024);
        assert_eq!(std::fs::metadata(path).unwrap().len(), 512 * 1024);
    }
}
