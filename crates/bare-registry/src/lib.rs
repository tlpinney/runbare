pub mod hf;
pub mod hf_push;
pub mod oci;
pub mod oci_push;

use anyhow::{Result, bail};
use bare_spec::{ImageRecord, ImageRef, Platform, PullRequest, PushRequest, PushResponse};
use bare_store::Store;
use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use tokio::io::AsyncWriteExt;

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
        let parsed = ImageRef::parse(&req.reference)?;
        let target_platform = match &req.platform {
            Some(p) => Platform::parse(p)?,
            None => Platform::current(),
        };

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
) -> Result<(String, u64, PathBuf)> {
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        bail!("HTTP {status} while downloading blob: {body}");
    }

    let tmp_name = format!("dl-{}.part", uuid_hex());
    let tmp_path = store.tmp_dir().join(tmp_name);
    let mut file = tokio::fs::File::create(&tmp_path).await?;
    let mut stream = resp.bytes_stream();
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        total += chunk.len() as u64;
    }
    file.flush().await?;
    drop(file);

    let digest = format!("sha256:{}", hex::encode(hasher.finalize()));
    let final_path = store.commit_temp_file(&tmp_path, &digest, expected_digest)?;
    Ok((digest, total, final_path))
}

fn uuid_hex() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{now:x}")
}
