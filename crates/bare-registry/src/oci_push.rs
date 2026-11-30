use anyhow::{Context, Result, bail};
use bare_spec::{Descriptor, ImageIndex, PushResponse, media_types};
use bare_store::Store;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::{Client, StatusCode, header};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use tracing::info;

use crate::oci_scheme;

#[derive(Debug, Deserialize)]
struct BearerTokenResponse {
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    access_token: Option<String>,
}

/// Push one or more local images to an OCI Distribution v2 registry (GHCR, Docker Hub, Zot, etc.).
///
/// When pushing multiple sources (e.g. `darwin/arm64` + `linux/amd64`), uploads each platform's
/// blobs and manifest by digest, then publishes a multi-arch OCI Image Index at `reference`.
pub async fn push_oci(
    http: &Client,
    store: &Store,
    sources: &[String],
    registry: &str,
    repository: &str,
    reference: &str,
    merge: bool,
) -> Result<PushResponse> {
    let scheme = oci_scheme(registry);
    let base = format!("{scheme}://{registry}");
    let mut token = resolve_push_token(http, &base, repository).await?;

    let mut uploaded_digests: HashSet<String> = HashSet::new();
    let mut blobs_uploaded = 0usize;
    let mut index_entries: Vec<Descriptor> = if merge {
        fetch_existing_oci_index(http, &base, repository, reference, token.as_deref()).await
    } else {
        Vec::new()
    };
    let mut last_manifest_digest = String::new();

    for src_ref in sources {
        let (_rec, manifest, config) = store.load_manifest_and_config(src_ref)?;

        // 1. Upload config + layer blobs (skip if already on registry or already uploaded)
        let mut all_digests = vec![(manifest.config.digest.clone(), manifest.config.size)];
        for l in &manifest.layers {
            all_digests.push((l.digest.clone(), l.size));
        }

        for (digest, size) in all_digests {
            if !uploaded_digests.insert(digest.clone()) {
                continue;
            }
            if blob_exists(http, &base, repository, &digest, token.as_deref()).await? {
                continue;
            }
            let local_path = store.blob_path(&digest)?;
            upload_blob(
                http,
                &base,
                repository,
                &digest,
                size,
                &local_path,
                &mut token,
            )
            .await?;
            blobs_uploaded += 1;
        }

        // 2. Push per-platform manifest
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_digest = sha256_prefixed(&manifest_bytes);
        let will_publish_index = merge || sources.len() > 1;
        let manifest_ref = if will_publish_index {
            manifest_digest.clone()
        } else {
            reference.to_string()
        };

        put_manifest(
            http,
            &base,
            repository,
            &manifest_ref,
            media_types::OCI_IMAGE_MANIFEST,
            manifest_bytes.clone(),
            token.as_deref(),
        )
        .await?;

        index_entries.retain(|m| {
            m.platform
                .as_ref()
                .is_none_or(|p| !p.matches_base(&config.platform))
        });
        index_entries.push(Descriptor {
            media_type: media_types::OCI_IMAGE_MANIFEST.into(),
            digest: manifest_digest.clone(),
            size: manifest_bytes.len() as u64,
            platform: Some(config.platform),
            annotations: BTreeMap::new(),
        });
        last_manifest_digest = manifest_digest;
    }

    // 3. If >1 source or merging, publish multi-arch OCI Image Index at `reference`
    let final_digest = if merge || sources.len() > 1 {
        let index = ImageIndex {
            schema_version: 2,
            media_type: media_types::OCI_IMAGE_INDEX.into(),
            manifests: index_entries,
            annotations: BTreeMap::new(),
        };
        let index_bytes = serde_json::to_vec(&index)?;
        let index_digest = sha256_prefixed(&index_bytes);
        put_manifest(
            http,
            &base,
            repository,
            reference,
            media_types::OCI_IMAGE_INDEX,
            index_bytes,
            token.as_deref(),
        )
        .await?;
        index_digest
    } else {
        last_manifest_digest
    };

    Ok(PushResponse {
        destination: format!("oci://{registry}/{repository}:{reference}"),
        digest: final_digest,
        manifests_pushed: sources.len(),
        blobs_uploaded,
    })
}

async fn resolve_push_token(http: &Client, base: &str, repository: &str) -> Result<Option<String>> {
    // Probe /v2/ to see if Bearer auth is required
    let probe = http.get(format!("{base}/v2/")).send().await?;
    if probe.status().is_success() {
        return Ok(None);
    }
    if probe.status() != StatusCode::UNAUTHORIZED {
        return Ok(None);
    }

    let www_auth = match probe
        .headers()
        .get(header::WWW_AUTHENTICATE)
        .and_then(|v| v.to_str().ok())
    {
        Some(v) => v,
        None => return Ok(None),
    };

    let params = www_auth
        .strip_prefix("Bearer ")
        .context("unsupported OCI auth scheme (expected Bearer)")?;
    let mut realm = None;
    let mut service = None;
    for part in params.split(',') {
        let part = part.trim();
        if let Some((k, v)) = part.split_once('=') {
            let v = v.trim_matches('"');
            match k.trim() {
                "realm" => realm = Some(v),
                "service" => service = Some(v),
                _ => {}
            }
        }
    }
    let realm = realm.context("Bearer challenge missing realm")?;
    let mut url = format!("{realm}?scope=repository:{repository}:pull,push");
    if let Some(s) = service {
        url.push_str(&format!("&service={s}"));
    }

    let mut req = http.get(&url);
    if let Ok(pat) = std::env::var("OCI_TOKEN").or_else(|_| std::env::var("GITHUB_TOKEN")) {
        let user = std::env::var("OCI_USERNAME").unwrap_or_else(|_| "token".into());
        let basic = B64.encode(format!("{user}:{}", pat.trim()));
        req = req.header(header::AUTHORIZATION, format!("Basic {basic}"));
    }

    let parsed: BearerTokenResponse = req.send().await?.error_for_status()?.json().await?;
    Ok(parsed.token.or(parsed.access_token))
}

async fn blob_exists(
    http: &Client,
    base: &str,
    repository: &str,
    digest: &str,
    token: Option<&str>,
) -> Result<bool> {
    let url = format!("{base}/v2/{repository}/blobs/{digest}");
    let mut req = http.head(&url);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let resp = req.send().await?;
    Ok(resp.status() == StatusCode::OK)
}

async fn upload_blob(
    http: &Client,
    base: &str,
    repository: &str,
    digest: &str,
    size: u64,
    local_path: &std::path::Path,
    token: &mut Option<String>,
) -> Result<()> {
    let start_url = format!("{base}/v2/{repository}/blobs/uploads/");
    let mut start_req = http.post(&start_url);
    if let Some(t) = token.as_deref() {
        start_req = start_req.bearer_auth(t);
    }
    let start_resp = start_req.send().await?;
    if !start_resp.status().is_success() && start_resp.status() != StatusCode::ACCEPTED {
        let st = start_resp.status();
        let body = start_resp.text().await.unwrap_or_default();
        bail!("OCI blob upload init failed ({st}): {body}");
    }

    let loc = start_resp
        .headers()
        .get(header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .context("OCI upload init response missing Location header")?;

    let upload_base = if loc.starts_with("http://") || loc.starts_with("https://") {
        loc.to_string()
    } else {
        format!("{base}{loc}")
    };
    let sep = if upload_base.contains('?') { '&' } else { '?' };
    let put_url = format!("{upload_base}{sep}digest={digest}");

    info!(%digest, size, "uploading blob to OCI registry");
    let file = tokio::fs::File::open(local_path).await?;
    let mut put_req = http
        .put(&put_url)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CONTENT_LENGTH, size)
        .body(reqwest::Body::from(file));
    if let Some(t) = token.as_deref() {
        put_req = put_req.bearer_auth(t);
    }
    let put_resp = put_req.send().await?;
    if !put_resp.status().is_success() {
        let st = put_resp.status();
        let body = put_resp.text().await.unwrap_or_default();
        bail!("OCI blob PUT failed ({st}): {body}");
    }
    Ok(())
}

async fn put_manifest(
    http: &Client,
    base: &str,
    repository: &str,
    reference: &str,
    media_type: &str,
    body: Vec<u8>,
    token: Option<&str>,
) -> Result<()> {
    let url = format!("{base}/v2/{repository}/manifests/{reference}");
    info!(%repository, %reference, %media_type, "pushing OCI manifest");
    let mut req = http
        .put(&url)
        .header(header::CONTENT_TYPE, media_type)
        .body(body);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        let st = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("OCI manifest PUT failed ({st}): {text}");
    }
    Ok(())
}

fn sha256_prefixed(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("sha256:{}", hex::encode(h.finalize()))
}

async fn fetch_existing_oci_index(
    http: &Client,
    base: &str,
    repository: &str,
    reference: &str,
    token: Option<&str>,
) -> Vec<Descriptor> {
    let url = format!("{base}/v2/{repository}/manifests/{reference}");
    let mut req = http
        .get(&url)
        .header(header::ACCEPT, media_types::OCI_IMAGE_INDEX);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    match req.send().await {
        Ok(resp) if resp.status().is_success() => resp
            .json::<ImageIndex>()
            .await
            .map(|idx| idx.manifests)
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}
