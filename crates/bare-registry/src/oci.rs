use anyhow::{Context, Result, bail};
use bare_spec::{
    ImageIndex, ImageManifest, ImageRecord, Platform, PullEvent, VmConfig, media_types,
};
use bare_store::Store;
use reqwest::{Client, StatusCode, header};
use serde::Deserialize;
use tracing::info;

use crate::{ProgressTx, emit, stream_response_to_cas};

#[derive(Debug, Deserialize)]
struct BearerTokenResponse {
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    access_token: Option<String>,
}

/// Pull an OCI-compatible bare-metal VM image (supporting multi-arch OCI Image Indexes).
#[allow(clippy::too_many_arguments)]
pub async fn pull_oci(
    http: &Client,
    store: &Store,
    canonical_ref: &str,
    registry: &str,
    repository: &str,
    reference: &str,
    target_platform: &Platform,
    progress: Option<&ProgressTx>,
) -> Result<ImageRecord> {
    let accept = format!(
        "{}, {}",
        media_types::OCI_IMAGE_INDEX,
        media_types::OCI_IMAGE_MANIFEST
    );
    let scheme = crate::oci_scheme(registry);
    let manifest_url = format!("{scheme}://{registry}/v2/{repository}/manifests/{reference}");
    info!(%registry, %repository, %reference, "fetching OCI manifest");

    let (token, resp) = get_with_bearer(http, &manifest_url, Some(&accept), None).await?;
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp.bytes().await?;

    let manifest: ImageManifest = if content_type.contains("image.index")
        || serde_json::from_slice::<ImageIndex>(&body)
            .map(|idx| !idx.manifests.is_empty())
            .unwrap_or(false)
    {
        let index: ImageIndex = serde_json::from_slice(&body)?;
        let selected = index
            .select_for_platform(target_platform)
            .with_context(|| {
                format!(
                    "OCI index for {registry}/{repository}:{reference} has no manifest for {target_platform}"
                )
            })?;
        info!(
            platform = %target_platform,
            digest = %selected.digest,
            "resolved platform manifest from OCI index"
        );
        let plat_url = format!(
            "{scheme}://{registry}/v2/{repository}/manifests/{}",
            selected.digest
        );
        let (_, plat_resp) =
            get_with_bearer(http, &plat_url, Some(media_types::OCI_IMAGE_MANIFEST), token.as_deref())
                .await?;
        plat_resp.json().await?
    } else {
        serde_json::from_slice(&body)?
    };

    // Fetch config blob
    if !store.has_blob(&manifest.config.digest) {
        let cfg_url = format!(
            "{scheme}://{registry}/v2/{repository}/blobs/{}",
            manifest.config.digest
        );
        let (_, resp) = get_with_bearer(http, &cfg_url, None, token.as_deref()).await?;
        stream_response_to_cas(
            resp,
            store,
            Some(&manifest.config.digest),
            "config",
            Some(manifest.config.size),
            progress,
        )
        .await?;
    }

    // Fetch layer blobs
    for layer in &manifest.layers {
        let label = layer
            .role()
            .map(ToOwned::to_owned)
            .or_else(|| layer.filename().map(ToOwned::to_owned))
            .unwrap_or_else(|| layer.digest.chars().take(19).collect());
        if store.has_blob(&layer.digest) {
            emit(
                progress,
                PullEvent::Layer {
                    label,
                    digest: layer.digest.clone(),
                    downloaded: layer.size,
                    total: layer.size,
                    cached: true,
                    done: true,
                },
            );
            continue;
        }
        let blob_url = format!("{scheme}://{registry}/v2/{repository}/blobs/{}", layer.digest);
        info!(digest = %layer.digest, size = layer.size, "downloading OCI layer blob");
        let (_, resp) = get_with_bearer(http, &blob_url, None, token.as_deref()).await?;
        stream_response_to_cas(
            resp,
            store,
            Some(&layer.digest),
            &label,
            Some(layer.size),
            progress,
        )
        .await?;
    }

    let config: VmConfig = store.read_json(&manifest.config.digest)?;
    let (manifest_digest, _) = store.put_json(&manifest)?;
    store.register_image(canonical_ref, &manifest, &manifest_digest, &config)
}

async fn get_with_bearer(
    http: &Client,
    url: &str,
    accept: Option<&str>,
    existing_token: Option<&str>,
) -> Result<(Option<String>, reqwest::Response)> {
    let mut req = http.get(url);
    if let Some(a) = accept {
        req = req.header(header::ACCEPT, a);
    }
    if let Some(tok) = existing_token {
        req = req.bearer_auth(tok);
    }

    let resp = req.send().await?;
    if resp.status() != StatusCode::UNAUTHORIZED {
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("OCI registry returned HTTP {status} for {url}: {text}");
        }
        return Ok((existing_token.map(ToOwned::to_owned), resp));
    }

    let www_auth = resp
        .headers()
        .get(header::WWW_AUTHENTICATE)
        .and_then(|v| v.to_str().ok())
        .context("OCI registry returned 401 without WWW-Authenticate header")?;

    let token = exchange_bearer_token(http, www_auth).await?;
    let mut retry = http.get(url).bearer_auth(&token);
    if let Some(a) = accept {
        retry = retry.header(header::ACCEPT, a);
    }
    let retry_resp = retry.send().await?;
    if !retry_resp.status().is_success() {
        let status = retry_resp.status();
        let text = retry_resp.text().await.unwrap_or_default();
        bail!("OCI registry returned HTTP {status} after auth for {url}: {text}");
    }
    Ok((Some(token), retry_resp))
}

async fn exchange_bearer_token(http: &Client, www_auth: &str) -> Result<String> {
    let params = www_auth
        .strip_prefix("Bearer ")
        .context("unsupported WWW-Authenticate scheme (expected Bearer)")?;
    let mut realm = None;
    let mut service = None;
    let mut scope = None;

    for part in params.split(',') {
        let part = part.trim();
        if let Some((k, v)) = part.split_once('=') {
            let v = v.trim_matches('"');
            match k.trim() {
                "realm" => realm = Some(v),
                "service" => service = Some(v),
                "scope" => scope = Some(v),
                _ => {}
            }
        }
    }

    let realm = realm.context("Bearer challenge missing realm")?;
    let mut url = format!("{realm}?");
    if let Some(s) = service {
        url.push_str(&format!("service={s}&"));
    }
    if let Some(sc) = scope {
        url.push_str(&format!("scope={sc}"));
    }

    let parsed: BearerTokenResponse = http
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    parsed
        .token
        .or(parsed.access_token)
        .context("Bearer token response missing token field")
}
