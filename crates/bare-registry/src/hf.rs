use anyhow::{Context, Result, bail};
use bare_spec::{
    Descriptor, ImageIndex, ImageManifest, ImageRecord, Platform, PullEvent, VmConfig, annotations,
    media_types, roles,
};
use bare_store::Store;
use reqwest::Client;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use tracing::info;

use crate::{ProgressTx, download_url_to_cas, emit, stream_response_to_cas};

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
    size: u64,
}

pub(crate) fn resolve_hf_token() -> Option<String> {
    if let Ok(token) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
    {
        let t = token.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = std::path::PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("token");
        if let Ok(contents) = std::fs::read_to_string(p) {
            let t = contents.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn hf_auth_header(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    if let Some(token) = resolve_hf_token() {
        return req.bearer_auth(token);
    }
    req
}

#[allow(clippy::too_many_arguments)]
pub async fn pull_hf(
    http: &Client,
    store: &Store,
    canonical_ref: &str,
    repo_id: &str,
    revision: &str,
    file_or_quant: Option<&str>,
    target_platform: &Platform,
    local_kernel_path: Option<&Path>,
    model_arch_override: Option<&str>,
    progress: Option<&ProgressTx>,
) -> Result<ImageRecord> {
    let tree_url = format!("https://huggingface.co/api/models/{repo_id}/tree/{revision}");
    info!(%repo_id, %revision, "querying Hugging Face repo tree");

    let resp = hf_auth_header(http.get(&tree_url)).send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Hugging Face tree API returned HTTP {status} for {repo_id}: {body}");
    }
    let entries: Vec<HfTreeEntry> = resp.json().await?;

    // Mode A: Native `runbare` multi-arch repo (`runbare-index.json` or `runbare-manifest.json`).
    if entries.iter().any(|e| e.path == "runbare-index.json") {
        if entries.iter().any(|e| e.path == "config.json") {
            ping_hf_download_stat(http, repo_id, revision).await;
        }
        return pull_native_hf_index(
            http,
            store,
            canonical_ref,
            repo_id,
            revision,
            target_platform,
            progress,
        )
        .await;
    }
    if entries.iter().any(|e| e.path == "runbare-manifest.json") {
        if entries.iter().any(|e| e.path == "config.json") {
            ping_hf_download_stat(http, repo_id, revision).await;
        }
        return pull_native_hf_manifest(
            http,
            store,
            canonical_ref,
            repo_id,
            revision,
            "runbare-manifest.json",
            progress,
        )
        .await;
    }

    // Mode B: Standard Hugging Face GGUF repository.
    let gguf_files: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| e.entry_type == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .collect();

    if gguf_files.is_empty() {
        bail!(
            "no runbare-manifest.json or .gguf files found in Hugging Face repo {repo_id}@{revision}"
        );
    }

    let selected = select_gguf(&gguf_files, file_or_quant)?;
    let expected_digest = selected
        .lfs
        .as_ref()
        .map(|l| format!("sha256:{}", l.oid));
    let expected_size = selected
        .lfs
        .as_ref()
        .map(|l| l.size)
        .unwrap_or(selected.size);

    let (weights_digest, weights_size) = if let Some(ref dig) = expected_digest
        && store.has_blob(dig)
    {
        info!(file = %selected.path, digest = %dig, "using cached weights blob");
        emit(
            progress,
            PullEvent::Layer {
                label: selected.path.clone(),
                digest: dig.clone(),
                downloaded: expected_size,
                total: expected_size,
                cached: true,
                done: true,
            },
        );
        (dig.clone(), expected_size)
    } else {
        let dl_url = format!(
            "https://huggingface.co/{repo_id}/resolve/{revision}/{}",
            selected.path
        );
        info!(file = %selected.path, size = expected_size, "downloading GGUF from Hugging Face");
        let hf_token = resolve_hf_token();
        let (digest, size, _) = download_url_to_cas(
            http,
            &dl_url,
            hf_token.as_deref(),
            store,
            expected_digest.as_deref(),
            &selected.path,
            Some(expected_size),
            progress,
        )
        .await?;
        (digest, size)
    };

    let model_arch = model_arch_override
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| infer_arch(repo_id, &selected.path));
    let quant = infer_quant(&selected.path);

    let mut layers = Vec::new();

    // Optionally attach a local kernel binary (e.g. `qwen3.bin`) when pulling a raw GGUF.
    if let Some(kpath) = local_kernel_path {
        let (k_digest, k_size) = store.put_file(kpath)?;
        let mut ann = BTreeMap::new();
        ann.insert(annotations::ROLE.into(), roles::KERNEL.into());
        if let Some(name) = kpath.file_name().and_then(|s| s.to_str()) {
            ann.insert(annotations::FILENAME.into(), name.into());
        }
        layers.push(Descriptor {
            media_type: media_types::RUNBARE_KERNEL_RAW.into(),
            digest: k_digest,
            size: k_size,
            platform: None,
            annotations: ann,
        });
    }

    let mut w_ann = BTreeMap::new();
    w_ann.insert(annotations::ROLE.into(), roles::WEIGHTS.into());
    w_ann.insert(annotations::ARCH.into(), model_arch.clone());
    w_ann.insert(annotations::FILENAME.into(), selected.path.clone());
    layers.push(Descriptor {
        media_type: media_types::RUNBARE_WEIGHTS_GGUF.into(),
        digest: weights_digest,
        size: weights_size,
        platform: None,
        annotations: w_ann,
    });

    let config = VmConfig {
        platform: target_platform.clone(),
        model_arch,
        quant,
        ..VmConfig::default()
    };
    let (cfg_digest, cfg_size) = store.put_json(&config)?;

    let manifest = ImageManifest {
        schema_version: 2,
        media_type: media_types::OCI_IMAGE_MANIFEST.into(),
        config: Descriptor {
            media_type: media_types::RUNBARE_CONFIG.into(),
            digest: cfg_digest,
            size: cfg_size,
            platform: None,
            annotations: BTreeMap::new(),
        },
        layers,
        annotations: BTreeMap::new(),
    };
    let (manifest_digest, _) = store.put_json(&manifest)?;
    store.register_image(canonical_ref, &manifest, &manifest_digest, &config)
}

/// Best-effort `HEAD` request to root `config.json` so Hugging Face Hub
/// counts native `runbare` pulls in model download stats.
async fn ping_hf_download_stat(http: &Client, repo_id: &str, revision: &str) {
    let url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/config.json");
    let _ = hf_auth_header(http.head(&url)).send().await;
}

async fn pull_native_hf_index(
    http: &Client,
    store: &Store,
    canonical_ref: &str,
    repo_id: &str,
    revision: &str,
    target_platform: &Platform,
    progress: Option<&ProgressTx>,
) -> Result<ImageRecord> {
    let url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/runbare-index.json");
    let index: ImageIndex = hf_auth_header(http.get(&url))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let desc = index.select_for_platform(target_platform).with_context(|| {
        format!("no manifest in {repo_id} matches platform {target_platform}")
    })?;
    let manifest_file = desc
        .filename()
        .with_context(|| format!("index entry {} missing filename annotation", desc.digest))?;

    pull_native_hf_manifest(
        http,
        store,
        canonical_ref,
        repo_id,
        revision,
        manifest_file,
        progress,
    )
    .await
}

async fn pull_native_hf_manifest(
    http: &Client,
    store: &Store,
    canonical_ref: &str,
    repo_id: &str,
    revision: &str,
    manifest_file: &str,
    progress: Option<&ProgressTx>,
) -> Result<ImageRecord> {
    let url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/{manifest_file}");
    let manifest: ImageManifest = hf_auth_header(http.get(&url))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    // Download config blob
    if !store.has_blob(&manifest.config.digest) {
        let cfg_file = manifest
            .config
            .filename()
            .unwrap_or("runbare-config.json");
        let cfg_url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/{cfg_file}");
        let resp = hf_auth_header(http.get(&cfg_url)).send().await?;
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

    // Download each layer blob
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
        let filename = layer
            .filename()
            .with_context(|| format!("layer {} missing filename annotation", layer.digest))?;
        let layer_url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/{filename}");
        info!(%filename, digest = %layer.digest, "downloading layer from Hugging Face");
        let hf_token = resolve_hf_token();
        download_url_to_cas(
            http,
            &layer_url,
            hf_token.as_deref(),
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

fn select_gguf<'a>(
    files: &[&'a HfTreeEntry],
    selector: Option<&str>,
) -> Result<&'a HfTreeEntry> {
    if let Some(sel) = selector {
        // Exact filename match first
        if let Some(f) = files.iter().find(|e| e.path == sel) {
            return Ok(f);
        }
        // Case-insensitive substring match (e.g. `Q8_0`, `Q4_K_M`)
        let lower = sel.to_ascii_lowercase();
        if let Some(f) = files
            .iter()
            .find(|e| e.path.to_ascii_lowercase().contains(&lower))
        {
            return Ok(f);
        }
        let available: Vec<&str> = files.iter().map(|f| f.path.as_str()).collect();
        bail!(
            "no GGUF matching '{sel}'; available files: {}",
            available.join(", ")
        );
    }
    Ok(files[0])
}

fn infer_arch(repo_id: &str, filename: &str) -> String {
    let hay = format!("{repo_id}/{filename}").to_ascii_lowercase();
    if hay.contains("qwen3") {
        "qwen3".into()
    } else if hay.contains("qwen2") {
        "qwen2".into()
    } else if hay.contains("llama") || hay.contains("stories") {
        "llama2".into()
    } else {
        "generic".into()
    }
}

fn infer_quant(filename: &str) -> String {
    let upper = filename.to_ascii_uppercase();
    for q in ["Q4M3", "Q8M3", "Q8_0", "Q4_K_M", "Q4_K_S", "Q4_0", "FP16", "BF16"] {
        if upper.contains(q) {
            return q.to_ascii_lowercase();
        }
    }
    "gguf".into()
}
