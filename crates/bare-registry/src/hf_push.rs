use anyhow::{Context, Result, bail};
use bare_spec::{Descriptor, ImageIndex, PushResponse, annotations, media_types};
use bare_store::Store;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::info;

const CHECKPOINT_MAX_AGE_SECS: u64 = 12 * 3600;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MultipartCheckpoint {
    repo_id: String,
    oid: String,
    size: u64,
    chunk_size: u64,
    completion_href: String,
    part_urls: Vec<(u64, String)>,
    completed_etags: BTreeMap<u64, String>,
    created_at_unix: u64,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn checkpoint_path(oid: &str) -> PathBuf {
    std::env::temp_dir()
        .join("runbare-lfs-resume")
        .join(format!("{oid}.json"))
}

fn load_valid_checkpoint(
    path: &Path,
    repo_id: &str,
    oid: &str,
    size: u64,
) -> Option<MultipartCheckpoint> {
    let raw = std::fs::read_to_string(path).ok()?;
    let cp: MultipartCheckpoint = serde_json::from_str(&raw).ok()?;
    let age = now_unix_secs().saturating_sub(cp.created_at_unix);
    if cp.repo_id == repo_id && cp.oid == oid && cp.size == size && age < CHECKPOINT_MAX_AGE_SECS {
        Some(cp)
    } else {
        let _ = std::fs::remove_file(path);
        None
    }
}

fn save_checkpoint(path: &Path, cp: &MultipartCheckpoint) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if let Ok(bytes) = serde_json::to_vec(cp)
        && std::fs::write(&tmp, bytes).is_ok()
    {
        let _ = std::fs::rename(&tmp, path);
    }
}

#[derive(Debug, Deserialize)]
struct LfsBatchResponse {
    #[serde(default)]
    transfer: Option<String>,
    #[serde(default)]
    objects: Vec<LfsBatchObject>,
}

#[derive(Debug, Deserialize)]
struct LfsBatchObject {
    oid: String,
    #[serde(default)]
    actions: Option<LfsActions>,
}

#[derive(Debug, Deserialize)]
struct LfsActions {
    #[serde(default)]
    upload: Option<LfsAction>,
    #[serde(default)]
    verify: Option<LfsAction>,
}

#[derive(Debug, Deserialize)]
struct LfsAction {
    href: String,
    #[serde(default)]
    header: BTreeMap<String, String>,
}

/// Push one or more local images (e.g. `darwin/arm64` + `linux/amd64`) to a Hugging Face
/// model repository using the HF LFS Batch API + NDJSON Commit API.
///
/// Produces a native multi-arch layout (`runbare-index.json`, `manifests/<os>-<arch>.json`,
/// `blobs/<sha256-short>-<filename>`) that `bare pull hf://org/repo` consumes directly.
pub async fn push_hf(
    http: &Client,
    store: &Store,
    sources: &[String],
    repo_id: &str,
    revision: &str,
    merge: bool,
    readme_override: Option<&str>,
) -> Result<PushResponse> {
    let token = crate::hf::resolve_hf_token().context(
        "Hugging Face token required (set HF_TOKEN or login to ~/.cache/huggingface/token)",
    )?;

    ensure_hf_repo(http, &token, repo_id).await?;

    let mut lfs_objects: Vec<(String, String, u64, PathBuf)> = Vec::new(); // (repo_path, hex_oid, size, local_path)
    let mut seen_oids: HashSet<String> = HashSet::new();
    let mut json_files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut index_manifests: Vec<Descriptor> = if merge {
        fetch_existing_hf_index(http, &token, repo_id, revision).await
    } else {
        Vec::new()
    };
    let mut primary_cfg: Option<bare_spec::VmConfig> = None;

    for src_ref in sources {
        let (_rec, mut manifest, config) = store.load_manifest_and_config(src_ref)?;
        if primary_cfg.is_none() {
            primary_cfg = Some(config.clone());
        }
        let plat_slug = format!("{}-{}", config.platform.os, config.platform.architecture);

        // Config JSON file
        let cfg_repo_path = format!("manifests/{plat_slug}-config.json");
        let cfg_bytes = std::fs::read(store.blob_path(&manifest.config.digest)?)?;
        manifest
            .config
            .annotations
            .insert(annotations::FILENAME.into(), cfg_repo_path.clone());
        json_files.push((cfg_repo_path, cfg_bytes));

        // Layer binary blobs (uploaded via LFS)
        for layer in &mut manifest.layers {
            let hex_oid = layer
                .digest
                .strip_prefix("sha256:")
                .context("expected sha256 layer digest")?
                .to_string();
            let orig_name = layer
                .filename()
                .unwrap_or("blob.bin")
                .rsplit('/')
                .next()
                .unwrap_or("blob.bin")
                .to_string();
            let repo_path = format!("blobs/{}-{}", &hex_oid[..12], orig_name);
            layer
                .annotations
                .insert(annotations::FILENAME.into(), repo_path.clone());

            if seen_oids.insert(format!("{repo_path}:{hex_oid}")) {
                let local_path = store.blob_path(&layer.digest)?;
                lfs_objects.push((repo_path, hex_oid, layer.size, local_path));
            }
        }

        // Per-platform manifest JSON
        let manifest_repo_path = format!("manifests/{plat_slug}.json");
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
        let manifest_digest = sha256_prefixed(&manifest_bytes);
        let mut idx_ann = BTreeMap::new();
        idx_ann.insert(annotations::FILENAME.into(), manifest_repo_path.clone());
        // Replace any existing entry for this same platform when merging
        index_manifests.retain(|m| {
            m.platform
                .as_ref()
                .is_none_or(|p| !p.matches_base(&config.platform))
        });
        index_manifests.push(Descriptor {
            media_type: media_types::OCI_IMAGE_MANIFEST.into(),
            digest: manifest_digest,
            size: manifest_bytes.len() as u64,
            platform: Some(config.platform.clone()),
            annotations: idx_ann,
        });
        json_files.push((manifest_repo_path, manifest_bytes));
    }

    // Build multi-arch `runbare-index.json`
    let index = ImageIndex {
        schema_version: 2,
        media_type: media_types::OCI_IMAGE_INDEX.into(),
        manifests: index_manifests,
        annotations: BTreeMap::new(),
    };
    let index_bytes = serde_json::to_vec_pretty(&index)?;
    let index_digest = sha256_prefixed(&index_bytes);
    json_files.push(("runbare-index.json".into(), index_bytes));

    // Root `config.json` enables Hugging Face Hub download stats tracking
    // (https://huggingface.co/docs/hub/models-download-stats).
    if let Some(cfg) = primary_cfg {
        let platforms: Vec<String> = index
            .manifests
            .iter()
            .filter_map(|m| m.platform.as_ref().map(|p| p.to_string()))
            .collect();
        let hf_cfg = json!({
            "model_type": cfg.model_arch,
            "architectures": [cfg.model_arch],
            "runbare_format": "runbare-index/v2",
            "quantization": cfg.quant,
            "max_position_embeddings": cfg.ctx_len,
            "platforms": platforms,
        });
        json_files.push(("config.json".into(), serde_json::to_vec_pretty(&hf_cfg)?));
    }

    // Attach custom or auto-generated Hugging Face Model Card (`README.md`)
    let readme_md = match readme_override {
        Some(custom) => custom.to_string(),
        None => generate_model_card(repo_id, &index),
    };
    json_files.push(("README.md".into(), readme_md.into_bytes()));

    // Step 1: Upload binary blobs via HF Git-LFS Batch API
    let mut blobs_uploaded = 0usize;
    if !lfs_objects.is_empty() {
        let batch_url = format!("https://huggingface.co/{repo_id}.git/info/lfs/objects/batch");
        let req_objects: Vec<_> = lfs_objects
            .iter()
            .map(|(_, oid, size, _)| json!({ "oid": oid, "size": size }))
            .collect();
        let raw_batch_resp = http
            .post(&batch_url)
            .bearer_auth(&token)
            .header("Accept", "application/vnd.git-lfs+json")
            .header("Content-Type", "application/vnd.git-lfs+json")
            .json(&json!({
                "operation": "upload",
                "transfers": ["multipart", "basic"],
                "objects": req_objects,
            }))
            .send()
            .await?;
        if !raw_batch_resp.status().is_success() {
            let st = raw_batch_resp.status();
            let body = raw_batch_resp.text().await.unwrap_or_default();
            bail!("HF LFS batch request failed (HTTP {st}): {body}");
        }
        let batch_resp: LfsBatchResponse = raw_batch_resp.json().await?;
        let is_multipart = batch_resp.transfer.as_deref() == Some("multipart");

        for obj in batch_resp.objects {
            if let Some(actions) = obj.actions
                && let Some(upload) = actions.upload
            {
                let (_, _, size, local_path) = lfs_objects
                    .iter()
                    .find(|(_, oid, _, _)| oid == &obj.oid)
                    .context("LFS response returned unknown oid")?;

                if is_multipart || upload.header.contains_key("chunk_size") {
                    let cp_path = checkpoint_path(&obj.oid);
                    let mut cp = if let Some(existing) =
                        load_valid_checkpoint(&cp_path, repo_id, &obj.oid, *size)
                    {
                        info!(
                            oid = %obj.oid,
                            resumed_parts = existing.completed_etags.len(),
                            total_parts = existing.part_urls.len(),
                            "resuming multipart LFS upload from saved ETag checkpoint"
                        );
                        existing
                    } else {
                        let chunk_size: u64 = upload
                            .header
                            .get("chunk_size")
                            .context("multipart LFS response missing chunk_size header")?
                            .parse()
                            .context("invalid chunk_size in multipart LFS header")?;
                        let mut part_urls: Vec<(u64, String)> = upload
                            .header
                            .iter()
                            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|n| (n, v.clone())))
                            .collect();
                        part_urls.sort_by_key(|(n, _)| *n);
                        let fresh = MultipartCheckpoint {
                            repo_id: repo_id.to_string(),
                            oid: obj.oid.clone(),
                            size: *size,
                            chunk_size,
                            completion_href: upload.href.clone(),
                            part_urls,
                            completed_etags: BTreeMap::new(),
                            created_at_unix: now_unix_secs(),
                        };
                        save_checkpoint(&cp_path, &fresh);
                        fresh
                    };

                    let chunk_size = cp.chunk_size;
                    let total_parts = cp.part_urls.len();
                    let remaining_parts: Vec<(u64, String)> = cp
                        .part_urls
                        .iter()
                        .filter(|(n, _)| !cp.completed_etags.contains_key(n))
                        .cloned()
                        .collect();
                    let already_done = total_parts.saturating_sub(remaining_parts.len());

                    info!(
                        oid = %obj.oid,
                        size,
                        chunk_size,
                        parts = total_parts,
                        already_done,
                        remaining = remaining_parts.len(),
                        "uploading multipart LFS blob to Hugging Face"
                    );

                    use std::sync::Arc;
                    use std::sync::atomic::{AtomicUsize, Ordering};
                    use tokio::io::{AsyncReadExt, AsyncSeekExt};

                    let sem = Arc::new(tokio::sync::Semaphore::new(4));
                    let done_count = Arc::new(AtomicUsize::new(already_done));
                    let cp_shared = Arc::new(std::sync::Mutex::new(cp.clone()));
                    let mut join_set = tokio::task::JoinSet::new();

                    for (part_num, part_url) in remaining_parts {
                        let permit = sem.clone().acquire_owned().await?;
                        let http = http.clone();
                        let path = local_path.clone();
                        let done_count = done_count.clone();
                        let cp_shared = cp_shared.clone();
                        let cp_path_task = cp_path.clone();
                        let size_total = *size;
                        join_set.spawn(async move {
                            let _permit = permit;
                            let offset = (part_num - 1) * chunk_size;
                            let part_len = size_total.saturating_sub(offset).min(chunk_size) as usize;
                            let mut file = tokio::fs::File::open(&path).await?;
                            file.seek(std::io::SeekFrom::Start(offset)).await?;
                            let mut buf = vec![0u8; part_len];
                            file.read_exact(&mut buf).await?;

                            let mut etag_opt: Option<String> = None;
                            let mut last_err = String::new();
                            for attempt in 1u32..=8 {
                                match http
                                    .put(&part_url)
                                    .header("Content-Length", part_len)
                                    .timeout(std::time::Duration::from_secs(60))
                                    .body(buf.clone())
                                    .send()
                                    .await
                                {
                                    Ok(part_resp) if part_resp.status().is_success() => {
                                        let etag = part_resp
                                            .headers()
                                            .get("etag")
                                            .and_then(|v| v.to_str().ok())
                                            .context("missing ETag header on multipart upload response")?
                                            .trim_matches('"')
                                            .to_string();
                                        etag_opt = Some(etag);
                                        break;
                                    }
                                    Ok(part_resp) => {
                                        let st = part_resp.status();
                                        let body = part_resp.text().await.unwrap_or_default();
                                        last_err = format!("HTTP {st}: {body}");
                                        if st.as_u16() == 403 {
                                            let _ = std::fs::remove_file(&cp_path_task);
                                        }
                                        if !st.is_server_error() && st.as_u16() != 429 && st.as_u16() != 408 {
                                            bail!("LFS multipart PUT part {part_num} failed ({last_err})");
                                        }
                                    }
                                    Err(e) => {
                                        last_err = format!("{e}");
                                    }
                                }
                                if attempt < 8 {
                                    let delay_ms = (1000u64 << (attempt - 1)).min(30_000);
                                    tracing::warn!(
                                        part_num,
                                        attempt,
                                        delay_ms,
                                        err = %last_err,
                                        "retrying LFS multipart PUT part"
                                    );
                                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                                }
                            }
                            let etag = etag_opt.ok_or_else(|| {
                                anyhow::anyhow!(
                                    "LFS multipart PUT part {part_num} failed after 8 attempts: {last_err}"
                                )
                            })?;
                            let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                            if let Ok(mut guard) = cp_shared.lock() {
                                guard.completed_etags.insert(part_num, etag.clone());
                                if done % 10 == 0 || done == total_parts {
                                    save_checkpoint(&cp_path_task, &guard);
                                }
                            }
                            if done % 25 == 0 || done == total_parts {
                                info!(
                                    completed = done,
                                    total_parts,
                                    pct = format!("{:.1}%", (done as f64) * 100.0 / (total_parts as f64)),
                                    "LFS multipart upload progress"
                                );
                            }
                            Ok::<(u64, String), anyhow::Error>((part_num, etag))
                        });
                    }

                    while let Some(res) = join_set.join_next().await {
                        let (part_num, etag) = res??;
                        cp.completed_etags.insert(part_num, etag);
                    }
                    let completed_parts: Vec<serde_json::Value> = cp
                        .completed_etags
                        .iter()
                        .map(|(part_num, etag)| {
                            json!({
                                "partNumber": part_num,
                                "etag": etag,
                            })
                        })
                        .collect();

                    // Complete the multipart upload
                    let complete_resp = http
                        .post(&cp.completion_href)
                        .json(&json!({
                            "oid": obj.oid,
                            "parts": completed_parts,
                        }))
                        .send()
                        .await?;
                    if !complete_resp.status().is_success() {
                        let st = complete_resp.status();
                        let body = complete_resp.text().await.unwrap_or_default();
                        let _ = std::fs::remove_file(&cp_path);
                        bail!("LFS multipart completion failed (HTTP {st}): {body}");
                    }
                    let _ = std::fs::remove_file(&cp_path);
                    blobs_uploaded += 1;
                } else {
                    info!(oid = %obj.oid, size, "uploading LFS blob to Hugging Face");
                    let file = tokio::fs::File::open(local_path).await?;
                    let mut put_req = http
                        .put(&upload.href)
                        .header("Content-Length", *size)
                        .body(reqwest::Body::from(file));
                    for (k, v) in &upload.header {
                        put_req = put_req.header(k, v);
                    }
                    let put_resp = put_req.send().await?;
                    if !put_resp.status().is_success() {
                        let st = put_resp.status();
                        let body = put_resp.text().await.unwrap_or_default();
                        bail!("LFS blob PUT failed (HTTP {st}): {body}");
                    }
                    blobs_uploaded += 1;
                }

                if let Some(verify) = actions.verify {
                    let mut vreq = http.post(&verify.href).json(&json!({
                        "oid": obj.oid,
                        "size": size,
                    }));
                    for (k, v) in &verify.header {
                        vreq = vreq.header(k, v);
                    }
                    vreq.send().await?.error_for_status()?;
                }
            }
        }
    }

    // Step 2: Commit all JSON files + LFS pointers atomically via NDJSON Commit API
    let mut ndjson = String::new();
    ndjson.push_str(&serde_json::to_string(&json!({
        "key": "header",
        "value": { "summary": format!("Push {} runbare platform manifest(s) via bared", sources.len()) }
    }))?);
    ndjson.push('\n');

    for (path, bytes) in &json_files {
        ndjson.push_str(&serde_json::to_string(&json!({
            "key": "file",
            "value": {
                "path": path,
                "encoding": "base64",
                "content": B64.encode(bytes),
            }
        }))?);
        ndjson.push('\n');
    }

    for (path, oid, size, _) in &lfs_objects {
        ndjson.push_str(&serde_json::to_string(&json!({
            "key": "lfsFile",
            "value": {
                "path": path,
                "algo": "sha256",
                "oid": oid,
                "size": size,
            }
        }))?);
        ndjson.push('\n');
    }

    let commit_url = format!("https://huggingface.co/api/models/{repo_id}/commit/{revision}");
    info!(%repo_id, %revision, "committing runbare manifests to Hugging Face");
    let resp = http
        .post(&commit_url)
        .bearer_auth(&token)
        .header("Content-Type", "application/x-ndjson")
        .body(ndjson)
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("Hugging Face commit API returned HTTP {status}: {body}");
    }

    Ok(PushResponse {
        destination: format!("hf://{repo_id}"),
        digest: index_digest,
        manifests_pushed: sources.len(),
        blobs_uploaded,
    })
}

fn sha256_prefixed(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("sha256:{}", hex::encode(h.finalize()))
}

fn generate_model_card(repo_id: &str, index: &ImageIndex) -> String {
    let mut rows = String::new();
    for m in &index.manifests {
        let plat = m
            .platform
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "unknown".into());
        let file = m.filename().unwrap_or("manifest.json");
        rows.push_str(&format!("| `{plat}` | `{file}` | `{}` |\n", m.digest));
    }

    format!(
        r#"---
library_name: runbare
tags:
  - runbare
  - bare-metal
  - llm-microvm
  - apple-silicon
  - kvm
---

# {repo_id}

Bare-metal LLM micro-VM image packaged for [**runbare**](https://github.com/tlpinney/runbare) (`bare` / `bared`).

## Quickstart

```bash
# Pull the manifest matching your machine automatically
bare pull hf://{repo_id}

# Run (or send an OpenAI request to http://127.0.0.1:8080/v1/chat/completions)
bare run hf://{repo_id}
```

## Included Platforms

| Platform | Manifest | Digest |
| :--- | :--- | :--- |
{rows}
"#
    )
}

async fn fetch_existing_hf_index(
    http: &Client,
    token: &str,
    repo_id: &str,
    revision: &str,
) -> Vec<Descriptor> {
    let url = format!("https://huggingface.co/{repo_id}/resolve/{revision}/runbare-index.json");
    match http.get(&url).bearer_auth(token).send().await {
        Ok(resp) if resp.status().is_success() => resp
            .json::<ImageIndex>()
            .await
            .map(|idx| idx.manifests)
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

async fn ensure_hf_repo(http: &Client, token: &str, repo_id: &str) -> Result<()> {
    let check_url = format!("https://huggingface.co/api/models/{repo_id}");
    let resp = http.get(&check_url).bearer_auth(token).send().await?;
    if resp.status().is_success() {
        return Ok(());
    }
    if resp.status() != reqwest::StatusCode::NOT_FOUND {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("failed to check Hugging Face repo {repo_id} (HTTP {st}): {body}");
    }

    let (org, name) = repo_id
        .split_once('/')
        .context("expected org/repo format for Hugging Face repo")?;
    info!(%repo_id, "creating private Hugging Face model repository");
    let create_resp = http
        .post("https://huggingface.co/api/repos/create")
        .bearer_auth(token)
        .json(&json!({
            "type": "model",
            "name": name,
            "organization": org,
            "private": true,
        }))
        .send()
        .await?;
    if create_resp.status().is_success()
        || create_resp.status() == reqwest::StatusCode::CONFLICT
    {
        return Ok(());
    }
    // Fallback without organization (when pushing to user's own namespace)
    let retry = http
        .post("https://huggingface.co/api/repos/create")
        .bearer_auth(token)
        .json(&json!({
            "type": "model",
            "name": name,
            "private": true,
        }))
        .send()
        .await?;
    if !retry.status().is_success() && retry.status() != reqwest::StatusCode::CONFLICT {
        let st = retry.status();
        let body = retry.text().await.unwrap_or_default();
        bail!("failed to create Hugging Face repo {repo_id} (HTTP {st}): {body}");
    }
    Ok(())
}
