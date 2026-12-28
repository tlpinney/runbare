use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use bare_spec::{ErrorResponse, Platform, RequestTrace, RunRequest, VmInstance, VmStatus, resolve_alias, roles};
use bare_store::Store;
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt};
use reqwest::Client;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::anthropic;
use crate::dashboard;
use crate::metrics::{MetricsRegistry, read_available_mem_bytes, render_prometheus};
use crate::ollama;
use crate::scheduler::{self, Scheduler, SchedulerPermit, WorkloadMode};
use crate::services::ServiceManager;
use crate::supervisor::ShimSupervisor;

#[derive(Clone)]
pub struct ProxyState {
    pub store: Arc<Store>,
    pub supervisor: Arc<ShimSupervisor>,
    pub metrics: MetricsRegistry,
    pub scheduler: Scheduler,
    pub services: ServiceManager,
    pub openai_listen: Option<String>,
    pub max_loaded_models: Option<usize>,
    pub http: Client,
    pub boot_locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    pub video_jobs: Arc<Mutex<HashMap<String, String>>>,
}

impl axum::extract::FromRef<ProxyState> for Scheduler {
    fn from_ref(s: &ProxyState) -> Self {
        s.scheduler.clone()
    }
}

pub fn openai_router(state: ProxyState) -> Router {
    let v1_routes = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/dashboard", get(dashboard::get_dashboard_data))
        .route("/v1/scheduler/status", get(scheduler::get_status))
        .route("/v1/scheduler/heartbeat", post(scheduler::post_heartbeat))
        .route("/v1/lease", post(scheduler::post_lease))
        .route("/v1/lease/{id}", delete(scheduler::delete_lease))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/images/generations", post(images_generations))
        .route(
            "/v1/images/edits",
            post(images_edits).layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024)),
        )
        .route(
            "/v1/videos",
            post(videos_create)
                .layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024))
                .get(videos_list),
        )
        .route("/v1/videos/{id}", get(videos_get).delete(videos_delete))
        .route("/v1/videos/{id}/content", get(videos_content))
        .route("/v1/messages", post(anthropic::messages))
        .route(
            "/v1/audio/transcriptions",
            post(crate::audio_proxy::transcriptions)
                .layer(axum::extract::DefaultBodyLimit::max(crate::audio_proxy::MAX_UPLOAD_BYTES)),
        )
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/realtime", get(crate::realtime::realtime_ws))
        // Ollama drop-in API compatibility (`/api/*`)
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::ps))
        .route("/api/version", get(ollama::version))
        .route("/api/show", post(ollama::show))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .route("/api/embed", post(ollama::embed))
        .route("/api/embeddings", post(ollama::embeddings_legacy))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_http_auth,
        ));

    Router::new()
        .route("/", get(ollama::root_health))
        .route("/ui", get(dashboard::get_ui))
        .route("/metrics", get(prometheus_metrics))
        .merge(v1_routes)
        .with_state(state)
}

async fn require_http_auth(
    State(state): State<ProxyState>,
    req: Request,
    next: Next,
) -> Response {
    if let Err(msg) = state.scheduler.authenticate(req.headers()) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse { error: msg }),
        )
            .into_response();
    }
    next.run(req).await
}

async fn prometheus_metrics(State(state): State<ProxyState>) -> impl IntoResponse {
    let vms = state.supervisor.list().await;
    let snap = state.metrics.snapshot(
        vms,
        env!("CARGO_PKG_VERSION").into(),
        Platform::current(),
        state.openai_listen.clone(),
    );
    let body = render_prometheus(&snap);
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/plain; version=0.0.4; charset=utf-8")
        .body(Body::from(body))
        .unwrap()
}

/// Resolve a user-supplied model name (alias, exact ref, unique substring match,
/// or optional `claude-*` fallback to a running/pulled VM for Claude Code).
pub async fn resolve_model_for_proxy(
    state: &ProxyState,
    raw: &str,
    allow_claude_fallback: bool,
) -> String {
    let trimmed = raw.trim();
    let aliased = resolve_alias(trimmed);
    if aliased != trimmed {
        // Prefer whatever is installed under this name, including an Ollama import (`local/<name>`).
        return match state.store.get_image(trimmed) {
            Ok(Some(rec)) => rec.reference,
            _ => aliased.to_string(),
        };
    }

    if let Ok(images) = state.store.list_images() {
        // 1. Exact match
        if images.iter().any(|i| i.reference == trimmed) {
            return trimmed.to_string();
        }
        // 1a. Short name of an Ollama import (`qwen3:8b` -> `local/qwen3:8b`), even if other
        //     installed models contain the same text.
        if let Ok(Some(rec)) = state.store.get_image(trimmed) {
            return rec.reference;
        }
        // 1b. Exact image name match before `:tag` (e.g. `qwen4-35b-a3b` -> `local/qwen4-35b-a3b:...`)
        let lower = trimmed.to_ascii_lowercase();
        let exact_name_matches: Vec<&str> = images
            .iter()
            .filter(|i| {
                let r = i.reference.to_ascii_lowercase();
                let base = r.split(':').next().unwrap_or(&r);
                let name = base.rsplit('/').next().unwrap_or(base);
                name == lower || base == lower
            })
            .map(|i| i.reference.as_str())
            .collect();
        if exact_name_matches.len() == 1 {
            return exact_name_matches[0].to_string();
        }
        // 2. Unique case-insensitive substring match
        let matches: Vec<&str> = images
            .iter()
            .filter(|i| i.reference.to_ascii_lowercase().contains(&lower))
            .map(|i| i.reference.as_str())
            .collect();
        if matches.len() == 1 {
            return matches[0].to_string();
        }
        // 3. For Anthropic clients (e.g. Claude Code) sending `claude-*`, route to
        //    an already-running VM or the first pulled local image.
        if allow_claude_fallback && lower.starts_with("claude-") {
            let running = state.supervisor.list().await;
            if let Some(vm) = running.into_iter().find(|v| v.status == VmStatus::Running) {
                info!(requested = %trimmed, resolved = %vm.image_ref, "routing claude-* request to running VM");
                return vm.image_ref;
            }
            if let Some(first) = images.first() {
                info!(requested = %trimmed, resolved = %first.reference, "routing claude-* request to local image");
                return first.reference.clone();
            }
        }
    }

    trimmed.to_string()
}

pub async fn ensure_vm_running(
    state: &ProxyState,
    resolved_model: &str,
) -> Result<VmInstance, (StatusCode, String)> {
    // Single-flight per-model lock: coalesces concurrent cold-boot requests so no caller
    // forwards traffic before `wait_for_tcp` succeeds (preventing spurious 502s & duplicate VMs).
    let model_lock = {
        let mut map = state.boot_locks.lock().await;
        map.entry(resolved_model.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    };
    let _guard = model_lock.lock().await;

    if let Some(vm) = state.supervisor.find_running_for_model(resolved_model).await {
        return Ok(vm);
    }

    evict_idle_for_capacity(
        &state.supervisor,
        &state.metrics,
        state.max_loaded_models,
        resolved_model,
    )
    .await;

    if let Err(msg) =
        ensure_memory_available(&state.supervisor, &state.metrics, &state.store, resolved_model)
            .await
    {
        return Err((StatusCode::SERVICE_UNAVAILABLE, msg));
    }

    info!(model = %resolved_model, "scale-to-zero: auto-booting VM shim for model");
    let req = RunRequest {
        reference: resolved_model.to_string(),
        name: None,
        shim_path: None,
        port: None,
        ctx_len: None,
        use_q4: None,
        use_eagle: None,
        kv_q8: None,
    };
    match state.supervisor.run(&req).await {
        Ok(vm) => {
            if let Err(e) =
                wait_for_shim_ready(&state.supervisor, &vm, shim_ready_timeout()).await
            {
                // The log tail may hold paths or configuration, so it stays in the daemon log.
                warn!(
                    model = %resolved_model,
                    vm_id = %vm.id,
                    endpoint = %vm.endpoint,
                    error = %e,
                    log_tail = %read_log_tail(&vm.log_path, 20),
                    "shim did not become ready"
                );
                return Err((
                    StatusCode::BAD_GATEWAY,
                    format!("model failed to start (VM {}): {e}", vm.id),
                ));
            }
            Ok(vm)
        }
        Err(e) => Err((
            StatusCode::NOT_FOUND,
            format!("failed to start model '{resolved_model}': {e}"),
        )),
    }
}

/// Evict least-recently-used idle VMs (`active_streams == 0`) so that booting
/// `incoming_model` stays within `max_loaded_models`. Never evicts a VM with
/// active in-flight streams.
pub(crate) async fn evict_idle_for_capacity(
    supervisor: &ShimSupervisor,
    metrics: &MetricsRegistry,
    max_loaded_models: Option<usize>,
    incoming_model: &str,
) {
    let Some(limit) = max_loaded_models else {
        return;
    };
    if limit == 0 {
        return;
    }

    let vms = supervisor.list().await;
    let running_count = vms
        .iter()
        .filter(|v| matches!(v.status, VmStatus::Running | VmStatus::Starting))
        .count();
    if running_count < limit {
        return;
    }

    let need_to_evict = running_count.saturating_sub(limit.saturating_sub(1));
    let candidates = metrics.lru_idle_vms(&vms);
    let mut evicted = 0usize;
    for vm_id in candidates {
        if evicted >= need_to_evict {
            break;
        }
        info!(
            vm_id = %vm_id,
            incoming_model = %incoming_model,
            max_loaded_models = limit,
            "evicting idle VM to free memory for incoming model"
        );
        match supervisor.stop(&vm_id).await {
            Ok(_) => evicted += 1,
            Err(e) => warn!(vm_id = %vm_id, error = %e, "failed to evict idle VM"),
        }
    }
}

const DEFAULT_MEM_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

fn mem_headroom_bytes() -> u64 {
    std::env::var("BARE_MEM_HEADROOM_GIB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&g| g >= 0.0)
        .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64)
        .unwrap_or(DEFAULT_MEM_HEADROOM_BYTES)
}

/// Estimate total resident weight bytes needed to load `reference`.
/// Sums WEIGHTS + SPECULATOR manifest layers (excluding NVMe-streamed PLE tables, which
/// are read on-demand via `pread()` and do not reside in RAM/VRAM). For small JSON-manifest
/// blobs (e.g. multi-file image/diffusion manifests pointing to external `.safetensors`),
/// sums the on-disk file sizes of referenced weight paths (`mmdit`, `te`, `vae`, `weights`).
pub(crate) fn estimate_model_mem_bytes(store: &Store, reference: &str) -> Option<u64> {
    let (_rec, manifest, _cfg) = store.load_manifest_and_config(reference).ok()?;
    let mut total: u64 = 0;

    if let Some(w) = manifest.layer_by_role(roles::WEIGHTS) {
        let mut added_from_json = false;
        if w.size > 0 && w.size < 65_536 {
            if let Ok(path) = store.blob_path(&w.digest) {
                if let Ok(raw) = std::fs::read_to_string(&path) {
                    if let Some(sz) = parse_json_manifest_weights_bytes(&raw) {
                        total = total.saturating_add(sz);
                        added_from_json = true;
                    }
                }
            }
        }
        if !added_from_json {
            total = total.saturating_add(w.size);
        }
    }
    if let Some(s) = manifest.layer_by_role(roles::SPECULATOR) {
        total = total.saturating_add(s.size);
    }
    Some(total)
}

fn parse_json_manifest_weights_bytes(raw: &str) -> Option<u64> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with('{') {
        return None;
    }
    let obj: Value = serde_json::from_str(trimmed).ok()?;
    let map = obj.as_object()?;
    let mut sum: u64 = 0;
    let mut found_any = false;
    for key in ["mmdit", "dit", "te", "vae", "clip", "weights", "model", "mmproj"] {
        if let Some(p) = map.get(key).and_then(|v| v.as_str()) {
            if let Ok(meta) = std::fs::metadata(p) {
                if meta.is_file() {
                    sum = sum.saturating_add(meta.len());
                    found_any = true;
                }
            }
        }
    }
    found_any.then_some(sum)
}

/// Engines whose loader never holds the full weights in host RAM on a discrete GPU:
/// `gguf_cuda` uploads from a read-only file mapping and `qwen4` uses a 64 MiB
/// staging buffer. Do not add an engine without checking its loader.
const VRAM_STREAMING_SHIMS: &[&str] = &["bare-shim-gguf", "bare-shim-qwen4", "runbare-qwen4-cuda"];

/// `extra` is a comma-separated list of further shim names, from the
/// `BARE_VRAM_STREAMING_SHIMS` environment variable.
fn shim_streams_to_vram(shim: &std::path::Path, extra: &str) -> bool {
    let Some(name) = shim.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    VRAM_STREAMING_SHIMS.contains(&name) || extra.split(',').any(|e| e.trim() == name)
}

/// Pre-flight host memory guard before spawning a model shim.
/// Checks available host RAM (`MemAvailable` on Linux) against the model's weight size +
/// safety headroom (default 4 GiB, override via `BARE_MEM_HEADROOM_GIB`). If memory is
/// tight, evicts idle `bared`-managed VMs in LRU order first; if still insufficient
/// (e.g. an external process is holding unified memory), returns an error so the caller
/// responds with `503 Service Unavailable` instead of risking the OOM killer.
pub(crate) async fn ensure_memory_available(
    supervisor: &ShimSupervisor,
    metrics: &MetricsRegistry,
    store: &Store,
    incoming_model: &str,
) -> Result<(), String> {
    if std::env::var("BARE_DISABLE_MEM_GUARD")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return Ok(());
    }

    let Some(weight_bytes) = estimate_model_mem_bytes(store, incoming_model) else {
        return Ok(());
    };
    // Skip the multi-GiB host memory guard for tiny weights (< 64 MiB, e.g. mock/test shims).
    if weight_bytes < 64 * 1024 * 1024 {
        return Ok(());
    }
    let headroom = mem_headroom_bytes();
    // On discrete-GPU Linux x86_64 hosts (separate host RAM and VRAM), engines that
    // stream weights straight into VRAM need only the headroom. Everything else,
    // including CPU shims on GPU hosts, may hold the full weights in host RAM.
    let discrete_cuda_host = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && std::path::Path::new("/dev/nvidia0").exists();
    let extra_streaming = std::env::var("BARE_VRAM_STREAMING_SHIMS").unwrap_or_default();
    let streams_to_vram = discrete_cuda_host
        && supervisor
            .shim_for_model(incoming_model)
            .is_some_and(|shim| shim_streams_to_vram(&shim, &extra_streaming));
    let required = if streams_to_vram {
        headroom
    } else {
        weight_bytes.saturating_add(headroom)
    };

    let Some(mut avail) = read_available_mem_bytes() else {
        return Ok(());
    };
    if avail >= required {
        return Ok(());
    }

    // Try evicting idle managed VMs (LRU) to free memory before rejecting.
    let vms = supervisor.list().await;
    let candidates = metrics.lru_idle_vms(&vms);
    for vm_id in candidates {
        info!(
            vm_id = %vm_id,
            incoming_model = %incoming_model,
            avail_gib = format_args!("{:.2}", avail as f64 / 1073741824.0),
            required_gib = format_args!("{:.2}", required as f64 / 1073741824.0),
            "memory guard: evicting idle VM to reclaim host memory"
        );
        if let Err(e) = supervisor.stop(&vm_id).await {
            warn!(vm_id = %vm_id, error = %e, "memory guard: failed to evict idle VM");
            continue;
        }
        // Give the OS a brief moment to reclaim exited process pages.
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Some(now_avail) = read_available_mem_bytes() {
            avail = now_avail;
            if avail >= required {
                return Ok(());
            }
        }
    }

    let avail_gib = avail as f64 / 1073741824.0;
    let req_gib = required as f64 / 1073741824.0;
    let wt_gib = weight_bytes as f64 / 1073741824.0;
    let hr_gib = headroom as f64 / 1073741824.0;
    warn!(
        model = %incoming_model,
        avail_gib = format_args!("{avail_gib:.2}"),
        required_gib = format_args!("{req_gib:.2}"),
        "memory guard rejected model load to prevent OOM"
    );
    Err(format!(
        "insufficient host memory to load '{incoming_model}': {avail_gib:.2} GiB available, need {req_gib:.2} GiB (weights {wt_gib:.2} GiB + {hr_gib:.2} GiB headroom)"
    ))
}

async fn list_models(
    State(state): State<ProxyState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": msg })),
            )
                .into_response();
        }
    };
    let mut data = Vec::new();
    if let Ok(images) = state.store.list_images() {
        for img in images {
            if !auth.can_access_model(&img.reference) {
                continue;
            }
            data.push(json!({
                "id": img.reference,
                "object": "model",
                "created": img.created_at.timestamp(),
                "owned_by": "runbare",
            }));
        }
    }
    Json(json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

async fn chat_completions(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "missing 'model' field in request body".into(),
            }),
        )
            .into_response();
    }

    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(ErrorResponse { error: msg }),
            )
                .into_response();
        }
    };
    let resolved_model = resolve_model_for_proxy(&state, &model, false).await;
    if !auth.can_access_model(&resolved_model) && !auth.can_access_model(&model) {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: format!(
                    "user '{}' is not permitted to access model '{}'",
                    auth.user, resolved_model
                ),
            }),
        )
            .into_response();
    }

    let req_mode = WorkloadMode::parse_header(&headers, WorkloadMode::Streaming);
    let req_user = auth.user;
    let lease_hdr = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim());
    let permit = match state
        .scheduler
        .acquire_request_permit_for_user(&req_user, req_mode, lease_hdr, Duration::from_secs(30))
        .await
    {
        Ok(p) => p,
        Err(msg) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse { error: msg }),
            )
                .into_response();
        }
    };
    if permit.wait_ms() >= 50 {
        info!(user = %req_user, mode = ?req_mode, queue_wait_ms = permit.wait_ms(), "request resumed after scheduler wait");
    }

    let started = Instant::now();

    // Find running VM, or auto-boot (scale-to-zero) if pulled in local CAS.
    // If the model isn't installed natively in runbare, transparently fall back
    // to a managed `llm_compat` service (e.g. Ollama) if one is configured.
    let boot_started = Instant::now();
    let vm = match ensure_vm_running(&state, &resolved_model).await {
        Ok(vm) => vm,
        Err((StatusCode::NOT_FOUND, msg)) => {
            if let Some((svc_name, base_url)) = state.services.llm_compat_upstream() {
                info!(
                    model = %model,
                    fallback = %svc_name,
                    "model not native in runbare; forwarding /v1/chat/completions to llm_compat fallback"
                );
                return forward_to_llm_compat(
                    &state,
                    &headers,
                    &base_url,
                    "/v1/chat/completions",
                    payload,
                    &svc_name,
                    &model,
                    started,
                    Some(permit),
                )
                .await;
            }
            return (StatusCode::NOT_FOUND, Json(ErrorResponse { error: msg })).into_response();
        }
        Err((status, msg)) => {
            return (status, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    let cold_boot_ms = boot_started.elapsed().as_secs_f64() * 1000.0;

    state.metrics.on_request_start(&vm.id);

    if let Some(sock) = vm.endpoint.strip_prefix("unix://") {
        return crate::engine_ipc::handle_chat_completions(
            std::path::Path::new(sock),
            vm.id,
            resolved_model,
            payload,
            state.metrics.clone(),
            cold_boot_ms,
            started,
        )
        .await;
    }

    let has_tools = payload
        .get("tools")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    let mut upstream_payload = payload;
    upstream_payload["model"] = json!(resolved_model);

    let upstream_url = format!("{}/v1/chat/completions", vm.endpoint);
    let mut req = state.http.post(&upstream_url).json(&upstream_payload);
    if let Some(auth) = headers.get("authorization") {
        req = req.header("authorization", auth);
    }

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.on_request_end(&vm.id, None);
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("upstream VM error: {e}"),
                }),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let content_type = upstream
        .headers()
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "application/json".parse().unwrap());
    let is_sse = content_type
        .to_str()
        .unwrap_or("")
        .to_lowercase()
        .contains("text/event-stream");

    if has_tools && !is_sse {
        let raw_bytes = match upstream.bytes().await {
            Ok(b) => b,
            Err(e) => {
                state.metrics.on_request_end(&vm.id, None);
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(ErrorResponse {
                        error: format!("upstream VM read error: {e}"),
                    }),
                )
                    .into_response();
            }
        };
        let final_bytes = crate::tool_calls::rewrite_json_response(&raw_bytes)
            .map(Bytes::from)
            .unwrap_or(raw_bytes);
        state.metrics.on_request_end(&vm.id, None);
        drop(permit);
        return Response::builder()
            .status(status)
            .header("content-type", content_type)
            .body(Body::from(final_bytes))
            .unwrap();
    }

    let inner = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(e.to_string()));
    let metered = MeteredStream::new(
        inner,
        state.metrics.clone(),
        vm.id.clone(),
        resolved_model,
        status.as_u16(),
        cold_boot_ms,
        started,
        is_sse,
        Some(permit),
    );
    let body = if has_tools && is_sse {
        Body::from_stream(crate::tool_calls::ToolCallSseStream::new(metered))
    } else {
        Body::from_stream(metered)
    };

    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(body)
        .unwrap()
}

/// Forward an OpenAI-compatible request (`/v1/chat/completions` or `/v1/embeddings`)
/// to a managed `llm_compat` service (e.g. Ollama), preserving streaming and
/// unified telemetry in `bared`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn forward_to_llm_compat(
    state: &ProxyState,
    headers: &HeaderMap,
    base_url: &str,
    path: &str,
    payload: Value,
    svc_name: &str,
    model: &str,
    started: Instant,
    permit: Option<SchedulerPermit>,
) -> Response {
    let upstream_url = format!("{base_url}{path}");
    let mut req = state.http.post(&upstream_url).json(&payload);
    if let Some(auth) = headers.get("authorization") {
        req = req.header("authorization", auth);
    }
    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("fallback service '{svc_name}' unreachable: {e}"),
                }),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let content_type = upstream
        .headers()
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "application/json".parse().unwrap());
    let is_sse = content_type
        .to_str()
        .unwrap_or("")
        .to_lowercase()
        .contains("text/event-stream");
    let inner = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(e.to_string()));
    let metered = MeteredStream::new(
        inner,
        state.metrics.clone(),
        format!("fallback:{svc_name}"),
        model.to_string(),
        status.as_u16(),
        0.0,
        started,
        is_sse,
        permit,
    );
    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(Body::from_stream(metered))
        .unwrap()
}

async fn forward_images(
    state: ProxyState,
    headers: HeaderMap,
    payload: Value,
    default_model: &str,
    path: &str,
) -> Response {
    let requested = payload
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();
    let started = Instant::now();
    let resolved_model = resolve_model_for_proxy(&state, &requested, false).await;
    let boot_started = Instant::now();
    let vm = match ensure_vm_running(&state, &resolved_model).await {
        Ok(vm) => vm,
        Err((status, msg)) => {
            return (status, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    let cold_boot_ms = boot_started.elapsed().as_secs_f64() * 1000.0;
    state.metrics.on_request_start(&vm.id);
    let upstream_url = format!("{}{}", vm.endpoint, path);
    let mut req = state.http.post(&upstream_url).json(&payload);
    if let Some(auth) = headers.get("authorization") {
        req = req.header("authorization", auth);
    }
    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.on_request_end(&vm.id, None);
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("upstream image shim error: {e}"),
                }),
            )
                .into_response();
        }
    };
    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let content_type = upstream
        .headers()
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "application/json".parse().unwrap());
    let inner = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(e.to_string()));
    let metered = MeteredStream::new(
        inner,
        state.metrics.clone(),
        vm.id.clone(),
        resolved_model,
        status.as_u16(),
        cold_boot_ms,
        started,
        false,
        None,
    );
    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(Body::from_stream(metered))
        .unwrap()
}

/// OpenAI-compatible `POST /v1/images/generations` — routes to native image
/// generation shims (e.g. `bare-shim-qwen-image`) with scale-from-zero and
/// unified observability metrics.
async fn images_generations(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    forward_images(state, headers, payload, "qwen-image:latest", "/v1/images/generations").await
}

/// OpenAI-compatible `POST /v1/images/edits` — routes to native image edit
/// shims (e.g. `qwen-image-edit:latest`) with scale-from-zero and telemetry.
async fn images_edits(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    forward_images(state, headers, payload, "qwen-image-edit:latest", "/v1/images/edits").await
}

/// OpenAI standard Videos API: `POST /v1/videos` (async job creation).
async fn videos_create(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    let Some(raw_model) = payload.get("model").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "missing required 'model' field".into(),
            }),
        )
            .into_response();
    };
    let resolved = resolve_model_for_proxy(&state, raw_model, false).await;
    if !auth.can_access_model(&resolved) {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: format!("access denied for model '{resolved}'"),
            }),
        )
            .into_response();
    }
    let vm = match ensure_vm_running(&state, &resolved).await {
        Ok(vm) => vm,
        Err((code, msg)) => {
            return (code, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    state.metrics.touch_vm(&vm.id);
    let url = format!("{}/v1/videos", vm.endpoint.trim_end_matches('/'));
    match state
        .http
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(60))
        .send()
        .await
    {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let bytes = resp.bytes().await.unwrap_or_default();
            if status.is_success() {
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    if let Some(jid) = v.get("id").and_then(|s| s.as_str()) {
                        state
                            .video_jobs
                            .lock()
                            .await
                            .insert(jid.to_string(), vm.endpoint.clone());
                    }
                }
            }
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("video shim unreachable: {e}"),
            }),
        )
            .into_response(),
    }
}

async fn videos_list(State(state): State<ProxyState>) -> Response {
    let endpoints: Vec<String> = {
        let map = state.video_jobs.lock().await;
        let mut uniq: Vec<String> = map.values().cloned().collect();
        uniq.sort();
        uniq.dedup();
        uniq
    };
    let mut all = Vec::new();
    for ep in endpoints {
        let url = format!("{}/v1/videos", ep.trim_end_matches('/'));
        if let Ok(resp) = state.http.get(&url).timeout(Duration::from_secs(5)).send().await {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
                    all.extend(arr.iter().cloned());
                }
            }
        }
    }
    Json(json!({ "object": "list", "data": all })).into_response()
}

async fn videos_get(State(state): State<ProxyState>, Path(id): Path<String>) -> Response {
    let ep = state.video_jobs.lock().await.get(&id).cloned();
    let Some(ep) = ep else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("video job '{id}' not found"),
            }),
        )
            .into_response();
    };
    let url = format!("{}/v1/videos/{id}", ep.trim_end_matches('/'));
    match state.http.get(&url).timeout(Duration::from_secs(10)).send().await {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("video shim unreachable: {e}"),
            }),
        )
            .into_response(),
    }
}

async fn videos_content(State(state): State<ProxyState>, Path(id): Path<String>) -> Response {
    let ep = state.video_jobs.lock().await.get(&id).cloned();
    let Some(ep) = ep else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("video job '{id}' not found"),
            }),
        )
            .into_response();
    };
    let url = format!("{}/v1/videos/{id}/content", ep.trim_end_matches('/'));
    match state.http.get(&url).timeout(Duration::from_secs(60)).send().await {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("video/mp4")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header("content-type", ct)
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("video shim unreachable: {e}"),
            }),
        )
            .into_response(),
    }
}

async fn videos_delete(State(state): State<ProxyState>, Path(id): Path<String>) -> Response {
    let ep = state.video_jobs.lock().await.remove(&id);
    let Some(ep) = ep else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("video job '{id}' not found"),
            }),
        )
            .into_response();
    };
    let url = format!("{}/v1/videos/{id}", ep.trim_end_matches('/'));
    match state.http.delete(&url).timeout(Duration::from_secs(10)).send().await {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("video shim unreachable: {e}"),
            }),
        )
            .into_response(),
    }
}

/// OpenAI standard Audio Generation / Speech API: `POST /v1/audio/speech`.
/// Routes to any registered audio plugin shim (e.g. SFX, music, TTS) and returns
/// the raw audio response (`audio/wav`, `audio/mpeg`, etc.).
async fn audio_speech(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    let Some(raw_model) = payload
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "missing required 'model' field".into(),
            }),
        )
            .into_response();
    };
    let resolved = resolve_model_for_proxy(&state, raw_model, false).await;
    if !auth.can_access_model(&resolved) {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: format!("access denied for model '{resolved}'"),
            }),
        )
            .into_response();
    }
    let vm = match ensure_vm_running(&state, &resolved).await {
        Ok(vm) => vm,
        Err((code, msg)) => {
            return (code, Json(ErrorResponse { error: msg })).into_response();
        }
    };
    state.metrics.touch_vm(&vm.id);
    let url = format!("{}/v1/audio/speech", vm.endpoint.trim_end_matches('/'));
    match state
        .http
        .post(&url)
        .json(&payload)
        .timeout(Duration::from_secs(300))
        .send()
        .await
    {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let ct = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("audio/wav")
                .to_string();
            let bytes = resp.bytes().await.unwrap_or_default();
            Response::builder()
                .status(status)
                .header("content-type", ct)
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("audio shim unreachable: {e}"),
            }),
        )
            .into_response(),
    }
}

/// OpenAI-compatible `POST /v1/embeddings` — serves native `bare-shim-embed`
/// images first (scale-to-zero + unified telemetry), falling back to a managed
/// `llm_compat` service (e.g. Ollama) when the model isn't installed natively.
async fn embeddings(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let started = Instant::now();
    if !model.is_empty() {
        let resolved_model = resolve_model_for_proxy(&state, &model, false).await;
        let boot_started = Instant::now();
        match ensure_vm_running(&state, &resolved_model).await {
            Ok(vm) => {
                let cold_boot_ms = boot_started.elapsed().as_secs_f64() * 1000.0;
                state.metrics.on_request_start(&vm.id);
                let upstream_url = format!("{}/v1/embeddings", vm.endpoint);
                let mut req = state.http.post(&upstream_url).json(&payload);
                if let Some(auth) = headers.get("authorization") {
                    req = req.header("authorization", auth);
                }
                let upstream = match req.send().await {
                    Ok(r) => r,
                    Err(e) => {
                        state.metrics.on_request_end(&vm.id, None);
                        return (
                            StatusCode::BAD_GATEWAY,
                            Json(ErrorResponse {
                                error: format!("upstream embed shim error: {e}"),
                            }),
                        )
                            .into_response();
                    }
                };
                let status = StatusCode::from_u16(upstream.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                let content_type = upstream
                    .headers()
                    .get("content-type")
                    .cloned()
                    .unwrap_or_else(|| "application/json".parse().unwrap());
                let inner = upstream
                    .bytes_stream()
                    .map_err(|e| std::io::Error::other(e.to_string()));
                let metered = MeteredStream::new(
                    inner,
                    state.metrics.clone(),
                    vm.id.clone(),
                    resolved_model,
                    status.as_u16(),
                    cold_boot_ms,
                    started,
                    false,
                    None,
                );
                return Response::builder()
                    .status(status)
                    .header("content-type", content_type)
                    .body(Body::from_stream(metered))
                    .unwrap();
            }
            Err((StatusCode::NOT_FOUND, _)) => {}
            Err((status, msg)) => {
                return (status, Json(ErrorResponse { error: msg })).into_response();
            }
        }
    }
    let Some((svc_name, base_url)) = state.services.llm_compat_upstream() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(ErrorResponse {
                error: "no embeddings backend or llm_compat fallback service configured".into(),
            }),
        )
            .into_response();
    };
    forward_to_llm_compat(
        &state,
        &headers,
        &base_url,
        "/v1/embeddings",
        payload,
        &svc_name,
        &model,
        started,
        None,
    )
    .await
}

/// Observes streamed SSE or JSON chunks passing through the proxy to record
/// live TTFT, token count, and throughput per VM without buffering responses.
struct MeteredStream<S> {
    inner: Pin<Box<S>>,
    metrics: MetricsRegistry,
    vm_id: String,
    model: String,
    status: u16,
    cold_boot_ms: f64,
    started: Instant,
    is_sse: bool,
    sse_buf: String,
    json_buf: Vec<u8>,
    first_token_at: Option<Instant>,
    streamed_tokens: u64,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    reported_tokens: Option<u64>,
    tokenize_ms: Option<f64>,
    prefill_ms: Option<f64>,
    prefill_tok_s: Option<f64>,
    shim_ttft_ms: Option<f64>,
    decode_ms: Option<f64>,
    shim_decode_tok_s: Option<f64>,
    think_tokens: Option<u64>,
    content_tokens: Option<u64>,
    majflt: Option<u64>,
    finished: bool,
    _permit: Option<SchedulerPermit>,
}

impl<S> MeteredStream<S> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: S,
        metrics: MetricsRegistry,
        vm_id: String,
        model: String,
        status: u16,
        cold_boot_ms: f64,
        started: Instant,
        is_sse: bool,
        permit: Option<SchedulerPermit>,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            metrics,
            vm_id,
            model,
            status,
            cold_boot_ms,
            started,
            is_sse,
            sse_buf: String::new(),
            json_buf: Vec::new(),
            first_token_at: None,
            streamed_tokens: 0,
            prompt_tokens: None,
            cached_tokens: None,
            reported_tokens: None,
            tokenize_ms: None,
            prefill_ms: None,
            prefill_tok_s: None,
            shim_ttft_ms: None,
            decode_ms: None,
            shim_decode_tok_s: None,
            think_tokens: None,
            content_tokens: None,
            majflt: None,
            finished: false,
            _permit: permit,
        }
    }

    fn extract_usage_and_timings(&mut self, v: &Value) {
        if let Some(u) = v.get("usage") {
            if let Some(p) = u.get("prompt_tokens").and_then(|t| t.as_u64()) {
                self.prompt_tokens = Some(p);
            }
            if let Some(c) = u.get("completion_tokens").and_then(|t| t.as_u64()) {
                self.reported_tokens = Some(c);
            }
        }
        if let Some(t) = v.get("timings") {
            if let Some(x) = t.get("tokenize_ms").and_then(|v| v.as_f64()) {
                self.tokenize_ms = Some(x);
            }
            if let Some(x) = t.get("prefill_ms").and_then(|v| v.as_f64()) {
                self.prefill_ms = Some(x);
            }
            if let Some(x) = t.get("prefill_tok_s").and_then(|v| v.as_f64()) {
                self.prefill_tok_s = Some(x);
            }
            if let Some(x) = t.get("ttft_ms").and_then(|v| v.as_f64()) {
                self.shim_ttft_ms = Some(x);
            }
            if let Some(x) = t.get("decode_ms").and_then(|v| v.as_f64()) {
                self.decode_ms = Some(x);
            }
            if let Some(x) = t.get("decode_tok_s").and_then(|v| v.as_f64()) {
                self.shim_decode_tok_s = Some(x);
            }
            if let Some(x) = t.get("think_tokens").and_then(|v| v.as_u64()) {
                self.think_tokens = Some(x);
            }
            if let Some(x) = t.get("content_tokens").and_then(|v| v.as_u64()) {
                self.content_tokens = Some(x);
            }
            if let Some(x) = t.get("majflt").and_then(|v| v.as_u64()) {
                self.majflt = Some(x);
            }
            if let Some(x) = t.get("cached_tokens").and_then(|v| v.as_u64()) {
                self.cached_tokens = Some(x);
            }
        }
    }

    fn observe_bytes(&mut self, bytes: &[u8]) {
        if self.is_sse {
            self.sse_buf.push_str(&String::from_utf8_lossy(bytes));
            while let Some(pos) = self.sse_buf.find('\n') {
                let line = self.sse_buf[..pos].trim_end_matches('\r').to_string();
                self.sse_buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data:").map(str::trim_start) else {
                    continue;
                };
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    self.extract_usage_and_timings(&v);
                    let has_text = v["choices"][0]["delta"]["content"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
                        || v["choices"][0]["delta"]["reasoning_content"]
                            .as_str()
                            .is_some_and(|s| !s.is_empty());
                    if has_text {
                        if self.first_token_at.is_none() {
                            let now = Instant::now();
                            self.first_token_at = Some(now);
                            self.metrics.on_first_token(
                                &self.vm_id,
                                now.duration_since(self.started).as_secs_f64() * 1000.0,
                            );
                        }
                        self.streamed_tokens += 1;
                        self.metrics.on_tokens(&self.vm_id, 1);
                    }
                }
            }
        } else if self.json_buf.len() < 1024 * 1024 {
            self.json_buf.extend_from_slice(bytes);
        }
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;

        if !self.is_sse && !self.json_buf.is_empty() {
            if let Ok(v) = serde_json::from_slice::<Value>(&self.json_buf) {
                self.extract_usage_and_timings(&v);
                let toks = self.reported_tokens.unwrap_or(0);
                let elapsed = self.started.elapsed();
                if toks > 0 {
                    self.metrics
                        .on_first_token(&self.vm_id, elapsed.as_secs_f64() * 1000.0);
                    self.metrics.on_tokens(&self.vm_id, toks);
                }
            }
        } else if let Some(rep) = self.reported_tokens {
            if rep > self.streamed_tokens {
                self.metrics
                    .on_tokens(&self.vm_id, rep - self.streamed_tokens);
            }
        }

        let total_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        let tokens = self.reported_tokens.unwrap_or(self.streamed_tokens);
        let proxy_ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.started).as_secs_f64() * 1000.0);
        let final_rate = self.shim_decode_tok_s.or_else(|| {
            if tokens > 1 {
                let secs = self
                    .first_token_at
                    .map(|t| t.elapsed().as_secs_f64())
                    .unwrap_or_else(|| self.started.elapsed().as_secs_f64());
                if secs > 0.001 {
                    Some((tokens.saturating_sub(1) as f64) / secs)
                } else {
                    None
                }
            } else {
                None
            }
        });

        self.metrics.on_request_end(&self.vm_id, final_rate);
        let ttft_ms = self.shim_ttft_ms.or(proxy_ttft_ms);
        let decode_ms = self.decode_ms.or_else(|| {
            proxy_ttft_ms.map(|t| (total_ms - t).max(0.0))
        });

        let trace = RequestTrace {
            id: 0,
            timestamp: chrono::Utc::now(),
            model: self.model.clone(),
            vm_id: self.vm_id.clone(),
            status: self.status,
            cold_boot_ms: (self.cold_boot_ms * 10.0).round() / 10.0,
            tokenize_ms: self.tokenize_ms,
            prefill_ms: self.prefill_ms,
            prefill_tok_s: self.prefill_tok_s,
            ttft_ms: ttft_ms.map(|v| (v * 10.0).round() / 10.0),
            decode_ms: decode_ms.map(|v| (v * 10.0).round() / 10.0),
            total_ms: (total_ms * 10.0).round() / 10.0,
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            completion_tokens: tokens,
            think_tokens: self.think_tokens,
            content_tokens: self.content_tokens,
            decode_tok_s: final_rate.map(|v| (v * 10.0).round() / 10.0),
            majflt: self.majflt,
        };
        info!(
            model = %trace.model,
            vm_id = %trace.vm_id,
            status = trace.status,
            boot_ms = trace.cold_boot_ms,
            ttft_ms = ?trace.ttft_ms,
            prefill_ms = ?trace.prefill_ms,
            decode_tok_s = ?trace.decode_tok_s,
            prompt_toks = ?trace.prompt_tokens,
            gen_toks = trace.completion_tokens,
            majflt = ?trace.majflt,
            "proxy request complete"
        );
        self.metrics.record_trace(trace);
    }
}

impl<S> Drop for MeteredStream<S> {
    fn drop(&mut self) {
        self.finish();
    }
}

impl<S> Stream for MeteredStream<S>
where
    S: Stream<Item = Result<Bytes, std::io::Error>>,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                self.observe_bytes(&bytes);
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(e))) => {
                self.finish();
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                self.finish();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

fn shim_ready_timeout() -> Duration {
    let secs = std::env::var("BARE_SHIM_READY_TIMEOUT_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(120);
    Duration::from_secs(secs)
}

/// Last `max_lines` non-empty lines of a log, reading at most its final 64 KiB.
fn read_log_tail(path: &std::path::Path, max_lines: usize) -> String {
    use std::io::{Read, Seek, SeekFrom};
    const MAX_TAIL_BYTES: u64 = 64 * 1024;
    let read = || -> std::io::Result<Vec<u8>> {
        let mut file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        file.seek(SeekFrom::Start(len.saturating_sub(MAX_TAIL_BYTES)))?;
        let mut buf = Vec::new();
        file.take(MAX_TAIL_BYTES).read_to_end(&mut buf)?;
        Ok(buf)
    };
    let Ok(buf) = read() else {
        return String::new();
    };
    let content = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(max_lines)..].join("\n")
}

/// Errors from this function are returned to API clients, so they must not
/// include log output, paths or endpoints.
async fn wait_for_shim_ready(
    supervisor: &ShimSupervisor,
    vm: &VmInstance,
    timeout: Duration,
) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    let unix_sock = vm.endpoint.strip_prefix("unix://").map(str::to_string);
    let tcp_addr = if unix_sock.is_none() {
        Some(
            vm.endpoint
                .strip_prefix("http://")
                .unwrap_or(&vm.endpoint)
                .to_string(),
        )
    } else {
        None
    };

    loop {
        let connected = if let Some(sock_path) = &unix_sock {
            tokio::net::UnixStream::connect(sock_path).await.is_ok()
        } else if let Some(addr) = &tcp_addr {
            tokio::net::TcpStream::connect(addr).await.is_ok()
        } else {
            false
        };
        if connected {
            return Ok(());
        }
        if !supervisor.is_running(&vm.id).await {
            anyhow::bail!("engine exited during startup");
        }
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!("engine not ready after {}s", timeout.as_secs());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_manifest_weight_sum_counts_referenced_files() {
        let dir = std::env::temp_dir().join(format!(
            "bared_mem_guard_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let f1 = dir.join("mmdit.safetensors");
        let f2 = dir.join("vae.safetensors");
        std::fs::write(&f1, vec![0u8; 4096]).unwrap();
        std::fs::write(&f2, vec![0u8; 1024]).unwrap();

        let js = json!({
            "mmdit": f1.to_string_lossy(),
            "vae": f2.to_string_lossy(),
            "tok": dir.to_string_lossy(),
        })
        .to_string();

        assert_eq!(parse_json_manifest_weights_bytes(&js), Some(5120));
        assert_eq!(parse_json_manifest_weights_bytes("not json"), None);

        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn only_known_streaming_shims_skip_the_weight_check() {
        let streams = |name: &str, extra: &str| {
            shim_streams_to_vram(&std::path::Path::new("/opt/shims").join(name), extra)
        };
        assert!(streams("bare-shim-gguf", ""));
        assert!(streams("runbare-qwen4-cuda", ""));
        for shim in ["bare-shim-kvm", "runbare-lfm3", "bare-shim-custom", "oei-cpu"] {
            assert!(!streams(shim, ""), "{shim}");
        }
        assert!(streams("bare-shim-custom", "other, bare-shim-custom"));
    }

    #[test]
    fn log_tail_is_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shim.log");
        let mut log = "x".repeat(200 * 1024);
        log.push_str("\nfirst\n\nsecond\nthird\n");
        std::fs::write(&path, log).unwrap();
        assert_eq!(read_log_tail(&path, 2), "second\nthird");
        assert!(read_log_tail(&path, 20).len() <= 64 * 1024);
        assert_eq!(read_log_tail(&dir.path().join("missing"), 20), "");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn startup_failure_does_not_expose_the_log() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open(dir.path()).unwrap());
        let supervisor = ShimSupervisor::new(store, None);
        let log_path = dir.path().join("shim.log");
        std::fs::write(&log_path, "API_TOKEN=hunter2 /srv/private/model\n").unwrap();
        let vm = VmInstance {
            id: "abc123".into(),
            name: None,
            image_ref: "test:latest".into(),
            platform: Platform::current(),
            status: VmStatus::Running,
            pid: None,
            endpoint: format!("unix://{}/shim.sock", dir.path().display()),
            shim_path: "/opt/shims/test".into(),
            bundle_dir: dir.path().into(),
            log_path,
            created_at: chrono::Utc::now(),
        };
        let msg = wait_for_shim_ready(&supervisor, &vm, Duration::from_secs(1))
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(msg, "engine exited during startup");
    }
}
