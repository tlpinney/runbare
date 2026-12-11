use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bare_spec::{ErrorResponse, RequestTrace, VmStatus};
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::time::{Duration, Instant};
use tracing::info;

use crate::proxy::{
    ProxyState, ensure_vm_running, forward_to_llm_compat, resolve_model_for_proxy,
};
use crate::scheduler::WorkloadMode;

/// `GET /` — Content-negotiated root:
/// - Browsers (`Accept` contains `text/html`) get `302 Found` → `/ui` (with `Vary: Accept`).
/// - API/CLI clients (e.g. Ollama SDK/CLI) get `200 OK "Ollama is running"` (with `Vary: Accept`).
pub async fn root_health(headers: HeaderMap) -> Response {
    let wants_html = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("text/html"));
    if wants_html {
        Response::builder()
            .status(StatusCode::FOUND)
            .header(axum::http::header::LOCATION, "/ui")
            .header(axum::http::header::VARY, "Accept")
            .body(Body::empty())
            .unwrap()
    } else {
        Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .header(axum::http::header::VARY, "Accept")
            .body(Body::from("Ollama is running"))
            .unwrap()
    }
}

/// `GET /api/version` — Ollama version probe.
pub async fn version() -> impl IntoResponse {
    Json(json!({
        "version": format!("{}-runbare", env!("CARGO_PKG_VERSION"))
    }))
}

/// `GET /api/tags` — Lists native `runbare` models merged with any managed
/// `llm_compat` (Ollama) models, preferring native entries on name collisions.
pub async fn tags(State(state): State<ProxyState>, headers: HeaderMap) -> Response {
    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
        }
    };

    let mut models: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Ok(images) = state.store.list_images() {
        for img in images {
            if !auth.can_access_model(&img.reference) {
                continue;
            }
            seen.insert(img.reference.clone());
            models.push(json!({
                "name": img.reference,
                "model": img.reference,
                "modified_at": img.created_at.to_rfc3339(),
                "size": img.total_size,
                "digest": img.manifest_digest,
                "details": {
                    "format": "runbare",
                    "family": img.model_arch,
                    "quantization_level": img.quant,
                }
            }));
        }
    }

    if let Some((_svc, base_url)) = state.services.llm_compat_upstream()
        && let Ok(resp) = state
            .http
            .get(format!("{base_url}/api/tags"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<Value>().await
        && let Some(arr) = val.get("models").and_then(|v| v.as_array())
    {
        for m in arr {
            let name = m
                .get("name")
                .or_else(|| m.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !name.is_empty() && !seen.contains(name) && auth.can_access_model(name) {
                seen.insert(name.to_string());
                models.push(m.clone());
            }
        }
    }

    Json(json!({ "models": models })).into_response()
}

/// `GET /api/ps` — Lists running `runbare` VMs merged with any running
/// models in the managed `llm_compat` service.
pub async fn ps(State(state): State<ProxyState>, headers: HeaderMap) -> Response {
    if let Err(msg) = state.scheduler.authenticate(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
    }

    let mut models: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let vms = state.supervisor.list().await;

    for vm in vms {
        if !matches!(vm.status, VmStatus::Running | VmStatus::Starting) {
            continue;
        }
        seen.insert(vm.image_ref.clone());
        let size = state
            .store
            .list_images()
            .ok()
            .and_then(|imgs| imgs.into_iter().find(|i| i.reference == vm.image_ref))
            .map(|i| i.total_size)
            .unwrap_or(0);
        models.push(json!({
            "name": vm.image_ref,
            "model": vm.image_ref,
            "size": size,
            "size_vram": size,
            "digest": vm.id,
            "details": {
                "format": "runbare",
            }
        }));
    }

    if let Some((_svc, base_url)) = state.services.llm_compat_upstream()
        && let Ok(resp) = state
            .http
            .get(format!("{base_url}/api/ps"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<Value>().await
        && let Some(arr) = val.get("models").and_then(|v| v.as_array())
    {
        for m in arr {
            let name = m
                .get("name")
                .or_else(|| m.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !name.is_empty() && !seen.contains(name) {
                seen.insert(name.to_string());
                models.push(m.clone());
            }
        }
    }

    Json(json!({ "models": models })).into_response()
}

/// `POST /api/show` — Returns model details for native `runbare` models,
/// or forwards to managed `llm_compat` for non-native models.
pub async fn show(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(msg) = state.scheduler.authenticate(&headers) {
        return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
    }
    let model = payload
        .get("model")
        .or_else(|| payload.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let resolved = resolve_model_for_proxy(&state, &model, false).await;

    if let Ok(images) = state.store.list_images()
        && let Some(img) = images.into_iter().find(|i| i.reference == resolved)
    {
        return Json(json!({
            "modelfile": format!("# runbare native image: {}", img.reference),
            "details": {
                "format": "runbare",
                "family": img.model_arch,
                "quantization_level": img.quant,
            },
            "capabilities": ["completion", "vision", "tools"],
            "modified_at": img.created_at.to_rfc3339(),
        }))
        .into_response();
    }

    if let Some((svc_name, base_url)) = state.services.llm_compat_upstream() {
        return forward_to_llm_compat(
            &state,
            &headers,
            &base_url,
            "/api/show",
            payload,
            &svc_name,
            &model,
            Instant::now(),
            None,
        )
        .await;
    }

    (
        StatusCode::NOT_FOUND,
        Json(ErrorResponse {
            error: format!("model '{model}' not found"),
        }),
    )
        .into_response()
}

/// `POST /api/chat` — Ollama-compatible chat endpoint (text, vision `images[]`,
/// tools, `think`, streaming NDJSON and non-streaming JSON). Serves native
/// `runbare` models first and transparently forwards unsupported models to
/// managed `llm_compat` (Ollama).
pub async fn chat(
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
            return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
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
    let lease_hdr = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim());
    let permit = match state
        .scheduler
        .acquire_request_permit_for_user(&auth.user, req_mode, lease_hdr, Duration::from_secs(30))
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

    let started = Instant::now();
    let boot_started = Instant::now();
    let vm = match ensure_vm_running(&state, &resolved_model).await {
        Ok(vm) => vm,
        Err((StatusCode::NOT_FOUND, msg)) => {
            if let Some((svc_name, base_url)) = state.services.llm_compat_upstream() {
                info!(
                    model = %model,
                    fallback = %svc_name,
                    "model not native in runbare; forwarding /api/chat to llm_compat fallback"
                );
                return forward_to_llm_compat(
                    &state,
                    &headers,
                    &base_url,
                    "/api/chat",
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

    // Ollama defaults `stream` to `true` when omitted.
    let stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let openai_req = ollama_chat_to_openai(&payload, &resolved_model, stream);

    run_native_ollama_chat(
        state,
        headers,
        vm.id,
        vm.endpoint,
        model,
        resolved_model,
        openai_req,
        stream,
        false,
        cold_boot_ms,
        started,
        permit,
    )
    .await
}

/// `POST /api/generate` — Ollama-compatible single-prompt generation endpoint.
pub async fn generate(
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
            return (StatusCode::UNAUTHORIZED, Json(ErrorResponse { error: msg })).into_response();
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
    let lease_hdr = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim());
    let permit = match state
        .scheduler
        .acquire_request_permit_for_user(&auth.user, req_mode, lease_hdr, Duration::from_secs(30))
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

    let started = Instant::now();
    let boot_started = Instant::now();
    let vm = match ensure_vm_running(&state, &resolved_model).await {
        Ok(vm) => vm,
        Err((StatusCode::NOT_FOUND, msg)) => {
            if let Some((svc_name, base_url)) = state.services.llm_compat_upstream() {
                info!(
                    model = %model,
                    fallback = %svc_name,
                    "model not native in runbare; forwarding /api/generate to llm_compat fallback"
                );
                return forward_to_llm_compat(
                    &state,
                    &headers,
                    &base_url,
                    "/api/generate",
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

    let stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let openai_req = ollama_generate_to_openai(&payload, &resolved_model, stream);

    run_native_ollama_chat(
        state,
        headers,
        vm.id,
        vm.endpoint,
        model,
        resolved_model,
        openai_req,
        stream,
        true,
        cold_boot_ms,
        started,
        permit,
    )
    .await
}

/// `POST /api/embed` — Ollama-compatible embeddings endpoint (`input: str | [str]`).
pub async fn embed(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    handle_ollama_embed(state, headers, payload, false).await
}

/// `POST /api/embeddings` — Legacy Ollama embeddings endpoint (`prompt: str`).
pub async fn embeddings_legacy(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    handle_ollama_embed(state, headers, payload, true).await
}

async fn handle_ollama_embed(
    state: ProxyState,
    headers: HeaderMap,
    payload: Value,
    legacy: bool,
) -> Response {
    let model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let started = Instant::now();
    let fallback_path = if legacy {
        "/api/embeddings"
    } else {
        "/api/embed"
    };

    if !model.is_empty() {
        let resolved_model = resolve_model_for_proxy(&state, &model, false).await;
        let boot_started = Instant::now();
        match ensure_vm_running(&state, &resolved_model).await {
            Ok(vm) => {
                let cold_boot_ms = boot_started.elapsed().as_secs_f64() * 1000.0;
                state.metrics.on_request_start(&vm.id);
                let input = if legacy {
                    payload.get("prompt").cloned().unwrap_or(json!(""))
                } else {
                    payload.get("input").cloned().unwrap_or(json!(""))
                };
                let openai_req = json!({
                    "model": resolved_model,
                    "input": input,
                });
                let upstream_url = format!("{}/v1/embeddings", vm.endpoint);
                let mut req = state.http.post(&upstream_url).json(&openai_req);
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
                let body_text = upstream.text().await.unwrap_or_default();
                let elapsed = started.elapsed();
                let total_ms = elapsed.as_secs_f64() * 1000.0;
                state.metrics.on_request_end(&vm.id, None);
                state.metrics.record_trace(make_ollama_trace(
                    &vm.id,
                    &resolved_model,
                    status.as_u16(),
                    cold_boot_ms,
                    Some(total_ms),
                    total_ms,
                    None,
                    0,
                    None,
                ));
                if !status.is_success() {
                    return (
                        status,
                        Json(ErrorResponse {
                            error: format!("embed shim error: {body_text}"),
                        }),
                    )
                        .into_response();
                }
                let openai_val: Value = match serde_json::from_str(&body_text) {
                    Ok(v) => v,
                    Err(e) => {
                        return (
                            StatusCode::BAD_GATEWAY,
                            Json(ErrorResponse {
                                error: format!("invalid embed shim json: {e}"),
                            }),
                        )
                            .into_response();
                    }
                };
                let out = openai_embed_to_ollama(&openai_val, &model, elapsed, legacy);
                return (StatusCode::OK, Json(out)).into_response();
            }
            Err((StatusCode::NOT_FOUND, _)) => {}
            Err((status, msg)) => {
                return (status, Json(ErrorResponse { error: msg })).into_response();
            }
        }
    }

    let Some((svc_name, base_url)) = state.services.llm_compat_upstream() else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!(
                    "embedding model '{model}' not installed in runbare and no llm_compat fallback configured"
                ),
            }),
        )
            .into_response();
    };
    info!(
        model = %model,
        fallback = %svc_name,
        path = %fallback_path,
        "forwarding Ollama embed request to llm_compat fallback"
    );
    forward_to_llm_compat(
        &state,
        &headers,
        &base_url,
        fallback_path,
        payload,
        &svc_name,
        &model,
        started,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_native_ollama_chat(
    state: ProxyState,
    headers: HeaderMap,
    vm_id: String,
    vm_endpoint: String,
    requested_model: String,
    resolved_model: String,
    openai_req: Value,
    stream: bool,
    is_generate: bool,
    cold_boot_ms: f64,
    started: Instant,
    permit: crate::scheduler::SchedulerPermit,
) -> Response {
    state.metrics.on_request_start(&vm_id);
    let upstream_url = format!("{vm_endpoint}/v1/chat/completions");
    let mut req = state.http.post(&upstream_url).json(&openai_req);
    if let Some(auth) = headers.get("authorization") {
        req = req.header("authorization", auth);
    }

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.on_request_end(&vm_id, None);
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
    if !status.is_success() {
        let body = upstream.text().await.unwrap_or_default();
        state.metrics.on_request_end(&vm_id, None);
        return (
            status,
            Json(ErrorResponse {
                error: format!("upstream VM error ({status}): {body}"),
            }),
        )
            .into_response();
    }

    if !stream {
        let body_text = upstream.text().await.unwrap_or_default();
        let elapsed = started.elapsed();
        let openai_val: Value = match serde_json::from_str(&body_text) {
            Ok(v) => v,
            Err(e) => {
                state.metrics.on_request_end(&vm_id, None);
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(ErrorResponse {
                        error: format!("invalid upstream json: {e}"),
                    }),
                )
                    .into_response();
            }
        };
        let prompt_tokens = openai_val
            .pointer("/usage/prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let completion_tokens = openai_val
            .pointer("/usage/completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let total_ms = elapsed.as_secs_f64() * 1000.0;
        let tps = if total_ms > 0.0 && completion_tokens > 0 {
            Some(completion_tokens as f64 / (total_ms / 1000.0))
        } else {
            None
        };
        state.metrics.on_request_end(&vm_id, tps);
        state.metrics.record_trace(make_ollama_trace(
            &vm_id,
            &resolved_model,
            status.as_u16(),
            cold_boot_ms,
            Some(total_ms),
            total_ms,
            Some(prompt_tokens),
            completion_tokens,
            tps,
        ));
        drop(permit);
        let out = openai_chat_to_ollama(&openai_val, &requested_model, elapsed, is_generate);
        return (StatusCode::OK, Json(out)).into_response();
    }

    // Streaming: translate OpenAI SSE (`data: {...}\n\n`) -> Ollama NDJSON lines.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let metrics = state.metrics.clone();
    tokio::spawn(async move {
        let _permit = permit;
        let mut byte_stream = upstream.bytes_stream();
        let mut buf = String::new();
        let mut completion_tokens: u64 = 0;
        let mut prompt_tokens: u64 = 0;
        let mut first_token_ms: Option<f64> = None;
        let mut emitted_done = false;

        'outer: while let Some(chunk_res) = byte_stream.next().await {
            let chunk = match chunk_res {
                Ok(b) => b,
                Err(_) => break,
            };
            buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    let elapsed = started.elapsed();
                    let final_line = ollama_done_chunk(
                        &requested_model,
                        elapsed,
                        prompt_tokens,
                        completion_tokens,
                        "stop",
                        is_generate,
                    );
                    emitted_done = true;
                    let _ = tx.send(Ok(Bytes::from(format!("{final_line}\n")))).await;
                    break 'outer;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(pt) = val.pointer("/usage/prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = pt;
                }
                if let Some(ct) = val.pointer("/usage/completion_tokens").and_then(|v| v.as_u64()) {
                    completion_tokens = ct;
                }
                let delta = val.pointer("/choices/0/delta").cloned().unwrap_or(Value::Null);
                let content = delta.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let reasoning = delta
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !content.is_empty() || !reasoning.is_empty() {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    completion_tokens = completion_tokens.saturating_add(1);
                    let chunk_json = if is_generate {
                        let mut obj = Map::new();
                        obj.insert("model".into(), json!(requested_model));
                        obj.insert("created_at".into(), json!(Utc::now().to_rfc3339()));
                        obj.insert("response".into(), json!(content));
                        if !reasoning.is_empty() {
                            obj.insert("thinking".into(), json!(reasoning));
                        }
                        obj.insert("done".into(), json!(false));
                        Value::Object(obj)
                    } else {
                        let mut msg = Map::new();
                        msg.insert("role".into(), json!("assistant"));
                        msg.insert("content".into(), json!(content));
                        if !reasoning.is_empty() {
                            msg.insert("thinking".into(), json!(reasoning));
                        }
                        json!({
                            "model": requested_model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": Value::Object(msg),
                            "done": false,
                        })
                    };
                    if tx
                        .send(Ok(Bytes::from(format!("{chunk_json}\n"))))
                        .await
                        .is_err()
                    {
                        break 'outer;
                    }
                }
            }
        }

        let elapsed = started.elapsed();
        if !emitted_done {
            let final_line = ollama_done_chunk(
                &requested_model,
                elapsed,
                prompt_tokens,
                completion_tokens,
                "stop",
                is_generate,
            );
            let _ = tx.send(Ok(Bytes::from(format!("{final_line}\n")))).await;
        }

        let total_ms = elapsed.as_secs_f64() * 1000.0;
        let ttft_ms = first_token_ms.unwrap_or(total_ms);
        let gen_sec = ((total_ms - ttft_ms).max(1.0)) / 1000.0;
        let tps = if completion_tokens > 0 {
            Some(completion_tokens as f64 / gen_sec)
        } else {
            None
        };
        metrics.on_request_end(&vm_id, tps);
        metrics.record_trace(make_ollama_trace(
            &vm_id,
            &resolved_model,
            200,
            cold_boot_ms,
            Some(ttft_ms),
            total_ms,
            Some(prompt_tokens),
            completion_tokens,
            tps,
        ));
    });

    let ndjson_stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(ndjson_stream))
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
fn make_ollama_trace(
    vm_id: &str,
    model: &str,
    status: u16,
    cold_boot_ms: f64,
    ttft_ms: Option<f64>,
    total_ms: f64,
    prompt_tokens: Option<u64>,
    completion_tokens: u64,
    decode_tok_s: Option<f64>,
) -> RequestTrace {
    RequestTrace {
        id: 0,
        timestamp: Utc::now(),
        model: model.to_string(),
        vm_id: vm_id.to_string(),
        status,
        cold_boot_ms: (cold_boot_ms * 10.0).round() / 10.0,
        tokenize_ms: None,
        prefill_ms: None,
        prefill_tok_s: None,
        ttft_ms: ttft_ms.map(|v| (v * 10.0).round() / 10.0),
        decode_ms: None,
        total_ms: (total_ms * 10.0).round() / 10.0,
        prompt_tokens,
        cached_tokens: None,
        completion_tokens,
        think_tokens: None,
        content_tokens: None,
        decode_tok_s: decode_tok_s.map(|v| (v * 10.0).round() / 10.0),
        majflt: None,
    }
}

fn ollama_done_chunk(
    model: &str,
    elapsed: Duration,
    prompt_tokens: u64,
    completion_tokens: u64,
    done_reason: &str,
    is_generate: bool,
) -> Value {
    let total_ns = elapsed.as_nanos() as u64;
    if is_generate {
        json!({
            "model": model,
            "created_at": Utc::now().to_rfc3339(),
            "response": "",
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    } else {
        json!({
            "model": model,
            "created_at": Utc::now().to_rfc3339(),
            "message": {
                "role": "assistant",
                "content": ""
            },
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    }
}

fn to_image_data_uri(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.to_ascii_lowercase().starts_with("data:") {
        trimmed.to_string()
    } else {
        format!("data:image/png;base64,{trimmed}")
    }
}

fn convert_ollama_message(msg: &Value) -> Value {
    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
    let content = msg.get("content").cloned().unwrap_or(json!(""));
    let images = msg.get("images").and_then(|v| v.as_array());

    let mut out = Map::new();
    out.insert("role".into(), json!(role));

    if let Some(imgs) = images
        && !imgs.is_empty()
    {
        let mut parts: Vec<Value> = Vec::with_capacity(imgs.len() + 1);
        for img in imgs {
            if let Some(s) = img.as_str()
                && !s.trim().is_empty()
            {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": to_image_data_uri(s) }
                }));
            }
        }
        let text = content.as_str().unwrap_or("");
        parts.push(json!({ "type": "text", "text": text }));
        out.insert("content".into(), Value::Array(parts));
    } else {
        out.insert("content".into(), content);
    }

    if let Some(tc) = msg.get("tool_calls") {
        out.insert("tool_calls".into(), tc.clone());
    }
    if let Some(name) = msg.get("tool_name").or_else(|| msg.get("name")) {
        out.insert("name".into(), name.clone());
    }
    Value::Object(out)
}

fn apply_ollama_options(dst: &mut Map<String, Value>, payload: &Value) {
    if let Some(think) = payload.get("think").and_then(|v| v.as_bool()) {
        dst.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": think }),
        );
    }
    if let Some(tools) = payload.get("tools") {
        dst.insert("tools".into(), tools.clone());
    }
    if let Some(opts) = payload.get("options").and_then(|v| v.as_object()) {
        if let Some(t) = opts.get("temperature") {
            dst.insert("temperature".into(), t.clone());
        }
        if let Some(p) = opts.get("top_p") {
            dst.insert("top_p".into(), p.clone());
        }
        if let Some(k) = opts.get("top_k") {
            dst.insert("top_k".into(), k.clone());
        }
        if let Some(n) = opts.get("num_predict")
            && n.as_i64().unwrap_or(-1) > 0
        {
            dst.insert("max_tokens".into(), n.clone());
        }
        if let Some(pp) = opts.get("presence_penalty") {
            dst.insert("presence_penalty".into(), pp.clone());
        }
        if let Some(stop) = opts.get("stop") {
            dst.insert("stop".into(), stop.clone());
        }
    }
}

pub(crate) fn ollama_chat_to_openai(payload: &Value, resolved_model: &str, stream: bool) -> Value {
    let mut out = Map::new();
    out.insert("model".into(), json!(resolved_model));
    out.insert("stream".into(), json!(stream));
    let messages = payload
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(convert_ollama_message).collect::<Vec<_>>())
        .unwrap_or_default();
    out.insert("messages".into(), Value::Array(messages));
    apply_ollama_options(&mut out, payload);
    Value::Object(out)
}

pub(crate) fn ollama_generate_to_openai(
    payload: &Value,
    resolved_model: &str,
    stream: bool,
) -> Value {
    let mut msgs: Vec<Value> = Vec::new();
    if let Some(sys) = payload.get("system").and_then(|v| v.as_str())
        && !sys.is_empty()
    {
        msgs.push(json!({ "role": "system", "content": sys }));
    }
    let prompt = payload.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let mut user_msg = json!({ "role": "user", "content": prompt });
    if let Some(imgs) = payload.get("images") {
        user_msg["images"] = imgs.clone();
    }
    msgs.push(convert_ollama_message(&user_msg));

    let mut out = Map::new();
    out.insert("model".into(), json!(resolved_model));
    out.insert("stream".into(), json!(stream));
    out.insert("messages".into(), Value::Array(msgs));
    apply_ollama_options(&mut out, payload);
    Value::Object(out)
}

pub(crate) fn openai_chat_to_ollama(
    openai: &Value,
    requested_model: &str,
    elapsed: Duration,
    is_generate: bool,
) -> Value {
    let choice = openai
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first());
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let reasoning = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let final_content = if content.is_empty() && !reasoning.is_empty() {
        reasoning
    } else {
        content
    };
    let done_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop");
    let prompt_tokens = openai
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let completion_tokens = openai
        .pointer("/usage/completion_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let total_ns = elapsed.as_nanos() as u64;

    if is_generate {
        let mut obj = Map::new();
        obj.insert("model".into(), json!(requested_model));
        obj.insert("created_at".into(), json!(Utc::now().to_rfc3339()));
        obj.insert("response".into(), json!(final_content));
        if !reasoning.is_empty() && !content.is_empty() {
            obj.insert("thinking".into(), json!(reasoning));
        }
        obj.insert("done".into(), json!(true));
        obj.insert("done_reason".into(), json!(done_reason));
        obj.insert("total_duration".into(), json!(total_ns));
        obj.insert("prompt_eval_count".into(), json!(prompt_tokens));
        obj.insert("eval_count".into(), json!(completion_tokens));
        Value::Object(obj)
    } else {
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        m.insert("content".into(), json!(final_content));
        if !reasoning.is_empty() && !content.is_empty() {
            m.insert("thinking".into(), json!(reasoning));
        }
        if let Some(tc) = msg.and_then(|x| x.get("tool_calls")) {
            m.insert("tool_calls".into(), tc.clone());
        }
        json!({
            "model": requested_model,
            "created_at": Utc::now().to_rfc3339(),
            "message": Value::Object(m),
            "done": true,
            "done_reason": done_reason,
            "total_duration": total_ns,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })
    }
}

pub(crate) fn openai_embed_to_ollama(
    openai: &Value,
    requested_model: &str,
    elapsed: Duration,
    legacy: bool,
) -> Value {
    let mut rows: Vec<(usize, Value)> = openai
        .get("data")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter_map(|(i, item)| {
                    let idx = item
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                        .unwrap_or(i);
                    item.get("embedding").cloned().map(|e| (idx, e))
                })
                .collect()
        })
        .unwrap_or_default();
    rows.sort_by_key(|(idx, _)| *idx);
    let embeddings: Vec<Value> = rows.into_iter().map(|(_, e)| e).collect();

    if legacy {
        let first = embeddings.into_iter().next().unwrap_or(json!([]));
        return json!({ "embedding": first });
    }

    let prompt_tokens = openai
        .pointer("/usage/prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    json!({
        "model": requested_model,
        "embeddings": embeddings,
        "total_duration": elapsed.as_nanos() as u64,
        "prompt_eval_count": prompt_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_ollama_vision_chat_to_openai() {
        let req = json!({
            "model": "qwen3.8:27b",
            "messages": [{
                "role": "user",
                "content": "What is in this image?",
                "images": ["iVBORw0KGgo="]
            }],
            "stream": false,
            "think": false,
            "options": { "temperature": 0.2, "num_predict": 128 }
        });
        let out = ollama_chat_to_openai(&req, "qwen3.8:27b", false);
        assert_eq!(out["model"], "qwen3.8:27b");
        assert_eq!(out["stream"], false);
        assert_eq!(out["temperature"], 0.2);
        assert_eq!(out["max_tokens"], 128);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);
        let parts = out["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(
            parts[0]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
        assert_eq!(parts[1]["type"], "text");
        assert_eq!(parts[1]["text"], "What is in this image?");
    }

    #[test]
    fn converts_openai_chat_to_ollama() {
        let openai = json!({
            "choices": [{
                "message": { "role": "assistant", "content": "A red circle." },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 92, "completion_tokens": 4 }
        });
        let out = openai_chat_to_ollama(&openai, "qwen3.8:27b", Duration::from_millis(500), false);
        assert_eq!(out["model"], "qwen3.8:27b");
        assert_eq!(out["message"]["role"], "assistant");
        assert_eq!(out["message"]["content"], "A red circle.");
        assert_eq!(out["done"], true);
        assert_eq!(out["prompt_eval_count"], 92);
        assert_eq!(out["eval_count"], 4);
    }

    #[test]
    fn converts_openai_embed_to_ollama_both_formats() {
        let openai = json!({
            "data": [
                { "index": 1, "embedding": [0.3, 0.4] },
                { "index": 0, "embedding": [0.1, 0.2] }
            ],
            "usage": { "prompt_tokens": 7 }
        });
        let modern =
            openai_embed_to_ollama(&openai, "nomic-embed-text:latest", Duration::from_millis(3), false);
        assert_eq!(modern["embeddings"], json!([[0.1, 0.2], [0.3, 0.4]]));
        assert_eq!(modern["prompt_eval_count"], 7);

        let legacy =
            openai_embed_to_ollama(&openai, "nomic-embed-text:latest", Duration::from_millis(3), true);
        assert_eq!(legacy["embedding"], json!([0.1, 0.2]));
    }
}
