use axum::{
    Json, Router,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bare_spec::{ErrorResponse, RunRequest};
use bare_store::Store;
use futures_util::TryStreamExt;
use reqwest::Client;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

use crate::supervisor::ShimSupervisor;

#[derive(Clone)]
pub struct ProxyState {
    pub store: Arc<Store>,
    pub supervisor: Arc<ShimSupervisor>,
    pub http: Client,
}

pub fn openai_router(state: ProxyState) -> Router {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

async fn list_models(State(state): State<ProxyState>) -> impl IntoResponse {
    let mut data = Vec::new();
    if let Ok(images) = state.store.list_images() {
        for img in images {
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

    // Find running VM, or auto-boot (scale-to-zero) if pulled in local CAS
    let vm = match state.supervisor.find_running_for_model(&model).await {
        Some(vm) => vm,
        None => {
            info!(%model, "scale-to-zero: auto-booting VM shim for model");
            let req = RunRequest {
                reference: model.clone(),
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
                    if let Err(e) = wait_for_tcp(&vm.endpoint, Duration::from_secs(10)).await {
                        warn!(%model, error = %e, "shim did not become ready in time");
                        return (
                            StatusCode::BAD_GATEWAY,
                            Json(ErrorResponse {
                                error: format!("VM shim failed to become ready: {e}"),
                            }),
                        )
                            .into_response();
                    }
                    vm
                }
                Err(e) => {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(ErrorResponse {
                            error: format!("failed to start model '{model}': {e}"),
                        }),
                    )
                        .into_response();
                }
            }
        }
    };

    let upstream_url = format!("{}/v1/chat/completions", vm.endpoint);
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

    let stream = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(e.to_string()));
    let body = Body::from_stream(stream);

    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(body)
        .unwrap()
}

async fn wait_for_tcp(endpoint: &str, timeout: Duration) -> anyhow::Result<()> {
    let addr = endpoint
        .strip_prefix("http://")
        .unwrap_or(endpoint)
        .to_string();
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if tokio::net::TcpStream::connect(&addr).await.is_ok() {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!("timed out waiting for {addr}");
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}
