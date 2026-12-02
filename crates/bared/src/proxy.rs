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
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt};
use reqwest::Client;
use serde_json::{Value, json};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tracing::{info, warn};

use crate::metrics::MetricsRegistry;
use crate::supervisor::ShimSupervisor;

#[derive(Clone)]
pub struct ProxyState {
    pub store: Arc<Store>,
    pub supervisor: Arc<ShimSupervisor>,
    pub metrics: MetricsRegistry,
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

    let started = Instant::now();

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

    state.metrics.on_request_start(&vm.id);

    let upstream_url = format!("{}/v1/chat/completions", vm.endpoint);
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

    let inner = upstream
        .bytes_stream()
        .map_err(|e| std::io::Error::other(e.to_string()));
    let metered = MeteredStream::new(inner, state.metrics.clone(), vm.id.clone(), started, is_sse);
    let body = Body::from_stream(metered);

    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(body)
        .unwrap()
}

/// Observes streamed SSE or JSON chunks passing through the proxy to record
/// live TTFT, token count, and throughput per VM without buffering responses.
struct MeteredStream<S> {
    inner: Pin<Box<S>>,
    metrics: MetricsRegistry,
    vm_id: String,
    started: Instant,
    is_sse: bool,
    sse_buf: String,
    json_buf: Vec<u8>,
    first_token_at: Option<Instant>,
    streamed_tokens: u64,
    reported_tokens: Option<u64>,
    finished: bool,
}

impl<S> MeteredStream<S> {
    fn new(
        inner: S,
        metrics: MetricsRegistry,
        vm_id: String,
        started: Instant,
        is_sse: bool,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            metrics,
            vm_id,
            started,
            is_sse,
            sse_buf: String::new(),
            json_buf: Vec::new(),
            first_token_at: None,
            streamed_tokens: 0,
            reported_tokens: None,
            finished: false,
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
                    if let Some(toks) = v
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(|t| t.as_u64())
                    {
                        self.reported_tokens = Some(toks);
                    }
                    if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                        if !delta.is_empty() {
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
                let toks = v
                    .get("usage")
                    .and_then(|u| u.get("completion_tokens"))
                    .and_then(|t| t.as_u64())
                    .unwrap_or(0);
                let elapsed = self.started.elapsed();
                if toks > 0 {
                    self.metrics
                        .on_first_token(&self.vm_id, elapsed.as_secs_f64() * 1000.0);
                    self.metrics.on_tokens(&self.vm_id, toks);
                    self.reported_tokens = Some(toks);
                }
            }
        } else if let Some(rep) = self.reported_tokens {
            if rep > self.streamed_tokens {
                self.metrics
                    .on_tokens(&self.vm_id, rep - self.streamed_tokens);
            }
        }

        let tokens = self.reported_tokens.unwrap_or(self.streamed_tokens);
        let final_rate = if tokens > 1 {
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
        };

        self.metrics.on_request_end(&self.vm_id, final_rate);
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
