//! Minimal Unix-socket JSON-lines IPC client for `runbare` engines (`bare-engine-v1`).
//!
//! Moves OpenAI `/v1/chat/completions` JSON parsing, ChatML prompt formatting,
//! `<think>...</think>` reasoning extraction, SSE framing, and metrics recording
//! into `bared` once, so every engine (`qwen4`, `qwen35`, `inkling2`, etc.) only
//! needs to implement a tiny token-streaming loop over a Unix domain socket.

use axum::{
    Json,
    body::Body,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use bare_spec::{ErrorResponse, RequestTrace};
use bytes::Bytes;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::metrics::MetricsRegistry;

/// One-line JSON request sent from `bared` to an engine over its Unix socket.
#[derive(Debug, Clone, Serialize)]
pub struct EngineRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub rep_penalty: f32,
    pub seed: u64,
    pub no_think: bool,
}

/// One-line JSON event streamed back from the engine over the Unix socket.
#[derive(Debug, Deserialize)]
pub struct EngineEvent {
    #[serde(default)]
    pub t: Option<String>,
    #[serde(default)]
    pub id: Option<u32>,
    #[serde(default)]
    pub done: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
    #[serde(default)]
    pub cached_tokens: Option<u64>,
    #[serde(default)]
    pub tokenize_ms: Option<f64>,
    #[serde(default)]
    pub prefill_ms: Option<f64>,
    #[serde(default)]
    pub prefill_tok_s: Option<f64>,
    #[serde(default)]
    pub ttft_ms: Option<f64>,
    #[serde(default)]
    pub decode_ms: Option<f64>,
    #[serde(default)]
    pub decode_tok_s: Option<f64>,
}

/// Format an OpenAI `messages` (+ optional `tools`) payload into ChatML (`<|im_start|>...<|im_end|>`).
pub fn format_chatml_prompt(payload: &Value) -> (String, bool) {
    let mut out = String::with_capacity(1024);
    let enable_thinking = payload
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| payload.get("enable_thinking").and_then(|v| v.as_bool()))
        .unwrap_or(true);
    let no_think = !enable_thinking;

    let messages = payload
        .get("messages")
        .and_then(|m| m.as_array())
        .cloned()
        .unwrap_or_default();

    let tools_block = payload
        .get("tools")
        .and_then(|t| t.as_array())
        .filter(|arr| !arr.is_empty())
        .map(|arr| {
            let mut s = String::from(
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\
                 Return function calls within <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n\
                 Available tools:\n",
            );
            for tool in arr {
                if let Ok(js) = serde_json::to_string(tool) {
                    s.push_str(&js);
                    s.push('\n');
                }
            }
            s
        });

    let mut injected_tools = false;
    for msg in &messages {
        let raw_role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        let content = extract_text_content(msg.get("content"));

        if role == "tool" {
            out.push_str("<|im_start|>user\n<tool_response>\n");
            out.push_str(&content);
            out.push_str("\n</tool_response><|im_end|>\n");
            continue;
        }

        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        if role == "system" && !injected_tools {
            if let Some(tb) = &tools_block {
                out.push_str(tb);
                injected_tools = true;
            }
        }
        out.push_str("<|im_end|>\n");
    }

    if !injected_tools {
        if let Some(tb) = &tools_block {
            let sys = format!("<|im_start|>system\nYou are a helpful assistant.{tb}<|im_end|>\n");
            out.insert_str(0, &sys);
        }
    }

    out.push_str("<|im_start|>assistant\n");
    if no_think {
        out.push_str("<think>\n\n</think>\n\n");
    }
    (out, no_think)
}

fn extract_text_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut buf = String::new();
            for p in parts {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    if let Some(txt) = p.get("text").and_then(|t| t.as_str()) {
                        buf.push_str(txt);
                    }
                }
            }
            buf
        }
        _ => String::new(),
    }
}

/// Stateful `<think>...</think>` splitter for streaming token pieces.
struct ThinkSplitter {
    in_think: bool,
    pending: String,
    think_tokens: u64,
    content_tokens: u64,
}

impl ThinkSplitter {
    fn new() -> Self {
        Self {
            in_think: false,
            pending: String::new(),
            think_tokens: 0,
            content_tokens: 0,
        }
    }

    /// Feed one decoded token piece; returns `(reasoning_delta, content_delta)`.
    fn push(&mut self, piece: &str) -> (String, String) {
        self.pending.push_str(piece);
        let mut reasoning = String::new();
        let mut content = String::new();

        loop {
            if !self.in_think {
                if let Some(idx) = self.pending.find("<think>") {
                    content.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                let keep = partial_tag_suffix(&self.pending, "<think>");
                let emit = self.pending.len() - keep;
                if emit > 0 {
                    content.push_str(&self.pending[..emit]);
                    self.pending.drain(..emit);
                }
                break;
            } else {
                if let Some(idx) = self.pending.find("</think>") {
                    reasoning.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                let keep = partial_tag_suffix(&self.pending, "</think>");
                let emit = self.pending.len() - keep;
                if emit > 0 {
                    reasoning.push_str(&self.pending[..emit]);
                    self.pending.drain(..emit);
                }
                break;
            }
        }

        if !reasoning.is_empty() {
            self.think_tokens += 1;
        }
        if !content.is_empty() {
            self.content_tokens += 1;
        }
        (reasoning, content)
    }

    fn flush(&mut self) -> (String, String) {
        if self.pending.is_empty() {
            return (String::new(), String::new());
        }
        let rem = std::mem::take(&mut self.pending);
        if self.in_think {
            (rem, String::new())
        } else {
            (String::new(), rem)
        }
    }
}

fn partial_tag_suffix(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

pub fn build_engine_request(payload: &Value) -> EngineRequest {
    let (prompt, no_think) = format_chatml_prompt(payload);
    let max_tokens = payload
        .get("max_completion_tokens")
        .or_else(|| payload.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(512);
    let temperature = payload
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let top_p = payload
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.95);
    let top_k = payload
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(20);
    let min_p = payload
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let rep_penalty = payload
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let seed = payload.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);

    EngineRequest {
        prompt,
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        rep_penalty,
        seed,
        no_think,
    }
}

/// Handle an OpenAI `/v1/chat/completions` request against a local Unix-socket engine.
#[allow(clippy::too_many_arguments)]
pub async fn handle_chat_completions(
    sock_path: &Path,
    vm_id: String,
    resolved_model: String,
    payload: Value,
    metrics: MetricsRegistry,
    cold_boot_ms: f64,
    started: Instant,
) -> Response {
    let stream_mode = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let engine_req = build_engine_request(&payload);

    let mut conn = match UnixStream::connect(sock_path).await {
        Ok(c) => c,
        Err(e) => {
            metrics.on_request_end(&vm_id, None);
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse {
                    error: format!("engine unix socket error ({}): {e}", sock_path.display()),
                }),
            )
                .into_response();
        }
    };

    let mut req_line = match serde_json::to_string(&engine_req) {
        Ok(s) => s,
        Err(e) => {
            metrics.on_request_end(&vm_id, None);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("failed to serialize engine request: {e}"),
                }),
            )
                .into_response();
        }
    };
    req_line.push('\n');
    if let Err(e) = conn.write_all(req_line.as_bytes()).await {
        metrics.on_request_end(&vm_id, None);
        return (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse {
                error: format!("engine write error: {e}"),
            }),
        )
            .into_response();
    }

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = Utc::now().timestamp();

    if stream_mode {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);

        tokio::spawn(async move {
            let mut reader = BufReader::new(conn);
            let mut line = String::new();
            let mut splitter = ThinkSplitter::new();
            let mut first_token_at: Option<Instant> = None;
            let mut streamed_tokens: u64 = 0;
            let mut done_evt: Option<EngineEvent> = None;

            // Emit initial role chunk
            let role_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resolved_model,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": Value::Null
                }]
            });
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {role_chunk}\n\n"))))
                .await;

            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(evt) = serde_json::from_str::<EngineEvent>(trimmed) else {
                            continue;
                        };
                        if let Some(err) = evt.error {
                            let err_chunk = json!({ "error": { "message": err } });
                            let _ = tx
                                .send(Ok(Bytes::from(format!("data: {err_chunk}\n\n"))))
                                .await;
                            break;
                        }
                        if let Some(piece) = evt.t.as_deref() {
                            if first_token_at.is_none() {
                                let now = Instant::now();
                                first_token_at = Some(now);
                                metrics.on_first_token(
                                    &vm_id,
                                    now.duration_since(started).as_secs_f64() * 1000.0,
                                );
                            }
                            streamed_tokens += 1;
                            metrics.on_tokens(&vm_id, 1);
                            let (r_delta, c_delta) = splitter.push(piece);
                            if !r_delta.is_empty() || !c_delta.is_empty() {
                                let mut delta = serde_json::Map::new();
                                if !r_delta.is_empty() {
                                    delta.insert("reasoning_content".into(), json!(r_delta));
                                }
                                if !c_delta.is_empty() {
                                    delta.insert("content".into(), json!(c_delta));
                                }
                                let chunk = json!({
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": resolved_model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": Value::Object(delta),
                                        "finish_reason": Value::Null
                                    }]
                                });
                                if tx
                                    .send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                        if evt.done {
                            done_evt = Some(evt);
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }

            let (r_rem, c_rem) = splitter.flush();
            if !r_rem.is_empty() || !c_rem.is_empty() {
                let mut delta = serde_json::Map::new();
                if !r_rem.is_empty() {
                    delta.insert("reasoning_content".into(), json!(r_rem));
                }
                if !c_rem.is_empty() {
                    delta.insert("content".into(), json!(c_rem));
                }
                let chunk = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resolved_model,
                    "choices": [{
                        "index": 0,
                        "delta": Value::Object(delta),
                        "finish_reason": Value::Null
                    }]
                });
                let _ = tx.send(Ok(Bytes::from(format!("data: {chunk}\n\n")))).await;
            }

            let finish_reason = done_evt
                .as_ref()
                .and_then(|e| e.finish_reason.clone())
                .unwrap_or_else(|| "stop".into());
            let prompt_tokens = done_evt.as_ref().and_then(|e| e.prompt_tokens).unwrap_or(0);
            let completion_tokens = done_evt
                .as_ref()
                .and_then(|e| e.completion_tokens)
                .unwrap_or(streamed_tokens);

            let final_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resolved_model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens
                }
            });
            let _ = tx
                .send(Ok(Bytes::from(format!(
                    "data: {final_chunk}\n\ndata: [DONE]\n\n"
                ))))
                .await;

            record_trace(
                &metrics,
                &vm_id,
                &resolved_model,
                cold_boot_ms,
                started,
                first_token_at,
                completion_tokens,
                done_evt.as_ref(),
                splitter.think_tokens,
                splitter.content_tokens,
            );
        });

        let stream = async_stream_from_rx(rx);
        return Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream; charset=utf-8")
            .header("cache-control", "no-cache")
            .body(Body::from_stream(stream))
            .unwrap();
    }

    // Non-streaming JSON response
    let mut reader = BufReader::new(conn);
    let mut line = String::new();
    let mut splitter = ThinkSplitter::new();
    let mut reasoning_full = String::new();
    let mut content_full = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut streamed_tokens: u64 = 0;
    let mut done_evt: Option<EngineEvent> = None;

    loop {
        line.clear();
        match reader.read_line(&mut line).await {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(evt) = serde_json::from_str::<EngineEvent>(trimmed) else {
                    continue;
                };
                if let Some(err) = evt.error {
                    metrics.on_request_end(&vm_id, None);
                    return (StatusCode::BAD_GATEWAY, Json(ErrorResponse { error: err }))
                        .into_response();
                }
                if let Some(piece) = evt.t.as_deref() {
                    if first_token_at.is_none() {
                        let now = Instant::now();
                        first_token_at = Some(now);
                        metrics.on_first_token(
                            &vm_id,
                            now.duration_since(started).as_secs_f64() * 1000.0,
                        );
                    }
                    streamed_tokens += 1;
                    metrics.on_tokens(&vm_id, 1);
                    let (r, c) = splitter.push(piece);
                    reasoning_full.push_str(&r);
                    content_full.push_str(&c);
                }
                if evt.done {
                    done_evt = Some(evt);
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let (r_rem, c_rem) = splitter.flush();
    reasoning_full.push_str(&r_rem);
    content_full.push_str(&c_rem);

    let finish_reason = done_evt
        .as_ref()
        .and_then(|e| e.finish_reason.clone())
        .unwrap_or_else(|| "stop".into());
    let prompt_tokens = done_evt.as_ref().and_then(|e| e.prompt_tokens).unwrap_or(0);
    let completion_tokens = done_evt
        .as_ref()
        .and_then(|e| e.completion_tokens)
        .unwrap_or(streamed_tokens);

    record_trace(
        &metrics,
        &vm_id,
        &resolved_model,
        cold_boot_ms,
        started,
        first_token_at,
        completion_tokens,
        done_evt.as_ref(),
        splitter.think_tokens,
        splitter.content_tokens,
    );

    let mut message = serde_json::Map::new();
    message.insert("role".into(), json!("assistant"));
    message.insert("content".into(), json!(content_full));
    if !reasoning_full.is_empty() {
        message.insert("reasoning_content".into(), json!(reasoning_full));
    }

    let mut resp = json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": resolved_model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    });
    if let Some(d) = &done_evt {
        resp["timings"] = json!({
            "tokenize_ms": d.tokenize_ms,
            "prefill_ms": d.prefill_ms,
            "prefill_tok_s": d.prefill_tok_s,
            "ttft_ms": d.ttft_ms,
            "decode_ms": d.decode_ms,
            "decode_tok_s": d.decode_tok_s,
            "cached_tokens": d.cached_tokens,
        });
    }
    (StatusCode::OK, Json(resp)).into_response()
}

#[allow(clippy::too_many_arguments)]
fn record_trace(
    metrics: &MetricsRegistry,
    vm_id: &str,
    model: &str,
    cold_boot_ms: f64,
    started: Instant,
    first_token_at: Option<Instant>,
    completion_tokens: u64,
    done_evt: Option<&EngineEvent>,
    think_tokens: u64,
    content_tokens: u64,
) {
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = done_evt
        .and_then(|e| e.ttft_ms)
        .or_else(|| first_token_at.map(|t| t.duration_since(started).as_secs_f64() * 1000.0))
        .unwrap_or(total_ms);
    let decode_tok_s = done_evt.and_then(|e| e.decode_tok_s).unwrap_or_else(|| {
        let decode_s = (total_ms - ttft_ms).max(1.0) / 1000.0;
        completion_tokens as f64 / decode_s
    });
    metrics.on_request_end(vm_id, Some(decode_tok_s));
    let trace = RequestTrace {
        id: 0,
        timestamp: Utc::now(),
        vm_id: vm_id.to_string(),
        model: model.to_string(),
        status: 200,
        cold_boot_ms: (cold_boot_ms * 10.0).round() / 10.0,
        ttft_ms: Some((ttft_ms * 10.0).round() / 10.0),
        total_ms: (total_ms * 10.0).round() / 10.0,
        prompt_tokens: done_evt.and_then(|e| e.prompt_tokens),
        cached_tokens: done_evt.and_then(|e| e.cached_tokens),
        completion_tokens,
        decode_tok_s: Some((decode_tok_s * 10.0).round() / 10.0),
        tokenize_ms: done_evt.and_then(|e| e.tokenize_ms),
        prefill_ms: done_evt.and_then(|e| e.prefill_ms),
        prefill_tok_s: done_evt.and_then(|e| e.prefill_tok_s),
        decode_ms: done_evt.and_then(|e| e.decode_ms),
        think_tokens: Some(think_tokens),
        content_tokens: Some(content_tokens),
        majflt: None,
    };
    metrics.record_trace(trace);
}

fn async_stream_from_rx(
    mut rx: mpsc::Receiver<Result<Bytes, std::io::Error>>,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> {
    futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx))
}
