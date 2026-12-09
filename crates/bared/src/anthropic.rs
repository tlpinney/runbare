use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::time::Instant;
use uuid::Uuid;

use crate::proxy::{ProxyState, ensure_vm_running, resolve_model_for_proxy};

/// Anthropic Messages API (`POST /v1/messages`) translated to/from the VM's
/// OpenAI `/v1/chat/completions` endpoint so Claude Code and Anthropic SDKs
/// work out of the box against local bare-metal micro-VMs.
pub async fn messages(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let requested_model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    if requested_model.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing 'model' field in request body",
        );
    }

    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => {
            return anthropic_error(StatusCode::UNAUTHORIZED, "authentication_error", &msg);
        }
    };
    let resolved_model = resolve_model_for_proxy(&state, &requested_model, true).await;
    if !auth.can_access_model(&resolved_model) && !auth.can_access_model(&requested_model) {
        return anthropic_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            &format!(
                "user '{}' is not permitted to access model '{}'",
                auth.user, resolved_model
            ),
        );
    }

    let req_mode = crate::scheduler::WorkloadMode::parse_header(
        &headers,
        crate::scheduler::WorkloadMode::Streaming,
    );
    let req_user = auth.user;
    let lease_hdr = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim());
    let _permit = match state
        .scheduler
        .acquire_request_permit_for_user(
            &req_user,
            req_mode,
            lease_hdr,
            std::time::Duration::from_secs(30),
        )
        .await
    {
        Ok(p) => p,
        Err(msg) => {
            return anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                &msg,
            );
        }
    };

    let started = Instant::now();

    let vm = match ensure_vm_running(&state, &resolved_model).await {
        Ok(vm) => vm,
        Err((status, msg)) => {
            return anthropic_error(status, "api_error", &msg);
        }
    };

    let want_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let mut oai_body = translate_request_to_openai(&payload, &resolved_model);
    oai_body["stream"] = json!(want_stream);
    if want_stream {
        oai_body["stream_options"] = json!({ "include_usage": true });
    }

    state.metrics.on_request_start(&vm.id);

    let upstream_url = format!("{}/v1/chat/completions", vm.endpoint);
    let mut req = state.http.post(&upstream_url).json(&oai_body);
    if let Some(auth) = headers.get("authorization") {
        req = req.header("authorization", auth);
    }

    let upstream = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            state.metrics.on_request_end(&vm.id, None);
            return anthropic_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                &format!("upstream VM error: {e}"),
            );
        }
    };

    if !upstream.status().is_success() {
        let status = StatusCode::from_u16(upstream.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        let text = upstream.text().await.unwrap_or_default();
        state.metrics.on_request_end(&vm.id, None);
        return anthropic_error(status, "api_error", text.trim());
    }

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());

    if !want_stream {
        let oai_resp: Value = match upstream.json().await {
            Ok(v) => v,
            Err(e) => {
                state.metrics.on_request_end(&vm.id, None);
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    &format!("invalid upstream JSON: {e}"),
                );
            }
        };
        let output_tokens = oai_resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        let elapsed = started.elapsed();
        if output_tokens > 0 {
            state
                .metrics
                .on_first_token(&vm.id, elapsed.as_secs_f64() * 1000.0);
            state.metrics.on_tokens(&vm.id, output_tokens);
        }
        let rate = if output_tokens > 1 && elapsed.as_secs_f64() > 0.001 {
            Some((output_tokens as f64) / elapsed.as_secs_f64())
        } else {
            None
        };
        state.metrics.on_request_end(&vm.id, rate);

        let anth = translate_response_to_anthropic(&oai_resp, &msg_id, &requested_model);
        return Json(anth).into_response();
    }

    // Streaming: translate OpenAI SSE chunks into Anthropic SSE events
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Bytes>();
    let metrics = state.metrics.clone();
    let vm_id = vm.id.clone();

    tokio::spawn(async move {
        let mut sse_stream = upstream.bytes_stream();
        let mut buf = String::new();
        let mut sent_start = false;
        let mut sent_block_start = false;
        let mut first_token_at: Option<Instant> = None;
        let mut streamed_tokens: u64 = 0;
        let mut input_tokens: u64 = 0;
        let mut reported_output_tokens: Option<u64> = None;
        let mut stop_reason = "end_turn".to_string();

        let send_ev = |tx: &tokio::sync::mpsc::UnboundedSender<Bytes>, ev: &str, data: &Value| {
            let s = format!("event: {ev}\ndata: {data}\n\n");
            let _ = tx.send(Bytes::from(s));
        };

        'outer: while let Some(chunk) = sse_stream.next().await {
            let Ok(bytes) = chunk else {
                break;
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                let Some(data) = line.strip_prefix("data:").map(str::trim_start) else {
                    continue;
                };
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };

                if let Some(u) = v.get("usage") {
                    if let Some(pt) = u.get("prompt_tokens").and_then(|t| t.as_u64()) {
                        input_tokens = pt;
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|t| t.as_u64()) {
                        reported_output_tokens = Some(ct);
                    }
                }

                if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
                    stop_reason = map_finish_reason(fr).to_string();
                }

                if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                    if !delta.is_empty() {
                        if !sent_start {
                            sent_start = true;
                            send_ev(
                                &tx,
                                "message_start",
                                &json!({
                                    "type": "message_start",
                                    "message": {
                                        "id": msg_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "model": requested_model,
                                        "content": [],
                                        "stop_reason": Value::Null,
                                        "stop_sequence": Value::Null,
                                        "usage": { "input_tokens": input_tokens, "output_tokens": 0 }
                                    }
                                }),
                            );
                        }
                        if !sent_block_start {
                            sent_block_start = true;
                            send_ev(
                                &tx,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": { "type": "text", "text": "" }
                                }),
                            );
                        }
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

                        send_ev(
                            &tx,
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": delta }
                            }),
                        );
                    }
                }
            }
        }

        if !sent_start {
            send_ev(
                &tx,
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": requested_model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": { "input_tokens": input_tokens, "output_tokens": 0 }
                    }
                }),
            );
        }
        if sent_block_start {
            send_ev(
                &tx,
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": 0 }),
            );
        }

        let output_tokens = reported_output_tokens.unwrap_or(streamed_tokens);
        if let Some(rep) = reported_output_tokens {
            if rep > streamed_tokens {
                metrics.on_tokens(&vm_id, rep - streamed_tokens);
            }
        }
        send_ev(
            &tx,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                "usage": { "output_tokens": output_tokens }
            }),
        );
        send_ev(&tx, "message_stop", &json!({ "type": "message_stop" }));

        let final_rate = if output_tokens > 1 {
            let secs = first_token_at
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or_else(|| started.elapsed().as_secs_f64());
            if secs > 0.001 {
                Some((output_tokens.saturating_sub(1) as f64) / secs)
            } else {
                None
            }
        } else {
            None
        };
        metrics.on_request_end(&vm_id, final_rate);
    });

    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        let bytes = rx.recv().await?;
        Some((Ok::<Bytes, std::io::Error>(bytes), rx))
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn translate_request_to_openai(payload: &Value, resolved_model: &str) -> Value {
    let mut oai_msgs: Vec<Value> = Vec::new();

    if let Some(sys) = payload.get("system") {
        let text = extract_text_content(sys);
        if !text.is_empty() {
            oai_msgs.push(json!({ "role": "system", "content": text }));
        }
    }

    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let content = m.get("content").unwrap_or(&Value::Null);

            if let Some(arr) = content.as_array() {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();

                for block in arr {
                    match block.get("type").and_then(|t| t.as_str()) {
                        Some("text") => {
                            if let Some(t) = block.get("text").and_then(|s| s.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        Some("tool_use") => {
                            let id = block.get("id").and_then(|s| s.as_str()).unwrap_or("");
                            let name = block.get("name").and_then(|s| s.as_str()).unwrap_or("");
                            let args = block
                                .get("input")
                                .map(|v| v.to_string())
                                .unwrap_or_else(|| "{}".to_string());
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            }));
                        }
                        Some("tool_result") => {
                            let id = block
                                .get("tool_use_id")
                                .and_then(|s| s.as_str())
                                .unwrap_or("");
                            let res_txt = block
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": id,
                                "content": res_txt
                            }));
                        }
                        _ => {}
                    }
                }

                if !tool_calls.is_empty() {
                    let mut obj = json!({ "role": role, "tool_calls": tool_calls });
                    if !text_parts.is_empty() {
                        obj["content"] = json!(text_parts.join("\n"));
                    }
                    oai_msgs.push(obj);
                } else if !text_parts.is_empty() {
                    oai_msgs.push(json!({ "role": role, "content": text_parts.join("\n") }));
                }
                for tr in tool_results {
                    oai_msgs.push(tr);
                }
            } else {
                let text = extract_text_content(content);
                oai_msgs.push(json!({ "role": role, "content": text }));
            }
        }
    }

    let mut out = json!({
        "model": resolved_model,
        "messages": oai_msgs,
        "max_tokens": payload.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(1024),
    });

    if let Some(t) = payload.get("temperature") {
        out["temperature"] = t.clone();
    }
    if let Some(p) = payload.get("top_p") {
        out["top_p"] = p.clone();
    }
    if let Some(stop) = payload.get("stop_sequences") {
        out["stop"] = stop.clone();
    }
    if let Some(tools) = payload.get("tools").and_then(|t| t.as_array()) {
        let oai_tools: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?;
                let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
                let params = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                Some(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": params
                    }
                }))
            })
            .collect();
        if !oai_tools.is_empty() {
            out["tools"] = json!(oai_tools);
        }
    }

    out
}

fn translate_response_to_anthropic(oai: &Value, msg_id: &str, requested_model: &str) -> Value {
    let choice = &oai["choices"][0];
    let msg = &choice["message"];
    let mut content_blocks: Vec<Value> = Vec::new();

    if let Some(text) = msg.get("content").and_then(|c| c.as_str()) {
        if !text.is_empty() {
            content_blocks.push(json!({ "type": "text", "text": text }));
        }
    }
    if let Some(calls) = msg.get("tool_calls").and_then(|c| c.as_array()) {
        for call in calls {
            let id = call
                .get("id")
                .and_then(|s| s.as_str())
                .unwrap_or("toolu_0");
            let name = call["function"]["name"].as_str().unwrap_or("");
            let input: Value = call["function"]["arguments"]
                .as_str()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_else(|| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input
            }));
        }
    }
    if content_blocks.is_empty() {
        content_blocks.push(json!({ "type": "text", "text": "" }));
    }

    let stop_reason = choice
        .get("finish_reason")
        .and_then(|s| s.as_str())
        .map(map_finish_reason)
        .unwrap_or("end_turn");

    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": oai["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            "output_tokens": oai["usage"]["completion_tokens"].as_u64().unwrap_or(0)
        }
    })
}

fn extract_text_content(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    b.get("text").and_then(|s| s.as_str())
                } else {
                    b.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

fn map_finish_reason(reason: &str) -> &'static str {
    match reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

fn anthropic_error(status: StatusCode, err_type: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message
            }
        })),
    )
        .into_response()
}
