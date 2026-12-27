//! OpenAI Realtime API WebSocket proxy (`GET /v1/realtime`).
//!
//! `bared` stays model-agnostic: it applies auth, model ACL, scale-to-zero
//! VM boot, and a strict zero-tool safety guard (stripping any `tools` from
//! `session.update` events), then bridges the WebSocket bidirectionally to the
//! model engine's `/v1/realtime` endpoint.

use axum::{
    Json,
    extract::{
        Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bare_spec::ErrorResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use tokio_tungstenite::{
    connect_async,
    tungstenite::Message as TungMsg,
};
use tracing::{info, warn};

use crate::proxy::{ProxyState, ensure_vm_running, resolve_model_for_proxy};

#[derive(Debug, Deserialize)]
pub struct RealtimeQuery {
    pub model: Option<String>,
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorResponse { error: msg.into() })).into_response()
}

/// Strip any tool definitions from client `session.update` events so realtime
/// voice sessions are strictly conversational with zero tool access.
pub fn sanitize_client_event(text: &str) -> String {
    let Ok(mut val) = serde_json::from_str::<Value>(text) else {
        return text.to_string();
    };
    let is_session_update = val
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "session.update");
    if is_session_update {
        if let Some(session) = val.get_mut("session").and_then(Value::as_object_mut) {
            session.insert("tools".to_string(), Value::Array(Vec::new()));
            session.insert("tool_choice".to_string(), Value::String("none".to_string()));
        }
        if let Ok(out) = serde_json::to_string(&val) {
            return out;
        }
    }
    text.to_string()
}

pub async fn realtime_ws(
    State(state): State<ProxyState>,
    Query(query): Query<RealtimeQuery>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let model = query
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("fish-realtime-1-mini:latest")
        .to_string();

    let auth = match state.scheduler.authenticate(&headers) {
        Ok(id) => id,
        Err(msg) => return err(StatusCode::UNAUTHORIZED, msg),
    };
    let resolved = resolve_model_for_proxy(&state, &model, false).await;
    if !auth.can_access_model(&resolved) && !auth.can_access_model(&model) {
        return err(
            StatusCode::FORBIDDEN,
            format!(
                "user '{}' is not permitted to access model '{resolved}'",
                auth.user
            ),
        );
    }

    let (endpoint, vm_id) = match ensure_vm_running(&state, &resolved).await {
        Ok(vm) => (vm.endpoint, vm.id),
        Err((status, msg)) => {
            if let Ok(fallback) = std::env::var("BARED_REALTIME_UPSTREAM") {
                let fb = fallback.trim().to_string();
                if !fb.is_empty() {
                    (fb, format!("realtime-upstream:{resolved}"))
                } else {
                    return err(status, msg);
                }
            } else {
                return err(status, msg);
            }
        }
    };
    let user = auth.user.clone();
    let metrics = state.metrics.clone();

    ws.on_upgrade(move |socket| async move {
        metrics.on_request_start(&vm_id);
        info!(model = %resolved, user = %user, endpoint = %endpoint, "realtime ws connected");
        if let Err(e) = bridge_ws(socket, &endpoint, &resolved).await {
            warn!(model = %resolved, error = %e, "realtime ws closed with error");
        } else {
            info!(model = %resolved, user = %user, "realtime ws closed");
        }
        metrics.on_request_end(&vm_id, None);
    })
}

async fn bridge_ws(client: WebSocket, endpoint: &str, model: &str) -> Result<(), String> {
    if let Some(sock_path) = endpoint.strip_prefix("unix://") {
        let stream = tokio::net::UnixStream::connect(sock_path)
            .await
            .map_err(|e| format!("engine unix socket {sock_path}: {e}"))?;
        let url = format!("ws://engine/v1/realtime?model={model}");
        let (upstream, _) = tokio_tungstenite::client_async(url, stream)
            .await
            .map_err(|e| format!("engine ws handshake: {e}"))?;
        return pump(client, upstream).await;
    }

    let ws_base = if let Some(rest) = endpoint.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if let Some(rest) = endpoint.strip_prefix("https://") {
        format!("wss://{rest}")
    } else {
        endpoint.to_string()
    };
    let url = format!("{}/v1/realtime?model={model}", ws_base.trim_end_matches('/'));
    let (upstream, _) = connect_async(&url)
        .await
        .map_err(|e| format!("upstream ws connect {url}: {e}"))?;
    pump(client, upstream).await
}

async fn pump<S>(client: WebSocket, upstream: tokio_tungstenite::WebSocketStream<S>) -> Result<(), String>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (mut c_tx, mut c_rx) = client.split();
    let (mut u_tx, mut u_rx) = upstream.split();

    let c_to_u = async {
        while let Some(msg) = c_rx.next().await {
            let msg = msg.map_err(|e| format!("client recv: {e}"))?;
            match msg {
                Message::Text(t) => {
                    let safe = sanitize_client_event(t.as_str());
                    u_tx.send(TungMsg::Text(safe.into()))
                        .await
                        .map_err(|e| format!("upstream send: {e}"))?;
                }
                Message::Binary(b) => {
                    u_tx.send(TungMsg::Binary(b))
                        .await
                        .map_err(|e| format!("upstream send: {e}"))?;
                }
                Message::Ping(p) => {
                    u_tx.send(TungMsg::Ping(p))
                        .await
                        .map_err(|e| format!("upstream ping: {e}"))?;
                }
                Message::Pong(p) => {
                    u_tx.send(TungMsg::Pong(p))
                        .await
                        .map_err(|e| format!("upstream pong: {e}"))?;
                }
                Message::Close(_) => {
                    let _ = u_tx.send(TungMsg::Close(None)).await;
                    break;
                }
            }
        }
        Ok::<(), String>(())
    };

    let u_to_c = async {
        while let Some(msg) = u_rx.next().await {
            let msg = msg.map_err(|e| format!("upstream recv: {e}"))?;
            match msg {
                TungMsg::Text(t) => {
                    c_tx.send(Message::Text(t.as_str().into()))
                        .await
                        .map_err(|e| format!("client send: {e}"))?;
                }
                TungMsg::Binary(b) => {
                    c_tx.send(Message::Binary(b))
                        .await
                        .map_err(|e| format!("client send: {e}"))?;
                }
                TungMsg::Ping(p) => {
                    c_tx.send(Message::Ping(p))
                        .await
                        .map_err(|e| format!("client ping: {e}"))?;
                }
                TungMsg::Pong(p) => {
                    c_tx.send(Message::Pong(p))
                        .await
                        .map_err(|e| format!("client pong: {e}"))?;
                }
                TungMsg::Close(_) => {
                    let _ = c_tx.send(Message::Close(None)).await;
                    break;
                }
                TungMsg::Frame(_) => {}
            }
        }
        Ok::<(), String>(())
    };

    tokio::select! {
        r = c_to_u => r,
        r = u_to_c => r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_tools_from_session_update() {
        let input = r#"{"type":"session.update","session":{"instructions":"Be helpful","tools":[{"type":"function","name":"shell"}],"tool_choice":"auto"}}"#;
        let out = sanitize_client_event(input);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["session"]["tools"], Value::Array(vec![]));
        assert_eq!(v["session"]["tool_choice"], Value::String("none".into()));
        assert_eq!(v["session"]["instructions"], Value::String("Be helpful".into()));
    }
}
