//! OpenAI Realtime API WebSocket proxy (`GET /v1/realtime`).
//!
//! `bared` stays model-agnostic: it applies auth, model ACL, scale-to-zero
//! VM boot, a scheduler permit held for the whole connection, and a strict
//! zero-tool safety guard (stripping any `tools` from `session.update` and
//! `response.create` events), then bridges the WebSocket bidirectionally to the
//! model engine's `/v1/realtime` endpoint.

use axum::{
    Json,
    extract::{
        Query, State,
        ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code},
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use bare_spec::ErrorResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::Value;
use std::time::Duration;
use tokio_tungstenite::{
    connect_async,
    tungstenite::Message as TungMsg,
};
use tracing::{info, warn};

use crate::proxy::{ProxyState, ensure_vm_running, resolve_model_for_proxy};
use crate::scheduler::WorkloadMode;

/// How long a new session waits for an exclusive GPU lease to end.
const PERMIT_WAIT: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 30 });

#[derive(Debug, Deserialize)]
pub struct RealtimeQuery {
    pub model: Option<String>,
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorResponse { error: msg.into() })).into_response()
}

/// Strip tool definitions from client events so realtime voice sessions are
/// strictly conversational with zero tool access. Both the session
/// (`session.update`) and a single response (`response.create`) can define tools.
///
/// The event is always re-serialized, so the engine sees exactly what was checked
/// (e.g. no duplicate keys). Returns `None` for invalid JSON, which must not be
/// forwarded because a more lenient engine might still accept it.
pub fn sanitize_client_event(text: &str) -> Option<String> {
    let mut val: Value = serde_json::from_str(text).ok()?;
    let target = match val.get("type").and_then(Value::as_str) {
        Some("session.update") => Some("session"),
        Some("response.create") => Some("response"),
        _ => None,
    };
    if let Some(obj) = target
        .and_then(|key| val.get_mut(key))
        .and_then(Value::as_object_mut)
    {
        obj.insert("tools".to_string(), Value::Array(Vec::new()));
        obj.insert("tool_choice".to_string(), Value::String("none".to_string()));
    }
    serde_json::to_string(&val).ok()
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

    // Taken before booting the VM and held until the socket closes, so sessions
    // respect exclusive leases and count as streaming work. A live session is never
    // batch work, whatever `x-runbare-mode` says.
    let mode = match WorkloadMode::parse_header(&headers, WorkloadMode::Streaming) {
        WorkloadMode::Benchmark => WorkloadMode::Benchmark,
        _ => WorkloadMode::Streaming,
    };
    let lease = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    let permit = match state
        .scheduler
        .acquire_request_permit_for_user(&auth.user, mode, lease, PERMIT_WAIT)
        .await
    {
        Ok(p) => p,
        Err(msg) => return err(StatusCode::SERVICE_UNAVAILABLE, msg),
    };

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
        let _permit = permit;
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
                    let Some(safe) = sanitize_client_event(t.as_str()) else {
                        return Ok(Some((close_code::INVALID, "events must be valid JSON")));
                    };
                    u_tx.send(TungMsg::Text(safe.into()))
                        .await
                        .map_err(|e| format!("upstream send: {e}"))?;
                }
                // Realtime client events are JSON text (audio is base64 inside them).
                // Binary frames could carry tool definitions past the guard.
                Message::Binary(_) => {
                    return Ok(Some((
                        close_code::UNSUPPORTED,
                        "binary frames are not supported",
                    )));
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
        Ok::<Option<(u16, &'static str)>, String>(None)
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

    let rejected = tokio::select! {
        r = c_to_u => r?,
        r = u_to_c => {
            r?;
            None
        }
    };
    if let Some((code, reason)) = rejected {
        warn!(reason, "realtime ws rejected client frame");
        let frame = CloseFrame {
            code,
            reason: reason.into(),
        };
        let _ = c_tx.send(Message::Close(Some(frame))).await;
        let _ = u_tx.send(TungMsg::Close(None)).await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        metrics::MetricsRegistry,
        scheduler::{LeaseRequest, Scheduler},
        services::ServiceManager,
        supervisor::ShimSupervisor,
    };
    use axum::{Router, routing::get};
    use bare_store::Store;
    use serde_json::json;
    use std::sync::Arc;
    use tokio::sync::mpsc;
    use tokio_tungstenite::tungstenite::Error as WsError;

    fn sanitized(event: Value) -> Value {
        serde_json::from_str(&sanitize_client_event(&event.to_string()).unwrap()).unwrap()
    }

    #[test]
    fn strips_tools_from_session_and_response_events() {
        for (kind, key) in [("session.update", "session"), ("response.create", "response")] {
            let out = sanitized(json!({
                "type": kind,
                key: {
                    "instructions": "Be helpful",
                    "tools": [{"type": "function", "name": "shell"}],
                    "tool_choice": "auto",
                },
            }));
            assert_eq!(out[key]["tools"], json!([]));
            assert_eq!(out[key]["tool_choice"], "none");
            assert_eq!(out[key]["instructions"], "Be helpful");
        }
    }

    #[test]
    fn leaves_other_events_alone() {
        for event in [
            json!({"type": "response.create"}),
            json!({"type": "input_audio_buffer.append", "audio": "AAAA"}),
        ] {
            assert_eq!(sanitized(event.clone()), event);
        }
    }

    #[test]
    fn ambiguous_json_cannot_hide_tools() {
        let dup = r#"{"type":"response.create","type":"x","response":{"tools":[1]}}"#;
        assert_eq!(sanitize_client_event(dup).unwrap().matches("type").count(), 1);
        assert_eq!(sanitize_client_event(r#"{"type":"session.update","x":NaN}"#), None);
    }

    #[tokio::test]
    async fn https_upstreams_have_tls_support() {
        // Not a TLS server, so the handshake fails, but it must be attempted.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { drop(listener.accept().await) });
        let e = connect_async(format!("wss://{addr}/")).await.unwrap_err();
        assert!(matches!(e, WsError::Io(_) | WsError::Tls(_)), "{e}");
        assert!(!e.to_string().contains("not compiled in"), "{e}");
    }

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr.to_string()
    }

    #[tokio::test]
    async fn session_respects_leases_and_guards_frames() {
        let (seen_tx, mut seen) = mpsc::unbounded_channel::<String>();
        let engine = serve(Router::new().route(
            "/v1/realtime",
            get(move |ws: WebSocketUpgrade| async move {
                ws.on_upgrade(move |mut socket| async move {
                    while let Some(Ok(msg)) = socket.recv().await {
                        if let Message::Text(t) = msg {
                            let _ = seen_tx.send(t.to_string());
                        }
                    }
                })
            }),
        ))
        .await;
        // SAFETY: only this test touches the variable.
        unsafe { std::env::set_var("BARED_REALTIME_UPSTREAM", format!("http://{engine}")) };

        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::open(dir.path()).unwrap());
        let scheduler = Scheduler::new();
        let state = ProxyState {
            supervisor: Arc::new(ShimSupervisor::new(Arc::clone(&store), None)),
            store,
            metrics: MetricsRegistry::new(None),
            scheduler: scheduler.clone(),
            services: ServiceManager::default(),
            openai_listen: None,
            max_loaded_models: None,
            http: reqwest::Client::new(),
            boot_locks: Default::default(),
            video_jobs: Default::default(),
        };
        let app = Router::new()
            .route("/v1/realtime", get(realtime_ws))
            .with_state(state);
        let url = format!("ws://{}/v1/realtime?model=missing", serve(app).await);

        // An exclusive lease keeps new sessions out.
        let lease = scheduler
            .acquire_benchmark_lease(LeaseRequest {
                mode: WorkloadMode::Benchmark,
                owner: "bench".into(),
                reason: "test".into(),
                ttl_secs: 60,
                unload_batch_vram: true,
            })
            .unwrap();
        match connect_async(&url).await {
            Err(WsError::Http(resp)) => assert_eq!(resp.status().as_u16(), 503),
            other => panic!("expected 503, got {other:?}"),
        }
        assert_eq!(scheduler.status().streaming_inflight, 0);
        assert!(scheduler.release_lease(&lease.lease_id));

        // The permit is held while the session is open.
        let (mut client, _) = connect_async(&url).await.unwrap();
        let event = json!({"type": "response.create", "response": {"tools": [{"name": "shell"}]}});
        client
            .send(TungMsg::Text(event.to_string().into()))
            .await
            .unwrap();
        let forwarded = tokio::time::timeout(Duration::from_secs(5), seen.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(!forwarded.contains("shell"), "{forwarded}");
        assert_eq!(scheduler.status().streaming_inflight, 1);

        // A binary frame closes the session and releases the permit.
        client
            .send(TungMsg::Binary(event.to_string().into_bytes().into()))
            .await
            .unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(5), client.next())
            .await
            .unwrap();
        match reply {
            Some(Ok(TungMsg::Close(Some(f)))) => assert_eq!(u16::from(f.code), 1003),
            other => panic!("expected close, got {other:?}"),
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while scheduler.status().streaming_inflight != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("permit released");
        assert!(seen.try_recv().is_err(), "binary frame reached the engine");
    }
}
