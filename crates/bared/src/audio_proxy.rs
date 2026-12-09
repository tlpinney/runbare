//! Generic speech-to-text hook: `POST /v1/audio/transcriptions`.
//!
//! `bared` does no audio work here. It reads only the multipart `model` field,
//! applies the usual auth, model ACL, scheduler permit and scale-to-zero boot,
//! then forwards the original request unchanged to the model's engine. Audio
//! engines (packaged outside this repo) serve the OpenAI transcription API
//! over HTTP on their endpoint, either `http://host:port` or `unix:///path`.

use axum::{
    Json,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bare_spec::ErrorResponse;
use http_body_util::{BodyExt, Full};
use std::time::Duration;
use tracing::info;

use crate::proxy::{ProxyState, ensure_vm_running, resolve_model_for_proxy};
use crate::scheduler::WorkloadMode;

/// Upload cap (an hour of 48 kHz stereo WAV is ~690 MB).
pub const MAX_UPLOAD_BYTES: usize = 1024 * 1024 * 1024;
const PATH: &str = "/v1/audio/transcriptions";

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorResponse { error: msg.into() })).into_response()
}

/// The `model` field of a multipart body, without buffering other fields'
/// contents beyond what the parser streams past.
pub async fn multipart_model(content_type: &str, body: Bytes) -> Result<String, String> {
    let boundary = multer::parse_boundary(content_type)
        .map_err(|_| "expected a multipart/form-data body".to_string())?;
    let stream = futures_util::stream::once(async move { Ok::<_, std::io::Error>(body) });
    let mut mp = multer::Multipart::new(stream, boundary);
    while let Some(field) = mp
        .next_field()
        .await
        .map_err(|e| format!("bad multipart body: {e}"))?
    {
        if field.name() == Some("model") {
            let text = field
                .text()
                .await
                .map_err(|e| format!("bad 'model' field: {e}"))?;
            return Ok(text.trim().to_string());
        }
    }
    Err("missing 'model' field".into())
}

/// Forward a request to an engine endpoint and return its response as-is.
pub async fn forward(
    endpoint: &str,
    content_type: &HeaderValue,
    body: Bytes,
) -> Result<(StatusCode, HeaderValue, Bytes), String> {
    if let Some(sock) = endpoint.strip_prefix("unix://") {
        let stream = tokio::net::UnixStream::connect(sock)
            .await
            .map_err(|e| format!("engine socket {sock}: {e}"))?;
        let (mut sender, conn) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                .await
                .map_err(|e| format!("engine handshake: {e}"))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = hyper::Request::post(PATH)
            .header(header::HOST, "engine")
            .header(header::CONTENT_TYPE, content_type)
            .body(Full::new(body))
            .map_err(|e| e.to_string())?;
        let res = sender
            .send_request(req)
            .await
            .map_err(|e| format!("engine request: {e}"))?;
        let status = StatusCode::from_u16(res.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let ct = res
            .headers()
            .get(header::CONTENT_TYPE)
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static("application/json"));
        let bytes = res
            .into_body()
            .collect()
            .await
            .map_err(|e| format!("engine response: {e}"))?
            .to_bytes();
        return Ok((status, ct, bytes));
    }
    let res = reqwest::Client::new()
        .post(format!("{}{PATH}", endpoint.trim_end_matches('/')))
        .header(header::CONTENT_TYPE.as_str(), content_type.as_bytes())
        .body(body)
        .send()
        .await
        .map_err(|e| format!("engine request: {e}"))?;
    let status = StatusCode::from_u16(res.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let ct = res
        .headers()
        .get(header::CONTENT_TYPE.as_str())
        .and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok())
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let bytes = res
        .bytes()
        .await
        .map_err(|e| format!("engine response: {e}"))?;
    Ok((status, ct, bytes))
}

pub async fn transcriptions(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(content_type) = headers.get(header::CONTENT_TYPE).cloned() else {
        return err(
            StatusCode::BAD_REQUEST,
            "expected a multipart/form-data body",
        );
    };
    let model = match multipart_model(content_type.to_str().unwrap_or(""), body.clone()).await {
        Ok(m) if !m.is_empty() => m,
        Ok(_) => return err(StatusCode::BAD_REQUEST, "empty 'model' field"),
        Err(msg) => return err(StatusCode::BAD_REQUEST, msg),
    };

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
    let lease = headers
        .get("x-runbare-lease")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    let mode = WorkloadMode::parse_header(&headers, WorkloadMode::Batch);
    let _permit = match state
        .scheduler
        .acquire_request_permit_for_user(&auth.user, mode, lease, Duration::from_secs(30))
        .await
    {
        Ok(p) => p,
        Err(msg) => return err(StatusCode::SERVICE_UNAVAILABLE, msg),
    };

    let started = std::time::Instant::now();
    let vm = match ensure_vm_running(&state, &resolved).await {
        Ok(vm) => vm,
        Err((status, msg)) => return err(status, msg),
    };
    state.metrics.on_request_start(&vm.id);
    let result = forward(&vm.endpoint, &content_type, body).await;
    state.metrics.on_request_end(&vm.id, None);
    match result {
        Ok((status, ct, bytes)) => {
            info!(model = %resolved, user = %auth.user, status = status.as_u16(),
                wall_ms = started.elapsed().as_millis() as u64, "audio request forwarded");
            Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from(bytes))
                .unwrap()
        }
        Err(msg) => err(StatusCode::BAD_GATEWAY, msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::post};

    const CT: &str = "multipart/form-data; boundary=X";

    fn body(fields: &[(&str, &str)]) -> Bytes {
        let mut s = String::new();
        for (k, v) in fields {
            s.push_str(&format!(
                "--X\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
            ));
        }
        s.push_str("--X--\r\n");
        Bytes::from(s)
    }

    #[tokio::test]
    async fn reads_model_field_only() {
        let b = body(&[
            ("file", "RIFF....not parsed"),
            ("model", " parakeet-ultra \n"),
        ]);
        assert_eq!(multipart_model(CT, b).await.unwrap(), "parakeet-ultra");
        assert!(
            multipart_model(CT, body(&[("file", "x")]))
                .await
                .unwrap_err()
                .contains("missing")
        );
        assert!(
            multipart_model("application/json", body(&[]))
                .await
                .is_err()
        );
    }

    /// A stand-in engine that echoes what it received, so the test can check
    /// the body and content type arrive unchanged.
    fn echo_engine() -> Router {
        Router::new().route(
            PATH,
            post(|headers: HeaderMap, b: Bytes| async move {
                let ct = headers
                    .get(header::CONTENT_TYPE)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                (
                    StatusCode::CREATED,
                    [(header::CONTENT_TYPE, "text/vtt")],
                    format!("{ct}|{}", b.len()),
                )
            }),
        )
    }

    #[tokio::test]
    async fn forwards_unchanged_over_unix_socket_and_http() {
        let b = body(&[("model", "m"), ("file", "audio-bytes")]);
        let ct = HeaderValue::from_static(CT);
        let expect = format!("{CT}|{}", b.len());

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("engine.sock");
        let ul = tokio::net::UnixListener::bind(&sock).unwrap();
        tokio::spawn(async move { axum::serve(ul, echo_engine()).await.unwrap() });
        let (s, rct, out) = forward(&format!("unix://{}", sock.display()), &ct, b.clone())
            .await
            .unwrap();
        assert_eq!(
            (s, rct.to_str().unwrap(), std::str::from_utf8(&out).unwrap()),
            (StatusCode::CREATED, "text/vtt", expect.as_str())
        );

        let tl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tl.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(tl, echo_engine()).await.unwrap() });
        let (s, _, out) = forward(&format!("http://{addr}"), &ct, b).await.unwrap();
        assert_eq!(
            (s, std::str::from_utf8(&out).unwrap()),
            (StatusCode::CREATED, expect.as_str())
        );

        assert!(
            forward("unix:///nonexistent/engine.sock", &ct, Bytes::new())
                .await
                .is_err()
        );
    }
}
