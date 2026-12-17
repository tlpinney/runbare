//! Generic managed HTTP/WebSocket services (`services.toml`) for `bared`.
//!
//! Lets `bared` own the listening port for non-LLM GPU workloads (ComfyUI,
//! Whisper/TTS servers, image/video workers), scale them to zero (`0 MiB` GPU)
//! when idle or when a `benchmark` lease is active, wake them on demand when
//! requests arrive, and record request traces into `telemetry.db` and `/ui`.

use anyhow::{Context, Result};
use bare_spec::RequestTrace;
use bytes::Bytes;
use chrono::Utc;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::header::{CONNECTION, UPGRADE};
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::{Child, Command};
use tracing::{info, warn};

use crate::metrics::MetricsRegistry;
use crate::scheduler::{BatchWorkerHeartbeat, Scheduler};

#[derive(Debug, Clone, Deserialize)]
pub struct ServicesConfig {
    #[serde(default)]
    pub service: Vec<ServiceSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServiceSpec {
    pub name: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub owner: Option<String>,
    pub listen: String,
    pub upstream: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub workdir: Option<PathBuf>,
    #[serde(default)]
    pub env_file: Option<PathBuf>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub health_path: Option<String>,
    #[serde(default = "default_startup_timeout")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_idle_timeout")]
    pub idle_timeout_secs: u64,
    #[serde(default = "default_true")]
    pub evict_on_benchmark: bool,
}

fn default_kind() -> String {
    "service".to_string()
}
fn default_startup_timeout() -> u64 {
    60
}
fn default_idle_timeout() -> u64 {
    300
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceSnapshot {
    pub name: String,
    pub kind: String,
    pub owner: Option<String>,
    pub listen: String,
    pub state: String,
    pub pid: Option<u32>,
    pub in_flight: usize,
    pub requests_total: u64,
    pub idle_secs: Option<u64>,
    pub idle_timeout_secs: u64,
}

struct RunningChild {
    child: Child,
    pid: u32,
}

struct ManagedService {
    spec: ServiceSpec,
    child: tokio::sync::Mutex<Option<RunningChild>>,
    start_lock: tokio::sync::Mutex<()>,
    in_flight: AtomicUsize,
    requests_total: AtomicU64,
    last_active: Mutex<Instant>,
    starting: std::sync::atomic::AtomicBool,
}

impl ManagedService {
    fn new(spec: ServiceSpec) -> Self {
        Self {
            spec,
            child: tokio::sync::Mutex::new(None),
            start_lock: tokio::sync::Mutex::new(()),
            in_flight: AtomicUsize::new(0),
            requests_total: AtomicU64::new(0),
            last_active: Mutex::new(Instant::now()),
            starting: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn touch(&self) {
        if let Ok(mut g) = self.last_active.lock() {
            *g = Instant::now();
        }
    }

    async fn is_alive(&self) -> Option<u32> {
        let mut g = self.child.lock().await;
        if let Some(rc) = g.as_mut() {
            match rc.child.try_wait() {
                Ok(None) => return Some(rc.pid),
                Ok(Some(status)) => {
                    warn!(service = %self.spec.name, ?status, "managed service exited");
                    *g = None;
                }
                Err(e) => {
                    warn!(service = %self.spec.name, error = %e, "failed checking service status");
                    *g = None;
                }
            }
        }
        None
    }

    async fn stop(&self, reason: &str) -> bool {
        let mut g = self.child.lock().await;
        let Some(mut rc) = g.take() else {
            return false;
        };
        let pid = rc.pid;
        info!(service = %self.spec.name, pid, reason, "stopping managed service");
        #[cfg(unix)]
        {
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }
        let waited = tokio::time::timeout(Duration::from_secs(5), rc.child.wait()).await;
        if waited.is_err() {
            warn!(service = %self.spec.name, pid, "SIGTERM timed out; sending SIGKILL");
            let _ = rc.child.kill().await;
            let _ = rc.child.wait().await;
        }
        true
    }

    async fn ensure_running(&self) -> Result<f64> {
        if self.is_alive().await.is_some() {
            return Ok(0.0);
        }
        let _guard = self.start_lock.lock().await;
        if self.is_alive().await.is_some() {
            return Ok(0.0);
        }

        let t0 = Instant::now();
        self.starting.store(true, Ordering::SeqCst);
        let res = self.spawn_and_wait().await;
        self.starting.store(false, Ordering::SeqCst);
        res?;
        self.touch();
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    async fn spawn_and_wait(&self) -> Result<()> {
        let mut cmd = Command::new(&self.spec.command);
        cmd.args(&self.spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        if let Some(ref wd) = self.spec.workdir {
            cmd.current_dir(wd);
        }
        if let Some(ref env_file) = self.spec.env_file {
            for (k, v) in parse_env_file(env_file)
                .with_context(|| format!("reading env_file {}", env_file.display()))?
            {
                cmd.env(k, v);
            }
        }
        for (k, v) in &self.spec.env {
            cmd.env(k, v);
        }

        let child = cmd.spawn().with_context(|| {
            format!(
                "spawning managed service '{}' ({})",
                self.spec.name, self.spec.command
            )
        })?;
        let pid = child.id().unwrap_or(0);
        info!(service = %self.spec.name, pid, upstream = %self.spec.upstream, "spawned managed service");

        {
            let mut g = self.child.lock().await;
            *g = Some(RunningChild { child, pid });
        }

        let deadline = Instant::now() + Duration::from_secs(self.spec.startup_timeout_secs.max(5));
        loop {
            if self.is_alive().await.is_none() {
                anyhow::bail!("managed service '{}' exited during startup", self.spec.name);
            }
            if probe_upstream(&self.spec.upstream, self.spec.health_path.as_deref()).await {
                info!(service = %self.spec.name, pid, "managed service ready");
                return Ok(());
            }
            if Instant::now() >= deadline {
                self.stop("startup_timeout").await;
                anyhow::bail!(
                    "managed service '{}' did not become ready within {}s",
                    self.spec.name,
                    self.spec.startup_timeout_secs
                );
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    async fn snapshot(&self) -> ServiceSnapshot {
        let pid = self.is_alive().await;
        let in_flight = self.in_flight.load(Ordering::Relaxed);
        let starting = self.starting.load(Ordering::Relaxed);
        let state = if starting {
            "starting"
        } else if pid.is_some() {
            if in_flight > 0 { "running" } else { "idle" }
        } else {
            "scaled_to_zero"
        };
        let idle_secs = if pid.is_some() && in_flight == 0 {
            self.last_active.lock().ok().map(|t| t.elapsed().as_secs())
        } else {
            None
        };
        ServiceSnapshot {
            name: self.spec.name.clone(),
            kind: self.spec.kind.clone(),
            owner: self.spec.owner.clone(),
            listen: self.spec.listen.clone(),
            state: state.to_string(),
            pid,
            in_flight,
            requests_total: self.requests_total.load(Ordering::Relaxed),
            idle_secs,
            idle_timeout_secs: self.spec.idle_timeout_secs,
        }
    }
}

#[derive(Clone, Default)]
pub struct ServiceManager {
    services: Arc<Vec<Arc<ManagedService>>>,
}

impl ServiceManager {
    pub fn load_optional(path: Option<&Path>, data_dir: &Path) -> Result<Self> {
        let candidate = if let Some(p) = path {
            if p.exists() {
                Some(p.to_path_buf())
            } else {
                anyhow::bail!("services file not found: {}", p.display());
            }
        } else {
            let etc = PathBuf::from("/etc/runbare/services.json");
            let local = data_dir.join("services.json");
            if etc.exists() {
                Some(etc)
            } else if local.exists() {
                Some(local)
            } else {
                None
            }
        };

        let Some(cfg_path) = candidate else {
            return Ok(Self::default());
        };
        let raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let cfg: ServicesConfig =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", cfg_path.display()))?;
        info!(count = cfg.service.len(), path = %cfg_path.display(), "loaded managed services config");
        let services = cfg
            .service
            .into_iter()
            .map(|s| Arc::new(ManagedService::new(s)))
            .collect();
        Ok(Self {
            services: Arc::new(services),
        })
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.services.is_empty()
    }

    pub fn start_all(&self, metrics: MetricsRegistry, scheduler: Scheduler) {
        if self.services.is_empty() {
            return;
        }
        for svc in self.services.iter() {
            let svc = Arc::clone(svc);
            let metrics = metrics.clone();
            let sched = scheduler.clone();
            tokio::spawn(async move {
                if let Err(e) = serve_service_listener(svc.clone(), metrics, sched).await {
                    warn!(service = %svc.spec.name, listen = %svc.spec.listen, error = %e, "managed service listener failed");
                }
            });
        }

        // Background reaper + scheduler heartbeat loop
        let services = Arc::clone(&self.services);
        tokio::spawn(async move {
            loop {
                let status = scheduler.status();
                let bench_evict = status.should_unload_batch_vram;
                for svc in services.iter() {
                    let pid = svc.is_alive().await;
                    let in_flight = svc.in_flight.load(Ordering::Relaxed);
                    if pid.is_some() && in_flight == 0 {
                        if bench_evict && svc.spec.evict_on_benchmark {
                            svc.stop("benchmark_mode").await;
                        } else if svc.spec.idle_timeout_secs > 0 {
                            let idle_for = svc
                                .last_active
                                .lock()
                                .map(|t| t.elapsed())
                                .unwrap_or_default();
                            if idle_for >= Duration::from_secs(svc.spec.idle_timeout_secs) {
                                svc.stop("idle_timeout").await;
                            }
                        }
                    }
                    let snap = svc.snapshot().await;
                    scheduler.record_heartbeat(BatchWorkerHeartbeat {
                        worker_id: format!("svc:{}", snap.name),
                        kind: snap.kind,
                        state: if snap.state == "scaled_to_zero" {
                            "unloaded".to_string()
                        } else {
                            snap.state
                        },
                        detail: format!("listen={}", snap.listen),
                    });
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        });
    }

    pub async fn snapshots(&self) -> Vec<ServiceSnapshot> {
        let mut out = Vec::with_capacity(self.services.len());
        for svc in self.services.iter() {
            out.push(svc.snapshot().await);
        }
        out
    }

    pub async fn managed_pids(&self) -> HashSet<u32> {
        let mut set = HashSet::new();
        for svc in self.services.iter() {
            if let Some(pid) = svc.is_alive().await {
                set.insert(pid);
            }
        }
        set
    }

    /// Return `(name, base_url)` for the first configured `llm_compat` managed
    /// service (e.g. Ollama), used as a transparent fallback when a requested
    /// model is not installed natively in `bared`.
    pub fn llm_compat_upstream(&self) -> Option<(String, String)> {
        self.services
            .iter()
            .find(|s| s.spec.kind == "llm_compat")
            .map(|s| (s.spec.name.clone(), format!("http://{}", s.spec.listen)))
    }

    /// Return `(name, base_url)` for a managed scale-to-zero ComfyUI service
    /// (`kind == "comfyui"` or `name == "comfyui"`), used as the automatic
    /// long-tail fallback by `comfy_proxy`.
    pub fn comfy_compat_upstream(&self) -> Option<(String, String)> {
        self.services
            .iter()
            .find(|s| {
                s.spec.kind.eq_ignore_ascii_case("comfyui")
                    || s.spec.name.eq_ignore_ascii_case("comfyui")
            })
            .map(|s| (s.spec.name.clone(), format!("http://{}", s.spec.listen)))
    }

    /// Stop a specific managed service by name (e.g., evict fallback ComfyUI
    /// before booting a native GPU shim to guarantee zero OOMs).
    pub async fn stop_service(&self, name: &str, reason: &str) {
        for svc in self.services.iter() {
            if svc.spec.name.eq_ignore_ascii_case(name) {
                svc.stop(reason).await;
            }
        }
    }

    /// Return true if the named managed service currently has a live process
    /// (without waking it if it is scaled to zero).
    pub async fn is_service_running(&self, name: &str) -> bool {
        for svc in self.services.iter() {
            if svc.spec.name.eq_ignore_ascii_case(name) {
                return svc.is_alive().await.is_some();
            }
        }
        false
    }

    #[allow(dead_code)]
    pub async fn stop_all(&self) {
        for svc in self.services.iter() {
            svc.stop("daemon_shutdown").await;
        }
    }
}

async fn probe_upstream(upstream: &str, health_path: Option<&str>) -> bool {
    let Ok(stream) = TcpStream::connect(upstream).await else {
        return false;
    };
    let Some(path) = health_path.filter(|p| !p.is_empty()) else {
        return true;
    };
    let Ok((mut sender, conn)) = server_client_handshake(stream).await else {
        return false;
    };
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let Ok(req) = Request::builder()
        .method("GET")
        .uri(path)
        .header("host", upstream)
        .body(Full::new(Bytes::new()))
    else {
        return false;
    };
    match tokio::time::timeout(Duration::from_secs(2), sender.send_request(req)).await {
        Ok(Ok(resp)) => resp.status().is_success(),
        _ => false,
    }
}

async fn server_client_handshake(
    stream: TcpStream,
) -> Result<(
    hyper::client::conn::http1::SendRequest<Full<Bytes>>,
    hyper::client::conn::http1::Connection<TokioIo<TcpStream>, Full<Bytes>>,
)> {
    Ok(hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?)
}

fn parse_env_file(path: &Path) -> Result<Vec<(String, String)>> {
    let content = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line).trim();
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_string();
            let val = v
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
            if !key.is_empty() {
                out.push((key, val));
            }
        }
    }
    Ok(out)
}

async fn serve_service_listener(
    svc: Arc<ManagedService>,
    metrics: MetricsRegistry,
    scheduler: Scheduler,
) -> Result<()> {
    let listener = TcpListener::bind(&svc.spec.listen)
        .await
        .with_context(|| format!("binding managed service '{}' on {}", svc.spec.name, svc.spec.listen))?;
    info!(service = %svc.spec.name, listen = %svc.spec.listen, upstream = %svc.spec.upstream, "managed service proxy listening");

    loop {
        let (stream, _peer) = listener.accept().await?;
        let svc = Arc::clone(&svc);
        let metrics = metrics.clone();
        let scheduler = scheduler.clone();
        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            let conn = server_http1::Builder::new()
                .preserve_header_case(true)
                .title_case_headers(true)
                .serve_connection(
                    io,
                    service_fn(move |req| {
                        let svc = Arc::clone(&svc);
                        let metrics = metrics.clone();
                        let scheduler = scheduler.clone();
                        async move { handle_proxy_request(svc, metrics, scheduler, req).await }
                    }),
                )
                .with_upgrades();
            if let Err(e) = conn.await {
                tracing::debug!(error = %e, "managed service connection closed");
            }
        });
    }
}

fn is_websocket_upgrade(req: &Request<Incoming>) -> bool {
    req.headers()
        .get(UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false)
}

fn error_response(status: StatusCode, msg: &str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(
            serde_json::json!({ "error": msg }).to_string(),
        )))
        .unwrap()
}

async fn handle_proxy_request(
    svc: Arc<ManagedService>,
    metrics: MetricsRegistry,
    scheduler: Scheduler,
    req: Request<Incoming>,
) -> Result<Response<Full<Bytes>>, hyper::Error> {
    // Gate requests to benchmark-evictable services before waking them so an
    // incoming batch request (e.g. ComfyUI /prompt) never boots or touches VRAM
    // while an exclusive benchmark lease is active.
    if svc.spec.evict_on_benchmark && scheduler.status().should_unload_batch_vram {
        info!(
            service = %svc.spec.name,
            "holding incoming request until benchmark lease completes"
        );
        while scheduler.status().should_unload_batch_vram {
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    let t0 = Instant::now();
    svc.in_flight.fetch_add(1, Ordering::SeqCst);
    svc.touch();

    struct InFlightGuard(Arc<ManagedService>);
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.0.touch();
        }
    }
    let _guard = InFlightGuard(Arc::clone(&svc));

    let cold_boot_ms = match svc.ensure_running().await {
        Ok(ms) => ms,
        Err(e) => {
            warn!(service = %svc.spec.name, error = %e, "failed to start managed service");
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("failed to start {}: {e}", svc.spec.name),
            ));
        }
    };

    let upstream_stream = match TcpStream::connect(&svc.spec.upstream).await {
        Ok(s) => s,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("upstream {} unreachable: {e}", svc.spec.upstream),
            ));
        }
    };

    if is_websocket_upgrade(&req) {
        return handle_websocket_proxy(svc, req, upstream_stream).await;
    }

    let method = req.method().clone();
    let path = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let headers = req.headers().clone();
    let body_bytes = match req.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_REQUEST,
                &format!("reading request body: {e}"),
            ));
        }
    };

    let (mut sender, conn) = match hyper::client::conn::http1::handshake(TokioIo::new(upstream_stream)).await {
        Ok(v) => v,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("upstream handshake failed: {e}"),
            ));
        }
    };
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut out_req = Request::builder().method(method.clone()).uri(&path);
    for (k, v) in headers.iter() {
        if k == CONNECTION || k == UPGRADE {
            continue;
        }
        out_req = out_req.header(k, v);
    }
    let out_req = match out_req.body(Full::new(body_bytes)) {
        Ok(r) => r,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_REQUEST,
                &format!("building upstream request: {e}"),
            ));
        }
    };

    let resp = match sender.send_request(out_req).await {
        Ok(r) => r,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("upstream request failed: {e}"),
            ));
        }
    };

    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let resp_bytes = match resp.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("reading upstream response: {e}"),
            ));
        }
    };

    svc.requests_total.fetch_add(1, Ordering::Relaxed);
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // Record trace for POST/work requests (skip noisy polling GETs like /history or /queue)
    if method != hyper::Method::GET || cold_boot_ms > 0.0 {
        metrics.record_trace(RequestTrace {
            id: 0,
            timestamp: Utc::now(),
            model: format!("{}:{}", svc.spec.name, path.split('?').next().unwrap_or("/")),
            vm_id: format!("svc:{}", svc.spec.name),
            status: status.as_u16(),
            cold_boot_ms,
            tokenize_ms: None,
            prefill_ms: None,
            prefill_tok_s: None,
            ttft_ms: Some(total_ms),
            decode_ms: None,
            total_ms,
            prompt_tokens: None,
            completion_tokens: 0,
            cached_tokens: None,
            think_tokens: None,
            content_tokens: None,
            decode_tok_s: None,
            majflt: None,
        });
    }

    let mut builder = Response::builder().status(status);
    for (k, v) in resp_headers.iter() {
        if k == hyper::header::TRANSFER_ENCODING || k == CONNECTION {
            continue;
        }
        builder = builder.header(k, v);
    }
    Ok(builder.body(Full::new(resp_bytes)).unwrap())
}

async fn handle_websocket_proxy(
    svc: Arc<ManagedService>,
    mut req: Request<Incoming>,
    upstream_stream: TcpStream,
) -> Result<Response<Full<Bytes>>, hyper::Error> {
    let uri = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let mut up_builder = Request::builder().method(req.method().clone()).uri(uri);
    for (k, v) in req.headers().iter() {
        up_builder = up_builder.header(k, v);
    }
    let up_req = up_builder.body(Full::new(Bytes::new())).unwrap();

    let (mut sender, conn) = match hyper::client::conn::http1::handshake(TokioIo::new(upstream_stream)).await {
        Ok(v) => v,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("ws upstream handshake failed: {e}"),
            ));
        }
    };
    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });

    let up_resp = match sender.send_request(up_req).await {
        Ok(r) => r,
        Err(e) => {
            return Ok(error_response(
                StatusCode::BAD_GATEWAY,
                &format!("ws upstream request failed: {e}"),
            ));
        }
    };

    let status = up_resp.status();
    let resp_headers = up_resp.headers().clone();

    if status == StatusCode::SWITCHING_PROTOCOLS {
        let svc_ws = Arc::clone(&svc);
        tokio::spawn(async move {
            svc_ws.in_flight.fetch_add(1, Ordering::SeqCst);
            let client_upgraded = hyper::upgrade::on(&mut req).await;
            let upstream_upgraded = hyper::upgrade::on(up_resp).await;
            if let (Ok(c), Ok(u)) = (client_upgraded, upstream_upgraded) {
                let mut c_io = TokioIo::new(c);
                let mut u_io = TokioIo::new(u);
                let _ = tokio::io::copy_bidirectional(&mut c_io, &mut u_io).await;
            }
            svc_ws.in_flight.fetch_sub(1, Ordering::SeqCst);
            svc_ws.touch();
        });
    }

    let mut builder = Response::builder().status(status);
    for (k, v) in resp_headers.iter() {
        builder = builder.header(k, v);
    }
    Ok(builder.body(Full::new(Bytes::new())).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_services_json() {
        let json_str = r#"{
            "service": [{
                "name": "saypedia-analyze",
                "kind": "tts_asr",
                "owner": "eliot",
                "listen": "127.0.0.1:8440",
                "upstream": "127.0.0.1:18440",
                "command": "/home/eliot/tts/venv-qwen/bin/python",
                "args": ["analyze_server.py"],
                "workdir": "/home/eliot/saypedia-audio",
                "idle_timeout_secs": 300,
                "evict_on_benchmark": true,
                "env": { "HOST": "127.0.0.1", "PORT": "18440" }
            }]
        }"#;
        let cfg: ServicesConfig = serde_json::from_str(json_str).unwrap();
        assert_eq!(cfg.service.len(), 1);
        assert_eq!(cfg.service[0].name, "saypedia-analyze");
        assert_eq!(cfg.service[0].kind, "tts_asr");
        assert_eq!(cfg.service[0].env.get("PORT").map(String::as_str), Some("18440"));
        assert!(cfg.service[0].evict_on_benchmark);
    }
}
