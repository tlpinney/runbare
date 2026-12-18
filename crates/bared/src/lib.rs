mod anthropic;
mod audio_proxy;
mod comfy_proxy;
mod dashboard;
mod engine_ipc;
mod metrics;
mod ollama;
mod otlp;
mod proxy;
mod realtime;
mod scheduler;
mod services;
mod supervisor;
mod telemetry;
mod tool_calls;

use anyhow::Result;
use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use bare_registry::RegistryClient;
use bare_spec::{
    ErrorResponse, HealthResponse, ImportRequest, LogsResponse, Platform, PullEvent, PullRequest,
    PushRequest, RunRequest,
};
use bare_store::Store;
use bytes::Bytes;
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, UnixListener};
use tracing::{info, warn};

use crate::metrics::MetricsRegistry;
use crate::proxy::{ProxyState, ensure_memory_available, evict_idle_for_capacity, openai_router};
use crate::scheduler::Scheduler;
use crate::services::ServiceManager;
use crate::supervisor::ShimSupervisor;
use crate::telemetry::TelemetryStore;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DaemonMode {
    /// Single-user mode: keeps at most 1 model loaded by default (evicts idle VM when switching models)
    Desktop,
    /// Multi-model server mode: keeps multiple models hot concurrently (unlimited unless --max-loaded-models is set)
    Server,
}

impl DaemonMode {
    fn as_str(self) -> &'static str {
        match self {
            DaemonMode::Desktop => "desktop",
            DaemonMode::Server => "server",
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "bared", about = "Bare-metal LLM micro-VM daemon (https://github.com/tlpinney/runbare)")]
struct Args {
    /// Data directory for CAS blobs, SQLite DB, and run bundles (default: ~/.bared)
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Unix domain socket path for the control API (default: <data-dir>/bared.sock)
    #[arg(long)]
    socket: Option<PathBuf>,

    /// Address for the OpenAI-compatible HTTP proxy (set empty to disable)
    #[arg(long, default_value = "127.0.0.1:8080")]
    openai_listen: String,

    /// Optional extra address for drop-in Ollama compatibility (e.g. `0.0.0.0:11434`, or BARE_OLLAMA_LISTEN env)
    #[arg(long, default_value = "")]
    ollama_listen: String,

    /// Optional comma-separated addresses for drop-in ComfyUI compatibility (e.g. `127.0.0.1:8188`, or BARE_COMFY_LISTEN env)
    #[arg(long, default_value = "")]
    comfy_listen: String,

    /// Optional fallback ComfyUI HTTP endpoint for long-tail custom Python nodes (e.g. `http://127.0.0.1:18188`)
    #[arg(long, default_value = "")]
    comfy_fallback: String,

    /// Data directory for ComfyUI input/output/temp assets (default: <data-dir>/comfy)
    #[arg(long)]
    comfy_dir: Option<PathBuf>,

    /// Default shim binary path (e.g. ~/.local/libexec/runbare/bare-shim-hvf or bare-shim-kvm)
    #[arg(long)]
    default_shim: Option<PathBuf>,

    /// Scale-to-zero idle timeout in seconds (0 disables auto-sleep)
    #[arg(long, default_value_t = 300)]
    idle_timeout: u64,

    /// Daemon scheduling mode: `desktop` (single-user, 1 loaded model default) or `server` (multi-model)
    #[arg(long, value_enum, default_value_t = DaemonMode::Desktop)]
    mode: DaemonMode,

    /// Maximum concurrently loaded models (0 = unlimited; defaults to 1 in desktop mode, unlimited in server mode)
    #[arg(long)]
    max_loaded_models: Option<usize>,

    /// Enable verbose debug logging (bared=debug, bare_registry=debug)
    #[arg(long)]
    debug: bool,

    /// Optional users.toml mapping API keys to usernames/roles (defaults to /etc/runbare/users.toml if present)
    #[arg(long)]
    users_file: Option<PathBuf>,

    /// Optional services.json for managed non-LLM GPU services (defaults to /etc/runbare/services.json if present)
    #[arg(long)]
    services_file: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState {
    store: Arc<Store>,
    registry: Arc<RegistryClient>,
    supervisor: Arc<ShimSupervisor>,
    metrics: MetricsRegistry,
    scheduler: Scheduler,
    telemetry: TelemetryStore,
    openai_listen: Option<String>,
    mode: DaemonMode,
    max_loaded_models: Option<usize>,
}

impl axum::extract::FromRef<AppState> for Scheduler {
    fn from_ref(s: &AppState) -> Self {
        s.scheduler.clone()
    }
}

pub async fn run(extra_routes: Option<Router>) -> Result<()> {
    let customize = extra_routes
        .map(|extra| Box::new(move |r: Router| r.merge(extra)) as Box<dyn FnOnce(Router) -> Router + Send>);
    run_with_router(customize).await
}

pub async fn run_with_router(
    customize: Option<Box<dyn FnOnce(Router) -> Router + Send>>,
) -> Result<()> {
    let args = Args::parse();
    let default_filter = if args.debug {
        "bared=debug,bare_registry=debug"
    } else {
        "bared=info,bare_registry=info"
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| default_filter.into()),
        )
        .init();
    let data_dir = args.data_dir.unwrap_or_else(Store::default_root);
    let store = Arc::new(Store::open(&data_dir)?);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&data_dir, std::fs::Permissions::from_mode(0o700));
    }
    let socket_path = args.socket.unwrap_or_else(|| store.socket_path());

    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }

    let registry = Arc::new(RegistryClient::new()?);
    let supervisor = Arc::new(ShimSupervisor::new(Arc::clone(&store), args.default_shim));
    let idle_timeout = if args.idle_timeout == 0 {
        None
    } else {
        Some(Duration::from_secs(args.idle_timeout))
    };
    let metrics = MetricsRegistry::new(idle_timeout);
    metrics.spawn_sampler();

    if let Some(limit) = idle_timeout {
        let reaper_sup = Arc::clone(&supervisor);
        let reaper_metrics = metrics.clone();
        let limit_secs = limit.as_secs();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(5));
            loop {
                interval.tick().await;
                let vms = reaper_sup.list().await;
                for vm_id in reaper_metrics.idle_vms_to_reap(&vms) {
                    info!(
                        vm_id = %vm_id,
                        idle_timeout_secs = limit_secs,
                        "scale-to-zero: stopping idle VM"
                    );
                    if let Err(e) = reaper_sup.stop(&vm_id).await {
                        warn!(vm_id = %vm_id, error = %e, "failed to stop idle VM");
                    }
                }
            }
        });
    }
    let openai_listen = if args.openai_listen.is_empty() {
        None
    } else {
        Some(args.openai_listen.clone())
    };

    let max_loaded_models = match args.max_loaded_models {
        Some(0) => None,
        Some(n) => Some(n),
        None => match args.mode {
            DaemonMode::Desktop => Some(1),
            DaemonMode::Server => None,
        },
    };

    let telemetry = TelemetryStore::open(&data_dir)?;
    metrics.set_telemetry(telemetry.clone());

    let default_users_path = PathBuf::from("/etc/runbare/users.toml");
    let users_path = args
        .users_file
        .as_deref()
        .or_else(|| default_users_path.exists().then_some(default_users_path.as_path()));
    let scheduler = Scheduler::with_users_file(users_path);

    // Background telemetry persistence: 5s metrics, 15s GPU processes, daily rollover (>7d)
    {
        let t_store = telemetry.clone();
        let t_sup = Arc::clone(&supervisor);
        let t_metrics = metrics.clone();
        let t_sched = scheduler.clone();
        let t_listen = openai_listen.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(5));
            let mut tick_count: u64 = 0;
            loop {
                interval.tick().await;
                tick_count = tick_count.wrapping_add(1);
                let vms = t_sup.list().await;
                let managed_pids: std::collections::HashSet<u32> =
                    vms.iter().filter_map(|v| v.pid).collect();
                let snap = t_metrics.snapshot(
                    vms,
                    env!("CARGO_PKG_VERSION").into(),
                    Platform::current(),
                    t_listen.clone(),
                );
                let sc = t_sched.status();
                let mut gpu = tokio::task::spawn_blocking(dashboard::sample_gpu_cached)
                    .await
                    .ok()
                    .flatten();
                if let Some(ref mut g) = gpu {
                    for p in &mut g.processes {
                        p.managed = managed_pids.contains(&p.pid);
                    }
                }
                let st_clone = t_store.clone();
                let record_procs = tick_count % 3 == 0;
                let run_rollover = tick_count % 17_280 == 0; // every ~24h
                let _ = tokio::task::spawn_blocking(move || {
                    st_clone.record_sample(&snap, &sc, gpu.as_ref());
                    if record_procs && let Some(ref g) = gpu {
                        st_clone.record_gpu_processes(g);
                    }
                    if run_rollover {
                        if let Err(e) = st_clone.prune_older_than(7) {
                            warn!(error = %e, "daily telemetry prune failed");
                        }
                    }
                })
                .await;
            }
        });
    }

    let state = AppState {
        store: Arc::clone(&store),
        registry,
        supervisor: Arc::clone(&supervisor),
        metrics: metrics.clone(),
        scheduler: scheduler.clone(),
        telemetry: telemetry.clone(),
        openai_listen: openai_listen.clone(),
        mode: args.mode,
        max_loaded_models,
    };

    let control_app = Router::new()
        .route("/v1/health", get(health))
        .route("/v1/stats", get(stats))
        .route("/v1/traces", get(list_traces))
        .route("/v1/telemetry/summary", get(telemetry_summary))
        .route("/v1/gpu", get(dashboard::get_gpu))
        .route("/v1/scheduler/status", get(scheduler::get_status))
        .route("/v1/scheduler/heartbeat", post(scheduler::post_heartbeat))
        .route("/v1/lease", post(scheduler::post_lease))
        .route("/v1/lease/{id}", delete(scheduler::delete_lease))
        .route("/v1/images", get(list_images).delete(delete_image))
        .route("/v1/images/pull", post(pull_image))
        .route("/v1/images/push", post(push_image))
        .route("/v1/images/import", post(import_image))
        .route("/v1/vms", get(list_vms))
        .route("/v1/vms/run", post(run_vm))
        .route("/v1/vms/{id}/stop", post(stop_vm))
        .route("/v1/vms/{id}", delete(remove_vm))
        .route("/v1/vms/{id}/logs", get(vm_logs))
        .with_state(state);

    let uds = UnixListener::bind(&socket_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600));
    }
    info!(
        socket = %socket_path.display(),
        platform = %Platform::current(),
        mode = %args.mode.as_str(),
        max_loaded_models = ?max_loaded_models,
        "bared control API listening"
    );

    let services = ServiceManager::load_optional(args.services_file.as_deref(), &data_dir)?;
    services.start_all(metrics.clone(), scheduler.clone());

    let ollama_listen_raw = if !args.ollama_listen.trim().is_empty() {
        args.ollama_listen.trim().to_string()
    } else {
        std::env::var("BARE_OLLAMA_LISTEN")
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let ollama_listen = if ollama_listen_raw.is_empty() {
        None
    } else {
        Some(ollama_listen_raw)
    };
    let comfy_listen_raw = if !args.comfy_listen.trim().is_empty() {
        args.comfy_listen.trim().to_string()
    } else {
        std::env::var("BARE_COMFY_LISTEN")
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let comfy_listen = if comfy_listen_raw.is_empty() {
        None
    } else {
        Some(comfy_listen_raw)
    };
    if openai_listen.is_some() || ollama_listen.is_some() || comfy_listen.is_some() {
        let proxy_state = ProxyState {
            store: Arc::clone(&store),
            supervisor: Arc::clone(&supervisor),
            metrics: metrics.clone(),
            scheduler: scheduler.clone(),
            services: services.clone(),
            openai_listen: openai_listen.clone().or_else(|| ollama_listen.clone()),
            max_loaded_models,
            http: reqwest::Client::new(),
            boot_locks: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
            video_jobs: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
        };
        if let Some(addrs) = openai_listen {
            let mut proxy_app = openai_router(proxy_state.clone());
            if let Some(custom) = customize {
                proxy_app = custom(proxy_app);
            }
            for raw in addrs.split(',') {
                let addr = raw.trim();
                if addr.is_empty() {
                    continue;
                }
                let tcp = TcpListener::bind(addr).await?;
                info!(%addr, "bared OpenAI proxy listening");
                let app_clone = proxy_app.clone();
                tokio::spawn(async move {
                    if let Err(e) = axum::serve(tcp, app_clone).await {
                        tracing::error!(error = %e, "OpenAI proxy exited");
                    }
                });
            }
        }
        if let Some(addr) = ollama_listen {
            let ollama_app = openai_router(proxy_state.clone());
            let tcp = TcpListener::bind(&addr).await?;
            info!(%addr, "bared Ollama-compatible listener active");
            tokio::spawn(async move {
                if let Err(e) = axum::serve(tcp, ollama_app).await {
                    tracing::error!(error = %e, "Ollama listener exited");
                }
            });
        }
        if let Some(addrs) = comfy_listen {
            let comfy_dir = args.comfy_dir.unwrap_or_else(|| data_dir.join("comfy"));
            let fallback = if !args.comfy_fallback.trim().is_empty() {
                Some(args.comfy_fallback.trim().to_string())
            } else {
                std::env::var("BARE_COMFY_FALLBACK")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            };
            let comfy_state = comfy_proxy::ComfyState::new(proxy_state, comfy_dir, fallback);
            let comfy_app = comfy_proxy::comfy_router(comfy_state);
            for raw in addrs.split(',') {
                let addr = raw.trim();
                if addr.is_empty() {
                    continue;
                }
                let tcp = TcpListener::bind(addr).await?;
                info!(%addr, "bared ComfyUI-compatible listener active");
                let app_clone = comfy_app.clone();
                tokio::spawn(async move {
                    if let Err(e) = axum::serve(tcp, app_clone).await {
                        tracing::error!(error = %e, "ComfyUI listener exited");
                    }
                });
            }
        }
    }

    axum::serve(uds, control_app).await?;
    Ok(())
}

fn err_resp(status: StatusCode, err: impl std::fmt::Display) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: err.to_string(),
        }),
    )
        .into_response()
}

async fn health(State(s): State<AppState>) -> impl IntoResponse {
    Json(HealthResponse {
        status: "ok".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        platform: Platform::current(),
        data_dir: s.store.root().to_path_buf(),
        openai_listen: s.openai_listen.clone(),
        mode: Some(s.mode.as_str().into()),
        max_loaded_models: s.max_loaded_models,
    })
}

async fn stats(State(s): State<AppState>) -> impl IntoResponse {
    let vms = s.supervisor.list().await;
    let snap = s.metrics.snapshot(
        vms,
        env!("CARGO_PKG_VERSION").into(),
        Platform::current(),
        s.openai_listen.clone(),
    );
    Json(snap)
}

#[derive(Deserialize, Default)]
struct TracesQuery {
    #[serde(default)]
    since: Option<u64>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn list_traces(
    State(s): State<AppState>,
    Query(q): Query<TracesQuery>,
) -> impl IntoResponse {
    let limit = q.limit.unwrap_or(50);
    Json(s.metrics.traces(q.since, limit))
}

async fn telemetry_summary(State(s): State<AppState>) -> impl IntoResponse {
    let store = s.telemetry.clone();
    let sum = tokio::task::spawn_blocking(move || store.summary())
        .await
        .unwrap();
    (StatusCode::OK, Json(sum))
}

async fn list_images(State(s): State<AppState>) -> Response {
    match s.store.list_images() {
        Ok(list) => Json(list).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize, Default)]
struct PullQuery {
    #[serde(default)]
    stream: bool,
}

async fn pull_image(
    State(s): State<AppState>,
    Query(q): Query<PullQuery>,
    Json(req): Json<PullRequest>,
) -> Response {
    if !q.stream {
        return match s.registry.pull(&s.store, &req).await {
            Ok(rec) => Json(rec).into_response(),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
        };
    }

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<PullEvent>();
    let registry = Arc::clone(&s.registry);
    let store = Arc::clone(&s.store);
    tokio::spawn(async move {
        let res = registry.pull_with_progress(&store, &req, Some(tx.clone())).await;
        match res {
            Ok(image) => {
                let _ = tx.send(PullEvent::Complete { image });
            }
            Err(e) => {
                let _ = tx.send(PullEvent::Error {
                    error: format!("{e:#}"),
                });
            }
        }
    });

    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        let ev = rx.recv().await?;
        let mut line = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
        line.push('\n');
        Some((Ok::<Bytes, std::io::Error>(Bytes::from(line)), rx))
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "application/x-ndjson")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn push_image(State(s): State<AppState>, Json(req): Json<PushRequest>) -> Response {
    match s.registry.push(&s.store, &req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

async fn import_image(State(s): State<AppState>, Json(req): Json<ImportRequest>) -> Response {
    match s.store.import_local(&req) {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct DeleteQuery {
    r#ref: String,
}

async fn delete_image(State(s): State<AppState>, Query(q): Query<DeleteQuery>) -> Response {
    match s.store.delete_image(&q.r#ref) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => err_resp(StatusCode::NOT_FOUND, format!("image not found: {}", q.r#ref)),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn list_vms(State(s): State<AppState>) -> impl IntoResponse {
    Json(s.supervisor.list().await)
}

async fn run_vm(State(s): State<AppState>, Json(req): Json<RunRequest>) -> Response {
    evict_idle_for_capacity(&s.supervisor, &s.metrics, s.max_loaded_models, &req.reference).await;
    if let Err(msg) =
        ensure_memory_available(&s.supervisor, &s.metrics, &s.store, &req.reference).await
    {
        return err_resp(StatusCode::SERVICE_UNAVAILABLE, msg);
    }
    match s.supervisor.run(&req).await {
        Ok(vm) => {
            s.metrics.touch_vm(&vm.id);
            Json(vm).into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

async fn stop_vm(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    match s.supervisor.stop(&id).await {
        Ok(vm) => Json(vm).into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, e),
    }
}

async fn remove_vm(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    match s.supervisor.remove(&id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, e),
    }
}

#[derive(Deserialize, Default)]
struct LogsQuery {
    #[serde(default)]
    follow: bool,
    #[serde(default)]
    tail: Option<usize>,
}

async fn vm_logs(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<LogsQuery>,
) -> Response {
    if !q.follow {
        return match s.supervisor.logs(&id).await {
            Ok((vm_id, logs)) => {
                let logs = apply_tail(&logs, q.tail);
                Json(LogsResponse { id: vm_id, logs }).into_response()
            }
            Err(e) => err_resp(StatusCode::NOT_FOUND, e),
        };
    }

    let (vm_id, log_path) = match s.supervisor.log_path(&id).await {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::NOT_FOUND, e),
    };

    let sup = Arc::clone(&s.supervisor);
    let tail_lines = q.tail;

    let stream = futures_util::stream::unfold(
        (true, 0u64, log_path, vm_id, sup, tail_lines),
        |(first, mut offset, path, vm_id, sup, tail_lines)| async move {
            if first {
                let (initial, len) = read_initial_logs(&path, tail_lines);
                offset = len;
                if !initial.is_empty() {
                    return Some((
                        Ok::<Bytes, std::io::Error>(Bytes::from(initial)),
                        (false, offset, path, vm_id, sup, None),
                    ));
                }
            }

            loop {
                tokio::time::sleep(Duration::from_millis(150)).await;
                if let Some((chunk, new_off)) = read_from_offset(&path, offset) {
                    offset = new_off;
                    if !chunk.is_empty() {
                        return Some((
                            Ok::<Bytes, std::io::Error>(Bytes::from(chunk)),
                            (false, offset, path, vm_id, sup, None),
                        ));
                    }
                }
                if !sup.is_running(&vm_id).await {
                    // Drain any final bytes written just before exit
                    if let Some((chunk, new_off)) = read_from_offset(&path, offset) {
                        if !chunk.is_empty() {
                            return Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from(chunk)),
                                (false, new_off, path, vm_id, sup, None),
                            ));
                        }
                    }
                    return None;
                }
            }
        },
    );

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/plain; charset=utf-8")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn apply_tail(content: &str, tail: Option<usize>) -> String {
    let Some(n) = tail else {
        return content.to_string();
    };
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() <= n {
        return content.to_string();
    }
    let mut out = lines[lines.len() - n..].join("\n");
    if content.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn read_initial_logs(path: &std::path::Path, tail: Option<usize>) -> (Vec<u8>, u64) {
    let Ok(bytes) = std::fs::read(path) else {
        return (Vec::new(), 0);
    };
    let len = bytes.len() as u64;
    if tail.is_some() {
        let s = String::from_utf8_lossy(&bytes);
        (apply_tail(&s, tail).into_bytes(), len)
    } else {
        (bytes, len)
    }
}

fn read_from_offset(path: &std::path::Path, offset: u64) -> Option<(Vec<u8>, u64)> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len <= offset {
        return None;
    }
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    let new_off = offset + buf.len() as u64;
    Some((buf, new_off))
}
