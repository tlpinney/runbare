mod metrics;
mod proxy;
mod supervisor;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use bare_registry::RegistryClient;
use bare_spec::{
    ErrorResponse, HealthResponse, ImportRequest, LogsResponse, Platform, PullRequest, PushRequest,
    RunRequest,
};
use bare_store::Store;
use clap::Parser;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::{TcpListener, UnixListener};
use tracing::info;

use crate::metrics::MetricsRegistry;
use crate::proxy::{ProxyState, openai_router};
use crate::supervisor::ShimSupervisor;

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

    /// Default shim binary path (e.g. ~/.local/bin/bare-shim-hvf or ~/.local/bin/bare-shim-kvm)
    #[arg(long)]
    default_shim: Option<PathBuf>,
}

#[derive(Clone)]
struct AppState {
    store: Arc<Store>,
    registry: Arc<RegistryClient>,
    supervisor: Arc<ShimSupervisor>,
    metrics: MetricsRegistry,
    openai_listen: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "bared=info,bare_registry=info".into()),
        )
        .init();

    let args = Args::parse();
    let data_dir = args.data_dir.unwrap_or_else(Store::default_root);
    let store = Arc::new(Store::open(&data_dir)?);
    let socket_path = args.socket.unwrap_or_else(|| store.socket_path());

    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }

    let registry = Arc::new(RegistryClient::new()?);
    let supervisor = Arc::new(ShimSupervisor::new(Arc::clone(&store), args.default_shim));
    let metrics = MetricsRegistry::new();
    metrics.spawn_sampler();
    let openai_listen = if args.openai_listen.is_empty() {
        None
    } else {
        Some(args.openai_listen.clone())
    };

    let state = AppState {
        store: Arc::clone(&store),
        registry,
        supervisor: Arc::clone(&supervisor),
        metrics: metrics.clone(),
        openai_listen: openai_listen.clone(),
    };

    let control_app = Router::new()
        .route("/v1/health", get(health))
        .route("/v1/stats", get(stats))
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
    info!(
        socket = %socket_path.display(),
        platform = %Platform::current(),
        "bared control API listening"
    );

    if let Some(addr) = openai_listen {
        let proxy_state = ProxyState {
            store: Arc::clone(&store),
            supervisor: Arc::clone(&supervisor),
            metrics: metrics.clone(),
            http: reqwest::Client::new(),
        };
        let proxy_app = openai_router(proxy_state);
        let tcp = TcpListener::bind(&addr).await?;
        info!(%addr, "bared OpenAI proxy listening");
        tokio::spawn(async move {
            if let Err(e) = axum::serve(tcp, proxy_app).await {
                tracing::error!(error = %e, "OpenAI proxy exited");
            }
        });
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

async fn list_images(State(s): State<AppState>) -> Response {
    match s.store.list_images() {
        Ok(list) => Json(list).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn pull_image(State(s): State<AppState>, Json(req): Json<PullRequest>) -> Response {
    match s.registry.pull(&s.store, &req).await {
        Ok(rec) => Json(rec).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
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
    match s.supervisor.run(&req).await {
        Ok(vm) => Json(vm).into_response(),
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

async fn vm_logs(State(s): State<AppState>, Path(id): Path<String>) -> Response {
    match s.supervisor.logs(&id).await {
        Ok((vm_id, logs)) => Json(LogsResponse { id: vm_id, logs }).into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, e),
    }
}
