use bare_spec::{
    ABI_EXEC_V1, EngineHealthResponse, EngineSpecV1, ReadyEvent, ShimBundleSpec, exit_codes,
};
use std::env;
use std::fs;
use std::net::TcpListener as StdTcpListener;
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UnixListener};
use tokio::process::{Child, Command};
use tokio::signal::unix::{SignalKind, signal};

struct ParsedConfig {
    model_dir: PathBuf,
    listen_host: String,
    listen_port: u16,
    unix_socket: Option<PathBuf>,
    ctx_len: u32,
    engine_args: Vec<String>,
}

fn usage() {
    eprintln!(
        "Usage: oei-herbert --spec <path/to/spec.json> [--backend cpu|vulkan] [--herbert-bin <path>]"
    );
}

fn parse_spec_file(path: &Path) -> Result<ParsedConfig, (i32, String)> {
    let raw = fs::read_to_string(path).map_err(|e| {
        (
            exit_codes::INVALID_SPEC,
            format!("failed to read spec {}: {e}", path.display()),
        )
    })?;

    if let Ok(v1) = serde_json::from_str::<EngineSpecV1>(&raw) {
        if v1.files.weights.is_empty() {
            return Err((
                exit_codes::INVALID_SPEC,
                "spec.files.weights must contain at least one path".to_string(),
            ));
        }
        let first = &v1.files.weights[0];
        let model_dir = resolve_model_dir(first)?;
        return Ok(ParsedConfig {
            model_dir,
            listen_host: v1.transport.listen_host,
            listen_port: v1.transport.listen_port,
            unix_socket: v1.transport.unix_socket,
            ctx_len: v1.runtime.ctx_len,
            engine_args: v1.engine_args,
        });
    }

    if let Ok(legacy) = serde_json::from_str::<ShimBundleSpec>(&raw) {
        let model_dir = resolve_model_dir(&legacy.weights_path)?;
        return Ok(ParsedConfig {
            model_dir,
            listen_host: legacy.listen_host,
            listen_port: legacy.listen_port,
            unix_socket: legacy.unix_socket,
            ctx_len: legacy.config.ctx_len,
            engine_args: Vec::new(),
        });
    }

    Err((
        exit_codes::INVALID_SPEC,
        format!(
            "spec {} is neither valid OEI v1 nor legacy ShimBundleSpec",
            path.display()
        ),
    ))
}

fn resolve_model_dir(weight_path: &Path) -> Result<PathBuf, (i32, String)> {
    if !weight_path.exists() {
        return Err((
            exit_codes::CORRUPT_ASSET,
            format!("weights path does not exist: {}", weight_path.display()),
        ));
    }
    if weight_path.is_dir() {
        Ok(weight_path.to_path_buf())
    } else {
        weight_path
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                (
                    exit_codes::CORRUPT_ASSET,
                    format!(
                        "cannot determine model directory from {}",
                        weight_path.display()
                    ),
                )
            })
    }
}

fn resolve_herbert_bin(explicit: Option<PathBuf>, backend: &str) -> Result<PathBuf, (i32, String)> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        return Err((
            exit_codes::HARDWARE_MISMATCH,
            format!("herbert binary not found at {}", p.display()),
        ));
    }
    if let Ok(env_bin) = env::var("HERBERT_BIN") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Ok(p);
        }
    }
    let bin_name = match backend {
        "vulkan" | "vk" => "herbert-vk-llama-serve",
        _ => "herbert-jit-llama-serve",
    };

    if let Ok(home) = env::var("HOME") {
        let candidate = PathBuf::from(home).join(".local/bin").join(bin_name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err((
        exit_codes::HARDWARE_MISMATCH,
        format!(
            "could not find '{bin_name}' in PATH or ~/.local/bin (pass --herbert-bin or set HERBERT_BIN)"
        ),
    ))
}

fn allocate_ephemeral_port() -> Result<u16, (i32, String)> {
    let listener = StdTcpListener::bind("127.0.0.1:0").map_err(|e| {
        (
            exit_codes::RUNTIME_ERROR,
            format!("failed to allocate internal port: {e}"),
        )
    })?;
    Ok(listener
        .local_addr()
        .map_err(|e| {
            (
                exit_codes::RUNTIME_ERROR,
                format!("failed to inspect internal port: {e}"),
            )
        })?
        .port())
}

fn process_rss_bytes(pid: u32) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok())
                    {
                        return kb * 1024;
                    }
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .output();
        if let Ok(o) = out {
            if let Ok(s) = String::from_utf8(o.stdout) {
                if let Ok(kb) = s.trim().parse::<u64>() {
                    return kb * 1024;
                }
            }
        }
        0
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = pid;
        0
    }
}

async fn check_herbert_health(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)).await else {
        return false;
    };
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(req.as_bytes()).await.is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    let Ok(n) = stream.read(&mut buf).await else {
        return false;
    };
    let head = String::from_utf8_lossy(&buf[..n]);
    head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
}

async fn handle_client<S>(
    mut client: S,
    upstream_port: u16,
    child_pid: u32,
    active_requests: Arc<AtomicU32>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    active_requests.fetch_add(1, Ordering::Relaxed);
    let mut first_buf = vec![0u8; 4096];
    let n = match client.read(&mut first_buf).await {
        Ok(0) | Err(_) => {
            active_requests.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        Ok(n) => n,
    };

    let req_head = String::from_utf8_lossy(&first_buf[..n]);
    let first_line = req_head.lines().next().unwrap_or("");
    if first_line.starts_with("GET /healthz ") {
        let active = active_requests.load(Ordering::Relaxed).saturating_sub(1);
        let body = serde_json::to_string(&EngineHealthResponse {
            ready: true,
            busy: active > 0,
            active_requests: active,
            vram_bytes: 0,
            ram_bytes: process_rss_bytes(child_pid),
        })
        .unwrap_or_else(|_| "{\"ready\":true}".to_string());
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = client.write_all(resp.as_bytes()).await;
        let _ = client.shutdown().await;
        active_requests.fetch_sub(1, Ordering::Relaxed);
        return;
    }

    match TcpStream::connect(("127.0.0.1", upstream_port)).await {
        Ok(mut upstream) => {
            if upstream.write_all(&first_buf[..n]).await.is_ok() {
                let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
            }
        }
        Err(_) => {
            let resp = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = client.write_all(resp.as_bytes()).await;
        }
    }
    active_requests.fetch_sub(1, Ordering::Relaxed);
}

async fn shutdown_child(child: &mut Child) {
    if let Some(pid) = child.id() {
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
    }
    let grace = tokio::time::timeout(Duration::from_millis(4500), child.wait()).await;
    if grace.is_err() {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut spec_path: Option<PathBuf> = None;
    let mut backend = "cpu".to_string();
    let mut herbert_bin: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--spec" if i + 1 < args.len() => {
                spec_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = args[i + 1].clone();
                i += 2;
            }
            "--herbert-bin" if i + 1 < args.len() => {
                herbert_bin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-h" | "--help" => {
                usage();
                return ExitCode::from(exit_codes::OK as u8);
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                return ExitCode::from(exit_codes::INVALID_SPEC as u8);
            }
        }
    }

    let Some(spec_path) = spec_path else {
        eprintln!("missing required --spec <path>");
        usage();
        return ExitCode::from(exit_codes::INVALID_SPEC as u8);
    };

    let cfg = match parse_spec_file(&spec_path) {
        Ok(c) => c,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            return ExitCode::from(code as u8);
        }
    };

    let herbert_path = match resolve_herbert_bin(herbert_bin, &backend) {
        Ok(p) => p,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            return ExitCode::from(code as u8);
        }
    };

    let internal_port = match allocate_ephemeral_port() {
        Ok(p) => p,
        Err((code, msg)) => {
            eprintln!("error: {msg}");
            return ExitCode::from(code as u8);
        }
    };

    let boot_start = Instant::now();
    let mut cmd = Command::new(&herbert_path);
    cmd.arg(&cfg.model_dir)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(internal_port.to_string())
        .arg("--ctx")
        .arg(cfg.ctx_len.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    if backend != "vulkan" && backend != "vk" && !cfg.engine_args.iter().any(|a| a == "--q4" || a == "--bf16") {
        cmd.arg("--q4");
    }
    for extra in &cfg.engine_args {
        cmd.arg(extra);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to spawn {}: {e}", herbert_path.display());
            return ExitCode::from(exit_codes::RUNTIME_ERROR as u8);
        }
    };
    let child_pid = child.id().unwrap_or(0);

    // Wait for Herbert /health to return 200 OK
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            eprintln!("error: herbert exited prematurely with {status}");
            return ExitCode::from(exit_codes::CORRUPT_ASSET as u8);
        }
        if check_herbert_health(internal_port).await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    let boot_ms = boot_start.elapsed().as_millis() as u64;
    let ram_bytes = process_rss_bytes(child_pid);
    let active_requests = Arc::new(AtomicU32::new(0));

    let mut sigterm = signal(SignalKind::terminate()).expect("SIGTERM handler");
    let mut sigint = signal(SignalKind::interrupt()).expect("SIGINT handler");

    let ready_event = ReadyEvent {
        event: "ready".to_string(),
        abi: ABI_EXEC_V1.to_string(),
        boot_ms,
        vram_bytes: 0,
        ram_bytes,
        ctx_len: cfg.ctx_len,
        capabilities: vec![
            "chat".to_string(),
            "completions".to_string(),
            "embeddings".to_string(),
            "tools".to_string(),
        ],
    };

    if let Some(sock_path) = cfg.unix_socket.clone() {
        let _ = fs::remove_file(&sock_path);
        let listener = match UnixListener::bind(&sock_path) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("error: failed to bind unix socket {}: {e}", sock_path.display());
                shutdown_child(&mut child).await;
                return ExitCode::from(exit_codes::RUNTIME_ERROR as u8);
            }
        };
        println!("{}", serde_json::to_string(&ready_event).unwrap());

        loop {
            tokio::select! {
                _ = sigterm.recv() => break,
                _ = sigint.recv() => break,
                status = child.wait() => {
                    eprintln!("herbert child exited unexpectedly: {status:?}");
                    let _ = fs::remove_file(&sock_path);
                    return ExitCode::from(exit_codes::RUNTIME_ERROR as u8);
                }
                accept = listener.accept() => {
                    if let Ok((stream, _)) = accept {
                        let active = Arc::clone(&active_requests);
                        tokio::spawn(handle_client(stream, internal_port, child_pid, active));
                    }
                }
            }
        }
        shutdown_child(&mut child).await;
        let _ = fs::remove_file(&sock_path);
    } else {
        let bind_addr = format!("{}:{}", cfg.listen_host, cfg.listen_port);
        let listener = match TcpListener::bind(&bind_addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("error: failed to bind {bind_addr}: {e}");
                shutdown_child(&mut child).await;
                return ExitCode::from(exit_codes::RUNTIME_ERROR as u8);
            }
        };
        println!("{}", serde_json::to_string(&ready_event).unwrap());

        loop {
            tokio::select! {
                _ = sigterm.recv() => break,
                _ = sigint.recv() => break,
                status = child.wait() => {
                    eprintln!("herbert child exited unexpectedly: {status:?}");
                    return ExitCode::from(exit_codes::RUNTIME_ERROR as u8);
                }
                accept = listener.accept() => {
                    if let Ok((stream, _)) = accept {
                        let active = Arc::clone(&active_requests);
                        tokio::spawn(handle_client(stream, internal_port, child_pid, active));
                    }
                }
            }
        }
        shutdown_child(&mut child).await;
    }

    ExitCode::from(exit_codes::OK as u8)
}
