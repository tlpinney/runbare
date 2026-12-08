mod bench;
mod chat;
mod doctor;
mod profile;
mod service;
mod top;

use anyhow::{Context, Result, bail};
use bare_spec::{
    ErrorResponse, HealthResponse, ImageRecord, ImportRequest, LogsResponse, Platform, PullEvent,
    PullRequest, PushRequest, PushResponse, RequestTrace, RunRequest, VmConfig, VmInstance,
};
use bare_store::Store;
use bytes::Bytes;
use clap::{CommandFactory, Parser, Subcommand};
use clap_complete::Shell;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::path::{Path, PathBuf};
use tokio::net::UnixStream;

#[derive(Debug, Parser)]
#[command(name = "bare", version, about = "CLI for bared — bare-metal LLM micro-VMs (https://github.com/tlpinney/runbare)")]
struct Cli {
    /// Path to bared Unix socket (default: ~/.bared/bared.sock)
    #[arg(long, global = true)]
    socket: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Show bared daemon status and platform info
    Info,

    /// Pull a bare-metal VM image from Hugging Face (hf://...) or an OCI registry (oci://...)
    Pull {
        /// Image reference, e.g. hf://Qwen/Qwen3-4B-GGUF:Q8_0 or oci://ghcr.io/runbare/qwen3:q4m3
        reference: String,
        /// Target platform override (e.g. darwin/arm64, linux/amd64)
        #[arg(long)]
        platform: Option<String>,
        /// Optional local bare-metal kernel binary to attach when pulling a raw GGUF
        #[arg(long)]
        kernel: Option<PathBuf>,
        /// Optional model architecture override (e.g. qwen3, llama2)
        #[arg(long)]
        arch: Option<String>,
    },

    /// Push one or more local images (e.g. per-architecture) to Hugging Face (hf://...) or OCI (oci://...)
    Push {
        /// Destination reference, e.g. hf://user/qwen3-bare or oci://ghcr.io/user/qwen3-bare:v1
        #[arg(long = "to")]
        destination: String,
        /// Merge pushed platform(s) into an existing multi-arch index instead of overwriting other architectures
        #[arg(long)]
        merge: bool,
        /// Optional path to a Markdown model card (`README.md`) to publish on Hugging Face
        #[arg(long)]
        readme: Option<PathBuf>,
        /// Local image reference(s) to push (multiple sources create a multi-arch OCI Image Index)
        #[arg(required = true)]
        sources: Vec<String>,
    },

    /// Import local kernel + weights as a runnable image
    Import {
        /// Local image tag, e.g. local/qwen3-4b:q4m3-eagle
        reference: String,
        /// Path to model weights (.gguf, .bin, or pre-packed cache)
        #[arg(long)]
        weights: PathBuf,
        /// Path to bare-metal kernel binary (e.g. build/qwen3.bin)
        #[arg(long)]
        kernel: Option<PathBuf>,
        /// Path to optional EAGLE-3 draft speculator cache
        #[arg(long)]
        speculator: Option<PathBuf>,
        /// Path to optional NVMe-streamed PLE sidecar (e.g. ngram_embedding.safetensors)
        #[arg(long)]
        ple: Option<PathBuf>,
        /// Path to optional standalone tokenizer binary
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Model architecture (qwen3, llama2, ...)
        #[arg(long, default_value = "qwen3")]
        arch: String,
        /// Quantization/layout (q4m3, q8m3, q8_0, fp32)
        #[arg(long, default_value = "q8m3")]
        quant: String,
        /// Context window length
        #[arg(long, default_value_t = 16384)]
        ctx: u32,
        /// Enable 8-bit KV cache quantization
        #[arg(long)]
        kv_q8: bool,
        /// Enable EAGLE-3 speculative decoding
        #[arg(long)]
        eagle: bool,
        /// Target platform override (defaults to current host)
        #[arg(long)]
        platform: Option<String>,
    },

    /// List locally stored VM images
    Images,

    /// List built-in default models available to pull (e.g. `bare pull inkling-2-mini`)
    #[command(visible_alias = "catalog")]
    Models {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Remove an image from local metadata
    Rmi { reference: String },

    /// Run a bare-metal LLM micro-VM from an image
    Run {
        /// Image reference
        reference: String,
        /// Optional friendly instance name
        #[arg(long)]
        name: Option<String>,
        /// Override shim binary path (e.g. ~/.local/bin/bare-shim-hvf)
        #[arg(long)]
        shim: Option<PathBuf>,
        /// Explicit local port to bind (default: auto-assigned)
        #[arg(long)]
        port: Option<u16>,
        /// Context length override
        #[arg(long)]
        ctx: Option<u32>,
        /// Force Q4M3 quantization
        #[arg(long)]
        q4: bool,
        /// Enable EAGLE-3 speculator
        #[arg(long)]
        eagle: bool,
        /// Enable 8-bit KV cache
        #[arg(long)]
        kv_q8: bool,
    },

    /// List running and stopped VM instances
    Ps,

    /// Stop a running VM instance
    /// Stop a running VM instance (or all running VMs with --all)
    Stop {
        /// VM ID or name (omit when using --all)
        id: Option<String>,
        /// Stop all running VM instances
        #[arg(short, long)]
        all: bool,
    },

    /// Remove a VM instance and its bundle directory
    Rm { id: String },

    /// Show or stream logs for a VM instance
    Logs {
        /// VM ID or name
        id: String,
        /// Follow log output live (like `docker logs -f`)
        #[arg(short, long)]
        follow: bool,
        /// Show only the last N lines
        #[arg(short = 'n', long)]
        tail: Option<usize>,
    },

    /// Stream a chat prompt (or interactive REPL) against a bare-metal micro-VM
    Chat(chat::ChatArgs),

    /// Live TUI dashboard for running bare-metal micro-VMs (btop-style)
    Top(top::TopArgs),

    /// Run a reproducible TTFT, decode, and prefill benchmark
    Bench(bench::BenchArgs),

    /// Manage bared as a background user service (launchd on macOS, systemd on Linux)
    Service {
        #[command(subcommand)]
        action: service::ServiceAction,
    },

    /// Diagnose runbare health, misconfigurations, stale binaries, and zombie daemons/shims
    Doctor(doctor::DoctorArgs),

    /// Inspect or live-tail per-request latency telemetry (boot, TTFT, prefill, decode, page faults)
    Trace {
        /// Follow new requests live (Ctrl+C to stop)
        #[arg(short, long)]
        follow: bool,
        /// Number of recent traces to show
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        /// Emit raw JSON
        #[arg(long)]
        json: bool,
    },

    /// Attach zero-overhead mmap flight-recorder probes to a running VM (eBPF-style live trace + Perfetto export)
    Profile(profile::ProfileArgs),

    /// Show bare CLI and bared daemon versions
    Version,

    /// Generate or install shell tab completions (zsh, bash, fish)
    Completions {
        /// Target shell (zsh, bash, fish, elvish, powershell)
        shell: Shell,
        /// Install completion script into your user shell completions directory
        #[arg(long)]
        install: bool,
    },

    /// Update bare, bared, and bundled shims to the latest GitHub Release (SHA-256 verified)
    #[command(visible_alias = "upgrade")]
    Update {
        /// Specific release tag to install (e.g. v0.1.5; defaults to latest)
        #[arg(long, default_value = "latest")]
        version: String,
        /// Skip restarting the bared background service after updating
        #[arg(long)]
        no_restart: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let sock = cli
        .socket
        .unwrap_or_else(|| Store::default_root().join("bared.sock"));

    match cli.command {
        Commands::Info => {
            let h: HealthResponse = uds_json(&sock, Method::GET, "/v1/health", None::<&()>).await?;
            println!("status:       {}", h.status);
            println!("version:      {}", h.version);
            println!("platform:     {}", h.platform);
            if let Some(mode) = h.mode {
                let cap = match h.max_loaded_models {
                    Some(n) => format!("max_loaded_models={n}"),
                    None => "unlimited".to_string(),
                };
                println!("mode:         {mode} ({cap})");
            }
            println!("data_dir:     {}", h.data_dir.display());
            if let Some(oai) = h.openai_listen {
                println!("openai_proxy: http://{oai}");
            }
        }
        Commands::Pull {
            reference,
            platform,
            kernel,
            arch,
        } => {
            let req = PullRequest {
                reference,
                platform,
                kernel_path: kernel.map(canonicalize_or_keep),
                model_arch: arch,
            };
            let rec = pull_with_progress(&sock, &req).await?;
            println!(
                "pulled {} ({}, {}, {})",
                rec.reference,
                rec.platform,
                rec.quant,
                human_bytes(rec.total_size)
            );
        }
        Commands::Push {
            destination,
            merge,
            readme,
            sources,
        } => {
            let readme_text = match readme {
                Some(p) => Some(
                    std::fs::read_to_string(&p)
                        .with_context(|| format!("failed to read model card {}", p.display()))?,
                ),
                None => None,
            };
            let req = PushRequest {
                sources,
                destination,
                merge,
                readme: readme_text,
            };
            let resp: PushResponse =
                uds_json(&sock, Method::POST, "/v1/images/push", Some(&req)).await?;
            println!(
                "pushed {} ({} manifest(s), {} blob(s) uploaded, digest {})",
                resp.destination, resp.manifests_pushed, resp.blobs_uploaded, resp.digest
            );
        }
        Commands::Import {
            reference,
            weights,
            kernel,
            speculator,
            ple,
            tokenizer,
            arch,
            quant,
            ctx,
            kv_q8,
            eagle,
            platform,
        } => {
            let plat = match platform {
                Some(p) => Platform::parse(&p)?,
                None => Platform::current(),
            };
            let config = VmConfig {
                platform: plat,
                model_arch: arch,
                quant,
                ctx_len: ctx,
                kv_q8,
                use_eagle: eagle || speculator.is_some(),
                ..VmConfig::default()
            };
            let req = ImportRequest {
                reference,
                kernel_path: kernel.map(canonicalize_or_keep),
                weights_path: canonicalize_or_keep(weights),
                speculator_path: speculator.map(canonicalize_or_keep),
                ple_path: ple.map(canonicalize_or_keep),
                tokenizer_path: tokenizer.map(canonicalize_or_keep),
                config,
            };
            let rec: ImageRecord =
                uds_json(&sock, Method::POST, "/v1/images/import", Some(&req)).await?;
            println!(
                "imported {} ({}, {}, {})",
                rec.reference,
                rec.platform,
                rec.quant,
                human_bytes(rec.total_size)
            );
        }
        Commands::Images => {
            let list: Vec<ImageRecord> =
                uds_json(&sock, Method::GET, "/v1/images", None::<&()>).await?;
            println!(
                "{:<44} {:<22} {:<8} {:<10} {:<8}",
                "REFERENCE", "PLATFORM", "QUANT", "SIZE", "KERNEL"
            );
            for img in list {
                println!(
                    "{:<44} {:<22} {:<8} {:<10} {:<8}",
                    img.reference,
                    img.platform.to_string(),
                    img.quant,
                    human_bytes(img.total_size),
                    if img.has_kernel { "yes" } else { "no" }
                );
            }
        }
        Commands::Models { json } => {
            if json {
                println!("{}", serde_json::to_string_pretty(bare_spec::DEFAULT_MODELS)?);
            } else {
                // Best-effort check against local bared for already-pulled status
                let pulled: std::collections::HashSet<String> =
                    uds_json::<_, Vec<ImageRecord>>(&sock, Method::GET, "/v1/images", None::<&()>)
                        .await
                        .map(|v| v.into_iter().map(|i| i.reference).collect())
                        .unwrap_or_default();
                println!(
                    "{:<16} {:<12} {:<9} {:<5} {:<8} {:<40}",
                    "ALIAS", "QUANT", "SIZE", "CTX", "STATUS", "REFERENCE"
                );
                for m in bare_spec::DEFAULT_MODELS {
                    let st = if pulled.contains(m.reference) {
                        "pulled"
                    } else {
                        m.status
                    };
                    println!(
                        "{:<16} {:<12} {:<9} {:<5} {:<8} {:<40}",
                        m.alias, m.quant, m.size, m.ctx, st, m.reference
                    );
                }
                println!("\nPull any model with:  bare pull <alias>   (e.g. bare pull inkling-2-mini)");
            }
        }
        Commands::Rmi { reference } => {
            let path = format!("/v1/images?ref={}", url_encode(&reference));
            uds_empty(&sock, Method::DELETE, &path).await?;
            println!("removed {reference}");
        }
        Commands::Run {
            reference,
            name,
            shim,
            port,
            ctx,
            q4,
            eagle,
            kv_q8,
        } => {
            let req = RunRequest {
                reference,
                name,
                shim_path: shim.map(canonicalize_or_keep),
                port,
                ctx_len: ctx,
                use_q4: q4.then_some(true),
                use_eagle: eagle.then_some(true),
                kv_q8: kv_q8.then_some(true),
            };
            let vm: VmInstance = uds_json(&sock, Method::POST, "/v1/vms/run", Some(&req)).await?;
            println!("started VM {}", vm.id);
            println!("  image:    {}", vm.image_ref);
            println!("  endpoint: {}", vm.endpoint);
            if let Some(pid) = vm.pid {
                println!("  pid:      {pid}");
            }
            println!("  logs:     {}", vm.log_path.display());
        }
        Commands::Ps => {
            let vms: Vec<VmInstance> =
                uds_json(&sock, Method::GET, "/v1/vms", None::<&()>).await?;
            println!(
                "{:<14} {:<10} {:<8} {:<24} {}",
                "ID", "STATUS", "PID", "ENDPOINT", "IMAGE"
            );
            for vm in vms {
                let pid = vm.pid.map(|p| p.to_string()).unwrap_or_else(|| "-".into());
                println!(
                    "{:<14} {:<10} {:<8} {:<24} {}",
                    vm.id,
                    format!("{:?}", vm.status).to_lowercase(),
                    pid,
                    vm.endpoint,
                    vm.image_ref
                );
            }
        }
        Commands::Stop { id, all } => {
            if all {
                let vms: Vec<VmInstance> =
                    uds_json(&sock, Method::GET, "/v1/vms", None::<&()>).await?;
                let mut stopped = 0usize;
                for vm in vms {
                    if matches!(
                        vm.status,
                        bare_spec::VmStatus::Running | bare_spec::VmStatus::Starting
                    ) {
                        let res: VmInstance = uds_json(
                            &sock,
                            Method::POST,
                            &format!("/v1/vms/{}/stop", vm.id),
                            None::<&()>,
                        )
                        .await?;
                        println!("stopped {} ({})", res.id, res.image_ref);
                        stopped += 1;
                    }
                }
                if stopped == 0 {
                    println!("no running VMs to stop");
                }
            } else if let Some(id) = id {
                let vm: VmInstance =
                    uds_json(&sock, Method::POST, &format!("/v1/vms/{id}/stop"), None::<&()>)
                        .await?;
                println!("stopped {}", vm.id);
            } else {
                bail!("pass a VM ID/name or `--all`");
            }
        }
        Commands::Rm { id } => {
            uds_empty(&sock, Method::DELETE, &format!("/v1/vms/{id}")).await?;
            println!("removed {id}");
        }
        Commands::Logs { id, follow, tail } => {
            let mut qs = Vec::new();
            if follow {
                qs.push("follow=true".to_string());
            }
            if let Some(n) = tail {
                qs.push(format!("tail={n}"));
            }
            let path = if qs.is_empty() {
                format!("/v1/vms/{id}/logs")
            } else {
                format!("/v1/vms/{id}/logs?{}", qs.join("&"))
            };
            if follow {
                uds_stream_stdout(&sock, &path).await?;
            } else {
                let logs: LogsResponse =
                    uds_json(&sock, Method::GET, &path, None::<&()>).await?;
                print!("{}", logs.logs);
            }
        }
        Commands::Chat(args) => {
            let discovered = if args.url.is_none() {
                uds_json::<(), HealthResponse>(&sock, Method::GET, "/v1/health", None)
                    .await
                    .ok()
                    .and_then(|h| h.openai_listen)
                    .map(|addr| format!("http://{addr}"))
            } else {
                None
            };
            chat::run(args, discovered).await?;
        }
        Commands::Top(args) => {
            top::run(args, &sock).await?;
        }
        Commands::Bench(args) => {
            let health = if args.url.is_none() {
                uds_json::<(), HealthResponse>(&sock, Method::GET, "/v1/health", None)
                    .await
                    .ok()
            } else {
                None
            };
            let discovered_url = health
                .as_ref()
                .and_then(|h| h.openai_listen.as_ref())
                .map(|addr| format!("http://{addr}"));
            let discovered_platform = health.map(|h| h.platform.to_string());
            bench::run(args, &sock, discovered_url, discovered_platform).await?;
        }
        Commands::Service { action } => {
            service::handle(action, &sock).await?;
        }
        Commands::Doctor(args) => {
            doctor::run(args, &sock).await?;
        }
        Commands::Trace {
            follow,
            limit,
            json,
        } => {
            let mut last_id: Option<u64> = None;
            let mut header_printed = false;

            let print_trace = |t: &RequestTrace, header_printed: &mut bool| {
                if json {
                    if let Ok(s) = serde_json::to_string(t) {
                        println!("{s}");
                    }
                    return;
                }
                if !*header_printed {
                    println!(
                        "{:<4} {:<8} {:<18} {:>7} {:>8} {:>14} {:>12} {:>11} {:>7}",
                        "ID", "TIME", "MODEL", "BOOT", "TTFT", "PREFILL", "DECODE", "TOKENS", "MAJFLT"
                    );
                    *header_printed = true;
                }
                let short_model = t
                    .model
                    .rsplit('/')
                    .next()
                    .unwrap_or(&t.model)
                    .trim_start_matches("runbare-");
                let time_s = t.timestamp.format("%H:%M:%S").to_string();
                let boot_s = if t.cold_boot_ms >= 1000.0 {
                    format!("{:.1}s", t.cold_boot_ms / 1000.0)
                } else {
                    format!("{:.0}ms", t.cold_boot_ms)
                };
                let ttft_s = match t.ttft_ms {
                    Some(v) if v >= 1000.0 => format!("{:.2}s", v / 1000.0),
                    Some(v) => format!("{:.0}ms", v),
                    None => "-".into(),
                };
                let prefill_s = match (t.prefill_ms, t.prefill_tok_s) {
                    (Some(ms), Some(tps)) if tps > 0.0 => format!("{:.0}ms({:.0}t/s)", ms, tps),
                    (Some(ms), _) => format!("{:.0}ms", ms),
                    _ => "-".into(),
                };
                let decode_s = match t.decode_tok_s {
                    Some(tps) if tps > 0.0 => format!("{:.1} tok/s", tps),
                    _ => "-".into(),
                };
                let toks_s = match (t.prompt_tokens, t.cached_tokens) {
                    (Some(p), Some(c)) if c > 0 => format!("{p}({c}c)->{}", t.completion_tokens),
                    (Some(p), _) => format!("{p}->{}", t.completion_tokens),
                    _ => format!("{}", t.completion_tokens),
                };
                let majflt_s = match t.majflt {
                    Some(n) if n > 0 => format!("{n}!"),
                    Some(0) => "0".into(),
                    _ => "-".into(),
                };
                println!(
                    "{:<4} {:<8} {:<18} {:>7} {:>8} {:>14} {:>12} {:>11} {:>7}",
                    t.id,
                    time_s,
                    truncate_str(short_model, 18),
                    boot_s,
                    ttft_s,
                    prefill_s,
                    decode_s,
                    toks_s,
                    majflt_s
                );
            };

            let initial: Vec<RequestTrace> = uds_json(
                &sock,
                Method::GET,
                &format!("/v1/traces?limit={limit}"),
                None::<&()>,
            )
            .await?;
            for t in &initial {
                print_trace(t, &mut header_printed);
                last_id = Some(t.id);
            }
            if !follow && initial.is_empty() && !json {
                println!("No proxied requests recorded yet. Send a request or run `bare trace -f`.");
            }
            if follow {
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                    let path = match last_id {
                        Some(id) => format!("/v1/traces?since={id}&limit=100"),
                        None => "/v1/traces?limit=100".to_string(),
                    };
                    if let Ok(batch) = uds_json::<(), Vec<RequestTrace>>(&sock, Method::GET, &path, None).await {
                        for t in &batch {
                            print_trace(t, &mut header_printed);
                            last_id = Some(t.id);
                        }
                    }
                }
            }
        }
        Commands::Profile(args) => {
            profile::run(args, &sock).await?;
        }
        Commands::Version => {
            println!("bare   v{}", env!("CARGO_PKG_VERSION"));
            match uds_json::<(), HealthResponse>(&sock, Method::GET, "/v1/health", None).await {
                Ok(h) => println!("bared  v{} ({})", h.version, h.platform),
                Err(_) => println!("bared  stopped"),
            }
        }
        Commands::Completions { shell, install } => {
            let mut cmd = Cli::command();
            if install {
                let home = std::env::var("HOME").context("HOME environment variable is not set")?;
                let home = PathBuf::from(home);
                let (dest, setup_hint) = match shell {
                    Shell::Zsh => (
                        home.join(".zsh/completions/_bare"),
                        "Ensure ~/.zshrc has:\n  fpath=(~/.zsh/completions $fpath)\n  autoload -Uz compinit && compinit",
                    ),
                    Shell::Bash => (
                        home.join(".local/share/bash-completion/completions/bare"),
                        "Open a new bash shell (or run `source ~/.local/share/bash-completion/completions/bare`).",
                    ),
                    Shell::Fish => (
                        home.join(".config/fish/completions/bare.fish"),
                        "Open a new fish shell to activate completions.",
                    ),
                    other => {
                        bail!("--install is supported for zsh, bash, and fish (got {other}); pipe `bare completions {other}` to your shell config instead");
                    }
                };
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut file = std::fs::File::create(&dest)?;
                clap_complete::generate(shell, &mut cmd, "bare", &mut file);
                println!("Installed {shell} completions to {}", dest.display());
                println!("{setup_hint}");
            } else {
                clap_complete::generate(shell, &mut cmd, "bare", &mut std::io::stdout());
            }
        }
        Commands::Update {
            version,
            no_restart,
        } => {
            let install_dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                .filter(|d| !d.to_string_lossy().contains("target/"))
                .unwrap_or_else(|| {
                    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
                    PathBuf::from(home).join(".local/bin")
                });
            println!(
                "Updating runbare (current: v{}, target: {}) into {}...",
                env!("CARGO_PKG_VERSION"),
                version,
                install_dir.display()
            );
            let script = r#"set -eu
SCRIPT="$(curl -fsSL https://runbare.dev/install.sh 2>/dev/null || curl -fsSL https://raw.githubusercontent.com/tlpinney/runbare/main/site/install.sh)"
printf '%s\n' "$SCRIPT" | sh"#;
            let status = std::process::Command::new("sh")
                .arg("-c")
                .arg(script)
                .env("RUNBARE_INSTALL_DIR", &install_dir)
                .env("RUNBARE_VERSION", &version)
                .status()
                .context("failed to run runbare installer")?;
            if !status.success() {
                bail!("runbare update failed (exit status {status})");
            }
            if !no_restart
                && uds_json::<(), HealthResponse>(&sock, Method::GET, "/v1/health", None)
                    .await
                    .is_ok()
            {
                println!("Restarting bared user service...");
                if let Err(e) = service::handle(service::ServiceAction::Restart, &sock).await {
                    eprintln!("note: could not restart bared service automatically ({e}); restart bared manually if needed.");
                }
            }
        }
    }
    Ok(())
}

async fn uds_raw<B: Serialize>(
    sock: &Path,
    method: Method,
    path: &str,
    body: Option<&B>,
) -> Result<(StatusCode, Bytes)> {
    let stream = UnixStream::connect(sock).await.with_context(|| {
        format!(
            "could not connect to bared at {} (is `bared` running?)",
            sock.display()
        )
    })?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let payload = match body {
        Some(b) => Bytes::from(serde_json::to_vec(b)?),
        None => Bytes::new(),
    };

    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .body(Full::new(payload))?;

    let resp = sender.send_request(req).await?;
    let status = resp.status();
    let bytes = resp.into_body().collect().await?.to_bytes();
    Ok((status, bytes))
}

async fn uds_stream_stdout(sock: &Path, path: &str) -> Result<()> {
    use std::io::Write;

    let stream = UnixStream::connect(sock).await.with_context(|| {
        format!(
            "could not connect to bared at {} (is `bared` running?)",
            sock.display()
        )
    })?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::GET)
        .uri(path)
        .header("host", "localhost")
        .body(Full::new(Bytes::new()))?;

    let resp = sender.send_request(req).await?;
    let status = resp.status();
    let mut body = resp.into_body();
    if !status.is_success() {
        let bytes = body.collect().await?.to_bytes();
        if let Ok(err) = serde_json::from_slice::<ErrorResponse>(&bytes) {
            bail!("bared error ({status}): {}", err.error);
        }
        bail!("bared error ({status}): {}", String::from_utf8_lossy(&bytes));
    }

    let mut stdout = std::io::stdout();
    while let Some(frame) = body.frame().await {
        let frame = frame?;
        if let Some(data) = frame.data_ref() {
            stdout.write_all(data)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

async fn pull_with_progress(sock: &Path, req_body: &PullRequest) -> Result<ImageRecord> {
    use std::collections::HashMap;
    use std::io::{IsTerminal, Write};
    use std::time::Instant;

    let stream = UnixStream::connect(sock).await.with_context(|| {
        format!(
            "could not connect to bared at {} (is `bared` running?)",
            sock.display()
        )
    })?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let payload = Bytes::from(serde_json::to_vec(req_body)?);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/images/pull?stream=true")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .body(Full::new(payload))?;

    let resp = sender.send_request(req).await?;
    let status = resp.status();
    let mut body = resp.into_body();
    if !status.is_success() {
        let bytes = body.collect().await?.to_bytes();
        if let Ok(err) = serde_json::from_slice::<ErrorResponse>(&bytes) {
            bail!("bared error ({status}): {}", err.error);
        }
        bail!("bared error ({status}): {}", String::from_utf8_lossy(&bytes));
    }

    let tty = std::io::stderr().is_terminal();
    let mut stderr = std::io::stderr();
    let mut buf = String::new();
    let mut starts: HashMap<String, Instant> = HashMap::new();
    let mut completed: Option<ImageRecord> = None;

    while let Some(frame) = body.frame().await {
        let frame = frame?;
        let Some(data) = frame.data_ref() else {
            continue;
        };
        buf.push_str(&String::from_utf8_lossy(data));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            if line.is_empty() {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<PullEvent>(&line) else {
                continue;
            };
            match ev {
                PullEvent::Status { message } => {
                    if tty {
                        let _ = writeln!(stderr, "\x1b[2m{message}\x1b[0m");
                    } else {
                        let _ = writeln!(stderr, "{message}");
                    }
                }
                PullEvent::Layer {
                    label,
                    digest: _,
                    downloaded,
                    total,
                    cached,
                    done,
                } => {
                    let started = *starts.entry(label.clone()).or_insert_with(Instant::now);
                    if cached {
                        if tty {
                            let _ = writeln!(
                                stderr,
                                "  \x1b[32m✓\x1b[0m {:<12} {:>9} \x1b[2m(cached)\x1b[0m",
                                label,
                                human_bytes(total)
                            );
                        } else {
                            let _ = writeln!(
                                stderr,
                                "  ✓ {:<12} {:>9} (cached)",
                                label,
                                human_bytes(total)
                            );
                        }
                    } else if done {
                        let secs = started.elapsed().as_secs_f64().max(0.001);
                        let mb_s = (downloaded as f64) / (1024.0 * 1024.0) / secs;
                        if tty {
                            let _ = writeln!(
                                stderr,
                                "\r\x1b[2K  \x1b[32m✓\x1b[0m {:<12} {:>9} \x1b[2m({mb_s:.1} MB/s)\x1b[0m",
                                label,
                                human_bytes(downloaded)
                            );
                        } else {
                            let _ = writeln!(
                                stderr,
                                "  ✓ {:<12} {:>9} ({mb_s:.1} MB/s)",
                                label,
                                human_bytes(downloaded)
                            );
                        }
                    } else if tty {
                        let bar = render_bar(downloaded, total, 24);
                        let secs = started.elapsed().as_secs_f64().max(0.05);
                        let rate = (downloaded as f64) / secs;
                        let mb_s = rate / (1024.0 * 1024.0);
                        let pct = if total > 0 {
                            ((downloaded as f64 / total as f64) * 100.0).min(100.0)
                        } else {
                            0.0
                        };
                        let eta = if total > downloaded && rate > 1.0 {
                            let rem = ((total - downloaded) as f64 / rate) as u64;
                            format!("ETA {}s", rem)
                        } else {
                            String::new()
                        };
                        let _ = write!(
                            stderr,
                            "\r\x1b[2K  {:<12} [{}] {:>3.0}%  {} / {}  {mb_s:>5.1} MB/s  {eta}",
                            label,
                            bar,
                            pct,
                            human_bytes(downloaded),
                            human_bytes(total),
                        );
                        let _ = stderr.flush();
                    }
                }
                PullEvent::Complete { image } => {
                    completed = Some(image);
                }
                PullEvent::Error { error } => {
                    if tty {
                        let _ = writeln!(stderr);
                    }
                    bail!("{error}");
                }
            }
        }
    }

    completed.context("pull stream ended without completion event")
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn render_bar(done: u64, total: u64, width: usize) -> String {
    if total == 0 {
        return "░".repeat(width);
    }
    let filled = (((done as f64 / total as f64).clamp(0.0, 1.0)) * width as f64).round() as usize;
    let filled = filled.min(width);
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

pub(crate) async fn uds_json<B: Serialize, T: DeserializeOwned>(
    sock: &Path,
    method: Method,
    path: &str,
    body: Option<&B>,
) -> Result<T> {
    let (status, bytes) = uds_raw(sock, method, path, body).await?;
    if !status.is_success() {
        if let Ok(err) = serde_json::from_slice::<ErrorResponse>(&bytes) {
            bail!("bared error ({status}): {}", err.error);
        }
        bail!(
            "bared error ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(serde_json::from_slice(&bytes)?)
}

async fn uds_empty(sock: &Path, method: Method, path: &str) -> Result<()> {
    let (status, bytes) = uds_raw(sock, method, path, None::<&()>).await?;
    if !status.is_success() {
        if let Ok(err) = serde_json::from_slice::<ErrorResponse>(&bytes) {
            bail!("bared error ({status}): {}", err.error);
        }
        bail!(
            "bared error ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(())
}

fn canonicalize_or_keep(p: PathBuf) -> PathBuf {
    std::fs::canonicalize(&p).unwrap_or(p)
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut val = n as f64;
    let mut idx = 0;
    while val >= 1024.0 && idx < UNITS.len() - 1 {
        val /= 1024.0;
        idx += 1;
    }
    if idx == 0 {
        format!("{n} B")
    } else {
        format!("{val:.1} {}", UNITS[idx])
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
