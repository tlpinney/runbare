use anyhow::{Context, Result, bail};
use bare_store::Store;
use clap::Subcommand;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "macos")]
const LAUNCHD_LABEL: &str = "dev.runbare.bared";
#[cfg(target_os = "linux")]
const SYSTEMD_UNIT: &str = "bared.service";

#[derive(Debug, Subcommand)]
pub enum ServiceAction {
    /// Install and start bared as a user background service (launchd on macOS, systemd on Linux)
    Install {
        /// OpenAI proxy listen address (empty to disable)
        #[arg(long, default_value = "127.0.0.1:8080")]
        openai_listen: String,
        /// Optional extra address for drop-in Ollama compatibility (e.g. `127.0.0.1:11434`)
        #[arg(long, default_value = "")]
        ollama_listen: String,
        /// Scheduling mode: `desktop` (1 loaded model default, auto-evicts idle VM on switch) or `server` (multi-model)
        #[arg(long, default_value = "desktop")]
        mode: String,
        /// Override max concurrently loaded models (0 = unlimited)
        #[arg(long)]
        max_loaded_models: Option<usize>,
        /// Enable verbose daemon debug logging
        #[arg(long)]
        debug: bool,
        /// Optional explicit path to the bared binary
        #[arg(long)]
        bared_bin: Option<PathBuf>,
    },
    /// Start the installed bared user service
    Start,
    /// Stop the running bared user service
    Stop,
    /// Restart the bared user service
    Restart,
    /// Show service installation & daemon status
    Status,
    /// Print recent bared daemon logs
    Logs {
        #[arg(short = 'n', long, default_value_t = 50)]
        lines: usize,
    },
    /// Stop and remove the installed bared user service
    Uninstall,
}

pub async fn handle(action: ServiceAction, sock: &Path) -> Result<()> {
    match action {
        ServiceAction::Install {
            openai_listen,
            ollama_listen,
            mode,
            max_loaded_models,
            debug,
            bared_bin,
        } => {
            install(
                &openai_listen,
                &ollama_listen,
                &mode,
                max_loaded_models,
                debug,
                bared_bin,
            )
            .await
        }
        ServiceAction::Start => start(),
        ServiceAction::Stop => stop(),
        ServiceAction::Restart => restart(),
        ServiceAction::Status => status(sock).await,
        ServiceAction::Logs { lines } => logs(lines),
        ServiceAction::Uninstall => uninstall(),
    }
}

fn resolve_bared_bin(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.exists() {
            bail!("bared binary not found at {}", p.display());
        }
        return Ok(fs::canonicalize(&p).unwrap_or(p));
    }
    // 1. ../libexec/runbare/bared relative to the running `bare` executable
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if let Some(prefix) = dir.parent() {
            let libexec = prefix.join("libexec").join("runbare").join("bared");
            if libexec.exists() {
                return Ok(libexec);
            }
        }
        // 2. Sibling `bared` next to the running `bare` executable (dev / target/release)
        let sibling = dir.join("bared");
        if sibling.exists() {
            return Ok(sibling);
        }
    }
    // 3. ~/.local/libexec/runbare/bared (standard non-PATH daemon location)
    if let Ok(home) = std::env::var("HOME") {
        let libexec = PathBuf::from(&home)
            .join(".local")
            .join("libexec")
            .join("runbare")
            .join("bared");
        if libexec.exists() {
            return Ok(libexec);
        }
        let local = PathBuf::from(home).join(".local").join("bin").join("bared");
        if local.exists() {
            return Ok(local);
        }
    }
    // 3. PATH
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("bared");
            if cand.exists() {
                return Ok(cand);
            }
        }
    }
    bail!("could not locate `bared` binary; pass `--bared-bin <path>` or install it into ~/.local/bin")
}

fn home_dir() -> Result<PathBuf> {
    std::env::var("HOME")
        .map(PathBuf::from)
        .context("HOME environment variable is not set")
}

// ============================================================================
// macOS launchd User Agent
// ============================================================================
#[cfg(target_os = "macos")]
fn plist_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{LAUNCHD_LABEL}.plist")))
}

#[cfg(target_os = "macos")]
fn current_uid() -> Result<String> {
    let out = Command::new("id").arg("-u").output()?;
    if !out.status.success() {
        bail!("failed to determine current UID via `id -u`");
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(target_os = "macos")]
async fn install(
    openai_listen: &str,
    ollama_listen: &str,
    mode: &str,
    max_loaded_models: Option<usize>,
    debug: bool,
    explicit_bin: Option<PathBuf>,
) -> Result<()> {
    if mode != "desktop" && mode != "server" {
        bail!("invalid --mode '{mode}' (expected 'desktop' or 'server')");
    }
    let bared = resolve_bared_bin(explicit_bin)?;
    let data_dir = Store::default_root();
    fs::create_dir_all(&data_dir)?;
    let log_path = data_dir.join("bared.log");
    let home = home_dir()?;
    let plist = plist_path()?;
    if let Some(parent) = plist.parent() {
        fs::create_dir_all(parent)?;
    }

    let path_env = format!(
        "{}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
        home.display()
    );

    let ollama_xml = if !ollama_listen.trim().is_empty() {
        format!(
            "\n        <string>--ollama-listen</string>\n        <string>{}</string>",
            ollama_listen.trim()
        )
    } else {
        String::new()
    };
    let max_models_xml = match max_loaded_models {
        Some(n) => format!(
            "\n        <string>--max-loaded-models</string>\n        <string>{n}</string>"
        ),
        None => String::new(),
    };
    let debug_xml = if debug {
        "\n        <string>--debug</string>"
    } else {
        ""
    };

    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{LAUNCHD_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{bared}</string>
        <string>--data-dir</string>
        <string>{data_dir}</string>
        <string>--openai-listen</string>
        <string>{openai_listen}</string>{ollama_xml}
        <string>--mode</string>
        <string>{mode}</string>{max_models_xml}{debug_xml}
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>{path_env}</string>
    </dict>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#,
        bared = bared.display(),
        data_dir = data_dir.display(),
        log = log_path.display(),
    );
    fs::write(&plist, xml)?;

    let uid = current_uid()?;
    let target = format!("gui/{uid}/{LAUNCHD_LABEL}");
    let domain = format!("gui/{uid}");
    let _ = Command::new("launchctl")
        .args(["bootout", &target])
        .status();

    let status = Command::new("launchctl")
        .args(["bootstrap", &domain, &plist.to_string_lossy()])
        .status()?;
    if !status.success() {
        bail!("launchctl bootstrap failed for {}", plist.display());
    }
    let _ = Command::new("launchctl")
        .args(["kickstart", "-k", &target])
        .status();

    println!("installed & started launchd agent {LAUNCHD_LABEL}");
    println!("  plist:  {}", plist.display());
    println!("  binary: {}", bared.display());
    println!("  mode:   {mode}");
    if !ollama_listen.trim().is_empty() {
        println!("  ollama: http://{}", ollama_listen.trim());
    }
    println!("  logs:   {}", log_path.display());
    Ok(())
}

#[cfg(target_os = "macos")]
fn start() -> Result<()> {
    let plist = plist_path()?;
    if !plist.exists() {
        bail!("service not installed; run `bare service install` first");
    }
    let uid = current_uid()?;
    let domain = format!("gui/{uid}");
    let target = format!("gui/{uid}/{LAUNCHD_LABEL}");
    let _ = Command::new("launchctl")
        .args(["bootstrap", &domain, &plist.to_string_lossy()])
        .status();
    let st = Command::new("launchctl")
        .args(["kickstart", "-k", &target])
        .status()?;
    if !st.success() {
        bail!("failed to start {LAUNCHD_LABEL}");
    }
    println!("started {LAUNCHD_LABEL}");
    Ok(())
}

#[cfg(target_os = "macos")]
fn stop() -> Result<()> {
    let uid = current_uid()?;
    let target = format!("gui/{uid}/{LAUNCHD_LABEL}");
    let st = Command::new("launchctl")
        .args(["bootout", &target])
        .status()?;
    if !st.success() {
        println!("{LAUNCHD_LABEL} is not currently loaded");
    } else {
        println!("stopped {LAUNCHD_LABEL}");
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn restart() -> Result<()> {
    let uid = current_uid()?;
    let target = format!("gui/{uid}/{LAUNCHD_LABEL}");
    let st = Command::new("launchctl")
        .args(["kickstart", "-k", &target])
        .status()?;
    if !st.success() {
        return start();
    }
    println!("restarted {LAUNCHD_LABEL}");
    Ok(())
}

#[cfg(target_os = "macos")]
fn uninstall() -> Result<()> {
    let _ = stop();
    let plist = plist_path()?;
    if plist.exists() {
        fs::remove_file(&plist)?;
        println!("removed {}", plist.display());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn logs(lines: usize) -> Result<()> {
    let log_path = Store::default_root().join("bared.log");
    if !log_path.exists() {
        println!("no daemon log yet at {}", log_path.display());
        return Ok(());
    }
    let content = fs::read_to_string(&log_path)?;
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(lines);
    for line in &all[start..] {
        println!("{line}");
    }
    Ok(())
}

// ============================================================================
// Linux systemd --user Service
// ============================================================================
#[cfg(target_os = "linux")]
fn unit_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join(".config")
        .join("systemd")
        .join("user")
        .join(SYSTEMD_UNIT))
}

#[cfg(target_os = "linux")]
async fn install(
    openai_listen: &str,
    ollama_listen: &str,
    mode: &str,
    max_loaded_models: Option<usize>,
    debug: bool,
    explicit_bin: Option<PathBuf>,
) -> Result<()> {
    if mode != "desktop" && mode != "server" {
        bail!("invalid --mode '{mode}' (expected 'desktop' or 'server')");
    }
    let bared = resolve_bared_bin(explicit_bin)?;
    let data_dir = Store::default_root();
    fs::create_dir_all(&data_dir)?;
    let unit = unit_path()?;
    if let Some(parent) = unit.parent() {
        fs::create_dir_all(parent)?;
    }

    let ollama_arg = if !ollama_listen.trim().is_empty() {
        format!(" --ollama-listen {}", ollama_listen.trim())
    } else {
        String::new()
    };
    let max_models_arg = match max_loaded_models {
        Some(n) => format!(" --max-loaded-models {n}"),
        None => String::new(),
    };
    let debug_arg = if debug { " --debug" } else { "" };

    let content = format!(
        r#"[Unit]
Description=bared — Bare-metal LLM micro-VM daemon (https://github.com/tlpinney/runbare)
After=network-online.target

[Service]
Type=simple
Environment="PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin"
ExecStart={bared} --data-dir {data_dir} --openai-listen {openai_listen}{ollama_arg} --mode {mode}{max_models_arg}{debug_arg}
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
"#,
        bared = bared.display(),
        data_dir = data_dir.display(),
    );
    fs::write(&unit, content)?;

    run_systemctl(&["daemon-reload"])?;
    run_systemctl(&["enable", "--now", SYSTEMD_UNIT])?;

    println!("installed & started systemd user service {SYSTEMD_UNIT}");
    println!("  unit:   {}", unit.display());
    println!("  binary: {}", bared.display());
    println!("  mode:   {mode}");
    if !ollama_listen.trim().is_empty() {
        println!("  ollama: http://{}", ollama_listen.trim());
    }
    println!("  tip:    run `loginctl enable-linger $USER` on headless servers");
    Ok(())
}

#[cfg(target_os = "linux")]
fn start() -> Result<()> {
    run_systemctl(&["start", SYSTEMD_UNIT])?;
    println!("started {SYSTEMD_UNIT}");
    Ok(())
}

#[cfg(target_os = "linux")]
fn stop() -> Result<()> {
    run_systemctl(&["stop", SYSTEMD_UNIT])?;
    println!("stopped {SYSTEMD_UNIT}");
    Ok(())
}

#[cfg(target_os = "linux")]
fn restart() -> Result<()> {
    run_systemctl(&["restart", SYSTEMD_UNIT])?;
    println!("restarted {SYSTEMD_UNIT}");
    Ok(())
}

#[cfg(target_os = "linux")]
fn uninstall() -> Result<()> {
    let _ = run_systemctl(&["disable", "--now", SYSTEMD_UNIT]);
    let unit = unit_path()?;
    if unit.exists() {
        fs::remove_file(&unit)?;
        println!("removed {}", unit.display());
    }
    let _ = run_systemctl(&["daemon-reload"]);
    Ok(())
}

#[cfg(target_os = "linux")]
fn logs(lines: usize) -> Result<()> {
    let st = Command::new("journalctl")
        .args([
            "--user",
            "-u",
            SYSTEMD_UNIT,
            "-n",
            &lines.to_string(),
            "--no-pager",
        ])
        .status()?;
    if !st.success() {
        bail!("journalctl exited with status {st}");
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn run_systemctl(args: &[&str]) -> Result<()> {
    let st = Command::new("systemctl")
        .arg("--user")
        .args(args)
        .status()
        .context("failed to invoke `systemctl --user`")?;
    if !st.success() {
        bail!("systemctl --user {} failed", args.join(" "));
    }
    Ok(())
}

// ============================================================================
// Shared Status Check
// ============================================================================
async fn status(sock: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let p = plist_path()?;
        println!(
            "service_file: {} ({})",
            p.display(),
            if p.exists() { "installed" } else { "not installed" }
        );
    }
    #[cfg(target_os = "linux")]
    {
        let u = unit_path()?;
        println!(
            "service_file: {} ({})",
            u.display(),
            if u.exists() { "installed" } else { "not installed" }
        );
    }

    match crate::uds_json::<(), bare_spec::HealthResponse>(
        sock,
        hyper::Method::GET,
        "/v1/health",
        None,
    )
    .await
    {
        Ok(h) => {
            println!("daemon:       running (v{}, {})", h.version, h.platform);
            if let Some(mode) = h.mode {
                let cap = match h.max_loaded_models {
                    Some(n) => format!("max_loaded_models={n}"),
                    None => "unlimited".to_string(),
                };
                println!("mode:         {mode} ({cap})");
            }
            println!("socket:       {}", sock.display());
            if let Some(oai) = h.openai_listen {
                println!("openai_proxy: http://{oai}");
            }
        }
        Err(_) => {
            println!("daemon:       stopped (socket {} unreachable)", sock.display());
        }
    }
    Ok(())
}
