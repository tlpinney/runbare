use anyhow::Result;
use bare_spec::{HealthResponse, ImageRecord, VmInstance, VmStatus};
use bare_store::Store;
use clap::Args;
use hyper::Method;
use serde::Serialize;
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::{service, uds_json};

#[derive(Debug, Args)]
pub struct DoctorArgs {
    /// Attempt to automatically fix detected issues (stale PATH binaries, zombie shims, stopped/stale service)
    #[arg(long)]
    pub fix: bool,

    /// Emit machine-readable JSON report
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Ok,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckResult {
    pub name: String,
    pub status: Severity,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DoctorReport {
    pub ok: bool,
    pub passed: usize,
    pub warnings: usize,
    pub failures: usize,
    pub fixes_applied: Vec<String>,
    pub checks: Vec<CheckResult>,
}

#[derive(Debug, Clone)]
struct ProcInfo {
    pid: u32,
    stat: String,
    rss_kib: u64,
    args: String,
    bin_name: String,
}

pub async fn run(args: DoctorArgs, sock: &Path) -> Result<()> {
    let mut fixes_applied = Vec::new();

    if args.fix {
        fixes_applied = apply_fixes(sock).await;
    }

    let report = collect_report(sock, fixes_applied).await;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&report);
    }

    if report.failures > 0 {
        std::process::exit(1);
    }
    Ok(())
}

async fn collect_report(sock: &Path, fixes_applied: Vec<String>) -> DoctorReport {
    let mut checks = Vec::new();
    let cli_version = env!("CARGO_PKG_VERSION");

    // 1. CLI binary
    let cli_path = std::env::current_exe().ok();
    checks.push(CheckResult {
        name: "cli".to_string(),
        status: Severity::Ok,
        summary: format!(
            "bare v{cli_version} ({})",
            cli_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "unknown path".to_string())
        ),
        hint: None,
    });

    // 2. Runtime layout (libexec/runbare/bared + shims)
    let libexec_dir = expected_libexec_dir(cli_path.as_deref());
    let bared_path = libexec_dir.join("bared");
    if is_executable(&bared_path) {
        checks.push(CheckResult {
            name: "runtime.bared".to_string(),
            status: Severity::Ok,
            summary: format!("bared present at {}", bared_path.display()),
            hint: None,
        });
    } else {
        checks.push(CheckResult {
            name: "runtime.bared".to_string(),
            status: Severity::Fail,
            summary: format!("bared missing or not executable at {}", bared_path.display()),
            hint: Some("Run `bare update` or reinstall via `curl -fsSL https://runbare.dev/install.sh | sh`".to_string()),
        });
    }

    // Expected shims for this OS
    let expected_shims: &[&str] = if cfg!(target_os = "macos") {
        &["bare-shim-hvf", "bare-shim-inkling2"]
    } else {
        &["bare-shim-kvm"]
    };
    let mut present_shims = Vec::new();
    let mut missing_shims = Vec::new();
    for shim in expected_shims {
        if is_executable(&libexec_dir.join(shim)) {
            present_shims.push(*shim);
        } else {
            missing_shims.push(*shim);
        }
    }
    if missing_shims.is_empty() {
        checks.push(CheckResult {
            name: "runtime.shims".to_string(),
            status: Severity::Ok,
            summary: format!(
                "{} in {}",
                present_shims.join(", "),
                libexec_dir.display()
            ),
            hint: None,
        });
    } else if !present_shims.is_empty() {
        checks.push(CheckResult {
            name: "runtime.shims".to_string(),
            status: Severity::Warn,
            summary: format!(
                "present: {}; missing: {}",
                present_shims.join(", "),
                missing_shims.join(", ")
            ),
            hint: Some("Run `bare update` to install all bundled VM shims".to_string()),
        });
    } else {
        checks.push(CheckResult {
            name: "runtime.shims".to_string(),
            status: Severity::Fail,
            summary: format!(
                "no VM shims found in {} (expected {})",
                libexec_dir.display(),
                expected_shims.join(", ")
            ),
            hint: Some("Run `bare update` to install bundled VM shims".to_string()),
        });
    }

    // 3. PATH hygiene: bared & shims should NOT be in PATH
    let stray_in_path = find_stray_binaries_in_path();
    if stray_in_path.is_empty() {
        checks.push(CheckResult {
            name: "path.hygiene".to_string(),
            status: Severity::Ok,
            summary: "bared and VM shims are not exposed on PATH".to_string(),
            hint: None,
        });
    } else {
        let joined = stray_in_path
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        checks.push(CheckResult {
            name: "path.hygiene".to_string(),
            status: Severity::Warn,
            summary: format!("stale daemon/shim binaries found on PATH: {joined}"),
            hint: Some("Run `bare doctor --fix` to remove stale copies from PATH".to_string()),
        });
    }

    // 4. User service file check (launchd / systemd)
    checks.push(check_service_file(&bared_path));

    // 5. Daemon health over UDS
    let health = uds_json::<(), HealthResponse>(sock, Method::GET, "/v1/health", None).await;
    let health_ok = match &health {
        Ok(h) => {
            if h.version != cli_version {
                checks.push(CheckResult {
                    name: "daemon.health".to_string(),
                    status: Severity::Warn,
                    summary: format!(
                        "running v{} ({}), but CLI is v{}",
                        h.version, h.platform, cli_version
                    ),
                    hint: Some("Run `bare service restart` (or `bare doctor --fix`) to sync daemon version".to_string()),
                });
            } else {
                checks.push(CheckResult {
                    name: "daemon.health".to_string(),
                    status: Severity::Ok,
                    summary: format!(
                        "running v{} ({}) at {}",
                        h.version,
                        h.platform,
                        sock.display()
                    ),
                    hint: None,
                });
            }
            Some(h.clone())
        }
        Err(_) => {
            if sock.exists() {
                checks.push(CheckResult {
                    name: "daemon.health".to_string(),
                    status: Severity::Fail,
                    summary: format!(
                        "stale socket at {} (daemon unreachable)",
                        sock.display()
                    ),
                    hint: Some("Run `bare doctor --fix` or `bare service install` to clean up stale socket and start bared".to_string()),
                });
            } else {
                checks.push(CheckResult {
                    name: "daemon.health".to_string(),
                    status: Severity::Fail,
                    summary: format!("bared is not running ({} not found)", sock.display()),
                    hint: Some("Run `bare service install` (or `bare doctor --fix`) to start bared".to_string()),
                });
            }
            None
        }
    };

    // 6. OpenAI proxy reachability
    let proxy_addr = health_ok
        .as_ref()
        .and_then(|h| h.openai_listen.clone())
        .unwrap_or_else(|| "127.0.0.1:8080".to_string());
    checks.push(check_openai_proxy(&proxy_addr, health_ok.is_some()).await);

    // 7. Process table: duplicate/zombie bared & orphaned bare-shim-* processes
    let vms = if health_ok.is_some() {
        uds_json::<(), Vec<VmInstance>>(sock, Method::GET, "/v1/vms", None)
            .await
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let procs = list_runbare_processes();
    let bared_procs: Vec<&ProcInfo> = procs.iter().filter(|p| p.bin_name == "bared").collect();
    let shim_procs: Vec<&ProcInfo> = procs
        .iter()
        .filter(|p| p.bin_name.starts_with("bare-shim-"))
        .collect();

    // Check bared processes
    let zombie_bared: Vec<&ProcInfo> = bared_procs
        .iter()
        .copied()
        .filter(|p| p.stat.starts_with('Z'))
        .collect();
    if !zombie_bared.is_empty() {
        let pids = format_proc_list(&zombie_bared);
        checks.push(CheckResult {
            name: "process.bared".to_string(),
            status: Severity::Fail,
            summary: format!("zombie bared process(es) detected: {pids}"),
            hint: Some("Run `bare doctor --fix` or `bare service restart`".to_string()),
        });
    } else if bared_procs.len() > 1 {
        let pids = format_proc_list(&bared_procs);
        checks.push(CheckResult {
            name: "process.bared".to_string(),
            status: Severity::Fail,
            summary: format!(
                "{} duplicate bared processes running: {pids}",
                bared_procs.len()
            ),
            hint: Some("Run `bare doctor --fix` to terminate duplicates and restart cleanly".to_string()),
        });
    } else if bared_procs.len() == 1 {
        let p = bared_procs[0];
        let rss_mib = p.rss_kib as f64 / 1024.0;
        if health_ok.is_none() {
            checks.push(CheckResult {
                name: "process.bared".to_string(),
                status: Severity::Fail,
                summary: format!(
                    "unresponsive bared process (pid {}, {:.1} MiB RSS) not answering on socket",
                    p.pid, rss_mib
                ),
                hint: Some("Run `bare doctor --fix` or `bare service restart`".to_string()),
            });
        } else if !p.args.contains("libexec/runbare/bared") && bared_path.exists() {
            checks.push(CheckResult {
                name: "process.bared".to_string(),
                status: Severity::Warn,
                summary: format!(
                    "bared (pid {}, {:.1} MiB RSS) is running from non-libexec path: {}",
                    p.pid, rss_mib, p.args
                ),
                hint: Some("Run `bare service install` (or `bare doctor --fix`) to switch to ~/.local/libexec/runbare/bared".to_string()),
            });
        } else {
            checks.push(CheckResult {
                name: "process.bared".to_string(),
                status: Severity::Ok,
                summary: format!("1 healthy bared process (pid {}, {:.1} MiB RSS)", p.pid, rss_mib),
                hint: None,
            });
        }
    } else if health_ok.is_none() {
        checks.push(CheckResult {
            name: "process.bared".to_string(),
            status: Severity::Warn,
            summary: "no bared process running".to_string(),
            hint: Some("Run `bare service install` to start bared".to_string()),
        });
    } else {
        checks.push(CheckResult {
            name: "process.bared".to_string(),
            status: Severity::Ok,
            summary: "daemon responding over socket".to_string(),
            hint: None,
        });
    }

    // Check orphaned / zombie bare-shim-* processes
    let tracked_pids: HashSet<u32> = vms
        .iter()
        .filter(|v| matches!(v.status, VmStatus::Running | VmStatus::Starting))
        .filter_map(|v| v.pid)
        .collect();
    let orphaned_shims: Vec<&ProcInfo> = shim_procs
        .iter()
        .copied()
        .filter(|p| p.stat.starts_with('Z') || !tracked_pids.contains(&p.pid))
        .collect();

    if !orphaned_shims.is_empty() {
        let total_mib: f64 = orphaned_shims.iter().map(|p| p.rss_kib as f64 / 1024.0).sum();
        checks.push(CheckResult {
            name: "process.shims".to_string(),
            status: Severity::Fail,
            summary: format!(
                "{} orphaned/zombie VM shim process(es) holding {:.0} MiB RAM: {}",
                orphaned_shims.len(),
                total_mib,
                format_proc_list(&orphaned_shims)
            ),
            hint: Some("Run `bare doctor --fix` to terminate orphaned VM shims".to_string()),
        });
    } else {
        checks.push(CheckResult {
            name: "process.shims".to_string(),
            status: Severity::Ok,
            summary: if shim_procs.is_empty() {
                "no orphaned VM shims (0 active)".to_string()
            } else {
                format!(
                    "{} active VM shim(s), all tracked by bared",
                    shim_procs.len()
                )
            },
            hint: None,
        });
    }

    // 8. Tracked VMs health (failed or dead-PID entries)
    if health_ok.is_some() {
        let live_pids: HashSet<u32> = shim_procs.iter().map(|p| p.pid).collect();
        let mut stale_vms = Vec::new();
        let mut failed_vms = Vec::new();
        let mut running_count = 0usize;
        for vm in &vms {
            match vm.status {
                VmStatus::Running | VmStatus::Starting => {
                    running_count += 1;
                    if let Some(pid) = vm.pid
                        && !live_pids.contains(&pid)
                    {
                        stale_vms.push(format!("{} (pid {} dead)", vm.id, pid));
                    }
                }
                VmStatus::Failed => failed_vms.push(vm.id.clone()),
                VmStatus::Stopped => {}
            }
        }
        if !stale_vms.is_empty() {
            checks.push(CheckResult {
                name: "vms".to_string(),
                status: Severity::Warn,
                summary: format!("tracked VM(s) with dead PID: {}", stale_vms.join(", ")),
                hint: Some("Run `bare service restart` to clear stale VM state".to_string()),
            });
        } else if !failed_vms.is_empty() {
            checks.push(CheckResult {
                name: "vms".to_string(),
                status: Severity::Warn,
                summary: format!(
                    "{running_count} running, {} failed ({})",
                    failed_vms.len(),
                    failed_vms.join(", ")
                ),
                hint: Some("Inspect with `bare logs <vm-id>`".to_string()),
            });
        } else {
            checks.push(CheckResult {
                name: "vms".to_string(),
                status: Severity::Ok,
                summary: format!("{running_count} running VM(s)"),
                hint: None,
            });
        }
    }

    // 9. Data dir, pulled models, and free disk space
    let data_dir = health_ok
        .as_ref()
        .map(|h| h.data_dir.clone())
        .unwrap_or_else(Store::default_root);
    let images_count = if health_ok.is_some() {
        uds_json::<(), Vec<ImageRecord>>(sock, Method::GET, "/v1/images", None)
            .await
            .map(|v| v.len())
            .ok()
    } else {
        None
    };
    checks.push(check_storage(&data_dir, images_count));

    let passed = checks.iter().filter(|c| c.status == Severity::Ok).count();
    let warnings = checks.iter().filter(|c| c.status == Severity::Warn).count();
    let failures = checks.iter().filter(|c| c.status == Severity::Fail).count();

    DoctorReport {
        ok: failures == 0,
        passed,
        warnings,
        failures,
        fixes_applied,
        checks,
    }
}

async fn apply_fixes(sock: &Path) -> Vec<String> {
    let mut actions = Vec::new();
    let cli_path = std::env::current_exe().ok();
    let libexec_dir = expected_libexec_dir(cli_path.as_deref());
    let bared_path = libexec_dir.join("bared");

    // 1. Clean up stale bared / bare-shim-* in PATH if libexec copy exists
    for stray in find_stray_binaries_in_path() {
        if let Some(name) = stray.file_name().and_then(|n| n.to_str()) {
            let target = libexec_dir.join(name);
            if target.exists() && stray != target {
                if fs::remove_file(&stray).is_ok() {
                    actions.push(format!("removed stale binary {}", stray.display()));
                }
            }
        }
    }

    // 2. Kill orphaned bare-shim-* processes
    let health = uds_json::<(), HealthResponse>(sock, Method::GET, "/v1/health", None)
        .await
        .ok();
    let tracked_pids: HashSet<u32> = if health.is_some() {
        uds_json::<(), Vec<VmInstance>>(sock, Method::GET, "/v1/vms", None)
            .await
            .unwrap_or_default()
            .into_iter()
            .filter(|v| matches!(v.status, VmStatus::Running | VmStatus::Starting))
            .filter_map(|v| v.pid)
            .collect()
    } else {
        HashSet::new()
    };

    let procs = list_runbare_processes();
    for p in procs
        .iter()
        .filter(|p| p.bin_name.starts_with("bare-shim-") && !tracked_pids.contains(&p.pid))
    {
        if kill_pid(p.pid) {
            actions.push(format!(
                "terminated orphaned {} (pid {})",
                p.bin_name, p.pid
            ));
        }
    }

    // 3. Duplicate or unresponsive bared processes
    let bared_procs: Vec<&ProcInfo> = procs.iter().filter(|p| p.bin_name == "bared").collect();
    let mut need_service_reinstall = false;
    if bared_procs.len() > 1 || (bared_procs.len() == 1 && health.is_none()) {
        for p in &bared_procs {
            if kill_pid(p.pid) {
                actions.push(format!("terminated stale/duplicate bared (pid {})", p.pid));
            }
        }
        need_service_reinstall = true;
    }

    // 4. Stale socket file
    if health.is_none() && sock.exists() {
        if fs::remove_file(sock).is_ok() {
            actions.push(format!("removed stale socket {}", sock.display()));
        }
        need_service_reinstall = true;
    }

    // 5. Missing/stale service file, stopped daemon, or version mismatch
    let svc_check = check_service_file(&bared_path);
    let version_mismatch = health
        .as_ref()
        .is_some_and(|h| h.version != env!("CARGO_PKG_VERSION"));
    if svc_check.status != Severity::Ok || health.is_none() || need_service_reinstall {
        if bared_path.exists() {
            let openai_listen = health
                .as_ref()
                .and_then(|h| h.openai_listen.clone())
                .unwrap_or_else(|| "127.0.0.1:8080".to_string());
            let mode = health
                .as_ref()
                .and_then(|h| h.mode.clone())
                .unwrap_or_else(|| "desktop".to_string());
            let max_loaded_models = health.as_ref().and_then(|h| h.max_loaded_models);
            if service::handle(
                service::ServiceAction::Install {
                    openai_listen,
                    ollama_listen: String::new(),
                    mode,
                    max_loaded_models,
                    debug: false,
                    bared_bin: Some(bared_path.clone()),
                },
                sock,
            )
            .await
            .is_ok()
            {
                actions.push(format!(
                    "installed & started bared service ({})",
                    bared_path.display()
                ));
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
        }
    } else if version_mismatch {
        if service::handle(service::ServiceAction::Restart, sock)
            .await
            .is_ok()
        {
            actions.push("restarted bared service to match CLI version".to_string());
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }

    actions
}

fn expected_libexec_dir(cli_path: Option<&Path>) -> PathBuf {
    if let Some(exe) = cli_path
        && let Some(dir) = exe.parent()
        && let Some(prefix) = dir.parent()
        && !exe.to_string_lossy().contains("target/")
    {
        return prefix.join("libexec").join("runbare");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".local")
        .join("libexec")
        .join("runbare")
}

fn is_executable(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

fn find_stray_binaries_in_path() -> Vec<PathBuf> {
    const RUNTIME_BINS: &[&str] = &[
        "bared",
        "bare-shim-hvf",
        "bare-shim-inkling2",
        "bare-shim-kvm",
    ];
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for bin in RUNTIME_BINS {
                let cand = dir.join(bin);
                if cand.exists() && seen.insert(cand.clone()) {
                    found.push(cand);
                }
            }
        }
    }
    found
}

fn check_service_file(expected_bared: &Path) -> CheckResult {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    #[cfg(target_os = "macos")]
    let svc_path = PathBuf::from(&home)
        .join("Library")
        .join("LaunchAgents")
        .join("dev.runbare.bared.plist");
    #[cfg(target_os = "linux")]
    let svc_path = PathBuf::from(&home)
        .join(".config")
        .join("systemd")
        .join("user")
        .join("bared.service");
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let svc_path = PathBuf::from(&home).join(".bared").join("service");

    if !svc_path.exists() {
        return CheckResult {
            name: "service.config".to_string(),
            status: Severity::Warn,
            summary: format!("user service not installed ({})", svc_path.display()),
            hint: Some("Run `bare service install` to auto-start bared on login".to_string()),
        };
    }

    let content = match fs::read_to_string(&svc_path) {
        Ok(c) => c,
        Err(e) => {
            return CheckResult {
                name: "service.config".to_string(),
                status: Severity::Fail,
                summary: format!("could not read {}: {e}", svc_path.display()),
                hint: Some("Run `bare service install` to regenerate service config".to_string()),
            };
        }
    };

    let expected_str = expected_bared.to_string_lossy();
    if content.contains(expected_str.as_ref()) {
        CheckResult {
            name: "service.config".to_string(),
            status: Severity::Ok,
            summary: format!(
                "{} -> {}",
                svc_path.display(),
                expected_bared.display()
            ),
            hint: None,
        }
    } else {
        CheckResult {
            name: "service.config".to_string(),
            status: Severity::Warn,
            summary: format!(
                "{} does not point to {}",
                svc_path.display(),
                expected_bared.display()
            ),
            hint: Some("Run `bare service install` (or `bare doctor --fix`) to update service config".to_string()),
        }
    }
}

async fn check_openai_proxy(addr: &str, daemon_running: bool) -> CheckResult {
    let url = format!("http://{addr}/v1/models");
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return CheckResult {
                name: "proxy.openai".to_string(),
                status: Severity::Warn,
                summary: format!("could not build HTTP client: {e}"),
                hint: None,
            };
        }
    };

    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if daemon_running {
                CheckResult {
                    name: "proxy.openai".to_string(),
                    status: Severity::Ok,
                    summary: format!("http://{addr}/v1 responding (HTTP 200)"),
                    hint: None,
                }
            } else {
                CheckResult {
                    name: "proxy.openai".to_string(),
                    status: Severity::Warn,
                    summary: format!(
                        "port {addr} is responding even though bared is stopped (another server may own this port)"
                    ),
                    hint: Some("Check what is listening on that port or install bared with `--openai-listen 127.0.0.1:<port>`".to_string()),
                }
            }
        }
        Ok(resp) => CheckResult {
            name: "proxy.openai".to_string(),
            status: Severity::Warn,
            summary: format!("http://{addr}/v1/models returned HTTP {}", resp.status()),
            hint: Some("Check `bare service logs` for proxy errors".to_string()),
        },
        Err(e) => {
            if daemon_running {
                CheckResult {
                    name: "proxy.openai".to_string(),
                    status: Severity::Fail,
                    summary: format!("http://{addr}/v1 unreachable: {e}"),
                    hint: Some("Check `bare service logs` or restart with `bare service restart`".to_string()),
                }
            } else {
                CheckResult {
                    name: "proxy.openai".to_string(),
                    status: Severity::Warn,
                    summary: format!("http://{addr}/v1 not listening (bared stopped)"),
                    hint: None,
                }
            }
        }
    }
}

fn check_storage(data_dir: &Path, images_count: Option<usize>) -> CheckResult {
    let free_gib = free_disk_gib(data_dir);
    let models_str = match images_count {
        Some(n) => format!("{n} pulled model(s)"),
        None => "models unknown (daemon stopped)".to_string(),
    };

    match free_gib {
        Some(gib) if gib < 10.0 => CheckResult {
            name: "storage".to_string(),
            status: Severity::Warn,
            summary: format!(
                "{} ({models_str}, {:.1} GiB free — low disk space)",
                data_dir.display(),
                gib
            ),
            hint: Some("Free up disk space or remove unused models with `bare rmi <ref>`".to_string()),
        },
        Some(gib) => CheckResult {
            name: "storage".to_string(),
            status: Severity::Ok,
            summary: format!("{} ({models_str}, {:.1} GiB free)", data_dir.display(), gib),
            hint: None,
        },
        None => CheckResult {
            name: "storage".to_string(),
            status: Severity::Ok,
            summary: format!("{} ({models_str})", data_dir.display()),
            hint: None,
        },
    }
}

fn free_disk_gib(path: &Path) -> Option<f64> {
    let target = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("/"))
    };
    let out = Command::new("df").arg("-k").arg(target).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    // POSIX df -k: Filesystem 1024-blocks Used Available Capacity ...
    let avail_kib: u64 = cols.get(3)?.parse().ok()?;
    Some(avail_kib as f64 / (1024.0 * 1024.0))
}

fn list_runbare_processes() -> Vec<ProcInfo> {
    let out = match Command::new("ps")
        .args(["-axo", "pid=,stat=,rss=,args="])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    let my_pid = std::process::id();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut procs = Vec::new();
    for line in text.lines() {
        let s = line.trim_start();
        if s.is_empty() {
            continue;
        }
        let Some((pid_s, s)) = split_first_ws(s) else { continue };
        let Some((stat, s)) = split_first_ws(s) else { continue };
        let Some((rss_s, args)) = split_first_ws(s) else { continue };

        let Ok(pid) = pid_s.parse::<u32>() else { continue };
        if pid == my_pid {
            continue;
        }
        let rss_kib = rss_s.parse::<u64>().unwrap_or(0);
        let first_tok = args.split_whitespace().next().unwrap_or("");
        let bin_name = Path::new(first_tok)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();

        if bin_name == "bared" || bin_name.starts_with("bare-shim-") {
            procs.push(ProcInfo {
                pid,
                stat: stat.to_string(),
                rss_kib,
                args: args.to_string(),
                bin_name,
            });
        }
    }
    procs
}

fn split_first_ws(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    if s.is_empty() {
        return None;
    }
    match s.find(char::is_whitespace) {
        Some(idx) => Some((&s[..idx], s[idx..].trim_start())),
        None => Some((s, "")),
    }
}

fn kill_pid(pid: u32) -> bool {
    Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn format_proc_list(procs: &[&ProcInfo]) -> String {
    procs
        .iter()
        .map(|p| {
            format!(
                "{}(pid={}, stat={}, {:.0} MiB)",
                p.bin_name,
                p.pid,
                p.stat,
                p.rss_kib as f64 / 1024.0
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_report(report: &DoctorReport) {
    if !report.fixes_applied.is_empty() {
        println!("Fixes applied:");
        for f in &report.fixes_applied {
            println!("  * {f}");
        }
        println!();
    }

    for check in &report.checks {
        let badge = match check.status {
            Severity::Ok => "[OK]  ",
            Severity::Warn => "[WARN]",
            Severity::Fail => "[FAIL]",
        };
        println!("{badge} {:<16} {}", check.name, check.summary);
        if let Some(hint) = &check.hint {
            println!("       {:16} -> {hint}", "");
        }
    }

    println!();
    if report.failures == 0 && report.warnings == 0 {
        println!("All {} checks passed. runbare looks healthy.", report.passed);
    } else {
        println!(
            "Summary: {} passed, {} warning(s), {} failure(s).",
            report.passed, report.warnings, report.failures
        );
        if report.failures > 0 || report.warnings > 0 {
            println!("Tip: run `bare doctor --fix` to automatically remediate common issues.");
        }
    }
}
