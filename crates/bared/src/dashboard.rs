use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse},
};
use bare_spec::Platform;
use serde::Serialize;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::proxy::ProxyState;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

#[derive(Debug, Clone, Serialize)]
pub struct GpuProcess {
    pub pid: u32,
    pub user: Option<String>,
    pub name: String,
    pub memory_mib: Option<u64>,
    pub managed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuStats {
    pub name: String,
    pub utilization_pct: Option<u32>,
    pub temperature_c: Option<u32>,
    pub memory_used_mib: Option<u64>,
    pub memory_total_mib: Option<u64>,
    #[serde(default)]
    pub processes: Vec<GpuProcess>,
}

struct CachedGpu {
    sampled_at: Instant,
    stats: Option<GpuStats>,
}

static GPU_CACHE: OnceLock<Mutex<Option<CachedGpu>>> = OnceLock::new();

pub fn sample_gpu_cached() -> Option<GpuStats> {
    let lock = GPU_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap();
    if let Some(c) = guard.as_ref()
        && c.sampled_at.elapsed() < Duration::from_secs(2)
    {
        return c.stats.clone();
    }
    let stats = query_nvidia_smi().or_else(query_apple_gpu);
    *guard = Some(CachedGpu {
        sampled_at: Instant::now(),
        stats: stats.clone(),
    });
    stats
}

fn parse_u32_opt(s: &str) -> Option<u32> {
    s.trim().parse::<u32>().ok()
}

fn parse_u64_opt(s: &str) -> Option<u64> {
    s.trim().parse::<u64>().ok()
}

fn parse_nvidia_smi_line(line: &str) -> Option<GpuStats> {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 5 || parts[0].is_empty() {
        return None;
    }
    Some(GpuStats {
        name: parts[0].to_string(),
        utilization_pct: parse_u32_opt(parts[1]),
        temperature_c: parse_u32_opt(parts[2]),
        memory_used_mib: parse_u64_opt(parts[3]),
        memory_total_mib: parse_u64_opt(parts[4]),
        processes: Vec::new(),
    })
}

fn parse_nvidia_proc_line(line: &str) -> Option<GpuProcess> {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let pid = parts[0].parse::<u32>().ok()?;
    let raw_name = parts[1];
    if raw_name.is_empty() {
        return None;
    }
    // Keep last two path components when long (e.g. "ComfyUI/venv/bin/python" -> "bin/python" or friendly path)
    let name = raw_name.to_string();
    let memory_mib = parse_u64_opt(parts[2]);
    Some(GpuProcess {
        pid,
        user: None,
        name,
        memory_mib,
        managed: false,
    })
}

fn lookup_pid_user(pid: u32) -> Option<String> {
    let out = std::process::Command::new("ps")
        .args(["-o", "user=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let u = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if u.is_empty() { None } else { Some(u) }
}

fn query_nvidia_processes() -> Vec<GpuProcess> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .filter_map(parse_nvidia_proc_line)
        .map(|mut p| {
            p.user = lookup_pid_user(p.pid);
            p
        })
        .collect()
}

fn query_nvidia_smi() -> Option<GpuStats> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpu = stdout.lines().find_map(parse_nvidia_smi_line)?;
    gpu.processes = query_nvidia_processes();
    Some(gpu)
}

#[cfg(target_os = "macos")]
fn parse_ioreg_u64(text: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"=");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

#[cfg(target_os = "macos")]
fn query_apple_gpu() -> Option<GpuStats> {
    let out = std::process::Command::new("/usr/sbin/ioreg")
        .args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let util = parse_ioreg_u64(&text, "Device Utilization %")
        .or_else(|| parse_ioreg_u64(&text, "Renderer Utilization %"))
        .map(|v| v.min(100) as u32);
    let mem_bytes = parse_ioreg_u64(&text, "In use system memory");
    let mem_mib = mem_bytes.map(|b| b / (1024 * 1024));
    let brand = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple Silicon".to_string());
    Some(GpuStats {
        name: format!("{brand} GPU"),
        utilization_pct: util,
        temperature_c: None,
        memory_used_mib: mem_mib,
        memory_total_mib: None,
        processes: Vec::new(),
    })
}

#[cfg(not(target_os = "macos"))]
fn query_apple_gpu() -> Option<GpuStats> {
    None
}

pub async fn get_ui() -> impl IntoResponse {
    (StatusCode::OK, Html(DASHBOARD_HTML))
}

pub async fn get_gpu() -> impl IntoResponse {
    let gpu = tokio::task::spawn_blocking(sample_gpu_cached)
        .await
        .ok()
        .flatten();
    Json(gpu)
}

fn sample_host_uptime_secs() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/uptime").ok()?;
        let secs_f: f64 = raw.split_whitespace().next()?.parse().ok()?;
        Some(secs_f.max(0.0) as u64)
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.boottime"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let idx = s.find("sec = ")?;
        let digits: String = s[idx + 6..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let boot_sec: u64 = digits.parse().ok()?;
        let now_sec = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs();
        Some(now_sec.saturating_sub(boot_sec))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

pub async fn get_dashboard_data(State(state): State<ProxyState>) -> impl IntoResponse {
    let vms = state.supervisor.list().await;
    let mut managed_pids: std::collections::HashSet<u32> =
        vms.iter().filter_map(|v| v.pid).collect();
    managed_pids.extend(state.services.managed_pids().await);
    let services = state.services.snapshots().await;
    let stats = state.metrics.snapshot(
        vms,
        env!("CARGO_PKG_VERSION").into(),
        Platform::current(),
        state.openai_listen.clone(),
    );
    let scheduler = state.scheduler.status();
    let traces = state.metrics.traces(None, 15);
    let (mut gpu, host_uptime_secs) = tokio::task::spawn_blocking(|| {
        (sample_gpu_cached(), sample_host_uptime_secs())
    })
    .await
    .unwrap_or((None, None));
    if let Some(ref mut g) = gpu {
        for p in &mut g.processes {
            p.managed = managed_pids.contains(&p.pid);
        }
    }

    Json(serde_json::json!({
        "stats": stats,
        "scheduler": scheduler,
        "services": services,
        "gpu": gpu,
        "host_uptime_secs": host_uptime_secs,
        "traces": traces,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dgx_spark_gb10_nvidia_smi_output() {
        // DGX Spark unified memory reports [N/A] for discrete VRAM fields
        let g = parse_nvidia_smi_line("NVIDIA GB10, 96, 81, [N/A], [N/A]").unwrap();
        assert_eq!(g.name, "NVIDIA GB10");
        assert_eq!(g.utilization_pct, Some(96));
        assert_eq!(g.temperature_c, Some(81));
        assert_eq!(g.memory_used_mib, None);
        assert_eq!(g.memory_total_mib, None);

        let g2 = parse_nvidia_smi_line("NVIDIA L4, 42, 58, 12400, 23034").unwrap();
        assert_eq!(g2.memory_used_mib, Some(12400));
        assert_eq!(g2.memory_total_mib, Some(23034));

        let p = parse_nvidia_proc_line("2715, /home/eliot/ComfyUI/venv/bin/python, 28747").unwrap();
        assert_eq!(p.pid, 2715);
        assert_eq!(p.memory_mib, Some(28747));
        assert!(!p.managed);
    }
}
