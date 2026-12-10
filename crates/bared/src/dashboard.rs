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
    pub gpu_util_pct: Option<u32>,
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

#[derive(Debug, Clone, Serialize)]
pub struct NetStats {
    pub rx_bytes_per_sec: f64,
    pub tx_bytes_per_sec: f64,
}

struct CachedCpu {
    sampled_at: Instant,
    prev_total: u64,
    prev_idle: u64,
    pct: Option<f64>,
}

struct CachedNet {
    sampled_at: Instant,
    prev_rx: u64,
    prev_tx: u64,
    stats: NetStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct HostProcess {
    pub pid: u32,
    pub user: String,
    pub name: String,
    pub rss_bytes: u64,
    pub cpu_pct: f64,
    pub managed: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct TopProcs {
    pub by_mem: Vec<HostProcess>,
    pub by_cpu: Vec<HostProcess>,
}

struct CachedTopProcs {
    sampled_at: Instant,
    procs: TopProcs,
}

static GPU_CACHE: OnceLock<Mutex<Option<CachedGpu>>> = OnceLock::new();
static CPU_CACHE: OnceLock<Mutex<Option<CachedCpu>>> = OnceLock::new();
static NET_CACHE: OnceLock<Mutex<Option<CachedNet>>> = OnceLock::new();
static TOP_PROCS_CACHE: OnceLock<Mutex<Option<CachedTopProcs>>> = OnceLock::new();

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
        gpu_util_pct: None,
        managed: false,
    })
}

fn parse_nvidia_pmon(stdout: &str) -> std::collections::HashMap<u32, u32> {
    let mut map = std::collections::HashMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Columns: gpu pid type sm mem enc dec jpg ofa command
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 4 {
            continue;
        }
        let Ok(pid) = cols[1].parse::<u32>() else {
            continue;
        };
        if let Ok(sm) = cols[3].parse::<u32>() {
            let entry = map.entry(pid).or_insert(0);
            if sm > *entry {
                *entry = sm;
            }
        }
    }
    map
}

fn query_nvidia_pmon() -> std::collections::HashMap<u32, u32> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["pmon", "-c", "1", "-s", "u"])
        .output()
    else {
        return std::collections::HashMap::new();
    };
    if !out.status.success() {
        return std::collections::HashMap::new();
    }
    parse_nvidia_pmon(&String::from_utf8_lossy(&out.stdout))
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
    let mut procs: Vec<GpuProcess> = stdout
        .lines()
        .filter_map(parse_nvidia_proc_line)
        .map(|mut p| {
            p.user = lookup_pid_user(p.pid);
            p
        })
        .collect();
    if !procs.is_empty() {
        let pmon = query_nvidia_pmon();
        for p in &mut procs {
            p.gpu_util_pct = pmon.get(&p.pid).copied();
        }
        procs.sort_by(|a, b| {
            b.gpu_util_pct
                .unwrap_or(0)
                .cmp(&a.gpu_util_pct.unwrap_or(0))
                .then_with(|| b.memory_mib.unwrap_or(0).cmp(&a.memory_mib.unwrap_or(0)))
        });
    }
    procs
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

fn parse_proc_stat_cpu(raw: &str) -> Option<(u64, u64)> {
    let line = raw.lines().find(|l| l.starts_with("cpu "))?;
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));
    let total: u64 = vals.iter().copied().sum();
    Some((total, idle))
}

fn parse_proc_net_dev(raw: &str) -> Option<(u64, u64)> {
    let mut rx_sum = 0u64;
    let mut tx_sum = 0u64;
    let mut found = false;
    for line in raw.lines().skip(2) {
        let Some((iface, rest)) = line.split_once(':') else {
            continue;
        };
        let iface = iface.trim();
        if iface == "lo" || iface.is_empty() {
            continue;
        }
        let cols: Vec<&str> = rest.split_whitespace().collect();
        if cols.len() >= 9
            && let (Ok(rx), Ok(tx)) = (cols[0].parse::<u64>(), cols[8].parse::<u64>())
        {
            rx_sum = rx_sum.saturating_add(rx);
            tx_sum = tx_sum.saturating_add(tx);
            found = true;
        }
    }
    if found { Some((rx_sum, tx_sum)) } else { None }
}

fn read_net_totals() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/net/dev").ok()?;
        parse_proc_net_dev(&raw)
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/netstat")
            .args(["-ibn"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut rx_sum = 0u64;
        let mut tx_sum = 0u64;
        let mut seen = std::collections::HashSet::new();
        for line in text.lines().skip(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 10 {
                continue;
            }
            let iface = cols[0];
            if iface.starts_with("lo") || !cols[2].starts_with("<Link#") || !seen.insert(iface.to_string()) {
                continue;
            }
            if let (Ok(rx), Ok(tx)) = (cols[6].parse::<u64>(), cols[9].parse::<u64>()) {
                rx_sum = rx_sum.saturating_add(rx);
                tx_sum = tx_sum.saturating_add(tx);
            }
        }
        Some((rx_sum, tx_sum))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn sample_cpu_pct_cached() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let lock = CPU_CACHE.get_or_init(|| Mutex::new(None));
        let mut guard = lock.lock().unwrap();
        let now = Instant::now();
        if let Some(c) = guard.as_ref()
            && now.duration_since(c.sampled_at) < Duration::from_millis(800)
        {
            return c.pct;
        }
        let raw = std::fs::read_to_string("/proc/stat").ok()?;
        let (total, idle) = parse_proc_stat_cpu(&raw)?;
        let pct = if let Some(prev) = guard.as_ref() {
            let dt = total.saturating_sub(prev.prev_total);
            let di = idle.saturating_sub(prev.prev_idle);
            if dt > 0 {
                Some(((dt.saturating_sub(di)) as f64 / dt as f64) * 100.0)
            } else {
                prev.pct
            }
        } else {
            Some(0.0)
        };
        *guard = Some(CachedCpu {
            sampled_at: now,
            prev_total: total,
            prev_idle: idle,
            pct,
        });
        pct
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = &CPU_CACHE;
        None
    }
}

fn sample_net_cached() -> Option<NetStats> {
    let lock = NET_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap();
    let now = Instant::now();
    if let Some(c) = guard.as_ref()
        && now.duration_since(c.sampled_at) < Duration::from_millis(800)
    {
        return Some(c.stats.clone());
    }
    let (rx, tx) = read_net_totals()?;
    let stats = if let Some(prev) = guard.as_ref() {
        let secs = now.duration_since(prev.sampled_at).as_secs_f64().max(0.1);
        NetStats {
            rx_bytes_per_sec: rx.saturating_sub(prev.prev_rx) as f64 / secs,
            tx_bytes_per_sec: tx.saturating_sub(prev.prev_tx) as f64 / secs,
        }
    } else {
        NetStats {
            rx_bytes_per_sec: 0.0,
            tx_bytes_per_sec: 0.0,
        }
    };
    *guard = Some(CachedNet {
        sampled_at: now,
        prev_rx: rx,
        prev_tx: tx,
        stats: stats.clone(),
    });
    Some(stats)
}

fn parse_ps_top_procs(raw: &str) -> TopProcs {
    let mut all: Vec<HostProcess> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(pid) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Some(user) = parts.next() else { continue };
        let Some(rss_kib) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let Some(cpu_pct) = parts.next().and_then(|s| s.parse::<f64>().ok()) else {
            continue;
        };
        let name: String = parts.collect::<Vec<_>>().join(" ");
        if name.is_empty() {
            continue;
        }
        all.push(HostProcess {
            pid,
            user: user.to_string(),
            name,
            rss_bytes: rss_kib.saturating_mul(1024),
            cpu_pct,
            managed: false,
        });
    }
    let mut by_mem = all.clone();
    by_mem.sort_by(|a, b| b.rss_bytes.cmp(&a.rss_bytes));
    by_mem.truncate(10);

    let mut by_cpu = all;
    by_cpu.sort_by(|a, b| {
        b.cpu_pct
            .partial_cmp(&a.cpu_pct)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    by_cpu.truncate(10);

    TopProcs { by_mem, by_cpu }
}

fn sample_top_procs_cached() -> TopProcs {
    let lock = TOP_PROCS_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap();
    if let Some(c) = guard.as_ref()
        && c.sampled_at.elapsed() < Duration::from_secs(2)
    {
        return c.procs.clone();
    }
    let out = std::process::Command::new("ps")
        .args(["-eo", "pid=,user=,rss=,pcpu=,comm="])
        .output();
    let procs = match out {
        Ok(o) if o.status.success() => parse_ps_top_procs(&String::from_utf8_lossy(&o.stdout)),
        _ => TopProcs::default(),
    };
    *guard = Some(CachedTopProcs {
        sampled_at: Instant::now(),
        procs: procs.clone(),
    });
    procs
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
    let (mut gpu, host_uptime_secs, cpu_pct, net, mut top_procs) =
        tokio::task::spawn_blocking(|| {
            (
                sample_gpu_cached(),
                sample_host_uptime_secs(),
                sample_cpu_pct_cached(),
                sample_net_cached(),
                sample_top_procs_cached(),
            )
        })
        .await
        .unwrap_or((None, None, None, None, TopProcs::default()));
    if let Some(ref mut g) = gpu {
        for p in &mut g.processes {
            p.managed = managed_pids.contains(&p.pid);
        }
    }
    for p in &mut top_procs.by_mem {
        p.managed = managed_pids.contains(&p.pid);
    }
    for p in &mut top_procs.by_cpu {
        p.managed = managed_pids.contains(&p.pid);
    }

    Json(serde_json::json!({
        "stats": stats,
        "scheduler": scheduler,
        "services": services,
        "gpu": gpu,
        "cpu_pct": cpu_pct,
        "net": net,
        "top_procs": top_procs,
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
        assert_eq!(p.gpu_util_pct, None);
        assert!(!p.managed);

        let pmon = parse_nvidia_pmon(
            "# gpu pid type sm mem enc dec jpg ofa command\n\
             # Idx # C/G % % % % % % name\n\
             0 564670 C 43 0 - - - - python\n\
             0 999 C - - - - - - idle\n",
        );
        assert_eq!(pmon.get(&564670), Some(&43));
        assert_eq!(pmon.get(&999), None);
    }
}
