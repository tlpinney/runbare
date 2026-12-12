use bare_spec::{HostStats, Platform, RequestTrace, StatsResponse, VmInstance, VmStats, VmStatus};
use chrono::Utc;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const HISTORY_LEN: usize = 120;
const TRACE_CAP: usize = 200;
const RATE_WINDOW: Duration = Duration::from_secs(2);

#[derive(Default)]
struct VmMetrics {
    active_streams: u32,
    total_requests: u64,
    total_tokens: u64,
    last_ttft_ms: Option<f64>,
    last_tok_s: Option<f64>,
    last_activity: Option<Instant>,
    recent_tokens: VecDeque<(Instant, u64)>,
}

impl VmMetrics {
    fn prune(&mut self, now: Instant) {
        while let Some((ts, _)) = self.recent_tokens.front() {
            if now.duration_since(*ts) > RATE_WINDOW {
                self.recent_tokens.pop_front();
            } else {
                break;
            }
        }
    }

    fn current_tok_s(&mut self, now: Instant) -> f64 {
        self.prune(now);
        if self.recent_tokens.is_empty() {
            return 0.0;
        }
        let sum: u64 = self.recent_tokens.iter().map(|(_, n)| *n).sum();
        let oldest = self.recent_tokens.front().map(|(t, _)| *t).unwrap_or(now);
        let span = now.duration_since(oldest).as_secs_f64().clamp(0.25, RATE_WINDOW.as_secs_f64());
        (sum as f64) / span
    }
}

use crate::telemetry::TelemetryStore;

struct Inner {
    started_at: Instant,
    idle_timeout: Option<Duration>,
    per_vm: HashMap<String, VmMetrics>,
    total_requests: u64,
    total_tokens: u64,
    tok_s_history: VecDeque<u64>,
    next_trace_id: u64,
    traces: VecDeque<RequestTrace>,
    telemetry: Option<TelemetryStore>,
}

#[derive(Clone)]
pub struct MetricsRegistry {
    inner: Arc<Mutex<Inner>>,
}

impl MetricsRegistry {
    pub fn new(idle_timeout: Option<Duration>) -> Self {
        let mut hist = VecDeque::with_capacity(HISTORY_LEN);
        for _ in 0..HISTORY_LEN {
            hist.push_back(0);
        }
        Self {
            inner: Arc::new(Mutex::new(Inner {
                started_at: Instant::now(),
                idle_timeout,
                per_vm: HashMap::new(),
                total_requests: 0,
                total_tokens: 0,
                tok_s_history: hist,
                next_trace_id: 1,
                traces: VecDeque::with_capacity(TRACE_CAP),
                telemetry: None,
            })),
        }
    }

    pub fn set_telemetry(&self, store: TelemetryStore) {
        self.inner.lock().unwrap().telemetry = Some(store);
    }

    pub fn record_trace(&self, mut trace: RequestTrace) -> u64 {
        let mut g = self.inner.lock().unwrap();
        let id = g.next_trace_id;
        g.next_trace_id = g.next_trace_id.saturating_add(1);
        trace.id = id;
        if g.traces.len() >= TRACE_CAP {
            g.traces.pop_front();
        }
        g.traces.push_back(trace.clone());
        let tel = g.telemetry.clone();
        drop(g);
        if let Some(store) = tel {
            store.record_trace_and_spans("proxy", &trace);
        }
        crate::otlp::export_trace(&trace);
        id
    }

    pub fn traces(&self, since_id: Option<u64>, limit: usize) -> Vec<RequestTrace> {
        let g = self.inner.lock().unwrap();
        let filtered: Vec<RequestTrace> = match since_id {
            Some(since) => g.traces.iter().filter(|t| t.id > since).cloned().collect(),
            None => g.traces.iter().cloned().collect(),
        };
        if limit == 0 || filtered.len() <= limit {
            filtered
        } else {
            filtered[filtered.len() - limit..].to_vec()
        }
    }

    pub fn touch_vm(&self, vm_id: &str) {
        let mut g = self.inner.lock().unwrap();
        let m = g.per_vm.entry(vm_id.to_string()).or_default();
        m.last_activity = Some(Instant::now());
    }

    /// Return IDs of running VMs that have no active streams and have exceeded `idle_timeout`.
    pub fn idle_vms_to_reap(&self, vms: &[VmInstance]) -> Vec<String> {
        let g = self.inner.lock().unwrap();
        let Some(limit) = g.idle_timeout else {
            return Vec::new();
        };
        let now = Instant::now();
        let utc_now = Utc::now();
        let mut to_reap = Vec::new();

        for vm in vms {
            if vm.status != VmStatus::Running {
                continue;
            }
            let (active, idle_dur) = if let Some(m) = g.per_vm.get(&vm.id) {
                let idle = m
                    .last_activity
                    .map(|t| now.duration_since(t))
                    .unwrap_or_else(|| {
                        Duration::from_secs((utc_now - vm.created_at).num_seconds().max(0) as u64)
                    });
                (m.active_streams, idle)
            } else {
                let idle =
                    Duration::from_secs((utc_now - vm.created_at).num_seconds().max(0) as u64);
                (0, idle)
            };
            if active == 0 && idle_dur >= limit {
                to_reap.push(vm.id.clone());
            }
        }
        to_reap
    }

    /// Return IDs of running VMs that have no active streams, sorted least-recently-used first.
    pub fn lru_idle_vms(&self, vms: &[VmInstance]) -> Vec<String> {
        let g = self.inner.lock().unwrap();
        let now = Instant::now();
        let utc_now = Utc::now();
        let mut idle_vms: Vec<(Duration, String)> = Vec::new();

        for vm in vms {
            if vm.status != VmStatus::Running {
                continue;
            }
            let (active, idle_dur) = if let Some(m) = g.per_vm.get(&vm.id) {
                let idle = m
                    .last_activity
                    .map(|t| now.duration_since(t))
                    .unwrap_or_else(|| {
                        Duration::from_secs((utc_now - vm.created_at).num_seconds().max(0) as u64)
                    });
                (m.active_streams, idle)
            } else {
                let idle =
                    Duration::from_secs((utc_now - vm.created_at).num_seconds().max(0) as u64);
                (0, idle)
            };
            if active == 0 {
                idle_vms.push((idle_dur, vm.id.clone()));
            }
        }
        // Largest idle duration first (least-recently-used first)
        idle_vms.sort_by(|a, b| b.0.cmp(&a.0));
        idle_vms.into_iter().map(|(_, id)| id).collect()
    }

    pub fn spawn_sampler(&self) {
        let reg = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(500));
            loop {
                interval.tick().await;
                reg.record_sample();
            }
        });
    }

    fn record_sample(&self) {
        let now = Instant::now();
        let mut g = self.inner.lock().unwrap();
        let agg: f64 = g.per_vm.values_mut().map(|m| m.current_tok_s(now)).sum();
        if g.tok_s_history.len() >= HISTORY_LEN {
            g.tok_s_history.pop_front();
        }
        g.tok_s_history.push_back(agg.round() as u64);
    }

    pub fn on_request_start(&self, vm_id: &str) {
        let mut g = self.inner.lock().unwrap();
        g.total_requests += 1;
        let m = g.per_vm.entry(vm_id.to_string()).or_default();
        m.active_streams = m.active_streams.saturating_add(1);
        m.total_requests += 1;
        m.last_activity = Some(Instant::now());
    }

    pub fn on_first_token(&self, vm_id: &str, ttft_ms: f64) {
        let mut g = self.inner.lock().unwrap();
        let m = g.per_vm.entry(vm_id.to_string()).or_default();
        m.last_ttft_ms = Some(ttft_ms);
        m.last_activity = Some(Instant::now());
    }

    pub fn on_tokens(&self, vm_id: &str, count: u64) {
        if count == 0 {
            return;
        }
        let now = Instant::now();
        let mut g = self.inner.lock().unwrap();
        g.total_tokens += count;
        let m = g.per_vm.entry(vm_id.to_string()).or_default();
        m.total_tokens += count;
        m.last_activity = Some(now);
        m.recent_tokens.push_back((now, count));
        m.prune(now);
    }

    pub fn on_request_end(&self, vm_id: &str, final_tok_s: Option<f64>) {
        let mut g = self.inner.lock().unwrap();
        let m = g.per_vm.entry(vm_id.to_string()).or_default();
        m.active_streams = m.active_streams.saturating_sub(1);
        m.last_activity = Some(Instant::now());
        if let Some(rate) = final_tok_s {
            m.last_tok_s = Some(rate);
        }
    }

    pub fn snapshot(
        &self,
        vms: Vec<VmInstance>,
        version: String,
        platform: Platform,
        openai_listen: Option<String>,
    ) -> StatsResponse {
        let pids: Vec<u32> = vms
            .iter()
            .filter(|v| v.status == VmStatus::Running || v.status == VmStatus::Starting)
            .filter_map(|v| v.pid)
            .collect();
        let proc_map = sample_processes(&pids);
        let host = sample_host();

        let now = Instant::now();
        let utc_now = Utc::now();
        let mut g = self.inner.lock().unwrap();

        let mut vm_stats = Vec::with_capacity(vms.len());
        let mut active_streams_total: u32 = 0;
        let mut agg_tok_s: f64 = 0.0;

        for vm in vms {
            let (rss_bytes, cpu_percent) = vm
                .pid
                .and_then(|p| proc_map.get(&p).copied())
                .unwrap_or((0, 0.0));
            let uptime_secs = if vm.status == VmStatus::Running || vm.status == VmStatus::Starting {
                (utc_now - vm.created_at).num_seconds().max(0) as u64
            } else {
                0
            };

            let (
                active_streams,
                total_requests,
                total_tokens,
                last_ttft_ms,
                current_tok_s,
                last_tok_s,
                last_activity,
            ) = if let Some(m) = g.per_vm.get_mut(&vm.id) {
                let cur = m.current_tok_s(now);
                (
                    m.active_streams,
                    m.total_requests,
                    m.total_tokens,
                    m.last_ttft_ms,
                    cur,
                    m.last_tok_s,
                    m.last_activity,
                )
            } else {
                (0, 0, 0, None, 0.0, None, None)
            };

            let idle_secs = if vm.status == VmStatus::Running {
                if active_streams > 0 {
                    Some(0)
                } else {
                    Some(
                        last_activity
                            .map(|t| now.duration_since(t).as_secs())
                            .unwrap_or(uptime_secs),
                    )
                }
            } else {
                None
            };

            active_streams_total = active_streams_total.saturating_add(active_streams);
            agg_tok_s += current_tok_s;

            vm_stats.push(VmStats {
                vm,
                uptime_secs,
                rss_bytes,
                cpu_percent,
                active_streams,
                total_requests,
                total_tokens,
                last_ttft_ms,
                current_tok_s,
                last_tok_s,
                idle_secs,
            });
        }

        StatsResponse {
            version,
            platform,
            openai_listen,
            uptime_secs: g.started_at.elapsed().as_secs(),
            idle_timeout_secs: g.idle_timeout.map(|d| d.as_secs()),
            host,
            total_requests: g.total_requests,
            active_streams: active_streams_total,
            total_tokens: g.total_tokens,
            aggregate_tok_s: agg_tok_s,
            tok_s_history: g.tok_s_history.iter().copied().collect(),
            vms: vm_stats,
        }
    }
}

/// Sample (rss_bytes, cpu_percent) for a list of PIDs using `ps`.
fn sample_processes(pids: &[u32]) -> HashMap<u32, (u64, f32)> {
    let mut map = HashMap::new();
    if pids.is_empty() {
        return map;
    }
    let pid_arg = pids
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let Ok(out) = std::process::Command::new("ps")
        .args(["-o", "pid=,rss=,%cpu=", "-p", &pid_arg])
        .output()
    else {
        return map;
    };
    if !out.status.success() {
        return map;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(p), Some(r), Some(c)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if let (Ok(pid), Ok(rss_kb), Ok(cpu)) = (p.parse::<u32>(), r.parse::<u64>(), c.parse::<f32>())
        {
            map.insert(pid, (rss_kb.saturating_mul(1024), cpu));
        }
    }
    map
}

fn sample_host() -> HostStats {
    let cpu_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    #[cfg(target_os = "macos")]
    {
        let total_mem_bytes = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .unwrap_or(0);

        let load_avg_1m = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "vm.loadavg"])
            .output()
            .ok()
            .and_then(|o| {
                let s = String::from_utf8_lossy(&o.stdout);
                s.trim()
                    .trim_matches(|c| c == '{' || c == '}')
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
            })
            .unwrap_or(0.0);

        let used_mem_bytes = parse_macos_used_mem().unwrap_or(0);
        HostStats {
            total_mem_bytes,
            used_mem_bytes,
            cpu_count,
            load_avg_1m,
        }
    }

    #[cfg(target_os = "linux")]
    {
        let (mut total_kb, mut avail_kb) = (0u64, 0u64);
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                }
            }
        }
        let load_avg_1m = std::fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()))
            .unwrap_or(0.0);
        let total_mem_bytes = total_kb.saturating_mul(1024);
        let used_mem_bytes = total_kb.saturating_sub(avail_kb).saturating_mul(1024);
        HostStats {
            total_mem_bytes,
            used_mem_bytes,
            cpu_count,
            load_avg_1m,
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        HostStats {
            total_mem_bytes: 0,
            used_mem_bytes: 0,
            cpu_count,
            load_avg_1m: 0.0,
        }
    }
}

/// Read currently available host memory in bytes (`MemAvailable` on Linux,
/// `total - used` on macOS). Returns `None` if host memory cannot be queried.
pub(crate) fn read_available_mem_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    {
        let stats = sample_host();
        if stats.total_mem_bytes > 0 {
            Some(stats.total_mem_bytes.saturating_sub(stats.used_mem_bytes))
        } else {
            None
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn parse_macos_used_mem() -> Option<u64> {
    let out = std::process::Command::new("/usr/bin/vm_stat").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut page_size: u64 = 16384;
    let mut active: u64 = 0;
    let mut wired: u64 = 0;
    let mut compressed: u64 = 0;

    for line in text.lines() {
        if let Some(idx) = line.find("page size of ") {
            if let Some(n) = line[idx + 13..]
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
            {
                page_size = n;
            }
        } else if let Some(v) = line.strip_prefix("Pages active:") {
            active = parse_vm_stat_num(v);
        } else if let Some(v) = line.strip_prefix("Pages wired down:") {
            wired = parse_vm_stat_num(v);
        } else if let Some(v) = line.strip_prefix("Pages occupied by compressor:") {
            compressed = parse_vm_stat_num(v);
        }
    }
    Some(active.saturating_add(wired).saturating_add(compressed).saturating_mul(page_size))
}

#[cfg(target_os = "macos")]
fn parse_vm_stat_num(s: &str) -> u64 {
    s.trim().trim_end_matches('.').parse::<u64>().unwrap_or(0)
}

/// Render a `StatsResponse` snapshot in Prometheus text exposition format (0.0.4).
pub fn render_prometheus(s: &StatsResponse) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(2048);

    let _ = writeln!(out, "# HELP runbare_uptime_seconds Daemon uptime in seconds.");
    let _ = writeln!(out, "# TYPE runbare_uptime_seconds gauge");
    let _ = writeln!(out, "runbare_uptime_seconds {}", s.uptime_secs);

    let _ = writeln!(out, "# HELP runbare_host_memory_total_bytes Total host physical memory in bytes.");
    let _ = writeln!(out, "# TYPE runbare_host_memory_total_bytes gauge");
    let _ = writeln!(out, "runbare_host_memory_total_bytes {}", s.host.total_mem_bytes);

    let _ = writeln!(out, "# HELP runbare_host_memory_used_bytes Used host physical memory in bytes.");
    let _ = writeln!(out, "# TYPE runbare_host_memory_used_bytes gauge");
    let _ = writeln!(out, "runbare_host_memory_used_bytes {}", s.host.used_mem_bytes);

    let _ = writeln!(out, "# HELP runbare_host_load_1m Host 1-minute load average.");
    let _ = writeln!(out, "# TYPE runbare_host_load_1m gauge");
    let _ = writeln!(out, "runbare_host_load_1m {:.2}", s.host.load_avg_1m);

    let _ = writeln!(out, "# HELP runbare_requests_total Total inference requests served.");
    let _ = writeln!(out, "# TYPE runbare_requests_total counter");
    let _ = writeln!(out, "runbare_requests_total {}", s.total_requests);

    let _ = writeln!(out, "# HELP runbare_tokens_total Total generated tokens served.");
    let _ = writeln!(out, "# TYPE runbare_tokens_total counter");
    let _ = writeln!(out, "runbare_tokens_total {}", s.total_tokens);

    let _ = writeln!(out, "# HELP runbare_active_streams Currently active streaming requests.");
    let _ = writeln!(out, "# TYPE runbare_active_streams gauge");
    let _ = writeln!(out, "runbare_active_streams {}", s.active_streams);

    let _ = writeln!(out, "# HELP runbare_aggregate_tokens_per_second Aggregate live decode throughput (tok/s).");
    let _ = writeln!(out, "# TYPE runbare_aggregate_tokens_per_second gauge");
    let _ = writeln!(out, "runbare_aggregate_tokens_per_second {:.2}", s.aggregate_tok_s);

    if !s.vms.is_empty() {
        let _ = writeln!(out, "# HELP runbare_vm_rss_bytes Resident set size of the VM shim process in bytes.");
        let _ = writeln!(out, "# TYPE runbare_vm_rss_bytes gauge");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_rss_bytes{{{labels}}} {}", v.rss_bytes);
        }

        let _ = writeln!(out, "# HELP runbare_vm_cpu_percent CPU usage percentage of the VM shim process.");
        let _ = writeln!(out, "# TYPE runbare_vm_cpu_percent gauge");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_cpu_percent{{{labels}}} {:.2}", v.cpu_percent);
        }

        let _ = writeln!(out, "# HELP runbare_vm_active_streams Active streaming requests on this VM.");
        let _ = writeln!(out, "# TYPE runbare_vm_active_streams gauge");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_active_streams{{{labels}}} {}", v.active_streams);
        }

        let _ = writeln!(out, "# HELP runbare_vm_requests_total Total requests served by this VM.");
        let _ = writeln!(out, "# TYPE runbare_vm_requests_total counter");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_requests_total{{{labels}}} {}", v.total_requests);
        }

        let _ = writeln!(out, "# HELP runbare_vm_tokens_total Total tokens generated by this VM.");
        let _ = writeln!(out, "# TYPE runbare_vm_tokens_total counter");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_tokens_total{{{labels}}} {}", v.total_tokens);
        }

        let _ = writeln!(out, "# HELP runbare_vm_tokens_per_second Live decode throughput for this VM (tok/s).");
        let _ = writeln!(out, "# TYPE runbare_vm_tokens_per_second gauge");
        for v in &s.vms {
            let labels = vm_labels(v);
            let _ = writeln!(out, "runbare_vm_tokens_per_second{{{labels}}} {:.2}", v.current_tok_s);
        }

        let _ = writeln!(out, "# HELP runbare_vm_last_ttft_ms Last observed time-to-first-token in milliseconds.");
        let _ = writeln!(out, "# TYPE runbare_vm_last_ttft_ms gauge");
        for v in &s.vms {
            if let Some(ttft) = v.last_ttft_ms {
                let labels = vm_labels(v);
                let _ = writeln!(out, "runbare_vm_last_ttft_ms{{{labels}}} {:.2}", ttft);
            }
        }

        let _ = writeln!(out, "# HELP runbare_vm_idle_seconds Seconds since last activity on this running VM.");
        let _ = writeln!(out, "# TYPE runbare_vm_idle_seconds gauge");
        for v in &s.vms {
            if let Some(idle) = v.idle_secs {
                let labels = vm_labels(v);
                let _ = writeln!(out, "runbare_vm_idle_seconds{{{labels}}} {}", idle);
            }
        }
    }

    out
}

fn vm_labels(v: &VmStats) -> String {
    let status = match v.vm.status {
        VmStatus::Starting => "starting",
        VmStatus::Running => "running",
        VmStatus::Stopped => "stopped",
        VmStatus::Failed => "failed",
    };
    format!(
        "vm_id=\"{}\",image=\"{}\",status=\"{}\"",
        prom_escape(&v.vm.id),
        prom_escape(&v.vm.image_ref),
        status
    )
}

fn prom_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}
