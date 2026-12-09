use axum::{
    Json,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::Path as FsPath;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use uuid::Uuid;

/// Workload priority mode:
///   Benchmark (exclusive, 1 at a time) > Streaming (interactive) > Batch (background)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkloadMode {
    Idle,
    Batch,
    Streaming,
    Benchmark,
}

impl WorkloadMode {
    pub fn parse_header(headers: &HeaderMap, default_mode: WorkloadMode) -> WorkloadMode {
        let Some(val) = headers.get("x-runbare-mode").and_then(|v| v.to_str().ok()) else {
            return default_mode;
        };
        match val.trim().to_ascii_lowercase().as_str() {
            "benchmark" | "bench" | "exclusive" => WorkloadMode::Benchmark,
            "streaming" | "interactive" | "chat" => WorkloadMode::Streaming,
            "batch" | "background" | "bulk" => WorkloadMode::Batch,
            _ => default_mode,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseRequest {
    #[serde(default = "default_lease_mode")]
    pub mode: WorkloadMode,
    #[serde(default = "default_owner")]
    pub owner: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default = "default_ttl_secs")]
    pub ttl_secs: u64,
    #[serde(default = "default_true")]
    pub unload_batch_vram: bool,
}

fn default_lease_mode() -> WorkloadMode {
    WorkloadMode::Benchmark
}
fn default_owner() -> String {
    "cli".to_string()
}
fn default_ttl_secs() -> u64 {
    600
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseInfo {
    pub lease_id: String,
    pub mode: WorkloadMode,
    pub owner: String,
    pub reason: String,
    pub unload_batch_vram: bool,
    pub ttl_secs: u64,
    pub remaining_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchWorkerHeartbeat {
    pub worker_id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub state: String, // "running" | "yielded" | "unloaded" | "idle"
    #[serde(default)]
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchWorkerView {
    pub worker_id: String,
    pub kind: String,
    pub state: String,
    pub detail: String,
    pub age_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveUserView {
    pub user: String,
    pub streaming_inflight: usize,
    pub batch_inflight: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerEvent {
    pub timestamp: String,
    pub kind: String,
    pub user: String,
    pub mode: WorkloadMode,
    pub wait_ms: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub active_mode: WorkloadMode,
    pub should_yield_batch: bool,
    pub should_unload_batch_vram: bool,
    pub streaming_inflight: usize,
    pub streaming_idle_secs: u64,
    pub batch_inflight: usize,
    pub benchmark_lease: Option<LeaseInfo>,
    pub batch_workers: Vec<BatchWorkerView>,
    #[serde(default)]
    pub active_users: Vec<ActiveUserView>,
    #[serde(default)]
    pub recent_events: Vec<SchedulerEvent>,
}

struct ActiveLease {
    id: String,
    mode: WorkloadMode,
    owner: String,
    reason: String,
    unload_batch_vram: bool,
    ttl: Duration,
    expires_at: Instant,
}

struct WorkerEntry {
    kind: String,
    state: String,
    detail: String,
    last_seen: Instant,
}

#[derive(Debug, Clone)]
pub struct AuthIdentity {
    pub user: String,
    pub is_admin: bool,
    pub allowed_models: Vec<String>,
}

impl AuthIdentity {
    pub fn can_access_model(&self, model: &str) -> bool {
        if self.is_admin || self.allowed_models.is_empty() {
            return true;
        }
        let m = model.trim().to_ascii_lowercase();
        let without_scheme = m.split_once("://").map(|(_, rest)| rest).unwrap_or(&m);
        let m_base = without_scheme.split(':').next().unwrap_or(without_scheme);
        let m_short = m_base.rsplit('/').next().unwrap_or(m_base);
        self.allowed_models.iter().any(|pat| {
            let p = pat.trim().to_ascii_lowercase();
            wildcard_match(&p, &m) || wildcard_match(&p, m_base) || wildcard_match(&p, m_short)
        })
    }
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        if !prefix.contains('*') {
            return text.starts_with(prefix);
        }
    }
    if let Some(suffix) = pattern.strip_prefix('*') {
        if !suffix.contains('*') {
            return text.ends_with(suffix);
        }
    }
    // General wildcard fallback
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return text == pattern;
    }
    let mut rest = text;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            if let Some(after) = rest.strip_prefix(part) {
                rest = after;
            } else {
                return false;
            }
        } else if idx == parts.len() - 1 && !pattern.ends_with('*') {
            return rest.ends_with(part);
        } else if let Some(pos) = rest.find(part) {
            rest = &rest[pos + part.len()..];
        } else {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Default)]
struct UserEntry {
    name: String,
    is_admin: bool,
    allowed_models: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct UserInflight {
    streaming: usize,
    batch: usize,
}

const MAX_SCHEDULER_EVENTS: usize = 50;

struct SchedulerInner {
    started_at: Instant,
    last_streaming_activity: Option<Instant>,
    streaming_inflight: usize,
    batch_inflight: usize,
    benchmark_lease: Option<ActiveLease>,
    workers: HashMap<String, WorkerEntry>,
    user_inflight: HashMap<String, UserInflight>,
    events: VecDeque<SchedulerEvent>,
    /// API key -> UserEntry loaded from optional users.toml
    api_keys: HashMap<String, UserEntry>,
    /// username -> is_admin
    admin_users: HashMap<String, bool>,
}

impl Default for SchedulerInner {
    fn default() -> Self {
        Self {
            started_at: Instant::now(),
            last_streaming_activity: None,
            streaming_inflight: 0,
            batch_inflight: 0,
            benchmark_lease: None,
            workers: HashMap::new(),
            user_inflight: HashMap::new(),
            events: VecDeque::with_capacity(MAX_SCHEDULER_EVENTS),
            api_keys: HashMap::new(),
            admin_users: HashMap::new(),
        }
    }
}

impl SchedulerInner {
    fn push_event(&mut self, kind: &str, user: &str, mode: WorkloadMode, wait_ms: u64, detail: impl Into<String>) {
        if self.events.len() >= MAX_SCHEDULER_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(SchedulerEvent {
            timestamp: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            kind: kind.to_string(),
            user: user.to_string(),
            mode,
            wait_ms,
            detail: detail.into(),
        });
    }
    fn reap_expired(&mut self, now: Instant) {
        if let Some(l) = &self.benchmark_lease {
            if now >= l.expires_at {
                self.benchmark_lease = None;
            }
        }
        self.workers
            .retain(|_, w| now.saturating_duration_since(w.last_seen) < Duration::from_secs(60));
    }

    fn status(&mut self) -> SchedulerStatus {
        let now = Instant::now();
        self.reap_expired(now);

        let lease_info = self.benchmark_lease.as_ref().map(|l| LeaseInfo {
            lease_id: l.id.clone(),
            mode: l.mode,
            owner: l.owner.clone(),
            reason: l.reason.clone(),
            unload_batch_vram: l.unload_batch_vram,
            ttl_secs: l.ttl.as_secs(),
            remaining_secs: l.expires_at.saturating_duration_since(now).as_secs(),
        });

        let active_mode = if lease_info.is_some() {
            WorkloadMode::Benchmark
        } else if self.streaming_inflight > 0 {
            WorkloadMode::Streaming
        } else if self.batch_inflight > 0
            || self.workers.values().any(|w| w.state == "running")
        {
            WorkloadMode::Batch
        } else {
            WorkloadMode::Idle
        };

        let should_yield_batch =
            lease_info.is_some() || self.streaming_inflight > 0;
        let should_unload_batch_vram = lease_info
            .as_ref()
            .is_some_and(|l| l.unload_batch_vram);

        let mut batch_workers: Vec<BatchWorkerView> = self
            .workers
            .iter()
            .map(|(id, w)| BatchWorkerView {
                worker_id: id.clone(),
                kind: w.kind.clone(),
                state: w.state.clone(),
                detail: w.detail.clone(),
                age_secs: now.saturating_duration_since(w.last_seen).as_secs(),
            })
            .collect();
        batch_workers.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));

        let streaming_idle_secs = if self.streaming_inflight > 0 {
            0
        } else {
            let since = self.last_streaming_activity.unwrap_or(self.started_at);
            now.saturating_duration_since(since).as_secs()
        };

        let mut active_users: Vec<ActiveUserView> = self
            .user_inflight
            .iter()
            .filter(|(_, c)| c.streaming > 0 || c.batch > 0)
            .map(|(u, c)| ActiveUserView {
                user: u.clone(),
                streaming_inflight: c.streaming,
                batch_inflight: c.batch,
            })
            .collect();
        active_users.sort_by(|a, b| a.user.cmp(&b.user));

        let recent_events: Vec<SchedulerEvent> = self
            .events
            .iter()
            .rev()
            .take(10)
            .cloned()
            .collect();

        SchedulerStatus {
            active_mode,
            should_yield_batch,
            should_unload_batch_vram,
            streaming_inflight: self.streaming_inflight,
            streaming_idle_secs,
            batch_inflight: self.batch_inflight,
            benchmark_lease: lease_info,
            batch_workers,
            active_users,
            recent_events,
        }
    }
}

#[derive(Clone)]
pub struct Scheduler {
    inner: Arc<Mutex<SchedulerInner>>,
    notify: Arc<Notify>,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SchedulerInner::default())),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Load optional user API-key mappings from a simple `users.toml` file:
    /// ```toml
    /// [users]
    /// travis:admin = "sk-rb-..." | *
    /// ivan:admin   = "sk-rb-..." | *
    /// nick         = "sk-rb-..." | qwen4-*, flux-*
    /// ```
    pub fn with_users_file(path: Option<&FsPath>) -> Self {
        let sched = Self::new();
        let Some(p) = path else {
            return sched;
        };
        let Ok(raw) = std::fs::read_to_string(p) else {
            return sched;
        };
        sched.load_users_str(&raw);
        sched
    }

    pub fn load_users_str(&self, raw: &str) {
        let mut g = self.inner.lock().unwrap();
        for line in raw.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            let Some((lhs, rhs)) = line.split_once('=') else {
                continue;
            };
            let lhs = lhs.trim().trim_matches('"');
            let (key_part, models_part) = match rhs.split_once('|') {
                Some((k, m)) => (k.trim(), Some(m.trim())),
                None => (rhs.trim(), None),
            };
            let key = key_part.trim_matches('"').trim_matches('\'');
            if lhs.is_empty() || key.is_empty() {
                continue;
            }
            let (name, is_admin) = match lhs.split_once(':') {
                Some((n, role)) => (n.trim(), role.trim().eq_ignore_ascii_case("admin")),
                None => (lhs, false),
            };
            let allowed_models: Vec<String> = match models_part {
                Some(m) if !m.is_empty() => m
                    .split(',')
                    .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
                    .filter(|s| !s.is_empty())
                    .collect(),
                _ => vec!["*".to_string()],
            };
            g.api_keys.insert(
                key.to_string(),
                UserEntry {
                    name: name.to_string(),
                    is_admin,
                    allowed_models,
                },
            );
            g.admin_users.insert(name.to_string(), is_admin);
        }
    }

    pub fn auth_enabled(&self) -> bool {
        !self.inner.lock().unwrap().api_keys.is_empty()
    }

    fn extract_api_key(headers: &HeaderMap) -> Option<&str> {
        if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
            let trimmed = auth.trim();
            let token = trimmed
                .strip_prefix("Bearer ")
                .or_else(|| trimmed.strip_prefix("bearer "))
                .unwrap_or(trimmed);
            if !token.is_empty() {
                return Some(token);
            }
        }
        if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
            let token = xkey.trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
        None
    }

    /// Authenticate an HTTP request.
    /// - If `users.toml` has keys configured, a matching `Authorization: Bearer <key>`
    ///   or `x-api-key: <key>` is required (otherwise returns `Err`).
    /// - If no keys are configured, allows the request using `X-Runbare-User` or `"anonymous"`.
    pub fn authenticate(&self, headers: &HeaderMap) -> Result<AuthIdentity, String> {
        let g = self.inner.lock().unwrap();
        if g.api_keys.is_empty() {
            let user = headers
                .get("x-runbare-user")
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or("anonymous")
                .to_string();
            return Ok(AuthIdentity {
                user,
                is_admin: false,
                allowed_models: vec!["*".to_string()],
            });
        }
        let Some(token) = Self::extract_api_key(headers) else {
            return Err("missing API key (provide Authorization: Bearer <key> or x-api-key)".into());
        };
        let Some(entry) = g.api_keys.get(token) else {
            return Err("invalid API key".into());
        };
        Ok(AuthIdentity {
            user: entry.name.clone(),
            is_admin: entry.is_admin,
            allowed_models: entry.allowed_models.clone(),
        })
    }

    /// Resolve `(username, is_admin)` from `Authorization: Bearer <key>`, `x-api-key`, or `X-Runbare-User`.
    pub fn resolve_user(&self, headers: &HeaderMap) -> (String, bool) {
        let g = self.inner.lock().unwrap();
        if let Some(token) = Self::extract_api_key(headers)
            && let Some(entry) = g.api_keys.get(token)
        {
            return (entry.name.clone(), entry.is_admin);
        }
        if let Some(hdr) = headers.get("x-runbare-user").and_then(|v| v.to_str().ok()) {
            let name = hdr.trim();
            if !name.is_empty() {
                let is_admin = g.admin_users.get(name).copied().unwrap_or(false);
                return (name.to_string(), is_admin);
            }
        }
        ("anonymous".to_string(), false)
    }

    pub fn status(&self) -> SchedulerStatus {
        self.inner.lock().unwrap().status()
    }

    pub fn acquire_benchmark_lease(&self, req: LeaseRequest) -> Result<LeaseInfo, LeaseInfo> {
        let mut g = self.inner.lock().unwrap();
        let now = Instant::now();
        g.reap_expired(now);
        if let Some(existing) = &g.benchmark_lease {
            return Err(LeaseInfo {
                lease_id: existing.id.clone(),
                mode: existing.mode,
                owner: existing.owner.clone(),
                reason: existing.reason.clone(),
                unload_batch_vram: existing.unload_batch_vram,
                ttl_secs: existing.ttl.as_secs(),
                remaining_secs: existing.expires_at.saturating_duration_since(now).as_secs(),
            });
        }
        let ttl_secs = req.ttl_secs.clamp(5, 86_400);
        let ttl = Duration::from_secs(ttl_secs);
        let id = Uuid::new_v4().to_string();
        let lease = ActiveLease {
            id: id.clone(),
            mode: WorkloadMode::Benchmark,
            owner: req.owner.clone(),
            reason: req.reason.clone(),
            unload_batch_vram: req.unload_batch_vram,
            ttl,
            expires_at: now + ttl,
        };
        let info = LeaseInfo {
            lease_id: id,
            mode: lease.mode,
            owner: lease.owner.clone(),
            reason: lease.reason.clone(),
            unload_batch_vram: lease.unload_batch_vram,
            ttl_secs,
            remaining_secs: ttl_secs,
        };
        g.push_event(
            "lease_acquired",
            &lease.owner,
            WorkloadMode::Benchmark,
            0,
            format!("{} (ttl={}s)", lease.reason, ttl_secs),
        );
        g.benchmark_lease = Some(lease);
        drop(g);
        self.notify.notify_waiters();
        Ok(info)
    }

    pub fn release_lease(&self, lease_id: &str) -> bool {
        matches!(self.release_lease_checked(lease_id, None, true), Ok(true))
    }

    /// Owner-checked lease release. If `requester` is provided and `!force`,
    /// returns `Err(msg)` when the active lease belongs to a different owner.
    pub fn release_lease_checked(
        &self,
        lease_id: &str,
        requester: Option<&str>,
        force: bool,
    ) -> Result<bool, String> {
        let mut g = self.inner.lock().unwrap();
        g.reap_expired(Instant::now());
        let matched = g
            .benchmark_lease
            .as_ref()
            .is_some_and(|l| l.id == lease_id || lease_id == "current");
        if !matched {
            return Ok(false);
        }
        let owner = g.benchmark_lease.as_ref().unwrap().owner.clone();
        if let Some(req) = requester
            && !req.is_empty()
            && !force
            && req != owner
            && !g.admin_users.get(req).copied().unwrap_or(false)
        {
            g.push_event(
                "lease_release_denied",
                req,
                WorkloadMode::Benchmark,
                0,
                format!("owned by {owner}"),
            );
            return Err(format!(
                "lease is owned by '{owner}'; pass --force or ask '{owner}' to release it"
            ));
        }
        let reason = g.benchmark_lease.as_ref().unwrap().reason.clone();
        g.benchmark_lease = None;
        g.push_event(
            "lease_released",
            requester.unwrap_or(&owner),
            WorkloadMode::Benchmark,
            0,
            if force && requester.is_some_and(|r| r != owner) {
                format!("force-released '{owner}' lease ({reason})")
            } else {
                reason
            },
        );
        drop(g);
        self.notify.notify_waiters();
        Ok(true)
    }

    pub fn record_heartbeat(&self, hb: BatchWorkerHeartbeat) -> SchedulerStatus {
        let mut g = self.inner.lock().unwrap();
        g.workers.insert(
            hb.worker_id,
            WorkerEntry {
                kind: if hb.kind.is_empty() {
                    "batch".to_string()
                } else {
                    hb.kind
                },
                state: if hb.state.is_empty() {
                    "running".to_string()
                } else {
                    hb.state
                },
                detail: hb.detail,
                last_seen: Instant::now(),
            },
        );
        g.status()
    }

    /// Acquire an execution permit for an inference request.
    /// - Benchmark mode (with matching `lease_id`): runs immediately.
    /// - Streaming mode: waits if a benchmark lease is held by someone else.
    /// - Batch mode: waits if a benchmark lease OR any streaming request is active.
    pub async fn acquire_request_permit(
        &self,
        mode: WorkloadMode,
        lease_id: Option<&str>,
        wait_timeout: Duration,
    ) -> Result<SchedulerPermit, String> {
        self.acquire_request_permit_for_user("anonymous", mode, lease_id, wait_timeout)
            .await
    }

    pub async fn acquire_request_permit_for_user(
        &self,
        user: &str,
        mode: WorkloadMode,
        lease_id: Option<&str>,
        wait_timeout: Duration,
    ) -> Result<SchedulerPermit, String> {
        let started = Instant::now();
        let deadline = started + wait_timeout;
        let user_owned = if user.trim().is_empty() {
            "anonymous".to_string()
        } else {
            user.trim().to_string()
        };
        loop {
            let notified = self.notify.notified();
            {
                let mut g = self.inner.lock().unwrap();
                g.reap_expired(Instant::now());
                let active_bench = g.benchmark_lease.as_ref().map(|l| l.id.as_str());
                let lease_matches = active_bench.is_some() && active_bench == lease_id;

                let allowed = match mode {
                    WorkloadMode::Benchmark => active_bench.is_none() || lease_matches,
                    WorkloadMode::Streaming | WorkloadMode::Idle => {
                        active_bench.is_none() || lease_matches
                    }
                    WorkloadMode::Batch => {
                        (active_bench.is_none() || lease_matches) && g.streaming_inflight == 0
                    }
                };

                if allowed {
                    let wait_ms = started.elapsed().as_millis() as u64;
                    match mode {
                        WorkloadMode::Batch => {
                            g.batch_inflight += 1;
                            g.user_inflight.entry(user_owned.clone()).or_default().batch += 1;
                        }
                        WorkloadMode::Streaming | WorkloadMode::Idle | WorkloadMode::Benchmark => {
                            g.streaming_inflight += 1;
                            if mode == WorkloadMode::Streaming {
                                g.last_streaming_activity = Some(Instant::now());
                            }
                            g.user_inflight
                                .entry(user_owned.clone())
                                .or_default()
                                .streaming += 1;
                        }
                    }
                    if wait_ms >= 50 {
                        g.push_event(
                            "request_waited",
                            &user_owned,
                            mode,
                            wait_ms,
                            format!("waited {wait_ms}ms before GPU slot opened"),
                        );
                    }
                    return Ok(SchedulerPermit {
                        scheduler: self.clone(),
                        user: user_owned,
                        is_batch: mode == WorkloadMode::Batch,
                        wait_ms,
                    });
                }
            }

            let now = Instant::now();
            if now >= deadline {
                let owner_msg = {
                    let g = self.inner.lock().unwrap();
                    if let Some(l) = &g.benchmark_lease {
                        format!(
                            "GPU is reserved in exclusive mode by '{}' ({}, {}s remaining)",
                            l.owner,
                            l.reason,
                            l.expires_at.saturating_duration_since(now).as_secs()
                        )
                    } else {
                        "GPU is currently busy with higher-priority streaming requests".to_string()
                    }
                };
                return Err(owner_msg);
            }
            let rem = deadline.saturating_duration_since(now).min(Duration::from_millis(500));
            let _ = tokio::time::timeout(rem, notified).await;
        }
    }
}

pub struct SchedulerPermit {
    scheduler: Scheduler,
    user: String,
    is_batch: bool,
    wait_ms: u64,
}

impl SchedulerPermit {
    pub fn wait_ms(&self) -> u64 {
        self.wait_ms
    }
}

impl Drop for SchedulerPermit {
    fn drop(&mut self) {
        let mut g = self.scheduler.inner.lock().unwrap();
        if self.is_batch {
            g.batch_inflight = g.batch_inflight.saturating_sub(1);
            if let Some(e) = g.user_inflight.get_mut(&self.user) {
                e.batch = e.batch.saturating_sub(1);
            }
        } else {
            g.streaming_inflight = g.streaming_inflight.saturating_sub(1);
            g.last_streaming_activity = Some(Instant::now());
            if let Some(e) = g.user_inflight.get_mut(&self.user) {
                e.streaming = e.streaming.saturating_sub(1);
            }
        }
        g.user_inflight.retain(|_, c| c.streaming > 0 || c.batch > 0);
        drop(g);
        self.scheduler.notify.notify_waiters();
    }
}

// ---- Reusable Axum Handlers (mounted on both UDS control API and HTTP proxy) ----

pub async fn get_status(State(sched): State<Scheduler>) -> impl IntoResponse {
    (StatusCode::OK, Json(sched.status()))
}

pub async fn post_lease(
    State(sched): State<Scheduler>,
    Json(req): Json<LeaseRequest>,
) -> impl IntoResponse {
    match sched.acquire_benchmark_lease(req) {
        Ok(info) => (StatusCode::OK, Json(serde_json::to_value(info).unwrap())),
        Err(existing) => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "error": "exclusive benchmark lease already held",
                "active_lease": existing,
            })),
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct ReleaseQuery {
    pub owner: Option<String>,
    #[serde(default)]
    pub force: bool,
}

pub async fn delete_lease(
    State(sched): State<Scheduler>,
    Path(id): Path<String>,
    Query(q): Query<ReleaseQuery>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let (hdr_user, is_admin) = sched.resolve_user(&headers);
    let requester = q
        .owner
        .as_deref()
        .filter(|s| !s.is_empty())
        .or_else(|| (hdr_user != "anonymous").then_some(hdr_user.as_str()));
    match sched.release_lease_checked(&id, requester, q.force || is_admin) {
        Ok(true) => (
            StatusCode::OK,
            Json(serde_json::json!({ "released": true, "lease_id": id })),
        ),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "released": false, "error": "lease not found" })),
        ),
        Err(msg) => (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "released": false, "error": msg })),
        ),
    }
}

pub async fn post_heartbeat(
    State(sched): State<Scheduler>,
    Json(hb): Json<BatchWorkerHeartbeat>,
) -> impl IntoResponse {
    (StatusCode::OK, Json(sched.record_heartbeat(hb)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn benchmark_lease_is_exclusive_and_preempts_batch() {
        let s = Scheduler::new();
        assert_eq!(s.status().active_mode, WorkloadMode::Idle);

        // Acquire benchmark lease
        let l1 = s
            .acquire_benchmark_lease(LeaseRequest {
                mode: WorkloadMode::Benchmark,
                owner: "kbench".into(),
                reason: "gb10 roofline".into(),
                ttl_secs: 60,
                unload_batch_vram: true,
            })
            .expect("first benchmark lease should succeed");

        // Second benchmark lease must fail (strictly 1 at a time)
        let dup = s.acquire_benchmark_lease(LeaseRequest {
            mode: WorkloadMode::Benchmark,
            owner: "other".into(),
            reason: "conflict".into(),
            ttl_secs: 60,
            unload_batch_vram: true,
        });
        assert!(dup.is_err());

        let st = s.status();
        assert_eq!(st.active_mode, WorkloadMode::Benchmark);
        assert!(st.should_yield_batch);
        assert!(st.should_unload_batch_vram);

        // Streaming without lease times out while benchmark lease is held
        let blocked = s
            .acquire_request_permit(WorkloadMode::Streaming, None, Duration::from_millis(40))
            .await;
        assert!(blocked.is_err());

        // Request WITH matching lease succeeds immediately
        let ok_with_lease = s
            .acquire_request_permit(
                WorkloadMode::Benchmark,
                Some(&l1.lease_id),
                Duration::from_millis(40),
            )
            .await;
        assert!(ok_with_lease.is_ok());
        drop(ok_with_lease);

        // Release lease -> back to Idle
        assert!(s.release_lease(&l1.lease_id));
        assert_eq!(s.status().active_mode, WorkloadMode::Idle);
    }

    #[tokio::test]
    async fn streaming_preempts_batch_without_unloading_vram() {
        let s = Scheduler::new();
        let p = s
            .acquire_request_permit(WorkloadMode::Streaming, None, Duration::from_millis(50))
            .await
            .expect("streaming permit");
        let st = s.status();
        assert_eq!(st.active_mode, WorkloadMode::Streaming);
        assert!(st.should_yield_batch);
        assert!(!st.should_unload_batch_vram);

        // Batch request must wait while streaming is active
        let batch_blocked = s
            .acquire_request_permit(WorkloadMode::Batch, None, Duration::from_millis(40))
            .await;
        assert!(batch_blocked.is_err());

        // Dropping streaming permit unblocks batch
        drop(p);
        let batch_ok = s
            .acquire_request_permit(WorkloadMode::Batch, None, Duration::from_millis(50))
            .await;
        assert!(batch_ok.is_ok());
        assert_eq!(s.status().active_mode, WorkloadMode::Batch);
    }

    #[tokio::test]
    async fn streaming_idle_secs_resets_during_active_stream() {
        let s = Scheduler::new();
        let p = s
            .acquire_request_permit_for_user("ivan", WorkloadMode::Streaming, None, Duration::from_millis(50))
            .await
            .expect("streaming permit");
        let st = s.status();
        assert_eq!(st.streaming_idle_secs, 0);
        assert_eq!(st.active_users.len(), 1);
        assert_eq!(st.active_users[0].user, "ivan");
        assert_eq!(st.active_users[0].streaming_inflight, 1);
        drop(p);
        assert!(s.status().streaming_idle_secs <= 1);
        assert!(s.status().active_users.is_empty());
    }

    #[tokio::test]
    async fn owner_checked_lease_release_blocks_non_owner_without_force() {
        let s = Scheduler::new();
        let l = s
            .acquire_benchmark_lease(LeaseRequest {
                mode: WorkloadMode::Benchmark,
                owner: "ivan".into(),
                reason: "lora-train".into(),
                ttl_secs: 60,
                unload_batch_vram: true,
            })
            .expect("lease acquired");

        // Different user without --force is rejected
        let denied = s.release_lease_checked(&l.lease_id, Some("eliot"), false);
        assert!(denied.is_err());

        // Force release succeeds
        let forced = s.release_lease_checked(&l.lease_id, Some("travis"), true);
        assert_eq!(forced, Ok(true));
        assert!(s.status().recent_events.iter().any(|e| e.kind == "lease_released"));
    }

    #[test]
    fn api_key_auth_and_model_acls_work() {
        let s = Scheduler::new();
        assert!(!s.auth_enabled());
        // No users.toml -> anonymous allowed
        assert!(s.authenticate(&HeaderMap::new()).is_ok());

        s.load_users_str(
            r#"
            [users]
            ivan:admin = "sk-rb-ivan" | *
            nick = "sk-rb-nick" | qwen4-*, nemotron-*
            "#,
        );
        assert!(s.auth_enabled());

        // Missing or wrong key -> rejected
        assert!(s.authenticate(&HeaderMap::new()).is_err());
        let mut bad = HeaderMap::new();
        bad.insert("authorization", "Bearer sk-wrong".parse().unwrap());
        assert!(s.authenticate(&bad).is_err());

        // Valid Bearer key for nick with scoped model ACL
        let mut h_nick = HeaderMap::new();
        h_nick.insert("authorization", "Bearer sk-rb-nick".parse().unwrap());
        let id_nick = s.authenticate(&h_nick).expect("nick auth");
        assert_eq!(id_nick.user, "nick");
        assert!(!id_nick.is_admin);
        assert!(id_nick.can_access_model("hf://tlpinney/qwen4-35b-a3b:latest"));
        assert!(id_nick.can_access_model("qwen4-35b-a3b"));
        assert!(!id_nick.can_access_model("flux-dev:latest"));

        // Valid x-api-key (Anthropic) for admin ivan
        let mut h_ivan = HeaderMap::new();
        h_ivan.insert("x-api-key", "sk-rb-ivan".parse().unwrap());
        let id_ivan = s.authenticate(&h_ivan).expect("ivan auth");
        assert_eq!(id_ivan.user, "ivan");
        assert!(id_ivan.is_admin);
        assert!(id_ivan.can_access_model("anything:latest"));
    }
}
