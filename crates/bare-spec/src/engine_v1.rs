use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Standard `oei-exec-v1` exit codes (see `runbare-oei/docs/oei-spec-v1.md` §3.5).
pub mod exit_codes {
    pub const OK: i32 = 0;
    pub const RUNTIME_ERROR: i32 = 1;
    pub const INVALID_SPEC: i32 = 2;
    pub const HARDWARE_MISMATCH: i32 = 3;
    pub const INSUFFICIENT_MEMORY: i32 = 4;
    pub const CORRUPT_ASSET: i32 = 5;
}

pub const SPEC_VERSION_V1: &str = "1.0";
pub const ABI_EXEC_V1: &str = "oei-exec-v1";

/// Transport configuration for an `oei-exec-v1` engine process.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineTransport {
    /// Transport profile: `"http-uds"` (default) or `"jsonl-stdio"`.
    #[serde(default = "default_transport_kind")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unix_socket: Option<PathBuf>,
    #[serde(default = "default_listen_host")]
    pub listen_host: String,
    #[serde(default)]
    pub listen_port: u16,
}

fn default_transport_kind() -> String {
    "http-uds".to_string()
}

fn default_listen_host() -> String {
    "127.0.0.1".to_string()
}

/// Content-addressed local file paths handed to the engine.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineFiles {
    /// Ordered list of weight files (or a single model directory for safetensors bundles).
    pub weights: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculator: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sidecars: BTreeMap<String, PathBuf>,
}

/// Resource ceilings and runtime parameters from the supervisor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineRuntime {
    #[serde(default = "default_ctx_len")]
    pub ctx_len: u32,
    #[serde(default = "default_max_batch")]
    pub max_batch: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_device_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

fn default_ctx_len() -> u32 {
    8192
}

fn default_max_batch() -> u32 {
    1
}

/// OEI v1 runtime bundle written to `spec.json` and passed via `--spec <path>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineSpecV1 {
    pub spec_version: String,
    pub instance_id: String,
    pub image_ref: String,
    pub transport: EngineTransport,
    pub files: EngineFiles,
    pub runtime: EngineRuntime,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_args: Vec<String>,
}

/// One-line JSON ready event emitted to `stdout` when the engine finishes booting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ReadyEvent {
    pub event: String,
    pub abi: String,
    pub boot_ms: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub ctx_len: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
}

/// Standard `GET /healthz` response body.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EngineHealthResponse {
    pub ready: bool,
    pub busy: bool,
    pub active_requests: u32,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
}
