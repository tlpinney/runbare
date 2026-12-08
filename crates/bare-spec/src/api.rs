use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub platform: crate::Platform,
    pub data_dir: PathBuf,
    pub openai_listen: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_loaded_models: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PullRequest {
    pub reference: String,
    #[serde(default)]
    pub platform: Option<String>,
    /// Optional local kernel binary to attach when pulling a raw GGUF from HF.
    #[serde(default)]
    pub kernel_path: Option<PathBuf>,
    /// Optional model architecture override (e.g. "qwen3", "llama2").
    #[serde(default)]
    pub model_arch: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PushRequest {
    /// One or more local image references (e.g. one per architecture) to publish.
    pub sources: Vec<String>,
    /// Destination reference: `hf://org/repo[@rev]` or `oci://registry/repo:tag`.
    pub destination: String,
    /// When true, fetch any existing multi-arch index at the destination and merge
    /// pushed platforms into it instead of overwriting other architectures.
    #[serde(default)]
    pub merge: bool,
    /// Optional Markdown model card content to commit as `README.md` on Hugging Face.
    /// If omitted on HF push, a default model card is generated automatically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readme: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PushResponse {
    pub destination: String,
    pub digest: String,
    pub manifests_pushed: usize,
    pub blobs_uploaded: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportRequest {
    pub reference: String,
    pub kernel_path: Option<PathBuf>,
    pub weights_path: PathBuf,
    #[serde(default)]
    pub speculator_path: Option<PathBuf>,
    #[serde(default)]
    pub ple_path: Option<PathBuf>,
    #[serde(default)]
    pub tokenizer_path: Option<PathBuf>,
    #[serde(default)]
    pub config: crate::VmConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageRecord {
    pub reference: String,
    pub manifest_digest: String,
    pub platform: crate::Platform,
    pub model_arch: String,
    pub quant: String,
    pub total_size: u64,
    pub has_kernel: bool,
    pub has_speculator: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunRequest {
    pub reference: String,
    #[serde(default)]
    pub name: Option<String>,
    /// Override shim binary path (e.g. `~/.local/bin/bare-shim-hvf` or `~/.local/bin/bare-shim-kvm`).
    #[serde(default)]
    pub shim_path: Option<PathBuf>,
    /// Explicit port to bind for the shim's OpenAI server (0 = auto-assign).
    #[serde(default)]
    pub port: Option<u16>,
    /// Optional overrides for VM config.
    #[serde(default)]
    pub ctx_len: Option<u32>,
    #[serde(default)]
    pub use_q4: Option<bool>,
    #[serde(default)]
    pub use_eagle: Option<bool>,
    #[serde(default)]
    pub kv_q8: Option<bool>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum VmStatus {
    Starting,
    Running,
    Stopped,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VmInstance {
    pub id: String,
    pub name: Option<String>,
    pub image_ref: String,
    pub platform: crate::Platform,
    pub status: VmStatus,
    pub pid: Option<u32>,
    pub endpoint: String,
    pub shim_path: PathBuf,
    pub bundle_dir: PathBuf,
    pub log_path: PathBuf,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogsResponse {
    pub id: String,
    pub logs: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HostStats {
    pub total_mem_bytes: u64,
    pub used_mem_bytes: u64,
    pub cpu_count: usize,
    pub load_avg_1m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VmStats {
    pub vm: VmInstance,
    pub uptime_secs: u64,
    pub rss_bytes: u64,
    pub cpu_percent: f32,
    pub active_streams: u32,
    pub total_requests: u64,
    pub total_tokens: u64,
    pub last_ttft_ms: Option<f64>,
    pub current_tok_s: f64,
    pub last_tok_s: Option<f64>,
    #[serde(default)]
    pub idle_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatsResponse {
    pub version: String,
    pub platform: crate::Platform,
    pub openai_listen: Option<String>,
    pub uptime_secs: u64,
    #[serde(default)]
    pub idle_timeout_secs: Option<u64>,
    pub host: HostStats,
    pub total_requests: u64,
    pub active_streams: u32,
    pub total_tokens: u64,
    pub aggregate_tok_s: f64,
    /// Recent aggregate tok/s samples (newest last) for sparkline rendering.
    pub tok_s_history: Vec<u64>,
    pub vms: Vec<VmStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum PullEvent {
    Status {
        message: String,
    },
    Layer {
        label: String,
        digest: String,
        downloaded: u64,
        total: u64,
        cached: bool,
        done: bool,
    },
    Complete {
        image: ImageRecord,
    },
    Error {
        error: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ErrorResponse {
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestTrace {
    pub id: u64,
    pub timestamp: DateTime<Utc>,
    pub model: String,
    pub vm_id: String,
    pub status: u16,
    pub cold_boot_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenize_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<f64>,
    pub total_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    pub completion_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub majflt: Option<u64>,
}
