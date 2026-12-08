use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Bundle specification written to `~/.bared/run/<vm-id>/spec.json` and passed
/// to `bare-shim-hvf` (macOS) or `bare-shim-kvm` (Linux).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShimBundleSpec {
    pub id: String,
    pub image_ref: String,
    pub config: crate::VmConfig,
    /// Path to raw bare-metal kernel binary (e.g. `qwen3.bin`, `llm.bin`).
    pub kernel_path: Option<PathBuf>,
    /// Path to model weights (GGUF or pre-packed Q4M3/Q8M3 cache).
    pub weights_path: PathBuf,
    /// Optional path to EAGLE-3 draft speculator cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculator_path: Option<PathBuf>,
    /// Optional path to NVMe-streamed PLE sidecar table (e.g. Qwen4 `ngram_embedding.safetensors`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_path: Option<PathBuf>,
    /// Optional path to standalone tokenizer file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_path: Option<PathBuf>,
    /// Local host port where the shim serves OpenAI `/v1/chat/completions`.
    pub listen_host: String,
    pub listen_port: u16,
    /// Optional Unix socket path for shim control / HTTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unix_socket: Option<PathBuf>,
}
