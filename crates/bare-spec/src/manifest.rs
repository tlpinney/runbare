use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub mod media_types {
    pub const OCI_IMAGE_INDEX: &str = "application/vnd.oci.image.index.v1+json";
    pub const OCI_IMAGE_MANIFEST: &str = "application/vnd.oci.image.manifest.v1+json";

    // Open Engine Interface (OEI v1) vendor-neutral media types
    pub const OEI_CONFIG: &str = "application/vnd.oei.config.v1+json";
    pub const OEI_ENGINE_BIN: &str = "application/vnd.oei.engine.v1+bin";
    pub const OEI_KERNEL_RAW: &str = "application/vnd.oei.kernel.v1+raw";
    pub const OEI_WEIGHTS_GGUF: &str = "application/vnd.oei.weights.gguf.v1";
    pub const OEI_WEIGHTS_SAFETENSORS: &str = "application/vnd.oei.weights.safetensors.v1";
    pub const OEI_WEIGHTS_PACKED: &str = "application/vnd.oei.weights.packed.v1+raw";
    pub const OEI_TOKENIZER: &str = "application/vnd.oei.tokenizer.v1+raw";
    pub const OEI_SPECULATOR: &str = "application/vnd.oei.speculator.v1+raw";
    pub const OEI_HARNESS: &str = "application/vnd.oei.harness.v1+json";
    pub const OEI_SIDECAR: &str = "application/vnd.oei.sidecar.v1+raw";

    // Legacy runbare media types (retained for backward compatibility)
    pub const RUNBARE_CONFIG: &str = "application/vnd.runbare.config.v1+json";
    pub const RUNBARE_KERNEL_RAW: &str = "application/vnd.runbare.kernel.v1+raw";
    pub const RUNBARE_WEIGHTS_GGUF: &str = "application/vnd.runbare.weights.gguf.v1";
    pub const RUNBARE_WEIGHTS_Q4M3: &str = "application/vnd.runbare.weights.q4m3.v1+raw";
    pub const RUNBARE_WEIGHTS_Q8M3: &str = "application/vnd.runbare.weights.q8m3.v1+raw";
    pub const RUNBARE_WEIGHTS_RAW: &str = "application/vnd.runbare.weights.raw.v1";
    pub const RUNBARE_EAGLE3_Q4M3: &str = "application/vnd.runbare.eagle3.q4m3.v1+raw";
    pub const RUNBARE_PLE_SAFETENSORS: &str = "application/vnd.runbare.ple.safetensors.v1+raw";
    pub const RUNBARE_TOKENIZER: &str = "application/vnd.runbare.tokenizer.v1+raw";
}

pub mod annotations {
    // OEI v1 vendor-neutral annotations
    pub const OEI_ROLE: &str = "org.openengine.role";
    pub const OEI_ABI: &str = "org.openengine.abi";
    pub const OEI_WEIGHTS_FORMAT: &str = "org.openengine.weights.format";
    pub const OEI_WEIGHTS_SHARD: &str = "org.openengine.weights.shard";

    // Legacy runbare annotations
    pub const ROLE: &str = "dev.runbare.role";
    pub const ARCH: &str = "dev.runbare.arch";
    pub const HYPERVISOR: &str = "dev.runbare.hypervisor";
    pub const ABI: &str = "dev.runbare.abi";
    pub const FILENAME: &str = "org.opencontainers.image.title";
}

pub mod roles {
    pub const ENGINE: &str = "engine";
    pub const KERNEL: &str = "kernel";
    pub const WEIGHTS: &str = "weights";
    pub const SPECULATOR: &str = "speculator";
    pub const PLE: &str = "ple";
    pub const TOKENIZER: &str = "tokenizer";
    pub const HARNESS: &str = "harness";
    pub const SIDECAR: &str = "sidecar";
}

/// Content-addressable OCI descriptor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Descriptor {
    pub media_type: String,
    pub digest: String,
    pub size: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<crate::Platform>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
}

impl Descriptor {
    pub fn role(&self) -> Option<&str> {
        self.annotations
            .get(annotations::OEI_ROLE)
            .or_else(|| self.annotations.get(annotations::ROLE))
            .map(|s| s.as_str())
    }

    pub fn filename(&self) -> Option<&str> {
        self.annotations
            .get(annotations::FILENAME)
            .map(|s| s.as_str())
    }
}

/// Multi-architecture OCI Image Index pointing to per-platform manifests
/// (e.g. `darwin/arm64` HVF+Metal vs `linux/amd64` KVM).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageIndex {
    pub schema_version: u32,
    pub media_type: String,
    pub manifests: Vec<Descriptor>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
}

impl ImageIndex {
    pub fn select_for_platform(&self, target: &crate::Platform) -> Option<&Descriptor> {
        // Exact match including variant first
        if let Some(d) = self.manifests.iter().find(|m| {
            m.platform
                .as_ref()
                .is_some_and(|p| p.matches_exact(target))
        }) {
            return Some(d);
        }
        // Fallback to matching os + architecture
        self.manifests
            .iter()
            .find(|m| m.platform.as_ref().is_some_and(|p| p.matches_base(target)))
    }
}

/// Single-platform OCI-compatible bare-metal VM image manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageManifest {
    pub schema_version: u32,
    pub media_type: String,
    pub config: Descriptor,
    pub layers: Vec<Descriptor>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub annotations: BTreeMap<String, String>,
}

impl ImageManifest {
    pub fn layer_by_role(&self, role: &str) -> Option<&Descriptor> {
        self.layers.iter().find(|l| l.role() == Some(role))
    }

    pub fn total_size(&self) -> u64 {
        self.config.size + self.layers.iter().map(|l| l.size).sum::<u64>()
    }
}

/// VM runtime configuration blob (`application/vnd.runbare.config.v1+json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VmConfig {
    pub platform: crate::Platform,
    /// Model architecture family (e.g. "qwen3", "llama2").
    pub model_arch: String,
    /// Weight quantization/layout (e.g. "q4m3", "q8m3", "q8_0", "fp32").
    pub quant: String,
    /// Context window length.
    #[serde(default = "default_ctx_len")]
    pub ctx_len: u32,
    /// Enable 8-bit KV cache quantization.
    #[serde(default)]
    pub kv_q8: bool,
    /// Enable EAGLE-3 speculative decoding if a speculator layer is present.
    #[serde(default)]
    pub use_eagle: bool,
    /// Enable prompt/n-gram speculative decoding.
    #[serde(default)]
    pub use_spec: bool,
    /// Hypercall ABI version expected by the bare-metal kernel (e.g. "hvc-v1", "kvm-v1").
    #[serde(default = "default_hypercall_abi")]
    pub hypercall_abi: String,
    /// Guest RAM size in bytes (default 1 GiB).
    #[serde(default = "default_ram_bytes")]
    pub ram_bytes: u64,
    /// Number of vCPUs.
    #[serde(default = "default_vcpus")]
    pub vcpus: u32,
    /// Default sampling temperature.
    #[serde(default)]
    pub default_temp: f32,
    /// Optional model alias exposed by the OpenAI API.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_alias: Option<String>,
    /// Optional default system prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

fn default_ctx_len() -> u32 {
    16384
}
fn default_hypercall_abi() -> String {
    if cfg!(target_os = "macos") {
        "hvc-v1".to_string()
    } else {
        "kvm-v1".to_string()
    }
}
fn default_ram_bytes() -> u64 {
    1024 * 1024 * 1024
}
fn default_vcpus() -> u32 {
    4
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            platform: crate::Platform::current(),
            model_arch: "qwen3".to_string(),
            quant: "q8m3".to_string(),
            ctx_len: default_ctx_len(),
            kv_q8: true,
            use_eagle: false,
            use_spec: true,
            hypercall_abi: default_hypercall_abi(),
            ram_bytes: default_ram_bytes(),
            vcpus: default_vcpus(),
            default_temp: 0.0,
            model_alias: None,
            system_prompt: None,
        }
    }
}
