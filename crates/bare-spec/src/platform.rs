use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("invalid platform string '{0}' (expected os/arch or os/arch/variant)")]
    Invalid(String),
}

/// Target platform for a bare-metal VM image.
///
/// Examples:
/// - `darwin/arm64/hvf-metal` (Apple Silicon `Hypervisor.framework` + Metal)
/// - `linux/amd64/kvm` (x86-64 Linux KVM)
/// - `linux/arm64/kvm` (ARM64 Linux KVM)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct Platform {
    pub os: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
}

impl Platform {
    pub fn current() -> Self {
        let os = match std::env::consts::OS {
            "macos" => "darwin",
            other => other,
        }
        .to_string();

        let architecture = match std::env::consts::ARCH {
            "x86_64" => "amd64",
            "aarch64" => "arm64",
            other => other,
        }
        .to_string();

        let variant = match (os.as_str(), architecture.as_str()) {
            ("darwin", "arm64") => Some("hvf-metal".to_string()),
            ("linux", _) => Some("kvm".to_string()),
            _ => None,
        };

        Self {
            os,
            architecture,
            variant,
        }
    }

    pub fn parse(s: &str) -> Result<Self, PlatformError> {
        let parts: Vec<&str> = s.split('/').collect();
        match parts.as_slice() {
            [os, arch] if !os.is_empty() && !arch.is_empty() => Ok(Self {
                os: normalize_os(os),
                architecture: normalize_arch(arch),
                variant: None,
            }),
            [os, arch, var] if !os.is_empty() && !arch.is_empty() && !var.is_empty() => Ok(Self {
                os: normalize_os(os),
                architecture: normalize_arch(arch),
                variant: Some((*var).to_string()),
            }),
            _ => Err(PlatformError::Invalid(s.to_string())),
        }
    }

    pub fn matches_base(&self, other: &Platform) -> bool {
        self.os == other.os && self.architecture == other.architecture
    }

    pub fn matches_exact(&self, other: &Platform) -> bool {
        self.matches_base(other) && self.variant == other.variant
    }

    pub fn default_shim_name(&self) -> &'static str {
        if self.os == "darwin" {
            "bare-shim-hvf"
        } else {
            "bare-shim-kvm"
        }
    }
}

fn normalize_os(os: &str) -> String {
    match os {
        "macos" | "osx" => "darwin".to_string(),
        other => other.to_string(),
    }
}

fn normalize_arch(arch: &str) -> String {
    match arch {
        "x86_64" | "x64" => "amd64".to_string(),
        "aarch64" => "arm64".to_string(),
        other => other.to_string(),
    }
}

impl fmt::Display for Platform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.variant {
            Some(v) => write!(f, "{}/{}/{}", self.os, self.architecture, v),
            None => write!(f, "{}/{}", self.os, self.architecture),
        }
    }
}
