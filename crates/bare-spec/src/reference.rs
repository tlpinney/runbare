use serde::{Deserialize, Serialize};
use std::fmt;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RefError {
    #[error("empty image reference")]
    Empty,
    #[error("invalid Hugging Face reference '{0}' (expected hf://org/repo[:file_or_quant])")]
    InvalidHf(String),
    #[error("invalid OCI reference '{0}' (expected oci://registry/repo[:tag|@digest])")]
    InvalidOci(String),
}

/// Parsed image reference supporting Hugging Face, OCI registries, and local tags.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "scheme", rename_all = "lowercase")]
pub enum ImageRef {
    /// `hf://org/repo[@rev][:file_or_quant]`
    Hf {
        repo_id: String,
        revision: String,
        file_or_quant: Option<String>,
    },
    /// `oci://registry/repository[:tag|@digest]`
    Oci {
        registry: String,
        repository: String,
        reference: String,
    },
    /// Local-only imported image, e.g. `local/qwen3-4b:q4m3`
    Local { name: String, tag: String },
}

/// Entry in the built-in default model catalog (`bare models`).
#[derive(Debug, Clone, Serialize)]
pub struct DefaultModelEntry {
    pub alias: &'static str,
    pub reference: &'static str,
    pub arch: &'static str,
    pub quant: &'static str,
    pub size: &'static str,
    pub ctx: &'static str,
    pub status: &'static str,
    pub description: &'static str,
}

/// Built-in default models that can be pulled by short alias (e.g. `bare pull inkling-2-mini`).
pub const DEFAULT_MODELS: &[DefaultModelEntry] = &[
    DefaultModelEntry {
        alias: "qwen3-4b",
        reference: "hf://tlpinney/runbare-qwen3-4b",
        arch: "qwen3",
        quant: "q4m3+eagle3",
        size: "2.6 GiB",
        ctx: "32K",
        status: "live",
        description: "Qwen3-4B-Instruct-2507 (Apache-2.0, M3/M4 Metal & NVIDIA L4 CUDA)",
    },
    DefaultModelEntry {
        alias: "inkling-2-mini",
        reference: "hf://tlpinney/runbare-inkling-2-mini",
        arch: "inkling2_loop",
        quant: "q2m3+dspark",
        size: "8.9 GiB",
        ctx: "4K",
        status: "live",
        description: "Thinking Machines Lab Inkling-2-Mini 26.4B/3.4B MoE (16 GB+ Mac & L4)",
    },
    DefaultModelEntry {
        alias: "qwen3-8b",
        reference: "hf://tlpinney/runbare-qwen3-8b",
        arch: "qwen3",
        quant: "q4m3+eagle3",
        size: "~5.1 GiB",
        ctx: "32K",
        status: "soon",
        description: "Qwen3-8B (upcoming)",
    },
];

/// Resolve short user-friendly model aliases (e.g. `qwen3-4b`, `qwen3:4b`)
/// to their canonical `hf://` image references.
pub fn resolve_alias(raw: &str) -> &str {
    match raw.trim() {
        "qwen3-4b" | "qwen3:4b" | "runbare-qwen3-4b" => "hf://tlpinney/runbare-qwen3-4b",
        "qwen3-8b" | "qwen3:8b" | "runbare-qwen3-8b" => "hf://tlpinney/runbare-qwen3-8b",
        "inkling-2-mini" | "inkling2-mini" | "inkling-2:mini" | "runbare-inkling-2-mini" => {
            "hf://tlpinney/runbare-inkling-2-mini"
        }
        other => other,
    }
}

impl ImageRef {
    pub fn parse(raw: &str) -> Result<Self, RefError> {
        let s = resolve_alias(raw);
        if s.is_empty() {
            return Err(RefError::Empty);
        }

        if let Some(rest) = s.strip_prefix("hf://") {
            let (repo_and_rev, file_or_quant) = match rest.split_once(':') {
                Some((left, right)) if !right.is_empty() => (left, Some(right.to_string())),
                Some((left, _)) => (left, None),
                None => (rest, None),
            };
            let (repo_id, revision) = match repo_and_rev.split_once('@') {
                Some((r, rev)) if !rev.is_empty() => (r, rev.to_string()),
                _ => (repo_and_rev, "main".to_string()),
            };
            let parts: Vec<&str> = repo_id.split('/').collect();
            if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
                return Err(RefError::InvalidHf(raw.to_string()));
            }
            return Ok(ImageRef::Hf {
                repo_id: repo_id.to_string(),
                revision,
                file_or_quant,
            });
        }

        if let Some(rest) = s.strip_prefix("oci://") {
            let (registry, repo_and_ref) = rest
                .split_once('/')
                .ok_or_else(|| RefError::InvalidOci(raw.to_string()))?;
            if registry.is_empty() || repo_and_ref.is_empty() {
                return Err(RefError::InvalidOci(raw.to_string()));
            }
            let (repository, reference) = if let Some((repo, digest)) = repo_and_ref.split_once('@')
            {
                (repo.to_string(), digest.to_string())
            } else if let Some((repo, tag)) = repo_and_ref.split_once(':') {
                (repo.to_string(), tag.to_string())
            } else {
                (repo_and_ref.to_string(), "latest".to_string())
            };
            if repository.is_empty() || reference.is_empty() {
                return Err(RefError::InvalidOci(raw.to_string()));
            }
            return Ok(ImageRef::Oci {
                registry: registry.to_string(),
                repository,
                reference,
            });
        }

        // Local ref: `name[:tag]`
        let stripped = s.strip_prefix("local://").unwrap_or(s);
        let (name, tag) = match stripped.split_once(':') {
            Some((n, t)) if !t.is_empty() => (n.to_string(), t.to_string()),
            _ => (stripped.to_string(), "latest".to_string()),
        };
        Ok(ImageRef::Local { name, tag })
    }

    /// Canonical string used as primary key in `bared` metadata DB.
    pub fn canonical(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for ImageRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageRef::Hf {
                repo_id,
                revision,
                file_or_quant,
            } => {
                write!(f, "hf://{repo_id}")?;
                if revision != "main" {
                    write!(f, "@{revision}")?;
                }
                if let Some(fq) = file_or_quant {
                    write!(f, ":{fq}")?;
                }
                Ok(())
            }
            ImageRef::Oci {
                registry,
                repository,
                reference,
            } => {
                if reference.starts_with("sha256:") {
                    write!(f, "oci://{registry}/{repository}@{reference}")
                } else {
                    write!(f, "oci://{registry}/{repository}:{reference}")
                }
            }
            ImageRef::Local { name, tag } => write!(f, "{name}:{tag}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_refs() {
        let r = ImageRef::parse("hf://Qwen/Qwen3-4B-GGUF:Q8_0").unwrap();
        assert_eq!(
            r,
            ImageRef::Hf {
                repo_id: "Qwen/Qwen3-4B-GGUF".into(),
                revision: "main".into(),
                file_or_quant: Some("Q8_0".into()),
            }
        );
        assert_eq!(r.canonical(), "hf://Qwen/Qwen3-4B-GGUF:Q8_0");
    }

    #[test]
    fn parses_oci_refs() {
        let r = ImageRef::parse("oci://ghcr.io/runbare/qwen3-4b:q4m3").unwrap();
        assert_eq!(
            r,
            ImageRef::Oci {
                registry: "ghcr.io".into(),
                repository: "runbare/qwen3-4b".into(),
                reference: "q4m3".into(),
            }
        );
    }

    #[test]
    fn parses_local_refs() {
        let r = ImageRef::parse("local/qwen3-4b:q4m3-eagle").unwrap();
        assert_eq!(
            r,
            ImageRef::Local {
                name: "local/qwen3-4b".into(),
                tag: "q4m3-eagle".into(),
            }
        );
    }

    #[test]
    fn resolves_short_aliases() {
        assert_eq!(resolve_alias("qwen3-4b"), "hf://tlpinney/runbare-qwen3-4b");
        assert_eq!(resolve_alias("qwen3:4b"), "hf://tlpinney/runbare-qwen3-4b");
        assert_eq!(
            resolve_alias("inkling-2-mini"),
            "hf://tlpinney/runbare-inkling-2-mini"
        );
        assert_eq!(
            ImageRef::parse("inkling2-mini").unwrap().canonical(),
            "hf://tlpinney/runbare-inkling-2-mini"
        );
        assert_eq!(
            ImageRef::parse("qwen3-4b").unwrap().canonical(),
            "hf://tlpinney/runbare-qwen3-4b"
        );
        assert_eq!(resolve_alias("local/custom:v1"), "local/custom:v1");
    }
}
