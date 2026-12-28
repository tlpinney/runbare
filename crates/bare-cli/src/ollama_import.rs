use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
struct OllamaManifest {
    layers: Vec<OllamaLayer>,
}

#[derive(Debug, Deserialize)]
struct OllamaLayer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug)]
pub struct OllamaModelBlob {
    pub gguf_path: PathBuf,
    pub size: u64,
    pub default_ref: String,
}

/// Where Ollama's Linux installer keeps models: its service runs as a separate `ollama` user.
const LINUX_SERVICE_MODELS: &str = "/usr/share/ollama/.ollama/models";

/// Shown when Ollama's files exist but can't be read.
pub const ACCESS_HINT: &str = "Ollama's models belong to the `ollama` group. Run `sudo usermod -aG ollama $USER`, then reboot so the runbare server gets access too";

/// The same for the .deb's server, which runs as the `bared` user.
pub const SYSTEM_SERVER_ACCESS_HINT: &str = "Run `sudo usermod -aG ollama bared && sudo systemctl restart bared`, then import again";

/// Returns the directories to search for Ollama models: `$OLLAMA_MODELS` if set, otherwise
/// `~/.ollama/models` and, on Linux, the Ollama service's own directory.
fn ollama_model_dirs() -> Result<Vec<PathBuf>> {
    if let Ok(dir) = std::env::var("OLLAMA_MODELS")
        && !dir.trim().is_empty()
    {
        return Ok(vec![PathBuf::from(dir.trim())]);
    }
    let home = std::env::var("HOME").context("HOME environment variable is not set")?;
    let mut dirs = vec![PathBuf::from(home).join(".ollama").join("models")];
    if cfg!(target_os = "linux") {
        dirs.push(PathBuf::from(LINUX_SERVICE_MODELS));
    }
    Ok(dirs)
}

/// Parses an Ollama model reference (e.g. `qwen3:4b`, `user/model:tag`, `hf.co/org/repo:Q4_K_M`)
/// into `(registry, namespace, name, tag)` for manifest path lookup.
pub fn parse_ollama_ref(raw: &str) -> Result<(String, String, String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty Ollama model name");
    }
    let (base, tag) = match trimmed.rsplit_once(':') {
        Some((b, t)) if !t.contains('/') && !t.is_empty() => (b, t.to_string()),
        _ => (trimmed, "latest".to_string()),
    };

    let parts: Vec<&str> = base.split('/').filter(|s| !s.is_empty()).collect();
    let (registry, namespace, name) = match parts.as_slice() {
        [name] => (
            "registry.ollama.ai".to_string(),
            "library".to_string(),
            (*name).to_string(),
        ),
        [ns, name] => (
            "registry.ollama.ai".to_string(),
            (*ns).to_string(),
            (*name).to_string(),
        ),
        [reg, ns, rest @ ..] if !rest.is_empty() => (
            (*reg).to_string(),
            (*ns).to_string(),
            rest.join("/"),
        ),
        _ => bail!("invalid Ollama model reference '{raw}'"),
    };

    Ok((registry, namespace, name, tag))
}

/// Resolves a locally pulled Ollama model to its GGUF blob path on disk.
pub fn resolve_ollama_gguf(model: &str) -> Result<OllamaModelBlob> {
    resolve_in(&ollama_model_dirs()?, model)
}

fn resolve_in(dirs: &[PathBuf], model: &str) -> Result<OllamaModelBlob> {
    let (registry, namespace, name, tag) = parse_ollama_ref(model)?;
    let mut found = None;
    for root in dirs {
        let path = root
            .join("manifests")
            .join(&registry)
            .join(&namespace)
            .join(&name)
            .join(&tag);
        match std::fs::read_to_string(&path) {
            Ok(raw) => {
                found = Some((root, path, raw));
                break;
            }
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                bail!("can't read {}. {ACCESS_HINT}", root.display());
            }
            Err(_) => {}
        }
    }
    let Some((root, manifest_path, raw)) = found else {
        let searched: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        bail!(
            "Ollama model '{model}' not found in {} (run `ollama pull {model}` first)",
            searched.join(" or ")
        );
    };
    let manifest: OllamaManifest = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse Ollama manifest {}", manifest_path.display()))?;

    let layer = manifest
        .layers
        .iter()
        .find(|l| l.media_type == "application/vnd.ollama.image.model")
        .with_context(|| {
            format!(
                "Ollama manifest {} has no model weights layer",
                manifest_path.display()
            )
        })?;

    let blob_name = layer.digest.replace(':', "-");
    let gguf_path = root.join("blobs").join(&blob_name);
    if !gguf_path.exists() {
        bail!(
            "Ollama model blob missing at {}",
            gguf_path.display()
        );
    }

    let safe_name = name.replace('/', "-").to_ascii_lowercase();
    let safe_tag = tag.to_ascii_lowercase();
    let default_ref = format!("local/{safe_name}:{safe_tag}");

    Ok(OllamaModelBlob {
        gguf_path,
        size: layer.size,
        default_ref,
    })
}

/// Reads the GGUF header metadata to extract `general.architecture` (e.g. `"qwen3"`, `"llama"`).
pub fn detect_gguf_arch(path: &Path) -> Option<String> {
    let f = File::open(path).ok()?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    for _ in 0..kv_count.min(4096) {
        let key = read_gguf_str(&mut r)?;
        let val_type = read_u32(&mut r)?;
        if key == "general.architecture" && val_type == 8 {
            return read_gguf_str(&mut r);
        }
        skip_gguf_val(&mut r, val_type)?;
    }
    None
}

fn read_u32<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> Option<String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, val_type: u32) -> Option<()> {
    let fixed: Option<i64> = match val_type {
        0 | 1 | 7 => Some(1),  // UINT8, INT8, BOOL
        2 | 3 => Some(2),      // UINT16, INT16
        4 | 5 | 6 => Some(4),  // UINT32, INT32, FLOAT32
        10 | 11 | 12 => Some(8), // UINT64, INT64, FLOAT64
        _ => None,
    };
    if let Some(n) = fixed {
        r.seek(SeekFrom::Current(n)).ok()?;
        return Some(());
    }
    match val_type {
        8 => {
            let len = read_u64(r)? as i64;
            r.seek(SeekFrom::Current(len)).ok()?;
            Some(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            let elem_fixed: Option<i64> = match elem_type {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(sz) = elem_fixed {
                r.seek(SeekFrom::Current(sz.checked_mul(count as i64)?)).ok()?;
                return Some(());
            }
            for _ in 0..count {
                skip_gguf_val(r, elem_type)?;
            }
            Some(())
        }
        _ => None,
    }
}

/// Locates `bare-shim-hvf` for ahead-of-time GGUF -> mmap-aligned Q4M3/Q8M3 weight repacking.
pub fn locate_hvf_shim() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        if let Some(prefix) = dir.parent() {
            let libexec = prefix.join("libexec").join("runbare").join("bare-shim-hvf");
            if libexec.exists() {
                return Some(libexec);
            }
        }
        let sibling = dir.join("bare-shim-hvf");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let libexec = PathBuf::from(&home)
            .join(".local")
            .join("libexec")
            .join("runbare")
            .join("bare-shim-hvf");
        if libexec.exists() {
            return Some(libexec);
        }
        let local = PathBuf::from(home)
            .join(".local")
            .join("bin")
            .join("bare-shim-hvf");
        if local.exists() {
            return Some(local);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("bare-shim-hvf");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

/// Repacks a GGUF file into a standalone mmap-aligned `Q4M3` or `Q8M3` weights file via `bare-shim-hvf --pack-out`.
pub fn repack_gguf_to_mmap(shim: &Path, gguf: &Path, quant: &str, out: &Path) -> Result<()> {
    let mut cmd = Command::new(shim);
    cmd.arg("--model").arg(gguf);
    if quant.eq_ignore_ascii_case("q4m3") {
        cmd.arg("--q4");
    }
    cmd.arg("--pack-out").arg(out);

    let status = cmd
        .status()
        .with_context(|| format!("failed to invoke {} for weight repacking", shim.display()))?;
    if !status.success() {
        bail!(
            "{} --pack-out failed with exit status {status}",
            shim.display()
        );
    }
    if !out.exists() {
        bail!(
            "{} exited cleanly but did not write {}",
            shim.display(),
            out.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_model(root: &Path, blob: &str) {
        let manifest = root.join("manifests/registry.ollama.ai/library/qwen3/8b");
        std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        std::fs::write(root.join("blobs").join(format!("sha256-{blob}")), b"GGUF").unwrap();
        std::fs::write(
            manifest,
            format!(
                r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{blob}","size":4}}]}}"#
            ),
        )
        .unwrap();
    }

    #[test]
    fn searches_every_models_dir_in_order() {
        let tmp = std::env::temp_dir().join(format!("runbare-ollama-dirs-{}", std::process::id()));
        let (home, service) = (tmp.join("home"), tmp.join("service"));
        let dirs = [home.clone(), service.clone()];

        let err = resolve_in(&dirs, "qwen3:8b").unwrap_err().to_string();
        assert!(err.contains("home") && err.contains("service"), "{err}");

        add_model(&service, "bbb");
        let found = resolve_in(&dirs, "qwen3:8b").unwrap();
        assert_eq!(found.gguf_path, service.join("blobs/sha256-bbb"));
        assert_eq!(found.default_ref, "local/qwen3:8b");

        add_model(&home, "aaa");
        let found = resolve_in(&dirs, "qwen3:8b").unwrap();
        assert_eq!(found.gguf_path, home.join("blobs/sha256-aaa"));

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn parses_ollama_refs() {
        assert_eq!(
            parse_ollama_ref("qwen3:4b").unwrap(),
            (
                "registry.ollama.ai".into(),
                "library".into(),
                "qwen3".into(),
                "4b".into()
            )
        );
        assert_eq!(
            parse_ollama_ref("qwen3").unwrap(),
            (
                "registry.ollama.ai".into(),
                "library".into(),
                "qwen3".into(),
                "latest".into()
            )
        );
        assert_eq!(
            parse_ollama_ref("hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M").unwrap(),
            (
                "hf.co".into(),
                "unsloth".into(),
                "Qwen3-4B-GGUF".into(),
                "Q4_K_M".into()
            )
        );
    }
}
