use anyhow::{Context, Result, bail};
use bare_spec::{
    Platform, RunRequest, ShimBundleSpec, VmInstance, VmStatus, roles,
};
use bare_store::Store;
use chrono::Utc;
use std::collections::HashMap;
use std::fs::{self, File};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::RwLock;
use tracing::{info, warn};
use uuid::Uuid;

struct ManagedVm {
    instance: VmInstance,
    pid: Option<u32>,
}

pub struct ShimSupervisor {
    store: Arc<Store>,
    default_shim: Option<PathBuf>,
    vms: Arc<RwLock<HashMap<String, ManagedVm>>>,
}

impl ShimSupervisor {
    pub fn new(store: Arc<Store>, default_shim: Option<PathBuf>) -> Self {
        Self {
            store,
            default_shim,
            vms: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn list(&self) -> Vec<VmInstance> {
        let map = self.vms.read().await;
        let mut out: Vec<VmInstance> = map.values().map(|m| m.instance.clone()).collect();
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        out
    }

    pub async fn find_running_for_model(&self, model: &str) -> Option<VmInstance> {
        let map = self.vms.read().await;
        map.values()
            .find(|m| {
                matches!(m.instance.status, VmStatus::Running | VmStatus::Starting)
                    && (m.instance.image_ref == model
                        || m.instance.name.as_deref() == Some(model)
                        || m.instance.id == model)
            })
            .map(|m| m.instance.clone())
    }

    pub async fn run(&self, req: &RunRequest) -> Result<VmInstance> {
        let (rec, manifest, mut config) = self.store.load_manifest_and_config(&req.reference)?;

        if let Some(ctx) = req.ctx_len {
            config.ctx_len = ctx;
        }
        if let Some(q4) = req.use_q4
            && q4
        {
            config.quant = "q4m3".into();
        }
        if let Some(kv) = req.kv_q8 {
            config.kv_q8 = kv;
        }
        if let Some(eagle) = req.use_eagle {
            config.use_eagle = eagle;
        }

        let weights_desc = manifest
            .layer_by_role(roles::WEIGHTS)
            .context("image manifest has no weights layer")?;
        let weights_path = self.store.blob_path(&weights_desc.digest)?;

        let kernel_path = match manifest.layer_by_role(roles::KERNEL) {
            Some(d) => Some(self.store.blob_path(&d.digest)?),
            None => None,
        };
        let speculator_path = match manifest.layer_by_role(roles::SPECULATOR) {
            Some(d) => Some(self.store.blob_path(&d.digest)?),
            None => None,
        };
        let ple_path = match manifest.layer_by_role(roles::PLE) {
            Some(d) => Some(self.store.blob_path(&d.digest)?),
            None => None,
        };
        let tokenizer_path = match manifest.layer_by_role(roles::TOKENIZER) {
            Some(d) => Some(self.store.blob_path(&d.digest)?),
            None => None,
        };

        let shim_path = self.resolve_shim(
            &req.shim_path,
            &config.platform,
            &config.model_arch,
            &config.quant,
        )?;
        let port = match req.port {
            Some(p) if p > 0 => p,
            _ => allocate_free_port()?,
        };

        let id = Uuid::new_v4().simple().to_string()[..12].to_string();
        let bundle_dir = self.store.run_dir().join(&id);
        fs::create_dir_all(&bundle_dir)?;
        let spec_path = bundle_dir.join("spec.json");
        let log_path = bundle_dir.join("shim.log");
        let sock_path = bundle_dir.join("shim.sock");

        let spec = ShimBundleSpec {
            id: id.clone(),
            image_ref: rec.reference.clone(),
            config: config.clone(),
            kernel_path: kernel_path.clone(),
            weights_path: weights_path.clone(),
            speculator_path: speculator_path.clone(),
            ple_path,
            tokenizer_path,
            listen_host: "127.0.0.1".into(),
            listen_port: port,
            unix_socket: Some(sock_path),
        };
        fs::write(&spec_path, serde_json::to_vec_pretty(&spec)?)?;

        let log_out = File::create(&log_path)?;
        let log_err = log_out.try_clone()?;

        let ring_path = bundle_dir.join("telemetry.ring");
        let mut cmd = build_shim_command(&shim_path, &spec, &spec_path);
        cmd.env("BARE_TELEMETRY_RING", &ring_path)
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err))
            .stdin(Stdio::null());

        info!(
            vm_id = %id,
            shim = %shim_path.display(),
            image = %rec.reference,
            port,
            "spawning VM shim process"
        );

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn shim {}", shim_path.display()))?;
        let pid = child.id();

        let shim_is_unix = shim_path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| {
                n.contains("runbare-qwen4")
                    || n.contains("runbare-lfm2")
                    || n.contains("runbare-lfm3")
                    || n.contains("runbare-nemotron3")
            });
        let endpoint = if shim_is_unix {
            format!("unix://{}", spec.unix_socket.as_ref().unwrap().display())
        } else {
            format!("http://127.0.0.1:{port}")
        };

        let instance = VmInstance {
            id: id.clone(),
            name: req.name.clone(),
            image_ref: rec.reference,
            platform: config.platform,
            status: VmStatus::Running,
            pid,
            endpoint,
            shim_path,
            bundle_dir,
            log_path,
            created_at: Utc::now(),
        };

        {
            let mut map = self.vms.write().await;
            map.insert(
                id.clone(),
                ManagedVm {
                    instance: instance.clone(),
                    pid,
                },
            );
        }

        // Background task to update status when the shim exits
        let vms = Arc::clone(&self.vms);
        let watch_id = id.clone();
        tokio::spawn(async move {
            match child.wait().await {
                Ok(status) => {
                    let mut map = vms.write().await;
                    if let Some(m) = map.get_mut(&watch_id) {
                        if m.instance.status != VmStatus::Stopped {
                            m.instance.status = if status.success() {
                                VmStatus::Stopped
                            } else {
                                VmStatus::Failed
                            };
                        }
                        m.instance.pid = None;
                        m.pid = None;
                    }
                    info!(vm_id = %watch_id, ?status, "VM shim exited");
                }
                Err(e) => {
                    warn!(vm_id = %watch_id, error = %e, "error waiting on shim");
                }
            }
        });

        Ok(instance)
    }

    pub async fn stop(&self, id_or_name: &str) -> Result<VmInstance> {
        let mut map = self.vms.write().await;
        let key = find_key(&map, id_or_name)
            .with_context(|| format!("VM not found: {id_or_name}"))?;
        let managed = map.get_mut(&key).unwrap();
        if let Some(pid) = managed.pid {
            kill_pid(pid);
            managed.pid = None;
            managed.instance.pid = None;
        }
        managed.instance.status = VmStatus::Stopped;
        Ok(managed.instance.clone())
    }

    pub async fn remove(&self, id_or_name: &str) -> Result<()> {
        let _ = self.stop(id_or_name).await;
        let mut map = self.vms.write().await;
        let key = find_key(&map, id_or_name)
            .with_context(|| format!("VM not found: {id_or_name}"))?;
        if let Some(managed) = map.remove(&key) {
            let _ = fs::remove_dir_all(&managed.instance.bundle_dir);
        }
        Ok(())
    }

    pub async fn logs(&self, id_or_name: &str) -> Result<(String, String)> {
        let map = self.vms.read().await;
        let key = find_key(&map, id_or_name)
            .with_context(|| format!("VM not found: {id_or_name}"))?;
        let managed = &map[&key];
        let content = fs::read_to_string(&managed.instance.log_path).unwrap_or_default();
        Ok((managed.instance.id.clone(), content))
    }

    pub async fn log_path(&self, id_or_name: &str) -> Result<(String, PathBuf)> {
        let map = self.vms.read().await;
        let key = find_key(&map, id_or_name)
            .with_context(|| format!("VM not found: {id_or_name}"))?;
        let managed = &map[&key];
        Ok((managed.instance.id.clone(), managed.instance.log_path.clone()))
    }

    pub async fn is_running(&self, id: &str) -> bool {
        let map = self.vms.read().await;
        map.get(id)
            .map(|m| matches!(m.instance.status, VmStatus::Running | VmStatus::Starting))
            .unwrap_or(false)
    }

    /// Path of the shim that `run` would launch for `reference` by default.
    pub(crate) fn shim_for_model(&self, reference: &str) -> Option<PathBuf> {
        let (_, _, config) = self.store.load_manifest_and_config(reference).ok()?;
        self.resolve_shim(
            &None,
            &config.platform,
            &config.model_arch,
            &config.quant,
        )
        .ok()
    }

    fn resolve_shim(
        &self,
        override_path: &Option<PathBuf>,
        platform: &Platform,
        model_arch: &str,
        quant: &str,
    ) -> Result<PathBuf> {
        if let Some(p) = override_path {
            if !p.exists() {
                bail!("shim binary not found at {}", p.display());
            }
            return Ok(p.clone());
        }
        // Architecture-specific shim lookup (built-in core shims + convention-based
        // plugin shims `bare-shim-<arch>` discovered in BARE_SHIM_DIR, /usr/lib/runbare/shims,
        // sibling dir, or PATH).
        let plugin_candidate: Option<String> = if quant.eq_ignore_ascii_case("gguf")
            && matches!(model_arch, "llama" | "qwen2" | "qwen3")
        {
            Some("bare-shim-gguf".into())
        } else {
            match model_arch {
                "llama" | "qwen2" => Some("bare-shim-gguf".into()),
                "inkling2_loop" => Some("bare-shim-inkling2".into()),
                "qwen4_moe" | "qwen3_5_moe" | "qwen3_5_text" | "qwen3_5_dense" => {
                    Some("bare-shim-qwen4".into())
                }
                "nomic_bert" | "nomic_embed" | "embed" => Some("bare-shim-embed".into()),
                "glm_ocr" | "glmocr" => Some("bare-shim-glmocr".into()),
                "qwen_image" | "qwen_image_edit" => Some("bare-shim-qwen-image".into()),
                "lfm2_moe" => Some("runbare-lfm2-moe-cuda".into()),
                "lfm3" => Some("runbare-lfm3".into()),
                "nemotron3" => Some("runbare-nemotron3-cuda".into()),
                "nanbeige" => Some("bare-shim-nanbeige".into()),
                other
                    if !other.is_empty()
                        && other
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') =>
                {
                    Some(format!("bare-shim-{}", other.replace('_', "-")))
                }
                _ => None,
            }
        };
        if let Some(arch_shim) = plugin_candidate.as_deref() {
            if let Ok(shim_dir) = std::env::var("BARE_SHIM_DIR") {
                let candidate = PathBuf::from(shim_dir).join(arch_shim);
                if candidate.exists() {
                    return Ok(candidate);
                }
            }
            let plugin_dir = Path::new("/usr/lib/runbare/shims").join(arch_shim);
            if plugin_dir.exists() {
                return Ok(plugin_dir);
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                let sibling = dir.join(arch_shim);
                if sibling.exists() {
                    return Ok(sibling);
                }
            }
            if let Some(p) = &self.default_shim
                && let Some(dir) = p.parent()
            {
                let sibling = dir.join(arch_shim);
                if sibling.exists() {
                    return Ok(sibling);
                }
            }
            if let Ok(path_var) = std::env::var("PATH") {
                for dir in std::env::split_paths(&path_var) {
                    let candidate = dir.join(arch_shim);
                    if candidate.exists() {
                        return Ok(candidate);
                    }
                }
            }
        }
        if let Some(p) = &self.default_shim
            && p.exists()
        {
            return Ok(p.clone());
        }
        // The platform's default engine can't run GGUF models, so don't fall back to it.
        if plugin_candidate.as_deref() == Some("bare-shim-gguf") {
            bail!(
                "the GGUF engine (bare-shim-gguf) isn't installed. On Linux, build it from source: https://github.com/tlpinney/runbare/tree/main/engines/gguf_cuda"
            );
        }
        let name = platform.default_shim_name();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let sibling = dir.join(name);
            if sibling.exists() {
                return Ok(sibling);
            }
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let candidate = dir.join(name);
                if candidate.exists() {
                    return Ok(candidate);
                }
            }
        }
        bail!(
            "no shim binary found (looked for `{name}` in PATH). Pass `--shim <path>` or start `bared --default-shim <path>`"
        )
    }
}

/// Build the command line for either:
/// - the native macOS `bare-shim-hvf` CLI flags,
/// - the `bare-shim-inkling2` CLI flags for `inkling2_loop` models, or
/// - a standard `--bundle <spec.json>` shim (e.g. `bare-shim-kvm`).
fn build_shim_command(shim_path: &Path, spec: &ShimBundleSpec, spec_path: &Path) -> Command {
    let fname = shim_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let mut cmd = Command::new(shim_path);
    if fname.contains("inkling2") {
        cmd.arg("--serve")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--cache")
            .arg(&spec.weights_path)
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
        // Default to draft-n=0 on inkling2: sparse top-8/128 MoE decode is faster without
        // speculative verify overhead (~30 tok/s vs ~21 tok/s on M4) and enables exact KV prefix caching.
        cmd.arg("--draft-n").arg("0");
    } else if fname.contains("qwen4") {
        if fname.contains("runbare-qwen4") {
            if let Some(sock) = &spec.unix_socket {
                cmd.arg("--unix-sock").arg(sock);
            }
        } else {
            cmd.arg("--serve")
                .arg(spec.listen_port.to_string())
                .arg("--host")
                .arg(&spec.listen_host)
                .arg("--model-id")
                .arg(
                    spec.config
                        .model_alias
                        .as_deref()
                        .unwrap_or(&spec.image_ref),
                );
        }
        cmd.arg("--cache")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string());
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
        if let Some(ple) = &spec.ple_path {
            cmd.arg("--ple").arg(ple);
        }
        if let Some(mtp) = &spec.speculator_path {
            cmd.arg("--mtp-cache").arg(mtp);
        }
        if spec.config.kv_q8 {
            cmd.arg("--kv-q8");
        } else {
            cmd.arg("--kv-q4");
        }
        cmd.arg("--draft-k").arg(if spec.config.use_spec {
            if spec.speculator_path.is_some() {
                "3"
            } else {
                "2"
            }
        } else {
            "0"
        });
    } else if fname.contains("bare-shim-qwen-image") {
        cmd.arg("--port")
            .arg(spec.listen_port.to_string())
            .arg("--model")
            .arg(&spec.weights_path)
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
    } else if fname.contains("bare-shim-glmocr") {
        cmd.arg("--serve")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--cache")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string())
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
    } else if fname.contains("bare-shim-embed") {
        cmd.arg("--serve")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--weights")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string())
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
    } else if fname.contains("bare-shim-nanbeige") {
        cmd.arg("--serve")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--weights")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string())
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
        if spec.config.use_spec {
            cmd.arg("--spec");
        }
    } else if fname.contains("runbare-lfm2") || fname.contains("runbare-nemotron3") {
        if let Some(sock) = &spec.unix_socket {
            cmd.arg("--unix-sock").arg(sock);
        }
        cmd.arg("--weights")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string());
        if let Some(tok) = &spec.tokenizer_path {
            cmd.arg("--tokenizer").arg(tok);
        }
    } else if fname.contains("qwen3-turbo-vm") || fname == "bare-shim-hvf" {
        cmd.arg("--serve")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--model")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string())
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
        if let Some(k) = &spec.kernel_path {
            cmd.arg("--kernel").arg(k);
        }
        if spec.config.quant.eq_ignore_ascii_case("q4m3") {
            cmd.arg("--q4");
        }
        if spec.config.kv_q8 {
            cmd.arg("--kv-q8");
        }
        if let Some(eagle) = &spec.speculator_path {
            cmd.arg("--eagle-cache").arg(eagle);
        } else if spec.config.use_spec {
            cmd.arg("--spec");
        }
    } else if fname == "bare-shim-gguf" {
        cmd.arg("--port")
            .arg(spec.listen_port.to_string())
            .arg("--host")
            .arg(&spec.listen_host)
            .arg("--model")
            .arg(&spec.weights_path)
            .arg("--ctx")
            .arg(spec.config.ctx_len.to_string())
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
    } else if fname.starts_with("bare-shim-")
        && fname != "bare-shim-kvm"
        && fname != "bare-shim-mock"
    {
        // Standard plugin-shim contract: `--port <p> --model <path> --model-id <id>`
        cmd.arg("--port")
            .arg(spec.listen_port.to_string())
            .arg("--model")
            .arg(&spec.weights_path)
            .arg("--model-id")
            .arg(
                spec.config
                    .model_alias
                    .as_deref()
                    .unwrap_or(&spec.image_ref),
            );
    } else {
        cmd.arg("--bundle").arg(spec_path);
    }
    cmd
}

fn find_key(map: &HashMap<String, ManagedVm>, id_or_name: &str) -> Option<String> {
    if map.contains_key(id_or_name) {
        return Some(id_or_name.to_string());
    }
    map.iter()
        .find(|(_, m)| m.instance.name.as_deref() == Some(id_or_name))
        .map(|(k, _)| k.clone())
}

fn allocate_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn kill_pid(pid: u32) {
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
    }
}
