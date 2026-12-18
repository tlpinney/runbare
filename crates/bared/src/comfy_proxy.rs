//! ComfyUI-compatible HTTP + WebSocket API (`--comfy-listen 127.0.0.1:8188`) for `bared`.
//!
//! Covers the core ComfyUI wire protocol (`/prompt`, `/queue`, `/history`, `/upload/image`,
//! `/view`, `/ws`, `/interrupt`, `/free`, `/object_info`, `/system_stats`, `/models`):
//! - **Native fast path:** Recognizes supported ComfyUI subgraphs (Qwen Image Edit, Qwen Image,
//!   Flux, SDXL/SD3 T2I & img2img) and lowers them directly into zero-Python `bared` shims.
//! - **Long-tail fallback:** If `--comfy-fallback <url>` is configured and a workflow contains
//!   unsupported/custom Python nodes, proxies to a managed scale-to-zero ComfyUI backend.

use std::collections::{HashMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, broadcast};
use tracing::{info, warn};
use uuid::Uuid;

use crate::metrics::read_available_mem_bytes;
use crate::proxy::{ProxyState, ensure_vm_running, resolve_model_for_proxy};

// ============================================================================
// State & Job Types
// ============================================================================

#[derive(Clone)]
pub struct ComfyState {
    pub proxy: ProxyState,
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub temp_dir: PathBuf,
    /// Optional fallback ComfyUI upstream (e.g. `http://127.0.0.1:18188`) for long-tail nodes.
    pub fallback_url: Option<String>,
    pub inner: Arc<ComfyRuntime>,
}

pub struct ComfyRuntime {
    pub next_number: AtomicU64,
    pub interrupt_flag: AtomicBool,
    pub fallback_ws_active: AtomicBool,
    pub queue_running: Mutex<Option<QueuedPrompt>>,
    pub queue_pending: Mutex<VecDeque<QueuedPrompt>>,
    pub history: Mutex<HashMap<String, Value>>,
    pub ws_tx: broadcast::Sender<String>,
    pub notify_worker: tokio::sync::Notify,
}

#[derive(Clone, Debug)]
pub struct QueuedPrompt {
    pub number: u64,
    pub prompt_id: String,
    pub client_id: String,
    pub prompt: Map<String, Value>,
    pub lowered: LoweredImageJob,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoweredImageJob {
    pub save_node_id: String,
    pub filename_prefix: String,
    pub is_edit: bool,
    pub is_video: bool,
    pub num_frames: u32,
    pub model: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    pub seed: u64,
    pub sampler: String,
    pub scheduler: String,
    pub shift: f32,
    pub denoise: f32,
    pub cfg_norm_strength: Option<f32>,
    pub lora: Option<String>,
    pub lora_strength: Option<f32>,
    /// Whether the negative conditioning node also had reference images attached.
    pub neg_use_refs: bool,
    /// Whether the negative conditioning node was `ConditioningZeroOut`.
    pub neg_zero_out: bool,
    /// Input filenames under `input_dir` (1..3 references for edit / img2img / I2V).
    pub ref_filenames: Vec<String>,
}

impl ComfyState {
    pub fn new(proxy: ProxyState, comfy_dir: PathBuf, fallback_url: Option<String>) -> Self {
        let input_dir = comfy_dir.join("input");
        let output_dir = comfy_dir.join("output");
        let temp_dir = comfy_dir.join("temp");
        let _ = std::fs::create_dir_all(&input_dir);
        let _ = std::fs::create_dir_all(&output_dir);
        let _ = std::fs::create_dir_all(&temp_dir);
        let (ws_tx, _) = broadcast::channel(256);
        let state = Self {
            proxy,
            input_dir,
            output_dir,
            temp_dir,
            fallback_url: fallback_url.filter(|s| !s.trim().is_empty()),
            inner: Arc::new(ComfyRuntime {
                next_number: AtomicU64::new(1),
                interrupt_flag: AtomicBool::new(false),
                fallback_ws_active: AtomicBool::new(false),
                queue_running: Mutex::new(None),
                queue_pending: Mutex::new(VecDeque::new()),
                history: Mutex::new(HashMap::new()),
                ws_tx,
                notify_worker: tokio::sync::Notify::new(),
            }),
        };
        let worker_state = state.clone();
        tokio::spawn(async move {
            comfy_worker_loop(worker_state).await;
        });
        state
    }

    /// Resolve the fallback ComfyUI base URL: explicit `--comfy-fallback` first,
    /// otherwise the managed scale-to-zero `comfyui` service in `ServiceManager`.
    fn resolve_fallback(&self) -> Option<(Option<String>, String)> {
        if let Some(ref url) = self.fallback_url {
            return Some((None, url.clone()));
        }
        self.proxy
            .services
            .comfy_compat_upstream()
            .map(|(name, url)| (Some(name), url))
    }

    /// Resolve fallback URL only when it will NOT cold-boot a sleeping
    /// scale-to-zero service (used by passive `/queue`, `/history`, `/prompt` polls).
    async fn resolve_active_fallback(&self) -> Option<String> {
        let (svc_name, url) = self.resolve_fallback()?;
        if let Some(name) = svc_name {
            if !self.proxy.services.is_service_running(&name).await {
                return None;
            }
        }
        Some(url)
    }

    /// Ensure a background WebSocket relay is streaming progress/status events from
    /// fallback ComfyUI into `self.inner.ws_tx` so clients connected to `bared`'s
    /// `/ws` receive live fallback execution events transparently.
    fn ensure_fallback_ws_relay(&self, fb_base: String, client_id: String) {
        if self
            .inner
            .fallback_ws_active
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let state = self.clone();
        tokio::spawn(async move {
            let ws_url = http_to_ws_url(&fb_base, &client_id);
            match tokio_tungstenite::connect_async(&ws_url).await {
                Ok((mut ws_stream, _)) => {
                    info!(url = %ws_url, "fallback ComfyUI WS relay connected");
                    while let Some(msg) = ws_stream.next().await {
                        match msg {
                            Ok(tokio_tungstenite::tungstenite::Message::Text(txt)) => {
                                let _ = state.inner.ws_tx.send(txt.to_string());
                            }
                            Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                            Err(e) => {
                                warn!(error = %e, "fallback ComfyUI WS relay closed");
                                break;
                            }
                            _ => {}
                        }
                    }
                }
                Err(e) => {
                    warn!(url = %ws_url, error = %e, "failed to connect fallback ComfyUI WS relay");
                }
            }
            state.inner.fallback_ws_active.store(false, Ordering::SeqCst);
        });
    }

    /// Stop all native `bared` VMs before waking fallback ComfyUI to prevent OOMs.
    async fn evict_native_vms(&self) {
        let vms = self.proxy.supervisor.list().await;
        for vm in vms {
            let _ = self.proxy.supervisor.stop(&vm.id).await;
        }
    }

    /// Stop managed fallback ComfyUI before booting a native `bared` shim to prevent OOMs.
    async fn evict_fallback_comfy(&self) {
        if let Some((name, _)) = self.proxy.services.comfy_compat_upstream() {
            self.proxy
                .services
                .stop_service(&name, "preempted_by_native_comfy_job")
                .await;
        }
    }

    fn emit_ws(&self, event_type: &str, data: Value) {
        let msg = json!({ "type": event_type, "data": data }).to_string();
        let _ = self.inner.ws_tx.send(msg);
    }

    async fn emit_status(&self) {
        let running = self.inner.queue_running.lock().await.is_some() as usize;
        let pending = self.inner.queue_pending.lock().await.len();
        self.emit_ws(
            "status",
            json!({ "status": { "exec_info": { "queue_remaining": running + pending } } }),
        );
    }
}

pub fn comfy_router(state: ComfyState) -> Router {
    Router::new()
        .route("/ws", get(ws_handler))
        .route("/prompt", get(get_prompt_status).post(post_prompt))
        .route("/queue", get(get_queue).post(post_queue))
        .route("/history", get(get_history_all).post(post_history))
        .route("/history/{prompt_id}", get(get_history_one))
        .route(
            "/upload/image",
            post(upload_image).layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/upload/mask",
            post(upload_image).layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/view", get(view_file))
        .route("/interrupt", post(post_interrupt))
        .route("/free", post(post_free))
        .route("/object_info", get(get_object_info_all))
        .route("/object_info/{node_class}", get(get_object_info_one))
        .route("/system_stats", get(get_system_stats))
        .route("/models", get(get_models_root))
        .route("/models/{folder}", get(get_models_folder))
        .with_state(state)
}

// ============================================================================
// Graph Lowering Engine (ComfyUI API JSON -> Native runbare Image/Edit Job)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum LowerError {
    InvalidGraph(String),
    UnsupportedNode(String),
}

impl std::fmt::Display for LowerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LowerError::InvalidGraph(s) => write!(f, "invalid ComfyUI graph: {s}"),
            LowerError::UnsupportedNode(s) => write!(f, "unsupported ComfyUI node: {s}"),
        }
    }
}

fn node_class(node: &Value) -> &str {
    node.get("class_type").and_then(|v| v.as_str()).unwrap_or("")
}

fn node_inputs(node: &Value) -> Option<&Map<String, Value>> {
    node.get("inputs").and_then(|v| v.as_object())
}

fn link_target(inputs: &Map<String, Value>, key: &str) -> Option<String> {
    let arr = inputs.get(key)?.as_array()?;
    let id = arr.first()?;
    if let Some(s) = id.as_str() {
        Some(s.to_string())
    } else if let Some(n) = id.as_u64() {
        Some(n.to_string())
    } else {
        None
    }
}

fn str_input(inputs: &Map<String, Value>, key: &str, default: &str) -> String {
    inputs
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn resolve_primitive<'a>(
    prompt: &'a Map<String, Value>,
    inputs: &'a Map<String, Value>,
    key: &str,
) -> Option<&'a Value> {
    let mut cur = inputs.get(key)?;
    for _ in 0..4 {
        let Some(arr) = cur.as_array() else {
            return Some(cur);
        };
        let target_id = arr
            .first()
            .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string())))?;
        let node = prompt.get(&target_id)?;
        let cls = node_class(node);
        if !matches!(
            cls,
            "PrimitiveStringMultiline"
                | "PrimitiveString"
                | "PrimitiveInt"
                | "PrimitiveFloat"
                | "PrimitiveBoolean"
                | "PrimitiveNode"
                | "Reroute"
        ) {
            return None;
        }
        let n_inp = node_inputs(node)?;
        cur = n_inp
            .get("value")
            .or_else(|| n_inp.get("string"))
            .or_else(|| n_inp.get("text"))
            .or_else(|| n_inp.values().next())?;
    }
    None
}

fn resolve_str_input(
    prompt: &Map<String, Value>,
    inputs: &Map<String, Value>,
    key: &str,
    default: &str,
) -> String {
    resolve_primitive(prompt, inputs, key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn resolve_f32_input(
    prompt: &Map<String, Value>,
    inputs: &Map<String, Value>,
    key: &str,
    default: f32,
) -> f32 {
    resolve_primitive(prompt, inputs, key)
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

fn resolve_u64_input(
    prompt: &Map<String, Value>,
    inputs: &Map<String, Value>,
    key: &str,
    default: u64,
) -> u64 {
    resolve_primitive(prompt, inputs, key)
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|x| x.max(0) as u64)))
        .unwrap_or(default)
}

fn f32_input(inputs: &Map<String, Value>, key: &str, default: f32) -> f32 {
    inputs
        .get(key)
        .and_then(|v| v.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

fn resolve_load_image(prompt: &Map<String, Value>, start_id: &str) -> Result<String, LowerError> {
    let mut cur = start_id.to_string();
    for _ in 0..8 {
        let node = prompt
            .get(&cur)
            .ok_or_else(|| LowerError::InvalidGraph(format!("missing node {cur}")))?;
        let cls = node_class(node);
        let inp = node_inputs(node)
            .ok_or_else(|| LowerError::InvalidGraph(format!("{cls} {cur} missing inputs")))?;
        match cls {
            "LoadImage" | "LoadImageMask" => {
                let img = str_input(inp, "image", "");
                if img.is_empty() {
                    return Err(LowerError::InvalidGraph(format!(
                        "{cls} {cur} has empty image"
                    )));
                }
                return Ok(img);
            }
            "ImageScaleToTotalPixels"
            | "ImageScale"
            | "ImageScaleBy"
            | "ResizeImageMaskNode"
            | "Reroute" => {
                cur = link_target(inp, "image")
                    .or_else(|| link_target(inp, "input"))
                    .ok_or_else(|| {
                        LowerError::InvalidGraph(format!("{cls} {cur} missing image link"))
                    })?;
            }
            other => return Err(LowerError::UnsupportedNode(other.to_string())),
        }
    }
    Err(LowerError::InvalidGraph("image chain exceeded depth 8".into()))
}

/// Walk upstream from a pixel input (e.g. `VAEEncode.pixels`) looking for an explicit
/// `ImageScale` / `ResizeImageMaskNode` target size. Returns `None` when the chain goes
/// directly to `LoadImage` (in which case `execute_lowered_job` reads the actual file size).
fn resolve_image_scale_dims(prompt: &Map<String, Value>, start_id: &str) -> Option<(u32, u32)> {
    let mut cur = start_id.to_string();
    for _ in 0..8 {
        let node = prompt.get(&cur)?;
        let cls = node_class(node);
        let inp = node_inputs(node)?;
        match cls {
            "ImageScale" | "ResizeImageMaskNode" => {
                let w = resolve_u64_input(prompt, inp, "width", 0) as u32;
                let h = resolve_u64_input(prompt, inp, "height", 0) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
                cur = link_target(inp, "image").or_else(|| link_target(inp, "input"))?;
            }
            "ImageScaleToTotalPixels" | "ImageScaleBy" | "Reroute" => {
                cur = link_target(inp, "image").or_else(|| link_target(inp, "input"))?;
            }
            _ => return None,
        }
    }
    None
}

/// Parse pixel dimensions `(width, height)` from raw PNG, JPEG, or WebP bytes without
/// external image-decoding dependencies.
fn parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature + 4-byte length + "IHDR" + 4-byte BE width + 4-byte BE height
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return (w > 0 && h > 0).then_some((w, h));
    }

    // JPEG: SOI (FF D8), scan segments until SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 4 <= bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
                continue;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof && seg_len >= 7 {
                let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                return (w > 0 && h > 0).then_some((w, h));
            }
            i += seg_len;
        }
    }

    // WebP: RIFF <size> WEBP <VP8X | VP8L | VP8 >
    if bytes.len() >= 30 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        match &bytes[12..16] {
            b"VP8X" => {
                let w = 1 + (bytes[24] as u32 | ((bytes[25] as u32) << 8) | ((bytes[26] as u32) << 16));
                let h = 1 + (bytes[27] as u32 | ((bytes[28] as u32) << 8) | ((bytes[29] as u32) << 16));
                return Some((w, h));
            }
            b"VP8L" if bytes[20] == 0x2F => {
                let b0 = bytes[21] as u32;
                let b1 = bytes[22] as u32;
                let b2 = bytes[23] as u32;
                let b3 = bytes[24] as u32;
                let w = 1 + (b0 | ((b1 & 0x3F) << 8));
                let h = 1 + (((b1 & 0xC0) >> 6) | (b2 << 2) | ((b3 & 0x0F) << 10));
                return Some((w, h));
            }
            b"VP8 " if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A => {
                let w = (u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF) as u32;
                let h = (u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF) as u32;
                return (w > 0 && h > 0).then_some((w, h));
            }
            _ => {}
        }
    }

    None
}

struct ConditioningInfo {
    text: String,
    refs: Vec<String>,
    is_qwen_edit: bool,
    is_zero_out: bool,
}

fn resolve_conditioning(
    prompt: &Map<String, Value>,
    node_id: &str,
    slot_hint: u64,
) -> Result<ConditioningInfo, LowerError> {
    let node = prompt
        .get(node_id)
        .ok_or_else(|| LowerError::InvalidGraph(format!("missing node {node_id}")))?;
    let cls = node_class(node);
    let inp = node_inputs(node)
        .ok_or_else(|| LowerError::InvalidGraph(format!("node {node_id} missing inputs")))?;
    match cls {
        "TextEncodeQwenImageEditPlus" | "TextEncodeQwenImageEdit" => {
            let text = resolve_str_input(prompt, inp, "prompt", "");
            let mut refs = Vec::new();
            for key in ["image1", "image2", "image3", "image"] {
                if let Some(img_id) = link_target(inp, key) {
                    refs.push(resolve_load_image(prompt, &img_id)?);
                }
            }
            Ok(ConditioningInfo {
                text,
                refs,
                is_qwen_edit: true,
                is_zero_out: false,
            })
        }
        "CLIPTextEncode" => Ok(ConditioningInfo {
            text: resolve_str_input(prompt, inp, "text", ""),
            refs: Vec::new(),
            is_qwen_edit: false,
            is_zero_out: false,
        }),
        "FluxGuidance" => {
            let cond_id = link_target(inp, "conditioning")
                .ok_or_else(|| LowerError::InvalidGraph("FluxGuidance missing conditioning link".into()))?;
            resolve_conditioning(prompt, &cond_id, 0)
        }
        "WanImageToVideo" => {
            let key = if slot_hint == 1 { "negative" } else { "positive" };
            let cond_id = link_target(inp, key)
                .ok_or_else(|| LowerError::InvalidGraph(format!("WanImageToVideo missing {key} link")))?;
            resolve_conditioning(prompt, &cond_id, 0)
        }
        "ConditioningZeroOut" => Ok(ConditioningInfo {
            text: String::new(),
            refs: Vec::new(),
            is_qwen_edit: false,
            is_zero_out: true,
        }),
        other => Err(LowerError::UnsupportedNode(other.to_string())),
    }
}

#[derive(Default)]
struct ModelChain {
    raw_name: String,
    shift: Option<f32>,
    cfg_norm_strength: Option<f32>,
    lora: Option<String>,
    lora_strength: Option<f32>,
}

fn resolve_model_chain(
    prompt: &Map<String, Value>,
    start_id: &str,
) -> Result<ModelChain, LowerError> {
    let mut chain = ModelChain::default();
    let mut cur = start_id.to_string();
    for _ in 0..16 {
        let node = prompt
            .get(&cur)
            .ok_or_else(|| LowerError::InvalidGraph(format!("missing model node {cur}")))?;
        let cls = node_class(node);
        let inp = node_inputs(node)
            .ok_or_else(|| LowerError::InvalidGraph(format!("node {cur} missing inputs")))?;
        match cls {
            "UNETLoader" => {
                chain.raw_name = str_input(inp, "unet_name", "");
                return Ok(chain);
            }
            "CheckpointLoaderSimple" => {
                chain.raw_name = str_input(inp, "ckpt_name", "");
                return Ok(chain);
            }
            "ModelSamplingAuraFlow" | "ModelSamplingSD3" | "ModelSamplingFlux" => {
                chain.shift = Some(f32_input(inp, "shift", 3.1));
                cur = link_target(inp, "model")
                    .ok_or_else(|| LowerError::InvalidGraph(format!("{cls} missing model link")))?;
            }
            "CFGNorm" => {
                chain.cfg_norm_strength = Some(f32_input(inp, "strength", 1.0));
                cur = link_target(inp, "model")
                    .ok_or_else(|| LowerError::InvalidGraph("CFGNorm missing model link".into()))?;
            }
            "LoraLoader" | "LoraLoaderModelOnly" => {
                let name = str_input(inp, "lora_name", "");
                if !name.is_empty() {
                    chain.lora = Some(name);
                    chain.lora_strength = Some(f32_input(inp, "strength_model", 1.0));
                }
                cur = link_target(inp, "model")
                    .ok_or_else(|| LowerError::InvalidGraph(format!("{cls} missing model link")))?;
            }
            other => return Err(LowerError::UnsupportedNode(other.to_string())),
        }
    }
    Err(LowerError::InvalidGraph("model chain exceeded depth 16".into()))
}

fn map_model_name(raw_name: &str, is_edit: bool, is_video: bool) -> String {
    let lower = raw_name.to_ascii_lowercase();
    if is_video || lower.contains("wan") {
        "wan2.1-i2v-14b-turbo:latest".to_string()
    } else if lower.contains("qwen") && (lower.contains("edit") || is_edit) {
        "qwen-image-edit:latest".to_string()
    } else if lower.contains("qwen") {
        "qwen-image:latest".to_string()
    } else if lower.contains("flux") {
        "flux:latest".to_string()
    } else if is_edit {
        "qwen-image-edit:latest".to_string()
    } else {
        "qwen-image:latest".to_string()
    }
}

/// Lower a ComfyUI API workflow JSON into a native `runbare` image/video job.
pub fn lower_comfy_graph(prompt: &Map<String, Value>) -> Result<LoweredImageJob, LowerError> {
    // 1. Find terminal SaveImage / SaveImageAdvanced / PreviewImage / ImageCompare / PreviewAny / SaveVideo / VHS_VideoCombine node
    let (save_id, save_node) = prompt
        .iter()
        .find(|(_, v)| {
            matches!(
                node_class(v),
                "SaveImage"
                    | "SaveImageAdvanced"
                    | "PreviewImage"
                    | "ImageCompare"
                    | "PreviewAny"
                    | "SaveVideo"
                    | "VHS_VideoCombine"
            )
        })
        .ok_or_else(|| {
            LowerError::UnsupportedNode("no SaveImage/PreviewImage/SaveVideo terminal node".into())
        })?;
    let save_cls = node_class(save_node);
    let mut is_video = matches!(save_cls, "SaveVideo" | "VHS_VideoCombine");
    let save_inp = node_inputs(save_node)
        .ok_or_else(|| LowerError::InvalidGraph("Save node missing inputs".into()))?;
    let filename_prefix = resolve_str_input(prompt, save_inp, "filename_prefix", "ComfyUI");

    // 2. Follow images/video -> (optional CreateVideo) -> VAEDecode -> samples -> KSampler
    let mut upstream_id = link_target(save_inp, "images")
        .or_else(|| link_target(save_inp, "video"))
        .or_else(|| link_target(save_inp, "image_a"))
        .or_else(|| link_target(save_inp, "source"))
        .ok_or_else(|| LowerError::InvalidGraph("Save node missing images/video link".into()))?;
    if let Some(u) = prompt.get(&upstream_id) {
        if node_class(u) == "CreateVideo" {
            is_video = true;
            if let Some(ci) = node_inputs(u) {
                upstream_id = link_target(ci, "images")
                    .ok_or_else(|| LowerError::InvalidGraph("CreateVideo missing images link".into()))?;
            }
        }
    }
    let dec_node = prompt
        .get(&upstream_id)
        .ok_or_else(|| LowerError::InvalidGraph(format!("missing node {upstream_id}")))?;
    if node_class(dec_node) != "VAEDecode" {
        return Err(LowerError::UnsupportedNode(node_class(dec_node).to_string()));
    }
    let dec_inp = node_inputs(dec_node)
        .ok_or_else(|| LowerError::InvalidGraph("VAEDecode missing inputs".into()))?;
    let ks_id = link_target(dec_inp, "samples")
        .ok_or_else(|| LowerError::InvalidGraph("VAEDecode missing samples link".into()))?;
    let ks_node = prompt
        .get(&ks_id)
        .ok_or_else(|| LowerError::InvalidGraph(format!("missing node {ks_id}")))?;
    let ks_cls = node_class(ks_node);
    if !matches!(ks_cls, "KSampler" | "KSamplerAdvanced") {
        return Err(LowerError::UnsupportedNode(ks_cls.to_string()));
    }
    let ks_inp = node_inputs(ks_node)
        .ok_or_else(|| LowerError::InvalidGraph("KSampler missing inputs".into()))?;

    // 3. Sampler params (supports linked PrimitiveInt/PrimitiveFloat/PrimitiveString)
    let steps = resolve_u64_input(prompt, ks_inp, "steps", 20) as u32;
    let cfg_scale = resolve_f32_input(prompt, ks_inp, "cfg", 4.0);
    let seed = resolve_u64_input(
        prompt,
        ks_inp,
        "seed",
        resolve_u64_input(prompt, ks_inp, "noise_seed", 0),
    );
    let sampler = resolve_str_input(prompt, ks_inp, "sampler_name", "euler");
    let scheduler = resolve_str_input(prompt, ks_inp, "scheduler", "simple");
    let denoise = resolve_f32_input(prompt, ks_inp, "denoise", 1.0);

    // 4. Model chain
    let model_id = link_target(ks_inp, "model")
        .ok_or_else(|| LowerError::InvalidGraph("KSampler missing model link".into()))?;
    let model_chain = resolve_model_chain(prompt, &model_id)?;

    // 5. Positive & negative conditioning
    let pos_id = link_target(ks_inp, "positive")
        .ok_or_else(|| LowerError::InvalidGraph("KSampler missing positive link".into()))?;
    let pos_slot = ks_inp
        .get("positive")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(1))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let pos_cond = resolve_conditioning(prompt, &pos_id, pos_slot)?;
    let neg_cond = if let Some(neg_id) = link_target(ks_inp, "negative") {
        let neg_slot = ks_inp
            .get("negative")
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(1))
            .and_then(|v| v.as_u64())
            .unwrap_or(1);
        resolve_conditioning(prompt, &neg_id, neg_slot)?
    } else {
        ConditioningInfo {
            text: String::new(),
            refs: Vec::new(),
            is_qwen_edit: false,
            is_zero_out: false,
        }
    };

    // 6. Latent image (EmptySD3LatentImage / EmptyLatentImage / VAEEncode / WanImageToVideo / EmptyHunyuanLatentVideo)
    let lat_id = link_target(ks_inp, "latent_image")
        .ok_or_else(|| LowerError::InvalidGraph("KSampler missing latent_image link".into()))?;
    let lat_node = prompt
        .get(&lat_id)
        .ok_or_else(|| LowerError::InvalidGraph(format!("missing node {lat_id}")))?;
    let lat_cls = node_class(lat_node);
    let lat_inp = node_inputs(lat_node)
        .ok_or_else(|| LowerError::InvalidGraph("latent node missing inputs".into()))?;

    let width: u32;
    let height: u32;
    let mut num_frames = 1u32;
    let mut ref_filenames = pos_cond.refs;
    match lat_cls {
        "EmptySD3LatentImage" | "EmptyLatentImage" => {
            width = resolve_u64_input(prompt, lat_inp, "width", 1024) as u32;
            height = resolve_u64_input(prompt, lat_inp, "height", 1024) as u32;
        }
        "WanImageToVideo" | "EmptyHunyuanLatentVideo" => {
            is_video = true;
            width = resolve_u64_input(prompt, lat_inp, "width", 832) as u32;
            height = resolve_u64_input(prompt, lat_inp, "height", 480) as u32;
            num_frames = resolve_u64_input(prompt, lat_inp, "length", 81) as u32;
            if let Some(img_id) = link_target(lat_inp, "start_image") {
                let img_name = resolve_load_image(prompt, &img_id)?;
                if ref_filenames.is_empty() {
                    ref_filenames.push(img_name);
                }
            }
        }
        "VAEEncode" => {
            let img_id = link_target(lat_inp, "pixels")
                .ok_or_else(|| LowerError::InvalidGraph("VAEEncode missing pixels link".into()))?;
            let img_name = resolve_load_image(prompt, &img_id)?;
            if let Some((w, h)) = resolve_image_scale_dims(prompt, &img_id) {
                width = w;
                height = h;
            } else {
                // Inherit actual pixel dimensions from the encoded input image at execution time.
                width = 0;
                height = 0;
            }
            if ref_filenames.is_empty() {
                ref_filenames.push(img_name);
            } else if ref_filenames[0] != img_name {
                ref_filenames.insert(0, img_name);
            }
        }
        other => return Err(LowerError::UnsupportedNode(other.to_string())),
    }

    let is_edit = !is_video && (pos_cond.is_qwen_edit || !ref_filenames.is_empty());
    let model = map_model_name(&model_chain.raw_name, is_edit, is_video);

    Ok(LoweredImageJob {
        save_node_id: save_id.clone(),
        filename_prefix,
        is_edit,
        is_video,
        num_frames,
        model,
        prompt: pos_cond.text,
        negative_prompt: neg_cond.text,
        width,
        height,
        steps,
        cfg_scale,
        seed,
        sampler,
        scheduler,
        shift: model_chain.shift.unwrap_or(3.1),
        denoise,
        cfg_norm_strength: model_chain.cfg_norm_strength,
        lora: model_chain.lora,
        lora_strength: model_chain.lora_strength,
        neg_use_refs: !neg_cond.refs.is_empty(),
        neg_zero_out: neg_cond.is_zero_out,
        ref_filenames,
    })
}

// ============================================================================
// Background Worker (Executes Queued Native Jobs via bared Shims)
// ============================================================================

async fn comfy_worker_loop(state: ComfyState) {
    loop {
        let next_job = {
            let mut pend = state.inner.queue_pending.lock().await;
            pend.pop_front()
        };
        let Some(job) = next_job else {
            state.inner.notify_worker.notified().await;
            continue;
        };

        state.inner.interrupt_flag.store(false, Ordering::SeqCst);
        {
            let mut run = state.inner.queue_running.lock().await;
            *run = Some(job.clone());
        }
        state.emit_status().await;
        state.emit_ws(
            "execution_start",
            json!({ "prompt_id": job.prompt_id }),
        );
        state.emit_ws(
            "executing",
            json!({ "node": job.lowered.save_node_id, "prompt_id": job.prompt_id }),
        );

        let result = execute_lowered_job(&state, &job).await;
        {
            let mut run = state.inner.queue_running.lock().await;
            *run = None;
        }

        match result {
            Ok((filename, usage)) => {
                let node_output = if job.lowered.is_video {
                    json!({
                        "gifs": [{
                            "filename": filename,
                            "subfolder": "",
                            "type": "output",
                            "format": "video/mp4"
                        }],
                        "videos": [{
                            "filename": filename,
                            "subfolder": "",
                            "type": "output",
                            "format": "video/mp4"
                        }]
                    })
                } else {
                    json!({
                        "images": [{
                            "filename": filename,
                            "subfolder": "",
                            "type": "output"
                        }]
                    })
                };
                let outputs = json!({
                    job.lowered.save_node_id.clone(): node_output
                });
                let hist_entry = json!({
                    "prompt": [job.number, job.prompt_id, job.prompt, { "client_id": job.client_id }, [job.lowered.save_node_id]],
                    "outputs": outputs,
                    "status": {
                        "status_str": "success",
                        "completed": true,
                        "messages": [["execution_success", { "prompt_id": job.prompt_id }]]
                    },
                    "usage": usage
                });
                state
                    .inner
                    .history
                    .lock()
                    .await
                    .insert(job.prompt_id.clone(), hist_entry);
                state.emit_ws(
                    "executed",
                    json!({
                        "node": job.lowered.save_node_id,
                        "output": node_output,
                        "prompt_id": job.prompt_id
                    }),
                );
                state.emit_ws(
                    "executing",
                    json!({ "node": Value::Null, "prompt_id": job.prompt_id }),
                );
            }
            Err(err_msg) => {
                warn!(prompt_id = %job.prompt_id, error = %err_msg, "comfy native job failed");
                let hist_entry = json!({
                    "prompt": [job.number, job.prompt_id, job.prompt, { "client_id": job.client_id }, [job.lowered.save_node_id]],
                    "outputs": {},
                    "status": {
                        "status_str": "error",
                        "completed": false,
                        "messages": [["execution_error", { "prompt_id": job.prompt_id, "exception_message": err_msg }]]
                    }
                });
                state
                    .inner
                    .history
                    .lock()
                    .await
                    .insert(job.prompt_id.clone(), hist_entry);
                state.emit_ws(
                    "execution_error",
                    json!({
                        "prompt_id": job.prompt_id,
                        "node_id": job.lowered.save_node_id,
                        "exception_message": err_msg
                    }),
                );
            }
        }
        state.emit_status().await;
    }
}

async fn execute_lowered_job(
    state: &ComfyState,
    job: &QueuedPrompt,
) -> Result<(String, Value), String> {
    // Evict managed fallback ComfyUI before booting a native GPU shim (zero OOM guarantee)
    state.evict_fallback_comfy().await;
    let j = &job.lowered;
    let resolved_model = resolve_model_for_proxy(&state.proxy, &j.model, false).await;
    let vm = ensure_vm_running(&state.proxy, &resolved_model)
        .await
        .map_err(|(_, m)| m)?;
    state.proxy.metrics.on_request_start(&vm.id);

    // Load & base64-encode reference images from input_dir
    let mut b64_refs = Vec::with_capacity(j.ref_filenames.len());
    let mut first_ref_dims: Option<(u32, u32)> = None;
    for (idx, fname) in j.ref_filenames.iter().enumerate() {
        let path = safe_join(&state.input_dir, fname)
            .ok_or_else(|| format!("invalid reference image path: {fname}"))?;
        let bytes = tokio::fs::read(&path)
            .await
            .map_err(|e| format!("failed to read input image {}: {e}", path.display()))?;
        if idx == 0 {
            first_ref_dims = parse_image_dimensions(&bytes);
        }
        b64_refs.push(base64::engine::general_purpose::STANDARD.encode(&bytes));
    }

    let (out_width, out_height) = if j.width > 0 && j.height > 0 {
        (j.width, j.height)
    } else if let Some((w, h)) = first_ref_dims {
        (w, h)
    } else {
        (1024, 1024)
    };

    let endpoint_path = if j.is_video {
        "/v1/videos"
    } else if j.is_edit {
        "/v1/images/edits"
    } else {
        "/v1/images/generations"
    };
    let mut payload = json!({
        "model": resolved_model,
        "prompt": j.prompt,
        "negative_prompt": j.negative_prompt,
        "size": format!("{out_width}x{out_height}"),
        "steps": j.steps,
        "cfg_scale": j.cfg_scale,
        "seed": j.seed,
        "sampler": j.sampler,
        "scheduler": j.scheduler,
        "shift": j.shift,
        "denoise": j.denoise,
    });
    if j.is_video {
        payload["frames"] = json!(j.num_frames);
        payload["num_frames"] = json!(j.num_frames);
        if let Some(first) = b64_refs.first() {
            payload["input_reference"] = json!(first);
            payload["image"] = json!(first);
        }
    } else if !b64_refs.is_empty() {
        payload["images"] = json!(b64_refs);
        payload["neg_use_refs"] = json!(j.neg_use_refs);
        if j.neg_zero_out {
            payload["neg_zero_out"] = json!(true);
        }
    }
    if let Some(cn) = j.cfg_norm_strength {
        payload["cfg_norm"] = json!(cn);
    }
    if let Some(ref lora) = j.lora {
        payload["lora"] = json!(lora);
        if let Some(ls) = j.lora_strength {
            payload["lora_strength"] = json!(ls);
        }
    }

    let url = format!("{}{}", vm.endpoint, endpoint_path);
    let total_steps = j.steps.max(1);
    state.emit_ws(
        "progress",
        json!({
            "value": 0,
            "max": total_steps,
            "prompt_id": job.prompt_id,
            "node": job.lowered.save_node_id
        }),
    );
    let progress_stop = Arc::new(AtomicBool::new(false));
    let progress_stop_bg = Arc::clone(&progress_stop);
    let progress_state = state.clone();
    let progress_pid = job.prompt_id.clone();
    let progress_node = job.lowered.save_node_id.clone();
    let progress_task = tokio::spawn(async move {
        let mut step: u32 = 0;
        let max_tick = total_steps.saturating_sub(1).max(1);
        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(2));
        ticker.tick().await;
        while !progress_stop_bg.load(Ordering::Relaxed) {
            ticker.tick().await;
            if progress_stop_bg.load(Ordering::Relaxed) {
                break;
            }
            if step < max_tick {
                step += 1;
                progress_state.emit_ws(
                    "progress",
                    json!({
                        "value": step,
                        "max": total_steps,
                        "prompt_id": progress_pid,
                        "node": progress_node
                    }),
                );
            }
        }
    });

    let resp = state.proxy.http.post(&url).json(&payload).send().await;
    progress_stop.store(true, Ordering::Relaxed);
    progress_task.abort();
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            state.proxy.metrics.on_request_end(&vm.id, None);
            return Err(format!("upstream shim error: {e}"));
        }
    };
    if !resp.status().is_success() {
        let st = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        state.proxy.metrics.on_request_end(&vm.id, None);
        return Err(format!("upstream shim returned {st}: {txt}"));
    }
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            state.proxy.metrics.on_request_end(&vm.id, None);
            return Err(format!("invalid JSON from upstream shim: {e}"));
        }
    };

    if j.is_video {
        // OpenAI /v1/videos async job flow: poll GET /v1/videos/{id}, then download /content MP4
        let vid_id = match body["id"].as_str() {
            Some(id) if !id.is_empty() => id.to_string(),
            _ => {
                state.proxy.metrics.on_request_end(&vm.id, None);
                return Err("upstream /v1/videos response missing job id".to_string());
            }
        };
        let status_url = format!("{}/v1/videos/{}", vm.endpoint.trim_end_matches('/'), vid_id);
        let final_meta = loop {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            let sr = match state.proxy.http.get(&status_url).send().await {
                Ok(r) => r,
                Err(e) => {
                    state.proxy.metrics.on_request_end(&vm.id, None);
                    return Err(format!("failed polling video job {vid_id}: {e}"));
                }
            };
            let meta: Value = sr.json().await.unwrap_or_else(|_| json!({}));
            if let Some(pct) = meta["progress"].as_u64() {
                state.emit_ws(
                    "progress",
                    json!({
                        "value": pct.min(100),
                        "max": 100,
                        "prompt_id": job.prompt_id,
                        "node": job.lowered.save_node_id
                    }),
                );
            }
            match meta["status"].as_str().unwrap_or("") {
                "completed" => break meta,
                "failed" => {
                    state.proxy.metrics.on_request_end(&vm.id, None);
                    let msg = meta["error"]["message"]
                        .as_str()
                        .unwrap_or("video generation failed");
                    return Err(format!("video job {vid_id} failed: {msg}"));
                }
                _ => {}
            }
        };
        let content_url = format!("{}/v1/videos/{}/content", vm.endpoint.trim_end_matches('/'), vid_id);
        let cr = state.proxy.http.get(&content_url).send().await;
        state.proxy.metrics.on_request_end(&vm.id, None);
        let cr = cr.map_err(|e| format!("failed downloading video {vid_id}: {e}"))?;
        if !cr.status().is_success() {
            return Err(format!("video content download returned {}", cr.status()));
        }
        let mp4_bytes = cr
            .bytes()
            .await
            .map_err(|e| format!("failed reading video bytes: {e}"))?;
        let prefix = sanitize_filename_prefix(&j.filename_prefix);
        let out_name = format!("{prefix}_{:05}_.mp4", job.number);
        let out_path = state.output_dir.join(&out_name);
        tokio::fs::write(&out_path, &mp4_bytes)
            .await
            .map_err(|e| format!("failed to write output MP4: {e}"))?;
        info!(prompt_id = %job.prompt_id, file = %out_name, bytes = mp4_bytes.len(), "comfy native video job completed");
        return Ok((out_name, final_meta));
    }

    state.proxy.metrics.on_request_end(&vm.id, None);
    state.emit_ws(
        "progress",
        json!({
            "value": total_steps,
            "max": total_steps,
            "prompt_id": job.prompt_id,
            "node": job.lowered.save_node_id
        }),
    );
    let b64 = body["data"][0]["b64_json"]
        .as_str()
        .ok_or_else(|| "upstream response missing data[0].b64_json".to_string())?;
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("failed to decode b64_json: {e}"))?;

    let prefix = sanitize_filename_prefix(&j.filename_prefix);
    let out_name = format!("{prefix}_{:05}_.png", job.number);
    let out_path = state.output_dir.join(&out_name);
    tokio::fs::write(&out_path, &png_bytes)
        .await
        .map_err(|e| format!("failed to write output PNG: {e}"))?;
    info!(prompt_id = %job.prompt_id, file = %out_name, bytes = png_bytes.len(), "comfy native job completed");
    Ok((out_name, body.get("usage").cloned().unwrap_or(Value::Null)))
}

// ============================================================================
// HTTP & WebSocket Handlers
// ============================================================================

#[derive(Deserialize)]
struct PromptRequest {
    prompt: Map<String, Value>,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    prompt_id: Option<String>,
}

async fn post_prompt(State(state): State<ComfyState>, Json(req): Json<PromptRequest>) -> Response {
    match lower_comfy_graph(&req.prompt) {
        Ok(lowered) => {
            let prompt_id = req
                .prompt_id
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let number = state.inner.next_number.fetch_add(1, Ordering::SeqCst);
            let job = QueuedPrompt {
                number,
                prompt_id: prompt_id.clone(),
                client_id: req.client_id.unwrap_or_default(),
                prompt: req.prompt,
                lowered,
            };
            state.inner.queue_pending.lock().await.push_back(job);
            state.inner.notify_worker.notify_one();
            state.emit_status().await;
            (
                StatusCode::OK,
                Json(json!({
                    "prompt_id": prompt_id,
                    "number": number,
                    "node_errors": {}
                })),
            )
                .into_response()
        }
        Err(LowerError::UnsupportedNode(reason)) => {
            if let Some((svc_name, fb)) = state.resolve_fallback() {
                info!(reason = %reason, service = ?svc_name, fallback = %fb, "evicting native VMs and proxying long-tail ComfyUI workflow to scale-to-zero fallback");
                state.evict_native_vms().await;
                let client_id = req.client_id.unwrap_or_default();
                // Sync any locally uploaded input images referenced by this prompt to fallback ComfyUI
                sync_inputs_to_fallback(&state, &fb, &req.prompt).await;
                let url = format!("{}/prompt", fb.trim_end_matches('/'));
                let body = json!({
                    "prompt": req.prompt,
                    "client_id": client_id
                });
                return match state.proxy.http.post(&url).json(&body).send().await {
                    Ok(r) => {
                        let st = StatusCode::from_u16(r.status().as_u16())
                            .unwrap_or(StatusCode::BAD_GATEWAY);
                        if st.is_success() {
                            state.ensure_fallback_ws_relay(fb, client_id);
                        }
                        let txt = r.text().await.unwrap_or_default();
                        (st, [(header::CONTENT_TYPE, "application/json")], txt).into_response()
                    }
                    Err(e) => (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({ "error": { "type": "fallback_error", "message": e.to_string() } })),
                    )
                        .into_response(),
                };
            }
            (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {
                        "type": "unsupported_node",
                        "message": format!("Workflow uses unsupported node ({reason}) and no --comfy-fallback is configured")
                    },
                    "node_errors": {}
                })),
            )
                .into_response()
        }
        Err(LowerError::InvalidGraph(msg)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": { "type": "invalid_prompt", "message": msg },
                "node_errors": {}
            })),
        )
            .into_response(),
    }
}

async fn get_prompt_status(State(state): State<ComfyState>) -> Json<Value> {
    let running = state.inner.queue_running.lock().await.is_some() as usize;
    let pending = state.inner.queue_pending.lock().await.len();
    let mut total = running + pending;
    if let Some(fb) = state.resolve_active_fallback().await {
        let url = format!("{}/prompt", fb.trim_end_matches('/'));
        if let Ok(Ok(r)) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            state.proxy.http.get(&url).send(),
        )
        .await
        {
            if let Ok(v) = r.json::<Value>().await {
                if let Some(fb_rem) = v["exec_info"]["queue_remaining"].as_u64() {
                    total += fb_rem as usize;
                }
            }
        }
    }
    Json(json!({ "exec_info": { "queue_remaining": total } }))
}

fn format_queue_item(job: &QueuedPrompt) -> Value {
    json!([
        job.number,
        job.prompt_id,
        job.prompt,
        { "client_id": job.client_id },
        [job.lowered.save_node_id]
    ])
}

async fn get_queue(State(state): State<ComfyState>) -> Json<Value> {
    let mut running: Vec<Value> = state
        .inner
        .queue_running
        .lock()
        .await
        .iter()
        .map(format_queue_item)
        .collect();
    let mut pending: Vec<Value> = state
        .inner
        .queue_pending
        .lock()
        .await
        .iter()
        .map(format_queue_item)
        .collect();
    if let Some(fb) = state.resolve_active_fallback().await {
        let url = format!("{}/queue", fb.trim_end_matches('/'));
        if let Ok(Ok(r)) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            state.proxy.http.get(&url).send(),
        )
        .await
        {
            if let Ok(v) = r.json::<Value>().await {
                if let Some(arr) = v["queue_running"].as_array() {
                    running.extend(arr.iter().cloned());
                }
                if let Some(arr) = v["queue_pending"].as_array() {
                    pending.extend(arr.iter().cloned());
                }
            }
        }
    }
    Json(json!({ "queue_running": running, "queue_pending": pending }))
}

#[derive(Deserialize)]
struct QueuePost {
    #[serde(default)]
    clear: bool,
    #[serde(default)]
    delete: Vec<String>,
}

async fn post_queue(State(state): State<ComfyState>, Json(req): Json<QueuePost>) -> StatusCode {
    let mut pend = state.inner.queue_pending.lock().await;
    if req.clear {
        pend.clear();
    }
    if !req.delete.is_empty() {
        pend.retain(|j| !req.delete.contains(&j.prompt_id));
    }
    drop(pend);
    state.emit_status().await;
    StatusCode::OK
}

async fn get_history_all(State(state): State<ComfyState>) -> Json<Value> {
    let mut merged: Map<String, Value> = state
        .inner
        .history
        .lock()
        .await
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if let Some(fb) = state.resolve_active_fallback().await {
        let url = format!("{}/history", fb.trim_end_matches('/'));
        if let Ok(Ok(r)) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            state.proxy.http.get(&url).send(),
        )
        .await
        {
            if let Ok(Value::Object(fb_map)) = r.json::<Value>().await {
                for (k, v) in fb_map {
                    merged.entry(k).or_insert(v);
                }
            }
        }
    }
    Json(Value::Object(merged))
}

async fn get_history_one(
    State(state): State<ComfyState>,
    AxumPath(prompt_id): AxumPath<String>,
) -> Response {
    if let Some(entry) = state.inner.history.lock().await.get(&prompt_id).cloned() {
        return Json(json!({ prompt_id: entry })).into_response();
    }
    if let Some(fb) = state.resolve_active_fallback().await {
        let url = format!("{}/history/{prompt_id}", fb.trim_end_matches('/'));
        if let Ok(Ok(r)) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            state.proxy.http.get(&url).send(),
        )
        .await
        {
            let st = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::OK);
            let txt = r.text().await.unwrap_or_else(|_| "{}".into());
            return (st, [(header::CONTENT_TYPE, "application/json")], txt).into_response();
        }
    }
    Json(json!({})).into_response()
}

#[derive(Deserialize)]
struct HistoryPost {
    #[serde(default)]
    clear: bool,
    #[serde(default)]
    delete: Vec<String>,
}

async fn post_history(State(state): State<ComfyState>, Json(req): Json<HistoryPost>) -> StatusCode {
    let mut hist = state.inner.history.lock().await;
    if req.clear {
        hist.clear();
    }
    for id in req.delete {
        hist.remove(&id);
    }
    StatusCode::OK
}

async fn upload_image(
    State(state): State<ComfyState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let boundary = match multer::parse_boundary(ct) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": format!("invalid multipart boundary: {e}") })),
            )
                .into_response();
        }
    };
    let stream = futures_util::stream::once(async move { Ok::<_, std::io::Error>(body) });
    let mut mp = multer::Multipart::new(stream, boundary);

    let mut filename = format!("upload_{}.png", Uuid::new_v4().simple());
    let mut subfolder = String::new();
    let mut img_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "image" => {
                if let Some(f) = field.file_name() {
                    if !f.is_empty() {
                        filename = f.to_string();
                    }
                }
                if let Ok(b) = field.bytes().await {
                    img_bytes = Some(b.to_vec());
                }
            }
            "subfolder" => {
                if let Ok(s) = field.text().await {
                    subfolder = s;
                }
            }
            _ => {}
        }
    }

    let Some(bytes) = img_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "missing image field" })),
        )
            .into_response();
    };
    let rel = if subfolder.is_empty() {
        filename.clone()
    } else {
        format!("{subfolder}/{filename}")
    };
    let Some(dst) = safe_join(&state.input_dir, &rel) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid filename or subfolder" })),
        )
            .into_response();
    };
    if let Some(parent) = dst.parent() {
        let _ = tokio::fs::create_dir_all(parent).await;
    }
    if let Err(e) = tokio::fs::write(&dst, &bytes).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("failed to save upload: {e}") })),
        )
            .into_response();
    }
    (
        StatusCode::OK,
        Json(json!({ "name": filename, "subfolder": subfolder, "type": "input" })),
    )
        .into_response()
}

#[derive(Deserialize)]
struct ViewQuery {
    filename: String,
    #[serde(default)]
    subfolder: String,
    #[serde(rename = "type", default = "default_output_type")]
    folder_type: String,
}

fn default_output_type() -> String {
    "output".to_string()
}

async fn view_file(State(state): State<ComfyState>, Query(q): Query<ViewQuery>) -> Response {
    let base = match q.folder_type.as_str() {
        "input" => &state.input_dir,
        "temp" => &state.temp_dir,
        _ => &state.output_dir,
    };
    let rel = if q.subfolder.is_empty() {
        q.filename.clone()
    } else {
        format!("{}/{}", q.subfolder, q.filename)
    };
    let Some(path) = safe_join(base, &rel) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mime = match Path::new(&q.filename)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
                .as_str()
            {
                "jpg" | "jpeg" => "image/jpeg",
                "webp" => "image/webp",
                "mp4" => "video/mp4",
                "wav" => "audio/wav",
                _ => "image/png",
            };
            (StatusCode::OK, [(header::CONTENT_TYPE, mime)], bytes).into_response()
        }
        Err(_) => {
            if let Some((_, fb)) = state.resolve_fallback() {
                let url = format!(
                    "{}/view?filename={}&subfolder={}&type={}",
                    fb.trim_end_matches('/'),
                    q.filename,
                    q.subfolder,
                    q.folder_type
                );
                if let Ok(r) = state.proxy.http.get(&url).send().await {
                    if r.status().is_success() {
                        let ct = r
                            .headers()
                            .get(header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("application/octet-stream")
                            .to_string();
                        if let Ok(b) = r.bytes().await {
                            return (StatusCode::OK, [(header::CONTENT_TYPE, ct)], b).into_response();
                        }
                    }
                }
            }
            StatusCode::NOT_FOUND.into_response()
        }
    }
}

async fn post_interrupt(State(state): State<ComfyState>) -> StatusCode {
    state.inner.interrupt_flag.store(true, Ordering::SeqCst);
    if let Some(fb) = state.resolve_active_fallback().await {
        let url = format!("{}/interrupt", fb.trim_end_matches('/'));
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            state.proxy.http.post(&url).send(),
        )
        .await;
    }
    StatusCode::OK
}

#[derive(Deserialize)]
struct FreePost {
    #[serde(default)]
    unload_models: bool,
    #[serde(default)]
    free_memory: bool,
}

async fn post_free(State(state): State<ComfyState>, Json(req): Json<FreePost>) -> StatusCode {
    if req.unload_models || req.free_memory {
        let vms = state.proxy.supervisor.list().await;
        for vm in vms {
            let _ = state.proxy.supervisor.stop(&vm.id).await;
        }
        if let Some(fb) = state.resolve_active_fallback().await {
            let url = format!("{}/free", fb.trim_end_matches('/'));
            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                state.proxy.http.post(&url).json(&json!({
                    "unload_models": req.unload_models,
                    "free_memory": req.free_memory
                })).send(),
            )
            .await;
        }
        state.evict_fallback_comfy().await;
    }
    StatusCode::OK
}

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<ComfyState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: ComfyState) {
    let mut rx = state.inner.ws_tx.subscribe();
    let running = state.inner.queue_running.lock().await.is_some() as usize;
    let pending = state.inner.queue_pending.lock().await.len();
    let init = json!({
        "type": "status",
        "data": { "status": { "exec_info": { "queue_remaining": running + pending } } }
    })
    .to_string();
    if socket.send(Message::Text(init.into())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(txt) => {
                        if socket.send(Message::Text(txt.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            incoming = socket.next() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

async fn get_system_stats() -> Json<Value> {
    let avail = read_available_mem_bytes().unwrap_or(0);
    Json(json!({
        "system": {
            "os": std::env::consts::OS,
            "runtime": "runbare-bared",
            "comfyui_version": "runbare-compat",
            "ram_free": avail
        },
        "devices": [{
            "name": "runbare-gpu0",
            "type": "cuda",
            "index": 0,
            "vram_free": avail
        }]
    }))
}

async fn get_models_root() -> Json<Value> {
    Json(json!(["unet", "diffusion_models", "clip", "vae", "loras", "checkpoints"]))
}

async fn get_models_folder(
    State(state): State<ComfyState>,
    AxumPath(_folder): AxumPath<String>,
) -> Json<Value> {
    let names: Vec<String> = state
        .proxy
        .store
        .list_images()
        .unwrap_or_default()
        .into_iter()
        .map(|i| i.reference)
        .collect();
    Json(json!(names))
}

fn supported_object_info() -> Value {
    const NODES: &[(&str, &str, &[&str])] = &[
        ("UNETLoader", "advanced/loaders", &["MODEL"]),
        ("CLIPLoader", "advanced/loaders", &["CLIP"]),
        ("DualCLIPLoader", "advanced/loaders", &["CLIP"]),
        ("CLIPVisionLoader", "loaders", &["CLIP_VISION"]),
        ("CLIPVisionEncode", "conditioning", &["CLIP_VISION_OUTPUT"]),
        ("VAELoader", "loaders", &["VAE"]),
        ("CheckpointLoaderSimple", "loaders", &["MODEL", "CLIP", "VAE"]),
        ("LoraLoader", "loaders", &["MODEL", "CLIP"]),
        ("LoraLoaderModelOnly", "loaders", &["MODEL"]),
        ("ModelSamplingAuraFlow", "advanced/model", &["MODEL"]),
        ("ModelSamplingSD3", "advanced/model", &["MODEL"]),
        ("ModelSamplingFlux", "advanced/model", &["MODEL"]),
        ("FluxGuidance", "conditioning/flux", &["CONDITIONING"]),
        ("CFGNorm", "advanced/guidance", &["MODEL"]),
        ("LoadImage", "image", &["IMAGE", "MASK"]),
        ("ImageScaleToTotalPixels", "image/upscaling", &["IMAGE"]),
        ("ImageScale", "image/upscaling", &["IMAGE"]),
        ("ResizeImageMaskNode", "image/upscaling", &["IMAGE"]),
        ("TextEncodeQwenImageEdit", "model/conditioning/qwen image", &["CONDITIONING"]),
        ("TextEncodeQwenImageEditPlus", "model/conditioning/qwen image", &["CONDITIONING"]),
        ("CLIPTextEncode", "conditioning", &["CONDITIONING"]),
        ("EmptyLatentImage", "latent", &["LATENT"]),
        ("EmptySD3LatentImage", "latent/sd3", &["LATENT"]),
        ("WanImageToVideo", "conditioning/video_models", &["CONDITIONING", "CONDITIONING", "LATENT"]),
        ("EmptyHunyuanLatentVideo", "latent/video", &["LATENT"]),
        ("VAEEncode", "latent", &["LATENT"]),
        ("KSampler", "sampling", &["LATENT"]),
        ("KSamplerAdvanced", "sampling", &["LATENT"]),
        ("VAEDecode", "latent", &["IMAGE"]),
        ("CreateVideo", "image/video", &["VIDEO"]),
        ("SaveImage", "image", &[]),
        ("SaveImageAdvanced", "image", &[]),
        ("PreviewImage", "image", &[]),
        ("ImageCompare", "image", &[]),
        ("PreviewAny", "utils", &[]),
        ("SaveVideo", "image/video", &[]),
        ("VHS_VideoCombine", "Video Helper Suite", &["VHS_FILENAMES"]),
        ("PrimitiveStringMultiline", "utils/primitive", &["STRING"]),
        ("PrimitiveInt", "utils/primitive", &["INT"]),
        ("PrimitiveFloat", "utils/primitive", &["FLOAT"]),
        ("PrimitiveBoolean", "utils/primitive", &["BOOLEAN"]),
    ];
    let mut map = Map::with_capacity(NODES.len());
    for &(name, cat, outs) in NODES {
        map.insert(
            name.to_string(),
            json!({ "category": cat, "output": outs }),
        );
    }
    Value::Object(map)
}

async fn get_object_info_all() -> Json<Value> {
    Json(supported_object_info())
}

async fn get_object_info_one(AxumPath(node_class): AxumPath<String>) -> Json<Value> {
    let all = supported_object_info();
    if let Some(v) = all.get(&node_class) {
        Json(json!({ node_class: v }))
    } else {
        Json(json!({}))
    }
}

// ============================================================================
// Helpers
// ============================================================================

fn safe_join(base: &Path, rel: &str) -> Option<PathBuf> {
    let mut out = base.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => out.push(p),
            Component::CurDir => {}
            _ => return None,
        }
    }
    Some(out)
}

fn sanitize_filename_prefix(prefix: &str) -> String {
    let cleaned: String = prefix
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "ComfyUI".to_string()
    } else {
        cleaned
    }
}

/// Convert an HTTP(S) fallback base URL into a WebSocket `/ws?clientId=...` URL.
fn http_to_ws_url(base: &str, client_id: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    let ws_base = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        format!("ws://{trimmed}")
    };
    if client_id.is_empty() {
        format!("{ws_base}/ws")
    } else {
        format!("{ws_base}/ws?clientId={client_id}")
    }
}

/// Extract unique relative image paths referenced by `LoadImage` / `LoadImageMask` /
/// `VHS_LoadImage*` nodes in a ComfyUI prompt graph.
fn collect_referenced_input_images(prompt: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for node in prompt.values() {
        let cls = node_class(node);
        let is_img_loader = matches!(
            cls,
            "LoadImage" | "LoadImageMask" | "VHS_LoadImagePath" | "LoadImageOutput"
        ) || cls.starts_with("LoadImage");
        if !is_img_loader {
            continue;
        }
        if let Some(inp) = node_inputs(node) {
            if let Some(img) = inp.get("image").and_then(|v| v.as_str()) {
                let img = img.trim();
                if !img.is_empty() && !out.iter().any(|x| x == img) {
                    out.push(img.to_string());
                }
            }
        }
    }
    out
}

/// Build a `multipart/form-data` body for ComfyUI `POST /upload/image`.
fn build_multipart_image_upload(
    boundary: &str,
    filename: &str,
    subfolder: &str,
    bytes: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(bytes.len() + 512);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n"
        )
        .as_bytes(),
    );
    if !subfolder.is_empty() {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n{subfolder}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

/// Upload any locally staged input images referenced by `prompt` to fallback ComfyUI
/// before forwarding the workflow, so `--comfy-dir/input` doesn't need to be shared on disk.
async fn sync_inputs_to_fallback(state: &ComfyState, fb: &str, prompt: &Map<String, Value>) {
    let refs = collect_referenced_input_images(prompt);
    if refs.is_empty() {
        return;
    }
    let upload_url = format!("{}/upload/image", fb.trim_end_matches('/'));
    for rel in refs {
        let Some(local_path) = safe_join(&state.input_dir, &rel) else {
            continue;
        };
        let Ok(bytes) = tokio::fs::read(&local_path).await else {
            continue;
        };
        let (subfolder, filename) = match rel.rsplit_once('/') {
            Some((sf, f)) => (sf, f),
            None => ("", rel.as_str()),
        };
        let boundary = format!("runbare-boundary-{}", Uuid::new_v4().simple());
        let body = build_multipart_image_upload(&boundary, filename, subfolder, &bytes);
        let ct = format!("multipart/form-data; boundary={boundary}");
        match state
            .proxy
            .http
            .post(&upload_url)
            .header(header::CONTENT_TYPE, ct)
            .body(body)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => {
                info!(file = %rel, "synced input image to fallback ComfyUI");
            }
            Ok(r) => {
                warn!(file = %rel, status = %r.status(), "fallback ComfyUI /upload/image returned non-2xx");
            }
            Err(e) => {
                warn!(file = %rel, error = %e, "failed syncing input image to fallback ComfyUI");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_qwen_image_edit_3ref_1664x928_workflow() {
        let wf: Value = json!({
            "unet": { "class_type": "UNETLoader", "inputs": { "unet_name": "qwen_image_edit_2511_fp8mixed.safetensors" } },
            "clip": { "class_type": "CLIPLoader", "inputs": { "clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image" } },
            "vae":  { "class_type": "VAELoader", "inputs": { "vae_name": "qwen_image_vae.safetensors" } },
            "shift": { "class_type": "ModelSamplingAuraFlow", "inputs": { "model": ["unet", 0], "shift": 3.1 } },
            "norm":  { "class_type": "CFGNorm", "inputs": { "model": ["shift", 0], "strength": 1.0 } },
            "lat":   { "class_type": "EmptySD3LatentImage", "inputs": { "width": 1664, "height": 928, "batch_size": 1 } },
            "img1":  { "class_type": "LoadImage", "inputs": { "image": "plate.png" } },
            "img2":  { "class_type": "LoadImage", "inputs": { "image": "char_a.png" } },
            "img3":  { "class_type": "LoadImage", "inputs": { "image": "char_b.png" } },
            "pos":   { "class_type": "TextEncodeQwenImageEditPlus", "inputs": {
                "clip": ["clip", 0], "prompt": "Painted film still at high noon",
                "vae": ["vae", 0], "image1": ["img1", 0], "image2": ["img2", 0], "image3": ["img3", 0]
            }},
            "neg":   { "class_type": "TextEncodeQwenImageEditPlus", "inputs": {
                "clip": ["clip", 0], "prompt": "photorealistic, watermark",
                "vae": ["vae", 0], "image1": ["img1", 0], "image2": ["img2", 0], "image3": ["img3", 0]
            }},
            "ks":    { "class_type": "KSampler", "inputs": {
                "model": ["norm", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["lat", 0], "seed": 7034, "steps": 40, "cfg": 4.0,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
            }},
            "dec":   { "class_type": "VAEDecode", "inputs": { "samples": ["ks", 0], "vae": ["vae", 0] } },
            "save":  { "class_type": "SaveImage", "inputs": { "images": ["dec", 0], "filename_prefix": "still" } }
        });

        let job = lower_comfy_graph(wf.as_object().unwrap()).expect("should lower");
        assert!(job.is_edit);
        assert_eq!(job.model, "qwen-image-edit:latest");
        assert_eq!(job.width, 1664);
        assert_eq!(job.height, 928);
        assert_eq!(job.steps, 40);
        assert!((job.cfg_scale - 4.0).abs() < 1e-5);
        assert!((job.shift - 3.1).abs() < 1e-5);
        assert!((job.denoise - 1.0).abs() < 1e-5);
        assert_eq!(job.seed, 7034);
        assert_eq!(job.cfg_norm_strength, Some(1.0));
        assert!(job.neg_use_refs);
        assert!(!job.neg_zero_out);
        assert_eq!(job.ref_filenames, vec!["plate.png", "char_a.png", "char_b.png"]);
        assert_eq!(job.negative_prompt, "photorealistic, watermark");
    }

    #[test]
    fn lowers_img2img_partial_denoise_and_lora() {
        let wf: Value = json!({
            "unet": { "class_type": "UNETLoader", "inputs": { "unet_name": "qwen_image_edit.safetensors" } },
            "lora": { "class_type": "LoraLoaderModelOnly", "inputs": { "model": ["unet", 0], "lora_name": "film_style.safetensors", "strength_model": 0.75 } },
            "img":  { "class_type": "LoadImage", "inputs": { "image": "base.png" } },
            "enc":  { "class_type": "VAEEncode", "inputs": { "pixels": ["img", 0] } },
            "pos":  { "class_type": "CLIPTextEncode", "inputs": { "text": "warm sunset" } },
            "neg":  { "class_type": "CLIPTextEncode", "inputs": { "text": "blurry" } },
            "ks":   { "class_type": "KSampler", "inputs": {
                "model": ["lora", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["enc", 0], "seed": 42, "steps": 25, "cfg": 3.5,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 0.6
            }},
            "dec":  { "class_type": "VAEDecode", "inputs": { "samples": ["ks", 0] } },
            "save": { "class_type": "SaveImage", "inputs": { "images": ["dec", 0], "filename_prefix": "edit" } }
        });

        let job = lower_comfy_graph(wf.as_object().unwrap()).expect("should lower");
        assert!(job.is_edit);
        assert!((job.denoise - 0.6).abs() < 1e-5);
        assert_eq!(job.width, 0);
        assert_eq!(job.height, 0);
        assert_eq!(job.lora.as_deref(), Some("film_style.safetensors"));
        assert_eq!(job.lora_strength, Some(0.75));
        assert_eq!(job.ref_filenames, vec!["base.png"]);
    }

    #[test]
    fn lowers_vae_encode_with_image_scale_preserves_dimensions() {
        let wf: Value = json!({
            "unet":  { "class_type": "UNETLoader", "inputs": { "unet_name": "qwen_image_edit_2511_fp8mixed.safetensors" } },
            "img":   { "class_type": "LoadImage", "inputs": { "image": "still.png" } },
            "scale": { "class_type": "ImageScale", "inputs": { "image": ["img", 0], "width": 1664, "height": 928 } },
            "enc":   { "class_type": "VAEEncode", "inputs": { "pixels": ["scale", 0] } },
            "pos":   { "class_type": "TextEncodeQwenImageEditPlus", "inputs": { "prompt": "relight dusk", "image1": ["scale", 0] } },
            "neg":   { "class_type": "TextEncodeQwenImageEditPlus", "inputs": { "prompt": "blurry", "image1": ["scale", 0] } },
            "ks":    { "class_type": "KSampler", "inputs": {
                "model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["enc", 0], "seed": 7027, "steps": 40, "cfg": 4.0,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 0.6
            }},
            "dec":   { "class_type": "VAEDecode", "inputs": { "samples": ["ks", 0] } },
            "save":  { "class_type": "SaveImage", "inputs": { "images": ["dec", 0], "filename_prefix": "still" } }
        });

        let job = lower_comfy_graph(wf.as_object().unwrap()).expect("should lower");
        assert!(job.is_edit);
        assert_eq!(job.width, 1664);
        assert_eq!(job.height, 928);
        assert!((job.denoise - 0.6).abs() < 1e-5);
        assert_eq!(job.ref_filenames, vec!["still.png"]);
    }

    #[test]
    fn parses_png_jpeg_and_webp_dimensions() {
        // Minimal PNG header (1664x928)
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&1664u32.to_be_bytes());
        png.extend_from_slice(&928u32.to_be_bytes());
        assert_eq!(parse_image_dimensions(&png), Some((1664, 928)));

        // Minimal JPEG SOI + SOF0 header (1664x928)
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
        jpg.extend_from_slice(&928u16.to_be_bytes());
        jpg.extend_from_slice(&1664u16.to_be_bytes());
        jpg.extend_from_slice(&[0u8; 10]);
        assert_eq!(parse_image_dimensions(&jpg), Some((1664, 928)));

        // Minimal WebP VP8X header (1664x928)
        let mut webp = vec![0u8; 30];
        webp[0..4].copy_from_slice(b"RIFF");
        webp[8..12].copy_from_slice(b"WEBP");
        webp[12..16].copy_from_slice(b"VP8X");
        let wm1 = 1664u32 - 1;
        let hm1 = 928u32 - 1;
        webp[24..27].copy_from_slice(&wm1.to_le_bytes()[0..3]);
        webp[27..30].copy_from_slice(&hm1.to_le_bytes()[0..3]);
        assert_eq!(parse_image_dimensions(&webp), Some((1664, 928)));
    }

    #[test]
    fn lowers_wan_i2v_video_workflow() {
        let wf: Value = json!({
            "unet": { "class_type": "UNETLoader", "inputs": { "unet_name": "wan2.1_i2v_14b_fp8.safetensors" } },
            "img":  { "class_type": "LoadImage", "inputs": { "image": "first_frame.png" } },
            "i2v":  { "class_type": "WanImageToVideo", "inputs": { "width": 832, "height": 480, "length": 81, "start_image": ["img", 0] } },
            "pos":  { "class_type": "CLIPTextEncode", "inputs": { "text": "slow pan across desert canyon" } },
            "neg":  { "class_type": "CLIPTextEncode", "inputs": { "text": "flicker, blur" } },
            "ks":   { "class_type": "KSampler", "inputs": {
                "model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["i2v", 0], "seed": 99, "steps": 8, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
            }},
            "dec":  { "class_type": "VAEDecode", "inputs": { "samples": ["ks", 0] } },
            "save": { "class_type": "SaveVideo", "inputs": { "images": ["dec", 0], "filename_prefix": "shot01" } }
        });

        let job = lower_comfy_graph(wf.as_object().unwrap()).expect("should lower Wan I2V");
        assert!(job.is_video);
        assert!(!job.is_edit);
        assert_eq!(job.model, "wan2.1-i2v-14b-turbo:latest");
        assert_eq!(job.width, 832);
        assert_eq!(job.height, 480);
        assert_eq!(job.num_frames, 81);
        assert_eq!(job.ref_filenames, vec!["first_frame.png"]);
    }

    #[test]
    fn rejects_unknown_custom_node_for_fallback() {
        let wf: Value = json!({
            "1": { "class_type": "SomeObscureCustomPythonNode", "inputs": {} },
            "save": { "class_type": "SaveImage", "inputs": { "images": ["1", 0] } }
        });
        let err = lower_comfy_graph(wf.as_object().unwrap()).unwrap_err();
        assert_eq!(
            err,
            LowerError::UnsupportedNode("SomeObscureCustomPythonNode".into())
        );
    }

    #[test]
    fn collects_referenced_input_images_and_converts_ws_url() {
        let wf: Value = json!({
            "1": { "class_type": "LoadImage", "inputs": { "image": "ref1.png" } },
            "2": { "class_type": "LoadImageMask", "inputs": { "image": "sub/mask.png" } },
            "3": { "class_type": "LoadImage", "inputs": { "image": "ref1.png" } },
            "4": { "class_type": "CLIPTextEncode", "inputs": { "text": "hello" } }
        });
        let refs = collect_referenced_input_images(wf.as_object().unwrap());
        assert_eq!(refs.len(), 2);
        assert!(refs.contains(&"ref1.png".to_string()));
        assert!(refs.contains(&"sub/mask.png".to_string()));

        assert_eq!(
            http_to_ws_url("http://127.0.0.1:8188/", "abc"),
            "ws://127.0.0.1:8188/ws?clientId=abc"
        );
        assert_eq!(
            http_to_ws_url("https://comfy.local", ""),
            "wss://comfy.local/ws"
        );
    }

    #[test]
    fn builds_valid_multipart_upload() {
        let payload = build_multipart_image_upload("b123", "test.png", "shots", b"PNGDATA");
        let s = String::from_utf8_lossy(&payload);
        assert!(s.contains("name=\"overwrite\"\r\n\r\ntrue"));
        assert!(s.contains("name=\"subfolder\"\r\n\r\nshots"));
        assert!(s.contains("name=\"image\"; filename=\"test.png\""));
        assert!(s.contains("PNGDATA"));
        assert!(s.ends_with("--b123--\r\n"));
    }

    #[test]
    fn lowers_template_with_primitives_image_scale_and_save_advanced() {
        let wf: Value = json!({
            "p_prompt": { "class_type": "PrimitiveStringMultiline", "inputs": { "value": "cinematic neon alley" } },
            "p_steps":  { "class_type": "PrimitiveInt", "inputs": { "value": 30 } },
            "p_w":      { "class_type": "PrimitiveInt", "inputs": { "value": 1664 } },
            "p_h":      { "class_type": "PrimitiveInt", "inputs": { "value": 928 } },
            "unet":     { "class_type": "UNETLoader", "inputs": { "unet_name": "qwen_image_edit_2511_fp8mixed.safetensors" } },
            "img":      { "class_type": "LoadImage", "inputs": { "image": "hero.png" } },
            "scaled":   { "class_type": "ImageScaleToTotalPixels", "inputs": { "image": ["img", 0], "megapixels": 1.0 } },
            "pos":      { "class_type": "TextEncodeQwenImageEditPlus", "inputs": { "prompt": ["p_prompt", 0], "image1": ["scaled", 0] } },
            "neg":      { "class_type": "ConditioningZeroOut", "inputs": {} },
            "lat":      { "class_type": "EmptySD3LatentImage", "inputs": { "width": ["p_w", 0], "height": ["p_h", 0] } },
            "ks":       { "class_type": "KSampler", "inputs": {
                "model": ["unet", 0], "positive": ["pos", 0], "negative": ["neg", 0],
                "latent_image": ["lat", 0], "seed": 7, "steps": ["p_steps", 0], "cfg": 4.0,
                "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0
            }},
            "dec":      { "class_type": "VAEDecode", "inputs": { "samples": ["ks", 0] } },
            "save":     { "class_type": "SaveImageAdvanced", "inputs": { "images": ["dec", 0], "filename_prefix": "shot" } }
        });
        let job = lower_comfy_graph(wf.as_object().unwrap()).expect("should lower template with glue nodes");
        assert_eq!(job.prompt, "cinematic neon alley");
        assert_eq!(job.steps, 30);
        assert_eq!(job.width, 1664);
        assert_eq!(job.height, 928);
        assert!(!job.neg_use_refs);
        assert!(job.neg_zero_out);
        assert_eq!(job.ref_filenames, vec!["hero.png"]);
    }
}
