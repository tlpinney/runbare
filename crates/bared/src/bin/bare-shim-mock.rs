use anyhow::{Context, Result};
use axum::{Json, Router, routing::post};
use bare_spec::{Platform, ShimBundleSpec};
use clap::Parser;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use tokio::net::TcpListener;

#[derive(Debug, Parser)]
#[command(name = "bare-shim-mock", about = "Cross-platform mock VM shim for bared E2E tests")]
struct Args {
    /// Path to ShimBundleSpec JSON file
    #[arg(long)]
    bundle: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let raw = fs::read(&args.bundle)
        .with_context(|| format!("failed to read bundle {}", args.bundle.display()))?;
    let spec: ShimBundleSpec = serde_json::from_slice(&raw)?;

    let weights_len = fs::metadata(&spec.weights_path)?.len();
    let kernel_len = match &spec.kernel_path {
        Some(p) => fs::metadata(p)?.len(),
        None => 0,
    };
    let host_platform = Platform::current();

    println!(
        "[bare-shim-mock] booted vm={} image={} host={} spec_platform={} kernel_bytes={} weights_bytes={} listen={}:{}",
        spec.id,
        spec.image_ref,
        host_platform,
        spec.config.platform,
        kernel_len,
        weights_len,
        spec.listen_host,
        spec.listen_port
    );

    let vm_id = spec.id.clone();
    let image_ref = spec.image_ref.clone();
    let platform_str = host_platform.to_string();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(req): Json<Value>| {
            let vm_id = vm_id.clone();
            let image_ref = image_ref.clone();
            let platform_str = platform_str.clone();
            async move {
                let model = req
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&image_ref);
                Json(json!({
                    "id": format!("chatcmpl-{vm_id}"),
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": format!(
                                "ok from bare-shim-mock vm={vm_id} platform={platform_str} kernel={kernel_len}B weights={weights_len}B"
                            )
                        },
                        "finish_reason": "stop"
                    }]
                }))
            }
        }),
    );
    // Stand-in audio engine for the generic /v1/audio/transcriptions hook.
    let audio_vm_id = spec.id.clone();
    let app = app.route(
        "/v1/audio/transcriptions",
        post(move |body: axum::body::Bytes| {
            let vm_id = audio_vm_id.clone();
            async move {
                Json(json!({
                    "text": format!("ok from bare-shim-mock audio vm={vm_id} bytes={}", body.len())
                }))
            }
        }),
    );

    let addr = format!("{}:{}", spec.listen_host, spec.listen_port);
    let listener = TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
