use anyhow::{Context, Result, bail};
use bare_spec::{StatsResponse, VmInstance, VmStatus, resolve_alias};
use clap::Args;
use futures_util::StreamExt;
use hyper::Method;
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::time::Instant;

use crate::{human_bytes, uds_json};

#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Model reference (e.g. hf://tlpinney/runbare-qwen3-4b)
    pub model: String,

    /// Tokens to generate per decode prompt
    #[arg(long, default_value_t = 128)]
    pub max_tokens: u32,

    /// Skip the 512 & 2048 prefill phases (decode-only)
    #[arg(long)]
    pub no_prefill: bool,

    /// Stop any running VM for this model first to measure cold scale-to-zero boot
    #[arg(long)]
    pub cold: bool,

    /// Override OpenAI-compatible base URL (compare against ollama, llama-server, vLLM, MLX)
    #[arg(long)]
    pub url: Option<String>,

    /// Print results as a GitHub/Hugging Face Markdown table
    #[arg(long)]
    pub markdown: bool,

    /// Print results as JSON
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PhaseResult {
    phase: String,
    kind: String,
    prompt_tokens: u64,
    gen_tokens: u64,
    ttft_ms: f64,
    total_ms: f64,
    tok_per_sec: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BenchReport {
    model: String,
    endpoint: String,
    platform: String,
    cold_boot_ms: Option<f64>,
    median_decode_tok_s: f64,
    peak_decode_tok_s: f64,
    median_ttft_ms: f64,
    prefill_512_tok_s: Option<f64>,
    prefill_2048_tok_s: Option<f64>,
    vm_rss_bytes: Option<u64>,
    phases: Vec<PhaseResult>,
}

const DECODE_PROMPTS: &[(&str, &str)] = &[
    (
        "decode (code)",
        "Write a clean, idiomatic Rust implementation of an LRU cache with O(1) get and put operations, including brief inline comments.",
    ),
    (
        "decode (math)",
        "Prove step by step that the sum of the first n positive odd integers equals n^2, and then apply the result to compute 1 + 3 + ... + 199.",
    ),
    (
        "decode (prose)",
        "Explain in clear, concrete terms how a minimal OS-less micro-VM boots a language model directly on a hypervisor without a Linux kernel.",
    ),
];

pub async fn run(
    args: BenchArgs,
    sock: &Path,
    discovered_base_url: Option<String>,
    discovered_platform: Option<String>,
) -> Result<()> {
    let using_bared = args.url.is_none();
    let base_url = args
        .url
        .clone()
        .or(discovered_base_url)
        .unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
    let endpoint = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let platform = discovered_platform.unwrap_or_else(|| "external".to_string());

    let client = reqwest::Client::builder()
        .build()
        .context("failed to build HTTP client")?;

    let show_progress = !args.json;

    // Optional --cold: stop any running VM for this model in bared first
    let mut cold_boot_ms: Option<f64> = None;
    if args.cold && using_bared {
        if let Ok(stats) = uds_json::<(), StatsResponse>(sock, Method::GET, "/v1/stats", None).await
        {
            for v in stats.vms {
                if v.vm.image_ref == args.model
                    && matches!(v.vm.status, VmStatus::Running | VmStatus::Starting)
                {
                    let _ = uds_json::<(), VmInstance>(
                        sock,
                        Method::POST,
                        &format!("/v1/vms/{}/stop", v.vm.id),
                        None,
                    )
                    .await;
                }
            }
        }
        if show_progress {
            eprint!("  cold boot... ");
            io::stderr().flush().ok();
        }
        let r = run_request(&client, &endpoint, &args.model, "Reply with the word OK.", 4).await?;
        cold_boot_ms = Some(r.ttft_ms);
        if show_progress {
            eprintln!("{:.0} ms", r.ttft_ms);
        }
    } else {
        if show_progress {
            eprint!("  warmup... ");
            io::stderr().flush().ok();
        }
        let r = run_request(&client, &endpoint, &args.model, "Reply with the word OK.", 4).await?;
        if show_progress {
            eprintln!("ready ({:.0} ms)", r.ttft_ms);
        }
    }

    let mut phases = Vec::new();

    // Decode suite (code, math, prose)
    for (label, prompt) in DECODE_PROMPTS {
        if show_progress {
            eprint!("  {label:<15} ");
            io::stderr().flush().ok();
        }
        let r = run_request(&client, &endpoint, &args.model, prompt, args.max_tokens).await?;
        if show_progress {
            eprintln!(
                "{:>4} tok · {:>5.0} ms TTFT · {:>6.1} tok/s",
                r.gen_tokens, r.ttft_ms, r.decode_tok_s
            );
        }
        phases.push(PhaseResult {
            phase: (*label).to_string(),
            kind: "decode".to_string(),
            prompt_tokens: r.prompt_tokens,
            gen_tokens: r.gen_tokens,
            ttft_ms: r.ttft_ms,
            total_ms: r.total_ms,
            tok_per_sec: r.decode_tok_s,
        });
    }

    // Prefill suite (512 & 2048 target tokens, max_tokens=1)
    let mut prefill_512_tok_s = None;
    let mut prefill_2048_tok_s = None;
    if !args.no_prefill {
        for target in [512usize, 2048usize] {
            let label = format!("prefill {target}");
            if show_progress {
                eprint!("  {label:<15} ");
                io::stderr().flush().ok();
            }
            let prompt = make_prefill_prompt(target);
            let r = run_request(&client, &endpoint, &args.model, &prompt, 1).await?;
            let ptoks = if r.prompt_tokens > 0 {
                r.prompt_tokens
            } else {
                target as u64
            };
            let prefill_tok_s = if r.ttft_ms > 0.5 {
                (ptoks as f64) / (r.ttft_ms / 1000.0)
            } else {
                0.0
            };
            if target == 512 {
                prefill_512_tok_s = Some(prefill_tok_s);
            } else {
                prefill_2048_tok_s = Some(prefill_tok_s);
            }
            if show_progress {
                eprintln!(
                    "{:>4} tok · {:>5.0} ms TTFT · {:>6.1} tok/s",
                    ptoks, r.ttft_ms, prefill_tok_s
                );
            }
            phases.push(PhaseResult {
                phase: label,
                kind: "prefill".to_string(),
                prompt_tokens: ptoks,
                gen_tokens: r.gen_tokens,
                ttft_ms: r.ttft_ms,
                total_ms: r.total_ms,
                tok_per_sec: prefill_tok_s,
            });
        }
    }

    let canonical_model = resolve_alias(&args.model).to_string();
    let imported_model = format!("local/{}", args.model);
    let vm_rss_bytes = if using_bared {
        uds_json::<(), StatsResponse>(sock, Method::GET, "/v1/stats", None)
            .await
            .ok()
            .and_then(|s| {
                s.vms
                    .into_iter()
                    .find(|v| {
                        [&args.model, &canonical_model, &imported_model].contains(&&v.vm.image_ref)
                            && v.vm.status == VmStatus::Running
                    })
                    .map(|v| v.rss_bytes)
                    .filter(|&b| b > 0)
            })
    } else {
        None
    };

    let mut decode_rates: Vec<f64> = phases
        .iter()
        .filter(|p| p.kind == "decode")
        .map(|p| p.tok_per_sec)
        .collect();
    let mut ttfts: Vec<f64> = phases
        .iter()
        .filter(|p| p.kind == "decode")
        .map(|p| p.ttft_ms)
        .collect();

    let median_decode_tok_s = median(&mut decode_rates);
    let peak_decode_tok_s = decode_rates.iter().copied().fold(0.0f64, f64::max);
    let median_ttft_ms = median(&mut ttfts);

    let report = BenchReport {
        model: args.model,
        endpoint: base_url,
        platform,
        cold_boot_ms,
        median_decode_tok_s,
        peak_decode_tok_s,
        median_ttft_ms,
        prefill_512_tok_s,
        prefill_2048_tok_s,
        vm_rss_bytes,
        phases,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.markdown {
        print_markdown(&report);
    } else {
        print_table(&report);
    }

    Ok(())
}

struct RunMetrics {
    prompt_tokens: u64,
    gen_tokens: u64,
    ttft_ms: f64,
    total_ms: f64,
    decode_tok_s: f64,
}

async fn run_request(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<RunMetrics> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    let started = Instant::now();
    let resp = client
        .post(endpoint)
        .json(&body)
        .send()
        .await
        .with_context(|| {
            format!(
                "failed to connect to {endpoint} — is `bared` running? (try `bare service install`)"
            )
        })?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        bail!("server error ({status}): {}", text.trim());
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();

    let mut first_token_at: Option<Instant> = None;
    let mut streamed_chunks: u64 = 0;
    let mut prompt_tokens: u64 = 0;
    let mut reported_completion_tokens: Option<u64> = None;

    if !content_type.contains("text/event-stream") {
        let v: Value = resp.json().await.context("invalid JSON response")?;
        first_token_at = Some(Instant::now());
        prompt_tokens = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        reported_completion_tokens = v["usage"]["completion_tokens"].as_u64();
        streamed_chunks = reported_completion_tokens.unwrap_or(1);
    } else {
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        'outer: while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("error reading SSE stream")?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let raw_line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                let Some(data) = raw_line.strip_prefix("data:").map(str::trim_start) else {
                    continue;
                };
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(u) = v.get("usage") {
                        if let Some(pt) = u.get("prompt_tokens").and_then(|t| t.as_u64()) {
                            prompt_tokens = pt;
                        }
                        if let Some(ct) = u.get("completion_tokens").and_then(|t| t.as_u64()) {
                            reported_completion_tokens = Some(ct);
                        }
                    }
                    if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                        if !delta.is_empty() {
                            if first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            streamed_chunks += 1;
                        }
                    }
                }
            }
        }
    }

    let total = started.elapsed();
    let gen_tokens = reported_completion_tokens.unwrap_or(streamed_chunks);
    let ttft_ms = first_token_at
        .map(|t| t.duration_since(started).as_secs_f64() * 1000.0)
        .unwrap_or_else(|| total.as_secs_f64() * 1000.0);
    let decode_secs = first_token_at
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or_else(|| total.as_secs_f64());
    let decode_tok_s = if gen_tokens > 1 && decode_secs > 0.001 {
        (gen_tokens.saturating_sub(1) as f64) / decode_secs
    } else if gen_tokens > 0 && total.as_secs_f64() > 0.001 {
        (gen_tokens as f64) / total.as_secs_f64()
    } else {
        0.0
    };

    Ok(RunMetrics {
        prompt_tokens,
        gen_tokens,
        ttft_ms,
        total_ms: total.as_secs_f64() * 1000.0,
        decode_tok_s,
    })
}

/// Generate a deterministic ~N-token synthetic prompt with varied sentences
/// (to avoid artificial prefix-cache hits between 512 and 2048).
fn make_prefill_prompt(target_tokens: usize) -> String {
    let mut s = format!(
        "Read the following technical passage (length_target={target_tokens}) and reply with a single word summarizing the topic.\n\n"
    );
    let words = [
        "hypervisor", "memory", "kernel", "register", "pipeline", "tensor", "matrix", "vector",
        "quantized", "bandwidth", "latency", "dispatch", "barrier", "cache", "superblock", "decode",
        "prefill", "attention", "throughput", "scheduler",
    ];
    let mut i = 0usize;
    // ~1.25 tokens per word+space; target slightly below to stay near target_tokens
    let word_count = (target_tokens * 4) / 5;
    while i < word_count {
        s.push_str(words[(i * 7 + target_tokens) % words.len()]);
        if i % 16 == 15 {
            s.push_str(". ");
        } else {
            s.push(' ');
        }
        i += 1;
    }
    s.push_str("\n\nReply with one word only.");
    s
}

fn median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) / 2.0
    }
}

fn print_table(r: &BenchReport) {
    let tty = io::stdout().is_terminal();
    println!();
    if tty {
        println!(
            "\x1b[1mrunbare bench\x1b[0m · \x1b[36m{}\x1b[0m · {}",
            r.model, r.platform
        );
    } else {
        println!("runbare bench · {} · {}", r.model, r.platform);
    }
    println!();
    println!(
        "  {:<16} {:>10} {:>7} {:>10} {:>12}",
        "PHASE", "PROMPT", "GEN", "TTFT", "SPEED"
    );
    println!("  {}", "-".repeat(60));
    for p in &r.phases {
        let ptoks = if p.prompt_tokens > 0 {
            format!("{} tok", p.prompt_tokens)
        } else {
            "-".to_string()
        };
        println!(
            "  {:<16} {:>10} {:>7} {:>8.0} ms {:>8.1} tok/s",
            p.phase, ptoks, p.gen_tokens, p.ttft_ms, p.tok_per_sec
        );
    }
    println!();

    let mut summary = vec![
        format!("median decode {:.1} tok/s (peak {:.1})", r.median_decode_tok_s, r.peak_decode_tok_s),
        format!("TTFT {:.0} ms", r.median_ttft_ms),
    ];
    if let Some(cb) = r.cold_boot_ms {
        summary.push(format!("cold boot {:.0} ms", cb));
    }
    if let Some(rss) = r.vm_rss_bytes {
        summary.push(format!("RSS {}", human_bytes(rss)));
    }
    if tty {
        println!("\x1b[1;32mSummary:\x1b[0m {}", summary.join(" · "));
    } else {
        println!("Summary: {}", summary.join(" · "));
    }
}

fn print_markdown(r: &BenchReport) {
    println!();
    println!(
        "| Model (`{}`) | TTFT (median) | Decode (median) | Decode (peak) | Prefill 512 | Prefill 2048 | RSS |",
        r.platform
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    let p512 = r
        .prefill_512_tok_s
        .map(|v| format!("{v:.1} tok/s"))
        .unwrap_or_else(|| "-".into());
    let p2048 = r
        .prefill_2048_tok_s
        .map(|v| format!("{v:.1} tok/s"))
        .unwrap_or_else(|| "-".into());
    let rss = r
        .vm_rss_bytes
        .map(human_bytes)
        .unwrap_or_else(|| "-".into());
    println!(
        "| `{}` | `{:.0} ms` | **`{:.1} tok/s`** | `{:.1} tok/s` | `{}` | `{}` | `{}` |",
        r.model, r.median_ttft_ms, r.median_decode_tok_s, r.peak_decode_tok_s, p512, p2048, rss
    );
}
