use anyhow::{Context, Result, bail};
use clap::Args;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::io::{self, BufRead, IsTerminal, Write};
use std::time::Instant;

#[derive(Debug, Args)]
pub struct ChatArgs {
    /// Model image reference (e.g. hf://tlpinney/runbare-qwen3-4b)
    pub model: String,

    /// Prompt text to send (omit to start an interactive multi-turn chat)
    pub prompt: Vec<String>,

    /// Maximum tokens to generate per reply
    #[arg(long, default_value_t = 1024)]
    pub max_tokens: u32,

    /// Sampling temperature
    #[arg(long)]
    pub temperature: Option<f32>,

    /// Optional system prompt
    #[arg(long)]
    pub system: Option<String>,

    /// Override OpenAI-compatible base URL (default: discovered from bared, or http://127.0.0.1:8080)
    #[arg(long)]
    pub url: Option<String>,

    /// Hide the timing/throughput summary on stderr
    #[arg(long)]
    pub no_stats: bool,
}

pub async fn run(args: ChatArgs, discovered_base_url: Option<String>) -> Result<()> {
    let base_url = args
        .url
        .clone()
        .or(discovered_base_url)
        .unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
    let endpoint = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));

    let client = reqwest::Client::builder()
        .build()
        .context("failed to build HTTP client")?;

    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = &args.system {
        messages.push(json!({ "role": "system", "content": sys }));
    }

    if !args.prompt.is_empty() {
        let user_prompt = args.prompt.join(" ");
        messages.push(json!({ "role": "user", "content": user_prompt }));
        let _ = stream_turn(&client, &endpoint, &args, &messages).await?;
        return Ok(());
    }

    // Interactive multi-turn REPL
    let stderr_tty = io::stderr().is_terminal();
    if stderr_tty {
        eprintln!(
            "\x1b[1mrunbare chat\x1b[0m · \x1b[36m{}\x1b[0m \x1b[2m(/clear to reset, /exit or Ctrl-D to quit)\x1b[0m",
            args.model
        );
    } else {
        eprintln!("runbare chat · {} (/clear to reset, /exit to quit)", args.model);
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        if stderr_tty {
            eprint!("\x1b[1;32m> \x1b[0m");
        } else {
            eprint!("> ");
        }
        io::stderr().flush().ok();

        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if stderr_tty {
                eprintln!();
            }
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/exit" | "/quit" => break,
            "/clear" => {
                messages.clear();
                if let Some(sys) = &args.system {
                    messages.push(json!({ "role": "system", "content": sys }));
                }
                eprintln!("(conversation cleared)");
                continue;
            }
            _ => {}
        }

        messages.push(json!({ "role": "user", "content": trimmed }));
        match stream_turn(&client, &endpoint, &args, &messages).await {
            Ok(reply) => {
                messages.push(json!({ "role": "assistant", "content": reply }));
            }
            Err(e) => {
                messages.pop();
                eprintln!("error: {e:#}");
            }
        }
    }

    Ok(())
}

async fn stream_turn(
    client: &reqwest::Client,
    endpoint: &str,
    args: &ChatArgs,
    messages: &[Value],
) -> Result<String> {
    let mut body = json!({
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(temp) = args.temperature {
        body["temperature"] = json!(temp);
    }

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
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                bail!("server error ({status}): {err}");
            }
            if let Some(err) = v
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
            {
                bail!("server error ({status}): {err}");
            }
        }
        bail!("server error ({status}): {}", text.trim());
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();

    let mut stdout = io::stdout();
    let mut full_reply = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut streamed_chunks: u64 = 0;
    let mut reported_completion_tokens: Option<u64> = None;

    if !content_type.contains("text/event-stream") {
        // Fallback for non-streaming JSON backends (e.g. mock or simple shims)
        let v: Value = resp.json().await.context("invalid JSON response")?;
        if let Some(content) = v["choices"][0]["message"]["content"].as_str() {
            first_token_at = Some(Instant::now());
            stdout.write_all(content.as_bytes())?;
            stdout.flush()?;
            full_reply.push_str(content);
        }
        if let Some(toks) = v["usage"]["completion_tokens"].as_u64() {
            reported_completion_tokens = Some(toks);
        }
    } else {
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();

        'outer: while let Some(chunk) = stream.next().await {
            let bytes = chunk.context("error reading SSE stream")?;
            buf.push_str(&String::from_utf8_lossy(&bytes));

            while let Some(pos) = buf.find('\n') {
                let raw_line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);

                let Some(data) = raw_line
                    .strip_prefix("data:")
                    .map(str::trim_start)
                else {
                    continue;
                };
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }

                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(toks) = v
                        .get("usage")
                        .and_then(|u| u.get("completion_tokens"))
                        .and_then(|t| t.as_u64())
                    {
                        reported_completion_tokens = Some(toks);
                    }
                    if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                        if !delta.is_empty() {
                            if first_token_at.is_none() {
                                first_token_at = Some(Instant::now());
                            }
                            streamed_chunks += 1;
                            stdout.write_all(delta.as_bytes())?;
                            stdout.flush()?;
                            full_reply.push_str(delta);
                        }
                    }
                }
            }
        }
    }

    if !full_reply.ends_with('\n') {
        writeln!(stdout)?;
        stdout.flush()?;
    }

    if !args.no_stats {
        let total = started.elapsed();
        let tokens = reported_completion_tokens.unwrap_or(streamed_chunks);
        let ttft_ms = first_token_at
            .map(|t| t.duration_since(started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| total.as_secs_f64() * 1000.0);
        let decode_secs = first_token_at
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or_else(|| total.as_secs_f64());
        let tok_s = if tokens > 1 && decode_secs > 0.001 {
            (tokens.saturating_sub(1) as f64) / decode_secs
        } else if tokens > 0 && total.as_secs_f64() > 0.001 {
            (tokens as f64) / total.as_secs_f64()
        } else {
            0.0
        };

        let stats = if tokens > 0 {
            format!("[{tokens} tokens · {ttft_ms:.0} ms TTFT · {tok_s:.1} tok/s]")
        } else {
            format!("[{:.0} ms]", total.as_secs_f64() * 1000.0)
        };
        if io::stderr().is_terminal() {
            eprintln!("\x1b[2m{stats}\x1b[0m");
        } else {
            eprintln!("{stats}");
        }
    }

    Ok(full_reply)
}
