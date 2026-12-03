use anyhow::{Context, Result, bail};
use bare_spec::{VmInstance, VmStatus};
use clap::Args;
use hyper::Method;
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::uds_json;

const MAGIC: &[u8; 8] = b"BARERING";
const HEADER_SIZE: u64 = 64;
const EVENT_SIZE: u64 = 32;

const MASK_REQ: u64 = 1 << 0;
const MASK_TOKENIZE: u64 = 1 << 1;
const MASK_PREFIX: u64 = 1 << 2;
const MASK_PREFILL: u64 = 1 << 3;
const MASK_DECODE: u64 = 1 << 4;
const MASK_SNAPSHOT: u64 = 1 << 5;
const MASK_ALL: u64 =
    MASK_REQ | MASK_TOKENIZE | MASK_PREFIX | MASK_PREFILL | MASK_DECODE | MASK_SNAPSHOT;

const KIND_REQ_START: u16 = 1;
const KIND_REQ_END: u16 = 2;
const KIND_TOKENIZE: u16 = 3;
const KIND_PREFIX_CACHE: u16 = 4;
const KIND_PREFILL_CHUNK: u16 = 5;
const KIND_DECODE_STEP: u16 = 6;
const KIND_KV_SNAPSHOT: u16 = 7;

#[derive(Debug, Args)]
pub struct ProfileArgs {
    /// VM ID or name to attach to (defaults to the single running VM)
    pub vm: Option<String>,

    /// Capture duration in seconds (0 = attach until Ctrl+C)
    #[arg(short, long, default_value_t = 0)]
    pub duration: u64,

    /// Export captured events as Perfetto / Chrome Trace JSON (open in https://ui.perfetto.dev)
    #[arg(short, long)]
    pub out: Option<PathBuf>,

    /// Omit per-token decode step probes (lower volume; keeps req/tokenize/prefix/prefill/snapshot)
    #[arg(long)]
    pub no_decode: bool,

    /// Quiet mode (suppress live per-event output; still prints summary / writes --out)
    #[arg(short, long)]
    pub quiet: bool,
}

#[derive(Debug, Clone, Copy)]
struct RingEvent {
    ts_ns: u64,
    dur_us: u32,
    kind: u16,
    flags: u16,
    arg0: u64,
    arg1: u64,
}

struct MaskGuard {
    file: File,
}

impl MaskGuard {
    fn enable(file: File, mask: u64) -> Result<Self> {
        file.write_at(&mask.to_le_bytes(), 16)
            .context("failed to enable trace_mask in telemetry.ring")?;
        Ok(Self { file })
    }
}

impl Drop for MaskGuard {
    fn drop(&mut self) {
        let _ = self.file.write_at(&0u64.to_le_bytes(), 16);
    }
}

pub async fn run(args: ProfileArgs, sock: &Path) -> Result<()> {
    let vms: Vec<VmInstance> = uds_json(sock, Method::GET, "/v1/vms", None::<&()>).await?;
    let running: Vec<&VmInstance> = vms
        .iter()
        .filter(|v| matches!(v.status, VmStatus::Running | VmStatus::Starting))
        .collect();

    let vm = if let Some(ref target) = args.vm {
        running
            .iter()
            .copied()
            .find(|v| v.id == *target || v.name.as_deref() == Some(target.as_str()))
            .with_context(|| format!("running VM '{target}' not found (check `bare ps`)"))?
    } else if running.len() == 1 {
        running[0]
    } else if running.is_empty() {
        bail!("no running VMs found; start or query a model first, then run `bare profile`");
    } else {
        let list = running
            .iter()
            .map(|v| format!("{} ({})", v.id, v.image_ref))
            .collect::<Vec<_>>()
            .join(", ");
        bail!("multiple VMs running ({list}); pass a VM ID: `bare profile <vm-id>`");
    };

    let ring_path = vm.bundle_dir.join("telemetry.ring");
    if !ring_path.exists() {
        bail!(
            "telemetry ring not found at {} (this shim may not support flight-recorder probes yet)",
            ring_path.display()
        );
    }

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&ring_path)
        .with_context(|| format!("failed to open {}", ring_path.display()))?;

    let mut hdr = [0u8; 64];
    file.read_exact_at(&mut hdr, 0)
        .context("failed to read telemetry.ring header")?;
    if &hdr[0..8] != MAGIC {
        bail!("invalid telemetry.ring magic in {}", ring_path.display());
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let capacity = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as u64;
    let initial_seq = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let pid = u32::from_le_bytes(hdr[40..44].try_into().unwrap());

    if version != 1 || capacity == 0 || !capacity.is_power_of_two() {
        bail!("unsupported telemetry.ring version={version} capacity={capacity}");
    }

    let mask = if args.no_decode {
        MASK_ALL & !MASK_DECODE
    } else {
        MASK_ALL
    };

    let guard = MaskGuard::enable(file.try_clone()?, mask)?;
    println!(
        "Attached flight-recorder to {} ({}, pid={}) via {}",
        vm.id,
        vm.image_ref,
        pid,
        ring_path.display()
    );
    println!(
        "Probes enabled: mask=0x{mask:02x}{}  (Ctrl+C to detach & restore zero-overhead mode)",
        if args.duration > 0 {
            format!(" for {}s", args.duration)
        } else {
            String::new()
        }
    );
    if !args.quiet {
        println!(
            "{:<10} {:<15} {:>10}  {}",
            "REL_MS", "PROBE", "DUR", "DETAIL"
        );
    }

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop_flag = Arc::clone(&stop);
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            stop_flag.store(true, Ordering::SeqCst);
        });
    }

    let started = Instant::now();
    let deadline = if args.duration > 0 {
        Some(started + Duration::from_secs(args.duration))
    } else {
        None
    };

    let mut read_seq = initial_seq;
    let mut base_ts_ns: Option<u64> = None;
    let mut captured: Vec<RingEvent> = Vec::new();
    let mut buf = [0u8; EVENT_SIZE as usize];
    let mut seq_buf = [0u8; 8];

    while !stop.load(Ordering::SeqCst) {
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            break;
        }
        file.read_exact_at(&mut seq_buf, 24)?;
        let write_seq = u64::from_le_bytes(seq_buf);
        if write_seq > read_seq {
            if write_seq - read_seq > capacity {
                read_seq = write_seq - capacity;
            }
            while read_seq < write_seq {
                let slot = read_seq & (capacity - 1);
                let off = HEADER_SIZE + slot * EVENT_SIZE;
                file.read_exact_at(&mut buf, off)?;
                let ev = RingEvent {
                    ts_ns: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                    dur_us: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
                    kind: u16::from_le_bytes(buf[12..14].try_into().unwrap()),
                    flags: u16::from_le_bytes(buf[14..16].try_into().unwrap()),
                    arg0: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
                    arg1: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
                };
                let t0 = *base_ts_ns.get_or_insert(ev.ts_ns);
                if !args.quiet {
                    let rel_ms = ev.ts_ns.saturating_sub(t0) as f64 / 1_000_000.0;
                    let dur_s = format_dur_us(ev.dur_us);
                    println!(
                        "{:<10.2} {:<15} {:>10}  {}",
                        rel_ms,
                        kind_name(ev.kind),
                        dur_s,
                        format_detail(ev)
                    );
                }
                captured.push(ev);
                read_seq += 1;
            }
        } else {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    drop(guard); // explicitly flip trace_mask back to 0

    println!();
    print_summary(&captured);

    if let Some(out_path) = &args.out {
        write_perfetto_json(out_path, pid, &vm.image_ref, &captured)?;
        println!(
            "Wrote Perfetto / Chrome Trace JSON ({} events) to {}",
            captured.len(),
            out_path.display()
        );
        println!("Open in https://ui.perfetto.dev");
    }

    println!("Detached cleanly (trace_mask=0, zero-overhead mode restored).");
    Ok(())
}

fn kind_name(kind: u16) -> &'static str {
    match kind {
        KIND_REQ_START => "req.start",
        KIND_REQ_END => "req.end",
        KIND_TOKENIZE => "tokenize",
        KIND_PREFIX_CACHE => "prefix.cache",
        KIND_PREFILL_CHUNK => "prefill.chunk",
        KIND_DECODE_STEP => "decode.step",
        KIND_KV_SNAPSHOT => "kv.snapshot",
        _ => "unknown",
    }
}

fn format_dur_us(us: u32) -> String {
    if us == 0 {
        "-".into()
    } else if us >= 1_000_000 {
        format!("{:.2}s", us as f64 / 1_000_000.0)
    } else if us >= 1000 {
        format!("{:.2}ms", us as f64 / 1000.0)
    } else {
        format!("{us}us")
    }
}

fn format_detail(ev: RingEvent) -> String {
    match ev.kind {
        KIND_REQ_START => format!("prompt_toks={} max_toks={}", ev.arg0, ev.arg1),
        KIND_REQ_END => format!(
            "gen_toks={} majflt={}{}",
            ev.arg0,
            ev.arg1,
            if ev.arg1 > 0 { " (!)" } else { "" }
        ),
        KIND_TOKENIZE => format!("prompt_toks={} sys_prefix={}", ev.arg0, ev.arg1),
        KIND_PREFIX_CACHE => format!(
            "{} cached={}/{}",
            if ev.flags == 1 { "HIT" } else { "MISS" },
            ev.arg0,
            ev.arg1
        ),
        KIND_PREFILL_CHUNK => {
            let tps = if ev.dur_us > 0 {
                (ev.arg0 as f64) / (ev.dur_us as f64 / 1_000_000.0)
            } else {
                0.0
            };
            format!("chunk={} pos0={} ({:.0} tok/s)", ev.arg0, ev.arg1, tps)
        }
        KIND_DECODE_STEP => {
            let tps = if ev.dur_us > 0 {
                1_000_000.0 / (ev.dur_us as f64)
            } else {
                0.0
            };
            format!("pos={} tok_id={} ({:.1} tok/s)", ev.arg0, ev.arg1, tps)
        }
        KIND_KV_SNAPSHOT => format!(
            "{} pos={}",
            if ev.flags == 1 { "sys_snap" } else { "prompt_snap" },
            ev.arg0
        ),
        _ => format!("arg0={} arg1={}", ev.arg0, ev.arg1),
    }
}

fn print_summary(events: &[RingEvent]) {
    println!("Captured {} probe event(s):", events.len());
    if events.is_empty() {
        return;
    }
    let mut prefill_us: Vec<u32> = Vec::new();
    let mut prefill_toks: u64 = 0;
    let mut decode_us: Vec<u32> = Vec::new();
    let mut cache_hits = 0usize;
    let mut cache_total = 0usize;
    let mut cached_toks_sum = 0u64;
    let mut prompt_toks_sum = 0u64;
    let mut majflt_sum = 0u64;

    for ev in events {
        match ev.kind {
            KIND_PREFILL_CHUNK => {
                prefill_us.push(ev.dur_us);
                prefill_toks += ev.arg0;
            }
            KIND_DECODE_STEP => decode_us.push(ev.dur_us),
            KIND_PREFIX_CACHE => {
                cache_total += 1;
                if ev.flags == 1 {
                    cache_hits += 1;
                }
                cached_toks_sum += ev.arg0;
                prompt_toks_sum += ev.arg1;
            }
            KIND_REQ_END => majflt_sum += ev.arg1,
            _ => {}
        }
    }

    if cache_total > 0 {
        let pct = if prompt_toks_sum > 0 {
            (cached_toks_sum as f64 / prompt_toks_sum as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "  prefix cache:  {cache_hits}/{cache_total} hits ({cached_toks_sum}/{prompt_toks_sum} tokens, {pct:.1}%)"
        );
    }
    if !prefill_us.is_empty() {
        let total_ms = prefill_us.iter().map(|&x| x as f64).sum::<f64>() / 1000.0;
        let tps = if total_ms > 0.0 {
            prefill_toks as f64 / (total_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "  prefill:       {} chunks, {} tokens in {:.1}ms ({:.1} tok/s)",
            prefill_us.len(),
            prefill_toks,
            total_ms,
            tps
        );
    }
    if !decode_us.is_empty() {
        decode_us.sort_unstable();
        let avg_ms = decode_us.iter().map(|&x| x as f64).sum::<f64>() / decode_us.len() as f64 / 1000.0;
        let p50_ms = decode_us[decode_us.len() / 2] as f64 / 1000.0;
        let p95_ms = decode_us[(decode_us.len() * 95 / 100).min(decode_us.len() - 1)] as f64 / 1000.0;
        let tps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
        println!(
            "  decode:        {} steps — avg {:.2}ms ({:.1} tok/s), p50 {:.2}ms, p95 {:.2}ms",
            decode_us.len(),
            avg_ms,
            tps,
            p50_ms,
            p95_ms
        );
    }
    println!("  page faults:   {majflt_sum} major faults");
}

fn write_perfetto_json(
    path: &Path,
    pid: u32,
    model: &str,
    events: &[RingEvent],
) -> Result<()> {
    let base_ns = events.first().map(|e| e.ts_ns).unwrap_or(0);
    let mut trace_events: Vec<Value> = Vec::with_capacity(events.len() + 1);
    trace_events.push(json!({
        "name": "process_name",
        "ph": "M",
        "pid": pid,
        "tid": 1,
        "args": { "name": format!("runbare ({model})") }
    }));

    for ev in events {
        let end_us = ev.ts_ns.saturating_sub(base_ns) as f64 / 1000.0;
        if ev.dur_us > 0 {
            let start_us = (end_us - ev.dur_us as f64).max(0.0);
            trace_events.push(json!({
                "name": kind_name(ev.kind),
                "cat": "runbare",
                "ph": "X",
                "ts": start_us,
                "dur": ev.dur_us,
                "pid": pid,
                "tid": 1,
                "args": {
                    "flags": ev.flags,
                    "arg0": ev.arg0,
                    "arg1": ev.arg1,
                    "detail": format_detail(*ev)
                }
            }));
        } else {
            trace_events.push(json!({
                "name": kind_name(ev.kind),
                "cat": "runbare",
                "ph": "i",
                "s": "p",
                "ts": end_us,
                "pid": pid,
                "tid": 1,
                "args": {
                    "flags": ev.flags,
                    "arg0": ev.arg0,
                    "arg1": ev.arg1,
                    "detail": format_detail(*ev)
                }
            }));
        }
    }

    let doc = json!({
        "displayTimeUnit": "ms",
        "traceEvents": trace_events
    });
    std::fs::write(path, serde_json::to_vec_pretty(&doc)?)?;
    Ok(())
}
