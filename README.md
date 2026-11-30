# bared & bare — Bare-Metal LLM Micro-VM Runtime (`runbare.dev`)

A lightweight, `containerd`-inspired daemon (`bared`) and CLI (`bare`) for pulling, caching, and running **OS-less bare-metal LLM micro-VMs** across **macOS (`Hypervisor.framework` + Metal)** and **Linux (`/dev/kvm`)**.

## Architecture

```text
  bare (CLI)  /  OpenAI Clients (:8080)
        │  HTTP over Unix socket (~/.bared/bared.sock)
        ▼
  ┌─────────────────────────────────────────────────────────┐
  │ bared (Daemon)                                          │
  │  • Registry Fetcher (hf:// + oci://)                    │
  │  • Content-Addressable Store (~/.bared/blobs/sha256/)   │
  │  • SQLite Metadata Index (~/.bared/metadata.db)         │
  │  • Shim Supervisor + :8080 OpenAI Scale-to-Zero Proxy   │
  └───────────┬─────────────────────────────┬───────────────┘
              │ spawns (1 process = 1 VM)   │
              ▼                             ▼
     bare-shim-hvf (macOS)         bare-shim-kvm (Linux)
```

## Workspace Layout

- `crates/bare-spec` — OCI-compatible manifest (`application/vnd.runbare.*`), multi-arch image index, `ImageRef` (`hf://`, `oci://`, `local://`), `Platform`, `ShimBundleSpec`, and daemon API types.
- `crates/bare-store` — SHA-256 Content-Addressable Store (CAS), 16 KiB-aligned packed cache directory, and SQLite metadata database.
- `crates/bare-registry` — Pluggable Hugging Face (`hf://`) and OCI Distribution v2 (`oci://`) image pullers with SHA-256 verification.
- `crates/bared` — Daemon with Unix-socket control API, per-VM shim process supervisor, and OpenAI-compatible HTTP/SSE proxy.
- `crates/bare-cli` — `bare` CLI (`pull`, `import`, `images`, `rmi`, `run`, `ps`, `stop`, `rm`, `logs`).

## Quickstart

```bash
# Build `bared` and `bare`
cargo build --release

# Start the daemon (default socket: ~/.bared/bared.sock, OpenAI proxy: 127.0.0.1:8080)
./target/release/bared

# Import an existing custom-kernel build locally
./target/release/bare import local/qwen3-4b:q4m3-eagle \
  --kernel ~/code/custom-kernel/build/qwen3.bin \
  --weights ~/code/custom-kernel/Qwen3-4B-Instruct-2507-Q8_0.gguf \
  --speculator ~/code/custom-kernel/build/Qwen3-4B-Instruct-2507.eagle3.q4m3.v1.cache \
  --arch qwen3 --quant q4m3 --kv-q8 --ctx 32768

# Or pull directly from Hugging Face / OCI registry
./target/release/bare pull hf://Qwen/Qwen3-4B-Instruct-2507-GGUF:Qwen3-4B-Instruct-2507-Q8_0.gguf

# List images and run a VM instance
./target/release/bare images
./target/release/bare run local/qwen3-4b:q4m3-eagle --shim ~/code/custom-kernel/build/qwen3-turbo-vm
./target/release/bare ps
```
