# runbare — Bare-Metal LLM Micro-VM Runtime (`bare` & `bared`)

A lightweight, `containerd`-inspired daemon (`bared`) and CLI (`bare`) for pulling, caching, and running **OS-less bare-metal LLM micro-VMs** across **macOS (`Hypervisor.framework` + Metal)** and **Linux (`/dev/kvm`)**.

## Supported Platforms

| Platform | Hypervisor / Backend | Shim Binary |
| :--- | :--- | :--- |
| **`darwin/arm64`** | Apple `Hypervisor.framework` + Metal | `bare-shim-hvf` |
| **`linux/amd64`** | Linux `/dev/kvm` | `bare-shim-kvm` |
| **`linux/arm64`** | Linux `/dev/kvm` | `bare-shim-kvm` |

## Installation

### Option 1: Prebuilt binaries (`runbare.dev`)
```bash
curl -fsSL https://runbare.dev/install.sh | sh
```
Installs `bare`, `bared`, and (on Linux) `bare-shim-kvm` to `~/.local/bin` and verifies SHA-256 checksums.

### Option 2: Build from source (Rust 1.85+)
```bash
git clone https://github.com/tlpinney/runbare.git
cd runbare
cargo build --release --workspace

mkdir -p ~/.local/bin
cp target/release/bare target/release/bared ~/.local/bin/
# On Linux, also install the KVM shim:
cp target/release/bare-shim-kvm ~/.local/bin/ 2>/dev/null || true
```
Make sure `~/.local/bin` is on your `PATH`:
```bash
export PATH="$HOME/.local/bin:$PATH"
```

> **Linux `/dev/kvm` permissions:** Ensure your user is in the `kvm` group (`sudo usermod -aG kvm "$USER"` and re-login).

## Start the Background Daemon (`bared`)

Install `bared` as a native user background service (`launchd` with `ProcessType=Interactive` on macOS, `systemd --user` on Linux):

```bash
bare service install      # installs & starts bared (socket: ~/.bared/bared.sock, OpenAI proxy: :8080)
bare service status       # verify daemon health & platform
bare service logs         # view recent daemon logs
```

*(Other service commands: `bare service restart`, `bare service stop`, `bare service uninstall`.)*

## Quickstart

```bash
# Pull a multi-arch bare-metal VM image from Hugging Face or an OCI registry
# (set HF_TOKEN or login via ~/.cache/huggingface/token for private repos)
bare pull hf://tlpinney/runbare-qwen3-4b

# List locally cached images
bare images

# Run a VM instance (or just hit http://127.0.0.1:8080/v1/chat/completions for scale-to-zero auto-boot)
bare run hf://tlpinney/runbare-qwen3-4b
bare ps
```

Send an OpenAI-compatible request:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hf://tlpinney/runbare-qwen3-4b",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Hello from bare metal!"}]
  }'
```

## Importing & Publishing Multi-Arch Images

```bash
# Import local artifacts (bare-metal kernel + zero-copy Q4M3 weights + optional EAGLE-3 speculator)
bare import local/qwen3-4b:darwin-arm64 \
  --kernel ./qwen3.bin \
  --weights ./Qwen3-4B-Instruct-2507.q4m3 \
  --speculator ./Qwen3-4B-Instruct-2507.eagle3.apache2.q4m3.v1.cache \
  --arch qwen3 --quant q4m3 --kv-q8 --eagle --ctx 32768

# Push (and merge across architectures) to Hugging Face or an OCI registry
bare push --merge --readme ./README.md local/qwen3-4b:darwin-arm64 --to hf://tlpinney/runbare-qwen3-4b
bare push --merge local/qwen3-4b:darwin-arm64 --to oci://ghcr.io/tlpinney/runbare-qwen3-4b:v1
```

## Architecture

```text
  bare (CLI)  /  OpenAI Clients (:8080)
        │  HTTP over Unix socket (~/.bared/bared.sock)
        ▼
  ┌─────────────────────────────────────────────────────────┐
  │ bared (Daemon)                                          │
  │  • Registry Fetcher/Pusher (hf:// + oci://)             │
  │  • Content-Addressable Store (~/.bared/blobs/sha256/)   │
  │  • SQLite Metadata Index (~/.bared/metadata.db)         │
  │  • Shim Supervisor + :8080 OpenAI Scale-to-Zero Proxy   │
  └───────────┬─────────────────────────────┬───────────────┘
              │ spawns (1 process = 1 VM)   │
              ▼                             ▼
     bare-shim-hvf (macOS)         bare-shim-kvm (Linux)
```

## Workspace Layout

- `crates/bare-spec` — OCI-compatible manifest (`application/vnd.runbare.*`), multi-arch image index, `ImageRef` (`hf://`, `oci://`, `local`), `Platform`, `ShimBundleSpec`, and daemon API types.
- `crates/bare-store` — SHA-256 Content-Addressable Store (CAS) and SQLite WAL metadata index.
- `crates/bare-registry` — Hugging Face (`hf://`, LFS Batch + NDJSON Commit API) and OCI Distribution v2 (`oci://`) pull & multi-arch `--merge` push.
- `crates/bared` — Daemon with Unix-socket control API, per-VM shim supervisor, and OpenAI HTTP/SSE scale-to-zero proxy.
- `crates/bare-cli` — `bare` CLI (`info`, `pull`, `push`, `import`, `images`, `rmi`, `run`, `ps`, `stop`, `rm`, `logs`, `service`).
- `crates/bare-shim-kvm` — Native Linux `/dev/kvm` bare-metal micro-VM shim (`kvm-ioctls`).

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
