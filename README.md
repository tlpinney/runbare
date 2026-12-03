# runbare — Bare-Metal LLM Micro-VM Runtime (`bare` & `bared`)

A lightweight, `containerd`-inspired daemon (`bared`) and CLI (`bare`) for pulling, caching, and running **OS-less bare-metal LLM micro-VMs** across **macOS (`Hypervisor.framework` + Metal)** and **Linux (`/dev/kvm`)**.

Website & benchmarks: **[runbare.dev](https://runbare.dev)**

## Quickstart

### 1. Install prebuilt binaries
Prebuilt release binaries are published for **Apple Silicon (`darwin-arm64`)**, **Linux `amd64`**, and **Linux `arm64`**:

```bash
curl -fsSL https://runbare.dev/install.sh | sh
```

*(Installs `bare`, `bared`, and on Linux `bare-shim-kvm` from [GitHub Releases](https://github.com/tlpinney/runbare/releases) to `~/.local/bin` with SHA-256 verification.)*

> **Linux `/dev/kvm` permissions:** Ensure your user is in the `kvm` group (`sudo usermod -aG kvm "$USER"` and re-login).

### 2. Start the background daemon (`bared`)
Installs and starts `bared` as a native user service (`launchd` with `ProcessType=Interactive` on macOS, `systemd --user` on Linux):

```bash
bare service install
bare service status
```

### 3. Pull & chat with a bare-metal model image

```bash
# Pull a prebuilt multi-arch image (short alias `qwen3-4b` -> `hf://tlpinney/runbare-qwen3-4b`)
bare pull qwen3-4b

# One-shot streaming prompt (auto-boots the micro-VM on first request)
bare chat qwen3-4b "Explain how an OS-less micro-VM boots"

# Or start an interactive multi-turn chat REPL
bare chat qwen3-4b
```

`bared` exposes:
- **OpenAI API:** `http://127.0.0.1:8080/v1/chat/completions` & `/v1/models` (works with `pi`, Cursor, Open WebUI, etc.)
- **Anthropic Messages API:** `http://127.0.0.1:8080/v1/messages` (works with Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=runbare claude`)
- **Prometheus metrics:** `http://127.0.0.1:8080/metrics`

Manage running micro-VMs and cached images:

```bash
bare top                  # live btop-style TUI dashboard (sparkline, RSS, TTFT, tok/s, logs)
bare bench <model>        # reproducible TTFT, decode, and prefill benchmark (--markdown, --json, --url)
bare ps                   # list running micro-VMs
bare logs -f <vm-id>      # stream shim logs live (supports `-n <lines>`)
bare stop <vm-id>         # stop a running micro-VM
bare images               # list locally cached images
bare service logs         # view daemon logs
```

## Supported Platforms

| Platform | Hypervisor / Backend | Release Archive |
| :--- | :--- | :--- |
| **`darwin/arm64`** (Apple Silicon) | Apple `Hypervisor.framework` + Metal | `runbare-darwin-arm64.tar.gz` |
| **`linux/amd64`** | Linux `/dev/kvm` | `runbare-linux-amd64.tar.gz` |
| **`linux/arm64`** | Linux `/dev/kvm` | `runbare-linux-arm64.tar.gz` |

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

## Shell Completions (zsh & bash)

Generate or install tab-completion scripts directly from `bare`:

```bash
# zsh (recommended: installs ~/.zsh/completions/_bare)
bare completions zsh --install
# Make sure ~/.zshrc includes:
#   fpath=(~/.zsh/completions $fpath)
#   autoload -Uz compinit && compinit

# bash (installs ~/.local/share/bash-completion/completions/bare)
bare completions bash --install

# Or load dynamically in ~/.bashrc:
source <(bare completions bash)
```

## Pi Coding Agent Integration (`pi-runbare`)

Use local `runbare` models (`inkling-2-mini`, `qwen3-4b`, and any pulled image) directly inside [Pi](https://pi.dev) with [**`pi-runbare`**](https://github.com/tlpinney/pi-runbare):

```bash
pi install git:github.com/tlpinney/pi-runbare
pi --provider runbare --model inkling-2-mini
```

## Building from Source (Rust 1.85+)

```bash
git clone https://github.com/tlpinney/runbare.git
cd runbare
cargo build --release --workspace

mkdir -p ~/.local/bin
cp target/release/bare target/release/bared ~/.local/bin/
# On Linux, also install the KVM shim:
cp target/release/bare-shim-kvm ~/.local/bin/ 2>/dev/null || true
```

## Packaging & Publishing Your Own Images

For model authors creating new `runbare` images from local bare-metal artifacts:

```bash
bare import local/qwen3-4b:darwin-arm64 \
  --kernel ./qwen3.bin \
  --weights ./Qwen3-4B-Instruct-2507.q4m3 \
  --speculator ./Qwen3-4B-Instruct-2507.eagle3.apache2.q4m3.v1.cache \
  --arch qwen3 --quant q4m3 --kv-q8 --eagle --ctx 32768

# Push (and merge across architectures) to Hugging Face or an OCI registry
bare push --merge --readme ./README.md local/qwen3-4b:darwin-arm64 --to hf://<user>/<repo>
bare push --merge local/qwen3-4b:darwin-arm64 --to oci://ghcr.io/<user>/<repo>:v1
```

## Workspace Layout

- `crates/bare-spec` — OCI-compatible manifest (`application/vnd.runbare.*`), multi-arch image index, `ImageRef` (`hf://`, `oci://`, `local`), `Platform`, `ShimBundleSpec`, and daemon API types.
- `crates/bare-store` — SHA-256 Content-Addressable Store (CAS) and SQLite WAL metadata index.
- `crates/bare-registry` — Hugging Face (`hf://`, LFS Batch + NDJSON Commit API) and OCI Distribution v2 (`oci://`) pull & multi-arch `--merge` push.
- `crates/bared` — Daemon with Unix-socket control API, per-VM shim supervisor, and OpenAI HTTP/SSE scale-to-zero proxy.
- `crates/bare-cli` — `bare` CLI (`info`, `pull`, `push`, `import`, `images`, `rmi`, `run`, `chat`, `top`, `bench`, `ps`, `stop`, `rm`, `logs`, `service`).
- `crates/bare-shim-kvm` — Native Linux `/dev/kvm` bare-metal micro-VM shim (`kvm-ioctls`).

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
