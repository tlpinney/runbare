# runbare

<p align="left">
  <img src="docs/logo.svg" alt="runbare logo" width="44" height="44" />
</p>

**One tiny binary. Full hardware speed.**

An open-source Rust runtime (`bare` CLI + `bared` scale-to-zero daemon) and pluggable native CUDA/Metal engines for running local and datacenter AI models on **Apple Silicon** and **NVIDIA GPUs** — with drop-in **OpenAI**, **Ollama**, and **Anthropic** API compatibility.

- **Website:** [runbare.dev](https://runbare.dev)

## Quickstart

### 1. Install

```bash
# Shell installer (macOS Apple Silicon & Linux amd64/arm64, SHA-256 verified)
curl -fsSL https://runbare.dev/install.sh | sh

# Or Homebrew
brew install tlpinney/tap/runbare
```

### 2. Start the scale-to-zero daemon (`bared`)

```bash
bare service install
bare service status
```

### 3. Pull or import a model and run

```bash
# Pull from Hugging Face or OCI registry
bare pull qwen3-4b

# Or import existing local Ollama models with zero re-download
bare import --from-ollama qwen3:8b

# Chat, benchmark, or monitor
bare chat qwen3-4b "Explain CUDA Graphs in two sentences"
bare bench qwen3-4b --markdown
bare top
```

## Drop-In APIs (`http://127.0.0.1:8080`)

- **OpenAI API:** `/v1/chat/completions` (streaming SSE + `<tool_call>` parsing), `/v1/embeddings`, `/v1/models`
- **Ollama API:** `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/embed` (bind `:11434` via `bare service install --ollama-listen 127.0.0.1:11434`)
- **Anthropic Messages API:** `/v1/messages` (works with Claude Code via `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)
- **Exclusive GPU Leases:** `POST /v1/lease` and `DELETE /v1/lease/{id}` to coordinate shared GPU boxes cleanly
- **Local Observability:** `/metrics` (Prometheus), `bare top`, `bare trace -f`, and opt-in OTLP (`OTEL_EXPORTER_OTLP_ENDPOINT`)

## Architecture

```text
  bare (CLI)  /  OpenAI · Ollama · Anthropic Clients (:8080)
        │
        ▼
  bared (Scale-to-Zero Daemon)
   ├── hf:// & oci:// Registry Client + SHA-256 Store (~/.bared/)
   ├── SQLite Metadata Index + Exclusive GPU Lease Coordinator
   └── Pluggable Engine Supervisor (1 process per model, 0 GiB when idle)
        ├── engines/gguf_metal   (Apple Silicon Metal)
        ├── engines/gguf_cuda    (NVIDIA CUDA)
        ├── engines/qwen3_hvf    (macOS Hypervisor.framework + Metal)
        └── engines/nemotron3    (CUDA Blackwell / Hopper NVFP4 + MTP)
```

## Building from Source (Rust 1.85+)

```bash
git clone https://github.com/tlpinney/runbare.git
cd runbare
cargo build --release --workspace

mkdir -p ~/.local/bin
cp target/release/bare target/release/bared ~/.local/bin/

# Optional: build open-source native engines
make -C engines/gguf_metal install   # macOS Apple Silicon
make -C engines/gguf_cuda install    # Linux NVIDIA CUDA
```

## Security & Open Source

- **100% open-source (`MIT OR Apache-2.0`):** Every crate and engine in this repository is open-source and buildable from source.
- **Zero telemetry:** No accounts, no analytics, no outbound network calls except explicit `pull`, `push`, or `bare update`.
- **Signed macOS releases:** Official `darwin-arm64` binaries are Apple Developer ID signed, notarized, and backed by SSH-signed `SHA256SUMS.sig` ([signing/allowed_signers](signing/allowed_signers)).
- **Localhost-only by default:** Unprivileged (`0700` data dir, `0600` socket), loopback-only `:8080`.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
