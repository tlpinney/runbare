# runbare

<p align="left">
  <img src="docs/logo.svg" alt="runbare logo" width="44" height="44" />
</p>

**The bare essentials for local AI.**

A small, open-source model server for **Macs** and **NVIDIA GPUs**. It loads a model when you call it, frees the memory when you're done, and works with **OpenAI**, **Ollama**, and **Anthropic** clients.

- **Website:** [runbare.dev](https://runbare.dev)

## Quickstart

### 1. Install

```bash
# Shell installer (macOS Apple Silicon & Linux amd64/arm64, SHA-256 verified)
curl -fsSL https://runbare.dev/install.sh | sh

# Or Homebrew
brew install tlpinney/tap/runbare
```

On Ubuntu and DGX Spark, use the `.deb` if you have sudo. It runs the server as a system service that starts at boot, so you can skip step 2:

```bash
curl -fLo runbare.deb "https://github.com/tlpinney/runbare/releases/download/v0.1.21/runbare_0.1.21_$(dpkg --print-architecture).deb"
sudo dpkg -i runbare.deb
```

The Mac download includes the engines. On Linux with an NVIDIA GPU, also build the CUDA engine (needs the CUDA toolkit):

```bash
git clone https://github.com/tlpinney/runbare.git
make -C runbare/engines/gguf_cuda install CUDA_ARCH="-arch=sm_120"   # sm_121 for DGX Spark, sm_90 for H100
```

`sm_120` needs CUDA toolkit 12.8 or newer from NVIDIA. The CUDA packages in Ubuntu 24.04 (12.0) and 26.04 (12.4) are too old.

### 2. Start the server

```bash
bare service install
bare service status
```

On a remote Linux machine, also run `sudo loginctl enable-linger $USER` so the server keeps running after you log out.

### 3. Chat with a model

```bash
# Use a model you already have in Ollama, with no second download
bare import --from-ollama qwen3:8b
bare chat qwen3:8b "Hello"

# Or, on a Mac, download one
bare pull qwen3-4b
bare chat qwen3-4b "Hello"

# See what's running
bare top
```

Models unload after five idle minutes by default.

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
  bared (background server)
   ├── hf:// & oci:// Registry Client + SHA-256 Store (~/.bared/)
   ├── SQLite Metadata Index + Exclusive GPU Lease Coordinator
   └── Pluggable Engine Supervisor (1 process per model, 0 GiB when idle)
        ├── engines/gguf_metal   (Mac: GGUF models on Metal)
        ├── engines/gguf_cuda    (NVIDIA: GGUF models on CUDA)
        └── engines/qwen3_hvf    (Mac: Qwen3-4B in a bare-metal micro-VM)
```

Each engine is a separate program. The GGUF engines run directly on the GPU, with no VM, container, or Python. The micro-VM engine runs Qwen3-4B in a tiny virtual machine with no operating system inside, just a kernel of a few kilobytes, and uses the Mac's GPU for the heavy math.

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
