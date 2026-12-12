# runbare - Bare-Metal Tiny Engines

A lightweight, `containerd`-inspired daemon (`bared`) and CLI (`bare`) for pulling, caching, and running **OS-less bare-metal LLM micro-VMs** across **macOS (`Hypervisor.framework` + Metal)** and **Linux (`/dev/kvm`)** — zero Docker, zero Python, **87 ms** cold boot, **2.5–3.8×** faster decode than `llama.cpp` & Apple MLX on Apple Silicon, and **drop-in Ollama, OpenAI, and Anthropic API compatibility**.

![Cold Boot-to-Decode Race: runbare vs llama.cpp vs Apple MLX vs Ollama](docs/boot-to-decode.gif)

## Benchmarks (Apple M3 · Qwen3-4B-Instruct-2507 · 32K ctx)

| Engine | Cold Boot | Prose | Code | Math | PP512 | 5.5K ctx |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`runbare` (`Q4M3` + EAGLE-3)** | **87 ms** | **58.2 (61.2)** | **82.3** | **103.3** | **374.2** | **34.4 tok/s** |
| `llama.cpp` (`Q4_K_M`+spec / `Q8_0`) | 0.9–1.8 s | 23.0 / 18.0 | 28.8 / 18.4 | 27.2 / 17.1 | 204.8 / 307.0 | 23.4 / 14.0 |
| Apple MLX (`4bit` / `8bit`) | ~3,300 ms | 32.9 / 16.9 | 30.1 / 17.0 | 31.4 / 17.3 | 346.4 / 315.2 | 22.7 / 14.4 |
| Ollama v0.40.11 (`Q4_K_M`) | ~3,580 ms | 31.1 | 30.1 | 30.8 | 309.6 | 22.1 tok/s |
| Mirai `uzu` (v0.7.5) | — | 76.0 | 78.4 | — | 364.2 | 34.1s wall |

## Quickstart

### 1. Install
Prebuilt release binaries are published for **Apple Silicon (`darwin-arm64`, Apple Developer ID signed)**, **Linux `amd64`**, and **Linux `arm64`**:

```bash
# Homebrew (macOS & Linux — installs `bare`, `bared`, shims, and shell completions)
brew install tlpinney/tap/runbare

# Or via shell installer (SHA-256 verified, no sudo)
curl -fsSL https://runbare.dev/install.sh | sh
```

*(Places `bare` in `bin/` and `bared` + bundled VM shims in `libexec/runbare/`, keeping `PATH` clean. Update anytime with `brew upgrade runbare` or `bare update`.)*

> **Linux `/dev/kvm` permissions:** Ensure your user is in the `kvm` group (`sudo usermod -aG kvm "$USER"` and re-login).

### 2. Start the background daemon (`bared`)
Installs and starts `bared` as a native user service (`launchd` with `ProcessType=Interactive` on macOS, `systemd --user` on Linux). Defaults to `--mode desktop` (`max_loaded_models=1`, auto-evicting idle VMs on model switch); pass `--mode server` for multi-model servers:

```bash
bare service install
bare service status
```

### 3. Pull, benchmark, and chat

```bash
# List curated models you can pull by short alias
bare models

# Pull Qwen3-4B (2.6 GiB, 32K ctx)
bare pull qwen3-4b

# Reproduce TTFT, decode, and prefill benchmarks on your own machine
bare bench qwen3-4b --markdown

# One-shot streaming prompt or interactive REPL (auto-boots on first request)
bare chat qwen3-4b "Explain how an OS-less micro-VM boots"
```

`bared` exposes:
- **Drop-in Ollama API:** `http://127.0.0.1:8080/api/*` (or bind `:11434` via `--ollama-listen 127.0.0.1:11434` / `BARE_OLLAMA_LISTEN`) — supports `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/embed`, `/api/embeddings`, streaming NDJSON, tools, vision `images[]`, and `think`.
- **OpenAI API:** `http://127.0.0.1:8080/v1/chat/completions`, `/v1/embeddings`, & `/v1/models` (works with `pi`, Cursor, Open WebUI, Continue, Cline, etc.)
- **Anthropic Messages API:** `http://127.0.0.1:8080/v1/messages` (works with Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=runbare claude`)
- **Prometheus metrics:** `http://127.0.0.1:8080/metrics` (scrape-ready for Prometheus, Grafana Alloy, VictoriaMetrics, etc.)
- **Opt-in OpenTelemetry (OTLP/HTTP) traces:** Set `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` (plus optional `OTEL_SERVICE_NAME` / `OTEL_EXPORTER_OTLP_HEADERS`) to push per-request and phase spans (`cold_boot`, `tokenize`, `prefill`, `decode`) to Jaeger, Grafana Tempo, or any OTLP collector. Disabled by default (zero outbound traffic).
- **Speech-to-text hook:** `http://127.0.0.1:8080/v1/audio/transcriptions` (OpenAI multipart). `bared` reads only the `model` field and forwards the request unchanged to that model's engine, which serves the transcription API on its endpoint. Audio engines are packaged outside this repo.

## Drop-In Ollama Replacement

Already have tools, agents, IDE plugins, or scripts talking to Ollama? Keep your existing client code and swap the backend in seconds — **no wrapper tax, no forced cloud accounts, no `-cloud` model upsells, and strict localhost-only isolation**:

```bash
# Option A: Point any Ollama client/SDK at bared's default port
export OLLAMA_HOST=http://127.0.0.1:8080

# Option B: Bind Ollama's default port (11434) directly for zero-config drop-in
bare service install --ollama-listen 127.0.0.1:11434
# (or pass `--ollama-listen 127.0.0.1:11434` / `BARE_OLLAMA_LISTEN=127.0.0.1:11434` to `bared`)

# Already pulled models in Ollama? Import them directly with zero re-download:
bare import --from-ollama llama3.2:3b
bare import --from-ollama qwen2.5:3b
bare import --from-ollama qwen3:4b-instruct-2507-q4_K_M
```

Works out of the box with Open WebUI, Continue, Cline, LangChain, LlamaIndex, and the official Ollama Python/JS SDKs:

- **Native speed + universal GGUF (Apple Silicon & NVIDIA):** Specialized bare-metal engine (`engines/qwen3_hvf`) for **87 ms** boot & **2.5–3.8×** decode, plus 100% open-source zero-dependency GGUF engines (`engines/gguf_metal` on Apple Silicon & `engines/gguf_cuda` on NVIDIA CUDA) for **Llama 3.2/3.1, Qwen 2.5, Qwen 3, and Mistral** (`Q4_K_M`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`).
- **Zero outbound telemetry:** Zero account sign-ins, zero analytics or phone-home requests (all traces & metrics stay strictly local in `~/.bared/`), and zero silent proxying to hosted cloud tiers.
- **Hardened local runtime:** Loopback-only by default, unprivileged (`0700` data dir, `0600` control socket), zero-pickle `mmap` weight loading, and 1-process-per-VM isolation.
- **Full `/api/*` parity:** `GET /` (`"Ollama is running"`), `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat` (streaming NDJSON, tool calling, vision `images[]`, `think`), `/api/generate`, `/api/embed`, and `/api/embeddings`.

### Observability, Diagnostics & Management

```bash
bare top                             # live btop-style TUI dashboard (sparkline, RSS, TTFT, tok/s, logs)
bare trace -f                        # live-tail per-request boot, TTFT, prefill, decode, KV cache & page faults
bare profile --out trace.json        # zero-overhead mmap flight-recorder -> open in https://ui.perfetto.dev
bare doctor --fix                    # check health, PATH hygiene, stale sockets & zombie shims
bare ps                              # list running micro-VMs
bare stop --all                      # stop all running micro-VMs
bare update                          # self-update bare, bared, and bundled shims (SHA-256 verified)
bare version                         # print CLI and daemon versions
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

Use local `runbare` models (`qwen3-4b` and any pulled image) directly inside [Pi](https://pi.dev) with [**`pi-runbare`**](https://github.com/tlpinney/pi-runbare):

```bash
pi install git:github.com/tlpinney/pi-runbare
pi --provider runbare --model qwen3-4b
```

## Building from Source (Rust 1.85+)

```bash
git clone https://github.com/tlpinney/runbare.git
cd runbare
cargo build --release --workspace

mkdir -p ~/.local/bin
cp target/release/bare target/release/bared ~/.local/bin/
# On macOS (Apple Silicon), also build & install the open-source Metal engines:
make -C engines/qwen3_hvf install
make -C engines/gguf_metal install

# On Linux (NVIDIA CUDA), build & install the open-source GGUF CUDA engine:
make -C engines/gguf_cuda install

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

## Security & Transparency

- **100% open-source default build:** `bare`, `bared`, `bare-spec`, `bare-store`, `bare-registry`, `bare-shim-kvm`, `engines/qwen3_hvf` (`bare-shim-hvf`), `engines/gguf_metal` & `engines/gguf_cuda` (`bare-shim-gguf`), `engines/qwen3_embed`, and the engine host runtimes in `engines/` are 100% open-source (`MIT OR Apache-2.0`) and buildable from source.
- **Zero outbound telemetry:** `bare` and `bared` send zero analytics, crash reports, or usage telemetry. All diagnostics (`bare top`, `bare trace`, `/ui`) stay strictly local in `~/.bared/`; outbound network requests occur only when you explicitly pull/push a model image or run `bare update`.
- **Signed & Apple-notarized macOS binaries:** Official `darwin-arm64` release binaries (`bare`, `bared`) are code-signed with an Apple **Developer ID Application** certificate (`--options runtime --timestamp`), **notarized by Apple**, and backed by SSH-signed `SHA256SUMS.sig` (verifiable against [`signing/allowed_signers`](signing/allowed_signers) and `github.com/tlpinney` SSH signing keys).
- **Localhost-only & unprivileged:** No `sudo` required. `bared` restricts `~/.bared` (`0700`) and `~/.bared/bared.sock` (`0600`) to your user account and binds only `127.0.0.1:8080` (configurable or disableable via `--openai-listen ""`). Spawned engine processes bind loopback-only ephemeral ports and make **zero outbound network requests**.
- **Zero-pickle model loading:** Model images are flat binary tensor files (`mmap`'d raw weights) + JSON `tokenizer.json` — no Python runtime and no `pickle` deserialization.

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
