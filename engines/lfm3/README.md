# runbare LFM3-1.7B Engine (Open Metal Host + Precompiled Kernels)

This directory contains the open-source Apple Silicon host runtime, safetensors/tokenizer loader, prompt-lookup speculative decoder, and `bare-engine-v1` Unix-socket IPC connector for Liquid AI's **LFM3-1.7B** (`Lfm3ForCausalLM`: 13x ShortConv + 6x Full GQA + 5x Sliding-Window Attention, MLX affine 4/6/8-bit weights, `1.08 GiB` RAM).

OpenAI-compatible HTTP/SSE serving (`/v1/chat/completions`, ChatML templating, metrics) is handled centrally by `bared`.

## Kernel Library Resolution

`metal/` compiles with plain `swiftc -O` and loads a precompiled Metal library at runtime:
- **Apple9 (M3 / M4):** `lfm3.metallib` (Metal 3.1 native `bfloat`)
- **Apple7 / Apple8 (M1 / M2):** `lfm3_apple7.metallib` (auto-selected when `device.supportsFamily(.apple9)` is false)

Search order: `--metallib <path>`, `$RUNBARE_LFM3_METALLIB`, next to the binary, or `~/.local/share/runbare/kernels/`.

## Build & Run (macOS Apple Silicon)

```bash
cd engines/lfm3/metal
make

# Benchmark prefill + decode + speculative verify
./runbare-lfm3-metal --model /path/to/lfm3-1.7b --metallib /path/to/lfm3.metallib --bench 512

# Run over Unix-socket IPC for bared
./runbare-lfm3-metal --model /path/to/lfm3-1.7b --metallib /path/to/lfm3.metallib --unix-sock /tmp/lfm3.sock
```
