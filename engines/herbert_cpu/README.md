# `oei-herbert` (OEI v1 Engine)

A minimal, MIT/Apache-2.0 **OEI v1** (`oei-exec-v1`) engine adapter for Philippe Anel's MIT-licensed **Herbert** inference engines:
- **CPU JIT (`herbert-jit-q4`)**: x86-64 AVX-512/AVX2, AArch64 NEON, RISC-V RVV
- **Vulkan SPIR-V (`herbert-vk-q4`)**: Intel Arc, AMD, and Vulkan GPUs

## What It Implements (`oei-exec-v1`)

1. Accepts `--spec <path/to/spec.json>` (both OEI v1 and legacy `ShimBundleSpec`).
2. Launches `herbert-jit-llama-serve` (or `herbert-vk-llama-serve` with `--backend vulkan`) against the model directory from `spec.json`.
3. Emits a 1-line JSON `ready` event to `stdout` with `bootMs` and live RSS `ramBytes`.
4. Serves `GET /healthz` and proxies `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`, and SSE streams over either TCP or Unix domain socket (`http-uds`).
5. Handles `SIGTERM` with clean child drain and exit code `0`, and returns standard exit codes (`2–5`) on spec, binary, or asset errors.

## Build & Install

```bash
make install
```
