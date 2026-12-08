# runbare Qwen4-35B-A3B Engine (Open Host + Precompiled Kernels)

This directory contains the open-source host runtime, weight/tokenizer loader, NVMe Layer-1 PLE streamer, and `bare-engine-v1` Unix-socket IPC connector for Qwen4-35B-A3B (`EXL3`) on both Apple Silicon (Metal) and NVIDIA CUDA. OpenAI-compatible HTTP/SSE serving (`/v1/chat/completions`, ChatML templating, `<think>` reasoning splitting, metrics) is handled centrally by `bared`.

The low-level GPU compute kernels are decoupled behind a minimal binary boundary:

- **macOS (Apple Silicon Metal):** `metal/` compiles with plain `swiftc -O` and loads a precompiled `qwen4_metal.metallib` at runtime (`--metallib <path>`, `$RUNBARE_QWEN4_METALLIB`, `<exe_dir>/qwen4_metal.metallib`, or `~/.local/share/runbare/kernels/qwen4_metal.metallib`).
- **Linux (NVIDIA CUDA):** `cuda/` compiles with plain `g++ -O3` (no `nvcc` required) and links against the precompiled `librunbare_qwen4_cuda.so` via the pure C ABI in `cuda/runbare_qwen4_kernels.h`.

## Building

### Apple Silicon (Metal)
```bash
cd engines/qwen4/metal
make
./runbare-qwen4-metal --metallib /path/to/qwen4_metal.metallib --cache /path/to/model.cache --tokenizer /path/to/tokenizer.json --unix-sock /tmp/qwen4.sock
```

### Linux (CUDA)
```bash
cd engines/qwen4/cuda
make KERNEL_LIBDIR=/path/to/dir/with/librunbare_qwen4_cuda.so
./runbare-qwen4-cuda --cache /path/to/model.cache --tokenizer /path/to/tokenizer.json --unix-sock /tmp/qwen4.sock
```
