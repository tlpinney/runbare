# runbare Universal GGUF CUDA Engine (`bare-shim-gguf`)

100% open-source, zero-dependency NVIDIA CUDA engine that runs standard GGUF models directly from `mmap` — no Python, no `llama.cpp` dependency, no weight repacking required.

## Supported Architectures & Quants

- **Architectures:** `llama` (Llama 3.2 / 3.1, Mistral, DeepSeek-R1-Distill-Llama), `qwen2` (Qwen 2.5, Qwen2.5-Coder), `qwen3` (Qwen 3).
- **Quantizations:** `Q4_K` (`Q4_K_M`), `Q6_K`, `Q8_0`, `Q4_0`, `F16`, `F32`.

## Build & Install (Linux NVIDIA CUDA)

```bash
cd engines/gguf_cuda
make
make install
```

Pass `CUDA_ARCH="-arch=sm_121"` (or `sm_89`, `sm_90`, `sm_120`) to target a specific GPU architecture.

`make install` puts the engine in `~/.local/libexec/runbare`. If you installed runbare from the `.deb`, it uses `/usr/lib/runbare/shims` instead and may ask for your password, because that package's server runs as its own user.

## Standalone Quick Test

```bash
./build/bare-shim-gguf --model /path/to/model.gguf --prompt "What is 2+2?"
```
