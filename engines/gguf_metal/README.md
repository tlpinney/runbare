# runbare Universal GGUF Metal Engine (`bare-shim-gguf`)

100% open-source, zero-dependency Apple Silicon Metal engine that runs standard GGUF models directly from zero-copy `mmap` (`MTLDevice.makeBuffer(bytesNoCopy:...)`) — no Python, no `llama.cpp` dependency, no weight repacking required.

## Supported Architectures & Quants

- **Architectures:** `llama` (Llama 3.2 / 3.1, Mistral, DeepSeek-R1-Distill-Llama), `qwen2` (Qwen 2.5, Qwen2.5-Coder), `qwen3` (Qwen 3).
- **Quantizations:** `Q4_K` (`Q4_K_M`), `Q6_K`, `Q8_0`, `Q4_0`, `F16`, `F32`.

## Build & Install (macOS Apple Silicon)

```bash
cd engines/gguf_metal
make
make install
```

## Standalone Quick Test

```bash
./build/bare-shim-gguf --model /path/to/model.gguf --prompt "Explain mmap in two sentences."
```
