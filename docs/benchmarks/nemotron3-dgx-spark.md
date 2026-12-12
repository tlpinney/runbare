# Nemotron-3 Super 120B-A12B on NVIDIA DGX Spark (GB10, `sm_121`)

Single-stream (`B=1`) local inference benchmark for `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` on a single **NVIDIA DGX Spark** (GB10 Grace Blackwell, 128 GB unified LPDDR5x @ 273 GB/s, `sm_121`).

## Results Summary (`B=1` Single-Stream Decode)

| Engine | Weights | Resident RAM | Decode `tok/s` | Notes |
|---|---|---:|---:|---|
| `llama.cpp` / Ollama | GGUF Q4 | ~65 GiB | 14.1–14.4 tok/s | Bandwidth-bound |
| `vLLM` / `SGLang` | Official NVFP4 + MTP | ~66 GiB | 16.0–23.4 tok/s | Official GB10 baseline |
| **`runbare` (`v0.1.15`, plain `B=1`)** | **Official NVFP4** | 64.62 GiB | **16.6 tok/s** | Zero speculative decoding |
| **`runbare` (`v0.1.15`, Native MTP `B=1`)** | **Official NVFP4 + MTP** | 66.33 GiB | **26.4 tok/s** | 160-tok Python LRU cache (`74.3%` MTP, lossless greedy) |
| **`runbare` (`v0.1.15`, Batched `B=4`)** | **Official NVFP4** | 65.3 GiB | **35.4 agg tok/s** | 4 independent concurrent streams (`8.84 tok/s` per stream) |
| **`runbare` (`v0.1.15`, Batched `B=8`)** | **Official NVFP4** | 66.1 GiB | **45.5 agg tok/s** | 8 independent concurrent streams (`5.69 tok/s` per stream) |
| **`runbare` (`v0.1.15`, Compact + MTP `B=1`)** | **3.25-bpw + MTP** | **49.92 GiB** | **25.1–35.0 tok/s** | `25.1 tok/s` Python / `35.0 tok/s` reasoning |

## Reproduce on Your DGX Spark (3 Steps)

### 1. Install `runbare` + the `sm_121` Engine Bundle
```bash
# Install bare + bared daemon
sudo dpkg -i runbare_0.1.15_arm64.deb

# Install the linux/arm64 sm_121 Nemotron-3 engine binaries
mkdir -p ~/.local/libexec/runbare
tar -xzf runbare-nemotron3-sm121-v0.1.15.tar.gz -C ~/.local/libexec/runbare
```

#### Optional: Build the CUDA Kernel Library from Source
The Nemotron-3 CUDA kernels are open-source (Apache-2.0) in [**`tlpinney/runbare-shims`**](https://github.com/tlpinney/runbare-shims):

```bash
git clone https://github.com/tlpinney/runbare-shims.git
cd runbare-shims

# Native build on DGX Spark (CUDA Toolkit 13.0+)
make nemotron3-native ARCH=sm_121
cp build/librunbare_nemotron3_cuda.so ~/.local/libexec/runbare/

# Or cross-compile via Docker from macOS / x86_64
make nemotron3-cuda-sm121
```

### 2. Download & Pack NVIDIA's Official NVFP4 Checkpoint Locally
```bash
mkdir -p ~/nemotron3-super-120b && cd ~/nemotron3-super-120b
huggingface-cli download nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --local-dir . --local-dir-use-symlinks False

~/.local/libexec/runbare/runbare-nemotron3-pack \
  --model-dir . \
  --out nemotron3-super-120b.rbcache \
  --mtp-out nemotron3-mtp.rbcache \
  --compact
```

### 3. Run the Exact Benchmark (`temp=0`, Greedy, Official NVFP4 + Native MTP & Batched)
```bash
# Single-stream B=1 with Native MTP (26.4 tok/s)
~/.local/libexec/runbare/runbare-nemotron3-cuda \
  --weights nemotron3-super-120b.rbcache \
  --mtp nemotron3-mtp.rbcache --draft-k 3 \
  --tokenizer tokenizer.json \
  --max-tokens 160 --temp 0 \
  --prompt "Write a clean Python LRU cache class using OrderedDict with get and put methods."

# Multi-stream concurrent batching (B=4 -> 35.4 agg tok/s, B=8 -> 45.5 agg tok/s)
~/.local/libexec/runbare/runbare-nemotron3-cuda \
  --weights nemotron3-super-120b.rbcache \
  --tokenizer tokenizer.json \
  --bench-batch 8 --max-tokens 64
```

Or import into `bared` for scale-to-zero OpenAI `/v1/chat/completions` serving:
```bash
bare import nemotron3-super-120b:latest \
  --weights ~/nemotron3-super-120b/nemotron3-super-120b.rbcache \
  --speculator ~/nemotron3-super-120b/nemotron3-mtp.rbcache \
  --tokenizer ~/nemotron3-super-120b/tokenizer.json \
  --arch nemotron3 --quant nvfp4 --ctx 8192
```
