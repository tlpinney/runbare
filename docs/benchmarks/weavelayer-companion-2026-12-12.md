# Bare-Metal Tiny Engines vs. Agent-Built Python Frameworks
### A Companion Benchmark to *WeaveLayer* (`arXiv:2612.03253`)

*Published with **`runbare v0.1.16`** (`https://runbare.dev`) · December 12, 2026*

---

## 1. Motivation

In [*WeaveLayer: A General-Purpose Inference Framework Designed to Be Built by Coding Agents*](https://arxiv.org/abs/2612.03253), Weiliang Liu (NVIDIA) demonstrates that a single engineer directing coding agents can build a multi-modal inference framework (**393K lines of Python + 68K lines of CUDA/C++**) that beats official vLLM and SGLang on multi-GPU GB300 datacenter clusters.

We wanted to test the opposite end of the same thesis: **what happens when one engineer directing coding agents drops Python and PyTorch entirely and builds *bare-metal tiny engines*?**

Instead of a 400K-line Python orchestrator for datacenter clusters, **`runbare`** compiles standalone, zero-dependency C++/CUDA and Metal/ARM64 tiny engines (`323 KB` to `9.5 MB` stripped binaries) designed for **single-GPU workstations, DGX Spark, and Apple Silicon**.

Because WeaveLayer is an internal NVIDIA framework and not open-sourced, we compare cleanly via **Table 6's open single-GPU benchmark (`Qwen/Qwen3-Embedding-0.6B` at exact matched `BF16` precision)**, and publish our full CUDA source (`MIT OR Apache-2.0`) so anyone can compile and reproduce every number in one command.

---

## 2. Direct Apples-to-Apples Benchmark: `Qwen/Qwen3-Embedding-0.6B` (Matched `BF16`)

In Table 6 of `arXiv:2612.03253`, WeaveLayer evaluates `Qwen3-Embedding` across a **9-workload matrix** at matched precision against official Python-hosted GPU stacks.

We built an open-source bare-metal tiny engine (`runbare/engines/qwen3_embed/qwen3_embed_cuda.cu`, **~500 lines of C++/CUDA**, **`963 KB` stripped**, linking only `libcudart` and `libcublas`) that loads unmodified Hugging Face `BF16` safetensors directly, packs `QKV` and `Gate/Up` GEMMs for cuBLAS Tensor Cores, fuses `QK-RMSNorm + NeoX RoPE`, runs WMMA `BF16` FlashAttention-2 causal SDPA (`D=128`, GQA, FP32 online softmax), and fuses `Residual + RMSNorm` and last-token pooling + L2 normalization.

### Test Environment & Exact Versions
- **Hardware:** `1× NVIDIA GB10` (DGX Spark, `sm_121`, `Driver 580.126.09`, `CUDA 13.0`, idle `0%` GPU utilization under exclusive benchmark lease)
- **Model:** `Qwen/Qwen3-Embedding-0.6B` (`28L`, `H=1024`, `I=3072`, `16Q/8KV`, `D=128`, unmodified upstream `BF16` `model.safetensors`)
- **`runbare`:** `v0.1.16` (`bare-shim-qwen3-embed`, `963 KB` stripped binary, zero Python/PyTorch)
- **Baseline:** `PyTorch 2.14.1+cu130` (`torch.bfloat16`, `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`)
- **Methodology:** 3 warmup passes + 15 timed iterations per `(Batch, SeqLen)` point, full host-to-device input transfer and device-to-host FP32 embedding readback included on both sides.

### Numerical Parity (vs. PyTorch `BF16` Reference)
| Sequence | Cosine Similarity | Max Abs Diff |
| :--- | :---: | :---: |
| `S = 11` (short prompt) | **`0.999693`** | `0.004243` |
| `S = 512` (16 KV tiles) | **`0.999706`** | `0.003193` |

### Cold Load Time
- **`runbare` (`bare-shim-qwen3-embed`):** **`497.8 ms`**
- **`PyTorch 2.14.1+cu130` (`BF16`):** `1,198.4 ms` (**`2.41×` faster cold load**)

### 9-Workload Matrix (`B ∈ {1, 8, 32}` × `S ∈ {128, 512, 2048}`)

| Batch | SeqLen | Total Tokens | PyTorch 2.14 SDPA (`BF16`) | **`runbare` Tiny Engine (`BF16`)** | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | `10.99 ms` (`11,652 tok/s`) | **`6.95 ms` (`18,417 tok/s`)** | **1.58×** |
| 1 | 512 | 512 | `20.13 ms` (`25,437 tok/s`) | **`15.22 ms` (`33,629 tok/s`)** | **1.32×** |
| 1 | 2048 | 2048 | **`78.06 ms`** (`26,237 tok/s`) | `92.02 ms` (`22,256 tok/s`) | 0.85× |
| 8 | 128 | 1024 | `35.60 ms` (`28,762 tok/s`) | **`20.00 ms` (`51,206 tok/s`)** | **1.78×** |
| 8 | 512 | 4096 | `175.62 ms` (`23,323 tok/s`) | **`102.82 ms` (`39,838 tok/s`)** | **1.71×** |
| 8 | 2048 | 16384 | `836.79 ms` (`19,580 tok/s`) | **`692.24 ms` (`23,668 tok/s`)** | **1.21×** |
| 32 | 128 | 4096 | `176.16 ms` (`23,251 tok/s`) | **`82.40 ms` (`49,707 tok/s`)** | **2.14×** |
| 32 | 512 | 16384 | `814.72 ms` (`20,110 tok/s`) | **`407.93 ms` (`40,164 tok/s`)** | **2.00×** |
| 32 | 2048 | 65536 | `3291.62 ms` (`19,910 tok/s`) | **`2692.77 ms` (`24,338 tok/s`)** | **1.22×** |

**Summary:** `runbare`'s clean ~500-line open-source tiny engine beats native `PyTorch 2.14.1+cu130` SDPA on **8 of 9 workloads** by **`1.21×` to `2.14×`** (peaking at **`51.2K tok/s`** on `B=8, S=128`), with **`2.41×` faster cold load** and **`0.9997` cosine parity** — all inside a **`963 KB`** binary with zero Python runtime.

---

## 3. Architectural Comparison: Datacenter Python Framework vs. Bare-Metal Tiny Engines

| Dimension | WeaveLayer (`arXiv:2612.03253`) | **`runbare v0.1.16`** |
| :--- | :--- | :--- |
| **Primary Target** | Multi-GPU datacenter clusters (`GB300`, `TP4`/`TEP2`, disaggregated serving) | Single-GPU workstations, DGX Spark (`sm_121`), Blackwell (`sm_120`), Ada (`sm_89`), & Apple Silicon (`M3`/`M4`) |
| **Runtime Footprint** | `393K` lines Python + `68K` lines CUDA/C++ + PyTorch runtime | Zero-Python stripped binaries (`323 KB` – `9.5 MB`) + Rust `bared` daemon |
| **Single-GPU `Qwen4-35B-A3B`** | Not reported | **`728.2 tok/s`** (`600 W`) · **`716.2 tok/s`** (`300 W` Max-Q, `2.39 tok/J`) in **`13.03 GiB` VRAM** (`0 GiB` PLE VRAM via NVMe) |
| **Apple Silicon (`16 GB M4 Mac mini`)** | Not supported (`0` Metal/Apple support) | **`50.3 tok/s`** on `Qwen3-4B` (`32K` KV, `87.8 ms` TTFT, `1.6 s` boot — `2.2×` vs Apple MLX) |
| **Audio / Media Tiny Engines (GB10)** | `Qwen3-TTS 1.7B` behind vLLM/SGLang-Omni on 20/22; `Wan2.2` parity w/ SGLang | `ACE-Step 1.5 Turbo` (`323 KB`, **`1.53×` faster DiT**, `3.8×` faster boot vs PyTorch); `Stable Audio Open` (`323 KB`, **`1.26×` faster DiT**) |
| **Open Source / Reproducible** | Internal NVIDIA repo (not public) | Open-source runtime (`runbare`) + open-source `qwen3_embed` tiny engine (`MIT OR Apache-2.0`) |

---

## 4. Honest Scope & Limitations

- **Where WeaveLayer wins:** Multi-GPU high-concurrency datacenter serving (`TP4`/`TEP2`, disaggregated prefill-decode on GB300 clusters) and rapid 7-modality orchestration across 19 model packages. `runbare` does not target multi-node GB300 clusters.
- **Why `B=1, S=2048` is `0.85×`:** At `B=1, S=2048` (`16` query heads), our deliberately simple 128-thread WMMA attention kernel launches `512` blocks with `Bc=32` shared-memory staging, leaving a small gap to cuDNN's heavily specialized FlashAttention-3 kernel on single-batch long sequences — while still winning cleanly at `B=8` (`1.21×`) and `B=32` (`1.22×`).
- **Reproduce it yourself:** Compile `engines/qwen3_embed/qwen3_embed_cuda.cu` with a single `nvcc` command and run `--bench` + `--verify-ids` against any local `Qwen/Qwen3-Embedding-{0.6B,4B,8B}` directory.
