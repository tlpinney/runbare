# `qwen3_embed` — Bare-Metal Tiny Engine for `Qwen3-Embedding` (CUDA `BF16`)

Zero-Python, single-file CUDA `BF16` inference engine for Hugging Face `Qwen/Qwen3-Embedding-{0.6B,4B,8B}` checkpoints. Links only against `libcudart` and `libcublas` (`~963 KB` stripped binary).

- **License:** `MIT OR Apache-2.0`
- **Features:** Direct single/sharded safetensors `BF16` loader, packed `QKV` + `Gate/Up` cuBLAS Tensor-Core GEMMs, fused `QK-RMSNorm + NeoX RoPE`, WMMA `BF16` FlashAttention-2 causal SDPA (`D=128`, GQA, FP32 online softmax), fused `Residual + RMSNorm`, and fused last-token pooling + L2 normalization.

## Build
```sh
nvcc -O3 -arch=sm_121 -std=c++17 qwen3_embed_cuda.cu -lcublas -o bare-shim-qwen3-embed
strip --strip-all bare-shim-qwen3-embed
```
*(Replace `sm_121` with `sm_120` for RTX PRO 6000 / RTX 5090, or `sm_89` for L4 / RTX 4090.)*

## Run
```sh
# 9-workload BF16 benchmark (B={1,8,32} x S={128,512,2048})
./bare-shim-qwen3-embed --model /path/to/Qwen3-Embedding-0.6B --bench --iters 15

# Verify exact embedding vector for comma-separated token IDs
./bare-shim-qwen3-embed --model /path/to/Qwen3-Embedding-0.6B --verify-ids 151644,872,198,3838,374,279,6722,315,9625,30,151645
```

## Measured Benchmark (`Qwen/Qwen3-Embedding-0.6B`, Matched `BF16`)

- **Hardware:** `1× NVIDIA GB10` (DGX Spark, `sm_121`, `Driver 580.126.09`, `CUDA 13.0`)
- **Versions:** `runbare v0.1.16` (`bare-shim-qwen3-embed`, `963 KB` stripped) vs. `PyTorch 2.14.1+cu130` (`F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`, `torch.bfloat16`)
- **Numerical Parity:** `cosine_sim = 0.999693` (`S=11`, `max_abs_diff = 0.0042`) · `cosine_sim = 0.999706` (`S=512`, `max_abs_diff = 0.0032`)
- **Cold Load:** **`497.8 ms`** vs. PyTorch `1,198.4 ms` (**`2.41×` faster**)

| Batch | SeqLen | Total Tokens | PyTorch 2.14 SDPA (`BF16`) | **`runbare` (`BF16`)** | Speedup |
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
