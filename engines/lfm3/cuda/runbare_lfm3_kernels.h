// runbare_lfm3_kernels.h - Pure C ABI for precompiled LFM3-1.7B CUDA kernels
//
// Decouples the open-source C++ host runtime (safetensors loader, tokenizer,
// speculative drafter, Unix-socket IPC) from the precompiled CUDA shared
// library (librunbare_lfm3_cuda.so). Host code compiles with plain g++ -O3
// and links only against this header + librunbare_lfm3_cuda.so.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle holding cuBLAS handle + reusable BF16 dequant scratch buffer
typedef void* rb_lfm3_ctx_t;

// Device & memory management
int  rb_lfm3_init(rb_lfm3_ctx_t* out_ctx, size_t max_deq_elems);
void rb_lfm3_destroy(rb_lfm3_ctx_t ctx);
int  rb_lfm3_device_name(char* buf, size_t buf_len);
void* rb_lfm3_alloc(size_t bytes);
void  rb_lfm3_free(void* ptr);
int   rb_lfm3_memset_zero(void* dst, size_t bytes);
int   rb_lfm3_memcpy_h2d(void* dst, const void* src, size_t bytes);
int   rb_lfm3_memcpy_d2h(void* dst, const void* src, size_t bytes);
int   rb_lfm3_memcpy_d2d(void* dst, const void* src, size_t bytes);
int   rb_lfm3_sync(void);

// Embedding & RMSNorm
void rb_lfm3_embed_q8(
    const uint32_t* W_q, const uint32_t* W_sb,
    const int32_t* tokIds, uint16_t* out,
    uint32_t B, uint32_t D);

void rb_lfm3_rmsnorm(
    const uint16_t* X, const uint16_t* W, uint16_t* Y,
    uint32_t B, uint32_t D, float eps);

void rb_lfm3_rmsnorm_add_next(
    uint16_t* X, const uint16_t* Y,
    const uint16_t* postW, const uint16_t* nextW,
    uint16_t* H, uint32_t B, float eps);

// Quantized Affine Linear (group_size=64, bits in {4, 6, 8})
// Automatically dispatches:
//   B == 1: vectorized 2-row/warp GEMV
//   2 <= B <= 8: weight-shared multi-token GEMV
//   B > 8: fast BF16 dequant + cuBLAS Tensor Core GEMM
void rb_lfm3_linear(
    rb_lfm3_ctx_t ctx, int bits,
    const uint32_t* W_q, const uint32_t* W_sb,
    const uint16_t* X, uint16_t* Y,
    uint32_t B, uint32_t N, uint32_t K);

// B=1 Fused Q4 SwiGLU MLP Gate+Up: Y = bf16(bf16(silu(W1*X)) * bf16(W3*X))
void rb_lfm3_q4_ffn_swiglu_b1(
    const uint32_t* W1_q, const uint32_t* W1_sb,
    const uint32_t* W3_q, const uint32_t* W3_sb,
    const uint16_t* X, uint16_t* Y,
    uint32_t FFN, uint32_t K);

// Elementwise SwiGLU for B >= 2
void rb_lfm3_swiglu(
    const uint16_t* w1Out, const uint16_t* w3Out, uint16_t* actOut,
    uint32_t B, uint32_t FFN);

// Short-Convolution (L_c = 7, causal depthwise Conv1d with B*C gating)
void rb_lfm3_short_conv(
    const uint16_t* P, uint16_t* state, const uint16_t* convW, uint16_t* out,
    uint32_t D, uint32_t B, uint32_t commitState, uint16_t* rollState);

// Attention Prep: per-head Q/K RMSNorm + partial split-half RoPE + KV store
void rb_lfm3_attn_prep(
    const uint16_t* qRaw, const uint16_t* kRaw, const uint16_t* vRaw,
    const uint16_t* qNormW, const uint16_t* kNormW, const float* invFreq,
    uint16_t* qOut, uint16_t* kCache, uint16_t* vCache,
    uint32_t pos0, uint32_t B, uint32_t kvCap, float eps);

// GQA + Sliding-Window SDPA with sigmoid output gate
void rb_lfm3_attn_sdpa(
    const uint16_t* Q, const uint16_t* gateRaw,
    const uint16_t* kCache, const uint16_t* vCache,
    uint16_t* out,
    uint32_t pos0, uint32_t B, uint32_t kvCap, uint32_t windowSize);

// Tied 8-bit LM Head + GPU Argmax -> writes B int32 token IDs into outIds[B]
void rb_lfm3_lm_head_argmax(
    const uint32_t* W_q, const uint32_t* W_sb,
    const uint16_t* X, float* partVal, int32_t* partIdx, int32_t* outIds,
    uint32_t B, uint32_t V, uint32_t H, uint32_t numTG);

#ifdef __cplusplus
}
#endif
