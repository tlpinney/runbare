// runbare_lfm2_moe_kernels.h - Pure C ABI for Liquid AI LFM2 / LFM2.5-8B-A1B CUDA kernels
//
// Decouples the open-source C++ host runtime from the precompiled CUDA shared
// library (librunbare_lfm2_moe_cuda.so). Host compiles with plain g++ -O3.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* rb_lfm2_ctx_t;

int   rb_lfm2_init(rb_lfm2_ctx_t* out_ctx, size_t max_deq_elems);
void  rb_lfm2_destroy(rb_lfm2_ctx_t ctx);
int   rb_lfm2_device_name(char* buf, size_t buf_len);
void* rb_lfm2_alloc(size_t bytes);
void* rb_lfm2_alloc_managed(size_t bytes);
void  rb_lfm2_free(void* ptr);
int   rb_lfm2_memset_zero(void* dst, size_t bytes);
int   rb_lfm2_memcpy_h2d(void* dst, const void* src, size_t bytes);
int   rb_lfm2_memcpy_d2h(void* dst, const void* src, size_t bytes);
int   rb_lfm2_memcpy_d2d(void* dst, const void* src, size_t bytes);
int   rb_lfm2_sync(void);

// 6-bit affine embedding lookup -> bf16[B, D]
void rb_lfm2_embed_q6(
    const uint32_t* W_q, const uint32_t* W_sb,
    const int32_t* tokIds, uint16_t* out, uint32_t B, uint32_t D);

// RMSNorm & Fused Residual Add + Next Pre-Norm (D = 2048)
void rb_lfm2_rmsnorm(
    const uint16_t* X, const uint16_t* W, uint16_t* Y,
    uint32_t B, uint32_t D, float eps);

void rb_lfm2_add_rmsnorm(
    uint16_t* X, const uint16_t* subOut, const uint16_t* nextW, uint16_t* H,
    uint32_t B, uint32_t D, float eps);

// 4-bit affine linear (group_size=64)
void rb_lfm2_linear_q4(
    rb_lfm2_ctx_t ctx,
    const uint32_t* W_q, const uint32_t* W_sb,
    const uint16_t* X, uint16_t* Y,
    uint32_t B, uint32_t N, uint32_t K);

// Dense MLP (layers 0 & 1): B=1 fused SwiGLU, B>=2 elementwise SwiGLU
void rb_lfm2_q4_ffn_swiglu_b1(
    const uint32_t* Wg_q, const uint32_t* Wg_sb,
    const uint32_t* Wu_q, const uint32_t* Wu_sb,
    const uint16_t* X, uint16_t* Y, uint32_t FFN, uint32_t K);

void rb_lfm2_swiglu(
    const uint16_t* gOut, const uint16_t* uOut, uint16_t* actOut,
    uint32_t B, uint32_t FFN);

// ShortConv (L_c = 3, convStateLen = 2, B*C gating, optional O(1) rollback buffer)
void rb_lfm2_short_conv3(
    const uint16_t* P, uint16_t* state, const uint16_t* convW, uint16_t* out,
    uint32_t D, uint32_t B, uint32_t commitState, uint16_t* rollState);

// Full Attention (Hq=32, Hkv=8, dh=64, full split-half RoPE, Q/K RMSNorm, no gate)
void rb_lfm2_attn_prep_d64(
    const uint16_t* qRaw, const uint16_t* kRaw, const uint16_t* vRaw,
    const uint16_t* qNormW, const uint16_t* kNormW, const float* invFreq,
    uint16_t* qOut, uint16_t* kCache, uint16_t* vCache,
    uint32_t pos0, uint32_t B, uint32_t kvCap, float eps);

void rb_lfm2_attn_sdpa_d64(
    const uint16_t* Q, const uint16_t* kCache, const uint16_t* vCache,
    uint16_t* out, uint32_t pos0, uint32_t B, uint32_t kvCap);

// Sparse MoE (numExperts=32, topK=4, sigmoid + expert_bias top-k selection, norm_topk_prob)
void rb_lfm2_moe_router_topk4(
    const float* gateW, const uint16_t* expertBias, const uint16_t* H,
    int32_t* topkIds, float* topkW, uint32_t B, uint32_t D, float routedScale);

// Fused MoE Q4 Gate+Up+SwiGLU for [B, topK=4, moeInter]
void rb_lfm2_moe_q4_gate_up_swiglu(
    const uint32_t* Wg_q, const uint32_t* Wg_sb,
    const uint32_t* Wu_q, const uint32_t* Wu_sb,
    const uint16_t* H, const int32_t* topkIds, uint16_t* moeAct,
    uint32_t B, uint32_t moeInter, uint32_t D);

// Fused MoE Q4 Down + Weighted Sum across topK=4 -> subOut[B, D]
void rb_lfm2_moe_q4_down_reduce(
    const uint32_t* Wd_q, const uint32_t* Wd_sb,
    const uint16_t* moeAct, const int32_t* topkIds, const float* topkW,
    uint16_t* subOut, uint32_t B, uint32_t D, uint32_t moeInter);

// Expert-grouped Tensor Core MoE prefill (B > 8): reads each active expert ONCE!
void rb_lfm2_moe_q4_prefill(
    rb_lfm2_ctx_t ctx,
    const uint32_t* Wg_q, const uint32_t* Wg_sb,
    const uint32_t* Wu_q, const uint32_t* Wu_sb,
    const uint32_t* Wd_q, const uint32_t* Wd_sb,
    const uint16_t* H, const int32_t* topkIds, const float* topkW,
    uint16_t* subOut, uint32_t B, uint32_t D, uint32_t moeInter);

// Tied 6-bit LM Head + GPU Argmax -> outIds[B]
void rb_lfm2_lm_head_q6_argmax(
    const uint32_t* W_q, const uint32_t* W_sb,
    const uint16_t* X, float* partVal, int32_t* partIdx, int32_t* outIds,
    uint32_t B, uint32_t V, uint32_t H, uint32_t numTG);

#ifdef __cplusplus
}
#endif
