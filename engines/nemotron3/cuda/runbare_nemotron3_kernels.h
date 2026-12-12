// runbare_nemotron3_kernels.h - C ABI for Nemotron-3 Super (120B-A12B NVFP4/FP8/BF16) CUDA kernels
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Memory & device helpers
void* rb_nem3_alloc_managed(size_t bytes);
void* rb_nem3_alloc_device(size_t bytes);
void  rb_nem3_prefetch_gpu(void* ptr, size_t bytes);
void  rb_nem3_free(void* ptr);
void  rb_nem3_memset(void* ptr, int value, size_t bytes);
void  rb_nem3_memcpy_h2d(void* dst, const void* src, size_t bytes);
void  rb_nem3_memcpy_d2h(void* dst, const void* src, size_t bytes);
void  rb_nem3_memcpy_d2d(void* dst, const void* src, size_t bytes);
void  rb_nem3_sync(void);
void  rb_nem3_device_name(char* buf, size_t buf_len);

// Embedding, RMSNorm, residual add, relu^2
void rb_nem3_embed_bf16(const void* embed_bf16, const int32_t* ids, void* out_bf16, uint32_t B, uint32_t D);
void rb_nem3_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* out_bf16, uint32_t B, uint32_t D, float eps);
void rb_nem3_residual_add_bf16(void* res_bf16, const void* delta_bf16, uint32_t n);
void rb_nem3_relu2_bf16(void* x_bf16, uint32_t n);

// Unified linear layers (BF16 / FP8 E4M3 / NVFP4 E2M1+FP8-scale16+F32-scale2)
void rb_nem3_linear_bf16(const void* W_bf16, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K);
void rb_nem3_linear_fp8(const void* W_fp8, float w_scale, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K);
void rb_nem3_linear_nvfp4(const void* W_u8, const void* W_scale_fp8, float w_scale2, const void* x_bf16, void* y_bf16, uint32_t B, uint32_t N, uint32_t K);

// LatentMoE (512 routed experts, top-22, latent L=1024, inter I=2688, relu^2)
void rb_nem3_router_topk(
    const void* gate_w_bf16, const float* corr_bias_f32, const void* x_bf16,
    int32_t* out_ids, float* out_wts,
    uint32_t B, uint32_t E, uint32_t D, uint32_t topK, float scaling_factor);

void rb_nem3_moe_up_relu2_nvfp4(
    const void* up_w_u8, const void* up_s_fp8, const float* up_s2_f32,
    const void* z_bf16, const int32_t* topk_ids, void* inter_bf16,
    uint32_t B, uint32_t topK, uint32_t I, uint32_t L);

void rb_nem3_moe_down_accum_nvfp4(
    const void* dn_w_u8, const void* dn_s_fp8, const float* dn_s2_f32,
    const void* inter_bf16, const int32_t* topk_ids, const float* topk_wts,
    void* out_latent_bf16,
    uint32_t B, uint32_t topK, uint32_t L, uint32_t I);

// Mamba-2 SSM (H=128, P=64, N=128, G=8, conv_dim=10240, conv_k=4)
void rb_nem3_mamba2_conv1d_silu(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    void* conv_state_bf16, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k);

void rb_nem3_mamba2_ssm_gated_norm(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, float* ssm_state_f32, void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps);

// Speculative verify variants: read initial state from src, write post-step state for each t=0..B-1
// into dst_slots[t] (B <= 4), enabling 0-copy pointer-swap rollback!
void rb_nem3_mamba2_conv1d_silu_roll(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    const void* conv_state_in, void* const* conv_state_out_slots, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k);

void rb_nem3_mamba2_ssm_gated_norm_roll(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, const float* ssm_state_in, float* const* ssm_state_out_slots,
    void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps);

// Concat two [B, D] BF16 tensors into [B, 2*D] BF16 for MTP eh_proj
void rb_nem3_concat_bf16(const void* a_bf16, const void* b_bf16, void* out_bf16, uint32_t B, uint32_t D);

// NoPE GQA Attention (Hq=32, Hkv=2, Hd=128, no RoPE)
void rb_nem3_kv_append_bf16(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    uint32_t pos, uint32_t B, uint32_t Hkv, uint32_t Hd);

void rb_nem3_attn_nope_gqa_bf16(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, uint32_t pos, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Hd);

// LM Head fused argmax (BF16 or FP8 E4M3)
void rb_nem3_lm_head_bf16_argmax(
    const void* W_bf16, const void* x_bf16,
    float* part_val, int32_t* part_idx, int32_t* out_ids,
    uint32_t B, uint32_t V, uint32_t D, uint32_t num_tg);

void rb_nem3_lm_head_fp8_argmax(
    const void* W_fp8, float w_scale, const void* x_bf16,
    float* part_val, int32_t* part_idx, int32_t* out_ids,
    uint32_t B, uint32_t V, uint32_t D, uint32_t num_tg);

// Multi-sequence independent batched Mamba-2 & NoPE GQA Attention (B <= 8 concurrent streams)
void rb_nem3_mamba2_conv1d_silu_batched(
    const void* in_proj_bf16, const void* conv_w_bf16, const void* conv_b_bf16,
    void* conv_state_pool, void* xbc_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t d_inner, uint32_t conv_dim, uint32_t conv_k);

void rb_nem3_mamba2_ssm_gated_norm_batched(
    const void* in_proj_bf16, const void* xbc_bf16,
    const void* A_log_bf16, const void* D_bf16, const void* dt_bias_bf16,
    const void* norm_w_bf16, float* ssm_state_pool, void* y_tmp_f32, void* y_out_bf16,
    uint32_t B, uint32_t total_in_dim, uint32_t H, uint32_t P, uint32_t N, uint32_t G,
    float dt_min, float eps);

void rb_nem3_kv_append_batched(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_pool, void* v_cache_pool,
    uint32_t pos, uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd);

void rb_nem3_attn_nope_gqa_batched(
    const void* q_bf16, const void* k_cache_pool, const void* v_cache_pool,
    void* out_bf16, uint32_t pos, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd);

// CUDA Graph capture & device-pos helpers
void  rb_nem3_ensure_scratch(uint32_t maxB, uint32_t L);
void  rb_nem3_set_pos(uint32_t pos);
void  rb_nem3_memcpy_d2d_async(void* dst, const void* src, size_t bytes);
void  rb_nem3_graph_begin(void);
void* rb_nem3_graph_end(void);
void  rb_nem3_graph_launch(void* exec);
void  rb_nem3_graph_destroy(void* exec);

void rb_nem3_kv_append_bf16_dpos(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_bf16, void* v_cache_bf16,
    uint32_t B, uint32_t Hkv, uint32_t Hd);

void rb_nem3_attn_nope_gqa_bf16_dpos(
    const void* q_bf16, const void* k_cache_bf16, const void* v_cache_bf16,
    void* out_bf16, uint32_t B, uint32_t Hq, uint32_t Hkv, uint32_t Hd);

void rb_nem3_kv_append_batched_dpos(
    const void* k_in_bf16, const void* v_in_bf16,
    void* k_cache_pool, void* v_cache_pool,
    uint32_t B, uint32_t ctx_len, uint32_t Hkv, uint32_t Hd);

void rb_nem3_attn_nope_gqa_batched_dpos(
    const void* q_bf16, const void* k_cache_pool, const void* v_cache_pool,
    void* out_bf16, uint32_t B, uint32_t ctx_len,
    uint32_t Hq, uint32_t Hkv, uint32_t Hd);

#ifdef __cplusplus
}
#endif
