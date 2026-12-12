#ifndef AMX_PREFILL_H
#define AMX_PREFILL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Zero-copy Apple AMX FP16 GEMM directly on runbare Q4M3 superblocks.
//   A_f16:   [M, K] row-major FP16 activations (or offset pointer for M-slice)
//   W_qs:    Q4M3 quantized nibbles buffer (exact layout from repackMatrixQ4M3)
//   W_sc:    Q4M3 scales+mins buffer (exact layout from repackMatrixQ4M3)
//   C_f32:   [M, N] row-major FP32 output (residual-add if add_residual != 0)
//   M:       number of tokens (must be multiple of 32)
//   N:       number of output rows (must be multiple of 64)
//   K:       number of input cols (must be multiple of 128)
//   nthreads: number of CPU worker threads (1..4)
void amx_gemm_q4m3_f16_to_f32(
    const uint16_t *A_f16,
    const uint8_t  *W_qs,
    const uint8_t  *W_sc,
    float          *C_f32,
    int M, int N, int K,
    int add_residual,
    int nthreads);

// Zero-copy Apple AMX FP16 GEMM directly on runbare Q8M3 superblocks.
void amx_gemm_q8m3_f16_to_f32(
    const uint16_t *A_f16,
    const uint8_t  *W_qs,
    const uint8_t  *W_sc,
    float          *C_f32,
    int M, int N, int K,
    int add_residual,
    int nthreads);

// Zero-copy Apple AMX fused GateUp + SiLU directly on interleaved Q4M3/Q8M3.
// Output HB_f16 is [M, hidden_dim] row-major FP16 (matching k_ffn_gu_mma64*).
void amx_ffn_gu_silu_q4m3_f16(
    const uint16_t *A_f16,
    const uint8_t  *W_qs,
    const uint8_t  *W_sc,
    uint16_t       *HB_f16,
    int M, int hidden_dim, int K,
    int nthreads);

void amx_ffn_gu_silu_q8m3_f16(
    const uint16_t *A_f16,
    const uint8_t  *W_qs,
    const uint8_t  *W_sc,
    uint16_t       *HB_f16,
    int M, int hidden_dim, int K,
    int nthreads);

// NEON vectorized RMSNorm: X_f32 [M, dim] -> XB_f16 [M, dim]
void amx_rmsnorm_f32_to_f16(
    const float    *X_f32,
    const float    *norm_w,
    uint16_t       *XB_f16,
    int M, int dim, float eps,
    int nthreads);

// Fused CPU-AMX slice for post-Attention block:
//   1. Wo:       X_f32 += Wo * attn_out_f16   ([M, q_dim] -> [M, dim])
//   2. ffnNorm:  XB_f16 = rmsnorm(X_f32)      ([M, dim] FP32 -> FP16)
//   3. GateUp:   HB_f16 = silu(Gate) * Up     ([M, dim] -> [M, hidden_dim])
//   4. Down:     X_f32 += Down * HB_f16       ([M, hidden_dim] -> [M, dim])
void amx_wo_ffn_slice(
    int is_q4,
    const uint16_t *attn_out_f16,
    uint16_t       *XB_f16,
    uint16_t       *HB_f16,
    float          *X_f32,
    const float    *ffn_norm_w,
    const uint8_t  *wo_qs, const uint8_t *wo_sc,
    const uint8_t  *gu_qs, const uint8_t *gu_sc,
    const uint8_t  *wd_qs, const uint8_t *wd_sc,
    int M, int dim, int q_dim, int hidden_dim,
    float rms_eps,
    int nthreads);

// Fused CPU-AMX slice for pre-Attention block:
//   1. attnNorm: XB_f16 = rmsnorm(X_f32)
//   2. QKV:      Q_f32 [M, q_dim], K_f16 [M, kv_dim], V_f16 [M, kv_dim]
void amx_attn_qkv_slice(
    int is_q4,
    const float    *X_f32,
    uint16_t       *XB_f16,
    float          *Q_f32,
    uint16_t       *K_f16,
    uint16_t       *V_f16,
    const float    *attn_norm_w,
    const uint8_t  *qkv_qs, const uint8_t *qkv_sc,
    int M, int dim, int q_dim, int kv_dim,
    float rms_eps,
    int nthreads);

// Zero-copy Apple AMX 8-token Q8T4 GEMM for EL1 `hvc #5` AMX Doorbell (qwen3_vm):
//   A_f32:            [8, K] row-major FP32 activations
//   W_qs:             Q8T4 [N/4, K/32, 4, 32] int8
//   W_sc:             Q8T4 [N/4, K/32, 4] fp16
//   out_f32:          [8, N] FP32 output with byte stride out_stride_bytes
void amx_gemm_q8t4_batch8_f32(
    const float   *A_f32,
    const uint8_t *W_qs,
    const uint8_t *W_sc,
    float         *out_f32,
    int N, int K,
    int out_stride_bytes,
    int nthreads);

#ifdef __cplusplus
}
#endif

#endif // AMX_PREFILL_H
