#include "amx_prefill.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Apple M1/M2/M3 AMX instruction encodings
// ============================================================================
#define AMX_NOP_OP_IMM5(op, imm5)                                              \
  __asm__ volatile(".word (0x00201000 + (%0 << 5) + %1)"                       \
                   :                                                           \
                   : "i"(op), "i"(imm5)                                        \
                   : "memory")

#define AMX_OP_GPR(op, val)                                                    \
  do {                                                                         \
    register uint64_t _amx_v __asm__("x8") = (uint64_t)(val);                  \
    __asm__ volatile(".word (0x00201000 + (%0 << 5) + 8)"                      \
                     :                                                         \
                     : "i"(op), "r"(_amx_v)                                    \
                     : "memory");                                              \
  } while (0)

#define AMX_SET() AMX_NOP_OP_IMM5(17, 0)
#define AMX_CLR() AMX_NOP_OP_IMM5(17, 1)
#define AMX_LDX(val) AMX_OP_GPR(0, val)
#define AMX_LDY(val) AMX_OP_GPR(1, val)
#define AMX_LDZ(val) AMX_OP_GPR(4, val)
#define AMX_STZ(val) AMX_OP_GPR(5, val)
#define AMX_FMA16(val) AMX_OP_GPR(15, val)

static inline uint64_t amx_ptr_xy(const void *ptr, uint64_t reg, int pair) {
  return ((uint64_t)(uintptr_t)ptr & ((1ULL << 56) - 1)) | (reg << 56) |
         ((uint64_t)(pair & 1) << 62);
}

static inline uint64_t amx_ptr_z(const void *ptr, uint64_t row, int pair) {
  return ((uint64_t)(uintptr_t)ptr & ((1ULL << 56) - 1)) | (row << 56) |
         ((uint64_t)(pair & 1) << 62);
}

static inline uint64_t amx_fma16_op(uint64_t x_reg, uint64_t y_reg,
                                    uint64_t z_tile, int clear_z) {
  return ((y_reg * 64ULL) & 0x1FFULL) | (((x_reg * 64ULL) & 0x1FFULL) << 10) |
         ((z_tile & 0x3FULL) << 20) | ((uint64_t)(clear_z & 1) << 27);
}

// ============================================================================
// Persistent scratch buffers (avoids per-call mmap/munmap page faults)
// ============================================================================
static __fp16 *g_ap_buf = NULL;
static size_t g_ap_cap = 0;

static __fp16 *get_ap_scratch(size_t need_elems) {
  if (need_elems > g_ap_cap) {
    free(g_ap_buf);
    size_t bytes = ((need_elems * sizeof(__fp16)) + 4095ULL) & ~4095ULL;
    g_ap_buf = (__fp16 *)aligned_alloc(4096, bytes);
    g_ap_cap = bytes / sizeof(__fp16);
  }
  return g_ap_buf;
}

static __fp16 *g_ctile_buf = NULL;
static size_t g_ctile_cap = 0;

static __fp16 *get_ctile_scratch(int nthreads, int M) {
  size_t per_thread = ((size_t)M * 64 + 63) & ~63ULL;
  size_t need = (size_t)nthreads * per_thread;
  if (need > g_ctile_cap) {
    free(g_ctile_buf);
    size_t bytes = ((need * sizeof(__fp16)) + 4095ULL) & ~4095ULL;
    g_ctile_buf = (__fp16 *)aligned_alloc(4096, bytes);
    g_ctile_cap = bytes / sizeof(__fp16);
  }
  return g_ctile_buf;
}

// ============================================================================
// Fast NEON vectorized expf (Cody-Waite range reduction + degree-5 poly)
// Accurate to ~1e-6 across [-87, 88]; ~8x faster than scalar expf in SiLU!
// ============================================================================
static inline float32x4_t fast_expf_neon(float32x4_t x) {
  x = vmaxq_f32(x, vdupq_n_f32(-87.33654f));
  x = vminq_f32(x, vdupq_n_f32(88.72283f));

  const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

  float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);

  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
  p = vfmaq_f32(r, p, vmulq_f32(r, r));
  p = vaddq_f32(p, vdupq_n_f32(1.0f));

  int32x4_t n = vcvtq_s32_f32(fx);
  int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

// ============================================================================
// Pack A_f16 [M, K] row-major -> A_pack [M/32, K, 32] in parallel via GCD
// ============================================================================
static inline void transpose_8x8_f16(const __fp16 *src, int src_stride,
                                     __fp16 *dst, int dst_stride) {
  float16x8_t r0 = vld1q_f16(src + 0 * src_stride);
  float16x8_t r1 = vld1q_f16(src + 1 * src_stride);
  float16x8_t r2 = vld1q_f16(src + 2 * src_stride);
  float16x8_t r3 = vld1q_f16(src + 3 * src_stride);
  float16x8_t r4 = vld1q_f16(src + 4 * src_stride);
  float16x8_t r5 = vld1q_f16(src + 5 * src_stride);
  float16x8_t r6 = vld1q_f16(src + 6 * src_stride);
  float16x8_t r7 = vld1q_f16(src + 7 * src_stride);

  float16x8_t t0 = vtrn1q_f16(r0, r1), t1 = vtrn2q_f16(r0, r1);
  float16x8_t t2 = vtrn1q_f16(r2, r3), t3 = vtrn2q_f16(r2, r3);
  float16x8_t t4 = vtrn1q_f16(r4, r5), t5 = vtrn2q_f16(r4, r5);
  float16x8_t t6 = vtrn1q_f16(r6, r7), t7 = vtrn2q_f16(r6, r7);

  float32x4_t u0 = vtrn1q_f32(vreinterpretq_f32_f16(t0), vreinterpretq_f32_f16(t2));
  float32x4_t u2 = vtrn2q_f32(vreinterpretq_f32_f16(t0), vreinterpretq_f32_f16(t2));
  float32x4_t u1 = vtrn1q_f32(vreinterpretq_f32_f16(t1), vreinterpretq_f32_f16(t3));
  float32x4_t u3 = vtrn2q_f32(vreinterpretq_f32_f16(t1), vreinterpretq_f32_f16(t3));
  float32x4_t u4 = vtrn1q_f32(vreinterpretq_f32_f16(t4), vreinterpretq_f32_f16(t6));
  float32x4_t u6 = vtrn2q_f32(vreinterpretq_f32_f16(t4), vreinterpretq_f32_f16(t6));
  float32x4_t u5 = vtrn1q_f32(vreinterpretq_f32_f16(t5), vreinterpretq_f32_f16(t7));
  float32x4_t u7 = vtrn2q_f32(vreinterpretq_f32_f16(t5), vreinterpretq_f32_f16(t7));

  float64x2_t v0 = vtrn1q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u4));
  float64x2_t v4 = vtrn2q_f64(vreinterpretq_f64_f32(u0), vreinterpretq_f64_f32(u4));
  float64x2_t v1 = vtrn1q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u5));
  float64x2_t v5 = vtrn2q_f64(vreinterpretq_f64_f32(u1), vreinterpretq_f64_f32(u5));
  float64x2_t v2 = vtrn1q_f64(vreinterpretq_f64_f32(u2), vreinterpretq_f64_f32(u6));
  float64x2_t v6 = vtrn2q_f64(vreinterpretq_f64_f32(u2), vreinterpretq_f64_f32(u6));
  float64x2_t v3 = vtrn1q_f64(vreinterpretq_f64_f32(u3), vreinterpretq_f64_f32(u7));
  float64x2_t v7 = vtrn2q_f64(vreinterpretq_f64_f32(u3), vreinterpretq_f64_f32(u7));

  vst1q_f16(dst + 0 * dst_stride, vreinterpretq_f16_f64(v0));
  vst1q_f16(dst + 1 * dst_stride, vreinterpretq_f16_f64(v1));
  vst1q_f16(dst + 2 * dst_stride, vreinterpretq_f16_f64(v2));
  vst1q_f16(dst + 3 * dst_stride, vreinterpretq_f16_f64(v3));
  vst1q_f16(dst + 4 * dst_stride, vreinterpretq_f16_f64(v4));
  vst1q_f16(dst + 5 * dst_stride, vreinterpretq_f16_f64(v5));
  vst1q_f16(dst + 6 * dst_stride, vreinterpretq_f16_f64(v6));
  vst1q_f16(dst + 7 * dst_stride, vreinterpretq_f16_f64(v7));
}

static void pack_A_f16_mt(const __fp16 *A, __fp16 *Ap, int M, int K,
                          int nthreads) {
  int panels = M / 32;
  if (nthreads <= 1 || panels <= 1) {
    for (int p = 0; p < panels; p++) {
      int m = p * 32;
      __fp16 *dst_panel = Ap + (size_t)p * K * 32;
      for (int k = 0; k < K; k += 8) {
        for (int mr = 0; mr < 32; mr += 8) {
          transpose_8x8_f16(A + (size_t)(m + mr) * K + k, K,
                            dst_panel + (size_t)k * 32 + mr, 32);
        }
      }
    }
    return;
  }
  dispatch_queue_t q =
      dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  dispatch_apply((size_t)panels, q, ^(size_t p) {
    int m = (int)p * 32;
    __fp16 *dst_panel = Ap + p * (size_t)K * 32;
    for (int k = 0; k < K; k += 8) {
      for (int mr = 0; mr < 32; mr += 8) {
        transpose_8x8_f16(A + (size_t)(m + mr) * K + k, K,
                          dst_panel + (size_t)k * 32 + mr, 32);
      }
    }
  });
}

// ============================================================================
// Helper: store 4x8 FP16 rows transposed into b_scratch[k..k+7][row0..row3]
// ============================================================================
static inline void store_4x8_transposed(float16x8_t r0, float16x8_t r1,
                                        float16x8_t r2, float16x8_t r3,
                                        __fp16 *dst_k0) {
  float16x8_t t0 = vtrn1q_f16(r0, r1);
  float16x8_t t1 = vtrn2q_f16(r0, r1);
  float16x8_t t2 = vtrn1q_f16(r2, r3);
  float16x8_t t3 = vtrn2q_f16(r2, r3);

  uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
  uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_f16(t0), vreinterpretq_u32_f16(t2));
  uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));
  uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_f16(t1), vreinterpretq_u32_f16(t3));

  uint64x2_t q0 = vreinterpretq_u64_u32(u0);
  uint64x2_t q1 = vreinterpretq_u64_u32(u1);
  uint64x2_t q2 = vreinterpretq_u64_u32(u2);
  uint64x2_t q3 = vreinterpretq_u64_u32(u3);

  *(uint64_t *)(dst_k0 + 0 * 64) = vgetq_lane_u64(q0, 0);
  *(uint64_t *)(dst_k0 + 1 * 64) = vgetq_lane_u64(q1, 0);
  *(uint64_t *)(dst_k0 + 2 * 64) = vgetq_lane_u64(q2, 0);
  *(uint64_t *)(dst_k0 + 3 * 64) = vgetq_lane_u64(q3, 0);
  *(uint64_t *)(dst_k0 + 4 * 64) = vgetq_lane_u64(q0, 1);
  *(uint64_t *)(dst_k0 + 5 * 64) = vgetq_lane_u64(q1, 1);
  *(uint64_t *)(dst_k0 + 6 * 64) = vgetq_lane_u64(q2, 1);
  *(uint64_t *)(dst_k0 + 7 * 64) = vgetq_lane_u64(q3, 1);
}

static inline void unpack_q4m3_sb_64x128(const uint8_t *W_qs,
                                         const uint8_t *W_sc, int n_tile_row,
                                         int sb, int nSB, __fp16 *b_scratch) {
  uint8x16_t mask0f = vdupq_n_u8(0x0F);
  int g_base = n_tile_row / 4;
  for (int gl = 0; gl < 16; gl++) {
    size_t sb_idx = (size_t)(g_base + gl) * nSB + sb;
    const uint8_t *qs = W_qs + sb_idx * 256;
    const uint8_t *sc = W_sc + sb_idx * 64;
    int col_off = gl * 4;

    for (int bSub = 0; bSub < 4; bSub++) {
      const __fp16 *dm = (const __fp16 *)(sc + bSub * 16);
      float16x8_t d0 = vdupq_n_f16(dm[0]);
      float16x8_t d1 = vdupq_n_f16(dm[1]);
      float16x8_t d2 = vdupq_n_f16(dm[2]);
      float16x8_t d3 = vdupq_n_f16(dm[3]);
      float16x8_t m0 = vdupq_n_f16(dm[4]);
      float16x8_t m1 = vdupq_n_f16(dm[5]);
      float16x8_t m2 = vdupq_n_f16(dm[6]);
      float16x8_t m3 = vdupq_n_f16(dm[7]);

      const uint8_t *q01 = qs + 0 + bSub * 32;
      const uint8_t *q23 = qs + 128 + bSub * 32;

      for (int c16 = 0; c16 < 32; c16 += 16) {
        uint8x16_t p01 = vld1q_u8(q01 + c16);
        uint8x16_t p23 = vld1q_u8(q23 + c16);

        uint8x16_t lo0 = vandq_u8(p01, mask0f);
        uint8x16_t hi1 = vshrq_n_u8(p01, 4);
        uint8x16_t lo2 = vandq_u8(p23, mask0f);
        uint8x16_t hi3 = vshrq_n_u8(p23, 4);

        float16x8_t f0a = vfmaq_f16(m0, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo0))), d0);
        float16x8_t f1a = vfmaq_f16(m1, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi1))), d1);
        float16x8_t f2a = vfmaq_f16(m2, vcvtq_f16_u16(vmovl_u8(vget_low_u8(lo2))), d2);
        float16x8_t f3a = vfmaq_f16(m3, vcvtq_f16_u16(vmovl_u8(vget_low_u8(hi3))), d3);
        store_4x8_transposed(f0a, f1a, f2a, f3a,
                             b_scratch + (bSub * 32 + c16) * 64 + col_off);

        float16x8_t f0b = vfmaq_f16(m0, vcvtq_f16_u16(vmovl_high_u8(lo0)), d0);
        float16x8_t f1b = vfmaq_f16(m1, vcvtq_f16_u16(vmovl_high_u8(hi1)), d1);
        float16x8_t f2b = vfmaq_f16(m2, vcvtq_f16_u16(vmovl_high_u8(lo2)), d2);
        float16x8_t f3b = vfmaq_f16(m3, vcvtq_f16_u16(vmovl_high_u8(hi3)), d3);
        store_4x8_transposed(f0b, f1b, f2b, f3b,
                             b_scratch + (bSub * 32 + c16 + 8) * 64 + col_off);
      }
    }
  }
}

static inline void unpack_q8m3_sb_64x128(const uint8_t *W_qs,
                                         const uint8_t *W_sc, int n_tile_row,
                                         int sb, int nSB, __fp16 *b_scratch) {
  int g_base = n_tile_row / 4;
  for (int gl = 0; gl < 16; gl++) {
    size_t sb_idx = (size_t)(g_base + gl) * nSB + sb;
    const int8_t *qs = (const int8_t *)(W_qs + sb_idx * 512);
    const uint8_t *sc = W_sc + sb_idx * 32;
    int col_off = gl * 4;

    for (int bSub = 0; bSub < 4; bSub++) {
      const __fp16 *sv = (const __fp16 *)(sc + bSub * 8);
      float16x8_t s0 = vdupq_n_f16(sv[0]);
      float16x8_t s1 = vdupq_n_f16(sv[1]);
      float16x8_t s2 = vdupq_n_f16(sv[2]);
      float16x8_t s3 = vdupq_n_f16(sv[3]);

      const int8_t *r0 = qs + 0 + bSub * 32;
      const int8_t *r1 = qs + 128 + bSub * 32;
      const int8_t *r2 = qs + 256 + bSub * 32;
      const int8_t *r3 = qs + 384 + bSub * 32;

      for (int c16 = 0; c16 < 32; c16 += 16) {
        int8x16_t q0 = vld1q_s8(r0 + c16);
        int8x16_t q1 = vld1q_s8(r1 + c16);
        int8x16_t q2 = vld1q_s8(r2 + c16);
        int8x16_t q3 = vld1q_s8(r3 + c16);

        float16x8_t f0a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))), s0);
        float16x8_t f1a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))), s1);
        float16x8_t f2a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q2))), s2);
        float16x8_t f3a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q3))), s3);
        store_4x8_transposed(f0a, f1a, f2a, f3a,
                             b_scratch + (bSub * 32 + c16) * 64 + col_off);

        float16x8_t f0b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q0)), s0);
        float16x8_t f1b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q1)), s1);
        float16x8_t f2b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q2)), s2);
        float16x8_t f3b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q3)), s3);
        store_4x8_transposed(f0b, f1b, f2b, f3b,
                             b_scratch + (bSub * 32 + c16 + 8) * 64 + col_off);
      }
    }
  }
}

// ============================================================================
// Core AMX tile runner (called per worker slice via GCD dispatch_apply)
// ============================================================================
// epilogue_mode: 0 = GEMM->FP32 C_f32, 1 = GateUp+SiLU->FP16 HB_f16, 2 = QKV->(Q_f32, K_f16, V_f16)
static void run_amx_range(int is_q4, int epilogue_mode, const __fp16 *Ap,
                          const uint8_t *W_qs, const uint8_t *W_sc,
                          float *C_f32, __fp16 *HB_f16, __fp16 *K_f16,
                          __fp16 *V_f16, __fp16 *c_tile, int M, int N, int K,
                          int q_dim, int kv_dim, int n_start, int n_end,
                          int add_residual) {
  const int nSB = K / 128;
  __attribute__((aligned(128))) __fp16 b_scratch[128 * 64]; // 16 KB L1

  AMX_SET();
  for (int n = n_start; n < n_end; n += 64) {
    for (int sb = 0; sb < nSB; sb++) {
      if (is_q4)
        unpack_q4m3_sb_64x128(W_qs, W_sc, n, sb, nSB, b_scratch);
      else
        unpack_q8m3_sb_64x128(W_qs, W_sc, n, sb, nSB, b_scratch);

      int k0 = sb * 128;
      for (int m = 0; m < M; m += 32) {
        const __fp16 *a_blk =
            Ap + (size_t)(m / 32) * K * 32 + (size_t)k0 * 32;
        if (sb == 0) {
          AMX_LDY(amx_ptr_xy(a_blk, 0, 0));
          AMX_LDX(amx_ptr_xy(b_scratch, 0, 1));
          AMX_FMA16(amx_fma16_op(0, 0, 0, 1));
          AMX_FMA16(amx_fma16_op(1, 0, 1, 1));
        } else {
          for (int i = 0; i < 32; i++)
            AMX_LDZ(amx_ptr_z(c_tile + (size_t)(m + i) * 64, 2 * i, 1));
          AMX_LDY(amx_ptr_xy(a_blk, 0, 0));
          AMX_LDX(amx_ptr_xy(b_scratch, 0, 1));
          AMX_FMA16(amx_fma16_op(0, 0, 0, 0));
          AMX_FMA16(amx_fma16_op(1, 0, 1, 0));
        }
        for (int k = 1; k < 128; k++) {
          AMX_LDY(amx_ptr_xy(a_blk + k * 32, 0, 0));
          AMX_LDX(amx_ptr_xy(b_scratch + k * 64, 0, 1));
          AMX_FMA16(amx_fma16_op(0, 0, 0, 0));
          AMX_FMA16(amx_fma16_op(1, 0, 1, 0));
        }
        for (int i = 0; i < 32; i++)
          AMX_STZ(amx_ptr_z(c_tile + (size_t)(m + i) * 64, 2 * i, 1));
      }
    }

    if (epilogue_mode == 2) {
      // QKV split output: [0..q_dim) -> FP32 Q, [q_dim..q_dim+kv_dim) -> FP16 K, rest -> FP16 V
      if (n < q_dim) {
        for (int m = 0; m < M; m++) {
          const __fp16 *src = c_tile + (size_t)m * 64;
          float *dst = C_f32 + (size_t)m * q_dim + n;
          for (int c = 0; c < 64; c += 8) {
            float16x8_t h = vld1q_f16(src + c);
            vst1q_f32(dst + c, vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + c + 4, vcvt_f32_f16(vget_high_f16(h)));
          }
        }
      } else if (n < q_dim + kv_dim) {
        int col = n - q_dim;
        for (int m = 0; m < M; m++) {
          memcpy(K_f16 + (size_t)m * kv_dim + col, c_tile + (size_t)m * 64, 64 * sizeof(__fp16));
        }
      } else {
        int col = n - q_dim - kv_dim;
        for (int m = 0; m < M; m++) {
          memcpy(V_f16 + (size_t)m * kv_dim + col, c_tile + (size_t)m * 64, 64 * sizeof(__fp16));
        }
      }
    } else if (epilogue_mode == 1) {
      int hidden_dim = N / 2;
      int h_off = n / 2;
      float32x4_t one = vdupq_n_f32(1.0f);
      for (int m = 0; m < M; m++) {
        const __fp16 *src = c_tile + (size_t)m * 64;
        __fp16 *dst = HB_f16 + (size_t)m * hidden_dim + h_off;
        // 64 elements = 16 groups of [g0, g1, u0, u1] -> 32 outputs
        // Process 2 groups (8 inputs -> 4 outputs) per NEON vector!
        for (int g = 0; g < 16; g += 2) {
          float16x8_t v = vld1q_f16(src + g * 4);
          // v = [g0, g1, u0, u1, g2, g3, u2, u3]
          float32x4_t lo = vcvt_f32_f16(vget_low_f16(v));  // [g0, g1, u0, u1]
          float32x4_t hi = vcvt_f32_f16(vget_high_f16(v)); // [g2, g3, u2, u3]
          float32x4_t gate = vcombine_f32(vget_low_f32(lo), vget_low_f32(hi));
          float32x4_t up = vcombine_f32(vget_high_f32(lo), vget_high_f32(hi));
          float32x4_t sig = vdivq_f32(gate, vaddq_f32(one, fast_expf_neon(vnegq_f32(gate))));
          float32x4_t out = vmulq_f32(sig, up);
          vst1_f16(dst + g * 2, vcvt_f16_f32(out));
        }
      }
    } else if (add_residual) {
      for (int m = 0; m < M; m++) {
        const __fp16 *src = c_tile + (size_t)m * 64;
        float *dst = C_f32 + (size_t)m * N + n;
        for (int c = 0; c < 64; c += 8) {
          float16x8_t h = vld1q_f16(src + c);
          float32x4_t lo = vaddq_f32(vld1q_f32(dst + c), vcvt_f32_f16(vget_low_f16(h)));
          float32x4_t hi = vaddq_f32(vld1q_f32(dst + c + 4), vcvt_f32_f16(vget_high_f16(h)));
          vst1q_f32(dst + c, lo);
          vst1q_f32(dst + c + 4, hi);
        }
      }
    } else {
      for (int m = 0; m < M; m++) {
        const __fp16 *src = c_tile + (size_t)m * 64;
        float *dst = C_f32 + (size_t)m * N + n;
        for (int c = 0; c < 64; c += 8) {
          float16x8_t h = vld1q_f16(src + c);
          vst1q_f32(dst + c, vcvt_f32_f16(vget_low_f16(h)));
          vst1q_f32(dst + c + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
      }
    }
  }
  AMX_CLR();
}

static void amx_gemm_dispatch_ex(int is_q4, int epilogue_mode,
                                 const uint16_t *A_f16, const uint8_t *W_qs,
                                 const uint8_t *W_sc, float *C_f32,
                                 uint16_t *HB_f16, uint16_t *K_f16,
                                 uint16_t *V_f16, int M, int N, int K,
                                 int q_dim, int kv_dim, int add_residual,
                                 int nthreads) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (nthreads < 1) nthreads = 1;
  if (nthreads > 8) nthreads = 8;

  __fp16 *Ap = get_ap_scratch((size_t)M * K);
  pack_A_f16_mt((const __fp16 *)A_f16, Ap, M, K, nthreads);

  int total_tiles = N / 64;
  if (nthreads > total_tiles) nthreads = total_tiles;

  __fp16 *ctiles = get_ctile_scratch(nthreads, M);
  size_t per_thread = ((size_t)M * 64 + 63) & ~63ULL;

  if (nthreads == 1) {
    run_amx_range(is_q4, epilogue_mode, Ap, W_qs, W_sc, C_f32, (__fp16 *)HB_f16,
                  (__fp16 *)K_f16, (__fp16 *)V_f16, ctiles, M, N, K, q_dim,
                  kv_dim, 0, N, add_residual);
  } else {
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)nthreads, q, ^(size_t t) {
      int ti = (int)t;
      int t0 = (total_tiles * ti) / nthreads;
      int t1 = (total_tiles * (ti + 1)) / nthreads;
      run_amx_range(is_q4, epilogue_mode, Ap, W_qs, W_sc, C_f32,
                    (__fp16 *)HB_f16, (__fp16 *)K_f16, (__fp16 *)V_f16,
                    ctiles + t * per_thread, M, N, K, q_dim, kv_dim, t0 * 64,
                    t1 * 64, add_residual);
    });
  }
}

static void amx_gemm_dispatch(int is_q4, int is_gu_silu, const uint16_t *A_f16,
                              const uint8_t *W_qs, const uint8_t *W_sc,
                              float *C_f32, uint16_t *HB_f16, int M, int N,
                              int K, int add_residual, int nthreads) {
  amx_gemm_dispatch_ex(is_q4, is_gu_silu, A_f16, W_qs, W_sc, C_f32, HB_f16,
                       NULL, NULL, M, N, K, 0, 0, add_residual, nthreads);
}

void amx_attn_qkv_slice(int is_q4, const float *X_f32, uint16_t *XB_f16,
                        float *Q_f32, uint16_t *K_f16, uint16_t *V_f16,
                        const float *attn_norm_w, const uint8_t *qkv_qs,
                        const uint8_t *qkv_sc, int M, int dim, int q_dim,
                        int kv_dim, float rms_eps, int nthreads) {
  amx_rmsnorm_f32_to_f16(X_f32, attn_norm_w, XB_f16, M, dim, rms_eps, nthreads);
  amx_gemm_dispatch_ex(is_q4, 2, XB_f16, qkv_qs, qkv_sc, Q_f32, NULL, K_f16,
                       V_f16, M, q_dim + 2 * kv_dim, dim, q_dim, kv_dim, 0,
                       nthreads);
}

void amx_rmsnorm_f32_to_f16(const float *X_f32, const float *norm_w,
                            uint16_t *XB_f16, int M, int dim, float eps,
                            int nthreads) {
  if (M <= 0 || dim <= 0) return;
  __fp16 *dst_all = (__fp16 *)XB_f16;
  dispatch_queue_t q =
      dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  int nt = (nthreads < 1) ? 1 : (nthreads > 8 ? 8 : nthreads);
  dispatch_apply((size_t)nt, q, ^(size_t t) {
    int m0 = (M * (int)t) / nt;
    int m1 = (M * ((int)t + 1)) / nt;
    for (int m = m0; m < m1; m++) {
      const float *x = X_f32 + (size_t)m * dim;
      __fp16 *y = dst_all + (size_t)m * dim;
      float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
      int i = 0;
      for (; i + 16 <= dim; i += 16) {
        float32x4_t v0 = vld1q_f32(x + i + 0);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        float32x4_t v2 = vld1q_f32(x + i + 8);
        float32x4_t v3 = vld1q_f32(x + i + 12);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
        acc2 = vfmaq_f32(acc2, v2, v2);
        acc3 = vfmaq_f32(acc3, v3, v3);
      }
      float sq = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
      for (; i < dim; i++) sq += x[i] * x[i];
      float scale = 1.0f / sqrtf(sq / (float)dim + eps);
      float32x4_t scv = vdupq_n_f32(scale);
      i = 0;
      for (; i + 8 <= dim; i += 8) {
        float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 0), scv), vld1q_f32(norm_w + i + 0));
        float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), scv), vld1q_f32(norm_w + i + 4));
        vst1q_f16(y + i, vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1)));
      }
      for (; i < dim; i++) y[i] = (__fp16)((x[i] * scale) * norm_w[i]);
    }
  });
}

void amx_wo_ffn_slice(int is_q4, const uint16_t *attn_out_f16, uint16_t *XB_f16,
                      uint16_t *HB_f16, float *X_f32, const float *ffn_norm_w,
                      const uint8_t *wo_qs, const uint8_t *wo_sc,
                      const uint8_t *gu_qs, const uint8_t *gu_sc,
                      const uint8_t *wd_qs, const uint8_t *wd_sc, int M,
                      int dim, int q_dim, int hidden_dim, float rms_eps,
                      int nthreads) {
  // 1. Wo residual-add: X_f32 += Wo * attn_out_f16
  amx_gemm_dispatch(is_q4, 0, attn_out_f16, wo_qs, wo_sc, X_f32, NULL, M, dim,
                    q_dim, 1, nthreads);
  // 2. ffnNorm: XB_f16 = rmsnorm(X_f32)
  amx_rmsnorm_f32_to_f16(X_f32, ffn_norm_w, XB_f16, M, dim, rms_eps, nthreads);
  // 3. GateUp + SiLU: HB_f16 = silu(Gate) * Up
  amx_gemm_dispatch(is_q4, 1, XB_f16, gu_qs, gu_sc, NULL, HB_f16, M,
                    hidden_dim * 2, dim, 0, nthreads);
  // 4. Down residual-add: X_f32 += Down * HB_f16
  amx_gemm_dispatch(is_q4, 0, HB_f16, wd_qs, wd_sc, X_f32, NULL, M, dim,
                    hidden_dim, 1, nthreads);
}

void amx_gemm_q4m3_f16_to_f32(const uint16_t *A_f16, const uint8_t *W_qs,
                              const uint8_t *W_sc, float *C_f32, int M, int N,
                              int K, int add_residual, int nthreads) {
  amx_gemm_dispatch(1, 0, A_f16, W_qs, W_sc, C_f32, NULL, M, N, K, add_residual,
                    nthreads);
}

void amx_gemm_q8m3_f16_to_f32(const uint16_t *A_f16, const uint8_t *W_qs,
                              const uint8_t *W_sc, float *C_f32, int M, int N,
                              int K, int add_residual, int nthreads) {
  amx_gemm_dispatch(0, 0, A_f16, W_qs, W_sc, C_f32, NULL, M, N, K, add_residual,
                    nthreads);
}

void amx_ffn_gu_silu_q4m3_f16(const uint16_t *A_f16, const uint8_t *W_qs,
                              const uint8_t *W_sc, uint16_t *HB_f16, int M,
                              int hidden_dim, int K, int nthreads) {
  amx_gemm_dispatch(1, 1, A_f16, W_qs, W_sc, NULL, HB_f16, M, hidden_dim * 2, K,
                    0, nthreads);
}

void amx_ffn_gu_silu_q8m3_f16(const uint16_t *A_f16, const uint8_t *W_qs,
                              const uint8_t *W_sc, uint16_t *HB_f16, int M,
                              int hidden_dim, int K, int nthreads) {
  amx_gemm_dispatch(0, 1, A_f16, W_qs, W_sc, NULL, HB_f16, M, hidden_dim * 2, K,
                    0, nthreads);
}

// ============================================================================
// Zero-copy Apple AMX 8-token Q8T4 GEMM for EL1 `hvc #5` AMX Doorbell
//   Q8T4 layout: qs[g, b, r, 0..31] (128B/blk), sc[g, b, 0..3] (8B/blk)
//   Since M=8 fits in 1 AMX tile (32x64), Z stays live across the entire K loop!
// ============================================================================
static inline void unpack_q8t4_blk_64x32(const uint8_t *W_qs,
                                         const uint8_t *W_sc, int n_tile_row,
                                         int blk, int nBlks,
                                         __fp16 *b_scratch) {
  int g_base = n_tile_row / 4;
  for (int gl = 0; gl < 16; gl++) {
    size_t idx = (size_t)(g_base + gl) * nBlks + blk;
    const int8_t *qs = (const int8_t *)(W_qs + idx * 128);
    const __fp16 *sv = (const __fp16 *)(W_sc + idx * 8);
    int col_off = gl * 4;

    float16x8_t s0 = vdupq_n_f16(sv[0]);
    float16x8_t s1 = vdupq_n_f16(sv[1]);
    float16x8_t s2 = vdupq_n_f16(sv[2]);
    float16x8_t s3 = vdupq_n_f16(sv[3]);

    const int8_t *r0 = qs + 0;
    const int8_t *r1 = qs + 32;
    const int8_t *r2 = qs + 64;
    const int8_t *r3 = qs + 96;

    for (int c16 = 0; c16 < 32; c16 += 16) {
      int8x16_t q0 = vld1q_s8(r0 + c16);
      int8x16_t q1 = vld1q_s8(r1 + c16);
      int8x16_t q2 = vld1q_s8(r2 + c16);
      int8x16_t q3 = vld1q_s8(r3 + c16);

      float16x8_t f0a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))), s0);
      float16x8_t f1a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))), s1);
      float16x8_t f2a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q2))), s2);
      float16x8_t f3a = vmulq_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q3))), s3);
      store_4x8_transposed(f0a, f1a, f2a, f3a, b_scratch + c16 * 64 + col_off);

      float16x8_t f0b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q0)), s0);
      float16x8_t f1b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q1)), s1);
      float16x8_t f2b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q2)), s2);
      float16x8_t f3b = vmulq_f16(vcvtq_f16_s16(vmovl_high_s8(q3)), s3);
      store_4x8_transposed(f0b, f1b, f2b, f3b,
                           b_scratch + (c16 + 8) * 64 + col_off);
    }
  }
}

void amx_gemm_q8t4_batch8_f32(const float *A_f32, const uint8_t *W_qs,
                              const uint8_t *W_sc, float *out_f32, int N, int K,
                              int out_stride_bytes, int nthreads) {
  if (N <= 0 || K <= 0) return;
  if (nthreads < 1) nthreads = 1;
  if (nthreads > 8) nthreads = 8;

  // Pack A_f32 [8, K] -> Ap [K, 32] FP16 (rows 0..7 active, 8..31 zeroed)
  __fp16 *Ap = get_ap_scratch((size_t)K * 32);
  memset(Ap, 0, (size_t)K * 32 * sizeof(__fp16));
  for (int m = 0; m < 8; m++) {
    const float *src = A_f32 + (size_t)m * K;
    for (int k = 0; k < K; k++) {
      Ap[(size_t)k * 32 + m] = (__fp16)src[k];
    }
  }

  int nBlks = K / 32;
  int total_tiles = N / 64;
  int out_stride_f = out_stride_bytes / 4;
  if (nthreads > total_tiles) nthreads = total_tiles;

  dispatch_queue_t q =
      dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  dispatch_apply((size_t)nthreads, q, ^(size_t t) {
    int ti = (int)t;
    int t0 = (total_tiles * ti) / nthreads;
    int t1 = (total_tiles * (ti + 1)) / nthreads;
    __attribute__((aligned(128))) __fp16 b_scratch[32 * 64]; // 4 KB in L1!
    __attribute__((aligned(128))) __fp16 c_out[8 * 64];      // 1 KB in L1!

    AMX_SET();
    for (int tile = t0; tile < t1; tile++) {
      int n = tile * 64;
      for (int blk = 0; blk < nBlks; blk++) {
        unpack_q8t4_blk_64x32(W_qs, W_sc, n, blk, nBlks, b_scratch);
        const __fp16 *a_blk = Ap + (size_t)blk * 32 * 32;
        int clear = (blk == 0) ? 1 : 0;
        AMX_LDY(amx_ptr_xy(a_blk, 0, 0));
        AMX_LDX(amx_ptr_xy(b_scratch, 0, 1));
        AMX_FMA16(amx_fma16_op(0, 0, 0, clear));
        AMX_FMA16(amx_fma16_op(1, 0, 1, clear));
        for (int k = 1; k < 32; k++) {
          AMX_LDY(amx_ptr_xy(a_blk + k * 32, 0, 0));
          AMX_LDX(amx_ptr_xy(b_scratch + k * 64, 0, 1));
          AMX_FMA16(amx_fma16_op(0, 0, 0, 0));
          AMX_FMA16(amx_fma16_op(1, 0, 1, 0));
        }
      }
      // Store only the 8 active rows from Z!
      for (int i = 0; i < 8; i++)
        AMX_STZ(amx_ptr_z(c_out + i * 64, 2 * i, 1));

      for (int m = 0; m < 8; m++) {
        const __fp16 *src = c_out + m * 64;
        float *dst = out_f32 + (size_t)m * out_stride_f + n;
        for (int c = 0; c < 64; c += 8) {
          float16x8_t h = vld1q_f16(src + c);
          vst1q_f32(dst + c, vcvt_f32_f16(vget_low_f16(h)));
          vst1q_f32(dst + c + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
      }
    }
    AMX_CLR();
  });
}
