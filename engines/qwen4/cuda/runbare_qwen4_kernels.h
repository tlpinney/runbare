// runbare_qwen4_kernels.h — Public C ABI for runbare Qwen4-35B-A3B CUDA kernels
//
// Host/loader/OpenAI server code links against librunbare_qwen4_cuda.so using
// only this header and <cuda_runtime.h> (no nvcc or kernel source required).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUNBARE_QWEN4_CUDA_ABI_VERSION 1u

uint32_t rb_qwen4_abi_version(void);

// ---- 1. Dense FP16 / Q8_0 GEMV & WS4 ----
void rb_qwen4_f16_gemv_f32(
    const void* W, const void* X, float* Y,
    int B, int N, int K, int outStride, int outColOff,
    float scale, uint32_t act, cudaStream_t stream);

void rb_qwen4_dense_f32(
    const void* W, const float* scales, int isQ8,
    const void* X, float* Y,
    int B, int N, int K, int outStride, int outColOff,
    float scale, uint32_t act, cudaStream_t stream);

void rb_qwen4_dense_f16(
    const void* W, const float* scales, int isQ8,
    const void* X, void* Y,
    int B, int N, int K,
    float scale, uint32_t act, cudaStream_t stream);

// ---- 2. EXL3 Linear (B=1 GEMV / Split-K, B<=4 WS4, B>4 WMMA64) ----
void rb_qwen4_exl3_linear(
    const uint32_t* trellis, const void* suh, const void* svh,
    int mode, int isMcg,
    const void* X, float* Y,
    void* d_Xh, void* d_Xh4, float* d_Yraw,
    int B, int N, int K, int outStride, int outColOff, uint32_t addRes,
    cudaStream_t stream);

// ---- 3. Hyper-Connections (4-stream) ----
void rb_qwen4_hc_expand(
    const void* embHalf, float* Hbuf,
    int B, int H, int hc, cudaStream_t stream);

void rb_qwen4_hc_grouped_rmsnorm(
    const float* Hbuf, const void* normW, void* outNorm,
    int B, int H, int hc, float eps, cudaStream_t stream);

void rb_qwen4_hc_up_mean_q8(
    const int8_t* upW, const float* upS,
    const void* hcMid, const void* hNorm, void* mixed,
    int B, int H, int hcLR, int hc, cudaStream_t stream);

void rb_qwen4_hc_stream_mean(
    const void* hNorm, const void* hcMixW, void* mixed,
    int B, int H, int hc, cudaStream_t stream);

void rb_qwen4_hc_inject(
    float* Hbuf, const float* blockOut, const float* injW,
    int B, int H, int hc, cudaStream_t stream);

// ---- 4. Layer-1 PLE ----
void rb_qwen4_ple_gate_norm(
    const float* Hbuf, const float* pleKey, const float* pleVal,
    const void* normKey, const void* normQuery, const void* normConv,
    float* pleGV, float* gvNormDst,
    int B, int H, int hc, float eps, cudaStream_t stream);

void rb_qwen4_ple_dilated_conv_add(
    float* Hbuf, const float* pleGV, const float* gvNormDst,
    float* pleConvState, const void* conv1d,
    int B, int hcH, uint32_t commitState, cudaStream_t stream);

void rb_qwen4_ple_conv_commit(
    const float* mtpPleGVNorm, float* pleConvState,
    int count, int hcH, cudaStream_t stream);

// ---- 5. Gated DeltaNet (GDN) ----
void rb_qwen4_copy_gdn_conv_in(
    const float* inAll, float* dst,
    int B, int convDim, int inStride, cudaStream_t stream);

void rb_qwen4_gdn_conv_silu(
    const float* inAll, float* convState, const void* convW, float* convOut,
    int B, int convDim, int inStride, uint32_t commitState, cudaStream_t stream);

void rb_qwen4_gdn_prep_qk_gb(
    const float* convOut, const float* inAll,
    const float* aLog, const float* dtBias,
    float* gDst, float* betaDst,
    int B, int Hk, int Hv, int convDim, int inStride, int abOff,
    cudaStream_t stream);

void rb_qwen4_gdn_recurrence(
    const float* convOut, const float* g, const float* beta,
    float* gdnState, float* gdnY,
    int B, int Hk, int Hv, int convDim, uint32_t commitCount,
    cudaStream_t stream);

void rb_qwen4_gdn_norm_gate_sigmoid(
    const float* gdnY, const float* inAll, const void* gdnNorm, void* attnOutHalf,
    int B, int Hv, int convDim, int inStride, float eps, cudaStream_t stream);

// ---- 6. QSA Attention & Block-4 Indexer ----
void rb_qwen4_full_prep_qkv(
    const float* qkv, void* qOut, void* gateOut,
    const void* qNorm, const void* kNorm,
    uint8_t* kCache, uint8_t* vCache,
    const uint32_t* posDevPtr, int B, int nQ, int nKV, int qkvStride,
    float theta, uint32_t kvQ4, float eps, cudaStream_t stream);

void rb_qwen4_qsa_idx_prep(
    const float* idxQK, void* idxQOut,
    const void* idxQNorm, const void* idxKNorm,
    float* idxKTail, void* idxKCache,
    const uint32_t* posDevPtr, int B, float theta, float eps,
    uint32_t commitTail, cudaStream_t stream);

void rb_qwen4_qsa_idx_score(
    const void* idxQ, const void* idxKCache, float* idxScores,
    const uint32_t* posDevPtr, int B, int maxG, cudaStream_t stream);

void rb_qwen4_qsa_idx_topk512(
    const float* idxScores, uint32_t* topGroups,
    const uint32_t* posDevPtr, int B, int maxG, cudaStream_t stream);

void rb_qwen4_qsa_sdpa_sparse(
    const void* q, const void* gate,
    const uint8_t* kCache, const uint8_t* vCache,
    const uint32_t* topGroups, void* attnOutHalf,
    const uint32_t* posDevPtr, int B, int nQ, int nKV, uint32_t kvQ4,
    cudaStream_t stream);

void rb_qwen4_full_sdpa_splitk(
    const void* q, const void* gate,
    const uint8_t* kCache, const uint8_t* vCache,
    void* attnOutHalf,
    const uint32_t* posDevPtr, int B, int nQ, int nKV, uint32_t kvQ4,
    cudaStream_t stream);

// ---- 7. MoE Routing & EXL3 Expert Compute ----
void rb_qwen4_moe_router_topk(
    const float* logits, uint32_t* topkIds, float* topkW,
    int B, int topK, cudaStream_t stream);

void rb_qwen4_swiglu_pair(
    const float* g, const float* u, void* outAct,
    int count, cudaStream_t stream);

void rb_qwen4_moe_had128_pre(
    const void* x, const void* suh, const uint32_t* topkIds, void* xh,
    int B, int K, int topK, uint32_t isDown, cudaStream_t stream);

void rb_qwen4_moe_had128_pre_gu(
    const void* x, const void* gateSuh, const void* upSuh,
    const uint32_t* topkIds, void* xhG, void* xhU,
    int H, int topK, cudaStream_t stream);

void rb_qwen4_moe_exl3_gemv_gu(
    const uint32_t* gateT, const void* gateSvh,
    const uint32_t* upT, const void* upSvh,
    const uint32_t* expMeta, const uint32_t* topkIds,
    const void* xhG, const void* xhU, float* outG, float* outU,
    int mode, int isMcg, int moeInter, int H, int topK, int numExp,
    cudaStream_t stream);

void rb_qwen4_moe_exl3_gemv(
    const uint32_t* W, const void* svh, const uint32_t* expMeta,
    const uint32_t* topkIds, const void* xh, float* y,
    int mode, int isMcg, int B, int N, int K, int topK, int numExp,
    uint32_t pidx, cudaStream_t stream);

void rb_qwen4_moe_group_batch(
    const uint32_t* topkIds, uint32_t* uExpId, uint32_t* uCnt,
    uint32_t* uSlots, uint32_t* uTotal,
    int cntB, int topK, cudaStream_t stream);

void rb_qwen4_moe_exl3_dedup(
    const uint32_t* W, const void* svh, const uint32_t* expMeta,
    const uint32_t* uExpId, const uint32_t* uCnt,
    const uint32_t* uSlots, const uint32_t* uTotal,
    const void* xh, float* y,
    int mode, int isMcg, int N, int K, int numExp, uint32_t pidx,
    int maxSlots, cudaStream_t stream);

void rb_qwen4_moe_csr_bin(
    const uint32_t* topkIds, uint32_t* csrSlots,
    uint32_t* chunkExp, uint32_t* chunkOff, uint32_t* chunkCnt,
    uint32_t* nChunks, int nSlots, cudaStream_t stream);

void rb_qwen4_moe_exl3_wmma16x128(
    const uint32_t* W, const void* svh, const uint32_t* expMeta,
    const uint32_t* csrSlots, const uint32_t* chunkExp,
    const uint32_t* chunkOff, const uint32_t* chunkCnt,
    const uint32_t* nChunks, const void* xh, float* y,
    int mode, int isMcg, int N, int K, int numExp, uint32_t pidx,
    int maxC, cudaStream_t stream);

void rb_qwen4_moe_reduce_shared(
    const float* moeDown, const float* topkW,
    const float* sharedDown, const float* sharedGate,
    float* blockOut, int B, int H, int topK, cudaStream_t stream);

// ---- 8. MTP & Sampling Helpers ----
void rb_qwen4_rmsnorm_half(
    const void* x, const void* w, void* y,
    int B, int H, float eps, cudaStream_t stream);

void rb_qwen4_mtp_combine_streams(
    const float* fcHid, const float* fcEmb, float* mtpH,
    int B, int H, int hc, uint32_t avgTap, cudaStream_t stream);

void rb_qwen4_argmax_vocab(
    const float* logits, float* partV, uint32_t* partI, uint32_t* outIdx,
    int B, int vocabCount, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
