// ============================================================================
// runbare Universal Open-Source GGUF CUDA Engine (`bare-shim-gguf`)
// Zero-dependency NVIDIA CUDA engine for standard GGUF models.
// Architectures: llama (Llama 3/3.1/3.2, Mistral), qwen2 (Qwen 2.5), qwen3.
// Quantizations: F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), Q4_K (12), Q6_K (14).
// ============================================================================

#include <arpa/inet.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "[gguf-cuda] CUDA error %s:%d: %s\n", __FILE__,   \
                    __LINE__, cudaGetErrorString(err));                       \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ----------------------------------------------------------------------------
// 1. GGUF Quantized Block Layouts
// ----------------------------------------------------------------------------
struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct __attribute__((packed)) block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(h));
    return __half2float(hv);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// ----------------------------------------------------------------------------
// 2. CUDA Kernels (Embedding, RMSNorm, Bias, RoPE, SwiGLU, GEMV, GQA)
// ----------------------------------------------------------------------------
__global__ void embed_f32_k(const float* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = W[(uint64_t)tokenId * dim + i];
}

__global__ void embed_f16_k(const __half* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = __half2float(W[(uint64_t)tokenId * dim + i]);
}

__global__ void embed_q4_0_k(const uint8_t* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= dim) return;
    uint32_t nb = dim / 32;
    uint32_t b = gid / 32;
    uint32_t i = gid % 32;
    const block_q4_0* blk = (const block_q4_0*)(W + ((uint64_t)tokenId * nb + b) * 18);
    uint8_t byte = blk->qs[i & 15];
    int q = (i < 16) ? int(byte & 0xF) : int(byte >> 4);
    out[gid] = fp16_to_f32(blk->d) * float(q - 8);
}

__global__ void embed_q8_0_k(const uint8_t* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= dim) return;
    uint32_t nb = dim / 32;
    uint32_t b = gid / 32;
    uint32_t i = gid % 32;
    const block_q8_0* blk = (const block_q8_0*)(W + ((uint64_t)tokenId * nb + b) * 34);
    out[gid] = fp16_to_f32(blk->d) * float(blk->qs[i]);
}

__global__ void embed_q4_k_k(const uint8_t* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= dim) return;
    uint32_t nb = dim / 256;
    uint32_t b = gid / 256;
    uint32_t idx = gid % 256;
    const block_q4_K* blk = (const block_q4_K*)(W + ((uint64_t)tokenId * nb + b) * 144);
    uint32_t chunk = idx / 64;
    uint32_t sub = idx % 64;
    uint32_t is = chunk * 2 + (sub >= 32 ? 1 : 0);
    uint8_t sc, mn;
    get_scale_min_k4((int)is, blk->scales, sc, mn);
    float d = fp16_to_f32(blk->d) * float(sc);
    float m = fp16_to_f32(blk->dmin) * float(mn);
    uint8_t qb = blk->qs[chunk * 32 + (sub & 31)];
    float q = float(sub < 32 ? (qb & 0xF) : (qb >> 4));
    out[gid] = d * q - m;
}

__global__ void embed_q6_k_k(const uint8_t* W, float* out, uint32_t tokenId, uint32_t dim) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= dim) return;
    uint32_t nb = dim / 256;
    uint32_t b = gid / 256;
    uint32_t idx = gid % 256;
    const block_q6_K* blk = (const block_q6_K*)(W + ((uint64_t)tokenId * nb + b) * 210);
    uint32_t half_idx = idx / 128;
    uint32_t r = idx % 128;
    uint32_t qgroup = r / 32;
    uint32_t l = r % 32;
    uint32_t ql_base = half_idx * 64;
    uint32_t qh_base = half_idx * 32;
    uint32_t sc_base = half_idx * 8;
    uint32_t is = l / 16;
    uint8_t ql_b = blk->ql[ql_base + ((qgroup & 1) * 32) + l];
    uint8_t low4 = (qgroup < 2) ? (ql_b & 0xF) : (ql_b >> 4);
    uint8_t high2 = (blk->qh[qh_base + l] >> (qgroup * 2)) & 0x3;
    int q = int(low4 | (high2 << 4)) - 32;
    float sc = float(blk->scales[sc_base + qgroup * 2 + is]);
    out[gid] = fp16_to_f32(blk->d) * sc * float(q);
}

__global__ void rmsnorm_f32_k(const float* x, const float* w, float* out, uint32_t dim, float eps) {
    __shared__ float sdata[256];
    uint32_t tid = threadIdx.x;
    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / float(dim) + eps);
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv * w[i];
    }
}

__global__ void head_rmsnorm_f32_k(float* x, const float* w, uint32_t headDim, float eps) {
    __shared__ float sdata[128];
    uint32_t tid = threadIdx.x;
    float* h = x + blockIdx.x * headDim;
    float sum = 0.0f;
    for (uint32_t i = tid; i < headDim; i += blockDim.x) {
        float v = h[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / float(headDim) + eps);
    for (uint32_t i = tid; i < headDim; i += blockDim.x) {
        h[i] = h[i] * inv * w[i];
    }
}

__global__ void add_bias_f32_k(float* x, const float* b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i];
}

__global__ void rope_f32_k(
    float* x, const float* ropeFreqs, uint32_t nHead, uint32_t headDim,
    uint32_t pos, float freqBase, uint32_t neox, uint32_t hasFreqScale
) {
    uint32_t halfDim = headDim / 2;
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= nHead * halfDim) return;
    uint32_t head = gid / halfDim;
    uint32_t pair = gid % halfDim;
    float freq = powf(freqBase, -float(2 * pair) / float(headDim));
    if (hasFreqScale) freq /= ropeFreqs[pair];
    float angle = float(pos) * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float* h = x + head * headDim;
    uint32_t i0 = neox ? pair : (2 * pair);
    uint32_t i1 = neox ? (pair + halfDim) : (2 * pair + 1);
    float v0 = h[i0], v1 = h[i1];
    h[i0] = v0 * c - v1 * s;
    h[i1] = v0 * s + v1 * c;
}

__global__ void swiglu_f32_k(float* gate, const float* up, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void add_residual_f32_k(float* x, const float* y, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// 4 warps (128 threads) per block, 1 warp (32 lanes) per output row
__global__ void matvec_f32_k(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const float* wrow = W + (uint64_t)row * cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32) acc += wrow[c] * x[c];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void matvec_f16_k(const __half* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const __half* wrow = W + (uint64_t)row * cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32) acc += __half2float(wrow[c]) * x[c];
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void matvec_q4_0_k(const uint8_t* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    uint32_t nb = cols / 32;
    const uint8_t* rbase = W + (uint64_t)row * nb * 18;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32) {
        const block_q4_0* blk = (const block_q4_0*)(rbase + b * 18);
        float d = fp16_to_f32(blk->d);
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint32_t i = 0; i < 16; ++i) {
            uint8_t byte = blk->qs[i];
            s += float(int(byte & 0xF) - 8) * xb[i];
            s += float(int(byte >> 4)  - 8) * xb[i + 16];
        }
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void matvec_q8_0_k(const uint8_t* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    uint32_t nb = cols / 32;
    const uint8_t* rbase = W + (uint64_t)row * nb * 34;
    float acc = 0.0f;
    for (uint32_t b = lane; b < nb; b += 32) {
        const block_q8_0* blk = (const block_q8_0*)(rbase + b * 34);
        float d = fp16_to_f32(blk->d);
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) s += float(blk->qs[i]) * xb[i];
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void matvec_q4_k_k(const uint8_t* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    uint32_t nb = cols / 256;
    const uint8_t* rbase = W + (uint64_t)row * nb * 144;
    uint32_t chunk = lane / 8;
    uint32_t elem_base = (lane % 8) * 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const block_q4_K* blk = (const block_q4_K*)(rbase + b * 144);
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4((int)(chunk * 2),     blk->scales, sc0, mn0);
        get_scale_min_k4((int)(chunk * 2 + 1), blk->scales, sc1, mn1);
        float d0 = fp16_to_f32(blk->d) * float(sc0);
        float m0 = fp16_to_f32(blk->dmin) * float(mn0);
        float d1 = fp16_to_f32(blk->d) * float(sc1);
        float m1 = fp16_to_f32(blk->dmin) * float(mn1);
        const uint8_t* qs = blk->qs + chunk * 32 + elem_base;
        const float* x0 = x + b * 256 + chunk * 64 + elem_base;
        const float* x1 = x0 + 32;
        float sum0 = 0.0f, sum1 = 0.0f, xsum0 = 0.0f, xsum1 = 0.0f;
        for (uint32_t k = 0; k < 4; ++k) {
            uint8_t qb = qs[k];
            float xv0 = x0[k], xv1 = x1[k];
            sum0 += float(qb & 0xF) * xv0; xsum0 += xv0;
            sum1 += float(qb >> 4)  * xv1; xsum1 += xv1;
        }
        acc += d0 * sum0 - m0 * xsum0 + d1 * sum1 - m1 * xsum1;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void matvec_q6_k_k(const uint8_t* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t warp = threadIdx.x / 32;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    uint32_t nb = cols / 256;
    const uint8_t* rbase = W + (uint64_t)row * nb * 210;
    uint32_t l = lane;
    uint32_t is = l / 16;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const block_q6_K* blk = (const block_q6_K*)(rbase + b * 210);
        float d = fp16_to_f32(blk->d);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint8_t* ql = blk->ql + h * 64;
            const uint8_t* qh = blk->qh + h * 32;
            const int8_t* sc = blk->scales + h * 8;
            const float* xh = x + b * 256 + h * 128;
            uint8_t qh_b = qh[l], ql0 = ql[l], ql1 = ql[l + 32];
            int q0 = int((ql0 & 0xF) | (((qh_b >> 0) & 3) << 4)) - 32;
            int q1 = int((ql1 & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32;
            int q2 = int((ql0 >> 4)  | (((qh_b >> 4) & 3) << 4)) - 32;
            int q3 = int((ql1 >> 4)  | (((qh_b >> 6) & 3) << 4)) - 32;
            acc += d * (
                float(sc[is + 0]) * float(q0) * xh[l +  0] +
                float(sc[is + 2]) * float(q1) * xh[l + 32] +
                float(sc[is + 4]) * float(q2) * xh[l + 64] +
                float(sc[is + 6]) * float(q3) * xh[l + 96]
            );
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void kv_store_f16_k(
    const float* k, const float* v, __half* kCache, __half* vCache,
    uint32_t kvDim, uint32_t pos, uint32_t maxSeq, uint32_t layerIdx
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= kvDim) return;
    uint64_t dst = ((uint64_t)layerIdx * maxSeq + pos) * kvDim + gid;
    kCache[dst] = __float2half(k[gid]);
    vCache[dst] = __float2half(v[gid]);
}

__global__ void gqa_attention_f16_k(
    const float* q, const __half* kCache, const __half* vCache, float* out,
    uint32_t nHead, uint32_t nHeadKV, uint32_t headDim,
    uint32_t pos, uint32_t maxSeq, uint32_t layerIdx, float scale
) {
    uint32_t headIdx = blockIdx.x;
    if (headIdx >= nHead) return;
    uint32_t tid = threadIdx.x;
    uint32_t kvHead = (headIdx * nHeadKV) / nHead;
    uint32_t kvDim = nHeadKV * headDim;
    uint32_t seqLen = pos + 1;
    const float* qh = q + headIdx * headDim;
    const __half* kLayer = kCache + (uint64_t)layerIdx * maxSeq * kvDim;
    const __half* vLayer = vCache + (uint64_t)layerIdx * maxSeq * kvDim;

    __shared__ float sharedMax[128];
    __shared__ float sharedSum[128];
    __shared__ float qLocal[128];
    __shared__ float scores[128];

    if (tid < headDim) qLocal[tid] = qh[tid];
    __syncthreads();

    float localMax = -INFINITY;
    for (uint32_t t = tid; t < seqLen; t += blockDim.x) {
        const __half* kt = kLayer + (uint64_t)t * kvDim + kvHead * headDim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; ++d) dot += qLocal[d] * __half2float(kt[d]);
        localMax = fmaxf(localMax, dot * scale);
    }
    sharedMax[tid] = localMax;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sharedMax[tid] = fmaxf(sharedMax[tid], sharedMax[tid + s]);
        __syncthreads();
    }
    float maxScore = sharedMax[0];

    float localSum = 0.0f;
    for (uint32_t t = tid; t < seqLen; t += blockDim.x) {
        const __half* kt = kLayer + (uint64_t)t * kvDim + kvHead * headDim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; ++d) dot += qLocal[d] * __half2float(kt[d]);
        localSum += expf(dot * scale - maxScore);
    }
    sharedSum[tid] = localSum;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sharedSum[tid] += sharedSum[tid + s];
        __syncthreads();
    }
    float invSum = 1.0f / sharedSum[0];

    float acc = 0.0f;
    for (uint32_t t0 = 0; t0 < seqLen; t0 += 128) {
        uint32_t t = t0 + tid;
        if (t < seqLen) {
            const __half* kt = kLayer + (uint64_t)t * kvDim + kvHead * headDim;
            float dot = 0.0f;
            for (uint32_t d = 0; d < headDim; ++d) dot += qLocal[d] * __half2float(kt[d]);
            scores[tid] = expf(dot * scale - maxScore) * invSum;
        } else {
            scores[tid] = 0.0f;
        }
        __syncthreads();
        if (tid < headDim) {
            uint32_t chunkLen = min(128u, seqLen - t0);
            for (uint32_t j = 0; j < chunkLen; ++j) {
                const __half* vt = vLayer + (uint64_t)(t0 + j) * kvDim + kvHead * headDim;
                acc += scores[j] * __half2float(vt[tid]);
            }
        }
        __syncthreads();
    }
    if (tid < headDim) out[headIdx * headDim + tid] = acc;
}

// ----------------------------------------------------------------------------
// 3. GGUF mmap Loader + Byte-Level BPE Tokenizer
// ----------------------------------------------------------------------------
struct TensorDesc {
    std::vector<uint64_t> dims;
    uint32_t ggmlType = 0;
    size_t absOffset = 0;
    size_t byteSize = 0;
    void* devPtr = nullptr;
};

static size_t tensor_nbytes(uint32_t ggmlType, uint64_t nelems) {
    switch (ggmlType) {
        case 0:  return nelems * 4;
        case 1:  return nelems * 2;
        case 2:  return (nelems / 32) * 18;
        case 8:  return (nelems / 32) * 34;
        case 12: return (nelems / 256) * 144;
        case 14: return (nelems / 256) * 210;
        default: return 0;
    }
}

struct ModelConfig {
    std::string arch = "llama";
    int nLayers = 0, dim = 0, ffDim = 0, nHead = 0, nHeadKV = 0;
    int headDim = 0, qDim = 0, kvDim = 0, vocabSize = 0;
    float freqBase = 10000.0f, rmsEps = 1e-5f;
    bool neoxRope = false;
};

struct GGUFModel {
    int fd = -1;
    size_t fileSize = 0;
    const uint8_t* mapped = nullptr;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorDesc> tensors;

    std::vector<std::string> tokens;
    std::unordered_map<std::string, uint32_t> tokenToId;
    std::unordered_map<std::string, int> mergeRanks;
    std::unordered_set<uint32_t> eosIds;
    bool isLlama3Chat = false;

    std::string byteToUtf8[256];
    std::unordered_map<std::string, uint8_t> utf8ToByte;

    void initByteTable() {
        std::vector<int> bs, cs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b <= 255; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n++);
            }
        }
        auto cpToUtf8 = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back((char)cp);
            } else {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        for (size_t i = 0; i < bs.size(); ++i) {
            std::string u = cpToUtf8(cs[i]);
            byteToUtf8[bs[i]] = u;
            utf8ToByte[u] = (uint8_t)bs[i];
        }
    }

    void load(const std::string& path) {
        initByteTable();
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[gguf-cuda] cannot open %s\n", path.c_str()); std::exit(1); }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 32) { fprintf(stderr, "[gguf-cuda] invalid file\n"); std::exit(1); }
        fileSize = (size_t)st.st_size;
        void* p = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "[gguf-cuda] mmap failed\n"); std::exit(1); }
        mapped = (const uint8_t*)p;

        size_t pos = 0;
        auto rU32 = [&]() -> uint32_t { uint32_t v; memcpy(&v, mapped + pos, 4); pos += 4; return v; };
        auto rF32 = [&]() -> float    { float v;    memcpy(&v, mapped + pos, 4); pos += 4; return v; };
        auto rU64 = [&]() -> uint64_t { uint64_t v; memcpy(&v, mapped + pos, 8); pos += 8; return v; };
        auto rStr = [&]() -> std::string {
            uint64_t n = rU64();
            std::string s((const char*)(mapped + pos), (size_t)n);
            pos += (size_t)n;
            return s;
        };
        auto skipVal = [&](auto&& self, uint32_t t) -> void {
            switch (t) {
                case 0: case 1: case 7: pos += 1; break;
                case 2: case 3: pos += 2; break;
                case 4: case 5: case 6: pos += 4; break;
                case 10: case 11: case 12: pos += 8; break;
                case 8: { uint64_t n = rU64(); pos += (size_t)n; break; }
                case 9: {
                    uint32_t et = rU32();
                    uint64_t cnt = rU64();
                    if (et == 0 || et == 1 || et == 7) pos += cnt;
                    else if (et == 2 || et == 3) pos += cnt * 2;
                    else if (et == 4 || et == 5 || et == 6) pos += cnt * 4;
                    else if (et == 10 || et == 11 || et == 12) pos += cnt * 8;
                    else for (uint64_t i = 0; i < cnt; ++i) self(self, et);
                    break;
                }
            }
        };

        if (rU32() != 0x46554747u) { fprintf(stderr, "[gguf-cuda] bad GGUF magic\n"); std::exit(1); }
        uint32_t ver = rU32();
        if (ver < 2 || ver > 3) { fprintf(stderr, "[gguf-cuda] unsupported GGUF version %u\n", ver); std::exit(1); }
        uint64_t nTensors = rU64();
        uint64_t nKV = rU64();

        int keyLen = 0;
        uint64_t alignment = 32;
        uint32_t eosId = 2;
        auto endsWith = [](const std::string& s, const char* suf) {
            size_t n = strlen(suf);
            return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
        };

        for (uint64_t i = 0; i < nKV; ++i) {
            std::string k = rStr();
            uint32_t t = rU32();
            if (k == "general.architecture" && t == 8) cfg.arch = rStr();
            else if (k == "general.alignment" && t == 4) alignment = rU32();
            else if (endsWith(k, ".block_count") && t == 4) cfg.nLayers = (int)rU32();
            else if (endsWith(k, ".embedding_length") && t == 4) cfg.dim = (int)rU32();
            else if (endsWith(k, ".feed_forward_length") && t == 4) cfg.ffDim = (int)rU32();
            else if (endsWith(k, ".attention.head_count") && t == 4) cfg.nHead = (int)rU32();
            else if (endsWith(k, ".attention.head_count_kv") && t == 4) cfg.nHeadKV = (int)rU32();
            else if (endsWith(k, ".attention.key_length") && t == 4) keyLen = (int)rU32();
            else if (endsWith(k, ".rope.freq_base") && t == 6) cfg.freqBase = rF32();
            else if (endsWith(k, ".attention.layer_norm_rms_epsilon") && t == 6) cfg.rmsEps = rF32();
            else if (k == "tokenizer.ggml.eos_token_id" && t == 4) eosId = rU32();
            else if (k == "tokenizer.ggml.tokens" && t == 9) {
                (void)rU32(); uint64_t cnt = rU64();
                tokens.reserve(cnt);
                for (uint64_t j = 0; j < cnt; ++j) tokens.push_back(rStr());
            } else if (k == "tokenizer.ggml.merges" && t == 9) {
                (void)rU32(); uint64_t cnt = rU64();
                for (uint64_t j = 0; j < cnt; ++j) mergeRanks[rStr()] = (int)j;
            } else {
                skipVal(skipVal, t);
            }
        }

        if (cfg.nHeadKV == 0) cfg.nHeadKV = cfg.nHead;
        cfg.headDim = keyLen > 0 ? keyLen : (cfg.dim / std::max(1, cfg.nHead));
        cfg.qDim = cfg.nHead * cfg.headDim;
        cfg.kvDim = cfg.nHeadKV * cfg.headDim;
        cfg.vocabSize = (int)tokens.size();
        cfg.neoxRope = (cfg.arch == "qwen2" || cfg.arch == "qwen3");

        eosIds.insert(eosId);
        bool hasLlamaHeader = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto& s = tokens[i];
            tokenToId[s] = (uint32_t)i;
            if (s == "<|endoftext|>" || s == "<|end_of_text|>" || s == "<|im_end|>" || s == "<|eot_id|>")
                eosIds.insert((uint32_t)i);
            if (s == "<|start_header_id|>") hasLlamaHeader = true;
        }
        isLlama3Chat = hasLlamaHeader && (cfg.arch == "llama");

        struct RelT { std::string name; std::vector<uint64_t> dims; uint32_t tt; uint64_t off; };
        std::vector<RelT> rels;
        rels.reserve(nTensors);
        for (uint64_t i = 0; i < nTensors; ++i) {
            RelT r;
            r.name = rStr();
            uint32_t nd = rU32();
            for (uint32_t d = 0; d < nd; ++d) r.dims.push_back(rU64());
            r.tt = rU32();
            r.off = rU64();
            rels.push_back(std::move(r));
        }
        size_t dataStart = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& r : rels) {
            uint64_t ne = 1;
            for (auto d : r.dims) ne *= d;
            TensorDesc td;
            td.dims = std::move(r.dims);
            td.ggmlType = r.tt;
            td.absOffset = dataStart + (size_t)r.off;
            td.byteSize = tensor_nbytes(r.tt, ne);
            tensors[r.name] = std::move(td);
        }
    }

    std::vector<uint32_t> encode(const std::string& text) const {
        std::vector<uint32_t> out;
        // Split on whitespace boundaries keeping leading spaces (clean GPT-2 BPE approximation)
        std::vector<std::string> pieces;
        std::string cur;
        for (size_t i = 0; i < text.size(); ++i) {
            char c = text[i];
            if ((c == ' ' || c == '\n' || c == '\r' || c == '\t') && !cur.empty() && cur != " ") {
                pieces.push_back(cur);
                cur.clear();
            }
            cur.push_back(c);
            if (c == '\n' || c == '\r') {
                pieces.push_back(cur);
                cur.clear();
            }
        }
        if (!cur.empty()) pieces.push_back(cur);

        for (const auto& piece : pieces) {
            std::vector<std::string> word;
            word.reserve(piece.size());
            for (unsigned char b : piece) word.push_back(byteToUtf8[b]);
            while (word.size() >= 2) {
                int bestRank = std::numeric_limits<int>::max();
                int bestIdx = -1;
                for (size_t i = 0; i + 1 < word.size(); ++i) {
                    auto it = mergeRanks.find(word[i] + " " + word[i + 1]);
                    if (it != mergeRanks.end() && it->second < bestRank) {
                        bestRank = it->second;
                        bestIdx = (int)i;
                    }
                }
                if (bestIdx < 0) break;
                word[bestIdx] += word[bestIdx + 1];
                word.erase(word.begin() + bestIdx + 1);
            }
            for (const auto& w : word) {
                auto it = tokenToId.find(w);
                if (it != tokenToId.end()) out.push_back(it->second);
            }
        }
        return out;
    }

    std::string decodeToken(uint32_t id) const {
        if (eosIds.count(id) || id >= tokens.size()) return "";
        const std::string& s = tokens[id];
        std::string out;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = (unsigned char)s[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = utf8ToByte.find(ch);
            if (it != utf8ToByte.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    std::vector<uint32_t> formatChat(const std::vector<std::pair<std::string, std::string>>& msgs) const {
        std::vector<uint32_t> ids;
        auto pushSpecial = [&](const char* name) {
            auto it = tokenToId.find(name);
            if (it != tokenToId.end()) ids.push_back(it->second);
        };
        auto pushEnc = [&](const std::string& s) {
            auto v = encode(s);
            ids.insert(ids.end(), v.begin(), v.end());
        };
        if (isLlama3Chat) {
            pushSpecial("<|begin_of_text|>");
            for (const auto& m : msgs) {
                pushSpecial("<|start_header_id|>"); pushEnc(m.first); pushSpecial("<|end_header_id|>");
                pushEnc("\n\n"); pushEnc(m.second); pushSpecial("<|eot_id|>");
            }
            pushSpecial("<|start_header_id|>"); pushEnc("assistant"); pushSpecial("<|end_header_id|>");
            pushEnc("\n\n");
        } else {
            for (const auto& m : msgs) {
                pushSpecial("<|im_start|>"); pushEnc(m.first); pushEnc("\n");
                pushEnc(m.second); pushSpecial("<|im_end|>"); pushEnc("\n");
            }
            pushSpecial("<|im_start|>"); pushEnc("assistant"); pushEnc("\n");
        }
        return ids;
    }
};

// ----------------------------------------------------------------------------
// 4. CUDA Runtime
// ----------------------------------------------------------------------------
struct LayerDev {
    TensorDesc *attnNorm, *wq, *wk, *wv, *wo;
    TensorDesc *bq, *bk, *bv, *qNorm, *kNorm;
    TensorDesc *ffnNorm, *wGate, *wUp, *wDown;
};

struct CudaGGUFEngine {
    GGUFModel gguf;
    int maxSeqLen = 8192;
    TensorDesc *tokEmbd = nullptr, *outNorm = nullptr, *outWeight = nullptr, *ropeFreqs = nullptr;
    std::vector<LayerDev> layers;

    float *dX = nullptr, *dXN = nullptr, *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    float *dAttn = nullptr, *dProj = nullptr, *dGate = nullptr, *dUp = nullptr, *dLogits = nullptr;
    __half *dKCache = nullptr, *dVCache = nullptr;
    std::vector<float> hLogits;
    std::vector<uint32_t> cachedTokens;

    TensorDesc* uploadOpt(const std::string& name) {
        auto it = gguf.tensors.find(name);
        if (it == gguf.tensors.end()) return nullptr;
        TensorDesc& td = it->second;
        if (!td.devPtr && td.byteSize > 0) {
            CUDA_CHECK(cudaMalloc(&td.devPtr, td.byteSize));
            CUDA_CHECK(cudaMemcpy(td.devPtr, gguf.mapped + td.absOffset, td.byteSize, cudaMemcpyHostToDevice));
        }
        return &td;
    }

    TensorDesc* uploadReq(const std::string& name) {
        TensorDesc* t = uploadOpt(name);
        if (!t) { fprintf(stderr, "[gguf-cuda] missing tensor %s\n", name.c_str()); std::exit(1); }
        return t;
    }

    void init(const std::string& path, int maxSeq) {
        maxSeqLen = maxSeq;
        gguf.load(path);
        tokEmbd = uploadReq("token_embd.weight");
        outNorm = uploadReq("output_norm.weight");
        outWeight = uploadOpt("output.weight");
        if (!outWeight) outWeight = tokEmbd;
        ropeFreqs = uploadOpt("rope_freqs.weight");

        layers.resize(gguf.cfg.nLayers);
        for (int i = 0; i < gguf.cfg.nLayers; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";
            layers[i] = LayerDev{
                uploadReq(p + "attn_norm.weight"),
                uploadReq(p + "attn_q.weight"),
                uploadReq(p + "attn_k.weight"),
                uploadReq(p + "attn_v.weight"),
                uploadReq(p + "attn_output.weight"),
                uploadOpt(p + "attn_q.bias"),
                uploadOpt(p + "attn_k.bias"),
                uploadOpt(p + "attn_v.bias"),
                uploadOpt(p + "attn_q_norm.weight"),
                uploadOpt(p + "attn_k_norm.weight"),
                uploadReq(p + "ffn_norm.weight"),
                uploadReq(p + "ffn_gate.weight"),
                uploadReq(p + "ffn_up.weight"),
                uploadReq(p + "ffn_down.weight"),
            };
        }

        const auto& c = gguf.cfg;
        auto allocF = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        allocF(&dX, c.dim); allocF(&dXN, c.dim);
        allocF(&dQ, c.qDim); allocF(&dK, c.kvDim); allocF(&dV, c.kvDim);
        allocF(&dAttn, c.qDim); allocF(&dProj, c.dim);
        allocF(&dGate, c.ffDim); allocF(&dUp, c.ffDim);
        allocF(&dLogits, c.vocabSize);
        hLogits.resize(c.vocabSize);

        size_t kvBytes = (size_t)c.nLayers * maxSeqLen * c.kvDim * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&dKCache, kvBytes));
        CUDA_CHECK(cudaMalloc(&dVCache, kvBytes));
    }

    void dispatchMatvec(const TensorDesc* w, const float* x, float* y, int rows, int cols) {
        dim3 grid((rows + 3) / 4);
        dim3 block(128);
        switch (w->ggmlType) {
            case 0:  matvec_f32_k<<<grid, block>>>((const float*)w->devPtr, x, y, rows, cols); break;
            case 1:  matvec_f16_k<<<grid, block>>>((const __half*)w->devPtr, x, y, rows, cols); break;
            case 2:  matvec_q4_0_k<<<grid, block>>>((const uint8_t*)w->devPtr, x, y, rows, cols); break;
            case 8:  matvec_q8_0_k<<<grid, block>>>((const uint8_t*)w->devPtr, x, y, rows, cols); break;
            case 12: matvec_q4_k_k<<<grid, block>>>((const uint8_t*)w->devPtr, x, y, rows, cols); break;
            case 14: matvec_q6_k_k<<<grid, block>>>((const uint8_t*)w->devPtr, x, y, rows, cols); break;
            default: fprintf(stderr, "[gguf-cuda] unsupported ggmlType %u\n", w->ggmlType); std::exit(1);
        }
    }

    void forwardToken(uint32_t tokenId, int pos, bool computeLogits) {
        const auto& c = gguf.cfg;
        dim3 b256(256);
        int gDim = (c.dim + 255) / 256;
        switch (tokEmbd->ggmlType) {
            case 0:  embed_f32_k<<<gDim, b256>>>((const float*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            case 1:  embed_f16_k<<<gDim, b256>>>((const __half*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            case 2:  embed_q4_0_k<<<gDim, b256>>>((const uint8_t*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            case 8:  embed_q8_0_k<<<gDim, b256>>>((const uint8_t*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            case 12: embed_q4_k_k<<<gDim, b256>>>((const uint8_t*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            case 14: embed_q6_k_k<<<gDim, b256>>>((const uint8_t*)tokEmbd->devPtr, dX, tokenId, c.dim); break;
            default: fprintf(stderr, "[gguf-cuda] unsupported embed type %u\n", tokEmbd->ggmlType); std::exit(1);
        }

        const float* rf = ropeFreqs ? (const float*)ropeFreqs->devPtr : nullptr;
        uint32_t hasRF = rf ? 1u : 0u;
        uint32_t neox = c.neoxRope ? 1u : 0u;
        float attnScale = 1.0f / sqrtf((float)c.headDim);

        for (int l = 0; l < c.nLayers; ++l) {
            const auto& lw = layers[l];
            rmsnorm_f32_k<<<1, 256>>>(dX, (const float*)lw.attnNorm->devPtr, dXN, c.dim, c.rmsEps);
            dispatchMatvec(lw.wq, dXN, dQ, c.qDim, c.dim);
            dispatchMatvec(lw.wk, dXN, dK, c.kvDim, c.dim);
            dispatchMatvec(lw.wv, dXN, dV, c.kvDim, c.dim);

            if (lw.bq) add_bias_f32_k<<<(c.qDim + 255) / 256, 256>>>(dQ, (const float*)lw.bq->devPtr, c.qDim);
            if (lw.bk) add_bias_f32_k<<<(c.kvDim + 255) / 256, 256>>>(dK, (const float*)lw.bk->devPtr, c.kvDim);
            if (lw.bv) add_bias_f32_k<<<(c.kvDim + 255) / 256, 256>>>(dV, (const float*)lw.bv->devPtr, c.kvDim);

            if (lw.qNorm) head_rmsnorm_f32_k<<<c.nHead, std::min(128, c.headDim)>>>(dQ, (const float*)lw.qNorm->devPtr, c.headDim, c.rmsEps);
            if (lw.kNorm) head_rmsnorm_f32_k<<<c.nHeadKV, std::min(128, c.headDim)>>>(dK, (const float*)lw.kNorm->devPtr, c.headDim, c.rmsEps);

            rope_f32_k<<<(c.nHead * (c.headDim / 2) + 255) / 256, 256>>>(dQ, rf, c.nHead, c.headDim, pos, c.freqBase, neox, hasRF);
            rope_f32_k<<<(c.nHeadKV * (c.headDim / 2) + 255) / 256, 256>>>(dK, rf, c.nHeadKV, c.headDim, pos, c.freqBase, neox, hasRF);

            kv_store_f16_k<<<(c.kvDim + 255) / 256, 256>>>(dK, dV, dKCache, dVCache, c.kvDim, pos, maxSeqLen, l);
            gqa_attention_f16_k<<<c.nHead, 128>>>(dQ, dKCache, dVCache, dAttn, c.nHead, c.nHeadKV, c.headDim, pos, maxSeqLen, l, attnScale);

            dispatchMatvec(lw.wo, dAttn, dProj, c.dim, c.qDim);
            add_residual_f32_k<<<gDim, 256>>>(dX, dProj, c.dim);

            rmsnorm_f32_k<<<1, 256>>>(dX, (const float*)lw.ffnNorm->devPtr, dXN, c.dim, c.rmsEps);
            dispatchMatvec(lw.wGate, dXN, dGate, c.ffDim, c.dim);
            dispatchMatvec(lw.wUp, dXN, dUp, c.ffDim, c.dim);
            swiglu_f32_k<<<(c.ffDim + 255) / 256, 256>>>(dGate, dUp, c.ffDim);
            dispatchMatvec(lw.wDown, dGate, dProj, c.dim, c.ffDim);
            add_residual_f32_k<<<gDim, 256>>>(dX, dProj, c.dim);
        }

        if (computeLogits) {
            rmsnorm_f32_k<<<1, 256>>>(dX, (const float*)outNorm->devPtr, dXN, c.dim, c.rmsEps);
            dispatchMatvec(outWeight, dXN, dLogits, c.vocabSize, c.dim);
            CUDA_CHECK(cudaMemcpy(hLogits.data(), dLogits, c.vocabSize * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    uint32_t sampleNext(float temp, uint64_t& rng) const {
        int n = gguf.cfg.vocabSize;
        if (temp <= 1e-4f) {
            return (uint32_t)(std::max_element(hLogits.begin(), hLogits.end()) - hLogits.begin());
        }
        std::vector<std::pair<float, int>> top;
        top.reserve(40);
        for (int i = 0; i < n; ++i) {
            if ((int)top.size() < 40) {
                top.push_back({hLogits[i], i});
            } else {
                auto it = std::min_element(top.begin(), top.end());
                if (hLogits[i] > it->first) *it = {hLogits[i], i};
            }
        }
        float maxV = -INFINITY;
        for (auto& p : top) maxV = std::max(maxV, p.first);
        float sum = 0.0f;
        for (auto& p : top) { p.first = expf((p.first - maxV) / temp); sum += p.first; }
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        float r = float((rng >> 33) & 0x7FFFFFFFu) / float(0x80000000ULL) * sum;
        float acc = 0.0f;
        for (auto& p : top) { acc += p.first; if (acc >= r) return (uint32_t)p.second; }
        return (uint32_t)top[0].second;
    }

    template <typename Fn>
    std::pair<int, int> generate(const std::vector<uint32_t>& prompt, int maxTok, float temp, Fn&& onPiece) {
        int nPrompt = std::min((int)prompt.size(), maxSeqLen - 1);
        int prefix = 0;
        while (prefix < std::min((int)cachedTokens.size(), nPrompt - 1) && cachedTokens[prefix] == prompt[prefix]) {
            prefix++;
        }
        cachedTokens.resize(prefix);
        for (int i = prefix; i < nPrompt; ++i) {
            forwardToken(prompt[i], i, i == nPrompt - 1);
            cachedTokens.push_back(prompt[i]);
        }
        uint64_t rng = 42;
        int curPos = nPrompt, gen = 0;
        while (gen < maxTok && curPos < maxSeqLen) {
            uint32_t tok = sampleNext(temp, rng);
            if (gguf.eosIds.count(tok)) break;
            gen++;
            std::string piece = gguf.decodeToken(tok);
            if (!piece.empty() && !onPiece(piece)) break;
            if (gen < maxTok && curPos < maxSeqLen) {
                forwardToken(tok, curPos, true);
                cachedTokens.push_back(tok);
                curPos++;
            }
        }
        return {nPrompt, gen};
    }
};

// ----------------------------------------------------------------------------
// 5. Minimal Loopback OpenAI HTTP/SSE Server (for `bared`)
// ----------------------------------------------------------------------------
static std::string jsonEscape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c < 0x20) { char u[8]; snprintf(u, sizeof(u), "\\u%04x", c); out += u; }
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

static bool sendAll(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

// Just enough JSON to read a chat request. Keys can come in any order: `bared` sends them sorted, so
// "content" arrives before "role".
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    const Json* get(const char* key) const {
        for (auto& f : fields) if (f.first == key) return &f.second;
        return nullptr;
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }
    bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { i++; return true; } return false; }
    bool word(const char* w) { size_t n = strlen(w); if (s.compare(i, n, w) != 0) return false; i += n; return true; }

    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return false;
        }
        return true;
    }

    bool string(std::string& out) {
        if (!eat('"')) return false;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (i >= s.size()) return false;
            c = s[i++];
            switch (c) {
                case '"': case '\\': case '/': out.push_back(c); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp, lo;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        if (!word("\\u") || !hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                    else {
                        if (cp < 0x10000) out.push_back((char)(0xE0 | (cp >> 12)));
                        else { out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); }
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool value(Json& v, int depth = 0) {
        if (depth > 64) return false;
        ws();
        if (i >= s.size()) return false;
        if (s[i] == '"') { v.type = Json::String; return string(v.str); }
        if (s[i] == '{') {
            v.type = Json::Object; i++;
            if (eat('}')) return true;
            do {
                std::pair<std::string, Json> f;
                ws();
                if (!string(f.first) || !eat(':') || !value(f.second, depth + 1)) return false;
                v.fields.push_back(std::move(f));
            } while (eat(','));
            return eat('}');
        }
        if (s[i] == '[') {
            v.type = Json::Array; i++;
            if (eat(']')) return true;
            do {
                v.items.emplace_back();
                if (!value(v.items.back(), depth + 1)) return false;
            } while (eat(','));
            return eat(']');
        }
        if (word("true")) { v.type = Json::Bool; v.boolean = true; return true; }
        if (word("false")) { v.type = Json::Bool; return true; }
        if (word("null")) return true;
        char* end = nullptr;
        v.number = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        v.type = Json::Number;
        i = (size_t)(end - s.c_str());
        return true;
    }

    bool parse(Json& v) { if (!value(v)) return false; ws(); return i == s.size(); }
};

// `content` is a string, or a list of parts such as {"type":"text","text":"..."}.
static std::vector<std::pair<std::string, std::string>> chatMessages(const Json& req) {
    std::vector<std::pair<std::string, std::string>> msgs;
    const Json* list = req.get("messages");
    if (!list) return msgs;
    for (auto& m : list->items) {
        const Json* role = m.get("role");
        const Json* content = m.get("content");
        if (!role || role->type != Json::String) continue;
        std::string text;
        if (content && content->type == Json::String) text = content->str;
        else if (content) for (auto& part : content->items) if (const Json* t = part.get("text")) text += t->str;
        msgs.push_back({role->str, text});
    }
    return msgs;
}

// Length of the longest prefix of `s` that doesn't end partway through a UTF-8 character.
static size_t completeUtf8(const std::string& s) {
    size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;
        size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

static void runServer(CudaGGUFEngine& engine, const std::string& host, uint16_t port, const std::string& modelId) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = (host == "0.0.0.0") ? htonl(INADDR_ANY) : inet_addr(host.c_str());
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 16) != 0) {
        fprintf(stderr, "[gguf-cuda] bind/listen failed on %s:%u\n", host.c_str(), port);
        std::exit(1);
    }
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "[gguf-cuda] listening on http://%s:%u (arch=%s, model=%s)\n",
            host.c_str(), port, engine.gguf.cfg.arch.c_str(), modelId.c_str());

    while (true) {
        int client = accept(srv, nullptr, nullptr);
        if (client < 0) continue;
        std::string req;
        char buf[8192];
        size_t hdrEnd = std::string::npos, contentLen = 0;
        while (true) {
            ssize_t n = recv(client, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (hdrEnd == std::string::npos) {
                size_t p = req.find("\r\n\r\n");
                if (p != std::string::npos) {
                    hdrEnd = p + 4;
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < p) contentLen = std::strtoull(req.c_str() + cl + 15, nullptr, 10);
                }
            }
            if (hdrEnd != std::string::npos && req.size() >= hdrEnd + contentLen) break;
        }
        std::string firstLine = req.substr(0, req.find("\r\n"));
        std::string body = (hdrEnd != std::string::npos) ? req.substr(hdrEnd, contentLen) : "";

        if (firstLine.find(" /health ") != std::string::npos || firstLine.find(" /v1/health ") != std::string::npos) {
            std::string b = "{\"status\":\"ok\",\"arch\":" + jsonEscape(engine.gguf.cfg.arch) + "}";
            sendAll(client, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
        } else if (firstLine.find(" /v1/models ") != std::string::npos) {
            std::string b = "{\"object\":\"list\",\"data\":[{\"id\":" + jsonEscape(modelId) + ",\"object\":\"model\",\"owned_by\":\"runbare\"}]}";
            sendAll(client, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
        } else if (firstLine.find(" /v1/chat/completions ") != std::string::npos) {
            Json req;
            std::vector<std::pair<std::string, std::string>> msgs;
            if (JsonParser{body}.parse(req)) msgs = chatMessages(req);
            if (msgs.empty()) {
                std::string b = "{\"error\":{\"message\":\"request needs valid JSON with at least one message\",\"type\":\"invalid_request_error\"}}";
                sendAll(client, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
                close(client);
                continue;
            }
            const Json* js = req.get("stream");
            const Json* jm = req.get("max_tokens");
            if (!jm || jm->type != Json::Number) jm = req.get("max_completion_tokens");
            const Json* jt = req.get("temperature");
            bool stream = js && js->boolean;
            int maxTok = jm && jm->type == Json::Number ? (int)std::min(std::max(jm->number, 1.0), 1e9) : 512;
            float temp = jt ? (float)jt->number : 0.0f;
            auto promptIds = engine.gguf.formatChat(msgs);

            if (stream) {
                sendAll(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
                std::string pending; // a character can span tokens; hold it until it's whole
                auto stats = engine.generate(promptIds, maxTok, temp, [&](const std::string& token) {
                    pending += token;
                    size_t n = completeUtf8(pending);
                    if (n == 0) return true;
                    std::string piece = pending.substr(0, n);
                    pending.erase(0, n);
                    std::string chunk = "data: {\"id\":\"chatcmpl-cuda\",\"object\":\"chat.completion.chunk\",\"model\":" + jsonEscape(modelId) + ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + jsonEscape(piece) + "},\"finish_reason\":null}]}\n\n";
                    return sendAll(client, chunk);
                });
                std::string done = "data: {\"id\":\"chatcmpl-cuda\",\"object\":\"chat.completion.chunk\",\"model\":" + jsonEscape(modelId) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.first) + ",\"completion_tokens\":" + std::to_string(stats.second) + ",\"total_tokens\":" + std::to_string(stats.first + stats.second) + "}}\n\ndata: [DONE]\n\n";
                sendAll(client, done);
            } else {
                std::string full;
                auto stats = engine.generate(promptIds, maxTok, temp, [&](const std::string& piece) { full += piece; return true; });
                std::string b = "{\"id\":\"chatcmpl-cuda\",\"object\":\"chat.completion\",\"model\":" + jsonEscape(modelId) + ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + jsonEscape(full) + "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.first) + ",\"completion_tokens\":" + std::to_string(stats.second) + ",\"total_tokens\":" + std::to_string(stats.first + stats.second) + "}}";
                sendAll(client, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) + "\r\nConnection: close\r\n\r\n" + b);
            }
        } else {
            sendAll(client, "HTTP/1.1 404 Not Found\r\nContent-Length: 21\r\nConnection: close\r\n\r\n{\"error\":\"not found\"}");
        }
        close(client);
    }
}

int main(int argc, char** argv) {
    std::string modelPath, modelId = "gguf-local", host = "127.0.0.1", prompt;
    uint16_t port = 0;
    int maxSeq = 8192, maxTok = 128;
    float temp = 0.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) modelPath = argv[++i];
        else if (a == "--model-id" && i + 1 < argc) modelId = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if ((a == "--port" || a == "--serve") && i + 1 < argc) port = (uint16_t)std::atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) maxSeq = std::max(512, std::min(32768, std::atoi(argv[++i])));
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) maxTok = std::max(1, std::atoi(argv[++i]));
        else if ((a == "-t" || a == "--temp") && i + 1 < argc) temp = (float)std::atof(argv[++i]);
    }
    if (modelPath.empty()) {
        fprintf(stderr, "usage: bare-shim-gguf --model <path.gguf> [--port <p>] [--model-id <id>] [--ctx <n>] [--prompt <text>]\n");
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    CudaGGUFEngine engine;
    engine.init(modelPath, maxSeq);
    double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[gguf-cuda] loaded %s (arch=%s, layers=%d, dim=%d, heads=%d/%d, vocab=%d) in %.1f ms\n",
            modelPath.c_str(), engine.gguf.cfg.arch.c_str(), engine.gguf.cfg.nLayers,
            engine.gguf.cfg.dim, engine.gguf.cfg.nHead, engine.gguf.cfg.nHeadKV,
            engine.gguf.cfg.vocabSize, loadMs);

    if (port > 0) {
        runServer(engine, host, port, modelId);
    } else {
        if (prompt.empty()) prompt = "Explain what CUDA is in two concise sentences.";
        auto ids = engine.gguf.formatChat({{"user", prompt}});
        auto tGen = std::chrono::steady_clock::now();
        auto stats = engine.generate(ids, maxTok, temp, [](const std::string& piece) {
            fputs(piece.c_str(), stdout);
            fflush(stdout);
            return true;
        });
        fputs("\n", stdout);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tGen).count();
        fprintf(stderr, "[gguf-cuda] prompt=%d tok, gen=%d tok (%.1f tok/s total)\n",
                stats.first, stats.second, dt > 0 ? stats.second / dt : 0.0);
    }
    return 0;
}
