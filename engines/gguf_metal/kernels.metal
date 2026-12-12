#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Direct-from-mmap GGUF quantized GEMV & Transformer kernels (Apple Silicon)
// Supports: F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), Q4_K (12), Q6_K (14)
// Architectures: llama (Llama 3/3.1/3.2, Mistral), qwen2 (Qwen 2.5), qwen3
// ============================================================================

// --- Q4_0 block: 2B f16 scale + 16B (32 x 4-bit) = 18 bytes / 32 elems ---
struct block_q4_0 {
    half d;
    uchar qs[16];
};

// --- Q8_0 block: 2B f16 scale + 32B int8 = 34 bytes / 32 elems ---
struct block_q8_0 {
    half d;
    char qs[32];
};

// --- Q4_K block: 2B d + 2B dmin + 12B scales + 128B qs = 144 bytes / 256 elems ---
struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

// --- Q6_K block: 128B ql + 64B qh + 16B scales + 2B d = 210 bytes / 256 elems ---
struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

static inline void get_scale_min_k4(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// ----------------------------------------------------------------------------
// 1. Embedding lookup (single token -> float[dim])
// ----------------------------------------------------------------------------
kernel void embed_f32(
    device const float* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    out[gid] = W[uint64_t(tokenId) * dim + gid];
}

kernel void embed_f16(
    device const half* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    out[gid] = float(W[uint64_t(tokenId) * dim + gid]);
}

kernel void embed_q4_0(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    uint nb = dim / 32;
    uint b = gid / 32;
    uint i = gid % 32;
    device const block_q4_0* blk = (device const block_q4_0*)(W + (uint64_t(tokenId) * nb + b) * 18);
    uchar byte = blk->qs[i & 15];
    int q = (i < 16) ? int(byte & 0xF) : int(byte >> 4);
    out[gid] = float(blk->d) * float(q - 8);
}

kernel void embed_q8_0(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    uint nb = dim / 32;
    uint b = gid / 32;
    uint i = gid % 32;
    device const block_q8_0* blk = (device const block_q8_0*)(W + (uint64_t(tokenId) * nb + b) * 34);
    out[gid] = float(blk->d) * float(blk->qs[i]);
}

kernel void embed_q4_k(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    uint nb = dim / 256;
    uint b = gid / 256;
    uint idx = gid % 256;
    device const block_q4_K* blk = (device const block_q4_K*)(W + (uint64_t(tokenId) * nb + b) * 144);
    uint chunk = idx / 64;
    uint sub = idx % 64;
    uint is = chunk * 2 + (sub >= 32 ? 1 : 0);
    uchar sc, mn;
    get_scale_min_k4(int(is), blk->scales, sc, mn);
    float d = float(blk->d) * float(sc);
    float m = float(blk->dmin) * float(mn);
    uchar qbyte = blk->qs[chunk * 32 + (sub & 31)];
    float q = float(sub < 32 ? (qbyte & 0xF) : (qbyte >> 4));
    out[gid] = d * q - m;
}

kernel void embed_q6_k(
    device const uchar* W [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& tokenId [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    uint nb = dim / 256;
    uint b = gid / 256;
    uint idx = gid % 256;
    device const block_q6_K* blk = (device const block_q6_K*)(W + (uint64_t(tokenId) * nb + b) * 210);
    uint half_idx = idx / 128;      // 0 or 1
    uint r = idx % 128;             // 0..127
    uint qgroup = r / 32;           // 0..3
    uint l = r % 32;                // 0..31
    uint ql_base = half_idx * 64;
    uint qh_base = half_idx * 32;
    uint sc_base = half_idx * 8;
    uint is = l / 16;
    uchar ql_b = blk->ql[ql_base + ((qgroup & 1) * 32) + l];
    uchar low4 = (qgroup < 2) ? (ql_b & 0xF) : (ql_b >> 4);
    uchar high2 = (blk->qh[qh_base + l] >> (qgroup * 2)) & 0x3;
    int q = int(low4 | (high2 << 4)) - 32;
    float sc = float(blk->scales[sc_base + qgroup * 2 + is]);
    out[gid] = float(blk->d) * sc * float(q);
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (full vector + per-head QK-Norm)
// ----------------------------------------------------------------------------
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tg_size) {
        float v = x[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sdata[0] / float(dim) + eps);
    for (uint i = tid; i < dim; i += tg_size) {
        out[i] = x[i] * inv * w[i];
    }
}

kernel void head_rmsnorm_f32(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant uint& headDim [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float sdata[128];
    device float* h = x + headIdx * headDim;
    float sum = 0.0f;
    for (uint i = tid; i < headDim; i += tg_size) {
        float v = h[i];
        sum += v * v;
    }
    sdata[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sdata[0] / float(headDim) + eps);
    for (uint i = tid; i < headDim; i += tg_size) {
        h[i] = h[i] * inv * w[i];
    }
}

// ----------------------------------------------------------------------------
// 3. Add bias, RoPE, SwiGLU, Residual add
// ----------------------------------------------------------------------------
kernel void add_bias_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) x[gid] += bias[gid];
}

struct RopeParams {
    uint nHead;
    uint headDim;
    uint pos;
    float freqBase;
    uint neox;         // 1 = split-half (qwen2/qwen3), 0 = interleaved (llama)
    uint hasFreqScale; // 1 = divide freq by ropeFreqs[pair] (llama 3.2)
};

kernel void rope_f32(
    device float* x [[buffer(0)]],
    device const float* ropeFreqs [[buffer(1)]],
    constant RopeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint halfDim = p.headDim / 2;
    uint totalPairs = p.nHead * halfDim;
    if (gid >= totalPairs) return;
    uint head = gid / halfDim;
    uint pair = gid % halfDim;

    float freq = pow(p.freqBase, -float(2 * pair) / float(p.headDim));
    if (p.hasFreqScale != 0) {
        freq /= ropeFreqs[pair];
    }
    float angle = float(p.pos) * freq;
    float c = cos(angle);
    float s = sin(angle);

    device float* h = x + head * p.headDim;
    uint i0 = (p.neox != 0) ? pair : (2 * pair);
    uint i1 = (p.neox != 0) ? (pair + halfDim) : (2 * pair + 1);
    float v0 = h[i0];
    float v1 = h[i1];
    h[i0] = v0 * c - v1 * s;
    h[i1] = v0 * s + v1 * c;
}

kernel void swiglu_f32(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = gate[gid];
    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void add_residual_f32(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) x[gid] += y[gid];
}

// ----------------------------------------------------------------------------
// 4. Quantized Matrix-Vector Multiply (1 simdgroup = 32 lanes per output row)
//    Dispatch: threadgroups = ceil(rows / 4), threadsPerThreadgroup = 128 (4 simdgroups)
// ----------------------------------------------------------------------------
kernel void matvec_f32(
    device const float* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    device const float* wrow = W + uint64_t(row) * cols;
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32) {
        acc += wrow[c] * x[c];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void matvec_f16(
    device const half* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    device const half* wrow = W + uint64_t(row) * cols;
    float acc = 0.0f;
    for (uint c = lane; c < cols; c += 32) {
        acc += float(wrow[c]) * x[c];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void matvec_q4_0(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    uint nb = cols / 32;
    device const uchar* rbase = W + uint64_t(row) * nb * 18;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const block_q4_0* blk = (device const block_q4_0*)(rbase + b * 18);
        float d = float(blk->d);
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            uchar byte = blk->qs[i];
            s += float(int(byte & 0xF) - 8) * xb[i];
            s += float(int(byte >> 4)  - 8) * xb[i + 16];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void matvec_q8_0(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    uint nb = cols / 32;
    device const uchar* rbase = W + uint64_t(row) * nb * 34;
    float acc = 0.0f;
    for (uint b = lane; b < nb; b += 32) {
        device const block_q8_0* blk = (device const block_q8_0*)(rbase + b * 34);
        float d = float(blk->d);
        device const float* xb = x + b * 32;
        float s = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            s += float(blk->qs[i]) * xb[i];
        }
        acc += d * s;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void matvec_q4_k(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    uint nb = cols / 256;
    device const uchar* rbase = W + uint64_t(row) * nb * 144;
    float acc = 0.0f;

    // 32 lanes split across blocks: each lane processes 8 elements of each 256-elem superblock
    uint chunk = lane / 8;        // 0..3 (which 64-elem chunk)
    uint sub_lane = lane % 8;     // 0..7 (each handles 4 low + 4 high elements)
    uint elem_base = sub_lane * 4;

    for (uint b = 0; b < nb; ++b) {
        device const block_q4_K* blk = (device const block_q4_K*)(rbase + b * 144);
        uchar sc0, mn0, sc1, mn1;
        get_scale_min_k4(int(chunk * 2),     blk->scales, sc0, mn0);
        get_scale_min_k4(int(chunk * 2 + 1), blk->scales, sc1, mn1);
        float d0 = float(blk->d) * float(sc0);
        float m0 = float(blk->dmin) * float(mn0);
        float d1 = float(blk->d) * float(sc1);
        float m1 = float(blk->dmin) * float(mn1);

        device const uchar* qs = blk->qs + chunk * 32 + elem_base;
        device const float* x0 = x + b * 256 + chunk * 64 + elem_base;
        device const float* x1 = x0 + 32;

        float sum0 = 0.0f, sum1 = 0.0f;
        float xsum0 = 0.0f, xsum1 = 0.0f;
        for (uint k = 0; k < 4; ++k) {
            uchar qb = qs[k];
            float xv0 = x0[k];
            float xv1 = x1[k];
            sum0  += float(qb & 0xF) * xv0;
            xsum0 += xv0;
            sum1  += float(qb >> 4)  * xv1;
            xsum1 += xv1;
        }
        acc += d0 * sum0 - m0 * xsum0 + d1 * sum1 - m1 * xsum1;
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

kernel void matvec_q6_k(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4 + sg_id;
    if (row >= rows) return;
    uint nb = cols / 256;
    device const uchar* rbase = W + uint64_t(row) * nb * 210;
    float acc = 0.0f;

    // 32 lanes: each lane covers l = lane across both 128-elem halves (8 elements per superblock)
    uint l = lane;
    uint is = l / 16;

    for (uint b = 0; b < nb; ++b) {
        device const block_q6_K* blk = (device const block_q6_K*)(rbase + b * 210);
        float d = float(blk->d);
        for (uint h = 0; h < 2; ++h) {
            device const uchar* ql = blk->ql + h * 64;
            device const uchar* qh = blk->qh + h * 32;
            device const char*  sc = blk->scales + h * 8;
            device const float* xh = x + b * 256 + h * 128;

            uchar qh_b = qh[l];
            uchar ql0 = ql[l];
            uchar ql1 = ql[l + 32];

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
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// ----------------------------------------------------------------------------
// 5. KV Cache Write + Grouped-Query Attention (FP16 KV cache, FP32 accumulate)
// ----------------------------------------------------------------------------
struct AttnParams {
    uint nHead;
    uint nHeadKV;
    uint headDim;
    uint pos;       // current token position (0-based; attends to 0..=pos)
    uint maxSeq;
    uint layerIdx;
    float scale;
};

kernel void kv_store_f16(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device half* kCache [[buffer(2)]],
    device half* vCache [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint kvDim = p.nHeadKV * p.headDim;
    if (gid >= kvDim) return;
    uint64_t dst = (uint64_t(p.layerIdx) * p.maxSeq + p.pos) * kvDim + gid;
    kCache[dst] = half(k[gid]);
    vCache[dst] = half(v[gid]);
}

// 1 threadgroup (128 threads = 4 simdgroups) per query head
kernel void gqa_attention_f16(
    device const float* q [[buffer(0)]],
    device const half* kCache [[buffer(1)]],
    device const half* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (headIdx >= p.nHead) return;
    uint kvHead = (headIdx * p.nHeadKV) / p.nHead;
    uint kvDim = p.nHeadKV * p.headDim;
    uint seqLen = p.pos + 1;
    device const float* qh = q + headIdx * p.headDim;
    device const half* kLayer = kCache + uint64_t(p.layerIdx) * p.maxSeq * kvDim;
    device const half* vLayer = vCache + uint64_t(p.layerIdx) * p.maxSeq * kvDim;

    // Online softmax over positions 0..seqLen using 1 thread per headDim element when headDim <= 128
    // Parallelize across positions for max/sum, then accumulate V
    threadgroup float sharedMax[128];
    threadgroup float sharedSum[128];
    threadgroup float qLocal[128];

    if (tid < p.headDim) {
        qLocal[tid] = qh[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: find max score across positions (strided by tid)
    float localMax = -INFINITY;
    for (uint t = tid; t < seqLen; t += tg_size) {
        device const half* kt = kLayer + uint64_t(t) * kvDim + kvHead * p.headDim;
        float dot = 0.0f;
        for (uint d = 0; d < p.headDim; ++d) {
            dot += qLocal[d] * float(kt[d]);
        }
        localMax = max(localMax, dot * p.scale);
    }
    sharedMax[tid] = localMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sharedMax[tid] = max(sharedMax[tid], sharedMax[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maxScore = sharedMax[0];

    // Pass 2: sum of exp(score - maxScore)
    float localSum = 0.0f;
    for (uint t = tid; t < seqLen; t += tg_size) {
        device const half* kt = kLayer + uint64_t(t) * kvDim + kvHead * p.headDim;
        float dot = 0.0f;
        for (uint d = 0; d < p.headDim; ++d) {
            dot += qLocal[d] * float(kt[d]);
        }
        localSum += exp(dot * p.scale - maxScore);
    }
    sharedSum[tid] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sharedSum[tid] += sharedSum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float invSum = 1.0f / sharedSum[0];

    // Pass 3: weighted sum of V (each thread tid < headDim owns one output dimension!)
    // Cache scores in batches of 128 positions in threadgroup memory
    threadgroup float scores[128];
    float acc = 0.0f;
    for (uint t0 = 0; t0 < seqLen; t0 += 128) {
        uint t = t0 + tid;
        if (t < seqLen) {
            device const half* kt = kLayer + uint64_t(t) * kvDim + kvHead * p.headDim;
            float dot = 0.0f;
            for (uint d = 0; d < p.headDim; ++d) {
                dot += qLocal[d] * float(kt[d]);
            }
            scores[tid] = exp(dot * p.scale - maxScore) * invSum;
        } else {
            scores[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.headDim) {
            uint chunkLen = min(128u, seqLen - t0);
            for (uint j = 0; j < chunkLen; ++j) {
                device const half* vt = vLayer + uint64_t(t0 + j) * kvDim + kvHead * p.headDim;
                acc += scores[j] * float(vt[tid]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < p.headDim) {
        out[headIdx * p.headDim + tid] = acc;
    }
}
