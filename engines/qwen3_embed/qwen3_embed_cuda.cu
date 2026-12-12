// engines/qwen3_embed/qwen3_embed_cuda.cu
// Bare-metal CUDA BF16 inference engine for Qwen3-Embedding (0.6B / 4B / 8B).
// Zero Python / PyTorch dependencies; links only against libcudart + libcublas.
// License: MIT OR Apache-2.0

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// 1. Minimal JSON Parser (for config.json & safetensors headers)
// ============================================================================
struct JVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    std::string sval;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != JOBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int as_int(int d = 0) const { return type == JNUM ? (int)ival : d; }
    int64_t as_i64(int64_t d = 0) const { return type == JNUM ? ival : d; }
    double as_f64(double d = 0.0) const { return type == JNUM ? nval : d; }
};

struct JsonParser {
    const char* p;
    const char* end;
    void skip() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    std::string parseStr() {
        if (p >= end || *p != '"') return "";
        ++p;
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                if (*p == 'n') s.push_back('\n');
                else if (*p == 't') s.push_back('\t');
                else if (*p == 'r') s.push_back('\r');
                else s.push_back(*p);
            } else {
                s.push_back(*p);
            }
            ++p;
        }
        if (p < end) ++p;
        return s;
    }
    JVal parse() {
        skip();
        JVal v;
        if (p >= end) return v;
        if (*p == '"') { v.type = JVal::JSTR; v.sval = parseStr(); return v; }
        if (*p == '{') {
            v.type = JVal::JOBJ; ++p; skip();
            while (p < end && *p != '}') {
                std::string k = parseStr();
                skip(); if (p < end && *p == ':') ++p;
                v.obj[k] = parse();
                skip(); if (p < end && *p == ',') { ++p; skip(); }
            }
            if (p < end) ++p;
            return v;
        }
        if (*p == '[') {
            v.type = JVal::JARR; ++p; skip();
            while (p < end && *p != ']') {
                v.arr.push_back(parse());
                skip(); if (p < end && *p == ',') { ++p; skip(); }
            }
            if (p < end) ++p;
            return v;
        }
        if (*p == 't') { v.type = JVal::JBOOL; v.bval = true; p += 4; return v; }
        if (*p == 'f') { v.type = JVal::JBOOL; v.bval = false; p += 5; return v; }
        if (*p == 'n') { v.type = JVal::JNULL; p += 4; return v; }
        char* ep = nullptr;
        v.type = JVal::JNUM;
        v.nval = strtod(p, &ep);
        v.ival = strtoll(p, nullptr, 10);
        p = ep;
        return v;
    }
};

static JVal parseJsonFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Failed to open JSON: %s\n", path.c_str()); exit(1); }
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    JsonParser jp{data.data(), data.data() + data.size()};
    return jp.parse();
}

// ============================================================================
// 2. Safetensors Loader (Single or Sharded BF16)
// ============================================================================
struct TensorSlice {
    std::string file;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct SafetensorsDir {
    std::unordered_map<std::string, TensorSlice> index;

    void addFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { fprintf(stderr, "Failed to open safetensors: %s\n", path.c_str()); exit(1); }
        uint64_t hdrLen = 0;
        f.read(reinterpret_cast<char*>(&hdrLen), 8);
        std::string hdr(hdrLen, '\0');
        f.read(hdr.data(), hdrLen);
        JsonParser jp{hdr.data(), hdr.data() + hdr.size()};
        JVal root = jp.parse();
        uint64_t dataBase = 8 + hdrLen;
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            const JVal& tv = kv.second;
            const JVal* offs = tv.get("data_offsets");
            const JVal* dt = tv.get("dtype");
            const JVal* sh = tv.get("shape");
            if (!offs || offs->arr.size() != 2) continue;
            TensorSlice ts;
            ts.file = path;
            ts.offset = dataBase + (uint64_t)offs->arr[0].as_i64();
            ts.nbytes = (uint64_t)(offs->arr[1].as_i64() - offs->arr[0].as_i64());
            ts.dtype = dt ? dt->sval : "BF16";
            if (sh) for (const auto& d : sh->arr) ts.shape.push_back(d.as_i64());
            index[kv.first] = std::move(ts);
        }
    }

    void loadDir(const std::string& dir) {
        std::string idxPath = dir + "/model.safetensors.index.json";
        std::ifstream idxCheck(idxPath);
        if (idxCheck.good()) {
            JVal idx = parseJsonFile(idxPath);
            const JVal* wm = idx.get("weight_map");
            std::vector<std::string> files;
            if (wm) {
                for (const auto& kv : wm->obj) {
                    if (std::find(files.begin(), files.end(), kv.second.sval) == files.end())
                        files.push_back(kv.second.sval);
                }
            }
            for (const auto& fn : files) addFile(dir + "/" + fn);
        } else {
            addFile(dir + "/model.safetensors");
        }
    }

    const TensorSlice* find(const std::string& name) const {
        auto it = index.find(name);
        if (it != index.end()) return &it->second;
        it = index.find("model." + name);
        if (it != index.end()) return &it->second;
        return nullptr;
    }

    void readToHost(const std::string& name, std::vector<uint8_t>& buf) const {
        const TensorSlice* ts = find(name);
        if (!ts) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        buf.resize(ts->nbytes);
        std::ifstream f(ts->file, std::ios::binary);
        f.seekg((std::streamoff)ts->offset);
        f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)ts->nbytes);
    }

    __nv_bfloat16* uploadBF16(const std::string& name) const {
        std::vector<uint8_t> buf;
        readToHost(name, buf);
        __nv_bfloat16* d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, buf.size()));
        CUDA_CHECK(cudaMemcpy(d_ptr, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        return d_ptr;
    }
};

// ============================================================================
// 3. CUDA Kernels (BF16 Tensor-Core Friendly)
// ============================================================================
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Gather embed_tokens[tok] -> outX [N, H]
__global__ void k_embed_gather_bf16(
    const uint32_t* __restrict__ tokIds,
    const __nv_bfloat16* __restrict__ wordEmb,
    __nv_bfloat16* __restrict__ outX,
    uint32_t H)
{
    uint32_t row = blockIdx.x;
    uint32_t tok = tokIds[row];
    const __nv_bfloat16* src = wordEmb + (size_t)tok * H;
    __nv_bfloat16* dst = outX + (size_t)row * H;
    uint32_t vecH = H >> 3; // 8 bf16 = 16 bytes (uint4)
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (uint32_t i = threadIdx.x; i < vecH; i += blockDim.x) d4[i] = s4[i];
}

// RMSNorm: out[row, :] = rmsnorm(in[row, :], w, eps)
__global__ void k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ inX,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ outX,
    uint32_t H, float eps)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    const __nv_bfloat16* x = inX + (size_t)row * H;
    __nv_bfloat16* y = outX + (size_t)row * H;

    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    if (lane == 0u) smem[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = warp_sum(lane < (blockDim.x >> 5) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        y[i] = __float2bfloat16(v);
    }
}

// Fused Residual Add + RMSNorm: X[row] += Y[row]; out[row] = rmsnorm(X[row], w, eps)
__global__ void k_res_rmsnorm_bf16(
    __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ outNorm,
    uint32_t H, float eps)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    __nv_bfloat16* xr = X + (size_t)row * H;
    const __nv_bfloat16* yr = Y + (size_t)row * H;
    __nv_bfloat16* outr = outNorm + (size_t)row * H;

    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) + __bfloat162float(yr[i]);
        xr[i] = __float2bfloat16(v);
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    if (lane == 0u) smem[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = warp_sum(lane < (blockDim.x >> 5) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        outr[i] = __float2bfloat16(v);
    }
}

// Fused Split QKV + QK-RMSNorm + NeoX RoPE -> [B, nHeads, S, D=128]
// Grid: (B * S, nQ + 2*nKV), Block: 32 (1 warp handles 1 head of D=128 -> 4 elems/lane)
__global__ void k_qknorm_rope_split_bf16(
    const __nv_bfloat16* __restrict__ qkv,   // [B*S, (nQ + 2*nKV) * 128]
    const __nv_bfloat16* __restrict__ qNorm, // [128]
    const __nv_bfloat16* __restrict__ kNorm, // [128]
    __nv_bfloat16* __restrict__ Q,           // [B, nQ, S, 128]
    __nv_bfloat16* __restrict__ K,           // [B, nKV, S, 128]
    __nv_bfloat16* __restrict__ V,           // [B, nKV, S, 128]
    uint32_t S, uint32_t nQ, uint32_t nKV, float eps, float ropeTheta)
{
    uint32_t tok = blockIdx.x;
    uint32_t b = tok / S;
    uint32_t s = tok % S;
    uint32_t hIdx = blockIdx.y;
    uint32_t lane = threadIdx.x; // 0..31
    uint32_t totalH = nQ + 2u * nKV;
    const __nv_bfloat16* src = qkv + ((size_t)tok * totalH + hIdx) * 128u;

    if (hIdx >= nQ + nKV) {
        // V: direct copy into [b, kv_h, s, 128]
        uint32_t kv = hIdx - (nQ + nKV);
        __nv_bfloat16* dst = V + (((size_t)b * nKV + kv) * S + s) * 128u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[lane + k * 32] = src[lane + k * 32];
        return;
    }

    const bool isQ = (hIdx < nQ);
    const __nv_bfloat16* nw = isQ ? qNorm : kNorm;
    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);

    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float inv = rsqrtf(warp_sum(ss) / 128.0f + eps);

    v0 = v0 * inv * __bfloat162float(nw[lane]);
    v1 = v1 * inv * __bfloat162float(nw[lane + 32]);
    v2 = v2 * inv * __bfloat162float(nw[lane + 64]);
    v3 = v3 * inv * __bfloat162float(nw[lane + 96]);

    // NeoX RoPE: pair (i, i + 64) for i in 0..63
    float freq0 = powf(ropeTheta, -(float)(2u * lane) / 128.0f);
    float ang0 = (float)s * freq0;
    float c0, s0; __sincosf(ang0, &s0, &c0);
    float freq1 = powf(ropeTheta, -(float)(2u * (lane + 32u)) / 128.0f);
    float ang1 = (float)s * freq1;
    float c1, s1; __sincosf(ang1, &s1, &c1);

    float o0 = v0 * c0 - v2 * s0;
    float o2 = v2 * c0 + v0 * s0;
    float o1 = v1 * c1 - v3 * s1;
    float o3 = v3 * c1 + v1 * s1;

    __nv_bfloat16* dst = isQ
        ? (Q + (((size_t)b * nQ + hIdx) * S + s) * 128u)
        : (K + (((size_t)b * nKV + (hIdx - nQ)) * S + s) * 128u);
    dst[lane]      = __float2bfloat16(o0);
    dst[lane + 32] = __float2bfloat16(o1);
    dst[lane + 64] = __float2bfloat16(o2);
    dst[lane + 96] = __float2bfloat16(o3);
}

// Causal FlashAttention-2 (WMMA BF16 Tensor Core, D=128, GQA, FP32 online softmax)
// Grid: (ceil(S / 64), nQ, B), Block: 128 (4 warps x 16 query rows = Br=64, Bc=32 KV tile)
__global__ void k_causal_flash_attn_bf16(
    const __nv_bfloat16* __restrict__ Q, // [B, nQ, S, 128]
    const __nv_bfloat16* __restrict__ K, // [B, nKV, S, 128]
    const __nv_bfloat16* __restrict__ V, // [B, nKV, S, 128]
    __nv_bfloat16* __restrict__ O,       // [B*S, nQ * 128]
    uint32_t S, uint32_t nQ, uint32_t nKV)
{
    using namespace nvcuda::wmma;
    constexpr uint32_t Br = 64;
    constexpr uint32_t Bc = 32;

    uint32_t b = blockIdx.z;
    uint32_t qh = blockIdx.y;
    uint32_t kvh = qh / (nQ / nKV);
    uint32_t wid = threadIdx.x >> 5;   // 0..3
    uint32_t lane = threadIdx.x & 31u; // 0..31
    uint32_t qBlockStart = blockIdx.x * Br;
    uint32_t qWarpStart = qBlockStart + wid * 16u;

    const __nv_bfloat16* qBase = Q + ((size_t)b * nQ + qh) * S * 128u;
    const __nv_bfloat16* kBase = K + ((size_t)b * nKV + kvh) * S * 128u;
    const __nv_bfloat16* vBase = V + ((size_t)b * nKV + kvh) * S * 128u;

    __shared__ __nv_bfloat16 sQ[Br * 128];     // 16 KB
    __shared__ __nv_bfloat16 sK[Bc * 128];     //  8 KB
    __shared__ __nv_bfloat16 sV[Bc * 128];     //  8 KB
    __shared__ float         sS[4][16 * Bc];   //  8 KB (also reused as 16x16 sTmp per warp)
    __shared__ __nv_bfloat16 sP[4][16 * Bc];   //  4 KB

    // Cooperative load of Br x 128 Q tile (64 * 128 / 8 = 1024 uint4 -> 8 uint4/thread)
    uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
    for (uint32_t idx = threadIdx.x; idx < (Br * 128u) / 8u; idx += 128u) {
        uint32_t r = idx >> 4;
        uint32_t c4 = idx & 15u;
        uint32_t gPos = qBlockStart + r;
        sQ4[idx] = (gPos < S)
            ? reinterpret_cast<const uint4*>(qBase + (size_t)gPos * 128u)[c4]
            : make_uint4(0, 0, 0, 0);
    }

    fragment<accumulator, 16, 16, 16, float> fragO[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) fill_fragment(fragO[d], 0.0f);

    float m_i[16], l_i[16], alpha_r[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { m_i[r] = -1e30f; l_i[r] = 0.0f; }

    const float scale = rsqrtf(128.0f);
    uint32_t maxQBlock = min(S, qBlockStart + Br);
    uint32_t numTiles = (maxQBlock + Bc - 1u) / Bc;
    __nv_bfloat16* sQ_warp = sQ + wid * 16u * 128u;
    float* sS_warp = sS[wid];
    __nv_bfloat16* sP_warp = sP[wid];

    for (uint32_t tile = 0; tile < numTiles; ++tile) {
        uint32_t kStart = tile * Bc;
        uint4* sK4 = reinterpret_cast<uint4*>(sK);
        uint4* sV4 = reinterpret_cast<uint4*>(sV);
        for (uint32_t idx = threadIdx.x; idx < (Bc * 128u) / 8u; idx += 128u) {
            uint32_t r = idx >> 4;
            uint32_t c4 = idx & 15u;
            uint32_t gPos = kStart + r;
            if (gPos < S) {
                sK4[idx] = reinterpret_cast<const uint4*>(kBase + (size_t)gPos * 128u)[c4];
                sV4[idx] = reinterpret_cast<const uint4*>(vBase + (size_t)gPos * 128u)[c4];
            } else {
                sK4[idx] = make_uint4(0, 0, 0, 0);
                sV4[idx] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (qWarpStart < S && kStart < qWarpStart + 16u) {
            // 1. S_warp[16 x 32] = Q_warp[16 x 128] @ K_tile[32 x 128]^T
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                fragment<accumulator, 16, 16, 16, float> fragS;
                fill_fragment(fragS, 0.0f);
                #pragma unroll
                for (int k = 0; k < 128; k += 16) {
                    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> fragA;
                    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> fragB;
                    load_matrix_sync(fragA, sQ_warp + k, 128);
                    load_matrix_sync(fragB, sK + (kt * 16) * 128 + k, 128);
                    mma_sync(fragS, fragA, fragB, fragS);
                }
                store_matrix_sync(sS_warp + kt * 16, fragS, Bc, mem_row_major);
            }
            __syncwarp();

            // 2. Online causal softmax over 16 rows x 32 cols (lane = col 0..31)
            bool needRescale = false;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                uint32_t qPos = qWarpStart + (uint32_t)r;
                uint32_t kPos = kStart + lane;
                bool valid = (qPos < S && kPos <= qPos && kPos < S);
                float val = valid ? (sS_warp[r * Bc + lane] * scale) : -1e30f;
                float rmax = warp_max(val);
                float m_new = fmaxf(m_i[r], rmax);
                float alpha = (m_new > -1e20f && m_i[r] > -1e20f) ? expf(m_i[r] - m_new) : 0.0f;
                if (alpha != 1.0f) needRescale = true;
                float p = valid ? expf(val - m_new) : 0.0f;
                float lsum = warp_sum(p);
                sP_warp[r * Bc + lane] = __float2bfloat16(p);
                alpha_r[r] = alpha;
                m_i[r] = m_new;
                l_i[r] = l_i[r] * alpha + lsum;
            }
            __syncwarp();

            // 3. Rescale fragO[0..7] (only when max changed) and accumulate P[16 x 32] @ V[32 x 128]
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                if (tile > 0 && needRescale) {
                    store_matrix_sync(sS_warp, fragO[d], 16, mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int idx = lane; idx < 256; idx += 32) {
                        sS_warp[idx] *= alpha_r[idx >> 4];
                    }
                    __syncwarp();
                    load_matrix_sync(fragO[d], sS_warp, 16, mem_row_major);
                }
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> fragP;
                    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> fragV;
                    load_matrix_sync(fragP, sP_warp + kt * 16, Bc);
                    load_matrix_sync(fragV, sV + (kt * 16) * 128 + d * 16, 128);
                    mma_sync(fragO[d], fragP, fragV, fragO[d]);
                }
            }
        }
        __syncthreads();
    }

    // 4. Normalize by l_i and store O[B, S, nQ, 128]
    if (qWarpStart < S) {
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            store_matrix_sync(sS_warp, fragO[d], 16, mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                uint32_t r = idx >> 4;
                uint32_t c = idx & 15u;
                uint32_t qPos = qWarpStart + r;
                if (qPos < S) {
                    float invL = 1.0f / fmaxf(l_i[r], 1e-20f);
                    O[((size_t)(b * S + qPos) * nQ + qh) * 128u + d * 16u + c] =
                        __float2bfloat16(sS_warp[idx] * invL);
                }
            }
            __syncwarp();
        }
    }
}

// Fused SwiGLU on packed Gate+Up [N, 2*I] -> [N, I]
__global__ void k_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gateUp,
    __nv_bfloat16* __restrict__ outAct,
    uint32_t I)
{
    uint32_t row = blockIdx.y;
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= I) return;
    const __nv_bfloat16* gRow = gateUp + (size_t)row * (2u * I);
    const __nv_bfloat16* uRow = gRow + I;
    float g = __bfloat162float(gRow[col]);
    float u = __bfloat162float(uRow[col]);
    float silu = g / (1.0f + expf(-g));
    outAct[(size_t)row * I + col] = __float2bfloat16(silu * u);
}

// Final Residual + RMSNorm + Last-Token Pooling + L2 Norm -> [B, H] FP32
__global__ void k_pool_last_l2norm_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ finalNormW,
    float* __restrict__ outEmb,
    uint32_t S, uint32_t H, float eps)
{
    uint32_t b = blockIdx.x;
    uint32_t lastRow = b * S + (S - 1u);
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    const __nv_bfloat16* xr = X + (size_t)lastRow * H;
    const __nv_bfloat16* yr = Y + (size_t)lastRow * H;
    float* dst = outEmb + (size_t)b * H;

    // 1. RMSNorm(X + Y)
    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) + __bfloat162float(yr[i]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    if (lane == 0u) smem[wid] = ss;
    __syncthreads();
    if (wid == 0u) {
        float tot = warp_sum(lane < (blockDim.x >> 5) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float invRms = smem[0];

    // 2. Apply weight and compute L2 norm
    float l2 = 0.0f;
    for (uint32_t i = tid; i < H; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) + __bfloat162float(yr[i])) * invRms * __bfloat162float(finalNormW[i]);
        dst[i] = v;
        l2 += v * v;
    }
    l2 = warp_sum(l2);
    if (lane == 0u) smem[wid] = l2;
    __syncthreads();
    if (wid == 0u) {
        float tot = warp_sum(lane < (blockDim.x >> 5) ? smem[lane] : 0.0f);
        if (lane == 0u) smem[0] = rsqrtf(fmaxf(tot, 1e-12f));
    }
    __syncthreads();
    float invL2 = smem[0];

    for (uint32_t i = tid; i < H; i += blockDim.x) dst[i] *= invL2;
}

// ============================================================================
// 4. Qwen3-Embedding Engine
// ============================================================================
struct Qwen3LayerWeights {
    __nv_bfloat16* inNorm = nullptr;
    __nv_bfloat16* wQKV = nullptr;     // packed [ (nQ + 2*nKV)*D, H ]
    __nv_bfloat16* qNorm = nullptr;
    __nv_bfloat16* kNorm = nullptr;
    __nv_bfloat16* wO = nullptr;       // [H, nQ*D]
    __nv_bfloat16* postNorm = nullptr;
    __nv_bfloat16* wGateUp = nullptr;  // packed [ 2*I, H ]
    __nv_bfloat16* wDown = nullptr;    // [H, I]
};

class Qwen3EmbedEngine {
public:
    int H = 0, I = 0, L = 0, nQ = 0, nKV = 0, D = 128, V = 0;
    float eps = 1e-6f, ropeTheta = 1000000.0f;

    __nv_bfloat16* d_embed = nullptr;
    __nv_bfloat16* d_finalNorm = nullptr;
    std::vector<Qwen3LayerWeights> layers;

    // Reusable activation scratch (grows on demand)
    size_t capTokens = 0;
    uint32_t* d_tokIds = nullptr;
    __nv_bfloat16 *d_X = nullptr, *d_norm = nullptr, *d_qkv = nullptr;
    __nv_bfloat16 *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    __nv_bfloat16 *d_attnO = nullptr, *d_proj = nullptr;
    __nv_bfloat16 *d_gateUp = nullptr, *d_act = nullptr;
    float* d_outEmb = nullptr;
    int capBatch = 0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    explicit Qwen3EmbedEngine(const std::string& modelDir) {
        double t0 = now_ms();
        JVal cfg = parseJsonFile(modelDir + "/config.json");
        H = cfg.get("hidden_size")->as_int();
        I = cfg.get("intermediate_size")->as_int();
        L = cfg.get("num_hidden_layers")->as_int();
        nQ = cfg.get("num_attention_heads")->as_int();
        nKV = cfg.get("num_key_value_heads")->as_int();
        D = cfg.get("head_dim") ? cfg.get("head_dim")->as_int() : (H / nQ);
        V = cfg.get("vocab_size")->as_int();
        eps = cfg.get("rms_norm_eps") ? (float)cfg.get("rms_norm_eps")->as_f64() : 1e-6f;
        ropeTheta = cfg.get("rope_theta") ? (float)cfg.get("rope_theta")->as_f64() : 1000000.0f;

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        SafetensorsDir st;
        st.loadDir(modelDir);

        d_embed = st.uploadBF16("embed_tokens.weight");
        d_finalNorm = st.uploadBF16("norm.weight");

        layers.resize(L);
        std::vector<uint8_t> b0, b1, b2;
        for (int i = 0; i < L; ++i) {
            std::string p = "layers." + std::to_string(i) + ".";
            auto& lw = layers[i];
            lw.inNorm = st.uploadBF16(p + "input_layernorm.weight");
            lw.qNorm = st.uploadBF16(p + "self_attn.q_norm.weight");
            lw.kNorm = st.uploadBF16(p + "self_attn.k_norm.weight");
            lw.wO = st.uploadBF16(p + "self_attn.o_proj.weight");
            lw.postNorm = st.uploadBF16(p + "post_attention_layernorm.weight");
            lw.wDown = st.uploadBF16(p + "mlp.down_proj.weight");

            // Pack Q, K, V contiguously -> [ (nQ + 2*nKV)*D, H ]
            st.readToHost(p + "self_attn.q_proj.weight", b0);
            st.readToHost(p + "self_attn.k_proj.weight", b1);
            st.readToHost(p + "self_attn.v_proj.weight", b2);
            CUDA_CHECK(cudaMalloc(&lw.wQKV, b0.size() + b1.size() + b2.size()));
            CUDA_CHECK(cudaMemcpy(lw.wQKV, b0.data(), b0.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy((uint8_t*)lw.wQKV + b0.size(), b1.data(), b1.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy((uint8_t*)lw.wQKV + b0.size() + b1.size(), b2.data(), b2.size(), cudaMemcpyHostToDevice));

            // Pack Gate, Up contiguously -> [ 2*I, H ]
            st.readToHost(p + "mlp.gate_proj.weight", b0);
            st.readToHost(p + "mlp.up_proj.weight", b1);
            CUDA_CHECK(cudaMalloc(&lw.wGateUp, b0.size() + b1.size()));
            CUDA_CHECK(cudaMemcpy(lw.wGateUp, b0.data(), b0.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy((uint8_t*)lw.wGateUp + b0.size(), b1.data(), b1.size(), cudaMemcpyHostToDevice));
        }

        size_t freeB = 0, totB = 0;
        cudaMemGetInfo(&freeB, &totB);
        fprintf(stderr, "[runbare-qwen3-embed] Loaded %dL H=%d I=%d nQ=%d nKV=%d D=%d (BF16) in %.1f ms | VRAM used=%.2f GiB\n",
                L, H, I, nQ, nKV, D, now_ms() - t0, (totB - freeB) / (1024.0 * 1024.0 * 1024.0));
    }

    void ensureScratch(int B, int S) {
        size_t N = (size_t)B * S;
        if (N > capTokens) {
            if (d_tokIds) {
                cudaFree(d_tokIds); cudaFree(d_X); cudaFree(d_norm); cudaFree(d_qkv);
                cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_attnO);
                cudaFree(d_proj); cudaFree(d_gateUp); cudaFree(d_act);
            }
            capTokens = N;
            CUDA_CHECK(cudaMalloc(&d_tokIds, N * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_X, N * H * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_norm, N * H * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_qkv, N * (nQ + 2 * nKV) * D * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_Q, N * nQ * D * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_K, N * nKV * D * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_V, N * nKV * D * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_attnO, N * nQ * D * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_proj, N * H * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_gateUp, N * 2 * I * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_act, N * I * sizeof(__nv_bfloat16)));
        }
        if (B > capBatch) {
            if (d_outEmb) cudaFree(d_outEmb);
            capBatch = B;
            CUDA_CHECK(cudaMalloc(&d_outEmb, (size_t)B * H * sizeof(float)));
        }
    }

    // C[N, M] = A[N, K] @ W[M, K]^T  (row-major -> col-major: C_col[M, N] = W_col[K, M]^T @ A_col[K, N])
    void gemmBF16(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int N, int M, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            M, N, K,
            &alpha,
            W, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, M,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Forward pass for B sequences of fixed length S -> returns [B, H] L2-normalized FP32 embeddings
    void forwardBatch(const uint32_t* h_tokIds, int B, int S, float* h_outEmb) {
        ensureScratch(B, S);
        int N = B * S;
        CUDA_CHECK(cudaMemcpyAsync(d_tokIds, h_tokIds, (size_t)N * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        k_embed_gather_bf16<<<N, 256, 0, stream>>>(d_tokIds, d_embed, d_X, H);
        k_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_X, layers[0].inNorm, d_norm, H, eps);

        int qkvDim = (nQ + 2 * nKV) * D;
        dim3 qkvGrid(N, nQ + 2 * nKV);
        dim3 attnGrid((S + 63) / 64, nQ, B);
        dim3 swiGrid((I + 255) / 256, N);

        for (int i = 0; i < L; ++i) {
            const auto& lw = layers[i];
            if (i > 0) {
                // Fused residual from previous layer MLP down + this layer input RMSNorm
                k_res_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_X, d_proj, lw.inNorm, d_norm, H, eps);
            }
            gemmBF16(d_norm, lw.wQKV, d_qkv, N, qkvDim, H);
            k_qknorm_rope_split_bf16<<<qkvGrid, 32, 0, stream>>>(
                d_qkv, lw.qNorm, lw.kNorm, d_Q, d_K, d_V, S, nQ, nKV, eps, ropeTheta);
            k_causal_flash_attn_bf16<<<attnGrid, 128, 0, stream>>>(
                d_Q, d_K, d_V, d_attnO, S, nQ, nKV);
            gemmBF16(d_attnO, lw.wO, d_proj, N, H, nQ * D);
            k_res_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_X, d_proj, lw.postNorm, d_norm, H, eps);
            gemmBF16(d_norm, lw.wGateUp, d_gateUp, N, 2 * I, H);
            k_swiglu_bf16<<<swiGrid, 256, 0, stream>>>(d_gateUp, d_act, I);
            gemmBF16(d_act, lw.wDown, d_proj, N, H, I);
        }

        k_pool_last_l2norm_bf16<<<B, 256, 0, stream>>>(d_X, d_proj, d_finalNorm, d_outEmb, S, H, eps);
        if (h_outEmb) {
            CUDA_CHECK(cudaMemcpyAsync(h_outEmb, d_outEmb, (size_t)B * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

// ============================================================================
// 5. CLI Entry Point (--bench 9-workload matrix + --verify-ids parity check)
// ============================================================================
static std::vector<uint32_t> parseIds(const std::string& csv) {
    std::vector<uint32_t> ids;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back((uint32_t)std::stoul(tok));
    }
    return ids;
}

int main(int argc, char** argv) {
    std::string modelDir, verifyIdsCsv;
    bool runBench = false;
    int iters = 20;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) modelDir = argv[++i];
        else if (a == "--bench") runBench = true;
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--verify-ids" && i + 1 < argc) verifyIdsCsv = argv[++i];
    }

    if (modelDir.empty()) {
        fprintf(stderr, "Usage: bare-shim-qwen3-embed --model <hf_model_dir> [--bench] [--iters 20] [--verify-ids 1,2,3]\n");
        return 1;
    }

    Qwen3EmbedEngine engine(modelDir);

    if (!verifyIdsCsv.empty()) {
        auto ids = parseIds(verifyIdsCsv);
        std::vector<float> emb(engine.H);
        engine.forwardBatch(ids.data(), 1, (int)ids.size(), emb.data());
        printf("EMB:");
        for (int i = 0; i < engine.H; ++i) printf("%s%.7g", i ? "," : "", emb[i]);
        printf("\n");
        return 0;
    }

    if (runBench) {
        const int batches[3] = {1, 8, 32};
        const int seqs[3] = {128, 512, 2048};
        printf("%-8s %-8s %-10s %-12s %-12s %-12s\n", "Batch", "SeqLen", "TotalTok", "Lat(ms)", "Req/s", "Tok/s");
        for (int B : batches) {
            for (int S : seqs) {
                std::vector<uint32_t> ids((size_t)B * S);
                for (size_t k = 0; k < ids.size(); ++k) ids[k] = (uint32_t)(100 + (k % 30000));
                std::vector<float> out((size_t)B * engine.H);

                // Warmup 3 runs
                for (int w = 0; w < 3; ++w) engine.forwardBatch(ids.data(), B, S, out.data());

                double t0 = now_ms();
                for (int r = 0; r < iters; ++r) engine.forwardBatch(ids.data(), B, S, out.data());
                double avgMs = (now_ms() - t0) / iters;
                double reqS = (B * 1000.0) / avgMs;
                double tokS = ((double)B * S * 1000.0) / avgMs;
                printf("%-8d %-8d %-10d %-12.2f %-12.1f %-12.1f\n", B, S, B * S, avgMs, reqS, tokS);
                fflush(stdout);
            }
        }
    }
    return 0;
}
