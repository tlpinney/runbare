// lfm2_moe_host.cpp - Open-source C++17 host for Liquid AI LFM2.5-8B-A1B on CUDA
//
// Compiles with plain g++ -O3 (no nvcc required) and links against precompiled
// librunbare_lfm2_moe_cuda.so via runbare_lfm2_moe_kernels.h.

#include "runbare_lfm2_moe_kernels.h"
#include "lfm2_tokenizer.h"
#include "lfm2_ipc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

// ============================================================================
// 1. Minimal Safetensors Header Parser + GPU Weight Loader
// ============================================================================
struct STMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t start = 0;
    size_t end   = 0;
};

struct JsonCur {
    const char* s;
    size_t n;
    size_t i = 0;
    void skip() { while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    std::string parse_string() {
        skip();
        if (i >= n || s[i] != '"') return {};
        ++i;
        std::string out;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        if (i < n && s[i] == '"') ++i;
        return out;
    }
    int64_t parse_int() {
        skip();
        char* endp = nullptr;
        int64_t v = strtoll(s + i, &endp, 10);
        i = (size_t)(endp - s);
        return v;
    }
    void skip_value() {
        skip();
        if (i >= n) return;
        if (s[i] == '"') { parse_string(); return; }
        if (s[i] == '{') {
            ++i; skip();
            while (i < n && s[i] != '}') {
                parse_string(); skip(); if (i < n && s[i] == ':') ++i;
                skip_value(); skip(); if (i < n && s[i] == ',') ++i; skip();
            }
            if (i < n && s[i] == '}') ++i;
            return;
        }
        if (s[i] == '[') {
            ++i; skip();
            while (i < n && s[i] != ']') {
                skip_value(); skip(); if (i < n && s[i] == ',') ++i; skip();
            }
            if (i < n && s[i] == ']') ++i;
            return;
        }
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
    }
};

static bool parse_safetensors_header(const std::string& hdr, std::unordered_map<std::string, STMeta>& out, size_t& maxEnd) {
    JsonCur c{hdr.data(), hdr.size(), 0};
    c.skip();
    if (c.i >= c.n || c.s[c.i] != '{') return false;
    ++c.i;
    maxEnd = 0;
    while (c.i < c.n) {
        c.skip();
        if (c.i < c.n && c.s[c.i] == '}') { ++c.i; break; }
        std::string key = c.parse_string();
        c.skip(); if (c.i < c.n && c.s[c.i] == ':') ++c.i; c.skip();
        if (key == "__metadata__") {
            c.skip_value();
        } else {
            if (c.i >= c.n || c.s[c.i] != '{') return false;
            ++c.i;
            STMeta m;
            while (c.i < c.n) {
                c.skip();
                if (c.i < c.n && c.s[c.i] == '}') { ++c.i; break; }
                std::string fk = c.parse_string();
                c.skip(); if (c.i < c.n && c.s[c.i] == ':') ++c.i; c.skip();
                if (fk == "dtype") m.dtype = c.parse_string();
                else if (fk == "shape") {
                    if (c.i < c.n && c.s[c.i] == '[') ++c.i; c.skip();
                    while (c.i < c.n && c.s[c.i] != ']') {
                        m.shape.push_back(c.parse_int()); c.skip();
                        if (c.i < c.n && c.s[c.i] == ',') ++c.i; c.skip();
                    }
                    if (c.i < c.n && c.s[c.i] == ']') ++c.i;
                } else if (fk == "data_offsets") {
                    if (c.i < c.n && c.s[c.i] == '[') ++c.i;
                    m.start = (size_t)c.parse_int(); c.skip();
                    if (c.i < c.n && c.s[c.i] == ',') ++c.i;
                    m.end = (size_t)c.parse_int(); c.skip();
                    if (c.i < c.n && c.s[c.i] == ']') ++c.i;
                } else c.skip_value();
                c.skip(); if (c.i < c.n && c.s[c.i] == ',') ++c.i;
            }
            if (m.end > maxEnd) maxEnd = m.end;
            out[key] = std::move(m);
        }
        c.skip(); if (c.i < c.n && c.s[c.i] == ',') ++c.i;
    }
    return true;
}

struct QuantRef {
    const uint32_t* w  = nullptr;
    const uint32_t* sb = nullptr;
    uint32_t outDim = 0;
    uint32_t inDim  = 0;
};

struct SafetensorsGPU {
    std::unordered_map<std::string, STMeta> metas;
    std::unordered_map<std::string, size_t> sbOffs;
    uint8_t* d_weights = nullptr;
    uint8_t* d_sb      = nullptr;
    size_t dataBytes   = 0;

    bool load(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
        uint64_t hlen = 0;
        if (pread(fd, &hlen, 8, 0) != 8) { close(fd); return false; }
        std::string hdr(hlen, '\0');
        if (pread(fd, hdr.data(), hlen, 8) != (ssize_t)hlen) { close(fd); return false; }
        if (!parse_safetensors_header(hdr, metas, dataBytes)) { close(fd); return false; }

        size_t dataOff = 8 + (size_t)hlen;
        size_t wAlloc = align_up(dataBytes, 4096);
        d_weights = (uint8_t*)rb_lfm2_alloc_managed(wAlloc);
        if (!d_weights) { close(fd); return false; }

        // 8-thread parallel pread directly into unified GPU memory (zero staging copy!)
        const int nThreads = 8;
        size_t chunkSz = align_up((dataBytes + nThreads - 1) / nThreads, 4096);
        int readErr = 0;
        std::vector<std::thread> threads;
        for (int t = 0; t < nThreads; ++t) {
            size_t off = (size_t)t * chunkSz;
            if (off >= dataBytes) break;
            size_t len = std::min(chunkSz, dataBytes - off);
            threads.emplace_back([&, off, len]() {
                size_t done = 0;
                while (done < len) {
                    ssize_t r = pread(fd, d_weights + off + done, len - done, (off_t)(dataOff + off + done));
                    if (r <= 0) { readErr = 1; return; }
                    done += (size_t)r;
                }
            });
        }
        for (auto& th : threads) th.join();
        close(fd);
        if (readErr) return false;

        std::vector<std::string> prefixes;
        size_t totalSB = 0;
        for (const auto& kv : metas) {
            const std::string& k = kv.first;
            if (k.size() > 7 && k.compare(k.size() - 7, 7, ".scales") == 0) {
                std::string p = k.substr(0, k.size() - 7);
                size_t cnt = 1;
                for (int64_t d : kv.second.shape) cnt *= (size_t)d;
                prefixes.push_back(p);
                sbOffs[p] = totalSB;
                totalSB += align_up(cnt * 4, 64);
            }
        }
        d_sb = (uint8_t*)rb_lfm2_alloc_managed(std::max(align_up(totalSB, 4096), (size_t)4096));
        if (!d_sb) return false;
        for (const auto& p : prefixes) {
            const auto& sm = metas.at(p + ".scales");
            const auto& bm = metas.at(p + ".biases");
            size_t cnt = 1;
            for (int64_t d : sm.shape) cnt *= (size_t)d;
            const uint16_t* sSrc = reinterpret_cast<const uint16_t*>(d_weights + sm.start);
            const uint16_t* bSrc = reinterpret_cast<const uint16_t*>(d_weights + bm.start);
            uint32_t* dst = reinterpret_cast<uint32_t*>(d_sb + sbOffs.at(p));
            for (size_t j = 0; j < cnt; ++j) dst[j] = (uint32_t)sSrc[j] | ((uint32_t)bSrc[j] << 16);
        }
        return true;
    }

    ~SafetensorsGPU() { rb_lfm2_free(d_weights); rb_lfm2_free(d_sb); }

    const uint16_t* ref_bf16(const std::string& name) const {
        auto it = metas.find(name);
        if (it == metas.end()) { fprintf(stderr, "Missing tensor %s\n", name.c_str()); exit(1); }
        return reinterpret_cast<const uint16_t*>(d_weights + it->second.start);
    }
    const float* ref_f32(const std::string& name) const {
        auto it = metas.find(name);
        if (it == metas.end()) { fprintf(stderr, "Missing tensor %s\n", name.c_str()); exit(1); }
        return reinterpret_cast<const float*>(d_weights + it->second.start);
    }
    QuantRef quant(const std::string& prefix) const {
        const auto& wm = metas.at(prefix + ".weight");
        const auto& sm = metas.at(prefix + ".scales");
        QuantRef r;
        r.w = reinterpret_cast<const uint32_t*>(d_weights + wm.start);
        r.sb = reinterpret_cast<const uint32_t*>(d_sb + sbOffs.at(prefix));
        if (wm.shape.size() == 2) {
            r.outDim = (uint32_t)wm.shape[0];
            r.inDim  = (uint32_t)(sm.shape[1] * 64);
        } else {
            r.outDim = (uint32_t)wm.shape[1];
            r.inDim  = (uint32_t)(sm.shape[2] * 64);
        }
        return r;
    }
};

// ============================================================================
// 2. LFM2.5-8B-A1B Engine (24 Layers: 18 Conv + 6 Full Attn, 2 Dense + 22 MoE)
// ============================================================================
struct LFM2Layer {
    bool isConv = true;
    bool isMoE  = false;
    int subIdx  = 0;

    const uint16_t* opNorm  = nullptr;
    const uint16_t* ffnNorm = nullptr;

    // Conv
    QuantRef convIn, convOut;
    const uint16_t* convW = nullptr;

    // Full Attention
    QuantRef qProj, kProj, vProj, outProj;
    const uint16_t* qNorm = nullptr;
    const uint16_t* kNorm = nullptr;

    // Dense MLP (layers 0, 1)
    QuantRef denseG, denseU, denseD;

    // Sparse MoE (layers 2..23)
    const float*    gateW      = nullptr; // [32, 2048] F32
    const uint16_t* expertBias = nullptr; // [32] BF16
    QuantRef moeG, moeU, moeD;            // [32, N, K] stacked Q4
};

struct LFM2MoEEngine {
    static constexpr uint32_t D = 2048;
    static constexpr uint32_t FFN = 7168;
    static constexpr uint32_t moeInter = 1792;
    static constexpr uint32_t V = 128000;
    static constexpr uint32_t Hq = 32;
    static constexpr uint32_t Hkv = 8;
    static constexpr uint32_t dh = 64;
    static constexpr uint32_t convStateLen = 2;
    static constexpr uint32_t MAX_B = 512;
    static constexpr float eps = 1e-5f;
    static constexpr int32_t eosId = 124900;

    rb_lfm2_ctx_t ctx = nullptr;
    SafetensorsGPU store;
    uint32_t ctxCap = 4096;
    uint32_t numLMHeadTG = (V + 31u) / 32u;
    uint32_t pos = 0;

    QuantRef embed;
    const uint16_t* embNorm = nullptr;
    std::vector<LFM2Layer> layers;

    float*    d_invFreq = nullptr;
    int32_t*  d_tokIds  = nullptr;
    uint16_t* d_X       = nullptr;
    uint16_t* d_H       = nullptr;
    uint16_t* d_convP   = nullptr;
    uint16_t* d_subOut  = nullptr;
    uint16_t* d_qRaw    = nullptr;
    uint16_t* d_kRaw    = nullptr;
    uint16_t* d_vRaw    = nullptr;
    uint16_t* d_qRot    = nullptr;
    uint16_t* d_attnOut = nullptr;
    uint16_t* d_w1Out   = nullptr;
    uint16_t* d_w3Out   = nullptr;
    uint16_t* d_actOut  = nullptr;
    int32_t*  d_topkIds = nullptr;
    float*    d_topkW   = nullptr;
    uint16_t* d_moeAct  = nullptr;
    float*    d_partVal = nullptr;
    int32_t*  d_partIdx = nullptr;
    int32_t*  d_outIds  = nullptr;

    std::vector<uint16_t*> convStates, convRollBufs, fullK, fullV;

    // Live token history + GPU system-prompt prefix snapshot for O(1) multi-turn / new-thread reuse
    std::vector<int32_t> liveTokens;
    std::vector<int32_t> sysSnapTokens;
    std::vector<uint16_t*> sysConvSnap, sysKSnap, sysVSnap;
    uint32_t sysSnapCap = 0;

    bool init(const std::string& stPath, uint32_t cap) {
        ctxCap = cap;
        if (rb_lfm2_init(&ctx, (size_t)FFN * D) != 0) return false;
        if (!store.load(stPath)) return false;

        embed   = store.quant("model.embed_tokens");
        embNorm = store.ref_bf16("model.embedding_norm.weight");

        const int isAttn[24] = {
            0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 1, 0, 0
        };
        int cIdx = 0, aIdx = 0;
        layers.resize(24);
        for (int i = 0; i < 24; ++i) {
            std::string p = "model.layers." + std::to_string(i);
            auto& L = layers[i];
            L.isConv  = (isAttn[i] == 0);
            L.isMoE   = (i >= 2);
            L.subIdx  = L.isConv ? cIdx++ : aIdx++;
            L.opNorm  = store.ref_bf16(p + ".operator_norm.weight");
            L.ffnNorm = store.ref_bf16(p + ".ffn_norm.weight");

            if (L.isConv) {
                L.convIn  = store.quant(p + ".conv.in_proj");
                L.convW   = store.ref_bf16(p + ".conv.conv.weight");
                L.convOut = store.quant(p + ".conv.out_proj");
            } else {
                L.qProj   = store.quant(p + ".self_attn.q_proj");
                L.kProj   = store.quant(p + ".self_attn.k_proj");
                L.vProj   = store.quant(p + ".self_attn.v_proj");
                L.outProj = store.quant(p + ".self_attn.out_proj");
                L.qNorm   = store.ref_bf16(p + ".self_attn.q_layernorm.weight");
                L.kNorm   = store.ref_bf16(p + ".self_attn.k_layernorm.weight");
            }

            if (!L.isMoE) {
                L.denseG = store.quant(p + ".feed_forward.gate_proj");
                L.denseU = store.quant(p + ".feed_forward.up_proj");
                L.denseD = store.quant(p + ".feed_forward.down_proj");
            } else {
                L.gateW      = store.ref_f32(p + ".feed_forward.gate.weight");
                L.expertBias = store.ref_bf16(p + ".feed_forward.expert_bias");
                L.moeG = store.quant(p + ".feed_forward.switch_mlp.gate_proj");
                L.moeU = store.quant(p + ".feed_forward.switch_mlp.up_proj");
                L.moeD = store.quant(p + ".feed_forward.switch_mlp.down_proj");
            }
        }

        float invF[32];
        for (int k = 0; k < 32; ++k) invF[k] = (float)pow(1000000.0, -2.0 * k / (double)dh);
        d_invFreq = (float*)rb_lfm2_alloc(sizeof(invF));
        rb_lfm2_memcpy_h2d(d_invFreq, invF, sizeof(invF));

        d_tokIds  = (int32_t*)rb_lfm2_alloc(MAX_B * sizeof(int32_t));
        d_X       = (uint16_t*)rb_lfm2_alloc(MAX_B * D * 2);
        d_H       = (uint16_t*)rb_lfm2_alloc(MAX_B * D * 2);
        d_convP   = (uint16_t*)rb_lfm2_alloc(MAX_B * 3 * D * 2);
        d_subOut  = (uint16_t*)rb_lfm2_alloc(MAX_B * D * 2);
        d_qRaw    = (uint16_t*)rb_lfm2_alloc(MAX_B * Hq * dh * 2);
        d_kRaw    = (uint16_t*)rb_lfm2_alloc(MAX_B * Hkv * dh * 2);
        d_vRaw    = (uint16_t*)rb_lfm2_alloc(MAX_B * Hkv * dh * 2);
        d_qRot    = (uint16_t*)rb_lfm2_alloc(MAX_B * Hq * dh * 2);
        d_attnOut = (uint16_t*)rb_lfm2_alloc(MAX_B * Hq * dh * 2);
        d_w1Out   = (uint16_t*)rb_lfm2_alloc(MAX_B * FFN * 2);
        d_w3Out   = (uint16_t*)rb_lfm2_alloc(MAX_B * FFN * 2);
        d_actOut  = (uint16_t*)rb_lfm2_alloc(MAX_B * FFN * 2);
        d_topkIds = (int32_t*)rb_lfm2_alloc(MAX_B * 4 * sizeof(int32_t));
        d_topkW   = (float*)rb_lfm2_alloc(MAX_B * 4 * sizeof(float));
        d_moeAct  = (uint16_t*)rb_lfm2_alloc(MAX_B * 4 * moeInter * 2);
        d_partVal = (float*)rb_lfm2_alloc((size_t)MAX_B * numLMHeadTG * sizeof(float));
        d_partIdx = (int32_t*)rb_lfm2_alloc((size_t)MAX_B * numLMHeadTG * sizeof(int32_t));
        d_outIds  = (int32_t*)rb_lfm2_alloc(MAX_B * sizeof(int32_t));

        for (int i = 0; i < 18; ++i) {
            convStates.push_back((uint16_t*)rb_lfm2_alloc(convStateLen * D * 2));
            convRollBufs.push_back((uint16_t*)rb_lfm2_alloc((convStateLen + 8) * D * 2));
        }
        for (int i = 0; i < 6; ++i) {
            fullK.push_back((uint16_t*)rb_lfm2_alloc((size_t)ctxCap * Hkv * dh * 2));
            fullV.push_back((uint16_t*)rb_lfm2_alloc((size_t)ctxCap * Hkv * dh * 2));
        }
        reset();
        return true;
    }

    ~LFM2MoEEngine() {
        rb_lfm2_free(d_invFreq); rb_lfm2_free(d_tokIds); rb_lfm2_free(d_X); rb_lfm2_free(d_H);
        rb_lfm2_free(d_convP); rb_lfm2_free(d_subOut);
        rb_lfm2_free(d_qRaw); rb_lfm2_free(d_kRaw); rb_lfm2_free(d_vRaw);
        rb_lfm2_free(d_qRot); rb_lfm2_free(d_attnOut);
        rb_lfm2_free(d_w1Out); rb_lfm2_free(d_w3Out); rb_lfm2_free(d_actOut);
        rb_lfm2_free(d_topkIds); rb_lfm2_free(d_topkW); rb_lfm2_free(d_moeAct);
        rb_lfm2_free(d_partVal); rb_lfm2_free(d_partIdx); rb_lfm2_free(d_outIds);
        for (auto* p : convStates) rb_lfm2_free(p);
        for (auto* p : convRollBufs) rb_lfm2_free(p);
        for (auto* p : fullK) rb_lfm2_free(p);
        for (auto* p : fullV) rb_lfm2_free(p);
        for (auto* p : sysConvSnap) rb_lfm2_free(p);
        for (auto* p : sysKSnap) rb_lfm2_free(p);
        for (auto* p : sysVSnap) rb_lfm2_free(p);
        rb_lfm2_destroy(ctx);
    }

    void reset() {
        pos = 0;
        liveTokens.clear();
        for (auto* p : convStates) rb_lfm2_memset_zero(p, convStateLen * D * 2);
    }

    void save_sys_snap(const std::vector<int32_t>& toks) {
        uint32_t n = (uint32_t)toks.size();
        if (n == 0 || n > ctxCap) return;
        size_t kvBytes = (size_t)n * Hkv * dh * 2;
        if (n > sysSnapCap) {
            for (auto* p : sysConvSnap) rb_lfm2_free(p);
            for (auto* p : sysKSnap) rb_lfm2_free(p);
            for (auto* p : sysVSnap) rb_lfm2_free(p);
            sysConvSnap.clear(); sysKSnap.clear(); sysVSnap.clear();
            for (int i = 0; i < 18; ++i) sysConvSnap.push_back((uint16_t*)rb_lfm2_alloc(convStateLen * D * 2));
            for (int i = 0; i < 6; ++i) {
                sysKSnap.push_back((uint16_t*)rb_lfm2_alloc(kvBytes));
                sysVSnap.push_back((uint16_t*)rb_lfm2_alloc(kvBytes));
            }
            sysSnapCap = n;
        }
        for (int i = 0; i < 18; ++i) rb_lfm2_memcpy_d2d(sysConvSnap[i], convStates[i], convStateLen * D * 2);
        for (int i = 0; i < 6; ++i) {
            rb_lfm2_memcpy_d2d(sysKSnap[i], fullK[i], kvBytes);
            rb_lfm2_memcpy_d2d(sysVSnap[i], fullV[i], kvBytes);
        }
        sysSnapTokens = toks;
    }

    void restore_sys_snap() {
        uint32_t n = (uint32_t)sysSnapTokens.size();
        size_t kvBytes = (size_t)n * Hkv * dh * 2;
        for (int i = 0; i < 18; ++i) rb_lfm2_memcpy_d2d(convStates[i], sysConvSnap[i], convStateLen * D * 2);
        for (int i = 0; i < 6; ++i) {
            rb_lfm2_memcpy_d2d(fullK[i], sysKSnap[i], kvBytes);
            rb_lfm2_memcpy_d2d(fullV[i], sysVSnap[i], kvBytes);
        }
        pos = n;
        liveTokens = sysSnapTokens;
    }

    int32_t prefill_cached(const std::vector<int32_t>& tokens, double& ms_out, size_t& cached_out) {
        double t0 = now_ms();
        cached_out = 0;
        // 1. Exact multi-turn continuation (zero copy!)
        if (!liveTokens.empty() && liveTokens.size() < tokens.size() &&
            std::equal(liveTokens.begin(), liveTokens.end(), tokens.begin())) {
            cached_out = liveTokens.size();
            std::vector<int32_t> suffix(tokens.begin() + cached_out, tokens.end());
            double tmp = 0;
            int32_t tok = prefill(suffix, tmp);
            ms_out = now_ms() - t0;
            return tok;
        }
        // 2. System-prompt prefix snapshot hit (< 0.5 ms GPU d2d restore!)
        if (!sysSnapTokens.empty() && sysSnapTokens.size() < tokens.size() &&
            std::equal(sysSnapTokens.begin(), sysSnapTokens.end(), tokens.begin())) {
            restore_sys_snap();
            cached_out = sysSnapTokens.size();
            std::vector<int32_t> suffix(tokens.begin() + cached_out, tokens.end());
            double tmp = 0;
            int32_t tok = prefill(suffix, tmp);
            ms_out = now_ms() - t0;
            return tok;
        }
        // 3. Cache miss: prefill up to first <|im_end|> (eosId), snapshot system prefix, then finish
        reset();
        size_t sysEnd = 0;
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            if (tokens[i] == eosId) { sysEnd = i + 1; break; }
        }
        if (sysEnd >= 64 && sysEnd < tokens.size()) {
            std::vector<int32_t> sysPart(tokens.begin(), tokens.begin() + sysEnd);
            for (size_t off = 0; off < sysPart.size(); off += MAX_B) {
                size_t end = std::min(off + (size_t)MAX_B, sysPart.size());
                forward_chunk(std::vector<int32_t>(sysPart.begin() + off, sysPart.begin() + end), false);
            }
            save_sys_snap(sysPart);
            std::vector<int32_t> rest(tokens.begin() + sysEnd, tokens.end());
            double tmp = 0;
            int32_t tok = prefill(rest, tmp);
            ms_out = now_ms() - t0;
            return tok;
        }
        double tmp = 0;
        int32_t tok = prefill(tokens, tmp);
        ms_out = now_ms() - t0;
        return tok;
    }

    std::vector<int32_t> forward_chunk_ex(const std::vector<int32_t>& tokens, bool computeLastLogit, bool verifyAllLogits, bool commitConv = true) {
        uint32_t B = (uint32_t)tokens.size();
        rb_lfm2_memcpy_h2d(d_tokIds, tokens.data(), B * sizeof(int32_t));
        rb_lfm2_embed_q6(embed.w, embed.sb, d_tokIds, d_X, B, D);
        rb_lfm2_rmsnorm(d_X, layers[0].opNorm, d_H, B, D, eps);

        for (int li = 0; li < 24; ++li) {
            const auto& L = layers[li];
            if (L.isConv) {
                rb_lfm2_linear_q4(ctx, L.convIn.w, L.convIn.sb, d_H, d_convP, B, L.convIn.outDim, L.convIn.inDim);
                rb_lfm2_short_conv3(d_convP, convStates[L.subIdx], L.convW, d_attnOut, D, B, commitConv ? 1u : 0u, convRollBufs[L.subIdx]);
                rb_lfm2_linear_q4(ctx, L.convOut.w, L.convOut.sb, d_attnOut, d_subOut, B, L.convOut.outDim, L.convOut.inDim);
            } else {
                rb_lfm2_linear_q4(ctx, L.qProj.w, L.qProj.sb, d_H, d_qRaw, B, L.qProj.outDim, L.qProj.inDim);
                rb_lfm2_linear_q4(ctx, L.kProj.w, L.kProj.sb, d_H, d_kRaw, B, L.kProj.outDim, L.kProj.inDim);
                rb_lfm2_linear_q4(ctx, L.vProj.w, L.vProj.sb, d_H, d_vRaw, B, L.vProj.outDim, L.vProj.inDim);
                rb_lfm2_attn_prep_d64(d_qRaw, d_kRaw, d_vRaw, L.qNorm, L.kNorm, d_invFreq, d_qRot, fullK[L.subIdx], fullV[L.subIdx], pos, B, ctxCap, eps);
                rb_lfm2_attn_sdpa_d64(d_qRot, fullK[L.subIdx], fullV[L.subIdx], d_attnOut, pos, B, ctxCap);
                rb_lfm2_linear_q4(ctx, L.outProj.w, L.outProj.sb, d_attnOut, d_subOut, B, L.outProj.outDim, L.outProj.inDim);
            }

            rb_lfm2_add_rmsnorm(d_X, d_subOut, L.ffnNorm, d_H, B, D, eps);

            if (!L.isMoE) {
                if (B == 1) {
                    rb_lfm2_q4_ffn_swiglu_b1(L.denseG.w, L.denseG.sb, L.denseU.w, L.denseU.sb, d_H, d_actOut, FFN, D);
                } else {
                    rb_lfm2_linear_q4(ctx, L.denseG.w, L.denseG.sb, d_H, d_w1Out, B, FFN, D);
                    rb_lfm2_linear_q4(ctx, L.denseU.w, L.denseU.sb, d_H, d_w3Out, B, FFN, D);
                    rb_lfm2_swiglu(d_w1Out, d_w3Out, d_actOut, B, FFN);
                }
                rb_lfm2_linear_q4(ctx, L.denseD.w, L.denseD.sb, d_actOut, d_subOut, B, D, FFN);
            } else {
                rb_lfm2_moe_router_topk4(L.gateW, L.expertBias, d_H, d_topkIds, d_topkW, B, D, 1.0f);
                if (B > 8) {
                    rb_lfm2_moe_q4_prefill(ctx, L.moeG.w, L.moeG.sb, L.moeU.w, L.moeU.sb, L.moeD.w, L.moeD.sb,
                                           d_H, d_topkIds, d_topkW, d_subOut, B, D, moeInter);
                } else {
                    rb_lfm2_moe_q4_gate_up_swiglu(L.moeG.w, L.moeG.sb, L.moeU.w, L.moeU.sb, d_H, d_topkIds, d_moeAct, B, moeInter, D);
                    rb_lfm2_moe_q4_down_reduce(L.moeD.w, L.moeD.sb, d_moeAct, d_topkIds, d_topkW, d_subOut, B, D, moeInter);
                }
            }

            const uint16_t* nextNorm = (li + 1 < 24) ? layers[li + 1].opNorm : embNorm;
            rb_lfm2_add_rmsnorm(d_X, d_subOut, nextNorm, d_H, B, D, eps);
        }

        if (commitConv) {
            pos += B;
            liveTokens.insert(liveTokens.end(), tokens.begin(), tokens.end());
        }
        if (verifyAllLogits) {
            rb_lfm2_lm_head_q6_argmax(embed.w, embed.sb, d_H, d_partVal, d_partIdx, d_outIds, B, V, D, numLMHeadTG);
            rb_lfm2_sync();
            std::vector<int32_t> out(B);
            rb_lfm2_memcpy_d2h(out.data(), d_outIds, B * sizeof(int32_t));
            return out;
        }
        if (computeLastLogit) {
            rb_lfm2_lm_head_q6_argmax(embed.w, embed.sb, d_H + (size_t)(B - 1) * D, d_partVal, d_partIdx, d_outIds, 1, V, D, numLMHeadTG);
            rb_lfm2_sync();
            int32_t id = 0;
            rb_lfm2_memcpy_d2h(&id, d_outIds, sizeof(int32_t));
            return {id};
        }
        rb_lfm2_sync();
        return {};
    }

    int32_t forward_chunk(const std::vector<int32_t>& tokens, bool computeLastLogit) {
        auto r = forward_chunk_ex(tokens, computeLastLogit, false, true);
        return r.empty() ? 0 : r[0];
    }

    void commit_conv_roll(const std::vector<int32_t>& acceptedToks) {
        uint32_t n = (uint32_t)acceptedToks.size();
        for (int i = 0; i < 18; ++i) {
            rb_lfm2_memcpy_d2d(convStates[i], convRollBufs[i] + (size_t)n * D, convStateLen * D * 2);
        }
        pos += n;
        liveTokens.insert(liveTokens.end(), acceptedToks.begin(), acceptedToks.end());
    }

    // Zero-training greedy-exact n-gram prompt-lookup drafter (n=4..2, up to 3 draft tokens)
    std::vector<int32_t> draft_ngram(int32_t curTok, int maxDraft = 3) const {
        const size_t len = liveTokens.size();
        if (len < 3 || maxDraft <= 0) return {};
        // Look for suffix [... liveTokens[len-n+1..len-1], curTok] in liveTokens
        for (int n = 4; n >= 2; --n) {
            if ((int)len < n) continue;
            for (int i = (int)len - n - 1; i >= 0; --i) {
                if (liveTokens[i + n - 1] != curTok) continue;
                bool ok = true;
                for (int k = 0; k < n - 1; ++k) {
                    if (liveTokens[i + k] != liveTokens[len - (n - 1) + k]) { ok = false; break; }
                }
                if (ok && (size_t)(i + n) < len) {
                    std::vector<int32_t> d;
                    for (int j = 0; j < maxDraft && (size_t)(i + n + j) < len; ++j) {
                        int32_t t = liveTokens[i + n + j];
                        d.push_back(t);
                        if (t == eosId) break;
                    }
                    if (!d.empty()) return d;
                }
            }
        }
        return {};
    }

    int32_t prefill(const std::vector<int32_t>& tokens, double& ms_out) {
        double t0 = now_ms();
        int32_t last = 0;
        for (size_t off = 0; off < tokens.size(); off += MAX_B) {
            size_t end = std::min(off + (size_t)MAX_B, tokens.size());
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + end);
            bool isLast = (end == tokens.size());
            last = forward_chunk(chunk, isLast);
        }
        ms_out = now_ms() - t0;
        return last;
    }
};

int main(int argc, char** argv) {
    std::string modelDir, weightsPath, tokenizerPath, prompt, unixSock;
    int benchN = 0, maxTokens = 128;
    uint32_t ctxCap = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) modelDir = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weightsPath = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokenizerPath = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--unix-sock" && i + 1 < argc) unixSock = argv[++i];
        else if (a == "--bench" && i + 1 < argc) benchN = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) maxTokens = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctxCap = (uint32_t)atoi(argv[++i]);
    }
    if (weightsPath.empty() && !modelDir.empty()) weightsPath = modelDir + "/model.safetensors";
    if (tokenizerPath.empty() && !modelDir.empty()) tokenizerPath = modelDir + "/tokenizer.json";
    if (weightsPath.empty()) {
        fprintf(stderr, "Usage: runbare-lfm2-moe-cuda (--model <dir> | --weights <safetensors> --tokenizer <tokenizer.json>) [--unix-sock <path> | --bench 512 | --prompt <text> --max-tokens 128] [--ctx 4096]\n");
        return 1;
    }

    char devName[256] = "CUDA GPU";
    rb_lfm2_device_name(devName, sizeof(devName));

    double t0 = now_ms();
    LFM2MoEEngine engine;
    if (!engine.init(weightsPath, ctxCap)) return 1;
    double bootMs = now_ms() - t0;
    fprintf(stderr, "[runbare-lfm2-moe-cuda] Booted %.2f GiB safetensors on %s in %.1f ms (ctx=%u)\n",
            (double)engine.store.dataBytes / (1024.0 * 1024.0 * 1024.0), devName, bootMs, ctxCap);

    if (benchN > 0) {
        double tmp = 0;
        engine.reset();
        engine.prefill(std::vector<int32_t>(32, 100), tmp);

        for (int n : {128, 256, 512}) {
            if (n > benchN) continue;
            std::vector<int32_t> toks(n);
            for (int k = 0; k < n; ++k) toks[k] = 100 + (k % 5000);
            double times[3];
            for (int r = 0; r < 3; ++r) { engine.reset(); engine.prefill(toks, times[r]); }
            std::sort(times, times + 3);
            printf("[bench-prefill] T=%4d median=%.2f ms (%.1f tok/s)\n", n, times[1], (double)n / (times[1] * 1e-3));
        }

        std::vector<int32_t> p64(64);
        for (int k = 0; k < 64; ++k) p64[k] = 100 + (k % 5000);
        engine.reset();
        int32_t cur = engine.prefill(p64, tmp);
        for (int s = 0; s < 10; ++s) cur = engine.forward_chunk({cur}, true);

        const int decSteps = 128;
        double td0 = now_ms();
        for (int s = 0; s < decSteps; ++s) cur = engine.forward_chunk({cur}, true);
        double decMs = now_ms() - td0;
        printf("[bench-decode] %d steps in %.2f ms (%.2f ms/tok, %.1f tok/s)\n",
               decSteps, decMs, decMs / decSteps, (double)decSteps / (decMs * 1e-3));
        return 0;
    }

    if (!unixSock.empty()) {
        Qwen4Tokenizer tok(tokenizerPath);
        return lfm2_ipc::run_unix_ipc(engine, tok, unixSock);
    }

    if (!prompt.empty()) {
        Qwen4Tokenizer tok(tokenizerPath);
        std::string chat = "<|startoftext|><|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<int> encIds = tok.encode(chat);
        std::vector<int32_t> promptIds(encIds.begin(), encIds.end());
        engine.reset();
        double pfMs = 0;
        int32_t cur = engine.prefill(promptIds, pfMs);
        double td0 = now_ms();
        int gen = 0;
        while (cur != LFM2MoEEngine::eosId && gen < maxTokens) {
            std::string piece = tok.decodeTokenBytes(cur, true);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            gen++;
            if (gen >= maxTokens) break;
            cur = engine.forward_chunk({cur}, true);
        }
        double decMs = now_ms() - td0;
        printf("\n");
        int decGen = std::max(0, gen - 1);
        fprintf(stderr, "[runbare-lfm2-moe-cuda] prompt=%zu (%.2f ms, %.1f tok/s) | decode=%d tok in %.2f ms (%.2f ms/tok, %.1f tok/s)\n",
                promptIds.size(), pfMs, (double)promptIds.size() / std::max(pfMs * 1e-3, 1e-6),
                gen, decMs, decGen > 0 ? decMs / decGen : 0.0, decGen > 0 ? (double)decGen / (decMs * 1e-3) : 0.0);
    }
    return 0;
}
