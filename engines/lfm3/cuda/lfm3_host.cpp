// lfm3_host.cpp - Open-source C++17 host runtime for Liquid AI LFM3-1.7B on CUDA
//
// Compiles with plain g++ -O3 (no nvcc required) and links against the precompiled
// librunbare_lfm3_cuda.so via the pure C ABI in runbare_lfm3_kernels.h.

#include "runbare_lfm3_kernels.h"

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
#include <unistd.h>
#include <unordered_map>
#include <vector>

static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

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

    void skip() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    std::string parse_string() {
        skip();
        if (i >= n || s[i] != '"') return {};
        ++i;
        std::string out;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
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
            ++i;
            skip();
            while (i < n && s[i] != '}') {
                parse_string();
                skip();
                if (i < n && s[i] == ':') ++i;
                skip_value();
                skip();
                if (i < n && s[i] == ',') ++i;
                skip();
            }
            if (i < n && s[i] == '}') ++i;
            return;
        }
        if (s[i] == '[') {
            ++i;
            skip();
            while (i < n && s[i] != ']') {
                skip_value();
                skip();
                if (i < n && s[i] == ',') ++i;
                skip();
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
        c.skip();
        if (c.i < c.n && c.s[c.i] == ':') ++c.i;
        c.skip();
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
                c.skip();
                if (c.i < c.n && c.s[c.i] == ':') ++c.i;
                c.skip();
                if (fk == "dtype") {
                    m.dtype = c.parse_string();
                } else if (fk == "shape") {
                    if (c.i < c.n && c.s[c.i] == '[') ++c.i;
                    c.skip();
                    while (c.i < c.n && c.s[c.i] != ']') {
                        m.shape.push_back(c.parse_int());
                        c.skip();
                        if (c.i < c.n && c.s[c.i] == ',') ++c.i;
                        c.skip();
                    }
                    if (c.i < c.n && c.s[c.i] == ']') ++c.i;
                } else if (fk == "data_offsets") {
                    if (c.i < c.n && c.s[c.i] == '[') ++c.i;
                    m.start = (size_t)c.parse_int();
                    c.skip();
                    if (c.i < c.n && c.s[c.i] == ',') ++c.i;
                    m.end = (size_t)c.parse_int();
                    c.skip();
                    if (c.i < c.n && c.s[c.i] == ']') ++c.i;
                } else {
                    c.skip_value();
                }
                c.skip();
                if (c.i < c.n && c.s[c.i] == ',') ++c.i;
            }
            if (m.end > maxEnd) maxEnd = m.end;
            out[key] = std::move(m);
        }
        c.skip();
        if (c.i < c.n && c.s[c.i] == ',') ++c.i;
    }
    return true;
}

struct QuantLinearRef {
    const uint32_t* w  = nullptr;
    const uint32_t* sb = nullptr;
    uint32_t outDim = 0;
    uint32_t inDim  = 0;
    int bits = 4;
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

        if (!parse_safetensors_header(hdr, metas, dataBytes)) {
            fprintf(stderr, "Failed to parse safetensors header\n");
            close(fd);
            return false;
        }

        size_t dataOff = 8 + (size_t)hlen;
        std::vector<uint8_t> hostW(align_up(dataBytes, 4096), 0);
        size_t done = 0;
        while (done < dataBytes) {
            ssize_t r = pread(fd, hostW.data() + done, dataBytes - done, (off_t)(dataOff + done));
            if (r <= 0) { close(fd); return false; }
            done += (size_t)r;
        }
        close(fd);

        // Interleave BF16 scales + biases into packed uint32 (low16=scale, high16=bias)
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
        std::vector<uint8_t> hostSB(std::max(align_up(totalSB, 4096), (size_t)4096), 0);
        for (const auto& p : prefixes) {
            const auto& sm = metas.at(p + ".scales");
            const auto& bm = metas.at(p + ".biases");
            size_t cnt = 1;
            for (int64_t d : sm.shape) cnt *= (size_t)d;
            const uint16_t* sSrc = reinterpret_cast<const uint16_t*>(hostW.data() + sm.start);
            const uint16_t* bSrc = reinterpret_cast<const uint16_t*>(hostW.data() + bm.start);
            uint32_t* dst = reinterpret_cast<uint32_t*>(hostSB.data() + sbOffs.at(p));
            for (size_t j = 0; j < cnt; ++j) {
                dst[j] = (uint32_t)sSrc[j] | ((uint32_t)bSrc[j] << 16);
            }
        }

        d_weights = (uint8_t*)rb_lfm3_alloc(hostW.size());
        d_sb      = (uint8_t*)rb_lfm3_alloc(hostSB.size());
        if (!d_weights || !d_sb) return false;
        if (rb_lfm3_memcpy_h2d(d_weights, hostW.data(), hostW.size()) != 0) return false;
        if (rb_lfm3_memcpy_h2d(d_sb, hostSB.data(), hostSB.size()) != 0) return false;
        return true;
    }

    ~SafetensorsGPU() {
        rb_lfm3_free(d_weights);
        rb_lfm3_free(d_sb);
    }

    const uint16_t* ref_bf16(const std::string& name) const {
        auto it = metas.find(name);
        if (it == metas.end()) { fprintf(stderr, "Missing tensor %s\n", name.c_str()); exit(1); }
        return reinterpret_cast<const uint16_t*>(d_weights + it->second.start);
    }

    QuantLinearRef quant(const std::string& prefix, int bits) const {
        const auto& wm = metas.at(prefix + ".weight");
        const auto& sm = metas.at(prefix + ".scales");
        QuantLinearRef r;
        r.w = reinterpret_cast<const uint32_t*>(d_weights + wm.start);
        r.sb = reinterpret_cast<const uint32_t*>(d_sb + sbOffs.at(prefix));
        r.outDim = (uint32_t)wm.shape[0];
        r.inDim  = (uint32_t)(sm.shape[1] * 64);
        r.bits   = bits;
        return r;
    }
};

// ============================================================================
// 2. LFM3-1.7B Engine (24 Layers: 13 Conv + 6 Full Attn + 5 Sliding Attn)
// ============================================================================
enum class LayerKind { Conv, FullAttn, SlideAttn };

struct LayerRefs {
    LayerKind kind;
    int subIdx = 0; // convIdx (0..12), fullIdx (0..5), or slideIdx (0..4)
    const uint16_t* opNorm = nullptr;
    const uint16_t* postOpNorm = nullptr;
    const uint16_t* ffnNorm = nullptr;
    const uint16_t* postFfnNorm = nullptr;

    QuantLinearRef convIn, convOut;
    const uint16_t* convW = nullptr;

    QuantLinearRef qProj, kProj, vProj, oProj, gateProj;
    const uint16_t* qNorm = nullptr;
    const uint16_t* kNorm = nullptr;

    QuantLinearRef w1, w3, w2;
};

struct LFM3Engine {
    static constexpr uint32_t D = 2048;
    static constexpr uint32_t FFN = 7680;
    static constexpr uint32_t V = 128000;
    static constexpr uint32_t Hq = 16;
    static constexpr uint32_t Hkv = 4;
    static constexpr uint32_t dh = 128;
    static constexpr uint32_t convStateLen = 6;
    static constexpr uint32_t slidingWindow = 256;
    static constexpr uint32_t slideCap = 1024;
    static constexpr uint32_t MAX_B = 512;
    static constexpr uint32_t maxSpecDraft = 7;
    static constexpr float eps = 1e-5f;
    static constexpr int32_t eosId = 124900;

    rb_lfm3_ctx_t ctx = nullptr;
    SafetensorsGPU store;
    uint32_t ctxCap = 4096;
    uint32_t numLMHeadTG = (V + 31u) / 32u;
    uint32_t pos = 0;

    QuantLinearRef embed;
    const uint16_t* embNorm = nullptr;
    std::vector<LayerRefs> layers;

    float* d_invFreqFull = nullptr;
    float* d_invFreqSlide = nullptr;

    int32_t*  d_tokIds = nullptr;
    uint16_t* d_X = nullptr;
    uint16_t* d_H = nullptr;
    uint16_t* d_convP = nullptr;
    uint16_t* d_subOut = nullptr;
    uint16_t* d_qRaw = nullptr;
    uint16_t* d_kRaw = nullptr;
    uint16_t* d_vRaw = nullptr;
    uint16_t* d_qRot = nullptr;
    uint16_t* d_gateRaw = nullptr;
    uint16_t* d_attnOut = nullptr;
    uint16_t* d_w1Out = nullptr;
    uint16_t* d_w3Out = nullptr;
    uint16_t* d_actOut = nullptr;
    float*    d_partVal = nullptr;
    int32_t*  d_partIdx = nullptr;
    int32_t*  d_outIds  = nullptr;

    std::vector<uint16_t*> convStates, convRollBufs;
    std::vector<uint16_t*> fullK, fullV, slideK, slideV;

    bool init(const std::string& stPath, uint32_t cap) {
        ctxCap = cap;
        // Max weight matrix for BF16 dequant scratch: 7680 x 2048 (15.7M elems = 30 MiB)
        if (rb_lfm3_init(&ctx, (size_t)FFN * D) != 0) return false;
        if (!store.load(stPath)) return false;

        embed = store.quant("model.embed_tokens", 8);
        embNorm = store.ref_bf16("model.embedding_norm.weight");

        const char* sched[24] = {
            "conv", "conv", "full", "conv",
            "slide", "conv", "full", "conv",
            "slide", "conv", "full", "conv",
            "slide", "conv", "full", "conv",
            "slide", "conv", "full", "conv",
            "slide", "conv", "full", "conv"
        };
        int cIdx = 0, fIdx = 0, sIdx = 0;
        layers.resize(24);
        for (int i = 0; i < 24; ++i) {
            std::string p = "model.layers." + std::to_string(i);
            auto& L = layers[i];
            L.opNorm      = store.ref_bf16(p + ".operator_norm.weight");
            L.postOpNorm  = store.ref_bf16(p + ".post_operator_norm.weight");
            L.ffnNorm     = store.ref_bf16(p + ".ffn_norm.weight");
            L.postFfnNorm = store.ref_bf16(p + ".post_ffn_norm.weight");
            L.w1 = store.quant(p + ".feed_forward.w1", 4);
            L.w3 = store.quant(p + ".feed_forward.w3", 4);
            L.w2 = store.quant(p + ".feed_forward.w2", 4);

            if (strcmp(sched[i], "conv") == 0) {
                L.kind = LayerKind::Conv;
                L.subIdx = cIdx++;
                L.convIn  = store.quant(p + ".conv.in_proj", 4);
                L.convW   = store.ref_bf16(p + ".conv.conv.weight");
                L.convOut = store.quant(p + ".conv.out_proj", 4);
            } else {
                L.kind = (strcmp(sched[i], "full") == 0) ? LayerKind::FullAttn : LayerKind::SlideAttn;
                L.subIdx = (L.kind == LayerKind::FullAttn) ? fIdx++ : sIdx++;
                L.qProj    = store.quant(p + ".self_attn.q_proj", 6);
                L.kProj    = store.quant(p + ".self_attn.k_proj", 6);
                L.vProj    = store.quant(p + ".self_attn.v_proj", 6);
                L.oProj    = store.quant(p + ".self_attn.o_proj", 6);
                L.gateProj = store.quant(p + ".self_attn.gate_proj", 6);
                L.qNorm    = store.ref_bf16(p + ".self_attn.q_norm.weight");
                L.kNorm    = store.ref_bf16(p + ".self_attn.k_norm.weight");
            }
        }

        auto mkInvFreq = [](double theta, double partial) {
            float h[64];
            int active = (int)(dh * partial) / 2;
            for (int k = 0; k < 64; ++k) {
                h[k] = (k < active) ? (float)pow(theta, -2.0 * k / (double)dh) : 0.0f;
            }
            float* d = (float*)rb_lfm3_alloc(sizeof(h));
            rb_lfm3_memcpy_h2d(d, h, sizeof(h));
            return d;
        };
        d_invFreqFull  = mkInvFreq(1000000.0, 0.5);
        d_invFreqSlide = mkInvFreq(10000.0, 1.0);

        d_tokIds  = (int32_t*)rb_lfm3_alloc(MAX_B * sizeof(int32_t));
        d_X       = (uint16_t*)rb_lfm3_alloc(MAX_B * D * 2);
        d_H       = (uint16_t*)rb_lfm3_alloc(MAX_B * D * 2);
        d_convP   = (uint16_t*)rb_lfm3_alloc(MAX_B * 3 * D * 2);
        d_subOut  = (uint16_t*)rb_lfm3_alloc(MAX_B * D * 2);
        d_qRaw    = (uint16_t*)rb_lfm3_alloc(MAX_B * Hq * dh * 2);
        d_kRaw    = (uint16_t*)rb_lfm3_alloc(MAX_B * Hkv * dh * 2);
        d_vRaw    = (uint16_t*)rb_lfm3_alloc(MAX_B * Hkv * dh * 2);
        d_qRot    = (uint16_t*)rb_lfm3_alloc(MAX_B * Hq * dh * 2);
        d_gateRaw = (uint16_t*)rb_lfm3_alloc(MAX_B * Hq * 2);
        d_attnOut = (uint16_t*)rb_lfm3_alloc(MAX_B * Hq * dh * 2);
        d_w1Out   = (uint16_t*)rb_lfm3_alloc(MAX_B * FFN * 2);
        d_w3Out   = (uint16_t*)rb_lfm3_alloc(MAX_B * FFN * 2);
        d_actOut  = (uint16_t*)rb_lfm3_alloc(MAX_B * FFN * 2);
        d_partVal = (float*)rb_lfm3_alloc((size_t)MAX_B * numLMHeadTG * sizeof(float));
        d_partIdx = (int32_t*)rb_lfm3_alloc((size_t)MAX_B * numLMHeadTG * sizeof(int32_t));
        d_outIds  = (int32_t*)rb_lfm3_alloc(MAX_B * sizeof(int32_t));

        for (int i = 0; i < 13; ++i) {
            convStates.push_back((uint16_t*)rb_lfm3_alloc(convStateLen * D * 2));
            convRollBufs.push_back((uint16_t*)rb_lfm3_alloc((convStateLen + maxSpecDraft + 1) * D * 2));
        }
        for (int i = 0; i < 6; ++i) {
            fullK.push_back((uint16_t*)rb_lfm3_alloc((size_t)ctxCap * Hkv * dh * 2));
            fullV.push_back((uint16_t*)rb_lfm3_alloc((size_t)ctxCap * Hkv * dh * 2));
        }
        for (int i = 0; i < 5; ++i) {
            slideK.push_back((uint16_t*)rb_lfm3_alloc((size_t)slideCap * Hkv * dh * 2));
            slideV.push_back((uint16_t*)rb_lfm3_alloc((size_t)slideCap * Hkv * dh * 2));
        }
        reset();
        return true;
    }

    ~LFM3Engine() {
        rb_lfm3_free(d_invFreqFull); rb_lfm3_free(d_invFreqSlide);
        rb_lfm3_free(d_tokIds); rb_lfm3_free(d_X); rb_lfm3_free(d_H);
        rb_lfm3_free(d_convP); rb_lfm3_free(d_subOut);
        rb_lfm3_free(d_qRaw); rb_lfm3_free(d_kRaw); rb_lfm3_free(d_vRaw);
        rb_lfm3_free(d_qRot); rb_lfm3_free(d_gateRaw); rb_lfm3_free(d_attnOut);
        rb_lfm3_free(d_w1Out); rb_lfm3_free(d_w3Out); rb_lfm3_free(d_actOut);
        rb_lfm3_free(d_partVal); rb_lfm3_free(d_partIdx); rb_lfm3_free(d_outIds);
        for (auto* p : convStates) rb_lfm3_free(p);
        for (auto* p : convRollBufs) rb_lfm3_free(p);
        for (auto* p : fullK) rb_lfm3_free(p);
        for (auto* p : fullV) rb_lfm3_free(p);
        for (auto* p : slideK) rb_lfm3_free(p);
        for (auto* p : slideV) rb_lfm3_free(p);
        rb_lfm3_destroy(ctx);
    }

    void reset() {
        pos = 0;
        for (auto* p : convStates) rb_lfm3_memset_zero(p, convStateLen * D * 2);
    }

    std::vector<int32_t> forward_chunk(const std::vector<int32_t>& tokens, bool computeLastLogit, bool verifyAllLogits, bool commitConv = true) {
        uint32_t B = (uint32_t)tokens.size();
        rb_lfm3_memcpy_h2d(d_tokIds, tokens.data(), B * sizeof(int32_t));
        rb_lfm3_embed_q8(embed.w, embed.sb, d_tokIds, d_X, B, D);
        rb_lfm3_rmsnorm(d_X, layers[0].opNorm, d_H, B, D, eps);

        for (int li = 0; li < 24; ++li) {
            const auto& L = layers[li];
            if (L.kind == LayerKind::Conv) {
                rb_lfm3_linear(ctx, L.convIn.bits, L.convIn.w, L.convIn.sb, d_H, d_convP, B, L.convIn.outDim, L.convIn.inDim);
                rb_lfm3_short_conv(d_convP, convStates[L.subIdx], L.convW, d_attnOut, D, B, commitConv ? 1u : 0u, convRollBufs[L.subIdx]);
                rb_lfm3_linear(ctx, L.convOut.bits, L.convOut.w, L.convOut.sb, d_attnOut, d_subOut, B, L.convOut.outDim, L.convOut.inDim);
            } else {
                bool isFull = (L.kind == LayerKind::FullAttn);
                rb_lfm3_linear(ctx, L.qProj.bits, L.qProj.w, L.qProj.sb, d_H, d_qRaw, B, L.qProj.outDim, L.qProj.inDim);
                rb_lfm3_linear(ctx, L.kProj.bits, L.kProj.w, L.kProj.sb, d_H, d_kRaw, B, L.kProj.outDim, L.kProj.inDim);
                rb_lfm3_linear(ctx, L.vProj.bits, L.vProj.w, L.vProj.sb, d_H, d_vRaw, B, L.vProj.outDim, L.vProj.inDim);
                rb_lfm3_linear(ctx, L.gateProj.bits, L.gateProj.w, L.gateProj.sb, d_H, d_gateRaw, B, L.gateProj.outDim, L.gateProj.inDim);

                uint16_t* kc = isFull ? fullK[L.subIdx] : slideK[L.subIdx];
                uint16_t* vc = isFull ? fullV[L.subIdx] : slideV[L.subIdx];
                uint32_t cap = isFull ? ctxCap : slideCap;
                uint32_t win = isFull ? 0u : slidingWindow;
                const float* invF = isFull ? d_invFreqFull : d_invFreqSlide;

                rb_lfm3_attn_prep(d_qRaw, d_kRaw, d_vRaw, L.qNorm, L.kNorm, invF, d_qRot, kc, vc, pos, B, cap, eps);
                rb_lfm3_attn_sdpa(d_qRot, d_gateRaw, kc, vc, d_attnOut, pos, B, cap, win);
                rb_lfm3_linear(ctx, L.oProj.bits, L.oProj.w, L.oProj.sb, d_attnOut, d_subOut, B, L.oProj.outDim, L.oProj.inDim);
            }

            rb_lfm3_rmsnorm_add_next(d_X, d_subOut, L.postOpNorm, L.ffnNorm, d_H, B, eps);

            if (B == 1) {
                rb_lfm3_q4_ffn_swiglu_b1(L.w1.w, L.w1.sb, L.w3.w, L.w3.sb, d_H, d_actOut, FFN, D);
            } else {
                rb_lfm3_linear(ctx, L.w1.bits, L.w1.w, L.w1.sb, d_H, d_w1Out, B, FFN, D);
                rb_lfm3_linear(ctx, L.w3.bits, L.w3.w, L.w3.sb, d_H, d_w3Out, B, FFN, D);
                rb_lfm3_swiglu(d_w1Out, d_w3Out, d_actOut, B, FFN);
            }
            rb_lfm3_linear(ctx, L.w2.bits, L.w2.w, L.w2.sb, d_actOut, d_subOut, B, D, FFN);
            const uint16_t* nextNorm = (li + 1 < 24) ? layers[li + 1].opNorm : embNorm;
            rb_lfm3_rmsnorm_add_next(d_X, d_subOut, L.postFfnNorm, nextNorm, d_H, B, eps);
        }

        pos += B;
        if (verifyAllLogits) {
            rb_lfm3_lm_head_argmax(embed.w, embed.sb, d_H, d_partVal, d_partIdx, d_outIds, B, V, D, numLMHeadTG);
            rb_lfm3_sync();
            std::vector<int32_t> out(B);
            rb_lfm3_memcpy_d2h(out.data(), d_outIds, B * sizeof(int32_t));
            return out;
        } else if (computeLastLogit) {
            rb_lfm3_lm_head_argmax(embed.w, embed.sb, d_H + (size_t)(B - 1) * D, d_partVal, d_partIdx, d_outIds, 1, V, D, numLMHeadTG);
            rb_lfm3_sync();
            int32_t id = 0;
            rb_lfm3_memcpy_d2h(&id, d_outIds, sizeof(int32_t));
            return {id};
        }
        rb_lfm3_sync();
        return {};
    }

    int32_t prefill(const std::vector<int32_t>& tokens, double& ms_out) {
        double t0 = now_ms();
        int32_t last = 0;
        for (size_t off = 0; off < tokens.size(); off += MAX_B) {
            size_t end = std::min(off + (size_t)MAX_B, tokens.size());
            std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + end);
            bool isLast = (end == tokens.size());
            auto res = forward_chunk(chunk, isLast, false, true);
            if (isLast && !res.empty()) last = res[0];
        }
        ms_out = now_ms() - t0;
        return last;
    }
};

int main(int argc, char** argv) {
    std::string modelPath;
    std::string tokenIdsStr;
    int benchN = 0;
    int maxTokens = 64;
    uint32_t ctxCap = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) modelPath = argv[++i];
        else if (a == "--bench" && i + 1 < argc) benchN = atoi(argv[++i]);
        else if (a == "--token-ids" && i + 1 < argc) tokenIdsStr = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) maxTokens = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctxCap = (uint32_t)atoi(argv[++i]);
    }
    if (modelPath.empty()) {
        fprintf(stderr, "Usage: runbare-lfm3-cuda --model <model_dir_or_safetensors> [--bench 512 | --token-ids 1,2,3 --max-tokens 64] [--ctx 4096]\n");
        return 1;
    }

    std::string stPath = modelPath;
    struct stat st;
    if (stat(modelPath.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        stPath = modelPath + "/model.safetensors";
    }

    char devName[256] = "CUDA GPU";
    rb_lfm3_device_name(devName, sizeof(devName));

    double t0 = now_ms();
    LFM3Engine engine;
    if (!engine.init(stPath, ctxCap)) {
        fprintf(stderr, "Failed to initialize LFM3Engine\n");
        return 1;
    }
    double bootMs = now_ms() - t0;
    fprintf(stderr, "[runbare-lfm3-cuda] Booted %.2f MiB safetensors on %s in %.1f ms (ctx=%u)\n",
            (double)engine.store.dataBytes / 1048576.0, devName, bootMs, ctxCap);

    if (benchN > 0) {
        std::vector<int32_t> warm(32, 100);
        double tmp = 0;
        engine.reset();
        engine.prefill(warm, tmp);

        const int lens[] = {128, 395, 512, 1024, 1500};
        for (int n : lens) {
            if (n > benchN || (uint32_t)n > ctxCap) continue;
            std::vector<int32_t> toks(n);
            for (int k = 0; k < n; ++k) toks[k] = 100 + (k % 5000);
            double times[3];
            for (int r = 0; r < 3; ++r) {
                engine.reset();
                engine.prefill(toks, times[r]);
            }
            std::sort(times, times + 3);
            printf("[bench-prefill] T=%4d median=%.2f ms (%.1f tok/s)\n", n, times[1], (double)n / (times[1] * 1e-3));
        }

        std::vector<int32_t> p64(64);
        for (int k = 0; k < 64; ++k) p64[k] = 100 + (k % 5000);
        engine.reset();
        int32_t cur = engine.prefill(p64, tmp);
        for (int s = 0; s < 10; ++s) cur = engine.forward_chunk({cur}, true, false)[0];

        const int decSteps = 64;
        double td0 = now_ms();
        for (int s = 0; s < decSteps; ++s) cur = engine.forward_chunk({cur}, true, false)[0];
        double decMs = now_ms() - td0;
        printf("[bench-decode] %d steps in %.2f ms (%.2f ms/tok, %.1f tok/s)\n",
               decSteps, decMs, decMs / decSteps, (double)decSteps / (decMs * 1e-3));

        const int vbs[] = {1, 2, 4, 8};
        for (int vb : vbs) {
            std::vector<int32_t> vToks(vb, cur);
            uint32_t savedPos = engine.pos;
            double vNoLM[5], vFull[5];
            for (int r = 0; r < 5; ++r) {
                engine.pos = savedPos;
                double a = now_ms();
                engine.forward_chunk(vToks, false, false, false);
                vNoLM[r] = now_ms() - a;

                engine.pos = savedPos;
                double b = now_ms();
                engine.forward_chunk(vToks, vb == 1, vb > 1, false);
                vFull[r] = now_ms() - b;
            }
            engine.pos = savedPos;
            std::sort(vNoLM, vNoLM + 5);
            std::sort(vFull, vFull + 5);
            printf("[bench-verify] B=%d full=%.2f ms (24L=%.2f ms, lm_head=%.2f ms)\n",
                   vb, vFull[2], vNoLM[2], vFull[2] - vNoLM[2]);
        }
        return 0;
    }

    if (!tokenIdsStr.empty()) {
        std::vector<int32_t> toks;
        size_t p = 0;
        while (p < tokenIdsStr.size()) {
            size_t c = tokenIdsStr.find(',', p);
            std::string sub = (c == std::string::npos) ? tokenIdsStr.substr(p) : tokenIdsStr.substr(p, c - p);
            if (!sub.empty()) toks.push_back(atoi(sub.c_str()));
            if (c == std::string::npos) break;
            p = c + 1;
        }
        engine.reset();
        double pfMs = 0;
        int32_t cur = engine.prefill(toks, pfMs);
        std::vector<int32_t> gen = {cur};
        double td0 = now_ms();
        while (cur != LFM3Engine::eosId && (int)gen.size() < maxTokens) {
            cur = engine.forward_chunk({cur}, true, false)[0];
            gen.push_back(cur);
        }
        double decMs = now_ms() - td0;
        printf("TOKENS:");
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("\n");
        int decGen = std::max(0, (int)gen.size() - 1);
        fprintf(stderr, "[runbare-lfm3-cuda] prompt=%zu (%.2f ms, %.1f tok/s) | output=%zu (%.2f ms, %.1f tok/s)\n",
                toks.size(), pfMs, (double)toks.size() / std::max(pfMs * 1e-3, 1e-6),
                gen.size(), decMs, decGen > 0 ? (double)decGen / std::max(decMs * 1e-3, 1e-6) : 0.0);
    }
    return 0;
}
