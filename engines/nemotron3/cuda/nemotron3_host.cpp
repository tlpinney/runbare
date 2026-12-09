// nemotron3_host.cpp - Open C++17 host engine for NVIDIA Nemotron-3 Super (120B-A12B NVFP4/FP8/BF16)
#include "nemotron3_cache.h"
#include "runbare_nemotron3_kernels.h"
#include "../../lfm2_moe/cuda/lfm2_tokenizer.h"
#include "../../lfm2_moe/cuda/lfm2_ipc.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct LinearRef {
    uint32_t kind = 0; // 0=BF16, 1=FP8, 2=NVFP4
    float scale = 1.0f;
    const void* w = nullptr;
    const void* s = nullptr;
};

struct StackedMoERef {
    const void* w = nullptr;
    const void* s = nullptr;
    const float* s2 = nullptr;
};

struct LayerWeights {
    char type = 0; // 'M', 'E', '*'
    const void* norm = nullptr;

    // Mamba-2 ('M')
    LinearRef in_proj, out_proj;
    const void* conv_w = nullptr;
    const void* conv_b = nullptr;
    const void* A_log = nullptr;
    const void* D = nullptr;
    const void* dt_bias = nullptr;
    const void* m_norm = nullptr;

    // LatentMoE ('E')
    const void* gate_w = nullptr;
    const float* gate_bias = nullptr;
    LinearRef fc1, fc2, sh_up, sh_dn;
    StackedMoERef moe_up, moe_dn;

    // NoPE GQA ('*')
    LinearRef q_proj, k_proj, v_proj, o_proj;
};

static inline void run_linear(const LinearRef& lin, const void* x, void* y,
                              uint32_t B, uint32_t N, uint32_t K) {
    if (lin.kind == nem3_cache::KIND_BF16) {
        rb_nem3_linear_bf16(lin.w, x, y, B, N, K);
    } else if (lin.kind == nem3_cache::KIND_FP8) {
        rb_nem3_linear_fp8(lin.w, lin.scale, x, y, B, N, K);
    } else {
        rb_nem3_linear_nvfp4(lin.w, lin.s, lin.scale, x, y, B, N, K);
    }
}

struct Nemotron3Engine {
    static constexpr uint32_t NLAYERS = 88;
    static constexpr uint32_t D = 4096;
    static constexpr uint32_t V = 131072;
    static constexpr uint32_t MAMBA_H = 128;
    static constexpr uint32_t MAMBA_P = 64;
    static constexpr uint32_t MAMBA_N = 128;
    static constexpr uint32_t MAMBA_G = 8;
    static constexpr uint32_t MAMBA_D_INNER = 8192;
    static constexpr uint32_t MAMBA_CONV_DIM = 10240;
    static constexpr uint32_t MAMBA_CONV_K = 4;
    static constexpr uint32_t MAMBA_IN_DIM = 18560;
    static constexpr uint32_t MOE_E = 512;
    static constexpr uint32_t MOE_TOPK = 22;
    static constexpr uint32_t MOE_L = 1024;
    static constexpr uint32_t MOE_I = 2688;
    static constexpr uint32_t MOE_SH_I = 5376;
    static constexpr uint32_t ATTN_HQ = 32;
    static constexpr uint32_t ATTN_HKV = 2;
    static constexpr uint32_t ATTN_HD = 128;
    static constexpr uint32_t MAX_B = 128;
    static constexpr uint32_t NUM_LM_TG = 256;
    static constexpr float    EPS = 1e-5f;
    static constexpr float    DT_MIN = 0.001f;
    static constexpr float    MOE_SCALE = 5.0f;
    static constexpr int32_t  eosId = 2; // <|im_end|>

    uint8_t* weightPool = nullptr;
    size_t weightBytes = 0;

    const void* embedW = nullptr;
    const void* normFW = nullptr;
    LinearRef lmHead;
    LayerWeights layers[NLAYERS];
    int mambaIdx[NLAYERS];
    int attnIdx[NLAYERS];
    uint32_t numMamba = 0, numAttn = 0;

    // Persistent states
    std::vector<void*> convStates;   // [numMamba] BF16 [10240 * 3]
    std::vector<float*> ssmStates;   // [numMamba] F32  [128 * 64 * 128]
    std::vector<void*> kCaches;      // [numAttn]  BF16 [ctxCap * 2 * 128]
    std::vector<void*> vCaches;      // [numAttn]  BF16 [ctxCap * 2 * 128]
    uint32_t ctxCap = 8192;
    uint32_t pos = 0;

    // Scratch buffers
    int32_t* d_ids = nullptr;
    void* d_H = nullptr;        // [MAX_B, D] BF16
    void* d_norm = nullptr;     // [MAX_B, D] BF16
    void* d_delta = nullptr;    // [MAX_B, D] BF16
    void* d_m_in = nullptr;     // [MAX_B, 18560] BF16
    void* d_m_xbc = nullptr;    // [MAX_B, 10240] BF16
    void* d_m_ytmp = nullptr;   // [MAX_B, 8192] F32
    void* d_m_y = nullptr;      // [MAX_B, 8192] BF16
    void* d_z = nullptr;        // [MAX_B, 1024] BF16
    void* d_z_out = nullptr;    // [MAX_B, 1024] BF16
    void* d_moe_inter = nullptr;// [MAX_B * 22 * 2688] BF16
    void* d_sh_inter = nullptr; // [MAX_B * 5376] BF16
    void* d_sh_out = nullptr;   // [MAX_B * 4096] BF16
    int32_t* d_topk_ids = nullptr;
    float*   d_topk_wts = nullptr;
    void* d_q = nullptr;        // [MAX_B, 4096] BF16
    void* d_k = nullptr;        // [MAX_B, 256] BF16
    void* d_v = nullptr;        // [MAX_B, 256] BF16
    void* d_ao = nullptr;       // [MAX_B, 4096] BF16
    float*   d_partVal = nullptr;
    int32_t* d_partIdx = nullptr;
    int32_t* d_outIds = nullptr;

    bool init(const std::string& cachePath, uint32_t ctx) {
        ctxCap = ctx;
        int fd = open(cachePath.c_str(), O_RDONLY);
        if (fd < 0) { perror(cachePath.c_str()); return false; }

        nem3_cache::FileHeader hdr{};
        if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
            fprintf(stderr, "[nemotron3] failed to read header\n");
            close(fd);
            return false;
        }
        if (memcmp(hdr.magic, nem3_cache::MAGIC, 8) != 0 || hdr.version != nem3_cache::VERSION) {
            fprintf(stderr, "[nemotron3] invalid cache magic/version\n");
            close(fd);
            return false;
        }
        std::vector<nem3_cache::TensorEntry> entries(hdr.num_entries);
        size_t ebytes = entries.size() * sizeof(nem3_cache::TensorEntry);
        if (pread(fd, entries.data(), ebytes, sizeof(hdr)) != (ssize_t)ebytes) {
            fprintf(stderr, "[nemotron3] failed to read entry table\n");
            close(fd);
            return false;
        }

        weightBytes = hdr.data_total_bytes;
        weightPool = (uint8_t*)rb_nem3_alloc_managed(weightBytes);
        if (!weightPool) { close(fd); return false; }

        // 8-thread parallel pread directly into unified memory
        const int nThreads = 8;
        std::vector<std::thread> workers;
        size_t chunk = (weightBytes + nThreads - 1) / nThreads;
        for (int t = 0; t < nThreads; ++t) {
            size_t s = (size_t)t * chunk;
            size_t e = std::min(s + chunk, weightBytes);
            if (s >= e) break;
            workers.emplace_back([&, s, e]() {
                size_t off = s;
                while (off < e) {
                    size_t want = std::min((size_t)(16 * 1024 * 1024), e - off);
                    ssize_t n = pread(fd, weightPool + off, want, (off_t)(hdr.data_base_offset + off));
                    if (n <= 0) break;
                    off += (size_t)n;
                }
            });
        }
        for (auto& w : workers) w.join();
        close(fd);

        std::unordered_map<std::string, nem3_cache::TensorEntry> emap;
        emap.reserve(entries.size() * 2);
        for (const auto& e : entries) emap[e.name] = e;

        auto get_raw = [&](const std::string& name) -> const void* {
            return weightPool + emap.at(name).data_offset;
        };
        auto get_lin = [&](const std::string& name) -> LinearRef {
            const auto& e = emap.at(name);
            LinearRef r;
            r.kind = e.kind;
            r.scale = e.scale;
            r.w = weightPool + e.data_offset;
            r.s = (e.scale_bytes > 0) ? (weightPool + e.scale_offset) : nullptr;
            return r;
        };
        auto get_moe = [&](const std::string& name) -> StackedMoERef {
            const auto& e = emap.at(name);
            StackedMoERef r;
            r.w = weightPool + e.data_offset;
            r.s = weightPool + e.scale_offset;
            r.s2 = (const float*)(weightPool + e.s2_offset);
            return r;
        };

        embedW = get_raw("embed");
        normFW = get_raw("norm_f");
        lmHead = get_lin("lm_head");

        numMamba = 0; numAttn = 0;
        for (uint32_t l = 0; l < NLAYERS; ++l) {
            std::string p = "L" + std::to_string(l) + ".";
            char ty = hdr.pattern[l];
            layers[l].type = ty;
            layers[l].norm = get_raw(p + "norm");
            mambaIdx[l] = -1;
            attnIdx[l] = -1;
            if (ty == 'M') {
                mambaIdx[l] = (int)numMamba++;
                layers[l].in_proj  = get_lin(p + "in_proj");
                layers[l].out_proj = get_lin(p + "out_proj");
                layers[l].conv_w   = get_raw(p + "conv_w");
                layers[l].conv_b   = get_raw(p + "conv_b");
                layers[l].A_log    = get_raw(p + "A_log");
                layers[l].D        = get_raw(p + "D");
                layers[l].dt_bias  = get_raw(p + "dt_bias");
                layers[l].m_norm   = get_raw(p + "m_norm");
            } else if (ty == 'E') {
                layers[l].gate_w    = get_raw(p + "gate_w");
                layers[l].gate_bias = (const float*)get_raw(p + "gate_bias");
                layers[l].fc1       = get_lin(p + "fc1");
                layers[l].fc2       = get_lin(p + "fc2");
                layers[l].sh_up     = get_lin(p + "sh_up");
                layers[l].sh_dn     = get_lin(p + "sh_dn");
                layers[l].moe_up    = get_moe(p + "moe_up");
                layers[l].moe_dn    = get_moe(p + "moe_dn");
            } else if (ty == '*') {
                attnIdx[l] = (int)numAttn++;
                layers[l].q_proj = get_lin(p + "q_proj");
                layers[l].k_proj = get_lin(p + "k_proj");
                layers[l].v_proj = get_lin(p + "v_proj");
                layers[l].o_proj = get_lin(p + "o_proj");
            }
        }

        // Allocate persistent states
        convStates.resize(numMamba);
        ssmStates.resize(numMamba);
        for (uint32_t i = 0; i < numMamba; ++i) {
            convStates[i] = rb_nem3_alloc_device((size_t)MAMBA_CONV_DIM * (MAMBA_CONV_K - 1) * 2);
            ssmStates[i]  = (float*)rb_nem3_alloc_device((size_t)MAMBA_H * MAMBA_P * MAMBA_N * sizeof(float));
        }
        kCaches.resize(numAttn);
        vCaches.resize(numAttn);
        for (uint32_t i = 0; i < numAttn; ++i) {
            size_t kvb = (size_t)ctxCap * ATTN_HKV * ATTN_HD * 2;
            kCaches[i] = rb_nem3_alloc_device(kvb);
            vCaches[i] = rb_nem3_alloc_device(kvb);
        }

        // Allocate scratch buffers
        d_ids       = (int32_t*)rb_nem3_alloc_device(MAX_B * sizeof(int32_t));
        d_H         = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_norm      = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_delta     = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_m_in      = rb_nem3_alloc_device((size_t)MAX_B * MAMBA_IN_DIM * 2);
        d_m_xbc     = rb_nem3_alloc_device((size_t)MAX_B * MAMBA_CONV_DIM * 2);
        d_m_ytmp    = rb_nem3_alloc_device((size_t)MAX_B * MAMBA_D_INNER * sizeof(float));
        d_m_y       = rb_nem3_alloc_device((size_t)MAX_B * MAMBA_D_INNER * 2);
        d_z         = rb_nem3_alloc_device((size_t)MAX_B * MOE_L * 2);
        d_z_out     = rb_nem3_alloc_device((size_t)MAX_B * MOE_L * 2);
        d_moe_inter = rb_nem3_alloc_device((size_t)MAX_B * MOE_TOPK * MOE_I * 2);
        d_sh_inter  = rb_nem3_alloc_device((size_t)MAX_B * MOE_SH_I * 2);
        d_sh_out    = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_topk_ids  = (int32_t*)rb_nem3_alloc_device((size_t)MAX_B * MOE_TOPK * sizeof(int32_t));
        d_topk_wts  = (float*)rb_nem3_alloc_device((size_t)MAX_B * MOE_TOPK * sizeof(float));
        d_q         = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_k         = rb_nem3_alloc_device((size_t)MAX_B * ATTN_HKV * ATTN_HD * 2);
        d_v         = rb_nem3_alloc_device((size_t)MAX_B * ATTN_HKV * ATTN_HD * 2);
        d_ao        = rb_nem3_alloc_device((size_t)MAX_B * D * 2);
        d_partVal   = (float*)rb_nem3_alloc_device((size_t)MAX_B * NUM_LM_TG * sizeof(float));
        d_partIdx   = (int32_t*)rb_nem3_alloc_device((size_t)MAX_B * NUM_LM_TG * sizeof(int32_t));
        d_outIds    = (int32_t*)rb_nem3_alloc_device((size_t)MAX_B * sizeof(int32_t));

        reset();
        return true;
    }

    void reset() {
        pos = 0;
        for (uint32_t i = 0; i < numMamba; ++i) {
            rb_nem3_memset(convStates[i], 0, (size_t)MAMBA_CONV_DIM * (MAMBA_CONV_K - 1) * 2);
            rb_nem3_memset(ssmStates[i],  0, (size_t)MAMBA_H * MAMBA_P * MAMBA_N * sizeof(float));
        }
        rb_nem3_sync();
    }

    int32_t forward_chunk(const std::vector<int32_t>& toks, bool computeLastLogit) {
        uint32_t B = (uint32_t)toks.size();
        rb_nem3_memcpy_h2d(d_ids, toks.data(), B * sizeof(int32_t));
        rb_nem3_embed_bf16(embedW, d_ids, d_H, B, D);

        for (uint32_t l = 0; l < NLAYERS; ++l) {
            const auto& lw = layers[l];
            rb_nem3_rmsnorm_bf16(d_H, lw.norm, d_norm, B, D, EPS);
            if (lw.type == 'M') {
                int mi = mambaIdx[l];
                run_linear(lw.in_proj, d_norm, d_m_in, B, MAMBA_IN_DIM, D);
                rb_nem3_mamba2_conv1d_silu(d_m_in, lw.conv_w, lw.conv_b, convStates[mi], d_m_xbc,
                                           B, MAMBA_IN_DIM, MAMBA_D_INNER, MAMBA_CONV_DIM, MAMBA_CONV_K);
                rb_nem3_mamba2_ssm_gated_norm(d_m_in, d_m_xbc, lw.A_log, lw.D, lw.dt_bias, lw.m_norm,
                                              ssmStates[mi], d_m_ytmp, d_m_y,
                                              B, MAMBA_IN_DIM, MAMBA_H, MAMBA_P, MAMBA_N, MAMBA_G,
                                              DT_MIN, EPS);
                run_linear(lw.out_proj, d_m_y, d_delta, B, D, MAMBA_D_INNER);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
            } else if (lw.type == 'E') {
                rb_nem3_router_topk(lw.gate_w, lw.gate_bias, d_norm, d_topk_ids, d_topk_wts,
                                    B, MOE_E, D, MOE_TOPK, MOE_SCALE);
                run_linear(lw.fc1, d_norm, d_z, B, MOE_L, D);
                rb_nem3_moe_up_relu2_nvfp4(lw.moe_up.w, lw.moe_up.s, lw.moe_up.s2,
                                           d_z, d_topk_ids, d_moe_inter, B, MOE_TOPK, MOE_I, MOE_L);
                rb_nem3_moe_down_accum_nvfp4(lw.moe_dn.w, lw.moe_dn.s, lw.moe_dn.s2,
                                             d_moe_inter, d_topk_ids, d_topk_wts, d_z_out,
                                             B, MOE_TOPK, MOE_L, MOE_I);
                run_linear(lw.fc2, d_z_out, d_delta, B, D, MOE_L);
                // Shared expert
                run_linear(lw.sh_up, d_norm, d_sh_inter, B, MOE_SH_I, D);
                rb_nem3_relu2_bf16(d_sh_inter, B * MOE_SH_I);
                run_linear(lw.sh_dn, d_sh_inter, d_sh_out, B, D, MOE_SH_I);
                rb_nem3_residual_add_bf16(d_delta, d_sh_out, B * D);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
            } else if (lw.type == '*') {
                int ai = attnIdx[l];
                run_linear(lw.q_proj, d_norm, d_q, B, D, D);
                run_linear(lw.k_proj, d_norm, d_k, B, ATTN_HKV * ATTN_HD, D);
                run_linear(lw.v_proj, d_norm, d_v, B, ATTN_HKV * ATTN_HD, D);
                rb_nem3_kv_append_bf16(d_k, d_v, kCaches[ai], vCaches[ai], pos, B, ATTN_HKV, ATTN_HD);
                rb_nem3_attn_nope_gqa_bf16(d_q, kCaches[ai], vCaches[ai], d_ao, pos, B, ATTN_HQ, ATTN_HKV, ATTN_HD);
                run_linear(lw.o_proj, d_ao, d_delta, B, D, D);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
            }
        }
        pos += B;

        if (!computeLastLogit) {
            rb_nem3_sync();
            return 0;
        }
        uint8_t* lastH = (uint8_t*)d_H + (size_t)(B - 1) * D * 2;
        rb_nem3_rmsnorm_bf16(lastH, normFW, d_norm, 1, D, EPS);
        if (lmHead.kind == nem3_cache::KIND_FP8) {
            rb_nem3_lm_head_fp8_argmax(lmHead.w, lmHead.scale, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
        } else {
            rb_nem3_lm_head_bf16_argmax(lmHead.w, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
        }
        rb_nem3_sync();
        int32_t out = 0;
        rb_nem3_memcpy_d2h(&out, d_outIds, sizeof(int32_t));
        return out;
    }

    int32_t prefill(const std::vector<int32_t>& toks, double& ms_out) {
        double t0 = now_ms();
        int32_t last = 0;
        for (size_t off = 0; off < toks.size(); off += MAX_B) {
            size_t end = std::min(off + (size_t)MAX_B, toks.size());
            std::vector<int32_t> chunk(toks.begin() + off, toks.begin() + end);
            last = forward_chunk(chunk, end == toks.size());
        }
        ms_out = now_ms() - t0;
        return last;
    }

    int32_t prefill_cached(const std::vector<int32_t>& toks, double& ms_out, size_t& cachedOut) {
        cachedOut = 0;
        reset();
        return prefill(toks, ms_out);
    }

    // Stub for lfm2_ipc generic template (native MTP speculative decode plugs in here!)
    std::vector<int32_t> draft_ngram(int32_t, int) const { return {}; }
    std::vector<int32_t> forward_chunk_ex(const std::vector<int32_t>& toks, bool computeLastLogit, bool, bool) {
        int32_t id = forward_chunk(toks, computeLastLogit);
        return {id};
    }
    void commit_conv_roll(const std::vector<int32_t>&) {}
};

int main(int argc, char** argv) {
    std::string cachePath, tokPath, prompt, unixSock;
    int benchN = 0, maxTokens = 128;
    uint32_t ctxCap = 8192;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--cache" || a == "--weights") && i + 1 < argc) cachePath = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokPath = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--unix-sock" && i + 1 < argc) unixSock = argv[++i];
        else if (a == "--bench" && i + 1 < argc) benchN = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) maxTokens = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctxCap = (uint32_t)atoi(argv[++i]);
    }
    if (cachePath.empty()) {
        fprintf(stderr, "Usage: runbare-nemotron3-cuda --cache <model.rbcache> [--tokenizer <tokenizer.json>] [--unix-sock <path> | --bench 512 | --prompt <text> --max-tokens 128] [--ctx 8192]\n");
        return 1;
    }

    char devName[256] = "CUDA GPU";
    rb_nem3_device_name(devName, sizeof(devName));

    double t0 = now_ms();
    Nemotron3Engine engine;
    if (!engine.init(cachePath, ctxCap)) return 1;
    double bootMs = now_ms() - t0;
    fprintf(stderr, "[runbare-nemotron3-cuda] Booted %.2f GiB cache on %s in %.1f ms (ctx=%u, M=%u, A=%u)\n",
            (double)engine.weightBytes / (1024.0 * 1024.0 * 1024.0),
            devName, bootMs, ctxCap, engine.numMamba, engine.numAttn);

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
        for (int s = 0; s < 5; ++s) cur = engine.forward_chunk({cur}, true);

        const int decSteps = 64;
        double td0 = now_ms();
        for (int s = 0; s < decSteps; ++s) cur = engine.forward_chunk({cur}, true);
        double decMs = now_ms() - td0;
        printf("[bench-decode] %d steps in %.2f ms (%.2f ms/tok, %.1f tok/s)\n",
               decSteps, decMs, decMs / decSteps, (double)decSteps / (decMs * 1e-3));
        return 0;
    }

    if (!unixSock.empty() && !tokPath.empty()) {
        Qwen4Tokenizer tok(tokPath);
        return lfm2_ipc::run_unix_ipc(engine, tok, unixSock, "<s>");
    }

    if (!prompt.empty() && !tokPath.empty()) {
        Qwen4Tokenizer tok(tokPath);
        std::string chat = "<s><|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        std::vector<int> enc = tok.encode(chat);
        std::vector<int32_t> promptIds(enc.begin(), enc.end());
        engine.reset();
        double pfMs = 0;
        int32_t cur = engine.prefill(promptIds, pfMs);
        double td0 = now_ms();
        int gen = 0;
        while (cur != Nemotron3Engine::eosId && gen < maxTokens) {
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
        fprintf(stderr, "[runbare-nemotron3-cuda] prompt=%zu (%.2f ms, %.1f tok/s) | decode=%d tok in %.2f ms (%.2f ms/tok, %.1f tok/s)\n",
                promptIds.size(), pfMs, (double)promptIds.size() / std::max(pfMs * 1e-3, 1e-6),
                gen, decMs, decGen > 0 ? decMs / decGen : 0.0, decGen > 0 ? (double)decGen / (decMs * 1e-3) : 0.0);
    }
    return 0;
}
