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
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
    uint32_t kind = nem3_cache::KIND_NVFP4;
    const void* w = nullptr;
    const void* s = nullptr;
    const float* s2 = nullptr;
    bool on_mmap = false;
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

    // Persistent states (5-slot zero-copy ring per Mamba-2 layer for B<=4 MTP verify rollback!)
    static constexpr uint32_t RING_SLOTS = 5;
    std::vector<void*> convRing;     // [numMamba * 5] BF16 [10240 * 3]
    std::vector<float*> ssmRing;     // [numMamba * 5] F32  [128 * 64 * 128]
    std::vector<uint32_t> curSlot;   // [numMamba] active slot in [0..4]
    std::vector<void*> kCaches;      // [numAttn]  BF16 [ctxCap * 2 * 128]
    std::vector<void*> vCaches;      // [numAttn]  BF16 [ctxCap * 2 * 128]
    uint32_t ctxCap = 8192;
    uint32_t pos = 0;

    // Optional native MTP sidecar (mtp.layers.0 '*' + mtp.layers.1 'E')
    bool hasMtp = false;
    int draftK = 0;
    uint8_t* mtpPool = nullptr;
    size_t mtpBytes = 0;
    struct MtpWeights {
        const void* enorm = nullptr;
        const void* hnorm = nullptr;
        LinearRef eh_proj;
        const void* l0_norm = nullptr;
        LinearRef l0_q, l0_k, l0_v, l0_o;
        const void* l1_norm = nullptr;
        const void* l1_fnorm = nullptr;
        const void* l1_gate_w = nullptr;
        const float* l1_gate_bias = nullptr;
        LinearRef l1_fc1, l1_fc2, l1_sh_up, l1_sh_dn;
        StackedMoERef l1_moe_up, l1_moe_dn;
    } mtp;
    void* mtpKCache = nullptr;
    void* mtpVCache = nullptr;
    uint32_t mtpPos = 0;
    void* d_lastH = nullptr;    // [1, D] BF16 (backbone hidden state for MTP)
    void* d_mtp_e = nullptr;    // [1, D] BF16
    void* d_mtp_en = nullptr;   // [1, D] BF16
    void* d_mtp_hn = nullptr;   // [1, D] BF16
    void* d_mtp_eh = nullptr;   // [1, 2*D] BF16
    void* d_mtp_h = nullptr;    // [1, D] BF16
    uint64_t totalDrafted = 0, totalAccepted = 0;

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

    // Reusable managed staging buffer for any MoE layers spilled onto mmap (eliminates HMM page faults!)
    static constexpr uint32_t STAGE_MAX_EX = 88; // up to B=4 * 22 active experts
    uint8_t* d_stage_up_w = nullptr;
    uint8_t* d_stage_up_s = nullptr;
    float*   d_stage_up_s2 = nullptr;
    uint8_t* d_stage_dn_w = nullptr;
    uint8_t* d_stage_dn_s = nullptr;
    float*   d_stage_dn_s2 = nullptr;
    int32_t* d_stage_ids = nullptr;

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
        // Budget-aware hybrid loader:
        // Put as much of the cache as fits in (MemAvailable - 5 GiB) into cudaMallocManaged
        // via 8-thread pread (full 273 GB/s GB10 bandwidth, zero HMM page faults!), and fall
        // back to file-backed mmap only for any tail bytes that exceed current free RAM!
        size_t memAvailBytes = 0;
        if (FILE* mf = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof(line), mf)) {
                unsigned long long kb = 0;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    memAvailBytes = (size_t)kb * 1024ULL;
                    break;
                }
            }
            fclose(mf);
        }
        const size_t safetyMargin = 4ULL * 1024 * 1024 * 1024;
        size_t managedBudget = (memAvailBytes > safetyMargin) ? (memAvailBytes - safetyMargin) : 0;

        struct stat st{};
        fstat(fd, &st);
        void* mapped = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) { perror("mmap"); close(fd); return false; }
        madvise(mapped, (size_t)st.st_size, MADV_HUGEPAGE);
        uint8_t* mmapData = (uint8_t*)rb_nem3_register_host((uint8_t*)mapped + hdr.data_base_offset, weightBytes);

        // Compute how many bytes from offset 0 fit in managedBudget (rounded down to 64B)
        size_t managedBytes = std::min(weightBytes, managedBudget) & ~63ULL;
        uint8_t* managedPool = nullptr;
        if (managedBytes > 0) {
            managedPool = (uint8_t*)rb_nem3_alloc_managed(managedBytes);
            if (managedPool) {
                const int nThreads = 8;
                std::vector<std::thread> workers;
                size_t chunk = (managedBytes + nThreads - 1) / nThreads;
                for (int t = 0; t < nThreads; ++t) {
                    size_t s = (size_t)t * chunk;
                    size_t e = std::min(s + chunk, managedBytes);
                    if (s >= e) break;
                    workers.emplace_back([&, s, e]() {
                        size_t off = s;
                        while (off < e) {
                            size_t want = std::min((size_t)(16 * 1024 * 1024), e - off);
                            ssize_t n = pread(fd, managedPool + off, want, (off_t)(hdr.data_base_offset + off));
                            if (n <= 0) break;
                            off += (size_t)n;
                        }
                    });
                }
                for (auto& w : workers) w.join();
            } else {
                managedBytes = 0;
            }
        }
        close(fd);
        fprintf(stderr, "[runbare-nemotron3-cuda] RAM budget: avail=%.1f GiB -> managed=%.2f GiB + mmap=%.2f GiB\n",
                (double)memAvailBytes / (1024.0 * 1024.0 * 1024.0),
                (double)managedBytes / (1024.0 * 1024.0 * 1024.0),
                (double)(weightBytes - managedBytes) / (1024.0 * 1024.0 * 1024.0));

        auto ptr_at = [&](uint64_t off, uint64_t len) -> const void* {
            if (managedPool && off + len <= managedBytes) return managedPool + off;
            return mmapData + off;
        };

        std::unordered_map<std::string, nem3_cache::TensorEntry> emap;
        emap.reserve(entries.size() * 2);
        for (const auto& e : entries) emap[e.name] = e;

        auto get_raw = [&](const std::string& name) -> const void* {
            const auto& e = emap.at(name);
            return ptr_at(e.data_offset, e.data_bytes);
        };
        auto get_lin = [&](const std::string& name) -> LinearRef {
            const auto& e = emap.at(name);
            LinearRef r;
            r.kind = e.kind;
            r.scale = e.scale;
            r.w = ptr_at(e.data_offset, e.data_bytes);
            r.s = (e.scale_bytes > 0) ? ptr_at(e.scale_offset, e.scale_bytes) : nullptr;
            return r;
        };
        auto get_moe = [&](const std::string& name) -> StackedMoERef {
            const auto& e = emap.at(name);
            StackedMoERef r;
            r.kind = e.kind;
            r.w = ptr_at(e.data_offset, e.data_bytes);
            r.s = ptr_at(e.scale_offset, e.scale_bytes);
            r.s2 = (const float*)ptr_at(e.s2_offset, e.s2_bytes);
            r.on_mmap = !(managedPool && (e.s2_offset + e.s2_bytes <= managedBytes));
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

        // Allocate persistent states (1 slot initially; slots 1..4 allocated only if --mtp is loaded!)
        convRing.assign((size_t)numMamba * RING_SLOTS, nullptr);
        ssmRing.assign((size_t)numMamba * RING_SLOTS, nullptr);
        curSlot.assign(numMamba, 0);
        for (uint32_t i = 0; i < numMamba; ++i) {
            convRing[(size_t)i * RING_SLOTS] = rb_nem3_alloc_device((size_t)MAMBA_CONV_DIM * (MAMBA_CONV_K - 1) * 2);
            ssmRing[(size_t)i * RING_SLOTS]  = (float*)rb_nem3_alloc_device((size_t)MAMBA_H * MAMBA_P * MAMBA_N * sizeof(float));
        }
        kCaches.resize(numAttn);
        vCaches.resize(numAttn);
        for (uint32_t i = 0; i < numAttn; ++i) {
            size_t kvb = (size_t)ctxCap * ATTN_HKV * ATTN_HD * 2;
            kCaches[i] = rb_nem3_alloc_device(kvb);
            vCaches[i] = rb_nem3_alloc_device(kvb);
        }
        d_lastH = rb_nem3_alloc_device((size_t)D * 2);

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

        // Allocate reusable managed staging buffers (~260 MB for up to 88 unique experts, zero HMM faults!)
        d_stage_up_w  = (uint8_t*)rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * MOE_I * (MOE_L / 2));
        d_stage_up_s  = (uint8_t*)rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * MOE_I * (MOE_L / 16));
        d_stage_up_s2 = (float*)  rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * sizeof(float));
        d_stage_dn_w  = (uint8_t*)rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * MOE_L * (MOE_I / 2));
        d_stage_dn_s  = (uint8_t*)rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * MOE_L * (MOE_I / 16));
        d_stage_dn_s2 = (float*)  rb_nem3_alloc_managed((size_t)STAGE_MAX_EX * sizeof(float));
        d_stage_ids   = (int32_t*)rb_nem3_alloc_device((size_t)MAX_B * MOE_TOPK * sizeof(int32_t));

        reset();
        return true;
    }

    bool init_mtp(const std::string& mtpPath, int k) {
        int fd = open(mtpPath.c_str(), O_RDONLY);
        if (fd < 0) { perror(mtpPath.c_str()); return false; }
        nem3_cache::FileHeader hdr{};
        if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) ||
            memcmp(hdr.magic, nem3_cache::MAGIC, 8) != 0) {
            close(fd); return false;
        }
        std::vector<nem3_cache::TensorEntry> entries(hdr.num_entries);
        size_t ebytes = entries.size() * sizeof(nem3_cache::TensorEntry);
        if (pread(fd, entries.data(), ebytes, sizeof(hdr)) != (ssize_t)ebytes) {
            close(fd); return false;
        }
        mtpBytes = hdr.data_total_bytes;
        mtpPool = (uint8_t*)rb_nem3_alloc_managed(mtpBytes);
        if (!mtpPool) { close(fd); return false; }
        size_t off = 0;
        while (off < mtpBytes) {
            size_t want = std::min((size_t)(16 * 1024 * 1024), mtpBytes - off);
            ssize_t n = pread(fd, mtpPool + off, want, (off_t)(hdr.data_base_offset + off));
            if (n <= 0) break;
            off += (size_t)n;
        }
        close(fd);

        std::unordered_map<std::string, nem3_cache::TensorEntry> emap;
        for (const auto& e : entries) emap[e.name] = e;
        auto get_raw = [&](const std::string& n) -> const void* { return mtpPool + emap.at(n).data_offset; };
        auto get_lin = [&](const std::string& n) -> LinearRef {
            const auto& e = emap.at(n);
            return {e.kind, e.scale, mtpPool + e.data_offset, e.scale_bytes ? mtpPool + e.scale_offset : nullptr};
        };
        auto get_moe = [&](const std::string& n) -> StackedMoERef {
            const auto& e = emap.at(n);
            return {e.kind, mtpPool + e.data_offset, mtpPool + e.scale_offset, (const float*)(mtpPool + e.s2_offset), false};
        };

        mtp.enorm = get_raw("mtp.enorm");
        mtp.hnorm = get_raw("mtp.hnorm");
        mtp.eh_proj = get_lin("mtp.eh_proj");
        mtp.l0_norm = get_raw("mtp.L0.norm");
        mtp.l0_q = get_lin("mtp.L0.q_proj");
        mtp.l0_k = get_lin("mtp.L0.k_proj");
        mtp.l0_v = get_lin("mtp.L0.v_proj");
        mtp.l0_o = get_lin("mtp.L0.o_proj");
        mtp.l1_norm = get_raw("mtp.L1.norm");
        mtp.l1_fnorm = get_raw("mtp.L1.fnorm");
        mtp.l1_gate_w = get_raw("mtp.L1.gate_w");
        mtp.l1_gate_bias = (const float*)get_raw("mtp.L1.gate_bias");
        mtp.l1_fc1 = get_lin("mtp.L1.fc1");
        mtp.l1_fc2 = get_lin("mtp.L1.fc2");
        mtp.l1_sh_up = get_lin("mtp.L1.sh_up");
        mtp.l1_sh_dn = get_lin("mtp.L1.sh_dn");
        mtp.l1_moe_up = get_moe("mtp.L1.moe_up");
        mtp.l1_moe_dn = get_moe("mtp.L1.moe_dn");

        size_t kvb = (size_t)ctxCap * ATTN_HKV * ATTN_HD * 2;
        mtpKCache = rb_nem3_alloc_device(kvb);
        mtpVCache = rb_nem3_alloc_device(kvb);
        d_mtp_e  = rb_nem3_alloc_device((size_t)D * 2);
        d_mtp_en = rb_nem3_alloc_device((size_t)D * 2);
        d_mtp_hn = rb_nem3_alloc_device((size_t)D * 2);
        d_mtp_eh = rb_nem3_alloc_device((size_t)2 * D * 2);
        d_mtp_h  = rb_nem3_alloc_device((size_t)D * 2);
        // Allocate extra 4 Mamba-2 ring slots for zero-copy MTP verify rollback
        for (uint32_t i = 0; i < numMamba; ++i) {
            for (uint32_t s = 1; s < RING_SLOTS; ++s) {
                convRing[(size_t)i * RING_SLOTS + s] = rb_nem3_alloc_device((size_t)MAMBA_CONV_DIM * (MAMBA_CONV_K - 1) * 2);
                ssmRing[(size_t)i * RING_SLOTS + s]  = (float*)rb_nem3_alloc_device((size_t)MAMBA_H * MAMBA_P * MAMBA_N * sizeof(float));
            }
        }
        hasMtp = true;
        draftK = std::max(0, std::min(3, k));
        return true;
    }

    void reset() {
        pos = 0;
        mtpPos = 0;
        curSlot.assign(numMamba, 0);
        for (uint32_t i = 0; i < numMamba; ++i) {
            rb_nem3_memset(convRing[(size_t)i * RING_SLOTS], 0, (size_t)MAMBA_CONV_DIM * (MAMBA_CONV_K - 1) * 2);
            rb_nem3_memset(ssmRing[(size_t)i * RING_SLOTS],  0, (size_t)MAMBA_H * MAMBA_P * MAMBA_N * sizeof(float));
        }
        rb_nem3_sync();
    }

    void run_moe_routed(const LayerWeights& lw, uint32_t B) {
        if (!lw.moe_up.on_mmap && !lw.moe_dn.on_mmap) {
            if (lw.moe_up.kind == nem3_cache::KIND_Q3_32) {
                rb_nem3_moe_up_relu2_q3(lw.moe_up.w, lw.moe_up.s, lw.moe_up.s2,
                                        d_z, d_topk_ids, d_moe_inter, B, MOE_TOPK, MOE_I, MOE_L);
                rb_nem3_moe_down_accum_q3(lw.moe_dn.w, lw.moe_dn.s, lw.moe_dn.s2,
                                          d_moe_inter, d_topk_ids, d_topk_wts, d_z_out,
                                          B, MOE_TOPK, MOE_L, MOE_I);
            } else {
                rb_nem3_moe_up_relu2_nvfp4(lw.moe_up.w, lw.moe_up.s, lw.moe_up.s2,
                                           d_z, d_topk_ids, d_moe_inter, B, MOE_TOPK, MOE_I, MOE_L);
                rb_nem3_moe_down_accum_nvfp4(lw.moe_dn.w, lw.moe_dn.s, lw.moe_dn.s2,
                                             d_moe_inter, d_topk_ids, d_topk_wts, d_z_out,
                                             B, MOE_TOPK, MOE_L, MOE_I);
            }
            return;
        }
        // Spilled MoE layer: stage ONLY active unique experts from Linux page cache into managed buffer!
        // Process in micro-batches of <= 4 tokens so unique active experts <= 88 (STAGE_MAX_EX).
        rb_nem3_sync();
        std::vector<int32_t> h_ids((size_t)B * MOE_TOPK);
        rb_nem3_memcpy_d2h(h_ids.data(), d_topk_ids, h_ids.size() * sizeof(int32_t));

        const size_t up_w_e = (size_t)MOE_I * (MOE_L / 2);
        const size_t up_s_e = (size_t)MOE_I * (MOE_L / 16);
        const size_t dn_w_e = (size_t)MOE_L * (MOE_I / 2);
        const size_t dn_s_e = (size_t)MOE_L * (MOE_I / 16);

        for (uint32_t b0 = 0; b0 < B; b0 += 4) {
            uint32_t bm = std::min(4u, B - b0);
            int32_t ex_to_slot[MOE_E];
            memset(ex_to_slot, -1, sizeof(ex_to_slot));
            std::vector<int32_t> unique_ex;
            unique_ex.reserve(bm * MOE_TOPK);
            std::vector<int32_t> remapped((size_t)bm * MOE_TOPK);
            for (uint32_t i = 0; i < bm * MOE_TOPK; ++i) {
                int32_t e = h_ids[(size_t)b0 * MOE_TOPK + i];
                int32_t sl = ex_to_slot[e];
                if (sl < 0) {
                    sl = (int32_t)unique_ex.size();
                    ex_to_slot[e] = sl;
                    unique_ex.push_back(e);
                }
                remapped[i] = sl;
            }
            const size_t nU = unique_ex.size();
            const int nT = std::min((int)nU, 8);
            std::vector<std::thread> ths;
            ths.reserve(nT);
            for (int t = 0; t < nT; ++t) {
                ths.emplace_back([&, t]() {
                    for (size_t u = (size_t)t; u < nU; u += (size_t)nT) {
                        int32_t e = unique_ex[u];
                        memcpy(d_stage_up_w + u * up_w_e, (const uint8_t*)lw.moe_up.w + (size_t)e * up_w_e, up_w_e);
                        memcpy(d_stage_up_s + u * up_s_e, (const uint8_t*)lw.moe_up.s + (size_t)e * up_s_e, up_s_e);
                        d_stage_up_s2[u] = lw.moe_up.s2[e];
                        memcpy(d_stage_dn_w + u * dn_w_e, (const uint8_t*)lw.moe_dn.w + (size_t)e * dn_w_e, dn_w_e);
                        memcpy(d_stage_dn_s + u * dn_s_e, (const uint8_t*)lw.moe_dn.s + (size_t)e * dn_s_e, dn_s_e);
                        d_stage_dn_s2[u] = lw.moe_dn.s2[e];
                    }
                });
            }
            for (auto& th : ths) th.join();
            rb_nem3_memcpy_h2d(d_stage_ids, remapped.data(), remapped.size() * sizeof(int32_t));
            rb_nem3_moe_up_relu2_nvfp4(d_stage_up_w, d_stage_up_s, d_stage_up_s2,
                                       (const uint8_t*)d_z + (size_t)b0 * MOE_L * 2, d_stage_ids, d_moe_inter,
                                       bm, MOE_TOPK, MOE_I, MOE_L);
            rb_nem3_moe_down_accum_nvfp4(d_stage_dn_w, d_stage_dn_s, d_stage_dn_s2,
                                         d_moe_inter, d_stage_ids, d_topk_wts + (size_t)b0 * MOE_TOPK,
                                         (uint8_t*)d_z_out + (size_t)b0 * MOE_L * 2,
                                         bm, MOE_TOPK, MOE_L, MOE_I);
            rb_nem3_sync();
        }
    }

    int32_t forward_chunk(const std::vector<int32_t>& toks, bool computeLastLogit, bool profile = false) {
        uint32_t B = (uint32_t)toks.size();
        rb_nem3_memcpy_h2d(d_ids, toks.data(), B * sizeof(int32_t));
        rb_nem3_embed_bf16(embedW, d_ids, d_H, B, D);

        double t_mamba = 0, t_moe_routed = 0, t_moe_shared = 0, t_attn = 0, t_last_moe = 0;
        for (uint32_t l = 0; l < NLAYERS; ++l) {
            const auto& lw = layers[l];
            double tl0 = profile ? (rb_nem3_sync(), now_ms()) : 0.0;
            rb_nem3_rmsnorm_bf16(d_H, lw.norm, d_norm, B, D, EPS);
            if (lw.type == 'M') {
                int mi = mambaIdx[l];
                size_t si = (size_t)mi * RING_SLOTS + curSlot[mi];
                run_linear(lw.in_proj, d_norm, d_m_in, B, MAMBA_IN_DIM, D);
                rb_nem3_mamba2_conv1d_silu(d_m_in, lw.conv_w, lw.conv_b, convRing[si], d_m_xbc,
                                           B, MAMBA_IN_DIM, MAMBA_D_INNER, MAMBA_CONV_DIM, MAMBA_CONV_K);
                rb_nem3_mamba2_ssm_gated_norm(d_m_in, d_m_xbc, lw.A_log, lw.D, lw.dt_bias, lw.m_norm,
                                              ssmRing[si], d_m_ytmp, d_m_y,
                                              B, MAMBA_IN_DIM, MAMBA_H, MAMBA_P, MAMBA_N, MAMBA_G,
                                              DT_MIN, EPS);
                run_linear(lw.out_proj, d_m_y, d_delta, B, D, MAMBA_D_INNER);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
                if (profile) { rb_nem3_sync(); t_mamba += now_ms() - tl0; }
            } else if (lw.type == 'E') {
                rb_nem3_router_topk(lw.gate_w, lw.gate_bias, d_norm, d_topk_ids, d_topk_wts,
                                    B, MOE_E, D, MOE_TOPK, MOE_SCALE);
                run_linear(lw.fc1, d_norm, d_z, B, MOE_L, D);
                run_moe_routed(lw, B);
                run_linear(lw.fc2, d_z_out, d_delta, B, D, MOE_L);
                double tm1 = profile ? (rb_nem3_sync(), now_ms()) : 0.0;
                if (profile) {
                    double dt = tm1 - tl0;
                    t_moe_routed += dt;
                    if (l >= 85) t_last_moe += dt;
                }
                run_linear(lw.sh_up, d_norm, d_sh_inter, B, MOE_SH_I, D);
                rb_nem3_relu2_bf16(d_sh_inter, B * MOE_SH_I);
                run_linear(lw.sh_dn, d_sh_inter, d_sh_out, B, D, MOE_SH_I);
                rb_nem3_residual_add_bf16(d_delta, d_sh_out, B * D);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
                if (profile) { rb_nem3_sync(); t_moe_shared += now_ms() - tm1; }
            } else if (lw.type == '*') {
                int ai = attnIdx[l];
                run_linear(lw.q_proj, d_norm, d_q, B, D, D);
                run_linear(lw.k_proj, d_norm, d_k, B, ATTN_HKV * ATTN_HD, D);
                run_linear(lw.v_proj, d_norm, d_v, B, ATTN_HKV * ATTN_HD, D);
                rb_nem3_kv_append_bf16(d_k, d_v, kCaches[ai], vCaches[ai], pos, B, ATTN_HKV, ATTN_HD);
                rb_nem3_attn_nope_gqa_bf16(d_q, kCaches[ai], vCaches[ai], d_ao, pos, B, ATTN_HQ, ATTN_HKV, ATTN_HD);
                run_linear(lw.o_proj, d_ao, d_delta, B, D, D);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
                if (profile) { rb_nem3_sync(); t_attn += now_ms() - tl0; }
            }
        }
        pos += B;

        if (!computeLastLogit) {
            rb_nem3_sync();
            return 0;
        }
        double tlm0 = profile ? (rb_nem3_sync(), now_ms()) : 0.0;
        uint8_t* lastH = (uint8_t*)d_H + (size_t)(B - 1) * D * 2;
        if (hasMtp) rb_nem3_memcpy_d2d(d_lastH, lastH, (size_t)D * 2);
        rb_nem3_rmsnorm_bf16(lastH, normFW, d_norm, 1, D, EPS);
        if (lmHead.kind == nem3_cache::KIND_FP8) {
            rb_nem3_lm_head_fp8_argmax(lmHead.w, lmHead.scale, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
        } else {
            rb_nem3_lm_head_bf16_argmax(lmHead.w, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
        }
        rb_nem3_sync();
        if (profile) {
            double t_lm = now_ms() - tlm0;
            fprintf(stderr, "[profile B=%u] Mamba(40)=%.2f ms | MoE_routed(40)=%.2f ms (L85..87=%.2f ms) | MoE_shared(40)=%.2f ms | Attn(8)=%.2f ms | LMHead=%.2f ms | SUM=%.2f ms\n",
                    B, t_mamba, t_moe_routed, t_last_moe, t_moe_shared, t_attn, t_lm,
                    t_mamba + t_moe_routed + t_moe_shared + t_attn + t_lm);
        }
        int32_t out = 0;
        rb_nem3_memcpy_d2h(&out, d_outIds, sizeof(int32_t));
        return out;
    }

    // Speculative verify: runs B<=4 tokens, writes post-step Mamba states into alt ring slots,
    // returns all B predicted next tokens. Call commit_verify(acceptedCount) to pointer-swap!
    std::vector<int32_t> forward_verify(const std::vector<int32_t>& toks) {
        uint32_t B = (uint32_t)toks.size();
        rb_nem3_memcpy_h2d(d_ids, toks.data(), B * sizeof(int32_t));
        rb_nem3_embed_bf16(embedW, d_ids, d_H, B, D);

        for (uint32_t l = 0; l < NLAYERS; ++l) {
            const auto& lw = layers[l];
            rb_nem3_rmsnorm_bf16(d_H, lw.norm, d_norm, B, D, EPS);
            if (lw.type == 'M') {
                int mi = mambaIdx[l];
                uint32_t cs = curSlot[mi];
                void* convOuts[4];
                float* ssmOuts[4];
                for (uint32_t t = 0; t < B; ++t) {
                    uint32_t ns = (cs + 1 + t) % RING_SLOTS;
                    convOuts[t] = convRing[(size_t)mi * RING_SLOTS + ns];
                    ssmOuts[t]  = ssmRing[(size_t)mi * RING_SLOTS + ns];
                }
                run_linear(lw.in_proj, d_norm, d_m_in, B, MAMBA_IN_DIM, D);
                rb_nem3_mamba2_conv1d_silu_roll(d_m_in, lw.conv_w, lw.conv_b,
                                                convRing[(size_t)mi * RING_SLOTS + cs], convOuts, d_m_xbc,
                                                B, MAMBA_IN_DIM, MAMBA_D_INNER, MAMBA_CONV_DIM, MAMBA_CONV_K);
                rb_nem3_mamba2_ssm_gated_norm_roll(d_m_in, d_m_xbc, lw.A_log, lw.D, lw.dt_bias, lw.m_norm,
                                                   ssmRing[(size_t)mi * RING_SLOTS + cs], ssmOuts,
                                                   d_m_ytmp, d_m_y,
                                                   B, MAMBA_IN_DIM, MAMBA_H, MAMBA_P, MAMBA_N, MAMBA_G,
                                                   DT_MIN, EPS);
                run_linear(lw.out_proj, d_m_y, d_delta, B, D, MAMBA_D_INNER);
                rb_nem3_residual_add_bf16(d_H, d_delta, B * D);
            } else if (lw.type == 'E') {
                rb_nem3_router_topk(lw.gate_w, lw.gate_bias, d_norm, d_topk_ids, d_topk_wts,
                                    B, MOE_E, D, MOE_TOPK, MOE_SCALE);
                run_linear(lw.fc1, d_norm, d_z, B, MOE_L, D);
                run_moe_routed(lw, B);
                run_linear(lw.fc2, d_z_out, d_delta, B, D, MOE_L);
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

        rb_nem3_rmsnorm_bf16(d_H, normFW, d_norm, B, D, EPS);
        if (lmHead.kind == nem3_cache::KIND_FP8) {
            rb_nem3_lm_head_fp8_argmax(lmHead.w, lmHead.scale, d_norm, d_partVal, d_partIdx, d_outIds, B, V, D, NUM_LM_TG);
        } else {
            rb_nem3_lm_head_bf16_argmax(lmHead.w, d_norm, d_partVal, d_partIdx, d_outIds, B, V, D, NUM_LM_TG);
        }
        rb_nem3_sync();
        std::vector<int32_t> preds(B, 0);
        rb_nem3_memcpy_d2h(preds.data(), d_outIds, B * sizeof(int32_t));
        return preds;
    }

    void commit_verify(uint32_t acceptedCount) {
        // 0-copy pointer-swap commit!
        for (uint32_t mi = 0; mi < numMamba; ++mi) {
            curSlot[mi] = (curSlot[mi] + acceptedCount) % RING_SLOTS;
        }
        pos += acceptedCount;
        if (hasMtp) {
            uint8_t* accH = (uint8_t*)d_H + (size_t)(acceptedCount - 1) * D * 2;
            rb_nem3_memcpy_d2d(d_lastH, accH, (size_t)D * 2);
            mtpPos += acceptedCount;
            if (mtpPos >= ctxCap - 4) mtpPos = 0;
        }
    }

    // Native MTP drafter: drafts up to K tokens from (d_lastH, curTok)
    std::vector<int32_t> draft_mtp(int32_t curTok, int K) {
        if (!hasMtp || K <= 0 || mtpPos + (uint32_t)K >= ctxCap) return {};
        std::vector<int32_t> drafts;
        drafts.reserve(K);
        const void* h_in = d_lastH;
        int32_t tok = curTok;
        for (int s = 0; s < K; ++s) {
            rb_nem3_memcpy_h2d(d_ids, &tok, sizeof(int32_t));
            rb_nem3_embed_bf16(embedW, d_ids, d_mtp_e, 1, D);
            rb_nem3_rmsnorm_bf16(d_mtp_e, mtp.enorm, d_mtp_en, 1, D, EPS);
            rb_nem3_rmsnorm_bf16(h_in, mtp.hnorm, d_mtp_hn, 1, D, EPS);
            rb_nem3_concat_bf16(d_mtp_en, d_mtp_hn, d_mtp_eh, 1, D);
            run_linear(mtp.eh_proj, d_mtp_eh, d_mtp_h, 1, D, 2 * D);

            // mtp.layers.0: NoPE GQA
            rb_nem3_rmsnorm_bf16(d_mtp_h, mtp.l0_norm, d_norm, 1, D, EPS);
            run_linear(mtp.l0_q, d_norm, d_q, 1, D, D);
            run_linear(mtp.l0_k, d_norm, d_k, 1, ATTN_HKV * ATTN_HD, D);
            run_linear(mtp.l0_v, d_norm, d_v, 1, ATTN_HKV * ATTN_HD, D);
            rb_nem3_kv_append_bf16(d_k, d_v, mtpKCache, mtpVCache, mtpPos + (uint32_t)s, 1, ATTN_HKV, ATTN_HD);
            rb_nem3_attn_nope_gqa_bf16(d_q, mtpKCache, mtpVCache, d_ao, mtpPos + (uint32_t)s, 1, ATTN_HQ, ATTN_HKV, ATTN_HD);
            run_linear(mtp.l0_o, d_ao, d_delta, 1, D, D);
            rb_nem3_residual_add_bf16(d_mtp_h, d_delta, D);

            // mtp.layers.1: LatentMoE (NVFP4 experts)
            rb_nem3_rmsnorm_bf16(d_mtp_h, mtp.l1_norm, d_norm, 1, D, EPS);
            rb_nem3_router_topk(mtp.l1_gate_w, mtp.l1_gate_bias, d_norm, d_topk_ids, d_topk_wts,
                                1, MOE_E, D, MOE_TOPK, MOE_SCALE);
            run_linear(mtp.l1_fc1, d_norm, d_z, 1, MOE_L, D);
            rb_nem3_moe_up_relu2_nvfp4(mtp.l1_moe_up.w, mtp.l1_moe_up.s, mtp.l1_moe_up.s2,
                                       d_z, d_topk_ids, d_moe_inter, 1, MOE_TOPK, MOE_I, MOE_L);
            rb_nem3_moe_down_accum_nvfp4(mtp.l1_moe_dn.w, mtp.l1_moe_dn.s, mtp.l1_moe_dn.s2,
                                         d_moe_inter, d_topk_ids, d_topk_wts, d_z_out,
                                         1, MOE_TOPK, MOE_L, MOE_I);
            run_linear(mtp.l1_fc2, d_z_out, d_delta, 1, D, MOE_L);
            run_linear(mtp.l1_sh_up, d_norm, d_sh_inter, 1, MOE_SH_I, D);
            rb_nem3_relu2_bf16(d_sh_inter, MOE_SH_I);
            run_linear(mtp.l1_sh_dn, d_sh_inter, d_sh_out, 1, D, MOE_SH_I);
            rb_nem3_residual_add_bf16(d_delta, d_sh_out, D);
            rb_nem3_residual_add_bf16(d_mtp_h, d_delta, D);

            rb_nem3_rmsnorm_bf16(d_mtp_h, mtp.l1_fnorm, d_norm, 1, D, EPS);
            if (lmHead.kind == nem3_cache::KIND_FP8) {
                rb_nem3_lm_head_fp8_argmax(lmHead.w, lmHead.scale, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
            } else {
                rb_nem3_lm_head_bf16_argmax(lmHead.w, d_norm, d_partVal, d_partIdx, d_outIds, 1, V, D, NUM_LM_TG);
            }
            rb_nem3_sync();
            int32_t dtok = 0;
            rb_nem3_memcpy_d2h(&dtok, d_outIds, sizeof(int32_t));
            drafts.push_back(dtok);
            if (dtok == eosId) break;
            h_in = d_mtp_h;
            tok = dtok;
        }
        return drafts;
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

    // Hooks for lfm2_ipc generic template -> plugs native MTP directly into IPC serving!
    std::vector<int32_t> draft_ngram(int32_t curTok, int maxDraft) {
        if (!hasMtp || draftK <= 0) return {};
        return draft_mtp(curTok, std::min(draftK, maxDraft));
    }
    std::vector<int32_t> forward_chunk_ex(const std::vector<int32_t>& toks, bool, bool, bool) {
        return forward_verify(toks);
    }
    void commit_conv_roll(const std::vector<int32_t>& acceptedToks) {
        commit_verify((uint32_t)acceptedToks.size());
    }
};

int main(int argc, char** argv) {
    std::string cachePath, mtpPath, tokPath, prompt, unixSock;
    int benchN = 0, maxTokens = 128, draftK = 2;
    uint32_t ctxCap = 8192;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--cache" || a == "--weights") && i + 1 < argc) cachePath = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtpPath = argv[++i];
        else if (a == "--draft-k" && i + 1 < argc) draftK = atoi(argv[++i]);
        else if (a == "--tokenizer" && i + 1 < argc) tokPath = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--unix-sock" && i + 1 < argc) unixSock = argv[++i];
        else if (a == "--bench" && i + 1 < argc) benchN = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) maxTokens = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctxCap = (uint32_t)atoi(argv[++i]);
    }
    if (cachePath.empty()) {
        fprintf(stderr, "Usage: runbare-nemotron3-cuda --cache <model.rbcache> [--mtp <mtp.rbcache> --draft-k 2] [--tokenizer <tokenizer.json>] [--unix-sock <path> | --bench 512 | --prompt <text> --max-tokens 128] [--ctx 8192]\n");
        return 1;
    }

    char devName[256] = "CUDA GPU";
    rb_nem3_device_name(devName, sizeof(devName));

    double t0 = now_ms();
    Nemotron3Engine engine;
    if (!engine.init(cachePath, ctxCap)) return 1;
    if (!mtpPath.empty() && draftK > 0) {
        if (!engine.init_mtp(mtpPath, draftK)) return 1;
        fprintf(stderr, "[runbare-nemotron3-cuda] Loaded MTP sidecar %.2f GiB (draft_k=%d)\n",
                (double)engine.mtpBytes / (1024.0 * 1024.0 * 1024.0), engine.draftK);
    }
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
        fprintf(stderr, "[nem3] prefill %zu tok in %.1f ms -> first tok=%d\n", promptIds.size(), pfMs, cur);
        double td0 = now_ms();
        int gen = 0;
        uint64_t drafted = 0, accepted = 0;
        auto emit = [&](int32_t tid) -> bool {
            if (tid == Nemotron3Engine::eosId) return false;
            std::string piece = tok.decodeTokenBytes(tid, true);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            gen++;
            return gen < maxTokens;
        };
        while (cur != Nemotron3Engine::eosId && gen < maxTokens) {
            if (!emit(cur)) break;
            auto draft = engine.draft_ngram(cur, std::min(3, maxTokens - gen));
            if (draft.empty() || engine.pos + 1 + draft.size() >= engine.ctxCap) {
                cur = engine.forward_chunk({cur}, true, gen == 5);
            } else {
                drafted += draft.size();
                std::vector<int32_t> seq;
                seq.reserve(1 + draft.size());
                seq.push_back(cur);
                seq.insert(seq.end(), draft.begin(), draft.end());
                auto pred = engine.forward_verify(seq);
                uint32_t accCnt = 1;
                int32_t nextTok = pred[0];
                for (size_t j = 0; j < draft.size(); ++j) {
                    if (pred[j] == draft[j]) {
                        accCnt++;
                        accepted++;
                        if (!emit(draft[j])) { nextTok = Nemotron3Engine::eosId; break; }
                        nextTok = pred[j + 1];
                    } else {
                        nextTok = pred[j];
                        break;
                    }
                }
                engine.commit_verify(accCnt);
                cur = nextTok;
            }
        }
        double decMs = now_ms() - td0;
        printf("\n");
        int decGen = std::max(0, gen - 1);
        fprintf(stderr, "[runbare-nemotron3-cuda] prompt=%zu (%.2f ms, %.1f tok/s) | decode=%d tok in %.2f ms (%.2f ms/tok, %.1f tok/s)",
                promptIds.size(), pfMs, (double)promptIds.size() / std::max(pfMs * 1e-3, 1e-6),
                gen, decMs, decGen > 0 ? decMs / decGen : 0.0, decGen > 0 ? (double)decGen / (decMs * 1e-3) : 0.0);
        if (drafted > 0) {
            fprintf(stderr, " | MTP accepted=%llu/%llu (%.1f%%)",
                    (unsigned long long)accepted, (unsigned long long)drafted,
                    100.0 * (double)accepted / (double)drafted);
        }
        fprintf(stderr, "\n");
    }
    return 0;
}
