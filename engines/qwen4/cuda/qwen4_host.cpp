// engines/qwen4/cuda/qwen4_host.cpp — Open-source CUDA host, loader & OpenAI server for runbare Qwen4-35B-A3B
//
// Links against the precompiled runbare CUDA kernel library (librunbare_qwen4_cuda.so)
// via the pure C ABI in runbare_qwen4_kernels.h (no nvcc required to build the host).
//
// Build (Linux with CUDA runtime):
//   g++ -O3 -std=c++17 -I/usr/local/cuda/include qwen4_host.cpp \
//       -L/usr/local/cuda/lib64 -L. -Wl,-rpath,'$ORIGIN' \
//       -lrunbare_qwen4_cuda -lcudart -lpthread -o runbare-qwen4-cuda

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "runbare_qwen4_kernels.h"
#include "qwen4_ipc.h"

#include <chrono>
#include <thread>
#include <iostream>
#include <random>
#include <memory>

#include <fcntl.h>
#include <sys/stat.h>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Software IEEE-754 half <-> float for host CPU codecs (bit-exact with Swift Float16)
static inline float f16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t f32_to_f16_host(float fv) {
    uint32_t x;
    memcpy(&x, &fv, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t absx = x & 0x7fffffffu;
    if (absx >= 0x47800000u) {
        if (absx > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t)sign;
        int shift = 113 - (int)(absx >> 23);
        uint32_t mant = (absx & 0x007fffffu) | 0x00800000u;
        uint32_t round_bit = 1u << (shift + 12);
        uint32_t res = (mant + round_bit - 1u + ((mant >> (shift + 13)) & 1u)) >> (shift + 13);
        return (uint16_t)(sign | res);
    }
    uint32_t exp  = ((absx >> 23) - 112u) << 10;
    uint32_t mant = absx & 0x007fffffu;
    uint32_t round_add = 0x0fffu + ((mant >> 13) & 1u);
    uint32_t out = exp + ((mant + round_add) >> 13);
    return (uint16_t)(sign | out);
}

// ============================================================================
// 2. Config, Cache Entries & Streaming VRAM Loader
// ============================================================================
struct Qwen4Config {
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    int full_attention_interval = 4;
    int vocab_size = 248320;
    double rms_norm_eps = 1e-6;
    double rope_theta = 10000000.0;
    double partial_rotary_factor = 0.25;
    int hc_count = 4;
    int hc_lowrank = 256;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    int ple_layer_id = 1;
    int ple_embed_dim = 2048;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ple_conv_kernel_size = 4;
    int index_n_heads = 4;
    int index_kv_heads = 1;
    int index_head_dim = 128;
    int index_compress_ratio = 4;
    int index_token_budget = 2048;
    int eos_token_id = 248044;
    std::vector<int> eos_token_ids;
    bool has_mtp = false;
};

struct PLESidecarMeta {
    bool valid = false;
    std::string filename;
    std::string dtype = "mul1";
    std::vector<std::string> shard_files;
    int rows_per_shard = 0;
    int row_words = 0;
    int k_bits = 8;
    std::vector<int64_t> shard_offsets;
    std::vector<int> shard_rows;
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<int64_t> layer_multipliers;
};

struct CacheEntry {
    std::string name;
    std::string kind;
    std::vector<int> shape;
    size_t offset = 0;
    size_t length = 0;
};

struct DenseRef {
    bool isQ8 = false;
    const void* w = nullptr;   // const __half* or const int8_t*
    const __half* s = nullptr; // const __half* scales (for Q8)
};

struct EXL3Ref {
    const uint32_t* t = nullptr;
    const __half* suh = nullptr;
    const __half* svh = nullptr;
    int rows = 0;
    int K = 0;
    int mode = 0;
    bool isMcg = false;
};

struct HCRefs {
    const float* norm = nullptr;
    DenseRef down;
    DenseRef up;
    const __half* inject = nullptr;
};

struct PLERefs {
    const __half* keyProj = nullptr;
    const __half* valueProj = nullptr;
    const float* normKey = nullptr;
    const float* normQuery = nullptr;
    const float* normConv = nullptr;
    const __half* conv1d = nullptr;
};

struct QSARefs {
    EXL3Ref q, k, v, o;
    const float* qNorm = nullptr;
    const float* kNorm = nullptr;
    EXL3Ref idxQK;
    const float* idxQNorm = nullptr;
    const float* idxKNorm = nullptr;
};

struct MoERefs {
    DenseRef gate;
    const __half* sharedGate = nullptr;
    EXL3Ref sharedG, sharedU, sharedD;
    const uint32_t* expGateT = nullptr;
    const __half* expGateSuh = nullptr;
    const __half* expGateSvh = nullptr;
    int expGateMode = -1;
    bool expGateMcg = false;
    const uint32_t* expUpT = nullptr;
    const __half* expUpSuh = nullptr;
    const __half* expUpSvh = nullptr;
    int expUpMode = -1;
    bool expUpMcg = false;
    const uint32_t* expDownT = nullptr;
    const __half* expDownSuh = nullptr;
    const __half* expDownSvh = nullptr;
    int expDownMode = -1;
    bool expDownMcg = false;
    const uint32_t* expMeta = nullptr;
};

struct Qwen4LayerRefs {
    int idx = 0;
    bool isLinear = true;
    int linIdx = -1;
    int qsaIdx = -1;
    HCRefs attnHC, mlpHC;
    bool hasPLE = false;
    PLERefs ple;
    EXL3Ref gdnQKV, gdnZ, gdnOut;
    const __half* gdnAB = nullptr;
    const __half* gdnConv = nullptr;
    const float* gdnALog = nullptr;
    const float* gdnDtBias = nullptr;
    const float* gdnNorm = nullptr;
    QSARefs qsa;
    MoERefs moe;
};

struct Qwen4MTPRefs {
    bool valid = false;
    const float* preFcNormEmb = nullptr;
    const float* preFcNormHid = nullptr;
    EXL3Ref fcEmb, fcHid;
    HCRefs hcMixer, attnHC, mlpHC;
    QSARefs qsa;
    MoERefs moe;
};

static size_t align256(size_t n) { return (n + (size_t)255) & ~(size_t)255; }

static bool is_host_only_entry(const std::string& name) {
    return name == "embed_tokens.trellis" ||
           name == "embed_tokens.signs" ||
           name == "embed_tokens.weight" ||
           name.find(".ple.head_bias") != std::string::npos;
}

class Qwen4CudaCache {
public:
    Qwen4Config cfg;
    PLESidecarMeta pleSidecar;
    std::unordered_map<std::string, CacheEntry> entries;
    std::unordered_map<std::string, const void*> devPtrs;
    std::unordered_map<std::string, std::vector<uint8_t>> hostBlobs;
    uint8_t* d_arena = nullptr;
    size_t vramBytes = 0;

    explicit Qwen4CudaCache(const std::string& path) {
        double t0 = now_ms();
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "Failed to open cache: %s\n", path.c_str());
            exit(1);
        }
        uint8_t hdrPrefix[16];
        if (pread(fd, hdrPrefix, 16, 0) != 16 || memcmp(hdrPrefix, "QW4M3V1", 7) != 0) {
            fprintf(stderr, "Invalid QW4M3V1 magic in %s\n", path.c_str());
            exit(1);
        }
        uint32_t jlen = 0;
        memcpy(&jlen, hdrPrefix + 12, 4);
        std::string jstr(jlen, '\0');
        if ((size_t)pread(fd, &jstr[0], jlen, 16) != jlen) {
            fprintf(stderr, "Failed to read header JSON\n");
            exit(1);
        }

        JsonParser jp{jstr.data(), jstr.data() + jstr.size()};
        JVal root = jp.parse();

        // Parse config
        if (const JVal* c = root.get("config")) {
            auto gi = [&](const char* k, int d) { auto* x = c->get(k); return x ? x->as_int(d) : d; };
            auto gd = [&](const char* k, double d) { auto* x = c->get(k); return x ? x->as_f64(d) : d; };
            cfg.hidden_size = gi("hidden_size", 2048);
            cfg.num_hidden_layers = gi("num_hidden_layers", 40);
            cfg.num_attention_heads = gi("num_attention_heads", 16);
            cfg.num_key_value_heads = gi("num_key_value_heads", 2);
            cfg.head_dim = gi("head_dim", 256);
            cfg.linear_num_key_heads = gi("linear_num_key_heads", 16);
            cfg.linear_num_value_heads = gi("linear_num_value_heads", 32);
            cfg.linear_key_head_dim = gi("linear_key_head_dim", 128);
            cfg.linear_value_head_dim = gi("linear_value_head_dim", 128);
            cfg.linear_conv_kernel_dim = gi("linear_conv_kernel_dim", 4);
            cfg.full_attention_interval = gi("full_attention_interval", 4);
            cfg.vocab_size = gi("vocab_size", 248320);
            cfg.rms_norm_eps = gd("rms_norm_eps", 1e-6);
            cfg.rope_theta = gd("rope_theta", 10000000.0);
            cfg.partial_rotary_factor = gd("partial_rotary_factor", 0.25);
            cfg.hc_count = gi("hc_count", 4);
            cfg.hc_lowrank = gi("hc_lowrank", 256);
            cfg.num_experts = gi("num_experts", 256);
            cfg.num_experts_per_tok = gi("num_experts_per_tok", 8);
            cfg.moe_intermediate_size = gi("moe_intermediate_size", 512);
            cfg.shared_expert_intermediate_size = gi("shared_expert_intermediate_size", 512);
            cfg.ple_layer_id = gi("ple_layer_id", 1);
            cfg.ple_embed_dim = gi("ple_embed_dim", 2048);
            cfg.ngram_size = gi("ngram_size", 3);
            cfg.heads_per_ngram = gi("heads_per_ngram", 8);
            cfg.ple_conv_kernel_size = gi("ple_conv_kernel_size", 4);
            cfg.index_n_heads = gi("index_n_heads", 4);
            cfg.index_kv_heads = gi("index_kv_heads", 1);
            cfg.index_head_dim = gi("index_head_dim", 128);
            cfg.index_compress_ratio = gi("index_compress_ratio", 4);
            cfg.index_token_budget = gi("index_token_budget", 2048);
            cfg.eos_token_id = gi("eos_token_id", 248044);
            if (auto* hm = c->get("has_mtp")) cfg.has_mtp = hm->as_bool(false);
            if (auto* ea = c->get("eos_token_ids")) {
                for (const auto& x : ea->arr) cfg.eos_token_ids.push_back(x.as_int());
            }
        }

        // Parse PLE sidecar metadata
        if (const JVal* p = root.get("ple_sidecar")) {
            if (p->type == JVal::JOBJ) {
                pleSidecar.valid = true;
                if (auto* x = p->get("filename")) pleSidecar.filename = x->sval;
                if (auto* x = p->get("dtype")) pleSidecar.dtype = x->sval;
                if (auto* x = p->get("shard_files")) for (const auto& v : x->arr) pleSidecar.shard_files.push_back(v.sval);
                if (auto* x = p->get("rows_per_shard")) pleSidecar.rows_per_shard = x->as_int();
                if (auto* x = p->get("row_words")) pleSidecar.row_words = x->as_int();
                if (auto* x = p->get("k_bits")) pleSidecar.k_bits = x->as_int(8);
                if (auto* x = p->get("shard_offsets")) for (const auto& v : x->arr) pleSidecar.shard_offsets.push_back(v.as_i64());
                if (auto* x = p->get("shard_rows")) for (const auto& v : x->arr) pleSidecar.shard_rows.push_back(v.as_int());
                if (auto* x = p->get("head_offsets")) for (const auto& v : x->arr) pleSidecar.head_offsets.push_back(v.as_i64());
                if (auto* x = p->get("head_vocab_sizes")) for (const auto& v : x->arr) pleSidecar.head_vocab_sizes.push_back(v.as_i64());
                if (auto* x = p->get("layer_multipliers")) for (const auto& v : x->arr) pleSidecar.layer_multipliers.push_back(v.as_i64());
            }
        }

        // Parse entries and separate host-only vs GPU-resident
        std::vector<CacheEntry> gpuList;
        std::vector<CacheEntry> hostList;
        if (const JVal* earr = root.get("entries")) {
            for (const auto& ev : earr->arr) {
                CacheEntry e;
                e.name = ev.get("name")->sval;
                e.kind = ev.get("kind")->sval;
                for (const auto& s : ev.get("shape")->arr) e.shape.push_back(s.as_int());
                e.offset = (size_t)ev.get("offset")->as_i64();
                e.length = (size_t)ev.get("length")->as_i64();
                entries[e.name] = e;
                if (is_host_only_entry(e.name)) hostList.push_back(e);
                else gpuList.push_back(e);
            }
        }

        // Load CPU-only tensors (embed_tokens + ple.head_bias)
        for (const auto& e : hostList) {
            std::vector<uint8_t> buf(e.length);
            size_t done = 0;
            while (done < e.length) {
                ssize_t n = pread(fd, buf.data() + done, e.length - done, (off_t)(e.offset + done));
                if (n <= 0) { fprintf(stderr, "pread failed for %s\n", e.name.c_str()); exit(1); }
                done += (size_t)n;
            }
            hostBlobs.emplace(e.name, std::move(buf));
        }

        // Compute compact GPU arena layout (256-byte aligned)
        std::vector<size_t> gpuOffs(gpuList.size());
        size_t totalGpu = 0;
        for (size_t i = 0; i < gpuList.size(); ++i) {
            totalGpu = align256(totalGpu);
            gpuOffs[i] = totalGpu;
            totalGpu += gpuList[i].length;
        }
        vramBytes = align256(totalGpu);
        CUDA_CHECK(cudaMalloc(&d_arena, vramBytes));

        // Stream into VRAM in 64 MiB pinned chunks (keeps peak host RAM < 100 MiB!)
        const size_t CHUNK = 64u * 1024u * 1024u;
        uint8_t* h_stage = nullptr;
        CUDA_CHECK(cudaMallocHost(&h_stage, CHUNK));

        for (size_t i = 0; i < gpuList.size(); ++i) {
            const auto& e = gpuList[i];
            devPtrs[e.name] = d_arena + gpuOffs[i];
            size_t done = 0;
            while (done < e.length) {
                size_t toRead = std::min(CHUNK, e.length - done);
                size_t got = 0;
                while (got < toRead) {
                    ssize_t n = pread(fd, h_stage + got, toRead - got, (off_t)(e.offset + done + got));
                    if (n <= 0) { fprintf(stderr, "pread failed for %s\n", e.name.c_str()); exit(1); }
                    got += (size_t)n;
                }
                CUDA_CHECK(cudaMemcpy(d_arena + gpuOffs[i] + done, h_stage, toRead, cudaMemcpyHostToDevice));
                done += toRead;
            }
        }
        CUDA_CHECK(cudaFreeHost(h_stage));
        close(fd);
        fprintf(stderr, "[qwen4-cuda] Loaded %.2f GiB weights into VRAM (CPU emb/bias=%.1f MiB) in %.1f ms\n",
                (double)vramBytes / 1073741824.0,
                (double)(hostBlobs.count("embed_tokens.trellis") ? hostBlobs["embed_tokens.trellis"].size() : 0) / 1048576.0,
                now_ms() - t0);
    }

    ~Qwen4CudaCache() {
        if (d_arena) cudaFree(d_arena);
    }

    template <typename T>
    const T* ptr(const std::string& name) const {
        auto it = devPtrs.find(name);
        if (it == devPtrs.end()) {
            fprintf(stderr, "Missing GPU tensor: %s\n", name.c_str());
            exit(1);
        }
        return reinterpret_cast<const T*>(it->second);
    }

    bool has(const std::string& name) const { return entries.find(name) != entries.end(); }

    int uniformMode(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) return -1;
        const std::string& k = it->second.kind; // exl3_<m>_mul1
        auto p1 = k.find('_');
        if (p1 == std::string::npos) return -1;
        auto p2 = k.find('_', p1 + 1);
        std::string ms = k.substr(p1 + 1, p2 == std::string::npos ? std::string::npos : p2 - p1 - 1);
        if (ms == "mixed") return -1;
        return std::atoi(ms.c_str());
    }

    bool isMcgKind(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) return false;
        return it->second.kind.find("_mcg") != std::string::npos;
    }

    EXL3Ref exl3(const std::string& name) const {
        EXL3Ref r;
        r.t = ptr<uint32_t>(name + ".t");
        r.suh = ptr<__half>(name + ".suh");
        r.svh = ptr<__half>(name + ".svh");
        const auto& e = entries.at(name + ".t");
        r.rows = e.shape[0];
        r.K = e.shape[1];
        r.mode = uniformMode(name + ".t");
        r.isMcg = isMcgKind(name + ".t");
        return r;
    }

    DenseRef dense(const std::string& name) const {
        DenseRef d;
        if (devPtrs.count(name + ".q8")) {
            d.isQ8 = true;
            d.w = ptr<int8_t>(name + ".q8");
            d.s = ptr<__half>(name + ".q8s");
        } else {
            d.isQ8 = false;
            d.w = ptr<__half>(name);
            d.s = nullptr;
        }
        return d;
    }

    HCRefs hc(const std::string& name, bool hasInject) const {
        HCRefs r;
        r.norm = ptr<float>(name + ".norm");
        r.down = dense(name + ".down");
        r.up   = dense(name + ".up");
        r.inject = hasInject ? ptr<__half>(name + ".inject") : nullptr;
        return r;
    }

    QSARefs qsa(const std::string& name) const {
        QSARefs r;
        r.q = exl3(name + ".q_proj");
        r.k = exl3(name + ".k_proj");
        r.v = exl3(name + ".v_proj");
        r.o = exl3(name + ".o_proj");
        r.qNorm = ptr<float>(name + ".q_norm");
        r.kNorm = ptr<float>(name + ".k_norm");
        r.idxQK = exl3(name + ".indexer.qk_proj");
        r.idxQNorm = ptr<float>(name + ".indexer.q_norm");
        r.idxKNorm = ptr<float>(name + ".indexer.k_norm");
        return r;
    }

    MoERefs moe(const std::string& name) const {
        MoERefs r;
        r.gate = dense(name + ".gate");
        r.sharedGate = ptr<__half>(name + ".shared_gate");
        r.sharedG = exl3(name + ".shared.gate");
        r.sharedU = exl3(name + ".shared.up");
        r.sharedD = exl3(name + ".shared.down");
        r.expGateT = ptr<uint32_t>(name + ".exp_gate.t");
        r.expGateSuh = ptr<__half>(name + ".exp_gate.suh");
        r.expGateSvh = ptr<__half>(name + ".exp_gate.svh");
        r.expGateMode = uniformMode(name + ".exp_gate.t");
        r.expGateMcg = isMcgKind(name + ".exp_gate.t");
        r.expUpT = ptr<uint32_t>(name + ".exp_up.t");
        r.expUpSuh = ptr<__half>(name + ".exp_up.suh");
        r.expUpSvh = ptr<__half>(name + ".exp_up.svh");
        r.expUpMode = uniformMode(name + ".exp_up.t");
        r.expUpMcg = isMcgKind(name + ".exp_up.t");
        r.expDownT = ptr<uint32_t>(name + ".exp_down.t");
        r.expDownSuh = ptr<__half>(name + ".exp_down.suh");
        r.expDownSvh = ptr<__half>(name + ".exp_down.svh");
        r.expDownMode = uniformMode(name + ".exp_down.t");
        r.expDownMcg = isMcgKind(name + ".exp_down.t");
        r.expMeta = ptr<uint32_t>(name + ".exp_meta");
        return r;
    }
};

// ============================================================================
// 3. CPU EXL3 Embed Decoder + Parallel NVMe PLE Streamer (0 GiB VRAM!)
// ============================================================================
class EXL3RowCodecs {
public:
    std::vector<float> mul1LUT;
    const uint16_t* embTrellis = nullptr;
    int embRowWords = 0, embGroups = 0, embK = 0;
    std::vector<float> embSigns;
    const uint16_t* embRawF16 = nullptr;

    PLESidecarMeta pleMeta;
    int pleFd = -1;
    std::vector<int> pleShardFds;
    std::vector<int> pleUniqueFds;
    bool pleIsBF16 = false;
    std::vector<float> pleHeadBias;
    int pleNumHeads = 0, pleHeadDim = 0;

    EXL3RowCodecs(const Qwen4CudaCache& cache, const std::string& plePath) {
        mul1LUT.resize(65536);
        float kInv  = f16_to_f32_host(0x1eee);
        float kBias = f16_to_f32_host(0xc931);
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint32_t prod = (uint32_t)((uint64_t)s * 0x83DCD12Du);
            uint32_t bsum = (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
            float h = (float)(1024u + bsum);
            mul1LUT[s] = f16_to_f32_host(f32_to_f16_host(h * kInv + kBias));
        }

        if (cache.hostBlobs.count("embed_tokens.trellis")) {
            embTrellis = reinterpret_cast<const uint16_t*>(cache.hostBlobs.at("embed_tokens.trellis").data());
            const auto& eT = cache.entries.at("embed_tokens.trellis");
            const auto& eS = cache.entries.at("embed_tokens.signs");
            embRowWords = eT.shape[1];
            embGroups = eS.shape[0];
            embK = (embRowWords / embGroups - 1) / 16;
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(cache.hostBlobs.at("embed_tokens.signs").data());
            int scnt = eS.shape[0] * eS.shape[1];
            embSigns.resize(scnt);
            for (int i = 0; i < scnt; ++i) embSigns[i] = f16_to_f32_host(sp[i]);
        } else if (cache.hostBlobs.count("embed_tokens.weight")) {
            embRawF16 = reinterpret_cast<const uint16_t*>(cache.hostBlobs.at("embed_tokens.weight").data());
        }

        pleMeta = cache.pleSidecar;
        pleNumHeads = (cache.cfg.ngram_size - 1) * cache.cfg.heads_per_ngram;
        pleHeadDim  = cache.cfg.ple_embed_dim / pleNumHeads;
        std::string hbKey = "layers." + std::to_string(cache.cfg.ple_layer_id) + ".ple.head_bias";
        if (cache.hostBlobs.count(hbKey)) {
            const auto& b = cache.hostBlobs.at(hbKey);
            pleHeadBias.resize(b.size() / 4);
            memcpy(pleHeadBias.data(), b.data(), b.size());
        } else {
            pleHeadBias.assign(pleNumHeads * pleHeadDim, 0.0f);
        }

        pleIsBF16 = (pleMeta.dtype == "bf16");
        if (pleMeta.valid && !plePath.empty()) {
            if (!pleMeta.shard_files.empty()) {
                struct stat st{};
                std::string baseDir = plePath;
                if (stat(plePath.c_str(), &st) == 0 && !S_ISDIR(st.st_mode)) {
                    auto slash = plePath.find_last_of('/');
                    baseDir = (slash == std::string::npos) ? "." : plePath.substr(0, slash);
                }
                std::unordered_map<std::string, int> openMap;
                pleShardFds.resize(pleMeta.shard_files.size(), -1);
                for (size_t i = 0; i < pleMeta.shard_files.size(); ++i) {
                    const std::string& fn = pleMeta.shard_files[i];
                    auto it = openMap.find(fn);
                    if (it == openMap.end()) {
                        std::string full = baseDir + "/" + fn;
                        int fd = open(full.c_str(), O_RDONLY);
                        if (fd < 0) {
                            fprintf(stderr, "Failed to open PLE shard file: %s\n", full.c_str());
                            exit(1);
                        }
                        openMap[fn] = fd;
                        pleUniqueFds.push_back(fd);
                        pleShardFds[i] = fd;
                    } else {
                        pleShardFds[i] = it->second;
                    }
                }
                pleFd = pleShardFds.empty() ? -1 : pleShardFds[0];
                fprintf(stderr, "[qwen4-cuda] NVMe %s PLE sidecar opened: %zu shards across %zu files (0 GiB VRAM)\n",
                        pleIsBF16 ? "BF16" : "EXL3", pleMeta.shard_offsets.size(), pleUniqueFds.size());
            } else {
                pleFd = open(plePath.c_str(), O_RDONLY);
                if (pleFd < 0) {
                    fprintf(stderr, "Failed to open PLE sidecar: %s\n", plePath.c_str());
                    exit(1);
                }
                pleUniqueFds.push_back(pleFd);
                pleShardFds.assign(pleMeta.shard_offsets.size(), pleFd);
                fprintf(stderr, "[qwen4-cuda] NVMe PLE sidecar opened: %s (%zu shards, K=%d bpw, 0 GiB VRAM)\n",
                        plePath.c_str(), pleMeta.shard_offsets.size(), pleMeta.k_bits);
            }
        } else {
            fprintf(stderr, "[qwen4-cuda] WARNING: PLE sidecar not attached; PLE embeddings will be zero!\n");
        }
    }

    ~EXL3RowCodecs() {
        for (int fd : pleUniqueFds) if (fd >= 0) close(fd);
    }

    void decodeEmbeddings(const std::vector<int>& tokens, int H, uint16_t* dst) const {
        int B = (int)tokens.size();
        if (embRawF16) {
            for (int b = 0; b < B; ++b) memcpy(dst + (size_t)b * H, embRawF16 + (size_t)tokens[b] * H, (size_t)H * 2);
            return;
        }
        if (!embTrellis) return;
        int wordsPerGrp = embRowWords / embGroups;
        int streamWords = wordsPerGrp - 1;
        int K = embK;
        uint32_t mask = (1u << K) - 1u;
        int nRolls = (15 + K) / K;

        auto work = [&](int b0, int b1) {
            uint32_t syms[256];
            float vals[256];
            for (int b = b0; b < b1; ++b) {
                int tid = std::max(0, tokens[b]);
                const uint16_t* rowPtr = embTrellis + (size_t)tid * embRowWords;
                for (int g = 0; g < embGroups; ++g) {
                    const uint16_t* rPtr = rowPtr + g * wordsPerGrp;
                    float scale = f16_to_f32_host(rPtr[0]);
                    const uint16_t* stream = rPtr + 1;
                    for (int i = 0; i < 256; ++i) {
                        int bit = i * K;
                        int wIdx = bit >> 4;
                        int wNext = (wIdx + 1 == streamWords) ? 0 : (wIdx + 1);
                        uint32_t win = (uint32_t)stream[wIdx] | ((uint32_t)stream[wNext] << 16);
                        syms[i] = (win >> (bit & 15)) & mask;
                    }
                    for (int i = 0; i < 256; ++i) {
                        uint32_t state = 0;
                        for (int j = 0; j < nRolls; ++j) state |= syms[(i - j) & 255] << (j * K);
                        vals[i] = mul1LUT[state & 0xFFFFu] * scale;
                    }
                    for (int h = 1; h < 256; h <<= 1) {
                        for (int i = 0; i < 256; i += (h << 1)) {
                            for (int j = 0; j < h; ++j) {
                                float a = vals[i + j], bv = vals[i + j + h];
                                vals[i + j] = a + bv;
                                vals[i + j + h] = a - bv;
                            }
                        }
                    }
                    int signBase = g * 256;
                    int outBase = b * H + g * 256;
                    int limit = std::min(256, H - g * 256);
                    for (int i = 0; i < limit; ++i) {
                        dst[outBase + i] = f32_to_f16_host(vals[i] * 0.0625f * embSigns[signBase + i]);
                    }
                }
            }
        };

        if (B >= 8) {
            int nT = std::min(4, B);
            std::vector<std::thread> ts;
            for (int t = 0; t < nT; ++t) {
                int s = (B * t) / nT, e = (B * (t + 1)) / nT;
                ts.emplace_back(work, s, e);
            }
            for (auto& th : ts) th.join();
        } else {
            work(0, B);
        }
    }

    void lookupPLE(const int64_t historyPrefix[2], const std::vector<int>& tokens, int64_t eosId, uint16_t* dst) const {
        int B = (int)tokens.size();
        int D = pleNumHeads * pleHeadDim;
        if (!pleMeta.valid || pleFd < 0) {
            memset(dst, 0, (size_t)B * D * 2);
            return;
        }
        int totalLen = 2 + B;
        std::vector<int64_t> th(totalLen, eosId);
        th[0] = historyPrefix[0];
        th[1] = historyPrefix[1];
        for (int b = 0; b < B; ++b) th[2 + b] = (int64_t)tokens[b];

        std::vector<int> prevEos(totalLen, -1);
        int lastEos = -1;
        for (int i = 0; i < totalLen; ++i) {
            prevEos[i] = lastEos;
            if (th[i] == eosId) lastEos = i;
        }
        auto shiftedTok = [&](int i, int shift) -> int64_t {
            if (shift == 0) return th[i];
            int posInSeg = i - (prevEos[i] + 1);
            int srcIdx = i - shift;
            return (posInSeg >= shift && srcIdx >= 0) ? th[srcIdx] : eosId;
        };

        int64_t m0 = pleMeta.layer_multipliers[0];
        int64_t m1 = pleMeta.layer_multipliers[1];
        int64_t m2 = pleMeta.layer_multipliers[2];
        int hPerNgram = pleNumHeads / 2;
        int rowBytes = pleMeta.row_words * 2;
        int rowsPerShard = pleMeta.rows_per_shard;

        std::vector<int64_t> rowIds((size_t)B * pleNumHeads);
        for (int b = 0; b < B; ++b) {
            int i = 2 + b;
            int64_t t0 = shiftedTok(i, 0), t1 = shiftedTok(i, 1), t2 = shiftedTok(i, 2);
            uint64_t mix2u = ((uint64_t)t0 * (uint64_t)m0) ^ ((uint64_t)t1 * (uint64_t)m1);
            uint64_t mix3u = mix2u ^ ((uint64_t)t2 * (uint64_t)m2);
            int64_t mix2 = (int64_t)mix2u;
            int64_t mix3 = (int64_t)mix3u;
            for (int h = 0; h < hPerNgram; ++h) {
                int64_t sz = pleMeta.head_vocab_sizes[h];
                int64_t r = mix2 % sz; if (r < 0) r += sz;
                rowIds[b * pleNumHeads + h] = r + pleMeta.head_offsets[h];
            }
            for (int h = hPerNgram; h < pleNumHeads; ++h) {
                int64_t sz = pleMeta.head_vocab_sizes[h];
                int64_t r = mix3 % sz; if (r < 0) r += sz;
                rowIds[b * pleNumHeads + h] = r + pleMeta.head_offsets[h];
            }
        }

        int totalRows = B * pleNumHeads;
        int headDim = pleHeadDim;
        int kBits = pleMeta.k_bits;

        auto work = [&](int idx0, int idx1) {
            std::vector<uint8_t> raw(rowBytes);
            for (int idx = idx0; idx < idx1; ++idx) {
                int b = idx / pleNumHeads;
                int h = idx % pleNumHeads;
                int64_t rid = rowIds[idx];
                int shard = (int)(rid / rowsPerShard);
                int localRow = (int)(rid % rowsPerShard);
                off_t fileOff = (off_t)pleMeta.shard_offsets[shard] + (off_t)localRow * rowBytes;
                int sfd = (shard < (int)pleShardFds.size()) ? pleShardFds[shard] : pleFd;
                ssize_t nRead = pread(sfd, raw.data(), rowBytes, fileOff);
                int outBase = b * D + h * headDim;
                int biasBase = h * headDim;
                if (nRead != rowBytes) {
                    for (int d = 0; d < headDim; ++d) dst[outBase + d] = f32_to_f16_host(pleHeadBias[biasBase + d]);
                    continue;
                }
                if (pleIsBF16) {
                    const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
                    for (int d = 0; d < headDim; ++d) {
                        uint32_t u = (uint32_t)bp[d] << 16;
                        float val;
                        memcpy(&val, &u, 4);
                        dst[outBase + d] = f32_to_f16_host(val + pleHeadBias[biasBase + d]);
                    }
                    continue;
                }
                uint16_t scaleBits = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
                float scale = f16_to_f32_host(scaleBits);
                if (kBits == 8) {
                    for (int d = 0; d < headDim; ++d) {
                        uint16_t lo = raw[2 + d];
                        uint16_t hi = raw[2 + ((d - 1) & (headDim - 1))];
                        uint32_t st = lo | (hi << 8);
                        float val = mul1LUT[st] * scale + pleHeadBias[biasBase + d];
                        dst[outBase + d] = f32_to_f16_host(val);
                    }
                } else {
                    int streamWords = pleMeta.row_words - 1;
                    uint32_t mask = (1u << kBits) - 1u;
                    int nRolls = (15 + kBits) / kBits;
                    std::vector<uint32_t> syms(headDim);
                    const uint16_t* words = reinterpret_cast<const uint16_t*>(raw.data());
                    for (int d = 0; d < headDim; ++d) {
                        int bit = d * kBits;
                        int wIdx = bit >> 4;
                        int wNext = (wIdx + 1 == streamWords) ? 0 : (wIdx + 1);
                        uint32_t win = (uint32_t)words[1 + wIdx] | ((uint32_t)words[1 + wNext] << 16);
                        syms[d] = (win >> (bit & 15)) & mask;
                    }
                    for (int d = 0; d < headDim; ++d) {
                        uint32_t st = 0;
                        for (int j = 0; j < nRolls; ++j) st |= syms[(d - j) & (headDim - 1)] << (j * kBits);
                        float val = mul1LUT[st & 0xFFFFu] * scale + pleHeadBias[biasBase + d];
                        dst[outBase + d] = f32_to_f16_host(val);
                    }
                }
            }
        };

        if (totalRows >= 8) {
            int nT = std::min(4, totalRows);
            std::vector<std::thread> ts;
            for (int t = 0; t < nT; ++t) {
                int s = (totalRows * t) / nT, e = (totalRows * (t + 1)) / nT;
                ts.emplace_back(work, s, e);
            }
            for (auto& th : ts) th.join();
        } else {
            work(0, totalRows);
        }
    }
};

// ============================================================================
// 5. Qwen4 CUDA Engine (with CUDA Graph Capture + Native MTP)
// ============================================================================
class Qwen4CudaEngine {
public:
    static constexpr int MAX_B = 128;
    static constexpr int MAX_M = 4;
    static constexpr int MAX_CHUNKS = 384;

    Qwen4CudaCache cache;
    EXL3RowCodecs codecs;
    const Qwen4Config& cfg;
    cudaStream_t stream = nullptr;

    int H, hc, hcH, hcLR, nQ, nKV, hd, Hk, Hv, convDim, valDim, inStride, qkvStride;
    int numExp, topK, moeInter, sharedInter, V, ctxCap;
    bool kvIsQ4 = true;
    bool forceSparse = false;
    bool mtpAvgTap = false;
    bool useGraph = true;

    std::vector<Qwen4LayerRefs> layers;
    HCRefs finalHC;
    EXL3Ref lmHead;
    Qwen4MTPRefs mtp;

    // Pinned host staging buffers
    uint16_t* h_emb = nullptr;
    uint16_t* h_ple = nullptr;
    uint32_t* h_pos = nullptr;
    uint32_t* h_mtpPos = nullptr;
    uint32_t* h_argmax = nullptr;
    float*    h_logits = nullptr;

    // Device scratch & state buffers
    uint32_t* d_pos = nullptr;
    uint32_t* d_mtpPos = nullptr;
    __half*   d_embHalf = nullptr;
    float*    d_H = nullptr;
    __half*   d_HNorm = nullptr;
    __half*   d_HCMid = nullptr;
    __half*   d_HCMixW = nullptr;
    __half*   d_mixed = nullptr;
    float*    d_injW = nullptr;
    float*    d_blockOut = nullptr;
    __half*   d_Xh = nullptr;
    uint64_t* d_Xh4 = nullptr;
    float*    d_Yraw = nullptr;

    __half*   d_pleEmb = nullptr;
    float*    d_pleKey = nullptr;
    float*    d_pleVal = nullptr;
    float*    d_pleGV = nullptr;
    float*    d_pleGVNorm = nullptr;
    float*    d_pleConvState = nullptr;

    float*    d_inAll = nullptr;
    float*    d_convOut = nullptr;
    float*    d_g = nullptr;
    float*    d_beta = nullptr;
    float*    d_gdnY = nullptr;
    __half*   d_attnOutHalf = nullptr;
    std::vector<float*> d_gdnConvStates;
    std::vector<float*> d_gdnStates;

    float*    d_qkv = nullptr;
    float*    d_q = nullptr;
    float*    d_gate = nullptr;
    std::vector<uint8_t*> d_kCaches;
    std::vector<uint8_t*> d_vCaches;
    float*    d_idxQK = nullptr;
    float*    d_idxQ = nullptr;
    float*    d_idxScores = nullptr;
    uint32_t* d_topGroups = nullptr;
    std::vector<__half*> d_idxKCaches;
    std::vector<float*>  d_idxKTails;

    float*    d_routerLogits = nullptr;
    uint32_t* d_topkIds = nullptr;
    float*    d_topkW = nullptr;
    float*    d_sharedGate = nullptr;
    float*    d_sharedG = nullptr;
    float*    d_sharedU = nullptr;
    __half*   d_sharedAct = nullptr;
    float*    d_sharedDown = nullptr;
    __half*   d_moeXh = nullptr;
    __half*   d_moeXhU = nullptr;
    float*    d_moeG = nullptr;
    float*    d_moeU = nullptr;
    __half*   d_moeAct = nullptr;
    float*    d_moeDown = nullptr;
    uint32_t* d_uExpId = nullptr;
    uint32_t* d_uCnt = nullptr;
    uint4*    d_uSlots = nullptr;
    uint32_t* d_uTotal = nullptr;
    uint32_t* d_csrSlots = nullptr;
    uint32_t* d_chunkExp = nullptr;
    uint32_t* d_chunkOff = nullptr;
    uint32_t* d_chunkCnt = nullptr;
    uint32_t* d_nChunks  = nullptr;

    float*    d_logits = nullptr;
    float*    d_partV = nullptr;
    uint32_t* d_partI = nullptr;
    uint32_t* d_argmax = nullptr;

    // MTP buffers
    float*    d_trunkH = nullptr;
    float*    d_mtpH = nullptr;
    __half*   d_mtpEmbHalf = nullptr;
    __half*   d_mtpEmbNorm = nullptr;
    float*    d_mtpFcHid = nullptr;
    float*    d_mtpFcEmb = nullptr;
    uint8_t*  d_mtpKCache = nullptr;
    uint8_t*  d_mtpVCache = nullptr;
    __half*   d_mtpIdxKCache = nullptr;
    float*    d_mtpIdxKTail = nullptr;
    float*    d_mtpPleGVNorm = nullptr;
    std::vector<float*> d_mtpConvIn;
    std::vector<float*> d_mtpConvOut;
    std::vector<float*> d_mtpG;
    std::vector<float*> d_mtpBeta;
    std::vector<float*> d_mtpIdxQK;

    // CUDA Graph cache
    cudaGraphExec_t graphB1Dense = nullptr;
    cudaGraphExec_t graphVerifyDense[MAX_M + 1] = {nullptr};
    cudaGraphExec_t graphMtpDraftSelf = nullptr;
    cudaGraphExec_t graphMtpDraftTrunk[MAX_M] = {nullptr};

    int pos = 0;
    int mtpPos = 0;
    int64_t pleHistory[2] = {0, 0};
    std::vector<uint32_t> seenCount;
    std::mt19937_64 rng{0x9E3779B97F4A7C15ULL};

    double sumEmbMs = 0.0, sumPleMs = 0.0, sumGpuMs = 0.0;
    int decSteps = 0;

    template <typename T>
    static T* allocZero(size_t count) {
        T* p = nullptr;
        size_t bytes = std::max((size_t)256, count * sizeof(T));
        CUDA_CHECK(cudaMalloc(&p, bytes));
        CUDA_CHECK(cudaMemset(p, 0, bytes));
        return p;
    }

    Qwen4CudaEngine(const std::string& cachePath, const std::string& plePath, int ctxCap_, bool kvIsQ4_)
        : cache(cachePath), codecs(cache, plePath), cfg(cache.cfg), ctxCap(ctxCap_), kvIsQ4(kvIsQ4_)
    {
        CUDA_CHECK(cudaStreamCreate(&stream));
        H = cfg.hidden_size; hc = cfg.hc_count; hcH = hc * H; hcLR = cfg.hc_lowrank;
        nQ = cfg.num_attention_heads; nKV = cfg.num_key_value_heads; hd = cfg.head_dim;
        Hk = cfg.linear_num_key_heads; Hv = cfg.linear_num_value_heads;
        convDim = Hk * cfg.linear_key_head_dim * 2 + Hv * cfg.linear_value_head_dim;
        valDim = Hv * cfg.linear_value_head_dim;
        inStride = convDim + valDim + 2 * Hv;
        qkvStride = nQ * hd * 2 + 2 * nKV * hd;
        numExp = cfg.num_experts; topK = cfg.num_experts_per_tok;
        moeInter = cfg.moe_intermediate_size; sharedInter = cfg.shared_expert_intermediate_size;
        V = cfg.vocab_size;
        pleHistory[0] = pleHistory[1] = cfg.eos_token_id;
        seenCount.assign(V, 0u);

        int linCnt = 0, qsaCnt = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string dp = "layers." + std::to_string(l);
            bool isLin = ((l + 1) % cfg.full_attention_interval) != 0;
            Qwen4LayerRefs lr;
            lr.idx = l;
            lr.isLinear = isLin;
            lr.attnHC = cache.hc(dp + ".attn_hc", true);
            lr.mlpHC  = cache.hc(dp + ".mlp_hc", true);
            if (l == cfg.ple_layer_id) {
                lr.hasPLE = true;
                lr.ple.keyProj   = cache.ptr<__half>(dp + ".ple.key_proj");
                lr.ple.valueProj = cache.ptr<__half>(dp + ".ple.value_proj");
                lr.ple.normKey   = cache.ptr<float>(dp + ".ple.norm_key");
                lr.ple.normQuery = cache.ptr<float>(dp + ".ple.norm_query");
                lr.ple.normConv  = cache.ptr<float>(dp + ".ple.norm_conv");
                lr.ple.conv1d    = cache.ptr<__half>(dp + ".ple.conv1d");
            }
            if (isLin) {
                lr.linIdx = linCnt++;
                lr.gdnQKV    = cache.exl3(dp + ".gdn.in_proj_qkv");
                lr.gdnZ      = cache.exl3(dp + ".gdn.in_proj_z");
                lr.gdnAB     = cache.ptr<__half>(dp + ".gdn.in_proj_ab");
                lr.gdnOut    = cache.exl3(dp + ".gdn.out_proj");
                lr.gdnConv   = cache.ptr<__half>(dp + ".gdn.conv1d");
                lr.gdnALog   = cache.ptr<float>(dp + ".gdn.A_log");
                lr.gdnDtBias = cache.ptr<float>(dp + ".gdn.dt_bias");
                lr.gdnNorm   = cache.ptr<float>(dp + ".gdn.norm");
            } else {
                lr.qsaIdx = qsaCnt++;
                lr.qsa = cache.qsa(dp + ".qsa");
            }
            lr.moe = cache.moe(dp + ".mlp");
            layers.push_back(lr);
        }

        finalHC = cache.hc("model.hc_mixer", false);
        lmHead  = cache.exl3("lm_head");

        if (cfg.has_mtp && cache.has("mtp.fc_hidden.t")) {
            mtp.valid = true;
            mtp.preFcNormEmb = cache.ptr<float>("mtp.pre_fc_norm_embedding");
            mtp.preFcNormHid = cache.ptr<float>("mtp.pre_fc_norm_hidden");
            mtp.fcEmb   = cache.exl3("mtp.fc_embedding");
            mtp.fcHid   = cache.exl3("mtp.fc_hidden");
            mtp.hcMixer = cache.hc("mtp.hc_mixer", false);
            mtp.attnHC  = cache.hc("mtp.layers.0.attn_hc", true);
            mtp.mlpHC   = cache.hc("mtp.layers.0.mlp_hc", true);
            mtp.qsa     = cache.qsa("mtp.layers.0.qsa");
            mtp.moe     = cache.moe("mtp.layers.0.mlp");
        }

        // Pinned host staging
        CUDA_CHECK(cudaMallocHost(&h_emb,    (size_t)MAX_B * H * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_ple,    (size_t)MAX_B * cfg.ple_embed_dim * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_pos,    sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_mtpPos, sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_argmax, MAX_M * sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_logits, (size_t)MAX_M * V * sizeof(float)));

        // Device scratch buffers
        d_pos      = allocZero<uint32_t>(1);
        d_mtpPos   = allocZero<uint32_t>(1);
        d_embHalf  = allocZero<__half>((size_t)MAX_B * H);
        d_H        = allocZero<float>((size_t)MAX_B * hcH);
        d_HNorm    = allocZero<__half>((size_t)MAX_B * hcH);
        d_HCMid    = allocZero<__half>((size_t)MAX_B * hcLR);
        d_HCMixW   = allocZero<__half>((size_t)MAX_B * hcH);
        d_mixed    = allocZero<__half>((size_t)MAX_B * H);
        d_injW     = allocZero<float>((size_t)MAX_B * hc);
        d_blockOut = allocZero<float>((size_t)MAX_B * H);

        int maxK = std::max(H, std::max(valDim, nQ * hd));
        int maxPrefillN = std::max(qkvStride, std::max(inStride, std::max(H, sharedInter)));
        size_t yrawElems = std::max((size_t)MAX_B * maxPrefillN, (size_t)16u * MAX_M * 4096u);
        d_Xh       = allocZero<__half>((size_t)MAX_B * maxK);
        d_Xh4      = allocZero<uint64_t>(maxK);
        d_Yraw     = allocZero<float>(yrawElems);

        d_pleEmb       = allocZero<__half>((size_t)MAX_B * cfg.ple_embed_dim);
        d_pleKey       = allocZero<float>((size_t)MAX_B * hcH);
        d_pleVal       = allocZero<float>((size_t)MAX_B * H);
        d_pleGV        = allocZero<float>((size_t)MAX_B * hcH);
        d_pleGVNorm    = allocZero<float>((size_t)MAX_B * hcH);
        d_pleConvState = allocZero<float>(9u * hcH);

        d_inAll       = allocZero<float>((size_t)MAX_B * inStride);
        d_convOut     = allocZero<float>((size_t)MAX_B * convDim);
        d_g           = allocZero<float>((size_t)MAX_B * Hv);
        d_beta        = allocZero<float>((size_t)MAX_B * Hv);
        d_gdnY        = allocZero<float>((size_t)MAX_B * valDim);
        d_attnOutHalf = allocZero<__half>((size_t)MAX_B * std::max(valDim, nQ * hd));
        for (int i = 0; i < linCnt; ++i) {
            d_gdnConvStates.push_back(allocZero<float>(3u * convDim));
            d_gdnStates.push_back(allocZero<float>((size_t)Hv * 128u * 128u));
        }

        d_qkv  = allocZero<float>((size_t)MAX_B * qkvStride);
        d_q    = allocZero<float>((size_t)MAX_B * nQ * hd);
        d_gate = allocZero<float>((size_t)MAX_B * nQ * hd);
        size_t kvBytes = kvIsQ4 ? 144u : 272u;
        size_t kvPerLayer = (size_t)ctxCap * nKV * kvBytes;
        size_t idxGroups = (size_t)(ctxCap / 4 + 1);
        d_idxQK     = allocZero<float>((size_t)MAX_B * 640u);
        d_idxQ      = allocZero<float>((size_t)MAX_B * 4u * 128u);
        d_idxScores = allocZero<float>((size_t)MAX_B * idxGroups);
        d_topGroups = allocZero<uint32_t>((size_t)MAX_B * 512u);
        for (int i = 0; i < qsaCnt; ++i) {
            d_kCaches.push_back(allocZero<uint8_t>(kvPerLayer));
            d_vCaches.push_back(allocZero<uint8_t>(kvPerLayer));
            d_idxKCaches.push_back(allocZero<__half>(idxGroups * 128u));
            d_idxKTails.push_back(allocZero<float>(4u * 128u));
        }

        d_routerLogits = allocZero<float>((size_t)MAX_B * numExp);
        d_topkIds      = allocZero<uint32_t>((size_t)MAX_B * topK);
        d_topkW        = allocZero<float>((size_t)MAX_B * topK);
        d_sharedGate   = allocZero<float>(MAX_B);
        d_sharedG      = allocZero<float>((size_t)MAX_B * sharedInter);
        d_sharedU      = allocZero<float>((size_t)MAX_B * sharedInter);
        d_sharedAct    = allocZero<__half>((size_t)MAX_B * sharedInter);
        d_sharedDown   = allocZero<float>((size_t)MAX_B * H);
        d_moeXh        = allocZero<__half>((size_t)MAX_B * topK * H);
        d_moeXhU       = allocZero<__half>((size_t)MAX_B * topK * H);
        d_moeG         = allocZero<float>((size_t)MAX_B * topK * moeInter);
        d_moeU         = allocZero<float>((size_t)MAX_B * topK * moeInter);
        d_moeAct       = allocZero<__half>((size_t)MAX_B * topK * moeInter);
        d_moeDown      = allocZero<float>((size_t)MAX_B * topK * H);
        d_uExpId       = allocZero<uint32_t>(32);
        d_uCnt         = allocZero<uint32_t>(32);
        d_uSlots       = allocZero<uint4>(32);
        d_uTotal       = allocZero<uint32_t>(1);
        d_csrSlots     = allocZero<uint32_t>((size_t)MAX_B * topK);
        d_chunkExp     = allocZero<uint32_t>(MAX_CHUNKS);
        d_chunkOff     = allocZero<uint32_t>(MAX_CHUNKS);
        d_chunkCnt     = allocZero<uint32_t>(MAX_CHUNKS);
        d_nChunks      = allocZero<uint32_t>(1);

        d_logits = allocZero<float>((size_t)MAX_M * V);
        d_partV  = allocZero<float>((size_t)MAX_M * 256u);
        d_partI  = allocZero<uint32_t>((size_t)MAX_M * 256u);
        d_argmax = allocZero<uint32_t>(MAX_M);

        d_trunkH      = allocZero<float>((size_t)MAX_B * hcH);
        d_mtpH        = allocZero<float>((size_t)MAX_B * hcH);
        d_mtpEmbHalf  = allocZero<__half>((size_t)MAX_B * H);
        d_mtpEmbNorm  = allocZero<__half>((size_t)MAX_B * H);
        d_mtpFcHid    = allocZero<float>((size_t)MAX_B * hcH);
        d_mtpFcEmb    = allocZero<float>((size_t)MAX_B * H);
        d_mtpPleGVNorm = allocZero<float>((size_t)MAX_M * hcH);

        if (mtp.valid) {
            d_mtpKCache    = allocZero<uint8_t>(kvPerLayer);
            d_mtpVCache    = allocZero<uint8_t>(kvPerLayer);
            d_mtpIdxKCache = allocZero<__half>(idxGroups * 128u);
            d_mtpIdxKTail  = allocZero<float>(4u * 128u);
        }
        for (int i = 0; i < linCnt; ++i) {
            d_mtpConvIn.push_back(allocZero<float>((size_t)MAX_M * convDim));
            d_mtpConvOut.push_back(allocZero<float>((size_t)MAX_M * convDim));
            d_mtpG.push_back(allocZero<float>((size_t)MAX_M * Hv));
            d_mtpBeta.push_back(allocZero<float>((size_t)MAX_M * Hv));
        }
        for (int i = 0; i < qsaCnt; ++i) {
            d_mtpIdxQK.push_back(allocZero<float>((size_t)MAX_M * 640u));
        }

        size_t freeMem = 0, totalMem = 0;
        cudaMemGetInfo(&freeMem, &totalMem);
        fprintf(stderr, "[qwen4-cuda] Ready: 40L (%d GDN + %d QSA, MTP=%s), KV(%s,%d)=%.1f MiB, VRAM used=%.2f / %.2f GiB\n",
                linCnt, qsaCnt, mtp.valid ? "yes" : "no", kvIsQ4 ? "Q4_0" : "Q8_0", ctxCap,
                (double)(qsaCnt * 2 * kvPerLayer) / 1048576.0,
                (double)(totalMem - freeMem) / 1073741824.0, (double)totalMem / 1073741824.0);
    }

    void resetState() {
        pos = 0; mtpPos = 0;
        pleHistory[0] = pleHistory[1] = cfg.eos_token_id;
        std::fill(seenCount.begin(), seenCount.end(), 0u);
        CUDA_CHECK(cudaMemsetAsync(d_pleConvState, 0, 9u * hcH * sizeof(float), stream));
        for (auto* p : d_gdnConvStates) CUDA_CHECK(cudaMemsetAsync(p, 0, 3u * convDim * sizeof(float), stream));
        for (auto* p : d_gdnStates)     CUDA_CHECK(cudaMemsetAsync(p, 0, (size_t)Hv * 128u * 128u * sizeof(float), stream));
        for (auto* p : d_idxKTails)     CUDA_CHECK(cudaMemsetAsync(p, 0, 4u * 128u * sizeof(float), stream));
        if (d_mtpIdxKTail)              CUDA_CHECK(cudaMemsetAsync(d_mtpIdxKTail, 0, 4u * 128u * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ---- Kernel Launch Wrappers (via runbare C ABI) ----
    void encF16GemvF32(const __half* W, const __half* X, float* Y, int N, int K, int B,
                       int outStride = -1, int outColOff = 0, float scale = 1.0f, uint32_t act = 0u) {
        rb_qwen4_f16_gemv_f32(W, X, Y, B, N, K, outStride, outColOff, scale, act, stream);
    }

    void encDenseF32(const DenseRef& d, const __half* X, float* Y, int N, int K, int B,
                     int outStride = -1, int outColOff = 0, float scale = 1.0f, uint32_t act = 0u) {
        rb_qwen4_dense_f32(d.w, d.s, d.isQ8 ? 1 : 0, X, Y, B, N, K, outStride, outColOff, scale, act, stream);
    }

    void encDenseF16(const DenseRef& d, const __half* X, __half* Y, int N, int K, int B,
                     float scale = 1.0f, uint32_t act = 0u) {
        rb_qwen4_dense_f16(d.w, d.s, d.isQ8 ? 1 : 0, X, Y, B, N, K, scale, act, stream);
    }

    void encEXL3(const EXL3Ref& lin, const __half* X, float* Y, int B,
                 int outStride = -1, int outColOff = 0, uint32_t addRes = 0u, int nLimit = -1) {
        int N = (nLimit > 0) ? ((nLimit + 127) & ~127) : lin.rows;
        rb_qwen4_exl3_linear(
            lin.t, lin.suh, lin.svh, lin.mode, lin.isMcg ? 1 : 0,
            X, Y, d_Xh, d_Xh4, d_Yraw, B, N, lin.K, outStride, outColOff, addRes, stream);
    }

    void encHCPre(const HCRefs& hcRef, const float* hBuf, int B) {
        float eps = (float)cfg.rms_norm_eps;
        float invHC = 1.0f / (float)hc;
        rb_qwen4_hc_grouped_rmsnorm(hBuf, hcRef.norm, d_HNorm, B, H, hc, eps, stream);
        encDenseF16(hcRef.down, d_HNorm, d_HCMid, hcLR, hcH, B, invHC, 1u);
        if (hcRef.up.isQ8) {
            rb_qwen4_hc_up_mean_q8(
                (const int8_t*)hcRef.up.w, hcRef.up.s, d_HCMid, d_HNorm, d_mixed, B, H, hcLR, hc, stream);
        } else {
            encDenseF16(hcRef.up, d_HCMid, d_HCMixW, hcH, hcLR, B, 1.0f, 2u);
            rb_qwen4_hc_stream_mean(d_HNorm, d_HCMixW, d_mixed, B, H, hc, stream);
        }
        if (hcRef.inject) {
            encF16GemvF32(hcRef.inject, d_HNorm, d_injW, hc, hcH, B, -1, 0, invHC, 3u);
        }
    }

    void encHCInject(float* hBuf, int B) {
        rb_qwen4_hc_inject(hBuf, d_blockOut, d_injW, B, H, hc, stream);
    }

    void encQSA(const QSARefs& qsa, uint8_t* kCache, uint8_t* vCache,
                __half* idxKCache, float* idxKTail, float* saveIdxQKDst,
                const uint32_t* posDevPtr, int posHint, int B, bool commitIdxTail, bool useSparse) {
        encEXL3(qsa.q, d_mixed, d_qkv, B, qkvStride, 0);
        encEXL3(qsa.k, d_mixed, d_qkv, B, qkvStride, nQ * hd * 2);
        encEXL3(qsa.v, d_mixed, d_qkv, B, qkvStride, nQ * hd * 2 + nKV * hd);

        float theta = (float)cfg.rope_theta;
        float eps   = (float)cfg.rms_norm_eps;
        uint32_t uKvQ4 = kvIsQ4 ? 1u : 0u;
        rb_qwen4_full_prep_qkv(
            d_qkv, d_q, d_gate, qsa.qNorm, qsa.kNorm, kCache, vCache,
            posDevPtr, B, nQ, nKV, qkvStride, theta, uKvQ4, eps, stream);

        bool needIndexer = (ctxCap > cfg.index_token_budget) || forceSparse;
        if (needIndexer) {
            float* idxDst = saveIdxQKDst ? saveIdxQKDst : d_idxQK;
            encEXL3(qsa.idxQK, d_mixed, idxDst, B);
            rb_qwen4_qsa_idx_prep(
                idxDst, d_idxQ, qsa.idxQNorm, qsa.idxKNorm, idxKTail, idxKCache,
                posDevPtr, B, theta, eps, commitIdxTail ? 1u : 0u, stream);
        }

        if (useSparse) {
            int maxG = std::max(1, (posHint + B) / 4);
            rb_qwen4_qsa_idx_score(d_idxQ, idxKCache, d_idxScores, posDevPtr, B, maxG, stream);
            rb_qwen4_qsa_idx_topk512(d_idxScores, d_topGroups, posDevPtr, B, maxG, stream);
            rb_qwen4_qsa_sdpa_sparse(d_q, d_gate, kCache, vCache, d_topGroups, d_attnOutHalf, posDevPtr, B, nQ, nKV, uKvQ4, stream);
        } else {
            rb_qwen4_full_sdpa_splitk(d_q, d_gate, kCache, vCache, d_attnOutHalf, posDevPtr, B, nQ, nKV, uKvQ4, stream);
        }
        encEXL3(qsa.o, d_attnOutHalf, d_blockOut, B);
    }

    void encMoE(const MoERefs& moe, int B) {
        encDenseF32(moe.gate, d_mixed, d_routerLogits, numExp, H, B);
        rb_qwen4_moe_router_topk(d_routerLogits, d_topkIds, d_topkW, B, topK, stream);

        // Shared expert
        encF16GemvF32(moe.sharedGate, d_mixed, d_sharedGate, 1, H, B, -1, 0, 1.0f, 2u);
        encEXL3(moe.sharedG, d_mixed, d_sharedG, B);
        encEXL3(moe.sharedU, d_mixed, d_sharedU, B);
        int shCnt = B * sharedInter;
        rb_qwen4_swiglu_pair(d_sharedG, d_sharedU, d_sharedAct, shCnt, stream);
        encEXL3(moe.sharedD, d_sharedAct, d_sharedDown, B);

        auto isSpecMoE = [](int m) { return m == 0 || m == 1 || m == 2 || m == 3 || m == 5 || m == 8; };
        bool canFastGU = (moe.expGateMode == moe.expUpMode) && (moe.expGateMcg == moe.expUpMcg) && isSpecMoE(moe.expGateMode);
        bool canDedup  = isSpecMoE(moe.expGateMode) && isSpecMoE(moe.expUpMode) && isSpecMoE(moe.expDownMode);

        if (B == 1 && canFastGU) {
            rb_qwen4_moe_had128_pre_gu(
                d_mixed, moe.expGateSuh, moe.expUpSuh, d_topkIds, d_moeXh, d_moeXhU, H, topK, stream);
            rb_qwen4_moe_exl3_gemv_gu(
                moe.expGateT, moe.expGateSvh, moe.expUpT, moe.expUpSvh, moe.expMeta, d_topkIds,
                d_moeXh, d_moeXhU, d_moeG, d_moeU, moe.expGateMode, moe.expGateMcg ? 1 : 0,
                moeInter, H, topK, numExp, stream);
            int actC = topK * moeInter;
            rb_qwen4_swiglu_pair(d_moeG, d_moeU, d_moeAct, actC, stream);
            rb_qwen4_moe_had128_pre(d_moeAct, moe.expDownSuh, d_topkIds, d_moeXh, 1, moeInter, topK, 1u, stream);
            rb_qwen4_moe_exl3_gemv(
                moe.expDownT, moe.expDownSvh, moe.expMeta, d_topkIds, d_moeXh, d_moeDown,
                moe.expDownMode, moe.expDownMcg ? 1 : 0, 1, H, moeInter, topK, numExp, 2u, stream);
        } else if (B >= 2 && B <= 4 && canDedup) {
            for (int b0 = 0; b0 < B; b0 += 4) {
                int cntB = std::min(4, B - b0);
                int maxSlots = cntB * topK;
                const uint32_t* idsP = d_topkIds + (size_t)b0 * topK;
                const __half*   mixP = d_mixed   + (size_t)b0 * H;
                __half*         xhP  = d_moeXh   + (size_t)b0 * topK * H;
                float*          gP   = d_moeG    + (size_t)b0 * topK * moeInter;
                float*          uP   = d_moeU    + (size_t)b0 * topK * moeInter;
                __half*         actP = d_moeAct  + (size_t)b0 * topK * moeInter;
                float*          dnP  = d_moeDown + (size_t)b0 * topK * H;

                rb_qwen4_moe_group_batch(idsP, d_uExpId, d_uCnt, d_uSlots, d_uTotal, cntB, topK, stream);

                rb_qwen4_moe_had128_pre(mixP, moe.expGateSuh, idsP, xhP, cntB, H, topK, 0u, stream);
                rb_qwen4_moe_exl3_dedup(moe.expGateT, moe.expGateSvh, moe.expMeta, d_uExpId, d_uCnt, d_uSlots, d_uTotal,
                                        xhP, gP, moe.expGateMode, moe.expGateMcg ? 1 : 0, moeInter, H, numExp, 0u, maxSlots, stream);

                rb_qwen4_moe_had128_pre(mixP, moe.expUpSuh, idsP, xhP, cntB, H, topK, 0u, stream);
                rb_qwen4_moe_exl3_dedup(moe.expUpT, moe.expUpSvh, moe.expMeta, d_uExpId, d_uCnt, d_uSlots, d_uTotal,
                                        xhP, uP, moe.expUpMode, moe.expUpMcg ? 1 : 0, moeInter, H, numExp, 1u, maxSlots, stream);

                int actC = maxSlots * moeInter;
                rb_qwen4_swiglu_pair(gP, uP, actP, actC, stream);

                __half* xhDnP = d_moeXh + (size_t)b0 * topK * moeInter;
                rb_qwen4_moe_had128_pre(actP, moe.expDownSuh, idsP, xhDnP, cntB, moeInter, topK, 1u, stream);
                rb_qwen4_moe_exl3_dedup(moe.expDownT, moe.expDownSvh, moe.expMeta, d_uExpId, d_uCnt, d_uSlots, d_uTotal,
                                        xhDnP, dnP, moe.expDownMode, moe.expDownMcg ? 1 : 0, H, moeInter, numExp, 2u, maxSlots, stream);
            }
        } else if (B >= 5 && canDedup) {
            int nSlots = B * topK;
            int maxC   = std::min(MAX_CHUNKS, std::min(numExp, nSlots) + nSlots / 16 + 1);
            rb_qwen4_moe_csr_bin(d_topkIds, d_csrSlots, d_chunkExp, d_chunkOff, d_chunkCnt, d_nChunks, nSlots, stream);

            rb_qwen4_moe_had128_pre(d_mixed, moe.expGateSuh, d_topkIds, d_moeXh, B, H, topK, 0u, stream);
            rb_qwen4_moe_exl3_wmma16x128(moe.expGateT, moe.expGateSvh, moe.expMeta, d_csrSlots, d_chunkExp, d_chunkOff, d_chunkCnt, d_nChunks,
                                         d_moeXh, d_moeG, moe.expGateMode, moe.expGateMcg ? 1 : 0, moeInter, H, numExp, 0u, maxC, stream);

            rb_qwen4_moe_had128_pre(d_mixed, moe.expUpSuh, d_topkIds, d_moeXh, B, H, topK, 0u, stream);
            rb_qwen4_moe_exl3_wmma16x128(moe.expUpT, moe.expUpSvh, moe.expMeta, d_csrSlots, d_chunkExp, d_chunkOff, d_chunkCnt, d_nChunks,
                                         d_moeXh, d_moeU, moe.expUpMode, moe.expUpMcg ? 1 : 0, moeInter, H, numExp, 1u, maxC, stream);

            int actC = nSlots * moeInter;
            rb_qwen4_swiglu_pair(d_moeG, d_moeU, d_moeAct, actC, stream);

            rb_qwen4_moe_had128_pre(d_moeAct, moe.expDownSuh, d_topkIds, d_moeXh, B, moeInter, topK, 1u, stream);
            rb_qwen4_moe_exl3_wmma16x128(moe.expDownT, moe.expDownSvh, moe.expMeta, d_csrSlots, d_chunkExp, d_chunkOff, d_chunkCnt, d_nChunks,
                                         d_moeXh, d_moeDown, moe.expDownMode, moe.expDownMcg ? 1 : 0, H, moeInter, numExp, 2u, maxC, stream);
        } else {
            rb_qwen4_moe_had128_pre(d_mixed, moe.expGateSuh, d_topkIds, d_moeXh, B, H, topK, 0u, stream);
            rb_qwen4_moe_exl3_gemv(moe.expGateT, moe.expGateSvh, moe.expMeta, d_topkIds, d_moeXh, d_moeG,
                                   moe.expGateMode, moe.expGateMcg ? 1 : 0, B, moeInter, H, topK, numExp, 0u, stream);
            rb_qwen4_moe_had128_pre(d_mixed, moe.expUpSuh, d_topkIds, d_moeXh, B, H, topK, 0u, stream);
            rb_qwen4_moe_exl3_gemv(moe.expUpT, moe.expUpSvh, moe.expMeta, d_topkIds, d_moeXh, d_moeU,
                                   moe.expUpMode, moe.expUpMcg ? 1 : 0, B, moeInter, H, topK, numExp, 1u, stream);
            int actC = B * topK * moeInter;
            rb_qwen4_swiglu_pair(d_moeG, d_moeU, d_moeAct, actC, stream);
            rb_qwen4_moe_had128_pre(d_moeAct, moe.expDownSuh, d_topkIds, d_moeXh, B, moeInter, topK, 1u, stream);
            rb_qwen4_moe_exl3_gemv(moe.expDownT, moe.expDownSvh, moe.expMeta, d_topkIds, d_moeXh, d_moeDown,
                                   moe.expDownMode, moe.expDownMcg ? 1 : 0, B, H, moeInter, topK, numExp, 2u, stream);
        }

        rb_qwen4_moe_reduce_shared(d_moeDown, d_topkW, d_sharedDown, d_sharedGate, d_blockOut, B, H, topK, stream);
    }

    void encArgmax(int B, int vLimit = -1) {
        int vc = (vLimit > 0) ? vLimit : V;
        rb_qwen4_argmax_vocab(d_logits, d_partV, d_partI, d_argmax, B, vc, stream);
    }

    // Core GPU forward encoder (graph-capturable when !useSparse!)
    void encodeForwardGPU(int B, bool commitState, bool saveMtpCommit, int logitsMode, bool saveTrunkH, bool useSparse) {
        float eps = (float)cfg.rms_norm_eps;
        rb_qwen4_hc_expand(d_embHalf, d_H, B, H, hc, stream);

        for (const auto& layer : layers) {
            if (layer.hasPLE) {
                encF16GemvF32(layer.ple.keyProj,   d_pleEmb, d_pleKey, hcH, cfg.ple_embed_dim, B);
                encF16GemvF32(layer.ple.valueProj, d_pleEmb, d_pleVal, H,   cfg.ple_embed_dim, B);
                float* gvNormDst = saveMtpCommit ? d_mtpPleGVNorm : d_pleGVNorm;
                rb_qwen4_ple_gate_norm(
                    d_H, d_pleKey, d_pleVal, layer.ple.normKey, layer.ple.normQuery, layer.ple.normConv,
                    d_pleGV, gvNormDst, B, H, hc, eps, stream);
                rb_qwen4_ple_dilated_conv_add(
                    d_H, d_pleGV, gvNormDst, d_pleConvState, layer.ple.conv1d, B, hcH, commitState ? 1u : 0u, stream);
            }

            encHCPre(layer.attnHC, d_H, B);

            if (layer.isLinear) {
                int li = layer.linIdx;
                encEXL3(layer.gdnQKV, d_mixed, d_inAll, B, inStride, 0);
                encEXL3(layer.gdnZ,   d_mixed, d_inAll, B, inStride, convDim);
                encF16GemvF32(layer.gdnAB, d_mixed, d_inAll, 2 * Hv, H, B, inStride, convDim + valDim);

                if (saveMtpCommit) {
                    rb_qwen4_copy_gdn_conv_in(d_inAll, d_mtpConvIn[li], B, convDim, inStride, stream);
                }

                float* convOutDst = saveMtpCommit ? d_mtpConvOut[li] : d_convOut;
                float* gDst       = saveMtpCommit ? d_mtpG[li]       : d_g;
                float* betaDst    = saveMtpCommit ? d_mtpBeta[li]    : d_beta;

                rb_qwen4_gdn_conv_silu(
                    d_inAll, d_gdnConvStates[li], layer.gdnConv, convOutDst, B, convDim, inStride, commitState ? 1u : 0u, stream);
                rb_qwen4_gdn_prep_qk_gb(
                    convOutDst, d_inAll, layer.gdnALog, layer.gdnDtBias, gDst, betaDst,
                    B, Hk, Hv, convDim, inStride, convDim + valDim, stream);
                rb_qwen4_gdn_recurrence(
                    convOutDst, gDst, betaDst, d_gdnStates[li], d_gdnY, B, Hk, Hv, convDim, commitState ? (uint32_t)B : 0u, stream);
                rb_qwen4_gdn_norm_gate_sigmoid(
                    d_gdnY, d_inAll, layer.gdnNorm, d_attnOutHalf, B, Hv, convDim, inStride, eps, stream);
                encEXL3(layer.gdnOut, d_attnOutHalf, d_blockOut, B);
            } else {
                int qi = layer.qsaIdx;
                encQSA(layer.qsa, d_kCaches[qi], d_vCaches[qi], d_idxKCaches[qi], d_idxKTails[qi],
                       saveMtpCommit ? d_mtpIdxQK[qi] : nullptr,
                       d_pos, pos, B, commitState, useSparse);
            }

            encHCInject(d_H, B);
            encHCPre(layer.mlpHC, d_H, B);
            encMoE(layer.moe, B);
            encHCInject(d_H, B);
        }

        if (saveTrunkH) {
            CUDA_CHECK(cudaMemcpyAsync(d_trunkH, d_H, (size_t)B * hcH * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }

        if (logitsMode == 1) {
            encHCPre(finalHC, d_H, B);
            encEXL3(lmHead, d_mixed + (size_t)(B - 1) * H, d_logits, 1);
            encArgmax(1);
        } else if (logitsMode == 2) {
            encHCPre(finalHC, d_H, B);
            encEXL3(lmHead, d_mixed, d_logits, B);
            encArgmax(B);
        }
    }

    std::vector<int> forward(const std::vector<int>& tokens, bool commitState = true,
                             bool saveMtpCommit = false, int logitsMode = 1, bool saveTrunkH = false) {
        int B = (int)tokens.size();
        double t0 = now_ms();
        codecs.decodeEmbeddings(tokens, H, h_emb);
        double t1 = now_ms();
        codecs.lookupPLE(pleHistory, tokens, cfg.eos_token_id, h_ple);
        double t2 = now_ms();

        if (commitState) {
            if (B >= 2) { pleHistory[0] = tokens[B - 2]; pleHistory[1] = tokens[B - 1]; }
            else        { pleHistory[0] = pleHistory[1]; pleHistory[1] = tokens[0]; }
        }

        *h_pos = (uint32_t)pos;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_embHalf, h_emb, (size_t)B * H * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pleEmb,  h_ple, (size_t)B * cfg.ple_embed_dim * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));

        bool useSparse = (pos + B > cfg.index_token_budget) || forceSparse;

        if (useGraph && !useSparse && B == 1 && commitState && !saveMtpCommit && logitsMode == 1 && !saveTrunkH) {
            if (!graphB1Dense) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                encodeForwardGPU(1, true, false, 1, false, false);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&graphB1Dense, g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(graphB1Dense, stream));
        } else if (useGraph && !useSparse && B >= 2 && B <= MAX_M && !commitState && saveMtpCommit && logitsMode == 2 && saveTrunkH) {
            if (!graphVerifyDense[B]) {
                cudaGraph_t g;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                encodeForwardGPU(B, false, true, 2, true, false);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&graphVerifyDense[B], g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(graphVerifyDense[B], stream));
        } else {
            encodeForwardGPU(B, commitState, saveMtpCommit, logitsMode, saveTrunkH, useSparse);
        }

        int nOut = (logitsMode == 2) ? B : (logitsMode == 1 ? 1 : 0);
        if (nOut > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax, d_argmax, nOut * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t3 = now_ms();

        if (B == 1 && commitState) {
            sumEmbMs += (t1 - t0);
            sumPleMs += (t2 - t1);
            sumGpuMs += (t3 - t2);
            decSteps += 1;
        }
        if (commitState) pos += B;

        std::vector<int> out(nOut);
        for (int i = 0; i < nOut; ++i) out[i] = (int)h_argmax[i];
        return out;
    }

    void encodeMtpGPU(int B, const float* hiddenSrc, bool computeLogits, bool useSparse) {
        float eps = (float)cfg.rms_norm_eps;
        rb_qwen4_hc_grouped_rmsnorm(hiddenSrc, mtp.preFcNormHid, d_HNorm, B, H, hc, eps, stream);
        rb_qwen4_rmsnorm_half(d_mtpEmbHalf, mtp.preFcNormEmb, d_mtpEmbNorm, B, H, eps, stream);
        encEXL3(mtp.fcHid, d_HNorm, d_mtpFcHid, B * hc);
        encEXL3(mtp.fcEmb, d_mtpEmbNorm, d_mtpFcEmb, B);
        rb_qwen4_mtp_combine_streams(d_mtpFcHid, d_mtpFcEmb, d_mtpH, B, H, hc, mtpAvgTap ? 1u : 0u, stream);

        encHCPre(mtp.attnHC, d_mtpH, B);
        encQSA(mtp.qsa, d_mtpKCache, d_mtpVCache, d_mtpIdxKCache, d_mtpIdxKTail, nullptr,
               d_mtpPos, mtpPos, B, true, useSparse);
        encHCInject(d_mtpH, B);
        encHCPre(mtp.mlpHC, d_mtpH, B);
        encMoE(mtp.moe, B);
        encHCInject(d_mtpH, B);

        if (computeLogits) {
            int draftV = std::min(V, 65536);
            encHCPre(mtp.hcMixer, d_mtpH, B);
            encEXL3(lmHead, d_mixed + (size_t)(B - 1) * H, d_logits, 1, -1, 0, 0u, draftV);
            encArgmax(1, draftV);
        }
    }

    int mtpForward(const std::vector<int>& tokens, const float* hiddenSrc, int trunkSlotForGraph, bool computeLogits) {
        if (!mtp.valid) return 0;
        int B = (int)tokens.size();
        codecs.decodeEmbeddings(tokens, H, h_emb);
        *h_mtpPos = (uint32_t)mtpPos;
        CUDA_CHECK(cudaMemcpyAsync(d_mtpPos, h_mtpPos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_mtpEmbHalf, h_emb, (size_t)B * H * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));

        bool useSparse = (mtpPos + B > cfg.index_token_budget) || forceSparse;
        if (useGraph && !useSparse && B == 1 && computeLogits) {
            if (trunkSlotForGraph == -1) {
                if (!graphMtpDraftSelf) {
                    cudaGraph_t g;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    encodeMtpGPU(1, d_mtpH, true, false);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&graphMtpDraftSelf, g, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                }
                CUDA_CHECK(cudaGraphLaunch(graphMtpDraftSelf, stream));
            } else if (trunkSlotForGraph >= 0 && trunkSlotForGraph < MAX_M) {
                if (!graphMtpDraftTrunk[trunkSlotForGraph]) {
                    cudaGraph_t g;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    encodeMtpGPU(1, d_trunkH + (size_t)trunkSlotForGraph * hcH, true, false);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&graphMtpDraftTrunk[trunkSlotForGraph], g, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                }
                CUDA_CHECK(cudaGraphLaunch(graphMtpDraftTrunk[trunkSlotForGraph], stream));
            } else {
                encodeMtpGPU(B, hiddenSrc, computeLogits, useSparse);
            }
        } else {
            encodeMtpGPU(B, hiddenSrc, computeLogits, useSparse);
        }

        if (computeLogits) {
            CUDA_CHECK(cudaMemcpyAsync(h_argmax, d_argmax, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        mtpPos += B;
        return computeLogits ? (int)h_argmax[0] : 0;
    }

    void commitMtpState(const std::vector<int>& verifyTokens, int count) {
        *h_pos = (uint32_t)pos;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        rb_qwen4_ple_conv_commit(d_mtpPleGVNorm, d_pleConvState, count, hcH, stream);

        for (const auto& layer : layers) {
            if (layer.isLinear) {
                int li = layer.linIdx;
                rb_qwen4_gdn_conv_silu(
                    d_mtpConvIn[li], d_gdnConvStates[li], layer.gdnConv, d_convOut, count, convDim, convDim, 1u, stream);
                rb_qwen4_gdn_recurrence(
                    d_mtpConvOut[li], d_mtpG[li], d_mtpBeta[li], d_gdnStates[li], d_gdnY, count, Hk, Hv, convDim, (uint32_t)count, stream);
            } else if (ctxCap > cfg.index_token_budget || forceSparse) {
                int qi = layer.qsaIdx;
                rb_qwen4_qsa_idx_prep(
                    d_mtpIdxQK[qi], d_idxQ, layer.qsa.idxQNorm, layer.qsa.idxKNorm,
                    d_idxKTails[qi], d_idxKCaches[qi], d_pos, count, (float)cfg.rope_theta, (float)cfg.rms_norm_eps, 1u, stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (count >= 2) { pleHistory[0] = verifyTokens[count - 2]; pleHistory[1] = verifyTokens[count - 1]; }
        else if (count == 1) { pleHistory[0] = pleHistory[1]; pleHistory[1] = verifyTokens[0]; }
        pos += count;
    }

    // ---- Stochastic Sampling & Lossless Rejection Sampling ----
    std::vector<std::pair<int, float>> computeTopDist(int batchIdx, int vocabCount, const SampleParams& params) {
        CUDA_CHECK(cudaMemcpy(h_logits + (size_t)batchIdx * V, d_logits + (size_t)batchIdx * V,
                              (size_t)vocabCount * sizeof(float), cudaMemcpyDeviceToHost));
        const float* lp = h_logits + (size_t)batchIdx * V;
        float invT = 1.0f / std::max(params.temperature, 1e-5f);
        int k = std::max(1, std::min(params.topK > 0 ? params.topK : 64, 128));
        std::vector<float> topV(k, -1e30f);
        std::vector<int>   topI(k, 0);
        float minV = -1e30f; int minIdx = 0;
        float pp = params.presencePenalty;
        for (int i = 0; i < vocabCount; ++i) {
            float v = lp[i] - ((pp > 1e-6f && seenCount[i] > 0) ? pp : 0.0f);
            if (v > minV) {
                topV[minIdx] = v; topI[minIdx] = i;
                minV = topV[0]; minIdx = 0;
                for (int j = 1; j < k; ++j) if (topV[j] < minV) { minV = topV[j]; minIdx = j; }
            }
        }
        std::vector<std::pair<float, int>> pairs(k);
        for (int i = 0; i < k; ++i) pairs[i] = {topV[i], topI[i]};
        std::sort(pairs.begin(), pairs.end(), [](auto& a, auto& b){ return a.first > b.first; });
        float maxL = pairs[0].first;
        std::vector<float> probs(k);
        float sumP = 0.0f;
        for (int i = 0; i < k; ++i) { probs[i] = expf((pairs[i].first - maxL) * invT); sumP += probs[i]; }
        if (sumP <= 0.0f) return {{pairs[0].second, 1.0f}};
        float cum = 0.0f, thresh = params.topP * sumP;
        int cut = k;
        for (int i = 0; i < k; ++i) { cum += probs[i]; if (cum >= thresh) { cut = i + 1; break; } }
        float invC = 1.0f / std::max(cum, 1e-12f);
        std::vector<std::pair<int, float>> out;
        out.reserve(cut);
        for (int i = 0; i < cut; ++i) out.push_back({pairs[i].second, probs[i] * invC});
        return out;
    }

    float nextRand() {
        return (float)((rng() >> 11) * (1.0 / 9007199254740992.0));
    }

    int sampleFromDist(const std::vector<std::pair<int, float>>& dist) {
        if (dist.empty()) return 0;
        float r = nextRand(), acc = 0.0f;
        for (const auto& item : dist) { acc += item.second; if (acc >= r) return item.first; }
        return dist.back().first;
    }

    std::pair<int, double> prefill(const std::vector<int>& tokens, bool useMtp, const SampleParams& params) {
        double t0 = now_ms();
        int idx = 0, firstTok = 0;
        std::vector<int> lastChunk;
        bool stochastic = params.temperature > 1e-5f;
        while (idx < (int)tokens.size()) {
            int end = std::min(idx + MAX_B, (int)tokens.size());
            std::vector<int> chunk(tokens.begin() + idx, tokens.begin() + end);
            bool isLast = (end == (int)tokens.size());
            auto out = forward(chunk, true, false, isLast ? 1 : 0, isLast && useMtp && mtp.valid);
            if (isLast) {
                firstTok = stochastic ? sampleFromDist(computeTopDist(0, V, params)) : out[0];
                lastChunk = std::move(chunk);
            }
            idx = end;
        }
        if (useMtp && mtp.valid && lastChunk.size() > 1) {
            mtpPos = 0;
            int totalSeed = (int)lastChunk.size() - 1;
            int stepMax = std::max(1, MAX_B / hc);
            for (int sIdx = 0; sIdx < totalSeed; sIdx += stepMax) {
                int sEnd = std::min(sIdx + stepMax, totalSeed);
                std::vector<int> seedToks(lastChunk.begin() + sIdx + 1, lastChunk.begin() + sEnd + 1);
                mtpForward(seedToks, d_trunkH + (size_t)sIdx * hcH, -2, false);
            }
        }
        return {firstTok, now_ms() - t0};
    }

    struct GenStats { int gen = 0, cycles = 0, acc = 0, tot = 0; };

    GenStats generateWithMTP(int firstTok, int maxTokens, int draftK, const SampleParams& params,
                             const std::vector<int>& eosIds, std::vector<int>& outTokens,
                             std::function<bool(int)> onTok = nullptr) {
        auto isEos = [&](int t) {
            return std::find(eosIds.begin(), eosIds.end(), t) != eosIds.end();
        };
        auto emit = [&](int t) -> bool {
            if (isEos(t)) return false;
            outTokens.push_back(t);
            if (onTok && !onTok(t)) return false;
            return true;
        };
        bool stochastic = params.temperature > 1e-5f;
        if (draftK <= 0 || !mtp.valid) {
            int cur = firstTok, gen = 0;
            while (gen < maxTokens && pos + 1 < ctxCap) {
                if (!emit(cur)) break;
                if (cur >= 0 && cur < V) seenCount[cur]++;
                gen++;
                if (gen >= maxTokens) break;
                auto g = forward({cur}, true, false, 1, false);
                cur = stochastic ? sampleFromDist(computeTopDist(0, V, params)) : g[0];
            }
            return {gen, gen, 0, 0};
        }

        int curTok = firstTok;
        if (!emit(curTok)) return {0, 0, 0, 0};
        int gen = 1, cycles = 0, accDrafts = 0, totDrafts = 0;
        int lastPrefillSlot = (pos - 1) % MAX_B;
        if (lastPrefillSlot != 0) {
            CUDA_CHECK(cudaMemcpy(d_trunkH, d_trunkH + (size_t)lastPrefillSlot * hcH, hcH * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        int lastHidSlot = 0;
        int draftV = std::min(V, 65536);
        double sumDraftMs = 0.0, sumVerifyMs = 0.0, sumCommitMs = 0.0;

        while (gen < maxTokens && pos + draftK + 1 < ctxCap) {
            if (isEos(curTok)) break;
            if (curTok >= 0 && curTok < V) seenCount[curTok]++;
            int k = std::min(draftK, std::min(MAX_M - 1, maxTokens - gen));
            if (k <= 0) break;

            double td0 = now_ms();
            std::vector<int> drafts(k, 0);
            std::vector<std::vector<std::pair<int, float>>> draftDists(k);
            int mtpSavedPos = mtpPos;
            int d0 = mtpForward({curTok}, d_trunkH + (size_t)lastHidSlot * hcH, lastHidSlot, true);
            if (stochastic) { draftDists[0] = computeTopDist(0, draftV, params); drafts[0] = sampleFromDist(draftDists[0]); }
            else drafts[0] = d0;
            for (int j = 1; j < k; ++j) {
                int prev = drafts[j - 1];
                if (prev >= 0 && prev < V) seenCount[prev]++;
                int dj = mtpForward({prev}, d_mtpH, -1, true);
                if (stochastic) { draftDists[j] = computeTopDist(0, draftV, params); drafts[j] = sampleFromDist(draftDists[j]); }
                else drafts[j] = dj;
            }
            for (int j = 1; j < k; ++j) {
                int prev = drafts[j - 1];
                if (prev >= 0 && prev < V) seenCount[prev]--;
            }
            sumDraftMs += (now_ms() - td0);
            totDrafts += k;

            double tv0 = now_ms();
            std::vector<int> verifySeq;
            verifySeq.reserve(k + 1);
            verifySeq.push_back(curTok);
            for (int d : drafts) verifySeq.push_back(d);
            auto greedyOut = forward(verifySeq, false, true, 2, true);
            sumVerifyMs += (now_ms() - tv0);
            cycles++;

            int accepted = 0, nextTok = 0;
            if (stochastic) {
                auto findProb = [](const std::vector<std::pair<int, float>>& dist, int tok) -> float {
                    for (const auto& p : dist) if (p.first == tok) return p.second;
                    return 0.0f;
                };
                for (int j = 0; j < k; ++j) {
                    auto targetDist = computeTopDist(j, V, params);
                    int dTok = drafts[j];
                    float p_d = findProb(targetDist, dTok);
                    float q_d = std::max(findProb(draftDists[j], dTok), 1e-9f);
                    if (p_d >= q_d || nextRand() * q_d < p_d) {
                        accepted++;
                        if (dTok >= 0 && dTok < V) seenCount[dTok]++;
                    } else {
                        std::vector<std::pair<int, float>> resid;
                        float sumR = 0.0f;
                        for (const auto& it : targetDist) {
                            float diff = it.second - findProb(draftDists[j], it.first);
                            if (diff > 0.0f) { resid.push_back({it.first, diff}); sumR += diff; }
                        }
                        if (sumR > 1e-9f) {
                            for (auto& it : resid) it.second /= sumR;
                            nextTok = sampleFromDist(resid);
                        } else {
                            nextTok = sampleFromDist(targetDist);
                        }
                        break;
                    }
                }
                if (accepted == k) nextTok = sampleFromDist(computeTopDist(k, V, params));
            } else {
                for (int j = 0; j < k; ++j) {
                    if (greedyOut[j] == drafts[j]) {
                        accepted++;
                        if (drafts[j] >= 0 && drafts[j] < V) seenCount[drafts[j]]++;
                    } else {
                        nextTok = greedyOut[j];
                        break;
                    }
                }
                if (accepted == k) nextTok = greedyOut[k];
            }
            accDrafts += accepted;

            double tc0 = now_ms();
            commitMtpState(verifySeq, accepted + 1);
            sumCommitMs += (now_ms() - tc0);

            if (accepted == k) {
                mtpPos = mtpSavedPos + k;
                mtpForward({drafts[k - 1]}, d_trunkH + (size_t)(k - 1) * hcH, -2, false);
            } else {
                mtpPos = mtpSavedPos + accepted + 1;
            }
            lastHidSlot = accepted;

            bool stopped = false;
            for (int j = 0; j < accepted; ++j) {
                if (gen >= maxTokens || !emit(drafts[j])) { stopped = true; break; }
                gen++;
            }
            if (stopped) break;
            curTok = nextTok;
            if (gen >= maxTokens || !emit(curTok)) break;
            gen++;
        }

        if (cycles > 0) {
            fprintf(stderr, "[qwen4-cuda-mtp] cycles=%d tau=%.2f draft=%.2fms/cyc verify=%.2fms/cyc commit=%.2fms/cyc\n",
                    cycles, (double)(gen - 1) / cycles, sumDraftMs / cycles, sumVerifyMs / cycles, sumCommitMs / cycles);
        }
        return {gen, cycles, accDrafts, totDrafts};
    }

    void profileDecode(int tok) {
        for (int i = 0; i < 3; ++i) forward({tok}, true, false, 1, false);
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        auto timeFn = [&](auto fn) -> float {
            CUDA_CHECK(cudaEventRecord(e0, stream));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            return ms;
        };
        double tHC = 0, tGDN = 0, tQSA = 0, tMoESh = 0, tMoERt = 0, tLM = 0;
        const int reps = 5;
        for (int r = 0; r < reps; ++r) {
            tHC += timeFn([&]{
                for (const auto& l : layers) { encHCPre(l.attnHC, d_H, 1); encHCPre(l.mlpHC, d_H, 1); }
                encHCPre(finalHC, d_H, 1);
            });
            tGDN += timeFn([&]{
                for (const auto& l : layers) if (l.isLinear) {
                    encEXL3(l.gdnQKV, d_mixed, d_inAll, 1, inStride, 0);
                    encEXL3(l.gdnZ,   d_mixed, d_inAll, 1, inStride, convDim);
                    encF16GemvF32(l.gdnAB, d_mixed, d_inAll, 2 * Hv, H, 1, inStride, convDim + valDim);
                    encEXL3(l.gdnOut, d_attnOutHalf, d_blockOut, 1);
                }
            });
            tQSA += timeFn([&]{
                for (const auto& l : layers) if (!l.isLinear) {
                    encEXL3(l.qsa.q, d_mixed, d_qkv, 1, qkvStride, 0);
                    encEXL3(l.qsa.k, d_mixed, d_qkv, 1, qkvStride, nQ * hd * 2);
                    encEXL3(l.qsa.v, d_mixed, d_qkv, 1, qkvStride, nQ * hd * 2 + nKV * hd);
                    encEXL3(l.qsa.o, d_attnOutHalf, d_blockOut, 1);
                }
            });
            tMoESh += timeFn([&]{
                for (const auto& l : layers) {
                    encDenseF32(l.moe.gate, d_mixed, d_routerLogits, numExp, H, 1);
                    encF16GemvF32(l.moe.sharedGate, d_mixed, d_sharedGate, 1, H, 1, -1, 0, 1.0f, 2u);
                    encEXL3(l.moe.sharedG, d_mixed, d_sharedG, 1);
                    encEXL3(l.moe.sharedU, d_mixed, d_sharedU, 1);
                    encEXL3(l.moe.sharedD, d_sharedAct, d_sharedDown, 1);
                }
            });
            tMoERt += timeFn([&]{
                for (const auto& l : layers) {
                    const auto& moe = l.moe;
                    rb_qwen4_moe_had128_pre_gu(
                        d_mixed, moe.expGateSuh, moe.expUpSuh, d_topkIds, d_moeXh, d_moeXhU, H, topK, stream);
                    rb_qwen4_moe_exl3_gemv_gu(
                        moe.expGateT, moe.expGateSvh, moe.expUpT, moe.expUpSvh, moe.expMeta, d_topkIds,
                        d_moeXh, d_moeXhU, d_moeG, d_moeU, moe.expGateMode, moe.expGateMcg ? 1 : 0,
                        moeInter, H, topK, numExp, stream);
                    rb_qwen4_moe_had128_pre(d_moeAct, moe.expDownSuh, d_topkIds, d_moeXh, 1, moeInter, topK, 1u, stream);
                    rb_qwen4_moe_exl3_gemv(
                        moe.expDownT, moe.expDownSvh, moe.expMeta, d_topkIds, d_moeXh, d_moeDown,
                        moe.expDownMode, moe.expDownMcg ? 1 : 0, 1, H, moeInter, topK, numExp, 2u, stream);
                }
            });
            tLM += timeFn([&]{
                encEXL3(lmHead, d_mixed, d_logits, 1);
                encArgmax(1);
            });
        }
        double sum = (tHC + tGDN + tQSA + tMoESh + tMoERt + tLM) / reps;
        fprintf(stderr, "[PROFILE] HC=%.2fms  GDN_lin=%.2fms  QSA_lin=%.2fms  MoE_shared=%.2fms  MoE_routed=%.2fms  LM=%.2fms  (sum=%.2fms)\n",
                tHC/reps, tGDN/reps, tQSA/reps, tMoESh/reps, tMoERt/reps, tLM/reps, sum);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
};

// ============================================================================
// 6. Main CLI + Stdio Worker Protocol
// ============================================================================
static std::vector<int> parseCsvIds(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string cachePath, plePath, tokPath, promptStr, promptIdsStr, reasoningEffort, unixSockPath;
    int maxTokens = 128, ctxCap = 8192, draftK = 0, benchPrefill = 0;
    bool kvIsQ4 = true, forceSparse = false, useGraph = true, doProfile = false, workerMode = false, noThink = false;
    SampleParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cache" && i + 1 < argc) cachePath = argv[++i];
        else if (a == "--ple" && i + 1 < argc) plePath = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokPath = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) promptStr = argv[++i];
        else if (a == "--prompt-ids" && i + 1 < argc) promptIdsStr = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) maxTokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctxCap = std::atoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc) draftK = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) sp.temperature = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) sp.topP = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) sp.topK = std::atoi(argv[++i]);
        else if (a == "--presence-penalty" && i + 1 < argc) sp.presencePenalty = (float)std::atof(argv[++i]);
        else if (a == "--reasoning-effort" && i + 1 < argc) reasoningEffort = argv[++i];
        else if (a == "--unix-sock" && i + 1 < argc) unixSockPath = argv[++i];
        else if (a == "--bench-prefill" && i + 1 < argc) benchPrefill = std::atoi(argv[++i]);
        else if (a == "--kv-q8") kvIsQ4 = false;
        else if (a == "--kv-q4") kvIsQ4 = true;
        else if (a == "--no-think") noThink = true;
        else if (a == "--force-sparse") forceSparse = true;
        else if (a == "--no-graph") useGraph = false;
        else if (a == "--profile") doProfile = true;
        else if (a == "--worker") workerMode = true;
    }

    if (cachePath.empty()) {
        fprintf(stderr, "Usage: runbare-qwen4-cuda --cache <file.v1.cache> [--tokenizer <tokenizer.json>] [--ple <ngram.safetensors>] [--draft-k 2] [--unix-sock <path>]\n");
        return 1;
    }

    double tBoot = now_ms();
    Qwen4CudaEngine engine(cachePath, plePath, ctxCap, kvIsQ4);
    engine.forceSparse = forceSparse;
    engine.useGraph = useGraph;

    std::unique_ptr<Qwen4Tokenizer> tokenizer;
    if (!tokPath.empty()) {
        tokenizer = std::make_unique<Qwen4Tokenizer>(tokPath);
    }
    fprintf(stderr, "[qwen4-cuda] Boot ready in %.1f ms (graph=%s, sparse=%s)\n",
            now_ms() - tBoot, useGraph ? "on" : "off", forceSparse ? "forced" : "auto");

    if (!unixSockPath.empty()) {
        if (!tokenizer) { fprintf(stderr, "--unix-sock requires --tokenizer <tokenizer.json>\n"); return 1; }
        runQwen4UnixIPCServer<Qwen4CudaEngine, SampleParams>(engine, *tokenizer, unixSockPath, draftK);
        return 0;
    }

    if (workerMode) {
        // Line protocol:
        // IN:  GEN <max_tokens> <draft_k> <temp> <top_p> <top_k> <presence_penalty> <csv_prompt_ids>
        // OUT: OK <prefill_ms> <decode_ms> <csv_output_ids>
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string op; iss >> op;
            if (op == "GEN") {
                int mt = 128, dk = 0, tk = 20;
                float temp = 0.0f, tp = 0.95f, pp = 0.0f;
                std::string idsCsv;
                iss >> mt >> dk >> temp >> tp >> tk >> pp >> idsCsv;
                auto pIds = parseCsvIds(idsCsv);
                SampleParams reqP{temp, tp, tk, pp};
                engine.resetState();
                auto [firstTok, pfMs] = engine.prefill(pIds, dk > 0, reqP);
                double td0 = now_ms();
                std::vector<int> outToks;
                engine.generateWithMTP(firstTok, mt, dk, reqP, engine.cfg.eos_token_ids, outToks);
                double decMs = now_ms() - td0;
                printf("OK %.2f %.2f ", pfMs, decMs);
                for (size_t i = 0; i < outToks.size(); ++i) {
                    if (i) putchar(',');
                    printf("%d", outToks[i]);
                }
                putchar('\n');
                fflush(stdout);
            }
        }
        return 0;
    }

    if (benchPrefill > 0) {
        std::vector<int> dummy(benchPrefill, 100);
        // Warmup 16 tokens then reset
        engine.prefill(std::vector<int>(16, 100), false, sp);
        engine.resetState();
        auto [ft, pfMs] = engine.prefill(dummy, false, sp);
        fprintf(stderr, "[qwen4-cuda] Prefill bench: %d tok in %.1f ms (%.1f tok/s), firstTok=%d\n",
                benchPrefill, pfMs, (double)benchPrefill / (pfMs / 1000.0), ft);
        return 0;
    }

    std::vector<int> promptIds;
    if (!promptIdsStr.empty()) {
        promptIds = parseCsvIds(promptIdsStr);
    } else if (!promptStr.empty() && tokenizer) {
        promptIds = tokenizer->formatPrompt(promptStr, !noThink, reasoningEffort);
    } else if (tokenizer) {
        promptIds = tokenizer->formatPrompt("Write a concise Python function to compute the nth Fibonacci number iteratively.", !noThink, reasoningEffort);
    } else {
        promptIds = {248045, 846, 198, 7734, 264, 61446, 12654, 709, 310, 12204, 279, 53277, 76938, 1324, 5199, 7638, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};
    }

    if (doProfile) {
        auto [ft, pfMs] = engine.prefill(promptIds, false, sp);
        fprintf(stderr, "[qwen4-cuda] Prefill %zu tok in %.1f ms, profiling decode...\n", promptIds.size(), pfMs);
        engine.profileDecode(ft);
        return 0;
    }

    // Warmup 1 step if graph enabled so graph capture isn't mixed into decode timing
    auto [firstTok, pfMs] = engine.prefill(promptIds, draftK > 0, sp);
    double td0 = now_ms();
    std::vector<int> outToks;
    auto st = engine.generateWithMTP(firstTok, maxTokens, draftK, sp, engine.cfg.eos_token_ids, outToks);
    double decSec = (now_ms() - td0) / 1000.0;
    double decTps = (st.gen > 1) ? (double)(st.gen - 1) / decSec : 0.0;
    double pfTps  = (double)promptIds.size() / std::max(pfMs / 1000.0, 1e-6);

    printf("TOKENS:");
    for (size_t i = 0; i < outToks.size(); ++i) printf("%s%d", i ? "," : "", outToks[i]);
    printf("\n");
    fprintf(stderr, "[qwen4-cuda] Prefill: %zu tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.2f s (%.2f tok/s)",
            promptIds.size(), pfMs, pfTps, st.gen, decSec, decTps);
    if (st.tot > 0) fprintf(stderr, " | MTP acc=%d/%d (%.1f%%)", st.acc, st.tot, 100.0 * st.acc / st.tot);
    fprintf(stderr, "\n");
    if (engine.decSteps > 0) {
        fprintf(stderr, "[qwen4-cuda] Decode breakdown: emb=%.2f ms/tok, ple_nvme=%.2f ms/tok, gpu=%.2f ms/tok\n",
                engine.sumEmbMs / engine.decSteps, engine.sumPleMs / engine.decSteps, engine.sumGpuMs / engine.decSteps);
    }
    return 0;
}
