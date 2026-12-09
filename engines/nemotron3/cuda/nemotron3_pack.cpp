// nemotron3_pack.cpp - Fast C++17 streaming packer for NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
// Reads 17 safetensors shards, stacks all 512 routed experts per MoE layer into contiguous
// NVFP4 tensors, and writes a single 64-byte-aligned zero-copy .rbcache file.
#include "nemotron3_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

struct ShardTensor {
    int shard_idx = -1;
    std::string dtype;
    uint64_t file_off = 0;
    uint64_t nbytes = 0;
};

struct ShardFile {
    std::string path;
    int fd = -1;
    uint64_t data_base = 0;
};

static bool parse_safetensors_header(const std::string& path, int shard_idx,
                                     ShardFile& sf,
                                     std::unordered_map<std::string, ShardTensor>& out) {
    sf.path = path;
    sf.fd = open(path.c_str(), O_RDONLY);
    if (sf.fd < 0) { perror(path.c_str()); return false; }
    uint64_t hdr_len = 0;
    if (pread(sf.fd, &hdr_len, 8, 0) != 8) return false;
    sf.data_base = 8 + hdr_len;
    std::string hdr(hdr_len, '\0');
    size_t got = 0;
    while (got < hdr_len) {
        ssize_t n = pread(sf.fd, &hdr[got], hdr_len - got, 8 + got);
        if (n <= 0) return false;
        got += (size_t)n;
    }

    // Fast linear JSON scanner for safetensors header
    size_t p = 0;
    auto skip_ws = [&]() { while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t')) ++p; };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (p >= hdr.size() || hdr[p] != '"') return "";
        ++p;
        std::string s;
        while (p < hdr.size() && hdr[p] != '"') {
            if (hdr[p] == '\\' && p + 1 < hdr.size()) ++p;
            s.push_back(hdr[p++]);
        }
        if (p < hdr.size()) ++p;
        return s;
    };
    auto read_u64 = [&]() -> uint64_t {
        skip_ws();
        uint64_t v = 0;
        while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9') { v = v * 10 + (hdr[p++] - '0'); }
        return v;
    };
    auto skip_val = [&](auto& self) -> void {
        skip_ws();
        if (p >= hdr.size()) return;
        if (hdr[p] == '"') { read_str(); return; }
        if (hdr[p] == '{') {
            int depth = 1; ++p;
            while (p < hdr.size() && depth > 0) {
                if (hdr[p] == '"') { read_str(); continue; }
                if (hdr[p] == '{') ++depth;
                else if (hdr[p] == '}') --depth;
                ++p;
            }
            return;
        }
        if (hdr[p] == '[') {
            int depth = 1; ++p;
            while (p < hdr.size() && depth > 0) {
                if (hdr[p] == '"') { read_str(); continue; }
                if (hdr[p] == '[') ++depth;
                else if (hdr[p] == ']') --depth;
                ++p;
            }
            return;
        }
        while (p < hdr.size() && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']') ++p;
    };

    skip_ws();
    if (p >= hdr.size() || hdr[p] != '{') return false;
    ++p;
    while (p < hdr.size()) {
        skip_ws();
        if (p < hdr.size() && hdr[p] == '}') break;
        std::string key = read_str();
        skip_ws(); if (p < hdr.size() && hdr[p] == ':') ++p;
        if (key == "__metadata__") {
            skip_val(skip_val);
        } else {
            skip_ws();
            if (p >= hdr.size() || hdr[p] != '{') return false;
            ++p;
            ShardTensor st;
            st.shard_idx = shard_idx;
            uint64_t off0 = 0, off1 = 0;
            while (p < hdr.size()) {
                skip_ws();
                if (hdr[p] == '}') { ++p; break; }
                std::string fk = read_str();
                skip_ws(); if (hdr[p] == ':') ++p;
                if (fk == "dtype") {
                    st.dtype = read_str();
                } else if (fk == "data_offsets") {
                    skip_ws(); if (hdr[p] == '[') ++p;
                    off0 = read_u64();
                    skip_ws(); if (hdr[p] == ',') ++p;
                    off1 = read_u64();
                    skip_ws(); if (hdr[p] == ']') ++p;
                } else {
                    skip_val(skip_val);
                }
                skip_ws(); if (p < hdr.size() && hdr[p] == ',') ++p;
            }
            st.file_off = sf.data_base + off0;
            st.nbytes = off1 - off0;
            out[key] = st;
        }
        skip_ws();
        if (p < hdr.size() && hdr[p] == ',') ++p;
    }
    return true;
}

static bool pread_all(int fd, void* buf, size_t len, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, p + got, len - got, (off_t)(off + got));
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool pwrite_all(int fd, const void* buf, size_t len, uint64_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = pwrite(fd, p + sent, len - sent, (off_t)(off + sent));
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: runbare-nemotron3-pack <hf_model_dir> <out.rbcache>\n");
        return 1;
    }
    std::string modelDir = argv[1];
    std::string outPath  = argv[2];

    const char* PATTERN = "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME";
    const uint32_t NUM_LAYERS = 88;
    const uint32_t NUM_EXPERTS = 512;

    std::vector<ShardFile> shards(17);
    std::unordered_map<std::string, ShardTensor> tmap;
    tmap.reserve(180000);

    for (int s = 0; s < 17; ++s) {
        char fn[256];
        snprintf(fn, sizeof(fn), "%s/model-%05d-of-00017.safetensors", modelDir.c_str(), s + 1);
        if (!parse_safetensors_header(fn, s, shards[s], tmap)) {
            fprintf(stderr, "Failed to parse %s\n", fn);
            return 1;
        }
    }
    fprintf(stderr, "[pack] Indexed %zu tensors across 17 shards\n", tmap.size());

    auto read_scalar_f32 = [&](const std::string& key) -> float {
        auto it = tmap.find(key);
        if (it == tmap.end()) return 1.0f;
        float v = 1.0f;
        pread_all(shards[it->second.shard_idx].fd, &v, 4, it->second.file_off);
        return v;
    };

    // Pass 1: Build entry table and compute offsets
    std::vector<nem3_cache::TensorEntry> entries;
    struct CopyOp {
        std::string key;
        uint64_t dst_off;
        uint64_t nbytes;
    };
    struct ScalarWriteOp {
        float val;
        uint64_t dst_off;
    };
    std::vector<CopyOp> copies;
    std::vector<ScalarWriteOp> scalars;
    uint64_t cur_off = 0;

    auto add_raw = [&](const std::string& out_name, const std::string& hf_key, uint32_t kind) {
        auto it = tmap.find(hf_key);
        if (it == tmap.end()) {
            fprintf(stderr, "[pack] MISSING tensor: %s\n", hf_key.c_str());
            exit(1);
        }
        nem3_cache::TensorEntry e{};
        strncpy(e.name, out_name.c_str(), sizeof(e.name) - 1);
        e.kind = kind;
        e.scale = 1.0f;
        e.data_offset = cur_off;
        e.data_bytes = it->second.nbytes;
        copies.push_back({hf_key, cur_off, it->second.nbytes});
        cur_off = nem3_cache::align64(cur_off + it->second.nbytes);
        entries.push_back(e);
    };

    auto add_linear = [&](const std::string& out_name, const std::string& hf_prefix) {
        std::string wkey = hf_prefix + ".weight";
        auto it = tmap.find(wkey);
        if (it == tmap.end()) {
            fprintf(stderr, "[pack] MISSING linear: %s\n", wkey.c_str());
            exit(1);
        }
        nem3_cache::TensorEntry e{};
        strncpy(e.name, out_name.c_str(), sizeof(e.name) - 1);
        if (it->second.dtype == "U8") {
            e.kind = nem3_cache::KIND_NVFP4;
            e.scale = read_scalar_f32(hf_prefix + ".weight_scale_2");
            e.data_offset = cur_off;
            e.data_bytes = it->second.nbytes;
            copies.push_back({wkey, cur_off, it->second.nbytes});
            cur_off = nem3_cache::align64(cur_off + it->second.nbytes);

            std::string skey = hf_prefix + ".weight_scale";
            auto sit = tmap.at(skey);
            e.scale_offset = cur_off;
            e.scale_bytes = sit.nbytes;
            copies.push_back({skey, cur_off, sit.nbytes});
            cur_off = nem3_cache::align64(cur_off + sit.nbytes);
        } else if (it->second.dtype == "F8_E4M3") {
            e.kind = nem3_cache::KIND_FP8;
            e.scale = read_scalar_f32(hf_prefix + ".weight_scale");
            e.data_offset = cur_off;
            e.data_bytes = it->second.nbytes;
            copies.push_back({wkey, cur_off, it->second.nbytes});
            cur_off = nem3_cache::align64(cur_off + it->second.nbytes);
        } else {
            e.kind = nem3_cache::KIND_BF16;
            e.scale = 1.0f;
            e.data_offset = cur_off;
            e.data_bytes = it->second.nbytes;
            copies.push_back({wkey, cur_off, it->second.nbytes});
            cur_off = nem3_cache::align64(cur_off + it->second.nbytes);
        }
        entries.push_back(e);
    };

    auto add_stacked_moe = [&](const std::string& out_name, int layer_idx, const char* proj) {
        nem3_cache::TensorEntry e{};
        strncpy(e.name, out_name.c_str(), sizeof(e.name) - 1);
        e.kind = nem3_cache::KIND_NVFP4;
        e.scale = 1.0f;

        char k0[160];
        snprintf(k0, sizeof(k0), "backbone.layers.%d.mixer.experts.0.%s.weight", layer_idx, proj);
        uint64_t w_each = tmap.at(k0).nbytes;
        snprintf(k0, sizeof(k0), "backbone.layers.%d.mixer.experts.0.%s.weight_scale", layer_idx, proj);
        uint64_t s_each = tmap.at(k0).nbytes;

        e.data_offset = cur_off;
        e.data_bytes  = w_each * NUM_EXPERTS;
        for (uint32_t ex = 0; ex < NUM_EXPERTS; ++ex) {
            char k[160];
            snprintf(k, sizeof(k), "backbone.layers.%d.mixer.experts.%u.%s.weight", layer_idx, ex, proj);
            copies.push_back({k, cur_off + (uint64_t)ex * w_each, w_each});
        }
        cur_off = nem3_cache::align64(cur_off + e.data_bytes);

        e.scale_offset = cur_off;
        e.scale_bytes  = s_each * NUM_EXPERTS;
        for (uint32_t ex = 0; ex < NUM_EXPERTS; ++ex) {
            char k[160];
            snprintf(k, sizeof(k), "backbone.layers.%d.mixer.experts.%u.%s.weight_scale", layer_idx, ex, proj);
            copies.push_back({k, cur_off + (uint64_t)ex * s_each, s_each});
        }
        cur_off = nem3_cache::align64(cur_off + e.scale_bytes);

        e.s2_offset = cur_off;
        e.s2_bytes  = NUM_EXPERTS * sizeof(float);
        for (uint32_t ex = 0; ex < NUM_EXPERTS; ++ex) {
            char k[160];
            snprintf(k, sizeof(k), "backbone.layers.%d.mixer.experts.%u.%s.weight_scale_2", layer_idx, ex, proj);
            scalars.push_back({read_scalar_f32(k), cur_off + (uint64_t)ex * sizeof(float)});
        }
        cur_off = nem3_cache::align64(cur_off + e.s2_bytes);
        entries.push_back(e);
    };

    add_raw("embed", "backbone.embeddings.weight", nem3_cache::KIND_BF16);
    add_raw("norm_f", "backbone.norm_f.weight", nem3_cache::KIND_BF16);
    add_linear("lm_head", "lm_head");

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string p = "L" + std::to_string(l) + ".";
        std::string hp = "backbone.layers." + std::to_string(l) + ".";
        add_raw(p + "norm", hp + "norm.weight", nem3_cache::KIND_BF16);
        char ty = PATTERN[l];
        if (ty == 'M') {
            add_linear(p + "in_proj",  hp + "mixer.in_proj");
            add_linear(p + "out_proj", hp + "mixer.out_proj");
            add_raw(p + "conv_w",   hp + "mixer.conv1d.weight", nem3_cache::KIND_BF16);
            add_raw(p + "conv_b",   hp + "mixer.conv1d.bias",   nem3_cache::KIND_BF16);
            add_raw(p + "A_log",    hp + "mixer.A_log",         nem3_cache::KIND_BF16);
            add_raw(p + "D",        hp + "mixer.D",             nem3_cache::KIND_BF16);
            add_raw(p + "dt_bias",  hp + "mixer.dt_bias",       nem3_cache::KIND_BF16);
            add_raw(p + "m_norm",   hp + "mixer.norm.weight",   nem3_cache::KIND_BF16);
        } else if (ty == 'E') {
            add_raw(p + "gate_w",    hp + "mixer.gate.weight",                  nem3_cache::KIND_BF16);
            add_raw(p + "gate_bias", hp + "mixer.gate.e_score_correction_bias", nem3_cache::KIND_F32);
            add_linear(p + "fc1",    hp + "mixer.fc1_latent_proj");
            add_linear(p + "fc2",    hp + "mixer.fc2_latent_proj");
            add_linear(p + "sh_up",  hp + "mixer.shared_experts.up_proj");
            add_linear(p + "sh_dn",  hp + "mixer.shared_experts.down_proj");
            add_stacked_moe(p + "moe_up", (int)l, "up_proj");
            add_stacked_moe(p + "moe_dn", (int)l, "down_proj");
        } else if (ty == '*') {
            add_linear(p + "q_proj", hp + "mixer.q_proj");
            add_linear(p + "k_proj", hp + "mixer.k_proj");
            add_linear(p + "v_proj", hp + "mixer.v_proj");
            add_linear(p + "o_proj", hp + "mixer.o_proj");
        }
    }

    uint64_t meta_bytes = sizeof(nem3_cache::FileHeader) + entries.size() * sizeof(nem3_cache::TensorEntry);
    uint64_t data_base = nem3_cache::align4096(meta_bytes);

    nem3_cache::FileHeader hdr{};
    memcpy(hdr.magic, nem3_cache::MAGIC, 8);
    hdr.version = nem3_cache::VERSION;
    hdr.num_layers = NUM_LAYERS;
    hdr.hidden_size = 4096;
    hdr.vocab_size = 131072;
    hdr.num_entries = (uint32_t)entries.size();
    hdr.data_base_offset = data_base;
    hdr.data_total_bytes = cur_off;
    strncpy(hdr.pattern, PATTERN, sizeof(hdr.pattern) - 1);

    fprintf(stderr, "[pack] Planned %zu entries, data=%.2f GiB (base=%llu) -> %s\n",
            entries.size(), (double)cur_off / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)data_base, outPath.c_str());

    int ofd = open(outPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror(outPath.c_str()); return 1; }

    pwrite_all(ofd, &hdr, sizeof(hdr), 0);
    pwrite_all(ofd, entries.data(), entries.size() * sizeof(nem3_cache::TensorEntry), sizeof(hdr));

    std::vector<uint8_t> buf(64 * 1024 * 1024);
    uint64_t copied = 0;
    uint64_t next_log = 5ULL * 1024 * 1024 * 1024;
    for (const auto& op : copies) {
        const auto& st = tmap.at(op.key);
        if (op.nbytes > buf.size()) buf.resize(op.nbytes);
        if (!pread_all(shards[st.shard_idx].fd, buf.data(), op.nbytes, st.file_off)) {
            fprintf(stderr, "[pack] read error on %s\n", op.key.c_str());
            return 1;
        }
        if (!pwrite_all(ofd, buf.data(), op.nbytes, data_base + op.dst_off)) {
            fprintf(stderr, "[pack] write error on %s\n", op.key.c_str());
            return 1;
        }
        copied += op.nbytes;
        if (copied >= next_log) {
            fprintf(stderr, "[pack]   %.1f / %.1f GiB\n",
                    (double)copied / (1024.0 * 1024.0 * 1024.0),
                    (double)cur_off / (1024.0 * 1024.0 * 1024.0));
            next_log += 5ULL * 1024 * 1024 * 1024;
        }
    }
    for (const auto& sc : scalars) {
        pwrite_all(ofd, &sc.val, sizeof(float), data_base + sc.dst_off);
    }

    close(ofd);
    for (auto& sf : shards) if (sf.fd >= 0) close(sf.fd);
    fprintf(stderr, "[pack] DONE! Wrote %.2f GiB to %s\n",
            (double)(data_base + cur_off) / (1024.0 * 1024.0 * 1024.0), outPath.c_str());
    return 0;
}
