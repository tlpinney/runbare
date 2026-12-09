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
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// IEEE FP8 E4M3 (bias=7, no inf, max=448.0) encode/decode for non-negative block scales
static inline uint8_t f32_to_fp8_e4m3_pos(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 0x7E; // max finite E4M3 = 448.0
    if (v < 0.001953125f) return 0; // < 2^-9
    uint32_t u;
    memcpy(&u, &v, 4);
    int exp = (int)((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFF;
    if (exp < -6) {
        // subnormal: value = m / 512 (m in 0..7)
        int m = (int)lrintf(v * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) return (1 << 3); // smallest normal 2^-6
        return (uint8_t)m;
    }
    int e4 = exp + 7;
    int m3 = (int)((mant + (1u << 19)) >> 20);
    if (m3 >= 8) { m3 = 0; e4 += 1; }
    if (e4 >= 15 && m3 >= 7) return 0x7E;
    if (e4 > 15) return 0x7E;
    return (uint8_t)((e4 << 3) | (m3 & 7));
}

static inline float fp8_e4m3_to_f32_pos(uint8_t b) {
    int e = (b >> 3) & 0xF;
    int m = b & 0x7;
    if (e == 0) return (float)m / 512.0f;
    return ldexpf(1.0f + (float)m / 8.0f, e - 7);
}

static inline uint8_t f32_to_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8 : 0;
    float a = fabsf(v);
    uint8_t code;
    if (a < 0.25f) code = 0;
    else if (a < 0.75f) code = 1;
    else if (a < 1.25f) code = 2;
    else if (a < 1.75f) code = 3;
    else if (a < 2.50f) code = 4;
    else if (a < 3.50f) code = 5;
    else if (a < 5.00f) code = 6;
    else code = 7;
    return sign | code;
}

static void quantize_bf16_to_nvfp4(const uint16_t* src, uint64_t N, uint64_t K,
                                   uint8_t* dst_w, uint8_t* dst_s, float& out_s2) {
    float amax = 0.0f;
    uint64_t total = N * K;
    for (uint64_t i = 0; i < total; ++i) {
        float a = fabsf(bf16_to_f32(src[i]));
        if (a > amax) amax = a;
    }
    float s2 = std::max(amax / (6.0f * 448.0f), 1e-12f);
    out_s2 = s2;
    uint64_t nblk = total / 16;
    for (uint64_t b = 0; b < nblk; ++b) {
        const uint16_t* bp = src + b * 16;
        float vals[16];
        float bmax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            vals[i] = bf16_to_f32(bp[i]);
            float a = fabsf(vals[i]);
            if (a > bmax) bmax = a;
        }
        uint8_t su8 = f32_to_fp8_e4m3_pos(bmax / (6.0f * s2));
        dst_s[b] = su8;
        float sc = fp8_e4m3_to_f32_pos(su8) * s2;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint8_t* wp = dst_w + b * 8;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1(vals[2 * i] * inv);
            uint8_t hi = f32_to_e2m1(vals[2 * i + 1] * inv);
            wp[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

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

static void quantize_bf16_to_fp8(const uint16_t* src, uint64_t total,
                                 uint8_t* dst_w, float& out_scale) {
    float amax = 0.0f;
    for (uint64_t i = 0; i < total; ++i) {
        float a = fabsf(bf16_to_f32(src[i]));
        if (a > amax) amax = a;
    }
    float sc = std::max(amax / 448.0f, 1e-12f);
    out_scale = sc;
    float inv = 1.0f / sc;
    for (uint64_t i = 0; i < total; ++i) {
        float v = bf16_to_f32(src[i]) * inv;
        uint8_t sign = (v < 0.0f) ? 0x80 : 0x00;
        dst_w[i] = sign | f32_to_fp8_e4m3_pos(fabsf(v));
    }
}

static void quantize_f32_to_nvfp4(const float* src, uint64_t N, uint64_t K,
                                  uint8_t* dst_w, uint8_t* dst_s, float& out_s2) {
    float amax = 0.0f;
    uint64_t total = N * K;
    for (uint64_t i = 0; i < total; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float s2 = std::max(amax / (6.0f * 448.0f), 1e-12f);
    out_s2 = s2;
    uint64_t nblk = total / 16;
    for (uint64_t b = 0; b < nblk; ++b) {
        const float* bp = src + b * 16;
        float bmax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(bp[i]);
            if (a > bmax) bmax = a;
        }
        uint8_t su8 = f32_to_fp8_e4m3_pos(bmax / (6.0f * s2));
        dst_s[b] = su8;
        float sc = fp8_e4m3_to_f32_pos(su8) * s2;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint8_t* wp = dst_w + b * 8;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1(bp[2 * i] * inv);
            uint8_t hi = f32_to_e2m1(bp[2 * i + 1] * inv);
            wp[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static const float kE2M1Host[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static int repack_nvfp4_cache_to_q3(const std::string& inPath, const std::string& outPath) {
    int ifd = open(inPath.c_str(), O_RDONLY);
    if (ifd < 0) { perror(inPath.c_str()); return 1; }
    nem3_cache::FileHeader ihdr{};
    if (!pread_all(ifd, &ihdr, sizeof(ihdr), 0) || memcmp(ihdr.magic, nem3_cache::MAGIC, 8) != 0) {
        fprintf(stderr, "[repack-q3] invalid input cache\n");
        close(ifd);
        return 1;
    }
    std::vector<nem3_cache::TensorEntry> inEnt(ihdr.num_entries);
    pread_all(ifd, inEnt.data(), inEnt.size() * sizeof(nem3_cache::TensorEntry), sizeof(ihdr));

    std::vector<nem3_cache::TensorEntry> outEnt = inEnt;
    uint64_t cur_off = 0;
    for (auto& e : outEnt) {
        std::string nm(e.name);
        bool is_moe = (e.kind == nem3_cache::KIND_NVFP4 && e.s2_bytes > 0 &&
                       (nm.find("moe_up") != std::string::npos || nm.find("moe_dn") != std::string::npos));
        if (is_moe) {
            // NVFP4 has 0.5 B/elem (data_bytes = total_elems / 2) -> total_elems = data_bytes * 2
            uint64_t total_elems = e.data_bytes * 2;
            uint64_t nblk32 = total_elems / 32;
            e.kind = nem3_cache::KIND_Q3_32;
            e.data_offset  = cur_off; e.data_bytes  = nblk32 * 12; cur_off = nem3_cache::align64(cur_off + e.data_bytes);
            e.scale_offset = cur_off; e.scale_bytes = nblk32;      cur_off = nem3_cache::align64(cur_off + e.scale_bytes);
            e.s2_offset    = cur_off; /* e.s2_bytes unchanged */   cur_off = nem3_cache::align64(cur_off + e.s2_bytes);
        } else {
            e.data_offset = cur_off; cur_off = nem3_cache::align64(cur_off + e.data_bytes);
            if (e.scale_bytes > 0) { e.scale_offset = cur_off; cur_off = nem3_cache::align64(cur_off + e.scale_bytes); }
            if (e.s2_bytes > 0)    { e.s2_offset    = cur_off; cur_off = nem3_cache::align64(cur_off + e.s2_bytes); }
        }
    }

    uint64_t meta_bytes = sizeof(nem3_cache::FileHeader) + outEnt.size() * sizeof(nem3_cache::TensorEntry);
    uint64_t out_base = nem3_cache::align4096(meta_bytes);
    nem3_cache::FileHeader ohdr = ihdr;
    ohdr.data_base_offset = out_base;
    ohdr.data_total_bytes = cur_off;

    fprintf(stderr, "[repack-q3] %.2f GiB -> %.2f GiB (%s)\n",
            (double)ihdr.data_total_bytes / (1024.0 * 1024.0 * 1024.0),
            (double)cur_off / (1024.0 * 1024.0 * 1024.0), outPath.c_str());

    int ofd = open(outPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror(outPath.c_str()); close(ifd); return 1; }
    pwrite_all(ofd, &ohdr, sizeof(ohdr), 0);
    pwrite_all(ofd, outEnt.data(), outEnt.size() * sizeof(nem3_cache::TensorEntry), sizeof(ohdr));

    std::vector<uint8_t> buf(64 * 1024 * 1024);
    int moe_done = 0;
    for (size_t i = 0; i < inEnt.size(); ++i) {
        const auto& ie = inEnt[i];
        const auto& oe = outEnt[i];
        if (oe.kind == nem3_cache::KIND_Q3_32) {
            const uint32_t numEx = (uint32_t)(ie.s2_bytes / sizeof(float));
            const uint64_t in_w_e = ie.data_bytes / numEx;
            const uint64_t in_s_e = ie.scale_bytes / numEx;
            const uint64_t elems_e = in_w_e * 2;
            const uint64_t nblk32_e = elems_e / 32;
            const uint64_t out_w_e = nblk32_e * 12;
            const uint64_t out_s_e = nblk32_e;

            std::vector<float> s2_in(numEx);
            pread_all(ifd, s2_in.data(), ie.s2_bytes, ihdr.data_base_offset + ie.s2_offset);
            std::vector<float> s2_out(numEx, 1.0f);

            const int nT = 8;
            std::vector<std::thread> ths;
            for (int t = 0; t < nT; ++t) {
                ths.emplace_back([&, t]() {
                    std::vector<uint8_t> iw(in_w_e), is(in_s_e);
                    std::vector<uint32_t> ow(nblk32_e * 3);
                    std::vector<uint8_t> os(nblk32_e);
                    std::vector<float> vals(elems_e);
                    for (uint32_t ex = (uint32_t)t; ex < numEx; ex += (uint32_t)nT) {
                        pread_all(ifd, iw.data(), in_w_e, ihdr.data_base_offset + ie.data_offset + (uint64_t)ex * in_w_e);
                        pread_all(ifd, is.data(), in_s_e, ihdr.data_base_offset + ie.scale_offset + (uint64_t)ex * in_s_e);
                        float s2 = s2_in[ex];
                        float amax = 0.0f;
                        for (uint64_t b16 = 0; b16 < in_s_e; ++b16) {
                            float sc = fp8_e4m3_to_f32_pos(is[b16]) * s2;
                            const uint8_t* wp = iw.data() + b16 * 8;
                            float* vp = vals.data() + b16 * 16;
                            for (int k = 0; k < 8; ++k) {
                                uint8_t byte = wp[k];
                                float v0 = kE2M1Host[byte & 0xF] * sc;
                                float v1 = kE2M1Host[byte >> 4] * sc;
                                vp[2 * k] = v0;
                                vp[2 * k + 1] = v1;
                                amax = std::max(amax, std::max(fabsf(v0), fabsf(v1)));
                            }
                        }
                        float ns2 = std::max(amax / (3.5f * 448.0f), 1e-12f);
                        s2_out[ex] = ns2;
                        for (uint64_t b = 0; b < nblk32_e; ++b) {
                            const float* vp = vals.data() + b * 32;
                            float bmax = 0.0f;
                            for (int k = 0; k < 32; ++k) bmax = std::max(bmax, fabsf(vp[k]));
                            uint8_t su8 = f32_to_fp8_e4m3_pos(bmax / (3.5f * ns2));
                            os[b] = su8;
                            float sc = fp8_e4m3_to_f32_pos(su8) * ns2;
                            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                            uint32_t b0 = 0, b1 = 0, b2 = 0;
                            for (int k = 0; k < 32; ++k) {
                                int q = (int)lrintf(vp[k] * inv + 3.5f);
                                if (q < 0) q = 0;
                                if (q > 7) q = 7;
                                if (q & 1) b0 |= (1u << k);
                                if (q & 2) b1 |= (1u << k);
                                if (q & 4) b2 |= (1u << k);
                            }
                            ow[b * 3 + 0] = b0;
                            ow[b * 3 + 1] = b1;
                            ow[b * 3 + 2] = b2;
                        }
                        pwrite_all(ofd, ow.data(), out_w_e, out_base + oe.data_offset + (uint64_t)ex * out_w_e);
                        pwrite_all(ofd, os.data(), out_s_e, out_base + oe.scale_offset + (uint64_t)ex * out_s_e);
                    }
                });
            }
            for (auto& th : ths) th.join();
            pwrite_all(ofd, s2_out.data(), oe.s2_bytes, out_base + oe.s2_offset);
            moe_done++;
            if (moe_done % 10 == 0 || moe_done == 80) {
                fprintf(stderr, "[repack-q3]   %d / 80 MoE tensors\n", moe_done);
            }
        } else {
            auto copy_seg = [&](uint64_t ioff, uint64_t ooff, uint64_t len) {
                uint64_t rem = len, pos = 0;
                while (rem > 0) {
                    size_t chunk = (size_t)std::min<uint64_t>(rem, buf.size());
                    pread_all(ifd, buf.data(), chunk, ihdr.data_base_offset + ioff + pos);
                    pwrite_all(ofd, buf.data(), chunk, out_base + ooff + pos);
                    pos += chunk; rem -= chunk;
                }
            };
            copy_seg(ie.data_offset, oe.data_offset, ie.data_bytes);
            if (ie.scale_bytes > 0) copy_seg(ie.scale_offset, oe.scale_offset, ie.scale_bytes);
            if (ie.s2_bytes > 0)    copy_seg(ie.s2_offset, oe.s2_offset, ie.s2_bytes);
        }
    }
    close(ifd);
    close(ofd);
    fprintf(stderr, "[repack-q3] DONE! Wrote %.2f GiB to %s\n",
            (double)(out_base + cur_off) / (1024.0 * 1024.0 * 1024.0), outPath.c_str());
    return 0;
}

int main(int argc, char** argv) {
    bool packMtp = false;
    bool compact = false;
    bool repackQ3 = false;
    std::vector<std::string> posArgs;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack-mtp") packMtp = true;
        else if (a == "--compact") compact = true;
        else if (a == "--repack-q3") repackQ3 = true;
        else posArgs.push_back(a);
    }
    if (posArgs.size() < 2) {
        fprintf(stderr, "Usage: runbare-nemotron3-pack [--pack-mtp | --compact | --repack-q3] <in> <out.rbcache>\n");
        return 1;
    }
    if (repackQ3) {
        return repack_nvfp4_cache_to_q3(posArgs[0], posArgs[1]);
    }
    std::string modelDir = posArgs[0];
    std::string outPath  = posArgs[1];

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
    struct QuantOp {
        size_t entry_idx;
        std::string hf_prefix;
        bool to_fp8; // false -> NVFP4, true -> FP8
        uint64_t N, K;
    };
    std::vector<CopyOp> copies;
    std::vector<ScalarWriteOp> scalars;
    std::vector<QuantOp> quants;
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

    if (packMtp) {
        // Pack mtp.layers.0 (BF16) + mtp.layers.1 (quantizing 512 BF16 experts -> NVFP4, 5.6 GiB -> 1.4 GiB!)
        add_raw("mtp.enorm",     "mtp.layers.0.enorm.weight",          nem3_cache::KIND_BF16);
        add_raw("mtp.hnorm",     "mtp.layers.0.hnorm.weight",          nem3_cache::KIND_BF16);
        add_raw("mtp.eh_proj",   "mtp.layers.0.eh_proj.weight",        nem3_cache::KIND_BF16);
        add_raw("mtp.L0.norm",   "mtp.layers.0.norm.weight",           nem3_cache::KIND_BF16);
        add_raw("mtp.L0.q_proj", "mtp.layers.0.mixer.q_proj.weight",   nem3_cache::KIND_BF16);
        add_raw("mtp.L0.k_proj", "mtp.layers.0.mixer.k_proj.weight",   nem3_cache::KIND_BF16);
        add_raw("mtp.L0.v_proj", "mtp.layers.0.mixer.v_proj.weight",   nem3_cache::KIND_BF16);
        add_raw("mtp.L0.o_proj", "mtp.layers.0.mixer.o_proj.weight",   nem3_cache::KIND_BF16);
        add_raw("mtp.L1.norm",   "mtp.layers.1.norm.weight",           nem3_cache::KIND_BF16);
        add_raw("mtp.L1.fnorm",  "mtp.layers.1.final_layernorm.weight",nem3_cache::KIND_BF16);
        add_raw("mtp.L1.gate_w", "mtp.layers.1.mixer.gate.weight",     nem3_cache::KIND_BF16);
        add_raw("mtp.L1.gate_bias", "mtp.layers.1.mixer.gate.e_score_correction_bias", nem3_cache::KIND_F32);
        add_raw("mtp.L1.fc1",    "mtp.layers.1.mixer.fc1_latent_proj.weight", nem3_cache::KIND_BF16);
        add_raw("mtp.L1.fc2",    "mtp.layers.1.mixer.fc2_latent_proj.weight", nem3_cache::KIND_BF16);
        add_raw("mtp.L1.sh_up",  "mtp.layers.1.mixer.shared_experts.up_proj.weight",   nem3_cache::KIND_BF16);
        add_raw("mtp.L1.sh_dn",  "mtp.layers.1.mixer.shared_experts.down_proj.weight", nem3_cache::KIND_BF16);

        // Reserve stacked NVFP4 slots for mtp.L1.moe_up [512, 2688, 512] and mtp.L1.moe_dn [512, 1024, 1344]
        auto reserve_mtp_moe = [&](const char* name, uint64_t N, uint64_t K) -> nem3_cache::TensorEntry {
            nem3_cache::TensorEntry e{};
            strncpy(e.name, name, sizeof(e.name) - 1);
            e.kind = nem3_cache::KIND_NVFP4;
            e.scale = 1.0f;
            e.data_offset  = cur_off; e.data_bytes  = NUM_EXPERTS * N * (K / 2); cur_off = nem3_cache::align64(cur_off + e.data_bytes);
            e.scale_offset = cur_off; e.scale_bytes = NUM_EXPERTS * N * (K / 16); cur_off = nem3_cache::align64(cur_off + e.scale_bytes);
            e.s2_offset    = cur_off; e.s2_bytes    = NUM_EXPERTS * sizeof(float); cur_off = nem3_cache::align64(cur_off + e.s2_bytes);
            entries.push_back(e);
            return e;
        };
        auto eUp = reserve_mtp_moe("mtp.L1.moe_up", 2688, 1024);
        auto eDn = reserve_mtp_moe("mtp.L1.moe_dn", 1024, 2688);

        uint64_t meta_bytes = sizeof(nem3_cache::FileHeader) + entries.size() * sizeof(nem3_cache::TensorEntry);
        uint64_t data_base = nem3_cache::align4096(meta_bytes);
        nem3_cache::FileHeader hdr{};
        memcpy(hdr.magic, nem3_cache::MAGIC, 8);
        hdr.version = nem3_cache::VERSION;
        hdr.num_layers = 2;
        hdr.hidden_size = 4096;
        hdr.vocab_size = 131072;
        hdr.num_entries = (uint32_t)entries.size();
        hdr.data_base_offset = data_base;
        hdr.data_total_bytes = cur_off;
        strncpy(hdr.pattern, "*E", sizeof(hdr.pattern) - 1);

        int ofd = open(outPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ofd < 0) { perror(outPath.c_str()); return 1; }
        pwrite_all(ofd, &hdr, sizeof(hdr), 0);
        pwrite_all(ofd, entries.data(), entries.size() * sizeof(nem3_cache::TensorEntry), sizeof(hdr));

        std::vector<uint8_t> buf(64 * 1024 * 1024);
        for (const auto& op : copies) {
            const auto& st = tmap.at(op.key);
            if (op.nbytes > buf.size()) buf.resize(op.nbytes);
            pread_all(shards[st.shard_idx].fd, buf.data(), op.nbytes, st.file_off);
            pwrite_all(ofd, buf.data(), op.nbytes, data_base + op.dst_off);
        }

        // Quantize 512 BF16 experts -> NVFP4 across 8 threads
        auto quant_stack = [&](const char* proj, uint64_t N, uint64_t K, const nem3_cache::TensorEntry& ent) {
            std::vector<float> s2_all(NUM_EXPERTS, 1.0f);
            std::vector<std::thread> ths;
            const int nT = 8;
            for (int t = 0; t < nT; ++t) {
                ths.emplace_back([&, t]() {
                    std::vector<uint16_t> bf(N * K);
                    std::vector<uint8_t> qw(N * (K / 2));
                    std::vector<uint8_t> qs(N * (K / 16));
                    for (uint32_t ex = (uint32_t)t; ex < NUM_EXPERTS; ex += nT) {
                        char k[160];
                        snprintf(k, sizeof(k), "mtp.layers.1.mixer.experts.%u.%s.weight", ex, proj);
                        const auto& st = tmap.at(k);
                        pread_all(shards[st.shard_idx].fd, bf.data(), st.nbytes, st.file_off);
                        quantize_bf16_to_nvfp4(bf.data(), N, K, qw.data(), qs.data(), s2_all[ex]);
                        pwrite_all(ofd, qw.data(), qw.size(), data_base + ent.data_offset + (uint64_t)ex * qw.size());
                        pwrite_all(ofd, qs.data(), qs.size(), data_base + ent.scale_offset + (uint64_t)ex * qs.size());
                    }
                });
            }
            for (auto& th : ths) th.join();
            pwrite_all(ofd, s2_all.data(), s2_all.size() * sizeof(float), data_base + ent.s2_offset);
        };
        fprintf(stderr, "[pack-mtp] Quantizing 512 MTP experts (BF16 -> NVFP4)...\n");
        quant_stack("up_proj",   2688, 1024, eUp);
        quant_stack("down_proj", 1024, 2688, eDn);

        close(ofd);
        for (auto& sf : shards) if (sf.fd >= 0) close(sf.fd);
        fprintf(stderr, "[pack-mtp] DONE! Wrote %.2f GiB to %s\n",
                (double)(data_base + cur_off) / (1024.0 * 1024.0 * 1024.0), outPath.c_str());
        return 0;
    }

    auto add_linear_q = [&](const std::string& out_name, const std::string& hf_prefix,
                            bool allow_nvfp4, bool allow_fp8, uint64_t N, uint64_t K) {
        std::string wkey = hf_prefix + ".weight";
        auto it = tmap.find(wkey);
        if (it == tmap.end()) {
            fprintf(stderr, "[pack] MISSING linear: %s\n", wkey.c_str());
            exit(1);
        }
        if (compact && allow_nvfp4 && it->second.dtype != "U8") {
            nem3_cache::TensorEntry e{};
            strncpy(e.name, out_name.c_str(), sizeof(e.name) - 1);
            e.kind = nem3_cache::KIND_NVFP4;
            e.scale = 1.0f;
            e.data_offset = cur_off; e.data_bytes = N * (K / 2); cur_off = nem3_cache::align64(cur_off + e.data_bytes);
            e.scale_offset = cur_off; e.scale_bytes = N * (K / 16); cur_off = nem3_cache::align64(cur_off + e.scale_bytes);
            quants.push_back({entries.size(), hf_prefix, false, N, K});
            entries.push_back(e);
            return;
        }
        if (compact && allow_fp8 && it->second.dtype == "BF16") {
            nem3_cache::TensorEntry e{};
            strncpy(e.name, out_name.c_str(), sizeof(e.name) - 1);
            e.kind = nem3_cache::KIND_FP8;
            e.scale = 1.0f;
            e.data_offset = cur_off; e.data_bytes = N * K; cur_off = nem3_cache::align64(cur_off + e.data_bytes);
            quants.push_back({entries.size(), hf_prefix, true, N, K});
            entries.push_back(e);
            return;
        }
        add_linear(out_name, hf_prefix);
    };

    add_raw("embed", "backbone.embeddings.weight", nem3_cache::KIND_BF16);
    add_raw("norm_f", "backbone.norm_f.weight", nem3_cache::KIND_BF16);
    add_linear_q("lm_head", "lm_head", false, true, 131072, 4096);

    for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
        std::string p = "L" + std::to_string(l) + ".";
        std::string hp = "backbone.layers." + std::to_string(l) + ".";
        add_raw(p + "norm", hp + "norm.weight", nem3_cache::KIND_BF16);
        char ty = PATTERN[l];
        if (ty == 'M') {
            add_linear_q(p + "in_proj",  hp + "mixer.in_proj",  true, false, 18560, 4096);
            add_linear_q(p + "out_proj", hp + "mixer.out_proj", true, false, 4096, 8192);
            add_raw(p + "conv_w",   hp + "mixer.conv1d.weight", nem3_cache::KIND_BF16);
            add_raw(p + "conv_b",   hp + "mixer.conv1d.bias",   nem3_cache::KIND_BF16);
            add_raw(p + "A_log",    hp + "mixer.A_log",         nem3_cache::KIND_BF16);
            add_raw(p + "D",        hp + "mixer.D",             nem3_cache::KIND_BF16);
            add_raw(p + "dt_bias",  hp + "mixer.dt_bias",       nem3_cache::KIND_BF16);
            add_raw(p + "m_norm",   hp + "mixer.norm.weight",   nem3_cache::KIND_BF16);
        } else if (ty == 'E') {
            add_raw(p + "gate_w",    hp + "mixer.gate.weight",                  nem3_cache::KIND_BF16);
            add_raw(p + "gate_bias", hp + "mixer.gate.e_score_correction_bias", nem3_cache::KIND_F32);
            add_linear_q(p + "fc1",   hp + "mixer.fc1_latent_proj",         true, false, 1024, 4096);
            add_linear_q(p + "fc2",   hp + "mixer.fc2_latent_proj",         true, false, 4096, 1024);
            add_linear_q(p + "sh_up", hp + "mixer.shared_experts.up_proj",  true, false, 5376, 4096);
            add_linear_q(p + "sh_dn", hp + "mixer.shared_experts.down_proj",true, false, 4096, 5376);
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

    if (!quants.empty()) {
        fprintf(stderr, "[pack] Quantizing %zu dense linears for --compact (8 threads)...\n", quants.size());
        std::vector<std::thread> qths;
        const int nT = 8;
        for (int t = 0; t < nT; ++t) {
            qths.emplace_back([&, t]() {
                for (size_t qi = (size_t)t; qi < quants.size(); qi += (size_t)nT) {
                    const auto& q = quants[qi];
                    auto& ent = entries[q.entry_idx];
                    const auto& st = tmap.at(q.hf_prefix + ".weight");
                    if (q.to_fp8) {
                        std::vector<uint16_t> bf(q.N * q.K);
                        pread_all(shards[st.shard_idx].fd, bf.data(), st.nbytes, st.file_off);
                        std::vector<uint8_t> fw(q.N * q.K);
                        quantize_bf16_to_fp8(bf.data(), q.N * q.K, fw.data(), ent.scale);
                        pwrite_all(ofd, fw.data(), fw.size(), data_base + ent.data_offset);
                    } else {
                        std::vector<uint8_t> qw(q.N * (q.K / 2));
                        std::vector<uint8_t> qs(q.N * (q.K / 16));
                        if (st.dtype == "BF16") {
                            std::vector<uint16_t> bf(q.N * q.K);
                            pread_all(shards[st.shard_idx].fd, bf.data(), st.nbytes, st.file_off);
                            quantize_bf16_to_nvfp4(bf.data(), q.N, q.K, qw.data(), qs.data(), ent.scale);
                        } else {
                            // F8_E4M3 -> F32 -> NVFP4
                            float wsc = read_scalar_f32(q.hf_prefix + ".weight_scale");
                            std::vector<uint8_t> f8(q.N * q.K);
                            pread_all(shards[st.shard_idx].fd, f8.data(), st.nbytes, st.file_off);
                            std::vector<float> f32(q.N * q.K);
                            for (size_t i = 0; i < f8.size(); ++i) {
                                uint8_t b = f8[i];
                                float mag = fp8_e4m3_to_f32_pos(b & 0x7F);
                                f32[i] = ((b & 0x80) ? -mag : mag) * wsc;
                            }
                            quantize_f32_to_nvfp4(f32.data(), q.N, q.K, qw.data(), qs.data(), ent.scale);
                        }
                        pwrite_all(ofd, qw.data(), qw.size(), data_base + ent.data_offset);
                        pwrite_all(ofd, qs.data(), qs.size(), data_base + ent.scale_offset);
                    }
                }
            });
        }
        for (auto& th : qths) th.join();
        // Re-write updated entry table with computed scales
        pwrite_all(ofd, entries.data(), entries.size() * sizeof(nem3_cache::TensorEntry), sizeof(hdr));
    }

    close(ofd);
    for (auto& sf : shards) if (sf.fd >= 0) close(sf.fd);
    fprintf(stderr, "[pack] DONE! Wrote %.2f GiB to %s\n",
            (double)(data_base + cur_off) / (1024.0 * 1024.0 * 1024.0), outPath.c_str());
    return 0;
}
