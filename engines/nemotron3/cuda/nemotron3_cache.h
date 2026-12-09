// nemotron3_cache.h - Single-file pre-stacked binary cache format for Nemotron-3 Super (120B-A12B)
#pragma once
#include <cstdint>

namespace nem3_cache {

static constexpr char MAGIC[8] = {'N','E','M','3','R','B','C','1'};
static constexpr uint32_t VERSION = 1;

enum TensorKind : uint32_t {
    KIND_BF16  = 0,
    KIND_FP8   = 1,
    KIND_NVFP4 = 2,
    KIND_F32   = 3,
    KIND_Q3_32 = 4, // Bit-planar 3-bit mid-riser (12B weights + 1B FP8 scale per 32 elems = 3.25 bpw)
};

struct FileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t num_entries;
    uint32_t pad0;
    uint64_t data_base_offset; // 4096-aligned offset in file where raw data begins
    uint64_t data_total_bytes; // total bytes of raw data section
    char     pattern[96];      // hybrid_override_pattern ("MEMEMEM*E...")
};

struct TensorEntry {
    char     name[96];
    uint32_t kind;             // TensorKind
    uint32_t pad0;
    float    scale;            // FP8 weight_scale or single-matrix NVFP4 weight_scale_2
    uint32_t pad1;
    uint64_t data_offset;      // offset relative to data_base_offset (64-byte aligned)
    uint64_t data_bytes;
    uint64_t scale_offset;     // NVFP4 weight_scale offset relative to data_base_offset
    uint64_t scale_bytes;
    uint64_t s2_offset;        // stacked MoE NVFP4 weight_scale_2[512] offset
    uint64_t s2_bytes;
};

static inline uint64_t align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }
static inline uint64_t align4096(uint64_t x) { return (x + 4095ULL) & ~4095ULL; }

} // namespace nem3_cache
