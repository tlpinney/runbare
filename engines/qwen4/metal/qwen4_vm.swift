// src/qwen4_vm.swift — Zero-copy MAP_SHARED bare-Metal Apple Silicon engine for Qwen4-35B-A3B EXL3
// Hybrid 3:1 Gated DeltaNet (30L, sigmoid gate) + QSA Block-4 Sparse Attention (10L, head_dim=256)
// + Hyper-Connections (4 streams) + Layer-1 NVMe-streamed PLE (0 GiB RAM for 20.5B table!)
// + Single-dispatch 256-Expert Top-8 EXL3 MoE + Native 1-Layer QSA+MoE MTP Speculator.

import Foundation
import Metal

// ============================================================================
// 1. Cache Header & Config Types (QW4M3V1)
// ============================================================================
struct Qwen4Config: Codable {
    let hidden_size: Int
    let num_hidden_layers: Int
    let num_attention_heads: Int
    let num_key_value_heads: Int
    let head_dim: Int
    let linear_num_key_heads: Int
    let linear_num_value_heads: Int
    let linear_key_head_dim: Int
    let linear_value_head_dim: Int
    let linear_conv_kernel_dim: Int
    let full_attention_interval: Int
    let vocab_size: Int
    let rms_norm_eps: Double
    let rope_theta: Double
    let partial_rotary_factor: Double
    let hc_count: Int
    let hc_lowrank: Int
    let num_experts: Int
    let num_experts_per_tok: Int
    let moe_intermediate_size: Int
    let shared_expert_intermediate_size: Int
    let ple_layer_id: Int
    let ple_embed_dim: Int
    let ngram_size: Int
    let heads_per_ngram: Int
    let ple_conv_kernel_size: Int
    let index_n_heads: Int
    let index_kv_heads: Int
    let index_head_dim: Int
    let index_compress_ratio: Int
    let index_token_budget: Int
    let eos_token_id: Int
    let eos_token_ids: [Int]
    let has_mtp: Bool
}

struct PLESidecarMeta: Codable {
    let filename: String
    let dtype: String?
    let shard_files: [String]?
    let rows_per_shard: Int
    let row_words: Int
    let k_bits: Int
    let shard_offsets: [Int]
    let shard_rows: [Int]
    let head_offsets: [Int64]
    let head_vocab_sizes: [Int64]
    let layer_multipliers: [Int64]
}

struct CacheEntry: Codable {
    let name: String
    let kind: String
    let shape: [Int]
    let offset: Int
    let length: Int
}

struct PackHeader: Codable {
    let config: Qwen4Config
    let ple_sidecar: PLESidecarMeta?
    let entries: [CacheEntry]
}

struct TensorRef {
    let buf: MTLBuffer
    let off: Int
}

struct DenseRef {
    let isQ8: Bool
    let w: TensorRef    // f16 weight or q8 int8 weights
    let s: TensorRef?   // q8 per-32 half scales
}

struct EXL3Ref {
    let t: TensorRef
    let suh: TensorRef
    let svh: TensorRef
    let rows: Int
    let K: Int
    let mode: Int  // 0=2.0, 1=2.5, 2=3.0, 3=4.0, 4=6.0 bpw
}

struct HCRefs {
    let norm: TensorRef
    let down: DenseRef
    let up: DenseRef
    let inject: TensorRef?
}

struct MoERefs {
    let gate: DenseRef
    let sharedGate: TensorRef
    let sharedG: EXL3Ref
    let sharedU: EXL3Ref
    let sharedD: EXL3Ref
    let expGateT: TensorRef
    let expGateSuh: TensorRef
    let expGateSvh: TensorRef
    let expGateMode: Int // -1 = mixed, 0 = 2.0bpw, 1 = 2.5bpw
    let expUpT: TensorRef
    let expUpSuh: TensorRef
    let expUpSvh: TensorRef
    let expUpMode: Int
    let expDownT: TensorRef
    let expDownSuh: TensorRef
    let expDownSvh: TensorRef
    let expDownMode: Int
    let expMeta: TensorRef
}

struct PLERefs {
    let keyProj: TensorRef
    let valueProj: TensorRef
    let normKey: TensorRef
    let normQuery: TensorRef
    let normConv: TensorRef
    let conv1d: TensorRef
}

struct QSARefs {
    let q: EXL3Ref
    let k: EXL3Ref
    let v: EXL3Ref
    let o: EXL3Ref
    let qNorm: TensorRef
    let kNorm: TensorRef
    let idxQK: EXL3Ref
    let idxQNorm: TensorRef
    let idxKNorm: TensorRef
}

struct Qwen4LayerRefs {
    let idx: Int
    let isLinear: Bool
    let linIdx: Int
    let qsaIdx: Int

    let attnHC: HCRefs
    let mlpHC: HCRefs
    let ple: PLERefs?

    // GDN
    let gdnQKV: EXL3Ref?
    let gdnZ: EXL3Ref?
    let gdnAB: TensorRef?
    let gdnOut: EXL3Ref?
    let gdnConv: TensorRef?
    let gdnALog: TensorRef?
    let gdnDtBias: TensorRef?
    let gdnNorm: TensorRef?

    // QSA
    let qsa: QSARefs?

    // MoE
    let moe: MoERefs
}

struct Qwen4MTPRefs {
    let preFcNormEmb: TensorRef
    let preFcNormHid: TensorRef
    let fcEmb: EXL3Ref
    let fcHid: EXL3Ref
    let hcMixer: HCRefs
    let attnHC: HCRefs
    let mlpHC: HCRefs
    let qsa: QSARefs
    let moe: MoERefs
}

// ============================================================================
// 2. Zero-Copy MAP_SHARED Cache Loader
// ============================================================================
final class Qwen4Cache {
    let fd: Int32
    let ptr: UnsafeMutableRawPointer
    let size: Int
    let config: Qwen4Config
    let pleSidecar: PLESidecarMeta?
    let buffers: [MTLBuffer]
    let entries: [String: CacheEntry]
    let refs: [String: TensorRef]

    init(path: String, device: MTLDevice) throws {
        fd = open(path, O_RDWR)
        guard fd >= 0 else {
            throw NSError(domain: "qwen4", code: 1, userInfo: [NSLocalizedDescriptionKey: "open(O_RDWR) failed: \(path)"])
        }
        var st = stat()
        fstat(fd, &st)
        size = Int(st.st_size)
        let alignedSize = (size + 4095) & ~4095
        let p = mmap(nil, alignedSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        guard p != MAP_FAILED else {
            close(fd)
            throw NSError(domain: "qwen4", code: 2, userInfo: [NSLocalizedDescriptionKey: "mmap(MAP_SHARED) failed"])
        }
        ptr = p!

        let magic = String(bytes: Data(bytes: ptr, count: 7), encoding: .utf8) ?? ""
        guard magic == "QW4M3V1" else {
            throw NSError(domain: "qwen4", code: 3, userInfo: [NSLocalizedDescriptionKey: "Bad magic: \(magic)"])
        }
        let jlen = Int(ptr.advanced(by: 12).load(as: UInt32.self))
        let jsonData = Data(bytes: ptr.advanced(by: 16), count: jlen)
        let hdr = try JSONDecoder().decode(PackHeader.self, from: jsonData)
        config = hdr.config
        pleSidecar = hdr.ple_sidecar

        let sortedList = hdr.entries.sorted { $0.offset < $1.offset }
        var map: [String: CacheEntry] = [:]
        map.reserveCapacity(sortedList.count)
        for e in sortedList { map[e.name] = e }
        entries = map

        let maxChunk = min(3 * 1024 * 1024 * 1024, Int(device.maxBufferLength) & ~4095)
        var bufs: [MTLBuffer] = []
        var refMap: [String: TensorRef] = [:]
        refMap.reserveCapacity(sortedList.count)

        var idx = 0
        while idx < sortedList.count {
            let chunkStart = sortedList[idx].offset
            var chunkEnd = chunkStart
            var endIdx = idx
            while endIdx < sortedList.count {
                let e = sortedList[endIdx]
                let eEnd = (e.offset + e.length + 4095) & ~4095
                if eEnd - chunkStart > maxChunk && endIdx > idx { break }
                chunkEnd = eEnd
                endIdx += 1
            }
            let chunkLen = chunkEnd - chunkStart
            guard let buf = device.makeBuffer(bytesNoCopy: ptr.advanced(by: chunkStart),
                                              length: chunkLen,
                                              options: .storageModeShared,
                                              deallocator: nil) else {
                throw NSError(domain: "qwen4", code: 4, userInfo: [NSLocalizedDescriptionKey: "makeBuffer failed for \(chunkLen)"])
            }
            bufs.append(buf)
            for j in idx..<endIdx {
                let e = sortedList[j]
                refMap[e.name] = TensorRef(buf: buf, off: e.offset - chunkStart)
            }
            idx = endIdx
        }
        buffers = bufs
        refs = refMap
    }

    // Stream mmap pages sequentially in the background right after server listen() so cold-start
    // Turn-1 prefill doesn't stall on random MoE demand page faults (0 ms impact on boot latency).
    func startAsyncPrefault() {
        let f = self.fd
        let base = self.ptr
        let sz = self.size
        DispatchQueue.global(qos: .userInitiated).async {
            let chunk = 64 * 1024 * 1024
            var off = 0
            var sink: UInt8 = 0
            while off < sz {
                let len = min(chunk, sz - off)
                var ra = radvisory(ra_offset: off_t(off), ra_count: Int32(len))
                _ = fcntl(f, F_RDADVISE, &ra)
                _ = madvise(base.advanced(by: off), len, MADV_WILLNEED)
                let p = base.advanced(by: off).assumingMemoryBound(to: UInt8.self)
                var pg = 0
                while pg < len {
                    sink &+= p[pg]
                    pg += 16384
                }
                off += len
            }
            if sink == 255 { fputs("", stderr) }
        }
    }

    func ref(_ name: String) -> TensorRef {
        guard let r = refs[name] else { fatalError("Missing tensor: \(name)") }
        return r
    }

    func rawPtr(_ name: String) -> UnsafeRawPointer {
        guard let e = entries[name] else { fatalError("Missing entry: \(name)") }
        return UnsafeRawPointer(ptr.advanced(by: e.offset))
    }

    func exl3(_ name: String) -> EXL3Ref {
        let t = ref("\(name).t"), suh = ref("\(name).suh"), svh = ref("\(name).svh")
        let e = entries["\(name).t"]!
        let parts = e.kind.split(separator: "_")
        let baseMode = parts.count >= 2 ? (Int(parts[1]) ?? 0) : 0
        let isMcg = e.kind.contains("_mcg")
        return EXL3Ref(t: t, suh: suh, svh: svh, rows: e.shape[0], K: e.shape[1], mode: baseMode + (isMcg ? 16 : 0))
    }

    func uniformMode(_ entryName: String) -> Int {
        guard let e = entries[entryName] else { return -1 }
        let parts = e.kind.split(separator: "_")
        if parts.count >= 2, let m = Int(parts[1]) {
            return m + (e.kind.contains("_mcg") ? 16 : 0)
        }
        return -1
    }

    func dense(_ name: String) -> DenseRef {
        if let q = refs["\(name).q8"], let s = refs["\(name).q8s"] {
            return DenseRef(isQ8: true, w: q, s: s)
        }
        return DenseRef(isQ8: false, w: ref(name), s: nil)
    }

    func hc(_ name: String, hasInject: Bool) -> HCRefs {
        return HCRefs(norm: ref("\(name).norm"),
                      down: dense("\(name).down"),
                      up:   dense("\(name).up"),
                      inject: hasInject ? ref("\(name).inject") : nil)
    }

    func qsa(_ name: String) -> QSARefs {
        return QSARefs(
            q: exl3("\(name).q_proj"),
            k: exl3("\(name).k_proj"),
            v: exl3("\(name).v_proj"),
            o: exl3("\(name).o_proj"),
            qNorm: ref("\(name).q_norm"),
            kNorm: ref("\(name).k_norm"),
            idxQK: exl3("\(name).indexer.qk_proj"),
            idxQNorm: ref("\(name).indexer.q_norm"),
            idxKNorm: ref("\(name).indexer.k_norm")
        )
    }

    func moe(_ name: String) -> MoERefs {
        return MoERefs(
            gate: dense("\(name).gate"),
            sharedGate: ref("\(name).shared_gate"),
            sharedG: exl3("\(name).shared.gate"),
            sharedU: exl3("\(name).shared.up"),
            sharedD: exl3("\(name).shared.down"),
            expGateT:   ref("\(name).exp_gate.t"),
            expGateSuh: ref("\(name).exp_gate.suh"),
            expGateSvh: ref("\(name).exp_gate.svh"),
            expGateMode: uniformMode("\(name).exp_gate.t"),
            expUpT:     ref("\(name).exp_up.t"),
            expUpSuh:   ref("\(name).exp_up.suh"),
            expUpSvh:   ref("\(name).exp_up.svh"),
            expUpMode:  uniformMode("\(name).exp_up.t"),
            expDownT:   ref("\(name).exp_down.t"),
            expDownSuh: ref("\(name).exp_down.suh"),
            expDownSvh: ref("\(name).exp_down.svh"),
            expDownMode: uniformMode("\(name).exp_down.t"),
            expMeta:    ref("\(name).exp_meta")
        )
    }

    deinit {
        munmap(ptr, (size + 4095) & ~4095)
        close(fd)
    }
}

@inline(__always)
func bind(_ enc: MTLComputeCommandEncoder, _ r: TensorRef, _ idx: Int) {
    enc.setBuffer(r.buf, offset: r.off, index: idx)
}

// ============================================================================
// 3. EXL3 Mul1 LUT + CPU Token Embedding Decoder + NVMe PLE Streamer
// ============================================================================
final class EXL3RowCodecs {
    let mul1LUT: [Float]

    let embTrellis: UnsafePointer<UInt16>?
    let embRowWords: Int
    let embGroups: Int
    let embK: Int
    let embSigns: [Float]
    let embRawF16: UnsafePointer<UInt16>?

    let pleMeta: PLESidecarMeta?
    let pleFd: Int32
    let pleShardFds: [Int32]
    let pleUniqueFds: [Int32]
    let pleIsBF16: Bool
    let pleHeadBias: [Float]
    let pleNumHeads: Int
    let pleHeadDim: Int

    init(cache: Qwen4Cache, plePath: String?) throws {
        var lut = [Float](repeating: 0, count: 65536)
        let kInv = Float(Float16(bitPattern: 0x1eee))
        let kBias = Float(Float16(bitPattern: 0xc931))
        for s in 0..<65536 {
            let prod = UInt32(truncatingIfNeeded: UInt64(s) &* 0x83DCD12D)
            let bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
            let h = Float(1024 + bsum)
            lut[s] = Float(Float16(h * kInv + kBias))
        }
        mul1LUT = lut

        if let eT = cache.entries["embed_tokens.trellis"], let eS = cache.entries["embed_tokens.signs"] {
            embTrellis = cache.rawPtr("embed_tokens.trellis").assumingMemoryBound(to: UInt16.self)
            embRowWords = eT.shape[1]
            embGroups = eS.shape[0]
            embK = (embRowWords / embGroups - 1) / 16
            let sPtr = cache.rawPtr("embed_tokens.signs").assumingMemoryBound(to: UInt16.self)
            let sCnt = eS.shape[0] * eS.shape[1]
            var sArr = [Float](repeating: 0, count: sCnt)
            for i in 0..<sCnt { sArr[i] = Float(Float16(bitPattern: sPtr[i])) }
            embSigns = sArr
            embRawF16 = nil
        } else {
            embTrellis = nil; embRowWords = 0; embGroups = 0; embK = 0; embSigns = []
            embRawF16 = cache.rawPtr("embed_tokens.weight").assumingMemoryBound(to: UInt16.self)
        }

        pleMeta = cache.pleSidecar
        pleNumHeads = (cache.config.ngram_size - 1) * cache.config.heads_per_ngram
        pleHeadDim = cache.config.ple_embed_dim / pleNumHeads
        if let hbEntry = cache.entries["layers.\(cache.config.ple_layer_id).ple.head_bias"] {
            let p = cache.rawPtr("layers.\(cache.config.ple_layer_id).ple.head_bias").assumingMemoryBound(to: Float.self)
            pleHeadBias = Array(UnsafeBufferPointer(start: p, count: hbEntry.length / 4))
        } else {
            pleHeadBias = [Float](repeating: 0, count: pleNumHeads * pleHeadDim)
        }

        pleIsBF16 = (pleMeta?.dtype == "bf16")
        if let meta = pleMeta, let pPath = plePath, FileManager.default.fileExists(atPath: pPath) {
            if let sFiles = meta.shard_files, !sFiles.isEmpty {
                var isDir: ObjCBool = false
                FileManager.default.fileExists(atPath: pPath, isDirectory: &isDir)
                let baseDir = isDir.boolValue ? pPath : (pPath as NSString).deletingLastPathComponent
                var openMap: [String: Int32] = [:]
                var sFds: [Int32] = []
                var uFds: [Int32] = []
                sFds.reserveCapacity(sFiles.count)
                for fn in sFiles {
                    if let existing = openMap[fn] {
                        sFds.append(existing)
                    } else {
                        let full = "\(baseDir)/\(fn)"
                        let fd = open(full, O_RDONLY)
                        guard fd >= 0 else {
                            throw NSError(domain: "qwen4", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to open PLE shard: \(full)"])
                        }
                        openMap[fn] = fd
                        uFds.append(fd)
                        sFds.append(fd)
                    }
                }
                pleShardFds = sFds
                pleUniqueFds = uFds
                pleFd = sFds.first ?? -1
                fputs("[qwen4-vm] NVMe \(pleIsBF16 ? "BF16" : "EXL3") PLE sidecar opened: \(meta.shard_offsets.count) shards across \(uFds.count) files (0 GiB RAM)\n", stderr)
            } else {
                let fd = open(pPath, O_RDONLY)
                guard fd >= 0 else {
                    throw NSError(domain: "qwen4", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to open PLE sidecar: \(pPath)"])
                }
                pleFd = fd
                pleUniqueFds = [fd]
                pleShardFds = [Int32](repeating: fd, count: meta.shard_offsets.count)
                fputs("[qwen4-vm] NVMe PLE sidecar opened: \(pPath) (\(meta.shard_offsets.count) shards, K=\(meta.k_bits) bpw, 0 GiB RAM)\n", stderr)
            }
        } else {
            pleFd = -1
            pleShardFds = []
            pleUniqueFds = []
            fputs("[qwen4-vm] WARNING: NVMe PLE sidecar not attached; PLE embeddings will be zero!\n", stderr)
        }
    }

    deinit {
        for fd in pleUniqueFds where fd >= 0 { close(fd) }
    }

    func decodeEmbeddings(tokens: [Int], H: Int, dst: UnsafeMutablePointer<UInt16>) {
        if let raw = embRawF16 {
            for (b, tid) in tokens.enumerated() {
                memcpy(dst + b * H, raw + tid * H, H * 2)
            }
            return
        }
        guard let trellis = embTrellis else { return }
        let groups = embGroups
        let wordsPerGrp = embRowWords / groups
        let streamWords = wordsPerGrp - 1
        let K = embK
        let mask = UInt32((1 << K) - 1)
        let nRolls = (15 + K) / K

        let decodeOne: (Int) -> Void = { b in
            let tid = max(0, tokens[b])
            let rowPtr = trellis + tid * self.embRowWords
            var syms = [UInt32](repeating: 0, count: 256)
            var vals = [Float](repeating: 0, count: 256)
            for g in 0..<groups {
                let rPtr = rowPtr + g * wordsPerGrp
                let scale = Float(Float16(bitPattern: rPtr[0]))
                let stream = rPtr + 1
                for i in 0..<256 {
                    let bit = i * K
                    let wIdx = bit >> 4
                    let wNext = (wIdx + 1 == streamWords) ? 0 : (wIdx + 1)
                    let win = UInt32(stream[wIdx]) | (UInt32(stream[wNext]) << 16)
                    syms[i] = (win >> (bit & 15)) & mask
                }
                for i in 0..<256 {
                    var state: UInt32 = 0
                    for j in 0..<nRolls { state |= syms[(i - j) & 255] << (j * K) }
                    vals[i] = self.mul1LUT[Int(state & 0xFFFF)] * scale
                }
                var h = 1
                while h < 256 {
                    var i = 0
                    while i < 256 {
                        for j in 0..<h {
                            let a = vals[i + j], bv = vals[i + j + h]
                            vals[i + j] = a + bv
                            vals[i + j + h] = a - bv
                        }
                        i += h << 1
                    }
                    h <<= 1
                }
                let invSqrt = Float(1.0 / 16.0)
                let signBase = g * 256
                let outBase = b * H + g * 256
                let limit = min(256, H - g * 256)
                for i in 0..<limit {
                    dst[outBase + i] = Float16(vals[i] * invSqrt * self.embSigns[signBase + i]).bitPattern
                }
            }
        }
        if tokens.count >= 4 {
            DispatchQueue.concurrentPerform(iterations: tokens.count, execute: decodeOne)
        } else {
            for b in 0..<tokens.count { decodeOne(b) }
        }
    }

    func lookupPLE(historyPrefix: [Int64], tokens: [Int], eosId: Int64, dst: UnsafeMutablePointer<UInt16>) {
        let B = tokens.count
        let D = pleNumHeads * pleHeadDim
        guard let meta = pleMeta, pleFd >= 0 else {
            memset(dst, 0, B * D * 2)
            return
        }
        let totalLen = 2 + B
        var th = [Int64](repeating: eosId, count: totalLen)
        th[0] = historyPrefix[0]
        th[1] = historyPrefix[1]
        for b in 0..<B { th[2 + b] = Int64(tokens[b]) }

        var prevEos = [Int](repeating: -1, count: totalLen)
        var lastEos = -1
        for i in 0..<totalLen {
            prevEos[i] = lastEos
            if th[i] == eosId { lastEos = i }
        }

        @inline(__always)
        func shiftedTok(_ i: Int, _ shift: Int) -> Int64 {
            if shift == 0 { return th[i] }
            let posInSeg = i - (prevEos[i] + 1)
            let srcIdx = i - shift
            return (posInSeg >= shift && srcIdx >= 0) ? th[srcIdx] : eosId
        }

        let m0 = meta.layer_multipliers[0], m1 = meta.layer_multipliers[1], m2 = meta.layer_multipliers[2]
        let hPerNgram = pleNumHeads / 2
        let rowBytes = meta.row_words * 2
        let rowsPerShard = meta.rows_per_shard

        var rowIds = [Int64](repeating: 0, count: B * pleNumHeads)
        for b in 0..<B {
            let i = 2 + b
            let t0 = shiftedTok(i, 0), t1 = shiftedTok(i, 1), t2 = shiftedTok(i, 2)
            let mix2 = (t0 &* m0) ^ (t1 &* m1)
            let mix3 = mix2 ^ (t2 &* m2)
            for h in 0..<hPerNgram {
                let sz = meta.head_vocab_sizes[h]
                var r = mix2 % sz; if r < 0 { r += sz }
                rowIds[b * pleNumHeads + h] = r + meta.head_offsets[h]
            }
            for h in hPerNgram..<pleNumHeads {
                let sz = meta.head_vocab_sizes[h]
                var r = mix3 % sz; if r < 0 { r += sz }
                rowIds[b * pleNumHeads + h] = r + meta.head_offsets[h]
            }
        }

        let totalRows = B * pleNumHeads
        let headDim = pleHeadDim
        let kBits = meta.k_bits
        let work: (Int) -> Void = { idx in
            let b = idx / self.pleNumHeads
            let h = idx % self.pleNumHeads
            let rid = Int(rowIds[idx])
            let shard = rid / rowsPerShard
            let localRow = rid % rowsPerShard
            let fileOff = meta.shard_offsets[shard] + localRow * rowBytes
            var raw = [UInt8](repeating: 0, count: rowBytes)
            let sfd = (shard < self.pleShardFds.count) ? self.pleShardFds[shard] : self.pleFd
            let nRead = raw.withUnsafeMutableBytes { bp in
                pread(sfd, bp.baseAddress!, rowBytes, off_t(fileOff))
            }
            let outBase = b * D + h * headDim
            let biasBase = h * headDim
            if nRead != rowBytes {
                for d in 0..<headDim { dst[outBase + d] = Float16(self.pleHeadBias[biasBase + d]).bitPattern }
                return
            }
            if self.pleIsBF16 {
                raw.withUnsafeBytes { bp in
                    let words = bp.bindMemory(to: UInt16.self)
                    for d in 0..<headDim {
                        let val = Float(bitPattern: UInt32(words[d]) << 16) + self.pleHeadBias[biasBase + d]
                        dst[outBase + d] = Float16(val).bitPattern
                    }
                }
                return
            }
            let scaleBits = UInt16(raw[0]) | (UInt16(raw[1]) << 8)
            let scale = Float(Float16(bitPattern: scaleBits))
            if kBits == 8 {
                for d in 0..<headDim {
                    let lo = UInt16(raw[2 + d])
                    let hi = UInt16(raw[2 + ((d - 1) & (headDim - 1))])
                    let state = Int(lo | (hi << 8))
                    let val = self.mul1LUT[state] * scale + self.pleHeadBias[biasBase + d]
                    dst[outBase + d] = Float16(val).bitPattern
                }
            } else {
                let streamWords = meta.row_words - 1
                let mask = UInt32((1 << kBits) - 1)
                let nRolls = (15 + kBits) / kBits
                var syms = [UInt32](repeating: 0, count: headDim)
                raw.withUnsafeBytes { bp in
                    let words = bp.bindMemory(to: UInt16.self)
                    for d in 0..<headDim {
                        let bit = d * kBits
                        let wIdx = bit >> 4
                        let wNext = (wIdx + 1 == streamWords) ? 0 : (wIdx + 1)
                        let win = UInt32(words[1 + wIdx]) | (UInt32(words[1 + wNext]) << 16)
                        syms[d] = (win >> (bit & 15)) & mask
                    }
                }
                for d in 0..<headDim {
                    var state: UInt32 = 0
                    for j in 0..<nRolls { state |= syms[(d - j + headDim) % headDim] << (j * kBits) }
                    let val = self.mul1LUT[Int(state & 0xFFFF)] * scale + self.pleHeadBias[biasBase + d]
                    dst[outBase + d] = Float16(val).bitPattern
                }
            }
        }
        DispatchQueue.concurrentPerform(iterations: totalRows, execute: work)
    }
}

// ============================================================================
// 4. Sampling Parameters & Fast PRNG
// ============================================================================
struct SampleParams {
    var temperature: Float = 0.0
    var topP: Float = 0.95
    var topK: Int = 20
    var presencePenalty: Float = 0.0
}

struct XoroshiroRNG {
    var s0: UInt64 = 0x9e3779b97f4a7c15
    var s1: UInt64 = 0xbf58476d1ce4e5b9
    init(seed: UInt64 = UInt64(Date().timeIntervalSinceReferenceDate * 1_000_000.0)) {
        s0 = seed ^ 0x9e3779b97f4a7c15
        s1 = (seed &* 0xbf58476d1ce4e5b9) ^ 0x94d049bb133111eb
        if s0 == 0 && s1 == 0 { s0 = 1 }
    }
    mutating func nextU64() -> UInt64 {
        let res = s0 &+ s1
        var x = s1 ^ s0
        s0 = ((s0 << 24) | (s0 >> 40)) ^ x ^ (x << 16)
        s1 = (x << 37) | (x >> 27)
        x = res
        return x
    }
    mutating func nextFloat() -> Float {
        return Float(nextU64() >> 40) * Float(1.0 / Double(1 << 24))
    }
}

// ============================================================================
// 5. Qwen4 Bare-Metal Engine (+ QSA Block-4 Sparse Indexer + Native MTP!)
// ============================================================================
struct Qwen4StateSnapshot {
    let tokens: [Int]
    let pos: Int
    let pleHistory: [Int64]
    let pleConvState: Data
    let gdnConvStates: [Data]
    let gdnStates: [Data]
    let idxKTails: [Data]
}

final class Qwen4Engine {
    static let MAX_B = 128
    static let MAX_M = 4  // max verify batch (draftK <= 3 -> M <= 4)

    let device: MTLDevice
    let queue: MTLCommandQueue
    let lib: MTLLibrary
    let cache: Qwen4Cache
    let cfg: Qwen4Config
    let codecs: EXL3RowCodecs
    var vision: Qwen4VisionEncoder? = nil
    var pendingImageTokens: [UInt16] = []
    var pendingImageCursor: Int = 0

    let H: Int, hc: Int, hcH: Int, hcLR: Int
    let nQ: Int, nKV: Int, hd: Int
    let Hk: Int, Hv: Int, convDim: Int, valDim: Int, inStride: Int, qkvStride: Int
    let numExp: Int, topK: Int, moeInter: Int, sharedInter: Int
    let V: Int
    let ctxCap: Int
    var allocCtxCap: Int
    let kvIsQ4: Bool
    var forceSparse: Bool = false
    var mtpAvgTap: Bool = false

    let layers: [Qwen4LayerRefs]
    let finalHC: HCRefs
    let lmHead: EXL3Ref
    let mtp: Qwen4MTPRefs?

    // Pipelines
    let psoF16GemvF32: MTLComputePipelineState
    let psoF16GemvF16: MTLComputePipelineState
    let psoF16Ws4F32: MTLComputePipelineState
    let psoF16Ws4F16: MTLComputePipelineState
    let psoQ8GemvF32: MTLComputePipelineState
    let psoQ8GemvF16: MTLComputePipelineState
    let psoQ8Ws4F32: MTLComputePipelineState
    let psoQ8Ws4F16: MTLComputePipelineState
    let psoQ8Mma64F32: MTLComputePipelineState
    let psoQ8Mma64F16: MTLComputePipelineState
    let psoQ8Mma32F16: MTLComputePipelineState
    let psoHCUpMeanQ8: MTLComputePipelineState
    let psoHCExpand: MTLComputePipelineState
    let psoHCNorm: MTLComputePipelineState
    let psoHCMean: MTLComputePipelineState
    let psoHCInject: MTLComputePipelineState
    let psoPLEGateNorm: MTLComputePipelineState
    let psoPLEConvAdd: MTLComputePipelineState
    let psoPLEConvCommit: MTLComputePipelineState
    let psoHadPre: MTLComputePipelineState
    let psoHadPre4: MTLComputePipelineState
    let psoHadPost: MTLComputePipelineState
    let psoHadPostSplitK: MTLComputePipelineState
    let psoEXL3Gemv: [Int: MTLComputePipelineState]
    let psoEXL3GemvSplitK: [Int: MTLComputePipelineState]
    let psoEXL3Ws4: [Int: MTLComputePipelineState]
    let psoEXL3Mma64: MTLComputePipelineState
    let psoMoERouter: MTLComputePipelineState
    let psoMoEHadPre: MTLComputePipelineState
    let psoMoEHadPreGU: MTLComputePipelineState
    let psoMoEGemvMap: [Int: MTLComputePipelineState]
    let psoMoEGemvGUMap: [Int: MTLComputePipelineState]
    let psoMoEGroupBatch: MTLComputePipelineState
    let psoMoEDedup20: MTLComputePipelineState
    let psoMoEDedup25: MTLComputePipelineState
    let psoMoECsrBin: MTLComputePipelineState
    let psoMoEWorkGUMap: [Int: MTLComputePipelineState]
    let psoMoEWorkMap: [Int: MTLComputePipelineState]
    let psoMoEGemvGen: MTLComputePipelineState
    let psoSwiGLUPair: MTLComputePipelineState
    let psoMoEReduce: MTLComputePipelineState
    let psoGDNConv: MTLComputePipelineState
    let psoGDNPrep: MTLComputePipelineState
    let psoGDNRec: MTLComputePipelineState
    let psoGDNNormSig: MTLComputePipelineState
    let psoCopyGDNConvIn: MTLComputePipelineState
    let psoFullPrep: MTLComputePipelineState
    let psoFullSDPA: MTLComputePipelineState
    let psoQSAIdxPrep: MTLComputePipelineState
    let psoQSAIdxScore: MTLComputePipelineState
    let psoQSAIdxTopk: MTLComputePipelineState
    let psoQSASDPASparse: MTLComputePipelineState
    let psoRMSNormHalf: MTLComputePipelineState
    let psoMTPCombine: MTLComputePipelineState
    let psoArgmaxPart: MTLComputePipelineState
    let psoArgmaxRed: MTLComputePipelineState

    // Scratch buffers
    let bufEmbHalf: MTLBuffer
    let bufH: MTLBuffer            // [MAX_B, hcH] float
    let bufHNorm: MTLBuffer        // [MAX_B, hcH] half
    let bufHCMid: MTLBuffer        // [MAX_B, hcLR] half
    let bufHCMixW: MTLBuffer       // [MAX_B, hcH] half
    let bufMixed: MTLBuffer        // [MAX_B, H] half
    let bufInjW: MTLBuffer         // [MAX_B, hc] float
    let bufBlockOut: MTLBuffer     // [MAX_B, H] float
    let bufXh: MTLBuffer           // [MAX_B, maxK] half
    let bufXh4: MTLBuffer          // [maxK, 4] half
    let bufYraw: MTLBuffer         // [MAX_B, maxN] float

    // PLE buffers
    let bufPLEEmb: MTLBuffer
    let bufPLEKey: MTLBuffer
    let bufPLEVal: MTLBuffer
    let bufPLEGV: MTLBuffer
    let bufPLEGVNorm: MTLBuffer
    let bufPLEConvState: MTLBuffer

    // GDN scratch + states (30 layers)
    let bufInAll: MTLBuffer
    let bufConvOut: MTLBuffer
    let bufG: MTLBuffer
    let bufBeta: MTLBuffer
    let bufGDNY: MTLBuffer
    let bufAttnOutHalf: MTLBuffer
    let gdnConvStates: [MTLBuffer]
    let gdnStates: [MTLBuffer]

    // QSA scratch + KV + Block-4 Indexer caches (10 layers)
    let bufQKV: MTLBuffer
    let bufQ: MTLBuffer
    let bufGate: MTLBuffer
    var kCaches: [MTLBuffer]
    var vCaches: [MTLBuffer]
    let bufIdxQK: MTLBuffer        // [MAX_B, 640] float
    let bufIdxQ: MTLBuffer         // [MAX_B, 4, 128] float
    var bufIdxScores: MTLBuffer    // [MAX_B, allocCtxCap/4] float
    let bufTopGroups: MTLBuffer    // [MAX_B, 512] uint32
    var idxKCaches: [MTLBuffer]    // 10 x [allocCtxCap/4, 128] half
    let idxKTails: [MTLBuffer]     // 10 x [4, 128] float

    // MoE scratch
    let bufRouterLogits: MTLBuffer
    let bufTopkIds: MTLBuffer
    let bufTopkW: MTLBuffer
    let bufSharedGate: MTLBuffer
    let bufSharedG: MTLBuffer
    let bufSharedU: MTLBuffer
    let bufSharedAct: MTLBuffer
    let bufSharedDown: MTLBuffer
    let bufMoeXh: MTLBuffer
    let bufMoeXhU: MTLBuffer
    let bufMoeG: MTLBuffer
    let bufMoeU: MTLBuffer
    let bufMoeAct: MTLBuffer
    let bufMoeDown: MTLBuffer
    let bufUExpId: MTLBuffer       // [32] uint32
    let bufUCnt: MTLBuffer         // [32] uint32
    let bufUSlots: MTLBuffer       // [32] uint4
    let bufUTotal: MTLBuffer       // [1] uint32
    let bufCsrSlots: MTLBuffer     // [MAX_B * topK] uint32
    let bufWorkExp: MTLBuffer      // [512] uint32
    let bufWorkOff: MTLBuffer      // [512] uint32
    let bufWorkCnt: MTLBuffer      // [512] uint32
    let bufTotalWork: MTLBuffer    // [1] uint32

    // Logits & parallel argmax
    let bufLogits: MTLBuffer       // [MAX_M, V] float
    let bufPartV: MTLBuffer        // [MAX_M, 256] float
    let bufPartI: MTLBuffer        // [MAX_M, 256] uint32
    let bufArgmax: MTLBuffer       // [MAX_M] uint32

    // MTP state & zero-matmul commit staging
    let bufTrunkH: MTLBuffer       // [MAX_B, hcH] float (pre-collapse trunk tap!)
    let bufMtpH: MTLBuffer         // [MAX_B, hcH] float
    let bufMtpEmbHalf: MTLBuffer   // [MAX_B, H] half
    let bufMtpEmbNorm: MTLBuffer   // [MAX_B, H] half
    let bufMtpFcHid: MTLBuffer     // [MAX_B * hc, H] float
    let bufMtpFcEmb: MTLBuffer     // [MAX_B, H] float
    var mtpKCache: MTLBuffer?
    var mtpVCache: MTLBuffer?
    var mtpIdxKCache: MTLBuffer?
    let mtpIdxKTail: MTLBuffer?

    // Zero-matmul verify commit staging (for B <= MAX_M = 4)
    let mtpPleGVNorm: MTLBuffer
    let mtpConvIn: [MTLBuffer]     // 30 x [MAX_M, convDim] float
    let mtpConvOut: [MTLBuffer]    // 30 x [MAX_M, convDim] float
    let mtpG: [MTLBuffer]          // 30 x [MAX_M, Hv] float
    let mtpBeta: [MTLBuffer]       // 30 x [MAX_M, Hv] float
    let mtpIdxQK: [MTLBuffer]      // 10 x [MAX_M, 640] float

    var pos: Int = 0
    var mtpPos: Int = 0
    var lastPrefillChunkLen: Int = 1
    var pleHistory: [Int64] = [0, 0]
    var seenCount: [UInt16]
    var rng = XoroshiroRNG()
    var sumEmbMs: Double = 0
    var sumPleMs: Double = 0
    var sumGpuMs: Double = 0
    var decSteps: Int = 0

    init(cachePath: String, metallibPath: String, plePath: String?, ctxCap: Int, kvIsQ4: Bool) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw NSError(domain: "qwen4", code: 20, userInfo: [NSLocalizedDescriptionKey: "No Metal device"])
        }
        device = dev; queue = q
        cache = try Qwen4Cache(path: cachePath, device: dev)
        cfg = cache.config
        self.ctxCap = ctxCap
        self.allocCtxCap = min(ctxCap, 32768)
        self.kvIsQ4 = kvIsQ4

        var resolvedPLE = plePath
        if resolvedPLE == nil, let sc = cache.pleSidecar {
            let cacheDir = URL(fileURLWithPath: cachePath).deletingLastPathComponent().path
            let cand1 = "\(cacheDir)/\(sc.filename)"
            if FileManager.default.fileExists(atPath: cand1) { resolvedPLE = cand1 }
        }
        codecs = try EXL3RowCodecs(cache: cache, plePath: resolvedPLE)

        H = cfg.hidden_size; hc = cfg.hc_count; hcH = hc * H; hcLR = cfg.hc_lowrank
        nQ = cfg.num_attention_heads; nKV = cfg.num_key_value_heads; hd = cfg.head_dim
        Hk = cfg.linear_num_key_heads; Hv = cfg.linear_num_value_heads
        convDim = Hk * cfg.linear_key_head_dim * 2 + Hv * cfg.linear_value_head_dim
        valDim = Hv * cfg.linear_value_head_dim
        inStride = convDim + valDim + 2 * Hv
        qkvStride = nQ * hd * 2 + 2 * nKV * hd
        numExp = cfg.num_experts; topK = cfg.num_experts_per_tok
        moeInter = cfg.moe_intermediate_size; sharedInter = cfg.shared_expert_intermediate_size
        V = cfg.vocab_size

        let lib: MTLLibrary
        let fm = FileManager.default
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        let envLib = ProcessInfo.processInfo.environment["RUNBARE_QWEN4_METALLIB"] ?? ""
        let homeLib = fm.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/share/runbare/kernels/qwen4_metal.metallib").path
        let candidates = [
            metallibPath,
            envLib,
            exeDir.appendingPathComponent("qwen4_metal.metallib").path,
            homeLib,
        ].filter { !$0.isEmpty }
        if let found = candidates.first(where: { fm.fileExists(atPath: $0) }) {
            lib = try dev.makeLibrary(URL: URL(fileURLWithPath: found))
        } else {
            throw NSError(
                domain: "runbare.qwen4", code: 20,
                userInfo: [NSLocalizedDescriptionKey:
                    "Missing precompiled Metal kernel library qwen4_metal.metallib. " +
                    "Pass --metallib <path>, set RUNBARE_QWEN4_METALLIB, or place it next to the binary or at \(homeLib)."]
            )
        }
        self.lib = lib
        func mk(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "qwen4", code: 21, userInfo: [NSLocalizedDescriptionKey: "Missing kernel: \(name)"])
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        psoF16GemvF32    = try mk("k_f16_gemv_f32")
        psoF16GemvF16    = try mk("k_f16_gemv_f16")
        psoF16Ws4F32     = try mk("k_f16_ws4_f32")
        psoF16Ws4F16     = try mk("k_f16_ws4_f16")
        psoQ8GemvF32     = try mk("k_q8_gemv_f32")
        psoQ8GemvF16     = try mk("k_q8_gemv_f16")
        psoQ8Ws4F32      = try mk("k_q8_ws4_f32")
        psoQ8Ws4F16      = try mk("k_q8_ws4_f16")
        psoQ8Mma64F32    = try mk("k_q8_mma64_f32")
        psoQ8Mma64F16    = try mk("k_q8_mma64_f16")
        psoQ8Mma32F16    = try mk("k_q8_mma32_f16")
        psoHCUpMeanQ8    = try mk("k_hc_up_mean_q8")
        psoHCExpand      = try mk("k_hc_expand")
        psoHCNorm        = try mk("k_hc_grouped_rmsnorm")
        psoHCMean        = try mk("k_hc_stream_mean")
        psoHCInject      = try mk("k_hc_inject")
        psoPLEGateNorm   = try mk("k_ple_gate_norm")
        psoPLEConvAdd    = try mk("k_ple_dilated_conv_add")
        psoPLEConvCommit = try mk("k_ple_conv_commit")
        psoHadPre        = try mk("k_had128_pre")
        psoHadPre4       = try mk("k_had128_pre_pack4")
        psoHadPost       = try mk("k_had128_post")
        psoHadPostSplitK = try mk("k_had128_post_splitk")
        let modePairs: [(Int, String)] = [
            (0, "20_mul1"), (1, "25_mul1"), (2, "30_mul1"), (3, "40_mul1"), (4, "60_mul1"), (5, "35_mul1"), (6, "50_mul1"), (7, "70_mul1"), (8, "80_mul1"),
            (16, "20_mcg"), (17, "25_mcg"), (18, "30_mcg"), (19, "40_mcg"), (20, "60_mcg"), (21, "35_mcg"), (22, "50_mcg"), (23, "70_mcg"), (24, "80_mcg"),
        ]
        var gemvMap: [Int: MTLComputePipelineState] = [:]
        var gemvSkMap: [Int: MTLComputePipelineState] = [:]
        var ws4Map: [Int: MTLComputePipelineState] = [:]
        for (m, sfx) in modePairs {
            gemvMap[m]   = try mk("k_exl3_gemv_\(sfx)")
            gemvSkMap[m] = try mk("k_exl3_gemv_splitk_\(sfx)")
            ws4Map[m]    = try mk("k_exl3_ws4_\(sfx)")
        }
        psoEXL3Gemv       = gemvMap
        psoEXL3GemvSplitK = gemvSkMap
        psoEXL3Ws4        = ws4Map
        psoEXL3Mma64     = try mk("k_exl3_mma64")
        psoMoERouter     = try mk("k_moe_router_topk")
        psoMoEHadPre     = try mk("k_moe_had128_pre")
        psoMoEHadPreGU   = try mk("k_moe_had128_pre_gu")
        let moeModes: [(Int, String)] = [(0, "20"), (1, "25"), (2, "30"), (3, "40"), (5, "35"), (18, "30_mcg"), (19, "40_mcg"), (24, "80_mcg")]
        var mGemv: [Int: MTLComputePipelineState] = [:]
        var mGemvGU: [Int: MTLComputePipelineState] = [:]
        var mWorkGU: [Int: MTLComputePipelineState] = [:]
        var mWork: [Int: MTLComputePipelineState] = [:]
        for (m, sfx) in moeModes {
            mGemv[m]   = try mk("k_moe_exl3_gemv_\(sfx)")
            mGemvGU[m] = try mk("k_moe_exl3_gemv_gu_\(sfx)")
            mWorkGU[m] = try mk("k_moe_exl3_work_gu_\(sfx)")
            mWork[m]   = try mk("k_moe_exl3_work_\(sfx)")
        }
        psoMoEGemvMap    = mGemv
        psoMoEGemvGUMap  = mGemvGU
        psoMoEGroupBatch = try mk("k_moe_group_batch")
        psoMoEDedup20    = try mk("k_moe_exl3_dedup_20")
        psoMoEDedup25    = try mk("k_moe_exl3_dedup_25")
        psoMoECsrBin     = try mk("k_moe_csr_bin")
        psoMoEWorkGUMap  = mWorkGU
        psoMoEWorkMap    = mWork
        psoMoEGemvGen    = try mk("k_moe_exl3_gemv")
        psoSwiGLUPair    = try mk("k_swiglu_pair")
        psoMoEReduce     = try mk("k_moe_reduce_shared")
        psoGDNConv       = try mk("k_gdn_conv_silu")
        psoGDNPrep       = try mk("k_gdn_prep_qk_gb")
        psoGDNRec        = try mk("k_gdn_recurrence")
        psoGDNNormSig    = try mk("k_gdn_norm_gate_sigmoid")
        psoCopyGDNConvIn = try mk("k_copy_gdn_conv_in")
        psoFullPrep      = try mk("k_full_prep_qkv")
        psoFullSDPA      = try mk("k_full_sdpa_splitk")
        psoQSAIdxPrep    = try mk("k_qsa_idx_prep")
        psoQSAIdxScore   = try mk("k_qsa_idx_score")
        psoQSAIdxTopk    = try mk("k_qsa_idx_topk512")
        psoQSASDPASparse = try mk("k_qsa_sdpa_sparse")
        psoRMSNormHalf   = try mk("k_rmsnorm_half")
        psoMTPCombine    = try mk("k_mtp_combine_streams")
        psoArgmaxPart    = try mk("k_argmax_vocab_part")
        psoArgmaxRed     = try mk("k_argmax_vocab_reduce")

        var lRefs: [Qwen4LayerRefs] = []
        var linCnt = 0, qsaCnt = 0
        for l in 0..<cfg.num_hidden_layers {
            let dp = "layers.\(l)"
            let isLin = ((l + 1) % cfg.full_attention_interval) != 0
            let pleRef: PLERefs? = (l == cfg.ple_layer_id) ? PLERefs(
                keyProj: cache.ref("\(dp).ple.key_proj"),
                valueProj: cache.ref("\(dp).ple.value_proj"),
                normKey: cache.ref("\(dp).ple.norm_key"),
                normQuery: cache.ref("\(dp).ple.norm_query"),
                normConv: cache.ref("\(dp).ple.norm_conv"),
                conv1d: cache.ref("\(dp).ple.conv1d")
            ) : nil
            if isLin {
                lRefs.append(Qwen4LayerRefs(
                    idx: l, isLinear: true, linIdx: linCnt, qsaIdx: -1,
                    attnHC: cache.hc("\(dp).attn_hc", hasInject: true),
                    mlpHC:  cache.hc("\(dp).mlp_hc",  hasInject: true),
                    ple: pleRef,
                    gdnQKV: cache.exl3("\(dp).gdn.in_proj_qkv"),
                    gdnZ:   cache.exl3("\(dp).gdn.in_proj_z"),
                    gdnAB:  cache.ref("\(dp).gdn.in_proj_ab"),
                    gdnOut: cache.exl3("\(dp).gdn.out_proj"),
                    gdnConv: cache.ref("\(dp).gdn.conv1d"),
                    gdnALog: cache.ref("\(dp).gdn.A_log"),
                    gdnDtBias: cache.ref("\(dp).gdn.dt_bias"),
                    gdnNorm: cache.ref("\(dp).gdn.norm"),
                    qsa: nil,
                    moe: cache.moe("\(dp).mlp")
                ))
                linCnt += 1
            } else {
                lRefs.append(Qwen4LayerRefs(
                    idx: l, isLinear: false, linIdx: -1, qsaIdx: qsaCnt,
                    attnHC: cache.hc("\(dp).attn_hc", hasInject: true),
                    mlpHC:  cache.hc("\(dp).mlp_hc",  hasInject: true),
                    ple: pleRef,
                    gdnQKV: nil, gdnZ: nil, gdnAB: nil, gdnOut: nil, gdnConv: nil, gdnALog: nil, gdnDtBias: nil, gdnNorm: nil,
                    qsa: cache.qsa("\(dp).qsa"),
                    moe: cache.moe("\(dp).mlp")
                ))
                qsaCnt += 1
            }
        }
        layers = lRefs
        finalHC = cache.hc("model.hc_mixer", hasInject: false)
        lmHead = cache.exl3("lm_head")

        if cfg.has_mtp && cache.refs["mtp.fc_hidden.t"] != nil {
            mtp = Qwen4MTPRefs(
                preFcNormEmb: cache.ref("mtp.pre_fc_norm_embedding"),
                preFcNormHid: cache.ref("mtp.pre_fc_norm_hidden"),
                fcEmb:   cache.exl3("mtp.fc_embedding"),
                fcHid:   cache.exl3("mtp.fc_hidden"),
                hcMixer: cache.hc("mtp.hc_mixer", hasInject: false),
                attnHC:  cache.hc("mtp.layers.0.attn_hc", hasInject: true),
                mlpHC:   cache.hc("mtp.layers.0.mlp_hc",  hasInject: true),
                qsa:     cache.qsa("mtp.layers.0.qsa"),
                moe:     cache.moe("mtp.layers.0.mlp")
            )
        } else {
            mtp = nil
        }

        func alloc(_ bytes: Int) -> MTLBuffer {
            dev.makeBuffer(length: max(256, (bytes + 255) & ~255), options: .storageModeShared)!
        }
        let maxB = Self.MAX_B
        let maxM = Self.MAX_M
        let maxK = max(H, valDim, nQ * hd)
        let maxN = max(convDim, nQ * hd * 2, valDim)
        let maxGroups = max(512, (allocCtxCap + 3) / 4)

        bufEmbHalf  = alloc(maxB * H * 2)
        bufH        = alloc(maxB * hcH * 4)
        bufHNorm    = alloc(maxB * hcH * 2)
        bufHCMid    = alloc(maxB * hcLR * 2)
        bufHCMixW   = alloc(maxB * hcH * 2)
        bufMixed    = alloc(maxB * H * 2)
        bufInjW     = alloc(maxB * hc * 4)
        bufBlockOut = alloc(maxB * H * 4)
        bufXh       = alloc(maxB * maxK * 2)
        bufXh4      = alloc(maxK * 4 * 2)
        bufYraw     = alloc(maxB * maxN * 4)

        bufPLEEmb       = alloc(maxB * cfg.ple_embed_dim * 2)
        bufPLEKey       = alloc(maxB * hcH * 4)
        bufPLEVal       = alloc(maxB * H * 4)
        bufPLEGV        = alloc(maxB * hcH * 4)
        bufPLEGVNorm    = alloc(maxB * hcH * 4)
        bufPLEConvState = alloc(9 * hcH * 4)

        bufInAll       = alloc(maxB * inStride * 4)
        bufConvOut     = alloc(maxB * convDim * 4)
        bufG           = alloc(maxB * Hv * 4)
        bufBeta        = alloc(maxB * Hv * 4)
        bufGDNY        = alloc(maxB * valDim * 4)
        bufAttnOutHalf = alloc(maxB * max(valDim, nQ * hd) * 2)

        let convStateBytes = 3 * convDim * 4
        let gdnStateBytes = Hv * 128 * 128 * 4
        gdnConvStates = (0..<linCnt).map { _ in alloc(convStateBytes) }
        gdnStates     = (0..<linCnt).map { _ in alloc(gdnStateBytes) }

        bufQKV  = alloc(maxB * qkvStride * 4)
        bufQ    = alloc(maxB * nQ * hd * 4)
        bufGate = alloc(maxB * nQ * hd * 4)
        let kvBytes = kvIsQ4 ? 144 : 272
        let kvLayerBytes = allocCtxCap * nKV * kvBytes
        kCaches = (0..<qsaCnt).map { _ in alloc(kvLayerBytes) }
        vCaches = (0..<qsaCnt).map { _ in alloc(kvLayerBytes) }

        bufIdxQK     = alloc(maxB * 640 * 4)
        bufIdxQ      = alloc(maxB * 4 * 128 * 4)
        bufIdxScores = alloc(maxB * maxGroups * 4)
        bufTopGroups = alloc(maxB * 512 * 4)
        let idxKBytes = maxGroups * 128 * 2
        let idxTailBytes = 4 * 128 * 4
        idxKCaches = (0..<qsaCnt).map { _ in alloc(idxKBytes) }
        idxKTails  = (0..<qsaCnt).map { _ in alloc(idxTailBytes) }

        bufRouterLogits = alloc(maxB * numExp * 4)
        bufTopkIds      = alloc(maxB * topK * 4)
        bufTopkW        = alloc(maxB * topK * 4)
        bufSharedGate   = alloc(maxB * 4)
        bufSharedG      = alloc(maxB * sharedInter * 4)
        bufSharedU      = alloc(maxB * sharedInter * 4)
        bufSharedAct    = alloc(maxB * sharedInter * 2)
        bufSharedDown   = alloc(maxB * H * 4)
        bufMoeXh        = alloc(maxB * topK * H * 2)
        bufMoeXhU       = alloc(maxB * topK * H * 2)
        bufMoeG         = alloc(maxB * topK * moeInter * 4)
        bufMoeU         = alloc(maxB * topK * moeInter * 4)
        bufMoeAct       = alloc(maxB * topK * moeInter * 2)
        bufMoeDown      = alloc(maxB * topK * H * 4)
        bufUExpId       = alloc(32 * 4)
        bufUCnt         = alloc(32 * 4)
        bufUSlots       = alloc(32 * 16)
        bufUTotal       = alloc(16)
        bufCsrSlots     = alloc(maxB * topK * 4)
        bufWorkExp      = alloc(512 * 4)
        bufWorkOff      = alloc(512 * 4)
        bufWorkCnt      = alloc(512 * 4)
        bufTotalWork    = alloc(16)

        bufLogits = alloc(maxM * V * 4)
        bufPartV  = alloc(maxM * 256 * 4)
        bufPartI  = alloc(maxM * 256 * 4)
        bufArgmax = alloc(maxM * 4)

        bufTrunkH     = alloc(maxB * hcH * 4)
        bufMtpH       = alloc(maxB * hcH * 4)
        bufMtpEmbHalf = alloc(maxB * H * 2)
        bufMtpEmbNorm = alloc(maxB * H * 2)
        bufMtpFcHid   = alloc(maxB * hc * H * 4)
        bufMtpFcEmb   = alloc(maxB * H * 4)
        if mtp != nil {
            mtpKCache    = alloc(kvLayerBytes)
            mtpVCache    = alloc(kvLayerBytes)
            mtpIdxKCache = alloc(idxKBytes)
            mtpIdxKTail  = alloc(idxTailBytes)
        } else {
            mtpKCache = nil; mtpVCache = nil; mtpIdxKCache = nil; mtpIdxKTail = nil
        }

        mtpPleGVNorm = alloc(maxM * hcH * 4)
        let mConvBytes = maxM * convDim * 4
        let mGBBytes = maxM * Hv * 4
        let mIdxBytes = maxM * 640 * 4
        mtpConvIn  = (0..<linCnt).map { _ in alloc(mConvBytes) }
        mtpConvOut = (0..<linCnt).map { _ in alloc(mConvBytes) }
        mtpG       = (0..<linCnt).map { _ in alloc(mGBBytes) }
        mtpBeta    = (0..<linCnt).map { _ in alloc(mGBBytes) }
        mtpIdxQK   = (0..<qsaCnt).map { _ in alloc(mIdxBytes) }
        seenCount  = [UInt16](repeating: 0, count: V)

        reset()
        let kvTotalMiB = Double(qsaCnt * 2 * kvLayerBytes) / (1024.0 * 1024.0)
        let idxMiB = Double(qsaCnt * idxKBytes) / (1024.0 * 1024.0)
        let gdnMiB = Double(linCnt * gdnStateBytes) / (1024.0 * 1024.0)
        fputs(String(format: "[qwen4-vm] Loaded %dL (%d GDN + %d QSA, MTP=%@), cache=%.2f GiB, KV(%@,%d/%d)=%.1f MiB, Idx=%.1f MiB, GDN=%.1f MiB\n",
                     cfg.num_hidden_layers, linCnt, qsaCnt, mtp != nil ? "yes" : "no",
                     Double(cache.size) / 1073741824.0,
                     kvIsQ4 ? "Q4_0" : "Q8_0", allocCtxCap, ctxCap, kvTotalMiB, idxMiB, gdnMiB), stderr)
    }

    // Grow QSA KV + Block-4 Indexer buffers on demand up to ctxCap (supports 512K with only ~200 MiB at boot!)
    func ensureCapacity(_ neededTokens: Int) {
        guard neededTokens > allocCtxCap && allocCtxCap < ctxCap else { return }
        let aligned = ((neededTokens + 4095) / 4096) * 4096
        let newCap = min(ctxCap, max(aligned, allocCtxCap * 2))
        let kvBytes = kvIsQ4 ? 144 : 272
        let newKvLayerBytes = newCap * nKV * kvBytes
        let copyKvBytes = pos * nKV * kvBytes
        let newMaxGroups = max(512, (newCap + 3) / 4)
        let newIdxKBytes = newMaxGroups * 128 * 2
        let copyIdxKBytes = (pos / 4) * 128 * 2

        func alloc(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(256, (bytes + 255) & ~255), options: .storageModeShared)!
        }

        for qi in 0..<kCaches.count {
            let nk = alloc(newKvLayerBytes)
            let nv = alloc(newKvLayerBytes)
            let ni = alloc(newIdxKBytes)
            if copyKvBytes > 0 {
                memcpy(nk.contents(), kCaches[qi].contents(), copyKvBytes)
                memcpy(nv.contents(), vCaches[qi].contents(), copyKvBytes)
            }
            if copyIdxKBytes > 0 {
                memcpy(ni.contents(), idxKCaches[qi].contents(), copyIdxKBytes)
            }
            kCaches[qi] = nk
            vCaches[qi] = nv
            idxKCaches[qi] = ni
        }
        bufIdxScores = alloc(Self.MAX_B * newMaxGroups * 4)

        if let mk = mtpKCache, let mv = mtpVCache, let mi = mtpIdxKCache {
            let nmk = alloc(newKvLayerBytes)
            let nmv = alloc(newKvLayerBytes)
            let nmi = alloc(newIdxKBytes)
            let copyMtpKv = mtpPos * nKV * kvBytes
            let copyMtpIdx = (mtpPos / 4) * 128 * 2
            if copyMtpKv > 0 {
                memcpy(nmk.contents(), mk.contents(), copyMtpKv)
                memcpy(nmv.contents(), mv.contents(), copyMtpKv)
            }
            if copyMtpIdx > 0 {
                memcpy(nmi.contents(), mi.contents(), copyMtpIdx)
            }
            mtpKCache = nmk
            mtpVCache = nmv
            mtpIdxKCache = nmi
        }
        let kvMiB = Double(kCaches.count * 2 * newKvLayerBytes) / (1024.0 * 1024.0)
        let idxMiB = Double(idxKCaches.count * newIdxKBytes) / (1024.0 * 1024.0)
        fputs(String(format: "[qwen4-vm] Grew KV cache %d -> %d/%d tokens (KV=%.1f MiB, Idx=%.1f MiB)\n",
                     allocCtxCap, newCap, ctxCap, kvMiB, idxMiB), stderr)
        allocCtxCap = newCap
    }

    func reset() {
        pos = 0; mtpPos = 0; lastPrefillChunkLen = 1
        pleHistory = [Int64(cfg.eos_token_id), Int64(cfg.eos_token_id)]
        for i in 0..<seenCount.count { seenCount[i] = 0 }
        memset(bufPLEConvState.contents(), 0, bufPLEConvState.length)
        for b in gdnConvStates { memset(b.contents(), 0, b.length) }
        for b in gdnStates { memset(b.contents(), 0, b.length) }
        for b in idxKTails { memset(b.contents(), 0, b.length) }
        if let t = mtpIdxKTail { memset(t.contents(), 0, t.length) }
    }

    func captureSnapshot(tokens: [Int]) -> Qwen4StateSnapshot {
        precondition(tokens.count == pos, "snapshot token count \(tokens.count) != pos \(pos)")
        return Qwen4StateSnapshot(
            tokens: tokens,
            pos: pos,
            pleHistory: pleHistory,
            pleConvState: Data(bytes: bufPLEConvState.contents(), count: bufPLEConvState.length),
            gdnConvStates: gdnConvStates.map { Data(bytes: $0.contents(), count: $0.length) },
            gdnStates: gdnStates.map { Data(bytes: $0.contents(), count: $0.length) },
            idxKTails: idxKTails.map { Data(bytes: $0.contents(), count: $0.length) }
        )
    }

    func restoreSnapshot(_ snap: Qwen4StateSnapshot) {
        pos = snap.pos
        mtpPos = 0
        lastPrefillChunkLen = 1
        pleHistory = snap.pleHistory
        for i in 0..<seenCount.count { seenCount[i] = 0 }
        snap.pleConvState.withUnsafeBytes { if let p = $0.baseAddress { memcpy(bufPLEConvState.contents(), p, snap.pleConvState.count) } }
        for i in 0..<gdnConvStates.count {
            snap.gdnConvStates[i].withUnsafeBytes { if let p = $0.baseAddress { memcpy(gdnConvStates[i].contents(), p, snap.gdnConvStates[i].count) } }
        }
        for i in 0..<gdnStates.count {
            snap.gdnStates[i].withUnsafeBytes { if let p = $0.baseAddress { memcpy(gdnStates[i].contents(), p, snap.gdnStates[i].count) } }
        }
        for i in 0..<idxKTails.count {
            snap.idxKTails[i].withUnsafeBytes { if let p = $0.baseAddress { memcpy(idxKTails[i].contents(), p, snap.idxKTails[i].count) } }
        }
        if let t = mtpIdxKTail { memset(t.contents(), 0, t.length) }
    }

    // Weight-shared FP16 dense GEMV/WS4 -> float
    func encF16GemvF32(_ enc: MTLComputeCommandEncoder, w: TensorRef, x: MTLBuffer, xOff: Int = 0,
                       y: MTLBuffer, N: Int, K: Int, B: Int,
                       outStride: Int? = nil, outColOff: Int = 0, scale: Float = 1.0, act: UInt32 = 0) {
        let strideVal = outStride ?? N
        var uN = UInt32(N), uK = UInt32(K), uS = UInt32(strideVal), uC = UInt32(outColOff)
        var fSc = scale, uAct = act
        if B == 1 {
            enc.setComputePipelineState(psoF16GemvF32)
            bind(enc, w, 0)
            enc.setBuffer(x, offset: xOff, index: 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&uN, length: 4, index: 3)
            enc.setBytes(&uK, length: 4, index: 4)
            enc.setBytes(&uS, length: 4, index: 5)
            enc.setBytes(&uC, length: 4, index: 6)
            enc.setBytes(&fSc, length: 4, index: 7)
            enc.setBytes(&uAct, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            var uB = UInt32(B)
            enc.setComputePipelineState(psoF16Ws4F32)
            bind(enc, w, 0)
            enc.setBuffer(x, offset: xOff, index: 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&uB, length: 4, index: 3)
            enc.setBytes(&uN, length: 4, index: 4)
            enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&uS, length: 4, index: 6)
            enc.setBytes(&uC, length: 4, index: 7)
            enc.setBytes(&fSc, length: 4, index: 8)
            enc.setBytes(&uAct, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: (B + 3) / 4, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    // Weight-shared FP16 dense GEMV/WS4 -> half
    func encF16GemvF16(_ enc: MTLComputeCommandEncoder, w: TensorRef, x: MTLBuffer,
                       y: MTLBuffer, N: Int, K: Int, B: Int, scale: Float = 1.0, act: UInt32 = 0) {
        var uN = UInt32(N), uK = UInt32(K), fSc = scale, uAct = act
        if B == 1 {
            enc.setComputePipelineState(psoF16GemvF16)
            bind(enc, w, 0)
            enc.setBuffer(x, offset: 0, index: 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&uN, length: 4, index: 3)
            enc.setBytes(&uK, length: 4, index: 4)
            enc.setBytes(&fSc, length: 4, index: 5)
            enc.setBytes(&uAct, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            var uB = UInt32(B)
            enc.setComputePipelineState(psoF16Ws4F16)
            bind(enc, w, 0)
            enc.setBuffer(x, offset: 0, index: 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&uB, length: 4, index: 3)
            enc.setBytes(&uN, length: 4, index: 4)
            enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&fSc, length: 4, index: 6)
            enc.setBytes(&uAct, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: (B + 3) / 4, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    // Transparent Q8_0 / FP16 dense linear helpers
    func encDenseF32(_ enc: MTLComputeCommandEncoder, d: DenseRef, x: MTLBuffer, xOff: Int = 0,
                     y: MTLBuffer, N: Int, K: Int, B: Int,
                     outStride: Int? = nil, outColOff: Int = 0, scale: Float = 1.0, act: UInt32 = 0) {
        if !d.isQ8 {
            encF16GemvF32(enc, w: d.w, x: x, xOff: xOff, y: y, N: N, K: K, B: B,
                          outStride: outStride, outColOff: outColOff, scale: scale, act: act)
            return
        }
        let strideVal = outStride ?? N
        var uN = UInt32(N), uK = UInt32(K), uS = UInt32(strideVal), uC = UInt32(outColOff)
        var fSc = scale, uAct = act
        if B == 1 {
            enc.setComputePipelineState(psoQ8GemvF32)
            bind(enc, d.w, 0); bind(enc, d.s!, 1)
            enc.setBuffer(x, offset: xOff, index: 2); enc.setBuffer(y, offset: 0, index: 3)
            enc.setBytes(&uN, length: 4, index: 4); enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&uS, length: 4, index: 6); enc.setBytes(&uC, length: 4, index: 7)
            enc.setBytes(&fSc, length: 4, index: 8); enc.setBytes(&uAct, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if B > 4 && (K & 31) == 0 {
            var uB = UInt32(B)
            enc.setComputePipelineState(psoQ8Mma64F32)
            bind(enc, d.w, 0); bind(enc, d.s!, 1)
            enc.setBuffer(x, offset: xOff, index: 2); enc.setBuffer(y, offset: 0, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5); enc.setBytes(&uK, length: 4, index: 6)
            enc.setBytes(&uS, length: 4, index: 7); enc.setBytes(&uC, length: 4, index: 8)
            enc.setBytes(&fSc, length: 4, index: 9); enc.setBytes(&uAct, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: (B + 63) / 64, height: (N + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(psoQ8Ws4F32)
            bind(enc, d.w, 0); bind(enc, d.s!, 1)
            for b0 in Swift.stride(from: 0, to: B, by: 4) {
                var uCnt = UInt32(min(4, B - b0))
                enc.setBuffer(x, offset: xOff + b0 * K * 2, index: 2)
                enc.setBuffer(y, offset: b0 * strideVal * 4, index: 3)
                enc.setBytes(&uCnt, length: 4, index: 4)
                enc.setBytes(&uN, length: 4, index: 5); enc.setBytes(&uK, length: 4, index: 6)
                enc.setBytes(&uS, length: 4, index: 7); enc.setBytes(&uC, length: 4, index: 8)
                enc.setBytes(&fSc, length: 4, index: 9); enc.setBytes(&uAct, length: 4, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
    }

    func encDenseF16(_ enc: MTLComputeCommandEncoder, d: DenseRef, x: MTLBuffer,
                     y: MTLBuffer, N: Int, K: Int, B: Int, scale: Float = 1.0, act: UInt32 = 0) {
        if !d.isQ8 {
            encF16GemvF16(enc, w: d.w, x: x, y: y, N: N, K: K, B: B, scale: scale, act: act)
            return
        }
        var uN = UInt32(N), uK = UInt32(K), fSc = scale, uAct = act
        if B == 1 {
            enc.setComputePipelineState(psoQ8GemvF16)
            bind(enc, d.w, 0); bind(enc, d.s!, 1)
            enc.setBuffer(x, offset: 0, index: 2); enc.setBuffer(y, offset: 0, index: 3)
            enc.setBytes(&uN, length: 4, index: 4); enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&fSc, length: 4, index: 6); enc.setBytes(&uAct, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if B > 4 && (K & 31) == 0 {
            var uB = UInt32(B)
            if N <= 512 {
                enc.setComputePipelineState(psoQ8Mma32F16)
                bind(enc, d.w, 0); bind(enc, d.s!, 1)
                enc.setBuffer(x, offset: 0, index: 2); enc.setBuffer(y, offset: 0, index: 3)
                enc.setBytes(&uB, length: 4, index: 4)
                enc.setBytes(&uN, length: 4, index: 5); enc.setBytes(&uK, length: 4, index: 6)
                enc.setBytes(&fSc, length: 4, index: 7); enc.setBytes(&uAct, length: 4, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: (B + 31) / 32, height: (N + 31) / 32, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(psoQ8Mma64F16)
                bind(enc, d.w, 0); bind(enc, d.s!, 1)
                enc.setBuffer(x, offset: 0, index: 2); enc.setBuffer(y, offset: 0, index: 3)
                enc.setBytes(&uB, length: 4, index: 4)
                enc.setBytes(&uN, length: 4, index: 5); enc.setBytes(&uK, length: 4, index: 6)
                enc.setBytes(&fSc, length: 4, index: 7); enc.setBytes(&uAct, length: 4, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: (B + 63) / 64, height: (N + 63) / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        } else {
            enc.setComputePipelineState(psoQ8Ws4F16)
            bind(enc, d.w, 0); bind(enc, d.s!, 1)
            for b0 in Swift.stride(from: 0, to: B, by: 4) {
                var uCnt = UInt32(min(4, B - b0))
                enc.setBuffer(x, offset: b0 * K * 2, index: 2)
                enc.setBuffer(y, offset: b0 * N * 2, index: 3)
                enc.setBytes(&uCnt, length: 4, index: 4)
                enc.setBytes(&uN, length: 4, index: 5); enc.setBytes(&uK, length: 4, index: 6)
                enc.setBytes(&fSc, length: 4, index: 7); enc.setBytes(&uAct, length: 4, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
    }

    // EXL3 linear projection with optional nLimit (for 64K MTP draft shortlist!)
    func encEXL3(_ enc: MTLComputeCommandEncoder, _ lin: EXL3Ref, x: MTLBuffer, xOff: Int = 0,
                 y: MTLBuffer, yOff: Int = 0, B: Int, outStride: Int? = nil, outColOff: Int = 0,
                 addRes: Bool = false, nLimit: Int? = nil) {
        let N = nLimit ?? lin.rows
        let K = lin.K
        let stride = outStride ?? N
        var uN = UInt32(N), uK = UInt32(K), uB = UInt32(B)
        var uStride = UInt32(stride), uColOff = UInt32(outColOff), uAdd = UInt32(addRes ? 1 : 0)

        if B == 1 {
            enc.setComputePipelineState(psoHadPre)
            enc.setBuffer(x, offset: xOff, index: 0)
            bind(enc, lin.suh, 1)
            enc.setBuffer(bufXh, offset: 0, index: 2)
            enc.setBytes(&uK, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: K / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            let nBlocks = N / 128
            let kTiles  = K / 16
            var splitK  = 1
            if nBlocks <= 16 && kTiles >= 32 {
                if nBlocks <= 4      { splitK = min(8, kTiles / 8) }
                else if nBlocks <= 8 { splitK = min(4, kTiles / 8) }
                else                 { splitK = min(2, kTiles / 8) }
                if splitK < 2 { splitK = 1 }
            }
            if splitK > 1 {
                var uSplitK = UInt32(splitK)
                enc.setComputePipelineState(psoEXL3GemvSplitK[lin.mode]!)
                bind(enc, lin.t, 0)
                enc.setBuffer(bufXh, offset: 0, index: 1)
                enc.setBuffer(bufYraw, offset: 0, index: 2)
                enc.setBytes(&uN, length: 4, index: 3)
                enc.setBytes(&uK, length: 4, index: 4)
                enc.setBytes(&uSplitK, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: nBlocks, height: splitK, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                enc.setComputePipelineState(psoHadPostSplitK)
                enc.setBuffer(bufYraw, offset: 0, index: 0)
                bind(enc, lin.svh, 1)
                enc.setBuffer(y, offset: yOff, index: 2)
                enc.setBytes(&uN, length: 4, index: 3)
                enc.setBytes(&uSplitK, length: 4, index: 4)
                enc.setBytes(&uColOff, length: 4, index: 5)
                enc.setBytes(&uAdd, length: 4, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: nBlocks, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(psoEXL3Gemv[lin.mode]!)
                bind(enc, lin.t, 0)
                bind(enc, lin.svh, 1)
                enc.setBuffer(bufXh, offset: 0, index: 2)
                enc.setBuffer(y, offset: yOff, index: 3)
                enc.setBytes(&uN, length: 4, index: 4)
                enc.setBytes(&uK, length: 4, index: 5)
                enc.setBytes(&uColOff, length: 4, index: 6)
                enc.setBytes(&uAdd, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: nBlocks, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        } else if B <= 4 {
            enc.setComputePipelineState(psoHadPre4)
            enc.setBuffer(x, offset: xOff, index: 0)
            bind(enc, lin.suh, 1)
            enc.setBuffer(bufXh4, offset: 0, index: 2)
            enc.setBytes(&uB, length: 4, index: 3)
            enc.setBytes(&uK, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: K / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(psoEXL3Ws4[lin.mode]!)
            bind(enc, lin.t, 0)
            bind(enc, lin.svh, 1)
            enc.setBuffer(bufXh4, offset: 0, index: 2)
            enc.setBuffer(y, offset: yOff, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5)
            enc.setBytes(&uK, length: 4, index: 6)
            enc.setBytes(&uStride, length: 4, index: 7)
            enc.setBytes(&uColOff, length: 4, index: 8)
            enc.setBytes(&uAdd, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: N / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(psoHadPre)
            enc.setBuffer(x, offset: xOff, index: 0)
            bind(enc, lin.suh, 1)
            enc.setBuffer(bufXh, offset: 0, index: 2)
            enc.setBytes(&uK, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: K / 128, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            var uMode = UInt32(lin.mode)
            enc.setComputePipelineState(psoEXL3Mma64)
            bind(enc, lin.t, 0)
            enc.setBuffer(bufXh, offset: 0, index: 1)
            enc.setBuffer(bufYraw, offset: 0, index: 2)
            enc.setBytes(&uB, length: 4, index: 3)
            enc.setBytes(&uN, length: 4, index: 4)
            enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&uMode, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (B + 63) / 64, height: N / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(psoHadPost)
            enc.setBuffer(bufYraw, offset: 0, index: 0)
            bind(enc, lin.svh, 1)
            enc.setBuffer(y, offset: yOff, index: 2)
            enc.setBytes(&uN, length: 4, index: 3)
            enc.setBytes(&uStride, length: 4, index: 4)
            enc.setBytes(&uColOff, length: 4, index: 5)
            enc.setBytes(&uAdd, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: N / 128, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
    }

    func encHCPre(_ enc: MTLComputeCommandEncoder, _ hcRef: HCRefs, hBuf: MTLBuffer, B: Int) {
        var uH = UInt32(H), uHC = UInt32(hc), eps = Float(cfg.rms_norm_eps)
        enc.setComputePipelineState(psoHCNorm)
        enc.setBuffer(hBuf, offset: 0, index: 0)
        bind(enc, hcRef.norm, 1)
        enc.setBuffer(bufHNorm, offset: 0, index: 2)
        enc.setBytes(&uH, length: 4, index: 3)
        enc.setBytes(&uHC, length: 4, index: 4)
        enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: hc, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let invHC = 1.0 / Float(hc)
        encDenseF16(enc, d: hcRef.down, x: bufHNorm, y: bufHCMid, N: hcLR, K: hcH, B: B, scale: invHC, act: 1)
        if hcRef.up.isQ8 && B <= 4 {
            var uK = UInt32(hcLR)
            enc.setComputePipelineState(psoHCUpMeanQ8)
            bind(enc, hcRef.up.w, 0); bind(enc, hcRef.up.s!, 1)
            var uCnt = UInt32(B)
            enc.setBuffer(bufHCMid, offset: 0, index: 2)
            enc.setBuffer(bufHNorm, offset: 0, index: 3)
            enc.setBuffer(bufMixed, offset: 0, index: 4)
            enc.setBytes(&uCnt, length: 4, index: 5)
            enc.setBytes(&uH, length: 4, index: 6)
            enc.setBytes(&uK, length: 4, index: 7)
            enc.setBytes(&uHC, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: (H + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            encDenseF16(enc, d: hcRef.up, x: bufHCMid, y: bufHCMixW, N: hcH, K: hcLR, B: B, scale: 1.0, act: 2)
            enc.setComputePipelineState(psoHCMean)
            enc.setBuffer(bufHNorm, offset: 0, index: 0)
            enc.setBuffer(bufHCMixW, offset: 0, index: 1)
            enc.setBuffer(bufMixed, offset: 0, index: 2)
            enc.setBytes(&uH, length: 4, index: 3)
            enc.setBytes(&uHC, length: 4, index: 4)
            enc.dispatchThreads(MTLSize(width: H, height: B, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        if let inj = hcRef.inject {
            encF16GemvF32(enc, w: inj, x: bufHNorm, y: bufInjW, N: hc, K: hcH, B: B, scale: invHC, act: 3)
        }
    }

    func encHCInject(_ enc: MTLComputeCommandEncoder, hBuf: MTLBuffer, B: Int) {
        var uH = UInt32(H), uHC = UInt32(hc)
        enc.setComputePipelineState(psoHCInject)
        enc.setBuffer(hBuf, offset: 0, index: 0)
        enc.setBuffer(bufBlockOut, offset: 0, index: 1)
        enc.setBuffer(bufInjW, offset: 0, index: 2)
        enc.setBytes(&uH, length: 4, index: 3)
        enc.setBytes(&uHC, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: H, height: hc, depth: B),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encQSA(_ enc: MTLComputeCommandEncoder, qsa: QSARefs,
                kCache: MTLBuffer, vCache: MTLBuffer,
                idxKCache: MTLBuffer, idxKTail: MTLBuffer,
                saveIdxQKDst: MTLBuffer?,
                pos0: Int, B: Int, commitIdxTail: Bool) {
        encEXL3(enc, qsa.q, x: bufMixed, y: bufQKV, B: B, outStride: qkvStride, outColOff: 0)
        encEXL3(enc, qsa.k, x: bufMixed, y: bufQKV, B: B, outStride: qkvStride, outColOff: nQ * hd * 2)
        encEXL3(enc, qsa.v, x: bufMixed, y: bufQKV, B: B, outStride: qkvStride, outColOff: nQ * hd * 2 + nKV * hd)

        var uPos0 = UInt32(pos0), uB = UInt32(B), uNQ = UInt32(nQ), uNKV = UInt32(nKV)
        var uQkvStride = UInt32(qkvStride), fTheta = Float(cfg.rope_theta), uKvQ4 = UInt32(kvIsQ4 ? 1 : 0)
        var eps = Float(cfg.rms_norm_eps)

        enc.setComputePipelineState(psoFullPrep)
        enc.setBuffer(bufQKV, offset: 0, index: 0)
        enc.setBuffer(bufQ, offset: 0, index: 1)
        enc.setBuffer(bufGate, offset: 0, index: 2)
        bind(enc, qsa.qNorm, 3)
        bind(enc, qsa.kNorm, 4)
        enc.setBuffer(kCache, offset: 0, index: 5)
        enc.setBuffer(vCache, offset: 0, index: 6)
        enc.setBytes(&uPos0, length: 4, index: 7)
        enc.setBytes(&uNQ, length: 4, index: 8)
        enc.setBytes(&uNKV, length: 4, index: 9)
        enc.setBytes(&uQkvStride, length: 4, index: 10)
        enc.setBytes(&fTheta, length: 4, index: 11)
        enc.setBytes(&uKvQ4, length: 4, index: 12)
        enc.setBytes(&eps, length: 4, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: nQ + 2 * nKV, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // Always update QSA Block-4 Indexer compressed K cache when ctxCap > token_budget or forceSparse
        let needIndexer = (ctxCap > cfg.index_token_budget) || forceSparse
        let useSparse = (pos0 + B > cfg.index_token_budget) || forceSparse
        if needIndexer {
            let idxDst = saveIdxQKDst ?? bufIdxQK
            encEXL3(enc, qsa.idxQK, x: bufMixed, y: idxDst, B: B)

            var uCommitTail: UInt32 = commitIdxTail ? 1 : 0
            enc.setComputePipelineState(psoQSAIdxPrep)
            enc.setBuffer(idxDst, offset: 0, index: 0)
            enc.setBuffer(bufIdxQ, offset: 0, index: 1)
            bind(enc, qsa.idxQNorm, 2)
            bind(enc, qsa.idxKNorm, 3)
            enc.setBuffer(idxKTail, offset: 0, index: 4)
            enc.setBuffer(idxKCache, offset: 0, index: 5)
            enc.setBytes(&uPos0, length: 4, index: 6)
            enc.setBytes(&uB, length: 4, index: 7)
            enc.setBytes(&fTheta, length: 4, index: 8)
            enc.setBytes(&eps, length: 4, index: 9)
            enc.setBytes(&uCommitTail, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: 5, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }

        if useSparse {
            let maxG = max(1, (pos0 + B) / 4)
            var uMaxG = UInt32(maxG)
            enc.setComputePipelineState(psoQSAIdxScore)
            enc.setBuffer(bufIdxQ, offset: 0, index: 0)
            enc.setBuffer(idxKCache, offset: 0, index: 1)
            enc.setBuffer(bufIdxScores, offset: 0, index: 2)
            enc.setBytes(&uPos0, length: 4, index: 3)
            enc.setBytes(&uMaxG, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (maxG + 3) / 4, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(psoQSAIdxTopk)
            enc.setBuffer(bufIdxScores, offset: 0, index: 0)
            enc.setBuffer(bufTopGroups, offset: 0, index: 1)
            enc.setBytes(&uPos0, length: 4, index: 2)
            enc.setBytes(&uMaxG, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(psoQSASDPASparse)
            enc.setBuffer(bufQ, offset: 0, index: 0)
            enc.setBuffer(bufGate, offset: 0, index: 1)
            enc.setBuffer(kCache, offset: 0, index: 2)
            enc.setBuffer(vCache, offset: 0, index: 3)
            enc.setBuffer(bufTopGroups, offset: 0, index: 4)
            enc.setBuffer(bufAttnOutHalf, offset: 0, index: 5)
            enc.setBytes(&uPos0, length: 4, index: 6)
            enc.setBytes(&uNQ, length: 4, index: 7)
            enc.setBytes(&uNKV, length: 4, index: 8)
            enc.setBytes(&uKvQ4, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: nQ, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(psoFullSDPA)
            enc.setBuffer(bufQ, offset: 0, index: 0)
            enc.setBuffer(bufGate, offset: 0, index: 1)
            enc.setBuffer(kCache, offset: 0, index: 2)
            enc.setBuffer(vCache, offset: 0, index: 3)
            enc.setBuffer(bufAttnOutHalf, offset: 0, index: 4)
            enc.setBytes(&uPos0, length: 4, index: 5)
            enc.setBytes(&uNQ, length: 4, index: 6)
            enc.setBytes(&uNKV, length: 4, index: 7)
            enc.setBytes(&uKvQ4, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: nQ, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        encEXL3(enc, qsa.o, x: bufAttnOutHalf, y: bufBlockOut, B: B)
    }

    @inline(__always)
    func moeGemvPSO(_ uniformMode: Int) -> MTLComputePipelineState {
        return psoMoEGemvMap[uniformMode] ?? psoMoEGemvGen
    }

    func encMoE(_ enc: MTLComputeCommandEncoder, moe: MoERefs, B: Int) {
        var uH = UInt32(H), uTopK = UInt32(topK), uNumExp = UInt32(numExp)
        encDenseF32(enc, d: moe.gate, x: bufMixed, y: bufRouterLogits, N: numExp, K: H, B: B)
        enc.setComputePipelineState(psoMoERouter)
        enc.setBuffer(bufRouterLogits, offset: 0, index: 0)
        enc.setBuffer(bufTopkIds, offset: 0, index: 1)
        enc.setBuffer(bufTopkW, offset: 0, index: 2)
        enc.setBytes(&uTopK, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Shared expert
        encF16GemvF32(enc, w: moe.sharedGate, x: bufMixed, y: bufSharedGate, N: 1, K: H, B: B, scale: 1.0, act: 2)
        encEXL3(enc, moe.sharedG, x: bufMixed, y: bufSharedG, B: B)
        encEXL3(enc, moe.sharedU, x: bufMixed, y: bufSharedU, B: B)
        var uShCnt = UInt32(B * sharedInter)
        enc.setComputePipelineState(psoSwiGLUPair)
        enc.setBuffer(bufSharedG, offset: 0, index: 0)
        enc.setBuffer(bufSharedU, offset: 0, index: 1)
        enc.setBuffer(bufSharedAct, offset: 0, index: 2)
        enc.setBytes(&uShCnt, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: B * sharedInter, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encEXL3(enc, moe.sharedD, x: bufSharedAct, y: bufSharedDown, B: B)

        // Routed Experts:
        //  - B == 1: fused Gate+Up (2x GPU occupancy!) + specialized Down
        //  - B >= 2: expert-dedup WS4 in 4-token chunks (reads each unique expert weight ONCE!)
        var uK_H = UInt32(H), uN_I = UInt32(moeInter), uPer0: UInt32 = 0, uPer1: UInt32 = 1
        var uP0: UInt32 = 0, uP1: UInt32 = 1, uP2: UInt32 = 2
        let canFastGU = (moe.expGateMode == moe.expUpMode) && (psoMoEGemvGUMap[moe.expGateMode] != nil)
        let canDedup = (psoMoEWorkMap[moe.expGateMode] != nil) && (psoMoEWorkMap[moe.expUpMode] != nil) && (psoMoEWorkMap[moe.expDownMode] != nil)

        if B == 1 && canFastGU {
            enc.setComputePipelineState(psoMoEHadPreGU)
            enc.setBuffer(bufMixed, offset: 0, index: 0)
            bind(enc, moe.expGateSuh, 1); bind(enc, moe.expUpSuh, 2)
            enc.setBuffer(bufTopkIds, offset: 0, index: 3)
            enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeXhU, offset: 0, index: 5)
            enc.setBytes(&uK_H, length: 4, index: 6); enc.setBytes(&uTopK, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: 2 * topK, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            enc.setComputePipelineState(psoMoEGemvGUMap[moe.expGateMode]!)
            bind(enc, moe.expGateT, 0); bind(enc, moe.expGateSvh, 1)
            bind(enc, moe.expUpT, 2);   bind(enc, moe.expUpSvh, 3)
            bind(enc, moe.expMeta, 4);  enc.setBuffer(bufTopkIds, offset: 0, index: 5)
            enc.setBuffer(bufMoeXh, offset: 0, index: 6); enc.setBuffer(bufMoeXhU, offset: 0, index: 7)
            enc.setBuffer(bufMoeG, offset: 0, index: 8);  enc.setBuffer(bufMoeU, offset: 0, index: 9)
            enc.setBytes(&uN_I, length: 4, index: 10); enc.setBytes(&uK_H, length: 4, index: 11)
            enc.setBytes(&uTopK, length: 4, index: 12); enc.setBytes(&uNumExp, length: 4, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: 2 * topK, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var uMoeActCnt = UInt32(topK * moeInter)
            enc.setComputePipelineState(psoSwiGLUPair)
            enc.setBuffer(bufMoeG, offset: 0, index: 0); enc.setBuffer(bufMoeU, offset: 0, index: 1); enc.setBuffer(bufMoeAct, offset: 0, index: 2)
            enc.setBytes(&uMoeActCnt, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: topK * moeInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(psoMoEHadPre)
            enc.setBuffer(bufMoeAct, offset: 0, index: 0); bind(enc, moe.expDownSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
            enc.setBytes(&uN_I, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer1, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(moeGemvPSO(moe.expDownMode))
            bind(enc, moe.expDownT, 0); bind(enc, moe.expDownSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeDown, offset: 0, index: 5)
            enc.setBytes(&uK_H, length: 4, index: 6); enc.setBytes(&uN_I, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP2, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else if B >= 2 && canDedup {
            // GPU CSR Expert-Grouped MoE across ALL B tokens at once (B=2..128):
            //  - Reads each unique expert weight ONCE across up to 8 tokens per work item
            //  - Fuses Gate + Up (2x occupancy on B=3 MTP verify!)
            //  - Specialized cnt==1 fast path (zero inner branches on B=3 MTP verify!)
            var uB = UInt32(B)
            let nSlots = B * topK
            let maxWork = min(512, min(nSlots, numExp + nSlots / 16))

            enc.setComputePipelineState(psoMoECsrBin)
            enc.setBuffer(bufTopkIds, offset: 0, index: 0)
            enc.setBuffer(bufCsrSlots, offset: 0, index: 1)
            enc.setBuffer(bufWorkExp, offset: 0, index: 2)
            enc.setBuffer(bufWorkOff, offset: 0, index: 3)
            enc.setBuffer(bufWorkCnt, offset: 0, index: 4)
            enc.setBuffer(bufTotalWork, offset: 0, index: 5)
            enc.setBytes(&uB, length: 4, index: 6)
            enc.setBytes(&uTopK, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            if canFastGU {
                enc.setComputePipelineState(psoMoEHadPreGU)
                enc.setBuffer(bufMixed, offset: 0, index: 0)
                bind(enc, moe.expGateSuh, 1); bind(enc, moe.expUpSuh, 2)
                enc.setBuffer(bufTopkIds, offset: 0, index: 3)
                enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeXhU, offset: 0, index: 5)
                enc.setBytes(&uK_H, length: 4, index: 6); enc.setBytes(&uTopK, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: H / 128, height: 2 * topK, depth: B),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                enc.setComputePipelineState(psoMoEWorkGUMap[moe.expGateMode]!)
                bind(enc, moe.expGateT, 0); bind(enc, moe.expGateSvh, 1)
                bind(enc, moe.expUpT, 2);   bind(enc, moe.expUpSvh, 3)
                bind(enc, moe.expMeta, 4)
                enc.setBuffer(bufCsrSlots, offset: 0, index: 5)
                enc.setBuffer(bufWorkExp, offset: 0, index: 6)
                enc.setBuffer(bufWorkOff, offset: 0, index: 7)
                enc.setBuffer(bufWorkCnt, offset: 0, index: 8)
                enc.setBuffer(bufTotalWork, offset: 0, index: 9)
                enc.setBuffer(bufMoeXh, offset: 0, index: 10); enc.setBuffer(bufMoeXhU, offset: 0, index: 11)
                enc.setBuffer(bufMoeG, offset: 0, index: 12);  enc.setBuffer(bufMoeU, offset: 0, index: 13)
                enc.setBytes(&uN_I, length: 4, index: 14); enc.setBytes(&uK_H, length: 4, index: 15); enc.setBytes(&uNumExp, length: 4, index: 16)
                enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: 2 * maxWork, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                let psoWorkG = psoMoEWorkMap[moe.expGateMode]!
                let psoWorkU = psoMoEWorkMap[moe.expUpMode]!
                enc.setComputePipelineState(psoMoEHadPre)
                enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expGateSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
                enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                enc.setComputePipelineState(psoWorkG)
                bind(enc, moe.expGateT, 0); bind(enc, moe.expGateSvh, 1); bind(enc, moe.expMeta, 2)
                enc.setBuffer(bufCsrSlots, offset: 0, index: 3); enc.setBuffer(bufWorkExp, offset: 0, index: 4); enc.setBuffer(bufWorkOff, offset: 0, index: 5); enc.setBuffer(bufWorkCnt, offset: 0, index: 6); enc.setBuffer(bufTotalWork, offset: 0, index: 7)
                enc.setBuffer(bufMoeXh, offset: 0, index: 8); enc.setBuffer(bufMoeG, offset: 0, index: 9)
                enc.setBytes(&uN_I, length: 4, index: 10); enc.setBytes(&uK_H, length: 4, index: 11); enc.setBytes(&uNumExp, length: 4, index: 12); enc.setBytes(&uP0, length: 4, index: 13)
                enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: maxWork, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                enc.setComputePipelineState(psoMoEHadPre)
                enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expUpSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
                enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                enc.setComputePipelineState(psoWorkU)
                bind(enc, moe.expUpT, 0); bind(enc, moe.expUpSvh, 1); bind(enc, moe.expMeta, 2)
                enc.setBuffer(bufCsrSlots, offset: 0, index: 3); enc.setBuffer(bufWorkExp, offset: 0, index: 4); enc.setBuffer(bufWorkOff, offset: 0, index: 5); enc.setBuffer(bufWorkCnt, offset: 0, index: 6); enc.setBuffer(bufTotalWork, offset: 0, index: 7)
                enc.setBuffer(bufMoeXh, offset: 0, index: 8); enc.setBuffer(bufMoeU, offset: 0, index: 9)
                enc.setBytes(&uN_I, length: 4, index: 10); enc.setBytes(&uK_H, length: 4, index: 11); enc.setBytes(&uNumExp, length: 4, index: 12); enc.setBytes(&uP1, length: 4, index: 13)
                enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: maxWork, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // SwiGLU over all B * topK slots
            var uActC = UInt32(nSlots * moeInter)
            enc.setComputePipelineState(psoSwiGLUPair)
            enc.setBuffer(bufMoeG, offset: 0, index: 0); enc.setBuffer(bufMoeU, offset: 0, index: 1); enc.setBuffer(bufMoeAct, offset: 0, index: 2)
            enc.setBytes(&uActC, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: nSlots * moeInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Down (CSR expert-grouped!)
            let psoWorkD = psoMoEWorkMap[moe.expDownMode]!
            enc.setComputePipelineState(psoMoEHadPre)
            enc.setBuffer(bufMoeAct, offset: 0, index: 0); bind(enc, moe.expDownSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
            enc.setBytes(&uN_I, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer1, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(psoWorkD)
            bind(enc, moe.expDownT, 0); bind(enc, moe.expDownSvh, 1); bind(enc, moe.expMeta, 2)
            enc.setBuffer(bufCsrSlots, offset: 0, index: 3); enc.setBuffer(bufWorkExp, offset: 0, index: 4); enc.setBuffer(bufWorkOff, offset: 0, index: 5); enc.setBuffer(bufWorkCnt, offset: 0, index: 6); enc.setBuffer(bufTotalWork, offset: 0, index: 7)
            enc.setBuffer(bufMoeXh, offset: 0, index: 8); enc.setBuffer(bufMoeDown, offset: 0, index: 9)
            enc.setBytes(&uK_H, length: 4, index: 10); enc.setBytes(&uN_I, length: 4, index: 11); enc.setBytes(&uNumExp, length: 4, index: 12); enc.setBytes(&uP2, length: 4, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: maxWork, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            // Generic fallback
            enc.setComputePipelineState(psoMoEHadPre)
            enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expGateSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
            enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(moeGemvPSO(moe.expGateMode))
            bind(enc, moe.expGateT, 0); bind(enc, moe.expGateSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeG, offset: 0, index: 5)
            enc.setBytes(&uN_I, length: 4, index: 6); enc.setBytes(&uK_H, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP0, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(psoMoEHadPre)
            enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expUpSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
            enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(moeGemvPSO(moe.expUpMode))
            bind(enc, moe.expUpT, 0); bind(enc, moe.expUpSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeU, offset: 0, index: 5)
            enc.setBytes(&uN_I, length: 4, index: 6); enc.setBytes(&uK_H, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP1, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            var uMoeActCnt = UInt32(B * topK * moeInter)
            enc.setComputePipelineState(psoSwiGLUPair)
            enc.setBuffer(bufMoeG, offset: 0, index: 0); enc.setBuffer(bufMoeU, offset: 0, index: 1); enc.setBuffer(bufMoeAct, offset: 0, index: 2)
            enc.setBytes(&uMoeActCnt, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: B * topK * moeInter, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(psoMoEHadPre)
            enc.setBuffer(bufMoeAct, offset: 0, index: 0); bind(enc, moe.expDownSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
            enc.setBytes(&uN_I, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer1, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: moeInter / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.setComputePipelineState(moeGemvPSO(moe.expDownMode))
            bind(enc, moe.expDownT, 0); bind(enc, moe.expDownSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeDown, offset: 0, index: 5)
            enc.setBytes(&uK_H, length: 4, index: 6); enc.setBytes(&uN_I, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP2, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: H / 128, height: topK, depth: B), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.setComputePipelineState(psoMoEReduce)
        enc.setBuffer(bufMoeDown, offset: 0, index: 0); enc.setBuffer(bufTopkW, offset: 0, index: 1)
        enc.setBuffer(bufSharedDown, offset: 0, index: 2); enc.setBuffer(bufSharedGate, offset: 0, index: 3)
        enc.setBuffer(bufBlockOut, offset: 0, index: 4)
        enc.setBytes(&uH, length: 4, index: 5); enc.setBytes(&uTopK, length: 4, index: 6)
        enc.dispatchThreads(MTLSize(width: H, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encArgmax(_ enc: MTLComputeCommandEncoder, B: Int, vLimit: Int? = nil) {
        var uV = UInt32(vLimit ?? V)
        enc.setComputePipelineState(psoArgmaxPart)
        enc.setBuffer(bufLogits, offset: 0, index: 0)
        enc.setBuffer(bufPartV, offset: 0, index: 1)
        enc.setBuffer(bufPartI, offset: 0, index: 2)
        enc.setBytes(&uV, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 256, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoArgmaxRed)
        enc.setBuffer(bufPartV, offset: 0, index: 0)
        enc.setBuffer(bufPartI, offset: 0, index: 1)
        enc.setBuffer(bufArgmax, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    // Main forward pass:
    // logitsMode: 0 = none (prefill chunk), 1 = last token only, 2 = all B tokens (MTP verify, B <= 4)
    func forward(tokens: [Int], commitState: Bool = true, saveMtpCommit: Bool = false,
                 logitsMode: Int = 1, saveTrunkH: Bool = false) -> [Int] {
        let B = tokens.count
        precondition(B >= 1 && B <= Self.MAX_B)
        ensureCapacity(pos + B + 64)

        let t0 = CFAbsoluteTimeGetCurrent()
        let embDst = bufEmbHalf.contents().bindMemory(to: UInt16.self, capacity: B * H)
        let pleDst = bufPLEEmb.contents().bindMemory(to: UInt16.self, capacity: B * cfg.ple_embed_dim)
        codecs.decodeEmbeddings(tokens: tokens, H: H, dst: embDst)
        if pendingImageCursor < pendingImageTokens.count {
            let imgPadId = 248056
            pendingImageTokens.withUnsafeBufferPointer { src in
                for i in 0..<B where tokens[i] == imgPadId {
                    if pendingImageCursor + H <= pendingImageTokens.count {
                        memcpy(embDst.advanced(by: i * H), src.baseAddress!.advanced(by: pendingImageCursor), H * 2)
                        pendingImageCursor += H
                    }
                }
            }
        }
        let t1 = CFAbsoluteTimeGetCurrent()
        codecs.lookupPLE(historyPrefix: pleHistory, tokens: tokens, eosId: Int64(cfg.eos_token_id), dst: pleDst)
        let t2 = CFAbsoluteTimeGetCurrent()

        if commitState {
            if B >= 2 { pleHistory[0] = Int64(tokens[B - 2]); pleHistory[1] = Int64(tokens[B - 1]) }
            else { pleHistory[0] = pleHistory[1]; pleHistory[1] = Int64(tokens[0]) }
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!

        var uB = UInt32(B), uH = UInt32(H), uHC = UInt32(hc), uHCH = UInt32(hcH)
        var eps = Float(cfg.rms_norm_eps)
        enc.setComputePipelineState(psoHCExpand)
        enc.setBuffer(bufEmbHalf, offset: 0, index: 0)
        enc.setBuffer(bufH, offset: 0, index: 1)
        enc.setBytes(&uB, length: 4, index: 2)
        enc.setBytes(&uH, length: 4, index: 3)
        enc.setBytes(&uHC, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: H, height: hc, depth: B),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        for layer in layers {
            if let ple = layer.ple {
                encF16GemvF32(enc, w: ple.keyProj,   x: bufPLEEmb, y: bufPLEKey, N: hcH, K: cfg.ple_embed_dim, B: B)
                encF16GemvF32(enc, w: ple.valueProj, x: bufPLEEmb, y: bufPLEVal, N: H,   K: cfg.ple_embed_dim, B: B)

                let gvNormDst = saveMtpCommit ? mtpPleGVNorm : bufPLEGVNorm
                enc.setComputePipelineState(psoPLEGateNorm)
                enc.setBuffer(bufH, offset: 0, index: 0)
                enc.setBuffer(bufPLEKey, offset: 0, index: 1)
                enc.setBuffer(bufPLEVal, offset: 0, index: 2)
                bind(enc, ple.normKey, 3); bind(enc, ple.normQuery, 4); bind(enc, ple.normConv, 5)
                enc.setBuffer(bufPLEGV, offset: 0, index: 6)
                enc.setBuffer(gvNormDst, offset: 0, index: 7)
                enc.setBytes(&uH, length: 4, index: 8); enc.setBytes(&uHC, length: 4, index: 9); enc.setBytes(&eps, length: 4, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: hc, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                var uCommit: UInt32 = commitState ? 1 : 0
                enc.setComputePipelineState(psoPLEConvAdd)
                enc.setBuffer(bufH, offset: 0, index: 0)
                enc.setBuffer(bufPLEGV, offset: 0, index: 1)
                enc.setBuffer(gvNormDst, offset: 0, index: 2)
                enc.setBuffer(bufPLEConvState, offset: 0, index: 3)
                bind(enc, ple.conv1d, 4)
                enc.setBytes(&uB, length: 4, index: 5); enc.setBytes(&uHCH, length: 4, index: 6); enc.setBytes(&uCommit, length: 4, index: 7)
                enc.dispatchThreads(MTLSize(width: hcH, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            encHCPre(enc, layer.attnHC, hBuf: bufH, B: B)

            if layer.isLinear {
                let li = layer.linIdx
                encEXL3(enc, layer.gdnQKV!, x: bufMixed, y: bufInAll, B: B, outStride: inStride, outColOff: 0)
                encEXL3(enc, layer.gdnZ!,   x: bufMixed, y: bufInAll, B: B, outStride: inStride, outColOff: convDim)
                encF16GemvF32(enc, w: layer.gdnAB!, x: bufMixed, y: bufInAll, N: 2 * Hv, K: H, B: B,
                              outStride: inStride, outColOff: convDim + valDim)

                var uConvDim = UInt32(convDim), uInStride = UInt32(inStride)
                if saveMtpCommit {
                    enc.setComputePipelineState(psoCopyGDNConvIn)
                    enc.setBuffer(bufInAll, offset: 0, index: 0)
                    enc.setBuffer(mtpConvIn[li], offset: 0, index: 1)
                    enc.setBytes(&uConvDim, length: 4, index: 2); enc.setBytes(&uInStride, length: 4, index: 3)
                    enc.dispatchThreads(MTLSize(width: convDim, height: B, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }

                let convOutDst = saveMtpCommit ? mtpConvOut[li] : bufConvOut
                let gDst       = saveMtpCommit ? mtpG[li]       : bufG
                let betaDst    = saveMtpCommit ? mtpBeta[li]    : bufBeta

                var uCommit: UInt32 = commitState ? 1 : 0
                enc.setComputePipelineState(psoGDNConv)
                enc.setBuffer(bufInAll, offset: 0, index: 0)
                enc.setBuffer(gdnConvStates[li], offset: 0, index: 1)
                bind(enc, layer.gdnConv!, 2)
                enc.setBuffer(convOutDst, offset: 0, index: 3)
                enc.setBytes(&uB, length: 4, index: 4); enc.setBytes(&uConvDim, length: 4, index: 5)
                enc.setBytes(&uInStride, length: 4, index: 6); enc.setBytes(&uCommit, length: 4, index: 7)
                enc.dispatchThreads(MTLSize(width: convDim, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                var uHk = UInt32(Hk), uHv = UInt32(Hv), uAbOff = UInt32(convDim + valDim)
                enc.setComputePipelineState(psoGDNPrep)
                enc.setBuffer(convOutDst, offset: 0, index: 0)
                enc.setBuffer(bufInAll, offset: 0, index: 1)
                bind(enc, layer.gdnALog!, 2); bind(enc, layer.gdnDtBias!, 3)
                enc.setBuffer(gDst, offset: 0, index: 4); enc.setBuffer(betaDst, offset: 0, index: 5)
                enc.setBytes(&uHk, length: 4, index: 6); enc.setBytes(&uHv, length: 4, index: 7)
                enc.setBytes(&uConvDim, length: 4, index: 8); enc.setBytes(&uInStride, length: 4, index: 9); enc.setBytes(&uAbOff, length: 4, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: 2 * Hk + 1, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                var uCommitCount: UInt32 = commitState ? UInt32(B) : 0
                enc.setComputePipelineState(psoGDNRec)
                enc.setBuffer(convOutDst, offset: 0, index: 0)
                enc.setBuffer(gDst, offset: 0, index: 1); enc.setBuffer(betaDst, offset: 0, index: 2)
                enc.setBuffer(gdnStates[li], offset: 0, index: 3); enc.setBuffer(bufGDNY, offset: 0, index: 4)
                enc.setBytes(&uB, length: 4, index: 5); enc.setBytes(&uHk, length: 4, index: 6)
                enc.setBytes(&uHv, length: 4, index: 7); enc.setBytes(&uConvDim, length: 4, index: 8); enc.setBytes(&uCommitCount, length: 4, index: 9)
                enc.dispatchThreadgroups(MTLSize(width: 32, height: Hv, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                enc.setComputePipelineState(psoGDNNormSig)
                enc.setBuffer(bufGDNY, offset: 0, index: 0)
                enc.setBuffer(bufInAll, offset: 0, index: 1)
                bind(enc, layer.gdnNorm!, 2)
                enc.setBuffer(bufAttnOutHalf, offset: 0, index: 3)
                enc.setBytes(&uHv, length: 4, index: 4); enc.setBytes(&uConvDim, length: 4, index: 5)
                enc.setBytes(&uInStride, length: 4, index: 6); enc.setBytes(&eps, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: Hv, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

                encEXL3(enc, layer.gdnOut!, x: bufAttnOutHalf, y: bufBlockOut, B: B)
            } else {
                let qi = layer.qsaIdx
                encQSA(enc, qsa: layer.qsa!, kCache: kCaches[qi], vCache: vCaches[qi],
                       idxKCache: idxKCaches[qi], idxKTail: idxKTails[qi],
                       saveIdxQKDst: saveMtpCommit ? mtpIdxQK[qi] : nil,
                       pos0: pos, B: B, commitIdxTail: commitState)
            }

            encHCInject(enc, hBuf: bufH, B: B)
            encHCPre(enc, layer.mlpHC, hBuf: bufH, B: B)
            encMoE(enc, moe: layer.moe, B: B)
            encHCInject(enc, hBuf: bufH, B: B)
        }

        // Save pre-collapse 4-stream trunk hidden states for MTP if needed
        if saveTrunkH {
            enc.endEncoding()
            let blit = cmd.makeBlitCommandEncoder()!
            blit.copy(from: bufH, sourceOffset: 0, to: bufTrunkH, destinationOffset: 0, size: B * hcH * 4)
            blit.endEncoding()
            let enc2 = cmd.makeComputeCommandEncoder()!
            if logitsMode == 1 {
                encHCPre(enc2, finalHC, hBuf: bufH, B: B)
                encEXL3(enc2, lmHead, x: bufMixed, xOff: (B - 1) * H * 2, y: bufLogits, B: 1)
                encArgmax(enc2, B: 1)
            } else if logitsMode == 2 {
                encHCPre(enc2, finalHC, hBuf: bufH, B: B)
                encEXL3(enc2, lmHead, x: bufMixed, y: bufLogits, B: B)
                encArgmax(enc2, B: B)
            }
            enc2.endEncoding()
        } else {
            if logitsMode == 1 {
                encHCPre(enc, finalHC, hBuf: bufH, B: B)
                encEXL3(enc, lmHead, x: bufMixed, xOff: (B - 1) * H * 2, y: bufLogits, B: 1)
                encArgmax(enc, B: 1)
            } else if logitsMode == 2 {
                encHCPre(enc, finalHC, hBuf: bufH, B: B)
                encEXL3(enc, lmHead, x: bufMixed, y: bufLogits, B: B)
                encArgmax(enc, B: B)
            }
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        let t3 = CFAbsoluteTimeGetCurrent()
        if B == 1 && commitState {
            sumEmbMs += (t1 - t0) * 1000.0
            sumPleMs += (t2 - t1) * 1000.0
            sumGpuMs += (t3 - t2) * 1000.0
            decSteps += 1
        }
        if commitState { pos += B }

        if logitsMode == 0 { return [] }
        let nOut = (logitsMode == 2) ? B : 1
        let ap = bufArgmax.contents().bindMemory(to: UInt32.self, capacity: nOut)
        return (0..<nOut).map { Int(ap[$0]) }
    }

    // Native 1-layer QSA+MoE MTP step (supports B=1 draft step OR B>=1 prompt seeding!)
    func mtpForward(tokens: [Int], hiddenSrc: MTLBuffer, hiddenOffBytes: Int, computeLogits: Bool) -> Int {
        guard let m = mtp, let mkc = mtpKCache, let mvc = mtpVCache,
              let mik = mtpIdxKCache, let mit = mtpIdxKTail else { return 0 }
        let B = tokens.count
        ensureCapacity(mtpPos + B + 64)
        let embDst = bufMtpEmbHalf.contents().bindMemory(to: UInt16.self, capacity: B * H)
        codecs.decodeEmbeddings(tokens: tokens, H: H, dst: embDst)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        var uH = UInt32(H), uHC = UInt32(hc), eps = Float(cfg.rms_norm_eps)

        // 1. Grouped RMSNorm on hiddenSrc[B, hc, H] -> bufHNorm[B * hc, H]
        enc.setComputePipelineState(psoHCNorm)
        enc.setBuffer(hiddenSrc, offset: hiddenOffBytes, index: 0)
        bind(enc, m.preFcNormHid, 1)
        enc.setBuffer(bufHNorm, offset: 0, index: 2)
        enc.setBytes(&uH, length: 4, index: 3); enc.setBytes(&uHC, length: 4, index: 4); enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: hc, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2. RMSNorm on emb[B, H] -> bufMtpEmbNorm[B, H]
        enc.setComputePipelineState(psoRMSNormHalf)
        enc.setBuffer(bufMtpEmbHalf, offset: 0, index: 0)
        bind(enc, m.preFcNormEmb, 1)
        enc.setBuffer(bufMtpEmbNorm, offset: 0, index: 2)
        enc.setBytes(&uH, length: 4, index: 3); enc.setBytes(&eps, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 3. fc_hidden (4*B rows!) + fc_embedding (B rows!)
        encEXL3(enc, m.fcHid, x: bufHNorm, y: bufMtpFcHid, B: B * hc)
        encEXL3(enc, m.fcEmb, x: bufMtpEmbNorm, y: bufMtpFcEmb, B: B)

        // 4. Combine into bufMtpH[B, hc, H]
        var uAvg: UInt32 = mtpAvgTap ? 1 : 0
        enc.setComputePipelineState(psoMTPCombine)
        enc.setBuffer(bufMtpFcHid, offset: 0, index: 0)
        enc.setBuffer(bufMtpFcEmb, offset: 0, index: 1)
        enc.setBuffer(bufMtpH, offset: 0, index: 2)
        enc.setBytes(&uH, length: 4, index: 3); enc.setBytes(&uHC, length: 4, index: 4); enc.setBytes(&uAvg, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: H, height: hc, depth: B),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 5. MTP Decoder Layer 0 (QSA + MoE + Hyper-Connections)
        encHCPre(enc, m.attnHC, hBuf: bufMtpH, B: B)
        encQSA(enc, qsa: m.qsa, kCache: mkc, vCache: mvc, idxKCache: mik, idxKTail: mit,
               saveIdxQKDst: nil, pos0: mtpPos, B: B, commitIdxTail: true)
        encHCInject(enc, hBuf: bufMtpH, B: B)
        encHCPre(enc, m.mlpHC, hBuf: bufMtpH, B: B)
        encMoE(enc, moe: m.moe, B: B)
        encHCInject(enc, hBuf: bufMtpH, B: B)

        // 6. Collapse + lossless 64K draft shortlist lm_head
        let draftV = min(V, 65536)
        if computeLogits {
            encHCPre(enc, m.hcMixer, hBuf: bufMtpH, B: B)
            encEXL3(enc, lmHead, x: bufMixed, xOff: (B - 1) * H * 2, y: bufLogits, B: 1, nLimit: draftV)
            encArgmax(enc, B: 1, vLimit: draftV)
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        mtpPos += B
        if !computeLogits { return 0 }
        return Int(bufArgmax.contents().bindMemory(to: UInt32.self, capacity: 1)[0])
    }

    // Zero-matmul (~2.5 ms) commit of `count` accepted tokens to PLE conv, 30 GDN layers, and 10 QSA indexers!
    func commitMtpState(verifyTokens: [Int], count: Int) {
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        var uCount = UInt32(count), uHCH = UInt32(hcH), uConvDim = UInt32(convDim)
        var uHk = UInt32(Hk), uHv = UInt32(Hv), uCommit1: UInt32 = 1
        var uPos0 = UInt32(pos), fTheta = Float(cfg.rope_theta), eps = Float(cfg.rms_norm_eps)

        // 1. Commit Layer-1 PLE dilated conv state
        enc.setComputePipelineState(psoPLEConvCommit)
        enc.setBuffer(mtpPleGVNorm, offset: 0, index: 0)
        enc.setBuffer(bufPLEConvState, offset: 0, index: 1)
        enc.setBytes(&uCount, length: 4, index: 2)
        enc.setBytes(&uHCH, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: hcH, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2. Commit 30 GDN conv + recurrence states
        for layer in layers where layer.isLinear {
            let li = layer.linIdx
            enc.setComputePipelineState(psoGDNConv)
            enc.setBuffer(mtpConvIn[li], offset: 0, index: 0)
            enc.setBuffer(gdnConvStates[li], offset: 0, index: 1)
            bind(enc, layer.gdnConv!, 2)
            enc.setBuffer(bufConvOut, offset: 0, index: 3)
            enc.setBytes(&uCount, length: 4, index: 4); enc.setBytes(&uConvDim, length: 4, index: 5)
            enc.setBytes(&uConvDim, length: 4, index: 6); enc.setBytes(&uCommit1, length: 4, index: 7)
            enc.dispatchThreads(MTLSize(width: convDim, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(psoGDNRec)
            enc.setBuffer(mtpConvOut[li], offset: 0, index: 0)
            enc.setBuffer(mtpG[li], offset: 0, index: 1)
            enc.setBuffer(mtpBeta[li], offset: 0, index: 2)
            enc.setBuffer(gdnStates[li], offset: 0, index: 3)
            enc.setBuffer(bufGDNY, offset: 0, index: 4)
            enc.setBytes(&uCount, length: 4, index: 5); enc.setBytes(&uHk, length: 4, index: 6)
            enc.setBytes(&uHv, length: 4, index: 7); enc.setBytes(&uConvDim, length: 4, index: 8); enc.setBytes(&uCount, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: 32, height: Hv, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        // 3. Commit 10 QSA indexer tails (if indexer active)
        if ctxCap > cfg.index_token_budget || forceSparse {
            for layer in layers where !layer.isLinear {
                let qi = layer.qsaIdx
                enc.setComputePipelineState(psoQSAIdxPrep)
                enc.setBuffer(mtpIdxQK[qi], offset: 0, index: 0)
                enc.setBuffer(bufIdxQ, offset: 0, index: 1)
                bind(enc, layer.qsa!.idxQNorm, 2); bind(enc, layer.qsa!.idxKNorm, 3)
                enc.setBuffer(idxKTails[qi], offset: 0, index: 4)
                enc.setBuffer(idxKCaches[qi], offset: 0, index: 5)
                enc.setBytes(&uPos0, length: 4, index: 6); enc.setBytes(&uCount, length: 4, index: 7)
                enc.setBytes(&fTheta, length: 4, index: 8); enc.setBytes(&eps, length: 4, index: 9); enc.setBytes(&uCommit1, length: 4, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: 5, height: count, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        // Advance persistent PLE history & pos by `count`
        if count >= 2 {
            pleHistory[0] = Int64(verifyTokens[count - 2])
            pleHistory[1] = Int64(verifyTokens[count - 1])
        } else if count == 1 {
            pleHistory[0] = pleHistory[1]
            pleHistory[1] = Int64(verifyTokens[0])
        }
        pos += count
    }

    // Top-k / top-p / temperature / presence-penalty distribution from bufLogits[batchIdx]
    func computeTopDist(batchIdx: Int = 0, vocabCount: Int? = nil, params: SampleParams) -> [(tok: Int, prob: Float)] {
        let vc = vocabCount ?? V
        let lp = bufLogits.contents().bindMemory(to: Float.self, capacity: Self.MAX_M * V) + batchIdx * V
        let invT = 1.0 / max(params.temperature, 1e-5)
        let k = max(1, min(params.topK > 0 ? params.topK : 64, 128))
        var topV = [Float](repeating: -1e30, count: k)
        var topI = [Int](repeating: 0, count: k)
        var minV: Float = -1e30, minIdx = 0
        let pp = params.presencePenalty
        if pp > 1e-6 {
            seenCount.withUnsafeBufferPointer { sp in
                for i in 0..<vc {
                    let v = lp[i] - (sp[i] > 0 ? pp : 0.0)
                    if v > minV {
                        topV[minIdx] = v; topI[minIdx] = i
                        var mv = topV[0], mi = 0
                        for j in 1..<k { if topV[j] < mv { mv = topV[j]; mi = j } }
                        minV = mv; minIdx = mi
                    }
                }
            }
        } else {
            for i in 0..<vc {
                let v = lp[i]
                if v > minV {
                    topV[minIdx] = v; topI[minIdx] = i
                    var mv = topV[0], mi = 0
                    for j in 1..<k { if topV[j] < mv { mv = topV[j]; mi = j } }
                    minV = mv; minIdx = mi
                }
            }
        }
        let pairs = (0..<k).map { (topV[$0], topI[$0]) }.sorted { $0.0 > $1.0 }
        let maxL = pairs[0].0
        var probs = [Float](repeating: 0, count: k)
        var sumP: Float = 0
        for i in 0..<k {
            let p = expf((pairs[i].0 - maxL) * invT)
            probs[i] = p; sumP += p
        }
        if sumP <= 0 { return [(pairs[0].1, 1.0)] }
        var cum: Float = 0, cut = k
        let thresh = params.topP * sumP
        for i in 0..<k { cum += probs[i]; if cum >= thresh { cut = i + 1; break } }
        let invCum = 1.0 / max(cum, 1e-12)
        var out: [(tok: Int, prob: Float)] = []
        out.reserveCapacity(cut)
        for i in 0..<cut { out.append((pairs[i].1, probs[i] * invCum)) }
        return out
    }

    func sampleFromDist(_ dist: [(tok: Int, prob: Float)]) -> Int {
        if dist.isEmpty { return 0 }
        let r = rng.nextFloat()
        var acc: Float = 0
        for item in dist { acc += item.prob; if acc >= r { return item.tok } }
        return dist[dist.count - 1].tok
    }

    func sampleFromLogits(batchIdx: Int = 0, params: SampleParams) -> Int {
        if params.temperature <= 1e-5 {
            let lp = bufLogits.contents().bindMemory(to: Float.self, capacity: Self.MAX_M * V) + batchIdx * V
            var bv: Float = -1e30, bi = 0
            for i in 0..<V { if lp[i] > bv { bv = lp[i]; bi = i } }
            return bi
        }
        return sampleFromDist(computeTopDist(batchIdx: batchIdx, vocabCount: V, params: params))
    }

    // Prefill arbitrary prompt length (or uncached suffix starting at startIndex) in MAX_B chunks + seed MTP KV cache
    func prefill(
        tokens: [Int],
        startIndex: Int = 0,
        useMtp: Bool,
        params: SampleParams = SampleParams(),
        checkpointAt: Int? = nil,
        onCheckpoint: ((Qwen4StateSnapshot) -> Void)? = nil
    ) -> (firstTok: Int, ms: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var idx = startIndex, firstTok = 0
        var lastChunk: [Int] = []
        let stochastic = params.temperature > 1e-5
        while idx < tokens.count {
            var end = min(idx + Self.MAX_B, tokens.count)
            if let cp = checkpointAt, cp > idx, cp < end {
                end = cp
            }
            let chunk = Array(tokens[idx..<end])
            let isLast = (end == tokens.count)
            let out = forward(tokens: chunk, commitState: true, saveMtpCommit: false,
                              logitsMode: isLast ? 1 : 0, saveTrunkH: isLast && useMtp && mtp != nil)
            if let cp = checkpointAt, end == cp, let cb = onCheckpoint {
                cb(captureSnapshot(tokens: Array(tokens[0..<end])))
            }
            if isLast {
                firstTok = stochastic ? sampleFromLogits(batchIdx: 0, params: params) : out[0]
                lastChunk = chunk
                lastPrefillChunkLen = chunk.count
            }
            idx = end
        }
        // Seed MTP 1-layer KV cache from the last chunk's trunk hidden states (chunked by MAX_B / hc = 16)!
        if useMtp && mtp != nil {
            mtpPos = 0
            if let t = mtpIdxKTail { memset(t.contents(), 0, t.length) }
            if lastChunk.count > 1 {
                let totalSeed = lastChunk.count - 1
                let stepMax = max(1, Self.MAX_B / hc)
                var sIdx = 0
                while sIdx < totalSeed {
                    let sEnd = min(sIdx + stepMax, totalSeed)
                    let seedToks = Array(lastChunk[(sIdx + 1)...sEnd])
                    _ = mtpForward(tokens: seedToks, hiddenSrc: bufTrunkH, hiddenOffBytes: sIdx * hcH * 4, computeLogits: false)
                    sIdx = sEnd
                }
            }
        }
        return (firstTok, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
    }

    // Speculative MTP decode (bit-exact greedy OR lossless Leviathan/Chen rejection sampling!)
    func generateWithMTP(firstTok: Int, maxTokens: Int, draftK: Int, params: SampleParams, eosSet: Set<Int>,
                         onTok: (Int) -> Bool) -> (gen: Int, cycles: Int, acc: Int, tot: Int) {
        let stochastic = params.temperature > 1e-5
        guard draftK > 0, mtp != nil else {
            var cur = firstTok
            var gen = 0
            while gen < maxTokens && pos + 1 < ctxCap {
                if !onTok(cur) || eosSet.contains(cur) { break }
                if cur >= 0 && cur < V { seenCount[cur] &+= 1 }
                gen += 1
                if gen >= maxTokens { break }
                let g = forward(tokens: [cur], commitState: true, saveMtpCommit: false, logitsMode: 1, saveTrunkH: false)
                cur = stochastic ? sampleFromLogits(batchIdx: 0, params: params) : g[0]
            }
            return (gen, gen, 0, 0)
        }
        var curTok = firstTok
        if !onTok(curTok) { return (1, 0, 0, 0) }
        var gen = 1
        var cycles = 0, accDrafts = 0, totDrafts = 0
        let lastPrefillSlot = max(0, lastPrefillChunkLen - 1)
        if lastPrefillSlot != 0 {
            memcpy(bufTrunkH.contents(), bufTrunkH.contents().advanced(by: lastPrefillSlot * hcH * 4), hcH * 4)
        }
        var lastHidSlot = 0
        let draftV = min(V, 65536)
        var sumDraftMs = 0.0, sumVerifyMs = 0.0, sumCommitMs = 0.0

        while gen < maxTokens && pos + draftK + 1 < ctxCap {
            if eosSet.contains(curTok) { break }
            if curTok >= 0 && curTok < V { seenCount[curTok] &+= 1 }
            let k = min(draftK, min(Self.MAX_M - 1, maxTokens - gen))
            if k <= 0 { break }

            // 1. Draft k tokens with 1-layer QSA+MoE MTP
            let td0 = CFAbsoluteTimeGetCurrent()
            var drafts = [Int](repeating: 0, count: k)
            var draftDists: [[(tok: Int, prob: Float)]] = Array(repeating: [], count: k)
            let mtpSavedPos = mtpPos
            let d0Arg = mtpForward(tokens: [curTok], hiddenSrc: bufTrunkH, hiddenOffBytes: lastHidSlot * hcH * 4, computeLogits: true)
            if stochastic {
                draftDists[0] = computeTopDist(batchIdx: 0, vocabCount: draftV, params: params)
                drafts[0] = sampleFromDist(draftDists[0])
            } else {
                drafts[0] = d0Arg
            }
            for j in 1..<k {
                let prev = drafts[j - 1]
                if prev >= 0 && prev < V { seenCount[prev] &+= 1 }
                let djArg = mtpForward(tokens: [prev], hiddenSrc: bufMtpH, hiddenOffBytes: 0, computeLogits: true)
                if stochastic {
                    draftDists[j] = computeTopDist(batchIdx: 0, vocabCount: draftV, params: params)
                    drafts[j] = sampleFromDist(draftDists[j])
                } else {
                    drafts[j] = djArg
                }
            }
            for j in 1..<k {
                let prev = drafts[j - 1]
                if prev >= 0 && prev < V { seenCount[prev] &-= 1 }
            }
            sumDraftMs += (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
            totDrafts += k

            // 2. Verify [curTok, drafts[0..k-1]] in ONE parallel B=k+1 pass!
            let tv0 = CFAbsoluteTimeGetCurrent()
            var verifySeq = [curTok]
            verifySeq.append(contentsOf: drafts)
            let greedyOut = forward(tokens: verifySeq, commitState: false, saveMtpCommit: true,
                                    logitsMode: 2, saveTrunkH: true)
            sumVerifyMs += (CFAbsoluteTimeGetCurrent() - tv0) * 1000.0
            cycles += 1

            // 3. Exact verification (greedy or lossless rejection sampling)
            var accepted = 0
            var nextTok = 0
            if stochastic {
                for j in 0..<k {
                    let targetDist = computeTopDist(batchIdx: j, vocabCount: V, params: params)
                    let dTok = drafts[j]
                    let p_d = targetDist.first(where: { $0.tok == dTok })?.prob ?? 0.0
                    let q_d = draftDists[j].first(where: { $0.tok == dTok })?.prob ?? 1e-9
                    if p_d >= q_d || rng.nextFloat() * q_d < p_d {
                        accepted += 1
                        if dTok >= 0 && dTok < V { seenCount[dTok] &+= 1 }
                    } else {
                        var resid: [(tok: Int, prob: Float)] = []
                        var sumR: Float = 0
                        for item in targetDist {
                            let qv = draftDists[j].first(where: { $0.tok == item.tok })?.prob ?? 0.0
                            let diff = item.prob - qv
                            if diff > 0 { resid.append((item.tok, diff)); sumR += diff }
                        }
                        if sumR > 1e-9 {
                            let invR = 1.0 / sumR
                            for idx in 0..<resid.count { resid[idx].prob *= invR }
                            nextTok = sampleFromDist(resid)
                        } else {
                            nextTok = sampleFromDist(targetDist)
                        }
                        break
                    }
                }
                if accepted == k {
                    nextTok = sampleFromDist(computeTopDist(batchIdx: k, vocabCount: V, params: params))
                }
            } else {
                for j in 0..<k {
                    if greedyOut[j] == drafts[j] {
                        accepted += 1
                        if drafts[j] >= 0 && drafts[j] < V { seenCount[drafts[j]] &+= 1 }
                    } else {
                        nextTok = greedyOut[j]; break
                    }
                }
                if accepted == k { nextTok = greedyOut[k] }
            }
            accDrafts += accepted

            // 4. Zero-matmul commit of (accepted + 1) tokens!
            let tc0 = CFAbsoluteTimeGetCurrent()
            commitMtpState(verifyTokens: verifySeq, count: accepted + 1)
            sumCommitMs += (CFAbsoluteTimeGetCurrent() - tc0) * 1000.0

            if accepted == k {
                mtpPos = mtpSavedPos + k
                _ = mtpForward(tokens: [drafts[k - 1]], hiddenSrc: bufTrunkH, hiddenOffBytes: (k - 1) * hcH * 4, computeLogits: false)
            } else {
                mtpPos = mtpSavedPos + accepted + 1
            }
            lastHidSlot = accepted

            // 5. Emit accepted drafts + bonus/correction token
            var stopped = false
            for j in 0..<accepted {
                gen += 1
                if !onTok(drafts[j]) || eosSet.contains(drafts[j]) || gen >= maxTokens { stopped = true; break }
            }
            if stopped { break }
            curTok = nextTok
            gen += 1
            if !onTok(curTok) || eosSet.contains(curTok) { break }
        }
        if cycles > 0 {
            fputs(String(format: "\n[qwen4-mtp] cycles=%d tau=%.2f draft=%.1fms/cyc verify=%.1fms/cyc commit=%.1fms/cyc\n",
                         cycles, Double(gen - 1) / Double(cycles),
                         sumDraftMs / Double(cycles), sumVerifyMs / Double(cycles), sumCommitMs / Double(cycles)), stderr)
            fflush(stderr)
        }
        return (gen, cycles, accDrafts, totDrafts)
    }

    func profileOneDecodeStep(token: Int) {
        for _ in 0..<2 { _ = forward(tokens: [token], computeLogits: true) }
        var tHC = 0.0, tGDN = 0.0, tQSA = 0.0, tMoEShared = 0.0, tMoERouted = 0.0, tLM = 0.0
        let reps = 5
        func timeEnc(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            body(enc)
            enc.endEncoding()
            let t0 = CFAbsoluteTimeGetCurrent()
            cmd.commit()
            cmd.waitUntilCompleted()
            return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        }
        for _ in 0..<reps {
            tHC += timeEnc { enc in
                for layer in layers {
                    encHCPre(enc, layer.attnHC, hBuf: bufH, B: 1); encHCInject(enc, hBuf: bufH, B: 1)
                    encHCPre(enc, layer.mlpHC,  hBuf: bufH, B: 1); encHCInject(enc, hBuf: bufH, B: 1)
                }
                encHCPre(enc, finalHC, hBuf: bufH, B: 1)
            }
            tGDN += timeEnc { enc in
                for layer in layers where layer.isLinear {
                    encEXL3(enc, layer.gdnQKV!, x: bufMixed, y: bufInAll, B: 1, outStride: inStride, outColOff: 0)
                    encEXL3(enc, layer.gdnZ!,   x: bufMixed, y: bufInAll, B: 1, outStride: inStride, outColOff: convDim)
                    encF16GemvF32(enc, w: layer.gdnAB!, x: bufMixed, y: bufInAll, N: 2 * Hv, K: H, B: 1, outStride: inStride, outColOff: convDim + valDim)
                    encEXL3(enc, layer.gdnOut!, x: bufAttnOutHalf, y: bufBlockOut, B: 1)
                }
            }
            tQSA += timeEnc { enc in
                for layer in layers where !layer.isLinear {
                    let q = layer.qsa!
                    encEXL3(enc, q.q, x: bufMixed, y: bufQKV, B: 1, outStride: qkvStride, outColOff: 0)
                    encEXL3(enc, q.k, x: bufMixed, y: bufQKV, B: 1, outStride: qkvStride, outColOff: nQ * hd * 2)
                    encEXL3(enc, q.v, x: bufMixed, y: bufQKV, B: 1, outStride: qkvStride, outColOff: nQ * hd * 2 + nKV * hd)
                    encEXL3(enc, q.o, x: bufAttnOutHalf, y: bufBlockOut, B: 1)
                }
            }
            tMoEShared += timeEnc { enc in
                for layer in layers {
                    let moe = layer.moe
                    encDenseF32(enc, d: moe.gate, x: bufMixed, y: bufRouterLogits, N: numExp, K: H, B: 1)
                    encF16GemvF32(enc, w: moe.sharedGate, x: bufMixed, y: bufSharedGate, N: 1, K: H, B: 1, scale: 1.0, act: 2)
                    encEXL3(enc, moe.sharedG, x: bufMixed, y: bufSharedG, B: 1)
                    encEXL3(enc, moe.sharedU, x: bufMixed, y: bufSharedU, B: 1)
                    encEXL3(enc, moe.sharedD, x: bufSharedAct, y: bufSharedDown, B: 1)
                }
            }
            tMoERouted += timeEnc { enc in
                var uK_H = UInt32(H), uN_I = UInt32(moeInter), uTopK = UInt32(topK), uNumExp = UInt32(numExp)
                var uPer0: UInt32 = 0, uPer1: UInt32 = 1, uP0: UInt32 = 0, uP1: UInt32 = 1, uP2: UInt32 = 2
                for layer in layers {
                    let moe = layer.moe
                    enc.setComputePipelineState(psoMoEHadPre)
                    enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expGateSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
                    enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: H/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    enc.setComputePipelineState(moeGemvPSO(moe.expGateMode))
                    bind(enc, moe.expGateT, 0); bind(enc, moe.expGateSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeG, offset: 0, index: 5)
                    enc.setBytes(&uN_I, length: 4, index: 6); enc.setBytes(&uK_H, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP0, length: 4, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: moeInter/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                    enc.setComputePipelineState(psoMoEHadPre)
                    enc.setBuffer(bufMixed, offset: 0, index: 0); bind(enc, moe.expUpSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
                    enc.setBytes(&uK_H, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer0, length: 4, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: H/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    enc.setComputePipelineState(moeGemvPSO(moe.expUpMode))
                    bind(enc, moe.expUpT, 0); bind(enc, moe.expUpSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeU, offset: 0, index: 5)
                    enc.setBytes(&uN_I, length: 4, index: 6); enc.setBytes(&uK_H, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP1, length: 4, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: moeInter/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                    enc.setComputePipelineState(psoMoEHadPre)
                    enc.setBuffer(bufMoeAct, offset: 0, index: 0); bind(enc, moe.expDownSuh, 1); enc.setBuffer(bufTopkIds, offset: 0, index: 2); enc.setBuffer(bufMoeXh, offset: 0, index: 3)
                    enc.setBytes(&uN_I, length: 4, index: 4); enc.setBytes(&uTopK, length: 4, index: 5); enc.setBytes(&uPer1, length: 4, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: moeInter/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    enc.setComputePipelineState(moeGemvPSO(moe.expDownMode))
                    bind(enc, moe.expDownT, 0); bind(enc, moe.expDownSvh, 1); bind(enc, moe.expMeta, 2); enc.setBuffer(bufTopkIds, offset: 0, index: 3); enc.setBuffer(bufMoeXh, offset: 0, index: 4); enc.setBuffer(bufMoeDown, offset: 0, index: 5)
                    enc.setBytes(&uK_H, length: 4, index: 6); enc.setBytes(&uN_I, length: 4, index: 7); enc.setBytes(&uTopK, length: 4, index: 8); enc.setBytes(&uNumExp, length: 4, index: 9); enc.setBytes(&uP2, length: 4, index: 10)
                    enc.dispatchThreadgroups(MTLSize(width: H/128, height: topK, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }
            tLM += timeEnc { enc in
                encEXL3(enc, lmHead, x: bufMixed, y: bufLogits, B: 1)
                encArgmax(enc, B: 1)
            }
        }
        let d = Double(reps)
        let sum = (tHC + tGDN + tQSA + tMoEShared + tMoERouted + tLM) / d
        fputs(String(format: "[PROFILE B=1] HC=%.2fms  GDN_lin=%.2fms  QSA_lin=%.2fms  MoE_shared=%.2fms  MoE_routed=%.2fms  LM=%.2fms  (sum=%.2fms)\n",
                     tHC/d, tGDN/d, tQSA/d, tMoEShared/d, tMoERouted/d, tLM/d, sum), stderr)

        // Also profile real multi-token regimes: B=3 (MTP verify), B=24 (cached turn), B=64 (full prefill chunk)
        for testB in [3, 24, 64, 128] {
            let toks = (0..<testB).map { 1000 + $0 * 17 }
            let embDst = bufEmbHalf.contents().bindMemory(to: UInt16.self, capacity: testB * H)
            let pleDst = bufPLEEmb.contents().bindMemory(to: UInt16.self, capacity: testB * cfg.ple_embed_dim)
            // Warm up once
            _ = forward(tokens: toks, commitState: false, saveMtpCommit: false, logitsMode: testB <= 4 ? 2 : 0, saveTrunkH: false)

            let r = testB == 64 ? 2 : 3
            var pEmb = 0.0, pPle = 0.0, pHC = 0.0, pGDNLin = 0.0, pGDNRec = 0.0, pQSA = 0.0, pMoE = 0.0, pLM = 0.0, pFull = 0.0
            for _ in 0..<r {
                let ta = CFAbsoluteTimeGetCurrent()
                codecs.decodeEmbeddings(tokens: toks, H: H, dst: embDst)
                let tb = CFAbsoluteTimeGetCurrent()
                codecs.lookupPLE(historyPrefix: pleHistory, tokens: toks, eosId: Int64(cfg.eos_token_id), dst: pleDst)
                let tc = CFAbsoluteTimeGetCurrent()
                pEmb += (tb - ta) * 1000.0
                pPle += (tc - tb) * 1000.0

                let tf0 = CFAbsoluteTimeGetCurrent()
                _ = forward(tokens: toks, commitState: false, saveMtpCommit: false, logitsMode: testB <= 4 ? 2 : 0, saveTrunkH: false)
                pFull += (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0

                pHC += timeEnc { enc in
                    for layer in layers {
                        encHCPre(enc, layer.attnHC, hBuf: bufH, B: testB); encHCInject(enc, hBuf: bufH, B: testB)
                        encHCPre(enc, layer.mlpHC,  hBuf: bufH, B: testB); encHCInject(enc, hBuf: bufH, B: testB)
                    }
                    encHCPre(enc, finalHC, hBuf: bufH, B: testB)
                }
                pGDNLin += timeEnc { enc in
                    for layer in layers where layer.isLinear {
                        encEXL3(enc, layer.gdnQKV!, x: bufMixed, y: bufInAll, B: testB, outStride: inStride, outColOff: 0)
                        encEXL3(enc, layer.gdnZ!,   x: bufMixed, y: bufInAll, B: testB, outStride: inStride, outColOff: convDim)
                        encF16GemvF32(enc, w: layer.gdnAB!, x: bufMixed, y: bufInAll, N: 2 * Hv, K: H, B: testB, outStride: inStride, outColOff: convDim + valDim)
                        encEXL3(enc, layer.gdnOut!, x: bufAttnOutHalf, y: bufBlockOut, B: testB)
                    }
                }
                pGDNRec += timeEnc { enc in
                    var uB = UInt32(testB), uConvDim = UInt32(convDim), uInStride = UInt32(inStride)
                    var uHk = UInt32(Hk), uHv = UInt32(Hv), uAbOff = UInt32(convDim + valDim), uCommit0: UInt32 = 0, eps = Float(cfg.rms_norm_eps)
                    for layer in layers where layer.isLinear {
                        let li = layer.linIdx
                        enc.setComputePipelineState(psoGDNConv)
                        enc.setBuffer(bufInAll, offset: 0, index: 0); enc.setBuffer(gdnConvStates[li], offset: 0, index: 1)
                        bind(enc, layer.gdnConv!, 2); enc.setBuffer(bufConvOut, offset: 0, index: 3)
                        enc.setBytes(&uB, length: 4, index: 4); enc.setBytes(&uConvDim, length: 4, index: 5)
                        enc.setBytes(&uInStride, length: 4, index: 6); enc.setBytes(&uCommit0, length: 4, index: 7)
                        enc.dispatchThreads(MTLSize(width: convDim, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        enc.setComputePipelineState(psoGDNPrep)
                        enc.setBuffer(bufConvOut, offset: 0, index: 0); enc.setBuffer(bufInAll, offset: 0, index: 1)
                        bind(enc, layer.gdnALog!, 2); bind(enc, layer.gdnDtBias!, 3)
                        enc.setBuffer(bufG, offset: 0, index: 4); enc.setBuffer(bufBeta, offset: 0, index: 5)
                        enc.setBytes(&uHk, length: 4, index: 6); enc.setBytes(&uHv, length: 4, index: 7)
                        enc.setBytes(&uConvDim, length: 4, index: 8); enc.setBytes(&uInStride, length: 4, index: 9); enc.setBytes(&uAbOff, length: 4, index: 10)
                        enc.dispatchThreadgroups(MTLSize(width: 2 * Hk + 1, height: testB, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                        enc.setComputePipelineState(psoGDNRec)
                        enc.setBuffer(bufConvOut, offset: 0, index: 0); enc.setBuffer(bufG, offset: 0, index: 1); enc.setBuffer(bufBeta, offset: 0, index: 2)
                        enc.setBuffer(gdnStates[li], offset: 0, index: 3); enc.setBuffer(bufGDNY, offset: 0, index: 4)
                        enc.setBytes(&uB, length: 4, index: 5); enc.setBytes(&uHk, length: 4, index: 6)
                        enc.setBytes(&uHv, length: 4, index: 7); enc.setBytes(&uConvDim, length: 4, index: 8); enc.setBytes(&uCommit0, length: 4, index: 9)
                        enc.dispatchThreadgroups(MTLSize(width: 32, height: Hv, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                        enc.setComputePipelineState(psoGDNNormSig)
                        enc.setBuffer(bufGDNY, offset: 0, index: 0); enc.setBuffer(bufInAll, offset: 0, index: 1)
                        bind(enc, layer.gdnNorm!, 2); enc.setBuffer(bufAttnOutHalf, offset: 0, index: 3)
                        enc.setBytes(&uHv, length: 4, index: 4); enc.setBytes(&uConvDim, length: 4, index: 5)
                        enc.setBytes(&uInStride, length: 4, index: 6); enc.setBytes(&eps, length: 4, index: 7)
                        enc.dispatchThreadgroups(MTLSize(width: Hv, height: testB, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }
                }
                pQSA += timeEnc { enc in
                    for layer in layers where !layer.isLinear {
                        let qi = layer.qsaIdx
                        encQSA(enc, qsa: layer.qsa!, kCache: kCaches[qi], vCache: vCaches[qi],
                               idxKCache: idxKCaches[qi], idxKTail: idxKTails[qi],
                               saveIdxQKDst: nil, pos0: pos, B: testB, commitIdxTail: false)
                    }
                }
                pMoE += timeEnc { enc in
                    for layer in layers {
                        encMoE(enc, moe: layer.moe, B: testB)
                    }
                }
                if testB <= 4 {
                    pLM += timeEnc { enc in
                        encEXL3(enc, lmHead, x: bufMixed, y: bufLogits, B: testB)
                        encArgmax(enc, B: testB)
                    }
                }
            }
            let rd = Double(r)
            fputs(String(format: "[PROFILE B=%2d] FULL=%.1fms (%.1f tok/s) | emb=%.1f ple=%.1f | HC=%.1f GDN_lin=%.1f GDN_rec=%.1f QSA=%.1f MoE=%.1f LM=%.1f\n",
                         testB, pFull/rd, Double(testB) / (pFull/rd/1000.0),
                         pEmb/rd, pPle/rd, pHC/rd, pGDNLin/rd, pGDNRec/rd, pQSA/rd, pMoE/rd, pLM/rd), stderr)
        }
    }

    func forward(tokens: [Int], computeLogits: Bool) -> Int {
        let out = forward(tokens: tokens, commitState: true, saveMtpCommit: false,
                          logitsMode: computeLogits ? 1 : 0, saveTrunkH: false)
        return computeLogits ? out[0] : 0
    }
}

// ============================================================================
// 6. CLI Main
// ============================================================================
@main
struct Qwen4Main {
    static func main() throws {
        let cli = CommandLine.arguments
        var cachePath = ""
        var metallibPath = "build/qwen4_metal.metallib"
        var tokPath = ""
        var plePath: String? = nil
        var visionPath: String? = nil
        var imagePath: String? = nil
        var promptStr = "Write a concise Python function to compute the nth Fibonacci number iteratively."
        var maxTokens = 256
        var ctxCap = 32768
        var kvIsQ4 = true
        var noThink = false
        var rawPrompt = false
        var doProfile = false
        var draftK = 0
        var forceSparse = false
        var mtpAvgTap = false
        var temp: Float = 0.0
        var topP: Float = 0.95
        var topK: Int = 20
        var presencePenalty: Float = 0.0
        var reasoningEffort = ""
        var unixSockPath = ""

        var i = 1
        while i < cli.count {
            switch cli[i] {
            case "--cache":            i += 1; cachePath = cli[i]
            case "--metallib":         i += 1; metallibPath = cli[i]
            case "--tokenizer":        i += 1; tokPath = cli[i]
            case "--ple":              i += 1; plePath = cli[i]
            case "--vision":           i += 1; visionPath = cli[i]
            case "--image":            i += 1; imagePath = cli[i]
            case "--prompt":           i += 1; promptStr = cli[i]
            case "--prompt-file":      i += 1; promptStr = try String(contentsOfFile: cli[i], encoding: .utf8)
            case "--max-tokens":       i += 1; maxTokens = Int(cli[i]) ?? 256
            case "--ctx":              i += 1; ctxCap = Int(cli[i]) ?? 8192
            case "--draft-k":          i += 1; draftK = Int(cli[i]) ?? 0
            case "--temp":             i += 1; temp = Float(cli[i]) ?? 0.0
            case "--top-p":            i += 1; topP = Float(cli[i]) ?? 0.95
            case "--top-k":            i += 1; topK = Int(cli[i]) ?? 20
            case "--presence-penalty": i += 1; presencePenalty = Float(cli[i]) ?? 0.0
            case "--reasoning-effort": i += 1; reasoningEffort = cli[i].lowercased()
            case "--unix-sock":        i += 1; unixSockPath = cli[i]
            case "--kv-q8":            kvIsQ4 = false
            case "--kv-q4":            kvIsQ4 = true
            case "--no-think":         noThink = true
            case "--raw":              rawPrompt = true
            case "--profile":          doProfile = true
            case "--force-sparse":     forceSparse = true
            case "--mtp-avg-tap":      mtpAvgTap = true
            default: break
            }
            i += 1
        }
        guard !cachePath.isEmpty && !tokPath.isEmpty else {
            fputs("Usage: runbare-qwen4-metal --cache <file.v1.cache> --tokenizer <tokenizer.json> [--metallib <qwen4_metal.metallib>] [--ple <ngram.safetensors>] [--draft-k 2] [--unix-sock <path> | --prompt <text>]\n", stderr)
            exit(1)
        }

        let tBoot = CFAbsoluteTimeGetCurrent()
        let engine = try Qwen4Engine(cachePath: cachePath, metallibPath: metallibPath, plePath: plePath, ctxCap: ctxCap, kvIsQ4: kvIsQ4)
        engine.forceSparse = forceSparse
        engine.mtpAvgTap = mtpAvgTap
        // Attach lazy-loaded vision sidecar (explicit --vision or sibling qwen4-vision.v1.cache, 0 RAM until first image!)
        let resolvedVisPath: String? = {
            if let vp = visionPath, FileManager.default.fileExists(atPath: vp) { return vp }
            let exeSibling = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("qwen4-vision.v1.cache").path
            if FileManager.default.fileExists(atPath: exeSibling) { return exeSibling }
            return nil
        }()
        if let vp = resolvedVisPath {
            engine.vision = Qwen4VisionEncoder(path: vp, device: engine.device, queue: engine.queue, lib: engine.lib)
        }
        let tokenizer = try Qwen4Tokenizer(path: tokPath)
        fputs(String(format: "[qwen4-vm] Boot ready in %.1f ms\n", (CFAbsoluteTimeGetCurrent() - tBoot) * 1000.0), stderr)

        if !unixSockPath.isEmpty {
            try runQwen4UnixIPCServer(engine: engine, tokenizer: tokenizer, sockPath: unixSockPath, defaultDraftK: draftK)
            return
        }

        var cliMessages: [[String: Any]] = [["role": "user", "content": promptStr]]
        if let ip = imagePath {
            cliMessages = [["role": "user", "content": [
                ["type": "image_url", "image_url": ["url": ip]],
                ["type": "text", "text": promptStr]
            ]]]
        }
        let formatted = rawPrompt ? (ids: tokenizer.encode(promptStr), imageEmbs: [UInt16]()) : try tokenizer.formatMessagesWithVision(
            messages: cliMessages, tools: nil, enableThinking: !noThink, reasoningEffort: reasoningEffort, vision: engine.vision)
        let promptIds = formatted.ids
        engine.pendingImageTokens = formatted.imageEmbs
        engine.pendingImageCursor = 0
        fputs("[qwen4-vm] Prompt tokens: \(promptIds.count) (noThink=\(noThink), draftK=\(draftK), temp=\(temp))\n", stderr)

        let params = SampleParams(temperature: temp, topP: topP, topK: topK, presencePenalty: presencePenalty)
        let (firstTok, pfMs) = engine.prefill(tokens: promptIds, useMtp: draftK > 0, params: params)
        engine.pendingImageTokens.removeAll(keepingCapacity: false)
        engine.pendingImageCursor = 0
        if doProfile {
            engine.profileOneDecodeStep(token: firstTok)
            return
        }

        let eosSet = Set(engine.cfg.eos_token_ids).union(tokenizer.eosIds)
        let tDec0 = CFAbsoluteTimeGetCurrent()
        var outBytes: [UInt8] = []
        let emitTok: (Int) -> Bool = { tid in
            if eosSet.contains(tid) { return false }
            let b = tokenizer.decodeTokenBytes(tid, showThink: true)
            if !b.isEmpty {
                outBytes.append(contentsOf: b)
                if let s = String(bytes: outBytes, encoding: .utf8) {
                    print(s, terminator: "")
                    fflush(stdout)
                    outBytes.removeAll(keepingCapacity: true)
                }
            }
            return true
        }

        let stats = engine.generateWithMTP(firstTok: firstTok, maxTokens: maxTokens, draftK: draftK, params: params, eosSet: eosSet, onTok: emitTok)
        let genCount = stats.gen
        let accDrafts = stats.acc
        let totDrafts = stats.tot

        let decSec = CFAbsoluteTimeGetCurrent() - tDec0
        let decTps = genCount > 1 ? Double(genCount - 1) / decSec : 0.0
        let pfTps = Double(promptIds.count) / max(pfMs / 1000.0, 1e-6)
        print("")
        fputs(String(format: "[qwen4-vm] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.2f s (%.2f tok/s)",
                     promptIds.count, pfMs, pfTps, genCount, decSec, decTps), stderr)
        if totDrafts > 0 {
            fputs(String(format: " | MTP acc=%d/%d (%.1f%%)", accDrafts, totDrafts, 100.0 * Double(accDrafts) / Double(totDrafts)), stderr)
        }
        fputs("\n", stderr)
        if engine.decSteps > 0 {
            let n = Double(engine.decSteps)
            fputs(String(format: "[qwen4-vm] Decode breakdown: emb=%.2f ms/tok, ple_nvme=%.2f ms/tok, gpu=%.2f ms/tok\n",
                         engine.sumEmbMs / n, engine.sumPleMs / n, engine.sumGpuMs / n), stderr)
        }
    }
}
