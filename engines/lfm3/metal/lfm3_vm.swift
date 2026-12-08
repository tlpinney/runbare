// src/lfm3_vm.swift — Clean-room bare-Metal Apple Silicon engine for LFM3-1.7B (Lfm3ForCausalLM)
//
// Tri-hybrid architecture (24 layers, D=2048, FFN=7680, Hq=16, Hkv=4, dh=128):
//   - 13 ShortConv layers (L_c = 7) with 4-bit affine in_proj/out_proj
//   - 6 Full Attention layers (theta=1e6, partial_rotary_factor=0.5) with 6-bit affine projections
//   - 5 Sliding Attention layers (W=256, theta=1e4, partial_rotary_factor=1.0) with 6-bit affine projections
//   - 24 SwiGLU MLPs (4-bit affine) + sandwich RMSNorm + tied 8-bit affine embeddings/lm_head
//
// Loads model.safetensors directly into 64-byte-aligned unified Metal memory and computes all
// activations, KV cache, and conv states in native bfloat16 with float32 accumulations.

import Foundation
import Metal

// ============================================================================
// 1. BF16 & NPY Utilities
// ============================================================================
@inline(__always)
func bf16ToF32(_ bits: UInt16) -> Float {
    return Float(bitPattern: UInt32(bits) << 16)
}

@inline(__always)
func f32ToBf16(_ x: Float) -> UInt16 {
    let u = x.bitPattern
    let lsb = (u >> 16) & 1
    return UInt16(((u &+ 0x7FFF &+ lsb) >> 16) & 0xFFFF)
}

@inline(__always)
func alignUp(_ v: Int, _ a: Int) -> Int {
    return (v + a - 1) & ~(a - 1)
}

struct NpyArray {
    let shape: [Int]
    let descr: String
    let data: Data

    static func load(path: String) throws -> NpyArray {
        let raw = try Data(contentsOf: URL(fileURLWithPath: path))
        return try raw.withUnsafeBytes { ptr in
            guard raw.count >= 10 else {
                throw NSError(domain: "npy", code: 1, userInfo: [NSLocalizedDescriptionKey: "File too small: \(path)"])
            }
            let b = ptr.bindMemory(to: UInt8.self)
            guard b[0] == 0x93, b[1] == 0x4E, b[2] == 0x55, b[3] == 0x4D, b[4] == 0x50, b[5] == 0x59 else {
                throw NSError(domain: "npy", code: 2, userInfo: [NSLocalizedDescriptionKey: "Bad magic in \(path)"])
            }
            let major = b[6]
            let hlen: Int
            let hdrStart: Int
            if major == 1 {
                hlen = Int(UInt16(b[8]) | (UInt16(b[9]) << 8))
                hdrStart = 10
            } else {
                hlen = Int(UInt32(b[8]) | (UInt32(b[9]) << 8) | (UInt32(b[10]) << 16) | (UInt32(b[11]) << 24))
                hdrStart = 12
            }
            let dataStart = hdrStart + hlen
            guard let hdrStr = String(bytes: raw[hdrStart..<dataStart], encoding: .ascii) else {
                throw NSError(domain: "npy", code: 3, userInfo: [NSLocalizedDescriptionKey: "Bad npy header in \(path)"])
            }
            var descr = ""
            if let r = hdrStr.range(of: "'descr':\\s*'([^']+)'", options: .regularExpression) {
                let sub = String(hdrStr[r])
                if let q1 = sub.range(of: "':"), let lastQ = sub.lastIndex(of: "'") {
                    let after = sub[q1.upperBound..<lastQ]
                    if let firstQ = after.firstIndex(of: "'") {
                        descr = String(after[after.index(after: firstQ)..<lastQ])
                    }
                }
            }
            var shape: [Int] = []
            if let r = hdrStr.range(of: "'shape':\\s*\\(([^)]*)\\)", options: .regularExpression) {
                let sub = String(hdrStr[r])
                if let p1 = sub.firstIndex(of: "("), let p2 = sub.lastIndex(of: ")") {
                    let inner = sub[sub.index(after: p1)..<p2]
                    for tok in inner.split(separator: ",") {
                        let t = tok.trimmingCharacters(in: .whitespaces)
                        if let v = Int(t) { shape.append(v) }
                    }
                }
            }
            return NpyArray(shape: shape, descr: descr, data: raw.subdata(in: dataStart..<raw.count))
        }
    }

    func asFloat32() -> [Float] {
        let count = shape.reduce(1, *)
        precondition(descr == "<f4", "Expected <f4, got \(descr)")
        return data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            return Array(p[0..<count])
        }
    }

    func asInt32() -> [Int] {
        let count = shape.reduce(1, *)
        precondition(descr == "<i4", "Expected <i4, got \(descr)")
        return data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Int32.self)
            return (0..<count).map { Int(p[$0]) }
        }
    }
}

// ============================================================================
// 2. Direct Safetensors Loader (Single Aligned Metal Weight Buffer)
// ============================================================================
struct STTensorMeta {
    let dtype: String
    let shape: [Int]
    let start: Int
    let end: Int
}

struct TensorRef {
    let buf: MTLBuffer
    let off: Int
}

struct QuantLinearRef {
    let weight: TensorRef
    let sb: TensorRef   // interleaved bfloat2 (scale, bias) [outDim, inDim/64]
    let outDim: Int
    let inDim: Int
    let bits: Int
}

final class SafetensorsStore {
    let weightBuf: MTLBuffer
    let sbBuf: MTLBuffer
    let metas: [String: STTensorMeta]
    let dataBytes: Int
    private var sbMap: [String: Int] = [:]

    init(path: String, device: MTLDevice) throws {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw NSError(domain: "lfm3", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot open safetensors: \(path)"])
        }
        defer { close(fd) }

        var hlenU64: UInt64 = 0
        let n0 = pread(fd, &hlenU64, 8, 0)
        guard n0 == 8 else {
            throw NSError(domain: "lfm3", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed reading safetensors header len"])
        }
        let hlen = Int(hlenU64)
        var hdrBytes = Data(count: hlen)
        let n1 = hdrBytes.withUnsafeMutableBytes { pread(fd, $0.baseAddress!, hlen, 8) }
        guard n1 == hlen else {
            throw NSError(domain: "lfm3", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed reading safetensors header"])
        }

        let obj = try JSONSerialization.jsonObject(with: hdrBytes) as! [String: Any]
        var metaMap: [String: STTensorMeta] = [:]
        metaMap.reserveCapacity(obj.count)
        var maxEnd = 0
        for (k, v) in obj {
            if k == "__metadata__" { continue }
            let d = v as! [String: Any]
            let dtype = d["dtype"] as! String
            let shape = d["shape"] as! [Int]
            let offs = d["data_offsets"] as! [Int]
            precondition(offs[0] % 16 == 0, "Relative offset for \(k) not 16-byte aligned: \(offs[0])")
            metaMap[k] = STTensorMeta(dtype: dtype, shape: shape, start: offs[0], end: offs[1])
            if offs[1] > maxEnd { maxEnd = offs[1] }
        }
        metas = metaMap
        dataBytes = maxEnd

        let bufLen = alignUp(maxEnd, 4096)
        guard let buf = device.makeBuffer(length: bufLen, options: .storageModeShared) else {
            throw NSError(domain: "lfm3", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed allocating \(bufLen)B weight buffer"])
        }
        weightBuf = buf

        // Parallel pread into 64-byte-aligned Metal buffer (avoids unaligned safetensors header offset)
        let dataOffset = 8 + hlen
        let dstBase = buf.contents()
        let nChunks = 8
        let chunkSize = alignUp((maxEnd + nChunks - 1) / nChunks, 4096)
        var readErr: Int32 = 0
        let errLock = NSLock()

        DispatchQueue.concurrentPerform(iterations: nChunks) { idx in
            let off = idx * chunkSize
            if off >= maxEnd { return }
            let len = min(chunkSize, maxEnd - off)
            var done = 0
            while done < len {
                let r = pread(fd, dstBase.advanced(by: off + done), len - done, off_t(dataOffset + off + done))
                if r <= 0 {
                    errLock.lock()
                    readErr = errno
                    errLock.unlock()
                    return
                }
                done += r
            }
        }
        guard readErr == 0 else {
            throw NSError(domain: "lfm3", code: 5, userInfo: [NSLocalizedDescriptionKey: "pread failed with errno \(readErr)"])
        }

        // Interleave BF16 scales + biases into bfloat2[N, K/64] pairs (~25 MiB) for single-load access
        var prefixes: [String] = []
        var totalSBBytes = 0
        for k in metaMap.keys.sorted() where k.hasSuffix(".scales") {
            let prefix = String(k.dropLast(".scales".count))
            let sm = metaMap[k]!
            let count = sm.shape.reduce(1, *)
            prefixes.append(prefix)
            sbMap[prefix] = totalSBBytes
            totalSBBytes += alignUp(count * 4, 64)
        }
        guard let sb = device.makeBuffer(length: max(alignUp(totalSBBytes, 4096), 4096), options: .storageModeShared) else {
            throw NSError(domain: "lfm3", code: 6, userInfo: [NSLocalizedDescriptionKey: "Failed allocating \(totalSBBytes)B sb buffer"])
        }
        sbBuf = sb

        let wPtr = weightBuf.contents()
        let sbPtr = sbBuf.contents()
        DispatchQueue.concurrentPerform(iterations: prefixes.count) { idx in
            let prefix = prefixes[idx]
            let sm = metaMap["\(prefix).scales"]!
            let bm = metaMap["\(prefix).biases"]!
            let count = sm.shape.reduce(1, *)
            let sSrc = wPtr.advanced(by: sm.start).bindMemory(to: UInt16.self, capacity: count)
            let bSrc = wPtr.advanced(by: bm.start).bindMemory(to: UInt16.self, capacity: count)
            let dst = sbPtr.advanced(by: sbMap[prefix]!).bindMemory(to: UInt32.self, capacity: count)
            for j in 0..<count {
                dst[j] = UInt32(sSrc[j]) | (UInt32(bSrc[j]) << 16)
            }
        }
    }

    func ref(_ name: String) -> TensorRef {
        guard let m = metas[name] else { fatalError("Missing tensor: \(name)") }
        return TensorRef(buf: weightBuf, off: m.start)
    }

    func quantLinear(_ prefix: String, bits: Int) -> QuantLinearRef {
        let wName = "\(prefix).weight"
        let sName = "\(prefix).scales"
        let bName = "\(prefix).biases"
        guard let wm = metas[wName], let sm = metas[sName], let bm = metas[bName],
              let sbOff = sbMap[prefix] else {
            fatalError("Missing quantized linear tensor: \(prefix)")
        }
        let outDim = wm.shape[0]
        let inDim = sm.shape[1] * 64
        precondition(bm.shape == sm.shape)
        return QuantLinearRef(
            weight: TensorRef(buf: weightBuf, off: wm.start),
            sb: TensorRef(buf: sbBuf, off: sbOff),
            outDim: outDim,
            inDim: inDim,
            bits: bits
        )
    }
}

// ============================================================================
// 3. HuggingFace ByteLevel BPE Tokenizer + LFM3 Chat Template
// ============================================================================
final class LFM3Tokenizer {
    var vocab: [String: Int] = [:]
    var idToToken: [String] = []
    var merges: [String: Int] = [:]
    var addedTokens: [String: Int] = [:]
    var specialTokenIds: Set<Int> = []
    var byteToUnicode: [UInt8: Character] = [:]
    var unicodeToByte: [Character: UInt8] = [:]
    private var wordCache: [String: [Int]] = [:]

    let bosId: Int
    let eosId: Int
    private let addedRegex: NSRegularExpression?
    private let pretokRegex: NSRegularExpression

    init(path: String) throws {
        let jsonData = try Data(contentsOf: URL(fileURLWithPath: path))
        var bs: [Int] = []
        for b in 33...126 { bs.append(b) }
        for b in 161...172 { bs.append(b) }
        for b in 174...255 { bs.append(b) }
        var cs = bs
        var n = 0
        for b in 0..<256 {
            if !bs.contains(b) {
                bs.append(b)
                cs.append(256 + n)
                n += 1
            }
        }
        for i in 0..<bs.count {
            let ch = Character(UnicodeScalar(cs[i])!)
            byteToUnicode[UInt8(bs[i])] = ch
            unicodeToByte[ch] = UInt8(bs[i])
        }

        let obj = try JSONSerialization.jsonObject(with: jsonData) as! [String: Any]
        let model = obj["model"] as! [String: Any]
        vocab = model["vocab"] as! [String: Int]

        var maxId = vocab.values.max() ?? 0
        var addedList: [String] = []
        if let added = obj["added_tokens"] as? [[String: Any]] {
            for a in added {
                if let c = a["content"] as? String, let id = a["id"] as? Int {
                    addedTokens[c] = id
                    vocab[c] = id
                    addedList.append(c)
                    if (a["special"] as? Bool) == true {
                        specialTokenIds.insert(id)
                    }
                    if id > maxId { maxId = id }
                }
            }
        }

        idToToken = [String](repeating: "", count: maxId + 1)
        for (k, v) in vocab where v >= 0 && v < idToToken.count {
            idToToken[v] = k
        }

        if let rawMerges = model["merges"] as? [Any] {
            merges.reserveCapacity(rawMerges.count)
            for (rank, m) in rawMerges.enumerated() {
                if let s = m as? String {
                    merges[s] = rank
                } else if let pair = m as? [String], pair.count == 2 {
                    merges["\(pair[0]) \(pair[1])"] = rank
                }
            }
        }

        bosId = vocab["<|startoftext|>"] ?? 124894
        eosId = vocab["<|im_end|>"] ?? 124900

        // Longest-first alternation matches any added token in a single linear pass
        if !addedList.isEmpty {
            let sorted = addedList.sorted { $0.count > $1.count }
            let pat = sorted.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
            addedRegex = try NSRegularExpression(pattern: pat, options: [])
        } else {
            addedRegex = nil
        }

        // Exact pre-tokenizer regex from SPEC.md Section 8 / tokenizer.json
        let prePat = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        pretokRegex = try NSRegularExpression(pattern: prePat, options: [])
    }

    func formatChat(system: String, user: String) -> String {
        return "<|startoftext|><|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n<think></think>"
    }

    func formatSystemPrefix(system: String) -> String {
        return "<|startoftext|><|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n"
    }

    func formatMessages(_ messages: [[String: Any]]) -> (prompt: String, systemPrefix: String?) {
        func extractContent(_ raw: Any?) -> String {
            if let s = raw as? String { return s }
            if let parts = raw as? [[String: Any]] {
                return parts.compactMap { $0["text"] as? String }.joined()
            }
            return ""
        }
        var out = "<|startoftext|>"
        var sysPrefix: String? = nil
        for (idx, msg) in messages.enumerated() {
            let role = (msg["role"] as? String) ?? "user"
            let content = extractContent(msg["content"])
            out += "<|im_start|>\(role)\n\(content)<|im_end|>\n"
            if idx == 0 && role == "system" && messages.count > 1 && ((messages[1]["role"] as? String) == "user") {
                sysPrefix = formatSystemPrefix(system: content)
            }
        }
        out += "<|im_start|>assistant\n<think></think>"
        return (out, sysPrefix)
    }

    func encode(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        var tokens: [Int] = []
        let ns = text as NSString
        let fullRange = NSRange(location: 0, length: ns.length)

        guard let aRx = addedRegex else {
            encodeChunk(text, into: &tokens)
            return tokens
        }

        let matches = aRx.matches(in: text, options: [], range: fullRange)
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let sub = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                encodeChunk(sub, into: &tokens)
            }
            let tokStr = ns.substring(with: m.range)
            if let id = addedTokens[tokStr] {
                tokens.append(id)
            }
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            encodeChunk(ns.substring(from: cursor), into: &tokens)
        }
        return tokens
    }

    private func encodeChunk(_ text: String, into out: inout [Int]) {
        guard !text.isEmpty else { return }
        let ns = text as NSString
        let matches = pretokRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let w = ns.substring(with: m.range)
            if let cached = wordCache[w] {
                out.append(contentsOf: cached)
                continue
            }
            var syms: [String] = []
            syms.reserveCapacity(w.utf8.count)
            for b in w.utf8 {
                if let ch = byteToUnicode[b] { syms.append(String(ch)) }
            }
            while syms.count > 1 {
                var bestRank = Int.max
                var bestIdx = -1
                for i in 0..<(syms.count - 1) {
                    if let r = merges["\(syms[i]) \(syms[i + 1])"], r < bestRank {
                        bestRank = r
                        bestIdx = i
                    }
                }
                if bestIdx < 0 { break }
                syms[bestIdx] = syms[bestIdx] + syms[bestIdx + 1]
                syms.remove(at: bestIdx + 1)
            }
            var ids: [Int] = []
            ids.reserveCapacity(syms.count)
            for s in syms {
                if let id = vocab[s] { ids.append(id) }
            }
            if wordCache.count < 200_000 { wordCache[w] = ids }
            out.append(contentsOf: ids)
        }
    }

    func decodeTokenBytes(_ id: Int, skipSpecialTokens: Bool = true) -> [UInt8] {
        guard id >= 0 && id < idToToken.count else { return [] }
        if skipSpecialTokens && specialTokenIds.contains(id) { return [] }
        let tok = idToToken[id]
        if addedTokens[tok] != nil {
            return Array(tok.utf8)
        }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tok.count)
        for ch in tok {
            if let b = unicodeToByte[ch] {
                bytes.append(b)
            } else {
                bytes.append(contentsOf: String(ch).utf8)
            }
        }
        return bytes
    }

    func decode(_ ids: [Int], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            bytes.append(contentsOf: decodeTokenBytes(id, skipSpecialTokens: skipSpecialTokens))
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

// ============================================================================
// 4. LFM3 Model Description & Metal Engine
// ============================================================================
enum LFM3LayerKind {
    case conv(convIdx: Int)
    case fullAttention(attnIdx: Int)
    case slidingAttention(attnIdx: Int, slideIdx: Int)
}

struct LFM3LayerRefs {
    let idx: Int
    let kind: LFM3LayerKind
    let opNorm: TensorRef
    let postOpNorm: TensorRef
    let ffnNorm: TensorRef
    let postFfnNorm: TensorRef

    // Conv
    let convInProj: QuantLinearRef?
    let convWeight: TensorRef?
    let convOutProj: QuantLinearRef?

    // Attention
    let qProj: QuantLinearRef?
    let kProj: QuantLinearRef?
    let vProj: QuantLinearRef?
    let oProj: QuantLinearRef?
    let gateProj: QuantLinearRef?
    let qNorm: TensorRef?
    let kNorm: TensorRef?

    // MLP
    let w1: QuantLinearRef
    let w3: QuantLinearRef
    let w2: QuantLinearRef
}

@inline(__always)
func bind(_ enc: MTLComputeCommandEncoder, _ r: TensorRef, _ idx: Int) {
    enc.setBuffer(r.buf, offset: r.off, index: idx)
}

final class LFM3Engine {
    static let D = 2048
    static let FFN = 7680
    static let V = 128000
    static let Hq = 16
    static let Hkv = 4
    static let dh = 128
    static let Lc = 7
    static let convStateLen = 6
    static let slidingWindow = 256
    static let slideCap = 1024  // >= 256 + MAX_B (512) => zero ring collision in chunked prefill & spec verify
    static let MAX_B = 512
    static let MAX_LOGITS_B = 128
    static let maxSpecDraft = 7
    static let eps: Float = 1e-5
    static let eosId = 124900

    static let layerSchedule: [String] = [
        "conv", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv",
        "sliding_attention", "conv", "full_attention", "conv"
    ]

    let device: MTLDevice
    let queue: MTLCommandQueue
    let store: SafetensorsStore
    let ctxCap: Int
    let numLMHeadTG: Int

    let embed: QuantLinearRef
    let embNorm: TensorRef
    let layers: [LFM3LayerRefs]

    // Pipelines
    let psoEmbed, psoRMSNorm, psoRMSNormAdd, psoRMSNormAddNext: MTLComputePipelineState
    let psoQ4Gemv2R, psoQ6Gemv2R, psoQ4FFNSwiGLU, psoQ8Gemv, psoLMHeadPartMax: MTLComputePipelineState
    let psoLMHeadPartMaxWS4, psoLMHeadPartMaxWS8: MTLComputePipelineState
    let psoQ4WS4, psoQ6WS4, psoQ8WS4: MTLComputePipelineState
    let psoQ4WS8, psoQ6WS8, psoQ8WS8: MTLComputePipelineState
    let psoQ4MMA32, psoQ6MMA32, psoQ8MMA32: MTLComputePipelineState
    let psoQ4MMA64, psoQ6MMA64, psoQ8MMA64: MTLComputePipelineState
    let psoShortConv, psoAttnPrep, psoAttnSDPA, psoAttnSDPAPrefill, psoSwiGLU: MTLComputePipelineState

    // Precomputed RoPE inverse frequencies ([64] float32 each)
    let bufInvFreqFull: MTLBuffer
    let bufInvFreqSlide: MTLBuffer

    // Scratch buffers (sized for MAX_B = 128)
    let bufTokIds: MTLBuffer
    let bufX: MTLBuffer        // [MAX_B, D] bf16
    let bufH: MTLBuffer        // [MAX_B, D] bf16
    let bufConvP: MTLBuffer    // [MAX_B, 3*D] bf16
    let bufSubOut: MTLBuffer   // [MAX_B, D] bf16
    let bufQRaw: MTLBuffer     // [MAX_B, Hq*dh] bf16
    let bufKRaw: MTLBuffer     // [MAX_B, Hkv*dh] bf16
    let bufVRaw: MTLBuffer     // [MAX_B, Hkv*dh] bf16
    let bufQRot: MTLBuffer     // [MAX_B, Hq*dh] bf16
    let bufGateRaw: MTLBuffer  // [MAX_B, Hq] bf16
    let bufAttnOut: MTLBuffer  // [MAX_B, Hq*dh] bf16
    let bufW1Out: MTLBuffer    // [MAX_B, FFN] bf16
    let bufW3Out: MTLBuffer    // [MAX_B, FFN] bf16
    let bufActOut: MTLBuffer   // [MAX_B, FFN] bf16
    let bufPartVal: MTLBuffer  // [MAX_B, numLMHeadTG] float32
    let bufPartIdx: MTLBuffer  // [MAX_B, numLMHeadTG] int32
    var bufFullLogits: MTLBuffer? // Lazy-allocated [MAX_B, V] bf16 for golden trace inspection

    // Recurrent & KV state
    let convStates: [MTLBuffer]    // 13 x [6, D] bf16
    let convRollBufs: [MTLBuffer]  // 13 x [6 + maxSpecDraft + 1, D] bf16 for O(1) rollback
    let fullKCaches: [MTLBuffer]   // 6 x [ctxCap, Hkv, dh] bf16
    let fullVCaches: [MTLBuffer] // 6 x [ctxCap, Hkv, dh] bf16
    let slideKCaches: [MTLBuffer] // 5 x [slideCap, Hkv, dh] bf16
    let slideVCaches: [MTLBuffer] // 5 x [slideCap, Hkv, dh] bf16

    var pos: Int = 0

    // Prefix cache: snapshots persistent conv + KV state for exact token prefixes
    struct PrefixSnapshot {
        let tokens: [Int]
        let pos: Int
        let convStates: [Data]
        let fullK: [Data]
        let fullV: [Data]
        let slideK: [Data]
        let slideV: [Data]
    }
    private var prefixCache: [String: PrefixSnapshot] = [:]
    private var prefixOrder: [String] = []
    private let maxPrefixEntries = 8

    init(safetensorsPath: String, metallibPath: String, ctxCap: Int = 4096) throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else {
            throw NSError(domain: "lfm3", code: 10, userInfo: [NSLocalizedDescriptionKey: "No Metal device available"])
        }
        device = dev
        queue = q
        self.ctxCap = ctxCap
        store = try SafetensorsStore(path: safetensorsPath, device: dev)

        let supportsBF16 = dev.supportsFamily(.apple9)
        let defaultLibName = supportsBF16 ? "lfm3.metallib" : "lfm3_apple7.metallib"
        let altLibName = supportsBF16 ? "lfm3_metal.metallib" : "lfm3_apple7.metallib"
        let fm = FileManager.default
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        let envLib = ProcessInfo.processInfo.environment["RUNBARE_LFM3_METALLIB"] ?? ""
        let homeDir = fm.homeDirectoryForCurrentUser.appendingPathComponent(".local/share/runbare/kernels")
        let candidates = [
            metallibPath,
            envLib,
            exeDir.appendingPathComponent(defaultLibName).path,
            exeDir.appendingPathComponent(altLibName).path,
            homeDir.appendingPathComponent(defaultLibName).path,
            homeDir.appendingPathComponent(altLibName).path,
        ].filter { !$0.isEmpty }
        guard let found = candidates.first(where: { fm.fileExists(atPath: $0) }) else {
            throw NSError(
                domain: "runbare.lfm3", code: 20,
                userInfo: [NSLocalizedDescriptionKey:
                    "Missing precompiled Metal kernel library \(defaultLibName). " +
                    "Pass --metallib <path>, set RUNBARE_LFM3_METALLIB, or place it next to the binary or in \(homeDir.path)."]
            )
        }
        let lib = try dev.makeLibrary(URL: URL(fileURLWithPath: found))

        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "lfm3", code: 11, userInfo: [NSLocalizedDescriptionKey: "Missing kernel: \(name)"])
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        psoEmbed           = try pso("k_embed_q8_bf16")
        psoRMSNorm         = try pso("k_rmsnorm_bf16")
        psoRMSNormAdd      = try pso("k_rmsnorm_add_bf16")
        psoRMSNormAddNext  = try pso("k_rmsnorm_add_next_bf16")
        psoQ4Gemv2R        = try pso("k_q4_gemv_2r_bf16")
        psoQ6Gemv2R        = try pso("k_q6_gemv_2r_bf16")
        psoQ4FFNSwiGLU     = try pso("k_q4_ffn_swiglu_bf16")
        psoQ8Gemv          = try pso("k_linear_q8_bf16")
        psoQ4WS4           = try pso("k_linear_q4_ws4_bf16")
        psoQ6WS4           = try pso("k_linear_q6_ws4_bf16")
        psoQ8WS4           = try pso("k_linear_q8_ws4_bf16")
        psoQ4WS8           = try pso("k_linear_q4_ws8_bf16")
        psoQ6WS8           = try pso("k_linear_q6_ws8_bf16")
        psoQ8WS8           = try pso("k_linear_q8_ws8_bf16")
        psoQ4MMA32         = try pso("k_q4_mma32_bf16")
        psoQ6MMA32         = try pso("k_q6_mma32_bf16")
        psoQ8MMA32         = try pso("k_q8_mma32_bf16")
        psoQ4MMA64         = try pso("k_q4_mma64_bf16")
        psoQ6MMA64         = try pso("k_q6_mma64_bf16")
        psoQ8MMA64         = try pso("k_q8_mma64_bf16")
        psoLMHeadPartMax   = try pso("k_lm_head_q8_partmax")
        psoLMHeadPartMaxWS4 = try pso("k_lm_head_q8_partmax_ws4_bf16")
        psoLMHeadPartMaxWS8 = try pso("k_lm_head_q8_partmax_ws8_bf16")
        psoShortConv       = try pso("k_short_conv_bf16")
        psoAttnPrep        = try pso("k_attn_prep_bf16")
        psoAttnSDPA        = try pso("k_attn_sdpa_bf16")
        psoAttnSDPAPrefill = try pso("k_attn_sdpa_prefill_bf16")
        psoSwiGLU          = try pso("k_swiglu_bf16")

        embed = store.quantLinear("model.embed_tokens", bits: 8)
        embNorm = store.ref("model.embedding_norm.weight")

        var layerArr: [LFM3LayerRefs] = []
        var cIdx = 0, fIdx = 0, sIdx = 0
        for (i, lt) in Self.layerSchedule.enumerated() {
            let p = "model.layers.\(i)"
            let w1 = store.quantLinear("\(p).feed_forward.w1", bits: 4)
            let w3 = store.quantLinear("\(p).feed_forward.w3", bits: 4)
            let w2 = store.quantLinear("\(p).feed_forward.w2", bits: 4)
            let opN = store.ref("\(p).operator_norm.weight")
            let postOpN = store.ref("\(p).post_operator_norm.weight")
            let ffnN = store.ref("\(p).ffn_norm.weight")
            let postFfnN = store.ref("\(p).post_ffn_norm.weight")

            if lt == "conv" {
                layerArr.append(LFM3LayerRefs(
                    idx: i, kind: .conv(convIdx: cIdx),
                    opNorm: opN, postOpNorm: postOpN, ffnNorm: ffnN, postFfnNorm: postFfnN,
                    convInProj: store.quantLinear("\(p).conv.in_proj", bits: 4),
                    convWeight: store.ref("\(p).conv.conv.weight"),
                    convOutProj: store.quantLinear("\(p).conv.out_proj", bits: 4),
                    qProj: nil, kProj: nil, vProj: nil, oProj: nil, gateProj: nil, qNorm: nil, kNorm: nil,
                    w1: w1, w3: w3, w2: w2
                ))
                cIdx += 1
            } else {
                let kind: LFM3LayerKind = (lt == "full_attention")
                    ? .fullAttention(attnIdx: fIdx)
                    : .slidingAttention(attnIdx: fIdx, slideIdx: sIdx)
                layerArr.append(LFM3LayerRefs(
                    idx: i, kind: kind,
                    opNorm: opN, postOpNorm: postOpN, ffnNorm: ffnN, postFfnNorm: postFfnN,
                    convInProj: nil, convWeight: nil, convOutProj: nil,
                    qProj: store.quantLinear("\(p).self_attn.q_proj", bits: 6),
                    kProj: store.quantLinear("\(p).self_attn.k_proj", bits: 6),
                    vProj: store.quantLinear("\(p).self_attn.v_proj", bits: 6),
                    oProj: store.quantLinear("\(p).self_attn.o_proj", bits: 6),
                    gateProj: store.quantLinear("\(p).self_attn.gate_proj", bits: 6),
                    qNorm: store.ref("\(p).self_attn.q_norm.weight"),
                    kNorm: store.ref("\(p).self_attn.k_norm.weight"),
                    w1: w1, w3: w3, w2: w2
                ))
                if lt == "full_attention" { fIdx += 1 } else { sIdx += 1 }
            }
        }
        layers = layerArr

        func mkBuf(_ bytes: Int) -> MTLBuffer {
            let sz = max(alignUp(bytes, 64), 64)
            let b = dev.makeBuffer(length: sz, options: .storageModeShared)!
            memset(b.contents(), 0, sz)
            return b
        }

        func mkInvFreq(theta: Double, partialFactor: Double) -> MTLBuffer {
            let b = mkBuf(64 * 4)
            let p = b.contents().bindMemory(to: Float.self, capacity: 64)
            let active = Int(Double(Self.dh) * partialFactor) / 2
            for k in 0..<64 {
                p[k] = (k < active) ? Float(pow(theta, -Double(2 * k) / Double(Self.dh))) : 0.0
            }
            return b
        }
        bufInvFreqFull = mkInvFreq(theta: 1_000_000.0, partialFactor: 0.5)
        bufInvFreqSlide = mkInvFreq(theta: 10_000.0, partialFactor: 1.0)

        let B = Self.MAX_B
        bufTokIds  = mkBuf(B * 4)
        bufX       = mkBuf(B * Self.D * 2)
        bufH       = mkBuf(B * Self.D * 2)
        bufConvP   = mkBuf(B * 3 * Self.D * 2)
        bufSubOut  = mkBuf(B * Self.D * 2)
        bufQRaw    = mkBuf(B * Self.Hq * Self.dh * 2)
        bufKRaw    = mkBuf(B * Self.Hkv * Self.dh * 2)
        bufVRaw    = mkBuf(B * Self.Hkv * Self.dh * 2)
        bufQRot    = mkBuf(B * Self.Hq * Self.dh * 2)
        bufGateRaw = mkBuf(B * Self.Hq * 2)
        bufAttnOut = mkBuf(B * Self.Hq * Self.dh * 2)
        bufW1Out   = mkBuf(B * Self.FFN * 2)
        bufW3Out   = mkBuf(B * Self.FFN * 2)
        bufActOut  = mkBuf(B * Self.FFN * 2)
        numLMHeadTG = (Self.V + 31) / 32
        bufPartVal = mkBuf(B * numLMHeadTG * 4)
        bufPartIdx = mkBuf(B * numLMHeadTG * 4)

        convStates = (0..<13).map { _ in mkBuf(Self.convStateLen * Self.D * 2) }
        convRollBufs = (0..<13).map { _ in mkBuf((Self.convStateLen + Self.maxSpecDraft + 1) * Self.D * 2) }
        fullKCaches = (0..<6).map { _ in mkBuf(ctxCap * Self.Hkv * Self.dh * 2) }
        fullVCaches = (0..<6).map { _ in mkBuf(ctxCap * Self.Hkv * Self.dh * 2) }
        slideKCaches = (0..<5).map { _ in mkBuf(Self.slideCap * Self.Hkv * Self.dh * 2) }
        slideVCaches = (0..<5).map { _ in mkBuf(Self.slideCap * Self.Hkv * Self.dh * 2) }
    }

    func reset() {
        pos = 0
        for b in convStates {
            memset(b.contents(), 0, b.length)
        }
    }

    func saveSnapshot(tokens: [Int]) -> PrefixSnapshot {
        let p = pos
        precondition(p == tokens.count)
        let kvRowBytes = Self.Hkv * Self.dh * 2
        let fullBytes = p * kvRowBytes
        let slideBytes = min(p, Self.slideCap) * kvRowBytes

        let cs = convStates.map { Data(bytes: $0.contents(), count: $0.length) }
        let fk = fullKCaches.map { Data(bytes: $0.contents(), count: fullBytes) }
        let fv = fullVCaches.map { Data(bytes: $0.contents(), count: fullBytes) }
        let sk = slideKCaches.map { Data(bytes: $0.contents(), count: slideBytes) }
        let sv = slideVCaches.map { Data(bytes: $0.contents(), count: slideBytes) }
        return PrefixSnapshot(tokens: tokens, pos: p, convStates: cs, fullK: fk, fullV: fv, slideK: sk, slideV: sv)
    }

    func restoreSnapshot(_ snap: PrefixSnapshot) {
        pos = snap.pos
        for i in 0..<convStates.count {
            _ = snap.convStates[i].withUnsafeBytes { src in
                memcpy(convStates[i].contents(), src.baseAddress!, snap.convStates[i].count)
            }
        }
        for i in 0..<fullKCaches.count {
            let n = snap.fullK[i].count
            if n > 0 {
                _ = snap.fullK[i].withUnsafeBytes { memcpy(fullKCaches[i].contents(), $0.baseAddress!, n) }
                _ = snap.fullV[i].withUnsafeBytes { memcpy(fullVCaches[i].contents(), $0.baseAddress!, n) }
            }
        }
        for i in 0..<slideKCaches.count {
            let n = snap.slideK[i].count
            if n > 0 {
                _ = snap.slideK[i].withUnsafeBytes { memcpy(slideKCaches[i].contents(), $0.baseAddress!, n) }
                _ = snap.slideV[i].withUnsafeBytes { memcpy(slideVCaches[i].contents(), $0.baseAddress!, n) }
            }
        }
    }

    /// Prefill `fullTokens`, reusing a cached state snapshot if `prefixTokens` is a strict prefix of `fullTokens`.
    func prefillWithPrefixCache(fullTokens: [Int], prefixTokens: [Int]?) -> (firstTok: Int, ms: Double, cachedPrefixLen: Int) {
        let t0 = CFAbsoluteTimeGetCurrent()
        guard let pToks = prefixTokens, !pToks.isEmpty, pToks.count < fullTokens.count,
              Array(fullTokens[0..<pToks.count]) == pToks else {
            reset()
            let (firstTok, _) = prefill(tokens: fullTokens)
            return (firstTok, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, 0)
        }

        let key = pToks.map(String.init).joined(separator: ",")
        if let snap = prefixCache[key] {
            restoreSnapshot(snap)
            let suffix = Array(fullTokens[pToks.count...])
            let (firstTok, _) = prefill(tokens: suffix)
            return (firstTok, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, pToks.count)
        }

        // Cache miss: prefill prefix, snapshot its state, then continue with suffix
        reset()
        var idx = 0
        while idx < pToks.count {
            let end = min(idx + Self.MAX_B, pToks.count)
            _ = forwardChunk(tokens: Array(pToks[idx..<end]), computeAllLogits: false, computeLastLogit: false)
            idx = end
        }
        let snap = saveSnapshot(tokens: pToks)
        if prefixOrder.count >= maxPrefixEntries, let evict = prefixOrder.first {
            prefixOrder.removeFirst()
            prefixCache.removeValue(forKey: evict)
        }
        prefixCache[key] = snap
        prefixOrder.append(key)

        let suffix = Array(fullTokens[pToks.count...])
        let (firstTok, _) = prefill(tokens: suffix)
        return (firstTok, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0, 0)
    }

    private func encodeLinear(
        _ enc: MTLComputeCommandEncoder,
        _ w: QuantLinearRef,
        x: MTLBuffer, xOff: Int = 0,
        y: MTLBuffer, yOff: Int = 0,
        B: Int
    ) {
        if B == 1 {
            if w.bits == 8 {
                var uN = UInt32(w.outDim), uK = UInt32(w.inDim)
                enc.setComputePipelineState(psoQ8Gemv)
                bind(enc, w.weight, 0); bind(enc, w.sb, 1)
                enc.setBuffer(x, offset: xOff, index: 2)
                enc.setBuffer(y, offset: yOff, index: 3)
                enc.setBytes(&uN, length: 4, index: 4)
                enc.setBytes(&uK, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (w.outDim + 3) / 4, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                let pso = (w.bits == 4) ? psoQ4Gemv2R : psoQ6Gemv2R
                var uN = UInt32(w.outDim), uK = UInt32(w.inDim)
                enc.setComputePipelineState(pso)
                bind(enc, w.weight, 0); bind(enc, w.sb, 1)
                enc.setBuffer(x, offset: xOff, index: 2)
                enc.setBuffer(y, offset: yOff, index: 3)
                enc.setBytes(&uN, length: 4, index: 4)
                enc.setBytes(&uK, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (w.outDim + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        } else if B <= 4 && w.outDim >= 64 {
            let pso: MTLComputePipelineState
            switch w.bits {
            case 4: pso = psoQ4WS4
            case 6: pso = psoQ6WS4
            case 8: pso = psoQ8WS4
            default: fatalError("Unsupported bits \(w.bits)")
            }
            var uB = UInt32(B), uN = UInt32(w.outDim), uK = UInt32(w.inDim)
            enc.setComputePipelineState(pso)
            bind(enc, w.weight, 0); bind(enc, w.sb, 1)
            enc.setBuffer(x, offset: xOff, index: 2)
            enc.setBuffer(y, offset: yOff, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5)
            enc.setBytes(&uK, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (w.outDim + 3) / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if B <= 8 || w.outDim < 64 {
            let pso: MTLComputePipelineState
            switch w.bits {
            case 4: pso = psoQ4WS8
            case 6: pso = psoQ6WS8
            case 8: pso = psoQ8WS8
            default: fatalError("Unsupported bits \(w.bits)")
            }
            var uB = UInt32(B), uN = UInt32(w.outDim), uK = UInt32(w.inDim)
            enc.setComputePipelineState(pso)
            bind(enc, w.weight, 0); bind(enc, w.sb, 1)
            enc.setBuffer(x, offset: xOff, index: 2)
            enc.setBuffer(y, offset: yOff, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5)
            enc.setBytes(&uK, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (w.outDim + 3) / 4, height: (B + 7) / 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if B <= 416 {
            let pso: MTLComputePipelineState
            switch w.bits {
            case 4: pso = psoQ4MMA32
            case 6: pso = psoQ6MMA32
            case 8: pso = psoQ8MMA32
            default: fatalError("Unsupported bits \(w.bits)")
            }
            var uB = UInt32(B), uN = UInt32(w.outDim), uK = UInt32(w.inDim)
            enc.setComputePipelineState(pso)
            bind(enc, w.weight, 0); bind(enc, w.sb, 1)
            enc.setBuffer(x, offset: xOff, index: 2)
            enc.setBuffer(y, offset: yOff, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5)
            enc.setBytes(&uK, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (B + 31) / 32, height: (w.outDim + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            let pso: MTLComputePipelineState
            switch w.bits {
            case 4: pso = psoQ4MMA64
            case 6: pso = psoQ6MMA64
            case 8: pso = psoQ8MMA64
            default: fatalError("Unsupported bits \(w.bits)")
            }
            var uB = UInt32(B), uN = UInt32(w.outDim), uK = UInt32(w.inDim)
            enc.setComputePipelineState(pso)
            bind(enc, w.weight, 0); bind(enc, w.sb, 1)
            enc.setBuffer(x, offset: xOff, index: 2)
            enc.setBuffer(y, offset: yOff, index: 3)
            enc.setBytes(&uB, length: 4, index: 4)
            enc.setBytes(&uN, length: 4, index: 5)
            enc.setBytes(&uK, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (B + 63) / 64, height: (w.outDim + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    private func encodeRMSNorm(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, xOff: Int = 0, w: TensorRef, y: MTLBuffer, B: Int) {
        var uD = UInt32(Self.D)
        var eps = Self.eps
        enc.setComputePipelineState(psoRMSNorm)
        enc.setBuffer(x, offset: xOff, index: 0)
        bind(enc, w, 1)
        enc.setBuffer(y, offset: 0, index: 2)
        enc.setBytes(&uD, length: 4, index: 3)
        enc.setBytes(&eps, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeRMSNormAddNext(
        _ enc: MTLComputeCommandEncoder,
        x: MTLBuffer, y: MTLBuffer,
        postW: TensorRef, nextW: TensorRef,
        h: MTLBuffer, B: Int
    ) {
        var eps = Self.eps
        enc.setComputePipelineState(psoRMSNormAddNext)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(y, offset: 0, index: 1)
        bind(enc, postW, 2)
        bind(enc, nextW, 3)
        enc.setBuffer(h, offset: 0, index: 4)
        enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    struct ForwardTrace {
        var hiddenEmbed: [Float] = []
        var hiddenLayers: [[Float]] = []
        var hiddenFinalNorm: [Float] = []
        var fullLogitsTopIds: [[Int]] = []
        var fullLogitsTopVals: [[Float]] = []
    }

    private func readBF16Slice(_ buf: MTLBuffer, count: Int) -> [Float] {
        let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count { out[i] = bf16ToF32(p[i]) }
        return out
    }

    /// Runs a chunk of B (1 <= B <= MAX_B) tokens through all 24 layers.
    /// When `captureLayers` is true, dispatches per-layer command buffers on the first chunk to snapshot hidden states.
    func forwardChunk(
        tokens: [Int],
        computeAllLogits: Bool = false,
        computeLastLogit: Bool = true,
        verifyAllLogits: Bool = false,
        commitConv: Bool = true,
        captureKPositions: Int = 0
    ) -> (greedyLast: Int, greedyAll: [Int], trace: ForwardTrace?) {
        let B = tokens.count
        precondition(B >= 1 && B <= Self.MAX_B)
        precondition(pos + B <= ctxCap, "Context overflow: pos=\(pos) B=\(B) ctxCap=\(ctxCap)")

        let tp = bufTokIds.contents().bindMemory(to: Int32.self, capacity: B)
        for i in 0..<B { tp[i] = Int32(tokens[i]) }

        if computeAllLogits {
            precondition(B <= Self.MAX_LOGITS_B, "computeAllLogits requires B <= \(Self.MAX_LOGITS_B)")
            if bufFullLogits == nil {
                bufFullLogits = device.makeBuffer(length: Self.MAX_LOGITS_B * Self.V * 2, options: .storageModeShared)!
            }
        }

        let capturing = captureKPositions > 0
        var trace = (capturing || computeAllLogits) ? ForwardTrace() : nil
        let capK = min(captureKPositions, B)

        var cb = queue.makeCommandBuffer()!
        var enc = cb.makeComputeCommandEncoder()!

        func flushAndSnapshot(into dst: inout [Float]) {
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            dst = readBF16Slice(bufX, count: capK * Self.D)
            cb = queue.makeCommandBuffer()!
            enc = cb.makeComputeCommandEncoder()!
        }

        // 1. Embedding lookup + initial layer 0 operator_norm
        var uD = UInt32(Self.D)
        enc.setComputePipelineState(psoEmbed)
        bind(enc, embed.weight, 0)
        bind(enc, embed.sb, 1)
        enc.setBuffer(bufTokIds, offset: 0, index: 2)
        enc.setBuffer(bufX, offset: 0, index: 3)
        enc.setBytes(&uD, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if capturing {
            flushAndSnapshot(into: &trace!.hiddenEmbed)
        }

        var uPos0 = UInt32(pos)
        var uB = UInt32(B)
        var uCommitConv: UInt32 = commitConv ? 1 : 0
        var eps = Self.eps

        encodeRMSNorm(enc, x: bufX, w: layers[0].opNorm, y: bufH, B: B)

        // 2. 24 Decoder Layers (bufH already holds opNorm on entry; fused post-norm+next-pre-norm on exit)
        for (li, layer) in layers.enumerated() {
            switch layer.kind {
            case .conv(let convIdx):
                encodeLinear(enc, layer.convInProj!, x: bufH, y: bufConvP, B: B)
                enc.setComputePipelineState(psoShortConv)
                enc.setBuffer(bufConvP, offset: 0, index: 0)
                enc.setBuffer(convStates[convIdx], offset: 0, index: 1)
                bind(enc, layer.convWeight!, 2)
                enc.setBuffer(bufAttnOut, offset: 0, index: 3)
                enc.setBytes(&uD, length: 4, index: 4)
                enc.setBytes(&uB, length: 4, index: 5)
                enc.setBytes(&uCommitConv, length: 4, index: 6)
                enc.setBuffer(convRollBufs[convIdx], offset: 0, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: Self.D / 256, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                encodeLinear(enc, layer.convOutProj!, x: bufAttnOut, y: bufSubOut, B: B)

            case .fullAttention(let attnIdx):
                encodeAttention(
                    enc, layer: layer,
                    invFreq: bufInvFreqFull,
                    kCache: fullKCaches[attnIdx],
                    vCache: fullVCaches[attnIdx],
                    kvCap: ctxCap,
                    windowSize: 0,
                    uPos0: &uPos0, eps: &eps, B: B
                )

            case .slidingAttention(_, let slideIdx):
                encodeAttention(
                    enc, layer: layer,
                    invFreq: bufInvFreqSlide,
                    kCache: slideKCaches[slideIdx],
                    vCache: slideVCaches[slideIdx],
                    kvCap: Self.slideCap,
                    windowSize: Self.slidingWindow,
                    uPos0: &uPos0, eps: &eps, B: B
                )
            }

            encodeRMSNormAddNext(enc, x: bufX, y: bufSubOut, postW: layer.postOpNorm, nextW: layer.ffnNorm, h: bufH, B: B)

            // MLP block
            if B == 1 {
                var uFFN = UInt32(Self.FFN), uDIn = UInt32(Self.D)
                enc.setComputePipelineState(psoQ4FFNSwiGLU)
                bind(enc, layer.w1.weight, 0); bind(enc, layer.w1.sb, 1)
                bind(enc, layer.w3.weight, 2); bind(enc, layer.w3.sb, 3)
                enc.setBuffer(bufH, offset: 0, index: 4)
                enc.setBuffer(bufActOut, offset: 0, index: 5)
                enc.setBytes(&uFFN, length: 4, index: 6)
                enc.setBytes(&uDIn, length: 4, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: (Self.FFN + 3) / 4, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                encodeLinear(enc, layer.w1, x: bufH, y: bufW1Out, B: B)
                encodeLinear(enc, layer.w3, x: bufH, y: bufW3Out, B: B)

                var uFFN = UInt32(Self.FFN)
                enc.setComputePipelineState(psoSwiGLU)
                enc.setBuffer(bufW1Out, offset: 0, index: 0)
                enc.setBuffer(bufW3Out, offset: 0, index: 1)
                enc.setBuffer(bufActOut, offset: 0, index: 2)
                enc.setBytes(&uFFN, length: 4, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (Self.FFN + 255) / 256, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            encodeLinear(enc, layer.w2, x: bufActOut, y: bufSubOut, B: B)
            let nextNormW = (li + 1 < layers.count) ? layers[li + 1].opNorm : embNorm
            encodeRMSNormAddNext(enc, x: bufX, y: bufSubOut, postW: layer.postFfnNorm, nextW: nextNormW, h: bufH, B: B)

            if capturing {
                var snap: [Float] = []
                flushAndSnapshot(into: &snap)
                trace!.hiddenLayers.append(snap)
            }
        }

        // 3. LM head (bufH already contains embNorm(X^{(24)})!)
        if computeAllLogits {
            if capturing {
                trace!.hiddenFinalNorm = readBF16Slice(bufH, count: capK * Self.D)
            }
            encodeLinear(enc, embed, x: bufH, y: bufFullLogits!, B: B)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        } else if verifyAllLogits && B >= 2 {
            var uV = UInt32(Self.V)
            var uH = UInt32(Self.D)
            var uBV = UInt32(B)
            var uNTG = UInt32(numLMHeadTG)
            enc.setComputePipelineState(B <= 4 ? psoLMHeadPartMaxWS4 : psoLMHeadPartMaxWS8)
            bind(enc, embed.weight, 0)
            bind(enc, embed.sb, 1)
            enc.setBuffer(bufH, offset: 0, index: 2)
            enc.setBuffer(bufPartVal, offset: 0, index: 3)
            enc.setBuffer(bufPartIdx, offset: 0, index: 4)
            enc.setBytes(&uV, length: 4, index: 5)
            enc.setBytes(&uH, length: 4, index: 6)
            enc.setBytes(&uBV, length: 4, index: 7)
            enc.setBytes(&uNTG, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: numLMHeadTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        } else if computeLastLogit || verifyAllLogits {
            var uV = UInt32(Self.V)
            var uH = UInt32(Self.D)
            var uNTG = UInt32(numLMHeadTG)
            enc.setComputePipelineState(psoLMHeadPartMax)
            bind(enc, embed.weight, 0)
            bind(enc, embed.sb, 1)
            enc.setBuffer(bufH, offset: (B - 1) * Self.D * 2, index: 2)
            enc.setBuffer(bufPartVal, offset: 0, index: 3)
            enc.setBuffer(bufPartIdx, offset: 0, index: 4)
            enc.setBytes(&uV, length: 4, index: 5)
            enc.setBytes(&uH, length: 4, index: 6)
            enc.setBytes(&uNTG, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: numLMHeadTG, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        } else {
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
        }

        pos += B

        if computeAllLogits {
            let lp = bufFullLogits!.contents().bindMemory(to: UInt16.self, capacity: B * Self.V)
            var topIdsAll: [[Int]] = []
            var topValsAll: [[Float]] = []
            var lastBestIdx = 0
            for row in 0..<B {
                let rPtr = lp + row * Self.V
                var bestVals = [Float](repeating: -Float.infinity, count: 20)
                var bestIds = [Int](repeating: 0, count: 20)
                var minIdx = 0
                var minVal: Float = -Float.infinity
                for v in 0..<Self.V {
                    let val = bf16ToF32(rPtr[v])
                    if val > minVal {
                        bestVals[minIdx] = val
                        bestIds[minIdx] = v
                        var mv = bestVals[0]
                        var mi = 0
                        for j in 1..<20 {
                            if bestVals[j] < mv { mv = bestVals[j]; mi = j }
                        }
                        minVal = mv
                        minIdx = mi
                    }
                }
                let sorted = (0..<20).sorted {
                    if bestVals[$0] != bestVals[$1] { return bestVals[$0] > bestVals[$1] }
                    return bestIds[$0] < bestIds[$1]
                }
                let sIds = sorted.map { bestIds[$0] }
                let sVals = sorted.map { bestVals[$0] }
                if computeAllLogits {
                    topIdsAll.append(sIds)
                    topValsAll.append(sVals)
                }
                if row == B - 1 { lastBestIdx = sIds[0] }
            }
            if computeAllLogits {
                trace!.fullLogitsTopIds = topIdsAll
                trace!.fullLogitsTopVals = topValsAll
            }
            return (lastBestIdx, [], trace)
        } else if verifyAllLogits || computeLastLogit {
            let nOut = verifyAllLogits ? B : 1
            let pv = bufPartVal.contents().bindMemory(to: Float.self, capacity: nOut * numLMHeadTG)
            let pi = bufPartIdx.contents().bindMemory(to: Int32.self, capacity: nOut * numLMHeadTG)
            var allBest: [Int] = []
            allBest.reserveCapacity(nOut)
            for t in 0..<nOut {
                let base = t * numLMHeadTG
                var bestV: Float = -Float.infinity
                var bestI = 0
                for i in 0..<numLMHeadTG {
                    if pv[base + i] > bestV { bestV = pv[base + i]; bestI = Int(pi[base + i]) }
                }
                allBest.append(bestI)
            }
            return (allBest.last!, allBest, trace)
        }
        return (0, [], trace)
    }

    private func encodeAttention(
        _ enc: MTLComputeCommandEncoder,
        layer: LFM3LayerRefs,
        invFreq: MTLBuffer,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        kvCap: Int,
        windowSize: Int,
        uPos0: inout UInt32,
        eps: inout Float,
        B: Int
    ) {
        encodeLinear(enc, layer.qProj!, x: bufH, y: bufQRaw, B: B)
        encodeLinear(enc, layer.kProj!, x: bufH, y: bufKRaw, B: B)
        encodeLinear(enc, layer.vProj!, x: bufH, y: bufVRaw, B: B)
        encodeLinear(enc, layer.gateProj!, x: bufH, y: bufGateRaw, B: B)

        var uKvCap = UInt32(kvCap)
        var uWin = UInt32(windowSize)

        enc.setComputePipelineState(psoAttnPrep)
        enc.setBuffer(bufQRaw, offset: 0, index: 0)
        enc.setBuffer(bufKRaw, offset: 0, index: 1)
        enc.setBuffer(bufVRaw, offset: 0, index: 2)
        bind(enc, layer.qNorm!, 3)
        bind(enc, layer.kNorm!, 4)
        enc.setBuffer(invFreq, offset: 0, index: 5)
        enc.setBuffer(bufQRot, offset: 0, index: 6)
        enc.setBuffer(kCache, offset: 0, index: 7)
        enc.setBuffer(vCache, offset: 0, index: 8)
        enc.setBytes(&uPos0, length: 4, index: 9)
        enc.setBytes(&uKvCap, length: 4, index: 10)
        enc.setBytes(&eps, length: 4, index: 11)
        enc.dispatchThreadgroups(MTLSize(width: Self.Hq + 2 * Self.Hkv, height: B, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        if B >= 9 {
            var uB = UInt32(B)
            enc.setComputePipelineState(psoAttnSDPAPrefill)
            enc.setBuffer(bufQRot, offset: 0, index: 0)
            enc.setBuffer(bufGateRaw, offset: 0, index: 1)
            enc.setBuffer(kCache, offset: 0, index: 2)
            enc.setBuffer(vCache, offset: 0, index: 3)
            enc.setBuffer(bufAttnOut, offset: 0, index: 4)
            enc.setBytes(&uPos0, length: 4, index: 5)
            enc.setBytes(&uB, length: 4, index: 6)
            enc.setBytes(&uKvCap, length: 4, index: 7)
            enc.setBytes(&uWin, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: Self.Hq, height: (B + 15) / 16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(psoAttnSDPA)
            enc.setBuffer(bufQRot, offset: 0, index: 0)
            enc.setBuffer(bufGateRaw, offset: 0, index: 1)
            enc.setBuffer(kCache, offset: 0, index: 2)
            enc.setBuffer(vCache, offset: 0, index: 3)
            enc.setBuffer(bufAttnOut, offset: 0, index: 4)
            enc.setBytes(&uPos0, length: 4, index: 5)
            enc.setBytes(&uKvCap, length: 4, index: 6)
            enc.setBytes(&uWin, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: Self.Hq, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        encodeLinear(enc, layer.oProj!, x: bufAttnOut, y: bufSubOut, B: B)
    }

    func prefill(tokens: [Int]) -> (firstTok: Int, ms: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        var idx = 0
        var firstTok = 0
        while idx < tokens.count {
            let end = min(idx + Self.MAX_B, tokens.count)
            let isLast = (end == tokens.count)
            let chunk = Array(tokens[idx..<end])
            let (g, _, _) = forwardChunk(tokens: chunk, computeAllLogits: false, computeLastLogit: isLast)
            if isLast { firstTok = g }
            idx = end
        }
        return (firstTok, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
    }

    func greedyGenerate(promptTokens: [Int], maxTokens: Int = 256) -> (generated: [Int], prefillMs: Double, decodeMs: Double) {
        reset()
        let (firstTok, pfMs) = prefill(tokens: promptTokens)
        let td0 = CFAbsoluteTimeGetCurrent()
        var out: [Int] = [firstTok]
        var cur = firstTok
        while cur != Self.eosId && out.count < maxTokens {
            let (nxt, _, _) = forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
            out.append(nxt)
            cur = nxt
        }
        let decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
        return (out, pfMs, decMs)
    }

    /// Drafts up to `maxDraft` continuation tokens by matching the longest/most-recent n-gram suffix
    /// of `history` against earlier positions in `history` (prompt + prior output).
    func draftPromptLookup(history: [Int], maxDraft: Int = 7) -> [Int] {
        let len = history.count
        guard len >= 2, maxDraft > 0 else { return [] }
        let maxN = min(5, len - 1)
        for n in stride(from: maxN, through: 2, by: -1) {
            let patStart = len - n
            var i = patStart - 1
            while i >= 0 {
                var eq = true
                for k in 0..<n {
                    if history[i + k] != history[patStart + k] {
                        eq = false
                        break
                    }
                }
                if eq {
                    let avail = len - (i + n)
                    if avail > 0 {
                        // Adaptive horizon: longer n-gram match => draft up to maxDraft (7, B=8);
                        // 2-gram match => cap at 3 drafts (B=4, 19.5 ms) to limit mismatch cost.
                        let cap = (n >= 3) ? maxDraft : min(maxDraft, 3)
                        let limit = min(cap, avail)
                        var draft: [Int] = []
                        draft.reserveCapacity(limit)
                        for j in 0..<limit {
                            let tok = history[i + n + j]
                            draft.append(tok)
                            if tok == Self.eosId { break }
                        }
                        return draft
                    }
                }
                i -= 1
            }
        }
        return []
    }

    struct SpeculativeResult {
        let generated: [Int]
        let prefillMs: Double
        let decodeMs: Double
        let cachedPrefixLen: Int
        let draftProposed: Int
        let draftAccepted: Int
        let verifySteps: Int
    }

    /// Greedy generation with prompt-lookup speculative drafting and exact O(1) state rollback:
    /// - Full attention (6 layers): rewind `pos = pos0 + accepted`
    /// - Sliding attention (5 layers): `slideCap = 1024 >= 256 + 8` prevents overwriting live window entries; rewind `pos`
    /// - Short conv (13 layers): `convRollBufs` saves `[6 + B, D]` `u_tilde` so rows `accepted ..< accepted+6` commit directly
    func greedyGenerateSpeculative(
        promptTokens: [Int],
        prefixTokens: [Int]? = nil,
        maxTokens: Int = 256,
        maxDraft: Int = LFM3Engine.maxSpecDraft,
        onToken: ((Int) -> Void)? = nil
    ) -> SpeculativeResult {
        let (firstTok, pfMs, cachedLen) = prefillWithPrefixCache(fullTokens: promptTokens, prefixTokens: prefixTokens)
        let td0 = CFAbsoluteTimeGetCurrent()
        var generated: [Int] = [firstTok]
        var history: [Int] = promptTokens + [firstTok]
        var cur = firstTok
        if cur != Self.eosId { onToken?(cur) }
        var totalDrafted = 0
        var totalAccepted = 0
        var steps = 0

        let convStateBytes = Self.convStateLen * Self.D * 2
        let userStart = prefixTokens?.count ?? 0
        let drafter = RunbareLookupDrafter(promptTokens: promptTokens, userStart: userStart, eosId: Self.eosId, maxDraft: maxDraft)
        while cur != Self.eosId && generated.count < maxTokens {
            steps += 1
            let rem = maxTokens - generated.count
            let ctxRem = ctxCap - pos
            let draftLimit = min(maxDraft, rem - 1, ctxRem - 1)
            let draft = draftLimit > 0 ? drafter.draft(history: history, generatedCount: generated.count, limit: draftLimit) : []

            if draft.isEmpty {
                let (nxt, _, _) = forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true, commitConv: true)
                generated.append(nxt)
                history.append(nxt)
                cur = nxt
                if nxt != Self.eosId { onToken?(nxt) }
                continue
            }

            totalDrafted += draft.count
            let pos0 = pos
            let batch = [cur] + draft
            let (_, preds, _) = forwardChunk(
                tokens: batch,
                computeAllLogits: false,
                computeLastLogit: false,
                verifyAllLogits: true,
                commitConv: false
            )

            var a = 0
            var stoppedAtEOS = false
            while a < draft.count && preds[a] == draft[a] {
                let tok = draft[a]
                generated.append(tok)
                history.append(tok)
                a += 1
                if tok == Self.eosId {
                    stoppedAtEOS = true
                    break
                }
                onToken?(tok)
            }
            totalAccepted += a

            let accepted: Int
            if stoppedAtEOS {
                accepted = a
                cur = Self.eosId
            } else {
                let nextTok = preds[a]
                generated.append(nextTok)
                history.append(nextTok)
                cur = nextTok
                if nextTok != Self.eosId { onToken?(nextTok) }
                accepted = a + 1
            }
            drafter.recordOutcome(proposed: draft.count, accepted: a, acceptedCountTotal: accepted)

            pos = pos0 + accepted
            let rollOff = accepted * Self.D * 2
            for convIdx in 0..<13 {
                memcpy(convStates[convIdx].contents(), convRollBufs[convIdx].contents().advanced(by: rollOff), convStateBytes)
            }
        }

        let decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
        return SpeculativeResult(
            generated: generated,
            prefillMs: pfMs,
            decodeMs: decMs,
            cachedPrefixLen: cachedLen,
            draftProposed: totalDrafted,
            draftAccepted: totalAccepted,
            verifySteps: steps
        )
    }
}

// ============================================================================
// 5. Golden Verification Test Suite
// ============================================================================
func runGoldenTest(engine: LFM3Engine, tokenizer: LFM3Tokenizer, goldenDir: String) throws {
    let manifestPath = (goldenDir as NSString).appendingPathComponent("manifest.json")
    let manifestData = try Data(contentsOf: URL(fileURLWithPath: manifestPath))
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
    let prompts = manifest["prompts"] as! [[String: Any]]
    let maxNew = (manifest["max_new_tokens"] as? Int) ?? 256

    var allPassed = true
    for entry in prompts {
        let pid = entry["id"] as! String
        let rendered = entry["rendered_prompt"] as! String
        let expectedText = entry["greedy_text"] as! String
        let files = entry["files"] as! [String: String]

        func gPath(_ key: String) -> String {
            return (goldenDir as NSString).appendingPathComponent(files[key]!)
        }

        let gTokIds = try NpyArray.load(path: gPath("token_ids")).asInt32()
        let gEmbed = try NpyArray.load(path: gPath("hidden_embed")).asFloat32()
        let gLayersArr = try NpyArray.load(path: gPath("hidden_layers"))
        let gLayers = gLayersArr.asFloat32()
        let gFinal = try NpyArray.load(path: gPath("hidden_final_norm")).asFloat32()
        let gTopIds = try NpyArray.load(path: gPath("logits_top20_ids")).asInt32()
        let gTopVals = try NpyArray.load(path: gPath("logits_top20_vals")).asFloat32()
        let gGreedy = try NpyArray.load(path: gPath("greedy_ids")).asInt32()

        // 1. Tokenizer check
        let encoded = tokenizer.encode(rendered)
        if encoded != gTokIds {
            print("[FAIL] \(pid): token_ids mismatch! ours=\(encoded.count) golden=\(gTokIds.count)")
            for idx in 0..<min(encoded.count, gTokIds.count) {
                if encoded[idx] != gTokIds[idx] {
                    print("  first diff at \(idx): ours=\(encoded[idx]) golden=\(gTokIds[idx])")
                    break
                }
            }
            allPassed = false
            continue
        }

        // 2. Prefill with hidden-state trace + full top20 logits
        engine.reset()
        let capK = min(8, gTokIds.count)
        var trace = LFM3Engine.ForwardTrace()
        var allTopIds: [[Int]] = []
        var allTopVals: [[Float]] = []
        var lastTok = 0

        let t0 = CFAbsoluteTimeGetCurrent()
        var idx = 0
        while idx < gTokIds.count {
            let end = min(idx + LFM3Engine.MAX_LOGITS_B, gTokIds.count)
            let chunk = Array(gTokIds[idx..<end])
            let isFirst = (idx == 0)
            let (g, _, tr) = engine.forwardChunk(
                tokens: chunk,
                computeAllLogits: true,
                computeLastLogit: true,
                captureKPositions: isFirst ? capK : 0
            )
            if let tr = tr {
                if isFirst { trace = tr }
                allTopIds.append(contentsOf: tr.fullLogitsTopIds)
                allTopVals.append(contentsOf: tr.fullLogitsTopVals)
            }
            lastTok = g
            idx = end
        }
        let pfMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        func maxDiffAndRel(_ a: [Float], _ b: [Float]) -> (abs: Float, rel: Float) {
            var md: Float = 0, ma: Float = 0
            for i in 0..<a.count {
                let d = abs(a[i] - b[i])
                if d > md { md = d }
                let av = abs(b[i])
                if av > ma { ma = av }
            }
            return (md, md / max(ma, 1e-8))
        }

        let (embAbs, _) = maxDiffAndRel(trace.hiddenEmbed, gEmbed)
        var worstLayer = -1
        var worstRel: Float = 0
        var worstAbs: Float = 0
        let layerStride = capK * LFM3Engine.D
        var layerRels: [String] = []
        for l in 0..<24 {
            let gSlice = Array(gLayers[(l * layerStride)..<((l + 1) * layerStride)])
            let (la, lr) = maxDiffAndRel(trace.hiddenLayers[l], gSlice)
            layerRels.append(String(format: "L%02d=%.4f", l, lr))
            if lr > worstRel {
                worstRel = lr
                worstAbs = la
                worstLayer = l
            }
        }
        let (_, finRel) = maxDiffAndRel(trace.hiddenFinalNorm, gFinal)

        // Check logits top-20 vals on first chunk positions
        var maxLogitDiff: Float = 0
        for p in 0..<allTopIds.count {
            for r in 0..<20 {
                let gId = gTopIds[p * 20 + r]
                let gVal = gTopVals[p * 20 + r]
                if let matchIdx = allTopIds[p].firstIndex(of: gId) {
                    maxLogitDiff = max(maxLogitDiff, abs(allTopVals[p][matchIdx] - gVal))
                }
            }
        }

        // 3. Greedy decode continuation
        let td0 = CFAbsoluteTimeGetCurrent()
        var gen: [Int] = [lastTok]
        var cur = lastTok
        while cur != LFM3Engine.eosId && gen.count < maxNew {
            let (nxt, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
            gen.append(nxt)
            cur = nxt
        }
        let decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
        let genText = tokenizer.decode(gen, skipSpecialTokens: true)

        let greedyMatch = (gen == gGreedy)
        let textMatch = (genText == expectedText)
        let hiddenOk = (embAbs == 0.0) && (worstRel < 0.025) && (finRel < 0.02)
        let ok = greedyMatch && textMatch && hiddenOk

        let status = ok ? "PASS" : "FAIL"
        print(String(format: "[%@] %-25s T=%3d gen=%3d | emb=%.1e worstL=%02d rel=%.4f(abs=%.4f) finRel=%.4f logitDiff=%.3f | greedy=%@ text=%@ | pf=%.1fms dec=%.1fms",
                     status, (pid as NSString).utf8String!, gTokIds.count, gen.count,
                     embAbs, worstLayer, worstRel, worstAbs, finRel, maxLogitDiff,
                     greedyMatch ? "EXACT" : "DIFF", textMatch ? "EXACT" : "DIFF",
                     pfMs, decMs))

        if !hiddenOk {
            print("  layers: " + layerRels.joined(separator: " "))
        }
        if !greedyMatch {
            for j in 0..<min(gen.count, gGreedy.count) {
                if gen[j] != gGreedy[j] {
                    print("  first greedy diff at output token \(j): ours=\(gen[j]) (\(tokenizer.decode([gen[j]], skipSpecialTokens: false))) golden=\(gGreedy[j]) (\(tokenizer.decode([gGreedy[j]], skipSpecialTokens: false)))")
                    break
                }
            }
        }
        if !ok { allPassed = false }
    }

    if !allPassed {
        throw NSError(domain: "lfm3", code: 99, userInfo: [NSLocalizedDescriptionKey: "Golden verification failed"])
    }
    print("ALL 6 GOLDEN PROMPTS PASSED (tokens, 24-layer bf16 hidden states, and greedy continuations exact)!")

    // 4. Verify prefix cache exactness across all 6 prompts
    let promptsJsonPath = ((goldenDir as NSString).deletingLastPathComponent as NSString).appendingPathComponent("prompts.json")
    if FileManager.default.fileExists(atPath: promptsJsonPath) {
        let pData = try Data(contentsOf: URL(fileURLWithPath: promptsJsonPath))
        let pList = try JSONSerialization.jsonObject(with: pData) as! [[String: Any]]
        for pEntry in pList {
            let pid = pEntry["id"] as! String
            let sysStr = pEntry["system"] as! String
            let usrStr = pEntry["user"] as! String
            let fullToks = tokenizer.encode(tokenizer.formatChat(system: sysStr, user: usrStr))
            let sysToks = tokenizer.encode(tokenizer.formatSystemPrefix(system: sysStr))
            let gGreedy = try NpyArray.load(path: (goldenDir as NSString).appendingPathComponent("\(pid)/greedy_ids.npy")).asInt32()

            let (firstTok, pfMs, cachedLen) = engine.prefillWithPrefixCache(fullTokens: fullToks, prefixTokens: sysToks)
            let td0 = CFAbsoluteTimeGetCurrent()
            var gen: [Int] = [firstTok]
            var cur = firstTok
            while cur != LFM3Engine.eosId && gen.count < maxNew {
                let (nxt, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
                gen.append(nxt)
                cur = nxt
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
            if gen != gGreedy {
                throw NSError(domain: "lfm3", code: 98, userInfo: [NSLocalizedDescriptionKey: "Prefix-cache greedy mismatch on \(pid)"])
            }
            print(String(format: "[PASS-PREFIX-CACHE] %-25s T=%3d cached=%2d new=%3d | pf=%.1fms dec=%.1fms | greedy=EXACT",
                         (pid as NSString).utf8String!, fullToks.count, cachedLen, fullToks.count - cachedLen, pfMs, decMs))

            let spec = engine.greedyGenerateSpeculative(promptTokens: fullToks, prefixTokens: sysToks, maxTokens: maxNew)
            if spec.generated != gGreedy {
                for j in 0..<min(spec.generated.count, gGreedy.count) {
                    if spec.generated[j] != gGreedy[j] {
                        print("  [SPEC-DIFF] \(pid) first diff at \(j): ours=\(spec.generated[j]) golden=\(gGreedy[j])")
                        break
                    }
                }
                throw NSError(domain: "lfm3", code: 97, userInfo: [NSLocalizedDescriptionKey: "Speculative decode mismatch on \(pid) (ours=\(spec.generated.count) golden=\(gGreedy.count))"])
            }
            let accPct = spec.draftProposed > 0 ? 100.0 * Double(spec.draftAccepted) / Double(spec.draftProposed) : 0.0
            let effTokS = spec.generated.count > 1 ? Double(spec.generated.count - 1) / max(spec.decodeMs / 1000.0, 1e-6) : 0.0
            print(String(format: "[PASS-SPEC]         %-25s T=%3d gen=%3d | pf=%.1fms dec=%.1fms (%.1f tok/s) | steps=%2d drafted=%3d acc=%3d (%.0f%%) | greedy=EXACT",
                         (pid as NSString).utf8String!, fullToks.count, spec.generated.count,
                         spec.prefillMs, spec.decodeMs, effTokS,
                         spec.verifySteps, spec.draftProposed, spec.draftAccepted, accPct))
        }
    }
}

// ============================================================================
// 6. CLI Entrypoint
// ============================================================================
func runCLI() throws {
        let args = CommandLine.arguments

        var modelPath = ""
        var tokPath = ""
        var metallibPath = ""
        var systemPrompt = "You are a helpful, concise assistant."
        var userPrompt = ""
        var tokenIdsStr = ""
        var maxTokens = 256
        var ctxCap = 4096
        var goldenDir = ""
        var benchN = 0
        var useSpec = true
        var serveMode = false
        var unixSockPath = ""

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--model":      i += 1; modelPath = args[i]
            case "--tokenizer":  i += 1; tokPath = args[i]
            case "--metallib":   i += 1; metallibPath = args[i]
            case "--system":     i += 1; systemPrompt = args[i]
            case "--prompt":     i += 1; userPrompt = args[i]
            case "--token-ids":  i += 1; tokenIdsStr = args[i]
            case "--max-tokens": i += 1; maxTokens = Int(args[i]) ?? 256
            case "--ctx":        i += 1; ctxCap = Int(args[i]) ?? 4096
            case "--test-golden": i += 1; goldenDir = args[i]
            case "--bench":      i += 1; benchN = Int(args[i]) ?? 512
            case "--no-spec":    useSpec = false
            case "--serve":      serveMode = true
            case "--unix-sock":  i += 1; unixSockPath = args[i]
            default: break
            }
            i += 1
        }

        if modelPath.isEmpty {
            fputs("Usage: runbare-lfm3-metal --model <model_dir_or_safetensors> [--tokenizer <tokenizer.json>] [--metallib <lfm3.metallib>] [--ctx 4096] [--no-spec] [--unix-sock <path> | --bench 512 | --prompt <text>]\n", stderr)
            exit(1)
        }

        let fm = FileManager.default
        var isDir: ObjCBool = false
        let stPath: String
        let modelDir: String
        if fm.fileExists(atPath: modelPath, isDirectory: &isDir), isDir.boolValue {
            modelDir = modelPath
            stPath = (modelDir as NSString).appendingPathComponent("model.safetensors")
        } else {
            stPath = modelPath
            modelDir = (modelPath as NSString).deletingLastPathComponent
        }
        if tokPath.isEmpty {
            tokPath = (modelDir as NSString).appendingPathComponent("tokenizer.json")
        }

        let tBoot = CFAbsoluteTimeGetCurrent()
        let engine = try LFM3Engine(safetensorsPath: stPath, metallibPath: metallibPath, ctxCap: ctxCap)
        let tokenizer = try LFM3Tokenizer(path: tokPath)
        let bootMs = (CFAbsoluteTimeGetCurrent() - tBoot) * 1000.0
        fputs(String(format: "[runbare-lfm3-metal] Booted %.2f MiB safetensors on %@ in %.1f ms (ctx=%d)\n",
                     Double(engine.store.dataBytes) / 1048576.0, engine.device.name, bootMs, ctxCap), stderr)

        if !goldenDir.isEmpty {
            try runGoldenTest(engine: engine, tokenizer: tokenizer, goldenDir: goldenDir)
            return
        }

        if !unixSockPath.isEmpty {
            engine.reset()
            _ = engine.prefill(tokens: [1, 2])
            engine.reset()
            try runLFM3UnixIPCServer(engine: engine, tokenizer: tokenizer, sockPath: unixSockPath, useSpec: useSpec)
            return
        }

        if serveMode {
            // Warm up Metal PSOs and shared buffers before accepting requests
            engine.reset()
            _ = engine.prefill(tokens: [1, 2])
            engine.reset()

            var sysTokCache: [String: [Int]] = [:]
            while let rawLine = readLine(strippingNewline: true) {
                let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                guard let reqData = trimmed.data(using: .utf8),
                      let req = try? JSONSerialization.jsonObject(with: reqData) as? [String: Any] else {
                    fputs("[lfm3-vm] Invalid JSON request line\n", stderr)
                    continue
                }
                let sys = (req["system"] as? String) ?? systemPrompt
                let usr = (req["user"] as? String) ?? ""
                let reqMax = (req["max_tokens"] as? Int) ?? maxTokens

                let promptTokens = tokenizer.encode(tokenizer.formatChat(system: sys, user: usr))
                let sysTokens: [Int]
                if let cached = sysTokCache[sys] {
                    sysTokens = cached
                } else {
                    let s = tokenizer.encode(tokenizer.formatSystemPrefix(system: sys))
                    sysTokCache[sys] = s
                    sysTokens = s
                }

                let text: String
                let outCount: Int
                let pfMs: Double
                let decMs: Double

                if reqMax <= 0 {
                    text = ""
                    outCount = 0
                    pfMs = 0.0
                    decMs = 0.0
                } else if useSpec {
                    let res = engine.greedyGenerateSpeculative(
                        promptTokens: promptTokens,
                        prefixTokens: sysTokens,
                        maxTokens: reqMax
                    )
                    text = tokenizer.decode(res.generated, skipSpecialTokens: true)
                    outCount = res.generated.count
                    pfMs = res.prefillMs
                    decMs = res.decodeMs
                } else {
                    let (firstTok, pMs, _) = engine.prefillWithPrefixCache(fullTokens: promptTokens, prefixTokens: sysTokens)
                    let td0 = CFAbsoluteTimeGetCurrent()
                    var gen: [Int] = [firstTok]
                    var cur = firstTok
                    while cur != LFM3Engine.eosId && gen.count < reqMax {
                        let (nxt, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
                        gen.append(nxt)
                        cur = nxt
                    }
                    decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
                    pfMs = pMs
                    outCount = gen.count
                    text = tokenizer.decode(gen, skipSpecialTokens: true)
                }

                let resp: [String: Any] = [
                    "text": text,
                    "prompt_tokens": promptTokens.count,
                    "output_tokens": outCount,
                    "prefill_ms": round(pfMs * 1000.0) / 1000.0,
                    "decode_ms": round(decMs * 1000.0) / 1000.0
                ]
                let respData = try JSONSerialization.data(withJSONObject: resp, options: [.sortedKeys])
                if let jsonLine = String(data: respData, encoding: .utf8) {
                    print(jsonLine)
                    fflush(stdout)
                }
            }
            return
        }

        if benchN > 0 {
            let benchTokens = (0..<benchN).map { 100 + ($0 % 5000) }
            // Warmup once
            engine.reset()
            _ = engine.prefill(tokens: Array(benchTokens.prefix(min(32, benchN))))
            for n in [395, 512, 1024, 1500] where n <= benchN && n <= ctxCap {
                let toks = (0..<n).map { 100 + ($0 % 5000) }
                var times: [Double] = []
                for _ in 0..<3 {
                    engine.reset()
                    let (_, ms) = engine.prefill(tokens: toks)
                    times.append(ms)
                }
                let med = times.sorted()[1]
                print(String(format: "[bench-prefill] T=%4d median=%.2f ms (%.1f tok/s)", n, med, Double(n) / (med * 1e-3)))
            }
            // Benchmark B=1 decode
            engine.reset()
            var (cur, _) = engine.prefill(tokens: Array(benchTokens.prefix(min(64, benchN))))
            for _ in 0..<10 {
                (cur, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
            }
            let decSteps = 64
            let td0 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<decSteps {
                (cur, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
            }
            let decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
            print(String(format: "[bench-decode] %d steps in %.2f ms (%.2f ms/tok, %.1f tok/s)",
                         decSteps, decMs, decMs / Double(decSteps), Double(decSteps) / (decMs * 1e-3)))
            for vb in [1, 2, 4, 8] {
                let vToks = Array(repeating: cur, count: vb)
                let savedPos = engine.pos
                var vNoLM: [Double] = [], vFull: [Double] = []
                for _ in 0..<5 {
                    engine.pos = savedPos
                    let t0 = CFAbsoluteTimeGetCurrent()
                    _ = engine.forwardChunk(tokens: vToks, computeAllLogits: false, computeLastLogit: false, verifyAllLogits: false, commitConv: false)
                    vNoLM.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
                    engine.pos = savedPos
                    let t1 = CFAbsoluteTimeGetCurrent()
                    _ = engine.forwardChunk(tokens: vToks, computeAllLogits: false, computeLastLogit: (vb == 1), verifyAllLogits: (vb > 1), commitConv: false)
                    vFull.append((CFAbsoluteTimeGetCurrent() - t1) * 1000.0)
                }
                engine.pos = savedPos
                let mNoLM = vNoLM.sorted()[2], mFull = vFull.sorted()[2]
                print(String(format: "[bench-verify] B=%d full=%.2f ms (24L=%.2f ms, lm_head=%.2f ms)", vb, mFull, mNoLM, mFull - mNoLM))
            }
            return
        }

        let promptTokens: [Int]
        let prefixTokens: [Int]?
        if !tokenIdsStr.isEmpty {
            promptTokens = tokenIdsStr.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            prefixTokens = nil
        } else {
            let formatted = tokenizer.formatChat(system: systemPrompt, user: userPrompt)
            promptTokens = tokenizer.encode(formatted)
            prefixTokens = tokenizer.encode(tokenizer.formatSystemPrefix(system: systemPrompt))
        }

        if useSpec {
            let spec = engine.greedyGenerateSpeculative(promptTokens: promptTokens, prefixTokens: prefixTokens, maxTokens: maxTokens)
            let outText = tokenizer.decode(spec.generated, skipSpecialTokens: true)
            print(outText)
            let decGen = max(0, spec.generated.count - 1)
            fputs(String(format: "[lfm3-vm] prompt=%d (cached=%d, %.1f ms, %.1f tok/s) | output=%d (%.1f ms, %.1f tok/s, spec=%d/%d in %d steps)\n",
                         promptTokens.count, spec.cachedPrefixLen, spec.prefillMs, Double(promptTokens.count) / max(spec.prefillMs / 1000.0, 1e-6),
                         spec.generated.count, spec.decodeMs, decGen > 0 ? Double(decGen) / max(spec.decodeMs / 1000.0, 1e-6) : 0.0,
                         spec.draftAccepted, spec.draftProposed, spec.verifySteps), stderr)
        } else {
            let (genIds, pfMs, decMs) = engine.greedyGenerate(promptTokens: promptTokens, maxTokens: maxTokens)
            let outText = tokenizer.decode(genIds, skipSpecialTokens: true)
            print(outText)
            let decGen = max(0, genIds.count - 1)
            fputs(String(format: "[lfm3-vm] prompt=%d (%.1f ms, %.1f tok/s) | output=%d (%.1f ms, %.1f tok/s)\n",
                         promptTokens.count, pfMs, Double(promptTokens.count) / max(pfMs / 1000.0, 1e-6),
                         genIds.count, decMs, decGen > 0 ? Double(decGen) / max(decMs / 1000.0, 1e-6) : 0.0), stderr)
        }
}

@main
struct LFM3Main {
    static func main() throws {
        try runCLI()
    }
}
