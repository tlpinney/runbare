import Foundation
import Metal
import Darwin

// ============================================================================
// runbare Universal Open-Source GGUF Metal Engine (`bare-shim-gguf`)
// Zero-copy mmap GGUF inference on Apple Silicon Unified Memory.
// Supports: llama (Llama 3/3.1/3.2, Mistral), qwen2 (Qwen 2.5), qwen3.
// ============================================================================

struct CLIOptions {
    var modelPath = ""
    var modelId = "gguf-local"
    var host = "127.0.0.1"
    var port: UInt16 = 0
    var maxSeqLen = 8192
    var prompt = ""
    var maxTokens = 128
    var temperature: Float = 0.0
    var seed: UInt64 = 42
}

func parseArgs() -> CLIOptions {
    var opt = CLIOptions()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        switch args[i] {
        case "-m", "--model": i += 1; if i < args.count { opt.modelPath = args[i] }
        case "--model-id":    i += 1; if i < args.count { opt.modelId = args[i] }
        case "--host":        i += 1; if i < args.count { opt.host = args[i] }
        case "--port", "--serve":
            i += 1; if i < args.count, let p = UInt16(args[i]) { opt.port = p }
        case "-c", "--ctx":
            i += 1; if i < args.count, let c = Int(args[i]) { opt.maxSeqLen = max(512, min(32768, c)) }
        case "-p", "--prompt": i += 1; if i < args.count { opt.prompt = args[i] }
        case "-n", "--max-tokens":
            i += 1; if i < args.count, let n = Int(args[i]) { opt.maxTokens = max(1, n) }
        case "-t", "--temp":
            i += 1; if i < args.count, let t = Float(args[i]) { opt.temperature = t }
        case "-s", "--seed":
            i += 1; if i < args.count, let s = UInt64(args[i]) { opt.seed = s }
        default: break
        }
        i += 1
    }
    if opt.modelPath.isEmpty {
        fputs("usage: bare-shim-gguf --model <path.gguf> [--port <p>] [--model-id <id>] [--ctx <n>] [--prompt <text>]\n", stderr)
        exit(1)
    }
    return opt
}

// ----------------------------------------------------------------------------
// 1. Zero-copy mmap GGUF Reader + Byte-Level BPE Tokenizer
// ----------------------------------------------------------------------------
struct TensorDesc {
    let dims: [Int]
    let ggmlType: UInt32
    let absOffset: Int
}

struct ModelConfig {
    let arch: String
    let nLayers: Int
    let dim: Int
    let ffDim: Int
    let nHead: Int
    let nHeadKV: Int
    let headDim: Int
    let qDim: Int
    let kvDim: Int
    let vocabSize: Int
    let freqBase: Float
    let rmsEps: Float
    let neoxRope: Bool
}

final class GGUFFile {
    let fd: Int32
    let fileSize: Int
    let mappedSize: Int
    let basePtr: UnsafeMutableRawPointer
    let config: ModelConfig
    let tensors: [String: TensorDesc]

    // Tokenizer state
    let tokens: [String]
    let tokenToId: [String: UInt32]
    let mergeRanks: [String: Int]
    let bosId: UInt32
    let eosIds: Set<UInt32>
    let isLlama3Chat: Bool
    let byteToUnicode: [UInt8: Character]
    let unicodeToByte: [UnicodeScalar: UInt8]
    let preTokenizerRegex: NSRegularExpression

    init(path: String) {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            fputs("[gguf-metal] cannot open '\(path)'\n", stderr); exit(1)
        }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size > 32 else {
            close(fd); fputs("[gguf-metal] invalid file '\(path)'\n", stderr); exit(1)
        }
        self.fd = fd
        self.fileSize = Int(st.st_size)
        let pageSize = Int(getpagesize())
        self.mappedSize = (self.fileSize + pageSize - 1) & ~(pageSize - 1)

        let ptr = mmap(nil, self.mappedSize, PROT_READ, MAP_PRIVATE, fd, 0)
        guard ptr != MAP_FAILED, let validPtr = ptr else {
            close(fd); fputs("[gguf-metal] mmap failed for '\(path)'\n", stderr); exit(1)
        }
        self.basePtr = validPtr

        // Binary cursor
        let raw = UnsafeRawPointer(validPtr)
        var pos = 0
        func rU8() -> UInt8 { let v = raw.loadUnaligned(fromByteOffset: pos, as: UInt8.self); pos += 1; return v }
        func rU32() -> UInt32 { let v = raw.loadUnaligned(fromByteOffset: pos, as: UInt32.self); pos += 4; return v }
        func rI32() -> Int32 { let v = raw.loadUnaligned(fromByteOffset: pos, as: Int32.self); pos += 4; return v }
        func rF32() -> Float { let v = raw.loadUnaligned(fromByteOffset: pos, as: Float.self); pos += 4; return v }
        func rU64() -> UInt64 { let v = raw.loadUnaligned(fromByteOffset: pos, as: UInt64.self); pos += 8; return v }
        func rStr() -> String {
            let n = Int(rU64())
            let buf = UnsafeBufferPointer(start: raw.advanced(by: pos).assumingMemoryBound(to: UInt8.self), count: n)
            pos += n
            return String(decoding: buf, as: UTF8.self)
        }
        func skipVal(_ t: UInt32) {
            switch t {
            case 0, 1, 7: pos += 1
            case 2, 3: pos += 2
            case 4, 5, 6: pos += 4
            case 10, 11, 12: pos += 8
            case 8: let n = Int(rU64()); pos += n
            case 9:
                let et = rU32(); let cnt = Int(rU64())
                switch et {
                case 0, 1, 7: pos += cnt
                case 2, 3: pos += cnt * 2
                case 4, 5, 6: pos += cnt * 4
                case 10, 11, 12: pos += cnt * 8
                default: for _ in 0..<cnt { skipVal(et) }
                }
            default: break
            }
        }

        let magic = rU32()
        guard magic == 0x46554747 else {
            fputs("[gguf-metal] not a GGUF file: '\(path)'\n", stderr); exit(1)
        }
        let version = rU32()
        guard version == 2 || version == 3 else {
            fputs("[gguf-metal] unsupported GGUF version \(version)\n", stderr); exit(1)
        }
        let nTensors = Int(rU64())
        let nKV = Int(rU64())

        var arch = "llama"
        var nLayers = 0, dim = 0, ffDim = 0, nHead = 0, nHeadKV = 0, keyLen = 0
        var freqBase: Float = 10000.0
        var rmsEps: Float = 1e-5
        var alignment = 32
        var bosId: UInt32 = 1
        var eosId: UInt32 = 2
        var toks: [String] = []
        var merges: [String] = []

        for _ in 0..<nKV {
            let k = rStr()
            let t = rU32()
            if k == "general.architecture" && t == 8 {
                arch = rStr()
            } else if k == "general.alignment" && t == 4 {
                alignment = Int(rU32())
            } else if k.hasSuffix(".block_count") && t == 4 {
                nLayers = Int(rU32())
            } else if k.hasSuffix(".embedding_length") && t == 4 {
                dim = Int(rU32())
            } else if k.hasSuffix(".feed_forward_length") && t == 4 {
                ffDim = Int(rU32())
            } else if k.hasSuffix(".attention.head_count") && t == 4 {
                nHead = Int(rU32())
            } else if k.hasSuffix(".attention.head_count_kv") && t == 4 {
                nHeadKV = Int(rU32())
            } else if k.hasSuffix(".attention.key_length") && t == 4 {
                keyLen = Int(rU32())
            } else if k.hasSuffix(".rope.freq_base") && t == 6 {
                freqBase = rF32()
            } else if k.hasSuffix(".attention.layer_norm_rms_epsilon") && t == 6 {
                rmsEps = rF32()
            } else if k == "tokenizer.ggml.bos_token_id" && t == 4 {
                bosId = rU32()
            } else if k == "tokenizer.ggml.eos_token_id" && t == 4 {
                eosId = rU32()
            } else if k == "tokenizer.ggml.tokens" && t == 9 {
                _ = rU32(); let cnt = Int(rU64())
                toks.reserveCapacity(cnt)
                for _ in 0..<cnt { toks.append(rStr()) }
            } else if k == "tokenizer.ggml.merges" && t == 9 {
                _ = rU32(); let cnt = Int(rU64())
                merges.reserveCapacity(cnt)
                for _ in 0..<cnt { merges.append(rStr()) }
            } else {
                skipVal(t)
            }
        }

        if nHeadKV == 0 { nHeadKV = nHead }
        let headDim = keyLen > 0 ? keyLen : (dim / max(1, nHead))
        let qDim = nHead * headDim
        let kvDim = nHeadKV * headDim
        let neoxRope = (arch == "qwen2" || arch == "qwen3")

        var relTensors: [(String, [Int], UInt32, Int)] = []
        relTensors.reserveCapacity(nTensors)
        for _ in 0..<nTensors {
            let name = rStr()
            let nd = Int(rU32())
            var dims: [Int] = []
            for _ in 0..<nd { dims.append(Int(rU64())) }
            let tt = rU32()
            let relOff = Int(rU64())
            relTensors.append((name, dims, tt, relOff))
        }

        let dataStart = (pos + alignment - 1) & ~(alignment - 1)
        var tmap: [String: TensorDesc] = [:]
        tmap.reserveCapacity(nTensors)
        for (name, dims, tt, relOff) in relTensors {
            tmap[name] = TensorDesc(dims: dims, ggmlType: tt, absOffset: dataStart + relOff)
        }

        self.tensors = tmap
        self.tokens = toks
        var t2i: [String: UInt32] = [:]
        t2i.reserveCapacity(toks.count)
        var eosSet: Set<UInt32> = [eosId]
        var hasLlamaHeader = false
        for (idx, s) in toks.enumerated() {
            let uid = UInt32(idx)
            t2i[s] = uid
            switch s {
            case "<|endoftext|>", "<|end_of_text|>", "<|im_end|>", "<|eot_id|>":
                eosSet.insert(uid)
            case "<|start_header_id|>":
                hasLlamaHeader = true
            default: break
            }
        }
        self.tokenToId = t2i
        self.bosId = bosId
        self.eosIds = eosSet
        self.isLlama3Chat = hasLlamaHeader && (arch == "llama")

        var mr: [String: Int] = [:]
        mr.reserveCapacity(merges.count)
        for (idx, m) in merges.enumerated() { mr[m] = idx }
        self.mergeRanks = mr

        // GPT-2 byte-to-unicode table
        var bs: [UInt8] = []
        for b in 33...126 { bs.append(UInt8(b)) }
        for b in 161...172 { bs.append(UInt8(b)) }
        for b in 174...255 { bs.append(UInt8(b)) }
        var cs: [UInt32] = bs.map { UInt32($0) }
        var n: UInt32 = 0
        for b in 0...255 {
            let ub = UInt8(b)
            if !bs.contains(ub) {
                bs.append(ub); cs.append(256 + n); n += 1
            }
        }
        var b2u: [UInt8: Character] = [:]
        var u2b: [UnicodeScalar: UInt8] = [:]
        for i in 0..<bs.count {
            let sc = UnicodeScalar(cs[i])!
            b2u[bs[i]] = Character(sc)
            u2b[sc] = bs[i]
        }
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b

        let pat = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        self.preTokenizerRegex = try! NSRegularExpression(pattern: pat, options: [])

        let vocabSize = toks.count
        self.config = ModelConfig(
            arch: arch, nLayers: nLayers, dim: dim, ffDim: ffDim,
            nHead: nHead, nHeadKV: nHeadKV, headDim: headDim,
            qDim: qDim, kvDim: kvDim, vocabSize: vocabSize,
            freqBase: freqBase, rmsEps: rmsEps, neoxRope: neoxRope
        )
    }

    deinit {
        munmap(basePtr, mappedSize)
        close(fd)
    }

    func encode(_ text: String) -> [UInt32] {
        var out: [UInt32] = []
        let ns = text as NSString
        let matches = preTokenizerRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            let bytes = Array(piece.utf8)
            var word: [String] = bytes.map { String(byteToUnicode[$0]!) }
            while word.count >= 2 {
                var bestRank = Int.max
                var bestIdx = -1
                for i in 0..<(word.count - 1) {
                    if let r = mergeRanks["\(word[i]) \(word[i + 1])"], r < bestRank {
                        bestRank = r; bestIdx = i
                    }
                }
                if bestIdx < 0 { break }
                word[bestIdx] = word[bestIdx] + word[bestIdx + 1]
                word.remove(at: bestIdx + 1)
            }
            for w in word {
                if let id = tokenToId[w] { out.append(id) }
            }
        }
        return out
    }

    func decodeTokenBytes(_ id: UInt32) -> [UInt8] {
        if eosIds.contains(id) { return [] }
        let idx = Int(id)
        guard idx >= 0 && idx < tokens.count else { return [] }
        let s = tokens[idx]
        var bytes: [UInt8] = []
        bytes.reserveCapacity(s.count)
        for sc in s.unicodeScalars {
            if let b = unicodeToByte[sc] {
                bytes.append(b)
            } else {
                bytes.append(contentsOf: String(sc).utf8)
            }
        }
        return bytes
    }

    func formatChat(_ messages: [(role: String, content: String)]) -> [UInt32] {
        var ids: [UInt32] = []
        if isLlama3Chat {
            if let bos = tokenToId["<|begin_of_text|>"] { ids.append(bos) }
            let sh = tokenToId["<|start_header_id|>"]
            let eh = tokenToId["<|end_header_id|>"]
            let eot = tokenToId["<|eot_id|>"]
            let nl2 = encode("\n\n")
            for m in messages {
                if let s = sh { ids.append(s) }
                ids.append(contentsOf: encode(m.role))
                if let e = eh { ids.append(e) }
                ids.append(contentsOf: nl2)
                ids.append(contentsOf: encode(m.content))
                if let t = eot { ids.append(t) }
            }
            if let s = sh { ids.append(s) }
            ids.append(contentsOf: encode("assistant"))
            if let e = eh { ids.append(e) }
            ids.append(contentsOf: nl2)
        } else {
            let imStart = tokenToId["<|im_start|>"]
            let imEnd = tokenToId["<|im_end|>"]
            let nl = encode("\n")
            for m in messages {
                if let s = imStart { ids.append(s) }
                ids.append(contentsOf: encode(m.role))
                ids.append(contentsOf: nl)
                ids.append(contentsOf: encode(m.content))
                if let e = imEnd { ids.append(e) }
                ids.append(contentsOf: nl)
            }
            if let s = imStart { ids.append(s) }
            ids.append(contentsOf: encode("assistant"))
            ids.append(contentsOf: nl)
        }
        return ids
    }
}

// ----------------------------------------------------------------------------
// 2. Metal Runtime (Zero-Copy GGUF Buffer + All Transformer Layers)
// ----------------------------------------------------------------------------
struct RopeParams {
    var nHead: UInt32
    var headDim: UInt32
    var pos: UInt32
    var freqBase: Float
    var neox: UInt32
    var hasFreqScale: UInt32
}

struct AttnParams {
    var nHead: UInt32
    var nHeadKV: UInt32
    var headDim: UInt32
    var pos: UInt32
    var maxSeq: UInt32
    var layerIdx: UInt32
    var scale: Float
}

struct LayerWeights {
    let attnNorm: TensorDesc
    let wq: TensorDesc
    let wk: TensorDesc
    let wv: TensorDesc
    let wo: TensorDesc
    let bq: TensorDesc?
    let bk: TensorDesc?
    let bv: TensorDesc?
    let qNorm: TensorDesc?
    let kNorm: TensorDesc?
    let ffnNorm: TensorDesc
    let wGate: TensorDesc
    let wUp: TensorDesc
    let wDown: TensorDesc
}

final class MetalGGUFEngine {
    let gguf: GGUFFile
    let device: MTLDevice
    let queue: MTLCommandQueue
    let ggufBuf: MTLBuffer
    let maxSeqLen: Int

    // Pipelines
    let pEmbed: [UInt32: MTLComputePipelineState]
    let pMatvec: [UInt32: MTLComputePipelineState]
    let pRmsNorm: MTLComputePipelineState
    let pHeadRmsNorm: MTLComputePipelineState
    let pAddBias: MTLComputePipelineState
    let pRope: MTLComputePipelineState
    let pKvStore: MTLComputePipelineState
    let pAttn: MTLComputePipelineState
    let pSwiglu: MTLComputePipelineState
    let pAddRes: MTLComputePipelineState

    // Model weight descriptors
    let tokEmbd: TensorDesc
    let outNorm: TensorDesc
    let outWeight: TensorDesc
    let ropeFreqs: TensorDesc?
    let layers: [LayerWeights]

    // Scratch & KV cache buffers
    let bufX: MTLBuffer
    let bufXN: MTLBuffer
    let bufQ: MTLBuffer
    let bufK: MTLBuffer
    let bufV: MTLBuffer
    let bufAttnOut: MTLBuffer
    let bufProj: MTLBuffer
    let bufGate: MTLBuffer
    let bufUp: MTLBuffer
    let bufLogits: MTLBuffer
    let bufKCache: MTLBuffer
    let bufVCache: MTLBuffer
    let dummyBuf: MTLBuffer

    // Prefix cache state (stores token IDs currently in KV cache)
    var cachedTokens: [UInt32] = []

    init(gguf: GGUFFile, maxSeqLen: Int) {
        self.gguf = gguf
        self.maxSeqLen = maxSeqLen
        guard let dev = MTLCreateSystemDefaultDevice(),
              let q = dev.makeCommandQueue() else {
            fputs("[gguf-metal] Metal device unavailable\n", stderr); exit(1)
        }
        self.device = dev
        self.queue = q

        // Zero-copy mmap -> MTLBuffer on Apple Silicon Unified Memory!
        guard let buf = dev.makeBuffer(
            bytesNoCopy: gguf.basePtr,
            length: gguf.mappedSize,
            options: .storageModeShared,
            deallocator: nil
        ) else {
            fputs("[gguf-metal] makeBuffer(bytesNoCopy) failed\n", stderr); exit(1)
        }
        self.ggufBuf = buf

        let lib: MTLLibrary
        do {
            lib = try dev.makeLibrary(source: KERNELS_METAL_SOURCE, options: nil)
        } catch {
            fputs("[gguf-metal] Metal shader compile error: \(error)\n", stderr); exit(1)
        }
        func makePipe(_ name: String) -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                fputs("[gguf-metal] missing Metal function '\(name)'\n", stderr); exit(1)
            }
            return try! dev.makeComputePipelineState(function: fn)
        }

        self.pEmbed = [
            0: makePipe("embed_f32"),
            1: makePipe("embed_f16"),
            2: makePipe("embed_q4_0"),
            8: makePipe("embed_q8_0"),
            12: makePipe("embed_q4_k"),
            14: makePipe("embed_q6_k"),
        ]
        self.pMatvec = [
            0: makePipe("matvec_f32"),
            1: makePipe("matvec_f16"),
            2: makePipe("matvec_q4_0"),
            8: makePipe("matvec_q8_0"),
            12: makePipe("matvec_q4_k"),
            14: makePipe("matvec_q6_k"),
        ]
        self.pRmsNorm = makePipe("rmsnorm_f32")
        self.pHeadRmsNorm = makePipe("head_rmsnorm_f32")
        self.pAddBias = makePipe("add_bias_f32")
        self.pRope = makePipe("rope_f32")
        self.pKvStore = makePipe("kv_store_f16")
        self.pAttn = makePipe("gqa_attention_f16")
        self.pSwiglu = makePipe("swiglu_f32")
        self.pAddRes = makePipe("add_residual_f32")

        func req(_ name: String) -> TensorDesc {
            guard let t = gguf.tensors[name] else {
                fputs("[gguf-metal] missing required tensor '\(name)'\n", stderr); exit(1)
            }
            return t
        }

        self.tokEmbd = req("token_embd.weight")
        self.outNorm = req("output_norm.weight")
        self.outWeight = gguf.tensors["output.weight"] ?? self.tokEmbd
        self.ropeFreqs = gguf.tensors["rope_freqs.weight"]

        var ls: [LayerWeights] = []
        ls.reserveCapacity(gguf.config.nLayers)
        for i in 0..<gguf.config.nLayers {
            ls.append(LayerWeights(
                attnNorm: req("blk.\(i).attn_norm.weight"),
                wq: req("blk.\(i).attn_q.weight"),
                wk: req("blk.\(i).attn_k.weight"),
                wv: req("blk.\(i).attn_v.weight"),
                wo: req("blk.\(i).attn_output.weight"),
                bq: gguf.tensors["blk.\(i).attn_q.bias"],
                bk: gguf.tensors["blk.\(i).attn_k.bias"],
                bv: gguf.tensors["blk.\(i).attn_v.bias"],
                qNorm: gguf.tensors["blk.\(i).attn_q_norm.weight"],
                kNorm: gguf.tensors["blk.\(i).attn_k_norm.weight"],
                ffnNorm: req("blk.\(i).ffn_norm.weight"),
                wGate: req("blk.\(i).ffn_gate.weight"),
                wUp: req("blk.\(i).ffn_up.weight"),
                wDown: req("blk.\(i).ffn_down.weight")
            ))
        }
        self.layers = ls

        let c = gguf.config
        func allocF32(_ count: Int) -> MTLBuffer {
            dev.makeBuffer(length: max(16, count * 4), options: .storageModeShared)!
        }
        self.bufX = allocF32(c.dim)
        self.bufXN = allocF32(c.dim)
        self.bufQ = allocF32(c.qDim)
        self.bufK = allocF32(c.kvDim)
        self.bufV = allocF32(c.kvDim)
        self.bufAttnOut = allocF32(c.qDim)
        self.bufProj = allocF32(c.dim)
        self.bufGate = allocF32(c.ffDim)
        self.bufUp = allocF32(c.ffDim)
        self.bufLogits = allocF32(c.vocabSize)
        self.dummyBuf = allocF32(64)

        let kvBytes = c.nLayers * maxSeqLen * c.kvDim * 2 // FP16
        self.bufKCache = dev.makeBuffer(length: kvBytes, options: .storageModePrivate)!
        self.bufVCache = dev.makeBuffer(length: kvBytes, options: .storageModePrivate)!
    }

    func encodeMatvec(_ enc: MTLComputeCommandEncoder, w: TensorDesc, x: MTLBuffer, y: MTLBuffer, rows: Int, cols: Int) {
        guard let pipe = pMatvec[w.ggmlType] else {
            fputs("[gguf-metal] unsupported ggml_type \(w.ggmlType)\n", stderr); exit(1)
        }
        var r = UInt32(rows)
        var c = UInt32(cols)
        enc.setComputePipelineState(pipe)
        enc.setBuffer(ggufBuf, offset: w.absOffset, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(y, offset: 0, index: 2)
        enc.setBytes(&r, length: 4, index: 3)
        enc.setBytes(&c, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (rows + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    func encodeRmsNorm(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, w: TensorDesc, out: MTLBuffer) {
        var dim = UInt32(gguf.config.dim)
        var eps = gguf.config.rmsEps
        enc.setComputePipelineState(pRmsNorm)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(ggufBuf, offset: w.absOffset, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&dim, length: 4, index: 3)
        enc.setBytes(&eps, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    func encodeHeadRmsNorm(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, w: TensorDesc, nHead: Int) {
        var hd = UInt32(gguf.config.headDim)
        var eps = gguf.config.rmsEps
        enc.setComputePipelineState(pHeadRmsNorm)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(ggufBuf, offset: w.absOffset, index: 1)
        enc.setBytes(&hd, length: 4, index: 2)
        enc.setBytes(&eps, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: nHead, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(128, gguf.config.headDim), height: 1, depth: 1)
        )
    }

    func encodeAddBias(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, b: TensorDesc, n: Int) {
        var nn = UInt32(n)
        enc.setComputePipelineState(pAddBias)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(ggufBuf, offset: b.absOffset, index: 1)
        enc.setBytes(&nn, length: 4, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: (n + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    func encodeRope(_ enc: MTLComputeCommandEncoder, x: MTLBuffer, nHead: Int, pos: Int) {
        let c = gguf.config
        var rp = RopeParams(
            nHead: UInt32(nHead),
            headDim: UInt32(c.headDim),
            pos: UInt32(pos),
            freqBase: c.freqBase,
            neox: c.neoxRope ? 1 : 0,
            hasFreqScale: ropeFreqs != nil ? 1 : 0
        )
        let total = nHead * (c.headDim / 2)
        enc.setComputePipelineState(pRope)
        enc.setBuffer(x, offset: 0, index: 0)
        if let rf = ropeFreqs {
            enc.setBuffer(ggufBuf, offset: rf.absOffset, index: 1)
        } else {
            enc.setBuffer(dummyBuf, offset: 0, index: 1)
        }
        enc.setBytes(&rp, length: MemoryLayout<RopeParams>.size, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: (total + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    /// Runs a single token forward at `pos`; if `computeLogits` is true, populates `bufLogits`.
    func forwardToken(_ tokenId: UInt32, pos: Int, computeLogits: Bool) {
        let c = gguf.config
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!

        // 1. Embedding lookup
        guard let ep = pEmbed[tokEmbd.ggmlType] else {
            fputs("[gguf-metal] unsupported embed type \(tokEmbd.ggmlType)\n", stderr); exit(1)
        }
        var tid = tokenId
        var dimU = UInt32(c.dim)
        enc.setComputePipelineState(ep)
        enc.setBuffer(ggufBuf, offset: tokEmbd.absOffset, index: 0)
        enc.setBuffer(bufX, offset: 0, index: 1)
        enc.setBytes(&tid, length: 4, index: 2)
        enc.setBytes(&dimU, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: (c.dim + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        // 2. Transformer layers
        for l in 0..<c.nLayers {
            let lw = layers[l]
            encodeRmsNorm(enc, x: bufX, w: lw.attnNorm, out: bufXN)

            encodeMatvec(enc, w: lw.wq, x: bufXN, y: bufQ, rows: c.qDim, cols: c.dim)
            encodeMatvec(enc, w: lw.wk, x: bufXN, y: bufK, rows: c.kvDim, cols: c.dim)
            encodeMatvec(enc, w: lw.wv, x: bufXN, y: bufV, rows: c.kvDim, cols: c.dim)

            if let bq = lw.bq { encodeAddBias(enc, x: bufQ, b: bq, n: c.qDim) }
            if let bk = lw.bk { encodeAddBias(enc, x: bufK, b: bk, n: c.kvDim) }
            if let bv = lw.bv { encodeAddBias(enc, x: bufV, b: bv, n: c.kvDim) }

            if let qn = lw.qNorm { encodeHeadRmsNorm(enc, x: bufQ, w: qn, nHead: c.nHead) }
            if let kn = lw.kNorm { encodeHeadRmsNorm(enc, x: bufK, w: kn, nHead: c.nHeadKV) }

            encodeRope(enc, x: bufQ, nHead: c.nHead, pos: pos)
            encodeRope(enc, x: bufK, nHead: c.nHeadKV, pos: pos)

            var ap = AttnParams(
                nHead: UInt32(c.nHead),
                nHeadKV: UInt32(c.nHeadKV),
                headDim: UInt32(c.headDim),
                pos: UInt32(pos),
                maxSeq: UInt32(maxSeqLen),
                layerIdx: UInt32(l),
                scale: 1.0 / sqrt(Float(c.headDim))
            )
            // Store K, V in FP16 KV cache
            enc.setComputePipelineState(pKvStore)
            enc.setBuffer(bufK, offset: 0, index: 0)
            enc.setBuffer(bufV, offset: 0, index: 1)
            enc.setBuffer(bufKCache, offset: 0, index: 2)
            enc.setBuffer(bufVCache, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.size, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (c.kvDim + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            // GQA attention
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(bufQ, offset: 0, index: 0)
            enc.setBuffer(bufKCache, offset: 0, index: 1)
            enc.setBuffer(bufVCache, offset: 0, index: 2)
            enc.setBuffer(bufAttnOut, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<AttnParams>.size, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: c.nHead, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            // Output projection + residual
            encodeMatvec(enc, w: lw.wo, x: bufAttnOut, y: bufProj, rows: c.dim, cols: c.qDim)
            var dU = UInt32(c.dim)
            enc.setComputePipelineState(pAddRes)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(bufProj, offset: 0, index: 1)
            enc.setBytes(&dU, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (c.dim + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            // FFN: RMSNorm -> Gate & Up -> SwiGLU -> Down -> Residual
            encodeRmsNorm(enc, x: bufX, w: lw.ffnNorm, out: bufXN)
            encodeMatvec(enc, w: lw.wGate, x: bufXN, y: bufGate, rows: c.ffDim, cols: c.dim)
            encodeMatvec(enc, w: lw.wUp, x: bufXN, y: bufUp, rows: c.ffDim, cols: c.dim)

            var ffU = UInt32(c.ffDim)
            enc.setComputePipelineState(pSwiglu)
            enc.setBuffer(bufGate, offset: 0, index: 0)
            enc.setBuffer(bufUp, offset: 0, index: 1)
            enc.setBytes(&ffU, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (c.ffDim + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            encodeMatvec(enc, w: lw.wDown, x: bufGate, y: bufProj, rows: c.dim, cols: c.ffDim)
            enc.setComputePipelineState(pAddRes)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(bufProj, offset: 0, index: 1)
            enc.setBytes(&dU, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (c.dim + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }

        if computeLogits {
            encodeRmsNorm(enc, x: bufX, w: outNorm, out: bufXN)
            encodeMatvec(enc, w: outWeight, x: bufXN, y: bufLogits, rows: c.vocabSize, cols: c.dim)
        }

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    func sampleNext(temperature: Float, rngState: inout UInt64) -> UInt32 {
        let n = gguf.config.vocabSize
        let ptr = bufLogits.contents().assumingMemoryBound(to: Float.self)
        if temperature <= 1e-4 {
            var bestIdx = 0
            var bestVal = ptr[0]
            for i in 1..<n {
                if ptr[i] > bestVal { bestVal = ptr[i]; bestIdx = i }
            }
            return UInt32(bestIdx)
        }
        // Top-k=40 softmax sampling
        let invT = 1.0 / temperature
        var topIdx = [Int](repeating: 0, count: 40)
        var topVal = [Float](repeating: -Float.infinity, count: 40)
        var minPos = 0
        for i in 0..<n {
            let v = ptr[i]
            if v > topVal[minPos] {
                topVal[minPos] = v
                topIdx[minPos] = i
                var mp = 0
                for j in 1..<40 { if topVal[j] < topVal[mp] { mp = j } }
                minPos = mp
            }
        }
        let maxV = topVal.max() ?? 0
        var probs = [Float](repeating: 0, count: 40)
        var sum: Float = 0
        for j in 0..<40 {
            let p = exp((topVal[j] - maxV) * invT)
            probs[j] = p; sum += p
        }
        rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
        let r = Float((rngState >> 33) & 0x7FFF_FFFF) / Float(0x8000_0000 as UInt64) * sum
        var acc: Float = 0
        for j in 0..<40 {
            acc += probs[j]
            if acc >= r { return UInt32(topIdx[j]) }
        }
        return UInt32(topIdx[0])
    }

    func generate(
        promptTokens: [UInt32],
        maxTokens: Int,
        temperature: Float,
        onToken: (String) -> Bool
    ) -> (promptTokens: Int, genTokens: Int, ttftMs: Double, decodeMs: Double) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let maxPrompt = min(promptTokens.count, maxSeqLen - 1)
        // KV prefix reuse
        var prefix = 0
        while prefix < min(cachedTokens.count, maxPrompt - 1) && cachedTokens[prefix] == promptTokens[prefix] {
            prefix += 1
        }
        cachedTokens = Array(promptTokens.prefix(prefix))

        for i in prefix..<maxPrompt {
            forwardToken(promptTokens[i], pos: i, computeLogits: i == maxPrompt - 1)
            cachedTokens.append(promptTokens[i])
        }

        let tFirst = DispatchTime.now().uptimeNanoseconds
        let ttftMs = Double(tFirst - t0) / 1e6

        var rng: UInt64 = 42
        var curPos = maxPrompt
        var genCount = 0
        var pendingUTF8: [UInt8] = []

        while genCount < maxTokens && curPos < maxSeqLen {
            let nextTok = sampleNext(temperature: temperature, rngState: &rng)
            if gguf.eosIds.contains(nextTok) { break }
            genCount += 1

            let bytes = gguf.decodeTokenBytes(nextTok)
            pendingUTF8.append(contentsOf: bytes)
            if let s = String(bytes: pendingUTF8, encoding: .utf8) {
                pendingUTF8.removeAll(keepingCapacity: true)
                if !onToken(s) { break }
            }

            if genCount < maxTokens && curPos < maxSeqLen {
                forwardToken(nextTok, pos: curPos, computeLogits: true)
                cachedTokens.append(nextTok)
                curPos += 1
            }
        }
        if !pendingUTF8.isEmpty {
            _ = onToken(String(decoding: pendingUTF8, as: UTF8.self))
        }
        let tEnd = DispatchTime.now().uptimeNanoseconds
        let decodeMs = Double(tEnd - tFirst) / 1e6
        return (maxPrompt, genCount, ttftMs, decodeMs)
    }
}

// ----------------------------------------------------------------------------
// 3. Minimal Loopback OpenAI HTTP/SSE Server (for `bared`)
// ----------------------------------------------------------------------------
func jsonEscape(_ s: String) -> String {
    var out = "\""
    for ch in s {
        switch ch {
        case "\"": out += "\\\""
        case "\\": out += "\\\\"
        case "\n": out += "\\n"
        case "\r": out += "\\r"
        case "\t": out += "\\t"
        default: out.append(ch)
        }
    }
    out += "\""
    return out
}

func sendAll(_ fd: Int32, _ data: Data) -> Bool {
    return data.withUnsafeBytes { raw in
        var sent = 0
        while sent < data.count {
            let n = Darwin.send(fd, raw.baseAddress!.advanced(by: sent), data.count - sent, 0)
            if n <= 0 { return false }
            sent += n
        }
        return true
    }
}

func readHTTPRequest(_ fd: Int32) -> (method: String, path: String, body: Data)? {
    var buf = Data()
    var chunk = [UInt8](repeating: 0, count: 8192)
    var headerEnd: Int? = nil
    var contentLen = 0

    while true {
        let n = Darwin.recv(fd, &chunk, chunk.count, 0)
        if n <= 0 { break }
        buf.append(chunk, count: n)
        if headerEnd == nil, let range = buf.range(of: Data("\r\n\r\n".utf8)) {
            headerEnd = range.upperBound
            let hdrStr = String(decoding: buf[..<range.lowerBound], as: UTF8.self)
            for line in hdrStr.split(separator: "\r\n") {
                if line.lowercased().hasPrefix("content-length:") {
                    contentLen = Int(line.dropFirst(15).trimmingCharacters(in: .whitespaces)) ?? 0
                }
            }
        }
        if let he = headerEnd, buf.count >= he + contentLen {
            let hdrStr = String(decoding: buf[..<(he - 4)], as: UTF8.self)
            let first = hdrStr.split(separator: "\r\n").first ?? ""
            let parts = first.split(separator: " ")
            guard parts.count >= 2 else { return nil }
            let body = buf.subdata(in: he..<(he + contentLen))
            return (String(parts[0]), String(parts[1]), body)
        }
    }
    return nil
}

func runServer(engine: MetalGGUFEngine, opt: CLIOptions) {
    let srv = socket(AF_INET, SOCK_STREAM, 0)
    guard srv >= 0 else { fputs("[gguf-metal] socket failed\n", stderr); exit(1) }
    var one: Int32 = 1
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))

    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = opt.port.bigEndian
    if opt.host == "0.0.0.0" {
        addr.sin_addr.s_addr = INADDR_ANY.bigEndian
    } else {
        inet_pton(AF_INET, opt.host, &addr.sin_addr)
    }

    let bindRes = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            Darwin.bind(srv, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard bindRes == 0, Darwin.listen(srv, 16) == 0 else {
        fputs("[gguf-metal] bind/listen on \(opt.host):\(opt.port) failed\n", stderr); exit(1)
    }
    signal(SIGPIPE, SIG_IGN)
    fputs("[gguf-metal] listening on http://\(opt.host):\(opt.port) (arch=\(engine.gguf.config.arch), model=\(opt.modelId))\n", stderr)
    fflush(stderr)

    while true {
        let client = Darwin.accept(srv, nil, nil)
        if client < 0 { continue }
        defer { Darwin.close(client) }
        guard let req = readHTTPRequest(client) else { continue }

        if req.path == "/health" || req.path == "/v1/health" {
            let body = "{\"status\":\"ok\",\"arch\":\(jsonEscape(engine.gguf.config.arch))}"
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
            _ = sendAll(client, Data(resp.utf8))
        } else if req.path == "/v1/models" {
            let body = "{\"object\":\"list\",\"data\":[{\"id\":\(jsonEscape(opt.modelId)),\"object\":\"model\",\"owned_by\":\"runbare\"}]}"
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
            _ = sendAll(client, Data(resp.utf8))
        } else if req.path == "/v1/chat/completions" {
            guard let json = try? JSONSerialization.jsonObject(with: req.body) as? [String: Any] else {
                let err = "{\"error\":\"invalid JSON\"}"
                _ = sendAll(client, Data("HTTP/1.1 400 Bad Request\r\nContent-Length: \(err.utf8.count)\r\nConnection: close\r\n\r\n\(err)".utf8))
                continue
            }
            let stream = (json["stream"] as? Bool) ?? false
            let maxTok = (json["max_tokens"] as? Int) ?? (json["max_completion_tokens"] as? Int) ?? 512
            let temp = Float((json["temperature"] as? Double) ?? 0.0)
            var msgs: [(String, String)] = []
            if let arr = json["messages"] as? [[String: Any]] {
                for m in arr {
                    let role = (m["role"] as? String) ?? "user"
                    let content: String
                    if let s = m["content"] as? String {
                        content = s
                    } else if let parts = m["content"] as? [[String: Any]] {
                        content = parts.compactMap { $0["text"] as? String }.joined()
                    } else {
                        content = ""
                    }
                    msgs.append((role, content))
                }
            }
            let promptIds = engine.gguf.formatChat(msgs)
            let created = Int(Date().timeIntervalSince1970)
            let reqId = "chatcmpl-\(UUID().uuidString.prefix(12))"

            if stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                _ = sendAll(client, Data(hdr.utf8))
                let stats = engine.generate(promptTokens: promptIds, maxTokens: maxTok, temperature: temp) { piece in
                    let chunk = "data: {\"id\":\(jsonEscape(reqId)),\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(jsonEscape(opt.modelId)),\"choices\":[{\"index\":0,\"delta\":{\"content\":\(jsonEscape(piece))},\"finish_reason\":null}]}\n\n"
                    return sendAll(client, Data(chunk.utf8))
                }
                let done = "data: {\"id\":\(jsonEscape(reqId)),\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(jsonEscape(opt.modelId)),\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":\(stats.promptTokens),\"completion_tokens\":\(stats.genTokens),\"total_tokens\":\(stats.promptTokens + stats.genTokens)}}\n\ndata: [DONE]\n\n"
                _ = sendAll(client, Data(done.utf8))
            } else {
                var full = ""
                let stats = engine.generate(promptTokens: promptIds, maxTokens: maxTok, temperature: temp) { piece in
                    full += piece; return true
                }
                let body = "{\"id\":\(jsonEscape(reqId)),\"object\":\"chat.completion\",\"created\":\(created),\"model\":\(jsonEscape(opt.modelId)),\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\(jsonEscape(full))},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":\(stats.promptTokens),\"completion_tokens\":\(stats.genTokens),\"total_tokens\":\(stats.promptTokens + stats.genTokens)}}"
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n\(body)"
                _ = sendAll(client, Data(resp.utf8))
            }
        } else {
            let err = "{\"error\":\"not found\"}"
            _ = sendAll(client, Data("HTTP/1.1 404 Not Found\r\nContent-Length: \(err.utf8.count)\r\nConnection: close\r\n\r\n\(err)".utf8))
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Entrypoint
// ----------------------------------------------------------------------------
@main
struct BareShimGGUF {
    static func main() {
        let tStart = DispatchTime.now().uptimeNanoseconds
        let opt = parseArgs()
        let gguf = GGUFFile(path: opt.modelPath)
        let engine = MetalGGUFEngine(gguf: gguf, maxSeqLen: opt.maxSeqLen)
        let loadMs = Double(DispatchTime.now().uptimeNanoseconds - tStart) / 1e6
        fputs(String(format: "[gguf-metal] mmap loaded %@ (arch=%@, layers=%d, dim=%d, heads=%d/%d, vocab=%d) in %.1f ms\n",
                     opt.modelPath, gguf.config.arch, gguf.config.nLayers, gguf.config.dim,
                     gguf.config.nHead, gguf.config.nHeadKV, gguf.config.vocabSize, loadMs), stderr)

        if opt.port > 0 {
            runServer(engine: engine, opt: opt)
        } else {
            let userPrompt = opt.prompt.isEmpty ? "Explain what mmap is in two concise sentences." : opt.prompt
            let ids = gguf.formatChat([("user", userPrompt)])
            let stats = engine.generate(promptTokens: ids, maxTokens: opt.maxTokens, temperature: opt.temperature) { piece in
                print(piece, terminator: "")
                fflush(stdout)
                return true
            }
            print("")
            let tokSec = stats.decodeMs > 0 ? Double(stats.genTokens) / (stats.decodeMs / 1000.0) : 0
            fputs(String(format: "[gguf-metal] prompt=%d tok (ttft %.1f ms), gen=%d tok (%.1f tok/s)\n",
                         stats.promptTokens, stats.ttftMs, stats.genTokens, tokSec), stderr)
        }
    }
}
