// ============================================================================
// qwen3_turbo_vm.swift — Architecture-Specific Fused Q8M3 + Bare-Metal EL1 Engine
// ============================================================================
// Boots the exact same 6,896-byte pure ARM64 assembly kernel (`build/qwen3.bin`)
// in EL1h via `Hypervisor.framework`, while rearranging weights into an
// Apple-Silicon-specific `Q8M3` superblock layout + fused operator graph:
//
//   1. `Q8M3` 128B Coalesced Superblocks:
//      4 Q8_0 blocks (128 cols) stored contiguously per row so all 32 threads
//      of an Apple GPU `simdgroup` issue single 128-byte coalesced bursts.
//   2. Fused `[Wq; Wk; Wv]` (`6144 x 2560`) writing directly into Q + FP16 KV-Cache.
//   3. Fused `QK-RMSNorm + NeoX Split-Half RoPE` in 1 kernel via hardware
//      `simd_shuffle_xor(v, 16)` register-to-register lane swaps.
//   4. Interleaved `[gate0, gate1, up0, up1]` + inline register `SwiGLU`.
//   5. Fused `+ residual` inside `Wo` and `W_down` (zero `k_res_add` launches).
//   6. Lossless Prompt/N-Gram Speculative Decoding (`--spec`).
//   7. Zero-Dependency OpenAI `/v1/chat/completions` Server (`--serve`) for `pi.dev`
//      with 16K+ context, stateful prefix KV-cache reuse, SSE token streaming,
//      and native Qwen3 `<tool_call>` -> OpenAI `tool_calls` translation.
// ============================================================================

import Darwin
import Foundation
import Hypervisor
import Metal

let ramGpaBase: UInt64 = 0x0_4000_0000
let ramSize: Int       = 1024 * 1024 * 1024 // 1 GiB Guest RAM (matches EL1 1 GiB huge page)

let offKernel: Int     = 0x0000_0000
let offBootCfg: Int    = 0x0002_0000
let offModelDesc: Int  = 0x0003_0000
let offLayerTbl: Int   = 0x0003_1000
let offSmpMbox: Int    = 0x0004_0000
let offTokOff: Int     = 0x0040_0000
let offTokLen: Int     = 0x0050_0000
let offTokBlob: Int    = 0x0060_0000
let offActBase: Int    = 0x0140_0000
let offRopeCos: Int    = 0x0200_0000 // 16 MiB room -> supports up to 65,536 context!
let offRopeSin: Int    = 0x0300_0000 // 16 MiB room -> supports up to 65,536 context!
let offPromptBuf: Int  = 0x0400_0000 // 512 KiB room -> up to 65,536 prompt tokens + padding!
let offSpecBuf: Int    = 0x0408_0000 // Speculative verification token batch slot

let actOffX: Int       = 0x00_0000
let actOffXB: Int      = 0x02_0000
let actOffXB2: Int     = 0x04_0000
let actOffHB: Int      = 0x06_0000
let actOffHB2: Int     = 0x0B_0000
let actOffQ: Int       = 0x10_0000
let actOffNumBuf: Int  = 0x19_0000
let actOffLogits: Int  = 0x20_0000 // 8 * 151936 * 4 = 4.86 MB space up to 0x01B0_0000

let pfMaxBatch: Int    = 512         // Multi-tile 512-token prefill arena (8x 64-tok M-tiles in 1 cmdbuf)
let offPfActBase: Int  = 0x0500_0000 // 62 MiB batched prefill arena (0x0500_0000 .. 0x08E0_0000, supports up to Qwen3-8B dim=4096/hidden=12288)
let pfOffX: Int        = 0x0000_0000 // 512 * 4096 * 4 = 8.00 MiB (10 MiB slot)
let pfOffXB: Int       = 0x00A0_0000 // 512 * 4096 * 4 = 8.00 MiB (10 MiB slot)
let pfOffHB: Int       = 0x0140_0000 // 512 * 12288 * 4 = 24.0 MiB (28 MiB slot)
let pfOffQ: Int        = 0x0300_0000 // 512 * 4096 * 4 = 8.00 MiB (10 MiB slot)
let pfOffKTmp: Int     = 0x03A0_0000 // 512 * 1024 * 2 = 1.00 MiB temporary FP16 K slot for --kv-q8
let pfOffVTmp: Int     = 0x03C0_0000 // 512 * 1024 * 2 = 1.00 MiB temporary FP16 V slot for --kv-q8

// EAGLE-3 Neural Tree Speculator Arena (0x0900_0000 .. 0x0F00_0000 inside 1 GiB Guest RAM)
let offEagleCos: Int        = 0x0900_0000 // 16 MiB (up to 65,536 ctx * 64 floats, base = 1e6)
let offEagleSin: Int        = 0x0A00_0000 // 16 MiB
let offEagleTap: Int        = 0x0B00_0000 // 512 * 7680 * 2 = 7.5 MiB FP16 tapped [h_1, h_17, h_32]
let offEaglePendingTap: Int = 0x0B80_0000 // 16 * 7680 * 2 = 240 KiB FP16 unconsumed accepted taps
let offEagleWork: Int       = 0x0B90_0000 // Scratch buffers for GPU EAGLE-3 tree drafter + mma16 verifier

let ewOffPendingToks: Int   = offEagleWork + 0x0000_0000 // 16 * UInt32
let ewOffFrontierTok: Int   = offEagleWork + 0x0000_0100 // 8 * UInt32
let ewOffFrontierCand: Int  = offEagleWork + 0x0000_0200 // 8 * Int32
let ewOffFrontierMask: Int  = offEagleWork + 0x0000_0300 // 8 * UInt32
let ewOffNgramToks: Int     = offEagleWork + 0x0000_0400 // 8 * UInt32
let ewOffTreeToks: Int      = offEagleWork + 0x0000_0500 // 64 * UInt32 (16 tree nodes + zero pad)
let ewOffTreeParent: Int    = offEagleWork + 0x0000_0600 // 32 * Int32
let ewOffTreePos: Int       = offEagleWork + 0x0000_0700 // 32 * UInt32 (exact target RoPE pos per tree node)
let ewOffTreeMask: Int      = offEagleWork + 0x0000_0800 // 32 * UInt32 (ancestry+self bitmask per tree node)
let ewOffVerifiedPreds: Int = offEagleWork + 0x0000_0900 // 32 * UInt32 (16 exact argmax predictions)
let ewOffCompactMap: Int    = offEagleWork + 0x0000_0A00 // 32 * UInt32 (accepted node indices 1..accLen-1)
let ewOffCandPool: Int      = offEagleWork + 0x0000_1000 // 128 * EagleCand
let ewOffPartVal: Int       = offEagleWork + 0x0001_0000 // 16 * 2374 * Float
let ewOffPartIdx: Int       = offEagleWork + 0x0004_0000 // 16 * 2374 * UInt32
let ewOffLogits: Int        = offEagleWork + 0x0008_0000 // 4 * 32000 * Float
let ewOffHIn: Int           = offEagleWork + 0x0012_0000 // 512 * 2560 * Float (5.0 MiB)
let ewOffHOut: Int          = offEagleWork + 0x0062_0000 // 16 * 2560 * Float
let ewOffCat: Int           = offEagleWork + 0x0068_0000 // 512 * 5120 * Float (10.0 MiB)
let ewOffQ: Int             = offEagleWork + 0x0108_0000 // 512 * 4096 * Float (8.0 MiB)
let ewOffXB: Int            = offEagleWork + 0x0188_0000 // 512 * 4096 * Float (8.0 MiB)
let ewOffHB: Int            = offEagleWork + 0x0208_0000 // 512 * 9728 * Float (19.0 MiB)

struct Eagle3CacheHeader {
    var magic: UInt64
    var mode: UInt32
    var dim: UInt32
    var hiddenDim: UInt32
    var nHeads: UInt32
    var nKvHeads: UInt32
    var headDim: UInt32
    var draftVocab: UInt32
    var targetVocab: UInt32
    var tapLayer0: UInt32
    var tapLayer1: UInt32
    var tapLayer2: UInt32
    var ropeTheta: Float
    var rmsEps: Float
    var pad0: UInt32
    var payloadBytes: UInt64
    var d2tOff: UInt64
    var inNormOff: UInt64
    var hidNormOff: UInt64
    var postNormOff: UInt64
    var outNormOff: UInt64
    var fcQSOff: UInt64;  var fcSCOff: UInt64
    var qkvQSOff: UInt64; var qkvSCOff: UInt64
    var woQSOff: UInt64;  var woSCOff: UInt64
    var guQSOff: UInt64;  var guSCOff: UInt64
    var wdQSOff: UInt64;  var wdSCOff: UInt64
    var clsQSOff: UInt64; var clsSCOff: UInt64
}

let tBootStartNs = DispatchTime.now().uptimeNanoseconds

struct CLIOptions {
    var kernelPath     = "build/qwen3.bin"
    var ggufPath       = "Qwen3-4B-Instruct-2507-Q8_0.gguf"
    var systemPrompt   = "You are a concise, technically sharp AI assistant running directly on bare-metal ARM64 assembly without an operating system."
    var prompt         = "Explain in 3 short bullet points how an LLM can run directly on bare-metal ARM64 without Linux."
    var temperature    = Float(0.0)
    var maxNewTokens   = UInt32(120)
    var maxSeqLen      = Int(16384)
    var seed           = UInt64(0)
    var interactive    = false
    var speculative    = false
    var useEagle       = false
    var eagleCachePath = "build/Qwen3-4B-Instruct-2507.eagle3.q4m3.v1.cache"
    var eagleSteps     = Int(4)
    var eagleTreeSize  = Int(8)
    var eagleWidth     = Int(2)
    var useQ4          = false
    var useAMX         = true
    var kvQ8           = false
    var useWeightCache = true
    var serveMode      = false
    var serveHost      = "127.0.0.1"
    var servePort      = UInt16(8080)
    var modelAlias     = "qwen3-4b-q8m3"
    var packOutPath    = ""
}

func parseCLI() -> CLIOptions {
    var opt = CLIOptions()
    let args = Array(CommandLine.arguments.dropFirst())
    var i = 0
    while i < args.count {
        switch args[i] {
        case "-p", "--prompt":     i += 1; if i < args.count { opt.prompt = args[i] }
        case "--system":           i += 1; if i < args.count { opt.systemPrompt = args[i] }
        case "-t", "--temp":       i += 1; if i < args.count, let v = Float(args[i]) { opt.temperature = v }
        case "-n", "--max-tokens": i += 1; if i < args.count, let v = UInt32(args[i]) { opt.maxNewTokens = v }
        case "-c", "--ctx":        i += 1; if i < args.count, let v = Int(args[i]) { opt.maxSeqLen = max(512, min(65536, v)) }
        case "-s", "--seed":       i += 1; if i < args.count, let v = UInt64(args[i]) { opt.seed = v }
        case "-i", "--interactive": opt.interactive = true
        case "--spec":             opt.speculative = true
        case "--eagle":            opt.useEagle = true; opt.speculative = true
        case "--eagle-cache":      i += 1; if i < args.count { opt.eagleCachePath = args[i]; opt.useEagle = true; opt.speculative = true }
        case "--eagle-steps":      i += 1; if i < args.count, let v = Int(args[i]) { opt.eagleSteps = max(2, min(6, v)) }
        case "--eagle-tree":       i += 1; if i < args.count, let v = Int(args[i]) { opt.eagleTreeSize = (v >= 16) ? 16 : 8 }
        case "--eagle-width":      i += 1; if i < args.count, let v = Int(args[i]) { opt.eagleWidth = max(1, min(4, v)) }
        case "--q4":               opt.useQ4 = true
        case "--amx":              opt.useAMX = true
        case "--no-amx":           opt.useAMX = false
        case "--kv-q8":            opt.kvQ8 = true
        case "--no-cache":         opt.useWeightCache = false
        case "--serve":
            opt.serveMode = true
            if i + 1 < args.count, !args[i + 1].hasPrefix("-"), let p = UInt16(args[i + 1]) {
                i += 1; opt.servePort = p
            }
        case "--port":             i += 1; if i < args.count, let p = UInt16(args[i]) { opt.servePort = p }
        case "--host":             i += 1; if i < args.count { opt.serveHost = args[i] }
        case "--model-id":         i += 1; if i < args.count { opt.modelAlias = args[i] }
        case "-m", "--model":      i += 1; if i < args.count { opt.ggufPath = args[i] }
        case "-k", "--kernel":     i += 1; if i < args.count { opt.kernelPath = args[i] }
        case "--pack-out":         i += 1; if i < args.count { opt.packOutPath = args[i] }
        default: break
        }
        i += 1
    }
    return opt
}

@inline(__always)
func alignUp(_ val: Int, _ align: Int) -> Int { (val + align - 1) & ~(align - 1) }

@inline(__always)
func checkHV(_ status: hv_return_t, _ label: String) {
    if status != HV_SUCCESS {
        fputs("[turbo-vmm error] \(label) failed: 0x\(String(UInt32(bitPattern: status), radix: 16))\n", stderr)
        exit(1)
    }
}

@inline(__always)
func copy32B(_ dst: UnsafeMutableRawPointer, _ src: UnsafeRawPointer) {
    let a = src.loadUnaligned(fromByteOffset: 0,  as: SIMD2<UInt64>.self)
    let b = src.loadUnaligned(fromByteOffset: 16, as: SIMD2<UInt64>.self)
    dst.storeBytes(of: a, toByteOffset: 0,  as: SIMD2<UInt64>.self)
    dst.storeBytes(of: b, toByteOffset: 16, as: SIMD2<UInt64>.self)
}

// ----------------------------------------------------------------------------
// OpenAI Chat / Tool Message Types
// ----------------------------------------------------------------------------
struct OAIToolCall {
    let id: String
    let name: String
    let argumentsJSON: String
}

struct OAIMessage {
    let role: String
    let content: String
    let toolCalls: [OAIToolCall]
}

// ----------------------------------------------------------------------------
// GGUF Loader & GPT-2 / Qwen3 Tokenizer + Native Tool-Call ChatML Formatter
// ----------------------------------------------------------------------------
struct TensorInfo { let dims: [Int]; let ggmlType: UInt32; let relOffset: Int }

final class GGUFLoader {
    var mmapPtr: UnsafeMutableRawPointer? = nil
    let fileSize: Int
    let fileMtimeSec: Int64
    var isStandaloneCache = false
    var standaloneHasUntiedOut = false

    var archName = "qwen3"
    var nLayers = 36; var dim = 2560; var hiddenDim = 9728
    var nHeads = 32;  var nKvHeads = 8; var headDim = 0
    var ropeFreqBase = 5_000_000.0; var rmsEps: Float = 1e-6
    var hasQKNorm = true; var hasQKVBias = false; var isInterleavedRope = false
    var embIsQ4 = false
    var isLlama3Chat = false
    var bosTokenId: UInt32 = 0
    var eosTokenId: UInt32 = 151645; var eotTokenId: UInt32 = 151643
    var imStartId: UInt32 = 151644
    var startHeaderId: UInt32 = 128006; var endHeaderId: UInt32 = 128007
    var toolCallStartId: UInt32 = 151657; var toolCallEndId: UInt32 = 151658
    var toolRespStartId: UInt32 = 151665; var toolRespEndId: UInt32 = 151666

    var tokens: [String] = []; var merges: [String] = []
    var tensors: [String: TensorInfo] = [:]; var dataStart = 0

    var tokenToId: [String: UInt32] = [:]; var mergeRanks: [String: Int] = [:]
    var byteToUnicode: [UInt8: Character] = [:]; var unicodeToByte: [UnicodeScalar: UInt8] = [:]
    var preTokenizerRegex: NSRegularExpression
    var specialMarkers: [(String, UInt32)] = []

    init(path: String) {
        let fd = open(path, O_RDONLY)
        if fd < 0 { perror("open(\(path))"); exit(1) }
        defer { close(fd) }
        var st = stat(); fstat(fd, &st)
        self.fileSize = Int(st.st_size)
        self.fileMtimeSec = Int64(st.st_mtimespec.tv_sec)

        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        self.preTokenizerRegex = try! NSRegularExpression(pattern: pattern, options: [])

        // Check for a standalone self-contained Runbare Q4M3/Q8M3 cache (v2 or v3)
        var magic: UInt64 = 0
        if fileSize >= 16384 && pread(fd, &magic, 8, 0) == 8
            && (magic == weightCacheMagicV3 || magic == weightCacheMagicV2) {
            self.isStandaloneCache = true
            let hdrPage = UnsafeMutableRawPointer.allocate(byteCount: 16384, alignment: 16384)
            defer { hdrPage.deallocate() }
            guard preadAllFD(fd, hdrPage, 16384, 0) else {
                fputs("[turbo-vmm] failed to read standalone Q4M3 header\n", stderr); exit(1)
            }
            let hdr = loadWeightCacheHeader(hdrPage)
            self.nLayers = Int(hdr.nLayers)
            self.dim = Int(hdr.dim)
            self.hiddenDim = Int(hdr.hiddenDim)
            self.nHeads = Int(hdr.nHeads)
            self.nKvHeads = Int(hdr.nKvHeads)
            self.headDim = Int(hdr.headDim)
            self.ropeFreqBase = hdr.ropeFreqBase
            self.rmsEps = hdr.rmsEps
            self.eosTokenId = hdr.eosTokenId
            self.eotTokenId = hdr.eotTokenId
            self.imStartId = hdr.imStartId
            self.bosTokenId = hdr.bosTokenId
            self.hasQKNorm = (hdr.archFlags & 1) != 0
            self.isInterleavedRope = (hdr.archFlags & 2) != 0
            self.hasQKVBias = (hdr.archFlags & 4) != 0
            self.embIsQ4 = (hdr.archFlags & 8) != 0
            self.standaloneHasUntiedOut = (hdr.hasUntiedOut != 0)

            let tokOffBytes = Int(hdr.vocabSize) * 4
            let tokLenBytes = Int(hdr.vocabSize) * 2
            let metaOff = off_t(16384 + Int(hdr.wGlobalBytes) + Int(hdr.wLayersBytes) + tokOffBytes + tokLenBytes + Int(hdr.tokBlobBytes))
            let metaLen = Int(hdr.tokMetaBytes)
            guard metaLen > 0 && Int(metaOff) + metaLen <= fileSize else {
                fputs("[turbo-vmm] standalone Q4M3 file missing tokenizer metadata\n", stderr); exit(1)
            }
            var metaData = Data(count: metaLen)
            let readOk = metaData.withUnsafeMutableBytes { buf in
                preadAllFD(fd, buf.baseAddress!, metaLen, metaOff)
            }
            guard readOk,
                  let obj = try? JSONSerialization.jsonObject(with: metaData) as? [String: Any],
                  let toks = obj["tokens"] as? [String],
                  let mrgs = obj["merges"] as? [String]
            else {
                fputs("[turbo-vmm] failed to decode standalone tokenizer JSON\n", stderr); exit(1)
            }
            self.tokens = toks
            self.merges = mrgs
            buildByteTables(); buildTokTables()
            return
        }

        let mapped = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
        guard mapped != MAP_FAILED, let base = mapped else { perror("mmap"); exit(1) }
        madvise(base, fileSize, MADV_SEQUENTIAL)
        self.mmapPtr = base

        buildByteTables(); parseHeader(); buildTokTables()
    }

    func unmapGGUF() {
        if let p = mmapPtr {
            munmap(p, fileSize)
            mmapPtr = nil
        }
    }

    func rawPtr(_ name: String) -> UnsafeRawPointer {
        guard let base = mmapPtr, let t = tensors[name] else { fputs("Missing \(name)\n", stderr); exit(1) }
        return UnsafeRawPointer(base).advanced(by: dataStart + t.relOffset)
    }

    private func buildByteTables() {
        var direct = Set<UInt8>()
        for b in UInt8(33)...UInt8(126) { direct.insert(b) }
        for b in UInt8(161)...UInt8(172) { direct.insert(b) }
        for b in UInt8(174)...UInt8(255) { direct.insert(b) }
        var n: UInt32 = 0
        for bInt in 0..<256 {
            let b = UInt8(bInt)
            let sv: UInt32 = direct.contains(b) ? UInt32(b) : { defer { n += 1 }; return 256 + n }()
            let sc = UnicodeScalar(sv)!
            byteToUnicode[b] = Character(sc); unicodeToByte[sc] = b
        }
    }

    private func parseHeader() {
        let basePtr = UnsafeRawPointer(mmapPtr!)
        var cur = 0
        func rU32() -> UInt32 { defer { cur += 4 }; return basePtr.loadUnaligned(fromByteOffset: cur, as: UInt32.self) }
        func rU64() -> UInt64 { defer { cur += 8 }; return basePtr.loadUnaligned(fromByteOffset: cur, as: UInt64.self) }
        func rF32() -> Float  { Float(bitPattern: rU32()) }
        func rStr() -> String {
            let l = Int(rU64())
            let s = String(decoding: UnsafeBufferPointer(start: basePtr.advanced(by: cur).assumingMemoryBound(to: UInt8.self), count: l), as: UTF8.self)
            cur += l; return s
        }
        func skip(_ vt: UInt32) {
            switch vt {
            case 0, 1, 7: cur += 1
            case 2, 3:    cur += 2
            case 4, 5, 6: cur += 4
            case 8:       cur += Int(rU64())
            case 9:
                let et = rU32(); let cnt = Int(rU64())
                if et == 8 { for _ in 0..<cnt { cur += Int(rU64()) } }
                else {
                    let sz: [UInt32: Int] = [0:1, 1:1, 7:1, 2:2, 3:2, 4:4, 5:4, 6:4, 10:8, 11:8, 12:8]
                    cur += cnt * (sz[et] ?? 4)
                }
            case 10, 11, 12: cur += 8
            default: break
            }
        }
        guard rU32() == 0x46554747 else {
            fputs("[turbo-vmm error] unrecognized model file: expected GGUF or a runbare Q4M3/Q8M3 cache (v2 or v3)\n", stderr); exit(1)
        }
        _ = rU32()
        let nTensors = Int(rU64()); let nKV = Int(rU64())
        for _ in 0..<nKV {
            let k = rStr(); let vt = rU32()
            if k == "general.architecture" && vt == 8 {
                archName = rStr()
            } else if k.hasSuffix(".block_count") {
                nLayers = Int(rU32())
            } else if k.hasSuffix(".embedding_length") {
                dim = Int(rU32())
            } else if k.hasSuffix(".feed_forward_length") {
                hiddenDim = Int(rU32())
            } else if k.hasSuffix(".attention.head_count") {
                nHeads = Int(rU32())
            } else if k.hasSuffix(".attention.head_count_kv") {
                nKvHeads = Int(rU32())
            } else if k.hasSuffix(".attention.key_length") {
                headDim = Int(rU32())
            } else if k.hasSuffix(".rope.freq_base") {
                ropeFreqBase = Double(rF32())
            } else if k.hasSuffix(".attention.layer_norm_rms_epsilon") {
                rmsEps = rF32()
            } else if k == "tokenizer.ggml.bos_token_id" {
                bosTokenId = rU32()
            } else if k == "tokenizer.ggml.eos_token_id" {
                eosTokenId = rU32()
            } else if k == "tokenizer.ggml.tokens" {
                _ = rU32(); let cnt = Int(rU64()); tokens.reserveCapacity(cnt)
                for _ in 0..<cnt { tokens.append(rStr()) }
            } else if k == "tokenizer.ggml.merges" {
                _ = rU32(); let cnt = Int(rU64()); merges.reserveCapacity(cnt)
                for _ in 0..<cnt { merges.append(rStr()) }
            } else {
                skip(vt)
            }
        }
        if headDim == 0 && nHeads > 0 { headDim = dim / nHeads }
        for _ in 0..<nTensors {
            let name = rStr(); let nd = Int(rU32())
            var dims: [Int] = []; for _ in 0..<nd { dims.append(Int(rU64())) }
            let tt = rU32(); let off = Int(rU64())
            tensors[name] = TensorInfo(dims: dims, ggmlType: tt, relOffset: off)
        }
        self.hasQKNorm = (tensors["blk.0.attn_q_norm.weight"] != nil)
        self.hasQKVBias = (tensors["blk.0.attn_q.bias"] != nil)
        self.isInterleavedRope = (archName == "llama")
        self.dataStart = alignUp(cur, 32)
    }

    func tensorType(_ name: String) -> UInt32 {
        return tensors[name]?.ggmlType ?? 8
    }

    private func buildTokTables() {
        tokenToId.reserveCapacity(tokens.count)
        for (i, t) in tokens.enumerated() {
            let uid = UInt32(i)
            tokenToId[t] = uid
            switch t {
            case "<|endoftext|>":      eotTokenId      = uid
            case "<|end_of_text|>":    eotTokenId      = uid
            case "<|begin_of_text|>":  bosTokenId      = uid
            case "<|im_start|>":       imStartId       = uid
            case "<|im_end|>":         eosTokenId      = uid
            case "<|start_header_id|>": startHeaderId  = uid; isLlama3Chat = true
            case "<|end_header_id|>":  endHeaderId     = uid
            case "<|eot_id|>":         eosTokenId      = uid
            case "<tool_call>":        toolCallStartId = uid
            case "</tool_call>":       toolCallEndId   = uid
            case "<tool_response>":    toolRespStartId = uid
            case "</tool_response>":   toolRespEndId   = uid
            default: break
            }
        }
        if isLlama3Chat {
            let l3Pat = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            self.preTokenizerRegex = try! NSRegularExpression(pattern: l3Pat, options: [])
        }
        mergeRanks.reserveCapacity(merges.count)
        for (r, m) in merges.enumerated() { mergeRanks[m] = r }
        let markerNames = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]
        specialMarkers = markerNames.compactMap { name in
            guard let id = tokenToId[name] else { return nil }
            return (name, id)
        }
    }

    func decodeTokenToRawBytes(_ id: Int) -> [UInt8] {
        if id == Int(eosTokenId) || id == Int(eotTokenId) || (isLlama3Chat && id == Int(bosTokenId)) { return [] }
        if id >= Int(eotTokenId) {
            let s = tokens[id]
            if s.hasPrefix("[PAD") || s.hasPrefix("<|") { return [] }
            return Array(s.utf8)
        }
        var out: [UInt8] = []
        for sc in tokens[id].unicodeScalars {
            if let b = unicodeToByte[sc] { out.append(b) }
            else { for u in String(sc).utf8 { out.append(u) } }
        }
        return out
    }

    private func bpePiece(_ piece: String) -> [UInt32] {
        var word = piece.utf8.map { String(byteToUnicode[$0]!) }
        if word.isEmpty { return [] }
        while word.count > 1 {
            var bestRank = Int.max; var bestIdx = -1
            for i in 0..<(word.count - 1) {
                if let r = mergeRanks[word[i] + " " + word[i + 1]], r < bestRank { bestRank = r; bestIdx = i }
            }
            if bestIdx == -1 { break }
            word[bestIdx] += word[bestIdx + 1]; word.remove(at: bestIdx + 1)
        }
        return word.compactMap { tokenToId[$0] }
    }

    func encodePlain(_ text: String) -> [UInt32] {
        if text.isEmpty { return [] }
        let ns = text as NSString
        return preTokenizerRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
            .flatMap { bpePiece(ns.substring(with: $0.range)) }
    }

    func encodeText(_ text: String) -> [UInt32] {
        if text.isEmpty { return [] }
        if !text.contains("<") { return encodePlain(text) }
        var out: [UInt32] = []
        var rem = text[...]
        while !rem.isEmpty {
            var earliestRange: Range<Substring.Index>? = nil
            var earliestID: UInt32 = 0
            for (marker, tid) in specialMarkers {
                if let r = rem.range(of: marker) {
                    if earliestRange == nil || r.lowerBound < earliestRange!.lowerBound {
                        earliestRange = r
                        earliestID = tid
                    }
                }
            }
            if let r = earliestRange {
                if r.lowerBound > rem.startIndex {
                    out.append(contentsOf: encodePlain(String(rem[rem.startIndex..<r.lowerBound])))
                }
                out.append(earliestID)
                rem = rem[r.upperBound...]
            } else {
                out.append(contentsOf: encodePlain(String(rem)))
                break
            }
        }
        return out
    }

    func encodeChatTurn(userText: String, systemText: String?, isFirstTurn: Bool) -> [UInt32] {
        if isLlama3Chat {
            var ids: [UInt32] = []
            let nl2 = encodePlain("\n\n")
            if isFirstTurn {
                ids.append(bosTokenId)
                if let sys = systemText, !sys.isEmpty {
                    ids.append(startHeaderId); ids.append(contentsOf: encodePlain("system")); ids.append(endHeaderId)
                    ids.append(contentsOf: nl2); ids.append(contentsOf: encodeText(sys)); ids.append(eosTokenId)
                }
            } else {
                ids.append(eosTokenId)
            }
            ids.append(startHeaderId); ids.append(contentsOf: encodePlain("user")); ids.append(endHeaderId)
            ids.append(contentsOf: nl2); ids.append(contentsOf: encodeText(userText)); ids.append(eosTokenId)
            ids.append(startHeaderId); ids.append(contentsOf: encodePlain("assistant")); ids.append(endHeaderId)
            ids.append(contentsOf: nl2)
            return ids
        }
        let nl = encodePlain("\n")
        var ids: [UInt32] = []
        if isFirstTurn {
            if let sys = systemText, !sys.isEmpty {
                ids.append(imStartId); ids.append(contentsOf: encodeText("system\n" + sys))
                ids.append(eosTokenId); ids.append(contentsOf: nl)
            }
        } else {
            ids.append(eosTokenId); ids.append(contentsOf: nl)
        }
        ids.append(imStartId); ids.append(contentsOf: encodeText("user\n" + userText))
        ids.append(eosTokenId); ids.append(contentsOf: nl)
        ids.append(imStartId); ids.append(contentsOf: encodePlain("assistant\n"))
        return ids
    }

    // Exact implementation of Qwen3/Qwen2 ChatML & Llama-3 chat templates
    func encodeOpenAIChat(messages: [OAIMessage], toolsJSON: [String]) -> [UInt32] {
        if isLlama3Chat {
            var ids: [UInt32] = [bosTokenId]
            let nl2 = encodePlain("\n\n")
            for msg in messages {
                let role = (msg.role == "developer") ? "system" : msg.role
                ids.append(startHeaderId); ids.append(contentsOf: encodePlain(role)); ids.append(endHeaderId)
                ids.append(contentsOf: nl2); ids.append(contentsOf: encodeText(msg.content)); ids.append(eosTokenId)
            }
            ids.append(startHeaderId); ids.append(contentsOf: encodePlain("assistant")); ids.append(endHeaderId)
            ids.append(contentsOf: nl2)
            return ids
        }
        let nl = encodePlain("\n")
        var ids: [UInt32] = []

        let hasFirstSystem = !messages.isEmpty && (messages[0].role == "system" || messages[0].role == "developer")
        let firstSysContent = hasFirstSystem ? messages[0].content : ""

        if !toolsJSON.isEmpty {
            var sysText = "system\n"
            if hasFirstSystem && !firstSysContent.isEmpty {
                sysText += firstSysContent + "\n\n"
            }
            sysText += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
            for t in toolsJSON {
                sysText += "\n" + t
            }
            sysText += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            ids.append(imStartId)
            ids.append(contentsOf: encodePlain(sysText))
            ids.append(toolCallStartId)
            ids.append(contentsOf: encodePlain("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"))
            ids.append(toolCallEndId)
            ids.append(eosTokenId)
            ids.append(contentsOf: nl)
        } else if hasFirstSystem {
            ids.append(imStartId)
            ids.append(contentsOf: encodeText("system\n" + firstSysContent))
            ids.append(eosTokenId)
            ids.append(contentsOf: nl)
        }

        for (idx, msg) in messages.enumerated() {
            let role = (msg.role == "developer") ? "system" : msg.role
            if idx == 0 && role == "system" { continue }

            if role == "user" || role == "system" {
                ids.append(imStartId)
                ids.append(contentsOf: encodeText(role + "\n" + msg.content))
                ids.append(eosTokenId)
                ids.append(contentsOf: nl)
            } else if role == "assistant" {
                ids.append(imStartId)
                ids.append(contentsOf: encodeText("assistant\n" + msg.content))
                if !msg.toolCalls.isEmpty {
                    for (tcIdx, tc) in msg.toolCalls.enumerated() {
                        if (tcIdx == 0 && !msg.content.isEmpty) || tcIdx > 0 {
                            ids.append(contentsOf: nl)
                        }
                        ids.append(toolCallStartId)
                        let payload = "\n{\"name\": \"\(tc.name)\", \"arguments\": \(tc.argumentsJSON)}\n"
                        ids.append(contentsOf: encodePlain(payload))
                        ids.append(toolCallEndId)
                    }
                }
                ids.append(eosTokenId)
                ids.append(contentsOf: nl)
            } else if role == "tool" {
                let prevRole = idx > 0 ? messages[idx - 1].role : ""
                let nextRole = (idx + 1 < messages.count) ? messages[idx + 1].role : ""
                if idx == 0 || prevRole != "tool" {
                    ids.append(imStartId)
                    ids.append(contentsOf: encodePlain("user"))
                }
                ids.append(contentsOf: nl)
                ids.append(toolRespStartId)
                ids.append(contentsOf: encodeText("\n" + msg.content + "\n"))
                ids.append(toolRespEndId)
                if idx + 1 == messages.count || nextRole != "tool" {
                    ids.append(eosTokenId)
                    ids.append(contentsOf: nl)
                }
            }
        }

        ids.append(imStartId)
        ids.append(contentsOf: encodePlain("assistant\n"))
        return ids
    }
}

// ----------------------------------------------------------------------------
// Generic GGUF Dequantizer (F32, F16, Q4_0, Q8_0, Q4_K, Q6_K) -> F32 -> Q8M3/Q4M3
// ----------------------------------------------------------------------------
@inline(__always)
func ggufRowBytes(type: UInt32, cols: Int) -> Int {
    switch type {
    case 0:  return cols * 4
    case 1:  return cols * 2
    case 2:  return (cols / 32) * 18
    case 8:  return (cols / 32) * 34
    case 12: return (cols / 256) * 144
    case 14: return (cols / 256) * 210
    default:
        fputs("[turbo-vmm error] unsupported GGUF tensor type \(type)\n", stderr)
        exit(1)
    }
}

func dequantGGUFRowToF32(src: UnsafeRawPointer, type: UInt32, cols: Int, dst: UnsafeMutablePointer<Float>) {
    switch type {
    case 0: // F32
        memcpy(dst, src, cols * 4)
    case 1: // F16
        let p = src.assumingMemoryBound(to: UInt16.self)
        for i in 0..<cols { dst[i] = Float(Float16(bitPattern: p[i])) }
    case 2: // Q4_0 (18B / 32 elems)
        let nb = cols / 32
        for b in 0..<nb {
            let blk = src.advanced(by: b * 18)
            let d = Float(Float16(bitPattern: blk.loadUnaligned(fromByteOffset: 0, as: UInt16.self)))
            let qs = blk.advanced(by: 2).assumingMemoryBound(to: UInt8.self)
            let out = dst.advanced(by: b * 32)
            for l in 0..<16 {
                let v = qs[l]
                out[l]      = d * Float(Int32(v & 0x0F) - 8)
                out[l + 16] = d * Float(Int32(v >> 4) - 8)
            }
        }
    case 8: // Q8_0 (34B / 32 elems)
        let nb = cols / 32
        for b in 0..<nb {
            let blk = src.advanced(by: b * 34)
            let d = Float(Float16(bitPattern: blk.loadUnaligned(fromByteOffset: 0, as: UInt16.self)))
            let qs = blk.advanced(by: 2).assumingMemoryBound(to: Int8.self)
            let out = dst.advanced(by: b * 32)
            for l in 0..<32 { out[l] = d * Float(qs[l]) }
        }
    case 12: // Q4_K (144B / 256 elems)
        let nb = cols / 256
        for b in 0..<nb {
            let blk = src.advanced(by: b * 144)
            let d    = Float(Float16(bitPattern: blk.loadUnaligned(fromByteOffset: 0, as: UInt16.self)))
            let dmin = Float(Float16(bitPattern: blk.loadUnaligned(fromByteOffset: 2, as: UInt16.self)))
            let sc   = blk.advanced(by: 4).assumingMemoryBound(to: UInt8.self)
            let qs   = blk.advanced(by: 16).assumingMemoryBound(to: UInt8.self)
            let out  = dst.advanced(by: b * 256)
            @inline(__always)
            func getScaleMin(_ j: Int) -> (UInt8, UInt8) {
                if j < 4 {
                    return (sc[j] & 63, sc[j + 4] & 63)
                } else {
                    let s = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)
                    let m = (sc[j + 4] >> 4)   | ((sc[j] >> 6) << 4)
                    return (s, m)
                }
            }
            for isub in 0..<4 {
                let (sc0, m0) = getScaleMin(isub * 2)
                let (sc1, m1) = getScaleMin(isub * 2 + 1)
                let d1 = d * Float(sc0); let min1 = dmin * Float(m0)
                let d2 = d * Float(sc1); let min2 = dmin * Float(m1)
                let q = qs.advanced(by: isub * 32)
                let o = out.advanced(by: isub * 64)
                for l in 0..<32 {
                    let v = q[l]
                    o[l]      = d1 * Float(v & 0x0F) - min1
                    o[l + 32] = d2 * Float(v >> 4)   - min2
                }
            }
        }
    case 14: // Q6_K (210B / 256 elems)
        let nb = cols / 256
        for b in 0..<nb {
            let blk = src.advanced(by: b * 210)
            let ql = blk.assumingMemoryBound(to: UInt8.self)
            let qh = blk.advanced(by: 128).assumingMemoryBound(to: UInt8.self)
            let sc = blk.advanced(by: 192).assumingMemoryBound(to: Int8.self)
            let d  = Float(Float16(bitPattern: blk.loadUnaligned(fromByteOffset: 208, as: UInt16.self)))
            let out = dst.advanced(by: b * 256)
            for half in 0..<2 {
                let n = half * 128
                let qlP = ql.advanced(by: half * 64)
                let qhP = qh.advanced(by: half * 32)
                let scP = sc.advanced(by: half * 8)
                let o   = out.advanced(by: n)
                for l in 0..<32 {
                    let isIdx = l >> 4
                    let ql0 = qlP[l]; let ql1 = qlP[l + 32]; let qhv = qhP[l]
                    let q1 = Int32((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32
                    let q2 = Int32((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32
                    let q3 = Int32((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32
                    let q4 = Int32((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32
                    o[l +  0] = d * Float(scP[isIdx + 0]) * Float(q1)
                    o[l + 32] = d * Float(scP[isIdx + 2]) * Float(q2)
                    o[l + 64] = d * Float(scP[isIdx + 4]) * Float(q3)
                    o[l + 96] = d * Float(scP[isIdx + 6]) * Float(q4)
                }
            }
        }
    default:
        fputs("[turbo-vmm error] unsupported GGUF tensor type \(type)\n", stderr)
        exit(1)
    }
}

@inline(__always)
func quantizeF32Block32ToQ8(src: UnsafePointer<Float>, dstQ: UnsafeMutablePointer<Int8>) -> UInt16 {
    var amax: Float = 0.0
    for k in 0..<32 {
        let a = abs(src[k])
        if a > amax { amax = a }
    }
    if amax == 0.0 {
        memset(dstQ, 0, 32)
        return 0
    }
    let d16 = Float16(amax * (1.0 / 127.0))
    let df = Float(d16)
    if df == 0.0 {
        memset(dstQ, 0, 32)
        return 0
    }
    let invD = 1.0 / df
    for k in 0..<32 {
        let q = max(-127, min(127, Int((src[k] * invD).rounded(.toNearestOrEven))))
        dstQ[k] = Int8(q)
    }
    return d16.bitPattern
}

@inline(__always)
func quantizeF32Block32ToQ4(src: UnsafePointer<Float>, outU4: UnsafeMutablePointer<UInt8>) -> (UInt16, UInt16) {
    var wMin = src[0]; var wMax = src[0]
    for k in 1..<32 {
        let v = src[k]
        if v < wMin { wMin = v }
        if v > wMax { wMax = v }
    }
    if wMax == wMin {
        memset(outU4, 0, 32)
        return (0, Float16(wMin).bitPattern)
    }
    let d16 = Float16((wMax - wMin) * (1.0 / 15.0))
    let df  = Float(d16)
    if df == 0.0 {
        memset(outU4, 0, 32)
        return (0, Float16(wMin).bitPattern)
    }
    let invD = 1.0 / df
    var mf = Float(Float16(wMin))
    for _ in 0..<2 {
        var sumRes: Float = 0.0
        for k in 0..<32 {
            let w = src[k]
            let qi = max(0, min(15, Int(((w - mf) * invD).rounded(.toNearestOrEven))))
            outU4[k] = UInt8(qi)
            sumRes += (w - Float(qi) * df)
        }
        mf = Float(Float16(sumRes * (1.0 / 32.0)))
    }
    var finalRes: Float = 0.0
    for k in 0..<32 {
        let w = src[k]
        let qi = max(0, min(15, Int(((w - mf) * invD).rounded(.toNearestOrEven))))
        outU4[k] = UInt8(qi)
        finalRes += (w - Float(qi) * df)
    }
    let mFinal16 = Float16(finalRes * (1.0 / 32.0))
    return (d16.bitPattern, mFinal16.bitPattern)
}

func repackF32RowsToQ8M3(r0: UnsafePointer<Float>, r1: UnsafePointer<Float>,
                         r2: UnsafePointer<Float>, r3: UnsafePointer<Float>,
                         dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                         cols: Int)
{
    let nSB = cols / 128
    var qOut = dstQS
    var sOut = dstSC
    for sb in 0..<nSB {
        for bSub in 0..<4 {
            let off = (sb * 4 + bSub) * 32
            let s0 = UInt64(quantizeF32Block32ToQ8(src: r0.advanced(by: off), dstQ: qOut.advanced(by: 0   + bSub * 32).assumingMemoryBound(to: Int8.self)))
            let s1 = UInt64(quantizeF32Block32ToQ8(src: r1.advanced(by: off), dstQ: qOut.advanced(by: 128 + bSub * 32).assumingMemoryBound(to: Int8.self)))
            let s2 = UInt64(quantizeF32Block32ToQ8(src: r2.advanced(by: off), dstQ: qOut.advanced(by: 256 + bSub * 32).assumingMemoryBound(to: Int8.self)))
            let s3 = UInt64(quantizeF32Block32ToQ8(src: r3.advanced(by: off), dstQ: qOut.advanced(by: 384 + bSub * 32).assumingMemoryBound(to: Int8.self)))
            sOut.storeBytes(of: s0 | (s1 << 16) | (s2 << 32) | (s3 << 48), toByteOffset: bSub * 8, as: UInt64.self)
        }
        qOut = qOut.advanced(by: 512)
        sOut = sOut.advanced(by: 32)
    }
}

func repackF32RowsToQ4M3(r0: UnsafePointer<Float>, r1: UnsafePointer<Float>,
                         r2: UnsafePointer<Float>, r3: UnsafePointer<Float>,
                         dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                         cols: Int)
{
    let nSB = cols / 128
    var qOut = dstQS
    var sOut = dstSC
    var u0 = [UInt8](repeating: 0, count: 32)
    var u1 = [UInt8](repeating: 0, count: 32)
    var u2 = [UInt8](repeating: 0, count: 32)
    var u3 = [UInt8](repeating: 0, count: 32)
    u0.withUnsafeMutableBufferPointer { b0 in
    u1.withUnsafeMutableBufferPointer { b1 in
    u2.withUnsafeMutableBufferPointer { b2 in
    u3.withUnsafeMutableBufferPointer { b3 in
        let p0 = b0.baseAddress!; let p1 = b1.baseAddress!
        let p2 = b2.baseAddress!; let p3 = b3.baseAddress!
        for sb in 0..<nSB {
            for bSub in 0..<4 {
                let off = (sb * 4 + bSub) * 32
                let (d0, m0) = quantizeF32Block32ToQ4(src: r0.advanced(by: off), outU4: p0)
                let (d1, m1) = quantizeF32Block32ToQ4(src: r1.advanced(by: off), outU4: p1)
                let (d2, m2) = quantizeF32Block32ToQ4(src: r2.advanced(by: off), outU4: p2)
                let (d3, m3) = quantizeF32Block32ToQ4(src: r3.advanced(by: off), outU4: p3)
                let dPack = UInt64(d0) | (UInt64(d1) << 16) | (UInt64(d2) << 32) | (UInt64(d3) << 48)
                let mPack = UInt64(m0) | (UInt64(m1) << 16) | (UInt64(m2) << 32) | (UInt64(m3) << 48)
                sOut.storeBytes(of: dPack, toByteOffset: bSub * 16 + 0, as: UInt64.self)
                sOut.storeBytes(of: mPack, toByteOffset: bSub * 16 + 8, as: UInt64.self)
                let q01 = qOut.advanced(by: 0   + bSub * 32).assumingMemoryBound(to: UInt8.self)
                let q23 = qOut.advanced(by: 128 + bSub * 32).assumingMemoryBound(to: UInt8.self)
                for k in 0..<32 {
                    q01[k] = p0[k] | (p1[k] << 4)
                    q23[k] = p2[k] | (p3[k] << 4)
                }
            }
            qOut = qOut.advanced(by: 256)
            sOut = sOut.advanced(by: 64)
        }
    }}}}
}

// ----------------------------------------------------------------------------
// Q8M3 Architecture-Specific Superblock Repackers (100% Lossless Q8_0!)
// ----------------------------------------------------------------------------
func repackToQ8M3(r0Base: UnsafeRawPointer, r1Base: UnsafeRawPointer,
                  r2Base: UnsafeRawPointer, r3Base: UnsafeRawPointer,
                  dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                  cols: Int)
{
    let nSB = cols / 128
    var qOut = dstQS
    var sOut = dstSC
    for sb in 0..<nSB {
        for bSub in 0..<4 {
            let blk = sb * 4 + bSub
            let off = blk * 34
            let s0 = UInt64(r0Base.loadUnaligned(fromByteOffset: off, as: UInt16.self))
            let s1 = UInt64(r1Base.loadUnaligned(fromByteOffset: off, as: UInt16.self))
            let s2 = UInt64(r2Base.loadUnaligned(fromByteOffset: off, as: UInt16.self))
            let s3 = UInt64(r3Base.loadUnaligned(fromByteOffset: off, as: UInt16.self))
            sOut.storeBytes(of: s0 | (s1 << 16) | (s2 << 32) | (s3 << 48), toByteOffset: bSub * 8, as: UInt64.self)

            copy32B(qOut.advanced(by: 0   + bSub * 32), r0Base.advanced(by: off + 2))
            copy32B(qOut.advanced(by: 128 + bSub * 32), r1Base.advanced(by: off + 2))
            copy32B(qOut.advanced(by: 256 + bSub * 32), r2Base.advanced(by: off + 2))
            copy32B(qOut.advanced(by: 384 + bSub * 32), r3Base.advanced(by: off + 2))
        }
        qOut = qOut.advanced(by: 512)
        sOut = sOut.advanced(by: 32)
    }
}

func repackMatrixQ8M3(src: UnsafeRawPointer, dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                      cols: Int, rows: Int, ggmlType: UInt32 = 8, parallel: Bool = false)
{
    let nSB = cols / 128
    let groups = rows / 4
    if ggmlType == 8 {
        let rowBytes = (cols / 32) * 34
        let work = { (g: Int) in
            repackToQ8M3(
                r0Base: src.advanced(by: (g * 4 + 0) * rowBytes),
                r1Base: src.advanced(by: (g * 4 + 1) * rowBytes),
                r2Base: src.advanced(by: (g * 4 + 2) * rowBytes),
                r3Base: src.advanced(by: (g * 4 + 3) * rowBytes),
                dstQS: dstQS.advanced(by: g * nSB * 512),
                dstSC: dstSC.advanced(by: g * nSB * 32),
                cols: cols
            )
        }
        if parallel { DispatchQueue.concurrentPerform(iterations: groups, execute: work) }
        else { for g in 0..<groups { work(g) } }
    } else {
        let rowBytes = ggufRowBytes(type: ggmlType, cols: cols)
        let work = { (g: Int) in
            let buf = UnsafeMutablePointer<Float>.allocate(capacity: cols * 4)
            defer { buf.deallocate() }
            let r0 = buf; let r1 = buf.advanced(by: cols)
            let r2 = buf.advanced(by: cols * 2); let r3 = buf.advanced(by: cols * 3)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 0) * rowBytes), type: ggmlType, cols: cols, dst: r0)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 1) * rowBytes), type: ggmlType, cols: cols, dst: r1)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 2) * rowBytes), type: ggmlType, cols: cols, dst: r2)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 3) * rowBytes), type: ggmlType, cols: cols, dst: r3)
            repackF32RowsToQ8M3(r0: r0, r1: r1, r2: r2, r3: r3,
                                dstQS: dstQS.advanced(by: g * nSB * 512),
                                dstSC: dstSC.advanced(by: g * nSB * 32), cols: cols)
        }
        if parallel { DispatchQueue.concurrentPerform(iterations: groups, execute: work) }
        else { for g in 0..<groups { work(g) } }
    }
}

func repackGateUpInterleavedQ8M3(srcGate: UnsafeRawPointer, srcUp: UnsafeRawPointer,
                                 dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                                 cols: Int, hiddenDim: Int, gateType: UInt32 = 8, upType: UInt32 = 8)
{
    let nSB = cols / 128
    let pairs = hiddenDim / 2
    if gateType == 8 && upType == 8 {
        let rowBytes = (cols / 32) * 34
        for p in 0..<pairs {
            repackToQ8M3(
                r0Base: srcGate.advanced(by: (p * 2 + 0) * rowBytes),
                r1Base: srcGate.advanced(by: (p * 2 + 1) * rowBytes),
                r2Base: srcUp.advanced(by:   (p * 2 + 0) * rowBytes),
                r3Base: srcUp.advanced(by:   (p * 2 + 1) * rowBytes),
                dstQS: dstQS.advanced(by: p * nSB * 512),
                dstSC: dstSC.advanced(by: p * nSB * 32),
                cols: cols
            )
        }
    } else {
        let gRowBytes = ggufRowBytes(type: gateType, cols: cols)
        let uRowBytes = ggufRowBytes(type: upType, cols: cols)
        let buf = UnsafeMutablePointer<Float>.allocate(capacity: cols * 4)
        defer { buf.deallocate() }
        let r0 = buf; let r1 = buf.advanced(by: cols)
        let r2 = buf.advanced(by: cols * 2); let r3 = buf.advanced(by: cols * 3)
        for p in 0..<pairs {
            dequantGGUFRowToF32(src: srcGate.advanced(by: (p * 2 + 0) * gRowBytes), type: gateType, cols: cols, dst: r0)
            dequantGGUFRowToF32(src: srcGate.advanced(by: (p * 2 + 1) * gRowBytes), type: gateType, cols: cols, dst: r1)
            dequantGGUFRowToF32(src: srcUp.advanced(by:   (p * 2 + 0) * uRowBytes), type: upType,   cols: cols, dst: r2)
            dequantGGUFRowToF32(src: srcUp.advanced(by:   (p * 2 + 1) * uRowBytes), type: upType,   cols: cols, dst: r3)
            repackF32RowsToQ8M3(r0: r0, r1: r1, r2: r2, r3: r3,
                                dstQS: dstQS.advanced(by: p * nSB * 512),
                                dstSC: dstSC.advanced(by: p * nSB * 32), cols: cols)
        }
    }
}

// ----------------------------------------------------------------------------
// Q4M3 Coalesced Affine 4-Bit Superblock Repackers (`gs=32`, Zero-Bias L2-Optimal)
// ----------------------------------------------------------------------------
@inline(__always)
func quantizeBlock32ToQ4(srcQ8Block: UnsafeRawPointer, outU4: UnsafeMutablePointer<UInt8>) -> (UInt16, UInt16) {
    let sBits = srcQ8Block.loadUnaligned(fromByteOffset: 0, as: UInt16.self)
    let s = Float(Float16(bitPattern: sBits))
    if s == 0.0 {
        memset(outU4, 0, 32)
        return (0, 0)
    }
    let qPtr = srcQ8Block.advanced(by: 2).assumingMemoryBound(to: Int8.self)
    var qMin: Int32 = 127
    var qMax: Int32 = -128
    for k in 0..<32 {
        let v = Int32(qPtr[k])
        if v < qMin { qMin = v }
        if v > qMax { qMax = v }
    }
    var wMin = Float(qMin) * s
    var wMax = Float(qMax) * s
    if wMin > wMax { swap(&wMin, &wMax) }
    if wMax == wMin {
        memset(outU4, 0, 32)
        return (0, Float16(wMin).bitPattern)
    }
    let d16 = Float16((wMax - wMin) * (1.0 / 15.0))
    let df  = Float(d16)
    if df == 0.0 {
        memset(outU4, 0, 32)
        return (0, Float16(wMin).bitPattern)
    }
    let invD = 1.0 / df
    var mf = Float(Float16(wMin))
    for _ in 0..<2 {
        var sumRes: Float = 0.0
        for k in 0..<32 {
            let w = Float(qPtr[k]) * s
            let qi = max(0, min(15, Int(((w - mf) * invD).rounded(.toNearestOrEven))))
            outU4[k] = UInt8(qi)
            sumRes += (w - Float(qi) * df)
        }
        mf = Float(Float16(sumRes * (1.0 / 32.0)))
    }
    var finalRes: Float = 0.0
    for k in 0..<32 {
        let w = Float(qPtr[k]) * s
        let qi = max(0, min(15, Int(((w - mf) * invD).rounded(.toNearestOrEven))))
        outU4[k] = UInt8(qi)
        finalRes += (w - Float(qi) * df)
    }
    let mFinal16 = Float16(finalRes * (1.0 / 32.0))
    return (d16.bitPattern, mFinal16.bitPattern)
}

func repackToQ4M3(r0Base: UnsafeRawPointer, r1Base: UnsafeRawPointer,
                  r2Base: UnsafeRawPointer, r3Base: UnsafeRawPointer,
                  dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                  cols: Int)
{
    let nSB = cols / 128
    var qOut = dstQS
    var sOut = dstSC
    var u0 = [UInt8](repeating: 0, count: 32)
    var u1 = [UInt8](repeating: 0, count: 32)
    var u2 = [UInt8](repeating: 0, count: 32)
    var u3 = [UInt8](repeating: 0, count: 32)

    u0.withUnsafeMutableBufferPointer { b0 in
    u1.withUnsafeMutableBufferPointer { b1 in
    u2.withUnsafeMutableBufferPointer { b2 in
    u3.withUnsafeMutableBufferPointer { b3 in
        let p0 = b0.baseAddress!; let p1 = b1.baseAddress!
        let p2 = b2.baseAddress!; let p3 = b3.baseAddress!
        for sb in 0..<nSB {
            for bSub in 0..<4 {
                let off = (sb * 4 + bSub) * 34
                let (d0, m0) = quantizeBlock32ToQ4(srcQ8Block: r0Base.advanced(by: off), outU4: p0)
                let (d1, m1) = quantizeBlock32ToQ4(srcQ8Block: r1Base.advanced(by: off), outU4: p1)
                let (d2, m2) = quantizeBlock32ToQ4(srcQ8Block: r2Base.advanced(by: off), outU4: p2)
                let (d3, m3) = quantizeBlock32ToQ4(srcQ8Block: r3Base.advanced(by: off), outU4: p3)

                let dPack = UInt64(d0) | (UInt64(d1) << 16) | (UInt64(d2) << 32) | (UInt64(d3) << 48)
                let mPack = UInt64(m0) | (UInt64(m1) << 16) | (UInt64(m2) << 32) | (UInt64(m3) << 48)
                sOut.storeBytes(of: dPack, toByteOffset: bSub * 16 + 0, as: UInt64.self)
                sOut.storeBytes(of: mPack, toByteOffset: bSub * 16 + 8, as: UInt64.self)

                let q01 = qOut.advanced(by: 0   + bSub * 32).assumingMemoryBound(to: UInt8.self)
                let q23 = qOut.advanced(by: 128 + bSub * 32).assumingMemoryBound(to: UInt8.self)
                for k in 0..<32 {
                    q01[k] = p0[k] | (p1[k] << 4)
                    q23[k] = p2[k] | (p3[k] << 4)
                }
            }
            qOut = qOut.advanced(by: 256)
            sOut = sOut.advanced(by: 64)
        }
    }}}}
}

func repackMatrixQ4M3(src: UnsafeRawPointer, dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                      cols: Int, rows: Int, ggmlType: UInt32 = 8, parallel: Bool = false)
{
    let nSB = cols / 128
    let groups = rows / 4
    if ggmlType == 8 {
        let rowBytes = (cols / 32) * 34
        let work = { (g: Int) in
            repackToQ4M3(
                r0Base: src.advanced(by: (g * 4 + 0) * rowBytes),
                r1Base: src.advanced(by: (g * 4 + 1) * rowBytes),
                r2Base: src.advanced(by: (g * 4 + 2) * rowBytes),
                r3Base: src.advanced(by: (g * 4 + 3) * rowBytes),
                dstQS: dstQS.advanced(by: g * nSB * 256),
                dstSC: dstSC.advanced(by: g * nSB * 64),
                cols: cols
            )
        }
        if parallel { DispatchQueue.concurrentPerform(iterations: groups, execute: work) }
        else { for g in 0..<groups { work(g) } }
    } else {
        let rowBytes = ggufRowBytes(type: ggmlType, cols: cols)
        let work = { (g: Int) in
            let buf = UnsafeMutablePointer<Float>.allocate(capacity: cols * 4)
            defer { buf.deallocate() }
            let r0 = buf; let r1 = buf.advanced(by: cols)
            let r2 = buf.advanced(by: cols * 2); let r3 = buf.advanced(by: cols * 3)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 0) * rowBytes), type: ggmlType, cols: cols, dst: r0)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 1) * rowBytes), type: ggmlType, cols: cols, dst: r1)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 2) * rowBytes), type: ggmlType, cols: cols, dst: r2)
            dequantGGUFRowToF32(src: src.advanced(by: (g * 4 + 3) * rowBytes), type: ggmlType, cols: cols, dst: r3)
            repackF32RowsToQ4M3(r0: r0, r1: r1, r2: r2, r3: r3,
                                dstQS: dstQS.advanced(by: g * nSB * 256),
                                dstSC: dstSC.advanced(by: g * nSB * 64), cols: cols)
        }
        if parallel { DispatchQueue.concurrentPerform(iterations: groups, execute: work) }
        else { for g in 0..<groups { work(g) } }
    }
}

func repackGateUpInterleavedQ4M3(srcGate: UnsafeRawPointer, srcUp: UnsafeRawPointer,
                                 dstQS: UnsafeMutableRawPointer, dstSC: UnsafeMutableRawPointer,
                                 cols: Int, hiddenDim: Int, gateType: UInt32 = 8, upType: UInt32 = 8)
{
    let nSB = cols / 128
    let pairs = hiddenDim / 2
    if gateType == 8 && upType == 8 {
        let rowBytes = (cols / 32) * 34
        for p in 0..<pairs {
            repackToQ4M3(
                r0Base: srcGate.advanced(by: (p * 2 + 0) * rowBytes),
                r1Base: srcGate.advanced(by: (p * 2 + 1) * rowBytes),
                r2Base: srcUp.advanced(by:   (p * 2 + 0) * rowBytes),
                r3Base: srcUp.advanced(by:   (p * 2 + 1) * rowBytes),
                dstQS: dstQS.advanced(by: p * nSB * 256),
                dstSC: dstSC.advanced(by: p * nSB * 64),
                cols: cols
            )
        }
    } else {
        let gRowBytes = ggufRowBytes(type: gateType, cols: cols)
        let uRowBytes = ggufRowBytes(type: upType, cols: cols)
        let buf = UnsafeMutablePointer<Float>.allocate(capacity: cols * 4)
        defer { buf.deallocate() }
        let r0 = buf; let r1 = buf.advanced(by: cols)
        let r2 = buf.advanced(by: cols * 2); let r3 = buf.advanced(by: cols * 3)
        for p in 0..<pairs {
            dequantGGUFRowToF32(src: srcGate.advanced(by: (p * 2 + 0) * gRowBytes), type: gateType, cols: cols, dst: r0)
            dequantGGUFRowToF32(src: srcGate.advanced(by: (p * 2 + 1) * gRowBytes), type: gateType, cols: cols, dst: r1)
            dequantGGUFRowToF32(src: srcUp.advanced(by:   (p * 2 + 0) * uRowBytes), type: upType,   cols: cols, dst: r2)
            dequantGGUFRowToF32(src: srcUp.advanced(by:   (p * 2 + 1) * uRowBytes), type: upType,   cols: cols, dst: r3)
            repackF32RowsToQ4M3(r0: r0, r1: r1, r2: r2, r3: r3,
                                dstQS: dstQS.advanced(by: p * nSB * 256),
                                dstSC: dstSC.advanced(by: p * nSB * 64), cols: cols)
        }
    }
}

struct BumpArena {
    let baseHost: UnsafeMutableRawPointer
    let capacity: Int
    var cursor: Int = 0
    mutating func alloc(_ bytes: Int, align: Int = 128) -> (UnsafeMutableRawPointer, Int) {
        cursor = alignUp(cursor, align)
        let off = cursor; cursor += bytes
        precondition(cursor <= capacity, "Arena overflow")
        return (baseHost.advanced(by: off), off)
    }
}

// ----------------------------------------------------------------------------
// Fused Apple M3 Metal Megakernels (Q8M3 / Q4M3 + FP16 / Q8_0 KV-Cache)
// ----------------------------------------------------------------------------
let turboMetalSource = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void k_embed_q8m3(
    device float* x_out             [[buffer(0)]],
    device const char* w_qs         [[buffer(1)]],
    device const half* w_sc         [[buffer(2)]],
    device const uint* tok_ids      [[buffer(3)]],
    constant uint2& params          [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint b   = gid.y;
    uint dim = params.x;
    if (col >= dim || b >= params.y) return;

    uint row  = tok_ids[b];
    uint n_sb = dim >> 7;
    uint g    = row >> 2;
    uint r4   = row & 3;
    uint sb   = col >> 7;
    uint rem  = col & 127;
    uint bsub = rem >> 5;

    ulong qs_idx = (ulong(g) * n_sb + sb) * 512UL + r4 * 128UL + rem;
    ulong sc_idx = (ulong(g) * n_sb + sb) * 16UL  + bsub * 4UL + r4;
    x_out[b * dim + col] = float(w_qs[qs_idx]) * float(w_sc[sc_idx]);
}

kernel void k_embed_q4m3(
    device float* x_out             [[buffer(0)]],
    device const uchar* w_qs        [[buffer(1)]],
    device const half* w_sc         [[buffer(2)]],
    device const uint* tok_ids      [[buffer(3)]],
    constant uint2& params          [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint b   = gid.y;
    uint dim = params.x;
    if (col >= dim || b >= params.y) return;

    uint row  = tok_ids[b];
    uint n_sb = dim >> 7;
    uint g    = row >> 2;
    uint r4   = row & 3;
    uint sb   = col >> 7;
    uint rem  = col & 127;
    uint bsub = rem >> 5;

    ulong qs_idx = (ulong(g) * n_sb + sb) * 256UL + ulong(r4 >> 1) * 128UL + rem;
    uchar packed = w_qs[qs_idx];
    uint  q      = (r4 & 1) ? (packed >> 4) : (packed & 0x0Fu);
    ulong sc_base = (ulong(g) * n_sb + sb) * 32UL + bsub * 8UL;
    float d = float(w_sc[sc_base + r4]);
    float m = float(w_sc[sc_base + 4UL + r4]);
    x_out[b * dim + col] = float(q) * d + m;
}

kernel void k_rmsnorm_fast(
    device float* dst               [[buffer(0)]],
    device const float* src         [[buffer(1)]],
    device const float* norm_w      [[buffer(2)]],
    constant uint2& p               [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint dim = p.x;
    device const float* x = src + ulong(tgid) * dim;
    device float* y       = dst + ulong(tgid) * dim;

    float sq = 0.0f;
    for (uint i = tid * 4; i < dim; i += 1024) {
        float4 v = *reinterpret_cast<device const float4*>(x + i);
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (lane == 0) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(v / float(dim) + as_type<float>(p.y));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = sg_sums[0];
    for (uint i = tid * 4; i < dim; i += 1024) {
        float4 v = *reinterpret_cast<device const float4*>(x + i);
        float4 w = *reinterpret_cast<device const float4*>(norm_w + i);
        *reinterpret_cast<device float4*>(y + i) = (v * scale) * w;
    }
}

kernel void k_rmsnorm_f16(
    device half* dst_h              [[buffer(0)]],
    device const float* src         [[buffer(1)]],
    device const float* norm_w      [[buffer(2)]],
    constant uint2& p               [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint dim = p.x;
    device const float* x = src   + ulong(tgid) * dim;
    device half* y        = dst_h + ulong(tgid) * dim;

    float sq = 0.0f;
    for (uint i = tid * 4; i < dim; i += 1024) {
        float4 v = *reinterpret_cast<device const float4*>(x + i);
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (lane == 0) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(v / float(dim) + as_type<float>(p.y));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = sg_sums[0];
    for (uint i = tid * 4; i < dim; i += 1024) {
        float4 v = *reinterpret_cast<device const float4*>(x + i);
        float4 w = *reinterpret_cast<device const float4*>(norm_w + i);
        *reinterpret_cast<device half4*>(y + i) = half4((v * scale) * w);
    }
}

struct FusedQKVArgs {
    ulong qkv_qs_off;
    ulong qkv_sc_off;
    ulong kv_slot_off_h;
    uint  xb_off_f;
    uint  q_off_f;
    uint  dim;
    uint  q_dim;
    uint  kv_dim;
    uint  batch;
};

inline float4 simd_sum4(float4 v) {
    return float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
}

template <bool IS_Q4>
inline void compute_ws1_or_ws4(
    device const uchar* w_base,
    ulong qs_off, ulong sc_off,
    uint row_group, uint n_sb, uint b_sub, uint lane,
    device const float4* x_base, uint x_stride4, uint batch,
    thread float4& acc0, thread float4& acc1, thread float4& acc2, thread float4& acc3)
{
    acc0 = float4(0.0f);
    if (batch == 1) {
        if (!IS_Q4) {
            device const char4* qs = reinterpret_cast<device const char4*>(w_base + qs_off + ulong(row_group) * n_sb * 512UL);
            device const half4* sc = reinterpret_cast<device const half4*>(w_base + sc_off + ulong(row_group) * n_sb * 32UL);
            #pragma clang loop unroll_count(4)
            for (uint sb = 0; sb < n_sb; ++sb) {
                float4 xv = x_base[sb * 32 + lane];
                float4 s  = float4(sc[sb * 4 + b_sub]);
                device const char4* qsb = qs + sb * 128 + lane;
                float4 d = float4(
                    dot(float4(qsb[0]),  xv),
                    dot(float4(qsb[32]), xv),
                    dot(float4(qsb[64]), xv),
                    dot(float4(qsb[96]), xv)
                );
                acc0 = fma(d, s, acc0);
            }
        } else {
            device const uchar4* qs4 = reinterpret_cast<device const uchar4*>(w_base + qs_off + ulong(row_group) * n_sb * 256UL);
            device const half4*  dm4 = reinterpret_cast<device const half4*>(w_base + sc_off + ulong(row_group) * n_sb * 64UL);
            #pragma clang loop unroll_count(4)
            for (uint sb = 0; sb < n_sb; ++sb) {
                float4 xv = x_base[sb * 32 + lane];
                float  x_sum = xv.x + xv.y + xv.z + xv.w;
                float4 d = float4(dm4[sb * 8 + b_sub * 2 + 0]);
                float4 m = float4(dm4[sb * 8 + b_sub * 2 + 1]);
                uchar4 p01 = qs4[sb * 64 + lane];
                uchar4 p23 = qs4[sb * 64 + 32 + lane];
                float4 dots = float4(
                    dot(float4(p01 & uchar4(15)), xv),
                    dot(float4(p01 >> 4),         xv),
                    dot(float4(p23 & uchar4(15)), xv),
                    dot(float4(p23 >> 4),         xv)
                );
                acc0 = fma(dots, d, fma(m, x_sum, acc0));
            }
        }
        acc0 = simd_sum4(acc0);
    } else {
        acc1 = float4(0.0f); acc2 = float4(0.0f); acc3 = float4(0.0f);
        if (!IS_Q4) {
            device const char4* qs = reinterpret_cast<device const char4*>(w_base + qs_off + ulong(row_group) * n_sb * 512UL);
            device const half4* sc = reinterpret_cast<device const half4*>(w_base + sc_off + ulong(row_group) * n_sb * 32UL);
            for (uint sb = 0; sb < n_sb; ++sb) {
                uint idx = sb * 32 + lane;
                float4 s = float4(sc[sb * 4 + b_sub]);
                device const char4* qsb = qs + sb * 128 + lane;
                float4 w0 = float4(qsb[0]), w1 = float4(qsb[32]), w2 = float4(qsb[64]), w3 = float4(qsb[96]);
                {
                    float4 xv = x_base[idx];
                    acc0 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), s, acc0);
                }
                {
                    float4 xv = x_base[idx + x_stride4];
                    acc1 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), s, acc1);
                }
                if (batch > 2) {
                    {
                        float4 xv = x_base[idx + 2 * x_stride4];
                        acc2 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), s, acc2);
                    }
                    if (batch > 3) {
                        float4 xv = x_base[idx + 3 * x_stride4];
                        acc3 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), s, acc3);
                    }
                }
            }
        } else {
            device const uchar4* qs4 = reinterpret_cast<device const uchar4*>(w_base + qs_off + ulong(row_group) * n_sb * 256UL);
            device const half4*  dm4 = reinterpret_cast<device const half4*>(w_base + sc_off + ulong(row_group) * n_sb * 64UL);
            for (uint sb = 0; sb < n_sb; ++sb) {
                uint idx = sb * 32 + lane;
                float4 d = float4(dm4[sb * 8 + b_sub * 2 + 0]);
                float4 m = float4(dm4[sb * 8 + b_sub * 2 + 1]);
                uchar4 p01 = qs4[sb * 64 + lane];
                uchar4 p23 = qs4[sb * 64 + 32 + lane];
                float4 w0 = float4(p01 & uchar4(15)), w1 = float4(p01 >> 4);
                float4 w2 = float4(p23 & uchar4(15)), w3 = float4(p23 >> 4);
                {
                    float4 xv = x_base[idx];
                    acc0 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc0));
                }
                {
                    float4 xv = x_base[idx + x_stride4];
                    acc1 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc1));
                }
                if (batch > 2) {
                    {
                        float4 xv = x_base[idx + 2 * x_stride4];
                        acc2 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc2));
                    }
                    if (batch > 3) {
                        float4 xv = x_base[idx + 3 * x_stride4];
                        acc3 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc3));
                    }
                }
            }
        }
        acc0 = simd_sum4(acc0);
        acc1 = simd_sum4(acc1);
        if (batch > 2) acc2 = simd_sum4(acc2);
        if (batch > 3) acc3 = simd_sum4(acc3);
    }
}

template <bool IS_Q4>
inline void impl_qkv_gemv(
    device float* ram_f32,
    device const uchar* w_layers,
    device half* k_cache,
    device half* v_cache,
    constant FusedQKVArgs& a,
    uint2 tgid,
    uint sgid,
    uint lane)
{
    uint g = tgid.x * 2 + sgid;
    uint total_groups = (a.q_dim + 2 * a.kv_dim) >> 2;
    if (g >= total_groups) return;

    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    device const float4* x_base = reinterpret_cast<device const float4*>(ram_f32 + a.xb_off_f);
    float4 acc0, acc1, acc2, acc3;
    compute_ws1_or_ws4<IS_Q4>(w_layers, a.qkv_qs_off, a.qkv_sc_off, g, n_sb, b_sub, lane,
                              x_base, a.dim >> 2, a.batch, acc0, acc1, acc2, acc3);

    if (lane == 0) {
        uint row = g * 4;
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
            float4 acc = accs[b_idx];
            if (row < a.q_dim) {
                *reinterpret_cast<device float4*>(ram_f32 + a.q_off_f + b_idx * a.q_dim + row) = acc;
            } else if (row < a.q_dim + a.kv_dim) {
                *reinterpret_cast<device half4*>(k_cache + a.kv_slot_off_h + ulong(b_idx) * a.kv_dim + (row - a.q_dim)) = half4(acc);
            } else {
                *reinterpret_cast<device half4*>(v_cache + a.kv_slot_off_h + ulong(b_idx) * a.kv_dim + (row - a.q_dim - a.kv_dim)) = half4(acc);
            }
        }
    }
}

kernel void k_qkv_fused(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    device half* k_cache            [[buffer(2)]],
    device half* v_cache            [[buffer(3)]],
    constant FusedQKVArgs& a        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_qkv_gemv<false>(ram_f32, w_layers, k_cache, v_cache, a, tgid, sgid, lane);
}

kernel void k_qkv_q4(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    device half* k_cache            [[buffer(2)]],
    device half* v_cache            [[buffer(3)]],
    constant FusedQKVArgs& a        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_qkv_gemv<true>(ram_f32, w_layers, k_cache, v_cache, a, tgid, sgid, lane);
}

struct QKRopeArgs {
    ulong k_slot_off_h;
    uint  q_off_f;
    uint  q_norm_off_bytes;
    uint  k_norm_off_bytes;
    uint  q_bias_off_bytes;
    uint  k_bias_off_bytes;
    uint  v_bias_off_bytes;
    uint  cos_off_f;
    uint  sin_off_f;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  eps_bits;
    uint  pos_off_f;
    uint  flags; // bit 0: has_qk_norm, bit 1: interleaved_rope, bit 2: has_qkv_bias
};

kernel void k_qknorm_rope_fused(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    device half* k_cache            [[buffer(2)]],
    device half* v_cache            [[buffer(3)]],
    constant QKRopeArgs& a          [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h_idx = tgid.x;
    uint b_idx = tgid.y;
    bool has_norm = (a.flags & 1u) != 0;
    bool is_interleaved = (a.flags & 2u) != 0;
    bool has_bias = (a.flags & 4u) != 0;

    if (h_idx >= a.n_heads + a.n_kv_heads) {
        if (!has_bias) return;
        uint vh = h_idx - a.n_heads - a.n_kv_heads;
        if (vh >= a.n_kv_heads) return;
        device half4* v_head_h4 = reinterpret_cast<device half4*>(v_cache + a.k_slot_off_h + ulong(b_idx * a.n_kv_heads + vh) * 128UL);
        float4 val = float4(v_head_h4[lane]) + *reinterpret_cast<device const float4*>(w_global + a.v_bias_off_bytes + (vh * 128 + lane * 4) * 4);
        v_head_h4[lane] = half4(val);
        return;
    }

    bool is_q = (h_idx < a.n_heads);
    float4 v;
    device float4* q_head_f4 = nullptr;
    device half4*  k_head_h4 = nullptr;
    device const float4* norm_f4 = nullptr;

    if (is_q) {
        q_head_f4 = reinterpret_cast<device float4*>(ram_f32 + a.q_off_f + (b_idx * a.n_heads + h_idx) * 128);
        v = q_head_f4[lane];
        if (has_bias) v += *reinterpret_cast<device const float4*>(w_global + a.q_bias_off_bytes + (h_idx * 128 + lane * 4) * 4);
        if (has_norm) norm_f4 = reinterpret_cast<device const float4*>(w_global + a.q_norm_off_bytes);
    } else {
        uint kh = h_idx - a.n_heads;
        k_head_h4 = reinterpret_cast<device half4*>(k_cache + a.k_slot_off_h + ulong(b_idx * a.n_kv_heads + kh) * 128UL);
        v = float4(k_head_h4[lane]);
        if (has_bias) v += *reinterpret_cast<device const float4*>(w_global + a.k_bias_off_bytes + (kh * 128 + lane * 4) * 4);
        if (has_norm) norm_f4 = reinterpret_cast<device const float4*>(w_global + a.k_norm_off_bytes);
    }

    if (has_norm) {
        float sq = simd_sum(dot(v, v));
        float scale = rsqrt(sq * (1.0f / 128.0f) + as_type<float>(a.eps_bits));
        v = (v * scale) * norm_f4[lane];
    }

    uint pos = (a.pos_off_f != 0) ? as_type<uint>(ram_f32[a.pos_off_f + b_idx]) : (a.start_pos + b_idx);
    float4 rot;
    if (is_interleaved) {
        float2 c2 = *reinterpret_cast<device const float2*>(ram_f32 + a.cos_off_f + pos * 64 + lane * 2);
        float2 s2 = *reinterpret_cast<device const float2*>(ram_f32 + a.sin_off_f + pos * 64 + lane * 2);
        rot = float4(v.x * c2.x - v.y * s2.x, v.x * s2.x + v.y * c2.x,
                     v.z * c2.y - v.w * s2.y, v.z * s2.y + v.w * c2.y);
    } else {
        float4 partner = simd_shuffle_xor(v, 16);
        uint j4  = lane & 15;
        float4 c = *reinterpret_cast<device const float4*>(ram_f32 + a.cos_off_f + pos * 64 + j4 * 4);
        float4 s = *reinterpret_cast<device const float4*>(ram_f32 + a.sin_off_f + pos * 64 + j4 * 4);
        rot = (lane < 16) ? (v * c - partner * s) : (v * c + partner * s);
    }
    if (is_q) q_head_f4[lane] = rot;
    else      k_head_h4[lane] = half4(rot);
}

struct QKRopeQ8Args {
    ulong kv_slot_off_elem;
    ulong kv_sc_base_bytes;
    uint  q_off_f;
    uint  k_tmp_off_h;
    uint  v_tmp_off_h;
    uint  q_norm_off_bytes;
    uint  k_norm_off_bytes;
    uint  q_bias_off_bytes;
    uint  k_bias_off_bytes;
    uint  v_bias_off_bytes;
    uint  cos_off_f;
    uint  sin_off_f;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  eps_bits;
    uint  pos_off_f;
    uint  flags; // bit 0: has_qk_norm, bit 1: interleaved_rope, bit 2: has_qkv_bias
};

kernel void k_qknorm_rope_kvq8(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    device uchar* k_cache_q8        [[buffer(2)]],
    device uchar* v_cache_q8        [[buffer(3)]],
    constant QKRopeQ8Args& a        [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h_idx = tgid.x;
    uint b_idx = tgid.y;
    uint pos   = (a.pos_off_f != 0) ? as_type<uint>(ram_f32[a.pos_off_f + b_idx]) : (a.start_pos + b_idx);
    bool has_norm = (a.flags & 1u) != 0;
    bool is_interleaved = (a.flags & 2u) != 0;
    bool has_bias = (a.flags & 4u) != 0;

    if (h_idx < a.n_heads) {
        device float4* q_head_f4 = reinterpret_cast<device float4*>(ram_f32 + a.q_off_f + (b_idx * a.n_heads + h_idx) * 128);
        float4 v = q_head_f4[lane];
        if (has_bias) v += *reinterpret_cast<device const float4*>(w_global + a.q_bias_off_bytes + (h_idx * 128 + lane * 4) * 4);
        if (has_norm) {
            device const float4* norm_f4 = reinterpret_cast<device const float4*>(w_global + a.q_norm_off_bytes);
            float sq = simd_sum(dot(v, v));
            float scale = rsqrt(sq * (1.0f / 128.0f) + as_type<float>(a.eps_bits));
            v = (v * scale) * norm_f4[lane];
        }
        float4 rot;
        if (is_interleaved) {
            float2 c2 = *reinterpret_cast<device const float2*>(ram_f32 + a.cos_off_f + pos * 64 + lane * 2);
            float2 s2 = *reinterpret_cast<device const float2*>(ram_f32 + a.sin_off_f + pos * 64 + lane * 2);
            rot = float4(v.x * c2.x - v.y * s2.x, v.x * s2.x + v.y * c2.x,
                         v.z * c2.y - v.w * s2.y, v.z * s2.y + v.w * c2.y);
        } else {
            float4 partner = simd_shuffle_xor(v, 16);
            uint j4  = lane & 15;
            float4 c = *reinterpret_cast<device const float4*>(ram_f32 + a.cos_off_f + pos * 64 + j4 * 4);
            float4 s = *reinterpret_cast<device const float4*>(ram_f32 + a.sin_off_f + pos * 64 + j4 * 4);
            rot = (lane < 16) ? (v * c - partner * s) : (v * c + partner * s);
        }
        q_head_f4[lane] = rot;
    } else if (h_idx < a.n_heads + a.n_kv_heads) {
        uint kh = h_idx - a.n_heads;
        device const half4* k_tmp_h4 = reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(ram_f32) + a.k_tmp_off_h + ulong(b_idx * a.n_kv_heads + kh) * 128UL);
        float4 v = float4(k_tmp_h4[lane]);
        if (has_bias) v += *reinterpret_cast<device const float4*>(w_global + a.k_bias_off_bytes + (kh * 128 + lane * 4) * 4);
        if (has_norm) {
            device const float4* norm_f4 = reinterpret_cast<device const float4*>(w_global + a.k_norm_off_bytes);
            float sq = simd_sum(dot(v, v));
            float scale = rsqrt(sq * (1.0f / 128.0f) + as_type<float>(a.eps_bits));
            v = (v * scale) * norm_f4[lane];
        }
        float4 rot;
        if (is_interleaved) {
            float2 c2 = *reinterpret_cast<device const float2*>(ram_f32 + a.cos_off_f + pos * 64 + lane * 2);
            float2 s2 = *reinterpret_cast<device const float2*>(ram_f32 + a.sin_off_f + pos * 64 + lane * 2);
            rot = float4(v.x * c2.x - v.y * s2.x, v.x * s2.x + v.y * c2.x,
                         v.z * c2.y - v.w * s2.y, v.z * s2.y + v.w * c2.y);
        } else {
            float4 partner = simd_shuffle_xor(v, 16);
            uint j4  = lane & 15;
            float4 c = *reinterpret_cast<device const float4*>(ram_f32 + a.cos_off_f + pos * 64 + j4 * 4);
            float4 s = *reinterpret_cast<device const float4*>(ram_f32 + a.sin_off_f + pos * 64 + j4 * 4);
            rot = (lane < 16) ? (v * c - partner * s) : (v * c + partner * s);
        }

        float4 av = fabs(rot);
        float amax = max(max(av.x, av.y), max(av.z, av.w));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q4 = char4(rint(rot * inv_d));

        ulong elem_idx = a.kv_slot_off_elem + ulong(b_idx * a.n_kv_heads + kh) * 128UL + lane * 4UL;
        *reinterpret_cast<device char4*>(k_cache_q8 + elem_idx) = q4;
        if ((lane & 7) == 0) {
            device half* k_sc = reinterpret_cast<device half*>(k_cache_q8 + a.kv_sc_base_bytes);
            k_sc[elem_idx >> 5] = half(d);
        }
    } else {
        uint vh = h_idx - a.n_heads - a.n_kv_heads;
        if (vh >= a.n_kv_heads) return;
        device const half4* v_tmp_h4 = reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(ram_f32) + a.v_tmp_off_h + ulong(b_idx * a.n_kv_heads + vh) * 128UL);
        float4 val = float4(v_tmp_h4[lane]);
        if (has_bias) val += *reinterpret_cast<device const float4*>(w_global + a.v_bias_off_bytes + (vh * 128 + lane * 4) * 4);

        float4 av = fabs(val);
        float amax = max(max(av.x, av.y), max(av.z, av.w));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q4 = char4(rint(val * inv_d));

        ulong elem_idx = a.kv_slot_off_elem + ulong(b_idx * a.n_kv_heads + vh) * 128UL + lane * 4UL;
        *reinterpret_cast<device char4*>(v_cache_q8 + elem_idx) = q4;
        if ((lane & 7) == 0) {
            device half* v_sc = reinterpret_cast<device half*>(v_cache_q8 + a.kv_sc_base_bytes);
            v_sc[elem_idx >> 5] = half(d);
        }
    }
}

struct AttnArgs {
    ulong kv_layer_off_h;
    ulong kv_sc_base_bytes;
    uint  q_off_f;
    uint  out_off_f;
    uint  start_pos;
    uint  batch;
    uint  n_heads;
    uint  kv_mul;
    uint  kv_dim;
    float scale;
    uint  out_is_f16;
    uint  tree_mask_off_f;
};

template <bool KV_Q8>
inline void impl_gqa_flash(
    device float* ram_f32,
    device const uchar* k_raw,
    device const uchar* v_raw,
    constant AttnArgs& a,
    uint2 tgid,
    uint sgid,
    uint lane,
    threadgroup float4* s_o,
    threadgroup float4* s_m,
    threadgroup float4* s_l)
{
    uint groups_per_kv = (a.kv_mul + 3) >> 2;
    uint kv_h = tgid.x / groups_per_kv;
    uint grp  = tgid.x % groups_per_kv;
    uint b    = tgid.y;
    uint n_kv = a.n_heads / a.kv_mul;
    if (kv_h >= n_kv || b >= a.batch) return;

    bool is_tree = (a.tree_mask_off_f != 0);
    uint tree_mask = is_tree ? as_type<uint>(ram_f32[a.tree_mask_off_f + b]) : 0u;
    uint prefix_end = is_tree ? a.start_pos : (a.start_pos + b + 1);
    uint n_valid = min(4u, a.kv_mul - grp * 4);
    uint h_base  = kv_h * a.kv_mul + grp * 4;
    uint q_off0  = (b * a.n_heads + h_base) * 128 + lane * 4;

    float4 q0 = (*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 +   0)) * a.scale;
    float4 q1 = (n_valid > 1) ? ((*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 128)) * a.scale) : float4(0.0f);
    float4 q2 = (n_valid > 2) ? ((*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 256)) * a.scale) : float4(0.0f);
    float4 q3 = (n_valid > 3) ? ((*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 384)) * a.scale) : float4(0.0f);

    float4 m_prev = float4(-1e30f);
    float4 l_sum  = float4(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    if (!KV_Q8) {
        device const half* k_base = reinterpret_cast<device const half*>(k_raw) + a.kv_layer_off_h + kv_h * 128 + lane * 4;
        device const half* v_base = reinterpret_cast<device const half*>(v_raw) + a.kv_layer_off_h + kv_h * 128 + lane * 4;
        for (uint t = sgid; t < prefix_end; t += 8) {
            float4 kf = float4(*reinterpret_cast<device const half4*>(k_base + ulong(t) * a.kv_dim));
            float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
            float4 m_new = max(m_prev, sc4);
            float4 alpha = exp(m_prev - m_new);
            float4 beta  = exp(sc4 - m_new);
            float4 vf = float4(*reinterpret_cast<device const half4*>(v_base + ulong(t) * a.kv_dim));
            o0 = fma(vf, beta.x, o0 * alpha.x);
            o1 = fma(vf, beta.y, o1 * alpha.y);
            o2 = fma(vf, beta.z, o2 * alpha.z);
            o3 = fma(vf, beta.w, o3 * alpha.w);
            l_sum  = fma(l_sum, alpha, beta);
            m_prev = m_new;
        }
        if (is_tree) {
            for (uint j = sgid; j <= b; j += 8) {
                if (((tree_mask >> j) & 1u) != 0) {
                    uint t = a.start_pos + j;
                    float4 kf = float4(*reinterpret_cast<device const half4*>(k_base + ulong(t) * a.kv_dim));
                    float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
                    float4 m_new = max(m_prev, sc4);
                    float4 alpha = exp(m_prev - m_new);
                    float4 beta  = exp(sc4 - m_new);
                    float4 vf = float4(*reinterpret_cast<device const half4*>(v_base + ulong(t) * a.kv_dim));
                    o0 = fma(vf, beta.x, o0 * alpha.x);
                    o1 = fma(vf, beta.y, o1 * alpha.y);
                    o2 = fma(vf, beta.z, o2 * alpha.z);
                    o3 = fma(vf, beta.w, o3 * alpha.w);
                    l_sum  = fma(l_sum, alpha, beta);
                    m_prev = m_new;
                }
            }
        }
    } else {
        ulong head_elem_off = a.kv_layer_off_h + kv_h * 128UL;
        device const char* k_base = reinterpret_cast<device const char*>(k_raw) + head_elem_off + lane * 4;
        device const char* v_base = reinterpret_cast<device const char*>(v_raw) + head_elem_off + lane * 4;
        device const half* k_sc_base = reinterpret_cast<device const half*>(k_raw + a.kv_sc_base_bytes) + (head_elem_off >> 5) + (lane >> 3);
        device const half* v_sc_base = reinterpret_cast<device const half*>(v_raw + a.kv_sc_base_bytes) + (head_elem_off >> 5) + (lane >> 3);
        uint sc_stride = a.kv_dim >> 5;

        for (uint t = sgid; t < prefix_end; t += 8) {
            float ks = float(k_sc_base[ulong(t) * sc_stride]);
            float4 kf = float4(*reinterpret_cast<device const char4*>(k_base + ulong(t) * a.kv_dim)) * ks;
            float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
            float4 m_new = max(m_prev, sc4);
            float4 alpha = exp(m_prev - m_new);
            float4 beta  = exp(sc4 - m_new);
            float vs = float(v_sc_base[ulong(t) * sc_stride]);
            float4 vf = float4(*reinterpret_cast<device const char4*>(v_base + ulong(t) * a.kv_dim)) * vs;
            o0 = fma(vf, beta.x, o0 * alpha.x);
            o1 = fma(vf, beta.y, o1 * alpha.y);
            o2 = fma(vf, beta.z, o2 * alpha.z);
            o3 = fma(vf, beta.w, o3 * alpha.w);
            l_sum  = fma(l_sum, alpha, beta);
            m_prev = m_new;
        }
        if (is_tree) {
            for (uint j = sgid; j <= b; j += 8) {
                if (((tree_mask >> j) & 1u) != 0) {
                    uint t = a.start_pos + j;
                    float ks = float(k_sc_base[ulong(t) * sc_stride]);
                    float4 kf = float4(*reinterpret_cast<device const char4*>(k_base + ulong(t) * a.kv_dim)) * ks;
                    float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
                    float4 m_new = max(m_prev, sc4);
                    float4 alpha = exp(m_prev - m_new);
                    float4 beta  = exp(sc4 - m_new);
                    float vs = float(v_sc_base[ulong(t) * sc_stride]);
                    float4 vf = float4(*reinterpret_cast<device const char4*>(v_base + ulong(t) * a.kv_dim)) * vs;
                    o0 = fma(vf, beta.x, o0 * alpha.x);
                    o1 = fma(vf, beta.y, o1 * alpha.y);
                    o2 = fma(vf, beta.z, o2 * alpha.z);
                    o3 = fma(vf, beta.w, o3 * alpha.w);
                    l_sum  = fma(l_sum, alpha, beta);
                    m_prev = m_new;
                }
            }
        }
    }

    if (lane == 0) {
        s_m[sgid] = m_prev;
        s_l[sgid] = l_sum;
    }
    s_o[(0 * 8 + sgid) * 32 + lane] = o0;
    s_o[(1 * 8 + sgid) * 32 + lane] = o1;
    s_o[(2 * 8 + sgid) * 32 + lane] = o2;
    s_o[(3 * 8 + sgid) * 32 + lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < n_valid) {
        uint q_sub = sgid;
        float m_glob = s_m[0][q_sub];
        #pragma clang loop unroll(full)
        for (uint s = 1; s < 8; ++s) { m_glob = max(m_glob, s_m[s][q_sub]); }
        float4 tot_o = float4(0.0f);
        float  tot_l = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 8; ++s) {
            float l_s = s_l[s][q_sub];
            if (l_s > 0.0f) {
                float w = exp(s_m[s][q_sub] - m_glob);
                tot_o += s_o[(q_sub * 8 + s) * 32 + lane] * w;
                tot_l += l_s * w;
            }
        }
        float4 res_v = tot_o * (1.0f / tot_l);
        uint h_out = h_base + q_sub;
        if (a.out_is_f16 != 0) {
            device half* out_h = reinterpret_cast<device half*>(ram_f32 + a.out_off_f);
            *reinterpret_cast<device half4*>(out_h + ulong(b * a.n_heads + h_out) * 128UL + lane * 4) = half4(res_v);
        } else {
            *reinterpret_cast<device float4*>(ram_f32 + a.out_off_f + (b * a.n_heads + h_out) * 128 + lane * 4) = res_v;
        }
    }
}

kernel void k_gqa_flash(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* k_raw       [[buffer(1)]],
    device const uchar* v_raw       [[buffer(2)]],
    constant AttnArgs& a            [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float4 s_o[4 * 8 * 32];
    threadgroup float4 s_m[8];
    threadgroup float4 s_l[8];
    impl_gqa_flash<false>(ram_f32, k_raw, v_raw, a, tgid, sgid, lane, s_o, s_m, s_l);
}

kernel void k_gqa_flash_q8(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* k_raw       [[buffer(1)]],
    device const uchar* v_raw       [[buffer(2)]],
    constant AttnArgs& a            [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float4 s_o[4 * 8 * 32];
    threadgroup float4 s_m[8];
    threadgroup float4 s_l[8];
    impl_gqa_flash<true>(ram_f32, k_raw, v_raw, a, tgid, sgid, lane, s_o, s_m, s_l);
}

struct GemvAddArgs {
    ulong qs_off;
    ulong sc_off;
    uint  in_off_f;
    uint  out_off_f;
    uint  n_cols;
    uint  d_rows;
    uint  batch;
    uint  overwrite;
};

template <bool IS_Q4>
inline void impl_gemv_res(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GemvAddArgs& a,
    uint2 tgid,
    uint sgid,
    uint lane)
{
    uint g = tgid.x * 2 + sgid;
    if (g >= (a.d_rows >> 2)) return;

    uint n_sb  = a.n_cols >> 7;
    uint b_sub = lane >> 3;
    device const float4* x_base = reinterpret_cast<device const float4*>(ram_f32 + a.in_off_f);
    float4 acc0, acc1, acc2, acc3;
    compute_ws1_or_ws4<IS_Q4>(w_layers, a.qs_off, a.sc_off, g, n_sb, b_sub, lane,
                              x_base, a.n_cols >> 2, a.batch, acc0, acc1, acc2, acc3);
    if (lane == 0) {
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        if (a.overwrite != 0) {
            for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
                *reinterpret_cast<device float4*>(ram_f32 + a.out_off_f + b_idx * a.d_rows + g * 4) = accs[b_idx];
            }
        } else {
            for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
                *reinterpret_cast<device float4*>(ram_f32 + a.out_off_f + b_idx * a.d_rows + g * 4) += accs[b_idx];
            }
        }
    }
}

kernel void k_gemv_residual(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    constant GemvAddArgs& a         [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_gemv_res<false>(ram_f32, w_layers, a, tgid, sgid, lane);
}

kernel void k_gemv_res_q4(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    constant GemvAddArgs& a         [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_gemv_res<true>(ram_f32, w_layers, a, tgid, sgid, lane);
}

struct GateUpArgs {
    ulong gu_qs_off;
    ulong gu_sc_off;
    uint  xb_off_f;
    uint  hb_off_f;
    uint  dim;
    uint  hidden_dim;
    uint  batch;
    uint  pad0;
};

template <bool IS_Q4>
inline void impl_ffn_gu(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GateUpArgs& a,
    uint2 tgid,
    uint sgid,
    uint lane)
{
    uint p = tgid.x * 2 + sgid;
    if (p >= (a.hidden_dim >> 1)) return;

    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    device const float4* x_base = reinterpret_cast<device const float4*>(ram_f32 + a.xb_off_f);
    float4 acc0, acc1, acc2, acc3;
    compute_ws1_or_ws4<IS_Q4>(w_layers, a.gu_qs_off, a.gu_sc_off, p, n_sb, b_sub, lane,
                              x_base, a.dim >> 2, a.batch, acc0, acc1, acc2, acc3);

    if (lane == 0) {
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
            float4 acc = accs[b_idx];
            float g0 = acc.x, g1 = acc.y, u0 = acc.z, u1 = acc.w;
            float h0 = (g0 / (1.0f + exp(-g0))) * u0;
            float h1 = (g1 / (1.0f + exp(-g1))) * u1;
            *reinterpret_cast<device float2*>(ram_f32 + a.hb_off_f + b_idx * a.hidden_dim + p * 2) = float2(h0, h1);
        }
    }
}

kernel void k_ffn_gate_up_swiglu(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    constant GateUpArgs& a          [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_ffn_gu<false>(ram_f32, w_layers, a, tgid, sgid, lane);
}

kernel void k_ffn_gu_q4(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_layers    [[buffer(1)]],
    constant GateUpArgs& a          [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    impl_ffn_gu<true>(ram_f32, w_layers, a, tgid, sgid, lane);
}

struct ClsArgs {
    ulong cls_qs_off;
    ulong cls_sc_off;
    uint  xb_off_f;
    uint  logits_off_f;
    uint  dim;
    uint  vocab_size;
    uint  batch;
    uint  pad0;
};

kernel void k_cls_fast(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    constant ClsArgs& a             [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint g = tgid.x * 2 + sgid;
    if (g >= (a.vocab_size >> 2)) return;

    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    device const float4* x_base = reinterpret_cast<device const float4*>(ram_f32 + a.xb_off_f);
    float4 acc0, acc1, acc2, acc3;
    compute_ws1_or_ws4<false>(w_global, a.cls_qs_off, a.cls_sc_off, g, n_sb, b_sub, lane,
                              x_base, a.dim >> 2, a.batch, acc0, acc1, acc2, acc3);
    if (lane == 0) {
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
            *reinterpret_cast<device float4*>(ram_f32 + a.logits_off_f + b_idx * a.vocab_size + g * 4) = accs[b_idx];
        }
    }
}

kernel void k_cls_q4(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    constant ClsArgs& a             [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint g = tgid.x * 2 + sgid;
    if (g >= (a.vocab_size >> 2)) return;

    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    device const float4* x_base = reinterpret_cast<device const float4*>(ram_f32 + a.xb_off_f);
    float4 acc0, acc1, acc2, acc3;
    compute_ws1_or_ws4<true>(w_global, a.cls_qs_off, a.cls_sc_off, g, n_sb, b_sub, lane,
                             x_base, a.dim >> 2, a.batch, acc0, acc1, acc2, acc3);
    if (lane == 0) {
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
            *reinterpret_cast<device float4*>(ram_f32 + a.logits_off_f + b_idx * a.vocab_size + g * 4) = accs[b_idx];
        }
    }
}
template <bool IS_Q4>
inline void load_weight_row32(
    threadgroup half* sW_row,
    device const uchar* w_layers,
    ulong qs_off, ulong sc_off,
    uint g, uint r4, uint n_sb,
    uint sb, uint bsub, uint col8)
{
    if (!IS_Q4) {
        device const char* qs_g = reinterpret_cast<device const char*>(w_layers + qs_off) + ulong(g) * n_sb * 512UL + r4 * 128UL;
        device const half* sc_g = reinterpret_cast<device const half*>(w_layers + sc_off) + ulong(g) * n_sb * 16UL  + r4;
        half s = sc_g[sb * 16 + bsub * 4];
        device const char* qp = qs_g + sb * 512 + bsub * 32 + col8;
        char4 q0 = *reinterpret_cast<device const char4*>(qp);
        char4 q1 = *reinterpret_cast<device const char4*>(qp + 4);
        *reinterpret_cast<threadgroup half4*>(sW_row + col8)     = half4(q0) * s;
        *reinterpret_cast<threadgroup half4*>(sW_row + col8 + 4) = half4(q1) * s;
    } else {
        uint pair_off = (r4 >> 1) * 128;
        uint shift    = (r4 & 1) * 4;
        device const uchar* qp = w_layers + qs_off + ulong(g) * n_sb * 256UL + pair_off + sb * 256 + bsub * 32 + col8;
        device const half*  dm = reinterpret_cast<device const half*>(w_layers + sc_off + ulong(g) * n_sb * 64UL) + r4;
        half d = dm[sb * 32 + bsub * 8 + 0];
        half m = dm[sb * 32 + bsub * 8 + 4];
        uchar4 u0 = ((*reinterpret_cast<device const uchar4*>(qp))     >> shift) & uchar4(15);
        uchar4 u1 = ((*reinterpret_cast<device const uchar4*>(qp + 4)) >> shift) & uchar4(15);
        *reinterpret_cast<threadgroup half4*>(sW_row + col8)     = fma(half4(u0), half4(d), half4(m));
        *reinterpret_cast<threadgroup half4*>(sW_row + col8 + 4) = fma(half4(u1), half4(d), half4(m));
    }
}

template <bool IS_Q4>
inline void impl_qkv_mma32(
    device float* ram_f32,
    device const uchar* w_layers,
    device half* k_cache,
    device half* v_cache,
    constant FusedQKVArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint n_base = tgid.x * 32;
    uint m_base = tgid.y * 32;
    uint total_rows = a.q_dim + 2 * a.kv_dim;
    if (n_base >= total_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 1152;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g     = (n_base >> 2) + (row32 >> 2);
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            load_weight_row32<IS_Q4>(sW + row32 * 36, w_layers, a.qkv_qs_off, a.qkv_sc_off, g, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + (sg_m + 0) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + (sg_m + 8) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (n_base < a.q_dim) {
        device float* q_dst = ram_f32 + a.q_off_f + ulong(m_base) * a.q_dim + n_base;
        simdgroup_store(c00, q_dst + (sg_m + 0) * a.q_dim + (sg_n + 0), a.q_dim);
        simdgroup_store(c01, q_dst + (sg_m + 0) * a.q_dim + (sg_n + 8), a.q_dim);
        simdgroup_store(c10, q_dst + (sg_m + 8) * a.q_dim + (sg_n + 0), a.q_dim);
        simdgroup_store(c11, q_dst + (sg_m + 8) * a.q_dim + (sg_n + 8), a.q_dim);
    } else {
        threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
        simdgroup_store(c00, sOut + (sg_m + 0) * 32 + (sg_n + 0), 32);
        simdgroup_store(c01, sOut + (sg_m + 0) * 32 + (sg_n + 8), 32);
        simdgroup_store(c10, sOut + (sg_m + 8) * 32 + (sg_n + 0), 32);
        simdgroup_store(c11, sOut + (sg_m + 8) * 32 + (sg_n + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 v0 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + col8);
        float4 v1 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + col8 + 4);
        if (n_base < a.q_dim + a.kv_dim) {
            device half* k_dst = k_cache + a.kv_slot_off_h + ulong(m_base + row32) * a.kv_dim + (n_base - a.q_dim) + col8;
            *reinterpret_cast<device half4*>(k_dst)     = half4(v0);
            *reinterpret_cast<device half4*>(k_dst + 4) = half4(v1);
        } else {
            device half* v_dst = v_cache + a.kv_slot_off_h + ulong(m_base + row32) * a.kv_dim + (n_base - a.q_dim - a.kv_dim) + col8;
            *reinterpret_cast<device half4*>(v_dst)     = half4(v0);
            *reinterpret_cast<device half4*>(v_dst + 4) = half4(v1);
        }
    }
}

kernel void k_qkv_mma32(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_qkv_mma32<false>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

kernel void k_qkv_mma32_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_qkv_mma32<true>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_gemm_res_mma32(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GemvAddArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint n_base = tgid.x * 32;
    uint m_base = tgid.y * 32;
    if (n_base >= a.d_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 1152;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g     = (n_base >> 2) + (row32 >> 2);
    uint r4    = row32 & 3;
    uint n_sb  = a.n_cols >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.in_off_f) + ulong(m_base + row32) * a.n_cols;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            load_weight_row32<IS_Q4>(sW + row32 * 36, w_layers, a.qs_off, a.sc_off, g, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + (sg_m + 0) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + (sg_m + 8) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    simdgroup_store(c00, sOut + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(c01, sOut + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(c10, sOut + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(c11, sOut + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = ram_f32 + a.out_off_f + ulong(m_base + row32) * a.d_rows + n_base + col8;
    *reinterpret_cast<device float4*>(dst)     += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + col8);
    *reinterpret_cast<device float4*>(dst + 4) += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + col8 + 4);
}

kernel void k_gemm_res_mma32(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_gemm_res_mma32<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_gemm_res_mma32_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_gemm_res_mma32<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_ffn_gu_mma32(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GateUpArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint n_base = tgid.x * 32;
    uint m_base = tgid.y * 32;
    if (n_base >= (a.hidden_dim * 2)) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 1152;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1) * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint p     = (n_base >> 2) + (row32 >> 2);
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            load_weight_row32<IS_Q4>(sW + row32 * 36, w_layers, a.gu_qs_off, a.gu_sc_off, p, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + (sg_m + 0) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + (sg_m + 8) * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    simdgroup_store(c00, sOut + (sg_m + 0) * 32 + (sg_n + 0), 32);
    simdgroup_store(c01, sOut + (sg_m + 0) * 32 + (sg_n + 8), 32);
    simdgroup_store(c10, sOut + (sg_m + 8) * 32 + (sg_n + 0), 32);
    simdgroup_store(c11, sOut + (sg_m + 8) * 32 + (sg_n + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint grp2 = (tid & 3) * 2;
    float4 gu0 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + grp2 * 4);
    float4 gu1 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 32 + grp2 * 4 + 4);
    float h0 = (gu0.x / (1.0f + exp(-gu0.x))) * gu0.z;
    float h1 = (gu0.y / (1.0f + exp(-gu0.y))) * gu0.w;
    float h2 = (gu1.x / (1.0f + exp(-gu1.x))) * gu1.z;
    float h3 = (gu1.y / (1.0f + exp(-gu1.y))) * gu1.w;
    device half* hb_dst = reinterpret_cast<device half*>(ram_f32 + a.hb_off_f) + ulong(m_base + row32) * a.hidden_dim + (n_base >> 1) + grp2 * 2;
    *reinterpret_cast<device half4*>(hb_dst) = half4(float4(h0, h1, h2, h3));
}

kernel void k_ffn_gu_mma32(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_ffn_gu_mma32<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_ffn_gu_mma32_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[288];
    impl_ffn_gu_mma32<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_qkv_mma64(
    device float* ram_f32,
    device const uchar* w_layers,
    device half* k_cache,
    device half* v_cache,
    constant FusedQKVArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 64;
    uint n_base = tgid.y * 64;
    uint total_rows = a.q_dim + 2 * a.kv_dim;
    if (n_base >= total_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 2304;

    uint sg_m = (sgid >> 1) * 32;
    uint sg_n = (sgid & 1) * 32;
    simdgroup_float8x8 c[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g0    = (n_base >> 2) + (row32 >> 2);
    uint g1    = g0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in0 = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;
    device const half* x_in1 = x_in0 + 32UL * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)            = *reinterpret_cast<device const half4*>(x_in0 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4)        = *reinterpret_cast<device const half4*>(x_in0 + k_off + 4);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in1 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in1 + k_off + 4);

            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.qkv_qs_off, a.qkv_sc_off, g0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.qkv_qs_off, a.qkv_sc_off, g1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 aM[4], bM[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) simdgroup_load(aM[i], sX + (sg_m + i * 8) * 36 + kk, 36, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) simdgroup_load(bM[j], sW + (sg_n + j * 8) * 36 + kk, 36, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(c[i][j], aM[i], bM[j], c[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (n_base < a.q_dim) {
        device float* q_dst = ram_f32 + a.q_off_f + ulong(m_base) * a.q_dim + n_base;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(c[i][j], q_dst + ulong(sg_m + i * 8) * a.q_dim + (sg_n + j * 8), a.q_dim);
    } else {
        threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
        uint col16 = (tid & 3) * 16;
        device half* base_kv = (n_base < a.q_dim + a.kv_dim)
            ? (k_cache + a.kv_slot_off_h + (n_base - a.q_dim) + col16)
            : (v_cache + a.kv_slot_off_h + (n_base - a.q_dim - a.kv_dim) + col16);
        for (uint pass = 0; pass < 2; ++pass) {
            if ((sgid >> 1) == pass) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(c[i][j], sOut + (i * 8) * 64 + (sg_n + j * 8), 64);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device half* dst = base_kv + ulong(m_base + pass * 32 + row32) * a.kv_dim;
            *reinterpret_cast<device half4*>(dst +  0) = half4(*reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  0));
            *reinterpret_cast<device half4*>(dst +  4) = half4(*reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  4));
            *reinterpret_cast<device half4*>(dst +  8) = half4(*reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  8));
            *reinterpret_cast<device half4*>(dst + 12) = half4(*reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 + 12));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_qkv_mma64(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_qkv_mma64<false>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

kernel void k_qkv_mma64_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_qkv_mma64<true>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_gemm_res_mma64(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GemvAddArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 64;
    uint n_base = tgid.y * 64;
    if (n_base >= a.d_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 2304;

    uint sg_m = (sgid >> 1) * 32;
    uint sg_n = (sgid & 1) * 32;
    simdgroup_float8x8 c[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g0    = (n_base >> 2) + (row32 >> 2);
    uint g1    = g0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.n_cols >> 7;

    device const half* x_in0 = reinterpret_cast<device const half*>(ram_f32 + a.in_off_f) + ulong(m_base + row32) * a.n_cols;
    device const half* x_in1 = x_in0 + 32UL * a.n_cols;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)            = *reinterpret_cast<device const half4*>(x_in0 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4)        = *reinterpret_cast<device const half4*>(x_in0 + k_off + 4);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in1 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in1 + k_off + 4);

            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.qs_off, a.sc_off, g0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.qs_off, a.sc_off, g1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 aM[4], bM[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) simdgroup_load(aM[i], sX + (sg_m + i * 8) * 36 + kk, 36, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) simdgroup_load(bM[j], sW + (sg_n + j * 8) * 36 + kk, 36, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(c[i][j], aM[i], bM[j], c[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    uint col16 = (tid & 3) * 16;
    for (uint pass = 0; pass < 2; ++pass) {
        if ((sgid >> 1) == pass) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(c[i][j], sOut + (i * 8) * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* dst = ram_f32 + a.out_off_f + ulong(m_base + pass * 32 + row32) * a.d_rows + n_base + col16;
        *reinterpret_cast<device float4*>(dst +  0) += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  0);
        *reinterpret_cast<device float4*>(dst +  4) += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  4);
        *reinterpret_cast<device float4*>(dst +  8) += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 +  8);
        *reinterpret_cast<device float4*>(dst + 12) += *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + col16 + 12);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_gemm_res_mma64(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_gemm_res_mma64<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_gemm_res_mma64_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_gemm_res_mma64<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_ffn_gu_mma64(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GateUpArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 64;
    uint n_base = tgid.y * 64;
    if (n_base >= (a.hidden_dim * 2)) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 2304;

    uint sg_m = (sgid >> 1) * 32;
    uint sg_n = (sgid & 1) * 32;
    simdgroup_float8x8 c[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint p0    = (n_base >> 2) + (row32 >> 2);
    uint p1    = p0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in0 = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;
    device const half* x_in1 = x_in0 + 32UL * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)            = *reinterpret_cast<device const half4*>(x_in0 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4)        = *reinterpret_cast<device const half4*>(x_in0 + k_off + 4);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in1 + k_off);
            *reinterpret_cast<threadgroup half4*>(sX + (row32 + 32) * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in1 + k_off + 4);

            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.gu_qs_off, a.gu_sc_off, p0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.gu_qs_off, a.gu_sc_off, p1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 aM[4], bM[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) simdgroup_load(aM[i], sX + (sg_m + i * 8) * 36 + kk, 36, ulong2(0, 0), false);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) simdgroup_load(bM[j], sW + (sg_n + j * 8) * 36 + kk, 36, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(c[i][j], aM[i], bM[j], c[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    uint grp4 = (tid & 3) * 4;
    for (uint pass = 0; pass < 2; ++pass) {
        if ((sgid >> 1) == pass) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(c[i][j], sOut + (i * 8) * 64 + (sg_n + j * 8), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half* hb_dst = reinterpret_cast<device half*>(ram_f32 + a.hb_off_f) + ulong(m_base + pass * 32 + row32) * a.hidden_dim + (n_base >> 1) + grp4 * 2;
        for (uint sub = 0; sub < 2; ++sub) {
            uint gp = grp4 + sub * 2;
            float4 gu0 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + gp * 4);
            float4 gu1 = *reinterpret_cast<threadgroup const float4*>(sOut + row32 * 64 + gp * 4 + 4);
            float h0 = (gu0.x / (1.0f + exp(-gu0.x))) * gu0.z;
            float h1 = (gu0.y / (1.0f + exp(-gu0.y))) * gu0.w;
            float h2 = (gu1.x / (1.0f + exp(-gu1.x))) * gu1.z;
            float h3 = (gu1.y / (1.0f + exp(-gu1.y))) * gu1.w;
            *reinterpret_cast<device half4*>(hb_dst + sub * 4) = half4(float4(h0, h1, h2, h3));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_ffn_gu_mma64(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_ffn_gu_mma64<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_ffn_gu_mma64_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[576];
    impl_ffn_gu_mma64<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

struct FlashScratch {
    half  sQ[16 * 132];
    half  sKV[16 * 132];
    float sS[16 * 16];
    half  sP[16 * 16];
    float sO[16 * 128];
    float sM[16];
    float sL[16];
    float sAlpha[16];
};

template <bool KV_Q8>
inline void impl_gqa_flash_mma(
    device float* ram_f32,
    device const uchar* k_raw,
    device const uchar* v_raw,
    constant AttnArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup FlashScratch& sm)
{
    uint groups_per_kv = (a.kv_mul + 3) >> 2;
    uint kv_h = tgid.x / groups_per_kv;
    uint grp  = tgid.x % groups_per_kv;
    uint q_b0 = tgid.y * 4;
    if (kv_h >= (a.n_heads / a.kv_mul) || q_b0 >= a.batch) return;

    uint qr  = tid >> 3;
    uint c16 = (tid & 7) * 16;

    uint b_clamped = min(q_b0 + (qr >> 2), a.batch - 1);
    uint n_valid   = min(4u, a.kv_mul - grp * 4);
    uint h_sub     = qr & 3;
    uint h_global  = kv_h * a.kv_mul + grp * 4 + min(h_sub, n_valid - 1);
    device const float* q_src = ram_f32 + a.q_off_f + ulong(b_clamped * a.n_heads + h_global) * 128UL + c16;
    float sc = a.scale;
    *reinterpret_cast<threadgroup half4*>(sm.sQ + qr * 132 + c16 +  0) = half4(*reinterpret_cast<device const float4*>(q_src +  0) * sc);
    *reinterpret_cast<threadgroup half4*>(sm.sQ + qr * 132 + c16 +  4) = half4(*reinterpret_cast<device const float4*>(q_src +  4) * sc);
    *reinterpret_cast<threadgroup half4*>(sm.sQ + qr * 132 + c16 +  8) = half4(*reinterpret_cast<device const float4*>(q_src +  8) * sc);
    *reinterpret_cast<threadgroup half4*>(sm.sQ + qr * 132 + c16 + 12) = half4(*reinterpret_cast<device const float4*>(q_src + 12) * sc);

    *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  0) = float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  4) = float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  8) = float4(0.0f);
    *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 + 12) = float4(0.0f);

    if (tid < 16) {
        sm.sM[tid] = -1e30f;
        sm.sL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_tile_t = a.start_pos + min(a.batch, q_b0 + 4) - 1;
    uint sg_q = (sgid >> 1) * 8;
    uint sg_k = (sgid & 1) * 8;
    uint sg_d = sgid * 32;

    ulong head_elem_off = a.kv_layer_off_h + kv_h * 128UL;
    uint  sc_stride     = a.kv_dim >> 5;

    for (uint t_base = 0; t_base <= max_tile_t; t_base += 16) {
        uint t_cur = t_base + qr;
        if (t_cur <= max_tile_t) {
            if (!KV_Q8) {
                device const half* kp = reinterpret_cast<device const half*>(k_raw) + head_elem_off + ulong(t_cur) * a.kv_dim + c16;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = *reinterpret_cast<device const half4*>(kp +  0);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = *reinterpret_cast<device const half4*>(kp +  4);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = *reinterpret_cast<device const half4*>(kp +  8);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = *reinterpret_cast<device const half4*>(kp + 12);
            } else {
                device const char* kp = reinterpret_cast<device const char*>(k_raw) + head_elem_off + ulong(t_cur) * a.kv_dim + c16;
                device const half* k_sc = reinterpret_cast<device const half*>(k_raw + a.kv_sc_base_bytes) + (head_elem_off >> 5);
                half ks = k_sc[ulong(t_cur) * sc_stride + (c16 >> 5)];
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = half4(*reinterpret_cast<device const char4*>(kp +  0)) * ks;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = half4(*reinterpret_cast<device const char4*>(kp +  4)) * ks;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = half4(*reinterpret_cast<device const char4*>(kp +  8)) * ks;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = half4(*reinterpret_cast<device const char4*>(kp + 12)) * ks;
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sMat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kd = 0; kd < 128; kd += 8) {
            simdgroup_half8x8 qM, kM;
            simdgroup_load(qM, sm.sQ  + sg_q * 132 + kd, 132, ulong2(0, 0), false);
            simdgroup_load(kM, sm.sKV + sg_k * 132 + kd, 132, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sMat, qM, kM, sMat);
        }
        simdgroup_store(sMat, sm.sS + sg_q * 16 + sg_k, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint lane8 = tid & 7;
            uint k0 = lane8 * 2;
            uint k1 = k0 + 1;
            uint max_q_t = a.start_pos + min(q_b0 + (qr >> 2), a.batch - 1);
            float s_v0 = (t_base + k0 <= max_q_t) ? sm.sS[qr * 16 + k0] : -1e30f;
            float s_v1 = (t_base + k1 <= max_q_t) ? sm.sS[qr * 16 + k1] : -1e30f;
            float m_old = sm.sM[qr];
            float m_loc = max(m_old, max(s_v0, s_v1));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1));
            float alpha = exp(m_old - m_loc);
            float p0 = (t_base + k0 <= max_q_t) ? exp(s_v0 - m_loc) : 0.0f;
            float p1 = (t_base + k1 <= max_q_t) ? exp(s_v1 - m_loc) : 0.0f;
            sm.sP[qr * 16 + k0] = half(p0);
            sm.sP[qr * 16 + k1] = half(p1);
            float l_loc = p0 + p1;
            l_loc += simd_shuffle_xor(l_loc, 4);
            l_loc += simd_shuffle_xor(l_loc, 2);
            l_loc += simd_shuffle_xor(l_loc, 1);
            if (lane8 == 0) {
                sm.sAlpha[qr] = alpha;
                sm.sM[qr]     = m_loc;
                sm.sL[qr]     = sm.sL[qr] * alpha + l_loc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al = sm.sAlpha[qr];
        *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  0) *= al;
        *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  4) *= al;
        *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 +  8) *= al;
        *reinterpret_cast<threadgroup float4*>(sm.sO + qr * 128 + c16 + 12) *= al;

        if (t_cur <= max_tile_t) {
            if (!KV_Q8) {
                device const half* vp = reinterpret_cast<device const half*>(v_raw) + head_elem_off + ulong(t_cur) * a.kv_dim + c16;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = *reinterpret_cast<device const half4*>(vp +  0);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = *reinterpret_cast<device const half4*>(vp +  4);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = *reinterpret_cast<device const half4*>(vp +  8);
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = *reinterpret_cast<device const half4*>(vp + 12);
            } else {
                device const char* vp = reinterpret_cast<device const char*>(v_raw) + head_elem_off + ulong(t_cur) * a.kv_dim + c16;
                device const half* v_sc = reinterpret_cast<device const half*>(v_raw + a.kv_sc_base_bytes) + (head_elem_off >> 5);
                half vs = v_sc[ulong(t_cur) * sc_stride + (c16 >> 5)];
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = half4(*reinterpret_cast<device const char4*>(vp +  0)) * vs;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = half4(*reinterpret_cast<device const char4*>(vp +  4)) * vs;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = half4(*reinterpret_cast<device const char4*>(vp +  8)) * vs;
                *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = half4(*reinterpret_cast<device const char4*>(vp + 12)) * vs;
            }
        } else {
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  0) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  4) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 +  8) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm.sKV + qr * 132 + c16 + 12) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p00, p01, p10, p11;
        simdgroup_load(p00, sm.sP + 0 * 16 + 0, 16, ulong2(0, 0), false);
        simdgroup_load(p01, sm.sP + 0 * 16 + 8, 16, ulong2(0, 0), false);
        simdgroup_load(p10, sm.sP + 8 * 16 + 0, 16, ulong2(0, 0), false);
        simdgroup_load(p11, sm.sP + 8 * 16 + 8, 16, ulong2(0, 0), false);

        for (uint dc = 0; dc < 32; dc += 8) {
            simdgroup_float8x8 o0, o1;
            simdgroup_half8x8 v0, v1;
            simdgroup_load(o0, sm.sO  + 0 * 128 + sg_d + dc, 128, ulong2(0, 0), false);
            simdgroup_load(o1, sm.sO  + 8 * 128 + sg_d + dc, 128, ulong2(0, 0), false);
            simdgroup_load(v0, sm.sKV + 0 * 132 + sg_d + dc, 132, ulong2(0, 0), false);
            simdgroup_load(v1, sm.sKV + 8 * 132 + sg_d + dc, 132, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o0, p00, v0, o0);
            simdgroup_multiply_accumulate(o0, p01, v1, o0);
            simdgroup_multiply_accumulate(o1, p10, v0, o1);
            simdgroup_multiply_accumulate(o1, p11, v1, o1);
            simdgroup_store(o0, sm.sO + 0 * 128 + sg_d + dc, 128);
            simdgroup_store(o1, sm.sO + 8 * 128 + sg_d + dc, 128);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint b_real = q_b0 + (qr >> 2);
    if (b_real < a.batch && h_sub < n_valid) {
        float inv_l = 1.0f / sm.sL[qr];
        float4 r0 = (*reinterpret_cast<threadgroup const float4*>(sm.sO + qr * 128 + c16 +  0)) * inv_l;
        float4 r1 = (*reinterpret_cast<threadgroup const float4*>(sm.sO + qr * 128 + c16 +  4)) * inv_l;
        float4 r2 = (*reinterpret_cast<threadgroup const float4*>(sm.sO + qr * 128 + c16 +  8)) * inv_l;
        float4 r3 = (*reinterpret_cast<threadgroup const float4*>(sm.sO + qr * 128 + c16 + 12)) * inv_l;
        if (a.out_is_f16 != 0) {
            device half* out_h = reinterpret_cast<device half*>(ram_f32 + a.out_off_f) + ulong(b_real * a.n_heads + h_global) * 128UL + c16;
            *reinterpret_cast<device half4*>(out_h +  0) = half4(r0);
            *reinterpret_cast<device half4*>(out_h +  4) = half4(r1);
            *reinterpret_cast<device half4*>(out_h +  8) = half4(r2);
            *reinterpret_cast<device half4*>(out_h + 12) = half4(r3);
        } else {
            device float* out_p = ram_f32 + a.out_off_f + ulong(b_real * a.n_heads + h_global) * 128UL + c16;
            *reinterpret_cast<device float4*>(out_p +  0) = r0;
            *reinterpret_cast<device float4*>(out_p +  4) = r1;
            *reinterpret_cast<device float4*>(out_p +  8) = r2;
            *reinterpret_cast<device float4*>(out_p + 12) = r3;
        }
    }
}

kernel void k_gqa_flash_mma(
    device float* ram_f32 [[buffer(0)]], device const uchar* k_raw [[buffer(1)]], device const uchar* v_raw [[buffer(2)]],
    constant AttnArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup FlashScratch sm;
    impl_gqa_flash_mma<false>(ram_f32, k_raw, v_raw, a, tgid, tid, sgid, sm);
}

kernel void k_gqa_flash_mma_q8(
    device float* ram_f32 [[buffer(0)]], device const uchar* k_raw [[buffer(1)]], device const uchar* v_raw [[buffer(2)]],
    constant AttnArgs& a [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup FlashScratch sm;
    impl_gqa_flash_mma<true>(ram_f32, k_raw, v_raw, a, tgid, tid, sgid, sm);
}

// ============================================================================
// BM=16 x BN=64 Simdgroup Matrix Kernels (16-Node EAGLE-3 Verifier & Prefill)
// ============================================================================
template <bool IS_Q4>
inline void impl_qkv_mma16(
    device float* ram_f32,
    device const uchar* w_layers,
    device half* k_cache,
    device half* v_cache,
    constant FusedQKVArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 16;
    uint n_base = tgid.y * 64;
    uint total_rows = a.q_dim + 2 * a.kv_dim;
    if (m_base >= a.batch || n_base >= total_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);      // 16 * 36 = 576 halfs
    threadgroup half* sW = sX + 576;                                        // 64 * 36 = 2304 halfs

    uint sg_n = sgid * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g0    = (n_base >> 2) + (row32 >> 2);
    uint g1    = g0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            if (tid < 64) {
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            }
            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.qkv_qs_off, a.qkv_sc_off, g0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.qkv_qs_off, a.qkv_sc_off, g1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + 8 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (n_base < a.q_dim) {
        device float* q_dst = ram_f32 + a.q_off_f + ulong(m_base) * a.q_dim + n_base;
        simdgroup_store(c00, q_dst + 0UL * a.q_dim + (sg_n + 0), a.q_dim);
        simdgroup_store(c01, q_dst + 0UL * a.q_dim + (sg_n + 8), a.q_dim);
        simdgroup_store(c10, q_dst + 8UL * a.q_dim + (sg_n + 0), a.q_dim);
        simdgroup_store(c11, q_dst + 8UL * a.q_dim + (sg_n + 8), a.q_dim);
    } else {
        threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
        simdgroup_store(c00, sOut + 0 * 64 + (sg_n + 0), 64);
        simdgroup_store(c01, sOut + 0 * 64 + (sg_n + 8), 64);
        simdgroup_store(c10, sOut + 8 * 64 + (sg_n + 0), 64);
        simdgroup_store(c11, sOut + 8 * 64 + (sg_n + 8), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r16 = tid >> 3;
        uint c8  = (tid & 7) * 8;
        float4 v0 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + c8);
        float4 v1 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + c8 + 4);
        if (n_base < a.q_dim + a.kv_dim) {
            device half* k_dst = k_cache + a.kv_slot_off_h + ulong(m_base + r16) * a.kv_dim + (n_base - a.q_dim) + c8;
            *reinterpret_cast<device half4*>(k_dst)     = half4(v0);
            *reinterpret_cast<device half4*>(k_dst + 4) = half4(v1);
        } else {
            device half* v_dst = v_cache + a.kv_slot_off_h + ulong(m_base + r16) * a.kv_dim + (n_base - a.q_dim - a.kv_dim) + c8;
            *reinterpret_cast<device half4*>(v_dst)     = half4(v0);
            *reinterpret_cast<device half4*>(v_dst + 4) = half4(v1);
        }
    }
}

kernel void k_qkv_mma16(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_qkv_mma16<false>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

kernel void k_qkv_mma16_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_qkv_mma16<true>(ram_f32, w_layers, k_cache, v_cache, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_gemm_res_mma16(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GemvAddArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 16;
    uint n_base = tgid.y * 64;
    if (m_base >= a.batch || n_base >= a.d_rows) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 576;

    uint sg_n = sgid * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g0    = (n_base >> 2) + (row32 >> 2);
    uint g1    = g0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.n_cols >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.in_off_f) + ulong(m_base + row32) * a.n_cols;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            if (tid < 64) {
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            }
            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.qs_off, a.sc_off, g0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.qs_off, a.sc_off, g1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + 8 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    simdgroup_store(c00, sOut + 0 * 64 + (sg_n + 0), 64);
    simdgroup_store(c01, sOut + 0 * 64 + (sg_n + 8), 64);
    simdgroup_store(c10, sOut + 8 * 64 + (sg_n + 0), 64);
    simdgroup_store(c11, sOut + 8 * 64 + (sg_n + 8), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r16 = tid >> 3;
    uint c8  = (tid & 7) * 8;
    device float* dst = ram_f32 + a.out_off_f + ulong(m_base + r16) * a.d_rows + n_base + c8;
    float4 v0 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + c8);
    float4 v1 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + c8 + 4);
    if (a.overwrite != 0) {
        *reinterpret_cast<device float4*>(dst)     = v0;
        *reinterpret_cast<device float4*>(dst + 4) = v1;
    } else {
        *reinterpret_cast<device float4*>(dst)     += v0;
        *reinterpret_cast<device float4*>(dst + 4) += v1;
    }
}

kernel void k_gemm_res_mma16(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_gemm_res_mma16<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_gemm_res_mma16_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_gemm_res_mma16<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

template <bool IS_Q4>
inline void impl_ffn_gu_mma16(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GateUpArgs& a,
    uint2 tgid, uint tid, uint sgid,
    threadgroup uint4* s_raw)
{
    uint m_base = tgid.x * 16;
    uint n_base = tgid.y * 64;
    if (m_base >= a.batch || n_base >= (a.hidden_dim * 2)) return;

    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 576;

    uint sg_n = sgid * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint p0    = (n_base >> 2) + (row32 >> 2);
    uint p1    = p0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(m_base + row32) * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            if (tid < 64) {
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            }
            load_weight_row32<IS_Q4>(sW + row32 * 36,        w_layers, a.gu_qs_off, a.gu_sc_off, p0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<IS_Q4>(sW + (row32 + 32) * 36, w_layers, a.gu_qs_off, a.gu_sc_off, p1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + 8 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    simdgroup_store(c00, sOut + 0 * 64 + (sg_n + 0), 64);
    simdgroup_store(c01, sOut + 0 * 64 + (sg_n + 8), 64);
    simdgroup_store(c10, sOut + 8 * 64 + (sg_n + 0), 64);
    simdgroup_store(c11, sOut + 8 * 64 + (sg_n + 8), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r16 = tid >> 3;
    uint grp = tid & 7; // 0..7 -> covers 8 interleaved floats = 2 quads = 4 SwiGLU outputs
    float4 gu0 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + grp * 8);
    float4 gu1 = *reinterpret_cast<threadgroup const float4*>(sOut + r16 * 64 + grp * 8 + 4);
    float h0 = (gu0.x / (1.0f + exp(-gu0.x))) * gu0.z;
    float h1 = (gu0.y / (1.0f + exp(-gu0.y))) * gu0.w;
    float h2 = (gu1.x / (1.0f + exp(-gu1.x))) * gu1.z;
    float h3 = (gu1.y / (1.0f + exp(-gu1.y))) * gu1.w;
    device half* hb_dst = reinterpret_cast<device half*>(ram_f32 + a.hb_off_f) + ulong(m_base + r16) * a.hidden_dim + (n_base >> 1) + grp * 4;
    *reinterpret_cast<device half4*>(hb_dst) = half4(float4(h0, h1, h2, h3));
}

kernel void k_ffn_gu_mma16(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_ffn_gu_mma16<false>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

kernel void k_ffn_gu_mma16_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sgid [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 s_raw[360];
    impl_ffn_gu_mma16<true>(ram_f32, w_layers, a, tgid, tid, sgid, s_raw);
}

struct ClsMMA16Args {
    ulong cls_qs_off;
    ulong cls_sc_off;
    uint  xb_off_f;
    uint  part_val_off_f;
    uint  part_idx_off_f;
    uint  dim;
    uint  vocab_size;
    uint  n_tiles;
};

kernel void k_cls_mma16_partmax(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    constant ClsMMA16Args& a        [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]])
{
    uint n_tile = tgid.y;
    uint n_base = n_tile * 64;
    if (n_base >= a.vocab_size) return;

    threadgroup uint4 s_raw[360];
    threadgroup half* sX = reinterpret_cast<threadgroup half*>(s_raw);
    threadgroup half* sW = sX + 576;

    uint sg_n = sgid * 16;
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row32 = tid >> 2;
    uint col8  = (tid & 3) * 8;
    uint g0    = (n_base >> 2) + (row32 >> 2);
    uint g1    = g0 + 8;
    uint r4    = row32 & 3;
    uint n_sb  = a.dim >> 7;

    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f) + ulong(row32) * a.dim;

    for (uint sb = 0; sb < n_sb; ++sb) {
        for (uint bsub = 0; bsub < 4; ++bsub) {
            uint k_off = sb * 128 + bsub * 32 + col8;
            if (tid < 64) {
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8)     = *reinterpret_cast<device const half4*>(x_in + k_off);
                *reinterpret_cast<threadgroup half4*>(sX + row32 * 36 + col8 + 4) = *reinterpret_cast<device const half4*>(x_in + k_off + 4);
            }
            load_weight_row32<false>(sW + row32 * 36,        w_global, a.cls_qs_off, a.cls_sc_off, g0, r4, n_sb, sb, bsub, col8);
            load_weight_row32<false>(sW + (row32 + 32) * 36, w_global, a.cls_qs_off, a.cls_sc_off, g1, r4, n_sb, sb, bsub, col8);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, sX + 8 * 36 + kk, 36, ulong2(0, 0), false);
                simdgroup_load(b0, sW + (sg_n + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, sW + (sg_n + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(s_raw);
    simdgroup_store(c00, sOut + 0 * 64 + (sg_n + 0), 64);
    simdgroup_store(c01, sOut + 0 * 64 + (sg_n + 8), 64);
    simdgroup_store(c10, sOut + 8 * 64 + (sg_n + 0), 64);
    simdgroup_store(c11, sOut + 8 * 64 + (sg_n + 8), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r16   = tid >> 3;
    uint lane8 = tid & 7;
    uint c8    = lane8 * 8;
    float best_v = -1e30f;
    uint  best_i = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) {
        float v = sOut[r16 * 64 + c8 + j];
        if (v > best_v) { best_v = v; best_i = n_base + c8 + j; }
    }
    for (ushort delta = 4; delta >= 1; delta >>= 1) {
        float ov = simd_shuffle_xor(best_v, delta);
        uint  oi = simd_shuffle_xor(best_i, delta);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane8 == 0) {
        ram_f32[a.part_val_off_f + r16 * a.n_tiles + n_tile] = best_v;
        reinterpret_cast<device uint*>(ram_f32)[a.part_idx_off_f + r16 * a.n_tiles + n_tile] = best_i;
    }
}

kernel void k_cls_reduce_argmax16(
    device float* ram_f32           [[buffer(0)]],
    constant uint4& p               [[buffer(1)]], // x=part_val_off_f, y=part_idx_off_f, z=out_preds_off_f, w=n_tiles
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    uint r16 = tgid;
    device const float* vals = ram_f32 + p.x + r16 * p.w;
    device const uint*  idxs = reinterpret_cast<device const uint*>(ram_f32) + p.y + r16 * p.w;

    float bv = -1e30f;
    uint  bi = 0;
    for (uint i = tid; i < p.w; i += 256) {
        float v = vals[i];
        uint  ix = idxs[i];
        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
    }
    for (ushort delta = 16; delta >= 1; delta >>= 1) {
        float ov = simd_shuffle_xor(bv, delta);
        uint  oi = simd_shuffle_xor(bi, delta);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sg_v[sgid] = bv; sg_i[sgid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        bv = (lane < 8) ? sg_v[lane] : -1e30f;
        bi = (lane < 8) ? sg_i[lane] : 0u;
        for (ushort delta = 4; delta >= 1; delta >>= 1) {
            float ov = simd_shuffle_xor(bv, delta);
            uint  oi = simd_shuffle_xor(bi, delta);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            reinterpret_cast<device uint*>(ram_f32)[p.z + r16] = bi;
        }
    }
}

// ============================================================================
// Software-Pipelined Lockstep Intra-Simdgroup BM=8 (mma8) Tree Verifier Kernels
// ============================================================================
template <bool IS_Q4>
inline void impl_qkv_mma8(
    device float* ram_f32,
    device const uchar* w_layers,
    device half* k_cache,
    device half* v_cache,
    constant FusedQKVArgs& a,
    uint2 tgid, uint sgid, uint lane,
    threadgroup half* sX, threadgroup half* sW)
{
    uint n_base = (tgid.x * 2 + sgid) * 8;
    uint total_rows = a.q_dim + 2 * a.kv_dim;
    if (n_base >= total_rows) return;

    simdgroup_float8x8 cM = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint g0    = n_base >> 2;
    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    uint col4  = lane * 4;
    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f);

    half4 xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + col4);
    half4 xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + col4);
    half4 xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + col4);
    half4 xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + col4);
    half4 xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + col4);
    half4 xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + col4);
    half4 xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + col4);
    half4 xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + col4);

    if (IS_Q4) {
        device const uchar4* qs_g0 = reinterpret_cast<device const uchar4*>(w_layers + a.qkv_qs_off + ulong(g0 + 0) * n_sb * 256UL);
        device const uchar4* qs_g1 = reinterpret_cast<device const uchar4*>(w_layers + a.qkv_qs_off + ulong(g0 + 1) * n_sb * 256UL);
        device const half4*  dm_g0 = reinterpret_cast<device const half4*>(w_layers + a.qkv_sc_off + ulong(g0 + 0) * n_sb * 64UL);
        device const half4*  dm_g1 = reinterpret_cast<device const half4*>(w_layers + a.qkv_sc_off + ulong(g0 + 1) * n_sb * 64UL);

        half4 d0 = dm_g0[b_sub * 2 + 0], m0 = dm_g0[b_sub * 2 + 1];
        half4 d1 = dm_g1[b_sub * 2 + 0], m1 = dm_g1[b_sub * 2 + 1];
        uchar4 p01_0 = qs_g0[lane], p23_0 = qs_g0[32 + lane];
        uchar4 p01_1 = qs_g1[lane], p23_1 = qs_g1[32 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = fma(half4(p01_0 & uchar4(15)), half4(d0.x), half4(m0.x));
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = fma(half4(p01_0 >> 4),         half4(d0.y), half4(m0.y));
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = fma(half4(p23_0 & uchar4(15)), half4(d0.z), half4(m0.z));
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = fma(half4(p23_0 >> 4),         half4(d0.w), half4(m0.w));
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = fma(half4(p01_1 & uchar4(15)), half4(d1.x), half4(m1.x));
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = fma(half4(p01_1 >> 4),         half4(d1.y), half4(m1.y));
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = fma(half4(p23_1 & uchar4(15)), half4(d1.z), half4(m1.z));
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = fma(half4(p23_1 >> 4),         half4(d1.w), half4(m1.w));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + kn);
                d0 = dm_g0[nsb * 8 + b_sub * 2 + 0]; m0 = dm_g0[nsb * 8 + b_sub * 2 + 1];
                d1 = dm_g1[nsb * 8 + b_sub * 2 + 0]; m1 = dm_g1[nsb * 8 + b_sub * 2 + 1];
                p01_0 = qs_g0[nsb * 64 + lane]; p23_0 = qs_g0[nsb * 64 + 32 + lane];
                p01_1 = qs_g1[nsb * 64 + lane]; p23_1 = qs_g1[nsb * 64 + 32 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const char4* qs_g0 = reinterpret_cast<device const char4*>(w_layers + a.qkv_qs_off + ulong(g0 + 0) * n_sb * 512UL);
        device const char4* qs_g1 = reinterpret_cast<device const char4*>(w_layers + a.qkv_qs_off + ulong(g0 + 1) * n_sb * 512UL);
        device const half4* sc_g0 = reinterpret_cast<device const half4*>(w_layers + a.qkv_sc_off + ulong(g0 + 0) * n_sb * 32UL);
        device const half4* sc_g1 = reinterpret_cast<device const half4*>(w_layers + a.qkv_sc_off + ulong(g0 + 1) * n_sb * 32UL);

        half4 s0 = sc_g0[b_sub], s1 = sc_g1[b_sub];
        char4 q00 = qs_g0[lane], q01 = qs_g0[32 + lane], q02 = qs_g0[64 + lane], q03 = qs_g0[96 + lane];
        char4 q10 = qs_g1[lane], q11 = qs_g1[32 + lane], q12 = qs_g1[64 + lane], q13 = qs_g1[96 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = half4(q00) * s0.x;
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = half4(q01) * s0.y;
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = half4(q02) * s0.z;
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = half4(q03) * s0.w;
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = half4(q10) * s1.x;
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = half4(q11) * s1.y;
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = half4(q12) * s1.z;
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = half4(q13) * s1.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + kn);
                s0 = sc_g0[nsb * 4 + b_sub]; s1 = sc_g1[nsb * 4 + b_sub];
                uint bo = nsb * 128;
                q00 = qs_g0[bo + lane]; q01 = qs_g0[bo + 32 + lane]; q02 = qs_g0[bo + 64 + lane]; q03 = qs_g0[bo + 96 + lane];
                q10 = qs_g1[bo + lane]; q11 = qs_g1[bo + 32 + lane]; q12 = qs_g1[bo + 64 + lane]; q13 = qs_g1[bo + 96 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (n_base < a.q_dim) {
        simdgroup_store(cM, ram_f32 + a.q_off_f + n_base, a.q_dim);
    } else {
        threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sW);
        simdgroup_store(cM, sOut, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint r8 = lane >> 2;
        uint c2 = (lane & 3) * 2;
        float2 v2 = *reinterpret_cast<threadgroup const float2*>(sOut + r8 * 8 + c2);
        if (n_base < a.q_dim + a.kv_dim) {
            device half* k_dst = k_cache + a.kv_slot_off_h + ulong(r8) * a.kv_dim + (n_base - a.q_dim) + c2;
            *reinterpret_cast<device half2*>(k_dst) = half2(v2);
        } else {
            device half* v_dst = v_cache + a.kv_slot_off_h + ulong(r8) * a.kv_dim + (n_base - a.q_dim - a.kv_dim) + c2;
            *reinterpret_cast<device half2*>(v_dst) = half2(v2);
        }
    }
}

kernel void k_qkv_mma8(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_qkv_mma8<false>(ram_f32, w_layers, k_cache, v_cache, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

kernel void k_qkv_mma8_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]],
    device half* k_cache [[buffer(2)]], device half* v_cache [[buffer(3)]],
    constant FusedQKVArgs& a [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_qkv_mma8<true>(ram_f32, w_layers, k_cache, v_cache, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

template <bool IS_Q4>
inline void impl_gemm_res_mma8(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GemvAddArgs& a,
    uint2 tgid, uint sgid, uint lane,
    threadgroup half* sX, threadgroup half* sW)
{
    uint n_base = (tgid.x * 2 + sgid) * 8;
    if (n_base >= a.d_rows) return;

    simdgroup_float8x8 cM = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint g0    = n_base >> 2;
    uint n_sb  = a.n_cols >> 7;
    uint b_sub = lane >> 3;
    uint col4  = lane * 4;
    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.in_off_f);

    half4 xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.n_cols + col4);
    half4 xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.n_cols + col4);
    half4 xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.n_cols + col4);
    half4 xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.n_cols + col4);
    half4 xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.n_cols + col4);
    half4 xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.n_cols + col4);
    half4 xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.n_cols + col4);
    half4 xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.n_cols + col4);

    if (IS_Q4) {
        device const uchar4* qs_g0 = reinterpret_cast<device const uchar4*>(w_layers + a.qs_off + ulong(g0 + 0) * n_sb * 256UL);
        device const uchar4* qs_g1 = reinterpret_cast<device const uchar4*>(w_layers + a.qs_off + ulong(g0 + 1) * n_sb * 256UL);
        device const half4*  dm_g0 = reinterpret_cast<device const half4*>(w_layers + a.sc_off + ulong(g0 + 0) * n_sb * 64UL);
        device const half4*  dm_g1 = reinterpret_cast<device const half4*>(w_layers + a.sc_off + ulong(g0 + 1) * n_sb * 64UL);

        half4 d0 = dm_g0[b_sub * 2 + 0], m0 = dm_g0[b_sub * 2 + 1];
        half4 d1 = dm_g1[b_sub * 2 + 0], m1 = dm_g1[b_sub * 2 + 1];
        uchar4 p01_0 = qs_g0[lane], p23_0 = qs_g0[32 + lane];
        uchar4 p01_1 = qs_g1[lane], p23_1 = qs_g1[32 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = fma(half4(p01_0 & uchar4(15)), half4(d0.x), half4(m0.x));
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = fma(half4(p01_0 >> 4),         half4(d0.y), half4(m0.y));
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = fma(half4(p23_0 & uchar4(15)), half4(d0.z), half4(m0.z));
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = fma(half4(p23_0 >> 4),         half4(d0.w), half4(m0.w));
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = fma(half4(p01_1 & uchar4(15)), half4(d1.x), half4(m1.x));
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = fma(half4(p01_1 >> 4),         half4(d1.y), half4(m1.y));
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = fma(half4(p23_1 & uchar4(15)), half4(d1.z), half4(m1.z));
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = fma(half4(p23_1 >> 4),         half4(d1.w), half4(m1.w));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.n_cols + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.n_cols + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.n_cols + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.n_cols + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.n_cols + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.n_cols + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.n_cols + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.n_cols + kn);
                d0 = dm_g0[nsb * 8 + b_sub * 2 + 0]; m0 = dm_g0[nsb * 8 + b_sub * 2 + 1];
                d1 = dm_g1[nsb * 8 + b_sub * 2 + 0]; m1 = dm_g1[nsb * 8 + b_sub * 2 + 1];
                p01_0 = qs_g0[nsb * 64 + lane]; p23_0 = qs_g0[nsb * 64 + 32 + lane];
                p01_1 = qs_g1[nsb * 64 + lane]; p23_1 = qs_g1[nsb * 64 + 32 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const char4* qs_g0 = reinterpret_cast<device const char4*>(w_layers + a.qs_off + ulong(g0 + 0) * n_sb * 512UL);
        device const char4* qs_g1 = reinterpret_cast<device const char4*>(w_layers + a.qs_off + ulong(g0 + 1) * n_sb * 512UL);
        device const half4* sc_g0 = reinterpret_cast<device const half4*>(w_layers + a.sc_off + ulong(g0 + 0) * n_sb * 32UL);
        device const half4* sc_g1 = reinterpret_cast<device const half4*>(w_layers + a.sc_off + ulong(g0 + 1) * n_sb * 32UL);

        half4 s0 = sc_g0[b_sub], s1 = sc_g1[b_sub];
        char4 q00 = qs_g0[lane], q01 = qs_g0[32 + lane], q02 = qs_g0[64 + lane], q03 = qs_g0[96 + lane];
        char4 q10 = qs_g1[lane], q11 = qs_g1[32 + lane], q12 = qs_g1[64 + lane], q13 = qs_g1[96 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = half4(q00) * s0.x;
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = half4(q01) * s0.y;
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = half4(q02) * s0.z;
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = half4(q03) * s0.w;
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = half4(q10) * s1.x;
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = half4(q11) * s1.y;
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = half4(q12) * s1.z;
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = half4(q13) * s1.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.n_cols + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.n_cols + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.n_cols + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.n_cols + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.n_cols + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.n_cols + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.n_cols + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.n_cols + kn);
                s0 = sc_g0[nsb * 4 + b_sub]; s1 = sc_g1[nsb * 4 + b_sub];
                uint bo = nsb * 128;
                q00 = qs_g0[bo + lane]; q01 = qs_g0[bo + 32 + lane]; q02 = qs_g0[bo + 64 + lane]; q03 = qs_g0[bo + 96 + lane];
                q10 = qs_g1[bo + lane]; q11 = qs_g1[bo + 32 + lane]; q12 = qs_g1[bo + 64 + lane]; q13 = qs_g1[bo + 96 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sW);
    simdgroup_store(cM, sOut, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint r8 = lane >> 2;
    uint c2 = (lane & 3) * 2;
    device float* dst = ram_f32 + a.out_off_f + ulong(r8) * a.d_rows + n_base + c2;
    float2 v2 = *reinterpret_cast<threadgroup const float2*>(sOut + r8 * 8 + c2);
    if (a.overwrite != 0) {
        *reinterpret_cast<device float2*>(dst) = v2;
    } else {
        *reinterpret_cast<device float2*>(dst) += v2;
    }
}

kernel void k_gemm_res_mma8(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_gemm_res_mma8<false>(ram_f32, w_layers, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

kernel void k_gemm_res_mma8_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GemvAddArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_gemm_res_mma8<true>(ram_f32, w_layers, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

template <bool IS_Q4>
inline void impl_ffn_gu_mma8(
    device float* ram_f32,
    device const uchar* w_layers,
    constant GateUpArgs& a,
    uint2 tgid, uint sgid, uint lane,
    threadgroup half* sX, threadgroup half* sW)
{
    uint n_base = (tgid.x * 2 + sgid) * 8;
    if (n_base >= (a.hidden_dim * 2)) return;

    simdgroup_float8x8 cM = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint g0    = n_base >> 2;
    uint n_sb  = a.dim >> 7;
    uint b_sub = lane >> 3;
    uint col4  = lane * 4;
    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f);

    half4 xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + col4);
    half4 xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + col4);
    half4 xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + col4);
    half4 xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + col4);
    half4 xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + col4);
    half4 xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + col4);
    half4 xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + col4);
    half4 xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + col4);

    if (IS_Q4) {
        device const uchar4* qs_g0 = reinterpret_cast<device const uchar4*>(w_layers + a.gu_qs_off + ulong(g0 + 0) * n_sb * 256UL);
        device const uchar4* qs_g1 = reinterpret_cast<device const uchar4*>(w_layers + a.gu_qs_off + ulong(g0 + 1) * n_sb * 256UL);
        device const half4*  dm_g0 = reinterpret_cast<device const half4*>(w_layers + a.gu_sc_off + ulong(g0 + 0) * n_sb * 64UL);
        device const half4*  dm_g1 = reinterpret_cast<device const half4*>(w_layers + a.gu_sc_off + ulong(g0 + 1) * n_sb * 64UL);

        half4 d0 = dm_g0[b_sub * 2 + 0], m0 = dm_g0[b_sub * 2 + 1];
        half4 d1 = dm_g1[b_sub * 2 + 0], m1 = dm_g1[b_sub * 2 + 1];
        uchar4 p01_0 = qs_g0[lane], p23_0 = qs_g0[32 + lane];
        uchar4 p01_1 = qs_g1[lane], p23_1 = qs_g1[32 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = fma(half4(p01_0 & uchar4(15)), half4(d0.x), half4(m0.x));
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = fma(half4(p01_0 >> 4),         half4(d0.y), half4(m0.y));
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = fma(half4(p23_0 & uchar4(15)), half4(d0.z), half4(m0.z));
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = fma(half4(p23_0 >> 4),         half4(d0.w), half4(m0.w));
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = fma(half4(p01_1 & uchar4(15)), half4(d1.x), half4(m1.x));
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = fma(half4(p01_1 >> 4),         half4(d1.y), half4(m1.y));
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = fma(half4(p23_1 & uchar4(15)), half4(d1.z), half4(m1.z));
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = fma(half4(p23_1 >> 4),         half4(d1.w), half4(m1.w));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + kn);
                d0 = dm_g0[nsb * 8 + b_sub * 2 + 0]; m0 = dm_g0[nsb * 8 + b_sub * 2 + 1];
                d1 = dm_g1[nsb * 8 + b_sub * 2 + 0]; m1 = dm_g1[nsb * 8 + b_sub * 2 + 1];
                p01_0 = qs_g0[nsb * 64 + lane]; p23_0 = qs_g0[nsb * 64 + 32 + lane];
                p01_1 = qs_g1[nsb * 64 + lane]; p23_1 = qs_g1[nsb * 64 + 32 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const char4* qs_g0 = reinterpret_cast<device const char4*>(w_layers + a.gu_qs_off + ulong(g0 + 0) * n_sb * 512UL);
        device const char4* qs_g1 = reinterpret_cast<device const char4*>(w_layers + a.gu_qs_off + ulong(g0 + 1) * n_sb * 512UL);
        device const half4* sc_g0 = reinterpret_cast<device const half4*>(w_layers + a.gu_sc_off + ulong(g0 + 0) * n_sb * 32UL);
        device const half4* sc_g1 = reinterpret_cast<device const half4*>(w_layers + a.gu_sc_off + ulong(g0 + 1) * n_sb * 32UL);

        half4 s0 = sc_g0[b_sub], s1 = sc_g1[b_sub];
        char4 q00 = qs_g0[lane], q01 = qs_g0[32 + lane], q02 = qs_g0[64 + lane], q03 = qs_g0[96 + lane];
        char4 q10 = qs_g1[lane], q11 = qs_g1[32 + lane], q12 = qs_g1[64 + lane], q13 = qs_g1[96 + lane];

        for (uint sb = 0; sb < n_sb; ++sb) {
            *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
            *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
            *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
            *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
            *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
            *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
            *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
            *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

            *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = half4(q00) * s0.x;
            *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = half4(q01) * s0.y;
            *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = half4(q02) * s0.z;
            *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = half4(q03) * s0.w;
            *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = half4(q10) * s1.x;
            *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = half4(q11) * s1.y;
            *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = half4(q12) * s1.z;
            *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = half4(q13) * s1.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint nsb = sb + 1;
            if (nsb < n_sb) {
                uint kn = nsb * 128 + col4;
                xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + kn);
                xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + kn);
                xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + kn);
                xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + kn);
                xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + kn);
                xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + kn);
                xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + kn);
                xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + kn);
                s0 = sc_g0[nsb * 4 + b_sub]; s1 = sc_g1[nsb * 4 + b_sub];
                uint bo = nsb * 128;
                q00 = qs_g0[bo + lane]; q01 = qs_g0[bo + 32 + lane]; q02 = qs_g0[bo + 64 + lane]; q03 = qs_g0[bo + 96 + lane];
                q10 = qs_g1[bo + lane]; q11 = qs_g1[bo + 32 + lane]; q12 = qs_g1[bo + 64 + lane]; q13 = qs_g1[bo + 96 + lane];
            }

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 128; kk += 8) {
                simdgroup_half8x8 aM, bM;
                simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
                simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cM, aM, bM, cM);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sW);
    simdgroup_store(cM, sOut, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if ((lane & 3) == 0) {
        uint r8 = lane >> 2;
        float4 gu0 = *reinterpret_cast<threadgroup const float4*>(sOut + r8 * 8 + 0);
        float4 gu1 = *reinterpret_cast<threadgroup const float4*>(sOut + r8 * 8 + 4);
        float h0 = (gu0.x / (1.0f + exp(-gu0.x))) * gu0.z;
        float h1 = (gu0.y / (1.0f + exp(-gu0.y))) * gu0.w;
        float h2 = (gu1.x / (1.0f + exp(-gu1.x))) * gu1.z;
        float h3 = (gu1.y / (1.0f + exp(-gu1.y))) * gu1.w;
        device half* hb_dst = reinterpret_cast<device half*>(ram_f32 + a.hb_off_f) + ulong(r8) * a.hidden_dim + (n_base >> 1);
        *reinterpret_cast<device half4*>(hb_dst) = half4(float4(h0, h1, h2, h3));
    }
}

kernel void k_ffn_gu_mma8(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_ffn_gu_mma8<false>(ram_f32, w_layers, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

kernel void k_ffn_gu_mma8_q4(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_layers [[buffer(1)]], constant GateUpArgs& a [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sX_all[2][8 * 132];
    threadgroup half sW_all[2][8 * 132];
    impl_ffn_gu_mma8<true>(ram_f32, w_layers, a, tgid, sgid, lane, sX_all[sgid], sW_all[sgid]);
}

kernel void k_cls_mma8_partmax(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_global    [[buffer(1)]],
    constant ClsMMA16Args& a        [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint n_tile = tgid.y;
    uint n_tg   = n_tile * 32;
    if (n_tg >= a.vocab_size) return;

    threadgroup half sX_all[4][8 * 132];
    threadgroup half sW_all[4][8 * 132];
    threadgroup half* sX = sX_all[sgid];
    threadgroup half* sW = sW_all[sgid];

    simdgroup_float8x8 cM = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_base = n_tg + sgid * 8;
    uint g0     = n_base >> 2;
    uint n_sb   = a.dim >> 7;
    uint b_sub  = lane >> 3;
    uint col4   = lane * 4;
    device const half* x_in = reinterpret_cast<device const half*>(ram_f32 + a.xb_off_f);

    device const char4* qs_g0 = reinterpret_cast<device const char4*>(w_global + a.cls_qs_off + ulong(g0 + 0) * n_sb * 512UL);
    device const char4* qs_g1 = reinterpret_cast<device const char4*>(w_global + a.cls_qs_off + ulong(g0 + 1) * n_sb * 512UL);
    device const half4* sc_g0 = reinterpret_cast<device const half4*>(w_global + a.cls_sc_off + ulong(g0 + 0) * n_sb * 32UL);
    device const half4* sc_g1 = reinterpret_cast<device const half4*>(w_global + a.cls_sc_off + ulong(g0 + 1) * n_sb * 32UL);

    half4 xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + col4);
    half4 xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + col4);
    half4 xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + col4);
    half4 xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + col4);
    half4 xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + col4);
    half4 xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + col4);
    half4 xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + col4);
    half4 xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + col4);
    half4 s0 = sc_g0[b_sub], s1 = sc_g1[b_sub];
    char4 q00 = qs_g0[lane], q01 = qs_g0[32 + lane], q02 = qs_g0[64 + lane], q03 = qs_g0[96 + lane];
    char4 q10 = qs_g1[lane], q11 = qs_g1[32 + lane], q12 = qs_g1[64 + lane], q13 = qs_g1[96 + lane];

    for (uint sb = 0; sb < n_sb; ++sb) {
        *reinterpret_cast<threadgroup half4*>(sX + 0 * 132 + col4) = xr0;
        *reinterpret_cast<threadgroup half4*>(sX + 1 * 132 + col4) = xr1;
        *reinterpret_cast<threadgroup half4*>(sX + 2 * 132 + col4) = xr2;
        *reinterpret_cast<threadgroup half4*>(sX + 3 * 132 + col4) = xr3;
        *reinterpret_cast<threadgroup half4*>(sX + 4 * 132 + col4) = xr4;
        *reinterpret_cast<threadgroup half4*>(sX + 5 * 132 + col4) = xr5;
        *reinterpret_cast<threadgroup half4*>(sX + 6 * 132 + col4) = xr6;
        *reinterpret_cast<threadgroup half4*>(sX + 7 * 132 + col4) = xr7;

        *reinterpret_cast<threadgroup half4*>(sW + 0 * 132 + col4) = half4(q00) * s0.x;
        *reinterpret_cast<threadgroup half4*>(sW + 1 * 132 + col4) = half4(q01) * s0.y;
        *reinterpret_cast<threadgroup half4*>(sW + 2 * 132 + col4) = half4(q02) * s0.z;
        *reinterpret_cast<threadgroup half4*>(sW + 3 * 132 + col4) = half4(q03) * s0.w;
        *reinterpret_cast<threadgroup half4*>(sW + 4 * 132 + col4) = half4(q10) * s1.x;
        *reinterpret_cast<threadgroup half4*>(sW + 5 * 132 + col4) = half4(q11) * s1.y;
        *reinterpret_cast<threadgroup half4*>(sW + 6 * 132 + col4) = half4(q12) * s1.z;
        *reinterpret_cast<threadgroup half4*>(sW + 7 * 132 + col4) = half4(q13) * s1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint nsb = sb + 1;
        if (nsb < n_sb) {
            uint kn = nsb * 128 + col4;
            xr0 = *reinterpret_cast<device const half4*>(x_in + 0UL * a.dim + kn);
            xr1 = *reinterpret_cast<device const half4*>(x_in + 1UL * a.dim + kn);
            xr2 = *reinterpret_cast<device const half4*>(x_in + 2UL * a.dim + kn);
            xr3 = *reinterpret_cast<device const half4*>(x_in + 3UL * a.dim + kn);
            xr4 = *reinterpret_cast<device const half4*>(x_in + 4UL * a.dim + kn);
            xr5 = *reinterpret_cast<device const half4*>(x_in + 5UL * a.dim + kn);
            xr6 = *reinterpret_cast<device const half4*>(x_in + 6UL * a.dim + kn);
            xr7 = *reinterpret_cast<device const half4*>(x_in + 7UL * a.dim + kn);
            s0 = sc_g0[nsb * 4 + b_sub]; s1 = sc_g1[nsb * 4 + b_sub];
            uint bo = nsb * 128;
            q00 = qs_g0[bo + lane]; q01 = qs_g0[bo + 32 + lane]; q02 = qs_g0[bo + 64 + lane]; q03 = qs_g0[bo + 96 + lane];
            q10 = qs_g1[bo + lane]; q11 = qs_g1[bo + 32 + lane]; q12 = qs_g1[bo + 64 + lane]; q13 = qs_g1[bo + 96 + lane];
        }

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_half8x8 aM, bM;
            simdgroup_load(aM, sX + kk, 132, ulong2(0, 0), false);
            simdgroup_load(bM, sW + kk, 132, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(cM, aM, bM, cM);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sW_all);
    simdgroup_store(cM, sOut + sgid * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r8  = tid >> 4;
    uint l16 = tid & 15;
    uint c2  = l16 * 2;
    float v0 = sOut[r8 * 32 + c2 + 0];
    float v1 = sOut[r8 * 32 + c2 + 1];
    float best_v = (v0 >= v1) ? v0 : v1;
    uint  best_i = (v0 >= v1) ? (n_tg + c2 + 0) : (n_tg + c2 + 1);
    for (ushort delta = 8; delta >= 1; delta >>= 1) {
        float ov = simd_shuffle_xor(best_v, delta);
        uint  oi = simd_shuffle_xor(best_i, delta);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (l16 == 0) {
        ram_f32[a.part_val_off_f + r8 * a.n_tiles + n_tile] = best_v;
        reinterpret_cast<device uint*>(ram_f32)[a.part_idx_off_f + r8 * a.n_tiles + n_tile] = best_i;
    }
}

// ============================================================================
// EAGLE-3 Neural Tree Drafter & KV Compaction Kernels
// ============================================================================
struct SaveTapArgs {
    uint src_off_f;
    uint dst_tap_off_h;
    uint dim;
    uint tap_slot;
    uint batch;
};

kernel void k_save_eagle_tap(
    device float* ram_f32           [[buffer(0)]],
    constant SaveTapArgs& a         [[buffer(1)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint c4 = gid.x * 4;
    uint b  = gid.y;
    if (c4 >= a.dim || b >= a.batch) return;
    float4 v = *reinterpret_cast<device const float4*>(ram_f32 + a.src_off_f + ulong(b) * a.dim + c4);
    v = clamp(v, float4(-65500.0f), float4(65500.0f));
    device half* dst = reinterpret_cast<device half*>(ram_f32) + a.dst_tap_off_h + ulong(b) * (a.dim * 3) + a.tap_slot * a.dim + c4;
    *reinterpret_cast<device half4*>(dst) = half4(v);
}

kernel void k_fc_ws_q4(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_eagle     [[buffer(1)]],
    constant GemvAddArgs& a         [[buffer(2)]], // in_off_f is half offset (in_off_h) for eaglePendingTap!
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint g = tgid.x * 2 + sgid;
    if (g >= (a.d_rows >> 2)) return;

    uint n_sb   = a.n_cols >> 7;
    uint b_sub  = lane >> 3;
    uint stride4 = a.n_cols >> 2;
    device const half4* x_base = reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(ram_f32) + a.in_off_f);
    device const uchar4* qs4 = reinterpret_cast<device const uchar4*>(w_eagle + a.qs_off + ulong(g) * n_sb * 256UL);
    device const half4*  dm4 = reinterpret_cast<device const half4*>(w_eagle + a.sc_off + ulong(g) * n_sb * 64UL);

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    for (uint sb = 0; sb < n_sb; ++sb) {
        uint idx = sb * 32 + lane;
        float4 d = float4(dm4[sb * 8 + b_sub * 2 + 0]);
        float4 m = float4(dm4[sb * 8 + b_sub * 2 + 1]);
        uchar4 p01 = qs4[sb * 64 + lane];
        uchar4 p23 = qs4[sb * 64 + 32 + lane];
        float4 w0 = float4(p01 & uchar4(15)), w1 = float4(p01 >> 4);
        float4 w2 = float4(p23 & uchar4(15)), w3 = float4(p23 >> 4);
        {
            float4 xv = float4(x_base[idx]);
            acc0 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc0));
        }
        if (a.batch > 1) {
            {
                float4 xv = float4(x_base[idx + stride4]);
                acc1 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc1));
            }
            if (a.batch > 2) {
                {
                    float4 xv = float4(x_base[idx + 2 * stride4]);
                    acc2 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc2));
                }
                if (a.batch > 3) {
                    float4 xv = float4(x_base[idx + 3 * stride4]);
                    acc3 = fma(float4(dot(w0, xv), dot(w1, xv), dot(w2, xv), dot(w3, xv)), d, fma(m, xv.x + xv.y + xv.z + xv.w, acc3));
                }
            }
        }
    }
    acc0 = simd_sum4(acc0);
    if (a.batch > 1) acc1 = simd_sum4(acc1);
    if (a.batch > 2) acc2 = simd_sum4(acc2);
    if (a.batch > 3) acc3 = simd_sum4(acc3);

    if (lane == 0) {
        float4 accs[4] = { acc0, acc1, acc2, acc3 };
        for (uint b_idx = 0; b_idx < a.batch; ++b_idx) {
            *reinterpret_cast<device float4*>(ram_f32 + a.out_off_f + b_idx * a.d_rows + g * 4) = accs[b_idx];
        }
    }
}

struct EaglePrepCatArgs {
    ulong emb_qs_off;
    ulong emb_sc_off;
    ulong in_norm_off;
    ulong hid_norm_off;
    uint  tok_off_f;
    uint  h_in_off_f;
    uint  cat_out_off_f;
    uint  dim;
    uint  eps_bits;
    uint  valid_batch;
};

template <bool OUT_F16>
inline void impl_eagle_prep_cat(
    device float* ram_f32,
    device const uchar* w_global,
    device const uchar* w_eagle,
    constant EaglePrepCatArgs& a,
    uint tgid, uint tid, uint sgid, uint lane,
    threadgroup float2* sg_sums)
{
    uint b = tgid;
    uint tok = (b < a.valid_batch) ? reinterpret_cast<device const uint*>(ram_f32)[a.tok_off_f + b] : 0u;
    uint dim = a.dim;
    uint n_sb = dim >> 7;
    uint g    = tok >> 2;
    uint r4   = tok & 3;

    device const char* w_qs = reinterpret_cast<device const char*>(w_global + a.emb_qs_off);
    device const half* w_sc = reinterpret_cast<device const half*>(w_global + a.emb_sc_off);
    device const float* h_in = ram_f32 + a.h_in_off_f + ulong(b) * dim;

    float4 emb_reg[3];
    float4 hid_reg[3];
    float sq_e = 0.0f;
    float sq_h = 0.0f;
    uint iter = 0;
    for (uint col = tid * 4; col < dim; col += 1024, ++iter) {
        uint sb   = col >> 7;
        uint rem  = col & 127;
        uint bsub = rem >> 5;
        ulong qs_idx = (ulong(g) * n_sb + sb) * 512UL + r4 * 128UL + rem;
        ulong sc_idx = (ulong(g) * n_sb + sb) * 16UL  + bsub * 4UL + r4;
        float sc = float(w_sc[sc_idx]);
        float4 ev = float4(*reinterpret_cast<device const char4*>(w_qs + qs_idx)) * sc;
        float4 hv = (b < a.valid_batch) ? (*reinterpret_cast<device const float4*>(h_in + col)) : float4(0.0f);
        emb_reg[iter] = ev;
        hid_reg[iter] = hv;
        sq_e += dot(ev, ev);
        sq_h += dot(hv, hv);
    }
    float2 sq2 = float2(simd_sum(sq_e), simd_sum(sq_h));
    if (lane == 0) sg_sums[sgid] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float2 v = (lane < 8) ? sg_sums[lane] : float2(0.0f);
        v = float2(simd_sum(v.x), simd_sum(v.y));
        if (lane == 0) {
            float eps = as_type<float>(a.eps_bits);
            sg_sums[0] = float2(rsqrt(v.x / float(dim) + eps), rsqrt(v.y / float(dim) + eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 scales = sg_sums[0];
    device const float* in_nw  = reinterpret_cast<device const float*>(w_eagle + a.in_norm_off);
    device const float* hid_nw = reinterpret_cast<device const float*>(w_eagle + a.hid_norm_off);
    uint cat_dim = dim * 2;
    iter = 0;
    for (uint col = tid * 4; col < dim; col += 1024, ++iter) {
        float4 we = *reinterpret_cast<device const float4*>(in_nw + col);
        float4 wh = *reinterpret_cast<device const float4*>(hid_nw + col);
        float4 oe = (emb_reg[iter] * scales.x) * we;
        float4 oh = (hid_reg[iter] * scales.y) * wh;
        if (OUT_F16) {
            device half* dst_h = reinterpret_cast<device half*>(ram_f32 + a.cat_out_off_f) + ulong(b) * cat_dim;
            *reinterpret_cast<device half4*>(dst_h + col)       = half4(oe);
            *reinterpret_cast<device half4*>(dst_h + dim + col) = half4(oh);
        } else {
            device float* dst_f = ram_f32 + a.cat_out_off_f + ulong(b) * cat_dim;
            *reinterpret_cast<device float4*>(dst_f + col)       = oe;
            *reinterpret_cast<device float4*>(dst_f + dim + col) = oh;
        }
    }
}

kernel void k_eagle_prep_cat_f32(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_global [[buffer(1)]], device const uchar* w_eagle [[buffer(2)]],
    constant EaglePrepCatArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sg_sums[8];
    impl_eagle_prep_cat<false>(ram_f32, w_global, w_eagle, a, tgid, tid, sgid, lane, sg_sums);
}

kernel void k_eagle_prep_cat_f16(
    device float* ram_f32 [[buffer(0)]], device const uchar* w_global [[buffer(1)]], device const uchar* w_eagle [[buffer(2)]],
    constant EaglePrepCatArgs& a [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 sg_sums[8];
    impl_eagle_prep_cat<true>(ram_f32, w_global, w_eagle, a, tgid, tid, sgid, lane, sg_sums);
}

struct EagleRopeArgs {
    ulong k_slot_off_h;
    uint  q_off_f;
    uint  cos_off_f;
    uint  sin_off_f;
    uint  start_pos;
    uint  pos_stride;
    uint  n_heads;
    uint  n_kv_heads;
    uint  pad0;
};

kernel void k_eagle_rope_only(
    device float* ram_f32           [[buffer(0)]],
    device half* k_cache            [[buffer(1)]],
    constant EagleRopeArgs& a       [[buffer(2)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h_idx = tgid.x;
    uint b_idx = tgid.y;
    bool is_q  = (h_idx < a.n_heads);

    float4 v;
    device float4* q_head_f4 = nullptr;
    device half4*  k_head_h4 = nullptr;
    if (is_q) {
        q_head_f4 = reinterpret_cast<device float4*>(ram_f32 + a.q_off_f + (b_idx * a.n_heads + h_idx) * 128);
        v = q_head_f4[lane];
    } else {
        uint kh = h_idx - a.n_heads;
        if (kh >= a.n_kv_heads) return;
        k_head_h4 = reinterpret_cast<device half4*>(k_cache + a.k_slot_off_h + ulong(b_idx * a.n_kv_heads + kh) * 128UL);
        v = float4(k_head_h4[lane]);
    }

    float4 partner = simd_shuffle_xor(v, 16);
    uint pos = a.start_pos + b_idx * a.pos_stride;
    uint j4  = lane & 15;
    float4 c = *reinterpret_cast<device const float4*>(ram_f32 + a.cos_off_f + pos * 64 + j4 * 4);
    float4 s = *reinterpret_cast<device const float4*>(ram_f32 + a.sin_off_f + pos * 64 + j4 * 4);
    float4 rot = (lane < 16) ? (v * c - partner * s) : (v * c + partner * s);

    if (is_q) q_head_f4[lane] = rot;
    else      k_head_h4[lane] = half4(rot);
}

struct EagleAttnArgs {
    uint  q_off_f;
    uint  out_off_f;
    uint  start_pos;
    uint  batch;
    uint  n_heads;
    uint  kv_mul;
    uint  kv_dim;
    float scale;
    uint  out_is_f16;
    uint  is_frontier;
    uint  confirmed_last_pos;
    uint  num_temp_slots;
    uint  anc_mask_off_f;
};

kernel void k_eagle_attn(
    device float* ram_f32           [[buffer(0)]],
    device const half* k_raw        [[buffer(1)]],
    device const half* v_raw        [[buffer(2)]],
    constant EagleAttnArgs& a       [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float4 s_o[4 * 8 * 32];
    threadgroup float4 s_m[8];
    threadgroup float4 s_l[8];

    uint kv_h = tgid.x;
    uint b    = tgid.y;
    uint n_kv = a.n_heads / a.kv_mul;
    if (kv_h >= n_kv || b >= a.batch) return;

    uint h_base = kv_h * 4;
    uint q_off0 = (b * a.n_heads + h_base) * 128 + lane * 4;
    float4 q0 = (*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 +   0)) * a.scale;
    float4 q1 = (*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 128)) * a.scale;
    float4 q2 = (*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 256)) * a.scale;
    float4 q3 = (*reinterpret_cast<device const float4*>(ram_f32 + a.q_off_f + q_off0 + 384)) * a.scale;

    float4 m_prev = float4(-1e30f);
    float4 l_sum  = float4(0.0f);
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    device const half* k_base = k_raw + kv_h * 128 + lane * 4;
    device const half* v_base = v_raw + kv_h * 128 + lane * 4;

    uint max_seq_t = (a.is_frontier != 0) ? a.confirmed_last_pos : (a.start_pos + b);
    for (uint t = sgid; t <= max_seq_t; t += 8) {
        float4 kf = float4(*reinterpret_cast<device const half4*>(k_base + ulong(t) * a.kv_dim));
        float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
        float4 m_new = max(m_prev, sc4);
        float4 alpha = exp(m_prev - m_new);
        float4 beta  = exp(sc4 - m_new);
        float4 vf = float4(*reinterpret_cast<device const half4*>(v_base + ulong(t) * a.kv_dim));
        o0 = fma(vf, beta.x, o0 * alpha.x);
        o1 = fma(vf, beta.y, o1 * alpha.y);
        o2 = fma(vf, beta.z, o2 * alpha.z);
        o3 = fma(vf, beta.w, o3 * alpha.w);
        l_sum  = fma(l_sum, alpha, beta);
        m_prev = m_new;
    }

    if (a.is_frontier != 0) {
        uint mask = reinterpret_cast<device const uint*>(ram_f32)[a.anc_mask_off_f + b];
        for (uint j = sgid; j < a.num_temp_slots; j += 8) {
            if (((mask >> j) & 1u) != 0) {
                uint t = a.confirmed_last_pos + 1 + j;
                float4 kf = float4(*reinterpret_cast<device const half4*>(k_base + ulong(t) * a.kv_dim));
                float4 sc4 = simd_sum4(float4(dot(q0, kf), dot(q1, kf), dot(q2, kf), dot(q3, kf)));
                float4 m_new = max(m_prev, sc4);
                float4 alpha = exp(m_prev - m_new);
                float4 beta  = exp(sc4 - m_new);
                float4 vf = float4(*reinterpret_cast<device const half4*>(v_base + ulong(t) * a.kv_dim));
                o0 = fma(vf, beta.x, o0 * alpha.x);
                o1 = fma(vf, beta.y, o1 * alpha.y);
                o2 = fma(vf, beta.z, o2 * alpha.z);
                o3 = fma(vf, beta.w, o3 * alpha.w);
                l_sum  = fma(l_sum, alpha, beta);
                m_prev = m_new;
            }
        }
    }

    if (lane == 0) { s_m[sgid] = m_prev; s_l[sgid] = l_sum; }
    s_o[(0 * 8 + sgid) * 32 + lane] = o0;
    s_o[(1 * 8 + sgid) * 32 + lane] = o1;
    s_o[(2 * 8 + sgid) * 32 + lane] = o2;
    s_o[(3 * 8 + sgid) * 32 + lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid < 4) {
        uint q_sub = sgid;
        float m_glob = s_m[0][q_sub];
        #pragma clang loop unroll(full)
        for (uint s = 1; s < 8; ++s) { m_glob = max(m_glob, s_m[s][q_sub]); }
        float4 tot_o = float4(0.0f);
        float  tot_l = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 8; ++s) {
            float l_s = s_l[s][q_sub];
            if (l_s > 0.0f) {
                float w = exp(s_m[s][q_sub] - m_glob);
                tot_o += s_o[(q_sub * 8 + s) * 32 + lane] * w;
                tot_l += l_s * w;
            }
        }
        float4 res_v = tot_o * (1.0f / tot_l);
        uint h_out = h_base + q_sub;
        if (a.out_is_f16 != 0) {
            device half* out_h = reinterpret_cast<device half*>(ram_f32 + a.out_off_f);
            *reinterpret_cast<device half4*>(out_h + ulong(b * a.n_heads + h_out) * 128UL + lane * 4) = half4(res_v);
        } else {
            *reinterpret_cast<device float4*>(ram_f32 + a.out_off_f + (b * a.n_heads + h_out) * 128 + lane * 4) = res_v;
        }
    }
}

struct EagleCand {
    float lp;
    uint  tok;
    int   parent_cand;
    uint  depth;
};

struct EagleSelectArgs {
    ulong d2t_off_bytes;
    uint  logits_off_f;
    uint  h_src_off_f;
    uint  h_dst_off_f;
    uint  pool_off_bytes;
    uint  frontier_tok_off_f;
    uint  frontier_cand_off_f;
    uint  frontier_mask_off_f;
    uint  draft_vocab;
    uint  dim;
    uint  child_depth;
    uint  pool_offset;
    uint  next_kv_slot_base;
    uint  is_last;
    uint  frontier_w;
};

inline float eagle_top8_and_lse(
    device const float* lg,
    uint draft_vocab,
    uint tid, uint sgid, uint lane,
    threadgroup float* sg_f,
    threadgroup uint*  sg_u,
    threadgroup uint*  sPicked,
    threadgroup float* sPickedV)
{
    float lv[8];
    uint  li[8];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 8; ++k) { lv[k] = -1e30f; li[k] = 0u; }

    float mv = -1e30f;
    for (uint i = tid; i < draft_vocab; i += 256) {
        float v = lg[i];
        mv = max(mv, v);
        if (v > lv[7]) {
            lv[7] = v; li[7] = i;
            #pragma clang loop unroll(full)
            for (int k = 6; k >= 0; --k) {
                if (lv[k + 1] > lv[k]) {
                    float tv = lv[k]; lv[k] = lv[k + 1]; lv[k + 1] = tv;
                    uint  ti = li[k]; li[k] = li[k + 1]; li[k + 1] = ti;
                }
            }
        }
    }
    mv = simd_max(mv);
    if (lane == 0) sg_f[sgid] = mv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float v = (lane < 8) ? sg_f[lane] : -1e30f;
        v = simd_max(v);
        if (lane == 0) sg_f[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = sg_f[0];

    float se = 0.0f;
    for (uint i = tid; i < draft_vocab; i += 256) { se += exp(lg[i] - max_v); }
    se = simd_sum(se);
    if (lane == 0) sg_f[sgid] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float v = (lane < 8) ? sg_f[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) sg_f[0] = max_v + log(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lse = sg_f[0];

    uint cur = 0;
    for (uint r = 0; r < 8; ++r) {
        float bv = lv[cur];
        uint  bi = li[cur];
        for (ushort d = 16; d >= 1; d >>= 1) {
            float ov = simd_shuffle_xor(bv, d);
            uint  oi = simd_shuffle_xor(bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sg_f[sgid] = bv; sg_u[sgid] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
            bv = (lane < 8) ? sg_f[lane] : -1e30f;
            bi = (lane < 8) ? sg_u[lane] : 0u;
            for (ushort d = 4; d >= 1; d >>= 1) {
                float ov = simd_shuffle_xor(bv, d);
                uint  oi = simd_shuffle_xor(bi, d);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { sPicked[r] = bi; sPickedV[r] = bv; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li[cur] == sPicked[r] && lv[cur] > -1e29f) { ++cur; }
    }
    return lse;
}

kernel void k_eagle_select_d0(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_eagle     [[buffer(1)]],
    constant EagleSelectArgs& a     [[buffer(2)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_f[8];
    threadgroup uint  sg_u[8];
    threadgroup uint  sPicked[8];
    threadgroup float sPickedV[8];

    device const float* lg  = ram_f32 + a.logits_off_f;
    device const uint*  d2t = reinterpret_cast<device const uint*>(w_eagle + a.d2t_off_bytes);
    device EagleCand*   pool = reinterpret_cast<device EagleCand*>(reinterpret_cast<device uchar*>(ram_f32) + a.pool_off_bytes);

    float lse = eagle_top8_and_lse(lg, a.draft_vocab, tid, sgid, lane, sg_f, sg_u, sPicked, sPickedV);
    uint fw = a.frontier_w;

    if (tid < 8) {
        uint tok = d2t[sPicked[tid]];
        float lp = min(0.0f, sPickedV[tid] - lse);
        pool[tid] = EagleCand{ lp, tok, -1, 1u };
        if (tid < fw) {
            reinterpret_cast<device uint*>(ram_f32)[a.frontier_tok_off_f + tid]  = tok;
            reinterpret_cast<device int*>(ram_f32)[a.frontier_cand_off_f + tid]  = int(tid);
            reinterpret_cast<device uint*>(ram_f32)[a.frontier_mask_off_f + tid] = (1u << tid);
        }
    }

    device const float* h_src = ram_f32 + a.h_src_off_f;
    device float*       h_dst = ram_f32 + a.h_dst_off_f;
    for (uint col = tid * 4; col < a.dim; col += 1024) {
        float4 hv = *reinterpret_cast<device const float4*>(h_src + col);
        for (uint b = 0; b < fw; ++b) {
            *reinterpret_cast<device float4*>(h_dst + ulong(b) * a.dim + col) = hv;
        }
    }
}

kernel void k_eagle_select_step(
    device float* ram_f32           [[buffer(0)]],
    device const uchar* w_eagle     [[buffer(1)]],
    constant EagleSelectArgs& a     [[buffer(2)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sg_f[8];
    threadgroup uint  sg_u[8];
    threadgroup uint  sPicked[8];
    threadgroup float sPickedV[8];
    threadgroup int   sOldCand[4];
    threadgroup uint  sOldMask[4];
    threadgroup float sParentLP[4];
    threadgroup float sCandLP[32];
    threadgroup uint  sCandTok[32];
    threadgroup int   sCandPar[32];
    threadgroup uint  sCandBr[32];
    threadgroup uint  sTopBr[4];

    device const uint* d2t  = reinterpret_cast<device const uint*>(w_eagle + a.d2t_off_bytes);
    device EagleCand*  pool = reinterpret_cast<device EagleCand*>(reinterpret_cast<device uchar*>(ram_f32) + a.pool_off_bytes);
    uint fw = a.frontier_w;

    if (tid < fw) {
        int pc = reinterpret_cast<device const int*>(ram_f32)[a.frontier_cand_off_f + tid];
        sOldCand[tid]  = pc;
        sOldMask[tid]  = reinterpret_cast<device const uint*>(ram_f32)[a.frontier_mask_off_f + tid];
        sParentLP[tid] = pool[pc].lp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0; b < fw; ++b) {
        device const float* lg = ram_f32 + a.logits_off_f + ulong(b) * a.draft_vocab;
        float lse = eagle_top8_and_lse(lg, a.draft_vocab, tid, sgid, lane, sg_f, sg_u, sPicked, sPickedV);

        if (tid < 8) {
            uint slot = b * 8 + tid;
            sCandLP[slot]  = sParentLP[b] + min(0.0f, sPickedV[tid] - lse);
            sCandTok[slot] = d2t[sPicked[tid]];
            sCandPar[slot] = sOldCand[b];
            sCandBr[slot]  = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_cands = fw * 8;
    uint n_keep  = min(12u, n_cands);
    if (tid == 0) {
        for (uint k = 0; k < n_keep; ++k) {
            float bv = -1e30f;
            uint  bi = 0;
            for (uint c = 0; c < n_cands; ++c) {
                if (sCandLP[c] > bv) { bv = sCandLP[c]; bi = c; }
            }
            sCandLP[bi] = -1e31f;
            uint pidx = a.pool_offset + k;
            pool[pidx] = EagleCand{ bv, sCandTok[bi], sCandPar[bi], a.child_depth };
            if (k < fw) {
                uint pb = sCandBr[bi];
                sTopBr[k] = pb;
                if (a.is_last == 0) {
                    reinterpret_cast<device uint*>(ram_f32)[a.frontier_tok_off_f + k]  = sCandTok[bi];
                    reinterpret_cast<device int*>(ram_f32)[a.frontier_cand_off_f + k]  = int(pidx);
                    reinterpret_cast<device uint*>(ram_f32)[a.frontier_mask_off_f + k] = sOldMask[pb] | (1u << (a.next_kv_slot_base + k));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a.is_last == 0) {
        device const float* h_src = ram_f32 + a.h_src_off_f;
        device float*       h_dst = ram_f32 + a.h_dst_off_f;
        for (uint col = tid * 4; col < a.dim; col += 1024) {
            float4 hvs[4];
            for (uint k = 0; k < fw; ++k) {
                hvs[k] = *reinterpret_cast<device const float4*>(h_src + ulong(sTopBr[k]) * a.dim + col);
            }
            for (uint k = 0; k < fw; ++k) {
                *reinterpret_cast<device float4*>(h_dst + ulong(k) * a.dim + col) = hvs[k];
            }
        }
    }
}

struct EagleBuildTreeArgs {
    uint pool_off_bytes;
    uint ngram_tok_off_f;
    uint tree_tok_off_f;
    uint tree_parent_off_f;
    uint tree_pos_off_f;
    uint tree_mask_off_f;
    uint root_tok;
    uint target_start_pos;
    uint pool_count;
    uint ngram_len;
    uint tree_size;
    uint pad0;
};

kernel void k_eagle_build_tree16(
    device float* ram_f32           [[buffer(0)]],
    constant EagleBuildTreeArgs& a  [[buffer(1)]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    if (tid != 0) return;

    device const EagleCand* pool = reinterpret_cast<device const EagleCand*>(reinterpret_cast<device const uchar*>(ram_f32) + a.pool_off_bytes);
    device const uint* ng_toks   = reinterpret_cast<device const uint*>(ram_f32) + a.ngram_tok_off_f;
    device uint* t_tok           = reinterpret_cast<device uint*>(ram_f32) + a.tree_tok_off_f;
    device int*  t_par           = reinterpret_cast<device int*>(ram_f32)  + a.tree_parent_off_f;
    device uint* t_pos           = reinterpret_cast<device uint*>(ram_f32) + a.tree_pos_off_f;
    device uint* t_msk           = reinterpret_cast<device uint*>(ram_f32) + a.tree_mask_off_f;

    uint tsize = min(a.tree_size, 16u);
    uint toks[16];
    int  pars[16];
    uint deps[16];
    uint msks[16];

    toks[0] = a.root_tok;
    pars[0] = -1;
    deps[0] = 0;
    msks[0] = 1u;
    uint n_nodes = 1;

    int  cand_to_tree[80];
    bool used[80];
    uint pcnt = min(a.pool_count, 80u);
    for (uint i = 0; i < pcnt; ++i) { cand_to_tree[i] = -1; used[i] = false; }

    uint max_ng_res = (tsize <= 8u) ? 2u : 3u;
    uint ng_res     = (a.ngram_len >= 2u) ? min(a.ngram_len, max_ng_res) : 0u;
    uint eagle_cap  = tsize - ng_res;

    // Pass 1: greedily add highest cumulative log-prob EAGLE-3 candidates up to eagle_cap
    for (uint step = 0; step < pcnt && n_nodes < eagle_cap; ++step) {
        float bv = -1e30f;
        int   bi = -1;
        for (uint i = 0; i < pcnt; ++i) {
            if (used[i]) continue;
            int pc = pool[i].parent_cand;
            int p_tree = (pc < 0) ? 0 : cand_to_tree[pc];
            if (p_tree < 0) continue;
            if (pool[i].lp > bv) { bv = pool[i].lp; bi = int(i); }
        }
        if (bi < 0) break;
        used[bi] = true;
        int pc = pool[bi].parent_cand;
        int p_node = (pc < 0) ? 0 : cand_to_tree[pc];
        uint tok = pool[bi].tok;
        int dup = -1;
        for (uint j = uint(p_node) + 1; j < n_nodes; ++j) {
            if (pars[j] == p_node && toks[j] == tok) { dup = int(j); break; }
        }
        if (dup >= 0) {
            cand_to_tree[bi] = dup;
        } else {
            uint nid = n_nodes++;
            toks[nid] = tok;
            pars[nid] = p_node;
            deps[nid] = deps[p_node] + 1;
            msks[nid] = msks[p_node] | (1u << nid);
            cand_to_tree[bi] = int(nid);
        }
    }

    // Pass 2: graft hybrid 0-ms N-gram exact match branch (if any)
    if (ng_res > 0) {
        int cur_p = 0;
        for (uint d = 0; d < a.ngram_len; ++d) {
            uint nt = ng_toks[d];
            int existing = -1;
            for (uint j = uint(cur_p) + 1; j < n_nodes; ++j) {
                if (pars[j] == cur_p && toks[j] == nt) { existing = int(j); break; }
            }
            if (existing >= 0) {
                cur_p = existing;
            } else if (n_nodes < tsize) {
                uint nid = n_nodes++;
                toks[nid] = nt;
                pars[nid] = cur_p;
                deps[nid] = deps[cur_p] + 1;
                msks[nid] = msks[cur_p] | (1u << nid);
                cur_p = int(nid);
            } else {
                break;
            }
        }
    }

    // Pass 3: fill any remaining slots < tsize with next-best EAGLE-3 candidates
    for (uint step = 0; step < pcnt && n_nodes < tsize; ++step) {
        float bv = -1e30f;
        int   bi = -1;
        for (uint i = 0; i < pcnt; ++i) {
            if (used[i]) continue;
            int pc = pool[i].parent_cand;
            int p_tree = (pc < 0) ? 0 : cand_to_tree[pc];
            if (p_tree < 0) continue;
            if (pool[i].lp > bv) { bv = pool[i].lp; bi = int(i); }
        }
        if (bi < 0) break;
        used[bi] = true;
        int pc = pool[bi].parent_cand;
        int p_node = (pc < 0) ? 0 : cand_to_tree[pc];
        uint tok = pool[bi].tok;
        int dup = -1;
        for (uint j = uint(p_node) + 1; j < n_nodes; ++j) {
            if (pars[j] == p_node && toks[j] == tok) { dup = int(j); break; }
        }
        if (dup >= 0) {
            cand_to_tree[bi] = dup;
        } else {
            uint nid = n_nodes++;
            toks[nid] = tok;
            pars[nid] = p_node;
            deps[nid] = deps[p_node] + 1;
            msks[nid] = msks[p_node] | (1u << nid);
            cand_to_tree[bi] = int(nid);
        }
    }

    for (uint i = 0; i < tsize; ++i) {
        if (i < n_nodes) {
            t_tok[i] = toks[i];
            t_par[i] = pars[i];
            t_pos[i] = a.target_start_pos + deps[i];
            t_msk[i] = msks[i];
        } else {
            t_tok[i] = 0u;
            t_par[i] = -2;
            t_pos[i] = a.target_start_pos;
            t_msk[i] = (1u << i);
        }
    }
    for (uint i = tsize; i < 32u; ++i) { t_tok[i] = 0u; }
}

struct CompactKVArgs {
    ulong kv_sc_base_bytes;
    uint  map_off_f;
    uint  start_pos;
    uint  move_count;
    uint  max_seq_len;
    uint  kv_dim;
    uint  pad0;
};

kernel void k_compact_kv(
    device const float* ram_f32     [[buffer(0)]],
    device half* k_cache            [[buffer(1)]],
    device half* v_cache            [[buffer(2)]],
    constant CompactKVArgs& a       [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint kh = tgid.x;
    uint l  = tgid.y;
    device const uint* src_nodes = reinterpret_cast<device const uint*>(ram_f32) + a.map_off_f;
    ulong layer_base = ulong(l) * ulong(a.max_seq_len) * ulong(a.kv_dim) + kh * 128UL + lane * 4UL;

    half4 rk[8], rv[8];
    uint cnt = min(a.move_count, 8u);
    for (uint m = 0; m < cnt; ++m) {
        uint s_pos = a.start_pos + src_nodes[m];
        rk[m] = *reinterpret_cast<device const half4*>(k_cache + layer_base + ulong(s_pos) * a.kv_dim);
        rv[m] = *reinterpret_cast<device const half4*>(v_cache + layer_base + ulong(s_pos) * a.kv_dim);
    }
    for (uint m = 0; m < cnt; ++m) {
        uint d_pos = a.start_pos + 1u + m;
        *reinterpret_cast<device half4*>(k_cache + layer_base + ulong(d_pos) * a.kv_dim) = rk[m];
        *reinterpret_cast<device half4*>(v_cache + layer_base + ulong(d_pos) * a.kv_dim) = rv[m];
    }
}

kernel void k_compact_kv_q8(
    device const float* ram_f32     [[buffer(0)]],
    device uchar* k_cache           [[buffer(1)]],
    device uchar* v_cache           [[buffer(2)]],
    constant CompactKVArgs& a       [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint kh = tgid.x;
    uint l  = tgid.y;
    device const uint* src_nodes = reinterpret_cast<device const uint*>(ram_f32) + a.map_off_f;
    ulong head_base = ulong(l) * ulong(a.max_seq_len) * ulong(a.kv_dim) + kh * 128UL;
    device half* k_sc = reinterpret_cast<device half*>(k_cache + a.kv_sc_base_bytes);
    device half* v_sc = reinterpret_cast<device half*>(v_cache + a.kv_sc_base_bytes);

    char4 rk[8], rv[8];
    half  sk[8], sv[8];
    uint cnt = min(a.move_count, 8u);
    for (uint m = 0; m < cnt; ++m) {
        uint s_pos = a.start_pos + src_nodes[m];
        ulong e_idx = head_base + ulong(s_pos) * a.kv_dim + lane * 4UL;
        rk[m] = *reinterpret_cast<device const char4*>(k_cache + e_idx);
        rv[m] = *reinterpret_cast<device const char4*>(v_cache + e_idx);
        if ((lane & 7) == 0) {
            sk[m] = k_sc[e_idx >> 5];
            sv[m] = v_sc[e_idx >> 5];
        }
    }
    for (uint m = 0; m < cnt; ++m) {
        uint d_pos = a.start_pos + 1u + m;
        ulong e_idx = head_base + ulong(d_pos) * a.kv_dim + lane * 4UL;
        *reinterpret_cast<device char4*>(k_cache + e_idx) = rk[m];
        *reinterpret_cast<device char4*>(v_cache + e_idx) = rv[m];
        if ((lane & 7) == 0) {
            k_sc[e_idx >> 5] = sk[m];
            v_sc[e_idx >> 5] = sv[m];
        }
    }
}
"""

struct TurboLayerDesc {
    var attnNormOff: Int
    var qNormOff: Int
    var kNormOff: Int
    var qBiasOff: Int
    var kBiasOff: Int
    var vBiasOff: Int
    var ffnNormOff: Int
    var qkvQS: UInt64; var qkvSC: UInt64
    var woQS: UInt64;  var woSC: UInt64
    var guQS: UInt64;  var guSC: UInt64
    var wdQS: UInt64;  var wdSC: UInt64
}

final class TurboMetalEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let ramBuf: MTLBuffer
    let globalBuf: MTLBuffer
    let layersBuf: MTLBuffer
    let kBuf: MTLBuffer
    let vBuf: MTLBuffer

    let eagleHdr: Eagle3CacheHeader?
    let eagleBuf: MTLBuffer?
    let eagleKBuf: MTLBuffer?
    let eagleVBuf: MTLBuffer?

    let pEmbed: MTLComputePipelineState
    let pNorm: MTLComputePipelineState
    let pQKV: MTLComputePipelineState
    let pQKRope: MTLComputePipelineState
    let pQKRopeQ8: MTLComputePipelineState?
    let pAttn: MTLComputePipelineState
    let pGemvRes: MTLComputePipelineState
    let pGateUp: MTLComputePipelineState
    let pCls: MTLComputePipelineState
    let pQKV_MMA8: MTLComputePipelineState
    let pGemmRes_MMA8: MTLComputePipelineState
    let pGateUp_MMA8: MTLComputePipelineState
    let pClsMMA8Part: MTLComputePipelineState
    let pQKV_MMA16: MTLComputePipelineState
    let pGemmRes_MMA16: MTLComputePipelineState
    let pGateUp_MMA16: MTLComputePipelineState
    let pClsMMA16Part: MTLComputePipelineState
    let pClsReduceArgmax16: MTLComputePipelineState
    let pQKV_MMA: MTLComputePipelineState
    let pGemmRes_MMA: MTLComputePipelineState
    let pGateUp_MMA: MTLComputePipelineState
    let pQKV_MMA64: MTLComputePipelineState
    let pGemmRes_MMA64: MTLComputePipelineState
    let pGateUp_MMA64: MTLComputePipelineState
    let pAttn_MMA: MTLComputePipelineState
    let pNormF16: MTLComputePipelineState

    // EAGLE-3 pipelines
    let pSaveTap: MTLComputePipelineState
    let pFcWSQ4: MTLComputePipelineState
    let pEaglePrepF32: MTLComputePipelineState
    let pEaglePrepF16: MTLComputePipelineState
    let pEagleRope: MTLComputePipelineState
    let pEagleAttn: MTLComputePipelineState
    let pEagleQKV_WS: MTLComputePipelineState
    let pEagleGemvRes_WS: MTLComputePipelineState
    let pEagleGateUp_WS: MTLComputePipelineState
    let pEagleCls: MTLComputePipelineState
    let pEagleQKV_MMA16: MTLComputePipelineState
    let pEagleGemmRes_MMA16: MTLComputePipelineState
    let pEagleSelectD0: MTLComputePipelineState
    let pEagleSelectStep: MTLComputePipelineState
    let pEagleBuildTree16: MTLComputePipelineState
    let pCompactKV: MTLComputePipelineState

    let embQSOff: Int; let embSCOff: Int
    let clsQSOff: Int; let clsSCOff: Int
    let outNormOff: Int
    let layers: [TurboLayerDesc]

    let dim: Int; let hiddenDim: Int; let nLayers: Int
    let nHeads: Int; let nKvHeads: Int; let headDim: Int
    let qDim: Int; let kvDim: Int; let vocabSize: Int
    let maxSeqLen: Int; let rmsEpsBits: UInt32
    let ropeFlags: UInt32; let hasQKVBias: Bool
    let kvQ8: Bool; let kvQ8ScOffBytes: UInt64
    let zeroCopyWeights: Bool

    var pendingCompact: (startPos: Int, moveCount: Int)? = nil
    var eaglePendingCount: Int = 0
    var eagleKVValidLen: Int = 0
    var lastXByteOffset: Int = 0

    struct FusedQKVSwift {
        var qkv_qs_off: UInt64; var qkv_sc_off: UInt64; var kv_slot_off_h: UInt64
        var xb_off_f: UInt32; var q_off_f: UInt32
        var dim: UInt32; var q_dim: UInt32; var kv_dim: UInt32; var batch: UInt32
    }
    struct QKRopeSwift {
        var k_slot_off_h: UInt64
        var q_off_f: UInt32; var q_norm_off_bytes: UInt32; var k_norm_off_bytes: UInt32
        var q_bias_off_bytes: UInt32; var k_bias_off_bytes: UInt32; var v_bias_off_bytes: UInt32
        var cos_off_f: UInt32; var sin_off_f: UInt32; var start_pos: UInt32
        var n_heads: UInt32; var n_kv_heads: UInt32; var eps_bits: UInt32; var pos_off_f: UInt32
        var flags: UInt32
    }
    struct QKRopeQ8Swift {
        var kv_slot_off_elem: UInt64; var kv_sc_base_bytes: UInt64
        var q_off_f: UInt32; var k_tmp_off_h: UInt32; var v_tmp_off_h: UInt32
        var q_norm_off_bytes: UInt32; var k_norm_off_bytes: UInt32
        var q_bias_off_bytes: UInt32; var k_bias_off_bytes: UInt32; var v_bias_off_bytes: UInt32
        var cos_off_f: UInt32; var sin_off_f: UInt32; var start_pos: UInt32
        var n_heads: UInt32; var n_kv_heads: UInt32; var eps_bits: UInt32; var pos_off_f: UInt32
        var flags: UInt32
    }
    struct AttnSwift {
        var kv_layer_off_h: UInt64; var kv_sc_base_bytes: UInt64
        var q_off_f: UInt32; var out_off_f: UInt32; var start_pos: UInt32; var batch: UInt32
        var n_heads: UInt32; var kv_mul: UInt32; var kv_dim: UInt32; var scale: Float
        var out_is_f16: UInt32; var tree_mask_off_f: UInt32
    }
    struct GemvAddSwift {
        var qs_off: UInt64; var sc_off: UInt64
        var in_off_f: UInt32; var out_off_f: UInt32; var n_cols: UInt32; var d_rows: UInt32
        var batch: UInt32; var overwrite: UInt32
    }
    struct GateUpSwift {
        var gu_qs_off: UInt64; var gu_sc_off: UInt64
        var xb_off_f: UInt32; var hb_off_f: UInt32
        var dim: UInt32; var hidden_dim: UInt32
        var batch: UInt32; var pad0: UInt32
    }
    struct ClsSwift {
        var cls_qs_off: UInt64; var cls_sc_off: UInt64
        var xb_off_f: UInt32; var logits_off_f: UInt32
        var dim: UInt32; var vocab_size: UInt32
        var batch: UInt32; var pad0: UInt32
    }
    struct ClsMMA16Swift {
        var cls_qs_off: UInt64; var cls_sc_off: UInt64
        var xb_off_f: UInt32; var part_val_off_f: UInt32; var part_idx_off_f: UInt32
        var dim: UInt32; var vocab_size: UInt32; var n_tiles: UInt32
    }
    struct SaveTapSwift {
        var src_off_f: UInt32; var dst_tap_off_h: UInt32; var dim: UInt32; var tap_slot: UInt32; var batch: UInt32
    }
    struct EaglePrepCatSwift {
        var emb_qs_off: UInt64; var emb_sc_off: UInt64; var in_norm_off: UInt64; var hid_norm_off: UInt64
        var tok_off_f: UInt32; var h_in_off_f: UInt32; var cat_out_off_f: UInt32
        var dim: UInt32; var eps_bits: UInt32; var valid_batch: UInt32
    }
    struct EagleRopeSwift {
        var k_slot_off_h: UInt64
        var q_off_f: UInt32; var cos_off_f: UInt32; var sin_off_f: UInt32
        var start_pos: UInt32; var pos_stride: UInt32; var n_heads: UInt32; var n_kv_heads: UInt32; var pad0: UInt32
    }
    struct EagleAttnSwift {
        var q_off_f: UInt32; var out_off_f: UInt32; var start_pos: UInt32; var batch: UInt32
        var n_heads: UInt32; var kv_mul: UInt32; var kv_dim: UInt32; var scale: Float
        var out_is_f16: UInt32; var is_frontier: UInt32; var confirmed_last_pos: UInt32
        var num_temp_slots: UInt32; var anc_mask_off_f: UInt32
    }
    struct EagleSelectSwift {
        var d2t_off_bytes: UInt64
        var logits_off_f: UInt32; var h_src_off_f: UInt32; var h_dst_off_f: UInt32; var pool_off_bytes: UInt32
        var frontier_tok_off_f: UInt32; var frontier_cand_off_f: UInt32; var frontier_mask_off_f: UInt32
        var draft_vocab: UInt32; var dim: UInt32; var child_depth: UInt32; var pool_offset: UInt32
        var next_kv_slot_base: UInt32; var is_last: UInt32; var frontier_w: UInt32
    }
    struct EagleBuildTreeSwift {
        var pool_off_bytes: UInt32; var ngram_tok_off_f: UInt32
        var tree_tok_off_f: UInt32; var tree_parent_off_f: UInt32
        var tree_pos_off_f: UInt32; var tree_mask_off_f: UInt32
        var root_tok: UInt32; var target_start_pos: UInt32; var pool_count: UInt32; var ngram_len: UInt32
        var tree_size: UInt32; var pad0: UInt32
    }
    struct CompactKVSwift {
        var kv_sc_base_bytes: UInt64
        var map_off_f: UInt32; var start_pos: UInt32; var move_count: UInt32
        var max_seq_len: UInt32; var kv_dim: UInt32; var pad0: UInt32
    }

    var pendingEaglePrefillCmd: MTLCommandBuffer? = nil
    let useQ4: Bool
    let useAMX: Bool

    @inline(__always)
    func syncPendingEaglePrefill() {
        if let cmd = pendingEaglePrefillCmd {
            cmd.waitUntilCompleted()
            pendingEaglePrefillCmd = nil
        }
    }

    init(ramPtr: UnsafeMutableRawPointer, ramLen: Int,
         globalPtr: UnsafeMutableRawPointer, globalLen: Int,
         layersPtr: UnsafeMutableRawPointer, layersLen: Int,
         kPtr: UnsafeMutableRawPointer, vPtr: UnsafeMutableRawPointer, kvBytesPerHalf: Int,
         embQSOff: Int, embSCOff: Int, clsQSOff: Int, clsSCOff: Int, outNormOff: Int,
         layers: [TurboLayerDesc], gguf: GGUFLoader, maxSeqLen: Int,
         useQ4: Bool, useAMX: Bool = false, kvQ8: Bool, kvQ8ScOffBytes: Int,
         eagleHdr: Eagle3CacheHeader? = nil,
         eaglePtr: UnsafeMutableRawPointer? = nil, eagleLen: Int = 0,
         eagleKPtr: UnsafeMutableRawPointer? = nil, eagleVPtr: UnsafeMutableRawPointer? = nil, eagleKVBytes: Int = 0)
    {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            fputs("[turbo-vmm error] Metal GPU device unavailable\n", stderr); exit(1)
        }
        // Pre-flight unified-memory guard: prevent macOS Red memory pressure / swap cliff
        if ProcessInfo.processInfo.environment["BARE_SKIP_MEM_GUARD"] != "1" {
            let needBytes = UInt64(ramLen + globalLen + layersLen + kvBytesPerHalf * 2 + eagleLen + eagleKVBytes * 2)
            let maxWS = UInt64(dev.recommendedMaxWorkingSetSize)
            var vmStat = vm_statistics64()
            var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
            var availBytes = maxWS
            let kr = withUnsafeMutablePointer(to: &vmStat) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { iptr in
                    host_statistics64(mach_host_self(), HOST_VM_INFO64, iptr, &count)
                }
            }
            if kr == KERN_SUCCESS {
                let pageSz = UInt64(vm_kernel_page_size)
                availBytes = (UInt64(vmStat.free_count) + UInt64(vmStat.inactive_count) + UInt64(vmStat.purgeable_count)) * pageSz
            }
            let ceiling = min(maxWS, availBytes)
            let headroom: UInt64 = 1 << 30 // 1 GiB OS headroom
            if ceiling > headroom && needBytes > ceiling - headroom {
                fputs(String(format: "[turbo-vmm] ABORT: need %.2f GiB > safe Metal budget %.2f GiB (workingSet=%.2f GiB, avail=%.2f GiB)\n",
                             Double(needBytes) / 1073741824.0, Double(ceiling - headroom) / 1073741824.0,
                             Double(maxWS) / 1073741824.0, Double(availBytes) / 1073741824.0), stderr)
                exit(2)
            }
        }
        self.device = dev; self.queue = q
        self.useQ4 = useQ4; self.useAMX = useAMX
        self.ramBuf = dev.makeBuffer(bytesNoCopy: ramPtr, length: ramLen, options: .storageModeShared, deallocator: nil)!
        let gNoCopy = dev.makeBuffer(bytesNoCopy: globalPtr, length: globalLen, options: .storageModeShared, deallocator: nil)
        let lNoCopy = dev.makeBuffer(bytesNoCopy: layersPtr, length: layersLen, options: .storageModeShared, deallocator: nil)
        self.zeroCopyWeights = (gNoCopy != nil && lNoCopy != nil)
        self.globalBuf = gNoCopy ?? dev.makeBuffer(bytes: globalPtr, length: globalLen, options: .storageModeShared)!
        self.layersBuf = lNoCopy ?? dev.makeBuffer(bytes: layersPtr, length: layersLen, options: .storageModeShared)!
        self.kBuf      = dev.makeBuffer(bytesNoCopy: kPtr, length: kvBytesPerHalf, options: .storageModeShared, deallocator: nil)!
        self.vBuf      = dev.makeBuffer(bytesNoCopy: vPtr, length: kvBytesPerHalf, options: .storageModeShared, deallocator: nil)!

        self.eagleHdr = eagleHdr
        if let ep = eaglePtr, eagleLen > 0, let ek = eagleKPtr, let ev = eagleVPtr, eagleKVBytes > 0 {
            self.eagleBuf  = dev.makeBuffer(bytesNoCopy: ep, length: eagleLen, options: .storageModeShared, deallocator: nil)
                          ?? dev.makeBuffer(bytes: ep, length: eagleLen, options: .storageModeShared)
            self.eagleKBuf = dev.makeBuffer(bytesNoCopy: ek, length: eagleKVBytes, options: .storageModeShared, deallocator: nil)
            self.eagleVBuf = dev.makeBuffer(bytesNoCopy: ev, length: eagleKVBytes, options: .storageModeShared, deallocator: nil)
        } else {
            self.eagleBuf = nil; self.eagleKBuf = nil; self.eagleVBuf = nil
        }

        let lib = try! dev.makeLibrary(source: turboMetalSource, options: nil)
        func pipe(_ name: String) -> MTLComputePipelineState {
            try! dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        self.pEmbed             = pipe(gguf.embIsQ4 ? "k_embed_q4m3" : "k_embed_q8m3")
        self.pNorm              = pipe("k_rmsnorm_fast")
        self.pNormF16           = pipe("k_rmsnorm_f16")
        self.pQKV               = pipe(useQ4 ? "k_qkv_q4"             : "k_qkv_fused")
        self.pQKRope            = pipe("k_qknorm_rope_fused")
        self.pQKRopeQ8          = kvQ8 ? pipe("k_qknorm_rope_kvq8")   : nil
        self.pAttn              = pipe(kvQ8  ? "k_gqa_flash_q8"       : "k_gqa_flash")
        self.pAttn_MMA          = pipe(kvQ8  ? "k_gqa_flash_mma_q8"   : "k_gqa_flash_mma")
        self.pGemvRes           = pipe(useQ4 ? "k_gemv_res_q4"        : "k_gemv_residual")
        self.pGateUp            = pipe(useQ4 ? "k_ffn_gu_q4"          : "k_ffn_gate_up_swiglu")
        self.pCls               = pipe(gguf.embIsQ4 ? "k_cls_q4"      : "k_cls_fast")
        self.pQKV_MMA8          = pipe(useQ4 ? "k_qkv_mma8_q4"        : "k_qkv_mma8")
        self.pGemmRes_MMA8      = pipe(useQ4 ? "k_gemm_res_mma8_q4"   : "k_gemm_res_mma8")
        self.pGateUp_MMA8       = pipe(useQ4 ? "k_ffn_gu_mma8_q4"     : "k_ffn_gu_mma8")
        self.pClsMMA8Part       = pipe("k_cls_mma8_partmax")
        self.pQKV_MMA16         = pipe(useQ4 ? "k_qkv_mma16_q4"       : "k_qkv_mma16")
        self.pGemmRes_MMA16     = pipe(useQ4 ? "k_gemm_res_mma16_q4"  : "k_gemm_res_mma16")
        self.pGateUp_MMA16      = pipe(useQ4 ? "k_ffn_gu_mma16_q4"    : "k_ffn_gu_mma16")
        self.pClsMMA16Part      = pipe("k_cls_mma16_partmax")
        self.pClsReduceArgmax16 = pipe("k_cls_reduce_argmax16")
        self.pQKV_MMA           = pipe(useQ4 ? "k_qkv_mma32_q4"       : "k_qkv_mma32")
        self.pGemmRes_MMA       = pipe(useQ4 ? "k_gemm_res_mma32_q4"  : "k_gemm_res_mma32")
        self.pGateUp_MMA        = pipe(useQ4 ? "k_ffn_gu_mma32_q4"    : "k_ffn_gu_mma32")
        self.pQKV_MMA64         = pipe(useQ4 ? "k_qkv_mma64_q4"       : "k_qkv_mma64")
        self.pGemmRes_MMA64     = pipe(useQ4 ? "k_gemm_res_mma64_q4"  : "k_gemm_res_mma64")
        self.pGateUp_MMA64      = pipe(useQ4 ? "k_ffn_gu_mma64_q4"    : "k_ffn_gu_mma64")

        let eagleClsQ8 = (eagleHdr?.mode == 2)
        self.pSaveTap           = pipe("k_save_eagle_tap")
        self.pFcWSQ4            = pipe("k_fc_ws_q4")
        self.pEaglePrepF32      = pipe("k_eagle_prep_cat_f32")
        self.pEaglePrepF16      = pipe("k_eagle_prep_cat_f16")
        self.pEagleRope         = pipe("k_eagle_rope_only")
        self.pEagleAttn         = pipe("k_eagle_attn")
        self.pEagleQKV_WS       = pipe("k_qkv_q4")
        self.pEagleGemvRes_WS   = pipe("k_gemv_res_q4")
        self.pEagleGateUp_WS    = pipe("k_ffn_gu_q4")
        self.pEagleCls          = pipe(eagleClsQ8 ? "k_cls_fast" : "k_cls_q4")
        self.pEagleQKV_MMA16    = pipe("k_qkv_mma16_q4")
        self.pEagleGemmRes_MMA16 = pipe("k_gemm_res_mma16_q4")
        self.pEagleSelectD0     = pipe("k_eagle_select_d0")
        self.pEagleSelectStep   = pipe("k_eagle_select_step")
        self.pEagleBuildTree16  = pipe("k_eagle_build_tree16")
        self.pCompactKV         = pipe(kvQ8 ? "k_compact_kv_q8" : "k_compact_kv")

        self.embQSOff = embQSOff; self.embSCOff = embSCOff
        self.clsQSOff = clsQSOff; self.clsSCOff = clsSCOff
        self.outNormOff = outNormOff; self.layers = layers

        self.dim = gguf.dim; self.hiddenDim = gguf.hiddenDim; self.nLayers = gguf.nLayers
        self.nHeads = gguf.nHeads; self.nKvHeads = gguf.nKvHeads; self.headDim = gguf.headDim
        self.qDim = gguf.nHeads * gguf.headDim; self.kvDim = gguf.nKvHeads * gguf.headDim
        self.vocabSize = gguf.tokens.count; self.maxSeqLen = maxSeqLen
        self.rmsEpsBits = gguf.rmsEps.bitPattern
        self.hasQKVBias = gguf.hasQKVBias
        self.ropeFlags = (gguf.hasQKNorm ? 1 : 0) | (gguf.isInterleavedRope ? 2 : 0) | (gguf.hasQKVBias ? 4 : 0)
        self.kvQ8 = kvQ8; self.kvQ8ScOffBytes = UInt64(kvQ8ScOffBytes)
    }

    @inline(__always)
    func encodePendingCompact(_ enc: MTLComputeCommandEncoder) {
        guard let pc = pendingCompact else { return }
        pendingCompact = nil
        enc.setComputePipelineState(pCompactKV)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        var ca = CompactKVSwift(
            kv_sc_base_bytes: kvQ8ScOffBytes,
            map_off_f: UInt32(ewOffCompactMap / 4),
            start_pos: UInt32(pc.startPos),
            move_count: UInt32(pc.moveCount),
            max_seq_len: UInt32(maxSeqLen),
            kv_dim: UInt32(kvDim),
            pad0: 0
        )
        enc.setBytes(&ca, length: MemoryLayout<CompactKVSwift>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: nKvHeads, height: nLayers, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func runChunk(tokBufOffset: Int, startPos: Int, batch: Int, wantLogits: Bool, allLogits: Bool = false, mmaTile: Int = 0, validBatch: Int = 0, waitSync: Bool = true, saveEagleTaps: Bool = false) {
        let isMMA    = (mmaTile > 0)
        let effValid = (validBatch > 0) ? validBatch : batch
        let fX       = (isMMA ? (offPfActBase + pfOffX)  : (offActBase + actOffX)) / 4
        let fXB      = (isMMA ? (offPfActBase + pfOffXB) : (offActBase + actOffXB)) / 4
        let fHB      = (isMMA ? (offPfActBase + pfOffHB) : (offActBase + actOffHB)) / 4
        let fQ       = (isMMA ? (offPfActBase + pfOffQ)  : (offActBase + actOffQ)) / 4
        let hKTmp    = (offPfActBase + pfOffKTmp) / 2
        let hVTmp    = (offPfActBase + pfOffVTmp) / 2
        let fLogits  = (offActBase + actOffLogits) / 4
        let fCos     = offRopeCos / 4
        let fSin     = offRopeSin / 4

        var cmd = queue.makeCommandBuffer()!
        var enc = cmd.makeComputeCommandEncoder()!
        encodePendingCompact(enc)

        enc.setComputePipelineState(pEmbed)
        enc.setBuffer(ramBuf, offset: fX * 4, index: 0)
        enc.setBuffer(globalBuf, offset: embQSOff, index: 1)
        enc.setBuffer(globalBuf, offset: embSCOff, index: 2)
        enc.setBuffer(ramBuf, offset: tokBufOffset, index: 3)
        var ep = SIMD2<UInt32>(UInt32(dim), UInt32(batch))
        enc.setBytes(&ep, length: 8, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (dim + 255) / 256, height: batch, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        func runNorm(_ dstF: Int, _ srcF: Int, _ normOffBytes: Int, _ rows: Int, outF16: Bool = false) {
            enc.setComputePipelineState(outF16 ? pNormF16 : pNorm)
            enc.setBuffer(ramBuf, offset: dstF * 4, index: 0)
            enc.setBuffer(ramBuf, offset: srcF * 4, index: 1)
            enc.setBuffer(globalBuf, offset: normOffBytes, index: 2)
            var np = SIMD2<UInt32>(UInt32(dim), rmsEpsBits)
            enc.setBytes(&np, length: 8, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        let invSqrtHead = 1.0 / Float(headDim).squareRoot()
        let qkvRows = qDim + 2 * kvDim
        let t0 = Int(eagleHdr?.tapLayer0 ?? 1)
        let t1 = Int(eagleHdr?.tapLayer1 ?? 17)
        let t2 = Int(eagleHdr?.tapLayer2 ?? 32)

        let canSplitAMX = useAMX && mmaTile == 64 && batch >= 128 && (dim % 128 == 0) && (qDim % 128 == 0) && (kvDim % 64 == 0) && (hiddenDim % 128 == 0) && (qDim >= dim)
        let amxMGpu = ((batch / 2) / 64) * 64
        let amxMAmx = batch - amxMGpu

        if canSplitAMX {
            // Flush Embed so fX ([batch, dim] FP32) is visible to CPU AMX for layer 0 attnNorm+QKV
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            cmd = queue.makeCommandBuffer()!
            enc = cmd.makeComputeCommandEncoder()!
        }

        for l in 0..<nLayers {
            let lw = layers[l]
            let kvLayerH = UInt64(l) * UInt64(maxSeqLen) * UInt64(kvDim)
            let kvSlotH  = kvLayerH + UInt64(startPos) * UInt64(kvDim)

            if canSplitAMX {
                // Concurrent attnNorm + QKV: Metal GPU on 0..<amxMGpu, Apple AMX on amxMGpu..<batch
                let qkvCmd = queue.makeCommandBuffer()!
                let qkvEnc = qkvCmd.makeComputeCommandEncoder()!

                qkvEnc.setComputePipelineState(pNormF16)
                qkvEnc.setBuffer(ramBuf, offset: fXB * 4, index: 0)
                qkvEnc.setBuffer(ramBuf, offset: fX * 4, index: 1)
                qkvEnc.setBuffer(globalBuf, offset: lw.attnNormOff, index: 2)
                var npQ = SIMD2<UInt32>(UInt32(dim), rmsEpsBits)
                qkvEnc.setBytes(&npQ, length: 8, index: 3)
                qkvEnc.dispatchThreadgroups(MTLSize(width: amxMGpu, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                qkvEnc.setComputePipelineState(pQKV_MMA64)
                qkvEnc.setBuffer(ramBuf, offset: 0, index: 0)
                qkvEnc.setBuffer(layersBuf, offset: 0, index: 1)
                if kvQ8 {
                    qkvEnc.setBuffer(ramBuf, offset: offPfActBase + pfOffKTmp, index: 2)
                    qkvEnc.setBuffer(ramBuf, offset: offPfActBase + pfOffVTmp, index: 3)
                } else {
                    qkvEnc.setBuffer(kBuf, offset: 0, index: 2)
                    qkvEnc.setBuffer(vBuf, offset: 0, index: 3)
                }
                var qkvGpu = FusedQKVSwift(
                    qkv_qs_off: lw.qkvQS, qkv_sc_off: lw.qkvSC, kv_slot_off_h: kvQ8 ? 0 : kvSlotH,
                    xb_off_f: UInt32(fXB), q_off_f: UInt32(fQ),
                    dim: UInt32(dim), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: UInt32(amxMGpu)
                )
                qkvEnc.setBytes(&qkvGpu, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
                qkvEnc.dispatchThreadgroups(MTLSize(width: amxMGpu / 64, height: qkvRows / 64, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                qkvEnc.endEncoding()
                qkvCmd.commit()

                let ramRaw = ramBuf.contents()
                let wRaw   = layersBuf.contents()
                let gRaw   = globalBuf.contents()
                let xAmx   = ramRaw.advanced(by: fX  * 4 + amxMGpu * dim * 4).assumingMemoryBound(to: Float.self)
                let xbAmx  = ramRaw.advanced(by: fXB * 4 + amxMGpu * dim * 2).assumingMemoryBound(to: UInt16.self)
                let qAmx   = ramRaw.advanced(by: fQ  * 4 + amxMGpu * qDim * 4).assumingMemoryBound(to: Float.self)
                let kAmx: UnsafeMutablePointer<UInt16>
                let vAmx: UnsafeMutablePointer<UInt16>
                if kvQ8 {
                    kAmx = ramRaw.advanced(by: offPfActBase + pfOffKTmp + amxMGpu * kvDim * 2).assumingMemoryBound(to: UInt16.self)
                    vAmx = ramRaw.advanced(by: offPfActBase + pfOffVTmp + amxMGpu * kvDim * 2).assumingMemoryBound(to: UInt16.self)
                } else {
                    kAmx = kBuf.contents().advanced(by: (Int(kvSlotH) + amxMGpu * kvDim) * 2).assumingMemoryBound(to: UInt16.self)
                    vAmx = vBuf.contents().advanced(by: (Int(kvSlotH) + amxMGpu * kvDim) * 2).assumingMemoryBound(to: UInt16.self)
                }
                amx_attn_qkv_slice(
                    useQ4 ? 1 : 0, xAmx, xbAmx, qAmx, kAmx, vAmx,
                    gRaw.advanced(by: lw.attnNormOff).assumingMemoryBound(to: Float.self),
                    wRaw.advanced(by: Int(lw.qkvQS)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.qkvSC)).assumingMemoryBound(to: UInt8.self),
                    Int32(amxMAmx), Int32(dim), Int32(qDim), Int32(kvDim),
                    Float(bitPattern: rmsEpsBits), 4
                )
                qkvCmd.waitUntilCompleted()
            } else {
            runNorm(fXB, fX, lw.attnNormOff, batch, outF16: isMMA)

            let qkvPipe = (mmaTile == 64) ? pQKV_MMA64 : (mmaTile == 32 ? pQKV_MMA : (mmaTile == 16 ? pQKV_MMA16 : (mmaTile == 8 ? pQKV_MMA8 : pQKV)))
            enc.setComputePipelineState(qkvPipe)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            if kvQ8 {
                enc.setBuffer(ramBuf, offset: offPfActBase + pfOffKTmp, index: 2)
                enc.setBuffer(ramBuf, offset: offPfActBase + pfOffVTmp, index: 3)
            } else {
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
            }
            var qkvA = FusedQKVSwift(
                qkv_qs_off: lw.qkvQS, qkv_sc_off: lw.qkvSC, kv_slot_off_h: kvQ8 ? 0 : kvSlotH,
                xb_off_f: UInt32(fXB), q_off_f: UInt32(fQ),
                dim: UInt32(dim), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: UInt32(batch)
            )
            enc.setBytes(&qkvA, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
            if mmaTile == 64 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 64, height: qkvRows / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 16 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 16, height: qkvRows / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 8 {
                enc.dispatchThreadgroups(MTLSize(width: qkvRows / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else if mmaTile > 0 {
                enc.dispatchThreadgroups(MTLSize(width: qkvRows / mmaTile, height: batch / mmaTile, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: (qkvRows + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            }

            if kvQ8, let pQKR8 = pQKRopeQ8 {
                enc.setComputePipelineState(pQKR8)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(globalBuf, offset: 0, index: 1)
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
                var qkr8 = QKRopeQ8Swift(
                    kv_slot_off_elem: kvSlotH, kv_sc_base_bytes: kvQ8ScOffBytes,
                    q_off_f: UInt32(fQ), k_tmp_off_h: UInt32(hKTmp), v_tmp_off_h: UInt32(hVTmp),
                    q_norm_off_bytes: UInt32(lw.qNormOff), k_norm_off_bytes: UInt32(lw.kNormOff),
                    q_bias_off_bytes: UInt32(lw.qBiasOff), k_bias_off_bytes: UInt32(lw.kBiasOff), v_bias_off_bytes: UInt32(lw.vBiasOff),
                    cos_off_f: UInt32(fCos), sin_off_f: UInt32(fSin), start_pos: UInt32(startPos),
                    n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), eps_bits: rmsEpsBits, pos_off_f: 0,
                    flags: ropeFlags
                )
                enc.setBytes(&qkr8, length: MemoryLayout<QKRopeQ8Swift>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: nHeads + 2 * nKvHeads, height: effValid, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pQKRope)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(globalBuf, offset: 0, index: 1)
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
                var qkrA = QKRopeSwift(
                    k_slot_off_h: kvSlotH, q_off_f: UInt32(fQ),
                    q_norm_off_bytes: UInt32(lw.qNormOff), k_norm_off_bytes: UInt32(lw.kNormOff),
                    q_bias_off_bytes: UInt32(lw.qBiasOff), k_bias_off_bytes: UInt32(lw.kBiasOff), v_bias_off_bytes: UInt32(lw.vBiasOff),
                    cos_off_f: UInt32(fCos), sin_off_f: UInt32(fSin), start_pos: UInt32(startPos),
                    n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), eps_bits: rmsEpsBits, pos_off_f: 0,
                    flags: ropeFlags
                )
                enc.setBytes(&qkrA, length: MemoryLayout<QKRopeSwift>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: hasQKVBias ? (nHeads + 2 * nKvHeads) : (nHeads + nKvHeads), height: effValid, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }

            let kvMul = nHeads / nKvHeads
            let attnGridX = nKvHeads * ((kvMul + 3) / 4)
            var atA = AttnSwift(
                kv_layer_off_h: kvLayerH, kv_sc_base_bytes: kvQ8ScOffBytes,
                q_off_f: UInt32(fQ), out_off_f: UInt32(fXB),
                start_pos: UInt32(startPos), batch: UInt32(effValid),
                n_heads: UInt32(nHeads), kv_mul: UInt32(kvMul),
                kv_dim: UInt32(kvDim), scale: invSqrtHead,
                out_is_f16: isMMA ? 1 : 0, tree_mask_off_f: 0
            )
            if isMMA && effValid >= 4 && (startPos + effValid) >= 128 {
                enc.setComputePipelineState(pAttn_MMA)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(kBuf, offset: 0, index: 1)
                enc.setBuffer(vBuf, offset: 0, index: 2)
                enc.setBytes(&atA, length: MemoryLayout<AttnSwift>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: attnGridX, height: (effValid + 3) / 4, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pAttn)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(kBuf, offset: 0, index: 1)
                enc.setBuffer(vBuf, offset: 0, index: 2)
                enc.setBytes(&atA, length: MemoryLayout<AttnSwift>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: attnGridX, height: effValid, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            let resPipe = (mmaTile == 64) ? pGemmRes_MMA64 : (mmaTile == 32 ? pGemmRes_MMA : (mmaTile == 16 ? pGemmRes_MMA16 : (mmaTile == 8 ? pGemmRes_MMA8 : pGemvRes)))

            if canSplitAMX {
                // Flush Attention so fXB ([batch, qDim] FP16) is visible to CPU AMX
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()

                let mGpu = amxMGpu
                let mAmx = amxMAmx

                // 1. Dispatch Metal GPU on tokens 0 ..< mGpu: Wo -> ffnNorm -> GateUp -> Down
                let postCmd = queue.makeCommandBuffer()!
                let postEnc = postCmd.makeComputeCommandEncoder()!

                postEnc.setComputePipelineState(pGemmRes_MMA64)
                postEnc.setBuffer(ramBuf, offset: 0, index: 0)
                postEnc.setBuffer(layersBuf, offset: 0, index: 1)
                var woGpu = GemvAddSwift(
                    qs_off: lw.woQS, sc_off: lw.woSC,
                    in_off_f: UInt32(fXB), out_off_f: UInt32(fX),
                    n_cols: UInt32(qDim), d_rows: UInt32(dim),
                    batch: UInt32(mGpu), overwrite: 0
                )
                postEnc.setBytes(&woGpu, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
                postEnc.dispatchThreadgroups(MTLSize(width: mGpu / 64, height: dim / 64, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                postEnc.setComputePipelineState(pNormF16)
                postEnc.setBuffer(ramBuf, offset: fXB * 4, index: 0)
                postEnc.setBuffer(ramBuf, offset: fX * 4, index: 1)
                postEnc.setBuffer(globalBuf, offset: lw.ffnNormOff, index: 2)
                var npGpu = SIMD2<UInt32>(UInt32(dim), rmsEpsBits)
                postEnc.setBytes(&npGpu, length: 8, index: 3)
                postEnc.dispatchThreadgroups(MTLSize(width: mGpu, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

                postEnc.setComputePipelineState(pGateUp_MMA64)
                postEnc.setBuffer(ramBuf, offset: 0, index: 0)
                postEnc.setBuffer(layersBuf, offset: 0, index: 1)
                var guGpu = GateUpSwift(
                    gu_qs_off: lw.guQS, gu_sc_off: lw.guSC,
                    xb_off_f: UInt32(fXB), hb_off_f: UInt32(fHB),
                    dim: UInt32(dim), hidden_dim: UInt32(hiddenDim),
                    batch: UInt32(mGpu), pad0: 0
                )
                postEnc.setBytes(&guGpu, length: MemoryLayout<GateUpSwift>.stride, index: 2)
                postEnc.dispatchThreadgroups(MTLSize(width: mGpu / 64, height: (hiddenDim * 2) / 64, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                postEnc.setComputePipelineState(pGemmRes_MMA64)
                postEnc.setBuffer(ramBuf, offset: 0, index: 0)
                postEnc.setBuffer(layersBuf, offset: 0, index: 1)
                var wdGpu = GemvAddSwift(
                    qs_off: lw.wdQS, sc_off: lw.wdSC,
                    in_off_f: UInt32(fHB), out_off_f: UInt32(fX),
                    n_cols: UInt32(hiddenDim), d_rows: UInt32(dim),
                    batch: UInt32(mGpu), overwrite: 0
                )
                postEnc.setBytes(&wdGpu, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
                postEnc.dispatchThreadgroups(MTLSize(width: mGpu / 64, height: dim / 64, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                postEnc.endEncoding()
                postCmd.commit()

                // 2. Simultaneously run Apple AMX on tokens mGpu ..< batch: Wo -> ffnNorm -> GateUp+SiLU -> Down
                //    AMX uses fXB[mGpu * qDim ..< batch * qDim] (disjoint from Metal's [0 ..< mGpu * qDim])!
                let ramRaw = ramBuf.contents()
                let wRaw   = layersBuf.contents()
                let gRaw   = globalBuf.contents()
                let attnOutAmx = ramRaw.advanced(by: fXB * 4 + mGpu * qDim * 2).assumingMemoryBound(to: UInt16.self)
                let hbAmx      = ramRaw.advanced(by: fHB * 4 + mGpu * hiddenDim * 2).assumingMemoryBound(to: UInt16.self)
                let xAmx       = ramRaw.advanced(by: fX  * 4 + mGpu * dim * 4).assumingMemoryBound(to: Float.self)
                let ffnNormW   = gRaw.advanced(by: lw.ffnNormOff).assumingMemoryBound(to: Float.self)

                amx_wo_ffn_slice(
                    useQ4 ? 1 : 0,
                    attnOutAmx, attnOutAmx, hbAmx, xAmx, ffnNormW,
                    wRaw.advanced(by: Int(lw.woQS)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.woSC)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.guQS)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.guSC)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.wdQS)).assumingMemoryBound(to: UInt8.self),
                    wRaw.advanced(by: Int(lw.wdSC)).assumingMemoryBound(to: UInt8.self),
                    Int32(mAmx), Int32(dim), Int32(qDim), Int32(hiddenDim),
                    Float(bitPattern: rmsEpsBits), 4
                )

                postCmd.waitUntilCompleted()

                // Open fresh command buffer for saveEagleTaps + next layer
                cmd = queue.makeCommandBuffer()!
                enc = cmd.makeComputeCommandEncoder()!
            } else {
            enc.setComputePipelineState(resPipe)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var woA = GemvAddSwift(
                qs_off: lw.woQS, sc_off: lw.woSC,
                in_off_f: UInt32(fXB), out_off_f: UInt32(fX),
                n_cols: UInt32(qDim), d_rows: UInt32(dim),
                batch: UInt32(batch), overwrite: 0
            )
            enc.setBytes(&woA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            if mmaTile == 64 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 64, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 16 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 16, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 8 {
                enc.dispatchThreadgroups(MTLSize(width: dim / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else if mmaTile > 0 {
                enc.dispatchThreadgroups(MTLSize(width: dim / mmaTile, height: batch / mmaTile, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }

            runNorm(fXB, fX, lw.ffnNormOff, batch, outF16: isMMA)

            let guPipe = (mmaTile == 64) ? pGateUp_MMA64 : (mmaTile == 32 ? pGateUp_MMA : (mmaTile == 16 ? pGateUp_MMA16 : (mmaTile == 8 ? pGateUp_MMA8 : pGateUp)))
            enc.setComputePipelineState(guPipe)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var guA = GateUpSwift(
                gu_qs_off: lw.guQS, gu_sc_off: lw.guSC,
                xb_off_f: UInt32(fXB), hb_off_f: UInt32(fHB),
                dim: UInt32(dim), hidden_dim: UInt32(hiddenDim),
                batch: UInt32(batch), pad0: 0
            )
            enc.setBytes(&guA, length: MemoryLayout<GateUpSwift>.stride, index: 2)
            if mmaTile == 64 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 64, height: (hiddenDim * 2) / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 16 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 16, height: (hiddenDim * 2) / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 8 {
                enc.dispatchThreadgroups(MTLSize(width: (hiddenDim * 2) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else if mmaTile > 0 {
                enc.dispatchThreadgroups(MTLSize(width: (hiddenDim * 2) / mmaTile, height: batch / mmaTile, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                let pairTiles = ((hiddenDim / 2) + 1) / 2
                enc.dispatchThreadgroups(MTLSize(width: pairTiles, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }

            enc.setComputePipelineState(resPipe)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var wdA = GemvAddSwift(
                qs_off: lw.wdQS, sc_off: lw.wdSC,
                in_off_f: UInt32(fHB), out_off_f: UInt32(fX),
                n_cols: UInt32(hiddenDim), d_rows: UInt32(dim),
                batch: UInt32(batch), overwrite: 0
            )
            enc.setBytes(&wdA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            if mmaTile == 64 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 64, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 16 {
                enc.dispatchThreadgroups(MTLSize(width: batch / 16, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if mmaTile == 8 {
                enc.dispatchThreadgroups(MTLSize(width: dim / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else if mmaTile > 0 {
                enc.dispatchThreadgroups(MTLSize(width: dim / mmaTile, height: batch / mmaTile, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            }

            if saveEagleTaps && (l == t0 || l == t1 || l == t2) {
                let slot: UInt32 = (l == t0) ? 0 : ((l == t1) ? 1 : 2)
                enc.setComputePipelineState(pSaveTap)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                var stA = SaveTapSwift(
                    src_off_f: UInt32(fX), dst_tap_off_h: UInt32(offEagleTap / 2),
                    dim: UInt32(dim), tap_slot: slot, batch: UInt32(effValid)
                )
                enc.setBytes(&stA, length: MemoryLayout<SaveTapSwift>.stride, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: (dim / 4 + 63) / 64, height: effValid, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }

        if wantLogits {
            let clsBatch = allLogits ? effValid : 1
            let xStartF  = allLogits ? fX : (fX + (effValid - 1) * dim)
            runNorm(fXB, xStartF, outNormOff, clsBatch)

            enc.setComputePipelineState(pCls)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(globalBuf, offset: 0, index: 1)
            var cA = ClsSwift(
                cls_qs_off: UInt64(clsQSOff), cls_sc_off: UInt64(clsSCOff),
                xb_off_f: UInt32(fXB), logits_off_f: UInt32(fLogits),
                dim: UInt32(dim), vocab_size: UInt32(vocabSize),
                batch: UInt32(clsBatch), pad0: 0
            )
            enc.setBytes(&cA, length: MemoryLayout<ClsSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (vocabSize + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        enc.endEncoding()
        cmd.commit()
        if waitSync { cmd.waitUntilCompleted() }
        self.lastXByteOffset = (fX + (effValid - 1) * dim) * 4
    }

    func runEmbed(tokBufOffset: Int, count: Int) -> [Float] {
        guard count > 0 else { return [] }
        runForward(tokBufOffset: tokBufOffset, startPos: 0, totalCount: count, wantLogits: false, populateEagle: false)
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        let dstBytes = offActBase + actOffXB
        enc.setComputePipelineState(pNorm)
        enc.setBuffer(ramBuf, offset: dstBytes, index: 0)
        enc.setBuffer(ramBuf, offset: lastXByteOffset, index: 1)
        enc.setBuffer(globalBuf, offset: outNormOff, index: 2)
        var np = SIMD2<UInt32>(UInt32(dim), rmsEpsBits)
        enc.setBytes(&np, length: 8, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let ptr = ramBuf.contents().advanced(by: dstBytes).assumingMemoryBound(to: Float.self)
        var out = [Float](repeating: 0, count: dim)
        var sumSq: Float = 0.0
        for i in 0..<dim {
            let v = ptr[i]
            out[i] = v
            sumSq += v * v
        }
        let invNorm: Float = (sumSq > 0.0) ? (1.0 / sumSq.squareRoot()) : 0.0
        for i in 0..<dim { out[i] *= invNorm }
        return out
    }

    func runEaglePrefillKV(tapCount: Int, nextTokBufOffset: Int, eagleStartPos: Int, waitSync: Bool) {
        guard let eh = eagleHdr, let eBuf = eagleBuf, let ekBuf = eagleKBuf, let evBuf = eagleVBuf, tapCount > 0 else { return }
        syncPendingEaglePrefill()
        let padded16 = ((tapCount + 15) / 16) * 16
        if padded16 > tapCount {
            let zeroOff = offEagleTap + tapCount * dim * 3 * 2
            memset(ramBuf.contents().advanced(by: zeroOff), 0, (padded16 - tapCount) * dim * 3 * 2)
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!

        // 1. fc: [padded16, 7680] FP16 -> [padded16, 2560] FP32 in ewOffHIn
        enc.setComputePipelineState(pEagleGemmRes_MMA16)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var fcA = GemvAddSwift(
            qs_off: eh.fcQSOff, sc_off: eh.fcSCOff,
            in_off_f: UInt32(offEagleTap / 4), out_off_f: UInt32(ewOffHIn / 4),
            n_cols: UInt32(dim * 3), d_rows: UInt32(dim),
            batch: UInt32(padded16), overwrite: 1
        )
        enc.setBytes(&fcA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: padded16 / 16, height: dim / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // 2. Fused embed(next_tok) + in_norm + hid_norm -> FP16 ewOffCat [padded16, 5120]
        enc.setComputePipelineState(pEaglePrepF16)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(globalBuf, offset: 0, index: 1)
        enc.setBuffer(eBuf, offset: 0, index: 2)
        var pcA = EaglePrepCatSwift(
            emb_qs_off: UInt64(embQSOff), emb_sc_off: UInt64(embSCOff),
            in_norm_off: eh.inNormOff, hid_norm_off: eh.hidNormOff,
            tok_off_f: UInt32(nextTokBufOffset / 4), h_in_off_f: UInt32(ewOffHIn / 4),
            cat_out_off_f: UInt32(ewOffCat / 4), dim: UInt32(dim),
            eps_bits: eh.rmsEps.bitPattern, valid_batch: UInt32(tapCount)
        )
        enc.setBytes(&pcA, length: MemoryLayout<EaglePrepCatSwift>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: padded16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 3. QKV_MMA16 -> writes eagleKBuf / eagleVBuf at eagleStartPos ..< eagleStartPos + tapCount!
        let qkvRows = qDim + 2 * kvDim
        enc.setComputePipelineState(pEagleQKV_MMA16)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        enc.setBuffer(ekBuf, offset: 0, index: 2)
        enc.setBuffer(evBuf, offset: 0, index: 3)
        var qkvA = FusedQKVSwift(
            qkv_qs_off: eh.qkvQSOff, qkv_sc_off: eh.qkvSCOff,
            kv_slot_off_h: UInt64(eagleStartPos) * UInt64(kvDim),
            xb_off_f: UInt32(ewOffCat / 4), q_off_f: UInt32(ewOffQ / 4),
            dim: UInt32(dim * 2), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: UInt32(padded16)
        )
        enc.setBytes(&qkvA, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: padded16 / 16, height: qkvRows / 64, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // 4. Apply EAGLE RoPE (base=1e6) to K heads (h_idx = nHeads ..< nHeads + nKvHeads)
        enc.setComputePipelineState(pEagleRope)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(ekBuf, offset: 0, index: 1)
        var rpA = EagleRopeSwift(
            k_slot_off_h: UInt64(eagleStartPos) * UInt64(kvDim),
            q_off_f: UInt32(ewOffQ / 4),
            cos_off_f: UInt32(offEagleCos / 4), sin_off_f: UInt32(offEagleSin / 4),
            start_pos: UInt32(eagleStartPos), pos_stride: 1,
            n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), pad0: 0
        )
        enc.setBytes(&rpA, length: MemoryLayout<EagleRopeSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: nHeads + nKvHeads, height: tapCount, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        if waitSync {
            cmd.waitUntilCompleted()
            pendingEaglePrefillCmd = nil
        } else {
            pendingEaglePrefillCmd = cmd
        }
    }

    func runForward(tokBufOffset: Int, startPos: Int, totalCount: Int, wantLogits: Bool, populateEagle: Bool = false) {
        syncPendingEaglePrefill()
        let doEagle = populateEagle && (eagleHdr != nil)
        if totalCount > 4 {
            // Zero-pad up to 64 slots past totalCount in ramBuf so padded MMA embed reads token 0 safely
            let padByteOff = tokBufOffset + totalCount * 4
            if padByteOff + 64 * 4 <= ramBuf.length {
                let padPtr = ramBuf.contents().advanced(by: padByteOff).assumingMemoryBound(to: UInt32.self)
                for z in 0..<64 { padPtr[z] = 0 }
            }
        }

        let tapStrideBytes = dim * 3 * 2
        var done = 0
        while done < totalCount {
            let rem = totalCount - done
            let curStart = startPos + done
            let maxAligned64 = ((maxSeqLen - curStart) / 64) * 64
            let cap64 = min(pfMaxBatch, maxAligned64)
            let valid: Int
            let isLast: Bool
            if rem > 32 && cap64 >= 64 {
                let targetRem = min(rem, cap64)
                let full64 = (targetRem / 64) * 64
                let tail64 = targetRem - full64
                valid = (tail64 > 32 || full64 == 0) ? targetRem : full64
                let paddedBatch = ((valid + 63) / 64) * 64
                isLast = (done + valid) == totalCount
                runChunk(tokBufOffset: tokBufOffset + done * 4, startPos: curStart,
                         batch: paddedBatch, wantLogits: isLast && wantLogits, allLogits: false,
                         mmaTile: 64, validBatch: valid, waitSync: isLast || doEagle, saveEagleTaps: doEagle)
            } else if rem > 16 && (curStart + 32) <= maxSeqLen {
                valid = rem
                isLast = true
                runChunk(tokBufOffset: tokBufOffset + done * 4, startPos: curStart,
                         batch: 32, wantLogits: isLast && wantLogits, allLogits: false,
                         mmaTile: 32, validBatch: valid, waitSync: true, saveEagleTaps: doEagle)
            } else if rem > 8 && (curStart + 16) <= maxSeqLen {
                valid = rem
                isLast = true
                runChunk(tokBufOffset: tokBufOffset + done * 4, startPos: curStart,
                         batch: 16, wantLogits: isLast && wantLogits, allLogits: false,
                         mmaTile: 16, validBatch: valid, waitSync: true, saveEagleTaps: doEagle)
            } else if rem > 4 && (curStart + 8) <= maxSeqLen {
                valid = rem
                isLast = true
                runChunk(tokBufOffset: tokBufOffset + done * 4, startPos: curStart,
                         batch: 8, wantLogits: isLast && wantLogits, allLogits: false,
                         mmaTile: 8, validBatch: valid, waitSync: true, saveEagleTaps: doEagle)
            } else {
                valid = min(4, rem)
                isLast = (done + valid) == totalCount
                runChunk(tokBufOffset: tokBufOffset + done * 4, startPos: curStart,
                         batch: valid, wantLogits: isLast && wantLogits, allLogits: false,
                         mmaTile: 0, validBatch: valid, waitSync: isLast || doEagle, saveEagleTaps: doEagle)
            }

            if doEagle {
                if isLast {
                    // Save the final prompt token's tap BEFORE runEaglePrefillKV zeroes padding!
                    let lastTapSrc = ramBuf.contents().advanced(by: offEagleTap + (valid - 1) * tapStrideBytes)
                    let pendTapDst = ramBuf.contents().advanced(by: offEaglePendingTap)
                    memcpy(pendTapDst, lastTapSrc, tapStrideBytes)
                    eaglePendingCount = 1
                    eagleKVValidLen = startPos + totalCount - 1
                }
                let eCount = isLast ? (valid - 1) : valid
                if eCount > 0 {
                    runEaglePrefillKV(tapCount: eCount,
                                      nextTokBufOffset: tokBufOffset + (done + 1) * 4,
                                      eagleStartPos: curStart,
                                      waitSync: false)
                }
            }
            done += valid
        }
    }

    func runEagleTreeCycle(curTok: UInt32, startPos: Int, ngramDraft: [UInt32], eagleSteps: Int, treeSize: Int = 8, frontierWidth: Int = 2)
        -> (firstTok: UInt32, queueToks: [UInt32], committedToks: [UInt32])
    {
        let eh    = eagleHdr!
        let eBuf  = eagleBuf!
        let ekBuf = eagleKBuf!
        let evBuf = eagleVBuf!
        let raw   = ramBuf.contents()
        let fw    = max(1, min(4, frontierWidth))
        let fwU32 = UInt32(fw)
        let stepKeep = min(12, fw * 8)

        let bE0 = max(1, eaglePendingCount)
        let pendTokPtr = raw.advanced(by: ewOffPendingToks).assumingMemoryBound(to: UInt32.self)
        pendTokPtr[bE0 - 1] = curTok

        let ngLen = min(4, ngramDraft.count)
        if ngLen > 0 {
            let ngPtr = raw.advanced(by: ewOffNgramToks).assumingMemoryBound(to: UInt32.self)
            for i in 0..<ngLen { ngPtr[i] = ngramDraft[i] }
        }

        let eagleStartPos = startPos - bE0
        let rootEaglePos  = startPos - 1
        let invSqrtHead   = 1.0 / Float(headDim).squareRoot()
        let qkvRows       = qDim + 2 * kvDim
        let eEpsBits      = eh.rmsEps.bitPattern
        let draftVocab    = Int(eh.draftVocab)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        encodePendingCompact(enc)

        func runEagleNorm(_ dstF: Int, _ srcF: Int, _ normOffBytes: UInt64, _ rows: Int) {
            enc.setComputePipelineState(pNorm)
            enc.setBuffer(ramBuf, offset: dstF * 4, index: 0)
            enc.setBuffer(ramBuf, offset: srcF * 4, index: 1)
            enc.setBuffer(eBuf, offset: Int(normOffBytes), index: 2)
            var np = SIMD2<UInt32>(UInt32(dim), eEpsBits)
            enc.setBytes(&np, length: 8, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        // --------------------------------------------------------------------
        // Stage 1A: EAGLE-3 Catch-Up + Depth-0 Root Expansion
        // --------------------------------------------------------------------
        var cOff = 0
        var lastChunkQRow = 0
        while cOff < bE0 {
            let cLen = min(4, bE0 - cOff)
            lastChunkQRow = cLen - 1
            let inTapOffH = (offEaglePendingTap / 2) + cOff * (dim * 3)
            let hInOffF   = (ewOffHIn / 4) + cOff * dim
            let tokOffF   = (ewOffPendingToks / 4) + cOff
            let ePos      = eagleStartPos + cOff

            enc.setComputePipelineState(pFcWSQ4)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var fcA = GemvAddSwift(
                qs_off: eh.fcQSOff, sc_off: eh.fcSCOff,
                in_off_f: UInt32(inTapOffH), out_off_f: UInt32(hInOffF),
                n_cols: UInt32(dim * 3), d_rows: UInt32(dim),
                batch: UInt32(cLen), overwrite: 1
            )
            enc.setBytes(&fcA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pEaglePrepF32)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(globalBuf, offset: 0, index: 1)
            enc.setBuffer(eBuf, offset: 0, index: 2)
            var pcA = EaglePrepCatSwift(
                emb_qs_off: UInt64(embQSOff), emb_sc_off: UInt64(embSCOff),
                in_norm_off: eh.inNormOff, hid_norm_off: eh.hidNormOff,
                tok_off_f: UInt32(tokOffF), h_in_off_f: UInt32(hInOffF),
                cat_out_off_f: UInt32(ewOffCat / 4), dim: UInt32(dim),
                eps_bits: eEpsBits, valid_batch: UInt32(cLen)
            )
            enc.setBytes(&pcA, length: MemoryLayout<EaglePrepCatSwift>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: cLen, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleQKV_WS)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            enc.setBuffer(ekBuf, offset: 0, index: 2)
            enc.setBuffer(evBuf, offset: 0, index: 3)
            var qkvA = FusedQKVSwift(
                qkv_qs_off: eh.qkvQSOff, qkv_sc_off: eh.qkvSCOff,
                kv_slot_off_h: UInt64(ePos) * UInt64(kvDim),
                xb_off_f: UInt32(ewOffCat / 4), q_off_f: UInt32(ewOffQ / 4),
                dim: UInt32(dim * 2), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: UInt32(cLen)
            )
            enc.setBytes(&qkvA, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qkvRows + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleRope)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(ekBuf, offset: 0, index: 1)
            var rpA = EagleRopeSwift(
                k_slot_off_h: UInt64(ePos) * UInt64(kvDim),
                q_off_f: UInt32(ewOffQ / 4),
                cos_off_f: UInt32(offEagleCos / 4), sin_off_f: UInt32(offEagleSin / 4),
                start_pos: UInt32(ePos), pos_stride: 1,
                n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), pad0: 0
            )
            enc.setBytes(&rpA, length: MemoryLayout<EagleRopeSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: nHeads + nKvHeads, height: cLen, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            cOff += cLen
        }

        // Only the single root row (bE0 - 1, at rootEaglePos) needs Attn + Wo + FFN + lm_head!
        let fRootQ = (ewOffQ / 4) + lastChunkQRow * qDim
        let fRootH = (ewOffHIn / 4) + (bE0 - 1) * dim
        let fEXB   = ewOffXB / 4
        let fEHB   = ewOffHB / 4
        let fELog  = ewOffLogits / 4

        enc.setComputePipelineState(pEagleAttn)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(ekBuf, offset: 0, index: 1)
        enc.setBuffer(evBuf, offset: 0, index: 2)
        var ea0 = EagleAttnSwift(
            q_off_f: UInt32(fRootQ), out_off_f: UInt32(fEXB),
            start_pos: UInt32(rootEaglePos), batch: 1,
            n_heads: UInt32(nHeads), kv_mul: UInt32(nHeads / nKvHeads),
            kv_dim: UInt32(kvDim), scale: invSqrtHead,
            out_is_f16: 0, is_frontier: 0, confirmed_last_pos: UInt32(rootEaglePos),
            num_temp_slots: 0, anc_mask_off_f: 0
        )
        enc.setBytes(&ea0, length: MemoryLayout<EagleAttnSwift>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: nKvHeads, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(pEagleGemvRes_WS)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var ewo0 = GemvAddSwift(
            qs_off: eh.woQSOff, sc_off: eh.woSCOff,
            in_off_f: UInt32(fEXB), out_off_f: UInt32(fRootH),
            n_cols: UInt32(qDim), d_rows: UInt32(dim), batch: 1, overwrite: 0
        )
        enc.setBytes(&ewo0, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        runEagleNorm(fEXB, fRootH, eh.postNormOff, 1)

        enc.setComputePipelineState(pEagleGateUp_WS)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var egu0 = GateUpSwift(
            gu_qs_off: eh.guQSOff, gu_sc_off: eh.guSCOff,
            xb_off_f: UInt32(fEXB), hb_off_f: UInt32(fEHB),
            dim: UInt32(dim), hidden_dim: UInt32(eh.hiddenDim), batch: 1, pad0: 0
        )
        enc.setBytes(&egu0, length: MemoryLayout<GateUpSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: ((Int(eh.hiddenDim) / 2) + 1) / 2, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(pEagleGemvRes_WS)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var ewd0 = GemvAddSwift(
            qs_off: eh.wdQSOff, sc_off: eh.wdSCOff,
            in_off_f: UInt32(fEHB), out_off_f: UInt32(fRootH),
            n_cols: UInt32(eh.hiddenDim), d_rows: UInt32(dim), batch: 1, overwrite: 0
        )
        enc.setBytes(&ewd0, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        runEagleNorm(fEXB, fRootH, eh.outNormOff, 1)

        enc.setComputePipelineState(pEagleCls)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var ec0 = ClsSwift(
            cls_qs_off: eh.clsQSOff, cls_sc_off: eh.clsSCOff,
            xb_off_f: UInt32(fEXB), logits_off_f: UInt32(fELog),
            dim: UInt32(dim), vocab_size: UInt32(draftVocab), batch: 1, pad0: 0
        )
        enc.setBytes(&ec0, length: MemoryLayout<ClsSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (draftVocab + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.setComputePipelineState(pEagleSelectD0)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(eBuf, offset: 0, index: 1)
        var sel0 = EagleSelectSwift(
            d2t_off_bytes: eh.d2tOff,
            logits_off_f: UInt32(fELog),
            h_src_off_f: UInt32(fRootH),
            h_dst_off_f: UInt32(ewOffHOut / 4),
            pool_off_bytes: UInt32(ewOffCandPool),
            frontier_tok_off_f: UInt32(ewOffFrontierTok / 4),
            frontier_cand_off_f: UInt32(ewOffFrontierCand / 4),
            frontier_mask_off_f: UInt32(ewOffFrontierMask / 4),
            draft_vocab: UInt32(draftVocab), dim: UInt32(dim),
            child_depth: 1, pool_offset: 0, next_kv_slot_base: 0, is_last: 0, frontier_w: fwU32
        )
        enc.setBytes(&sel0, length: MemoryLayout<EagleSelectSwift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // --------------------------------------------------------------------
        // Stage 1B: EAGLE-3 Tree Expansion Depths d = 1 ..< eagleSteps (WS fw)
        // --------------------------------------------------------------------
        for d in 1..<eagleSteps {
            let fCurH  = (d % 2 == 1) ? (ewOffHOut / 4) : (ewOffHIn / 4)
            let fNextH = (d % 2 == 1) ? (ewOffHIn / 4)  : (ewOffHOut / 4)
            let tempSlotPos = rootEaglePos + 1 + (d - 1) * fw
            let ropePos     = rootEaglePos + d

            enc.setComputePipelineState(pEaglePrepF32)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(globalBuf, offset: 0, index: 1)
            enc.setBuffer(eBuf, offset: 0, index: 2)
            var pcD = EaglePrepCatSwift(
                emb_qs_off: UInt64(embQSOff), emb_sc_off: UInt64(embSCOff),
                in_norm_off: eh.inNormOff, hid_norm_off: eh.hidNormOff,
                tok_off_f: UInt32(ewOffFrontierTok / 4), h_in_off_f: UInt32(fCurH),
                cat_out_off_f: UInt32(ewOffCat / 4), dim: UInt32(dim),
                eps_bits: eEpsBits, valid_batch: fwU32
            )
            enc.setBytes(&pcD, length: MemoryLayout<EaglePrepCatSwift>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: fw, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleQKV_WS)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            enc.setBuffer(ekBuf, offset: 0, index: 2)
            enc.setBuffer(evBuf, offset: 0, index: 3)
            var qkvD = FusedQKVSwift(
                qkv_qs_off: eh.qkvQSOff, qkv_sc_off: eh.qkvSCOff,
                kv_slot_off_h: UInt64(tempSlotPos) * UInt64(kvDim),
                xb_off_f: UInt32(ewOffCat / 4), q_off_f: UInt32(ewOffQ / 4),
                dim: UInt32(dim * 2), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: fwU32
            )
            enc.setBytes(&qkvD, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qkvRows + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleRope)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(ekBuf, offset: 0, index: 1)
            var rpD = EagleRopeSwift(
                k_slot_off_h: UInt64(tempSlotPos) * UInt64(kvDim),
                q_off_f: UInt32(ewOffQ / 4),
                cos_off_f: UInt32(offEagleCos / 4), sin_off_f: UInt32(offEagleSin / 4),
                start_pos: UInt32(ropePos), pos_stride: 0,
                n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), pad0: 0
            )
            enc.setBytes(&rpD, length: MemoryLayout<EagleRopeSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: nHeads + nKvHeads, height: fw, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleAttn)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(ekBuf, offset: 0, index: 1)
            enc.setBuffer(evBuf, offset: 0, index: 2)
            var eaD = EagleAttnSwift(
                q_off_f: UInt32(ewOffQ / 4), out_off_f: UInt32(fEXB),
                start_pos: UInt32(ropePos), batch: fwU32,
                n_heads: UInt32(nHeads), kv_mul: UInt32(nHeads / nKvHeads),
                kv_dim: UInt32(kvDim), scale: invSqrtHead,
                out_is_f16: 0, is_frontier: 1, confirmed_last_pos: UInt32(rootEaglePos),
                num_temp_slots: UInt32(d * fw), anc_mask_off_f: UInt32(ewOffFrontierMask / 4)
            )
            enc.setBytes(&eaD, length: MemoryLayout<EagleAttnSwift>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: nKvHeads, height: fw, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleGemvRes_WS)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var ewoD = GemvAddSwift(
                qs_off: eh.woQSOff, sc_off: eh.woSCOff,
                in_off_f: UInt32(fEXB), out_off_f: UInt32(fCurH),
                n_cols: UInt32(qDim), d_rows: UInt32(dim), batch: fwU32, overwrite: 0
            )
            enc.setBytes(&ewoD, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            runEagleNorm(fEXB, fCurH, eh.postNormOff, fw)

            enc.setComputePipelineState(pEagleGateUp_WS)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var eguD = GateUpSwift(
                gu_qs_off: eh.guQSOff, gu_sc_off: eh.guSCOff,
                xb_off_f: UInt32(fEXB), hb_off_f: UInt32(fEHB),
                dim: UInt32(dim), hidden_dim: UInt32(eh.hiddenDim), batch: fwU32, pad0: 0
            )
            enc.setBytes(&eguD, length: MemoryLayout<GateUpSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: ((Int(eh.hiddenDim) / 2) + 1) / 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            enc.setComputePipelineState(pEagleGemvRes_WS)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var ewdD = GemvAddSwift(
                qs_off: eh.wdQSOff, sc_off: eh.wdSCOff,
                in_off_f: UInt32(fEHB), out_off_f: UInt32(fCurH),
                n_cols: UInt32(eh.hiddenDim), d_rows: UInt32(dim), batch: fwU32, overwrite: 0
            )
            enc.setBytes(&ewdD, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (dim + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            runEagleNorm(fEXB, fCurH, eh.outNormOff, fw)

            enc.setComputePipelineState(pEagleCls)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var ecD = ClsSwift(
                cls_qs_off: eh.clsQSOff, cls_sc_off: eh.clsSCOff,
                xb_off_f: UInt32(fEXB), logits_off_f: UInt32(fELog),
                dim: UInt32(dim), vocab_size: UInt32(draftVocab), batch: fwU32, pad0: 0
            )
            enc.setBytes(&ecD, length: MemoryLayout<ClsSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: (draftVocab + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            let isLastD: UInt32 = (d == eagleSteps - 1) ? 1 : 0
            enc.setComputePipelineState(pEagleSelectStep)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(eBuf, offset: 0, index: 1)
            var selD = EagleSelectSwift(
                d2t_off_bytes: eh.d2tOff,
                logits_off_f: UInt32(fELog),
                h_src_off_f: UInt32(fCurH),
                h_dst_off_f: UInt32(fNextH),
                pool_off_bytes: UInt32(ewOffCandPool),
                frontier_tok_off_f: UInt32(ewOffFrontierTok / 4),
                frontier_cand_off_f: UInt32(ewOffFrontierCand / 4),
                frontier_mask_off_f: UInt32(ewOffFrontierMask / 4),
                draft_vocab: UInt32(draftVocab), dim: UInt32(dim),
                child_depth: UInt32(d + 1), pool_offset: UInt32(8 + (d - 1) * stepKeep),
                next_kv_slot_base: UInt32(d * fw), is_last: isLastD, frontier_w: fwU32
            )
            enc.setBytes(&selD, length: MemoryLayout<EagleSelectSwift>.stride, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        // --------------------------------------------------------------------
        // Stage 1C: Assemble 8- or 16-Node Connected Prefix Tree + Hybrid N-Gram
        // --------------------------------------------------------------------
        let M      = (treeSize >= 16) ? 16 : 8
        let useM8  = (M == 8)
        let poolCount = 8 + max(0, eagleSteps - 1) * stepKeep
        enc.setComputePipelineState(pEagleBuildTree16)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        var btA = EagleBuildTreeSwift(
            pool_off_bytes: UInt32(ewOffCandPool),
            ngram_tok_off_f: UInt32(ewOffNgramToks / 4),
            tree_tok_off_f: UInt32(ewOffTreeToks / 4),
            tree_parent_off_f: UInt32(ewOffTreeParent / 4),
            tree_pos_off_f: UInt32(ewOffTreePos / 4),
            tree_mask_off_f: UInt32(ewOffTreeMask / 4),
            root_tok: curTok, target_start_pos: UInt32(startPos),
            pool_count: UInt32(poolCount), ngram_len: UInt32(ngLen),
            tree_size: UInt32(M), pad0: 0
        )
        enc.setBytes(&btA, length: MemoryLayout<EagleBuildTreeSwift>.stride, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        // --------------------------------------------------------------------
        // Stage 2: Target 36-Layer BM=8 (mma8) or BM=16 (mma16) Tree Verifier
        // --------------------------------------------------------------------
        let fX     = (offPfActBase + pfOffX)  / 4
        let fXB    = (offPfActBase + pfOffXB) / 4
        let fHB    = (offPfActBase + pfOffHB) / 4
        let fQ     = (offPfActBase + pfOffQ)  / 4
        let hKTmp  = (offPfActBase + pfOffKTmp) / 2
        let hVTmp  = (offPfActBase + pfOffVTmp) / 2
        let fCos   = offRopeCos / 4
        let fSin   = offRopeSin / 4
        let t0     = Int(eh.tapLayer0)
        let t1     = Int(eh.tapLayer1)
        let t2     = Int(eh.tapLayer2)

        enc.setComputePipelineState(pEmbed)
        enc.setBuffer(ramBuf, offset: fX * 4, index: 0)
        enc.setBuffer(globalBuf, offset: embQSOff, index: 1)
        enc.setBuffer(globalBuf, offset: embSCOff, index: 2)
        enc.setBuffer(ramBuf, offset: ewOffTreeToks, index: 3)
        var ep = SIMD2<UInt32>(UInt32(dim), UInt32(M))
        enc.setBytes(&ep, length: 8, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (dim + 255) / 256, height: M, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        func runTargetNormF16(_ dstF: Int, _ srcF: Int, _ normOffBytes: Int) {
            enc.setComputePipelineState(pNormF16)
            enc.setBuffer(ramBuf, offset: dstF * 4, index: 0)
            enc.setBuffer(ramBuf, offset: srcF * 4, index: 1)
            enc.setBuffer(globalBuf, offset: normOffBytes, index: 2)
            var np = SIMD2<UInt32>(UInt32(dim), rmsEpsBits)
            enc.setBytes(&np, length: 8, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        for l in 0..<nLayers {
            let lw = layers[l]
            let kvLayerH = UInt64(l) * UInt64(maxSeqLen) * UInt64(kvDim)
            let kvSlotH  = kvLayerH + UInt64(startPos) * UInt64(kvDim)

            runTargetNormF16(fXB, fX, lw.attnNormOff)

            enc.setComputePipelineState(useM8 ? pQKV_MMA8 : pQKV_MMA16)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            if kvQ8 {
                enc.setBuffer(ramBuf, offset: offPfActBase + pfOffKTmp, index: 2)
                enc.setBuffer(ramBuf, offset: offPfActBase + pfOffVTmp, index: 3)
            } else {
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
            }
            var qkvA = FusedQKVSwift(
                qkv_qs_off: lw.qkvQS, qkv_sc_off: lw.qkvSC, kv_slot_off_h: kvQ8 ? 0 : kvSlotH,
                xb_off_f: UInt32(fXB), q_off_f: UInt32(fQ),
                dim: UInt32(dim), q_dim: UInt32(qDim), kv_dim: UInt32(kvDim), batch: UInt32(M)
            )
            enc.setBytes(&qkvA, length: MemoryLayout<FusedQKVSwift>.stride, index: 4)
            if useM8 {
                enc.dispatchThreadgroups(MTLSize(width: qkvRows / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: 1, height: qkvRows / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            if kvQ8, let pQKR8 = pQKRopeQ8 {
                enc.setComputePipelineState(pQKR8)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(globalBuf, offset: 0, index: 1)
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
                var qkr8 = QKRopeQ8Swift(
                    kv_slot_off_elem: kvSlotH, kv_sc_base_bytes: kvQ8ScOffBytes,
                    q_off_f: UInt32(fQ), k_tmp_off_h: UInt32(hKTmp), v_tmp_off_h: UInt32(hVTmp),
                    q_norm_off_bytes: UInt32(lw.qNormOff), k_norm_off_bytes: UInt32(lw.kNormOff),
                    q_bias_off_bytes: UInt32(lw.qBiasOff), k_bias_off_bytes: UInt32(lw.kBiasOff), v_bias_off_bytes: UInt32(lw.vBiasOff),
                    cos_off_f: UInt32(fCos), sin_off_f: UInt32(fSin), start_pos: UInt32(startPos),
                    n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), eps_bits: rmsEpsBits,
                    pos_off_f: UInt32(ewOffTreePos / 4),
                    flags: ropeFlags
                )
                enc.setBytes(&qkr8, length: MemoryLayout<QKRopeQ8Swift>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: nHeads + 2 * nKvHeads, height: M, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pQKRope)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                enc.setBuffer(globalBuf, offset: 0, index: 1)
                enc.setBuffer(kBuf, offset: 0, index: 2)
                enc.setBuffer(vBuf, offset: 0, index: 3)
                var qkrA = QKRopeSwift(
                    k_slot_off_h: kvSlotH, q_off_f: UInt32(fQ),
                    q_norm_off_bytes: UInt32(lw.qNormOff), k_norm_off_bytes: UInt32(lw.kNormOff),
                    q_bias_off_bytes: UInt32(lw.qBiasOff), k_bias_off_bytes: UInt32(lw.kBiasOff), v_bias_off_bytes: UInt32(lw.vBiasOff),
                    cos_off_f: UInt32(fCos), sin_off_f: UInt32(fSin), start_pos: UInt32(startPos),
                    n_heads: UInt32(nHeads), n_kv_heads: UInt32(nKvHeads), eps_bits: rmsEpsBits,
                    pos_off_f: UInt32(ewOffTreePos / 4),
                    flags: ropeFlags
                )
                enc.setBytes(&qkrA, length: MemoryLayout<QKRopeSwift>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: hasQKVBias ? (nHeads + 2 * nKvHeads) : (nHeads + nKvHeads), height: M, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }

            let kvMul = nHeads / nKvHeads
            let attnGridX = nKvHeads * ((kvMul + 3) / 4)
            enc.setComputePipelineState(pAttn)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(kBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2)
            var atA = AttnSwift(
                kv_layer_off_h: kvLayerH, kv_sc_base_bytes: kvQ8ScOffBytes,
                q_off_f: UInt32(fQ), out_off_f: UInt32(fXB),
                start_pos: UInt32(startPos), batch: UInt32(M),
                n_heads: UInt32(nHeads), kv_mul: UInt32(kvMul),
                kv_dim: UInt32(kvDim), scale: invSqrtHead,
                out_is_f16: 1, tree_mask_off_f: UInt32(ewOffTreeMask / 4)
            )
            enc.setBytes(&atA, length: MemoryLayout<AttnSwift>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: attnGridX, height: M, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(useM8 ? pGemmRes_MMA8 : pGemmRes_MMA16)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var woA = GemvAddSwift(
                qs_off: lw.woQS, sc_off: lw.woSC,
                in_off_f: UInt32(fXB), out_off_f: UInt32(fX),
                n_cols: UInt32(qDim), d_rows: UInt32(dim),
                batch: UInt32(M), overwrite: 0
            )
            enc.setBytes(&woA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            if useM8 {
                enc.dispatchThreadgroups(MTLSize(width: dim / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: 1, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            runTargetNormF16(fXB, fX, lw.ffnNormOff)

            enc.setComputePipelineState(useM8 ? pGateUp_MMA8 : pGateUp_MMA16)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var guA = GateUpSwift(
                gu_qs_off: lw.guQS, gu_sc_off: lw.guSC,
                xb_off_f: UInt32(fXB), hb_off_f: UInt32(fHB),
                dim: UInt32(dim), hidden_dim: UInt32(hiddenDim),
                batch: UInt32(M), pad0: 0
            )
            enc.setBytes(&guA, length: MemoryLayout<GateUpSwift>.stride, index: 2)
            if useM8 {
                enc.dispatchThreadgroups(MTLSize(width: (hiddenDim * 2) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: 1, height: (hiddenDim * 2) / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            enc.setComputePipelineState(useM8 ? pGemmRes_MMA8 : pGemmRes_MMA16)
            enc.setBuffer(ramBuf, offset: 0, index: 0)
            enc.setBuffer(layersBuf, offset: 0, index: 1)
            var wdA = GemvAddSwift(
                qs_off: lw.wdQS, sc_off: lw.wdSC,
                in_off_f: UInt32(fHB), out_off_f: UInt32(fX),
                n_cols: UInt32(hiddenDim), d_rows: UInt32(dim),
                batch: UInt32(M), overwrite: 0
            )
            enc.setBytes(&wdA, length: MemoryLayout<GemvAddSwift>.stride, index: 2)
            if useM8 {
                enc.dispatchThreadgroups(MTLSize(width: dim / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(MTLSize(width: 1, height: dim / 64, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            if l == t0 || l == t1 || l == t2 {
                let slot: UInt32 = (l == t0) ? 0 : ((l == t1) ? 1 : 2)
                enc.setComputePipelineState(pSaveTap)
                enc.setBuffer(ramBuf, offset: 0, index: 0)
                var stA = SaveTapSwift(
                    src_off_f: UInt32(fX), dst_tap_off_h: UInt32(offEagleTap / 2),
                    dim: UInt32(dim), tap_slot: slot, batch: UInt32(M)
                )
                enc.setBytes(&stA, length: MemoryLayout<SaveTapSwift>.stride, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: (dim / 4 + 63) / 64, height: M, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }

        runTargetNormF16(fXB, fX, outNormOff)

        let nClsTiles = useM8 ? (vocabSize / 32) : (vocabSize / 64)
        enc.setComputePipelineState(useM8 ? pClsMMA8Part : pClsMMA16Part)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        enc.setBuffer(globalBuf, offset: 0, index: 1)
        var cmA = ClsMMA16Swift(
            cls_qs_off: UInt64(clsQSOff), cls_sc_off: UInt64(clsSCOff),
            xb_off_f: UInt32(fXB),
            part_val_off_f: UInt32(ewOffPartVal / 4),
            part_idx_off_f: UInt32(ewOffPartIdx / 4),
            dim: UInt32(dim), vocab_size: UInt32(vocabSize), n_tiles: UInt32(nClsTiles)
        )
        enc.setBytes(&cmA, length: MemoryLayout<ClsMMA16Swift>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: nClsTiles, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pClsReduceArgmax16)
        enc.setBuffer(ramBuf, offset: 0, index: 0)
        var redP = SIMD4<UInt32>(
            UInt32(ewOffPartVal / 4),
            UInt32(ewOffPartIdx / 4),
            UInt32(ewOffVerifiedPreds / 4),
            UInt32(nClsTiles)
        )
        enc.setBytes(&redP, length: 16, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        // --------------------------------------------------------------------
        // Stage 3: Greedy Tree Walk & Deferred Zero-Sync KV Compaction Setup
        // --------------------------------------------------------------------
        let treeToks   = raw.advanced(by: ewOffTreeToks).assumingMemoryBound(to: UInt32.self)
        let treeParent = raw.advanced(by: ewOffTreeParent).assumingMemoryBound(to: Int32.self)
        let verPreds   = raw.advanced(by: ewOffVerifiedPreds).assumingMemoryBound(to: UInt32.self)

        var accNodes: [Int] = [0]
        var curNode = 0
        var bonusTok: UInt32 = verPreds[0]
        while true {
            let want = verPreds[curNode]
            var found = -1
            for c in (curNode + 1)..<M {
                if treeParent[c] == Int32(curNode) && treeToks[c] == want {
                    found = c
                    break
                }
            }
            if found >= 0 {
                accNodes.append(found)
                curNode = found
            } else {
                bonusTok = want
                break
            }
        }

        let accLen = accNodes.count
        if accLen > 1 {
            let cmapPtr = raw.advanced(by: ewOffCompactMap).assumingMemoryBound(to: UInt32.self)
            var needMove = false
            for idx in 1..<accLen {
                let srcN = accNodes[idx]
                cmapPtr[idx - 1] = UInt32(srcN)
                if srcN != idx { needMove = true }
            }
            if needMove {
                pendingCompact = (startPos: startPos, moveCount: accLen - 1)
            }
        }

        let tapStrideBytes = dim * 3 * 2
        for j in 0..<accLen {
            let sPtr = raw.advanced(by: offEagleTap + accNodes[j] * tapStrideBytes)
            let dPtr = raw.advanced(by: offEaglePendingTap + j * tapStrideBytes)
            memcpy(dPtr, sPtr, tapStrideBytes)
            if j > 0 {
                pendTokPtr[j - 1] = treeToks[accNodes[j]]
            }
        }
        eaglePendingCount = accLen
        eagleKVValidLen   = startPos

        var committed: [UInt32] = [curTok]
        if accLen == 1 {
            return (firstTok: bonusTok, queueToks: [], committedToks: committed)
        } else {
            let firstOut = treeToks[accNodes[1]]
            committed.append(firstOut)
            var qToks: [UInt32] = []
            qToks.reserveCapacity(accLen - 1)
            for j in 2..<accLen {
                let t = treeToks[accNodes[j]]
                committed.append(t)
                qToks.append(t)
            }
            qToks.append(bonusTok)
            return (firstTok: firstOut, queueToks: qToks, committedToks: committed)
        }
    }
}

// ----------------------------------------------------------------------------
// Zero-Dependency OpenAI `/v1/chat/completions` Server + `<tool_call>` Streamer
// ----------------------------------------------------------------------------
func jsonStringLiteral(_ s: String) -> String {
    let data = try! JSONSerialization.data(withJSONObject: [s], options: [])
    let str = String(data: data, encoding: .utf8)!
    return String(str.dropFirst().dropLast())
}

func sendAll(_ fd: Int32, _ text: String) -> Bool {
    return text.withCString { ptr in
        let total = text.utf8.count
        var sent = 0
        while sent < total {
            let n = Darwin.send(fd, ptr.advanced(by: sent), total - sent, 0)
            if n <= 0 { return false }
            sent += n
        }
        return true
    }
}

final class ChatTurnSession {
    let clientFD: Int32
    let reqId: String
    let created: Int
    let modelName: String
    let stream: Bool
    let includeUsage: Bool
    let temperature: Float?
    let maxTokens: UInt32
    let messages: [OAIMessage]
    let toolsJSON: [String]
    let embedInputs: [String]

    var promptTokensCount = 0
    var cachedPrefixCount = 0
    var completionTokensCount = 0
    var clientDisconnected = false
    var sentRoleHeader = false
    let startTimeNs = DispatchTime.now().uptimeNanoseconds

    // UTF-8 multi-byte reassembly + <tool_call>...</tool_call> & <think>...</think> parser
    private var utf8Pending: [UInt8] = []
    private var textHold = ""
    private var inToolCall = false
    private var inThink = false
    private var toolBuf = ""
    private(set) var fullTextAccum = ""
    private(set) var fullReasoningAccum = ""
    private(set) var parsedToolCalls: [OAIToolCall] = []

    init(clientFD: Int32, modelName: String, stream: Bool, includeUsage: Bool,
         temperature: Float?, maxTokens: UInt32, messages: [OAIMessage], toolsJSON: [String],
         embedInputs: [String] = [])
    {
        self.clientFD = clientFD
        self.reqId = "chatcmpl-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(16)
        self.created = Int(Date().timeIntervalSince1970)
        self.modelName = modelName
        self.stream = stream
        self.includeUsage = includeUsage
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.messages = messages
        self.toolsJSON = toolsJSON
        self.embedInputs = embedInputs
    }

    func beginSSEIfNeeded() {
        guard stream else { return }
        let hdr = "HTTP/1.1 200 OK\r\n" +
                  "Content-Type: text/event-stream; charset=utf-8\r\n" +
                  "Cache-Control: no-cache\r\n" +
                  "Connection: close\r\n" +
                  "Access-Control-Allow-Origin: *\r\n\r\n"
        if !sendAll(clientFD, hdr) { clientDisconnected = true; return }
        sendSSEChunk(deltaJSON: "{\"role\":\"assistant\",\"content\":\"\"}", finishReason: nil)
        sentRoleHeader = true
    }

    private func sendSSEChunk(deltaJSON: String, finishReason: String?) {
        guard stream, !clientDisconnected else { return }
        let fr = finishReason.map { "\"\($0)\"" } ?? "null"
        let line = "data: {\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(jsonStringLiteral(modelName)),\"choices\":[{\"index\":0,\"delta\":\(deltaJSON),\"finish_reason\":\(fr)}]}\n\n"
        if !sendAll(clientFD, line) { clientDisconnected = true }
    }

    private func emitTextDelta(_ s: String) {
        if s.isEmpty { return }
        fullTextAccum += s
        sendSSEChunk(deltaJSON: "{\"content\":\(jsonStringLiteral(s))}", finishReason: nil)
    }

    private func emitReasoningDelta(_ s: String) {
        if s.isEmpty { return }
        fullReasoningAccum += s
        sendSSEChunk(deltaJSON: "{\"reasoning_content\":\(jsonStringLiteral(s))}", finishReason: nil)
    }

    private func emitToolCall(_ tc: OAIToolCall, index: Int) {
        let tcJSON = "{\"tool_calls\":[{\"index\":\(index),\"id\":\(jsonStringLiteral(tc.id)),\"type\":\"function\",\"function\":{\"name\":\(jsonStringLiteral(tc.name)),\"arguments\":\(jsonStringLiteral(tc.argumentsJSON))}}]}"
        sendSSEChunk(deltaJSON: tcJSON, finishReason: nil)
    }

    // Returns longest suffix of `s` that is a prefix of `tag` (length 1 ..< tag.count)
    private func partialTagSuffix(_ s: String, tag: String) -> Int {
        let maxCheck = min(s.count, tag.count - 1)
        if maxCheck <= 0 { return 0 }
        for len in stride(from: maxCheck, through: 1, by: -1) {
            if tag.hasPrefix(s.suffix(len)) { return len }
        }
        return 0
    }

    private func parseAndEmitToolJSON(_ rawInner: String) {
        var cleaned = rawInner.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("```") {
            if let nlIdx = cleaned.firstIndex(of: "\n") { cleaned = String(cleaned[cleaned.index(after: nlIdx)...]) }
            if cleaned.hasSuffix("```") { cleaned = String(cleaned.dropLast(3)).trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        guard let data = cleaned.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let name = obj["name"] as? String, !name.isEmpty else {
            // Malformed tool call fallback -> emit raw text so nothing is lost
            emitTextDelta("<tool_call>" + rawInner + "</tool_call>")
            return
        }
        let argsStr: String
        if let s = obj["arguments"] as? String {
            argsStr = s
        } else if let aObj = obj["arguments"], JSONSerialization.isValidJSONObject(aObj),
                  let aData = try? JSONSerialization.data(withJSONObject: aObj, options: []),
                  let enc = String(data: aData, encoding: .utf8) {
            argsStr = enc
        } else {
            argsStr = "{}"
        }
        let idx = parsedToolCalls.count
        let tc = OAIToolCall(id: "call_\(reqId.suffix(8))_\(idx)", name: name, argumentsJSON: argsStr)
        parsedToolCalls.append(tc)
        emitToolCall(tc, index: idx)
    }

    private func processDecodedString(_ incoming: String) {
        var cursor = incoming
        while !cursor.isEmpty {
            if inToolCall {
                toolBuf += cursor
                cursor = ""
                if let r = toolBuf.range(of: "</tool_call>") {
                    let inner = String(toolBuf[..<r.lowerBound])
                    let after = String(toolBuf[r.upperBound...])
                    inToolCall = false
                    toolBuf = ""
                    parseAndEmitToolJSON(inner)
                    cursor = after
                }
            } else if inThink {
                textHold += cursor
                cursor = ""
                if let r = textHold.range(of: "</think>") {
                    let inner = String(textHold[..<r.lowerBound])
                    emitReasoningDelta(inner)
                    inThink = false
                    cursor = String(textHold[r.upperBound...])
                    textHold = ""
                } else {
                    let holdLen = partialTagSuffix(textHold, tag: "</think>")
                    if textHold.count > holdLen {
                        let safeCount = textHold.count - holdLen
                        emitReasoningDelta(String(textHold.prefix(safeCount)))
                        textHold = String(textHold.dropFirst(safeCount))
                    }
                }
            } else {
                textHold += cursor
                cursor = ""
                let rTool = textHold.range(of: "<tool_call>")
                let rThink = textHold.range(of: "<think>")
                if let rt = rTool, (rThink == nil || rt.lowerBound < rThink!.lowerBound) {
                    var prefixText = String(textHold[..<rt.lowerBound])
                    if parsedToolCalls.count > 0 && prefixText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        prefixText = ""
                    }
                    emitTextDelta(prefixText)
                    inToolCall = true
                    toolBuf = ""
                    cursor = String(textHold[rt.upperBound...])
                    textHold = ""
                } else if let rth = rThink {
                    emitTextDelta(String(textHold[..<rth.lowerBound]))
                    inThink = true
                    cursor = String(textHold[rth.upperBound...])
                    textHold = ""
                } else {
                    let holdLen = max(partialTagSuffix(textHold, tag: "<tool_call>"),
                                      partialTagSuffix(textHold, tag: "<think>"))
                    if textHold.count > holdLen {
                        let safeCount = textHold.count - holdLen
                        let flushPart = String(textHold.prefix(safeCount))
                        textHold = String(textHold.dropFirst(safeCount))
                        if !(parsedToolCalls.count > 0 && flushPart.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
                            emitTextDelta(flushPart)
                        }
                    }
                }
            }
        }
    }

    private func drainValidUTF8(forceAll: Bool) -> String {
        if utf8Pending.isEmpty { return "" }
        if forceAll {
            defer { utf8Pending.removeAll() }
            return String(decoding: utf8Pending, as: UTF8.self)
        }
        // Check if trailing 1..3 bytes are an incomplete multi-byte UTF-8 sequence
        let n = utf8Pending.count
        var tailIncomplete = 0
        for back in 1...min(3, n) {
            let b = utf8Pending[n - back]
            if (b & 0x80) == 0 {
                break // ASCII complete
            } else if (b & 0xC0) == 0xC0 {
                let expectedLen: Int
                if (b & 0xE0) == 0xC0      { expectedLen = 2 }
                else if (b & 0xF0) == 0xE0 { expectedLen = 3 }
                else if (b & 0xF8) == 0xF0 { expectedLen = 4 }
                else                       { expectedLen = 1 }
                if back < expectedLen { tailIncomplete = back }
                break
            }
        }
        let validCount = n - tailIncomplete
        if validCount <= 0 { return "" }
        let str = String(decoding: utf8Pending[0..<validCount], as: UTF8.self)
        utf8Pending.removeFirst(validCount)
        return str
    }

    func onTokenBytes(_ ptr: UnsafeRawPointer, count: Int) {
        completionTokensCount += 1
        let buf = UnsafeBufferPointer(start: ptr.assumingMemoryBound(to: UInt8.self), count: count)
        utf8Pending.append(contentsOf: buf)
        let decoded = drainValidUTF8(forceAll: false)
        if !decoded.isEmpty { processDecodedString(decoded) }
    }

    func finish() {
        let rem = drainValidUTF8(forceAll: true)
        if !rem.isEmpty { processDecodedString(rem) }
        if inToolCall && !toolBuf.isEmpty {
            parseAndEmitToolJSON(toolBuf)
            inToolCall = false; toolBuf = ""
        }
        if !textHold.isEmpty {
            if inThink {
                emitReasoningDelta(textHold)
                inThink = false
            } else if !(parsedToolCalls.count > 0 && textHold.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
                emitTextDelta(textHold)
            }
            textHold = ""
        }

        let finishReason: String
        if !parsedToolCalls.isEmpty {
            finishReason = "tool_calls"
        } else if UInt32(completionTokensCount) >= maxTokens {
            finishReason = "length"
        } else {
            finishReason = "stop"
        }

        let totalToks = promptTokensCount + completionTokensCount
        let usageJSON = "{\"prompt_tokens\":\(promptTokensCount),\"completion_tokens\":\(completionTokensCount),\"total_tokens\":\(totalToks),\"prompt_tokens_details\":{\"cached_tokens\":\(cachedPrefixCount)}}"

        if stream {
            if !clientDisconnected {
                sendSSEChunk(deltaJSON: "{}", finishReason: finishReason)
                if includeUsage {
                    let uLine = "data: {\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(jsonStringLiteral(modelName)),\"choices\":[],\"usage\":\(usageJSON)}\n\n"
                    _ = sendAll(clientFD, uLine)
                }
                _ = sendAll(clientFD, "data: [DONE]\n\n")
            }
        } else {
            var msgFields = "\"role\":\"assistant\""
            if fullTextAccum.isEmpty && !parsedToolCalls.isEmpty {
                msgFields += ",\"content\":null"
            } else {
                msgFields += ",\"content\":\(jsonStringLiteral(fullTextAccum))"
            }
            if !fullReasoningAccum.isEmpty {
                msgFields += ",\"reasoning_content\":\(jsonStringLiteral(fullReasoningAccum))"
            }
            if !parsedToolCalls.isEmpty {
                let tcs = parsedToolCalls.map { tc in
                    "{\"id\":\(jsonStringLiteral(tc.id)),\"type\":\"function\",\"function\":{\"name\":\(jsonStringLiteral(tc.name)),\"arguments\":\(jsonStringLiteral(tc.argumentsJSON))}}"
                }.joined(separator: ",")
                msgFields += ",\"tool_calls\":[\(tcs)]"
            }
            let body = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion\",\"created\":\(created),\"model\":\(jsonStringLiteral(modelName)),\"choices\":[{\"index\":0,\"message\":{\(msgFields)},\"finish_reason\":\"\(finishReason)\"}],\"usage\":\(usageJSON)}"
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n" + body
            _ = sendAll(clientFD, resp)
        }
        Darwin.close(clientFD)

        let elapsedSec = Double(DispatchTime.now().uptimeNanoseconds - startTimeNs) / 1_000_000_000.0
        fputs(String(format: "[serve] req=%@ prompt=%d (cached=%d, new=%d) gen=%d tools=%d finish=%@ (%.2fs)\n",
                     String(reqId.suffix(8)), promptTokensCount, cachedPrefixCount,
                     promptTokensCount - cachedPrefixCount, completionTokensCount,
                     parsedToolCalls.count, finishReason, elapsedSec), stderr)
    }
}

final class SessionQueue {
    private let lock = NSLock()
    private let sem  = DispatchSemaphore(value: 0)
    private var items: [ChatTurnSession] = []

    func enqueue(_ s: ChatTurnSession) {
        lock.lock(); items.append(s); lock.unlock()
        sem.signal()
    }
    func dequeue() -> ChatTurnSession {
        sem.wait()
        lock.lock(); defer { lock.unlock() }
        return items.removeFirst()
    }
}

func extractMessageText(_ anyVal: Any?) -> String {
    if let s = anyVal as? String { return s }
    if let arr = anyVal as? [[String: Any]] {
        return arr.compactMap { part -> String? in
            if let t = part["text"] as? String { return t }
            return nil
        }.joined(separator: "\n")
    }
    return ""
}

func parseHTTPAndDispatch(clientFD: Int32, defaultModel: String, defaultMaxToks: UInt32, queue: SessionQueue) {
    var one: Int32 = 1
    setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
    setsockopt(clientFD, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))

    var raw = Data()
    var buf = [UInt8](repeating: 0, count: 65536)
    let hdrSep = Data([13, 10, 13, 10])
    var headerEndIdx: Int? = nil

    while headerEndIdx == nil {
        let n = Darwin.recv(clientFD, &buf, buf.count, 0)
        if n <= 0 { Darwin.close(clientFD); return }
        raw.append(buf, count: n)
        if let r = raw.range(of: hdrSep) { headerEndIdx = r.upperBound }
        if raw.count > 32 * 1024 * 1024 { Darwin.close(clientFD); return }
    }

    let hdrEnd = headerEndIdx!
    let headerStr = String(decoding: raw[0..<(hdrEnd - 4)], as: UTF8.self)
    let lines = headerStr.components(separatedBy: "\r\n")
    guard let reqLine = lines.first else { Darwin.close(clientFD); return }
    let reqParts = reqLine.split(separator: " ")
    let method = reqParts.count > 0 ? String(reqParts[0]) : "GET"
    let path   = reqParts.count > 1 ? String(reqParts[1]) : "/"

    var contentLength = 0
    var isChunked = false
    var expectsContinue = false
    for line in lines.dropFirst() {
        let parts = line.split(separator: ":", maxSplits: 1)
        if parts.count == 2 {
            let k = parts[0].trimmingCharacters(in: .whitespaces).lowercased()
            let v = parts[1].trimmingCharacters(in: .whitespaces).lowercased()
            if k == "content-length", let cl = Int(v) { contentLength = cl }
            if k == "transfer-encoding", v.contains("chunked") { isChunked = true }
            if k == "expect", v.contains("100-continue") { expectsContinue = true }
        }
    }

    if expectsContinue {
        _ = sendAll(clientFD, "HTTP/1.1 100 Continue\r\n\r\n")
    }

    func sendSimpleJSON(_ status: String, _ body: String) {
        let resp = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n" + body
        _ = sendAll(clientFD, resp)
        Darwin.close(clientFD)
    }

    if method == "OPTIONS" {
        sendSimpleJSON("200 OK", "{}")
        return
    }
    if method == "GET" && (path == "/health" || path == "/v1/health") {
        sendSimpleJSON("200 OK", "{\"status\":\"ok\",\"engine\":\"runbare-q8m3-el1\"}")
        return
    }
    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let body = "{\"object\":\"list\",\"data\":[{\"id\":\(jsonStringLiteral(defaultModel)),\"object\":\"model\",\"created\":1730000000,\"owned_by\":\"runbare\"}]}"
        sendSimpleJSON("200 OK", body)
        return
    }
    let isChat = (method == "POST" && path.hasSuffix("/chat/completions"))
    let isEmbed = (method == "POST" && path.hasSuffix("/embeddings"))
    guard isChat || isEmbed else {
        sendSimpleJSON("404 Not Found", "{\"error\":{\"message\":\"Not found: \(method) \(path)\"}}")
        return
    }

    var bodyData = Data(raw[hdrEnd...])
    if isChunked {
        let chunkEndSeq = Data([48, 13, 10, 13, 10]) // "0\r\n\r\n"
        while bodyData.range(of: chunkEndSeq) == nil {
            let n = Darwin.recv(clientFD, &buf, buf.count, 0)
            if n <= 0 { break }
            bodyData.append(buf, count: n)
        }
        var decoded = Data()
        var pos = 0
        let crlf = Data([13, 10])
        while pos < bodyData.count {
            guard let r = bodyData.range(of: crlf, options: [], in: pos..<bodyData.count) else { break }
            let sizeHex = String(decoding: bodyData[pos..<r.lowerBound], as: UTF8.self).split(separator: ";").first ?? ""
            guard let chunkLen = Int(sizeHex.trimmingCharacters(in: .whitespaces), radix: 16), chunkLen > 0 else { break }
            let dataStart = r.upperBound
            if dataStart + chunkLen <= bodyData.count {
                decoded.append(bodyData[dataStart..<(dataStart + chunkLen)])
            }
            pos = dataStart + chunkLen + 2
        }
        bodyData = decoded
    } else {
        while bodyData.count < contentLength {
            let n = Darwin.recv(clientFD, &buf, min(buf.count, contentLength - bodyData.count), 0)
            if n <= 0 { break }
            bodyData.append(buf, count: n)
        }
        if bodyData.count > contentLength { bodyData = bodyData.prefix(contentLength) }
    }

    guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] else {
        sendSimpleJSON("400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}")
        return
    }

    if isEmbed {
        let modelName = (json["model"] as? String) ?? defaultModel
        var inputs: [String] = []
        if let s = json["input"] as? String {
            inputs = [s]
        } else if let arr = json["input"] as? [String] {
            inputs = arr
        } else if let arr = json["input"] as? [Any] {
            inputs = arr.compactMap { $0 as? String }
        }
        guard !inputs.isEmpty else {
            sendSimpleJSON("400 Bad Request", "{\"error\":{\"message\":\"Missing 'input' field in embeddings request\"}}")
            return
        }
        let session = ChatTurnSession(
            clientFD: clientFD, modelName: modelName, stream: false, includeUsage: false,
            temperature: nil, maxTokens: 1, messages: [], toolsJSON: [], embedInputs: inputs
        )
        queue.enqueue(session)
        return
    }

    guard let rawMsgs = json["messages"] as? [[String: Any]] else {
        sendSimpleJSON("400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON or missing messages array\"}}")
        return
    }

    let modelName = (json["model"] as? String) ?? defaultModel
    let stream    = (json["stream"] as? Bool) ?? false
    var includeUsage = true
    if let so = json["stream_options"] as? [String: Any], let iu = so["include_usage"] as? Bool {
        includeUsage = iu
    }
    let tempVal: Float? = (json["temperature"] as? NSNumber)?.floatValue
    let maxTokInt = (json["max_completion_tokens"] as? NSNumber)?.intValue
                 ?? (json["max_tokens"] as? NSNumber)?.intValue
                 ?? Int(defaultMaxToks)
    let reqMaxToks = UInt32(max(1, min(16384, maxTokInt)))

    var messages: [OAIMessage] = []
    messages.reserveCapacity(rawMsgs.count)
    for m in rawMsgs {
        let role = (m["role"] as? String) ?? "user"
        let content = extractMessageText(m["content"])
        var tcs: [OAIToolCall] = []
        if let rawTCs = m["tool_calls"] as? [[String: Any]] {
            for rtc in rawTCs {
                let id = (rtc["id"] as? String) ?? "call_0"
                let fn = (rtc["function"] as? [String: Any]) ?? rtc
                let name = (fn["name"] as? String) ?? ""
                let args: String
                if let s = fn["arguments"] as? String {
                    args = s
                } else if let aObj = fn["arguments"], JSONSerialization.isValidJSONObject(aObj),
                          let d = try? JSONSerialization.data(withJSONObject: aObj, options: []),
                          let s = String(data: d, encoding: .utf8) {
                    args = s
                } else {
                    args = "{}"
                }
                if !name.isEmpty { tcs.append(OAIToolCall(id: id, name: name, argumentsJSON: args)) }
            }
        }
        messages.append(OAIMessage(role: role, content: content, toolCalls: tcs))
    }

    var toolsJSON: [String] = []
    if let rawTools = json["tools"] as? [[String: Any]] {
        for t in rawTools {
            if let d = try? JSONSerialization.data(withJSONObject: t, options: [.sortedKeys]),
               let s = String(data: d, encoding: .utf8) {
                toolsJSON.append(s)
            }
        }
    }

    let session = ChatTurnSession(
        clientFD: clientFD, modelName: modelName, stream: stream, includeUsage: includeUsage,
        temperature: tempVal, maxTokens: reqMaxToks, messages: messages, toolsJSON: toolsJSON
    )
    session.beginSSEIfNeeded()
    queue.enqueue(session)
}

func startHTTPListener(host: String, port: UInt16, defaultModel: String, defaultMaxToks: UInt32, queue: SessionQueue) {
    let sfd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
    guard sfd >= 0 else { perror("socket"); exit(1) }
    var yes: Int32 = 1
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))

    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    if host == "0.0.0.0" {
        addr.sin_addr.s_addr = INADDR_ANY.bigEndian
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr)
    }

    let bindRes = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(sfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
    }
    if bindRes < 0 { perror("bind(\(host):\(port))"); exit(1) }
    if Darwin.listen(sfd, 64) < 0 { perror("listen"); exit(1) }

    DispatchQueue(label: "dev.runbare.http-accept", qos: .userInteractive).async {
        while true {
            var caddr = sockaddr_in()
            var clen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let cfd = withUnsafeMutablePointer(to: &caddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(sfd, $0, &clen) }
            }
            if cfd < 0 { continue }
            DispatchQueue.global(qos: .userInteractive).async {
                parseHTTPAndDispatch(clientFD: cfd, defaultModel: defaultModel, defaultMaxToks: defaultMaxToks, queue: queue)
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Main Setup: Zero-Copy mmap Weight Cache + Q8M3 / Q4M3 + Bare-Metal EL1
// ----------------------------------------------------------------------------
let weightCacheMagicV2: UInt64 = 0x5632_434D_334D_4B43 // "CKM3MC2V" (standalone self-contained, Qwen3 only)
let weightCacheMagicV3: UInt64 = 0x5633_434D_334D_4B43 // "CKM3MC3V" (standalone self-contained, generic dense GQA)

struct WeightCacheHeader {
    var magic: UInt64        = weightCacheMagicV3
    var mode: UInt32         = 0                     // 0 = Q8M3, 1 = Q4M3
    var nLayers: UInt32      = 0
    var dim: UInt32          = 0
    var hiddenDim: UInt32    = 0
    var nHeads: UInt32       = 0
    var nKvHeads: UInt32     = 0
    var headDim: UInt32      = 0
    var vocabSize: UInt32    = 0
    var ggufFileSize: UInt64 = 0
    var ggufMtimeSec: Int64  = 0
    var embQSO: UInt64       = 0
    var embSCO: UInt64       = 0
    var clsQSO: UInt64       = 0
    var clsSCO: UInt64       = 0
    var outNO: UInt64        = 0
    var wGlobalBytes: UInt64 = 0
    var wLayersBytes: UInt64 = 0
    var tokBlobBytes: UInt64 = 0
    var tokMetaBytes: UInt64 = 0
    var ropeFreqBase: Double = 5_000_000.0
    var rmsEps: Float        = 1e-6
    var eosTokenId: UInt32   = 151645
    var eotTokenId: UInt32   = 151643
    var imStartId: UInt32    = 151644
    var hasUntiedOut: UInt32 = 0
    var archFlags: UInt32    = 1                     // bit 0: hasQKNorm, bit 1: isInterleavedRope, bit 2: hasQKVBias
    var bosTokenId: UInt32   = 0
}

/// Read a v2 or v3 cache header. v2 has the same fields but predates `archFlags`, `hasUntiedOut` and
/// `bosTokenId` (all zero on disk): it was only written for Qwen3, which has QK-norm and tied embeddings.
func loadWeightCacheHeader(_ page: UnsafeRawPointer) -> WeightCacheHeader {
    var hdr = page.load(as: WeightCacheHeader.self)
    if hdr.magic == weightCacheMagicV2 {
        hdr.archFlags = 1
        hdr.hasUntiedOut = 0
        hdr.bosTokenId = 0
    }
    return hdr
}

/// Read layer `l`'s offsets. v2 stores 12 words per layer, without v3's three QKV bias offsets.
func loadLayerDesc(_ page: UnsafeRawPointer, magic: UInt64, layer l: Int) -> TurboLayerDesc {
    if magic != weightCacheMagicV2 {
        return page.load(fromByteOffset: 256 + l * MemoryLayout<TurboLayerDesc>.stride, as: TurboLayerDesc.self)
    }
    func w(_ i: Int) -> UInt64 { page.load(fromByteOffset: 256 + (l * 12 + i) * 8, as: UInt64.self) }
    return TurboLayerDesc(
        attnNormOff: Int(w(0)), qNormOff: Int(w(1)), kNormOff: Int(w(2)),
        qBiasOff: 0, kBiasOff: 0, vBiasOff: 0, ffnNormOff: Int(w(3)),
        qkvQS: w(4), qkvSC: w(5), woQS: w(6), woSC: w(7),
        guQS: w(8), guSC: w(9), wdQS: w(10), wdSC: w(11))
}

func defaultWeightCachePath(ggufPath: String, kernelPath: String, useQ4: Bool) -> String {
    let ggufURL = URL(fileURLWithPath: ggufPath)
    let baseName = ggufURL.deletingPathExtension().lastPathComponent
    let modeTag = useQ4 ? "q4m3" : "q8m3"
    let kernelDir = URL(fileURLWithPath: kernelPath).deletingLastPathComponent().path
    var isDir: ObjCBool = false
    let dir = (FileManager.default.fileExists(atPath: kernelDir, isDirectory: &isDir) && isDir.boolValue)
        ? kernelDir
        : ggufURL.deletingLastPathComponent().path
    return (dir as NSString).appendingPathComponent("\(baseName).\(modeTag).v3.cache")
}

func writeAllFD(_ fd: Int32, _ base: UnsafeRawPointer, _ totalBytes: Int) -> Bool {
    let chunkLimit = 64 * 1024 * 1024
    var written = 0
    while written < totalBytes {
        let toWrite = min(chunkLimit, totalBytes - written)
        let n = Darwin.write(fd, base.advanced(by: written), toWrite)
        if n <= 0 { return false }
        written += n
    }
    return true
}

func preadAllFD(_ fd: Int32, _ dst: UnsafeMutableRawPointer, _ totalBytes: Int, _ startOffset: off_t) -> Bool {
    var done = 0
    while done < totalBytes {
        let n = Darwin.pread(fd, dst.advanced(by: done), totalBytes - done, startOffset + off_t(done))
        if n <= 0 { return false }
        done += n
    }
    return true
}

signal(SIGPIPE, SIG_IGN)
let opt = parseCLI()

let gguf = GGUFLoader(path: opt.ggufPath)
let qDim = gguf.nHeads * gguf.headDim
let kvDim = gguf.nKvHeads * gguf.headDim
let vocabSize = gguf.tokens.count
let qkvRows = qDim + 2 * kvDim
let guRows  = gguf.hiddenDim * 2

if !gguf.isStandaloneCache {
    gguf.embIsQ4 = opt.useQ4 && (gguf.tensorType("token_embd.weight") != 8)
}
let embQSPerSB = gguf.embIsQ4 ? 256 : 512
let embSCPerSB = gguf.embIsQ4 ? 64  : 32
let embQSBytes = (vocabSize / 4) * (gguf.dim / 128) * embQSPerSB
let embSCBytes = (vocabSize / 4) * (gguf.dim / 128) * embSCPerSB
let hasUntiedOut = gguf.isStandaloneCache ? gguf.standaloneHasUntiedOut : (gguf.tensors["output.weight"] != nil)

let layerQSPerSB = opt.useQ4 ? 256 : 512
let layerSCPerSB = opt.useQ4 ? 64  : 32
let layerSBTotal = ((qkvRows / 4) * (gguf.dim / 128))
                 + ((gguf.dim / 4) * (qDim / 128))
                 + ((guRows / 4) * (gguf.dim / 128))
                 + ((gguf.dim / 4) * (gguf.hiddenDim / 128))

let qkvBiasBytes = gguf.hasQKVBias ? (gguf.nLayers * (qDim + 2 * kvDim) * 4 + 65536) : 0
let wGlobalSize = alignUp((hasUntiedOut ? 2 : 1) * (embQSBytes + embSCBytes) + qkvBiasBytes + 4 * 1024 * 1024, 16384)
let wLayersSize = alignUp(gguf.nLayers * (layerSBTotal * (layerQSPerSB + layerSCPerSB) + 4096), 16384)

let totalKVElems   = gguf.nLayers * opt.maxSeqLen * kvDim
let kvQ8ScOffBytes = opt.kvQ8 ? alignUp(totalKVElems, 16384) : 0
let kvBytesPerHalf = opt.kvQ8
    ? (kvQ8ScOffBytes + alignUp((totalKVElems / 32) * 2, 16384))
    : alignUp(totalKVElems * 2, 16384)

func allocAligned(_ bytes: Int) -> UnsafeMutableRawPointer {
    let p = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0)
    guard p != MAP_FAILED, let ptr = p else { perror("mmap"); exit(1) }
    return ptr
}

let ram  = allocAligned(ramSize)
let kMem = allocAligned(kvBytesPerHalf)
let vMem = allocAligned(kvBytesPerHalf)

let tokOffPtr  = ram.advanced(by: offTokOff).assumingMemoryBound(to: UInt32.self)
let tokLenPtr  = ram.advanced(by: offTokLen).assumingMemoryBound(to: UInt16.self)
let tokBlobPtr = ram.advanced(by: offTokBlob).assumingMemoryBound(to: UInt8.self)

let cachePath = gguf.isStandaloneCache
    ? opt.ggufPath
    : (!opt.packOutPath.isEmpty
        ? opt.packOutPath
        : defaultWeightCachePath(ggufPath: opt.ggufPath, kernelPath: opt.kernelPath, useQ4: opt.useQ4))
let tRep0 = DispatchTime.now().uptimeNanoseconds

var wGlobal: UnsafeMutableRawPointer! = nil
var wLayers: UnsafeMutableRawPointer! = nil
var embQSO = 0; var embSCO = 0; var clsQSO = 0; var clsSCO = 0; var outNO = 0
var turboLayers: [TurboLayerDesc] = []
var blobCur = 0
var loadedFromMmapCache = false

if gguf.isStandaloneCache || (opt.useWeightCache && opt.packOutPath.isEmpty) {
    let cfd = open(cachePath, O_RDWR)
    if cfd >= 0 {
        var cst = stat(); fstat(cfd, &cst)
        let hdrPage = UnsafeMutableRawPointer.allocate(byteCount: 16384, alignment: 16384)
        defer { hdrPage.deallocate() }
        if cst.st_size >= 16384 && preadAllFD(cfd, hdrPage, 16384, 0) {
            let hdr = loadWeightCacheHeader(hdrPage)
            let tokOffBytes = vocabSize * 4
            let tokLenBytes = vocabSize * 2
            let expectedMin = 16384 + Int(hdr.wGlobalBytes) + Int(hdr.wLayersBytes) + tokOffBytes + tokLenBytes + Int(hdr.tokBlobBytes)
            let ggufMatch = gguf.isStandaloneCache
                || (hdr.ggufFileSize == UInt64(gguf.fileSize) && hdr.ggufMtimeSec == gguf.fileMtimeSec)
            let expectedArchFlags: UInt32 = (gguf.hasQKNorm ? 1 : 0) | (gguf.isInterleavedRope ? 2 : 0) | (gguf.hasQKVBias ? 4 : 0) | (gguf.embIsQ4 ? 8 : 0)
            if (hdr.magic == weightCacheMagicV3 || hdr.magic == weightCacheMagicV2)
                && hdr.mode == (opt.useQ4 ? 1 : 0)
                && hdr.archFlags == expectedArchFlags
                && hdr.nLayers == UInt32(gguf.nLayers)
                && hdr.dim == UInt32(gguf.dim)
                && hdr.hiddenDim == UInt32(gguf.hiddenDim)
                && hdr.nHeads == UInt32(gguf.nHeads)
                && hdr.nKvHeads == UInt32(gguf.nKvHeads)
                && hdr.headDim == UInt32(gguf.headDim)
                && hdr.vocabSize == UInt32(vocabSize)
                && ggufMatch
                && Int(hdr.wGlobalBytes) == wGlobalSize
                && Int(hdr.wLayersBytes) == wLayersSize
                && Int(cst.st_size) >= expectedMin
            {
                let gMap = mmap(nil, wGlobalSize, PROT_READ | PROT_WRITE, MAP_SHARED, cfd, off_t(16384))
                let lMap = mmap(nil, wLayersSize, PROT_READ | PROT_WRITE, MAP_SHARED, cfd, off_t(16384 + wGlobalSize))
                if gMap != MAP_FAILED, lMap != MAP_FAILED, let gp = gMap, let lp = lMap {
                    wGlobal = gp
                    wLayers = lp
                    embQSO = Int(hdr.embQSO); embSCO = Int(hdr.embSCO)
                    clsQSO = Int(hdr.clsQSO); clsSCO = Int(hdr.clsSCO)
                    outNO  = Int(hdr.outNO)
                    turboLayers.reserveCapacity(gguf.nLayers)
                    for l in 0..<gguf.nLayers {
                        turboLayers.append(loadLayerDesc(hdrPage, magic: hdr.magic, layer: l))
                    }
                    let tokBase = off_t(16384 + wGlobalSize + wLayersSize)
                    _ = preadAllFD(cfd, ram.advanced(by: offTokOff), tokOffBytes, tokBase)
                    _ = preadAllFD(cfd, ram.advanced(by: offTokLen), tokLenBytes, tokBase + off_t(tokOffBytes))
                    blobCur = Int(hdr.tokBlobBytes)
                    _ = preadAllFD(cfd, ram.advanced(by: offTokBlob), blobCur, tokBase + off_t(tokOffBytes + tokLenBytes))
                    loadedFromMmapCache = true
                } else {
                    if gMap != MAP_FAILED, let gp = gMap { munmap(gp, wGlobalSize) }
                    if lMap != MAP_FAILED, let lp = lMap { munmap(lp, wLayersSize) }
                }
            }
        }
        close(cfd)
    }
}

if loadedFromMmapCache {
    gguf.unmapGGUF()
} else {
    wGlobal = allocAligned(wGlobalSize)
    wLayers = allocAligned(wLayersSize)
    var gArena = BumpArena(baseHost: wGlobal, capacity: wGlobalSize)
    var lArena = BumpArena(baseHost: wLayers, capacity: wLayersSize)

    let (embQSH, eQSO) = gArena.alloc(embQSBytes)
    let (embSCH, eSCO) = gArena.alloc(embSCBytes)
    embQSO = eQSO; embSCO = eSCO
    if gguf.embIsQ4 {
        repackMatrixQ4M3(src: gguf.rawPtr("token_embd.weight"), dstQS: embQSH, dstSC: embSCH,
                         cols: gguf.dim, rows: vocabSize, ggmlType: gguf.tensorType("token_embd.weight"), parallel: true)
    } else {
        repackMatrixQ8M3(src: gguf.rawPtr("token_embd.weight"), dstQS: embQSH, dstSC: embSCH,
                         cols: gguf.dim, rows: vocabSize, ggmlType: gguf.tensorType("token_embd.weight"), parallel: true)
    }

    let (outNH, oNO) = gArena.alloc(gguf.dim * 4)
    outNO = oNO
    memcpy(outNH, gguf.rawPtr("output_norm.weight"), gguf.dim * 4)

    clsQSO = embQSO; clsSCO = embSCO
    if hasUntiedOut {
        let (cQH, cQO) = gArena.alloc(embQSBytes)
        let (cSH, cSO) = gArena.alloc(embSCBytes)
        if gguf.embIsQ4 {
            repackMatrixQ4M3(src: gguf.rawPtr("output.weight"), dstQS: cQH, dstSC: cSH,
                             cols: gguf.dim, rows: vocabSize, ggmlType: gguf.tensorType("output.weight"), parallel: true)
        } else {
            repackMatrixQ8M3(src: gguf.rawPtr("output.weight"), dstQS: cQH, dstSC: cSH,
                             cols: gguf.dim, rows: vocabSize, ggmlType: gguf.tensorType("output.weight"), parallel: true)
        }
        clsQSO = cQO; clsSCO = cSO
    }

    struct LayerAlloc {
        var anH: UnsafeMutableRawPointer; var anO: Int
        var qnH: UnsafeMutableRawPointer; var qnO: Int
        var knH: UnsafeMutableRawPointer; var knO: Int
        var qbH: UnsafeMutableRawPointer?; var qbO: Int
        var kbH: UnsafeMutableRawPointer?; var kbO: Int
        var vbH: UnsafeMutableRawPointer?; var vbO: Int
        var fnH: UnsafeMutableRawPointer; var fnO: Int
        var qkvQH: UnsafeMutableRawPointer; var qkvQO: Int; var qkvSH: UnsafeMutableRawPointer; var qkvSO: Int
        var woQH:  UnsafeMutableRawPointer; var woQO:  Int; var woSH:  UnsafeMutableRawPointer; var woSO:  Int
        var guQH:  UnsafeMutableRawPointer; var guQO:  Int; var guSH:  UnsafeMutableRawPointer; var guSO:  Int
        var wdQH:  UnsafeMutableRawPointer; var wdQO:  Int; var wdSH:  UnsafeMutableRawPointer; var wdSO:  Int
    }

    func allocLayerMat(_ arena: inout BumpArena, cols: Int, rows: Int)
        -> (UnsafeMutableRawPointer, Int, UnsafeMutableRawPointer, Int)
    {
        let (qh, qo) = arena.alloc((rows / 4) * (cols / 128) * layerQSPerSB)
        let (sh, so) = arena.alloc((rows / 4) * (cols / 128) * layerSCPerSB)
        return (qh, qo, sh, so)
    }

    var lAllocs: [LayerAlloc] = []
    for _ in 0..<gguf.nLayers {
        let an = gArena.alloc(gguf.dim * 4)
        let qn = gArena.alloc(gguf.headDim * 4)
        let kn = gArena.alloc(gguf.headDim * 4)
        let qb: (UnsafeMutableRawPointer?, Int) = gguf.hasQKVBias ? { let a = gArena.alloc(qDim * 4); return (a.0, a.1) }() : (nil, 0)
        let kb: (UnsafeMutableRawPointer?, Int) = gguf.hasQKVBias ? { let a = gArena.alloc(kvDim * 4); return (a.0, a.1) }() : (nil, 0)
        let vb: (UnsafeMutableRawPointer?, Int) = gguf.hasQKVBias ? { let a = gArena.alloc(kvDim * 4); return (a.0, a.1) }() : (nil, 0)
        let fn = gArena.alloc(gguf.dim * 4)
        let qkv = allocLayerMat(&lArena, cols: gguf.dim, rows: qkvRows)
        let wo  = allocLayerMat(&lArena, cols: qDim, rows: gguf.dim)
        let gu  = allocLayerMat(&lArena, cols: gguf.dim, rows: guRows)
        let wd  = allocLayerMat(&lArena, cols: gguf.hiddenDim, rows: gguf.dim)
        lAllocs.append(LayerAlloc(
            anH: an.0, anO: an.1, qnH: qn.0, qnO: qn.1, knH: kn.0, knO: kn.1,
            qbH: qb.0, qbO: qb.1, kbH: kb.0, kbO: kb.1, vbH: vb.0, vbO: vb.1,
            fnH: fn.0, fnO: fn.1,
            qkvQH: qkv.0, qkvQO: qkv.1, qkvSH: qkv.2, qkvSO: qkv.3,
            woQH: wo.0, woQO: wo.1, woSH: wo.2, woSO: wo.3,
            guQH: gu.0, guQO: gu.1, guSH: gu.2, guSO: gu.3,
            wdQH: wd.0, wdQO: wd.1, wdSH: wd.2, wdSO: wd.3
        ))
    }

    let qPartQS  = (qDim / 4)  * (gguf.dim / 128) * layerQSPerSB
    let qPartSC  = (qDim / 4)  * (gguf.dim / 128) * layerSCPerSB
    let kvPartQS = (kvDim / 4) * (gguf.dim / 128) * layerQSPerSB
    let kvPartSC = (kvDim / 4) * (gguf.dim / 128) * layerSCPerSB

    DispatchQueue.concurrentPerform(iterations: gguf.nLayers) { l in
        let s = lAllocs[l]
        memcpy(s.anH, gguf.rawPtr("blk.\(l).attn_norm.weight"), gguf.dim * 4)
        if gguf.hasQKNorm {
            memcpy(s.qnH, gguf.rawPtr("blk.\(l).attn_q_norm.weight"), gguf.headDim * 4)
            memcpy(s.knH, gguf.rawPtr("blk.\(l).attn_k_norm.weight"), gguf.headDim * 4)
        } else {
            memset(s.qnH, 0, gguf.headDim * 4)
            memset(s.knH, 0, gguf.headDim * 4)
        }
        if gguf.hasQKVBias, let qbH = s.qbH, let kbH = s.kbH, let vbH = s.vbH {
            memcpy(qbH, gguf.rawPtr("blk.\(l).attn_q.bias"), qDim * 4)
            memcpy(kbH, gguf.rawPtr("blk.\(l).attn_k.bias"), kvDim * 4)
            memcpy(vbH, gguf.rawPtr("blk.\(l).attn_v.bias"), kvDim * 4)
        }
        memcpy(s.fnH, gguf.rawPtr("blk.\(l).ffn_norm.weight"), gguf.dim * 4)

        let tQ  = gguf.tensorType("blk.\(l).attn_q.weight")
        let tK  = gguf.tensorType("blk.\(l).attn_k.weight")
        let tV  = gguf.tensorType("blk.\(l).attn_v.weight")
        let tWo = gguf.tensorType("blk.\(l).attn_output.weight")
        let tFg = gguf.tensorType("blk.\(l).ffn_gate.weight")
        let tFu = gguf.tensorType("blk.\(l).ffn_up.weight")
        let tFd = gguf.tensorType("blk.\(l).ffn_down.weight")

        if opt.useQ4 {
            repackMatrixQ4M3(src: gguf.rawPtr("blk.\(l).attn_q.weight"),
                             dstQS: s.qkvQH, dstSC: s.qkvSH, cols: gguf.dim, rows: qDim, ggmlType: tQ)
            repackMatrixQ4M3(src: gguf.rawPtr("blk.\(l).attn_k.weight"),
                             dstQS: s.qkvQH.advanced(by: qPartQS), dstSC: s.qkvSH.advanced(by: qPartSC),
                             cols: gguf.dim, rows: kvDim, ggmlType: tK)
            repackMatrixQ4M3(src: gguf.rawPtr("blk.\(l).attn_v.weight"),
                             dstQS: s.qkvQH.advanced(by: qPartQS + kvPartQS), dstSC: s.qkvSH.advanced(by: qPartSC + kvPartSC),
                             cols: gguf.dim, rows: kvDim, ggmlType: tV)
            repackMatrixQ4M3(src: gguf.rawPtr("blk.\(l).attn_output.weight"),
                             dstQS: s.woQH, dstSC: s.woSH, cols: qDim, rows: gguf.dim, ggmlType: tWo)
            repackGateUpInterleavedQ4M3(srcGate: gguf.rawPtr("blk.\(l).ffn_gate.weight"),
                                        srcUp:   gguf.rawPtr("blk.\(l).ffn_up.weight"),
                                        dstQS: s.guQH, dstSC: s.guSH, cols: gguf.dim, hiddenDim: gguf.hiddenDim,
                                        gateType: tFg, upType: tFu)
            repackMatrixQ4M3(src: gguf.rawPtr("blk.\(l).ffn_down.weight"),
                             dstQS: s.wdQH, dstSC: s.wdSH, cols: gguf.hiddenDim, rows: gguf.dim, ggmlType: tFd)
        } else {
            repackMatrixQ8M3(src: gguf.rawPtr("blk.\(l).attn_q.weight"),
                             dstQS: s.qkvQH, dstSC: s.qkvSH, cols: gguf.dim, rows: qDim, ggmlType: tQ)
            repackMatrixQ8M3(src: gguf.rawPtr("blk.\(l).attn_k.weight"),
                             dstQS: s.qkvQH.advanced(by: qPartQS), dstSC: s.qkvSH.advanced(by: qPartSC),
                             cols: gguf.dim, rows: kvDim, ggmlType: tK)
            repackMatrixQ8M3(src: gguf.rawPtr("blk.\(l).attn_v.weight"),
                             dstQS: s.qkvQH.advanced(by: qPartQS + kvPartQS), dstSC: s.qkvSH.advanced(by: qPartSC + kvPartSC),
                             cols: gguf.dim, rows: kvDim, ggmlType: tV)
            repackMatrixQ8M3(src: gguf.rawPtr("blk.\(l).attn_output.weight"),
                             dstQS: s.woQH, dstSC: s.woSH, cols: qDim, rows: gguf.dim, ggmlType: tWo)
            repackGateUpInterleavedQ8M3(srcGate: gguf.rawPtr("blk.\(l).ffn_gate.weight"),
                                        srcUp:   gguf.rawPtr("blk.\(l).ffn_up.weight"),
                                        dstQS: s.guQH, dstSC: s.guSH, cols: gguf.dim, hiddenDim: gguf.hiddenDim,
                                        gateType: tFg, upType: tFu)
            repackMatrixQ8M3(src: gguf.rawPtr("blk.\(l).ffn_down.weight"),
                             dstQS: s.wdQH, dstSC: s.wdSH, cols: gguf.hiddenDim, rows: gguf.dim, ggmlType: tFd)
        }
    }

    gguf.unmapGGUF()

    turboLayers = lAllocs.map { s in
        TurboLayerDesc(
            attnNormOff: s.anO, qNormOff: s.qnO, kNormOff: s.knO,
            qBiasOff: s.qbO, kBiasOff: s.kbO, vBiasOff: s.vbO,
            ffnNormOff: s.fnO,
            qkvQS: UInt64(s.qkvQO), qkvSC: UInt64(s.qkvSO),
            woQS:  UInt64(s.woQO),  woSC:  UInt64(s.woSO),
            guQS:  UInt64(s.guQO),  guSC:  UInt64(s.guSO),
            wdQS:  UInt64(s.wdQO),  wdSC:  UInt64(s.wdSO)
        )
    }

    for id in 0..<vocabSize {
        let raw = gguf.decodeTokenToRawBytes(id)
        tokOffPtr[id] = UInt32(blobCur)
        tokLenPtr[id] = UInt16(raw.count)
        for b in raw { tokBlobPtr[blobCur] = b; blobCur += 1 }
    }

    if opt.useWeightCache || !opt.packOutPath.isEmpty {
        let metaObj: [String: Any] = ["tokens": gguf.tokens, "merges": gguf.merges]
        let metaData = (try? JSONSerialization.data(withJSONObject: metaObj)) ?? Data()
        let tmpPath = "\(cachePath).tmp.\(getpid())"
        let wfd = open(tmpPath, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
        if wfd >= 0 { _ = fcntl(wfd, F_NOCACHE, 1) }
        if wfd >= 0 {
            let hdrPage = UnsafeMutableRawPointer.allocate(byteCount: 16384, alignment: 16384)
            memset(hdrPage, 0, 16384)
            let hdr = WeightCacheHeader(
                magic: weightCacheMagicV3,
                mode: opt.useQ4 ? 1 : 0,
                nLayers: UInt32(gguf.nLayers), dim: UInt32(gguf.dim), hiddenDim: UInt32(gguf.hiddenDim),
                nHeads: UInt32(gguf.nHeads), nKvHeads: UInt32(gguf.nKvHeads), headDim: UInt32(gguf.headDim),
                vocabSize: UInt32(vocabSize),
                ggufFileSize: UInt64(gguf.fileSize), ggufMtimeSec: gguf.fileMtimeSec,
                embQSO: UInt64(embQSO), embSCO: UInt64(embSCO),
                clsQSO: UInt64(clsQSO), clsSCO: UInt64(clsSCO), outNO: UInt64(outNO),
                wGlobalBytes: UInt64(wGlobalSize), wLayersBytes: UInt64(wLayersSize),
                tokBlobBytes: UInt64(blobCur),
                tokMetaBytes: UInt64(metaData.count),
                ropeFreqBase: gguf.ropeFreqBase,
                rmsEps: gguf.rmsEps,
                eosTokenId: gguf.eosTokenId,
                eotTokenId: gguf.eotTokenId,
                imStartId: gguf.imStartId,
                hasUntiedOut: hasUntiedOut ? 1 : 0,
                archFlags: (gguf.hasQKNorm ? 1 : 0) | (gguf.isInterleavedRope ? 2 : 0) | (gguf.hasQKVBias ? 4 : 0) | (gguf.embIsQ4 ? 8 : 0),
                bosTokenId: gguf.bosTokenId
            )
            hdrPage.storeBytes(of: hdr, as: WeightCacheHeader.self)
            let descStride = MemoryLayout<TurboLayerDesc>.stride
            for (l, d) in turboLayers.enumerated() {
                hdrPage.storeBytes(of: d, toByteOffset: 256 + l * descStride, as: TurboLayerDesc.self)
            }
            let okMain = writeAllFD(wfd, hdrPage, 16384)
                && writeAllFD(wfd, wGlobal, wGlobalSize)
                && writeAllFD(wfd, wLayers, wLayersSize)
                && writeAllFD(wfd, ram.advanced(by: offTokOff), vocabSize * 4)
                && writeAllFD(wfd, ram.advanced(by: offTokLen), vocabSize * 2)
                && writeAllFD(wfd, ram.advanced(by: offTokBlob), blobCur)
            let ok = okMain && metaData.withUnsafeBytes { buf in
                buf.count == 0 || writeAllFD(wfd, buf.baseAddress!, buf.count)
            }
            hdrPage.deallocate()
            close(wfd)
            if ok {
                _ = Darwin.rename(tmpPath, cachePath)
                if !opt.packOutPath.isEmpty {
                    let mb = Double(16384 + wGlobalSize + wLayersSize + vocabSize * 6 + blobCur + metaData.count) / (1024.0 * 1024.0)
                    print(String(format: "[turbo-vmm] Packed standalone %@ -> %@ (%.1f MiB)", opt.useQ4 ? "Q4M3" : "Q8M3", cachePath, mb))
                    exit(0)
                }
            } else {
                _ = Darwin.unlink(tmpPath)
                if !opt.packOutPath.isEmpty { exit(1) }
            }
        }
    }
}

let tRep1 = DispatchTime.now().uptimeNanoseconds

// Stage bare-metal ARM64 kernel, parallel RoPE, & ModelDesc in Guest RAM
let kfd = open(opt.kernelPath, O_RDONLY)
guard kfd >= 0 else { perror("open(\(opt.kernelPath))"); exit(1) }
var kst = stat(); fstat(kfd, &kst)
let kernelBytes = read(kfd, ram.advanced(by: offKernel), Int(kst.st_size))
close(kfd)

let halfDim = gguf.headDim / 2
let cosPtr = ram.advanced(by: offRopeCos).assumingMemoryBound(to: Float.self)
let sinPtr = ram.advanced(by: offRopeSin).assumingMemoryBound(to: Float.self)
let invFreq: [Double] = (0..<halfDim).map { j in
    pow(gguf.ropeFreqBase, -Double(2 * j) / Double(gguf.headDim))
}
let ropeBlocks = (opt.maxSeqLen + 511) / 512
DispatchQueue.concurrentPerform(iterations: ropeBlocks) { blk in
    let pStart = blk * 512
    let pEnd   = min(opt.maxSeqLen, pStart + 512)
    for pos in pStart..<pEnd {
        let base = pos * halfDim
        let p = Double(pos)
        for j in 0..<halfDim {
            let a = p * invFreq[j]
            cosPtr[base + j] = Float(cos(a))
            sinPtr[base + j] = Float(sin(a))
        }
    }
}

// Optional Zero-Copy EAGLE-3 Neural Draft Head Loader + Separate 1e6 RoPE Table
var eagleHdrLoaded: Eagle3CacheHeader? = nil
var eagleWeightsPtr: UnsafeMutableRawPointer? = nil
var eagleWeightsLen = 0
var eagleKMem: UnsafeMutableRawPointer? = nil
var eagleVMem: UnsafeMutableRawPointer? = nil
var eagleKVBytes = 0

if opt.useEagle {
    let efd = open(opt.eagleCachePath, O_RDWR)
    guard efd >= 0 else {
        fputs("[turbo-vmm error] Cannot open EAGLE-3 cache '\(opt.eagleCachePath)'. Pass a valid path via --eagle-cache.\n", stderr)
        exit(1)
    }
    var est = stat(); fstat(efd, &est)
    let ehPage = UnsafeMutableRawPointer.allocate(byteCount: 16384, alignment: 16384)
    guard est.st_size >= 16384 && preadAllFD(efd, ehPage, 16384, 0) else {
        fputs("[turbo-vmm error] Corrupt EAGLE-3 cache header in '\(opt.eagleCachePath)'\n", stderr)
        exit(1)
    }
    let eh = ehPage.load(as: Eagle3CacheHeader.self)
    ehPage.deallocate()
    guard eh.magic == 0x5631_334C_4741_454D && Int(est.st_size) >= 16384 + Int(eh.payloadBytes) else {
        fputs("[turbo-vmm error] Invalid EAGLE-3 cache magic or truncated payload\n", stderr)
        exit(1)
    }
    eagleWeightsLen = Int(eh.payloadBytes)
    let emap = mmap(nil, eagleWeightsLen, PROT_READ | PROT_WRITE, MAP_SHARED, efd, off_t(16384))
    close(efd)
    guard emap != MAP_FAILED, let ep = emap else { perror("mmap eagle"); exit(1) }
    eagleWeightsPtr = ep
    eagleHdrLoaded  = eh

    // Allocate 1-layer FP16 KV cache for EAGLE-3 (+64 extra slots for frontier scratch)
    eagleKVBytes = alignUp((opt.maxSeqLen + 64) * kvDim * 2, 16384)
    eagleKMem = allocAligned(eagleKVBytes)
    eagleVMem = allocAligned(eagleKVBytes)

    // Precompute EAGLE-3 RoPE (rope_theta = 1,000,000.0 vs target 5,000,000.0!)
    let eCosPtr = ram.advanced(by: offEagleCos).assumingMemoryBound(to: Float.self)
    let eSinPtr = ram.advanced(by: offEagleSin).assumingMemoryBound(to: Float.self)
    let eBase   = Double(eh.ropeTheta)
    let eInvFreq: [Double] = (0..<halfDim).map { j in
        pow(eBase, -Double(2 * j) / Double(gguf.headDim))
    }
    let eMaxPos = opt.maxSeqLen + 32
    let eBlocks = (eMaxPos + 511) / 512
    DispatchQueue.concurrentPerform(iterations: eBlocks) { blk in
        let pStart = blk * 512
        let pEnd   = min(eMaxPos, pStart + 512)
        for pos in pStart..<pEnd {
            let base = pos * halfDim
            let p = Double(pos)
            for j in 0..<halfDim {
                let a = p * eInvFreq[j]
                eCosPtr[base + j] = Float(cos(a))
                eSinPtr[base + j] = Float(sin(a))
            }
        }
    }
}

let tokBlobStartGPA = ramGpaBase + UInt64(offTokBlob)
let tokBlobEndGPA   = tokBlobStartGPA + UInt64(blobCur)

func st64(_ base: UnsafeMutableRawPointer, _ off: Int, _ val: UInt64) {
    base.storeBytes(of: val, toByteOffset: off, as: UInt64.self)
}
let md = ram.advanced(by: offModelDesc)
st64(md, 0x00, UInt64(gguf.dim))
st64(md, 0x08, UInt64(gguf.hiddenDim))
st64(md, 0x10, UInt64(gguf.nLayers))
st64(md, 0x18, UInt64(gguf.nHeads))
st64(md, 0x20, UInt64(gguf.nKvHeads))
st64(md, 0x28, UInt64(gguf.headDim))
st64(md, 0x30, UInt64(qDim))
st64(md, 0x38, UInt64(kvDim))
st64(md, 0x40, UInt64(gguf.nHeads / gguf.nKvHeads))
st64(md, 0x48, UInt64(vocabSize))
st64(md, 0x50, UInt64(opt.maxSeqLen))
md.storeBytes(of: gguf.rmsEps.bitPattern, toByteOffset: 0x58, as: UInt32.self)

let actGPA = ramGpaBase + UInt64(offActBase)
st64(md, 0xE0,  actGPA + UInt64(actOffLogits))
st64(md, 0x108, ramGpaBase + UInt64(offTokOff))
st64(md, 0x110, ramGpaBase + UInt64(offTokLen))
st64(md, 0x118, ramGpaBase + UInt64(offTokBlob))
st64(md, 0x120, ramGpaBase + UInt64(offSmpMbox))
st64(md, 0x138, actGPA + UInt64(actOffNumBuf))

let engine = TurboMetalEngine(
    ramPtr: ram, ramLen: ramSize,
    globalPtr: wGlobal, globalLen: wGlobalSize,
    layersPtr: wLayers, layersLen: wLayersSize,
    kPtr: kMem, vPtr: vMem, kvBytesPerHalf: kvBytesPerHalf,
    embQSOff: embQSO, embSCOff: embSCO, clsQSOff: clsQSO, clsSCOff: clsSCO,
    outNormOff: outNO, layers: turboLayers, gguf: gguf, maxSeqLen: opt.maxSeqLen,
    useQ4: opt.useQ4, useAMX: opt.useAMX, kvQ8: opt.kvQ8, kvQ8ScOffBytes: kvQ8ScOffBytes,
    eagleHdr: eagleHdrLoaded,
    eaglePtr: eagleWeightsPtr, eagleLen: eagleWeightsLen,
    eagleKPtr: eagleKMem, eagleVPtr: eagleVMem, eagleKVBytes: eagleKVBytes
)

let bootCfg = ram.advanced(by: offBootCfg)
let seedVal = opt.seed != 0 ? opt.seed : UInt64.random(in: 1...UInt64.max)
var activeTemperature = opt.temperature
let isPersistentLoop = opt.interactive || opt.serveMode

bootCfg.storeBytes(of: seedVal, toByteOffset: 0x00, as: UInt64.self)
bootCfg.storeBytes(of: activeTemperature.bitPattern, toByteOffset: 0x08, as: UInt32.self)
bootCfg.storeBytes(of: opt.serveMode ? UInt32(1) : opt.maxNewTokens, toByteOffset: 0x0C, as: UInt32.self)
bootCfg.storeBytes(of: UInt32(isPersistentLoop ? 1 : 0), toByteOffset: 0x10, as: UInt32.self)
bootCfg.storeBytes(of: UInt32(1), toByteOffset: 0x14, as: UInt32.self)
bootCfg.storeBytes(of: gguf.eosTokenId, toByteOffset: 0x18, as: UInt32.self)
bootCfg.storeBytes(of: gguf.eotTokenId, toByteOffset: 0x1C, as: UInt32.self)
bootCfg.storeBytes(of: UInt32(1), toByteOffset: 0x24, as: UInt32.self) // CFG_USE_METAL = 1

let largePromptPtr = ram.advanced(by: offPromptBuf).assumingMemoryBound(to: UInt32.self)
let guestDecodeSlotPtr = bootCfg.advanced(by: 0x1000).assumingMemoryBound(to: UInt32.self)
var pendingPrefill = true
var serveWarmupActive = opt.serveMode

if opt.serveMode {
    // 1-token silent GPU PSO + EL1 MMU warmup so the guest parks at `hvc #2` ready for instant requests!
    largePromptPtr[0] = gguf.imStartId
    guestDecodeSlotPtr[0] = gguf.imStartId
    bootCfg.storeBytes(of: UInt32(1), toByteOffset: 0x20, as: UInt32.self)
} else {
    let initialPromptIDs = gguf.encodeChatTurn(userText: opt.prompt, systemText: opt.systemPrompt, isFirstTurn: true)
    bootCfg.storeBytes(of: UInt32(initialPromptIDs.count), toByteOffset: 0x20, as: UInt32.self)
    for (idx, tid) in initialPromptIDs.enumerated() { largePromptPtr[idx] = tid }
    if !initialPromptIDs.isEmpty { guestDecodeSlotPtr[0] = initialPromptIDs[0] }
}

// Map Guest RAM into Hypervisor.framework and boot bare-metal EL1!
let tVM0 = DispatchTime.now().uptimeNanoseconds
checkHV(hv_vm_create(nil), "hv_vm_create")
checkHV(hv_vm_map(ram, ramGpaBase, ramSize, hv_memory_flags_t(HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC)), "hv_vm_map")
var vcpu: hv_vcpu_t = 0
var exitPtr: UnsafeMutablePointer<hv_vcpu_exit_t>? = nil
checkHV(hv_vcpu_create(&vcpu, &exitPtr, nil), "hv_vcpu_create")
checkHV(hv_vcpu_set_reg(vcpu, HV_REG_CPSR, 0x3c5), "set CPSR")
checkHV(hv_vcpu_set_reg(vcpu, HV_REG_PC, ramGpaBase), "set PC")
let tVM1 = DispatchTime.now().uptimeNanoseconds

let wModeStr  = opt.useQ4 ? "Q4M3" : "Q8M3"
let wSrcStr   = loadedFromMmapCache ? (engine.zeroCopyWeights ? "mmap-zerocopy" : "mmap-cached") : "repack+cache"
let kvModeStr = opt.kvQ8 ? "Q8_0" : "FP16"
let kvGiB     = Double(kvBytesPerHalf * 2) / (1024.0 * 1024.0 * 1024.0)
let wGiB      = Double(wGlobalSize + wLayersSize) / (1024.0 * 1024.0 * 1024.0)
let specTag   = opt.useEagle ? String(format: " + EAGLE3-Tree%d(d=%d, w=%d, %.0fMiB)", opt.eagleTreeSize, opt.eagleSteps, opt.eagleWidth, Double(eagleWeightsLen) / 1048576.0)
                             : (opt.speculative ? " + SpecPLD" : "")
let bannerMsg = String(format: "[turbo-vmm] Kernel: %d B | %@ (%.2f GiB %@: %.1f ms) | KV: %@ (ctx %d, %.2f GiB) | Boot: %.0f ms | GPU: %@ (6 disp/layer%@)",
                       kernelBytes, wModeStr, wGiB, wSrcStr, Double(tRep1 - tRep0) / 1_000_000.0,
                       kvModeStr, opt.maxSeqLen, kvGiB, Double(tVM1 - tBootStartNs) / 1_000_000.0,
                       engine.device.name, specTag)
if opt.serveMode {
    fputs(bannerMsg + "\n", stderr)
} else {
    print(bannerMsg); fflush(stdout)
}

let sessionQueue = SessionQueue()
var activeSession: ChatTurnSession? = nil
if opt.serveMode {
    startHTTPListener(host: opt.serveHost, port: opt.servePort, defaultModel: opt.modelAlias,
                      defaultMaxToks: 4096, queue: sessionQueue)
    fputs("[serve] OpenAI API listening on http://\(opt.serveHost):\(opt.servePort)/v1 (model: \(opt.modelAlias))\n", stderr)
}

// ----------------------------------------------------------------------------
// Stateful KV-Cache Prefix Tracker + EAGLE-3 / N-Gram Speculative Decoding
// ----------------------------------------------------------------------------
var kvValidTokens: [UInt32] = []
var contextTokens: [UInt32] = []
var specQueue: [UInt32] = []
var specDraftedTotal = 0
var specAcceptedTotal = 0
var eagleVerifyCycles = 0
var eagleEmittedTokens = 0

func recordKVRange(startPos: Int, tokens: ArraySlice<UInt32>) {
    if kvValidTokens.count > startPos {
        kvValidTokens.removeSubrange(startPos...)
    }
    kvValidTokens.append(contentsOf: tokens)
}

func argmaxLogits(slot: Int) -> UInt32 {
    let ptr = ram.advanced(by: offActBase + actOffLogits + slot * vocabSize * 4).assumingMemoryBound(to: Float.self)
    var bestVal = ptr[0]
    var bestIdx: UInt32 = 0
    for i in 1..<vocabSize {
        let v = ptr[i]
        if v > bestVal { bestVal = v; bestIdx = UInt32(i) }
    }
    return bestIdx
}

func writeSingleHotLogit(token: UInt32) {
    let ptr = ram.advanced(by: offActBase + actOffLogits).assumingMemoryBound(to: Float.self)
    memset(ptr, 0, vocabSize * 4)
    ptr[Int(token)] = 100.0
}

func draftFromNgram(maxK: Int = 3, minGram: Int = 3) -> [UInt32] {
    let hist = contextTokens
    let n = hist.count
    if n < 6 { return [] }

    let grams = (minGram >= 4) ? [5, 4] : [4, 3]
    for gramLen in grams {
        if n <= gramLen { continue }
        let suffix = Array(hist[(n - gramLen)..<n])
        var idx = n - gramLen - 1
        while idx >= 0 {
            var match = true
            for k in 0..<gramLen {
                if hist[idx + k] != suffix[k] { match = false; break }
            }
            if match {
                let startCont = idx + gramLen
                let avail = min(maxK, (n - 1) - startCont)
                if avail > 0 {
                    return Array(hist[startCont..<(startCont + avail)])
                }
            }
            if idx == 0 { break }
            idx -= 1
        }
    }
    return []
}

let specTokPtr = ram.advanced(by: offSpecBuf).assumingMemoryBound(to: UInt32.self)

vcpuLoop: while true {
    checkHV(hv_vcpu_run(vcpu), "hv_vcpu_run")
    let ex = exitPtr!.pointee
    if ex.reason == HV_EXIT_REASON_EXCEPTION {
        let ec  = (ex.exception.syndrome >> 26) & 0x3F
        let imm = ex.exception.syndrome & 0xFFFF
        if ec == 0x16 {
            switch imm {
            case 0: break vcpuLoop
            case 1:
                var gpa: UInt64 = 0; var len: UInt64 = 0
                hv_vcpu_get_reg(vcpu, HV_REG_X0, &gpa)
                hv_vcpu_get_reg(vcpu, HV_REG_X1, &len)
                guard gpa >= ramGpaBase && (gpa + len) <= (ramGpaBase + UInt64(ramSize)) && len > 0 else { break }
                let hostPtr = ram.advanced(by: Int(gpa - ramGpaBase))

                if opt.serveMode {
                    if serveWarmupActive { break }
                    let isModelToken = (gpa >= tokBlobStartGPA && (gpa + len) <= tokBlobEndGPA)
                    if isModelToken, let sess = activeSession {
                        sess.onTokenBytes(hostPtr, count: Int(len))
                        if sess.clientDisconnected {
                            // Immediately abort bare-metal decode loop on client disconnect (`Esc` in pi.dev)
                            bootCfg.storeBytes(of: UInt32(1), toByteOffset: 0x0C, as: UInt32.self)
                        }
                    } else if !isModelToken {
                        fwrite(hostPtr, 1, Int(len), stderr)
                        fflush(stderr)
                    }
                } else {
                    fwrite(hostPtr, 1, Int(len), stdout)
                    fflush(stdout)
                }

            case 2:
                if opt.serveMode {
                    if serveWarmupActive {
                        serveWarmupActive = false
                        kvValidTokens.removeAll()
                        contextTokens.removeAll()
                        specQueue.removeAll()
                        engine.pendingCompact = nil
                        engine.eaglePendingCount = 0
                        engine.eagleKVValidLen = 0
                        fputs("[serve] Bare-metal EL1 guest + Metal Q8M3 pipelines warmed up and parked at hvc #2.\n", stderr)
                    } else if let prev = activeSession {
                        if opt.useEagle && eagleVerifyCycles > 0 {
                            let tau = Double(eagleEmittedTokens) / Double(eagleVerifyCycles)
                            fputs(String(format: "[eagle3] cycles=%d emitted=%d tau=%.2f tok/step\n",
                                         eagleVerifyCycles, eagleEmittedTokens, tau), stderr)
                            eagleVerifyCycles = 0
                            eagleEmittedTokens = 0
                        }
                        prev.finish()
                        activeSession = nil
                    }

                    // Park until next OpenAI `/v1/chat/completions` or `/v1/embeddings` request arrives
                    var sess = sessionQueue.dequeue()
                    while !sess.embedInputs.isEmpty {
                        var totalToks = 0
                        var dataItems: [String] = []
                        dataItems.reserveCapacity(sess.embedInputs.count)
                        for (idx, text) in sess.embedInputs.enumerated() {
                            var ids = gguf.encodeText(text)
                            if ids.isEmpty { ids = [gguf.bosTokenId] }
                            let maxAllowed = max(1, opt.maxSeqLen - 8)
                            if ids.count > maxAllowed { ids = Array(ids.prefix(maxAllowed)) }
                            totalToks += ids.count
                            for (i, tid) in ids.enumerated() { largePromptPtr[i] = tid }
                            let vec = engine.runEmbed(tokBufOffset: offPromptBuf, count: ids.count)
                            let vecStr = vec.map { String(format: "%.6f", $0) }.joined(separator: ",")
                            dataItems.append("{\"object\":\"embedding\",\"index\":\(idx),\"embedding\":[\(vecStr)]}")
                        }
                        kvValidTokens.removeAll()
                        engine.eagleKVValidLen = 0
                        let body = "{\"object\":\"list\",\"data\":[\(dataItems.joined(separator: ","))],\"model\":\(jsonStringLiteral(sess.modelName)),\"usage\":{\"prompt_tokens\":\(totalToks),\"total_tokens\":\(totalToks)}}"
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n"
                        _ = sendAll(sess.clientFD, hdr + body)
                        Darwin.close(sess.clientFD)
                        sess = sessionQueue.dequeue()
                    }
                    activeSession = sess
                    specQueue.removeAll()

                    var fullIDs = gguf.encodeOpenAIChat(messages: sess.messages, toolsJSON: sess.toolsJSON)
                    let maxPromptAllowed = max(64, opt.maxSeqLen - 256)
                    if fullIDs.count > maxPromptAllowed {
                        fullIDs = Array(fullIDs.suffix(maxPromptAllowed))
                    }

                    // Match longest valid prefix already present in our KV-cache!
                    var common = 0
                    let maxMatch = min(kvValidTokens.count, max(0, fullIDs.count - 1))
                    while common < maxMatch && kvValidTokens[common] == fullIDs[common] {
                        common += 1
                    }
                    if opt.useEagle && common > 0 {
                        common = min(common - 1, engine.eagleKVValidLen)
                    }
                    let delta = Array(fullIDs[common...])

                    sess.promptTokensCount = fullIDs.count
                    sess.cachedPrefixCount = common

                    activeTemperature = sess.temperature ?? opt.temperature
                    let roomLeft = UInt32(max(1, opt.maxSeqLen - fullIDs.count - 1))
                    let effectiveMaxNew = min(sess.maxTokens, roomLeft)
                    bootCfg.storeBytes(of: activeTemperature.bitPattern, toByteOffset: 0x08, as: UInt32.self)
                    bootCfg.storeBytes(of: effectiveMaxNew, toByteOffset: 0x0C, as: UInt32.self)

                    engine.syncPendingEaglePrefill()
                    for (idx, tid) in delta.enumerated() { largePromptPtr[idx] = tid }
                    guestDecodeSlotPtr[0] = delta[0]
                    pendingPrefill = true

                    // Seed N-gram speculative history with cached prefix (`hvc #4` will append `delta`)
                    contextTokens = Array(fullIDs[0..<common])

                    // Rewind/advance bare-metal EL1 `x20` (`pos`) to `common` and return `delta.count` in `x0`!
                    checkHV(hv_vcpu_set_reg(vcpu, HV_REG_X20, UInt64(common)), "set X20 prefix pos")
                    checkHV(hv_vcpu_set_reg(vcpu, HV_REG_X0, UInt64(delta.count)), "set X0 delta count")
                } else {
                    var currentPos: UInt64 = 0
                    hv_vcpu_get_reg(vcpu, HV_REG_X0, &currentPos)
                    fputs("\nqwen3-turbo> ", stdout); fflush(stdout)
                    guard let line = readLine(strippingNewline: true) else {
                        hv_vcpu_set_reg(vcpu, HV_REG_X0, 0); continue
                    }
                    let t = line.trimmingCharacters(in: .whitespaces)
                    if t.isEmpty || t == "quit" || t == "exit" {
                        hv_vcpu_set_reg(vcpu, HV_REG_X0, 0); continue
                    }
                    specQueue.removeAll()
                    if currentPos == 0 {
                        contextTokens.removeAll(); kvValidTokens.removeAll()
                        engine.eaglePendingCount = 0; engine.eagleKVValidLen = 0
                    }
                    let turnIDs = gguf.encodeChatTurn(userText: line, systemText: opt.systemPrompt, isFirstTurn: currentPos == 0)
                    for (idx, tid) in turnIDs.enumerated() { largePromptPtr[idx] = tid }
                    if !turnIDs.isEmpty { guestDecodeSlotPtr[0] = turnIDs[0] }
                    pendingPrefill = true
                    hv_vcpu_set_reg(vcpu, HV_REG_X0, UInt64(turnIDs.count))
                }

            case 4:
                var tokGPA: UInt64 = 0; var posU64: UInt64 = 0; var flags: UInt64 = 0
                hv_vcpu_get_reg(vcpu, HV_REG_X0, &tokGPA)
                hv_vcpu_get_reg(vcpu, HV_REG_X1, &posU64)
                hv_vcpu_get_reg(vcpu, HV_REG_X2, &flags)
                let count = Int(flags >> 1)
                let wantLogits = (flags & 1) != 0
                let pos = Int(posU64)

                if pendingPrefill {
                    pendingPrefill = false
                    let slice = UnsafeBufferPointer(start: largePromptPtr, count: count)
                    let arr = Array(slice)
                    contextTokens.append(contentsOf: arr)
                    recordKVRange(startPos: pos, tokens: arr[...])
                    specQueue.removeAll()
                    let popEagle = opt.useEagle && !serveWarmupActive && (pos <= engine.eagleKVValidLen)
                    engine.runForward(tokBufOffset: offPromptBuf, startPos: pos, totalCount: count,
                                      wantLogits: wantLogits, populateEagle: popEagle)
                } else if count > 1 || !opt.speculative || activeTemperature > 0.0 || serveWarmupActive {
                    let inOff = Int(tokGPA - ramGpaBase)
                    let inPtr = ram.advanced(by: inOff).assumingMemoryBound(to: UInt32.self)
                    let slice = Array(UnsafeBufferPointer(start: inPtr, count: count))
                    contextTokens.append(contentsOf: slice)
                    recordKVRange(startPos: pos, tokens: slice[...])
                    specQueue.removeAll()
                    engine.runForward(tokBufOffset: inOff, startPos: pos, totalCount: count, wantLogits: wantLogits)
                } else {
                    // Single-token decode step with Lossless EAGLE-3 Tree or N-Gram Speculation!
                    let inOff = Int(tokGPA - ramGpaBase)
                    let curTok = ram.advanced(by: inOff).assumingMemoryBound(to: UInt32.self)[0]
                    contextTokens.append(curTok)

                    if !specQueue.isEmpty {
                        // KV at `pos` was already verified in the previous batched sweep!
                        let nextVerified = specQueue.removeFirst()
                        writeSingleHotLogit(token: nextVerified)
                        continue
                    }

                    if engine.eagleHdr != nil && engine.eaglePendingCount > 0
                        && pos >= engine.eaglePendingCount && (pos + 24) < opt.maxSeqLen
                    {
                        let ngDraft = draftFromNgram(maxK: 4, minGram: 4)
                        let res = engine.runEagleTreeCycle(curTok: curTok, startPos: pos,
                                                           ngramDraft: ngDraft, eagleSteps: opt.eagleSteps,
                                                           treeSize: opt.eagleTreeSize, frontierWidth: opt.eagleWidth)
                        eagleVerifyCycles += 1
                        eagleEmittedTokens += 1 + res.queueToks.count
                        specDraftedTotal += opt.eagleSteps
                        specAcceptedTotal += res.queueToks.count
                        recordKVRange(startPos: pos, tokens: res.committedToks[...])
                        specQueue = res.queueToks
                        writeSingleHotLogit(token: res.firstTok)
                    } else {
                        let draft = draftFromNgram(maxK: 3)
                        if draft.isEmpty || (pos + 1 + draft.count) >= opt.maxSeqLen {
                            let one: [UInt32] = [curTok]
                            recordKVRange(startPos: pos, tokens: one[...])
                            engine.runChunk(tokBufOffset: inOff, startPos: pos, batch: 1, wantLogits: true)
                        } else {
                            let B = 1 + draft.count
                            specTokPtr[0] = curTok
                            for (i, dt) in draft.enumerated() { specTokPtr[1 + i] = dt }
                            specDraftedTotal += draft.count

                            engine.runChunk(tokBufOffset: offSpecBuf, startPos: pos, batch: B, wantLogits: true, allLogits: true)

                            let firstPred = argmaxLogits(slot: 0)
                            var accepted: [UInt32] = []
                            var matchedDraftCount = 0
                            if firstPred == draft[0] {
                                specAcceptedTotal += 1
                                matchedDraftCount = 1
                                for k in 1...draft.count {
                                    let pk = argmaxLogits(slot: k)
                                    accepted.append(pk)
                                    if k < draft.count && pk == draft[k] {
                                        specAcceptedTotal += 1
                                        matchedDraftCount += 1
                                    } else {
                                        break
                                    }
                                }
                            }
                            var validChunk: [UInt32] = [curTok]
                            if matchedDraftCount > 0 {
                                validChunk.append(contentsOf: draft.prefix(matchedDraftCount))
                            }
                            recordKVRange(startPos: pos, tokens: validChunk[...])
                            specQueue = accepted
                            writeSingleHotLogit(token: firstPred)
                        }
                    }
                }
            default: break vcpuLoop
            }
        } else {
            var pc: UInt64 = 0; hv_vcpu_get_reg(vcpu, HV_REG_PC, &pc)
            fputs(String(format: "\n[turbo-vmm] Exception EC=0x%02llx PC=0x%llx\n", ec, pc), stderr)
            break vcpuLoop
        }
    } else if ex.reason == HV_EXIT_REASON_VTIMER_ACTIVATED {
        hv_vcpu_set_vtimer_mask(vcpu, true)
    } else { break vcpuLoop }
}

if opt.useEagle && eagleVerifyCycles > 0 {
    let tau = Double(eagleEmittedTokens) / Double(eagleVerifyCycles)
    print(String(format: "[eagle3 stats] Cycles: %d | Emitted: %d | Mean tau: %.2f tok/step",
                 eagleVerifyCycles, eagleEmittedTokens, tau))
} else if opt.speculative && specDraftedTotal > 0 {
    print(String(format: "[speculative stats] Drafted: %d | Accepted: %d (%.1f%% lossless hit rate)",
                 specDraftedTotal, specAcceptedTotal, 100.0 * Double(specAcceptedTotal) / Double(specDraftedTotal)))
}
hv_vcpu_destroy(vcpu)
hv_vm_destroy()
if let ek = eagleKMem { munmap(ek, eagleKVBytes) }
if let ev = eagleVMem { munmap(ev, eagleKVBytes) }
if let ep = eagleWeightsPtr { munmap(ep, eagleWeightsLen) }
munmap(vMem, kvBytesPerHalf)
munmap(kMem, kvBytesPerHalf)
munmap(wLayers, wLayersSize)
munmap(wGlobal, wGlobalSize)
munmap(ram, ramSize)
