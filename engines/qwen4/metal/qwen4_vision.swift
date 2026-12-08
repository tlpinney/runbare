// src/qwen4_vision.swift — Lazy-loaded mmap Qwen4-VL Vision Tower (27L EXL3 6.0bpw ViT + 2x2 Merger)
// 0 bytes RAM / VRAM until the first image_url request arrives!

import Foundation
import Metal
import ImageIO
import CoreGraphics

private struct VisEntry: Decodable {
    let name: String
    let offset: Int
    let length: Int
    let kind: String
    let shape: [Int]
}

private struct VisHeader: Decodable {
    let depth: Int
    let hidden_size: Int
    let intermediate_size: Int
    let intermediate_padded: Int
    let num_heads: Int
    let patch_size: Int
    let merge_size: Int
    let num_pos_embed: Int
    let out_hidden_size: Int
    let entries: [VisEntry]
}

private struct VisEXL3 {
    let t: TensorRef
    let suh: TensorRef
    let svh: TensorRef
    let bias: TensorRef
    let N: Int
    let K: Int
}

private struct VisBlock {
    let norm1W: TensorRef, norm1B: TensorRef
    let q: VisEXL3, k: VisEXL3, v: VisEXL3, proj: VisEXL3
    let norm2W: TensorRef, norm2B: TensorRef
    let fc1: VisEXL3, fc2: VisEXL3
}

final class Qwen4VisionEncoder {
    let path: String
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let lib: MTLLibrary

    private var loaded = false
    private var fd: Int32 = -1
    private var fileSize: Int = 0
    private var mappedPtr: UnsafeMutableRawPointer? = nil
    private var weightBuf: MTLBuffer? = nil
    private var hdr: VisHeader!
    private var refs: [String: TensorRef] = [:]
    private var rawEntries: [String: VisEntry] = [:]

    private var blocks: [VisBlock] = []
    private var patchW: TensorRef!
    private var patchB: TensorRef!
    private var mergerNormW: TensorRef!
    private var mergerNormB: TensorRef!
    private var mergerFc1: VisEXL3!
    private var mergerFc2: VisEXL3!

    // Pipelines
    private var psoHadPre: MTLComputePipelineState!
    private var psoEXL3Mma64: MTLComputePipelineState!
    private var psoHadPost: MTLComputePipelineState!
    private var psoF16Ws4F32: MTLComputePipelineState!
    private var psoLayerNorm: MTLComputePipelineState!
    private var psoBiasActF16: MTLComputePipelineState!
    private var psoBiasResF32: MTLComputePipelineState!
    private var psoQkvRope2D: MTLComputePipelineState!
    private var psoSDPA: MTLComputePipelineState!

    init(path: String, device: MTLDevice, queue: MTLCommandQueue, lib: MTLLibrary) {
        self.path = path
        self.device = device
        self.queue = queue
        self.lib = lib
    }

    deinit {
        if let p = mappedPtr { munmap(p, (fileSize + 4095) & ~4095) }
        if fd >= 0 { close(fd) }
    }

    private func ensureLoaded() throws {
        if loaded { return }
        let t0 = CFAbsoluteTimeGetCurrent()
        fd = open(path, O_RDWR)
        guard fd >= 0 else {
            throw NSError(domain: "qwen4-vis", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to open vision cache: \(path)"])
        }
        var st = stat(); fstat(fd, &st)
        fileSize = Int(st.st_size)
        let aligned = (fileSize + 4095) & ~4095
        let p = mmap(nil, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        guard p != MAP_FAILED, let base = p else {
            close(fd); fd = -1
            throw NSError(domain: "qwen4-vis", code: 2, userInfo: [NSLocalizedDescriptionKey: "mmap failed for vision cache"])
        }
        mappedPtr = base

        let magic = String(bytes: Data(bytes: base, count: 7), encoding: .utf8) ?? ""
        guard magic == "QW4VIS1" else {
            throw NSError(domain: "qwen4-vis", code: 3, userInfo: [NSLocalizedDescriptionKey: "Bad vision cache magic: \(magic)"])
        }
        let jlen = Int(base.advanced(by: 12).load(as: UInt32.self))
        let jsonData = Data(bytes: base.advanced(by: 16), count: jlen)
        hdr = try JSONDecoder().decode(VisHeader.self, from: jsonData)

        guard let wb = device.makeBuffer(bytesNoCopy: base, length: aligned, options: .storageModeShared, deallocator: nil) else {
            throw NSError(domain: "qwen4-vis", code: 4, userInfo: [NSLocalizedDescriptionKey: "makeBuffer failed for vision cache"])
        }
        weightBuf = wb
        for e in hdr.entries {
            refs[e.name] = TensorRef(buf: wb, off: e.offset)
            rawEntries[e.name] = e
        }

        func ref(_ n: String) -> TensorRef { refs[n]! }
        func exl3(_ prefix: String) -> VisEXL3 {
            let e = rawEntries["\(prefix).t"]!
            return VisEXL3(t: ref("\(prefix).t"), suh: ref("\(prefix).suh"), svh: ref("\(prefix).svh"),
                           bias: ref("\(prefix).bias"), N: e.shape[0], K: e.shape[1])
        }

        patchW = ref("patch_embed.weight")
        patchB = ref("patch_embed.bias")
        blocks = (0..<hdr.depth).map { l in
            let o = "blocks.\(l)"
            return VisBlock(
                norm1W: ref("\(o).norm1.weight"), norm1B: ref("\(o).norm1.bias"),
                q: exl3("\(o).attn.q"), k: exl3("\(o).attn.k"), v: exl3("\(o).attn.v"), proj: exl3("\(o).attn.proj"),
                norm2W: ref("\(o).norm2.weight"), norm2B: ref("\(o).norm2.bias"),
                fc1: exl3("\(o).mlp.fc1"), fc2: exl3("\(o).mlp.fc2")
            )
        }
        mergerNormW = ref("merger.norm.weight")
        mergerNormB = ref("merger.norm.bias")
        mergerFc1 = exl3("merger.fc1")
        mergerFc2 = exl3("merger.fc2")

        func mk(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "qwen4-vis", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing kernel: \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        psoHadPre     = try mk("k_had128_pre")
        psoEXL3Mma64  = try mk("k_exl3_mma64")
        psoHadPost    = try mk("k_had128_post")
        psoF16Ws4F32  = try mk("k_f16_ws4_f32")
        psoLayerNorm  = try mk("k_vit_layernorm")
        psoBiasActF16 = try mk("k_vit_bias_act_f16")
        psoBiasResF32 = try mk("k_vit_bias_res_f32")
        psoQkvRope2D  = try mk("k_vit_qkv_bias_rope2d")
        psoSDPA       = try mk("k_vit_sdpa")

        loaded = true
        let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        fputs(String(format: "[qwen4-vis] Lazy-loaded %dL ViT sidecar (%.1f MiB) in %.1f ms\n",
                     hdr.depth, Double(fileSize) / (1024.0 * 1024.0), ms), stderr)
        fflush(stderr)
    }

    private func decodeImageData(from urlOrData: String) throws -> Data {
        if urlOrData.hasPrefix("data:") {
            guard let comma = urlOrData.firstIndex(of: ",") else {
                throw NSError(domain: "qwen4-vis", code: 10, userInfo: [NSLocalizedDescriptionKey: "Invalid data URI"])
            }
            let b64 = String(urlOrData[urlOrData.index(after: comma)...])
            guard let d = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) else {
                throw NSError(domain: "qwen4-vis", code: 11, userInfo: [NSLocalizedDescriptionKey: "Invalid base64 image data"])
            }
            return d
        }
        let pathStr = urlOrData.hasPrefix("file://") ? (URL(string: urlOrData)?.path ?? urlOrData) : urlOrData
        return try Data(contentsOf: URL(fileURLWithPath: pathStr))
    }

    // Encode image URL/data-URI -> (FP16 embeddings [nTokens * 2048], nTokens)
    func encodeImage(_ urlOrData: String, maxPixels: Int = 512 * 512) throws -> (embHalf: [UInt16], nTokens: Int) {
        try ensureLoaded()
        let t0 = CFAbsoluteTimeGetCurrent()
        let imgData = try decodeImageData(from: urlOrData)

        guard let src = CGImageSourceCreateWithData(imgData as CFData, nil),
              let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "qwen4-vis", code: 12, userInfo: [NSLocalizedDescriptionKey: "Unsupported or corrupt image"])
        }

        let ps = hdr.patch_size     // 16
        let ms = hdr.merge_size     // 2
        let factor = ps * ms        // 32
        var targetW = cgImg.width
        var targetH = cgImg.height
        let pix = Double(targetW * targetH)
        if pix > Double(maxPixels) {
            let scale = sqrt(Double(maxPixels) / pix)
            targetW = Int(round(Double(targetW) * scale))
            targetH = Int(round(Double(targetH) * scale))
        }
        targetW = max(factor, ((targetW + factor / 2) / factor) * factor)
        targetH = max(factor, ((targetH + factor / 2) / factor) * factor)

        // Render resized RGB8 via CoreGraphics
        let bytesPerRow = targetW * 4
        var rgba = [UInt8](repeating: 0, count: targetH * bytesPerRow)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: targetW, height: targetH, bitsPerComponent: 8,
            bytesPerRow: bytesPerRow, space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw NSError(domain: "qwen4-vis", code: 13, userInfo: [NSLocalizedDescriptionKey: "CGContext creation failed"])
        }
        ctx.interpolationQuality = .high
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: targetW, height: targetH))

        let gh = targetH / ps
        let gw = targetW / ps
        let nPatches = gh * gw
        let nMerged = nPatches / (ms * ms)
        let Hv = hdr.hidden_size            // 1152
        let Iv = hdr.intermediate_padded    // 4352
        let IvAct = hdr.intermediate_size   // 4304
        let nHeads = hdr.num_heads          // 16
        let hd = Hv / nHeads                // 72
        let halfHd = hd / 2                 // 36
        let patchDim = 3 * 2 * ps * ps      // 1536

        func alloc(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: max(256, (bytes + 255) & ~255), options: .storageModeShared)!
        }

        // Build patches in 2x2 merge-block order: [nPatches, 3, 2, 16, 16] half
        // Normalized: (px/255 - 0.5) / 0.5 = px * (2/255) - 1.0
        let bufPatches = alloc(nPatches * patchDim * 2)
        let pOut = bufPatches.contents().bindMemory(to: UInt16.self, capacity: nPatches * patchDim)
        let bufCos = alloc(nPatches * halfHd * 4)
        let bufSin = alloc(nPatches * halfHd * 4)
        let cosP = bufCos.contents().bindMemory(to: Float.self, capacity: nPatches * halfHd)
        let sinP = bufSin.contents().bindMemory(to: Float.self, capacity: nPatches * halfHd)

        // Precompute 2D RoPE inverse frequencies (18 dims for h, 18 dims for w, theta=10000)
        let dimHalf = halfHd / 2 // 18
        var invFreq = [Float](repeating: 0, count: dimHalf)
        for i in 0..<dimHalf {
            invFreq[i] = powf(10000.0, -Float(2 * i) / Float(halfHd))
        }

        let normScale: Float = 2.0 / 255.0
        var patchIdx = 0
        var patchCoords: [(y: Int, x: Int)] = []
        patchCoords.reserveCapacity(nPatches)
        for bh in 0..<(gh / ms) {
            for bw in 0..<(gw / ms) {
                for mh in 0..<ms {
                    for mw in 0..<ms {
                        let py = bh * ms + mh
                        let px = bw * ms + mw
                        patchCoords.append((py, px))
                        let baseOut = patchIdx * patchDim
                        // Layout matching patch_embed.proj.weight [1152, 3, 2, 16, 16]: (c, t=0..1, dy, dx)
                        for c in 0..<3 {
                            for dy in 0..<ps {
                                let imgY = py * ps + dy
                                let rowOff = imgY * bytesPerRow
                                for dx in 0..<ps {
                                    let imgX = px * ps + dx
                                    let val = Float(rgba[rowOff + imgX * 4 + c]) * normScale - 1.0
                                    let h16 = Float16(val).bitPattern
                                    let spatial = dy * ps + dx
                                    pOut[baseOut + (c * 2 + 0) * 256 + spatial] = h16
                                    pOut[baseOut + (c * 2 + 1) * 256 + spatial] = h16
                                }
                            }
                        }
                        let rBase = patchIdx * halfHd
                        for i in 0..<dimHalf {
                            let ah = Float(py) * invFreq[i]
                            let aw = Float(px) * invFreq[i]
                            cosP[rBase + i] = cosf(ah);           sinP[rBase + i] = sinf(ah)
                            cosP[rBase + dimHalf + i] = cosf(aw); sinP[rBase + dimHalf + i] = sinf(aw)
                        }
                        patchIdx += 1
                    }
                }
            }
        }

        // Bilinearly interpolate pos_embed.weight [48, 48, 1152] + patch_embed.bias into bufX [nPatches, 1152] float
        let bufX = alloc(nPatches * Hv * 4)
        let xPtr = bufX.contents().bindMemory(to: Float.self, capacity: nPatches * Hv)
        let posGrid = Int(round(sqrt(Double(hdr.num_pos_embed)))) // 48
        let posEntry = rawEntries["pos_embed.weight"]!
        let posW = mappedPtr!.advanced(by: posEntry.offset).assumingMemoryBound(to: Float.self)
        let biasEntry = rawEntries["patch_embed.bias"]!
        let patchBPtr = mappedPtr!.advanced(by: biasEntry.offset).assumingMemoryBound(to: Float.self)

        for pIdx in 0..<nPatches {
            let (py, px) = patchCoords[pIdx]
            let fy = gh > 1 ? Float(py) * Float(posGrid - 1) / Float(gh - 1) : 0.0
            let fx = gw > 1 ? Float(px) * Float(posGrid - 1) / Float(gw - 1) : 0.0
            let y0 = min(posGrid - 1, Int(floor(fy)))
            let x0 = min(posGrid - 1, Int(floor(fx)))
            let y1 = min(posGrid - 1, y0 + 1)
            let x1 = min(posGrid - 1, x0 + 1)
            let wy = fy - Float(y0), wx = fx - Float(x0)
            let w00 = (1 - wy) * (1 - wx), w01 = (1 - wy) * wx
            let w10 = wy * (1 - wx),       w11 = wy * wx
            let r00 = (y0 * posGrid + x0) * Hv
            let r01 = (y0 * posGrid + x1) * Hv
            let r10 = (y1 * posGrid + x0) * Hv
            let r11 = (y1 * posGrid + x1) * Hv
            let dst = pIdx * Hv
            for d in 0..<Hv {
                xPtr[dst + d] = patchBPtr[d]
                    + w00 * posW[r00 + d] + w01 * posW[r01 + d]
                    + w10 * posW[r10 + d] + w11 * posW[r11 + d]
            }
        }

        // Scratch Metal buffers (released immediately when encodeImage returns!)
        let bufPatchOut = alloc(nPatches * Hv * 4)
        let bufNorm     = alloc(nPatches * Hv * 2)
        let bufQ        = alloc(nPatches * Hv * 4)
        let bufK        = alloc(nPatches * Hv * 4)
        let bufV        = alloc(nPatches * Hv * 4)
        let bufAttnOut  = alloc(nPatches * Hv * 2)
        let bufProjOut  = alloc(nPatches * Hv * 4)
        let bufFc1Out   = alloc(nPatches * Iv * 4)
        let bufFc1Act   = alloc(nPatches * Iv * 2)
        let bufXh       = alloc(max(nPatches * Iv, nMerged * 4608) * 2)
        let bufYraw     = alloc(max(nPatches * Iv, nMerged * 4608) * 4)
        let bufMerg1    = alloc(nMerged * 4608 * 4)
        let bufMergAct  = alloc(nMerged * 4608 * 2)
        let bufMergOut  = alloc(nMerged * hdr.out_hidden_size * 4)
        let bufFinalF16 = alloc(nMerged * hdr.out_hidden_size * 2)

        func bind(_ enc: MTLComputeCommandEncoder, _ r: TensorRef, _ idx: Int) {
            enc.setBuffer(r.buf, offset: r.off, index: idx)
        }

        func encVisEXL3(_ enc: MTLComputeCommandEncoder, _ lin: VisEXL3, x: MTLBuffer, y: MTLBuffer, B: Int) {
            var uB = UInt32(B), uN = UInt32(lin.N), uK = UInt32(lin.K)
            var uMode: UInt32 = 4, uCol0: UInt32 = 0, uAdd0: UInt32 = 0
            enc.setComputePipelineState(psoHadPre)
            enc.setBuffer(x, offset: 0, index: 0)
            bind(enc, lin.suh, 1)
            enc.setBuffer(bufXh, offset: 0, index: 2)
            enc.setBytes(&uK, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: lin.K / 128, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            enc.setComputePipelineState(psoEXL3Mma64)
            bind(enc, lin.t, 0)
            enc.setBuffer(bufXh, offset: 0, index: 1)
            enc.setBuffer(bufYraw, offset: 0, index: 2)
            enc.setBytes(&uB, length: 4, index: 3)
            enc.setBytes(&uN, length: 4, index: 4)
            enc.setBytes(&uK, length: 4, index: 5)
            enc.setBytes(&uMode, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (B + 63) / 64, height: lin.N / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(psoHadPost)
            enc.setBuffer(bufYraw, offset: 0, index: 0)
            bind(enc, lin.svh, 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&uN, length: 4, index: 3)
            enc.setBytes(&uN, length: 4, index: 4)
            enc.setBytes(&uCol0, length: 4, index: 5)
            enc.setBytes(&uAdd0, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: lin.N / 128, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!

        // 1. Patch embed matmul: [nPatches, 1536] x [1152, 1536]^T -> bufPatchOut, then add into bufX (which already has bias+posEmbed)
        var uNP = UInt32(nPatches), uHv = UInt32(Hv), uPD = UInt32(patchDim)
        var uCol0: UInt32 = 0, uAct0: UInt32 = 0, uAct1: UInt32 = 1
        var fOne: Float = 1.0, eps: Float = 1e-6
        enc.setComputePipelineState(psoF16Ws4F32)
        bind(enc, patchW, 0)
        enc.setBuffer(bufPatches, offset: 0, index: 1)
        enc.setBuffer(bufPatchOut, offset: 0, index: 2)
        enc.setBytes(&uNP, length: 4, index: 3)
        enc.setBytes(&uHv, length: 4, index: 4)
        enc.setBytes(&uPD, length: 4, index: 5)
        enc.setBytes(&uHv, length: 4, index: 6)
        enc.setBytes(&uCol0, length: 4, index: 7)
        enc.setBytes(&fOne, length: 4, index: 8)
        enc.setBytes(&uAct0, length: 4, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: (Hv + 3) / 4, height: (nPatches + 3) / 4, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // Add bufPatchOut into bufX (using a zero bias buffer via k_vit_bias_res_f32? Even simpler: zero-init bufZero[Hv]!)
        let bufZero = alloc(max(Hv, hdr.out_hidden_size) * 4)
        memset(bufZero.contents(), 0, bufZero.length)
        enc.setComputePipelineState(psoBiasResF32)
        enc.setBuffer(bufPatchOut, offset: 0, index: 0)
        enc.setBuffer(bufZero, offset: 0, index: 1)
        enc.setBuffer(bufX, offset: 0, index: 2)
        enc.setBytes(&uHv, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: Hv, height: nPatches, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2. 27 Transformer Blocks
        var uNH = UInt32(nHeads), uHD = UInt32(hd), uIv = UInt32(Iv), uIvAct = UInt32(IvAct)
        for blk in blocks {
            // norm1
            enc.setComputePipelineState(psoLayerNorm)
            enc.setBuffer(bufX, offset: 0, index: 0)
            bind(enc, blk.norm1W, 1); bind(enc, blk.norm1B, 2)
            enc.setBuffer(bufNorm, offset: 0, index: 3)
            enc.setBytes(&uHv, length: 4, index: 4); enc.setBytes(&eps, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: nPatches, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // Q, K, V
            encVisEXL3(enc, blk.q, x: bufNorm, y: bufQ, B: nPatches)
            encVisEXL3(enc, blk.k, x: bufNorm, y: bufK, B: nPatches)
            encVisEXL3(enc, blk.v, x: bufNorm, y: bufV, B: nPatches)

            // Bias + 2D RoPE
            enc.setComputePipelineState(psoQkvRope2D)
            enc.setBuffer(bufQ, offset: 0, index: 0); enc.setBuffer(bufK, offset: 0, index: 1); enc.setBuffer(bufV, offset: 0, index: 2)
            bind(enc, blk.q.bias, 3); bind(enc, blk.k.bias, 4); bind(enc, blk.v.bias, 5)
            enc.setBuffer(bufCos, offset: 0, index: 6); enc.setBuffer(bufSin, offset: 0, index: 7)
            enc.setBytes(&uNH, length: 4, index: 8); enc.setBytes(&uHD, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: nPatches, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: halfHd, height: 1, depth: 1))

            // Bidirectional SDPA
            enc.setComputePipelineState(psoSDPA)
            enc.setBuffer(bufQ, offset: 0, index: 0); enc.setBuffer(bufK, offset: 0, index: 1); enc.setBuffer(bufV, offset: 0, index: 2)
            enc.setBuffer(bufAttnOut, offset: 0, index: 3)
            enc.setBytes(&uNP, length: 4, index: 4); enc.setBytes(&uNH, length: 4, index: 5); enc.setBytes(&uHD, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: nHeads, height: nPatches, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            // Out proj + bias + residual
            encVisEXL3(enc, blk.proj, x: bufAttnOut, y: bufProjOut, B: nPatches)
            enc.setComputePipelineState(psoBiasResF32)
            enc.setBuffer(bufProjOut, offset: 0, index: 0); bind(enc, blk.proj.bias, 1); enc.setBuffer(bufX, offset: 0, index: 2)
            enc.setBytes(&uHv, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: Hv, height: nPatches, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // norm2
            enc.setComputePipelineState(psoLayerNorm)
            enc.setBuffer(bufX, offset: 0, index: 0)
            bind(enc, blk.norm2W, 1); bind(enc, blk.norm2B, 2)
            enc.setBuffer(bufNorm, offset: 0, index: 3)
            enc.setBytes(&uHv, length: 4, index: 4); enc.setBytes(&eps, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: nPatches, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            // MLP fc1 -> bias + gelu_pytorch_tanh (zero-pad >= 4304) -> fc2 -> bias + residual
            encVisEXL3(enc, blk.fc1, x: bufNorm, y: bufFc1Out, B: nPatches)
            enc.setComputePipelineState(psoBiasActF16)
            enc.setBuffer(bufFc1Out, offset: 0, index: 0); bind(enc, blk.fc1.bias, 1); enc.setBuffer(bufFc1Act, offset: 0, index: 2)
            enc.setBytes(&uIv, length: 4, index: 3); enc.setBytes(&uIvAct, length: 4, index: 4); enc.setBytes(&uAct1, length: 4, index: 5)
            enc.dispatchThreads(MTLSize(width: Iv, height: nPatches, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            encVisEXL3(enc, blk.fc2, x: bufFc1Act, y: bufProjOut, B: nPatches)
            enc.setComputePipelineState(psoBiasResF32)
            enc.setBuffer(bufProjOut, offset: 0, index: 0); bind(enc, blk.fc2.bias, 1); enc.setBuffer(bufX, offset: 0, index: 2)
            enc.setBytes(&uHv, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: Hv, height: nPatches, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        // 3. Spatial 2x2 Merger: merger.norm on [nPatches, 1152] -> contiguous reshape [nMerged, 4608]
        enc.setComputePipelineState(psoLayerNorm)
        enc.setBuffer(bufX, offset: 0, index: 0)
        bind(enc, mergerNormW, 1); bind(enc, mergerNormB, 2)
        enc.setBuffer(bufNorm, offset: 0, index: 3)
        enc.setBytes(&uHv, length: 4, index: 4); enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: nPatches, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        var uMergDim: UInt32 = 4608, uOutH = UInt32(hdr.out_hidden_size)
        encVisEXL3(enc, mergerFc1, x: bufNorm, y: bufMerg1, B: nMerged)
        enc.setComputePipelineState(psoBiasActF16)
        enc.setBuffer(bufMerg1, offset: 0, index: 0); bind(enc, mergerFc1.bias, 1); enc.setBuffer(bufMergAct, offset: 0, index: 2)
        enc.setBytes(&uMergDim, length: 4, index: 3); enc.setBytes(&uMergDim, length: 4, index: 4); enc.setBytes(&uAct1, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: 4608, height: nMerged, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        encVisEXL3(enc, mergerFc2, x: bufMergAct, y: bufMergOut, B: nMerged)
        enc.setComputePipelineState(psoBiasActF16)
        enc.setBuffer(bufMergOut, offset: 0, index: 0); bind(enc, mergerFc2.bias, 1); enc.setBuffer(bufFinalF16, offset: 0, index: 2)
        enc.setBytes(&uOutH, length: 4, index: 3); enc.setBytes(&uOutH, length: 4, index: 4); enc.setBytes(&uAct0, length: 4, index: 5)
        enc.dispatchThreads(MTLSize(width: hdr.out_hidden_size, height: nMerged, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let totalElems = nMerged * hdr.out_hidden_size
        var outHalf = [UInt16](repeating: 0, count: totalElems)
        _ = outHalf.withUnsafeMutableBufferPointer { dst in
            memcpy(dst.baseAddress!, bufFinalF16.contents(), totalElems * 2)
        }
        let msTotal = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        fputs(String(format: "[qwen4-vis] Encoded %dx%d -> %d patches -> %d visual tokens in %.1f ms\n",
                     targetW, targetH, nPatches, nMerged, msTotal), stderr)
        fflush(stderr)
        return (outHalf, nMerged)
    }
}
