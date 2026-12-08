// lfm3_ipc.swift - Minimal Unix-socket JSON-lines IPC server (`bare-engine-v1`)
//
// OpenAI HTTP/SSE, ChatML templating, and metrics live centrally in `bared`.
// This file listens on a Unix domain socket, runs prefill + decode (with optional
// greedy-exact prompt-lookup speculative decoding), and streams one JSON line per
// token back to `bared`.

import Foundation
import Darwin

private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
    return data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return true }
        var sent = 0
        while sent < data.count {
            let n = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
            if n <= 0 {
                if n < 0 && errno == EINTR { continue }
                return false
            }
            sent += n
        }
        return true
    }
}

private func readLineFD(_ fd: Int32) -> String? {
    var buf = [UInt8]()
    var ch: UInt8 = 0
    while true {
        let n = Darwin.read(fd, &ch, 1)
        if n < 0 {
            if errno == EINTR { continue }
            return nil
        }
        if n == 0 {
            return buf.isEmpty ? nil : String(bytes: buf, encoding: .utf8)
        }
        if ch == 10 {
            return String(bytes: buf, encoding: .utf8)
        }
        if ch != 13 { buf.append(ch) }
    }
}

private func sendJSONLine(_ fd: Int32, _ obj: [String: Any]) -> Bool {
    guard var data = try? JSONSerialization.data(withJSONObject: obj, options: []) else {
        return false
    }
    data.append(10)
    return writeAll(fd, data)
}

func runLFM3UnixIPCServer(
    engine: LFM3Engine,
    tokenizer: LFM3Tokenizer,
    sockPath: String,
    useSpec: Bool
) throws {
    signal(SIGPIPE, SIG_IGN)
    unlink(sockPath)

    let serverFD = socket(AF_UNIX, SOCK_STREAM, 0)
    guard serverFD >= 0 else {
        throw NSError(domain: "runbare.ipc", code: 1, userInfo: [NSLocalizedDescriptionKey: "socket(AF_UNIX) failed"])
    }
    defer {
        close(serverFD)
        unlink(sockPath)
    }

    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
    let pathBytes = Array(sockPath.utf8)
    guard pathBytes.count < maxLen else {
        throw NSError(domain: "runbare.ipc", code: 2, userInfo: [NSLocalizedDescriptionKey: "unix socket path too long: \(sockPath)"])
    }
    withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
        ptr.withMemoryRebound(to: UInt8.self, capacity: maxLen) { dst in
            for i in 0..<pathBytes.count { dst[i] = pathBytes[i] }
            dst[pathBytes.count] = 0
        }
    }

    let bindRes = withUnsafePointer(to: &addr) { ptr in
        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
            Darwin.bind(serverFD, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard bindRes == 0 else {
        throw NSError(domain: "runbare.ipc", code: 3, userInfo: [NSLocalizedDescriptionKey: "bind(\(sockPath)) failed: errno=\(errno)"])
    }
    guard Darwin.listen(serverFD, 16) == 0 else {
        throw NSError(domain: "runbare.ipc", code: 4, userInfo: [NSLocalizedDescriptionKey: "listen(\(sockPath)) failed: errno=\(errno)"])
    }

    fputs("[runbare-lfm3-metal] IPC listening on unix://\(sockPath)\n", stderr)

    while true {
        let clientFD = Darwin.accept(serverFD, nil, nil)
        if clientFD < 0 {
            if errno == EINTR { continue }
            break
        }
        defer { close(clientFD) }

        guard let line = readLineFD(clientFD),
              let data = line.data(using: .utf8),
              let req = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let prompt = req["prompt"] as? String else {
            _ = sendJSONLine(clientFD, ["error": "invalid engine request JSON"])
            continue
        }

        let maxTokens = (req["max_tokens"] as? Int) ?? 512
        let tTok0 = CFAbsoluteTimeGetCurrent()
        let promptIds = tokenizer.encode(prompt)
        let tokMs = (CFAbsoluteTimeGetCurrent() - tTok0) * 1000.0

        var utf8Buf: [UInt8] = []
        var clientAlive = true
        let emitTok: (Int) -> Void = { tid in
            guard clientAlive, tid != LFM3Engine.eosId else { return }
            let bytes = tokenizer.decodeTokenBytes(tid, skipSpecialTokens: true)
            guard !bytes.isEmpty else { return }
            utf8Buf.append(contentsOf: bytes)
            if let piece = String(bytes: utf8Buf, encoding: .utf8) {
                utf8Buf.removeAll(keepingCapacity: true)
                if !sendJSONLine(clientFD, ["t": piece, "id": tid]) {
                    clientAlive = false
                }
            }
        }

        let outCount: Int
        let pfMs: Double
        let decMs: Double
        let cachedTokens: Int
        let hitEos: Bool

        if useSpec {
            let res = engine.greedyGenerateSpeculative(
                promptTokens: promptIds,
                prefixTokens: nil,
                maxTokens: maxTokens,
                onToken: emitTok
            )
            outCount = res.generated.count
            pfMs = res.prefillMs
            decMs = res.decodeMs
            cachedTokens = res.cachedPrefixLen
            hitEos = (res.generated.last == LFM3Engine.eosId)
        } else {
            let (firstTok, pMs, cachedLen) = engine.prefillWithPrefixCache(fullTokens: promptIds, prefixTokens: nil)
            let td0 = CFAbsoluteTimeGetCurrent()
            var gen: [Int] = [firstTok]
            var cur = firstTok
            emitTok(cur)
            while clientAlive && cur != LFM3Engine.eosId && gen.count < maxTokens {
                let (nxt, _, _) = engine.forwardChunk(tokens: [cur], computeAllLogits: false, computeLastLogit: true)
                gen.append(nxt)
                cur = nxt
                emitTok(cur)
            }
            decMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0
            pfMs = pMs
            outCount = gen.count
            cachedTokens = cachedLen
            hitEos = (gen.last == LFM3Engine.eosId)
        }

        if clientAlive && !utf8Buf.isEmpty {
            let rem = String(decoding: utf8Buf, as: UTF8.self)
            _ = sendJSONLine(clientFD, ["t": rem])
        }

        let decTps = outCount > 1 ? Double(outCount - 1) / max(decMs / 1000.0, 1e-6) : 0.0
        let pfTps = Double(promptIds.count) / max(pfMs / 1000.0, 1e-6)

        _ = sendJSONLine(clientFD, [
            "done": true,
            "finish_reason": hitEos ? "stop" : "length",
            "prompt_tokens": promptIds.count,
            "completion_tokens": outCount,
            "cached_tokens": cachedTokens,
            "tokenize_ms": tokMs,
            "prefill_ms": pfMs,
            "prefill_tok_s": pfTps,
            "ttft_ms": tokMs + pfMs,
            "decode_ms": decMs,
            "decode_tok_s": decTps,
        ])
    }
}
