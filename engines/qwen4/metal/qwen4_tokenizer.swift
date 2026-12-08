// src/qwen4_serve.swift — Fast cached Byte-Level BPE Tokenizer + Qwen4 Chat Template +
// OpenAI HTTP/SSE Server (full <think> reasoning_content, XML <tool_call>, /tokenize).

import Foundation

final class Qwen4Tokenizer {
    var vocab: [String: Int] = [:]
    var idToToken: [String] = []
    var merges: [String: Int] = [:]
    var addedTokens: [String: Int] = [:]
    var byteToUnicode: [UInt8: Character] = [:]
    var unicodeToByte: [Character: UInt8] = [:]
    private var wordCache: [String: [Int]] = [:]

    let thinkStartId: Int
    let thinkEndId: Int
    let imStartId: Int
    let imEndId: Int
    let eosIds: Set<Int>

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
            if !bs.contains(b) { bs.append(b); cs.append(256 + n); n += 1 }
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
        if let added = obj["added_tokens"] as? [[String: Any]] {
            for a in added {
                if let c = a["content"] as? String, let id = a["id"] as? Int {
                    addedTokens[c] = id
                    vocab[c] = id
                    if id > maxId { maxId = id }
                }
            }
        }
        idToToken = [String](repeating: "", count: maxId + 1)
        for (k, v) in vocab where v >= 0 && v < idToToken.count { idToToken[v] = k }
        if let rawMerges = model["merges"] as? [Any] {
            merges.reserveCapacity(rawMerges.count)
            for (rank, m) in rawMerges.enumerated() {
                if let s = m as? String { merges[s] = rank }
                else if let pair = m as? [String], pair.count == 2 { merges["\(pair[0]) \(pair[1])"] = rank }
            }
        }

        thinkStartId = vocab["<think>"] ?? 248068
        thinkEndId   = vocab["</think>"] ?? 248069
        imStartId    = vocab["<|im_start|>"] ?? 248045
        imEndId      = vocab["<|im_end|>"] ?? 248046
        var es: Set<Int> = [imEndId]
        if let eot = vocab["<|endoftext|>"] { es.insert(eot) }
        eosIds = es

        let pat = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        pretokRegex = try NSRegularExpression(pattern: pat, options: [])
    }

    func decodeTokenBytes(_ id: Int, showThink: Bool = false) -> [UInt8] {
        guard id >= 0 && id < idToToken.count else { return [] }
        let tok = idToToken[id]
        if tok == "<|im_end|>" || tok == "<|endoftext|>" || tok == "<|im_start|>" { return [] }
        if !showThink && (tok == "<think>" || tok == "</think>") { return [] }
        if addedTokens[tok] != nil { return Array(tok.utf8) }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tok.count)
        for ch in tok {
            if let b = unicodeToByte[ch] { bytes.append(b) }
            else { bytes.append(contentsOf: String(ch).utf8) }
        }
        return bytes
    }

    func encode(_ text: String) -> [Int] {
        let specials = [
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
            "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"
        ].filter { addedTokens[$0] != nil }

        var tokens: [Int] = []
        var rem = text[...]
        while !rem.isEmpty {
            var earliestRange: Range<Substring.Index>? = nil
            var earliestTok = ""
            for sp in specials {
                if let r = rem.range(of: sp) {
                    if earliestRange == nil || r.lowerBound < earliestRange!.lowerBound {
                        earliestRange = r; earliestTok = sp
                    }
                }
            }
            if let r = earliestRange {
                let prefix = String(rem[..<r.lowerBound])
                if !prefix.isEmpty { encodeChunk(prefix, into: &tokens) }
                if let id = vocab[earliestTok] { tokens.append(id) }
                rem = rem[r.upperBound...]
            } else {
                encodeChunk(String(rem), into: &tokens)
                break
            }
        }
        return tokens
    }

    private func encodeChunk(_ text: String, into out: inout [Int]) {
        if text.isEmpty { return }
        let ns = text as NSString
        let matches = pretokRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let w = ns.substring(with: m.range)
            if let cached = wordCache[w] { out.append(contentsOf: cached); continue }
            var syms = w.utf8.compactMap { byteToUnicode[$0].map { String($0) } }
            while syms.count > 1 {
                var bestRank = Int.max, bestIdx = -1
                for i in 0..<(syms.count - 1) {
                    if let r = merges["\(syms[i]) \(syms[i + 1])"], r < bestRank { bestRank = r; bestIdx = i }
                }
                if bestIdx < 0 { break }
                syms[bestIdx] = syms[bestIdx] + syms[bestIdx + 1]
                syms.remove(at: bestIdx + 1)
            }
            let ids = syms.compactMap { vocab[$0] }
            if wordCache.count < 200_000 { wordCache[w] = ids }
            out.append(contentsOf: ids)
        }
    }

    func formatPrompt(_ userPrompt: String, enableThinking: Bool) -> [Int] {
        return formatMessages(messages: [["role": "user", "content": userPrompt]],
                              tools: nil, enableThinking: enableThinking, reasoningEffort: "")
    }

    func formatMessages(messages: [[String: Any]], tools: [[String: Any]]?, enableThinking: Bool, reasoningEffort: String = "") -> [Int] {
        return (try? formatMessagesWithVision(messages: messages, tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort, vision: nil).ids) ?? []
    }

    func formatMessagesWithVision(messages: [[String: Any]], tools: [[String: Any]]?, enableThinking: Bool, reasoningEffort: String = "", vision: Qwen4VisionEncoder?) throws -> (ids: [Int], imageEmbs: [UInt16]) {
        var allImageEmbs: [UInt16] = []
        func extractContent(_ c: Any?, allowImages: Bool = false) throws -> String {
            if let s = c as? String { return s }
            if let parts = c as? [[String: Any]] {
                var out = ""
                for p in parts {
                    let ptype = (p["type"] as? String) ?? ""
                    if allowImages && ptype == "image_url" {
                        let urlStr: String? = (p["image_url"] as? [String: Any])?["url"] as? String ?? (p["image_url"] as? String)
                        if let u = urlStr, let vis = vision {
                            let (embs, nToks) = try vis.encodeImage(u)
                            allImageEmbs.append(contentsOf: embs)
                            out += "<|vision_start|>" + String(repeating: "<|image_pad|>", count: nToks) + "<|vision_end|>"
                        }
                    } else if let txt = p["text"] as? String {
                        out += txt
                    }
                }
                return out
            }
            return ""
        }
        func toJSONString(_ obj: Any) -> String {
            guard let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
                  let s = String(data: d, encoding: .utf8) else { return "{}" }
            return s
        }

        var prompt = ""
        let firstIsSystem = ((messages.first?["role"] as? String) == "system" || (messages.first?["role"] as? String) == "developer")
        let sysContent = firstIsSystem ? (try extractContent(messages.first?["content"])).trimmingCharacters(in: .whitespacesAndNewlines) : ""

        var reasoningInstr = ""
        if enableThinking {
            if reasoningEffort == "low" {
                reasoningInstr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
            } else if reasoningEffort == "xhigh" {
                reasoningInstr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
            }
        }

        if let toolList = tools, !toolList.isEmpty {
            prompt += "<|im_start|>system\n"
            if !reasoningInstr.isEmpty { prompt += reasoningInstr + "\n\n" }
            prompt += "# Tools\n\nYou have access to the following functions:\n\n<tools>"
            for t in toolList { prompt += "\n" + toJSONString(t) }
            prompt += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
            if !sysContent.isEmpty { prompt += "\n\n" + sysContent }
            prompt += "<|im_end|>\n"
        } else if firstIsSystem {
            let prefix = reasoningInstr.isEmpty ? "" : (reasoningInstr + "\n\n")
            prompt += "<|im_start|>system\n" + prefix + sysContent + "<|im_end|>\n"
        } else if !reasoningInstr.isEmpty {
            prompt += "<|im_start|>system\n" + reasoningInstr + "<|im_end|>\n"
        }

        var lastQueryIdx = messages.count - 1
        for idx in stride(from: messages.count - 1, through: 0, by: -1) {
            if (messages[idx]["role"] as? String) == "user" {
                let c = (try extractContent(messages[idx]["content"])).trimmingCharacters(in: .whitespacesAndNewlines)
                if !(c.hasPrefix("<tool_response>") && c.hasSuffix("</tool_response>")) {
                    lastQueryIdx = idx; break
                }
            }
        }

        for (idx, m) in messages.enumerated() {
            let role = (m["role"] as? String) ?? "user"
            if role == "system" || role == "developer" { continue }
            var content = (try extractContent(m["content"], allowImages: role == "user")).trimmingCharacters(in: .whitespacesAndNewlines)

            if role == "user" {
                prompt += "<|im_start|>user\n\(content)<|im_end|>\n"
            } else if role == "assistant" {
                var rc = (m["reasoning_content"] as? String) ?? ""
                if rc.isEmpty, let endR = content.range(of: "</think>") {
                    let before = String(content[..<endR.lowerBound])
                    if let startR = before.range(of: "<think>") { rc = String(before[startR.upperBound...]) }
                    else { rc = before }
                    content = String(content[endR.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                }
                rc = rc.trimmingCharacters(in: .whitespacesAndNewlines)
                if idx > lastQueryIdx && !rc.isEmpty {
                    prompt += "<|im_start|>assistant\n<think>\n\(rc)\n</think>\n\n\(content)"
                } else {
                    prompt += "<|im_start|>assistant\n\(content)"
                }
                if let tcs = m["tool_calls"] as? [[String: Any]], !tcs.isEmpty {
                    for (ti, tcRaw) in tcs.enumerated() {
                        let fn = (tcRaw["function"] as? [String: Any]) ?? tcRaw
                        let fnName = (fn["name"] as? String) ?? ""
                        if ti == 0 {
                            prompt += content.isEmpty ? "<tool_call>\n<function=\(fnName)>\n" : "\n\n<tool_call>\n<function=\(fnName)>\n"
                        } else {
                            prompt += "\n<tool_call>\n<function=\(fnName)>\n"
                        }
                        var argsDict: [String: Any]? = fn["arguments"] as? [String: Any]
                        if argsDict == nil, let argStr = fn["arguments"] as? String,
                           let d = argStr.data(using: .utf8),
                           let parsed = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                            argsDict = parsed
                        }
                        if let ad = argsDict {
                            for (ak, av) in ad.sorted(by: { $0.key < $1.key }) {
                                prompt += "<parameter=\(ak)>\n"
                                if let s = av as? String { prompt += s }
                                else if av is [String: Any] || av is [Any] { prompt += toJSONString(av) }
                                else { prompt += "\(av)" }
                                prompt += "\n</parameter>\n"
                            }
                        }
                        prompt += "</function>\n</tool_call>"
                    }
                }
                prompt += "<|im_end|>\n"
            } else if role == "tool" {
                let prevRole = idx > 0 ? ((messages[idx - 1]["role"] as? String) ?? "") : ""
                let nextRole = (idx + 1 < messages.count) ? ((messages[idx + 1]["role"] as? String) ?? "") : ""
                if prevRole != "tool" { prompt += "<|im_start|>user" }
                prompt += "\n<tool_response>\n\(content)\n</tool_response>"
                if nextRole != "tool" { prompt += "<|im_end|>\n" }
            }
        }

        if enableThinking {
            prompt += "<|im_start|>assistant\n"
        } else {
            prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
        return (encode(prompt), allImageEmbs)
    }
}

// Parse Qwen4 XML tool calls: <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
func parseQwen4ToolCalls(_ text: String) -> (cleanContent: String, toolCalls: [[String: Any]]) {
    guard text.contains("<tool_call>") else { return (text, []) }
    var calls: [[String: Any]] = []
    var clean = ""
    var rem = text[...]
    var callIdx = 0

    while let sRange = rem.range(of: "<tool_call>") {
        clean += String(rem[..<sRange.lowerBound])
        let afterStart = rem[sRange.upperBound...]
        guard let eRange = afterStart.range(of: "</tool_call>") else {
            clean += String(rem[sRange.lowerBound...])
            rem = rem[rem.endIndex...]
            break
        }
        let block = String(afterStart[..<eRange.lowerBound])
        rem = afterStart[eRange.upperBound...]

        if let fnStart = block.range(of: "<function="),
           let fnNameEnd = block[fnStart.upperBound...].firstIndex(of: ">") {
            let fnName = String(block[fnStart.upperBound..<fnNameEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
            var params: [String: Any] = [:]
            var pRem = block[block.index(after: fnNameEnd)...]
            while let pStart = pRem.range(of: "<parameter="),
                  let pKeyEnd = pRem[pStart.upperBound...].firstIndex(of: ">") {
                let pKey = String(pRem[pStart.upperBound..<pKeyEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
                let afterKey = pRem[pRem.index(after: pKeyEnd)...]
                guard let pEnd = afterKey.range(of: "</parameter>") else { break }
                var pValStr = String(afterKey[..<pEnd.lowerBound])
                if pValStr.hasPrefix("\n") { pValStr.removeFirst() }
                if pValStr.hasSuffix("\n") { pValStr.removeLast() }
                if let d = pValStr.data(using: .utf8),
                   let jsonVal = try? JSONSerialization.jsonObject(with: d, options: [.fragmentsAllowed]),
                   !(jsonVal is String) {
                    params[pKey] = jsonVal
                } else {
                    params[pKey] = pValStr
                }
                pRem = afterKey[pEnd.upperBound...]
            }
            let argsJSON: String = {
                if let d = try? JSONSerialization.data(withJSONObject: params, options: [.sortedKeys]),
                   let s = String(data: d, encoding: .utf8) { return s }
                return "{}"
            }()
            calls.append([
                "id": "call_\(callIdx)_\(UUID().uuidString.prefix(8))",
                "type": "function",
                "function": ["name": fnName, "arguments": argsJSON]
            ])
            callIdx += 1
        }
    }
    clean += String(rem)
    return (clean.trimmingCharacters(in: .whitespacesAndNewlines), calls)
}
