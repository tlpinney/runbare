// src/runbare_spec.swift — Generic, Zero-Training Speculative Drafter for runbare backends.
//
// Model-agnostic token-ID lookup combining:
//   1. Longest-suffix n-gram lookup (n = 5..2) across prompt + generated history
//   2. Cursor-tracked local 1-gram lock inside the active user turn (handles token 0 and
//      post-edit resynchronization on code editing, RAG, JSON reformatting, and refinement)
//   3. Online EMA acceptance-rate horizon adaptation (ramps up to maxDraft on copy-heavy
//      spans, drops to B=1 on zero-overlap creative generation)

import Foundation

final class RunbareLookupDrafter {
    private let eosId: Int
    private let maxDraft: Int
    private let userStart: Int
    private let userEnd: Int

    private var cursor: Int
    private var cursorLocked: Bool = false
    private var emaAccept: Double = 0.80
    private var verifyCount: Int = 0

    init(promptTokens: [Int], userStart: Int, eosId: Int, maxDraft: Int = 7) {
        self.eosId = eosId
        self.maxDraft = maxDraft
        let clampedStart = max(0, min(userStart, promptTokens.count))
        self.userStart = clampedStart
        // User turn ends at the first eosId (e.g. <|im_end|>) after userStart, or end of prompt
        var uEnd = promptTokens.count
        for idx in clampedStart..<promptTokens.count {
            if promptTokens[idx] == eosId {
                uEnd = idx
                break
            }
        }
        self.userEnd = uEnd
        self.cursor = clampedStart
    }

    func recordOutcome(proposed: Int, accepted: Int, acceptedCountTotal: Int) {
        guard proposed > 0 else { return }
        let ratio = Double(accepted) / Double(proposed)
        emaAccept = 0.6 * emaAccept + 0.4 * ratio
        verifyCount += 1
        if cursorLocked {
            cursor = min(userEnd, cursor + acceptedCountTotal)
        }
    }

    private func buildDraft(from seq: [Int], start: Int, end: Int, limit: Int, includeEOSAtEnd: Bool) -> [Int] {
        guard start < end, limit > 0 else { return [] }
        let count = min(limit, end - start)
        var out: [Int] = []
        out.reserveCapacity(count)
        for j in 0..<count {
            let tok = seq[start + j]
            out.append(tok)
            if tok == eosId {
                if !includeEOSAtEnd { out.removeLast() }
                break
            }
        }
        return out
    }

    func draft(history: [Int], generatedCount: Int, limit: Int) -> [Int] {
        let capMax = min(maxDraft, limit)
        let len = history.count
        guard capMax > 0, len >= 1 else { return [] }

        // Auto-disable on zero-overlap creative prompts after repeated misses
        if verifyCount >= 3 && emaAccept < 0.15 {
            return []
        }

        // Tier 1: Longest-suffix n-gram match (n = 5..2), scanning backward (most recent first)
        let maxN = min(5, len - 1)
        if maxN >= 2 {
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
                        let nextPos = i + n
                        if nextPos < len {
                            if i >= userStart && nextPos <= userEnd {
                                cursor = nextPos
                                cursorLocked = true
                            }
                            let horizon: Int
                            if n >= 3 || emaAccept >= 0.65 {
                                horizon = capMax
                            } else {
                                horizon = min(capMax, 3)
                            }
                            let endBound = (i >= userStart && nextPos <= userEnd) ? min(len, userEnd + 1) : len
                            return buildDraft(from: history, start: nextPos, end: endBound, limit: horizon, includeEOSAtEnd: true)
                        }
                    }
                    i -= 1
                }
            }
        }

        // Tier 2: Cursor-tracked local 1-gram lock inside the user turn (handles token 0 & post-edit resync)
        if userEnd > userStart {
            let lastTok = history[len - 1]
            let searchLo: Int
            let searchHi: Int
            if generatedCount == 1 {
                // First generated token: look near the start of the user turn
                searchLo = userStart
                searchHi = min(userEnd, userStart + 16)
            } else if cursorLocked {
                // Already tracking through the user turn: search a forward local window around cursor
                searchLo = max(userStart, cursor - 2)
                searchHi = min(userEnd, cursor + 24)
            } else {
                // Not yet locked: scan user turn for a clean anchor
                searchLo = userStart
                searchHi = userEnd
            }

            if searchLo < searchHi {
                for p in searchLo..<searchHi {
                    if history[p] == lastTok {
                        let nextPos = p + 1
                        if nextPos <= userEnd {
                            cursor = nextPos
                            cursorLocked = true
                            let horizon = (emaAccept >= 0.65) ? capMax : min(capMax, 3)
                            return buildDraft(from: history, start: nextPos, end: min(len, userEnd + 1), limit: horizon, includeEOSAtEnd: true)
                        }
                    }
                }
            }
        }

        return []
    }
}
