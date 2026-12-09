// lfm2_ipc.h - Minimal Unix-socket JSON-lines IPC server (`bare-engine-v1`)
//
// Listens on AF_UNIX, accepts one JSON request line {"prompt":"...","max_tokens":N},
// streams {"t":"...","id":tid} per token, and ends with {"done":true,...}.

#pragma once

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace lfm2_ipc {

static inline bool write_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, data + sent, len - sent);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static inline bool read_line(int fd, std::string& out) {
    out.clear();
    char ch = 0;
    while (true) {
        ssize_t n = read(fd, &ch, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return !out.empty();
        if (ch == '\n') return true;
        if (ch != '\r') out.push_back(ch);
    }
}

static inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static inline bool extract_json_string(const std::string& json, const char* key, std::string& out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t')) ++p;
    if (p >= json.size() || json[p] != '"') return false;
    ++p;
    out.clear();
    while (p < json.size() && json[p] != '"') {
        if (json[p] == '\\' && p + 1 < json.size()) {
            char e = json[++p];
            if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u' && p + 4 < json.size()) {
                unsigned int cp = 0;
                sscanf(json.c_str() + p + 1, "%4x", &cp);
                p += 4;
                if (cp < 0x80) out.push_back((char)cp);
                else if (cp < 0x800) {
                    out.push_back((char)(0xC0 | (cp >> 6)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                } else {
                    out.push_back((char)(0xE0 | (cp >> 12)));
                    out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                    out.push_back((char)(0x80 | (cp & 0x3F)));
                }
            } else {
                out.push_back(e);
            }
            ++p;
        } else {
            out.push_back(json[p++]);
        }
    }
    return true;
}

static inline int extract_json_int(const std::string& json, const char* key, int def) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return def;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    return atoi(json.c_str() + p + 1);
}

template <typename EngineT, typename TokenizerT>
int run_unix_ipc(EngineT& engine, TokenizerT& tok, const std::string& sockPath, const char* bosPrefix = "<|startoftext|>") {
    signal(SIGPIPE, SIG_IGN);
    unlink(sockPath.c_str());

    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket(AF_UNIX)"); return 1; }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);

    if (bind(sfd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("bind"); close(sfd); return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen"); close(sfd); return 1;
    }
    fprintf(stderr, "[runbare-lfm2-moe-cuda] IPC listening on unix://%s\n", sockPath.c_str());

    while (true) {
        int cfd = accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        std::string line;
        if (!read_line(cfd, line)) { close(cfd); continue; }

        std::string prompt;
        if (!extract_json_string(line, "prompt", prompt)) {
            const char* err = "{\"error\":\"missing prompt\"}\n";
            write_all(cfd, err, strlen(err));
            close(cfd);
            continue;
        }
        int maxTokens = extract_json_int(line, "max_tokens", 1024);
        if (maxTokens < 1) maxTokens = 1;
        if (maxTokens > (int)engine.ctxCap) maxTokens = (int)engine.ctxCap;

        if (bosPrefix && bosPrefix[0] && prompt.rfind(bosPrefix, 0) != 0) {
            prompt = std::string(bosPrefix) + prompt;
        }

        auto nowMs = []() {
            using namespace std::chrono;
            return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
        };

        double tTok0 = nowMs();
        std::vector<int> encIds = tok.encode(prompt);
        std::vector<int32_t> promptIds(encIds.begin(), encIds.end());
        double tokMs = nowMs() - tTok0;

        double pfMs = 0.0;
        size_t cachedTokens = 0;
        int32_t cur = engine.prefill_cached(promptIds, pfMs, cachedTokens);

        double tDec0 = nowMs();
        int gen = 0;
        bool alive = true;
        bool hitEos = false;
        auto emit_one = [&](int32_t tid) -> bool {
            if (tid == EngineT::eosId) { hitEos = true; return false; }
            std::string piece = tok.decodeTokenBytes(tid, true);
            if (!piece.empty()) {
                std::string msg = "{\"t\":\"" + json_escape(piece) + "\",\"id\":" + std::to_string(tid) + "}\n";
                if (!write_all(cfd, msg.data(), msg.size())) { alive = false; return false; }
            }
            gen++;
            return gen < maxTokens;
        };

        while (alive && !hitEos && gen < maxTokens) {
            if (!emit_one(cur)) break;
            auto draft = engine.draft_ngram(cur, std::min(3, maxTokens - gen));
            if (draft.empty() || engine.pos + 1 + draft.size() >= engine.ctxCap) {
                cur = engine.forward_chunk({cur}, true);
            } else {
                std::vector<int32_t> seq;
                seq.reserve(1 + draft.size());
                seq.push_back(cur);
                seq.insert(seq.end(), draft.begin(), draft.end());
                auto pred = engine.forward_chunk_ex(seq, false, true, false);
                std::vector<int32_t> accepted = {cur};
                int32_t nextTok = pred[0];
                for (size_t j = 0; j < draft.size(); ++j) {
                    if (pred[j] == draft[j]) {
                        accepted.push_back(draft[j]);
                        if (!emit_one(draft[j])) { nextTok = EngineT::eosId; break; }
                        nextTok = pred[j + 1];
                    } else {
                        nextTok = pred[j];
                        break;
                    }
                }
                engine.commit_conv_roll(accepted);
                cur = nextTok;
            }
        }
        double decMs = nowMs() - tDec0;
        double decTps = (gen > 1) ? (double)(gen - 1) / std::max(decMs * 1e-3, 1e-6) : 0.0;
        double pfTps  = (double)promptIds.size() / std::max(pfMs * 1e-3, 1e-6);

        char doneBuf[512];
        int n = snprintf(doneBuf, sizeof(doneBuf),
            "{\"done\":true,\"finish_reason\":\"%s\",\"prompt_tokens\":%zu,\"completion_tokens\":%d,"
            "\"cached_tokens\":%zu,\"tokenize_ms\":%.3f,\"prefill_ms\":%.3f,\"prefill_tok_s\":%.2f,"
            "\"ttft_ms\":%.3f,\"decode_ms\":%.3f,\"decode_tok_s\":%.2f}\n",
            hitEos ? "stop" : "length", promptIds.size(), gen, cachedTokens, tokMs, pfMs, pfTps, tokMs + pfMs, decMs, decTps);
        if (alive && n > 0) write_all(cfd, doneBuf, (size_t)n);
        close(cfd);
    }

    close(sfd);
    unlink(sockPath.c_str());
    return 0;
}

} // namespace lfm2_ipc
