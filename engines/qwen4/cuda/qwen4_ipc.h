// qwen4_ipc.h — Minimal Unix-socket JSON-lines IPC server (`bare-engine-v1`) for CUDA host
//
// OpenAI HTTP/SSE, ChatML templating, <think> splitting, and metrics live in `bared`.
// This header listens on a Unix domain socket, runs prefill + decode, and streams
// one JSON line per token back to `bared`.
#pragma once

#include "qwen4_tokenizer.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <signal.h>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>

struct SampleParams {
    float temperature = 0.0f;
    float topP = 0.95f;
    int topK = 20;
    float presencePenalty = 0.0f;
};

static double ipcNowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static bool ipcWriteAll(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::write(fd, data + sent, len - sent);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool ipcWriteLine(int fd, const std::string& jsonLine) {
    std::string s = jsonLine;
    s.push_back('\n');
    return ipcWriteAll(fd, s.data(), s.size());
}

static bool ipcReadLine(int fd, std::string& out) {
    out.clear();
    char ch = 0;
    while (true) {
        ssize_t n = ::read(fd, &ch, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return !out.empty();
        if (ch == '\n') return true;
        if (ch != '\r') out.push_back(ch);
    }
}

template <typename EngineT, typename SampleParamsT>
static void runQwen4UnixIPCServer(
    EngineT& engine,
    const Qwen4Tokenizer& tokenizer,
    const std::string& sockPath,
    int defaultDraftK
) {
    signal(SIGPIPE, SIG_IGN);
    ::unlink(sockPath.c_str());

    int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) {
        fprintf(stderr, "[runbare-qwen4-cuda] socket(AF_UNIX) failed: %s\n", strerror(errno));
        return;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (sockPath.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "[runbare-qwen4-cuda] unix socket path too long: %s\n", sockPath.c_str());
        ::close(sfd);
        return;
    }
    memcpy(addr.sun_path, sockPath.c_str(), sockPath.size() + 1);

    if (::bind(sfd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[runbare-qwen4-cuda] bind(%s) failed: %s\n", sockPath.c_str(), strerror(errno));
        ::close(sfd);
        return;
    }
    if (::listen(sfd, 16) != 0) {
        fprintf(stderr, "[runbare-qwen4-cuda] listen(%s) failed: %s\n", sockPath.c_str(), strerror(errno));
        ::close(sfd);
        ::unlink(sockPath.c_str());
        return;
    }

    fprintf(stderr, "[runbare-qwen4-cuda] IPC listening on unix://%s\n", sockPath.c_str());

    std::unordered_set<int> eosSet(engine.cfg.eos_token_ids.begin(), engine.cfg.eos_token_ids.end());
    for (int id : tokenizer.eosIds) eosSet.insert(id);

    while (true) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }

        std::string line;
        if (!ipcReadLine(cfd, line)) {
            ::close(cfd);
            continue;
        }

        JsonParser jp{line.data(), line.data() + line.size()};
        JVal req = jp.parse();
        if (req.type != JVal::JOBJ || req.obj.find("prompt") == req.obj.end()) {
            ipcWriteLine(cfd, "{\"error\":\"invalid engine request JSON\"}");
            ::close(cfd);
            continue;
        }

        std::string prompt = req.obj["prompt"].sval;
        int maxTokens = req.obj.count("max_tokens") ? (int)req.obj["max_tokens"].nval : 512;
        float temp = req.obj.count("temperature") ? (float)req.obj["temperature"].nval : 0.0f;
        float topP = req.obj.count("top_p") ? (float)req.obj["top_p"].nval : 0.95f;
        int topK = req.obj.count("top_k") ? (int)req.obj["top_k"].nval : 20;
        int draftK = req.obj.count("draft_k") ? (int)req.obj["draft_k"].nval : defaultDraftK;

        double tTok0 = ipcNowMs();
        std::vector<int> promptIds = tokenizer.encode(prompt);
        double tokMs = ipcNowMs() - tTok0;

        engine.resetState();
        SampleParamsT sp{temp, topP, topK, 0.0f};
        auto [firstTok, pfMs] = engine.prefill(promptIds, draftK > 0, sp);

        double tDec0 = ipcNowMs();
        std::vector<int> outToks;
        std::string utf8Buf;
        bool hitEos = false;

        auto st = engine.generateWithMTP(
            firstTok, maxTokens, draftK, sp, engine.cfg.eos_token_ids, outToks,
            [&](int tid) -> bool {
                if (eosSet.count(tid)) {
                    hitEos = true;
                    return false;
                }
                std::string piece = tokenizer.decodeTokenBytes(tid, true);
                if (!piece.empty()) {
                    utf8Buf += piece;
                    // Flush complete UTF-8 sequences
                    std::string msg = "{\"t\":" + jsonEscape(utf8Buf) + ",\"id\":" + std::to_string(tid) + "}";
                    utf8Buf.clear();
                    return ipcWriteLine(cfd, msg);
                }
                return true;
            }
        );
        (void)st;
        if (!utf8Buf.empty()) {
            ipcWriteLine(cfd, "{\"t\":" + jsonEscape(utf8Buf) + "}");
        }

        double decMs = ipcNowMs() - tDec0;
        int gen = (int)outToks.size();
        double decTps = (gen > 1 && decMs > 1e-3) ? (double)(gen - 1) / (decMs / 1000.0) : 0.0;
        double pfTps = (pfMs > 1e-3) ? (double)promptIds.size() / (pfMs / 1000.0) : 0.0;

        char doneBuf[512];
        snprintf(
            doneBuf, sizeof(doneBuf),
            "{\"done\":true,\"finish_reason\":\"%s\",\"prompt_tokens\":%zu,\"completion_tokens\":%d,"
            "\"cached_tokens\":0,\"tokenize_ms\":%.3f,\"prefill_ms\":%.3f,\"prefill_tok_s\":%.2f,"
            "\"ttft_ms\":%.3f,\"decode_ms\":%.3f,\"decode_tok_s\":%.2f}",
            hitEos ? "stop" : "length",
            promptIds.size(), gen, tokMs, pfMs, pfTps, tokMs + pfMs, decMs, decTps
        );
        ipcWriteLine(cfd, doneBuf);
        ::close(cfd);
    }

    ::close(sfd);
    ::unlink(sockPath.c_str());
}
