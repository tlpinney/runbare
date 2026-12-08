// kernels/qwen4_serve.cuh — Zero-dependency C++17 JSON + Byte-Level BPE Tokenizer +
// Qwen4 Chat Template + XML Tool-Call Parser + OpenAI HTTP/1.1 & SSE Server.
// Compiles cleanly on both Linux (nvcc/g++) and macOS (clang++).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <ctime>
#include <chrono>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <sstream>
#include <functional>

#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

// ============================================================================
// 1. Minimal Zero-Dependency JSON Parser & Serializer
// ============================================================================
struct JVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_float = false;
    std::string sval;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    int64_t as_i64(int64_t def = 0) const { return type == JNUM ? ival : def; }
    int as_int(int def = 0) const { return type == JNUM ? (int)ival : def; }
    double as_f64(double def = 0.0) const { return type == JNUM ? nval : def; }
    bool as_bool(bool def = false) const { return type == JBOOL ? bval : def; }
    std::string as_str(const std::string& def = "") const { return type == JSTR ? sval : def; }
    const JVal* get(const std::string& k) const {
        if (type != JOBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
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
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

static std::string jvalToJson(const JVal& v) {
    switch (v.type) {
        case JVal::JNULL: return "null";
        case JVal::JBOOL: return v.bval ? "true" : "false";
        case JVal::JNUM: {
            if (!v.is_float) return std::to_string(v.ival);
            char buf[64];
            snprintf(buf, sizeof(buf), "%.10g", v.nval);
            return std::string(buf);
        }
        case JVal::JSTR: return jsonEscape(v.sval);
        case JVal::JARR: {
            std::string s = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) s.push_back(',');
                s += jvalToJson(v.arr[i]);
            }
            s.push_back(']');
            return s;
        }
        case JVal::JOBJ: {
            std::vector<std::string> keys;
            keys.reserve(v.obj.size());
            for (const auto& kv : v.obj) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            std::string s = "{";
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i) s.push_back(',');
                s += jsonEscape(keys[i]);
                s.push_back(':');
                s += jvalToJson(v.obj.at(keys[i]));
            }
            s.push_back('}');
            return s;
        }
    }
    return "null";
}

static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

struct JsonParser {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4 && p < end; ++i, ++p) {
            char c = *p;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        }
        return v;
    }

    std::string parse_str() {
        if (p < end && *p == '"') ++p;
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                char esc = *p++;
                switch (esc) {
                    case '"': s.push_back('"'); break;
                    case '\\': s.push_back('\\'); break;
                    case '/': s.push_back('/'); break;
                    case 'b': s.push_back('\b'); break;
                    case 'f': s.push_back('\f'); break;
                    case 'n': s.push_back('\n'); break;
                    case 'r': s.push_back('\r'); break;
                    case 't': s.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 2 <= end && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        appendUtf8(s, cp);
                        break;
                    }
                    default: s.push_back(esc); break;
                }
            } else {
                s.push_back(*p++);
            }
        }
        if (p < end && *p == '"') ++p;
        return s;
    }

    JVal parse() {
        skip_ws();
        JVal v;
        if (p >= end) return v;
        char c = *p;
        if (c == '{') {
            v.type = JVal::JOBJ;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (p < end) {
                skip_ws();
                if (p >= end || *p != '"') break;
                std::string k = parse_str();
                skip_ws();
                if (p < end && *p == ':') ++p;
                v.obj.emplace(std::move(k), parse());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        } else if (c == '[') {
            v.type = JVal::JARR;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (p < end) {
                v.arr.push_back(parse());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
        } else if (c == '"') {
            v.type = JVal::JSTR;
            v.sval = parse_str();
        } else if (c == 't' && p + 4 <= end) {
            v.type = JVal::JBOOL; v.bval = true; p += 4;
        } else if (c == 'f' && p + 5 <= end) {
            v.type = JVal::JBOOL; v.bval = false; p += 5;
        } else if (c == 'n' && p + 4 <= end) {
            v.type = JVal::JNULL; p += 4;
        } else {
            v.type = JVal::JNUM;
            const char* start = p;
            bool is_f = false;
            if (*p == '-') ++p;
            while (p < end && (*p >= '0' && *p <= '9')) ++p;
            if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
                is_f = true;
                while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) ++p;
            }
            std::string num(start, p - start);
            v.is_float = is_f;
            if (!num.empty()) {
                try {
                    if (is_f) {
                        v.nval = std::stod(num);
                        v.ival = (int64_t)v.nval;
                    } else {
                        v.ival = std::stoll(num);
                        v.nval = (double)v.ival;
                    }
                } catch (...) {}
            }
        }
        return v;
    }
};

// ============================================================================
// 2. Fast Byte-Level BPE Tokenizer + Qwen4 Chat Template
// ============================================================================
static inline std::string trimWs(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static inline uint32_t nextUtf8Cp(const std::string& s, size_t& i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80u) { ++i; return c; }
    if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        uint32_t cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu);
        i += 2; return cp;
    }
    if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        uint32_t cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6) | ((unsigned char)s[i + 2] & 0x3Fu);
        i += 3; return cp;
    }
    if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        uint32_t cp = ((c & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12) |
                      (((unsigned char)s[i + 2] & 0x3Fu) << 6) | ((unsigned char)s[i + 3] & 0x3Fu);
        i += 4; return cp;
    }
    ++i; return c;
}

class Qwen4Tokenizer {
public:
    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> idToToken;
    std::unordered_map<std::string, int> merges;
    std::unordered_map<std::string, int> addedTokens;
    std::string byteToUtf8[256];
    std::unordered_map<uint32_t, uint8_t> cpToByte;
    mutable std::unordered_map<std::string, std::vector<int>> wordCache;

    int thinkStartId = 248068;
    int thinkEndId   = 248069;
    int imStartId    = 248045;
    int imEndId      = 248046;
    std::unordered_set<int> eosIds;

    explicit Qwen4Tokenizer(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Failed to open tokenizer: %s\n", path.c_str()); exit(1); }
        fseek(f, 0, SEEK_END);
        size_t fsz = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        std::string buf(fsz, '\0');
        if (fread(&buf[0], 1, fsz, f) != fsz) { fclose(f); exit(1); }
        fclose(f);

        // Build GPT-2 / Qwen byte <-> unicode maps
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n++);
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            std::string u;
            appendUtf8(u, (uint32_t)cs[i]);
            byteToUtf8[bs[i]] = u;
            cpToByte[(uint32_t)cs[i]] = (uint8_t)bs[i];
        }

        JsonParser jp{buf.data(), buf.data() + buf.size()};
        JVal root = jp.parse();
        const JVal* model = root.get("model");
        if (!model) { fprintf(stderr, "tokenizer.json missing model\n"); exit(1); }

        int maxId = 0;
        if (const JVal* vo = model->get("vocab")) {
            vocab.reserve(vo->obj.size() + 64);
            for (const auto& kv : vo->obj) {
                int id = kv.second.as_int();
                vocab[kv.first] = id;
                if (id > maxId) maxId = id;
            }
        }
        if (const JVal* added = root.get("added_tokens")) {
            for (const auto& a : added->arr) {
                const JVal* c = a.get("content");
                const JVal* idv = a.get("id");
                if (c && idv) {
                    int id = idv->as_int();
                    addedTokens[c->sval] = id;
                    vocab[c->sval] = id;
                    if (id > maxId) maxId = id;
                }
            }
        }
        idToToken.assign(maxId + 1, "");
        for (const auto& kv : vocab) {
            if (kv.second >= 0 && kv.second <= maxId) idToToken[kv.second] = kv.first;
        }
        if (const JVal* mg = model->get("merges")) {
            merges.reserve(mg->arr.size());
            for (size_t rank = 0; rank < mg->arr.size(); ++rank) {
                const auto& m = mg->arr[rank];
                if (m.type == JVal::JSTR) {
                    merges[m.sval] = (int)rank;
                } else if (m.type == JVal::JARR && m.arr.size() == 2) {
                    merges[m.arr[0].sval + " " + m.arr[1].sval] = (int)rank;
                }
            }
        }

        auto findId = [&](const char* k, int def) { auto it = vocab.find(k); return it != vocab.end() ? it->second : def; };
        thinkStartId = findId("<think>", 248068);
        thinkEndId   = findId("</think>", 248069);
        imStartId    = findId("<|im_start|>", 248045);
        imEndId      = findId("<|im_end|>", 248046);
        eosIds.insert(imEndId);
        if (vocab.count("<|endoftext|>")) eosIds.insert(vocab["<|endoftext|>"]);
    }

    std::string decodeTokenBytes(int id, bool showThink = false) const {
        if (id < 0 || id >= (int)idToToken.size()) return "";
        const std::string& tok = idToToken[id];
        if (tok == "<|im_end|>" || tok == "<|endoftext|>" || tok == "<|im_start|>") return "";
        if (!showThink && (tok == "<think>" || tok == "</think>")) return "";
        if (addedTokens.count(tok)) return tok;
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            size_t prev = i;
            uint32_t cp = nextUtf8Cp(tok, i);
            auto it = cpToByte.find(cp);
            if (it != cpToByte.end()) out.push_back((char)it->second);
            else out.append(tok, prev, i - prev);
        }
        return out;
    }

    std::string decode(const std::vector<int>& ids, bool showThink = false) const {
        std::string out;
        for (int id : ids) out += decodeTokenBytes(id, showThink);
        return out;
    }

    // Qwen4 pre-tokenizer matching:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static bool isLetter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0u && cp != 0xD7u && cp != 0xF7u && cp < 0x2000u) return true;
        if (cp >= 0x3040u && cp <= 0xD7AFu) return true; // CJK / Kana / Hangul
        return false;
    }
    static bool isDigit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool isSpace(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f'; }

    static void pretokenize(const std::string& s, std::vector<std::string>& out) {
        size_t i = 0, n = s.size();
        while (i < n) {
            // 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'' && i + 1 < n) {
                char c1 = (char)tolower((unsigned char)s[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    out.push_back(s.substr(i, 2)); i += 2; continue;
                }
                if (i + 2 < n) {
                    char c2 = (char)tolower((unsigned char)s[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        out.push_back(s.substr(i, 3)); i += 3; continue;
                    }
                }
            }

            size_t j = i;
            uint32_t cp0 = nextUtf8Cp(s, j);

            // 2. \p{N}{1,3} (1 to 3 digits per LFM2.5 pre-tokenizer)
            if (isDigit(cp0)) {
                size_t k = j;
                for (int d = 1; d < 3 && k < n; ++d) {
                    size_t nk = k;
                    uint32_t cp = nextUtf8Cp(s, nk);
                    if (!isDigit(cp)) break;
                    k = nk;
                }
                out.push_back(s.substr(i, k - i));
                i = k; continue;
            }

            // 3. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (isLetter(cp0)) {
                size_t k = j;
                while (k < n) {
                    size_t nk = k;
                    uint32_t cp = nextUtf8Cp(s, nk);
                    if (!isLetter(cp)) break;
                    k = nk;
                }
                out.push_back(s.substr(i, k - i));
                i = k; continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && j < n) {
                size_t j2 = j;
                uint32_t cp1 = nextUtf8Cp(s, j2);
                if (isLetter(cp1)) {
                    size_t k = j2;
                    while (k < n) {
                        size_t nk = k;
                        uint32_t cp = nextUtf8Cp(s, nk);
                        if (!isLetter(cp)) break;
                        k = nk;
                    }
                    out.push_back(s.substr(i, k - i));
                    i = k; continue;
                }
            }

            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (!isSpace(cp0) || (cp0 == ' ' && j < n)) {
                size_t startPunct = (cp0 == ' ') ? j : i;
                size_t k = startPunct;
                bool hasPunct = false;
                while (k < n) {
                    size_t nk = k;
                    uint32_t cp = nextUtf8Cp(s, nk);
                    if (isSpace(cp) || isLetter(cp) || isDigit(cp)) break;
                    hasPunct = true;
                    k = nk;
                }
                if (hasPunct) {
                    while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
                    out.push_back(s.substr(i, k - i));
                    i = k; continue;
                }
            }

            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (isSpace(cp0)) {
                size_t k = j;
                size_t lastNl = (cp0 == '\r' || cp0 == '\n') ? j : std::string::npos;
                while (k < n) {
                    size_t nk = k;
                    uint32_t cp = nextUtf8Cp(s, nk);
                    if (!isSpace(cp)) break;
                    if (cp == '\r' || cp == '\n') lastNl = nk;
                    k = nk;
                }
                if (lastNl != std::string::npos) {
                    out.push_back(s.substr(i, lastNl - i));
                    i = lastNl; continue;
                }
                if (k < n && k > i + 1) {
                    // \s+(?!\S): leave last space for the following word!
                    out.push_back(s.substr(i, k - 1 - i));
                    i = k - 1; continue;
                }
                out.push_back(s.substr(i, k - i));
                i = k; continue;
            }

            out.push_back(s.substr(i, j - i));
            i = j;
        }
    }

    void encodeChunk(const std::string& text, std::vector<int>& out) const {
        if (text.empty()) return;
        std::vector<std::string> words;
        pretokenize(text, words);
        for (const auto& w : words) {
            auto cit = wordCache.find(w);
            if (cit != wordCache.end()) {
                out.insert(out.end(), cit->second.begin(), cit->second.end());
                continue;
            }
            std::vector<std::string> syms;
            syms.reserve(w.size());
            for (unsigned char b : w) syms.push_back(byteToUtf8[b]);
            while (syms.size() > 1) {
                int bestRank = 0x7fffffff, bestIdx = -1;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    auto it = merges.find(syms[i] + " " + syms[i + 1]);
                    if (it != merges.end() && it->second < bestRank) {
                        bestRank = it->second;
                        bestIdx = (int)i;
                    }
                }
                if (bestIdx < 0) break;
                syms[bestIdx] += syms[bestIdx + 1];
                syms.erase(syms.begin() + bestIdx + 1);
            }
            std::vector<int> ids;
            ids.reserve(syms.size());
            for (const auto& sym : syms) {
                auto it = vocab.find(sym);
                if (it != vocab.end()) ids.push_back(it->second);
            }
            if (wordCache.size() < 200000) wordCache.emplace(w, ids);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }

    std::vector<int> encode(const std::string& text) const {
        static const char* kSpecials[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<think>", "</think>",
            "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"
        };
        std::vector<std::string> specials;
        for (const char* sp : kSpecials) {
            if (addedTokens.count(sp)) specials.emplace_back(sp);
        }

        std::vector<int> tokens;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t earliest = std::string::npos;
            std::string found;
            for (const auto& sp : specials) {
                size_t p = text.find(sp, pos);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                    found = sp;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > pos) encodeChunk(text.substr(pos, earliest - pos), tokens);
                auto it = vocab.find(found);
                if (it != vocab.end()) tokens.push_back(it->second);
                pos = earliest + found.size();
            } else {
                encodeChunk(text.substr(pos), tokens);
                break;
            }
        }
        return tokens;
    }

    static std::string extractContent(const JVal* c) {
        if (!c) return "";
        if (c->type == JVal::JSTR) return c->sval;
        if (c->type == JVal::JARR) {
            std::string out;
            for (const auto& part : c->arr) {
                if (const JVal* t = part.get("text")) out += t->as_str();
            }
            return out;
        }
        return "";
    }

    std::vector<int> formatPrompt(const std::string& userPrompt, bool enableThinking, const std::string& reasoningEffort = "") const {
        JVal msg;
        msg.type = JVal::JOBJ;
        JVal r; r.type = JVal::JSTR; r.sval = "user";
        JVal c; c.type = JVal::JSTR; c.sval = userPrompt;
        msg.obj["role"] = r;
        msg.obj["content"] = c;
        std::vector<JVal> msgs{msg};
        return formatMessages(msgs, nullptr, enableThinking, reasoningEffort);
    }

    std::vector<int> formatMessages(const std::vector<JVal>& messages, const std::vector<JVal>* tools,
                                    bool enableThinking, const std::string& reasoningEffort = "") const {
        std::string prompt;
        bool firstIsSystem = false;
        std::string sysContent;
        if (!messages.empty()) {
            std::string r0 = messages[0].get("role") ? messages[0].get("role")->as_str() : "";
            if (r0 == "system" || r0 == "developer") {
                firstIsSystem = true;
                sysContent = trimWs(extractContent(messages[0].get("content")));
            }
        }

        std::string reasoningInstr;
        if (enableThinking) {
            if (reasoningEffort == "low") {
                reasoningInstr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
            } else if (reasoningEffort == "xhigh") {
                reasoningInstr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
            }
        }

        if (tools && !tools->empty()) {
            prompt += "<|im_start|>system\n";
            if (!reasoningInstr.empty()) prompt += reasoningInstr + "\n\n";
            prompt += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& t : *tools) prompt += "\n" + jvalToJson(t);
            prompt += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                      "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                      "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
                      "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                      "- Required parameters MUST be specified\n"
                      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                      "</IMPORTANT>";
            if (!sysContent.empty()) prompt += "\n\n" + sysContent;
            prompt += "<|im_end|>\n";
        } else if (firstIsSystem) {
            std::string prefix = reasoningInstr.empty() ? "" : (reasoningInstr + "\n\n");
            prompt += "<|im_start|>system\n" + prefix + sysContent + "<|im_end|>\n";
        } else if (!reasoningInstr.empty()) {
            prompt += "<|im_start|>system\n" + reasoningInstr + "<|im_end|>\n";
        }

        int lastQueryIdx = (int)messages.size() - 1;
        for (int idx = (int)messages.size() - 1; idx >= 0; --idx) {
            std::string role = messages[idx].get("role") ? messages[idx].get("role")->as_str() : "";
            if (role == "user") {
                std::string c = trimWs(extractContent(messages[idx].get("content")));
                if (!(c.size() >= 31 && c.rfind("<tool_response>", 0) == 0 && c.substr(c.size() - 16) == "</tool_response>")) {
                    lastQueryIdx = idx;
                    break;
                }
            }
        }

        for (int idx = 0; idx < (int)messages.size(); ++idx) {
            const auto& m = messages[idx];
            std::string role = m.get("role") ? m.get("role")->as_str("user") : "user";
            if (role == "system" || role == "developer") continue;
            std::string content = trimWs(extractContent(m.get("content")));

            if (role == "user") {
                prompt += "<|im_start|>user\n" + content + "<|im_end|>\n";
            } else if (role == "assistant") {
                std::string rc = m.get("reasoning_content") ? m.get("reasoning_content")->as_str() : "";
                if (rc.empty()) {
                    size_t endR = content.find("</think>");
                    if (endR != std::string::npos) {
                        std::string before = content.substr(0, endR);
                        size_t startR = before.find("<think>");
                        rc = (startR != std::string::npos) ? before.substr(startR + 7) : before;
                        content = trimWs(content.substr(endR + 8));
                    }
                }
                rc = trimWs(rc);
                if (idx > lastQueryIdx && !rc.empty()) {
                    prompt += "<|im_start|>assistant\n<think>\n" + rc + "\n</think>\n\n" + content;
                } else {
                    prompt += "<|im_start|>assistant\n" + content;
                }
                if (const JVal* tcs = m.get("tool_calls")) {
                    for (size_t ti = 0; ti < tcs->arr.size(); ++ti) {
                        const JVal& tcRaw = tcs->arr[ti];
                        const JVal* fn = tcRaw.get("function") ? tcRaw.get("function") : &tcRaw;
                        std::string fnName = fn->get("name") ? fn->get("name")->as_str() : "";
                        if (ti == 0) prompt += content.empty() ? ("<tool_call>\n<function=" + fnName + ">\n") : ("\n\n<tool_call>\n<function=" + fnName + ">\n");
                        else         prompt += "\n<tool_call>\n<function=" + fnName + ">\n";

                        JVal parsedArgs;
                        const JVal* argsObj = nullptr;
                        if (const JVal* av = fn->get("arguments")) {
                            if (av->type == JVal::JOBJ) argsObj = av;
                            else if (av->type == JVal::JSTR) {
                                JsonParser ap{av->sval.data(), av->sval.data() + av->sval.size()};
                                parsedArgs = ap.parse();
                                if (parsedArgs.type == JVal::JOBJ) argsObj = &parsedArgs;
                            }
                        }
                        if (argsObj) {
                            std::vector<std::string> akeys;
                            for (const auto& kv : argsObj->obj) akeys.push_back(kv.first);
                            std::sort(akeys.begin(), akeys.end());
                            for (const auto& ak : akeys) {
                                const auto& av = argsObj->obj.at(ak);
                                prompt += "<parameter=" + ak + ">\n";
                                if (av.type == JVal::JSTR) prompt += av.sval;
                                else prompt += jvalToJson(av);
                                prompt += "\n</parameter>\n";
                            }
                        }
                        prompt += "</function>\n</tool_call>";
                    }
                }
                prompt += "<|im_end|>\n";
            } else if (role == "tool") {
                std::string prevRole = (idx > 0 && messages[idx - 1].get("role")) ? messages[idx - 1].get("role")->as_str() : "";
                std::string nextRole = (idx + 1 < (int)messages.size() && messages[idx + 1].get("role")) ? messages[idx + 1].get("role")->as_str() : "";
                if (prevRole != "tool") prompt += "<|im_start|>user";
                prompt += "\n<tool_response>\n" + content + "\n</tool_response>";
                if (nextRole != "tool") prompt += "<|im_end|>\n";
            }
        }

        if (enableThinking) prompt += "<|im_start|>assistant\n";
        else                prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        return encode(prompt);
    }
};

