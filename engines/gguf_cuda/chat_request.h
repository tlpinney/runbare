// Reads chat requests and prepares reply text for the server in gguf_cuda.cu.
// Plain C++ with no CUDA, so `make test` can check it on any machine.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

inline std::string jsonEscape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c < 0x20) { char u[8]; snprintf(u, sizeof(u), "\\u%04x", c); out += u; }
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

// Just enough JSON to read a chat request. Keys can come in any order: `bared` sends them sorted, so
// "content" arrives before "role".
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    const Json* get(const char* key) const {
        for (auto& f : fields) if (f.first == key) return &f.second;
        return nullptr;
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++; }
    bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { i++; return true; } return false; }
    bool word(const char* w) { size_t n = strlen(w); if (s.compare(i, n, w) != 0) return false; i += n; return true; }

    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return false;
        }
        return true;
    }

    bool string(std::string& out) {
        if (!eat('"')) return false;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (i >= s.size()) return false;
            c = s[i++];
            switch (c) {
                case '"': case '\\': case '/': out.push_back(c); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp, lo;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        if (!word("\\u") || !hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                    else {
                        if (cp < 0x10000) out.push_back((char)(0xE0 | (cp >> 12)));
                        else { out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); }
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool digits() {
        size_t start = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        return i > start;
    }

    // strtod alone also takes NaN, Infinity and hex, which aren't JSON.
    bool number(Json& v) {
        size_t start = i;
        if (i < s.size() && s[i] == '-') i++;
        if (i < s.size() && s[i] == '0') i++;
        else if (!digits()) return false;
        if (i < s.size() && s[i] == '.') { i++; if (!digits()) return false; }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++;
            if (!digits()) return false;
        }
        v.type = Json::Number;
        v.number = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }

    bool value(Json& v, int depth = 0) {
        if (depth > 64) return false;
        ws();
        if (i >= s.size()) return false;
        if (s[i] == '"') { v.type = Json::String; return string(v.str); }
        if (s[i] == '{') {
            v.type = Json::Object; i++;
            if (eat('}')) return true;
            do {
                std::pair<std::string, Json> f;
                ws();
                if (!string(f.first) || !eat(':') || !value(f.second, depth + 1)) return false;
                v.fields.push_back(std::move(f));
            } while (eat(','));
            return eat('}');
        }
        if (s[i] == '[') {
            v.type = Json::Array; i++;
            if (eat(']')) return true;
            do {
                v.items.emplace_back();
                if (!value(v.items.back(), depth + 1)) return false;
            } while (eat(','));
            return eat(']');
        }
        if (word("true")) { v.type = Json::Bool; v.boolean = true; return true; }
        if (word("false")) { v.type = Json::Bool; return true; }
        if (word("null")) return true;
        return number(v);
    }

    bool parse(Json& v) { if (!value(v)) return false; ws(); return i == s.size(); }
};

struct ChatRequest {
    std::vector<std::pair<std::string, std::string>> messages; // role, text
    bool stream = false;
    int maxTokens = 512;
    float temperature = 0.0f;
};

// Reads one message's text. `content` is a string, or a list of parts such as
// {"type":"text","text":"..."}; parts that aren't text are skipped.
inline bool messageText(const Json& msg, const std::string& role, std::string& text) {
    const Json* content = msg.get("content");
    if (!content || content->type == Json::Null) {
        // An assistant message that only calls tools has no content. `bared` sends these.
        const Json* calls = msg.get("tool_calls");
        return role == "assistant" && calls && calls->type == Json::Array && !calls->items.empty();
    }
    if (content->type == Json::String) { text = content->str; return true; }
    if (content->type != Json::Array || content->items.empty()) return false;
    for (auto& part : content->items) {
        const Json* type = part.get("type");
        const Json* t = part.get("text");
        if (part.type != Json::Object) return false;
        if (type && type->type != Json::String) return false;
        if (type && type->str != "text") continue;
        if (!t || t->type != Json::String) return false;
        text += t->str;
    }
    return true;
}

// Returns an empty string on success, or what is wrong with the request.
inline std::string parseChatRequest(const std::string& body, ChatRequest& out) {
    Json req;
    if (!JsonParser{body}.parse(req) || req.type != Json::Object) return "request body must be a valid JSON object";

    const Json* list = req.get("messages");
    if (!list || list->type != Json::Array || list->items.empty()) return "messages must be a non-empty list";
    for (size_t k = 0; k < list->items.size(); ++k) {
        const Json& m = list->items[k];
        std::string at = "messages[" + std::to_string(k) + "]", text;
        const Json* role = m.get("role");
        if (!role || role->type != Json::String || role->str.empty()) return at + ".role must be a string";
        if (!messageText(m, role->str, text)) return at + ".content must be a string or a list of parts";
        out.messages.push_back({role->str, text});
    }

    // Optional settings can also be null, which means the default.
    auto setting = [&](const char* key) {
        const Json* v = req.get(key);
        return v && v->type != Json::Null ? v : nullptr;
    };
    if (const Json* v = setting("stream")) {
        if (v->type != Json::Bool) return "stream must be true or false";
        out.stream = v->boolean;
    }
    const Json* limit = setting("max_tokens");
    if (!limit) limit = setting("max_completion_tokens");
    if (limit) {
        if (limit->type != Json::Number) return "max_tokens must be a number";
        out.maxTokens = (int)std::min(std::max(limit->number, 1.0), 1e9);
    }
    if (const Json* v = setting("temperature")) {
        if (v->type != Json::Number) return "temperature must be a number";
        out.temperature = (float)std::min(std::max(v->number, 0.0), 100.0);
    }
    return "";
}

// Turns token bytes into valid UTF-8. A character can span tokens, so an unfinished one is held until
// the rest arrives. Bytes that can't form a character become U+FFFD.
class Utf8Stream {
    std::string pending;

public:
    std::string feed(const std::string& bytes, bool end = false) {
        pending += bytes;
        std::string out;
        size_t i = 0;
        while (i < pending.size()) {
            unsigned char c = (unsigned char)pending[i];
            size_t need = c < 0x80 ? 1 : c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
            size_t have = need ? 1 : 0;
            while (have > 0 && have < need && i + have < pending.size()) {
                unsigned char d = (unsigned char)pending[i + have], lo = 0x80, hi = 0xBF;
                if (have == 1) { // rules out overlong forms, surrogates and anything past U+10FFFF
                    if (c == 0xE0) lo = 0xA0;
                    if (c == 0xED) hi = 0x9F;
                    if (c == 0xF0) lo = 0x90;
                    if (c == 0xF4) hi = 0x8F;
                }
                if (d < lo || d > hi) break;
                have++;
            }
            if (need && have == need) { out.append(pending, i, need); i += need; continue; }
            if (need && i + have == pending.size() && !end) break; // unfinished: wait for more
            out += "\xEF\xBF\xBD";
            i += std::max<size_t>(have, 1);
        }
        pending.erase(0, i);
        return out;
    }

    // Call once after the last token.
    std::string finish() { return feed("", true); }
};
