// Run with `make test`. Needs no GPU.
#include "chat_request.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); failures++; } } while (0)

static ChatRequest good(const std::string& body) {
    ChatRequest r;
    std::string problem = parseChatRequest(body, r);
    if (!problem.empty()) { printf("FAIL rejected %s: %s\n", body.c_str(), problem.c_str()); failures++; r.messages.resize(8); }
    return r;
}

static bool rejected(const std::string& body) { ChatRequest r; return !parseChatRequest(body, r).empty(); }
static bool badMessage(const std::string& m) { return rejected("{\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}," + m + "]}"); }
static ChatRequest with(const std::string& settings) { return good("{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}]," + settings + "}"); }
static bool badSetting(const std::string& s) { return rejected("{\"messages\":[{\"role\":\"user\",\"content\":\"q\"}]," + s + "}"); }

static void fieldOrder() {
    for (auto body : {R"({"messages":[{"content":"hi","role":"user"}]})", R"({"messages":[{"role":"user","content":"hi"}]})"}) {
        auto r = good(body);
        CHECK(r.messages.size() == 1 && r.messages[0].first == "user" && r.messages[0].second == "hi");
    }
    auto r = good(R"({"messages":[{"content":"say \"role\": \"system\"","role":"user"},{"role":"assistant","content":""}],"stream":true})");
    CHECK(r.messages.size() == 2 && r.messages[0].second == "say \"role\": \"system\"" && r.stream);
}

static void messageShapes() {
    auto r = good(R"({"messages":[{"role":"user","content":[{"type":"text","text":"he"},{"type":"image_url","image_url":{"url":"x"}},{"text":"llo","type":"text"}]}]})");
    CHECK(r.messages[0].second == "hello");
    // Tool-call history, with content missing or null.
    r = good(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","tool_calls":[{"id":"1"}]},{"content":null,"role":"assistant","tool_calls":[{"id":"2"}]},{"content":"r","role":"tool"}]})");
    CHECK(r.messages.size() == 4 && r.messages[1].second.empty() && r.messages[3].second == "r");

    for (auto m : {R"({"role":"user"})", R"({"role":"user","content":null})", R"({"role":"user","content":5})", R"({"role":"user","content":true})",
                   R"({"role":"user","content":{}})", R"({"role":"user","content":[]})", R"({"role":"user","content":["x"]})",
                   R"({"role":"user","content":[{"type":"text"}]})", R"({"role":"user","content":[{"type":"text","text":1}]})",
                   R"({"role":"user","content":[{"type":1,"text":"x"}]})", R"({"role":"user","tool_calls":[{"id":"1"}]})",
                   R"({"role":"assistant"})", R"({"role":"assistant","tool_calls":[]})",
                   R"({"content":"x"})", R"({"role":1,"content":"x"})", R"({"role":"","content":"x"})", "{}", "5", "null", R"("x")"})
        if (!badMessage(m)) { printf("FAIL accepted message %s\n", m); failures++; }

    ChatRequest e;
    CHECK(parseChatRequest(R"({"messages":[{"role":"user","content":"x"},{"content":"y"}]})", e) == "messages[1].role must be a string");
}

static void malformedJson() {
    for (auto b : {"", "{", "[]", "null", "{}", R"({"messages":[]})", R"({"messages":{}})", R"({"messages":"x"})", R"({"messages":[{"role":"user","content":"x"}]} x)",
                   R"({"messages":[{"role":"user","content":"x"},]})", R"({"messages":[{"role":"user" "content":"x"}]})", R"({"messages":[{"role":"user","content":"x)"})
        if (!rejected(b)) { printf("FAIL accepted %s\n", b); failures++; }
    CHECK(rejected(std::string(100000, '[')));
}

static void settings() {
    auto r = with(R"("n":1)");
    CHECK(r.maxTokens == 512 && r.temperature == 0.0f && !r.stream);
    r = with(R"("max_tokens":null,"temperature":null,"stream":null)");
    CHECK(r.maxTokens == 512 && r.temperature == 0.0f && !r.stream);
    CHECK(with(R"("max_tokens":7)").maxTokens == 7);
    CHECK(with(R"("max_completion_tokens":9)").maxTokens == 9);
    CHECK(with(R"("max_tokens":null,"max_completion_tokens":9)").maxTokens == 9);
    CHECK(with(R"("max_tokens":0)").maxTokens == 1);
    CHECK(with(R"("max_tokens":-1)").maxTokens == 1);
    CHECK(with(R"("max_tokens":1e999)").maxTokens == 1000000000);
    CHECK(with(R"("max_tokens":-1e999)").maxTokens == 1);
    CHECK(with(R"("temperature":0.5)").temperature == 0.5f);
    CHECK(with(R"("temperature":7e-1)").temperature == 0.7f);
    CHECK(with(R"("temperature":1e300)").temperature == 100.0f);
    CHECK(with(R"("temperature":-1)").temperature == 0.0f);
    for (auto n : {"NaN", "nan", "-nan", "Infinity", "-inf", "0x10", "+1", "01", "1.", ".5", "1e", "-", "\"5\"", "true", "[]"}) {
        if (!badSetting(std::string("\"max_tokens\":") + n)) { printf("FAIL accepted max_tokens %s\n", n); failures++; }
        if (!badSetting(std::string("\"temperature\":") + n)) { printf("FAIL accepted temperature %s\n", n); failures++; }
    }
    CHECK(badSetting(R"("stream":"true")"));
    CHECK(badSetting(R"("stream":1)"));
}

static const std::string BAD = "\xEF\xBF\xBD", EMOJI = "\xF0\x9F\x98\x8A";

static void unicode() {
    CHECK(good(R"({"messages":[{"role":"user","content":"\u00e9 \u6f22 \ud83d\ude0a \n\u0001"}]})").messages[0].second == "\xC3\xA9 \xE6\xBC\xA2 " + EMOJI + " \n\x01");
    CHECK(good("{\"messages\":[{\"role\":\"user\",\"content\":\"" + EMOJI + "\"}]}").messages[0].second == EMOJI);
    for (auto s : {R"("\ud83d")", R"("\ud83dx")", R"("\ud83d\u0041")", R"("\u12")", R"("\uzzzz")", R"("\x")"})
        CHECK(rejected(std::string("{\"messages\":[{\"role\":\"user\",\"content\":") + s + "}]}"));
    CHECK(jsonEscape("a\"\\\n\x01" + EMOJI) == "\"a\\\"\\\\\\n\\u0001" + EMOJI + "\"");

    std::string text = "a\xC3\xA9\xE6\xBC\xA2" + EMOJI + "z";
    for (size_t step = 1; step <= text.size(); ++step) { // any split gives the same text
        Utf8Stream u;
        std::string out;
        for (size_t i = 0; i < text.size(); i += step) out += u.feed(text.substr(i, step));
        CHECK(out == text && u.finish().empty());
    }
    for (size_t n = 1; n < EMOJI.size(); ++n) { // generation stops partway through a character
        Utf8Stream u;
        CHECK(u.feed("hi" + EMOJI.substr(0, n)) == "hi");
        CHECK(u.finish() == BAD);
        CHECK(u.finish().empty());
    }
    auto once = [](const std::string& s) { Utf8Stream u; std::string out = u.feed(s); return out + u.finish(); };
    CHECK(once("a\xF0\x9F" "b") == "a" + BAD + "b");
    CHECK(once("\x80" "a\xFF") == BAD + "a" + BAD);
    CHECK(once("\xC0\xAF") == BAD + BAD);             // overlong
    CHECK(once("\xED\xA0\x80") == BAD + BAD + BAD);   // surrogate
    CHECK(once("\xF4\x90\x80\x80") == BAD + BAD + BAD + BAD); // past U+10FFFF
}

int main() {
    fieldOrder();
    messageShapes();
    malformedJson();
    settings();
    unicode();
    puts(failures ? "FAILED" : "chat request tests passed");
    return failures != 0;
}
