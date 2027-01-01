// g9-stream-test: CPU only. Drives tools/g9-stream.h with scripted parses: steps that lose a tool call or text, parses
// that throw, and the final-step fallback.
#include "g9-stream.h"
#include <cstdio>
#include <stdexcept>

static int fails = 0;

static common_chat_msg msg(const std::string & r, const std::string & c, const std::string & args = "") {
    common_chat_msg m;
    m.role = "assistant"; m.reasoning_content = r; m.content = c;
    if (!args.empty()) { common_chat_tool_call t; t.name = "read"; t.arguments = args; t.id = "c1"; m.tool_calls.push_back(t); }
    return m;
}

struct Client {
    StreamGuard g;
    std::string r, c, a;
    void step(const std::string & text, bool final, const common_chat_msg * m) {   // m null: the parse throws
        auto d = g.step(text, final, [&](const std::string &, bool) -> common_chat_msg {
            if (!m) throw std::runtime_error("no parse");
            return *m;
        });
        for (auto & x : d) { r += x.reasoning_content_delta; c += x.content_delta; a += x.tool_call_delta.arguments; }
    }
    void want(const char * name, const std::string & wr, const std::string & wc, const std::string & wa) {
        const bool ok = r == wr && c == wc && a == wa;
        printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) { ++fails; printf("  reasoning [%s] content [%s] args [%s]\n", r.c_str(), c.c_str(), a.c_str()); }
    }
};

int main() {
    {
        std::string hit;
        std::string text = "before STOP" + std::string(120, 'x') + "END";
        if (!trim_new_stop(text, 7, {"END", "STOP"}, hit) || text != "before " || hit != "STOP") ++fails;
        text = "abcSTOP";
        if (!trim_new_stop(text, 5, {"", "STOP"}, hit) || text != "abc") ++fails;
        text = "oldSTOPnew";
        if (trim_new_stop(text, 7, {"STOP"}, hit)) ++fails;
        text = "STOP<|end|>";
        if (!trim_new_stop(text, 0, {"STOP", "<|end|>"}, hit, std::string::npos) || text != "STOP") ++fails;
        text = "a\xc3\xa9!";
        if (!trim_new_stop(text, 2, {"\xc3\xa9"}, hit) || text != "a") ++fails;
    }
    {   // the reported failure: a step loses the call, the next one has it again
        Client k; auto m1 = msg("hm", "", "{"), m2 = msg("hm", ""), m3 = msg("hm", "", "{\"p\":1}");
        k.step("aaaa", false, &m1); k.step("aaaaa", false, &m2); k.step("aaaaaaaa", true, &m3);
        k.want("lost call skipped, then caught up", "hm", "", "{\"p\":1}");
    }
    {
        Client k; auto m1 = msg("", "He"), m2 = msg("", "Hello");
        k.step("He", false, &m1); k.step("Hel", false, nullptr); k.step("Hello", true, &m2);
        k.want("a throwing partial parse is skipped", "", "Hello", "");
    }
    {   // final fails after reasoning and content were sent: only the unsent tail, no thinking again
        Client k; auto m1 = msg("think", "Hi");
        k.step("think</think>Hi", false, &m1); k.step("think</think>Hi there", true, nullptr);
        k.want("final throws: only the tail", "think", "Hi there", "");
    }
    {
        Client k;
        k.step("raw <x", false, nullptr); k.step("raw <x> reply", true, nullptr);
        k.want("final throws, nothing sent: the whole reply", "", "raw <x> reply", "");
    }
    {   // nothing visible sent yet although a partial parse succeeded
        Client k; auto m0 = msg("", "");
        k.step("<tool", false, &m0); k.step("<tool junk", true, nullptr);
        k.want("final throws, only empty steps: the whole reply", "", "<tool junk", "");
    }
    {
        Client k; auto m1 = msg("hm", "", "{\"p\""), m2 = msg("hm", "");
        k.step("abc", false, &m1); k.step("abcdef", true, &m2);
        k.want("final loses a sent call: call kept, no text", "hm", "", "{\"p\"");
    }
    {
        Client k; auto m1 = msg("", "Hello");
        k.step("Hello STOP", false, &m1); k.step("Hello", true, nullptr);
        k.want("final text cut by a stop string: nothing extra", "", "Hello", "");
    }
    {   // a parse that reads new text as nothing (a call format it does not know) must not end the turn in silence
        Client k; auto m1 = msg("", "");
        k.step("hi", false, &m1); k.step("hi <tool>junk", true, &m1);
        k.want("parse ate the reply: its bytes sent as content", "", "hi <tool>junk", "");
    }
    {   // ... and after an answer was already sent the bytes still follow it as text
        Client k; auto m1 = msg("", "Hi"), m2 = msg("", "Hi");
        k.step("Hi", false, &m1); k.step("Hi <tool>junk", true, &m2);
        k.want("parse ate the rest after an answer: text appended", "", "Hi <tool>junk", "");
    }
    {   // the strict parse of the whole reply loses a call the lenient one keeps: the lenient one wins
        StreamGuard g;
        auto d = g.step("ab", true, [](const std::string &, bool partial) -> common_chat_msg {
            common_chat_msg m;
            m.role = "assistant";
            if (partial) { common_chat_tool_call t; t.name = "read"; t.id = "c1"; t.arguments = "{\"p\":1}"; m.tool_calls.push_back(t); }
            return m;
        });
        std::string a;
        for (auto & x : d) a += x.tool_call_delta.arguments;
        const bool ok = g.prev.tool_calls.size() == 1 && a == "{\"p\":1}";
        printf("%s %s\n", ok ? "PASS" : "FAIL", "final: lenient parse rescues a rejected call");
        if (!ok) { ++fails; printf("  calls %zu args [%s]\n", g.prev.tool_calls.size(), a.c_str()); }
    }
    {   // as the server runs it: partial steps pass over the junk, the final step brings only its last bytes
        Client k; auto m1 = msg("hm", "");
        k.step("hm</think>", false, &m1); k.step("hm</think><tool_call>ju", false, &m1);
        k.step("hm</think><tool_call>junk</tool_call>", true, &m1);
        k.want("junk passed over by partial steps: all of it sent", "hm", "<tool_call>junk</tool_call>", "");
    }
    {
        Client k; auto m1 = msg("hm", "");
        k.step("hm\n</think>", false, &m1); k.step("hm\n</think>\n\n", true, &m1);
        k.want("only closing tags left: nothing sent", "hm", "", "");
    }
    {   // a silent stream gets comment lines; a busy or finished one none; 0 turns them off
        using ms = std::chrono::milliseconds;
        std::string got, off;
        KeepAlive ka([&](const char * p, size_t n) { got.append(p, n); return true; }, ms(50));
        KeepAlive no([&](const char * p, size_t n) { off.append(p, n); return true; }, ms(0));
        for (int i = 0; i < 10; ++i) { ka.write("x"); std::this_thread::sleep_for(ms(10)); }
        const bool busy = got == "xxxxxxxxxx";
        std::this_thread::sleep_for(ms(180));
        ka.stop();
        const std::string end = got;
        std::this_thread::sleep_for(ms(120));
        const bool ok = busy && end.size() >= 10 + 2 * 3 && end.compare(10, 3, ":\n\n") == 0 && got == end && off.empty();
        printf("%s %s\n", ok ? "PASS" : "FAIL", "keep-alive: only while silent, none after stop or when off");
        if (!ok) { ++fails; printf("  busy %d bytes %zu off %zu\n", busy, end.size(), off.size()); }
    }
    {   // a call the parser loses half way is reported, a whole one (or none) is not
        Client a, b, c;
        auto half = msg("", "", "{\"path\":\"/t\",\"content\":\"<a>\""), whole = msg("", "", "{\"path\":\"/t\"}"), none = msg("", "Hi");
        a.step("x", false, &half); a.step("xx", true, nullptr);
        b.step("x", true, &whole);
        c.step("Hi", true, &none);
        const bool ok = a.g.unfinished_call() && !b.g.unfinished_call() && !c.g.unfinished_call();
        printf("%s %s\n", ok ? "PASS" : "FAIL", "unfinished call detected, complete ones not");
        if (!ok) ++fails;
    }
    {   // G9_CUT_CALL: a call cut by max_tokens (arguments never closed) is a cut reply, not a call; G9_CUT_CALL=0 fails it
        StreamGuard half, whole, none;
        common_chat_tool_call c; c.name = "write_file"; c.id = "c1";
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\\nline";
        half.prev.tool_calls.push_back(c);
        c.arguments = "{\"path\":\"/a.txt\",\"content\":\"line one\"}";
        whole.prev.tool_calls.push_back(c);
        none.prev.content = "Hi";
        const bool ok = cut_in_call(half, "length") && !cut_in_call(half, "stop") && !cut_in_call(whole, "length") && !cut_in_call(none, "length");
        printf("%s %s\n", ok ? "PASS" : "FAIL", "a call cut by max_tokens is a cut reply; whole calls and stop ends are not");
        if (!ok) ++fails;
    }
    {   // text_after_thinking + drop_lone_think_tag + lone opening tag in has_text (v2.2.4 45998b7 / 0d4f092)
        const common_chat_msg with_r = msg("plan", "");
        const common_chat_msg no_r = msg("", "hi");
        const std::string raw_q = "<think>plan</think>\n<tool_call>{\"x\":1";
        const std::string raw_m = "[THINK]plan[/THINK] [TOOL_CALLS]fn[ARGS]{";
        const bool ok = text_after_thinking(raw_q, with_r) == "<tool_call>{\"x\":1" &&
                        text_after_thinking(raw_m, with_r) == "[TOOL_CALLS]fn[ARGS]{" &&
                        text_after_thinking(raw_q, no_r) == raw_q &&
                        drop_lone_think_tag(msg("", "[THINK]")).content.empty() &&
                        drop_lone_think_tag(msg("", "<think>")).content.empty() &&
                        drop_lone_think_tag(msg("", "hello")).content == "hello" &&
                        !StreamGuard::has_text("[THINK]", 0) &&
                        !StreamGuard::has_text("<think>", 0) &&
                        StreamGuard::has_text("hi", 0);
        printf("%s %s\n", ok ? "PASS" : "FAIL", "cut call drops repeated thinking; lone opening thinking tag is empty");
        if (!ok) ++fails;
    }
    {   // O6: identical partial text skips re-parse, and final step on same text reuses cached partial without re-calling partial=true
        StreamGuard g;
        int n_partial = 0, n_final = 0;
        auto parse = [&](const std::string &, bool partial) -> common_chat_msg {
            if (partial) { ++n_partial; return msg("r", "", "{\"p\":1}"); }
            ++n_final;
            return msg("r", "");   // strict drops call -> cached partial must rescue it
        };
        auto d1 = g.step("raw", false, parse);
        auto d2 = g.step("raw", false, parse);
        auto d3 = g.step("raw", true, parse);
        const bool ok = n_partial == 1 && n_final == 1 && !d1.empty() && d2.empty() && d3.empty() &&
                        g.prev.tool_calls.size() == 1 && g.prev.tool_calls[0].arguments == "{\"p\":1}";
        printf("%s %s\n", ok ? "PASS" : "FAIL", "O6: skip duplicate partial parse and reuse cached partial on final");
        if (!ok) { ++fails; printf("  n_partial=%d n_final=%d calls=%zu\n", n_partial, n_final, g.prev.tool_calls.size()); }
    }
    {   // O6 (#141 follow-up): empty-parser fast path matches common_chat_parse on valid, cut-off, and broken UTF-8
        bool ok = true;
        const std::vector<std::string> cases = {
            "", "hello world", "h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x9a\x80",
            "hi\xc3", "hi\xe2\x82", "hi\xf0\x9f\x98",
            "a\xff" "b", "a\x80" "b", "a\xc3" "b", "a\xe2\x82" "b",
            "<think>", "[THINK]"
        };
        for (const std::string & gp : {std::string(""), std::string("prefix: ")}) {
            common_chat_parser_params pp;
            pp.generation_prompt = common_chat_input(gp);
            for (const std::string & s : cases) {
                for (bool partial : {true, false}) {
                    const auto fast = parse_content_or_chat(s, partial, pp);
                    const auto ref = drop_lone_think_tag(common_chat_parse(common_chat_input(s), partial, pp));
                    if (fast.role != ref.role || fast.content != ref.content ||
                        fast.reasoning_content != ref.reasoning_content ||
                        fast.tool_calls.size() != ref.tool_calls.size()) {
                        ok = false;
                        printf("  mismatch gp=[%s] partial=%d len=%zu fast=[%s] ref=[%s]\n",
                               gp.c_str(), (int) partial, s.size(), fast.content.c_str(), ref.content.c_str());
                    }
                }
            }
        }
        printf("%s %s\n", ok ? "PASS" : "FAIL", "O6: empty-parser fast path matches PEG parser on valid, cut, and broken UTF-8");
        if (!ok) ++fails;
    }
    {   // O6: identical partial text skips re-parse, and final step on same text reuses cached partial without re-calling partial=true
        StreamGuard g;
        int n_partial = 0, n_final = 0;
        auto parse = [&](const std::string &, bool partial) -> common_chat_msg {
            if (partial) { ++n_partial; return msg("r", "", "{\"p\":1}"); }
            ++n_final;
            return msg("r", "");   // strict drops call -> cached partial must rescue it
        };
        auto d1 = g.step("raw", false, parse);
        auto d2 = g.step("raw", false, parse);
        auto d3 = g.step("raw", true, parse);
        const bool ok = n_partial == 1 && n_final == 1 && !d1.empty() && d2.empty() && d3.empty() &&
                        g.prev.tool_calls.size() == 1 && g.prev.tool_calls[0].arguments == "{\"p\":1}";
        printf("%s %s\n", ok ? "PASS" : "FAIL", "O6: skip duplicate partial parse and reuse cached partial on final");
        if (!ok) { ++fails; printf("  n_partial=%d n_final=%d calls=%zu\n", n_partial, n_final, g.prev.tool_calls.size()); }
    }
    {   // a template without a parser: the short way gives what the parser gives, also for a cut and a broken character
        bool ok = true;
        for (const char * gen : {"", "<think>\n"}) {
            common_chat_parser_params pp;
            pp.generation_prompt = common_chat_input(std::string(gen));
            for (const std::string t : {"", "Hi", " a\n\n", "caf\xc3\xa9 \xf0\x9f\x98\x80", "cut \xf0\x9f\x98", "bad \xff byte", "bad \xc3(", "\xe2\x82", "over \xc0\xaf"})
                for (const bool partial : {true, false}) {
                    std::string a, b;
                    try { const auto m = common_chat_parse(common_chat_input(t), partial, pp); a = m.role + "|" + m.content; } catch (const std::exception &) { a = "throws"; }
                    try { const auto m = content_only_parse(t, partial, pp); b = m.role + "|" + m.content; } catch (const std::exception &) { b = "throws"; }
                    if (a != b) { ok = false; printf("  [%s] partial %d: parser [%s] short [%s]\n", t.c_str(), partial, a.c_str(), b.c_str()); }
                }
        }
        printf("%s %s\n", ok ? "PASS" : "FAIL", "no parser: the same content as the parser's");
        fails += !ok;
    }
    printf(fails ? "FAILED: %d\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
