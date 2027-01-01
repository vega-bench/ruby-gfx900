// The streaming step of g9-server: from the reply text so far to the deltas to send.
// A parse of a longer prefix can come back with *less* than the prefix before it (llama.cpp's PEG parser loses a
// half-written tool call at some chunk boundaries; its diff then throws "Invalid diff: now finding less tool calls!",
// which ended the client's turn mid-stream). Such a step, or one that throws, is never sent: the last good message is
// kept and the next chunk catches up.
// The other way a reply gets lost: the parser reads a malformed call (unknown tool, JSON inside <tool_call>, a doubled
// tag) as nothing at all, step after step, so the turn ends with thinking and no answer. The final step therefore looks
// at what the client actually received: reply text after it that is more than closing tags is sent as content, unless a
// tool call was sent. Which steps saw those bytes does not matter.
#pragma once
#include "chat.h"
#include "unicode.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// A token can add more than 64 bytes. Only matches ending after old_size
// are new. Inkling limits ordinary stops to the current text block.
inline bool trim_new_stop(std::string & text, size_t old_size, const std::vector<std::string> & stops,
                          std::string & hit, size_t text_start = 0) {
    size_t first = std::string::npos;
    for (const auto & word : stops) {
        if (word.empty()) continue;
        size_t from = old_size >= word.size() ? old_size - word.size() + 1 : 0;
        if (word.compare(0, 2, "<|") != 0 && from < text_start) from = text_start;
        if (from >= text.size()) continue;
        const size_t pos = text.find(word, from);
        if (pos < first) { first = pos; hit = word; }
    }
    if (first == std::string::npos) return false;
    text.resize(first);
    return true;
}

// One server-sent event with a name (Anthropic Messages, OpenAI Responses). data: one line of JSON.
inline std::string sse_event(const std::string & name, const std::string & data) { return "event: " + name + "\ndata: " + data + "\n\n"; }

// KeepAlive's ping for /v1/responses: an event, not a comment line. Codex counts events, not bytes, and gives up on a
// stream that has none for five minutes. It carries no sequence_number: it is sent from the ping's own thread, between
// any two events of the reply.
inline const std::string & resp_keepalive() { static const std::string s = sse_event("keepalive", "{\"type\":\"keepalive\"}"); return s; }

// A streamed reply says nothing while the prompt is read (minutes for a long chat) or waits behind another request, and
// clients give up on a silent connection. After `every` without a write, an SSE comment line is sent (clients ignore it).
// All writes of the stream go through write(), so the two threads never interleave. `ping` is what is written (an API
// with its own keep-alive event, as Anthropic's, passes that).
struct KeepAlive {
    std::function<bool(const char *, size_t)> out;
    std::mutex mu;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    bool done = false, ok = true;
    std::thread th;
    std::string ping;
    std::shared_ptr<std::atomic<bool>> dead;   // set when a write fails: the engine checks it at chunk/step boundaries
    std::function<bool()> probe;   // is the client still connected? asked once a second, also with pings off (`every` 0)

    KeepAlive(std::function<bool(const char *, size_t)> w, std::chrono::milliseconds every, std::string ping_text = ":\n\n",
              std::shared_ptr<std::atomic<bool>> dead_flag = nullptr, std::function<bool()> probe_fn = nullptr)
        : out(std::move(w)), ping(std::move(ping_text)), dead(std::move(dead_flag)), probe(std::move(probe_fn)) {
        if (every.count() <= 0 && !probe) return;
        th = std::thread([this, every] {
            using clk = std::chrono::steady_clock;
            std::unique_lock<std::mutex> lk(mu);
            auto next = clk::now() + std::chrono::seconds(1);   // the next look at the client
            while (!done && ok) {
                auto due = every.count() > 0 ? last + every : clk::time_point::max();
                if (probe) due = std::min(due, next);
                if (cv.wait_until(lk, due, [this] { return done; })) break;
                if (probe && clk::now() >= next) {
                    if (!probe()) { ok = false; if (dead) dead->store(true); break; }
                    next = clk::now() + std::chrono::seconds(1);
                }
                if (every.count() <= 0 || clk::now() < last + every) continue;   // no pings, or something was written meanwhile
                ok = out(ping.data(), ping.size());
                if (!ok && dead) dead->store(true);
                last = clk::now();
            }
        });
    }
    bool write(const std::string & s) {
        std::lock_guard<std::mutex> lk(mu);
        if (ok) {
            ok = out(s.data(), s.size());
            if (!ok && dead) dead->store(true);
        }
        last = std::chrono::steady_clock::now();
        return ok;
    }
    void stop() {   // call before the stream is closed
        { std::lock_guard<std::mutex> lk(mu); done = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
    ~KeepAlive() { stop(); }
};

// A template without a parser: all of the text is the content. Text that is not whole, valid UTF-8 still goes through the parser,
// which leaves out a cut character and puts U+FFFD for a broken one (a raw one would end the stream's JSON).
inline common_chat_msg content_only_parse(const std::string & text, bool partial, const common_chat_parser_params & pp) {
    for (size_t i = 0; i < text.size();) {
        if ((unsigned char) text[i] < 0x80) { ++i; continue; }
        const auto r = common_parse_utf8_codepoint(text, i);
        if (r.status != utf8_parse_result::SUCCESS) return common_chat_parse(common_chat_input(text), partial, pp);
        i += r.bytes_consumed;
    }
    common_chat_msg m;
    m.role = "assistant";
    m.content = pp.generation_prompt.text + text;
    return m;
}

struct StreamGuard {
    common_chat_msg prev;       // what the client has
    bool warned = false;
    std::string last_partial_text;
    common_chat_msg last_partial_msg;
    bool has_last_partial = false;
    // optional, from a parser that knows its own delimiters (Inkling): the offset just past the last block close it
    // consumed in the reply (npos: none). Used only when the final step's parse was taken; text up to there is read.
    std::function<size_t(const std::string &)> consumed_end;

    template <class Parse>      // parse(text, partial) -> common_chat_msg, may throw
    std::vector<common_chat_msg_diff> step(const std::string & text, bool final, Parse && parse) {
        if (!final && has_last_partial && text == last_partial_text) return {};
        std::vector<common_chat_msg_diff> d;
        common_chat_msg cur;
        bool ok = false;
        try { cur = parse(text, !final); ok = !goes_back(cur); } catch (const std::exception &) {}
        if (!final && ok) {
            last_partial_text = text;
            last_partial_msg = cur;
            has_last_partial = true;
        }
        if (final) {   // the lenient parser often still reads a call the strict one rejects or loses
            if (has_last_partial && text == last_partial_text) {
                if (!goes_back(last_partial_msg) && (!ok || richer(last_partial_msg, cur))) { cur = last_partial_msg; ok = true; }
            } else {
                try {
                    common_chat_msg alt = parse(text, true);
                    if (!goes_back(alt) && (!ok || richer(alt, cur))) { cur = alt; ok = true; }
                } catch (const std::exception &) {}
            }
        }
        if (ok) {
            try { d = common_chat_msg_diff::compute_diffs(prev, cur); prev = cur; }
            catch (const std::exception &) { ok = false; d.clear(); }
        }
        if (!ok && !warned) {   // once a request is enough for the log
            warned = true;
            fprintf(stderr, "g9-server: a partial parse failed or lost text or a tool call - step skipped, kept %zu call(s)\n", prev.tool_calls.size());
        }
        if (final) send_unused(text, d, ok);
        return d;
    }

    // A call whose arguments never became complete JSON: the model wrote it so that the parser lost it half way. The
    // client must not run it (some repair the JSON and run what is there: a silently cut-off file write).
    bool unfinished_call() const {
        for (const auto & c : prev.tool_calls) {
            if (c.arguments.empty()) continue;
            try { (void) common_json::parse(c.arguments); }
            catch (const std::exception &) { return true; }
        }
        return false;
    }

    static bool richer(const common_chat_msg & a, const common_chat_msg & b) {   // more calls, else more content
        if (a.tool_calls.size() != b.tool_calls.size()) return a.tool_calls.size() > b.tool_calls.size();
        return a.content.size() > b.content.size();
    }

    // where the text the client has ends in the reply: past the last tool call, else the content, else the reasoning
    size_t delivered_end(const std::string & text) const {
        if (!prev.tool_calls.empty()) {
            const size_t p = text.rfind("</tool_call>");
            return p == std::string::npos ? text.size() : p + 12;
        }
        const std::string & s = !prev.content.empty() ? prev.content : prev.reasoning_content;
        if (s.empty()) return 0;
        const size_t p = text.rfind(s);
        return p == std::string::npos ? text.size() : p + s.size();
    }

    // the length of a thinking tag at s[i] that is no part of the answer, else 0: </think>, Mistral's [/THINK], and its
    // [THINK] when the thinking is empty (NemoChonk writes the opening tag itself)
    static size_t think_tag(const std::string & s, size_t i) {
        if (s.compare(i, 8, "</think>") == 0 || s.compare(i, 8, "[/THINK]") == 0) return 8;
        if (s.compare(i, 7, "[THINK]") != 0) return 0;
        const size_t e = s.find_first_not_of(" \t\r\n", i + 7);
        if (e == std::string::npos) return s.size() - i;   // the reply stopped there
        return s.compare(e, 8, "[/THINK]") == 0 ? e + 8 - i : 0;
    }

    // is there anything besides white space, closing tags and a lone opening tag from `from` on?
    static bool has_text(const std::string & s, size_t from) {
        size_t i = from;
        while (i < s.size()) {
            if (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n') { ++i; continue; }
            if (const size_t n = think_tag(s, i)) { i += n; continue; }
            if (s.compare(i, 12, "</tool_call>") == 0) { i += 12; continue; }
            if (s.compare(i, std::string::npos, "[THINK]") == 0 || s.compare(i, std::string::npos, "<think>") == 0) return false;   // cut right after the tag
            return true;
        }
        return false;
    }

    // send the reply text the client never got: as content, unless a tool call was sent (raw markup would confuse it)
    void send_unused(const std::string & text, std::vector<common_chat_msg_diff> & d, bool parsed = false) {
        size_t from = delivered_end(text);
        if (parsed && consumed_end) {   // the parser read the reply up to its last block close: none of that is unused
            const size_t c = consumed_end(text);
            if (c != std::string::npos && c <= text.size() && from < c) from = c;
        }
        if (from >= text.size() || !has_text(text, from)) return;
        const size_t e = text.find_first_not_of(" \t\r\n", from);
        if (const size_t n = e == std::string::npos ? 0 : think_tag(text, e)) from = text.find_first_not_of(" \t\r\n", e + n);   // not part of the answer
        const std::string tail = text.substr(from);
        if (!prev.tool_calls.empty()) {
            fprintf(stderr, "g9-server: dropped %zu byte(s) after a sent tool call: [%s]\n", tail.size(), preview(tail).c_str());
            return;
        }
        common_chat_msg_diff t;
        t.content_delta = tail;
        fprintf(stderr, "g9-server: the parser did not read the end of the reply; sent %zu byte(s) as content: [%s]\n", tail.size(), preview(tail).c_str());
        d.push_back(t);
        prev.content += tail;
    }

    static std::string preview(const std::string & s) {   // one log line, at most 300 chars
        std::string o;
        for (char ch : s) {
            if (o.size() >= 300) { o += "..."; break; }
            if (ch == '\n') o += "\\n"; else if (ch == '\r') o += "\\r"; else if (ch == '\t') o += "\\t"; else o += ch;
        }
        return o;
    }

    static bool extends(const std::string & a, const std::string & b) { return b.size() >= a.size() && b.compare(0, a.size(), a) == 0; }

    bool goes_back(const common_chat_msg & cur) const {
        if (cur.tool_calls.size() < prev.tool_calls.size()) return true;
        if (!extends(prev.content, cur.content) || !extends(prev.reasoning_content, cur.reasoning_content)) return true;
        for (size_t i = 0; i < prev.tool_calls.size(); i++)
            if (!extends(prev.tool_calls[i].arguments, cur.tool_calls[i].arguments)) return true;
        return false;
    }
};

// The reply's text without its thinking, for a whole reply whose half-written call goes back as text: the client has the
// thinking in its own field already.
inline std::string text_after_thinking(const std::string & text, const common_chat_msg & msg) {
    if (msg.reasoning_content.empty()) return text;
    for (const char * t : {"[/THINK]", "</think>"}) {
        const size_t p = text.find(t);
        if (p == std::string::npos) continue;
        const size_t b = text.find_first_not_of(" \t\r\n", p + strlen(t));
        return b == std::string::npos ? "" : text.substr(b);
    }
    return text;
}

// A reply cut right after the tag that opens its thinking: the parser gives the tag as the answer.
inline common_chat_msg drop_lone_think_tag(common_chat_msg m) {
    if (m.tool_calls.empty() && (m.content == "[THINK]" || m.content == "<think>")) m.content.clear();
    return m;
}

// Fast path for content-only templates (pp.parser.empty()): avoids invoking the PEG parser when the text is valid,
// complete UTF-8. Broken or cut-off UTF-8 still goes through common_chat_parse so cut characters are held back on
// partial parses and invalid bytes are replaced with U+FFFD identically to the PEG parser.
inline bool utf8_valid(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        if (!(s[i] & 0x80)) { ++i; continue; }
        const auto r = common_parse_utf8_codepoint(s, i);
        if (r.status != utf8_parse_result::SUCCESS) return false;
        i += r.bytes_consumed;
    }
    return true;
}

inline common_chat_msg parse_content_or_chat(const std::string & text, bool partial,
                                             const common_chat_parser_params & pp) {
    if (pp.parser.empty() && !pp.debug && utf8_valid(pp.generation_prompt.text) && utf8_valid(text)) {
        common_chat_msg m;
        m.role = "assistant";
        m.content = pp.generation_prompt.empty() ? text : pp.generation_prompt.text + text;
        return drop_lone_think_tag(m);
    }
    return drop_lone_think_tag(common_chat_parse(common_chat_input(text), partial, pp));
}

// G9_CUT_CALL (default 1): a reply that reached max_tokens inside a tool call ends as "length" (OpenAI finish_reason,
// Anthropic stop_reason max_tokens, Ollama done_reason), and the half-written call is not given as a call: whole replies
// carry its text, streams end without the tool_calls / tool_use reason. 2.1.2 checked half-written calls only on a
// "stop" end, so a call cut by max_tokens went out as finish_reason "tool_calls" (stop_reason "tool_use") with its
// arguments cut mid-value, and a client could run it. 0: as 2.1.2.
inline bool cut_call_on() { static const bool on = !getenv("G9_CUT_CALL") || atoi(getenv("G9_CUT_CALL")) != 0; return on; }
inline bool cut_in_call(const StreamGuard & g, const std::string & finish) {
    if (finish != "length" || !cut_call_on() || !g.unfinished_call()) return false;
    fprintf(stderr, "g9-server: max_tokens reached inside a tool call: the reply ends as length, the cut call is not given as a call\n");
    return true;
}
