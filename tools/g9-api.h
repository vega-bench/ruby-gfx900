// The other APIs g9-server speaks, as conversions to and from its OpenAI chat request: Ollama (/api/chat,
// /api/generate), Anthropic Messages (/v1/messages) and OpenAI Responses (/v1/responses). A request is turned into an
// OpenAI chat body and goes down the same path as /v1/chat/completions (template, tools, grammar, thinking, images); the
// reply is written back in the caller's format. JSON only: no engine, so g9-api-test checks it on the CPU.
#pragma once
#include "chat.h"
#include <algorithm>
#include <mutex>
#include <nlohmann/json.hpp>
#include <cstdio>
#include <ctime>
#include <chrono>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

namespace g9api {

using json = nlohmann::ordered_json;
using bad_request = std::invalid_argument;   // the caller answers 400 in its API's error format

// fields sent as null are "not given" (clients that send every field)
inline void drop_nulls(json & b) {
    if (b.is_object()) for (auto it = b.begin(); it != b.end();) { if (it->is_null()) it = b.erase(it); else ++it; }
}

inline const json & need(const json & o, const char * k, const char * where) {
    if (!o.is_object() || !o.contains(k)) throw bad_request(std::string(where) + ": '" + k + "' is required");
    return o.at(k);
}

inline std::string str_of(const json & v, const char * what) {
    if (!v.is_string()) throw bad_request(std::string(what) + " must be a string");
    return v.get<std::string>();
}

// RFC 3339 UTC with microseconds, as Ollama writes created_at
inline std::string rfc3339_now() {
    const auto now = std::chrono::system_clock::now();
    const time_t t = std::chrono::system_clock::to_time_t(now);
    const long us = (long) (std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000000);
    struct tm g;
    gmtime_r(&t, &g);
    char b[64];
    snprintf(b, sizeof b, "%04d-%02d-%02dT%02d:%02d:%02d.%06ldZ", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday, g.tm_hour, g.tm_min, g.tm_sec, us);
    return b;
}

// requests that take a slot: a full server refuses these and no others (g9-server-guard.h)
inline bool generates(const std::string & method, const std::string & path) {
    if (method != "POST") return false;
    for (const char * p : {"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/responses/compact", "/v1/messages", "/api/chat", "/api/generate"})
        if (path == p) return true;
    auto ends = [&](const std::string & e) { return path.size() > e.size() && path.compare(path.size() - e.size(), e.size(), e) == 0; };
    return ends(":generateContent") || ends(":streamGenerateContent");
}
// chat options that change the reply and are not there: an error, where they were ignored before
inline void check_chat_options(const json & b) {
    if (!b.is_object()) return;
    if (b.contains("n") && !b.at("n").is_null() && !(b.at("n").is_number() && b.at("n") == 1))
        throw bad_request("n must be 1: send the request again for another reply");
    if (b.contains("logit_bias") && !b.at("logit_bias").is_null() && !b.at("logit_bias").empty())
        throw bad_request("logit_bias is not supported");
}

// ---------------------------------------------------------------- Ollama

// Ollama images are bare base64 strings
inline json ollama_parts(const std::string & text, const json & images) {
    json parts = json::array();
    if (!text.empty()) parts.push_back(json{{"type", "text"}, {"text", text}});
    for (auto & im : images) parts.push_back(json{{"type", "image_url"}, {"image_url", {{"url", "data:image/*;base64," + str_of(im, "images[]")}}}});
    return parts;
}

// Ollama options and top-level fields -> OpenAI sampler / format / thinking fields of `o`
inline void ollama_common(const json & b, json & o) {
    o["stream"] = b.contains("stream") ? b.at("stream").get<bool>() : true;   // Ollama streams unless told not to
    if (b.contains("options")) {
        const json & op = b.at("options");
        if (!op.is_object()) throw bad_request("options must be an object");
        for (const char * k : {"temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty", "presence_penalty",
                               "frequency_penalty", "repeat_last_n"})
            if (op.contains(k) && !op.at(k).is_null()) {
                if (!op.at(k).is_number()) throw bad_request(std::string("options.") + k + " must be a number");
                o[k] = op.at(k);
            }
        if (op.contains("num_predict") && op.at("num_predict").is_number_integer() && op.at("num_predict").get<int>() > 0)
            o["max_tokens"] = op.at("num_predict");   // -1 (no limit) and -2 (fill the context): the server's limit
        if (op.contains("stop") && !op.at("stop").is_null()) {
            const json & s = op.at("stop");
            if (s.is_string()) o["stop"] = json::array({s});
            else if (s.is_array()) { for (auto & x : s) str_of(x, "options.stop[]"); o["stop"] = s; }
            else throw bad_request("options.stop must be a string or a list of strings");
        }
    }
    if (b.contains("format")) {
        const json & f = b.at("format");
        if (f.is_string()) {
            const std::string s = f.get<std::string>();
            if (s == "json") o["response_format"] = json{{"type", "json_object"}};
            else if (!s.empty()) throw bad_request("format must be \"json\" or a JSON schema object");
        } else if (f.is_object()) o["response_format"] = json{{"type", "json_schema"}, {"json_schema", {{"name", "format"}, {"schema", f}}}};
        else throw bad_request("format must be \"json\" or a JSON schema object");
    }
    if (b.contains("think")) {
        const json & t = b.at("think");
        if (t.is_boolean()) o["enable_thinking"] = t.get<bool>();
        else if (t.is_string()) {   // "low" / "medium" / "high": thinking on (Inkling: its reasoning_effort)
            const std::string s = t.get<std::string>();
            if (s != "low" && s != "medium" && s != "high") throw bad_request("think must be true, false, \"low\", \"medium\" or \"high\"");
            o["enable_thinking"] = true;
            o["reasoning_effort"] = s;
        } else throw bad_request("think must be a boolean or a string");
    }
}

// POST /api/chat body -> OpenAI chat body
inline json ollama_chat_to_oai(json b) {
    if (!b.is_object()) throw bad_request("the request body must be a JSON object");
    drop_nulls(b);
    json o = json::object(), msgs = json::array();
    const json & in = need(b, "messages", "/api/chat");
    if (!in.is_array()) throw bad_request("messages must be a list");
    for (auto & m : in) {
        if (!m.is_object()) throw bad_request("each message must be an object");
        const std::string role = str_of(need(m, "role", "message"), "role");
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") throw bad_request("unknown role: " + role);
        const std::string text = m.contains("content") && !m.at("content").is_null() ? str_of(m.at("content"), "content") : "";
        json x = {{"role", role}};
        if (m.contains("images") && m.at("images").is_array() && !m.at("images").empty()) {
            if (role != "user") throw bad_request("images are only supported in user messages");
            x["content"] = ollama_parts(text, m.at("images"));
        } else x["content"] = text;
        if (role == "assistant") {
            if (m.contains("thinking") && m.at("thinking").is_string() && !m.at("thinking").get<std::string>().empty()) x["reasoning_content"] = m.at("thinking");
            if (m.contains("tool_calls") && m.at("tool_calls").is_array() && !m.at("tool_calls").empty()) {
                json tcs = json::array();
                int i = 0;
                for (auto & tc : m.at("tool_calls")) {
                    const json & fn = need(tc, "function", "tool_calls[]");
                    const json & args = fn.contains("arguments") ? fn.at("arguments") : json::object();
                    tcs.push_back(json{{"id", tc.contains("id") && tc.at("id").is_string() ? tc.at("id").get<std::string>() : "call_" + std::to_string(i)},
                                       {"type", "function"},
                                       {"function", {{"name", str_of(need(fn, "name", "function"), "function.name")},
                                                     {"arguments", args.is_string() ? args.get<std::string>() : args.dump()}}}});
                    ++i;
                }
                x["tool_calls"] = tcs;
            }
        }
        if (role == "tool") {
            if (m.contains("tool_name") && m.at("tool_name").is_string()) x["name"] = m.at("tool_name");
            if (m.contains("tool_call_id") && m.at("tool_call_id").is_string()) x["tool_call_id"] = m.at("tool_call_id");
        }
        msgs.push_back(x);
    }
    o["messages"] = msgs;
    if (b.contains("tools")) o["tools"] = b.at("tools");
    ollama_common(b, o);
    return o;
}

// POST /api/generate body -> OpenAI chat body (system + one user turn); raw / suffix / context are the caller's
inline json ollama_generate_to_oai(json b) {
    if (!b.is_object()) throw bad_request("the request body must be a JSON object");
    drop_nulls(b);
    if (b.contains("suffix") && b.at("suffix").is_string() && !b.at("suffix").get<std::string>().empty())
        throw bad_request("suffix (fill-in-the-middle) is not supported");
    json o = json::object(), msgs = json::array();
    if (b.contains("system")) msgs.push_back(json{{"role", "system"}, {"content", str_of(b.at("system"), "system")}});
    const std::string p = b.contains("prompt") ? str_of(b.at("prompt"), "prompt") : "";
    if (b.contains("images") && b.at("images").is_array() && !b.at("images").empty())
        msgs.push_back(json{{"role", "user"}, {"content", ollama_parts(p, b.at("images"))}});
    else msgs.push_back(json{{"role", "user"}, {"content", p}});
    o["messages"] = msgs;
    ollama_common(b, o);
    return o;
}

// OpenAI-shaped tool calls (arguments a JSON string) -> Ollama's (arguments an object); throws on arguments that are
// not a JSON object
inline json ollama_tool_calls(const json & oai) {
    json out = json::array();
    int i = 0;
    for (auto & tc : oai) {
        const json & fn = tc.at("function");
        const std::string a = fn.value("arguments", std::string("{}"));
        json args = a.empty() ? json::object() : json::parse(a);
        out.push_back(json{{"id", tc.value("id", std::string())}, {"function", {{"index", i++}, {"name", fn.at("name")}, {"arguments", args}}}});
    }
    return out;
}

inline std::string ollama_done_reason(const std::string & finish) { return finish == "length" ? "length" : "stop"; }

// ---------------------------------------------------------------- Anthropic Messages

// a string, or text blocks joined. In a tool_result (tool_result = true) the blocks Claude Code / T3 Code send there
// become text instead of a 400: a tool_reference (ToolSearch naming a deferred tool) as "Loaded tool: NAME", the same
// text llama.cpp's chat.cpp gives it; an image (no vision in tool messages) as a placeholder; any other block with a
// string "text" as that text.
// v as the chat templates' tojson writes it: dump() with a space after ',' and ':'
inline std::string spaced_json(const json & v) {
    if (!v.is_structured() || v.empty()) return v.dump();
    std::string s;
    for (auto it = v.begin(); it != v.end(); ++it) {
        if (!s.empty()) s += ", ";
        if (v.is_object()) s += json(it.key()).dump() + ": ";
        s += spaced_json(*it);
    }
    return v.is_object() ? "{" + s + "}" : "[" + s + "]";
}

// Tools sent with defer_loading (Claude Code's ToolSearch): as in Anthropic's API the model sees one where a
// tool_reference loads it, not in the system prompt's list. Listing it there changed the start of the prompt, so every
// ToolSearch made the server read the whole chat again (3 minutes at 166K tokens). take() gives the definition once, at
// the first reference: the text at any place then depends only on what stands before it.
struct Deferred {
    std::map<std::string, json> tools;
    std::set<std::string> shown;
    std::string take(const json & block) {
        const json & n = block.contains("tool_name") ? block.at("tool_name") : block.contains("name") ? block.at("name") : json();
        const std::string name = n.is_string() ? n.get<std::string>() : std::string();
        std::string s = "Loaded tool: " + name;
        const auto it = tools.find(name);
        if (it != tools.end() && shown.insert(name).second) s += "\n<tools>\n" + spaced_json(it->second) + "\n</tools>";
        return s;
    }
};

inline std::string anth_text_of(const json & content, const char * where, bool tool_result = false, Deferred * defer = nullptr) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) throw bad_request(std::string(where) + " must be a string or a list of content blocks");
    std::string s;
    auto add = [&](const std::string & x) { if (!s.empty()) s += "\n"; s += x; };
    for (auto & bl : content) {
        const std::string t = bl.is_object() ? bl.value("type", "") : "";
        if (t == "text") add(str_of(need(bl, "text", "text block"), "text"));
        else if (tool_result && t == "tool_reference") { Deferred none; add((defer ? *defer : none).take(bl)); }
        else if (tool_result && t == "image") add("[image omitted: images are not supported in tool results]");
        else if (tool_result && bl.is_object() && bl.contains("text") && bl.at("text").is_string()) add(bl.at("text").get<std::string>());
        else if (t == "image") throw bad_request(std::string("image blocks are not supported in ") + where);
        else throw bad_request(std::string("content block type '") + t + "' is not supported in " + where);
    }
    return s;
}

inline json anth_image(const json & bl) {
    const json & src = need(bl, "source", "image block");
    const std::string st = src.value("type", "");
    if (st != "base64") throw bad_request("image source type '" + st + "' is not supported: send the image as base64");
    return json{{"type", "image_url"}, {"image_url", {{"url", "data:" + src.value("media_type", std::string("image/*")) + ";base64," +
                                                                   str_of(need(src, "data", "image source"), "source.data")}}}};
}

// a tool type this server cannot run is left out of the prompt; the log says so once a type
inline void skipped_tool(const std::string & type) {
    static std::mutex mu;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.size() < 64 && seen.insert(type).second) fprintf(stderr, "g9-server: tools of type \"%s\" are skipped: only custom tools run here\n", type.substr(0, 64).c_str());
}

// POST /v1/messages (and count_tokens) body -> OpenAI chat body
inline json anthropic_to_oai(json b, bool need_max_tokens = true) {
    if (!b.is_object()) throw bad_request("the request body must be a JSON object");
    drop_nulls(b);
    json o = json::object(), msgs = json::array();
    if (need_max_tokens) {
        const json & mt = need(b, "max_tokens", "messages");
        if (!mt.is_number_integer() || mt.get<long long>() < 1) throw bad_request("max_tokens must be a positive integer");
        o["max_tokens"] = mt;
    }
    Deferred defer;
    if (b.contains("tools")) {
        const json & ts = b.at("tools");
        if (!ts.is_array()) throw bad_request("tools must be a list");
        json out = json::array();
        bool server_search = false;   // Anthropic's own tool search, not run here: nothing could load a tool, so all are listed
        for (auto & t : ts) if (t.is_object() && t.value("type", "").rfind("tool_search_tool", 0) == 0) server_search = true;
        for (auto & t : ts) {
            if (!t.is_object()) throw bad_request("each tool must be an object");
            const std::string ty = t.value("type", "custom");
            if (ty != "custom") { skipped_tool(ty); continue; }   // Anthropic's own tools (web_search_..., tool_search_...) run on their servers
            json fn = {{"name", str_of(need(t, "name", "tool"), "tool name")}};
            if (t.contains("description")) fn["description"] = t.at("description");
            fn["parameters"] = need(t, "input_schema", "tool");
            out.push_back(json{{"type", "function"}, {"function", fn}});
            if (!server_search && t.contains("defer_loading") && t.at("defer_loading") == true) {
                defer.tools[fn["name"]] = out.back();
                out.back()["g9_not_listed"] = true;   // see tools_not_listed
            }
        }
        if (!out.empty()) o["tools"] = out;
    }
    if (b.contains("system")) msgs.push_back(json{{"role", "system"}, {"content", anth_text_of(b.at("system"), "system")}});
    const json & in = need(b, "messages", "messages");
    if (!in.is_array()) throw bad_request("messages must be a list");
    for (auto & m : in) {
        if (!m.is_object()) throw bad_request("each message must be an object");
        const std::string role = str_of(need(m, "role", "message"), "role");
        if (role != "user" && role != "assistant" && role != "system" && role != "developer")
            throw bad_request("messages: role must be 'user', 'assistant', 'system' or 'developer', got '" + role + "'");
        const json & c = need(m, "content", "message");
        if (role == "system" || role == "developer") {
            msgs.push_back(json{{"role", "system"}, {"content", anth_text_of(c, "system")}});
            continue;
        }
        if (c.is_string()) { msgs.push_back(json{{"role", role}, {"content", c}}); continue; }
        if (!c.is_array()) throw bad_request("content must be a string or a list of content blocks");
        if (role == "user") {
            json parts = json::array();
            bool img = false;
            for (auto & bl : c) {
                const std::string t = bl.is_object() ? bl.value("type", "") : "";
                if (t == "tool_result") {   // each its own tool message, before the user's text (they answer the last turn)
                    std::string r = bl.contains("content") ? anth_text_of(bl.at("content"), "tool_result", true, &defer) : "";
                    if (bl.value("is_error", false)) r = "Error: " + r;
                    msgs.push_back(json{{"role", "tool"}, {"tool_call_id", str_of(need(bl, "tool_use_id", "tool_result"), "tool_use_id")}, {"content", r}});
                } else if (t == "text") parts.push_back(json{{"type", "text"}, {"text", str_of(need(bl, "text", "text block"), "text")}});
                else if (t == "image") { parts.push_back(anth_image(bl)); img = true; }
                else if (t == "tool_reference") parts.push_back(json{{"type", "text"}, {"text", defer.take(bl)}});
                else if (t == "server_tool_use" || t == "web_search_tool_result" || t == "tool_search_tool_result") continue;
                else throw bad_request("content block type '" + t + "' is not supported in user messages");
            }
            if (parts.empty()) continue;
            if (img) msgs.push_back(json{{"role", "user"}, {"content", parts}});
            else {
                std::string s;
                for (auto & p : parts) { if (!s.empty()) s += "\n"; s += p.at("text").get<std::string>(); }
                msgs.push_back(json{{"role", "user"}, {"content", s}});
            }
        } else {
            std::string text, think;
            json tcs = json::array();
            for (auto & bl : c) {
                const std::string t = bl.is_object() ? bl.value("type", "") : "";
                if (t == "text") text += str_of(need(bl, "text", "text block"), "text");
                else if (t == "thinking") think += bl.value("thinking", std::string());
                else if (t == "redacted_thinking" || t == "server_tool_use" || t == "web_search_tool_result" || t == "tool_search_tool_result") continue;
                else if (t == "tool_use")
                    tcs.push_back(json{{"id", str_of(need(bl, "id", "tool_use"), "id")}, {"type", "function"},
                                       {"function", {{"name", str_of(need(bl, "name", "tool_use"), "name")},
                                                     {"arguments", (bl.contains("input") ? bl.at("input") : json::object()).dump()}}}});
                else throw bad_request("content block type '" + t + "' is not supported in assistant messages");
            }
            json x = {{"role", "assistant"}, {"content", text}};
            if (!think.empty()) x["reasoning_content"] = think;
            if (!tcs.empty()) x["tool_calls"] = tcs;
            msgs.push_back(x);
        }
    }
    o["messages"] = msgs;
    o["parallel_tool_calls"] = true;
    if (b.contains("tool_choice")) {
        const json & tc = b.at("tool_choice");
        const std::string ty = tc.is_object() ? tc.value("type", "") : "";
        if (tc.is_object() && tc.value("disable_parallel_tool_use", false)) o["parallel_tool_calls"] = false;
        if (ty == "auto") o["tool_choice"] = "auto";
        else if (ty == "any") o["tool_choice"] = "required";
        else if (ty == "none") o["tool_choice"] = "none";
        else if (ty == "tool") {   // one named tool: offer only that one, and require a call
            const std::string name = str_of(need(tc, "name", "tool_choice"), "tool_choice.name");
            json keep = json::array();
            if (o.contains("tools")) for (auto & t : o["tools"]) if (t["function"]["name"] == name) keep.push_back(t);
            if (keep.empty()) throw bad_request("tool_choice names a tool that is not in tools: " + name);
            keep[0].erase("g9_not_listed");
            o["tools"] = keep;
            o["tool_choice"] = "required";
        } else throw bad_request("tool_choice.type must be auto, any, tool or none");
    }
    if (b.contains("stop_sequences")) {
        const json & s = b.at("stop_sequences");
        if (!s.is_array()) throw bad_request("stop_sequences must be a list of strings");
        for (auto & x : s) str_of(x, "stop_sequences[]");
        o["stop"] = s;
    }
    for (const char * k : {"temperature", "top_p", "top_k"})
        if (b.contains(k)) { if (!b.at(k).is_number()) throw bad_request(std::string(k) + " must be a number"); o[k] = b.at(k); }
    // not an Anthropic field: the same sampler seed as the other two APIs (null: none)
    if (b.contains("seed") && !b.at("seed").is_null()) {
        if (!b.at("seed").is_number()) throw bad_request("seed must be a number");
        o["seed"] = b.at("seed");
    }
    if (b.contains("stream")) o["stream"] = b.at("stream").get<bool>();
    // output_config.effort (Claude Code, llama-swap's -xhigh / -low / -off presets), else a top-level reasoning_effort:
    // passed on as reasoning_effort, which /v1/chat/completions maps to the template (off / none: thinking off).
    // An explicit thinking: {type: "disabled"} always keeps thinking off (drops effort to avoid a 400 conflict or
    // silently re-enabling thinking); otherwise effort decides thinking on its own (a preset beats enabled/adaptive).
    json effort;
    if (b.contains("output_config")) {
        const json & oc = b.at("output_config");
        if (!oc.is_object()) throw bad_request("output_config must be an object");
        if (oc.contains("effort")) effort = oc.at("effort");
    }
    if (effort.is_null() && b.contains("reasoning_effort")) effort = b.at("reasoning_effort");
    if (!effort.is_null() && !effort.is_string() && !effort.is_number())
        throw bad_request("output_config.effort must be a string");
    bool think_disabled = false;
    if (b.contains("thinking")) {
        const json & t = b.at("thinking");
        const std::string ty = t.is_object() ? t.value("type", "") : "";
        if (ty != "enabled" && ty != "adaptive" && ty != "disabled") throw bad_request("thinking.type must be enabled, adaptive or disabled");
        think_disabled = (ty == "disabled");
        if (ty == "enabled" && t.contains("budget_tokens")) {
            const auto & budget = t.at("budget_tokens");
            if (!budget.is_number_integer() || budget <= 0 || budget > (1 << 30))
                throw bad_request("thinking.budget_tokens must be a positive integer up to 1073741824");
            o["reasoning_budget_tokens"] = budget;
        }
        if (think_disabled) o["enable_thinking"] = false;
        else if (effort.is_null()) o["enable_thinking"] = true;
    }
    if (!effort.is_null() && !think_disabled) o["reasoning_effort"] = effort;
    return o;
}

// the tools of a converted body that the prompt's tool list leaves out (anthropic_to_oai, defer_loading)
inline std::set<std::string> tools_not_listed(const json & oai) {
    std::set<std::string> s;
    if (oai.contains("tools") && oai.at("tools").is_array())
        for (auto & t : oai.at("tools")) if (t.is_object() && t.contains("g9_not_listed")) s.insert(t.at("function").at("name").get<std::string>());
    return s;
}

// common_chat_templates_apply, the tools of not_listed left out of the prompt: the parser and the grammar still know them
inline common_chat_params apply_tools(const common_chat_templates * tm, common_chat_templates_inputs in, const std::set<std::string> & not_listed) {
    common_chat_params cp = common_chat_templates_apply(tm, in);
    if (not_listed.empty()) return cp;
    in.tools.erase(std::remove_if(in.tools.begin(), in.tools.end(), [&](const common_chat_tool & t) { return not_listed.count(t.name) > 0; }), in.tools.end());
    cp.prompt = common_chat_templates_apply(tm, in).prompt;
    return cp;
}

inline json anth_error(const std::string & type, const std::string & msg) {
    return json{{"type", "error"}, {"error", {{"type", type}, {"message", msg}}}};
}

// /v1/messages: a prompt that leaves no room for its reply (the engines keep 8 tokens): Anthropic's own wording, else empty. Claude Code
// compacts the chat and goes on when it reads this in a 400; any other error it only retries, then gives up. It cuts the chat
// to just under the maximum told here and asks for the summary (5-10K tokens with its thinking) in what is left, so the
// maximum keeps room for max_tokens, up to 20000 (what Claude Code itself sets aside) and a quarter of the context.
inline std::string anth_prompt_too_long(int n_prompt, int n_ctx, int max_tokens) {
    const int mx = n_ctx - 8 - std::min({max_tokens, 20000, n_ctx / 4});
    return n_prompt > mx ? "prompt is too long: " + std::to_string(n_prompt) + " tokens > " + std::to_string(mx) + " maximum" : "";
}

// stop_reason from the reply: a tool call, the token limit, a stop sequence of the request, else the end of the turn
inline std::string anth_stop_reason(bool tool, const std::string & finish, const std::string & stop_word) {
    if (tool) return "tool_use";
    if (finish == "length") return "max_tokens";
    if (!stop_word.empty()) return "stop_sequence";
    return "end_turn";
}

// the content blocks of a finished reply (OpenAI message JSON: reasoning_content, content, tool_calls)
inline json anth_content(const json & mj) {
    json c = json::array();
    if (mj.contains("reasoning_content") && mj["reasoning_content"].is_string() && !mj["reasoning_content"].get<std::string>().empty())
        c.push_back(json{{"type", "thinking"}, {"thinking", mj["reasoning_content"]}, {"signature", ""}});
    if (mj.contains("content") && mj["content"].is_string() && !mj["content"].get<std::string>().empty())
        c.push_back(json{{"type", "text"}, {"text", mj["content"]}});
    if (mj.contains("tool_calls"))
        for (auto & tc : mj["tool_calls"]) {
            const std::string a = tc["function"].value("arguments", std::string("{}"));
            c.push_back(json{{"type", "tool_use"}, {"id", tc.value("id", std::string())}, {"name", tc["function"]["name"]},
                             {"input", a.empty() ? json::object() : json::parse(a)}});
        }
    return c;
}

// Streamed reply -> Anthropic content_block_start / _delta / _stop events. send(event, data) returns false when the
// client is gone.
struct AnthBlocks {
    std::function<bool(const char *, const json &)> send;
    std::function<std::string()> new_id;   // a tool_use id
    int idx = -1;
    std::string cur;                       // the open block's type, "" none
    size_t tool = std::string::npos;       // the open tool_use block's call index
    bool any_tool = false;

    bool close() {
        if (cur.empty()) return true;
        cur.clear();
        return send("content_block_stop", json{{"type", "content_block_stop"}, {"index", idx}});
    }
    bool open(const json & block) {
        if (!close()) return false;
        cur = block.at("type").get<std::string>();
        return send("content_block_start", json{{"type", "content_block_start"}, {"index", ++idx}, {"content_block", block}});
    }
    bool delta(const json & d) { return send("content_block_delta", json{{"type", "content_block_delta"}, {"index", idx}, {"delta", d}}); }

    bool feed(const common_chat_msg_diff & d) {
        if (!d.reasoning_content_delta.empty()) {
            if (cur != "thinking" && !open(json{{"type", "thinking"}, {"thinking", ""}, {"signature", ""}})) return false;
            if (!delta(json{{"type", "thinking_delta"}, {"thinking", d.reasoning_content_delta}})) return false;
        }
        if (!d.content_delta.empty()) {
            if (cur != "text" && !open(json{{"type", "text"}, {"text", ""}})) return false;
            if (!delta(json{{"type", "text_delta"}, {"text", d.content_delta}})) return false;
        }
        if (d.tool_call_index != std::string::npos) {
            if (cur != "tool_use" || tool != d.tool_call_index) {
                any_tool = true;
                tool = d.tool_call_index;
                if (!open(json{{"type", "tool_use"}, {"id", d.tool_call_delta.id.empty() ? new_id() : d.tool_call_delta.id},
                               {"name", d.tool_call_delta.name}, {"input", json::object()}})) return false;
            }
            if (!d.tool_call_delta.arguments.empty() && !delta(json{{"type", "input_json_delta"}, {"partial_json", d.tool_call_delta.arguments}})) return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------- OpenAI Responses

inline std::string resp_str(const json & o, const char * k) {   // an optional string field, "" when it is not there
    return o.is_object() && o.contains(k) && o.at(k).is_string() ? o.at(k).get<std::string>() : std::string();
}

// a namespace's tool as the one function name the model sees: namespace + name, with "__" between them unless one
// brings an underscore there ("mcp__files" + "read" -> "mcp__files__read")
inline std::string resp_tool_name(const std::string & ns, const std::string & name) {
    return ns + (ns.empty() || ns.back() == '_' || name.empty() || name[0] == '_' ? "" : "__") + name;
}

// a string, or the text of content parts joined (input_text, output_text, reasoning_text, summary_text, a refusal). In
// a tool output (tool_output = true) an image becomes a placeholder, as in the Anthropic path (no vision in tool messages).
inline std::string resp_text_of(const json & content, const char * where, bool tool_output = false) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) throw bad_request(std::string(where) + " must be a string or a list of content parts");
    std::string s;
    auto add = [&](const std::string & x) { if (!s.empty()) s += "\n"; s += x; };
    for (auto & pt : content) {
        const std::string t = resp_str(pt, "type");
        if (pt.is_object() && pt.contains("text") && pt.at("text").is_string()) add(pt.at("text").get<std::string>());
        else if (t == "refusal") add(resp_str(pt, "refusal"));
        else if (tool_output && t == "input_image") add("[image omitted: images are not supported in tool results]");
        else throw bad_request("content part type '" + t + "' is not supported in " + where);
    }
    return s;
}

// a user message's content -> OpenAI chat content: a string, or text / image_url parts when it holds an image
inline json resp_user_content(const json & c) {
    json parts = json::array();
    bool img = false;
    if (c.is_array()) for (auto & pt : c) {
        if (resp_str(pt, "type") != "input_image") { parts.push_back(json{{"type", "text"}, {"text", resp_text_of(json::array({pt}), "a user message")}}); continue; }
        if (resp_str(pt, "image_url").empty()) throw bad_request("input_image needs image_url (a base64 data: URL); file_id is not supported");
        parts.push_back(json{{"type", "image_url"}, {"image_url", {{"url", pt.at("image_url")}}}});
        img = true;
    }
    if (img) return parts;
    return resp_text_of(c, "a user message");
}

// an item OpenAI's servers wrote when they ran one of their own tools (a chat begun there and carried on here): nothing
// answers it in the conversation, so it is left out, as Anthropic's server_tool_use blocks are
inline bool resp_hosted_item(const std::string & type) {
    for (const char * t : {"web_search_call", "file_search_call", "code_interpreter_call", "image_generation_call", "mcp_call", "mcp_list_tools"})
        if (type == t) return true;
    return false;
}

// no max_output_tokens: the context is the limit (Codex has no setting for one), not the chat default of 8192
constexpr int RESP_NO_LIMIT = 1 << 30;

// POST /v1/responses (and input_tokens) body -> OpenAI chat body. The server keeps no responses: the conversation comes
// whole in `input`. Adjacent reasoning, assistant message and function_call items are one assistant turn, as the model
// wrote it, so the template renders the prompt the reply was written after and the server reuses that prefix.
// `names` (optional) gets the tools that are not plain functions, by the name the model sees: {"custom": true} for a
// custom (freeform) tool, offered as a function with one string argument `input`, and {"namespace", "name"} for a
// tool of a namespace, offered under resp_tool_name's name.
inline json responses_to_oai(json b, json * names = nullptr) {
    if (!b.is_object()) throw bad_request("the request body must be a JSON object");
    drop_nulls(b);
    for (const char * k : {"previous_response_id", "conversation", "prompt"})
        if (b.contains(k)) throw bad_request(std::string(k) + " is not supported: this server stores nothing between requests, send the whole conversation in input");
    if (b.contains("background") && b.at("background") == true) throw bad_request("background is not supported");
    json o = json::object(), msgs = json::array(), kinds = json::object();
    std::string sys = b.contains("instructions") ? str_of(b.at("instructions"), "instructions") : "";
    auto turn = [&]() -> json & {   // the open assistant turn
        if (msgs.empty() || msgs.back()["role"] != "assistant") msgs.push_back(json{{"role", "assistant"}, {"content", ""}});
        return msgs.back();
    };
    auto call = [&](const json & it, const std::string & args) {
        turn()["tool_calls"].push_back(json{{"id", str_of(need(it, "call_id", "function_call"), "call_id")}, {"type", "function"},
                                            {"function", {{"name", resp_tool_name(resp_str(it, "namespace"), str_of(need(it, "name", "function_call"), "name"))},
                                                          {"arguments", args.empty() ? "{}" : args}}}});
    };
    const json & in = need(b, "input", "responses");
    if (in.is_string()) msgs.push_back(json{{"role", "user"}, {"content", in}});
    else if (!in.is_array()) throw bad_request("input must be a string or a list of items");
    else for (auto & it : in) {
        if (!it.is_object()) throw bad_request("each input item must be an object");
        std::string type = resp_str(it, "type");
        if (type.empty() && it.contains("role")) type = "message";   // {"role", "content"} without a type
        if (type == "message") {
            const std::string role = str_of(need(it, "role", "message"), "role");
            const json & c = need(it, "content", "message");
            if (role == "assistant") { json & m = turn(); m["content"] = m["content"].get<std::string>() + resp_text_of(c, "an assistant message"); }
            else if (role == "user") msgs.push_back(json{{"role", "user"}, {"content", resp_user_content(c)}});
            else if (role == "system" || role == "developer") {
                // one system message, at the start (a template takes no other): those before the first turn join the
                // instructions, a later one is a user turn where it stands, so the prompt before it stays as it was
                const std::string t = resp_text_of(c, "a system message");
                if (msgs.empty()) sys += (sys.empty() ? "" : "\n\n") + t;
                else msgs.push_back(json{{"role", "user"}, {"content", t}});
            } else throw bad_request("input: role must be 'user', 'assistant', 'system' or 'developer', got '" + role + "'");
        } else if (type == "reasoning") {   // ours carry the text in content; a summary is read when there is no content
            const char * k = it.contains("content") && it.at("content").is_array() && !it.at("content").empty() ? "content" : "summary";
            const std::string r = it.contains(k) && !it.at(k).is_null() ? resp_text_of(it.at(k), "a reasoning item") : "";
            if (!r.empty()) { json & m = turn(); m["reasoning_content"] = m.value("reasoning_content", std::string()) + r; }
        } else if (type == "function_call") {
            const json & a = it.contains("arguments") ? it.at("arguments") : json();
            call(it, a.is_string() ? a.get<std::string>() : a.is_null() ? "" : a.dump());
        } else if (type == "custom_tool_call") call(it, json{{"input", str_of(need(it, "input", "custom_tool_call"), "input")}}.dump());
        else if (type == "function_call_output" || type == "custom_tool_call_output")
            msgs.push_back(json{{"role", "tool"}, {"tool_call_id", str_of(need(it, "call_id", type.c_str()), "call_id")},
                                {"content", resp_text_of(need(it, "output", type.c_str()), "a tool output", true)}});
        else if (resp_hosted_item(type)) continue;
        else throw bad_request("input item type '" + type + "' is not supported" + (type == "item_reference" ? ": this server stores nothing between requests, send the item itself" : ""));
    }
    if (!sys.empty()) msgs.insert(msgs.begin(), json{{"role", "system"}, {"content", sys}});
    if (msgs.empty()) throw bad_request("input is empty: send at least one message");
    o["messages"] = msgs;
    if (b.contains("tools")) {
        const json & ts = b.at("tools");
        if (!ts.is_array()) throw bad_request("tools must be a list");
        json out = json::array();
        std::function<void(const json &, const std::string &)> add = [&](const json & t, const std::string & ns) {
            if (!t.is_object()) throw bad_request("each tool must be an object");
            const std::string ty = resp_str(t, "type");
            if (ty == "namespace" && ns.empty()) {
                const std::string n = str_of(need(t, "name", "namespace"), "namespace name");
                if (n.empty() || !t.contains("tools") || !t.at("tools").is_array()) throw bad_request("a namespace needs a name and a list of tools");
                for (auto & x : t.at("tools")) add(x, n);
                return;
            }
            if (ty != "function" && ty != "custom") { skipped_tool(ty); return; }   // OpenAI's own tools (web_search, tool_search, ...) run on their servers
            const std::string own = str_of(need(t, "name", "tool"), "tool name"), name = resp_tool_name(ns, own);
            json fn = {{"name", name}};
            std::string d = resp_str(t, "description");
            if (ty == "custom") {   // freeform input: one string argument; its grammar is not enforced, the model is told it
                const json f = t.contains("format") ? t.at("format") : json();
                if (resp_str(f, "type") == "grammar") d += "\n\nThe input must follow this " + resp_str(f, "syntax") + " grammar:\n" + resp_str(f, "definition");
                fn["parameters"] = json{{"type", "object"}, {"properties", {{"input", {{"type", "string"}}}}}, {"required", json::array({"input"})}};
                kinds[name]["custom"] = true;
            } else fn["parameters"] = t.contains("parameters") && t.at("parameters").is_object() ? t.at("parameters") : json{{"type", "object"}, {"properties", json::object()}};
            if (!d.empty()) fn["description"] = d;
            if (!ns.empty()) { kinds[name]["namespace"] = ns; kinds[name]["name"] = own; }
            out.push_back(json{{"type", "function"}, {"function", fn}});
        };
        for (auto & t : ts) add(t, "");
        if (!out.empty()) o["tools"] = out;
    }
    if (b.contains("tool_choice")) {
        const json & tc = b.at("tool_choice");
        const std::string ty = tc.is_string() ? tc.get<std::string>() : resp_str(tc, "type");
        if (tc.is_string() && (ty == "auto" || ty == "none" || ty == "required")) o["tool_choice"] = ty;
        else if (tc.is_object() && (ty == "function" || ty == "custom"))   // one named tool: /v1/chat/completions offers only that one, and requires a call
            o["tool_choice"] = json{{"type", "function"}, {"function", {{"name", resp_tool_name(resp_str(tc, "namespace"), str_of(need(tc, "name", "tool_choice"), "tool_choice.name"))}}}};
        else throw bad_request("tool_choice '" + ty + "' is not supported: it must be auto, none, required, or name a function or custom tool (tools of other types are skipped)");
    }
    if (b.contains("parallel_tool_calls")) o["parallel_tool_calls"] = b.at("parallel_tool_calls").get<bool>();
    if (b.contains("max_output_tokens")) {
        const json & mt = b.at("max_output_tokens");
        const long long cap = RESP_NO_LIMIT;   // more is no limit either, and would not fit the int it ends up in
        const long long n = mt.is_number_unsigned() ? (mt.get<unsigned long long>() > (unsigned long long) cap ? cap : mt.get<long long>()) : mt.is_number_integer() ? mt.get<long long>() : 0;
        if (n < 1) throw bad_request("max_output_tokens must be a positive integer");
        o["max_tokens"] = n > cap ? cap : n;
    } else o["max_tokens"] = RESP_NO_LIMIT;
    for (const char * k : {"temperature", "top_p"})
        if (b.contains(k)) { if (!b.at(k).is_number()) throw bad_request(std::string(k) + " must be a number"); o[k] = b.at(k); }
    if (b.contains("reasoning")) {   // reasoning.effort: /v1/chat/completions maps it to the template (none: thinking off)
        const json & r = b.at("reasoning");
        if (!r.is_object()) throw bad_request("reasoning must be an object");
        if (r.contains("effort") && !r.at("effort").is_null()) o["reasoning_effort"] = r.at("effort");
    }
    if (b.contains("text")) {
        const json & tx = b.at("text");
        if (!tx.is_object()) throw bad_request("text must be an object");
        const json f = tx.contains("format") ? tx.at("format") : json();
        const std::string ty = resp_str(f, "type");
        if (ty == "json_schema") o["response_format"] = json{{"type", "json_schema"}, {"json_schema", {{"name", resp_str(f, "name")}, {"schema", need(f, "schema", "text.format")}}}};
        else if (ty == "json_object") o["response_format"] = json{{"type", "json_object"}};
        else if (!f.is_null() && ty != "text") throw bad_request("text.format.type must be text, json_object or json_schema");
    }
    if (b.contains("stream")) o["stream"] = b.at("stream").get<bool>();
    if (names) *names = kinds;
    return o;
}

// the response object before its reply: what the request asked for, as OpenAI's SDKs read it back. `store` is false
// whatever was sent: nothing is kept.
inline json resp_object(const json & b, const std::string & id, const std::string & model) {
    auto get = [&](const char * k, const json & def) { return b.is_object() && b.contains(k) && !b.at(k).is_null() ? b.at(k) : def; };
    return json{{"id", id}, {"object", "response"}, {"created_at", (int64_t) time(nullptr)}, {"status", "in_progress"}, {"background", false},
                {"error", nullptr}, {"incomplete_details", nullptr}, {"instructions", get("instructions", nullptr)},
                {"max_output_tokens", get("max_output_tokens", nullptr)}, {"model", model}, {"output", json::array()},
                {"parallel_tool_calls", get("parallel_tool_calls", true)}, {"previous_response_id", nullptr},
                {"reasoning", get("reasoning", json{{"effort", nullptr}, {"summary", nullptr}})}, {"store", false},
                {"temperature", get("temperature", nullptr)}, {"text", get("text", json{{"format", {{"type", "text"}}}})},
                {"tool_choice", get("tool_choice", "auto")}, {"tools", get("tools", json::array())}, {"top_p", get("top_p", nullptr)},
                {"truncation", "disabled"}, {"usage", nullptr}, {"metadata", get("metadata", json::object())}};
}

// input is the whole prompt, reused the prefix of it taken from the last request
inline json resp_usage(int n_prompt, int n_reused, int n_gen) {
    return json{{"input_tokens", n_prompt}, {"input_tokens_details", {{"cached_tokens", n_reused}}}, {"output_tokens", n_gen}, {"total_tokens", n_prompt + n_gen}};
}

// the response object at its end. status: completed, incomplete (cut by the token limit) or failed (`error` says why)
inline json resp_done(json r, const json & output, const std::string & status, const json & usage, const std::string & error = "") {
    r["status"] = status;
    r["output"] = output;
    r["usage"] = usage;
    if (status == "completed") r["completed_at"] = (int64_t) time(nullptr);
    else if (status == "incomplete") r["incomplete_details"] = json{{"reason", "max_output_tokens"}};
    else r["error"] = json{{"code", "server_error"}, {"message", error}};
    return r;
}

// Streamed reply -> Responses output items and their events: response.output_item.added, the deltas, the done events.
// send(event, data) returns false when the client is gone. `output` is the response's output so far. A whole reply
// goes through whole() with no send, so a reply has the same items streamed or not.
struct RespItems {
    std::function<bool(const char *, const json &)> send;
    std::function<std::string(const char *)> new_id;   // an id with this prefix
    json names = json::object();           // from responses_to_oai: the custom and namespace tools
    json output = json::array();
    int seq = 0;                           // the next event's sequence_number
    std::string cur;                       // the open item's type, "" none
    std::string text;                      // the open item's text, or its call's arguments, so far
    size_t tool = std::string::npos;       // the open call's index
    bool any_tool = false;

    bool emit(const char * type, const json & d) {
        json e = {{"type", type}, {"sequence_number", seq++}};
        for (auto it = d.begin(); it != d.end(); ++it) e[it.key()] = it.value();
        return !send || send(type, e);
    }
    bool is_call() const { return cur == "function_call" || cur == "custom_tool_call"; }
    json at() const {   // where an event of the open item belongs
        json d = {{"item_id", output.back().at("id")}, {"output_index", output.size() - 1}};
        if (!is_call()) d["content_index"] = 0;
        return d;
    }
    json part() const {
        if (cur == "reasoning") return json{{"type", "reasoning_text"}, {"text", text}};
        return json{{"type", "output_text"}, {"text", text}, {"annotations", json::array()}};
    }
    bool open(json item) {
        if (!close()) return false;
        cur = item.at("type").get<std::string>();
        item["status"] = "in_progress";
        output.push_back(item);
        if (!emit("response.output_item.added", json{{"output_index", output.size() - 1}, {"item", item}})) return false;
        if (is_call()) return true;
        json d = at();
        d["part"] = part();
        return emit("response.content_part.added", d);
    }
    bool delta(const char * event, const std::string & s) {
        text += s;
        json d = at();
        d["delta"] = s;
        if (cur == "message") d["logprobs"] = json::array();
        return emit(event, d);
    }
    // the open item ends. ok = false (the reply was cut, or failed, inside it): its status is "incomplete". A call that
    // is not ok, or whose arguments are not whole JSON, gets no done events: a client that runs each call as it is
    // done (Codex) must never see a half-written one.
    bool close(bool ok = true) {
        if (cur.empty()) return true;
        json & item = output.back();
        json d = at();
        item["status"] = ok ? "completed" : "incomplete";
        if (!is_call()) {
            const json p = part();
            item["content"] = json::array({p});
            d["text"] = text;
            if (cur == "message") d["logprobs"] = json::array();
            if (!emit(cur == "message" ? "response.output_text.done" : "response.reasoning_text.done", d)) return false;
            d.erase("text"); d.erase("logprobs");
            d["part"] = p;
            if (!emit("response.content_part.done", d)) return false;
        } else {
            const bool custom = cur == "custom_tool_call";
            if (text.empty()) text = "{}";
            const json args = json::parse(text, nullptr, false);
            if (!ok || args.is_discarded()) { item["status"] = "incomplete"; item[custom ? "input" : "arguments"] = text; cur.clear(); text.clear(); return true; }
            if (custom) {   // the function's one argument is the tool's input; it goes out whole
                item["input"] = args.is_object() && args.contains("input") && args.at("input").is_string() ? args.at("input").get<std::string>() : text;
                d["delta"] = item["input"];
                if (!emit("response.custom_tool_call_input.delta", d)) return false;
                d.erase("delta");
                d["input"] = item["input"];
                if (!emit("response.custom_tool_call_input.done", d)) return false;
            } else {
                item["arguments"] = text;
                d["name"] = item["name"];
                d["arguments"] = text;
                if (!emit("response.function_call_arguments.done", d)) return false;
            }
        }
        cur.clear(); text.clear();
        return emit("response.output_item.done", json{{"output_index", output.size() - 1}, {"item", item}});
    }

    bool feed(const common_chat_msg_diff & d) {
        if (!d.reasoning_content_delta.empty()) {
            if (cur != "reasoning" && !open(json{{"type", "reasoning"}, {"id", new_id("rs_")}, {"summary", json::array()}, {"content", json::array()}})) return false;
            if (!delta("response.reasoning_text.delta", d.reasoning_content_delta)) return false;
        }
        if (!d.content_delta.empty()) {
            if (cur != "message" && !open(json{{"type", "message"}, {"id", new_id("msg_")}, {"role", "assistant"}, {"content", json::array()}})) return false;
            if (!delta("response.output_text.delta", d.content_delta)) return false;
        }
        if (d.tool_call_index != std::string::npos) {
            if (!is_call() || tool != d.tool_call_index) {
                any_tool = true;
                tool = d.tool_call_index;
                const json k = names.value(d.tool_call_delta.name, json::object());
                const bool custom = k.value("custom", false);
                json item = {{"type", custom ? "custom_tool_call" : "function_call"}, {"id", new_id(custom ? "ctc_" : "fc_")},
                             {"call_id", d.tool_call_delta.id.empty() ? new_id("call_") : d.tool_call_delta.id},
                             {"name", k.value("name", d.tool_call_delta.name)}, {custom ? "input" : "arguments", ""}};
                if (k.contains("namespace")) item["namespace"] = k.at("namespace");
                if (!open(item)) return false;
            }
            if (cur == "custom_tool_call") text += d.tool_call_delta.arguments;
            else if (!d.tool_call_delta.arguments.empty() && !delta("response.function_call_arguments.delta", d.tool_call_delta.arguments)) return false;
        }
        return true;
    }
    // ---- a whole stream: start(), feed() for each diff, then end() or fail(). base: resp_object
    bool start(const json & base) { return emit("response.created", json{{"response", base}}) && emit("response.in_progress", json{{"response", base}}); }
    // the reply ended inside something: the token limit, and no whole call to act on. A call with no arguments yet counts
    // as cut too (it may just not have got to them), which StreamGuard::unfinished_call does not say.
    bool cut(const std::string & finish, bool broken_call) const {
        return finish == "length" && (!any_tool || broken_call || (is_call() && text.empty()));
    }
    // finish: the engine's reason; broken_call: a call's arguments never became whole JSON (StreamGuard::unfinished_call)
    bool end(const json & base, const std::string & finish, bool broken_call, const json & usage) {
        const bool c = cut(finish, broken_call);
        if (broken_call && !c) return fail(base, "server error: the model wrote a tool call that cannot be read to its end; do not run it, retry the request");
        if (!close(!c)) return false;
        return emit(c ? "response.incomplete" : "response.completed", json{{"response", resp_done(base, output, c ? "incomplete" : "completed", usage)}});
    }
    bool fail(const json & base, const std::string & msg) {   // the open item ends as incomplete (a call: never done)
        return close(false) && emit("response.failed", json{{"response", resp_done(base, output, "failed", nullptr, msg)}});
    }

    // a finished reply (OpenAI message JSON: reasoning_content, content, tool_calls) as the same items
    void whole(const json & mj) {
        common_chat_msg_diff d;
        d.reasoning_content_delta = resp_str(mj, "reasoning_content");
        d.content_delta = resp_str(mj, "content");
        feed(d);
        if (!mj.contains("tool_calls")) return;
        size_t i = 0;
        for (auto & tc : mj.at("tool_calls")) {
            d = {};
            d.tool_call_index = i++;
            d.tool_call_delta.id = resp_str(tc, "id");
            d.tool_call_delta.name = resp_str(tc.at("function"), "name");
            d.tool_call_delta.arguments = resp_str(tc.at("function"), "arguments");
            feed(d);
        }
    }
};

// the response object of a reply that was not streamed. names: from responses_to_oai; mj: the OpenAI message JSON (a call cut
// or unreadable is text in it already: run_whole)
inline json resp_whole(const json & base, const json & names, std::function<std::string(const char *)> new_id, const json & mj,
                       const std::string & finish, const json & usage) {
    RespItems it;
    it.new_id = std::move(new_id);
    it.names = names;
    it.whole(mj);
    const bool c = it.cut(finish, false);
    it.close(!c);
    return resp_done(base, it.output, c ? "incomplete" : "completed", usage);
}

// ---------------------------------------------------------------- OpenAI extras

// response_format -> the JSON schema the reply must match (null: none). json_object: any object.
inline json response_schema(const json & rf) {
    if (rf.is_null()) return json();
    if (!rf.is_object()) throw bad_request("response_format must be an object");
    const std::string t = rf.value("type", "");
    if (t == "text" || t.empty()) return json();
    if (t == "json_object") return json{{"type", "object"}};
    if (t == "json_schema") {
        const json & js = need(rf, "json_schema", "response_format");
        if (!js.is_object()) throw bad_request("response_format.json_schema must be an object");
        if (!js.contains("schema")) return json{{"type", "object"}};
        if (!js.at("schema").is_object()) throw bad_request("response_format.json_schema.schema must be an object");
        return js.at("schema");
    }
    throw bad_request("response_format.type must be text, json_object or json_schema");
}

// tool_choice required: the template's tool-call grammar (tool_choice auto, as llama.cpp's PEG generator writes it)
// with its calls made mandatory: "tool-call-root ::= tool-call?" -> "tool-call", "... tool-call*" -> "tool-call+".
// Mistral's grammar (llama.cpp's ministral3 parser: NemoChonk) has no tool-call-root; its tool-call rule holds the repeat:
// 'tool-call ::= ("[TOOL_CALLS]" (tool-0 | tool-1))*' -> '(...)+', '(...)?' (one call a turn) -> '(...)'.
// Empty when the grammar has no such rule.
inline std::string grammar_calls_required(const std::string & g) {
    auto rule = [&](const std::string & k) { return g.compare(0, k.size(), k) == 0 ? 0 : g.find("\n" + k); };
    size_t a = rule("tool-call-root ::= ");
    if (a == std::string::npos) a = rule("tool-call ::= (\"[TOOL_CALLS]\" ");
    if (a == std::string::npos) return "";
    if (a) ++a;
    size_t e = g.find('\n', a);
    if (e == std::string::npos) e = g.size();
    std::string line = g.substr(a, e - a);
    while (!line.empty() && (line.back() == ' ' || line.back() == '\r')) line.pop_back();
    if (line.empty()) return "";
    if (line.back() == '?') line.pop_back();
    else if (line.back() == '*') line.back() = '+';
    else return "";
    return g.substr(0, a) + line + g.substr(e);
}

// every rule of a GBNF grammar renamed to pre + name; quoted text, character classes, comments and {m,n} stay as they are
inline std::string grammar_prefix(const std::string & g, const std::string & pre) {
    std::string o;
    auto word = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_'; };
    for (size_t i = 0; i < g.size();) {
        const char c = g[i];
        if (c == '"' || c == '[' || c == '{' || c == '#') {
            const char end = c == '[' ? ']' : c == '{' ? '}' : c == '#' ? '\n' : '"';
            size_t j = i + 1;
            while (j < g.size() && g[j] != end) j += (c == '"' || c == '[') && g[j] == '\\' ? 2 : 1;
            j = std::min(j + 1, g.size());
            o.append(g, i, j - i); i = j;
        } else if (word(c)) {
            size_t j = i;
            while (j < g.size() && word(g[j])) ++j;
            o += pre; o.append(g, i, j - i); i = j;
        } else { o += c; ++i; }
    }
    return o;
}

// a schema for the answer beside tools: the reply is tool calls or the JSON answer, nothing else. tools: a grammar whose
// calls are mandatory (grammar_calls_required); answer: json_schema_to_grammar's. Both define rules like string and space.
inline std::string grammar_calls_or_answer(const std::string & tools, const std::string & answer) {
    return "root ::= calls-root | answer-root\n" + grammar_prefix(tools, "calls-") + "\n" + grammar_prefix(answer, "answer-");
}

} // namespace g9api
