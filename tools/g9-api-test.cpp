// g9-api-test: the Ollama / Anthropic request conversions and the Anthropic stream events of tools/g9-api.h, on the
// CPU (no model). Every check prints PASS / FAIL; exit 1 on any FAIL.
#include "g9-api.h"
#include "json-schema-to-grammar.h"
#include <cstdio>
#include <string>
#include <vector>

using g9api::json;
static int fails = 0, n = 0;
#define CHECK(c, what) do { ++n; if (c) printf("PASS %s\n", what); else { ++fails; printf("FAIL %s (line %d)\n", what, __LINE__); } } while (0)

template <class F> static bool throws(F && f) { try { f(); } catch (const std::invalid_argument &) { return true; } catch (const std::exception &) { return true; } return false; }

int main() {
    // ---- Ollama /api/chat
    {
        json b = json::parse(R"({"model":"x","messages":[{"role":"system","content":"be brief"},
            {"role":"user","content":"look","images":["QUJD"]},
            {"role":"assistant","content":"","thinking":"hmm","tool_calls":[{"function":{"name":"f","arguments":{"a":1}}}]},
            {"role":"tool","content":"42","tool_name":"f"}],
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
            "options":{"temperature":0,"top_k":5,"num_predict":77,"stop":"END","seed":3},"format":"json","think":false})");
        json o = g9api::ollama_chat_to_oai(b);
        CHECK(o["stream"] == true, "ollama.chat stream defaults to true");
        CHECK(o["messages"].size() == 4, "ollama.chat four messages");
        CHECK(o["messages"][1]["content"].is_array() && o["messages"][1]["content"][1]["image_url"]["url"] == "data:image/*;base64,QUJD", "ollama.chat image -> data URL part");
        CHECK(o["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{\"a\":1}", "ollama.chat tool call arguments object -> JSON string");
        CHECK(o["messages"][2]["reasoning_content"] == "hmm", "ollama.chat thinking -> reasoning_content");
        CHECK(o["messages"][3]["role"] == "tool" && o["messages"][3]["name"] == "f", "ollama.chat tool result with tool_name");
        CHECK(o["temperature"] == 0 && o["top_k"] == 5 && o["max_tokens"] == 77 && o["seed"] == 3, "ollama.chat options -> sampler");
        CHECK(o["stop"] == json::array({"END"}), "ollama.chat stop string -> list");
        CHECK(o["response_format"]["type"] == "json_object", "ollama.chat format json -> json_object");
        CHECK(o["enable_thinking"] == false, "ollama.chat think false");
        CHECK(o["tools"].size() == 1, "ollama.chat tools passed through");
    }
    {
        json o = g9api::ollama_chat_to_oai(json::parse(R"({"messages":[{"role":"user","content":"hi"}],"stream":false,
            "options":{"num_predict":-1},"format":{"type":"object","properties":{"a":{"type":"integer"}}},"think":"high"})"));
        CHECK(o["stream"] == false && !o.contains("max_tokens"), "ollama.chat stream false, num_predict -1 = server limit");
        CHECK(o["response_format"]["type"] == "json_schema" && o["response_format"]["json_schema"]["schema"]["properties"]["a"]["type"] == "integer", "ollama.chat format schema -> json_schema");
        CHECK(o["enable_thinking"] == true && o["reasoning_effort"] == "high", "ollama.chat think high");
    }
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[{"role":"robot","content":"x"}]})")); }), "ollama.chat bad role refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"model":"x"})")); }), "ollama.chat no messages refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[],"format":"xml"})")); }), "ollama.chat bad format refused");
    CHECK(throws([] { g9api::ollama_chat_to_oai(json::parse(R"({"messages":[],"think":"max"})")); }), "ollama.chat bad think refused");
    // ---- Ollama /api/generate
    {
        json o = g9api::ollama_generate_to_oai(json::parse(R"({"model":"x","prompt":"why","system":"sys","images":["QQ=="],"stream":false})"));
        CHECK(o["messages"].size() == 2 && o["messages"][0]["role"] == "system" && o["messages"][1]["content"][0]["text"] == "why", "ollama.generate system + user with image");
        CHECK(throws([] { g9api::ollama_generate_to_oai(json::parse(R"({"prompt":"a","suffix":"b"})")); }), "ollama.generate suffix refused");
    }
    {
        json tc = json::parse(R"([{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"x\":[1,2]}"}}])");
        json t = g9api::ollama_tool_calls(tc);
        CHECK(t[0]["function"]["arguments"]["x"][1] == 2 && t[0]["function"]["name"] == "f", "ollama.tool_calls arguments string -> object");
        CHECK(throws([] { g9api::ollama_tool_calls(json::parse(R"([{"function":{"name":"f","arguments":"{\"x\":"}}])")); }), "ollama.tool_calls cut-off arguments throw");
    }
    // ---- Anthropic /v1/messages
    {
        json b = json::parse(R"({"model":"x","max_tokens":100,"system":[{"type":"text","text":"sys"}],
            "messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}}]},
                        {"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"text","text":"ok"},
                                                       {"type":"tool_use","id":"toolu_1","name":"get","input":{"k":"v"}}]},
                        {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"res"}]},{"type":"text","text":"and?"}]}],
            "tools":[{"name":"get","description":"d","input_schema":{"type":"object"}},{"name":"other","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"tool","name":"get"},"stop_sequences":["###"],"temperature":0.2,"stream":true,"thinking":{"type":"disabled"}})");
        json o = g9api::anthropic_to_oai(b);
        const json & m = o["messages"];
        CHECK(m.size() == 5, "anth.messages five OpenAI messages (system, user, assistant, tool, user)");
        CHECK(m[0]["role"] == "system" && m[0]["content"] == "sys", "anth.system blocks -> system message");
        CHECK(m[1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD", "anth.image -> data URL");
        CHECK(m[2]["reasoning_content"] == "t" && m[2]["content"] == "ok" && m[2]["tool_calls"][0]["function"]["arguments"] == "{\"k\":\"v\"}", "anth.assistant thinking, text, tool_use");
        CHECK(m[3]["role"] == "tool" && m[3]["tool_call_id"] == "toolu_1" && m[3]["content"] == "res", "anth.tool_result -> tool message first");
        CHECK(m[4]["role"] == "user" && m[4]["content"] == "and?", "anth.user text after the tool result");
        CHECK(o["tools"].size() == 1 && o["tools"][0]["function"]["name"] == "get" && o["tool_choice"] == "required", "anth.tool_choice tool -> only that tool, required");
        CHECK(o["stop"] == json::array({"###"}) && o["max_tokens"] == 100 && o["temperature"] == 0.2 && o["stream"] == true, "anth.stop_sequences, max_tokens, temperature, stream");
        CHECK(o["enable_thinking"] == false, "anth.thinking disabled");
    }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"messages":[{"role":"user","content":"x"}]})")); }), "anth.max_tokens required");
    CHECK(!throws([] { g9api::anthropic_to_oai(json::parse(R"({"messages":[{"role":"user","content":"x"}]})"), false); }), "anth.count_tokens needs no max_tokens");
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"system","content":"x"},{"role":"user","content":"y"}]})")); CHECK(o["messages"][0]["role"] == "system" && o["messages"][0]["content"] == "x", "anth.system role in messages accepted"); }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"http://x"}}]}]})")); }), "anth.image url refused");
    { json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search"}]})")); CHECK(!o.contains("tools"), "anth.server tool skipped"); }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"tool_choice":{"type":"tool","name":"nope"}})")); }), "anth.tool_choice unknown tool refused");
    {   // ToolSearch results: tool_reference blocks (and images / other text-bearing blocks) inside a tool_result become text
        json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[
            {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"ToolSearch","input":{"query":"x"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"found"},
                {"type":"tool_reference","tool_name":"Read"},{"type":"tool_reference","tool_name":"Grep"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},{"type":"search_result","text":"sr"}]}]}]})"));
        CHECK(o["messages"][1]["role"] == "tool" &&
              o["messages"][1]["content"] == "found\nLoaded tool: Read\nLoaded tool: Grep\n[image omitted: images are not supported in tool results]\nsr",
              "anth.tool_result tool_reference / image / text-bearing blocks -> text");
    }
    CHECK(!throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"tool_reference","tool_name":"Read"}]}]})")); }),
          "anth.tool_reference outside a tool_result still refused");
    {   // effort: output_config.effort, else reasoning_effort; it decides thinking, a thinking block is then ignored
        json o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"off"},"reasoning_effort":"high","thinking":{"type":"enabled","budget_tokens":1024}})"));
        CHECK(o["reasoning_effort"] == "off" && !o.contains("enable_thinking"), "anth.output_config.effort wins over reasoning_effort and thinking");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"reasoning_effort":"xhigh"})"));
        CHECK(o["reasoning_effort"] == "xhigh", "anth.top-level reasoning_effort");
        o = g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"adaptive"}})"));
        CHECK(!o.contains("reasoning_effort") && o["enable_thinking"] == true, "anth.thinking adaptive without effort");
    }
    CHECK(throws([] { g9api::anthropic_to_oai(json::parse(R"({"max_tokens":5,"messages":[],"output_config":"high"})")); }), "anth.output_config not an object refused");
    {
        json c = g9api::anth_content(json::parse(R"({"reasoning_content":"r","content":"c","tool_calls":[{"id":"i","function":{"name":"n","arguments":"{\"a\":1}"}}]})"));
        CHECK(c.size() == 3 && c[0]["type"] == "thinking" && c[1]["text"] == "c" && c[2]["input"]["a"] == 1 && c[2]["id"] == "i", "anth.content blocks from a reply");
        CHECK(g9api::anth_stop_reason(true, "stop", "") == "tool_use" && g9api::anth_stop_reason(false, "length", "") == "max_tokens" &&
              g9api::anth_stop_reason(false, "stop", "###") == "stop_sequence" && g9api::anth_stop_reason(false, "stop", "") == "end_turn", "anth.stop_reason");
    }
    {   // streamed events: thinking, text, two tool calls -> blocks 0..3, each started, its deltas, stopped
        std::vector<std::pair<std::string, json>> ev;
        g9api::AnthBlocks bl;
        bl.send = [&](const char * e, const json & d) { ev.push_back({e, d}); return true; };
        bl.new_id = [] { return std::string("toolu_x"); };
        common_chat_msg_diff d;
        d.reasoning_content_delta = "th"; bl.feed(d); bl.feed(d);
        d = {}; d.content_delta = "hello"; bl.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.name = "f"; d.tool_call_delta.arguments = "{\"a\""; bl.feed(d);
        d = {}; d.tool_call_index = 0; d.tool_call_delta.arguments = ":1}"; bl.feed(d);
        d = {}; d.tool_call_index = 1; d.tool_call_delta.name = "g"; d.tool_call_delta.arguments = "{}"; bl.feed(d);
        bl.close();
        int starts = 0, stops = 0;
        for (auto & e : ev) { starts += e.first == "content_block_start"; stops += e.first == "content_block_stop"; }
        CHECK(starts == 4 && stops == 4 && bl.any_tool, "anth.stream four blocks, each started and stopped");
        CHECK(ev[0].second["content_block"]["type"] == "thinking" && ev[1].second["delta"]["type"] == "thinking_delta" && ev[2].second["delta"]["thinking"] == "th",
              "anth.stream thinking block and deltas");
        bool ok = false;
        std::string args;
        for (auto & e : ev) {
            if (e.first == "content_block_start" && e.second["content_block"]["type"] == "tool_use" && e.second["index"] == 2)
                ok = e.second["content_block"]["name"] == "f" && e.second["content_block"]["id"] == "toolu_x";
            if (e.first == "content_block_delta" && e.second["index"] == 2) args += e.second["delta"]["partial_json"].get<std::string>();
        }
        CHECK(ok && args == "{\"a\":1}", "anth.stream tool_use block with its input_json_delta pieces");
        int last_idx = -1;
        bool in_order = true;
        for (auto & e : ev) if (e.first == "content_block_start") { in_order = in_order && e.second["index"] == last_idx + 1; last_idx = e.second["index"]; }
        CHECK(in_order && last_idx == 3, "anth.stream block indexes 0..3 in order");
    }
    // ---- response_format
    {
        CHECK(g9api::response_schema(json()).is_null() && g9api::response_schema(json{{"type", "text"}}).is_null(), "response_format none / text");
        CHECK((g9api::response_schema(json{{"type", "json_object"}}) == json{{"type", "object"}}), "response_format json_object -> any object");
        json s = g9api::response_schema(json::parse(R"({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}})"));
        CHECK(s["required"][0] == "n", "response_format json_schema -> its schema");
        const std::string gm = json_schema_to_grammar(common_json::parse(s.dump()));
        CHECK(gm.find("root") != std::string::npos, "response_format schema -> a grammar with a root rule");
        CHECK(throws([] { g9api::response_schema(json{{"type", "xml"}}); }), "response_format bad type refused");
    }
    {   // tool_choice required: the tool-call grammar's optional calls made mandatory
        const std::string g = "root ::= tool-call-root\ntool-call-root ::= tool-call?\ntool-call ::= \"<tool_call>\"\n";
        CHECK(g9api::grammar_calls_required(g) == "root ::= tool-call-root\ntool-call-root ::= tool-call\ntool-call ::= \"<tool_call>\"\n", "required: tool-call? -> tool-call");
        CHECK(g9api::grammar_calls_required("tool-call-root ::= tool-call*") == "tool-call-root ::= tool-call+", "required: tool-call* -> tool-call+ (first line, no newline)");
        CHECK(g9api::grammar_calls_required("root ::= x\n").empty(), "required: no tool-call-root rule -> empty");
        CHECK(g9api::grammar_calls_required("tool-call-root ::= tool-call+\n").empty(), "required: an already mandatory rule -> empty");
    }
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", n, fails);
    return fails ? 1 : 0;
}
