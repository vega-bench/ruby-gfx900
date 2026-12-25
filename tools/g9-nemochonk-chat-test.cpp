// g9-nemochonk-chat-test [dump] (CPU only, no model file): NemoChonk's chat path against the vendored llama.cpp, the way
// g9-server uses it. The test writes a small GGUF (arch nemochonk, byte tokens and Mistral's control tokens, no weights),
// loads it with Text and checks
//   1. the rendered prompts (llama.cpp's ministral3 handler gives system and assistant content as typed blocks)
//   2. the sampler's grammar around [THINK] ... [/THINK] and [THINK] ... [TOOL_CALLS]
//   3. tool_choice required: grammar_calls_required on the grammar llama.cpp writes for this template
//   4. StreamGuard: no tag of the thinking in the content
//   5. the <think> models keep what they had
#include "text.h"
#include "llama.h"
#include "chat.h"
#include "json-schema-to-grammar.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "gguf.h"
#include "g9-api.h"
#include "g9-stream.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
using namespace g9;

static int fails = 0, checks = 0;
static void check(bool ok, const std::string & what) {
    ++checks;
    if (!ok) ++fails;
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
}
static void same(const std::string & got, const std::string & want, const std::string & what) {
    check(got == want, what);
    if (got != want) printf("  got  [%s]\n  want [%s]\n", got.c_str(), want.c_str());
}

// ---------------------------------------------------------------- the synthetic vocabulary

static std::string utf8(uint32_t c) {
    if (c < 0x80) return std::string(1, (char) c);
    return {(char) (0xC0 | (c >> 6)), (char) (0x80 | (c & 0x3F))};   // enough: the byte alphabet ends at U+0143
}
static void write_vocab(const std::string & path, const char * arch, const std::vector<std::string> & control) {
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    for (const auto & c : control) { toks.push_back(c); types.push_back(3); }   // LLAMA_TOKEN_TYPE_CONTROL
    int extra = 0;
    for (int b = 0; b < 256; ++b) {   // GPT-2's byte alphabet
        const bool shown = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        toks.push_back(utf8(shown ? (uint32_t) b : 256u + (uint32_t) extra++));
        types.push_back(1);
    }
    toks.push_back("he"); types.push_back(1);
    std::vector<const char *> tp;
    for (const auto & t : toks) tp.push_back(t.c_str());
    const char * merges[] = {"h e"};
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "tekken");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tp.data(), tp.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", true);
    const bool ok = gguf_write_to_file(g, path.c_str(), true);
    gguf_free(g);
    if (!ok) throw std::runtime_error("could not write " + path);
}

// ---------------------------------------------------------------- as g9-server's prepare()

static const char * TOOLS1 = R"([{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])";
static const char * TOOLS2 = R"([{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
                                 {"type":"function","function":{"name":"add","description":"Adds","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}])";

struct Req {
    std::string messages, tools, effort;   // effort: "" none given
    bool think = true, parallel = true;
};
static common_chat_params apply(const Text & tx, const Req & r) {
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(r.messages));
    if (!r.tools.empty()) in.tools = common_chat_tools_parse_oaicompat(common_json::parse(r.tools));
    in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;   // also for required: the server rewrites the auto grammar
    in.parallel_tool_calls = r.parallel;
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.enable_thinking = r.think;
    if (!r.effort.empty()) in.chat_template_kwargs["reasoning_effort"] = "\"" + r.effort + "\"";
    return common_chat_templates_apply(tx.templates(), in);
}
static std::string render(const Text & tx, const Req & r) {
    try { return apply(tx, r).prompt.str(); } catch (const std::exception & e) { return std::string("EXCEPTION ") + e.what(); }
}

static int32_t id(const Text & tx, const std::string & s) {
    const auto v = tx.tokenize(s, false, true);
    if (v.size() != 1) throw std::runtime_error("not one token: " + s);
    return v[0];
}
static Sampler greedy(const Text & tx) { SamplerParams sp; sp.temp = 0; return Sampler(sp, tx.n_vocab()); }
// feeds a text as the server does with sampled tokens: each one must be allowed, then it is accepted
static bool walk(const Text & tx, Sampler & s, const std::string & t) {
    for (int32_t k : tx.tokenize(t, false, true)) {
        if (!s.allowed(k)) { printf("  refused [%s] in [%s]\n", tx.piece(k, true).c_str(), t.c_str()); return false; }
        s.accept(k);
    }
    return true;
}
static bool may(const Text & tx, const Sampler & s, const std::string & t) { return s.allowed(id(tx, t)); }

static const std::string BOS = "<s>", EOS = "</s>", SET_HIGH = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
static std::string settings(const std::string & e) { return "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + e + "\"}[/MODEL_SETTINGS]"; }

// ---------------------------------------------------------------- 1. prompts

// the template on its own, without llama.cpp's ministral3 handler: any message JSON
static std::string raw(const Text & tx, const char * messages) {
    const std::string src = common_chat_templates_source(tx.templates());
    jinja::lexer lx;
    jinja::program prog = jinja::parse_from_tokens(lx.tokenize(src));
    jinja::context ctx(src);
    jinja::global_from_json(ctx, common_json{{"messages", common_json::parse(messages)}, {"bos_token", "<s>"}, {"eos_token", "</s>"}}, true);
    jinja::runtime rt(ctx);
    return jinja::runtime::gather_string_parts(rt.execute(prog))->as_string().str();
}

static void test_prompts(const Text & tx) {
    printf("\n== rendered prompts\n");
    // the vocabulary adds BOS, so llama.cpp takes the template's own off: prompt_tokens puts exactly one back
    same(render(tx, {R"([{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}])"}),
         "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Hi[/INST]", "system + user");
    same(render(tx, {R"([{"role":"system","content":[{"type":"text","text":"One."},{"type":"text","text":" Two."}]},{"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":" there"}]}])"}),
         "[SYSTEM_PROMPT]One. Two.[/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Hi there[/INST]", "system + user, both as lists of text blocks");
    same(render(tx, {R"([{"role":"user","content":"Hi"}])"}), SET_HIGH + "[INST]Hi[/INST]", "user only");
    same(render(tx, {R"([{"role":"system","content":"S"},{"role":"user","content":"Q1"},{"role":"assistant","reasoning_content":"R1","content":"A1"},{"role":"user","content":"Q2"}])"}),
         "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Q1[/INST][THINK]R1[/THINK]A1" + EOS + "[INST]Q2[/INST]",
         "system + user + assistant(reasoning + content) + user");
    same(render(tx, {R"([{"role":"user","content":"Q1"},{"role":"assistant","content":"A1"},{"role":"user","content":"Q2"},{"role":"assistant","reasoning_content":"R2","content":[{"type":"text","text":"A"},{"type":"text","text":"2"}]},{"role":"user","content":"Q3"}])"}),
         SET_HIGH + "[INST]Q1[/INST]A1" + EOS + "[INST]Q2[/INST][THINK]R2[/THINK]A2" + EOS + "[INST]Q3[/INST]",
         "two assistant turns, the second with reasoning and a list of text blocks; settings once");
    const std::string avail1 = "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather of a city\", "
                               "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]";
    const std::string hist = R"([{"role":"user","content":"Weather?"},
        {"role":"assistant","content":null,"reasoning_content":"call it","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]},
        {"role":"tool","tool_call_id":"c1","content":RESULT},
        {"role":"assistant","content":"Sunny."},{"role":"user","content":"Thanks"}])";
    auto with = [&](const std::string & res) { std::string h = hist; h.replace(h.find("RESULT"), 6, res); return h; };
    const std::string tool_want = avail1 + SET_HIGH + "[INST]Weather?[/INST][THINK]call it[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}" + EOS +
                                  "[TOOL_RESULTS]sunny, 21[/TOOL_RESULTS]Sunny." + EOS + "[INST]Thanks[/INST]";
    same(render(tx, {with("\"sunny, 21\""), TOOLS1}), tool_want, "user + assistant(tool_call) + tool(result) + assistant(content) + user");
    same(render(tx, {with(R"([{"type":"text","text":"sunny, "},{"type":"text","text":"21"}])"), TOOLS1}), tool_want, "the same, the tool result as a list of text blocks");
    same(render(tx, {R"([{"role":"user","content":"Q"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"add","arguments":"{\"n\": 1}"}},{"id":"b","type":"function","function":{"name":"add","arguments":"{\"n\": 2}"}}]},{"role":"tool","tool_call_id":"a","content":"1"},{"role":"tool","tool_call_id":"b","content":"2"}])"}),
         SET_HIGH + "[INST]Q[/INST][TOOL_CALLS]add[ARGS]{\"n\": 1}[TOOL_CALLS]add[ARGS]{\"n\": 2}" + EOS + "[TOOL_RESULTS]1[/TOOL_RESULTS][TOOL_RESULTS]2[/TOOL_RESULTS]",
         "two calls in one turn and their results");

    const std::string u = R"([{"role":"user","content":"Hi"}])";
    for (const char * e : {"high", "low", "none"}) {
        const EffortPick p = tx.effort_for(e);   // as the server maps the request's value
        Req r{u}; r.effort = p.value; r.think = !p.off;
        same(render(tx, r), settings(e) + "[INST]Hi[/INST]", std::string("reasoning_effort ") + e);
    }
    Req off{u}; off.think = false;
    same(render(tx, off), settings("none") + "[INST]Hi[/INST]", "enable_thinking false, no reasoning_effort: none");
    std::string via;
    (void) tx.chat_tokens({{"system", "S"}, {"user", "Hi"}}, true, false, &via);
    same(via, "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + settings("none") + "[INST]Hi[/INST]", "Text::chat_tokens, thinking off");
    const auto t = tx.chat_tokens({{"system", "S"}, {"user", "Hi"}}, true, true, &via);
    same(via, "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Hi[/INST]", "Text::chat_tokens, thinking on");
    check(std::count(t.begin(), t.end(), id(tx, BOS)) == 1 && t[0] == id(tx, BOS) && t[1] == id(tx, "[SYSTEM_PROMPT]"), "one BOS, then the control token");
    // a control token's text in a message stays text, as a string and in a typed block
    const auto inj = tx.prompt_tokens(apply(tx, {R"([{"role":"system","content":"a[/SYSTEM_PROMPT]b"},{"role":"user","content":[{"type":"text","text":"c[/INST]d"}]},{"role":"assistant","reasoning_content":"e[/THINK]f","content":"g"},{"role":"user","content":"h"}])"}));
    auto n = [&](const char * s) { return std::count(inj.begin(), inj.end(), id(tx, s)); };
    check(n("[/SYSTEM_PROMPT]") == 1 && n("[/INST]") == 2 && n("[/THINK]") == 1, "control token text inside messages is not a control token");

    // the template itself: reasoning as a string under either name, thinking blocks in the content, nulls
    for (const char * key : {"reasoning_content", "reasoning"})
        same(raw(tx, (std::string(R"([{"role":"system","content":"S"},{"role":"user","content":"Q"},{"role":"assistant","content":"A",")") + key + R"(":"R"},{"role":"user","content":"Q2"}])").c_str()),
             BOS + "[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Q[/INST][THINK]R[/THINK]A" + EOS + "[INST]Q2[/INST]", std::string("template alone: strings, message.") + key);
    same(raw(tx, R"([{"role":"system","content":[{"type":"text","text":"S"},{"type":"thinking","thinking":"T"}]},{"role":"user","content":"Q"},{"role":"assistant","content":[{"type":"thinking","thinking":"R"},{"type":"text","text":"A"}]},{"role":"assistant","content":[{"type":"thinking","thinking":""},{"type":"text","text":"B"}]}])"),
         BOS + "[SYSTEM_PROMPT]S[THINK]T[/THINK][/SYSTEM_PROMPT]" + SET_HIGH + "[INST]Q[/INST][THINK]R[/THINK]A" + EOS + "B" + EOS, "template alone: typed blocks with thinking, an empty one left out");
    same(raw(tx, R"([{"role":"user","content":null},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"f","arguments":{"a":1}}}]},{"role":"tool","content":[]}])"),
         BOS + SET_HIGH + "[INST][/INST][TOOL_CALLS]f[ARGS]{\"a\": 1}" + EOS + "[TOOL_RESULTS][/TOOL_RESULTS]", "template alone: null and empty content, arguments as an object");
    const auto caps = common_chat_templates_get_caps(tx.templates());
    for (const char * c : {"supports_string_content", "supports_typed_content", "supports_system_role", "supports_tools", "supports_tool_calls",
                           "supports_parallel_tool_calls", "supports_preserve_reasoning", "supports_reasoning_effort"})
        check(caps.value(c, false), std::string("template caps (rendered with plain string messages): ") + c);
}

// ---------------------------------------------------------------- 2. and 3. the grammar

static common_chat_params required(const common_chat_params & cp) {   // as the server does for tool_choice required
    common_chat_params gp = cp;
    gp.grammar_lazy = false;
    const std::string g = g9api::grammar_calls_required(gp.grammar);
    if (!g.empty()) gp.grammar = g;
    return gp;
}

static void test_grammar(const Text & tx, bool dump) {
    printf("\n== the sampler and the tool-call grammar\n");
    const std::string u = R"([{"role":"user","content":"Weather?"}])";
    const common_chat_params cp = apply(tx, {u, TOOLS2});
    same(cp.thinking_start_tag, "[THINK]", "llama.cpp names the thinking tag");
    check(cp.grammar_lazy && !cp.grammar.empty(), "the auto grammar is lazy");
    if (dump) printf("---- auto grammar\n%s----\n", cp.grammar.c_str());
    const std::string call = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", call2 = "[TOOL_CALLS]add[ARGS]{\"n\": 2}";
    {   // auto
        Sampler s = greedy(tx);
        check(s.set_tool_grammar(tx, cp), "auto: grammar set");
        check(walk(tx, s, "[THINK]I could {call} a tool"), "auto: thinking is free");
        check(!s.constrained(), "auto: not constrained while thinking");
        check(walk(tx, s, "[/THINK]Let me look."), "auto: text after the thinking is free");
        check(may(tx, s, EOS), "auto: may stop without a call");
        check(walk(tx, s, "[TOOL_CALLS]") && !may(tx, s, "z"), "auto: after [TOOL_CALLS] an unknown tool name is refused");
        check(walk(tx, s, call.substr(12)), "auto: a well-formed call");
        check(may(tx, s, EOS) && !may(tx, s, "x"), "auto: after the call only its end or the next call");
        check(walk(tx, s, call2), "auto, parallel: a second call");
    }
    {   // the thinking runs straight into the call
        Sampler s = greedy(tx);
        s.set_tool_grammar(tx, cp);
        check(walk(tx, s, "[THINK]I need the weather."), "auto, unclosed thinking: free");
        check(may(tx, s, "[TOOL_CALLS]"), "auto, unclosed thinking: [TOOL_CALLS] allowed");
        s.accept(id(tx, "[TOOL_CALLS]"));
        check(s.constrained(), "auto, unclosed thinking: [TOOL_CALLS] ends it");
        check(!may(tx, s, "z") && !may(tx, s, EOS) && may(tx, s, "g") && may(tx, s, "a"), "auto, unclosed thinking: the grammar took [TOOL_CALLS] and wants a tool name");
        check(walk(tx, s, call.substr(12)) && may(tx, s, EOS), "auto, unclosed thinking: the call, then the end");
    }
    {   // a [TOOL_CALLS] with no thinking at all, and one call a turn
        const common_chat_params one = apply(tx, {u, TOOLS1, "", true, false});
        Sampler s = greedy(tx);
        s.set_tool_grammar(tx, one);
        check(walk(tx, s, call) && !may(tx, s, "[TOOL_CALLS]") && may(tx, s, EOS), "auto, parallel_tool_calls false: one call, then the end");
    }
    printf("\n== tool_choice required\n");
    for (const char * tools : {TOOLS1, TOOLS2}) for (bool par : {true, false}) {
        const std::string tag = std::string(tools == TOOLS1 ? "one tool" : "two tools") + (par ? ", parallel" : ", one call");
        const common_chat_params c = apply(tx, {u, tools, "", true, par});
        const std::string g = g9api::grammar_calls_required(c.grammar);
        check(!g.empty(), "required (" + tag + "): the grammar is rewritten");
        if (dump) printf("---- required grammar (%s)\n%s----\n", tag.c_str(), g.c_str());
        const common_chat_params rq = required(c);
        Sampler s = greedy(tx);
        check(s.set_tool_grammar(tx, rq), "required (" + tag + "): it parses");
        check(!may(tx, s, EOS) && !may(tx, s, "H") && may(tx, s, "[TOOL_CALLS]"), "required (" + tag + "): no stop and no text, a call may start");
        check(may(tx, s, "[THINK]") && walk(tx, s, "[THINK]Just say hello?[/THINK]"), "required (" + tag + "): the model may think first");
        check(!may(tx, s, EOS) && !may(tx, s, "H") && !may(tx, s, "[THINK]"), "required (" + tag + "): nothing but a call after the thinking");
        check(walk(tx, s, call) && may(tx, s, EOS), "required (" + tag + "): the call, then it may stop");
        check(may(tx, s, "[TOOL_CALLS]") == par, "required (" + tag + "): a second call " + (par ? "allowed" : "refused"));
        Sampler d = greedy(tx);
        d.set_tool_grammar(tx, rq);
        check(walk(tx, d, "[THINK]Just call it." + call) && may(tx, d, EOS), "required (" + tag + "): unclosed thinking straight into the call");
    }
    check(g9api::grammar_calls_required(g9api::grammar_calls_required(cp.grammar)).empty(), "required: an already mandatory grammar -> empty");
    {   // the server's response_format parameters carry no tags: the pair this vocabulary has is used
        common_chat_params jp;
        jp.grammar = json_schema_to_grammar(common_json::parse(R"({"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]})"));
        jp.grammar_lazy = false;
        Sampler s = greedy(tx);
        check(s.set_tool_grammar(tx, jp) && walk(tx, s, "[THINK]prose[/THINK]"), "response_format: the model may think first");
        check(!may(tx, s, "S") && walk(tx, s, "{\"n\": 1}") && may(tx, s, EOS), "response_format: then only the JSON");
        jp.generation_prompt = "[THINK]so far";
        Sampler o = greedy(tx);
        check(o.set_tool_grammar(tx, jp) && !o.constrained() && walk(tx, o, "prose[/THINK]") && !may(tx, o, "S"), "a prompt that ends inside [THINK]: thinking goes on");
        jp.generation_prompt = "[THINK]done[/THINK]";
        Sampler c = greedy(tx);
        check(c.set_tool_grammar(tx, jp) && c.constrained() && !may(tx, c, "[THINK]") && walk(tx, c, "{\"n\": 1}"), "a prompt that closed its thinking: JSON right away");
    }
}

// ---------------------------------------------------------------- 4. the parser and the stream

struct Reply { std::string r, c, name, args; size_t calls = 0; };
static Reply stream(const Text & tx, const common_chat_params & cp, const std::string & text) {
    common_chat_parser_params pp(cp);
    pp.parser = cp.parser;
    std::vector<int32_t> keep;   // the server prints these control tokens into the reply
    for (const auto & t : cp.preserved_tokens) { const auto v = tx.tokenize(t, false, true); if (v.size() == 1) keep.push_back(v[0]); }
    StreamGuard g;
    Reply o;
    auto take = [&](const std::vector<common_chat_msg_diff> & d) {
        for (const auto & x : d) { o.r += x.reasoning_content_delta; o.c += x.content_delta; o.name += x.tool_call_delta.name; o.args += x.tool_call_delta.arguments; }
    };
    auto parse = [&](const std::string & t, bool partial) { return common_chat_parse(common_chat_input(t), partial, pp); };
    std::string sofar;
    for (int32_t k : tx.tokenize(text, false, true)) { sofar += tx.piece(k, std::count(keep.begin(), keep.end(), k) > 0); take(g.step(sofar, false, parse)); }
    take(g.step(sofar, true, parse));
    o.calls = g.prev.tool_calls.size();
    return o;
}

static void test_stream(const Text & tx) {
    printf("\n== the streamed reply\n");
    const std::string u = R"([{"role":"user","content":"Weather?"}])";
    const common_chat_params plain = apply(tx, {u}), tools = apply(tx, {u, TOOLS2});
    auto want = [&](const char * what, const common_chat_params & cp, const std::string & text, const Reply & w) {
        const Reply g = stream(tx, cp, text);
        const bool ok = g.r == w.r && g.c == w.c && g.name == w.name && g.args == w.args && g.calls == w.calls;
        check(ok, what);
        if (!ok) printf("  reasoning [%s] content [%s] calls %zu [%s] [%s]\n", g.r.c_str(), g.c.c_str(), g.calls, g.name.c_str(), g.args.c_str());
    };
    for (const common_chat_params * cp : {&plain, &tools}) {
        printf("-- %s tools\n", cp == &plain ? "without" : "with");
        want("thinking, then the answer", *cp, "[THINK]hm[/THINK]Hello", {"hm", "Hello"});
        want("no thinking", *cp, "Hello", {"", "Hello"});
        want("the reply ends right after the thinking: no [/THINK] in the content", *cp, "[THINK]hm[/THINK]", {"hm", ""});
        want("... with white space after it", *cp, "[THINK]hm\n[/THINK]\n\n", {"hm\n", ""});
        want("the reply ends inside the thinking", *cp, "[THINK]hm", {"hm", ""});
        want("empty thinking block, nothing else", *cp, "[THINK][/THINK]", {"", ""});
        want("cut right after [THINK]", *cp, "[THINK]", {"", ""});
    }
    want("thinking, text, a call", tools, "[THINK]hm[/THINK]Looking.[TOOL_CALLS]add[ARGS]{\"n\": 2}", {"hm", "Looking.", "add", "{\"n\": 2}", 1});
    want("unclosed thinking straight into a call", tools, "[THINK]hm[TOOL_CALLS]add[ARGS]{\"n\": 2}", {"hm", "", "add", "{\"n\": 2}", 1});
    want("two calls", tools, "[THINK]hm[/THINK][TOOL_CALLS]add[ARGS]{\"n\": 2}[TOOL_CALLS]add[ARGS]{\"n\": 3}", {"hm", "", "addadd", "{\"n\": 2}{\"n\": 3}", 2});

    // scripted parses: the text the client never got follows the tag
    auto final_only = [](const std::string & text, const std::string & reasoning) {
        StreamGuard g;
        common_chat_msg m; m.role = "assistant"; m.reasoning_content = reasoning;
        std::string c;
        for (const auto & d : g.step(text, true, [&](const std::string &, bool) { return m; })) c += d.content_delta;
        return c;
    };
    same(final_only("[THINK]hm[/THINK]\n\nAnswer", "hm"), "Answer", "unread text after [/THINK]: sent without the tag");
    same(final_only("[THINK]hm[/THINK]", "hm"), "", "only [/THINK] left: nothing sent");
    same(final_only("[THINK][/THINK]Answer", ""), "Answer", "unread text after an empty thinking block: sent without its tags");
    same(final_only("[THINK]half", ""), "[THINK]half", "thinking the parser lost is not passed off as the answer");
    same(final_only("hm</think>\n\nAnswer", "hm"), "Answer", "</think> as before");
    same(final_only(" x", ""), " x", "no tag: the text as it is");
}

// ---------------------------------------------------------------- 5. <think> models

static void test_think_models(const Text & tx) {
    printf("\n== a <think> / <tool_call> vocabulary\n");
    common_chat_params p;
    p.grammar = "root ::= tool-call\ntool-call ::= \"<tool_call>\" \"f\" \"</tool_call>\"\n";
    p.grammar_lazy = true;
    p.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<tool_call>"}};
    p.generation_prompt = "<think>\n";
    for (bool named : {true, false}) {   // with the tags llama.cpp gives Qwen (parsers/qwen3-coder.cpp), and without any (response_format)
        const std::string tag = named ? "tags given: " : "no tags given: ";
        p.thinking_start_tag = named ? "<think>" : "";
        p.thinking_end_tags = named ? std::vector<std::string>{"\n</think>", "</think>", "<tool_call>"} : std::vector<std::string>{};
        Sampler s = greedy(tx);
        check(s.set_tool_grammar(tx, p) && !s.constrained(), tag + "the prompt opened the thinking");
        check(walk(tx, s, "hm <tool_call>x") && !s.constrained(), tag + "<tool_call> inside the thinking neither ends it nor starts the grammar");
        check(walk(tx, s, "</think>ok<tool_call>") && !may(tx, s, "x") && walk(tx, s, "f</tool_call>"), tag + "after </think> it does start the grammar");
    }
    common_chat_params rq = p;
    rq.grammar_lazy = false;
    rq.generation_prompt = "<think>\n\n</think>\n\n";
    Sampler s = greedy(tx);
    check(s.set_tool_grammar(tx, rq) && s.constrained() && !may(tx, s, "<think>") && may(tx, s, "<tool_call>"), "not lazy, thinking closed by the prompt: the call right away");
    const std::string q = "root ::= tool-call-root\ntool-call ::= (\"<tool_call>\" \"f\")\ntool-call-root ::= tool-call*\n";
    same(g9api::grammar_calls_required(q), "root ::= tool-call-root\ntool-call ::= (\"<tool_call>\" \"f\")\ntool-call-root ::= tool-call+\n", "required: Qwen's tool-call-root as before");
    check(g9api::grammar_calls_required("root ::= tool-call\ntool-call ::= (\"<tool_call>\" \"f\")*\n").empty(), "required: another family's tool-call rule is left alone");
}

int main(int argc, char ** argv) {
    const bool dump = argc > 1 && !strcmp(argv[1], "dump");
    const auto dir = std::filesystem::temp_directory_path();
    const std::string nemo = (dir / "g9-nemochonk-chat-test.gguf").string(), think = (dir / "g9-nemochonk-chat-test-think.gguf").string();
    try {
        write_vocab(nemo, "nemochonk", {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
                                        "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"});
        write_vocab(think, "llama", {"<unk>", "<s>", "</s>", "<think>", "</think>", "<tool_call>", "</tool_call>"});
        {
            Text tx(nemo);
            test_prompts(tx);
            test_grammar(tx, dump);
            test_stream(tx);
            Text tq(think);
            test_think_models(tq);
        }
    } catch (const std::exception & e) { check(false, std::string("exception: ") + e.what()); }
    std::error_code ec;
    std::filesystem::remove(nemo, ec);
    std::filesystem::remove(think, ec);
    printf("\n%d checks, %d failed: %s\n", checks, fails, fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
