#include <random>
#include "text.h"
#include "grammar_spec.h"
#include "llama.h"
#include "common.h"
#include "prompt_runs.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <list>
#include "gguf.h"

namespace g9 {

// ---------------------------------------------------------------- the template and its variables given at run time

static bool read_text(const std::string & path, std::string & out) {
    out.clear();
    try {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    } catch (const std::exception &) { return false; }   // a directory opens, then throws on the read
    if (out.compare(0, 3, "\xEF\xBB\xBF") == 0) out.erase(0, 3);   // a byte order mark would go into every prompt
    return true;
}

std::string resolve_chat_template(const std::string & spec, bool is_file, std::string * label) {
    if (label) label->clear();
    if (spec.empty()) return "";
    std::string out;
    const bool text = !is_file && (spec.find('\n') != std::string::npos || spec.find("{{") != std::string::npos || spec.find("{%") != std::string::npos);
    if (text) {
        if (label) *label = "inline";
        return spec;
    }
    if (read_text(spec, out)) {
        if (out.empty()) throw std::runtime_error("the chat template file is empty: " + spec);
        if (label) *label = spec;
        return out;
    }
    // llama.cpp's Jinja path knows this one name; any other would be taken as a template that writes that name as the prompt
    if (!is_file && spec == "chatml") {
        if (label) *label = spec;
        return spec;
    }
    throw std::runtime_error(is_file ? "cannot read the chat template file " + spec
                                     : "the chat template must be Jinja text, a readable file or \"chatml\", not " + spec);
}

namespace {
struct TemplateSettings {
    std::mutex mu;
    bool src_set = false, kw_set = false;   // by a call: the environment is not looked at
    std::string src, label;
    std::map<std::string, std::string> kw;
};
TemplateSettings & settings() { static TemplateSettings s; return s; }

std::map<std::string, std::string> parse_kwargs(const std::string & text) {
    std::map<std::string, std::string> kw;
    if (text.empty()) return kw;
    try {
        const common_json j = common_json::parse(text);
        if (!j.is_object()) throw std::invalid_argument("not a JSON object");
        for (const auto & [k, v] : j.items()) {
            if (k == "enable_thinking" && !v.is_boolean()) throw std::invalid_argument("enable_thinking must be true or false");
            if (k == "reasoning_effort" && !v.is_string() && !v.is_number()) throw std::invalid_argument("reasoning_effort must be a string or a number");
            kw[k] = v.dump();
        }
    } catch (const std::exception & e) { throw std::invalid_argument(std::string("the default chat_template_kwargs: ") + e.what()); }
    return kw;
}

std::string template_override(std::string & label) {
    TemplateSettings & s = settings();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.src_set) { label = s.label; return s.src; }
    if (const char * f = getenv("G9_CHAT_TEMPLATE_FILE"); f && *f) return resolve_chat_template(f, true, &label);
    if (const char * t = getenv("G9_CHAT_TEMPLATE"); t && *t) return resolve_chat_template(t, false, &label);
    label.clear();
    return "";
}
} // namespace

void set_chat_template_override(const std::string & spec, bool is_file) {
    std::string label;
    const std::string src = resolve_chat_template(spec, is_file, &label);
    TemplateSettings & s = settings();
    std::lock_guard<std::mutex> lk(s.mu);
    s.src_set = true; s.src = src; s.label = label;
}

void set_default_template_kwargs(const std::string & json_object) {
    auto kw = parse_kwargs(json_object);
    TemplateSettings & s = settings();
    std::lock_guard<std::mutex> lk(s.mu);
    s.kw_set = true; s.kw = std::move(kw);
}

std::map<std::string, std::string> default_template_kwargs() {
    TemplateSettings & s = settings();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.kw_set) {
        const char * e = getenv("G9_CHAT_TEMPLATE_KWARGS");
        s.kw = parse_kwargs(e ? e : "");
        s.kw_set = true;
    }
    return s.kw;
}

std::map<std::string, std::string> merge_template_kwargs(const std::map<std::string, std::string> & request) {
    auto kw = default_template_kwargs();
    for (const auto & r : request) kw[r.first] = r.second;
    kw.erase("enable_thinking"); kw.erase("reasoning_effort");
    return kw;
}

Text::Text(const std::string & path) {
    std::string tmpl_label;   // first: a missing template file or bad kwargs stop the start before anything is loaded
    std::string tmpl_src = template_override(tmpl_label);
    (void) default_template_kwargs();
    static bool inited = false;
    if (!inited) { llama_backend_init(); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr); inited = true; }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    // the vendored llama.cpp knows inkling2 but not its looped variant; the vocabulary and template are the same
    // (tokenizer.* keys, no arch prefix), and a vocab-only load reads nothing arch-specific, so load it as inkling2
    std::vector<llama_model_kv_override> ov;
    bool is_nemochonk = false;
    std::string arch;
    {
        gguf_init_params gp = {true, nullptr};
        if (gguf_context * g = gguf_init_from_file(path.c_str(), gp)) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            arch = k < 0 ? "" : gguf_get_val_str(g, k);
            is_nemochonk = (arch == "nemochonk");
            if (arch == "inkling2_loop" || arch == "clef2" || is_nemochonk) {
                llama_model_kv_override o{};
                o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                snprintf(o.key, sizeof(o.key), "general.architecture");
                snprintf(o.val_str, sizeof(o.val_str), "%s", arch == "clef2" ? "qwen35" : is_nemochonk ? "llama" : "inkling2");
                ov.push_back(o);
                ov.push_back(llama_model_kv_override{});   // terminator: empty key
            }
            gguf_free(g);
        }
    }
    if (!ov.empty()) mp.kv_overrides = ov.data();
    model_ = llama_model_load_from_file(path.c_str(), mp);
    if (!model_) throw std::runtime_error("Text: could not load vocab from " + path);
    vocab_ = llama_model_get_vocab(model_);
    // Minja-compatible Mistral v15 (InstructTokenizerV15) template matching NemoChonk's exact control tokens.
    // llama.cpp picks its ministral3 handler for it (common/parsers/ministral3.cpp), which hands over system and assistant
    // content as typed blocks ({'type': 'text', 'text': ..}, {'type': 'thinking', 'thinking': ..}) and drops
    // reasoning_content; the other roles, and a plain rendering, have strings. blocks() writes either, text parts joined
    // as they are (as Mistral's own templates do).
    static const char * const k_nemochonk_tmpl =
        "{%- macro blocks(content) -%}"
            "{%- if content is string -%}"
                "{{- content -}}"
            "{%- elif content -%}"
                "{%- for block in content -%}"
                    "{%- if block.type == 'text' -%}"
                        "{{- block.text -}}"
                    "{%- elif block.type == 'thinking' and block.thinking -%}"
                        "{{- '[THINK]' + block.thinking + '[/THINK]' -}}"
                    "{%- endif -%}"
                "{%- endfor -%}"
            "{%- endif -%}"
        "{%- endmacro -%}"
        "{{- bos_token -}}"
        "{%- set ns = namespace(first_user=true) -%}"
        "{%- for message in messages -%}"
        "{%- if message.role == 'system' -%}"
            "{{- '[SYSTEM_PROMPT]' -}}{{- blocks(message.content) -}}{{- '[/SYSTEM_PROMPT]' -}}"
        "{%- elif message.role == 'user' -%}"
            "{%- if ns.first_user -%}"
                "{%- set ns.first_user = false -%}"
                "{%- if tools -%}"
                    "{{- '[AVAILABLE_TOOLS][' -}}"
                    "{%- for tool in tools -%}"
                        "{%- set fn = tool.function -%}"
                        "{{- {'type': 'function', 'function': {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}}} | tojson -}}"
                        "{%- if not loop.last %}{{ ', ' }}{% endif -%}"
                    "{%- endfor -%}"
                    "{{- '][/AVAILABLE_TOOLS]' -}}"
                "{%- endif -%}"
                "{%- set effort = reasoning_effort | default('none' if enable_thinking is defined and not enable_thinking else 'high', true) -%}"
                "{{- '[MODEL_SETTINGS]' + ({'reasoning_effort': effort} | tojson) + '[/MODEL_SETTINGS]' -}}"
            "{%- endif -%}"
            "{{- '[INST]' -}}{{- blocks(message.content) -}}{{- '[/INST]' -}}"
        "{%- elif message.role == 'assistant' -%}"
            "{%- set r = message.reasoning_content or message.reasoning -%}"
            "{%- if r %}{{- '[THINK]' + r + '[/THINK]' -}}{% endif -%}"
            "{{- blocks(message.content) -}}"
            "{%- for call in (message.tool_calls or []) -%}"
                "{%- set args = call.function.arguments or {} -%}"
                "{{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' + (args if args is string else (args | tojson)) -}}"
            "{%- endfor -%}"
            "{%- if not message.prefix %}{{ eos_token }}{% endif -%}"
        "{%- elif message.role == 'tool' -%}"
            "{{- '[TOOL_RESULTS]' -}}{{- blocks(message.content) -}}{{- '[/TOOL_RESULTS]' -}}"
        "{%- endif -%}"
        "{%- endfor -%}";
    if (!tmpl_src.empty() && arch == "muse-glimmer") {
        fprintf(stderr, "g9: chat template override (%s) NOT used: Muse Glimmer's prompts come from its own renderer, not from a Jinja template\n", tmpl_label.c_str());
        tmpl_src.clear();
    } else if (!tmpl_src.empty() && is_nemochonk) {
        // what llama.cpp picks its ministral3 handler by; without it the replies' [THINK] and [TOOL_CALLS] are not read
        auto has = [&](const char * t) { return tmpl_src.find(t) != std::string::npos; };
        if (!has("[SYSTEM_PROMPT]") || !has("[TOOL_CALLS]") || !has("[ARGS]") || has("[CALL_ID]")) {
            fprintf(stderr, "g9: chat template override (%s) NOT used: NemoChonk keeps its built-in v15 template unless the override writes the same "
                            "tags ([SYSTEM_PROMPT], [TOOL_CALLS]name[ARGS], no [CALL_ID])\n", tmpl_label.c_str());
            tmpl_src.clear();
        }
    }
    if (!tmpl_src.empty()) {   // asked for by name: a broken one stops the start, chatml would answer in the wrong format
        try { tmpl_ = common_chat_templates_init(model_, tmpl_src).release(); }
        catch (const std::exception & e) {
            llama_model_free(model_);
            throw std::runtime_error("the chat template override (" + tmpl_label + ") does not parse: " + e.what());
        }
        tmpl_label_ = tmpl_label;
        fprintf(stderr, "g9: chat template override in use: %s (%zu bytes)\n", tmpl_label_.c_str(), tmpl_src.size());
        if (arch.rfind("inkling2", 0) == 0 && !inkling_chat())
            fprintf(stderr, "g9: warning: the template is not Inkling's (<|content_thinking|>, reasoning_effort): thinking and tool calls in replies are not read\n");
        return;
    }
    try {
        tmpl_ = common_chat_templates_init(model_, is_nemochonk ? k_nemochonk_tmpl : "").release();
    } catch (const std::exception & e) {
        fprintf(stderr, "Text: chat template init failed (%s); falling back to chatml\n", e.what());
        tmpl_ = common_chat_templates_init(model_, "chatml").release();
    }
}

Text::~Text() {
    if (tmpl_) common_chat_templates_deleter()(tmpl_);
    if (model_) llama_model_free(model_);
}

std::vector<int32_t> Text::tokenize(const std::string & s, bool add_special, bool parse_special) const {
    return common_tokenize(vocab_, s, add_special, parse_special);
}

// tok < 0: an image row's placeholder in a prompt (g9-server's image spans), not a vocabulary entry: no text
std::string Text::piece(int32_t tok, bool special) const { return tok < 0 ? std::string() : common_token_to_piece(vocab_, tok, special); }
bool Text::is_eog(int32_t tok) const { return llama_vocab_is_eog(vocab_, tok); }
int Text::n_vocab() const { return llama_vocab_n_tokens(vocab_); }

std::vector<int32_t> Text::chat_tokens(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking, std::string * rendered) const {
    const common_chat_params p = chat_params(msgs, add_gen, thinking);
    if (rendered) *rendered = p.prompt.str();
    return prompt_tokens(p);
}

common_chat_params Text::chat_params(const std::vector<ChatMsg> & msgs, bool add_gen, bool thinking) const {
    common_chat_templates_inputs in;
    for (auto & m : msgs) {
        common_chat_msg cm;
        cm.role = m.role;
        cm.content = m.content;
        in.messages.push_back(cm);
    }
    in.add_generation_prompt = add_gen;
    in.use_jinja = true;
    in.chat_template_kwargs = merge_template_kwargs();
    const auto def = default_template_kwargs();
    if (const auto it = def.find("enable_thinking"); it != def.end() && it->second == "false") thinking = false;
    if (const auto it = def.find("reasoning_effort"); it != def.end() && thinking) in.chat_template_kwargs["reasoning_effort"] = it->second;
    in.enable_thinking = thinking;
    if (!thinking && inkling_chat()) in.chat_template_kwargs["reasoning_effort"] = "0";   // the template ignores enable_thinking
    else if (!thinking && tmpl_ && common_chat_templates_source(tmpl_).find("[MODEL_SETTINGS]") != std::string::npos)
        in.chat_template_kwargs["reasoning_effort"] = "\"none\"";   // off, as effort_for("none")
    return common_chat_templates_apply(tmpl_, in);
}

static const std::pair<const char *, int> k_effort_ladder[] = {
    {"none", 0}, {"off", 0}, {"minimal", 1}, {"low", 2}, {"medium", 3}, {"high", 4}, {"xhigh", 5}, {"max", 5}};

static int effort_level(const std::string & v) {
    for (auto & e : k_effort_ladder) if (v == e.first) return e.second;
    return -1;
}

const std::vector<std::string> & Text::effort_values() const {
    std::call_once(effort_once_, [this] {
        if (inkling_chat() || common_chat_templates_source(tmpl_).find("reasoning_effort") == std::string::npos) return;
        for (auto & e : k_effort_ladder) {
            common_chat_templates_inputs in;
            common_chat_msg m;
            m.role = "user";
            m.content = "hi";
            in.messages.push_back(m);
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.enable_thinking = e.second > 0;
            in.chat_template_kwargs = merge_template_kwargs();
            in.chat_template_kwargs["reasoning_effort"] = std::string("\"") + e.first + "\"";
            try { common_chat_templates_apply(tmpl_, in); efforts_.push_back(e.first); } catch (const std::exception &) {}
        }
    });
    return efforts_;
}

EffortPick Text::effort_for(const std::string & want) const {
    std::string w = want;
    for (auto & c : w) c = (char) tolower((unsigned char) c);
    const int lv = effort_level(w);
    if (lv < 0) throw std::invalid_argument("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max");
    const auto & ok = effort_values();
    EffortPick p;
    if (lv == 0) {   // thinking off; pass the template's own word for it when it has one (Qwen4: off)
        p.off = true;
        for (auto & v : ok) if (effort_level(v) == 0) { p.value = v; break; }
        return p;
    }
    int best = -1;
    for (auto & v : ok) {   // the nearest level the template takes; a tie goes to the higher one
        const int l = effort_level(v);
        if (l <= 0) continue;
        if (best < 0 || std::abs(l - lv) < std::abs(best - lv) || (std::abs(l - lv) == std::abs(best - lv) && l > best)) { best = l; p.value = v; }
    }
    return p;
}

bool Text::inkling_chat() const {
    const std::string s = common_chat_templates_source(tmpl_);
    return s.find("<|content_thinking|>") != std::string::npos && s.find("reasoning_effort") != std::string::npos;
}

// end of the JSON value at s[i] (after leading whitespace): one past it, npos if s ends first; *bad: it is malformed
static size_t ink_json_end(const std::string & s, size_t i, bool * bad) {
    *bad = false;
    while (i < s.size() && isspace((unsigned char) s[i])) ++i;
    if (i >= s.size()) return std::string::npos;
    const char c = s[i];
    if (c != '{' && c != '[' && c != '"') {   // a scalar ends at a delimiter, so not at the end of s
        size_t j = i;
        while (j < s.size() && (isalnum((unsigned char) s[j]) || s[j] == '-' || s[j] == '+' || s[j] == '.')) ++j;
        if (j == i) *bad = true;
        return j < s.size() || j == i ? j : std::string::npos;
    }
    int depth = 0;
    bool str = false;
    for (size_t j = i; j < s.size(); ++j) {
        const char x = s[j];
        if (str) {
            if (x == '\\') ++j;
            else if (x == '"') { str = false; if (depth == 0) return j + 1; }
        } else if (x == '"') str = true;
        else if (x == '{' || x == '[') ++depth;
        else if (x == '}' || x == ']') { if (--depth <= 0) { if (depth < 0) *bad = true; return j + 1; } }
    }
    return std::string::npos;
}

// the JSON of one <|content_invoke_tool_json|> block, so far. The call is known once the JSON's "name" is
// (the template writes {"name":"NAME","args":{...}}); from then on it only grows (streaming diffs need that): args
// = the raw args text so far. Returns false while nothing can be said yet (partial) or when the block is no call.
static bool ink_tool_call(const std::string & body, common_chat_tool_call & tc) {
    size_t i = 0;
    auto ws = [&]() { while (i < body.size() && isspace((unsigned char) body[i])) ++i; };
    auto lit = [&](const char * t) {   // 1: matched, 0: body ended inside it, -1: mismatch
        ws();
        for (size_t k = 0; t[k]; ++k, ++i) {
            if (i >= body.size()) return 0;
            if (body[i] != t[k]) return -1;
        }
        return 1;
    };
    if (lit("{") != 1 || lit("\"name\"") != 1 || lit(":") != 1) return false;
    ws();
    bool bad = false;
    const size_t ne = ink_json_end(body, i, &bad);
    if (ne == std::string::npos || bad || body[i] != '"') return false;
    try { tc.name = common_json::parse(body.substr(i, ne - i)).get<std::string>(); } catch (const std::exception &) { return false; }
    i = ne;
    tc.arguments.clear();
    if (lit(",") != 1 || lit("\"args\"") != 1 || lit(":") != 1) return true;   // the name alone, so far
    ws();
    const size_t ae = ink_json_end(body, i, &bad);
    tc.arguments = body.substr(i, ae == std::string::npos ? std::string::npos : ae - i);
    return true;
}

// the whole block, closed, that ink_tool_call could not read (keys in another order, say): the call if the JSON has a
// string "name" and an "args" object, else false
static bool ink_tool_call_any(const std::string & body, common_chat_tool_call & tc) {
    try {
        const common_json j = common_json::parse(body);
        if (!j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
        tc.name = j.at("name").get<std::string>();
        tc.arguments = j.contains("args") ? j.at("args").dump() : "{}";
        return true;
    } catch (const std::exception &) { return false; }
}

common_chat_msg Text::inkling_parse(const std::string & text, bool tools, bool partial, size_t * end_at) {
    if (end_at) *end_at = std::string::npos;
    static const std::string H = "<|message_model|>", TH = "<|content_thinking|>", TX = "<|content_text|>",
                             TJ = "<|content_invoke_tool_json|>", END = "<|end_message|>";
    common_chat_msg m;
    m.role = "assistant";
    enum { OUT, HEAD, THINK, CONTENT, TOOL } st = OUT;
    std::string label, body;   // HEAD: the text after the header; TOOL: the label and the JSON so far
    auto sink = [&](const std::string & s) {
        if (st == THINK) m.reasoning_content += s;
        else if (st == HEAD) label += s;
        else if (st == TOOL) body += s;
        else m.content += s;
    };
    auto close_tool = [&](bool closed) {   // a tool block ends (or the text does, inside one)
        common_chat_tool_call tc;
        if (tools && (ink_tool_call(body, tc) || ((closed || !partial) && ink_tool_call_any(body, tc)))) m.tool_calls.push_back(tc);
        else if (!partial || closed || !tools) m.content += label + TJ + body + (closed ? END : "");   // not a call: as text
        label.clear(); body.clear();
    };
    size_t i = 0;
    while (i < text.size()) {
        const size_t p = text.find("<|", i);
        if (p == std::string::npos) {   // partial: a last '<' may start a control token
            sink(text.substr(i, text.size() - i - (partial && text.back() == '<' ? 1 : 0)));
            break;
        }
        sink(text.substr(i, p - i));
        auto at = [&](const std::string & t) { return text.compare(p, t.size(), t) == 0; };
        if (at(TH) || at(TX) || at(TJ)) {
            const bool tj = at(TJ);
            if (st == TOOL) close_tool(true);   // a block token inside an open tool block: that block is over
            if (!tj) { m.content += label; label.clear(); }   // a name before a thinking or text block: kept as text
            i = p + (at(TH) ? TH.size() : at(TX) ? TX.size() : TJ.size());
            st = at(TH) ? THINK : at(TX) ? CONTENT : TOOL;
        } else if (at(END)) {
            if (st == TOOL) close_tool(true);
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = OUT; i = p + END.size();
            if (end_at) *end_at = i;
        } else if (at(H)) {
            if (st == TOOL) close_tool(true);   // a header inside an open tool block: that block is over
            else if (st == HEAD) { m.content += label; label.clear(); }
            st = HEAD; i = p + H.size();
        } else if (partial && text.find("|>", p) == std::string::npos) {
            break;   // a control token cut off at the end: wait for the rest
        } else { sink("<|"); i = p + 2; }
    }
    if (st == TOOL) close_tool(false);
    else if (st == HEAD && !partial) m.content += label;
    return m;
}

// The rendered prompt is tokenized as one text, as upstream and the model's own tokenizer do, except that a user part
// holding special-token text (an injected <|im_end|>, a <tool_call> pasted into a message) is tokenized on its own as
// plain text, with the runs either side of it tokenized apart. 2.1.3 tokenized every part on its own, so a BPE merge
// across a part's edge never happened: the function name in a tool call of the history read '=' 'bash' where the
// tokenizer gives '=b' 'ash' (checked against the Hugging Face tokenizer, Qwen3.8-Flash-Next). G9_PROMPT_WHOLE=0: every
// part on its own, as before.
// G9_TOK_CACHE (default 16 runs, 0 off): a chat prompt is the conversation so far plus the new turns; reuse tokens of
// a matching prefix up to the last control token at least S bytes before the texts differ (S = longest special token + 1).
// G9_TOK_CACHE_CHECK=1: compare every cached result with whole tokenization.
namespace {
struct TokRun { bool first; std::string text; std::vector<int32_t> toks; };
struct TokCache {
    std::mutex mu;
    const llama_vocab * vocab = nullptr;
    std::list<TokRun> runs;              // most recent first
    std::vector<int32_t> len;            // piece bytes a token (special = true)
    std::vector<uint8_t> ctl;            // control token
    size_t safe = 0;                     // the longest text of a token the pre-split looks for, + 1
    long hits = 0, miss = 0;
};
}
static std::vector<int32_t> tok_cached(const llama_vocab * vocab, const std::string & s, bool first) {
    static const int cap = getenv("G9_TOK_CACHE") ? atoi(getenv("G9_TOK_CACHE")) : 16;
    static const bool check = getenv("G9_TOK_CACHE_CHECK") && atoi(getenv("G9_TOK_CACHE_CHECK")) != 0;
    if (cap <= 0 || llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE || llama_vocab_get_add_eos(vocab) || s.size() < 4096)
        return common_tokenize(vocab, s, first, true);
    static TokCache tc;
    const int b0 = first && llama_vocab_get_add_bos(vocab) ? 1 : 0;   // a BOS first: not in the text
    std::vector<int32_t> head;
    size_t cut = 0;
    {
        std::lock_guard<std::mutex> lk(tc.mu);
        if (tc.vocab != vocab || tc.len.empty()) {
            tc.vocab = vocab;
            tc.runs.clear();
            tc.safe = 0;
            const int n = llama_vocab_n_tokens(vocab);
            tc.len.resize(n); tc.ctl.resize(n);
            for (int id = 0; id < n; ++id) {
                tc.len[id] = (int32_t) common_token_to_piece(vocab, id, true).size();
                const int a = llama_vocab_get_attr(vocab, id);
                tc.ctl[id] = (a & LLAMA_TOKEN_ATTR_CONTROL) ? 1 : 0;
                if (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN))
                    if (const char * x = llama_vocab_get_text(vocab, id)) tc.safe = std::max(tc.safe, strlen(x) + 1);
            }
        }
        auto best = tc.runs.end();
        size_t blcp = 0;
        for (auto it = tc.runs.begin(); it != tc.runs.end(); ++it) {
            if (it->first != first) continue;
            const size_t m = std::min(it->text.size(), s.size());
            if (m <= blcp || memcmp(it->text.data(), s.data(), std::min<size_t>(m, 256)) != 0) continue;
            const size_t l = (size_t) (std::mismatch(s.begin(), s.begin() + m, it->text.begin()).first - s.begin());
            if (l > blcp) { blcp = l; best = it; }
        }
        const size_t SAFE = tc.safe;
        if (best != tc.runs.end() && blcp >= SAFE) {
            const std::vector<int32_t> & t = best->toks;
            size_t off = 0, ci = 0, coff = 0;
            for (size_t i = b0; i < t.size() && off + SAFE <= blcp; off += tc.len[t[i]], ++i)
                if (tc.ctl[t[i]]) { ci = i; coff = off; }
            if (ci > 0 && coff > 0 && memcmp(best->text.data() + coff, common_token_to_piece(vocab, t[ci], true).data(), tc.len[t[ci]]) == 0) {
                head.assign(t.begin(), t.begin() + ci);
                cut = coff;
            }
            tc.runs.splice(tc.runs.begin(), tc.runs, best);
        }
        if (cut) ++tc.hits; else ++tc.miss;
    }
    std::vector<int32_t> out;
    if (cut) {
        out = std::move(head);
        const auto tail = common_tokenize(vocab, s.substr(cut), false, true);
        out.insert(out.end(), tail.begin(), tail.end());
        if (check) {
            auto whole = common_tokenize(vocab, s, first, true);
            if (whole != out) {
                fprintf(stderr, "g9 tok cache: MISMATCH (%zu chars, cut at %zu: %zu tokens vs %zu whole); the whole tokenization is used\n",
                        s.size(), cut, out.size(), whole.size());
                out = std::move(whole);
            } else fprintf(stderr, "g9 tok cache: check ok (%zu chars, %zu tokens, %zu of them reused)\n", s.size(), out.size(), out.size() - tail.size());
        }
    } else out = common_tokenize(vocab, s, first, true);
    // keep the run if its pieces cover its text exactly
    {
        std::lock_guard<std::mutex> lk(tc.mu);
        if (tc.vocab == vocab) {
            size_t sum = 0;
            for (size_t i = b0; i < out.size(); ++i) sum += (size_t) tc.len[out[i]];
            if (sum == s.size()) {
                if (!tc.runs.empty() && tc.runs.front().first == first && s.compare(0, tc.runs.front().text.size(), tc.runs.front().text) == 0 &&
                    tc.runs.front().text.size() <= s.size())
                    tc.runs.pop_front();
                tc.runs.push_front(TokRun{first, s, out});
                while ((int) tc.runs.size() > cap) tc.runs.pop_back();
            }
        }
    }
    return out;
}

std::vector<int32_t> Text::prompt_tokens(const common_chat_params & p) const {
    std::vector<int32_t> out;
    bool first = true;
    prompt_runs(vocab_, p, nullptr, [&](const std::string & s, bool parse, const std::vector<int32_t> * plain) {
        if (plain) {
            if (first && llama_vocab_get_add_bos(vocab_)) out.push_back(llama_vocab_bos(vocab_));
            out.insert(out.end(), plain->begin(), plain->end());
        } else {
            auto t = parse ? tok_cached(vocab_, s, first) : common_tokenize(vocab_, s, first, parse);
            out.insert(out.end(), t.begin(), t.end());
        }
        first = false;
    }, []() {});
    return out;
}

Sampler::Sampler(const SamplerParams & p, int n_vocab)
    : cand_(sizeof(llama_token_data)), n_vocab_(n_vocab) {
    chain_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p.penalties()) {   // first, so greedy / top-k see the penalised logits; accept() feeds it the reply's tokens
        pen_ = true;
        llama_sampler_chain_add(chain_, llama_sampler_init_penalties(n_vocab, p.pen_window(), p.rep_pen,
                                                                     p.freq_pen, p.pres_pen));
    }
    if (p.temp <= 0.f) {
        llama_sampler_chain_add(chain_, llama_sampler_init_greedy());
    } else {
        if (p.top_k > 0) llama_sampler_chain_add(chain_, llama_sampler_init_top_k(p.top_k));
        if (p.top_p < 1.f) llama_sampler_chain_add(chain_, llama_sampler_init_top_p(p.top_p, 1));
        if (p.min_p > 0.f) llama_sampler_chain_add(chain_, llama_sampler_init_min_p(p.min_p, 1));
        llama_sampler_chain_add(chain_, llama_sampler_init_temp(p.temp));
        ctr_ = true;   // the draw itself: draw_ctr
        seed_ = p.seed == 0xFFFFFFFFu ? ((uint64_t) std::random_device{}() << 32 | std::random_device{}()) : p.seed;
    }
    k_need_ = p.temp <= 0.f ? 1 : p.top_k > 0 && p.top_k <= 64 ? p.top_k : 0;
    if (pen_ && k_need_ <= 48 && !getenv("G9_NO_TOPK")) pen_need_ = k_need_;   // topk_try / sample_top
    if (pen_) win_max_ = (size_t) p.pen_window();
    raise_ = win_max_ > 0 && !p.pen_lowers();
    if (getenv("G9_NO_TOPK") || pen_) k_need_ = 0;   // a penalty can drop a top-k token, so the chain needs them all
}

Sampler::Checkpoint::Checkpoint() = default;
Sampler::Checkpoint::~Checkpoint() = default;
Sampler::Checkpoint::Checkpoint(Checkpoint &&) noexcept = default;
Sampler::Checkpoint & Sampler::Checkpoint::operator=(Checkpoint &&) noexcept = default;

Sampler::~Sampler() { drop_checkpoint(); if (chain_) llama_sampler_free(chain_); if (gmr_) llama_sampler_free(gmr_); }

// llama.cpp refuses a grammar with a repeat of more than 2000 as a minimum (a JSON schema's minLength 3000): x{3000,} is written
// as x{2000}x{1000,}, which means the same. A grammar without one comes back as it is.
static std::string split_repeats(const std::string & g) {
    constexpr size_t MAX = 2000, LIMIT = 100000;
    std::string out;
    size_t atom = std::string::npos;      // where the last whole item starts in out
    std::vector<size_t> open;             // the items that open groups start
    for (size_t i = 0; i < g.size();) {
        const char c = g[i];
        if (c == '#') { while (i < g.size() && g[i] != '\n') out += g[i++]; continue; }
        if (c == '"' || c == '[') {
            const char end = c == '"' ? '"' : ']';
            atom = out.size(); out += g[i++];
            while (i < g.size() && g[i] != end) { if (g[i] == '\\' && i + 1 < g.size()) out += g[i++]; out += g[i++]; }
            if (i < g.size()) out += g[i++];
            continue;
        }
        if (c == '(') { open.push_back(out.size()); out += g[i++]; continue; }
        if (c == ')') { if (!open.empty()) { atom = open.back(); open.pop_back(); } out += g[i++]; continue; }
        if (isalnum((unsigned char) c) || c == '-' || c == '_') {
            atom = out.size();
            while (i < g.size() && (isalnum((unsigned char) g[i]) || g[i] == '-' || g[i] == '_')) out += g[i++];
            continue;
        }
        if (c == '{' && atom != std::string::npos) {
            const size_t e = g.find('}', i);
            unsigned long long lo = 0, hi = 0; int n = 0;
            const std::string b = e == std::string::npos ? "" : g.substr(i + 1, e - i - 1);
            const bool range = b.find(',') != std::string::npos;
            const int got = range ? sscanf(b.c_str(), "%llu , %llu%n", &lo, &hi, &n) : sscanf(b.c_str(), "%llu", &lo);
            if (got >= 1 && lo > MAX && lo <= LIMIT && (got < 2 || hi >= lo)) {
                const std::string x = out.substr(atom);
                out.resize(atom);
                for (; lo > MAX; lo -= MAX, hi -= got == 2 ? MAX : 0) out += x + "{2000} ";
                out += x + "{" + std::to_string(lo) + (range ? "," : "") + (got == 2 ? std::to_string(hi) : "") + "}";
                i = e + 1;
                continue;
            }
        }
        out += g[i++];
    }
    return out;
}

bool Sampler::set_tool_grammar(const Text & tx, const common_chat_params & p) {
    if (p.grammar.empty()) return false;
    drop_checkpoint();
    gspec_.reset();
    if (gmr_) { llama_sampler_free(gmr_); gmr_ = nullptr; }
    const std::string grammar = split_repeats(p.grammar);
    if (!p.grammar_lazy) {   // response_format: the whole answer (after any thinking) follows the grammar
        gmr_ = llama_sampler_init_grammar(llama_model_get_vocab(tx.model()), grammar.c_str(), "root");
        if (!gmr_) { fprintf(stderr, "g9: the response_format grammar did not parse: sampling without it\n"); return false; }
    }
    std::vector<std::string> pats;
    std::vector<llama_token> toks;
    for (const auto & t : p.grammar_triggers) {
        if (t.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) { toks.push_back(t.token); continue; }
        if (t.type != COMMON_GRAMMAR_TRIGGER_TYPE_WORD) { pats.push_back(t.value); continue; }
        const auto v = tx.tokenize(t.value, false, true);
        if (v.size() == 1) { toks.push_back(v[0]); continue; }   // a control token has no piece to match as a word
        std::string e;
        for (char c : t.value) { if (strchr(".^$|()*+?[]{}\\", c)) e += '\\'; e += c; }
        pats.push_back(e);
    }
    std::vector<const char *> pc;
    for (auto & s : pats) pc.push_back(s.c_str());
    if (p.grammar_lazy) {
        gmr_ = llama_sampler_init_grammar_lazy_patterns(llama_model_get_vocab(tx.model()), grammar.c_str(), "root",
                                                        pc.data(), pc.size(), toks.data(), toks.size());
        if (!gmr_) { fprintf(stderr, "g9: the tool-call grammar did not parse: sampling without it\n"); return false; }
    }
    auto one = [&](const char * s) { const auto v = tx.tokenize(s, false, true); return v.size() == 1 ? v[0] : -1; };
    // the thinking's tags: the template's own (Mistral: [THINK], ended by [/THINK] or straight by [TOOL_CALLS]), else
    // <think>. Parameters without tags (the server's response_format) take [THINK] when the vocabulary has no <think>.
    std::string open = p.thinking_start_tag;
    std::vector<std::string> close = p.thinking_end_tags;
    if (open.empty() || one(open.c_str()) < 0 ||
        std::none_of(close.begin(), close.end(), [&](const std::string & s) { return one(s.c_str()) >= 0; })) {
        const bool mistral = one("<think>") < 0 && one("[THINK]") >= 0;
        open = mistral ? "[THINK]" : "<think>";
        close = {mistral ? "[/THINK]" : "</think>"};
    }
    // llama.cpp also lists <tool_call> as an end tag of Qwen's thinking; here one inside <think> has always been free text
    // (the model quotes it), so the <think> models keep their one pair
    if (open == "<think>") close = {"</think>"};
    think_start_ = one(open.c_str());
    think_end_.clear(); think_call_.clear();
    const size_t a = p.generation_prompt.rfind(open);
    size_t b = std::string::npos;   // the last end tag in the prompt
    for (const auto & s : close) {
        const int32_t t = one(s.c_str());
        // an end tag that also starts the grammar is the first token of the call
        if (t >= 0) (std::find(toks.begin(), toks.end(), t) != toks.end() ? think_call_ : think_end_).push_back(t);
        const size_t e = p.generation_prompt.rfind(s);
        if (e != std::string::npos && (b == std::string::npos || e > b)) b = e;
    }
    in_think_ = a != std::string::npos && (b == std::string::npos || b < a);   // the template opened the thinking
    // a grammar that is not lazy, after a prompt that neither opened nor closed the thinking: the model may open it
    think_first_ = !p.grammar_lazy && a == std::string::npos && b == std::string::npos && think_start_ >= 0;
    tx_ = &tx;
    xml_ = p.grammar.find("<parameter=") != std::string::npos;
    in_call_ = false;
    if (GrammarSpecCfg::from_env().any()) {
        auto st = std::make_unique<GrammarStepper>();
        auto resolve = [&tx](const std::string & s) -> int32_t {
            const auto v = tx.tokenize(s, false, true);
            return v.size() == 1 ? v[0] : -1;
        };
        if (st->parse(grammar, "root", resolve)) {
            if (p.grammar_lazy) st->set_lazy(toks, pats);
            gspec_ = std::move(st);
        }
    }
    return true;
}

bool Sampler::grammar_forced_draft(std::vector<int32_t> & out, int max_toks, bool * all_unique) const {
    out.clear();
    if (all_unique) *all_unique = false;
    if (!constrained() || !gspec_ || !gspec_->active() || !tx_ || max_toks <= 0) return false;

    const ForcedSpan span = grammar_forced_span(*gspec_, std::min(max_toks * 12, 96), true);
    if (span.forced_token >= 0) {
        if (!allowed(span.forced_token)) return false;
        out.push_back(span.forced_token);
        if (all_unique) *all_unique = span.strict_unique && !think_first_;
        return true;
    }
    if (span.text.empty()) return false;

    llama_sampler * cg = llama_sampler_clone(gmr_);
    if (!cg) return false;

    const Text * tx = tx_;
    auto tok_fn = [tx](const std::string & s) { return tx->tokenize(s, false, true); };
    auto piece_fn = [tx](int32_t tok) { return tx->piece(tok, true); };
    auto check_and_accept = [cg](int32_t tok) -> bool {
        llama_token_data d{tok, 0.f, 0.f};
        llama_token_data_array a{&d, 1, -1, false};
        llama_sampler_apply(cg, &a);
        if (!(d.logit > -INFINITY)) return false;
        try { llama_sampler_accept(cg, tok); }
        catch (const std::exception &) { return false; }
        return true;
    };
    grammar_tokenize_verified_span(span.text, max_toks, tok_fn, piece_fn, check_and_accept, out);
    llama_sampler_free(cg);
    // Multi-token BPE spans can have alternate valid segmentations: keep all_unique=false so callers confirm via verify_n.
    return !out.empty();
}

int Sampler::grammar_filter_draft(int32_t * drafts, int n) const {
    if (n <= 0 || !drafts) return 0;
    if (!constrained()) return n;
    if (drafts[0] < 0 || !allowed(drafts[0])) return 0;
    if (n == 1) return 1;

    llama_sampler * cg = llama_sampler_clone(gmr_);
    if (!cg) return 1;

    bool local_think = in_think_;
    bool local_first = think_first_;
    auto in_vec = [](int32_t tok, const std::vector<int32_t> & v) {
        return std::find(v.begin(), v.end(), tok) != v.end();
    };

    int valid = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = drafts[i];
        if (tok < 0) break;
        if (local_think) {
            ++valid;
            if (in_vec(tok, think_call_)) {
                local_think = false;
                llama_token_data d{tok, 0.f, 0.f};
                llama_token_data_array a{&d, 1, -1, false};
                llama_sampler_apply(cg, &a);
                if (!(d.logit > -INFINITY)) { --valid; break; }
                try { llama_sampler_accept(cg, tok); } catch (const std::exception &) { break; }
            } else if (in_vec(tok, think_end_)) {
                local_think = false;
            }
            if (tx_ && tx_->is_eog(tok)) break;
            continue;
        }
        if (local_first && tok == think_start_) {
            local_think = true;
            local_first = false;
            ++valid;
            if (tx_ && tx_->is_eog(tok)) break;
            continue;
        }
        llama_token_data d{tok, 0.f, 0.f};
        llama_token_data_array a{&d, 1, -1, false};
        llama_sampler_apply(cg, &a);
        if (!(d.logit > -INFINITY)) break;
        local_first = false;
        ++valid;
        if (tx_ && tx_->is_eog(tok)) break;
        try { llama_sampler_accept(cg, tok); }
        catch (const std::exception &) { break; }
    }
    llama_sampler_free(cg);
    return valid;
}

int Sampler::grammar_branch_drafts(std::vector<std::vector<int32_t>> & branches, int max_branches, int max_len) const {
    branches.clear();
    if (!constrained() || !gspec_ || !gspec_->active() || !tx_ || max_branches < 2 || max_len <= 0) return 0;

    const auto raw = grammar_branch_extract(*gspec_, max_branches, std::min(max_len * 12, 64), true);
    if (raw.size() < 2) return 0;

    const Text * tx = tx_;
    auto tok_fn = [tx](const std::string & s) { return tx->tokenize(s, false, true); };
    auto piece_fn = [tx](int32_t tok) { return tx->piece(tok, true); };

    for (const auto & b : raw) {
        std::vector<int32_t> toks;
        if (b.forced_token >= 0) {
            if (allowed(b.forced_token)) toks.push_back(b.forced_token);
        } else if (!b.text.empty()) {
            llama_sampler * cg = llama_sampler_clone(gmr_);
            if (!cg) continue;
            auto check_and_accept = [cg](int32_t tok) -> bool {
                llama_token_data d{tok, 0.f, 0.f};
                llama_token_data_array a{&d, 1, -1, false};
                llama_sampler_apply(cg, &a);
                if (!(d.logit > -INFINITY)) return false;
                try { llama_sampler_accept(cg, tok); }
                catch (const std::exception &) { return false; }
                return true;
            };
            grammar_tokenize_verified_span(b.text, max_len, tok_fn, piece_fn, check_and_accept, toks);
            llama_sampler_free(cg);
        }
        if (toks.empty()) continue;
        if (std::find(branches.begin(), branches.end(), toks) == branches.end()) {
            branches.push_back(std::move(toks));
            if (static_cast<int>(branches.size()) >= max_branches) break;
        }
    }
    return static_cast<int>(branches.size());
}

bool Sampler::allowed(int32_t tok) const {
    if (!constrained()) return true;
    if (think_first_ && tok == think_start_) return true;
    llama_token_data d{tok, 0.f, 0.f};
    llama_token_data_array a{&d, 1, -1, false};
    llama_sampler_apply(gmr_, &a);
    return d.logit > -INFINITY;
}

llama_token_data * Sampler::cand_buf(size_t n) {
    const size_t bytes = sizeof(llama_token_data) * std::max<size_t>(n, 1);
    if (cand_.size() < bytes) cand_.resize(bytes);
    return (llama_token_data *) cand_.data();
}

int Sampler::topk_allowed(const float * logits, int k, int32_t * ids, float * vals) {
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(gmr_, &a);
    auto * end = std::partition(c, c + n_vocab_, [](const llama_token_data & d) { return d.logit > -INFINITY; });
    const int n = (int) std::min<ptrdiff_t>(k, end - c);
    std::partial_sort(c, c + n, end, [](const llama_token_data & x, const llama_token_data & y) { return x.logit > y.logit; });
    for (int i = 0; i < n; ++i) { ids[i] = c[i].id; vals[i] = c[i].logit; }
    return n;
}

int32_t Sampler::sample_allowed(const float * logits, int32_t refused) {
    static const bool full = !getenv("G9_GRAMMAR_FULL") || atoi(getenv("G9_GRAMMAR_FULL")) != 0;
    if (k_need_ > 0 || !full) {
        int32_t ids[64]; float vals[64];
        const int n = topk_allowed(logits, 64, ids, vals);
        return n ? sample_topk(ids, vals, n) : refused;
    }
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(gmr_, &a);
    size_t n = 0;   // in id order, as sample() has them
    for (int i = 0; i < n_vocab_; ++i) if (c[i].logit > -INFINITY) c[n++] = c[i];
    if (!n) return refused;
    a = {c, n, -1, false};
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int32_t Sampler::sample(const float * logits) {
    auto * c = cand_buf((size_t) n_vocab_);
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int32_t Sampler::sample_topk(const int32_t * ids, const float * vals, int k) {
    auto * c = cand_buf((size_t) k);
    for (int i = 0; i < k; ++i) c[i] = {ids[i], vals[i], 0.f};
    llama_token_data_array a{c, (size_t) k, -1, true};   // sorted, largest first
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int Sampler::topk_try(int rows) const {
    if (!pen_need_) return k_need_;
    const int k = std::min({64, 3 * pen_need_ + 13, 512 / std::max(1, rows)});
    return k > pen_need_ ? k : 0;
}

bool Sampler::pen_ids(const int32_t * next, int n, int max, std::vector<int32_t> & ids) const {
    ids.clear();
    if (!raise_) return true;
    if ((int) win_n_.size() + n > max) return false;
    for (const auto & w : win_n_) ids.push_back(w.first);
    for (int i = 0; i < n; ++i) if (std::find(ids.begin(), ids.end(), next[i]) == ids.end()) ids.push_back(next[i]);
    return true;
}

bool Sampler::sample_top(const int32_t * ids, const float * vals, int k, const int32_t * xi, const float * xv, int nx, int32_t & tok) {
    if (!pen_) { tok = sample_topk(ids, vals, k); return true; }
    if (!pen_need_ || k <= pen_need_) return false;
    const float low = vals[k - 1];   // no unlisted token is above
    top_i_.assign(ids, ids + k); top_v_.assign(vals, vals + k);
    for (int i = 0; i < nx; ++i) {
        if (!std::isfinite(xv[i])) return false;
        if (xv[i] < low || (xv[i] == low && std::find(ids, ids + k, xi[i]) == ids + k)) { top_i_.push_back(xi[i]); top_v_.push_back(xv[i]); }
    }
    const int n = (int) top_i_.size();
    auto * c = cand_buf((size_t) n);
    for (int i = 0; i < n; ++i) c[i] = {top_i_[i], top_v_[i], 0.f};
    llama_token_data_array a{c, (size_t) n, -1, false};
    llama_sampler_apply(llama_sampler_chain_get(chain_, 0), &a);   // the penalties alone; it keeps no trace of the call
    pen_v_.resize(n);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(top_v_[i]) || !std::isfinite(c[i].logit)) return false;
        pen_v_[i] = c[i].logit;
    }
    std::partial_sort(pen_v_.begin(), pen_v_.begin() + pen_need_ + 1, pen_v_.end(), std::greater<float>());
    if (!(pen_v_[pen_need_ - 1] > low)) return false;   // the lowest logit kept: above every unlisted token
    for (int i = 0; i < pen_need_; ++i) if (!(pen_v_[i] > pen_v_[i + 1])) return false;   // a tie: top_p's cut depends on the order
    tok = sample_topk(top_i_.data(), top_v_.data(), n);
    return true;
}

static uint64_t mix64(uint64_t x) {   // splitmix64's finaliser
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// u = f(seed, index, attempt) in [0, 1), then the first token, largest logit first (ties: lower id), whose running sum
// of exp(logit - max) passes u times the total. Only the kept tokens' logits and u decide it, not their order in a.
int32_t Sampler::draw_ctr(const llama_token_data_array & a) {
    draw_v_.clear();
    if (draw_v_.capacity() < a.size) draw_v_.reserve(a.size);
    for (size_t i = 0; i < a.size; ++i) if (a.data[i].logit > -INFINITY) draw_v_.push_back({a.data[i].logit, a.data[i].id});
    if (draw_v_.empty()) return a.data[0].id;
    std::sort(draw_v_.begin(), draw_v_.end(), [](const std::pair<float, int32_t> & x, const std::pair<float, int32_t> & y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second; });
    draw_e_.resize(draw_v_.size());
    double tot = 0;
    for (size_t i = 0; i < draw_v_.size(); ++i) { draw_e_[i] = std::exp((double) draw_v_[i].first - (double) draw_v_[0].first); tot += draw_e_[i]; }
    uint64_t x = mix64(seed_ ^ mix64(0x9E3779B97F4A7C15ull * (uint64_t) (pos_ + 1)));
    x = mix64(x + 0xD1B54A32D192ED03ull * (uint64_t) att_++);
    const double u = (double) (x >> 11) * 0x1.0p-53 * tot;
    double cum = 0;
    for (size_t i = 0; i < draw_v_.size(); ++i) { cum += draw_e_[i]; if (u < cum) return draw_v_[i].second; }
    return draw_v_.back().second;
}

bool Sampler::release_if_cut(int32_t wanted) {
    if (!constrained() || !xml_ || !in_call_) return false;   // JSON text may hold a </parameter> too
    static const std::string close = "</parameter>";
    const size_t at = tail_.rfind(close);
    if (at == std::string::npos || tail_.size() - at - close.size() > 24) return false;
    std::string t = tail_.substr(at + close.size()) + tx_->piece(wanted, true);
    t.erase(0, t.find_first_not_of(" \t\r\n"));
    if (t.empty()) return false;
    for (const char * next : {"<parameter=", "</function>", "</tool_call>"}) {
        const std::string n = next;
        if (t.compare(0, std::min(t.size(), n.size()), n, 0, std::min(t.size(), n.size())) == 0) return false;
    }
    fprintf(stderr, "g9: a parameter value holds a </parameter> line: tool-call grammar off for this reply\n");
    if (ck_.on && ck_.released < 0) ck_.released = (int) ck_.toks.size();
    if (ck_.on && !ck_.gmr_kept) { ck_.gmr = gmr_; ck_.gspec = std::move(gspec_); ck_.gmr_kept = true; }   // a rollback brings it back
    else { llama_sampler_free(gmr_); gspec_.reset(); }
    gmr_ = nullptr;
    return true;
}

// G9_PEN_ONCE (default 1): the penalties see each reply token once. 2.1.2 fed it to the chain twice when penalties were
// set (here and at the end), so frequency_penalty acted twice as strong and repeat_last_n covered half the tokens.
// 0: as 2.1.2.
bool Sampler::pen_once() { static const bool on = !getenv("G9_PEN_ONCE") || atoi(getenv("G9_PEN_ONCE")) != 0; return on; }

static size_t rpos(const std::string & s, const char * w) { const size_t p = s.rfind(w); return p == std::string::npos ? 0 : p + 1; }

void Sampler::accept(int32_t tok) {
    if (ck_.on) ck_.toks.push_back(tok);
    if (pen_ && !pen_once()) llama_sampler_accept(chain_, tok);
    if (gmr_) {
        tail_ += tx_->piece(tok, true);
        if (!in_think_ && xml_) {
            const size_t a = std::max(rpos(tail_, "<tool_call>"), rpos(tail_, "<function=")), b = rpos(tail_, "</tool_call>");
            if (a || b) in_call_ = a > b;
        }
        if (tail_.size() > 64) tail_.erase(0, tail_.size() - 64);
        auto in = [tok](const std::vector<int32_t> & v) { return std::find(v.begin(), v.end(), tok) != v.end(); };
        if (in(think_call_)) in_think_ = false;   // [THINK]...[TOOL_CALLS]: ends the thinking and goes to the grammar below
        if (in(think_end_)) { in_think_ = false; tail_.clear(); }   // tags the thinking named open no call
        else if (tok == think_start_) { in_think_ = true; think_first_ = false; }
        else if (!in_think_ && allowed(tok)) {
            think_first_ = false;
            if (ck_.on && !ck_.gmr_kept) {
                ck_.gmr = llama_sampler_clone(gmr_);
                ck_.gspec = gspec_ ? std::make_unique<GrammarStepper>(*gspec_) : nullptr;
                ck_.gmr_kept = true;
            }
            try {
                llama_sampler_accept(gmr_, tok);
                if (gspec_ && !gspec_->accept_token(tok, tx_->piece(tok, true), tx_->is_eog(tok))) gspec_.reset();
            }
            catch (const std::exception & e) { fprintf(stderr, "g9: tool-call grammar dropped: %s\n", e.what()); llama_sampler_free(gmr_); gmr_ = nullptr; gspec_.reset(); }
        }
    }
    llama_sampler_accept(chain_, tok);
    if (win_max_) for (int i = pen_once() ? 1 : 2; i > 0; --i) {
        hist_.push_back(tok); ++win_n_[tok];
        if (hist_.size() <= win_max_) continue;
        const auto it = win_n_.find(hist_[hist_.size() - 1 - win_max_]);
        if (!--it->second) win_n_.erase(it);
    }
    ++pos_;
    att_ = 0;
}

void Sampler::drop_checkpoint() {
    if (ck_.gmr) llama_sampler_free(ck_.gmr);
    ck_ = Checkpoint();
}

void Sampler::checkpoint() {
    drop_checkpoint();
    ck_.on = true;
    ck_.in_think = in_think_; ck_.think_first = think_first_; ck_.in_call = in_call_;
    ck_.n_hist = hist_.size();
    ck_.pos = pos_; ck_.att = att_;
    ck_.tail = tail_;
}

void Sampler::unwind_penalties(size_t n) {
    const size_t e = hist_.size(), W = win_max_;
    if (n >= e) return;
    const size_t a = e > W ? e - W : 0, b = n > W ? n - W : 0;   // where the window starts now, and where it did
    for (size_t i = std::max(a, n); i < e; ++i) {
        const auto it = win_n_.find(hist_[i]);
        if (!--it->second) win_n_.erase(it);
    }
    for (size_t i = b; i < std::min(a, n); ++i) ++win_n_[hist_[i]];   // tokens the undone ones had pushed out
    hist_.resize(n);
    llama_sampler * pen = llama_sampler_chain_get(chain_, 0);
    llama_sampler_reset(pen);
    for (size_t i = b; i < n; ++i) llama_sampler_accept(pen, hist_[i]);
}

void Sampler::rollback(int keep) {
    if (!ck_.on) throw std::logic_error("Sampler::rollback without a checkpoint");
    if (keep < 0 || keep > (int) ck_.toks.size()) throw std::logic_error("Sampler::rollback: more tokens to keep than were accepted since the checkpoint");
    if (keep == (int) ck_.toks.size() && ck_.released < keep) {   // nothing to undo but draws
        att_ = keep ? 0 : ck_.att;
        drop_checkpoint();
        return;
    }
    const std::vector<int32_t> toks(ck_.toks.begin(), ck_.toks.begin() + keep);
    const int released = ck_.released;
    if (win_max_) unwind_penalties(ck_.n_hist);
    if (ck_.gmr_kept) {
        if (gmr_) llama_sampler_free(gmr_);
        gmr_ = ck_.gmr;
        ck_.gmr = nullptr;
        gspec_ = std::move(ck_.gspec);
    }
    in_think_ = ck_.in_think; think_first_ = ck_.think_first; in_call_ = ck_.in_call;
    pos_ = ck_.pos; att_ = ck_.att;
    tail_ = ck_.tail;
    drop_checkpoint();
    for (int i = 0; i < keep; ++i) {
        if (i == released && gmr_) { llama_sampler_free(gmr_); gmr_ = nullptr; gspec_.reset(); }
        accept(toks[i]);
    }
}

} // namespace g9
