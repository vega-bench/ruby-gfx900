#include <random>
#include "text.h"
#include "llama.h"
#include "common.h"
#include "prompt_runs.h"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include "gguf.h"

namespace g9 {

Text::Text(const std::string & path) {
    static bool inited = false;
    if (!inited) { llama_backend_init(); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr); inited = true; }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    // the vendored llama.cpp knows inkling2 but not its looped variant; the vocabulary and template are the same
    // (tokenizer.* keys, no arch prefix), and a vocab-only load reads nothing arch-specific, so load it as inkling2
    std::vector<llama_model_kv_override> ov;
    bool is_nemochonk = false;
    {
        gguf_init_params gp = {true, nullptr};
        if (gguf_context * g = gguf_init_from_file(path.c_str(), gp)) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            const std::string arch = k < 0 ? "" : gguf_get_val_str(g, k);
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
std::vector<int32_t> Text::prompt_tokens(const common_chat_params & p) const {
    std::vector<int32_t> out;
    bool first = true;
    prompt_runs(vocab_, p, nullptr, [&](const std::string & s, bool parse, const std::vector<int32_t> * plain) {
        if (plain) {
            if (first && llama_vocab_get_add_bos(vocab_)) out.push_back(llama_vocab_bos(vocab_));
            out.insert(out.end(), plain->begin(), plain->end());
        } else {
            auto t = common_tokenize(vocab_, s, first, parse);
            out.insert(out.end(), t.begin(), t.end());
        }
        first = false;
    }, []() {});
    return out;
}

Sampler::Sampler(const SamplerParams & p, int n_vocab) : n_vocab_(n_vocab) {
    chain_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (p.penalties()) {   // first, so greedy / top-k see the penalised logits; accept() feeds it the reply's tokens
        pen_ = true;
        llama_sampler_chain_add(chain_, llama_sampler_init_penalties(n_vocab, p.pen_last_n < 0 ? 1 << 16 : p.pen_last_n, p.rep_pen,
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
    cand_.resize(sizeof(llama_token_data) * n_vocab);
    k_need_ = p.temp <= 0.f ? 1 : p.top_k > 0 && p.top_k <= 64 ? p.top_k : 0;
    if (getenv("G9_NO_TOPK") || pen_) k_need_ = 0;   // a penalty can drop a top-k token, so the chain needs them all
}

Sampler::~Sampler() { if (chain_) llama_sampler_free(chain_); if (gmr_) llama_sampler_free(gmr_); }

bool Sampler::set_tool_grammar(const Text & tx, const common_chat_params & p) {
    if (p.grammar.empty()) return false;
    if (!p.grammar_lazy) {   // response_format: the whole answer (after any thinking) follows the grammar
        gmr_ = llama_sampler_init_grammar(llama_model_get_vocab(tx.model()), p.grammar.c_str(), "root");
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
        gmr_ = llama_sampler_init_grammar_lazy_patterns(llama_model_get_vocab(tx.model()), p.grammar.c_str(), "root",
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
    return true;
}

bool Sampler::allowed(int32_t tok) const {
    if (!constrained()) return true;
    if (think_first_ && tok == think_start_) return true;
    llama_token_data d{tok, 0.f, 0.f};
    llama_token_data_array a{&d, 1, -1, false};
    llama_sampler_apply(gmr_, &a);
    return d.logit > -INFINITY;
}

int Sampler::topk_allowed(const float * logits, int k, int32_t * ids, float * vals) {
    auto * c = (llama_token_data *) cand_.data();
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(gmr_, &a);
    auto * end = std::partition(c, c + n_vocab_, [](const llama_token_data & d) { return d.logit > -INFINITY; });
    const int n = (int) std::min<ptrdiff_t>(k, end - c);
    std::partial_sort(c, c + n, end, [](const llama_token_data & x, const llama_token_data & y) { return x.logit > y.logit; });
    for (int i = 0; i < n; ++i) { ids[i] = c[i].id; vals[i] = c[i].logit; }
    return n;
}

int32_t Sampler::sample(const float * logits) {
    auto * c = (llama_token_data *) cand_.data();
    for (int i = 0; i < n_vocab_; ++i) c[i] = {i, logits[i], 0.f};
    llama_token_data_array a{c, (size_t) n_vocab_, -1, false};
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

int32_t Sampler::sample_topk(const int32_t * ids, const float * vals, int k) {
    auto * c = (llama_token_data *) cand_.data();
    for (int i = 0; i < k; ++i) c[i] = {ids[i], vals[i], 0.f};
    llama_token_data_array a{c, (size_t) k, -1, true};   // sorted, largest first
    llama_sampler_apply(chain_, &a);
    return ctr_ ? draw_ctr(a) : a.data[a.selected].id;
}

static uint64_t mix64(uint64_t x) {   // splitmix64's finaliser
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// u = f(seed, index, attempt) in [0, 1), then the first token, largest logit first (ties: lower id), whose running sum
// of exp(logit - max) passes u times the total. Only the kept tokens' logits and u decide it, not their order in a.
int32_t Sampler::draw_ctr(const llama_token_data_array & a) {
    std::vector<std::pair<float, int32_t>> v;
    v.reserve(a.size);
    for (size_t i = 0; i < a.size; ++i) if (a.data[i].logit > -INFINITY) v.push_back({a.data[i].logit, a.data[i].id});
    if (v.empty()) return a.data[0].id;
    std::sort(v.begin(), v.end(), [](const std::pair<float, int32_t> & x, const std::pair<float, int32_t> & y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second; });
    std::vector<double> e(v.size());
    double tot = 0;
    for (size_t i = 0; i < v.size(); ++i) { e[i] = std::exp((double) v[i].first - (double) v[0].first); tot += e[i]; }
    uint64_t x = mix64(seed_ ^ mix64(0x9E3779B97F4A7C15ull * (uint64_t) (pos_ + 1)));
    x = mix64(x + 0xD1B54A32D192ED03ull * (uint64_t) att_++);
    const double u = (double) (x >> 11) * 0x1.0p-53 * tot;
    double cum = 0;
    for (size_t i = 0; i < v.size(); ++i) { cum += e[i]; if (u < cum) return v[i].second; }
    return v.back().second;
}

bool Sampler::release_if_cut(int32_t wanted) {
    if (!constrained()) return false;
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
    llama_sampler_free(gmr_);
    gmr_ = nullptr;
    return true;
}

// G9_PEN_ONCE (default 1): the penalties see each reply token once. 2.1.2 fed it to the chain twice when penalties were
// set (here and at the end), so frequency_penalty acted twice as strong and repeat_last_n covered half the tokens.
// 0: as 2.1.2.
static bool pen_once() { static const bool on = !getenv("G9_PEN_ONCE") || atoi(getenv("G9_PEN_ONCE")) != 0; return on; }

void Sampler::accept(int32_t tok) {
    if (pen_ && !pen_once()) llama_sampler_accept(chain_, tok);
    if (gmr_) {
        tail_ += tx_->piece(tok, true);
        if (tail_.size() > 64) tail_.erase(0, tail_.size() - 64);
        auto in = [tok](const std::vector<int32_t> & v) { return std::find(v.begin(), v.end(), tok) != v.end(); };
        if (in(think_call_)) in_think_ = false;   // [THINK]...[TOOL_CALLS]: ends the thinking and goes to the grammar below
        if (in(think_end_)) in_think_ = false;
        else if (tok == think_start_) { in_think_ = true; think_first_ = false; }
        else if (!in_think_ && allowed(tok)) {
            think_first_ = false;
            try { llama_sampler_accept(gmr_, tok); }
            catch (const std::exception & e) { fprintf(stderr, "g9: tool-call grammar dropped: %s\n", e.what()); llama_sampler_free(gmr_); gmr_ = nullptr; }
        }
    }
    llama_sampler_accept(chain_, tok);
    ++pos_;
    att_ = 0;
}

} // namespace g9
