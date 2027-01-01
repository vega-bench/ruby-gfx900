// Text side, all from vendored llama.cpp (CPU): vocabulary/tokenizer, Jinja chat templates, sampler chain.
// The vocab is loaded with vocab_only (no weights); our engine never uses llama.cpp's compute graph.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>
#include <cstdint>

struct llama_model;
struct llama_vocab;
struct llama_sampler;
struct llama_token_data;
struct llama_token_data_array;
struct common_chat_templates;
struct common_chat_templates_deleter;
struct common_chat_params;
struct common_chat_msg;

namespace g9 {

struct GrammarStepper;

struct ChatMsg {
    std::string role, content;
};

struct SamplerParams {
    float temp = 0.6f;       // <= 0: greedy
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    uint32_t seed = 0xFFFFFFFF;   // LLAMA_DEFAULT_SEED: random
    // penalties on the reply's own tokens (llama.cpp's penalties sampler); the defaults are off
    float rep_pen = 1.0f;    // repeat_penalty: > 1 lowers a token the reply already holds
    float freq_pen = 0.0f;   // frequency_penalty: minus this times how often the reply holds the token
    float pres_pen = 0.0f;   // presence_penalty: minus this once the reply holds the token
    int pen_last_n = 64;     // repeat_last_n: how many of the reply's last tokens count (-1: all)
    int pen_window() const { return pen_last_n < 0 ? 1 << 16 : pen_last_n; }
    bool penalties() const { return rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f; }
    bool pen_lowers() const { return rep_pen >= 1.0f && freq_pen >= 0.0f && pres_pen >= 0.0f; }   // no token goes up
};

// a reasoning_effort for a template that reads one (Text::effort_for)
struct EffortPick {
    bool off = false;     // thinking off
    std::string value;    // the value to pass to the template (empty: pass none)
};

// ---- a chat template and template variables given at run time, for every Text made afterwards. Call before the engine
// loads. What is not set here is read from the environment (G9_CHAT_TEMPLATE_FILE, else G9_CHAT_TEMPLATE;
// G9_CHAT_TEMPLATE_KWARGS), so a flag wins over a variable.
// The template takes the place of the GGUF's own. Two models do not use the GGUF's: Muse Glimmer's prompts are written
// by its own renderer (no Jinja), so an override never applies there, and NemoChonk has a built-in v15 template tied to its
// reply parser, which only a template with the same Mistral tags replaces. In both cases a line on stderr says that
// the override is not used; Text::chat_template_overridden() tells which it was.
// spec: Jinja text, the path of a file that holds it, or "chatml"; is_file: always a path. "" goes back to the model's own.
// Throws runtime_error when the file is missing, unreadable or empty, or spec is none of these.
void set_chat_template_override(const std::string & spec, bool is_file = false);
std::string resolve_chat_template(const std::string & spec, bool is_file = false, std::string * label = nullptr);   // the text; label: for logs
// Default chat_template_kwargs: a JSON object ("" or {}: none), under a request's own. Throws invalid_argument when it is not one,
// enable_thinking is not a boolean, or reasoning_effort neither a string nor a number.
void set_default_template_kwargs(const std::string & json_object);
// name -> JSON text of the value (as common_chat_templates_inputs::chat_template_kwargs). default_: as set, all of them.
// merge_: the defaults with the request's over them, for chat_template_kwargs, without enable_thinking and
// reasoning_effort: those two also steer the reply parser and are mapped per template, so the caller resolves them
// (request first, then default_template_kwargs()) and passes them the usual way.
std::map<std::string, std::string> default_template_kwargs();
std::map<std::string, std::string> merge_template_kwargs(const std::map<std::string, std::string> & request = {});

class Text {
public:
    explicit Text(const std::string & gguf_path);
    ~Text();

    std::vector<int32_t> tokenize(const std::string & s, bool add_special, bool parse_special) const;
    std::string piece(int32_t tok, bool special = false) const;
    bool is_eog(int32_t tok) const;
    int n_vocab() const;

    // render with the model's template; template text may hold special tokens, user content may not.
    // Returns tokens (BOS per the GGUF's add_bos).
    std::vector<int32_t> chat_tokens(const std::vector<ChatMsg> & msgs, bool add_generation_prompt, bool enable_thinking,
                                     std::string * rendered = nullptr) const;

    common_chat_templates * templates() const { return tmpl_; }
    bool chat_template_overridden() const { return !tmpl_label_.empty(); }   // set_chat_template_override's is in use
    const std::string & chat_template_label() const { return tmpl_label_; }  // the file's path, "chatml" or "inline"; "" the model's own
    llama_model * model() const { return model_; }   // vocab only (the vision encoder needs it for the vocab / n_embd)
    common_chat_params chat_params(const std::vector<ChatMsg> & msgs, bool add_generation_prompt, bool enable_thinking) const;
    std::vector<int32_t> prompt_tokens(const common_chat_params & p) const;   // a rendered template's tokens
    // Inkling-family template (Inkling 2 Mini, Caveling): the reply is <|message_model|> blocks of <|content_thinking|> or
    // <|content_text|> closed by <|end_message|> (control tokens: print them with piece(t, true)), and thinking is set by
    // the template's reasoning_effort (none .. max or 0 .. 0.99), not enable_thinking
    bool inkling_chat() const;
    // reasoning_effort for a template that is not Inkling's: the values it takes (probed once by rendering a message with
    // each; Qwen4: xhigh high low off, Qwen3.8: xhigh medium low; empty: the template does not read it), and a client's
    // value (none minimal low medium high xhigh max) mapped to the nearest of them. Throws invalid_argument on any other.
    const std::vector<std::string> & effort_values() const;
    EffortPick effort_for(const std::string & want) const;
    // such a reply (special tokens kept) split into reasoning, content and, with tools, tool calls: the blocks
    // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|> (name from the JSON,
    // arguments = the raw args JSON). partial: the text is a streaming prefix; the result then only grows as the text
    // does (common_chat_msg_diff needs that): a call shows once its name is read, its arguments as they come, a cut-off
    // control token waits. Without tools a tool block stays in the content as text.
    // end_at (optional): set to the byte offset just past the last <|end_message|> the parser consumed (npos: none);
    // the reply-recovery step counts the text up to there as read, so it never re-sends the delimiter
    static common_chat_msg inkling_parse(const std::string & text, bool tools = false, bool partial = false,
                                         size_t * end_at = nullptr);

private:
    llama_model * model_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    common_chat_templates * tmpl_ = nullptr;
    std::string tmpl_label_;
    mutable std::once_flag effort_once_;
    mutable std::vector<std::string> efforts_;
};

class Sampler {
public:
    Sampler(const SamplerParams & p, int n_vocab);
    ~Sampler();
    Sampler(const Sampler &) = delete;
    Sampler & operator=(const Sampler &) = delete;
    int32_t sample(const float * logits);   // host logits, n_vocab
    // K > 0: the chain only needs the K largest logits (greedy: 1, top_k <= 64: top_k), so sample_topk on those
    // gives the same token as sample on all of them. 0: it needs them all.
    int topk_needed() const { return k_need_; }
    int32_t sample_topk(const int32_t * ids, const float * vals, int k);
    // The same with penalties. topk_try(rows): how many of each row's largest logits to fetch (rows x K <= 512, the GPU
    // top-k's limit; without penalties topk_needed(); 0: the full row). sample_top: the token, when those k (largest first)
    // are enough to give sample's; false: sample() on the full row, nothing was drawn. A token that is not listed must
    // keep a logit of at most vals[k - 1]: when the penalised list has enough tokens above that, none is missing.
    // Penalties that raise logits (negative ones) only do it to the window's tokens: pen_ids gives them, with next's (the
    // drafts before the row), and their logits come along as xi / xv. Empty when no logit can go up; false: more than max.
    int topk_try(int rows) const;
    bool pen_ids(const int32_t * next, int n, int max, std::vector<int32_t> & ids) const;
    bool sample_top(const int32_t * ids, const float * vals, int k, const int32_t * xi, const float * xv, int nx, int32_t & tok);
    int pen_count(int32_t tok) const { const auto it = win_n_.find(tok); return it == win_n_.end() ? 0 : it->second; }   // in the window
    static bool pen_once();   // G9_PEN_ONCE
    void accept(int32_t tok);
    // Accepting drafts ahead of time. checkpoint() marks the state; rollback(keep) goes back to it and accepts again only the
    // first `keep` tokens accepted since (0: none), and the next sample() / sample_top() is then bit for bit what it would be
    // had the others never been seen: penalties window, grammar, thinking state and draw counter. Use it where accept()
    // runs ahead of what the reply takes: rejected drafts, or a verify cycle cut short because the thinking reached its
    // budget (the drafts past the cut would stay in the penalties' window and shift every later draw's index).
    // One mark at a time: a new checkpoint() replaces it, rollback() uses it up. It costs nothing without a grammar; with
    // one, the grammar is copied when the first token after the mark reaches it (inside the thinking none does). A verify that
    // draws and accepts row by row, and emits each token before the next draw, needs neither.
    void checkpoint();
    void rollback(int keep = 0);   // throws logic_error without a mark, or when fewer than keep tokens came after it
    int since_checkpoint() const { return ck_.on ? (int) ck_.toks.size() : 0; }
    // Sampled tokens (temp > 0) come from a counter draw: u from (seed, the reply's token index, the attempt at that
    // index) and the token by inverse CDF over the kept tokens, largest logit first. The same seed and logits give the
    // same text whether a request runs alone, with others (slots) or with MTP (whose verify keeps a draft only when it
    // is this draw). accept() moves to the next index; begin_reply() starts the count after any prompt accept()s.
    void begin_reply() { pos_ = 0; att_ = 0; }
    // The template's lazy tool-call grammar (as llama-server): idle until <tool_call> outside the thinking, then only
    // well-formed calls of the request's tools. A picked token is checked with allowed(); a rejected one is picked again
    // over the allowed tokens (topk_allowed on the full logits, then sample_topk). accept() advances the grammar.
    // A grammar that is not lazy (response_format) holds from the first token after any thinking. The thinking's tags are
    // the template's (thinking_start_tag, thinking_end_tags), <think> </think> when it names none.
    bool set_tool_grammar(const Text & tx, const common_chat_params & p);   // false: no grammar, or it did not parse
    bool has_grammar() const { return gmr_ != nullptr; }
    bool constrained() const { return gmr_ && !in_think_; }
    bool allowed(int32_t tok) const;
    // Wave 24 Track B: deterministic grammar forced-span drafting, draft filtering, and finite branch extraction.
    // Forced multi-token BPE spans are returned as speculative drafts (all_unique=false) for lossless verify_n;
    // all_unique is set true ONLY when mathematically proven single-token (e.g. <[token_id]>).
    bool grammar_forced_draft(std::vector<int32_t> & out, int max_toks, bool * all_unique = nullptr) const;
    int grammar_filter_draft(int32_t * drafts, int n) const;
    int grammar_branch_drafts(std::vector<std::vector<int32_t>> & branches, int max_branches, int max_len) const;
    int topk_allowed(const float * logits, int k, int32_t * ids, float * vals);   // returns how many (<= k)
    // After a refusal: the sampler's pick over every token the grammar allows; `refused` when it allows none. Without
    // penalties and with a top_k of 64 or less the 64 largest are enough. G9_GRAMMAR_FULL=0: always those 64.
    int32_t sample_allowed(const float * logits, int32_t refused);
    // The model wants `wanted`, which the grammar refuses, right after a "</parameter>" line, and it is not on its way
    // to another parameter or the end of the call: the value itself holds that line, and forcing the grammar would run
    // a silently cut-off call. Then the grammar is dropped for the rest of the reply (true), which comes out as text.
    bool release_if_cut(int32_t wanted);
private:
    const Text * tx_ = nullptr;
    std::string tail_;   // the last bytes of the reply
    bool xml_ = false, in_call_ = false;   // the grammar has XML tool calls (Qwen's); the reply is inside one
    llama_sampler * gmr_ = nullptr;
    std::unique_ptr<GrammarStepper> gspec_;   // pure-C++17 GBNF stepper, active only when G9_GRAMMAR_JUMP/FILTER/BRANCH is enabled
    bool in_think_ = false;
    bool think_first_ = false;   // a grammar that is not lazy: <think> is allowed until the first constrained token
    int32_t think_start_ = -1;
    std::vector<int32_t> think_end_;    // tokens that end the thinking (</think>, [/THINK])
    std::vector<int32_t> think_call_;   // ... and are the first token of a call as well (Mistral's [TOOL_CALLS])
    llama_sampler * chain_ = nullptr;
    std::vector<uint8_t> cand_;              // llama_token_data[], grown on demand
    llama_token_data * cand_buf(size_t n);
    std::vector<std::pair<float, int32_t>> draw_v_;   // draw_ctr scratch, reused across tokens
    std::vector<double> draw_e_;
    int n_vocab_;
    int k_need_ = 0;
    int pen_need_ = 0;     // with penalties: how many tokens the rest of the chain needs (0: all of them)
    bool raise_ = false;   // a penalty can raise a logit
    size_t win_max_ = 0;   // the penalties' window, as the chain's own: its tokens in order, and how often each
    std::vector<int32_t> hist_;                 // every token the penalties were fed; the window is its last win_max_
    std::unordered_map<int32_t, int> win_n_;
    std::vector<int32_t> top_i_;
    std::vector<float> top_v_, pen_v_;
    bool pen_ = false;   // penalties in the chain: accept() feeds it the reply's tokens
    bool ctr_ = false;   // temp > 0: the counter draw ends the chain (no llama dist sampler)
    uint64_t seed_ = 0;
    int64_t pos_ = 0;    // the reply's token index
    int att_ = 0;        // draws at this index (a token the grammar refuses is drawn again)
    int32_t draw_ctr(const llama_token_data_array & a);
    struct Checkpoint {
        bool on = false, in_think = false, think_first = false, in_call = false;
        std::vector<int32_t> toks;   // accepted since
        size_t n_hist = 0;
        int64_t pos = 0;
        int att = 0;
        std::string tail;
        llama_sampler * gmr = nullptr;   // the grammar at the mark, once it has changed since (gmr_kept)
        std::unique_ptr<GrammarStepper> gspec;
        bool gmr_kept = false;
        int released = -1;               // release_if_cut dropped the grammar before this one of toks
        Checkpoint();
        ~Checkpoint();
        Checkpoint(Checkpoint &&) noexcept;
        Checkpoint & operator=(Checkpoint &&) noexcept;
    } ck_;
    void drop_checkpoint();
    void unwind_penalties(size_t n);     // hist_ back to its first n tokens
};

} // namespace g9
