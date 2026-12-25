// Text side, all from vendored llama.cpp (CPU): vocabulary/tokenizer, Jinja chat templates, sampler chain.
// The vocab is loaded with vocab_only (no weights); our engine never uses llama.cpp's compute graph.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cstdint>

struct llama_model;
struct llama_vocab;
struct llama_sampler;
struct llama_token_data_array;
struct common_chat_templates;
struct common_chat_templates_deleter;
struct common_chat_params;
struct common_chat_msg;

namespace g9 {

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
    bool penalties() const { return rep_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f; }
};

// a reasoning_effort for a template that reads one (Text::effort_for)
struct EffortPick {
    bool off = false;     // thinking off
    std::string value;    // the value to pass to the template (empty: pass none)
};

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
    mutable std::once_flag effort_once_;
    mutable std::vector<std::string> efforts_;
};

class Sampler {
public:
    Sampler(const SamplerParams & p, int n_vocab);
    ~Sampler();
    int32_t sample(const float * logits);   // host logits, n_vocab
    // K > 0: the chain only needs the K largest logits (greedy: 1, top_k <= 64: top_k), so sample_topk on those
    // gives the same token as sample on all of them. 0: it needs them all.
    int topk_needed() const { return k_need_; }
    int32_t sample_topk(const int32_t * ids, const float * vals, int k);
    void accept(int32_t tok);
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
    bool constrained() const { return gmr_ && !in_think_; }
    bool allowed(int32_t tok) const;
    int topk_allowed(const float * logits, int k, int32_t * ids, float * vals);   // returns how many (<= k)
    // The model wants `wanted`, which the grammar refuses, right after a "</parameter>" line, and it is not on its way
    // to another parameter or the end of the call: the value itself holds that line, and forcing the grammar would run
    // a silently cut-off call. Then the grammar is dropped for the rest of the reply (true), which comes out as text.
    bool release_if_cut(int32_t wanted);
private:
    const Text * tx_ = nullptr;
    std::string tail_;   // the last bytes of the reply
    llama_sampler * gmr_ = nullptr;
    bool in_think_ = false;
    bool think_first_ = false;   // a grammar that is not lazy: <think> is allowed until the first constrained token
    int32_t think_start_ = -1;
    std::vector<int32_t> think_end_;    // tokens that end the thinking (</think>, [/THINK])
    std::vector<int32_t> think_call_;   // ... and are the first token of a call as well (Mistral's [TOOL_CALLS])
    llama_sampler * chain_ = nullptr;
    std::vector<uint8_t> cand_;              // llama_token_data[n_vocab]
    int n_vocab_;
    int k_need_ = 0;
    bool pen_ = false;   // penalties in the chain: accept() feeds it the reply's tokens
    bool ctr_ = false;   // temp > 0: the counter draw ends the chain (no llama dist sampler)
    uint64_t seed_ = 0;
    int64_t pos_ = 0;    // the reply's token index
    int att_ = 0;        // draws at this index (a token the grammar refuses is drawn again)
    int32_t draw_ctr(const llama_token_data_array & a);
};

} // namespace g9
