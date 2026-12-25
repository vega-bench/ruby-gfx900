// Muse Glimmer 1.5 chat format, without Jinja: prompt rendering byte for byte as the GGUF's tokenizer.chat_template
// (17,034 bytes), and a streaming parser for the reply. CPU only, no llama.cpp: nlohmann::ordered_json in, strings out.
//
// The format (not Harmony: there is no <|channel|>, <|end|>, <|call|> or <|return|> token in this vocabulary):
//   <|begin_of_text|><|start|>system<|message|>{system prompt}<|eot|>
//   <|start|>user<|message|>{text}<|eot|>
//   <|start|>assistant to=self<|message|>{reasoning}<|eom|>
//   <|start|>assistant to=commentary<|message|>{text shown before tool calls}<|eom|>
//   <|start|>assistant to=NAME<|message|><atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="P">VALUE</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls><|eom|>            (one call a message; <|eot|> after the turn's last)
//   <|start|>tool NAME<|message|><tool_output name="NAME">\n{result}\n</tool_output><|eot|>
//   <|start|>assistant to=user<|message|>{answer}<|eot|>
// A message is closed by <|eom|> when the next message has the same role, else by <|eot|>. The generation prompt is
// "<|start|>assistant": the model writes the recipient itself (" to=self", " to=commentary", " to=user", " to=TOOL").
// <|eot|> is end-of-generation in llama.cpp's vocab; <|eom|> is not (the model goes on to its next message).
// The system prompt carries "Reasoning strength: N." with N = 8 / 32 / 256 / 512 for low / medium / high / xhigh.
// Images are one <|patch|> token each in the template; the vision side replaces it with <|image_start|> + the image's
// embedding rows + <|image_end|> (llama.cpp mtmd, PROJECTOR_TYPE_MUSE_GLIMMER_1_5).
#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace g9::glimmer {

using json = nlohmann::ordered_json;   // key order matters: tool schemas and call arguments render in insertion order

// ---------------------------------------------------------------- vocabulary (Muse-Glimmer-1.5-30B GGUF, 202,048 tokens)
namespace tok {
constexpr int32_t kBos = 200000;          // <|begin_of_text|>  (tokenizer.ggml.bos_token_id, add_bos_token = true)
constexpr int32_t kEos = 200001;          // <|end_of_text|>    (eos_token_id; EOG)
constexpr int32_t kEom = 200007;          // <|eom|>            end of a message, the turn goes on (NOT EOG)
constexpr int32_t kEot = 200008;          // <|eot|>            end of turn (eot_token_id; EOG)
constexpr int32_t kPad = 200018;          // <|finetune_right_pad|> (padding_token_id)
constexpr int32_t kStart = 200022;        // <|start|>
constexpr int32_t kMessage = 200023;      // <|message|>
constexpr int32_t kImageStart = 200080;   // <|image_start|>
constexpr int32_t kImageEnd = 200081;     // <|image_end|>
constexpr int32_t kVidStart = 200082;     // <|vid_start|>
constexpr int32_t kVidEnd = 200083;       // <|vid_end|>
constexpr int32_t kVidFrameSep = 200087;  // <|vid_frame_separator|>
constexpr int32_t kImage = 200090;        // <|image|>
constexpr int32_t kVideo = 200091;        // <|video|>   the template's placeholder for one video part
constexpr int32_t kPatch = 200092;        // <|patch|>   the template's placeholder for one image part
}  // namespace tok

extern const char * const kBosText;         // "<|begin_of_text|>"
extern const char * const kGenPrompt;       // "<|start|>assistant"
extern const char * const kImagePlaceholder;// "<|patch|>"
extern const char * const kVideoPlaceholder;// "<|video|>"
extern const char * const kImageStartText;  // "<|image_start|>"
extern const char * const kImageEndText;    // "<|image_end|>"
// Strings that end generation besides the EOG tokens: the model opening another role's message. Optional (the parser
// stops reading there anyway); give them to the server's stop list to save the tokens.
const std::vector<std::string> & stop_strings();

// ---------------------------------------------------------------- reasoning effort
enum class Effort { Low, Medium, High, XHigh };   // the template's only values; default xhigh
const char * effort_name(Effort e);                // "low" ...
int effort_strength(Effort e);                      // 8, 32, 256, 512 (the "Reasoning strength: N." line)
struct EffortChoice {
    Effort level = Effort::XHigh;
    bool off = false;   // the client asked for no thinking: the template has no such level (see RenderOptions::no_think)
};
// A client's reasoning_effort / output_config.effort: none|off (off, at low), minimal|low, medium, high, xhigh|max.
// Case-insensitive. Throws std::invalid_argument on anything else (as g9::Text::effort_for).
EffortChoice effort_from_client(const std::string & want);

// ---------------------------------------------------------------- rendering
// Tools sent with defer_loading (Claude Code's ToolSearch). A tool is deferred when its function object (OpenAI shape)
// or the tool itself has "defer_loading": true, or the tool carries g9_not_listed (g9api::anthropic_to_oai).
enum class DeferMode {
    // Left out of the system prompt; the first tool_reference to it in a tool result writes its full definition there
    // (deferred_tool_text). The system prompt then depends only on the eager tools, so loading a tool, or Claude Code
    // adding deferred MCP tools mid-chat, never changes the cached prefix. As Ruby's Qwen4 path (g9api::Deferred).
    Omit,
    // As the template itself (deferred_render_mode = tool_name_and_description): one stub line a deferred tool,
    // '{"name": N, "description": "D [deferred: use tool_search to load full schema]", "defer_loading": true}'.
    // Byte-exact with the template; the prefix changes whenever the set of deferred tools does.
    Stub,
    StubNameOnly,   // deferred_render_mode = tool_name_only
};

struct RenderOptions {
    Effort effort = Effort::XHigh;
    // thinking off (EffortChoice::off): renders at low and, when the request has no tools, ends the generation prompt
    // with " to=user<|message|>" so the reply starts as the answer (give Parser the same prefill). With tools the model
    // must pick its recipient, so only the low strength applies.
    bool no_think = false;
    std::string cutoff_date = "2026-02-28";
    // "Current date: D." The template uses strftime_now('%Y-%m-%d'): nullopt does the same (local time). Note that the
    // date is in the system prompt: a cached prefix is lost at midnight unless the caller pins it. "": no date line.
    std::optional<std::string> current_date;
    DeferMode deferred = DeferMode::Omit;
    bool add_generation_prompt = true;
    bool add_bos = true;   // the template's bos_token; tokenize the prompt with add_special = false, parse_special = true
    json response_format;  // OpenAI response_format; {"type":"json_schema","json_schema":{"schema":{...}}} adds a line
};

struct Rendered {
    std::string prompt;              // the whole prompt, special tokens as text
    std::string generation_prompt;   // the tail of prompt that opens the reply ("<|start|>assistant" or the no_think form)
    std::string prefilled_recipient; // "user" when no_think prefilled the header, else "" (pass to ParseOptions)
    size_t system_end = 0;           // byte offset just past the first system message's <|eot|> (a checkpoint boundary)
    std::vector<json> media;         // the image / video content parts, in the order of their <|patch|> / <|video|>
    std::vector<std::string> deferred_omitted;   // deferred tools left out of the system prompt (DeferMode::Omit)
};

// messages: OpenAI chat messages (role system|developer|user|assistant|tool; content a string, null, or parts
// {type: text|input_text|output_text|image|image_url|input_image|video|video_url|input_video|tool_reference}; assistant
// reasoning_content or reasoning, tool_calls with function.arguments as an object or a JSON string; tool name or
// tool_call_id; optional recipient / end_turn / render_timestamp / timestamp as the template reads them).
// tools: OpenAI tools ({type: function, function: {...}}, bare function objects, or {type: namespace, ...}); null or [].
// Throws std::invalid_argument where the template raises (a tool message with no name and no tool_call_id, tool call
// arguments that are not an object).
Rendered render(const json & messages, const json & tools, const RenderOptions & opt = {});

// The text a tool_reference to a deferred tool becomes (DeferMode::Omit), Glimmer's own schema line:
//   'Loaded tool: NAME\n{"name": N, "description": D, "parameters": {..., "additionalProperties": false}}'
// with_schema false: 'Loaded tool: NAME' only (any later reference to the same tool: the schema is shown once).
// tool: the OpenAI tool, or null when NAME is not among the request's tools. Not escaped: render() escapes it as content.
std::string deferred_tool_text(const std::string & name, const json & tool, bool with_schema = true);

// The template's tojson (Hugging Face's: json.dumps(ensure_ascii=False), ", " and ": " separators, keys in order)
std::string tojson(const json & v);
// The template's esc(): "<|" -> "< |", "<image>" -> "< image>", "<video>" -> "< video>" (no special token can come
// from caller text)
std::string esc(const std::string & s);

// Image splice for prefill: the tokens that replace one <|patch|> (tok::kPatch) for an image of n_rows embedding rows:
// kImageStart, n_rows x row_placeholder, kImageEnd. g9-server writes negative ids per row (its image spans).
std::vector<int32_t> image_tokens(int n_rows, int32_t row_placeholder = -1);
// The token grid of an image (llama.cpp muse_glimmer_grid_size): w x h pixels, patch_hw = patch_size * n_merge,
// at most max_tokens rows (image_max_pixels / patch_area). Returns {grid_w, grid_h}; rows = grid_w * grid_h.
std::pair<int, int> image_grid(int width, int height, int patch_hw, int max_tokens);

// ---------------------------------------------------------------- parsing the reply
struct ToolCall {
    std::string name;        // from <atem:invoke name="...">, else the recipient
    // a JSON object as text, compact ({"a":"b","n":5}); only grows while streaming. Its closing } is written when the
    // call's </atem:invoke> is read and only then: a call the reply was cut off in never becomes valid JSON
    std::string arguments;
    std::string recipient;   // the message header's to=... (usually the same name; "tool" is allowed too)
    bool complete = false;   // </atem:invoke> was read (or it is a closed message to a tool without any ATEM text: no arguments)
};

struct Msg {
    std::string reasoning;   // to=self messages, joined by "\n\n"
    std::string content;     // to=commentary and to=user messages (and a header-less final), joined by "\n\n"
    std::vector<ToolCall> tool_calls;
};

struct ToolCallDelta {
    size_t index = 0;          // into Msg::tool_calls
    std::string name;          // set on the call's first delta only
    std::string arguments;     // what to append to the arguments
};

struct Delta {
    std::string reasoning, content;
    std::vector<ToolCallDelta> tool_calls;
    bool empty() const { return reasoning.empty() && content.empty() && tool_calls.empty(); }
};

struct ParseOptions {
    // the request's tools (the same json as render()): they give each parameter's schema, so a value of a parameter
    // that may be a string stays a string and the others are read as JSON. Null: no tools, a to=TOOL message is text.
    json tools;
    bool parallel_tool_calls = true;   // false: reading stops after the first tool call message
    bool extract_reasoning = true;     // false: to=self text goes to content too
    std::string prefilled_recipient;   // Rendered::prefilled_recipient: the reply starts inside that message's body
};

// Incremental parser over the generated text (pieces with special tokens printed, i.e. token_to_piece(t, true)), which
// starts right after the generation prompt. Pieces may split anything: a special token's text, an ATEM tag, a UTF-8
// character. Text that could still turn out to be a delimiter (a cut-off "<|eo", "</atem:param") or an unfinished
// UTF-8 character is held back until the next piece settles it. Everything emitted is final: reasoning, content and
// each call's arguments only grow, so OpenAI / Anthropic stream deltas can be sent as is. feed() reads a piece once (and a
// few bytes before it), whatever came before: a reply costs its length, not its length squared.
class StreamParser {
public:
    explicit StreamParser(ParseOptions opt = {});
    ~StreamParser();
    StreamParser(StreamParser &&) noexcept;
    StreamParser & operator=(StreamParser &&) noexcept;
    Delta feed(const std::string & piece);
    Delta finish();                      // the end of generation: flushes text held back; an open call stays open (ToolCall::complete)
    const Msg & msg() const;             // all emitted so far
    bool done() const;                   // <|eot|> / <|end_of_text|> read (or another role's message started)
    size_t consumed() const;             // byte offset just past the last message delimiter read; npos: none yet
private:
    struct Impl;
    Impl * p_;
};

// The whole reply (or, partial = true, a streaming prefix: the result then only grows as the text does). end_at: as
// StreamParser::consumed after reading it.
Msg parse(const std::string & text, const ParseOptions & opt = {}, bool partial = false, size_t * end_at = nullptr);

// ---------------------------------------------------------------- grammars (GBNF, root "root")
// They hold from the first token after Rendered::prompt to the end of the reply, so they are never lazy: a grammar literal
// matches a control token's text, and an end-of-generation token (<|eot|>) is allowed where the grammar may end. Reasoning
// (to=self) is free text in all of them.
// A JSON schema as a GBNF grammar with a "root" rule (llama.cpp's json_schema_to_grammar); throws on one it cannot convert.
using SchemaGbnf = std::function<std::string(const json & schema)>;

struct GrammarOptions {
    std::string prefilled_recipient;   // Rendered::prefilled_recipient: the reply starts inside that message's body
    bool required = false;             // tool_choice required: reasoning, then a call; no to=user / to=commentary text
    bool parallel_tool_calls = true;   // false: the reply ends after its first call
};
// response_format: any reasoning, then one to=user message that is JSON of this schema. Throws what to_gbnf throws.
std::string json_grammar(const json & schema, const std::string & prefilled_recipient, const SchemaGbnf & to_gbnf);
// Tools: messages to self, commentary and user, and calls " to=NAME<|message|><atem:function_calls>.." ("tool" is a recipient
// too) of the request's tools only, deferred ones included. A call's parameters come in any order, each at most once and the
// required ones always (a tool of more than 6 parameters: only the required are counted, of more than 6 required: none). A
// parameter that may be a string is free text to </atem:parameter>, any other JSON of its schema (any JSON when to_gbnf
// throws). "": no tool has a name.
std::string tool_grammar(const json & tools, const GrammarOptions & opt, const SchemaGbnf & to_gbnf);
// The grammar of a request: json_grammar when it has a schema (null: none), tool_grammar when it has tools and with_tools
// (G9_TOOL_GRAMMAR), else "" (unconstrained). Throws std::invalid_argument (a 400) for a schema together with tools.
std::string reply_grammar(const json & schema, const json & tools, const GrammarOptions & opt, bool with_tools, const SchemaGbnf & to_gbnf);
// The tool grammar refuses the text `piece` after `reply` (all of it so far). True: a parameter's value itself holds the
// markup (</atem:parameter> with more of the value behind it, or <|eom|> and the like spelled out as plain text), which the
// format cannot carry. Going on with another token would run a silently altered call: give the grammar up for the reply,
// and the call comes out cut off instead (as g9::Sampler::release_if_cut for Qwen).
bool grammar_release(const std::string & reply, const std::string & piece);

// ---------------------------------------------------------------- thinking budget
// Which message the reply is in, token by token from the generation prompt on, and how many tokens it reasoned (to=self
// bodies, all of them together). At `budget` tokens, still inside the reasoning and at the end of a character, due() is set.
class ThinkBudget {
public:
    ThinkBudget() = default;
    ThinkBudget(int budget, const std::string & prefilled_recipient)
        : budget_(budget), in_body_(!prefilled_recipient.empty()), self_(prefilled_recipient == "self") {}
    void feed(int32_t token, const std::string & piece);
    bool in_reasoning() const { return in_body_ && self_; }
    int tokens() const { return n_; }
    bool due() const { return due_; }
    void clear() { budget_ = 0; due_ = false; }   // at most one closing a reply
private:
    int budget_ = 0, n_ = 0;   // budget 0: none
    bool in_body_ = false, self_ = false, due_ = false;
    std::string head_, tail_;  // the open header's text; the last bytes
};
// Reasoning tokens a reply of at most max_new may spend, as the Qwen slots: a quarter of max_new (512 at least, half of it at
// most) is left for the answer, a cap under 128 is left as it is; a client's own budget (> 0) only lowers it. 0: no limit.
int think_budget(int max_new, int client_budget);
// What closes the reasoning at the budget: the sentence, as plain text (tokenize with parse_special = false) ...
std::string think_wrap_text(const std::string & msg);
// ... then the delimiters (parse_special = true): <|eom|><|start|>assistant, and the answer's to=user header unless the
// request has tools, where the model picks its recipient itself.
std::string think_wrap_close(bool tools);

// The verify step of a speculative pass. draw(i): the token row i of the pass gives, taken into the sampler, the grammar and
// the budget; drafts 0 .. a - 1 equal the tokens drawn from the rows before them, and row a's token is `next`. ends(t): t is
// the last to be drawn from this pass (a stop token, the budget reached), so it is `next` even where it equals its draft:
// exactly the state one token a pass leaves. Returns a.
template <class Draw, class Ends>
int verify_drafts(const int32_t * drafts, int nd, Draw && draw, Ends && ends, int32_t & next) {
    for (int a = 0;; ++a) {
        next = draw(a);
        if (a >= nd || next != drafts[a] || ends(next)) return a;
    }
}

}  // namespace g9::glimmer
