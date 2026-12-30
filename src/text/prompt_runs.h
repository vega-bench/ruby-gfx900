// One policy for text and mtmd. Only the consumer decides how to add BOS.
// A media boundary ends a BPE run. Template part boundaries normally do not.
#pragma once
#include "chat.h"
#include "common.h"
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace g9 {
inline bool whole_prompt() {
    static const bool whole = !getenv("G9_PROMPT_WHOLE") || atoi(getenv("G9_PROMPT_WHOLE")) != 0;
    return whole;
}

// whether s holds the text of a control (or unknown) token, the only tokens that parse_special adds to the
// pre-split (user-defined ones are split out either way, llama_vocab::impl::tokenizer_st_partition). Without one the
// two tokenizations are the same, and input of 100K tokens is not tokenized twice more to find that out.
inline bool has_control_text(const llama_vocab * vocab, const std::string & s) {
    static std::mutex mu;
    static const llama_vocab * seen = nullptr;
    static std::shared_ptr<const std::vector<std::string>> texts;
    std::shared_ptr<const std::vector<std::string>> cur;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (seen != vocab || !texts) {
            auto fresh = std::make_shared<std::vector<std::string>>();
            const int n = llama_vocab_n_tokens(vocab);
            for (llama_token id = 0; id < n; ++id) {
                if (!(llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
                const char * t = llama_vocab_get_text(vocab, id);
                if (t && *t) fresh->emplace_back(t);
            }
            texts = std::move(fresh);
            seen = vocab;
        }
        cur = texts;
    }
    for (const auto & t : *cur) if (s.find(t) != std::string::npos) return true;
    return false;
}

// When supplied, plain holds the already computed literal tokens, without BOS.
// The callback consumes them immediately. A null marker denotes a text-only request.
template<class TextFn, class MediaFn>
void prompt_runs(const llama_vocab * vocab, const common_chat_params & p, const std::string * marker,
                 TextFn text, MediaFn media) {
    std::string run;
    auto flush = [&]() {
        if (run.empty()) return;
        text(run, true, nullptr);
        run.clear();
    };
    auto add = [&](const std::string & s, bool input) {
        if (marker && s.empty()) return;
        if (!whole_prompt()) { text(s, !input, nullptr); return; }
        if (!input) { run += s; return; }
        // A literal special token in user input must not be interpreted as template syntax.
        static const bool quick = !getenv("G9_INPUT_QUICK") || atoi(getenv("G9_INPUT_QUICK")) != 0;
        if (quick && !has_control_text(vocab, s)) { run += s; return; }
        const auto plain = common_tokenize(vocab, s, false, false);
        if (plain == common_tokenize(vocab, s, false, true)) { run += s; return; }
        flush();
        text(s, false, &plain);
    };
    for (const auto & part : p.prompt.parts) {
        size_t pos = 0;
        if (marker && !marker->empty()) {
            for (;;) {
                const size_t m = part.text.find(*marker, pos);
                if (m == std::string::npos) break;
                add(part.text.substr(pos, m - pos), part.is_input);
                flush();
                media();
                pos = m + marker->size();
            }
        }
        if (pos) add(part.text.substr(pos), part.is_input);
        else add(part.text, part.is_input);
    }
    flush();
}
} // namespace g9
