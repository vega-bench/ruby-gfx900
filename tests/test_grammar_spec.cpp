// Wave 24 Track B standalone C++17 unit tests & micro-benchmark for Grammar Jump-Forward,
// Grammar-Guided Speculative Drafting, Finite Branch Extraction, and Token-Tree Trie Builder.
//
// Compile & run on macOS/Linux (zero libllama dependency):
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/text -Itools tests/test_grammar_spec.cpp -o /tmp/test_grammar_spec && /tmp/test_grammar_spec
//   clang++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -Isrc/text -Itools tests/test_grammar_spec.cpp -o /tmp/test_grammar_spec_asan && /tmp/test_grammar_spec_asan

#include "grammar_spec.h"
#include "g9-grammar-spec.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using namespace g9;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

// ---------------------------------------------------------------- tiny mock BPE vocab for standalone tests

struct MockVocab {
    std::vector<std::string> id_to_piece;
    std::unordered_map<std::string, int32_t> piece_to_id;
    int32_t eog_id = 0;
    bool inject_sp_space = false;   // simulate SentencePiece leading-space quirk

    MockVocab() {
        add("<|eog|>");
        eog_id = 0;
        // Common multi-char BPE tokens
        const char * multi[] = {
            "{\"", "\": \"", "\":\"", "\", \"", "\",\"", "\"}", "}", "{",
            "\": ", ", \"", "name", "age", "path", "content", "true", "false",
            "read_file", "read_dir", "write_file", "edit_file", "bash",
            "<tool_call>", "</tool_call>", "<function=", "</function>",
            "<parameter=", "</parameter>", "\n", " ", "  ", "\n  ",
            "[TOOL_CALLS]", "[ARGS]",
            "<atem:function_calls>", "</atem:function_calls>",
            "<atem:invoke name=\"", "<atem:parameter name=\"", "</atem:parameter>", "</atem:invoke>",
            "Alice", "Bob", "30", "42", "foo", "bar", "bogus"
        };
        for (const char * s : multi) add(s);
        // Add all single printable ASCII + whitespace bytes so any ASCII text tokenizes cleanly
        for (int c = 1; c < 128; ++c) add(std::string(1, static_cast<char>(c)));
    }

    int32_t add(const std::string & s) {
        auto it = piece_to_id.find(s);
        if (it != piece_to_id.end()) return it->second;
        const int32_t id = static_cast<int32_t>(id_to_piece.size());
        id_to_piece.push_back(s);
        piece_to_id[s] = id;
        return id;
    }

    int32_t id(const std::string & s) const {
        auto it = piece_to_id.find(s);
        return it == piece_to_id.end() ? -1 : it->second;
    }

    std::string piece(int32_t tok) const {
        if (tok < 0 || static_cast<size_t>(tok) >= id_to_piece.size()) return "";
        return id_to_piece[static_cast<size_t>(tok)];
    }

    bool is_eog(int32_t tok) const { return tok == eog_id; }

    // Greedy longest-match tokenizer
    std::vector<int32_t> tokenize(const std::string & raw) const {
        std::string s = raw;
        if (inject_sp_space && !s.empty() && s[0] != ' ' && s[0] != '\n') {
            s = " " + s;
        }
        std::vector<int32_t> out;
        size_t i = 0;
        while (i < s.size()) {
            size_t best_len = 0;
            int32_t best_id = -1;
            const size_t max_l = std::min<size_t>(32, s.size() - i);
            for (size_t l = max_l; l >= 1; --l) {
                auto it = piece_to_id.find(s.substr(i, l));
                if (it != piece_to_id.end()) {
                    best_len = l;
                    best_id  = it->second;
                    break;
                }
            }
            if (best_id < 0) break;
            out.push_back(best_id);
            i += best_len;
        }
        return out;
    }
};

// ---------------------------------------------------------------- test 1: env config & server policy helpers

static void test_env_config() {
    unsetenv("G9_GRAMMAR_JUMP");
    unsetenv("G9_GRAMMAR_JUMP_MAX");
    unsetenv("G9_GRAMMAR_FILTER");
    unsetenv("G9_GRAMMAR_BRANCH");

    const GrammarSpecCfg def = GrammarSpecCfg::from_env();
    CHECK(!def.jump && !def.filter && !def.branch && !def.any(), "default env config is all opt-in off");
    CHECK(def.jump_max == 12, "default G9_GRAMMAR_JUMP_MAX is 12");
    CHECK(!g9_grammar_allow_spec(true, false, def), "non-lazy grammar disables spec when flags off");
    CHECK(g9_grammar_allow_spec(true, true, def), "lazy grammar keeps spec when flags off");
    CHECK(g9_grammar_allow_spec(false, false, def), "no grammar keeps spec");

    setenv("G9_GRAMMAR_JUMP", "1", 1);
    setenv("G9_GRAMMAR_JUMP_MAX", "99", 1);
    setenv("G9_GRAMMAR_FILTER", "1", 1);
    setenv("G9_GRAMMAR_BRANCH", "1", 1);
    const GrammarSpecCfg on = GrammarSpecCfg::from_env();
    CHECK(on.jump && on.filter && on.branch && on.any(), "env flags enabled");
    CHECK(on.jump_max == 15, "G9_GRAMMAR_JUMP_MAX clamps upper bound to 15");
    CHECK(g9_grammar_allow_spec(true, false, on), "non-lazy grammar re-enables spec when jump/filter on");

    setenv("G9_GRAMMAR_JUMP_MAX", "0", 1);
    CHECK(GrammarSpecCfg::from_env().jump_max == 1, "G9_GRAMMAR_JUMP_MAX clamps lower bound to 1");

    unsetenv("G9_GRAMMAR_JUMP");
    unsetenv("G9_GRAMMAR_JUMP_MAX");
    unsetenv("G9_GRAMMAR_FILTER");
    unsetenv("G9_GRAMMAR_BRANCH");
}

// ---------------------------------------------------------------- test 2: JSON schema GBNFs (exact llama.cpp format)

static const char * k_json_schema_gbnf = R"GBNF(
space ::= | " " | "\n"{1,2} [ \t]{0,20}
char ::= [^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})
string ::= "\"" char* "\""
integral-part ::= [0] | [1-9] [0-9]*
integer ::= ("-"? integral-part)
boolean ::= ("true" | "false")
role-enum ::= ("\"read_file\"" | "\"write_file\"" | "\"edit_file\"" | "\"bash\"")
inner-obj ::= "{" space "\"ok\"" space ":" space boolean space "}"
tags-arr ::= "[" space string ("," space string)* space "]"
root ::= "{" space "\"name\"" space ":" space string "," space "\"age\"" space ":" space integer "," space "\"tool\"" space ":" space role-enum "," space "\"meta\"" space ":" space inner-obj "," space "\"tags\"" space ":" space tags-arr space "}"
)GBNF";

static void test_json_schema_gbnf() {
    GrammarStepper st;
    CHECK(st.parse(k_json_schema_gbnf), "JSON schema GBNF parses");
    CHECK(st.active(), "JSON schema stepper is active immediately");
    CHECK(!st.allows_eog(), "EOG disallowed at JSON root");

    // Strict mode (no optional-ws bridging): only "{" is strictly forced before `space`
    const ForcedSpan s_strict = grammar_forced_span(st, 64, false);
    CHECK(s_strict.text == "{" && s_strict.strict_unique && !s_strict.crossed_opt_ws,
          "strict forced span stops cleanly before optional JSON space");

    // Speculative forced-span mode (bridges optional `space`): collapses `{"name": "`
    const ForcedSpan s0 = grammar_forced_span(st, 64, true);
    CHECK(s0.text == "{\"name\": \"", "JSON root forced span collapses '{\"name\": \"'");
    CHECK(!s0.strict_unique && s0.crossed_opt_ws, "bridged span marks strict_unique=false, crossed_opt_ws=true");

    // Accept the forced prefix and a string value
    CHECK(st.accept_str("{\"name\": \"Alice\""), "accept name field");

    // Next forced span: `, "age":` (note: stops BEFORE trailing space before free integer for clean BPE!)
    const ForcedSpan s1 = grammar_forced_span(st, 64, true);
    CHECK(s1.text == ", \"age\":", "JSON after string collapses ', \"age\":' without dangling trailing space");

    CHECK(st.accept_str(", \"age\": 30"), "accept age field");
    // Soundness check: after "30", [0-9]* may still continue the integer (e.g. "305"), so nothing is forced yet!
    CHECK(grammar_forced_span(st, 64, true).steps == 0,
          "soundness: after integer digits, nothing is forced because [0-9]* may continue");

    // Once ',' closes the integer, forced span collapses ` "tool": "` (all 4 enum items start with `"`)!
    CHECK(st.accept_str(","), "accept comma closing integer");
    const ForcedSpan s2 = grammar_forced_span(st, 64, true);
    CHECK(s2.text == " \"tool\": \"", "JSON after comma before enum string collapses ' \"tool\": \"'");
    CHECK(st.accept_str(s2.text), "accept tool key prefix");

    // Branch extraction at enum value!
    const auto branches = grammar_branch_extract(st, 4, 32, true);
    CHECK(branches.size() == 4, "JSON 4-way enum extracts 4 branches");
    auto has_branch = [&](const std::string & prefix) {
        for (const auto & b : branches) {
            if (b.text.compare(0, prefix.size(), prefix) == 0) return true;
        }
        return false;
    };
    CHECK(has_branch("read_file\"") && has_branch("write_file\"") && has_branch("edit_file\"") && has_branch("bash\""),
          "JSON enum branches cover all 4 tool names");

    CHECK(st.accept_str("read_file\""), "accept enum value");

    // Nested object forced span: `, "meta": {"ok":`
    const ForcedSpan s3 = grammar_forced_span(st, 64, true);
    CHECK(s3.text == ", \"meta\": {\"ok\":", "JSON nested object collapses ', \"meta\": {\"ok\":'");
    CHECK(st.accept_str(s3.text), "accept nested object prefix");

    // Boolean branch extraction after `space`: ` true` / ` false`
    const auto bool_br = grammar_branch_extract(st, 4, 32, true);
    CHECK(bool_br.size() == 2, "JSON boolean extracts 2 branches");
    CHECK(bool_br.size() == 2 &&
          (bool_br[0].text.find("true") != std::string::npos || bool_br[1].text.find("true") != std::string::npos) &&
          (bool_br[0].text.find("false") != std::string::npos || bool_br[1].text.find("false") != std::string::npos),
          "JSON boolean branches include true and false");

    CHECK(st.accept_str(" true"), "accept boolean");

    // Close nested obj + open array + first string quote: `}, "tags": ["`
    const ForcedSpan s4 = grammar_forced_span(st, 64, true);
    CHECK(s4.text == "}, \"tags\": [\"", "JSON nested close + array open collapses '}, \"tags\": [\"'");
    CHECK(st.accept_str(s4.text + "a\""), "accept first array element");

    // After first array element: either `,` or `]` -> branch extraction yields 2 branches!
    const auto arr_br = grammar_branch_extract(st, 4, 32, true);
    CHECK(arr_br.size() == 2, "JSON array continuation extracts 2 branches (',' vs ']')");

    CHECK(st.accept_str("]}"), "close array and root object");
    CHECK(st.allows_eog(), "EOG allowed after complete JSON object");
    CHECK(grammar_forced_span(st, 64, true).steps == 0, "no forced span once EOG is allowed");
}

// ---------------------------------------------------------------- test 3: adaptive whitespace learning (compact & pretty JSON)

static void test_adaptive_ws_learning() {
    // Compact JSON model: `{"name":"Alice","age":30,"tool":"read_file","meta":{"ok":true}}`
    {
        GrammarStepper st;
        CHECK(st.parse(k_json_schema_gbnf), "compact JSON parse");
        CHECK(st.accept_str("{\"name\":\"Alice\""), "accept compact JSON first field");
        const ForcedSpan s = grammar_forced_span(st, 64, true);
        CHECK(s.text == ", \"age\":", "before seeing comma, default comma ws is space");
        CHECK(st.accept_str(",\"age\":30,\"tool\":\"read_file\""), "accept compact comma+colon");
        const ForcedSpan s2 = grammar_forced_span(st, 64, true);
        CHECK(s2.text == ",\"meta\":{\"ok\":", "learned compact style: emits ',\"meta\":{\"ok\":' without spaces");
    }
    // Pretty-printed JSON model: `{\n  "name": "Alice",\n  "age": 30,\n  "tool": "read_file", ...`
    {
        GrammarStepper st;
        CHECK(st.parse(k_json_schema_gbnf), "pretty JSON parse");
        CHECK(st.accept_str("{\n  \"name\": \"Alice\",\n  \"age\": 30,\n  \"tool\": \"read_file\""), "accept pretty-printed fields");
        const ForcedSpan s = grammar_forced_span(st, 64, true);
        CHECK(s.text == ",\n  \"meta\": {\n  \"ok\":", "learned pretty-printed style: emits ',\\n  \"meta\": {\\n  \"ok\":'");
    }
}

// ---------------------------------------------------------------- test 4: prefix-sharing branches & budget caps

static void test_prefix_sharing_branches() {
    const char * g3 = R"GBNF(
root ::= ("read_file" | "read_dir" | "write_file")
)GBNF";
    GrammarStepper st;
    CHECK(st.parse(g3), "prefix-sharing grammar parses");
    const auto br = grammar_branch_extract(st, 4, 32, true);
    CHECK(br.size() == 3, "prefix-sharing 3-way enum splits into all 3 leaves");

    const char * g5 = R"GBNF(
root ::= ("read_file" | "read_dir" | "write_file" | "edit_file" | "bash")
)GBNF";
    GrammarStepper st5;
    CHECK(st5.parse(g5), "5-way prefix-sharing grammar parses");
    // With max_branches = 4 and 4 distinct first chars ('r','w','e','b'), 'r' keeps common prefix "read_"
    // so total leaves stays == 4 instead of overflowing!
    const auto br4 = grammar_branch_extract(st5, 4, 32, true);
    CHECK(br4.size() == 4, "5-way enum with max_branches=4 keeps 'read_' prefix to stay within budget");
    bool found_read_prefix = false;
    for (const auto & b : br4) {
        if (b.text == "read_") found_read_prefix = true;
    }
    CHECK(found_read_prefix, "capped sub-branch preserves common prefix 'read_'");
}

// ---------------------------------------------------------------- test 5: Qwen XML tool-call GBNF (lazy + multi-tool + single-tool)

static const char * k_qwen_xml_multi = R"GBNF(
val ::= [^<]+
tc-read ::= "read_file>\n<parameter=path>\n" val "\n</parameter>\n</function>\n</tool_call>"
tc-write ::= "write_file>\n<parameter=path>\n" val "\n</parameter>\n<parameter=content>\n" val "\n</parameter>\n</function>\n</tool_call>"
tc-edit ::= "edit_file>\n<parameter=path>\n" val "\n</parameter>\n</function>\n</tool_call>"
tc-bash ::= "bash>\n<parameter=command>\n" val "\n</parameter>\n</function>\n</tool_call>"
root ::= "<tool_call>\n<function=" (tc-read | tc-write | tc-edit | tc-bash)
)GBNF";

static const char * k_qwen_xml_single = R"GBNF(
val ::= [^<]+
root ::= "<tool_call>\n<function=bash>\n<parameter=command>\n" val "\n</parameter>\n</function>\n</tool_call>"
)GBNF";

static void test_qwen_xml_gbnf() {
    MockVocab v;
    // Lazy multi-tool Qwen XML
    {
        GrammarStepper st;
        CHECK(st.parse(k_qwen_xml_multi), "Qwen XML multi-tool GBNF parses");
        st.set_lazy({v.id("<tool_call>")}, {});
        CHECK(!st.active(), "lazy grammar inactive before <tool_call>");
        CHECK(grammar_forced_span(st, 64, true).steps == 0, "no forced span before trigger");

        // Free prose before trigger
        CHECK(st.accept_token(v.id("foo"), "foo"), "free token before trigger accepted");
        CHECK(!st.active(), "still awaiting trigger");

        // Trigger token activates grammar!
        CHECK(st.accept_token(v.id("<tool_call>"), "<tool_call>"), "trigger token accepted");
        CHECK(st.active(), "grammar active after <tool_call>");

        const ForcedSpan s = grammar_forced_span(st, 64, true);
        CHECK(s.text == "\n<function=" && s.strict_unique, "Qwen XML forces exact '\\n<function=' strictly");
        CHECK(st.accept_str(s.text), "accept \\n<function=");

        // Finite branch extraction yields all 4 tool invocations with their forced parameter headers!
        const auto br = grammar_branch_extract(st, 4, 48, true);
        CHECK(br.size() == 4, "Qwen XML extracts 4 tool branches");
        bool has_bash_full = false;
        for (const auto & b : br) {
            if (b.text == "bash>\n<parameter=command>\n") has_bash_full = true;
        }
        CHECK(has_bash_full, "Qwen XML bash branch carries full forced header 'bash>\\n<parameter=command>\\n'");

        // Walk write_file into second parameter
        CHECK(st.accept_str("write_file>\n<parameter=path>\nfoo.txt\n</parameter>"), "accept first param");
        const ForcedSpan s_next = grammar_forced_span(st, 64, true);
        CHECK(s_next.text == "\n<parameter=content>\n" && s_next.strict_unique,
              "Qwen XML collapses '\\n<parameter=content>\\n' between parameters");
        CHECK(st.accept_str(s_next.text + "hello\n</parameter>"), "accept second param");
        const ForcedSpan s_end = grammar_forced_span(st, 64, true);
        CHECK(s_end.text == "\n</function>\n</tool_call>" && s_end.strict_unique,
              "Qwen XML collapses '\\n</function>\\n</tool_call>' at end");
    }

    // Single-tool Qwen XML: collapses the entire header in ONE span!
    {
        GrammarStepper st;
        CHECK(st.parse(k_qwen_xml_single), "Qwen XML single-tool parses");
        CHECK(st.accept_str("<tool_call>"), "accept <tool_call>");
        const ForcedSpan s = grammar_forced_span(st, 64, true);
        CHECK(s.text == "\n<function=bash>\n<parameter=command>\n" && s.strict_unique,
              "single-tool Qwen XML collapses entire function+parameter header strictly");
    }
}

// ---------------------------------------------------------------- test 6: Glimmer ATEM & NemoChonk Mistral v15 GBNFs

static void test_glimmer_and_nemochonk_gbnf() {
    // Glimmer ATEM tool-call grammar (matching src/text/glimmer_chat.cpp)
    const char * glimmer_atem = R"GBNF(
ws ::= [ \t\n]*
value ::= [^<]+
close ::= "</atem:invoke>" ws "</atem:function_calls>"
open ::= "<atem:function_calls>" ws "<atem:invoke name=\""
inv0-p0 ::= "<atem:parameter name=\"command\">" value "</atem:parameter>" ws
inv0 ::= "bash\">" ws inv0-p0 close
root ::= " to=tool<|message|>" open inv0
)GBNF";
    {
        GrammarStepper st;
        CHECK(st.parse(glimmer_atem), "Glimmer ATEM GBNF parses");
        const ForcedSpan s0 = grammar_forced_span(st, 128, true);
        CHECK(s0.text == " to=tool<|message|><atem:function_calls><atem:invoke name=\"bash\"><atem:parameter name=\"command\">",
              "Glimmer ATEM collapses full header across optional ws");
        CHECK(st.accept_str(" to=tool<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">ls</atem:parameter>"),
              "Glimmer ATEM accepts call body");
        const ForcedSpan s1 = grammar_forced_span(st, 64, true);
        CHECK(s1.text == "</atem:invoke></atem:function_calls>",
              "Glimmer ATEM collapses closing invoke + function_calls tags");
    }

    // NemoChonk Mistral v15 with control token literals <[id]> and <token_name>
    MockVocab v;
    const int32_t tok_tc   = v.id("[TOOL_CALLS]");
    const int32_t tok_args = v.id("[ARGS]");
    const std::string nemo_gbnf =
        "space ::= | \" \"\n"
        "string ::= \"\\\"\" [^\"\\\\]* \"\\\"\"\n"
        "args-read ::= \"{\" space \"\\\"path\\\"\" space \":\" space string space \"}\"\n"
        "root ::= <[" + std::to_string(tok_tc) + "]> \"read_file\" <[ARGS]> args-read\n";

    // Use <[id]> for both and also test <token> resolver
    const std::string nemo_gbnf_resolved =
        "space ::= | \" \"\n"
        "string ::= \"\\\"\" [^\"\\\\]* \"\\\"\"\n"
        "args-read ::= \"{\" space \"\\\"path\\\"\" space \":\" space string space \"}\"\n"
        "root ::= <[" + std::to_string(tok_tc) + "]> \"read_file\" <" + "[ARGS]" + "> args-read\n";
    (void) nemo_gbnf;

    GrammarStepper st;
    auto resolver = [&](const std::string & s) -> int32_t {
        // strip outer < and > for mock lookup
        if (s.size() >= 2 && s.front() == '<' && s.back() == '>') {
            return v.id(s.substr(1, s.size() - 2));
        }
        return -1;
    };
    CHECK(st.parse(nemo_gbnf_resolved, "root", resolver), "NemoChonk Mistral v15 GBNF with <[id]> and <token> parses");

    // Step 1: exact control token [TOOL_CALLS] is strictly unique!
    const ForcedSpan f0 = grammar_forced_span(st, 64, true);
    CHECK(f0.forced_token == tok_tc && f0.strict_unique && f0.text.empty(),
          "NemoChonk forces exact [TOOL_CALLS] control token strictly");
    CHECK(!st.allows_token(v.id("foo"), "foo"), "NemoChonk rejects non-[TOOL_CALLS] token");
    CHECK(st.allows_token(tok_tc, "[TOOL_CALLS]"), "NemoChonk allows [TOOL_CALLS]");
    CHECK(st.accept_token(tok_tc, "[TOOL_CALLS]"), "NemoChonk accepts [TOOL_CALLS]");

    // Step 2: tool name "read_file" strictly forced, stops cleanly before <[ARGS]> token!
    const ForcedSpan f1 = grammar_forced_span(st, 64, true);
    CHECK(f1.text == "read_file" && f1.strict_unique && f1.forced_token == -1,
          "NemoChonk forces 'read_file' up to [ARGS] token boundary");
    CHECK(st.accept_str("read_file"), "accept read_file");

    // Step 3: [ARGS] token strictly forced!
    const ForcedSpan f2 = grammar_forced_span(st, 64, true);
    CHECK(f2.forced_token == tok_args && f2.strict_unique, "NemoChonk forces exact [ARGS] control token strictly");
    CHECK(st.accept_token(tok_args, "[ARGS]"), "accept [ARGS]");

    // Step 4: JSON schema forced span after [ARGS]!
    const ForcedSpan f3 = grammar_forced_span(st, 64, true);
    CHECK(f3.text == "{\"path\": \"", "NemoChonk collapses JSON args prefix '{\"path\": \"' after [ARGS]");
}

// ---------------------------------------------------------------- test 7: checkpoint/rollback, draft filtering, splicing, BPE guard, tree trie

static void test_filter_splice_checkpoint_and_trie() {
    MockVocab v;
    GrammarStepper st;
    CHECK(st.parse(k_json_schema_gbnf), "parse JSON for filter/splice test");

    // Checkpoint & rollback parity
    const GrammarStepper ck = st;
    CHECK(st.accept_str("{\"name\":\"Alice\""), "advance after checkpoint");
    CHECK(st.ws.seen_colon && st.ws.ws_colon.empty(), "ws style mutated on advanced stepper");
    st = ck;
    CHECK(!st.ws.seen_colon && st.ws.ws_colon == " ", "rollback restored ws style");
    CHECK(grammar_forced_span(st, 64, true).text == "{\"name\": \"", "rollback restored exact forced span");

    // Advance to just after `"Alice"`
    CHECK(st.accept_str("{\"name\": \"Alice\""), "advance to end of name value");

    // Draft filtering: [", \"", "age", "bogus", "30"] -> valid prefix length = 2!
    int32_t drafts[8] = {v.id(", \""), v.id("age"), v.id("bogus"), v.id("30"), 0, 0, 0, 0};
    const int valid = grammar_filter_drafts(
        st, drafts, 4,
        [&](int32_t t) { return v.piece(t); },
        [&](int32_t t) { return v.is_eog(t); });
    CHECK(valid == 2, "grammar_filter_drafts keeps valid prefix of length 2 before 'bogus'");

    // Draft filter + forced-span splice!
    int trimmed = 0, spliced = 0;
    const int total = grammar_filter_and_splice(
        st, drafts, 4, 8, /*do_filter=*/true, /*do_jump=*/true,
        [&](const std::string & s) { return v.tokenize(s); },
        [&](int32_t t) { return v.piece(t); },
        [&](int32_t t) { return v.is_eog(t); },
        &trimmed, &spliced);
    CHECK(trimmed == 2, "splice reports 2 trimmed disallowed tokens");
    CHECK(spliced >= 1 && total == 2 + spliced, "splice appends forced '\":' after valid prefix");
    std::string combined;
    for (int i = 0; i < total; ++i) combined += v.piece(drafts[i]);
    CHECK(combined == ", \"age\":", "filtered + spliced draft reconstructs exact ', \"age\":'");

    // SentencePiece leading-space injection guard!
    MockVocab sp_vocab;
    sp_vocab.inject_sp_space = true;
    std::vector<int32_t> sp_toks;
    GrammarStepper vclone = st;
    const int sp_k = grammar_tokenize_verified_span(
        ", \"age\":", 8,
        [&](const std::string & s) { return sp_vocab.tokenize(s); },
        [&](int32_t t) { return sp_vocab.piece(t); },
        [&](int32_t t) {
            return vclone.allows_token(t, sp_vocab.piece(t), sp_vocab.is_eog(t)) &&
                   vclone.accept_token(t, sp_vocab.piece(t), sp_vocab.is_eog(t));
        },
        sp_toks);
    std::string sp_rebuilt;
    for (int32_t t : sp_toks) sp_rebuilt += sp_vocab.piece(t);
    CHECK(sp_k >= 2 && sp_rebuilt == ", \"age\":",
          "SentencePiece leading-space guard strips spurious leading space cleanly");

    // Token-Tree prefix-trie builder (from tools/g9-grammar-spec.h)
    const std::vector<std::vector<int32_t>> branches = {
        {10, 20, 30},   // shares prefix 10 with branch 1
        {10, 21, 31},
        {11, 22},
        {12, 23, 33}
    };
    g9_grammar_tree_nodes tree;
    const int nn = g9_grammar_build_trie_from_branches(/*root_tok=*/99, branches, 16, tree);
    // Expected nodes: root(99) + 10,11,12 + 20,21,22,23 + 30,31,33 = 11 nodes!
    CHECK(nn == 11 && tree.n_nodes == 11, "trie merges shared prefix '10' into 11 total nodes");
    CHECK(!tree.is_linear(), "multi-branch trie reports is_linear() == false");
    bool topo_ok = (tree.tok[0] == 99 && tree.parent[0] == -1 && tree.depth[0] == 0);
    for (int i = 1; i < tree.n_nodes; ++i) {
        if (tree.parent[i] < 0 || tree.parent[i] >= i) topo_ok = false;
        if (tree.depth[i] != tree.depth[tree.parent[i]] + 1) topo_ok = false;
    }
    CHECK(topo_ok, "trie preserves strict topological order (parent[i] < i) and exact depths");

    // Budget cap test on trie builder
    g9_grammar_tree_nodes small_tree;
    const int nn_cap = g9_grammar_build_trie_from_branches(99, branches, 5, small_tree);
    CHECK(nn_cap == 5, "trie respects max_nodes budget cap");
    // BFS insertion guarantees all 3 distinct depth-1 tokens (10, 11, 12) are present!
    CHECK(small_tree.tok[1] == 10 && small_tree.tok[2] == 11 && small_tree.tok[3] == 12,
          "BFS trie insertion places all depth-1 branch roots before deeper nodes");
}

// ---------------------------------------------------------------- test 8: malformed, recursive, adversarial & UTF-8 safety

static void test_safety_and_utf8() {
    // Malformed / cyclic / adversarial GBNFs: must fail cleanly or return 0 forced tokens without hanging!
    const char * bad_gbnfs[] = {
        "",
        "root ::= root \"a\" | \"b\"\n",                       // direct left recursion
        "root ::= a\na ::= b \"x\"\nb ::= a \"y\"\n",           // mutual left recursion
        "root ::= missing-rule\n",                              // undefined rule
        "root ::= \"unterminated\n",                            // unterminated literal
        "root ::= [a-z\n",                                      // unterminated char class
        "root ::= (\"a\" | \"b\"\n",                            // missing ')'
        "root ::= \"\\xZZ\"\n",                                 // bad hex
        "root ::= *\n",                                         // dangling quantifier
        "root ::= \"a\"{5,2}\n",                                // lo > hi
        "root ::= \"a\"{99999}\n",                              // huge repeat > 2000
        "not a rule\n",                                         // missing ::=
    };
    for (size_t i = 0; i < sizeof(bad_gbnfs) / sizeof(bad_gbnfs[0]); ++i) {
        GrammarStepper st;
        CHECK(!st.parse(bad_gbnfs[i]), "malformed/left-recursive GBNF rejected safely");
        CHECK(grammar_forced_span(st, 64, true).steps == 0, "invalid stepper returns 0 forced steps");
        CHECK(grammar_branch_extract(st, 4, 32, true).empty(), "invalid stepper returns 0 branches");
    }

    // Deeply nested parentheses (> 256)
    {
        std::string deep = "root ::= ";
        for (int i = 0; i < 300; ++i) deep += "(";
        deep += "\"a\"";
        for (int i = 0; i < 300; ++i) deep += ")";
        deep += "\n";
        GrammarStepper st;
        CHECK(!st.parse(deep), "excessive paren nesting (>256) rejected safely");
    }

    // Right-recursive ambiguous grammar: parses fine, forced span terminates safely!
    {
        GrammarStepper st;
        CHECK(st.parse("root ::= \"a\" root | \"b\"\n"), "right-recursive grammar parses");
        const ForcedSpan s = grammar_forced_span(st, 64, true);
        CHECK(s.steps == 0, "ambiguous right-recursive start yields 0 forced steps");
        const auto br = grammar_branch_extract(st, 4, 8, true);
        CHECK(br.size() <= 4, "right-recursive branch extract stays bounded");
    }

    // Cyclic infinite forced chain (e.g. `root ::= "ab" root`): bounded cleanly by max_chars!
    {
        GrammarStepper st;
        CHECK(st.parse("root ::= \"ab\" root\n"), "infinite right-recursive literal parses");
        const ForcedSpan s = grammar_forced_span(st, 16, true);
        CHECK(s.steps == 16 && s.text == "abababababababab",
              "infinite literal loop stops cleanly at max_chars=16");
    }

    // Multibyte UTF-8 literal + split UTF-8 byte sequence across tokens
    {
        GrammarStepper st;
        CHECK(st.parse("root ::= \"🚀ok!\"\n"), "UTF-8 emoji GBNF parses");
        const ForcedSpan s0 = grammar_forced_span(st, 64, true);
        CHECK(s0.text == "🚀ok!" && s0.strict_unique, "UTF-8 emoji forced span round-trips losslessly");

        // Feed first 2 bytes of 4-byte UTF-8 emoji '🚀' (F0 9F 9A 80)
        const std::string rocket = "🚀";
        CHECK(rocket.size() == 4, "rocket is 4 UTF-8 bytes");
        CHECK(st.accept_token(1, rocket.substr(0, 2)), "accept partial UTF-8 token (2/4 bytes)");
        CHECK(st.partial_utf8.n_remain == 2, "partial UTF-8 tracks 2 remaining bytes");
        CHECK(grammar_forced_span(st, 64, true).steps == 0, "mid-UTF-8 char safely yields 0 forced steps");
        CHECK(st.accept_token(2, rocket.substr(2, 2)), "accept completing UTF-8 bytes");
        CHECK(st.partial_utf8.n_remain == 0, "UTF-8 complete");
        const ForcedSpan s1 = grammar_forced_span(st, 64, true);
        CHECK(s1.text == "ok!" && s1.strict_unique, "resumes exact forced span after multibyte UTF-8");
    }

    // Regex lazy trigger test
    {
        GrammarStepper st;
        CHECK(st.parse("root ::= \"CALL:\" [a-z]+\n"), "regex trigger grammar parses");
        st.set_lazy({}, {"(CALL:)"});
        CHECK(!st.active(), "regex lazy grammar inactive initially");
        CHECK(st.accept_token(1, "hello CA"), "partial trigger buffered");
        CHECK(!st.active(), "still inactive on partial trigger");
        CHECK(st.accept_token(2, "LL:a"), "trigger completes across token boundary");
        CHECK(st.active(), "active after regex trigger match");
        CHECK(st.allows_token(3, "b"), "allows [a-z] after trigger");
        CHECK(!st.allows_token(4, "9"), "rejects digit after trigger");
    }
}

// ---------------------------------------------------------------- test 9: performance benchmark (< 5 us / query)

static void test_perf_benchmark() {
    GrammarStepper json_st;
    CHECK(json_st.parse(k_json_schema_gbnf), "bench JSON parse");
    CHECK(json_st.accept_str("{\"name\": \"Alice\""), "bench JSON advance");

    GrammarStepper xml_st;
    CHECK(xml_st.parse(k_qwen_xml_single), "bench XML parse");
    CHECK(xml_st.accept_str("<tool_call>"), "bench XML advance");

    constexpr int N = 10000;
    volatile size_t sink = 0;

    // Warmup
    for (int i = 0; i < 200; ++i) {
        sink += grammar_forced_span(json_st, 64, true).text.size();
        sink += grammar_forced_span(xml_st, 64, true).text.size();
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        sink += grammar_forced_span(json_st, 64, true).text.size();
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) {
        sink += grammar_forced_span(xml_st, 64, true).text.size();
    }
    const auto t2 = std::chrono::steady_clock::now();

    const double us_json = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;
    const double us_xml  = std::chrono::duration<double, std::micro>(t2 - t1).count() / N;
    std::printf("BENCH: grammar_forced_span JSON=%.2f us/query, XML=%.2f us/query (sink=%zu)\n",
                us_json, us_xml, static_cast<size_t>(sink));

    // Under ASan/UBSan (-O1), allow generous headroom; under release (-O2), assert < 5.0 us!
#if defined(__SANITIZE_ADDRESS__) || (defined(__has_feature) && (__has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)))
    CHECK(us_json < 50.0 && us_xml < 50.0, "forced-span query stays fast under ASan/UBSan (<50 us)");
#else
    CHECK(us_json < 5.0 && us_xml < 5.0, "forced-span query meets < 5 us latency target");
#endif
}

int main() {
    test_env_config();
    test_json_schema_gbnf();
    test_adaptive_ws_learning();
    test_prefix_sharing_branches();
    test_qwen_xml_gbnf();
    test_glimmer_and_nemochonk_gbnf();
    test_filter_splice_checkpoint_and_trie();
    test_safety_and_utf8();
    test_perf_benchmark();

    std::printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
