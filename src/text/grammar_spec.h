// Wave 24 Track B: Grammar Jump-Forward (Forced-Span Collapse) & Grammar-Guided Speculative Drafting.
//
// Pure C++17, zero libllama dependency:
//   - Parses GBNF grammars (matching llama.cpp's syntax: literals, char classes, ranges, wildcards,
//     alternation, grouping, *, +, ?, {m,n}, comments, <[token_id]> / <token> terminals, left-factoring,
//     left-recursion rejection, and lazy triggers).
//   - Tracks live pushdown stacks in lockstep with Sampler::accept() with cheap copy/checkpoint/rollback.
//   - Extracts deterministic forced spans (strictly unique AND optional-whitespace-bridged speculative
//     forced drafts) in < 5 us, guaranteed safe by hard stack/iteration budgets.
//   - Extracts small finite grammar choice branches (tool names, enums, booleans, JSON keys) for
//     Token-Tree speculative verification.
//   - Provides draft-prefix grammar filtering and forced-span splicing.
//
// Mathematical soundness invariant:
//   - Forced multi-character BPE spans are emitted as SPECULATIVE DRAFTS (strict_unique=false at token
//     level unless proven single-token) so GPU verify_n confirms every token losslessly, guaranteeing
//     100% bit-identical output distribution to token-by-token constrained sampling with zero BPE-split drift.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace g9 {

// ---------------------------------------------------------------- environment configuration

struct GrammarSpecCfg {
    bool jump     = false;   // G9_GRAMMAR_JUMP=0|1 (default 0): deterministic forced-span jump-forward drafting
    int  jump_max = 12;      // G9_GRAMMAR_JUMP_MAX (default 12, clamped 1..15): max forced tokens collapsed in one pass
    bool filter   = false;   // G9_GRAMMAR_FILTER=0|1 (default 0): filter/truncate drafter tokens against grammar before verify
    bool branch   = false;   // G9_GRAMMAR_BRANCH=0|1 (default 0): extract small finite grammar choice branches for Token-Tree

    bool any() const { return jump || filter || branch; }

    static int clamp_jump_max(int v) {
        return v < 1 ? 1 : (v > 15 ? 15 : v);
    }

    static bool parse_bool_env(const char * name, bool def) {
        const char * e = std::getenv(name);
        if (!e || !*e) return def;
        return std::atoi(e) != 0;
    }

    static int parse_int_env(const char * name, int def) {
        const char * e = std::getenv(name);
        if (!e || !*e) return def;
        return std::atoi(e);
    }

    static GrammarSpecCfg from_env() {
        GrammarSpecCfg c;
        c.jump     = parse_bool_env("G9_GRAMMAR_JUMP", false);
        c.jump_max = clamp_jump_max(parse_int_env("G9_GRAMMAR_JUMP_MAX", 12));
        c.filter   = parse_bool_env("G9_GRAMMAR_FILTER", false);
        c.branch   = parse_bool_env("G9_GRAMMAR_BRANCH", false);
        return c;
    }

    static const GrammarSpecCfg & cached() {
        static const GrammarSpecCfg c = from_env();
        return c;
    }
};

// ---------------------------------------------------------------- GBNF IR & UTF-8 helpers

namespace gspec_detail {

enum class ElemType : uint32_t {
    END            = 0,
    ALT            = 1,
    RULE_REF       = 2,
    CHAR           = 3,
    CHAR_NOT       = 4,
    CHAR_RNG_UPPER = 5,
    CHAR_ALT       = 6,
    CHAR_ANY       = 7,
    TOKEN          = 8,
    TOKEN_NOT      = 9,
};

struct Elem {
    ElemType type;
    uint32_t value;
};

using Rule   = std::vector<Elem>;
using Rules  = std::vector<Rule>;
using Stack  = std::vector<const Elem *>;
using Stacks = std::vector<Stack>;

struct PartialUtf8 {
    uint32_t value    = 0;
    int      n_remain = 0;
};

inline bool is_end_of_seq(const Elem * pos) {
    return pos->type == ElemType::END || pos->type == ElemType::ALT;
}

inline void encode_utf8(uint32_t cp, std::string & out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline std::pair<uint32_t, const char *> decode_utf8_one(const char * src) {
    static const int lookup[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    const uint8_t first = static_cast<uint8_t>(*src);
    const int len = lookup[first >> 4];
    const uint8_t mask = static_cast<uint8_t>((1u << (8 - len)) - 1u);
    uint32_t val = first & mask;
    const char * end = src + len;
    const char * pos = src + 1;
    for (; pos < end && *pos; ++pos) {
        val = (val << 6) + (static_cast<uint8_t>(*pos) & 0x3Fu);
    }
    return {val, pos};
}

inline std::pair<std::vector<uint32_t>, PartialUtf8> decode_utf8_str(const std::string & src, PartialUtf8 partial) {
    static const int lookup[16] = {1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4};
    std::vector<uint32_t> cps;
    cps.reserve(src.size());
    uint32_t val = partial.value;
    int n_rem = partial.n_remain;
    size_t i = 0;
    const size_t n = src.size();

    while (i < n && n_rem > 0) {
        const uint8_t b = static_cast<uint8_t>(src[i]);
        if ((b >> 6) != 2) {
            return {std::vector<uint32_t>{}, PartialUtf8{0, -1}};
        }
        val = (val << 6) + (b & 0x3Fu);
        ++i;
        --n_rem;
    }
    if (partial.n_remain > 0 && n_rem == 0) {
        cps.push_back(val);
    }
    while (i < n) {
        const uint8_t first = static_cast<uint8_t>(src[i]);
        n_rem = lookup[first >> 4] - 1;
        if (n_rem < 0) {
            return {std::vector<uint32_t>{}, PartialUtf8{0, -1}};
        }
        const uint8_t mask = static_cast<uint8_t>((1u << (7 - n_rem)) - 1u);
        val = first & mask;
        ++i;
        while (i < n && n_rem > 0) {
            const uint8_t b = static_cast<uint8_t>(src[i]);
            if ((b >> 6) != 2) {
                return {std::vector<uint32_t>{}, PartialUtf8{0, -1}};
            }
            val = (val << 6) + (b & 0x3Fu);
            ++i;
            --n_rem;
        }
        if (n_rem == 0) {
            cps.push_back(val);
        }
    }
    return {std::move(cps), PartialUtf8{val, n_rem}};
}

inline bool is_ascii_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r';
}

inline bool is_digit_ch(char c) { return c >= '0' && c <= '9'; }

inline bool is_word_ch(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '_' || is_digit_ch(c);
}

// Returns {matched, next_elem_after_char_class}
inline std::pair<bool, const Elem *> match_char(const Elem * pos, uint32_t chr) {
    bool found = false;
    const bool is_pos = (pos->type == ElemType::CHAR || pos->type == ElemType::CHAR_ANY);
    do {
        if (pos[1].type == ElemType::CHAR_RNG_UPPER) {
            found = found || (pos->value <= chr && chr <= pos[1].value);
            pos += 2;
        } else if (pos->type == ElemType::CHAR_ANY) {
            found = true;
            pos += 1;
        } else {
            found = found || (pos->value == chr);
            pos += 1;
        }
    } while (pos->type == ElemType::CHAR_ALT);
    return {found == is_pos, pos};
}

inline bool match_partial_char(const Elem * pos, PartialUtf8 partial) {
    const bool is_pos = (pos->type == ElemType::CHAR || pos->type == ElemType::CHAR_ANY);
    if (partial.n_remain < 0 || (partial.n_remain == 1 && partial.value < 2)) return false;
    uint32_t low  = partial.value << (partial.n_remain * 6);
    const uint32_t high = low | ((1u << (partial.n_remain * 6)) - 1u);
    if (low == 0) {
        if (partial.n_remain == 2) low = 1u << 11;
        else if (partial.n_remain == 3) low = 1u << 16;
    }
    do {
        if (pos[1].type == ElemType::CHAR_RNG_UPPER) {
            if (pos->value <= high && low <= pos[1].value) return is_pos;
            pos += 2;
        } else if (pos->type == ElemType::CHAR_ANY) {
            return true;
        } else {
            if (low <= pos->value && pos->value <= high) return is_pos;
            pos += 1;
        }
    } while (pos->type == ElemType::CHAR_ALT);
    return !is_pos;
}

inline bool elem_single_char(const Elem * pos, uint32_t & cp) {
    if (pos->type != ElemType::CHAR) return false;
    if (pos[1].type == ElemType::CHAR_RNG_UPPER || pos[1].type == ElemType::CHAR_ALT) return false;
    cp = pos->value;
    return true;
}

inline bool elem_only_ascii_ws(const Elem * pos) {
    if (pos->type != ElemType::CHAR) return false;
    do {
        if (pos[1].type == ElemType::CHAR_RNG_UPPER) {
            const uint32_t lo = pos->value, hi = pos[1].value;
            if (hi < lo || hi > 0x20u) return false;
            for (uint32_t c = lo; c <= hi; ++c) {
                if (!is_ascii_ws(c)) return false;
            }
            pos += 2;
        } else {
            if (!is_ascii_ws(pos->value)) return false;
            pos += 1;
        }
    } while (pos->type == ElemType::CHAR_ALT);
    return true;
}

// Collects all allowed positive characters for a single CHAR/CHAR_ALT/CHAR_RNG_UPPER element, up to limit.
// Returns false if the element is a wildcard/negated class or exceeds limit distinct chars.
inline bool elem_collect_chars(const Elem * pos, std::vector<uint32_t> & out, size_t limit) {
    if (pos->type != ElemType::CHAR) return false;
    do {
        if (pos[1].type == ElemType::CHAR_RNG_UPPER) {
            const uint32_t lo = pos->value, hi = pos[1].value;
            if (hi < lo || (hi - lo) + 1 > limit) return false;
            for (uint32_t c = lo; c <= hi; ++c) {
                if (std::find(out.begin(), out.end(), c) == out.end()) {
                    if (out.size() >= limit) return false;
                    out.push_back(c);
                }
            }
            pos += 2;
        } else {
            const uint32_t c = pos->value;
            if (std::find(out.begin(), out.end(), c) == out.end()) {
                if (out.size() >= limit) return false;
                out.push_back(c);
            }
            pos += 1;
        }
    } while (pos->type == ElemType::CHAR_ALT);
    return true;
}

// Safe bounded pushdown-stack expansion to terminal positions.
// Returns false if max_stacks or max_iters budget is exceeded (caller degrades safely).
inline bool advance_stack_bounded(
        const Rules & rules,
        const Stack & stack,
        Stacks      & new_stacks,
        size_t        max_stacks = 256,
        size_t        max_iters  = 2048) {
    std::vector<Stack> todo;
    todo.push_back(stack);

    auto stack_cmp = [](const Stack & a, const Stack & b) {
        return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
    };
    std::set<Stack, decltype(stack_cmp)> seen(stack_cmp);

    size_t iters = 0;
    while (!todo.empty()) {
        if (++iters > max_iters) return false;

        Stack cand = std::move(todo.back());
        todo.pop_back();

        auto [it, inserted] = seen.insert(std::move(cand));
        if (!inserted) continue;
        const Stack & cur = *it;

        if (cur.empty()) {
            if (std::find(new_stacks.begin(), new_stacks.end(), cur) == new_stacks.end()) {
                if (new_stacks.size() >= max_stacks) return false;
                new_stacks.emplace_back(cur);
            }
            continue;
        }

        const Elem * pos = cur.back();
        switch (pos->type) {
            case ElemType::RULE_REF: {
                const size_t rid = static_cast<size_t>(pos->value);
                if (rid >= rules.size() || rules[rid].empty()) return false;
                const Elem * sub = rules[rid].data();
                for (;;) {
                    Stack next(cur.begin(), cur.end() - 1);
                    if (!is_end_of_seq(pos + 1)) next.push_back(pos + 1);
                    if (!is_end_of_seq(sub)) next.push_back(sub);
                    todo.push_back(std::move(next));
                    while (!is_end_of_seq(sub)) ++sub;
                    if (sub->type == ElemType::ALT) ++sub;
                    else break;
                }
                break;
            }
            case ElemType::CHAR:
            case ElemType::CHAR_NOT:
            case ElemType::CHAR_ANY:
            case ElemType::TOKEN:
            case ElemType::TOKEN_NOT:
                if (std::find(new_stacks.begin(), new_stacks.end(), cur) == new_stacks.end()) {
                    if (new_stacks.size() >= max_stacks) return false;
                    new_stacks.emplace_back(cur);
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

inline bool step_char_stacks(
        const Rules  & rules,
        const Stacks & cur,
        uint32_t       cp,
        Stacks       & out,
        size_t         max_stacks = 256,
        size_t         max_iters  = 2048) {
    out.clear();
    for (const auto & st : cur) {
        if (st.empty()) continue;
        const Elem * pos = st.back();
        if (pos->type == ElemType::TOKEN || pos->type == ElemType::TOKEN_NOT) continue;
        const auto [ok, next_pos] = match_char(pos, cp);
        if (!ok) continue;
        Stack ns(st.begin(), st.end() - 1);
        if (!is_end_of_seq(next_pos)) ns.push_back(next_pos);
        if (!advance_stack_bounded(rules, ns, out, max_stacks, max_iters)) return false;
    }
    return true;
}

inline bool step_str_stacks(
        const Rules       & rules,
        const Stacks      & start,
        const std::string & s,
        Stacks            & out,
        size_t              max_stacks = 256,
        size_t              max_iters  = 2048) {
    const auto [cps, p8] = decode_utf8_str(s, PartialUtf8{});
    if (p8.n_remain != 0) return false;
    Stacks cur = start;
    Stacks nxt;
    for (uint32_t cp : cps) {
        if (!step_char_stacks(rules, cur, cp, nxt, max_stacks, max_iters)) return false;
        if (nxt.empty()) {
            out.clear();
            return true;
        }
        cur.swap(nxt);
    }
    out = std::move(cur);
    return true;
}

// Left-factor rules with >= 4 alternates sharing a common element prefix (same idea as llama.cpp).
inline void left_factor_rules(Rules & rules) {
    auto elem_eq = [](const Elem & a, const Elem & b) { return a.type == b.type && a.value == b.value; };
    auto trim_prefix = [](const Rule & rule, size_t start, size_t len) {
        while (len > 0) {
            const auto t = rule[start + len].type;
            if (t != ElemType::CHAR_ALT && t != ElemType::CHAR_RNG_UPPER) break;
            --len;
        }
        return len;
    };
    struct AltInfo { size_t ri, start, end; };
    const size_t n_orig = rules.size();
    bool changed = true;
    int passes = 0;
    while (changed && ++passes <= 32) {
        changed = false;
        const size_t nr = rules.size();
        for (size_t ri = 0; ri < nr; ++ri) {
            const auto & rule = rules[ri];
            std::vector<std::pair<size_t, size_t>> alts;
            size_t a0 = 0;
            for (size_t j = 0; j < rule.size(); ++j) {
                if (rule[j].type == ElemType::ALT || rule[j].type == ElemType::END) {
                    alts.push_back({a0, j});
                    a0 = j + 1;
                }
            }
            if (alts.size() < 4) continue;

            std::vector<AltInfo> res;
            res.reserve(alts.size());
            bool all_refs = true;
            for (const auto & [s, e] : alts) {
                if (ri < n_orig && (e - s) == 1 && rule[s].type == ElemType::RULE_REF) {
                    const size_t ref = static_cast<size_t>(rule[s].value);
                    if (ref < rules.size()) {
                        size_t ref_end = 0;
                        while (ref_end < rules[ref].size() && !is_end_of_seq(&rules[ref][ref_end])) ++ref_end;
                        if (ref_end < rules[ref].size() && rules[ref][ref_end].type == ElemType::END) {
                            res.push_back({ref, 0, ref_end});
                            continue;
                        }
                    }
                }
                all_refs = false;
                res.push_back({ri, s, e});
            }
            if (!all_refs) {
                res.clear();
                for (const auto & [s, e] : alts) res.push_back({ri, s, e});
            }

            size_t plen = 0;
            for (;; ++plen) {
                const auto & f = res[0];
                if (f.start + plen >= f.end) break;
                const Elem & ref_e = rules[f.ri][f.start + plen];
                bool ok = true;
                for (size_t ai = 1; ai < res.size(); ++ai) {
                    const auto & a = res[ai];
                    if (a.start + plen >= a.end || !elem_eq(rules[a.ri][a.start + plen], ref_e)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            for (const auto & a : res) plen = trim_prefix(rules[a.ri], a.start, plen);
            if (plen == 0) continue;

            const uint32_t suf_id = static_cast<uint32_t>(rules.size());
            Rule suf;
            for (size_t ai = 0; ai < res.size(); ++ai) {
                if (ai > 0) suf.push_back({ElemType::ALT, 0});
                for (size_t j = res[ai].start + plen; j < res[ai].end; ++j) suf.push_back(rules[res[ai].ri][j]);
            }
            suf.push_back({ElemType::END, 0});

            Rule nr_rule;
            for (size_t j = 0; j < plen; ++j) nr_rule.push_back(rules[res[0].ri][res[0].start + j]);
            nr_rule.push_back({ElemType::RULE_REF, suf_id});
            nr_rule.push_back({ElemType::END, 0});

            rules.push_back(std::move(suf));
            rules[ri] = std::move(nr_rule);
            changed = true;
        }
    }
}

inline bool detect_left_recursion(
        const Rules        & rules,
        size_t               ri,
        std::vector<bool>  & visited,
        std::vector<bool>  & in_prog,
        std::vector<bool>  & may_empty,
        uint32_t             depth = 0) {
    if (in_prog[ri]) return true;
    if (depth > 256) return true;
    in_prog[ri] = true;

    const Rule & rule = rules[ri];
    bool at_start = true;
    for (size_t i = 0; i < rule.size(); ++i) {
        if (is_end_of_seq(&rule[i])) {
            if (at_start) { may_empty[ri] = true; break; }
            at_start = true;
        } else {
            at_start = false;
        }
    }
    bool rec = true;
    for (size_t i = 0; i < rule.size(); ++i) {
        if (rule[i].type == ElemType::RULE_REF && rec) {
            const size_t ref = static_cast<size_t>(rule[i].value);
            if (ref >= rules.size()) return true;
            if (detect_left_recursion(rules, ref, visited, in_prog, may_empty, depth + 1)) return true;
            if (!may_empty[ref]) rec = false;
        } else if (is_end_of_seq(&rule[i])) {
            rec = true;
        } else {
            rec = false;
        }
    }
    in_prog[ri] = false;
    visited[ri] = true;
    return false;
}

// ---------------------------------------------------------------- GBNF parser

struct GbnfParser {
    using TokenResolver = std::function<int32_t(const std::string &)>;

    static constexpr uint64_t MAX_REPEAT = 2000;
    static constexpr uint32_t MAX_DEPTH  = 256;

    std::map<std::string, uint32_t> sym_ids;
    Rules rules;
    TokenResolver resolve_tok;

    uint32_t get_sym(const char * s, size_t len) {
        const uint32_t id = static_cast<uint32_t>(sym_ids.size());
        auto [it, ins] = sym_ids.emplace(std::string(s, len), id);
        return it->second;
    }

    uint32_t gen_sym(const std::string & base) {
        const uint32_t id = static_cast<uint32_t>(sym_ids.size());
        sym_ids[base + "_" + std::to_string(id)] = id;
        return id;
    }

    void add_rule(uint32_t id, const Rule & r) {
        if (rules.size() <= id) rules.resize(id + 1);
        rules[id] = r;
    }

    static const char * skip_ws(const char * p, bool nl_ok) {
        while (*p == ' ' || *p == '\t' || *p == '#' || (nl_ok && (*p == '\r' || *p == '\n'))) {
            if (*p == '#') {
                while (*p && *p != '\r' && *p != '\n') ++p;
            } else {
                ++p;
            }
        }
        return p;
    }

    static std::pair<uint32_t, const char *> parse_hex(const char * p, int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; ++i, ++p) {
            if (!*p) throw std::runtime_error("truncated hex escape");
            v <<= 4;
            if (*p >= '0' && *p <= '9') v += static_cast<uint32_t>(*p - '0');
            else if (*p >= 'a' && *p <= 'f') v += static_cast<uint32_t>(*p - 'a' + 10);
            else if (*p >= 'A' && *p <= 'F') v += static_cast<uint32_t>(*p - 'A' + 10);
            else throw std::runtime_error("invalid hex escape");
        }
        return {v, p};
    }

    static std::pair<uint32_t, const char *> parse_char(const char * p) {
        if (*p == '\\') {
            switch (p[1]) {
                case 'x': return parse_hex(p + 2, 2);
                case 'u': return parse_hex(p + 2, 4);
                case 'U': return parse_hex(p + 2, 8);
                case 't': return {'\t', p + 2};
                case 'r': return {'\r', p + 2};
                case 'n': return {'\n', p + 2};
                case '\\':
                case '"':
                case '[':
                case ']':
                case '-':
                    return {static_cast<uint32_t>(static_cast<uint8_t>(p[1])), p + 2};
                default:
                    throw std::runtime_error("unknown escape");
            }
        }
        if (!*p) throw std::runtime_error("unexpected end of input");
        return decode_utf8_one(p);
    }

    std::pair<uint32_t, const char *> parse_token(const char * p) const {
        if (*p != '<') throw std::runtime_error("expected '<'");
        const char * start = p++;
        if (*p == '[') {
            const char * d0 = p + 1;
            const char * dp = d0;
            while (is_digit_ch(*dp)) ++dp;
            if (dp > d0 && dp[0] == ']' && dp[1] == '>') {
                const unsigned long id = std::stoul(std::string(d0, static_cast<size_t>(dp - d0)));
                if (id > std::numeric_limits<uint32_t>::max()) throw std::runtime_error("token id overflow");
                return {static_cast<uint32_t>(id), dp + 2};
            }
        }
        while (*p && *p != '>') ++p;
        if (*p != '>') throw std::runtime_error("unterminated <token>");
        ++p;
        if (!resolve_tok) throw std::runtime_error("no token resolver for <token>");
        const int32_t tid = resolve_tok(std::string(start, static_cast<size_t>(p - start)));
        if (tid < 0) throw std::runtime_error("unresolved <token>");
        return {static_cast<uint32_t>(tid), p};
    }

    const char * parse_alternates(const char * p, const std::string & rname, uint32_t rid, bool nested, uint32_t depth) {
        Rule rule;
        p = parse_sequence(p, rname, rule, nested, depth);
        while (*p == '|') {
            rule.push_back({ElemType::ALT, 0});
            p = skip_ws(p + 1, true);
            p = parse_sequence(p, rname, rule, nested, depth);
        }
        rule.push_back({ElemType::END, 0});
        add_rule(rid, rule);
        return p;
    }

    const char * parse_sequence(const char * p, const std::string & rname, Rule & rule, bool nested, uint32_t depth) {
        size_t last_start = rule.size();
        uint64_t n_prev = 1;

        auto handle_rep = [&](uint64_t lo, uint64_t hi) {
            const bool no_max = (hi == UINT64_MAX);
            if (last_start == rule.size()) throw std::runtime_error("dangling quantifier");
            Rule prev(rule.begin() + static_cast<ptrdiff_t>(last_start), rule.end());
            uint64_t tot = 1;
            if (!no_max && hi > 0) tot = hi;
            else if (lo > 0) tot = lo;
            if (n_prev > MAX_REPEAT / std::max<uint64_t>(1, tot) || n_prev * tot > MAX_REPEAT) {
                throw std::runtime_error("repetition limit exceeded");
            }
            if (lo == 0) {
                rule.resize(last_start);
            } else {
                for (uint64_t i = 1; i < lo; ++i) rule.insert(rule.end(), prev.begin(), prev.end());
            }
            uint32_t last_rec = 0;
            const uint64_t n_opt = no_max ? 1 : (hi >= lo ? hi - lo : 0);
            Rule rec(prev);
            for (uint64_t i = 0; i < n_opt; ++i) {
                rec.resize(prev.size());
                const uint32_t rec_id = gen_sym(rname);
                if (i > 0 || no_max) rec.push_back({ElemType::RULE_REF, no_max ? rec_id : last_rec});
                rec.push_back({ElemType::ALT, 0});
                rec.push_back({ElemType::END, 0});
                add_rule(rec_id, rec);
                last_rec = rec_id;
            }
            if (n_opt > 0) rule.push_back({ElemType::RULE_REF, last_rec});
            n_prev *= std::max<uint64_t>(1, tot);
        };

        while (*p) {
            if (*p == '"') {
                ++p;
                last_start = rule.size();
                n_prev = 1;
                while (*p != '"') {
                    if (!*p) throw std::runtime_error("unterminated string literal");
                    const auto [cp, np] = parse_char(p);
                    p = np;
                    rule.push_back({ElemType::CHAR, cp});
                }
                p = skip_ws(p + 1, nested);
            } else if (*p == '[') {
                ++p;
                ElemType st = ElemType::CHAR;
                if (*p == '^') { ++p; st = ElemType::CHAR_NOT; }
                last_start = rule.size();
                n_prev = 1;
                while (*p != ']') {
                    if (!*p) throw std::runtime_error("unterminated char class");
                    const auto [c1, np1] = parse_char(p);
                    p = np1;
                    const ElemType t = (last_start < rule.size()) ? ElemType::CHAR_ALT : st;
                    rule.push_back({t, c1});
                    if (p[0] == '-' && p[1] != ']') {
                        if (!p[1]) throw std::runtime_error("unterminated char range");
                        const auto [c2, np2] = parse_char(p + 1);
                        p = np2;
                        rule.push_back({ElemType::CHAR_RNG_UPPER, c2});
                    }
                }
                p = skip_ws(p + 1, nested);
            } else if (*p == '<' || *p == '!') {
                ElemType t = ElemType::TOKEN;
                if (*p == '!') { t = ElemType::TOKEN_NOT; ++p; }
                const auto [tid, np] = parse_token(p);
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({t, tid});
                p = skip_ws(np, nested);
            } else if (is_word_ch(*p)) {
                const char * e = p;
                while (is_word_ch(*e)) ++e;
                const uint32_t ref = get_sym(p, static_cast<size_t>(e - p));
                p = skip_ws(e, nested);
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({ElemType::RULE_REF, ref});
            } else if (*p == '(') {
                if (depth >= MAX_DEPTH) throw std::runtime_error("nesting depth exceeded");
                p = skip_ws(p + 1, true);
                const size_t before = sym_ids.size();
                const uint32_t sub = gen_sym(rname);
                p = parse_alternates(p, rname, sub, true, depth + 1);
                n_prev = std::max<uint64_t>(1, sym_ids.size() - before);
                last_start = rule.size();
                rule.push_back({ElemType::RULE_REF, sub});
                if (*p != ')') throw std::runtime_error("expected ')'");
                p = skip_ws(p + 1, nested);
            } else if (*p == '.') {
                last_start = rule.size();
                n_prev = 1;
                rule.push_back({ElemType::CHAR_ANY, 0});
                p = skip_ws(p + 1, nested);
            } else if (*p == '*') {
                p = skip_ws(p + 1, nested);
                handle_rep(0, UINT64_MAX);
            } else if (*p == '+') {
                p = skip_ws(p + 1, nested);
                handle_rep(1, UINT64_MAX);
            } else if (*p == '?') {
                p = skip_ws(p + 1, nested);
                handle_rep(0, 1);
            } else if (*p == '{') {
                p = skip_ws(p + 1, nested);
                if (!is_digit_ch(*p)) throw std::runtime_error("expected int in {}");
                const char * d0 = p;
                while (is_digit_ch(*p)) ++p;
                const uint64_t lo = std::stoull(std::string(d0, static_cast<size_t>(p - d0)));
                p = skip_ws(p, nested);
                uint64_t hi = UINT64_MAX;
                if (*p == '}') {
                    hi = lo;
                    p = skip_ws(p + 1, nested);
                } else if (*p == ',') {
                    p = skip_ws(p + 1, nested);
                    if (is_digit_ch(*p)) {
                        const char * d1 = p;
                        while (is_digit_ch(*p)) ++p;
                        hi = std::stoull(std::string(d1, static_cast<size_t>(p - d1)));
                        p = skip_ws(p, nested);
                    }
                    if (*p != '}') throw std::runtime_error("expected '}'");
                    p = skip_ws(p + 1, nested);
                } else {
                    throw std::runtime_error("expected ',' or '}'");
                }
                if (lo > MAX_REPEAT) throw std::runtime_error("min repeat exceeds limit");
                if (hi != UINT64_MAX && hi > MAX_REPEAT) hi = UINT64_MAX;
                if (hi != UINT64_MAX && hi < lo) throw std::runtime_error("invalid repeat range");
                handle_rep(lo, hi);
            } else {
                break;
            }
        }
        return p;
    }

    const char * parse_rule(const char * p) {
        const char * e = p;
        while (is_word_ch(*e)) ++e;
        if (e == p) throw std::runtime_error("expected rule name");
        const std::string name(p, static_cast<size_t>(e - p));
        const uint32_t rid = get_sym(p, static_cast<size_t>(e - p));
        p = skip_ws(e, false);
        if (!(p[0] == ':' && p[1] == ':' && p[2] == '=')) throw std::runtime_error("expected '::='");
        p = skip_ws(p + 3, true);
        p = parse_alternates(p, name, rid, false, 0);
        if (*p == '\r') p += (p[1] == '\n') ? 2 : 1;
        else if (*p == '\n') ++p;
        else if (*p) throw std::runtime_error("expected newline or EOF");
        return skip_ws(p, true);
    }

    bool parse(const char * src) {
        try {
            const char * p = skip_ws(src, true);
            while (*p) p = parse_rule(p);
            if (rules.empty()) return false;
            for (const auto & r : rules) {
                if (r.empty()) return false;
                for (const auto & e : r) {
                    if (e.type == ElemType::RULE_REF && (e.value >= rules.size() || rules[e.value].empty())) {
                        return false;
                    }
                }
            }
            return true;
        } catch (...) {
            rules.clear();
            return false;
        }
    }
};

struct TriggerPattern {
    std::string pattern;
    std::regex  regex;

    size_t find(const std::string & input) const {
        auto match_start = [](const std::smatch & m) -> size_t {
            for (size_t i = 1; i < m.size(); ++i) {
                if (m.length(i) > 0) return static_cast<size_t>(m.position(i));
            }
            return static_cast<size_t>(m.position(0));
        };
        std::smatch m;
        if (!pattern.empty() && pattern.front() == '^' && pattern.back() == '$') {
            if (std::regex_match(input, m, regex)) return match_start(m);
        }
        if (std::regex_search(input, m, regex)) return match_start(m);
        return std::string::npos;
    }
};

// Lightweight observer of the model's emitted whitespace after JSON/markup delimiters.
// Allows optional-whitespace bridging to adapt seamlessly between compact, spaced, and indented styles.
struct WsStyleTracker {
    char        last_non_ws   = 0;
    bool        in_ws         = false;
    std::string cur_ws;
    bool        seen_colon    = false;
    bool        seen_comma    = false;
    bool        seen_open     = false;
    std::string ws_colon      = " ";   // default: ": "
    std::string ws_comma      = " ";   // default: ", "
    std::string ws_open       = "";    // default: "{" (no space)

    void observe_bytes(const std::string & s) {
        for (char c : s) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (!in_ws) { in_ws = true; cur_ws.clear(); }
                if (cur_ws.size() < 8) cur_ws.push_back(c);
            } else {
                const std::string & w = in_ws ? cur_ws : empty_str();
                if (last_non_ws == ':') { ws_colon = w; seen_colon = true; }
                else if (last_non_ws == ',') { ws_comma = w; seen_comma = true; }
                else if (last_non_ws == '{' || last_non_ws == '[') { ws_open = w; seen_open = true; }
                in_ws = false;
                cur_ws.clear();
                last_non_ws = c;
            }
        }
    }

    const std::string & preferred_ws_after(char prev_ch) const {
        if (prev_ch == ':') return ws_colon;
        if (prev_ch == ',') return ws_comma;
        if (prev_ch == '{' || prev_ch == '[') return ws_open;
        return empty_str();
    }

    static const std::string & empty_str() {
        static const std::string e;
        return e;
    }
};

} // namespace gspec_detail

// ---------------------------------------------------------------- public result structs

struct ForcedSpan {
    std::string text;             // deterministic forced UTF-8 literal bytes (empty if none or token-forced only)
    int32_t     forced_token = -1;// >= 0 if the very next grammar element mandates a single exact token ID
    bool        strict_unique = false;  // true iff EVERY char/token was strictly unique across all stacks (no opt-ws bridged)
    bool        crossed_opt_ws = false; // true iff an optional-whitespace rule (e.g. JSON `space` / ATEM `ws`) was bridged
    int         steps = 0;        // number of forced codepoints (or 1 for forced_token) collected
};

struct GrammarBranch {
    std::string text;             // literal prefix for this branch (empty if forced_token >= 0)
    int32_t     forced_token = -1;// single forced token branch when applicable
};

// ---------------------------------------------------------------- GrammarStepper

struct GrammarStepper {
    using TokenResolver = gspec_detail::GbnfParser::TokenResolver;

    static constexpr size_t MAX_STACKS = 256;
    static constexpr size_t MAX_ITERS  = 2048;

    std::shared_ptr<const gspec_detail::Rules> rules;
    gspec_detail::Stacks                       stacks;
    gspec_detail::PartialUtf8                  partial_utf8;
    bool                                       valid            = false;
    bool                                       overflow         = false;
    bool                                       lazy             = false;
    bool                                       awaiting_trigger = false;
    std::string                                trigger_buf;
    std::vector<std::pair<int32_t, std::pair<size_t, size_t>>> trigger_buf_pos;
    std::vector<int32_t>                       trigger_tokens;
    std::shared_ptr<const std::vector<gspec_detail::TriggerPattern>> trigger_patterns;
    gspec_detail::WsStyleTracker               ws;

    bool parse(const std::string & gbnf, const std::string & root = "root", TokenResolver resolver = nullptr) {
        *this = GrammarStepper();
        if (gbnf.empty()) return false;

        gspec_detail::GbnfParser parser;
        parser.resolve_tok = std::move(resolver);
        if (!parser.parse(gbnf.c_str())) return false;

        const auto it = parser.sym_ids.find(root);
        if (it == parser.sym_ids.end()) return false;
        const size_t root_id = static_cast<size_t>(it->second);

        gspec_detail::Rules vec_rules = std::move(parser.rules);
        gspec_detail::left_factor_rules(vec_rules);

        const size_t n = vec_rules.size();
        std::vector<bool> vis(n, false), prog(n, false), empty(n, false);
        for (size_t i = 0; i < n; ++i) {
            if (!vis[i] && gspec_detail::detect_left_recursion(vec_rules, i, vis, prog, empty)) {
                return false;
            }
        }

        auto shared_rules = std::make_shared<const gspec_detail::Rules>(std::move(vec_rules));
        gspec_detail::Stacks init_stacks;
        const gspec_detail::Elem * pos = (*shared_rules)[root_id].data();
        for (;;) {
            gspec_detail::Stack st;
            if (!gspec_detail::is_end_of_seq(pos)) st.push_back(pos);
            if (!gspec_detail::advance_stack_bounded(*shared_rules, st, init_stacks, MAX_STACKS, MAX_ITERS)) {
                return false;
            }
            while (!gspec_detail::is_end_of_seq(pos)) ++pos;
            if (pos->type == gspec_detail::ElemType::ALT) ++pos;
            else break;
        }

        rules  = std::move(shared_rules);
        stacks = std::move(init_stacks);
        valid  = !stacks.empty();
        return valid;
    }

    void set_lazy(const std::vector<int32_t> & trig_toks, const std::vector<std::string> & trig_pats) {
        lazy             = true;
        awaiting_trigger = true;
        trigger_buf.clear();
        trigger_buf_pos.clear();
        trigger_tokens   = trig_toks;
        auto pats = std::make_shared<std::vector<gspec_detail::TriggerPattern>>();
        pats->reserve(trig_pats.size());
        for (const auto & p : trig_pats) {
            try {
                gspec_detail::TriggerPattern tp;
                tp.pattern = p;
                tp.regex   = std::regex(p);
                pats->push_back(std::move(tp));
            } catch (...) {
                // Ignore malformed trigger regex cleanly
            }
        }
        trigger_patterns = std::move(pats);
    }

    bool active() const {
        return valid && !awaiting_trigger && !overflow && !stacks.empty();
    }

    bool allows_eog() const {
        if (!valid || awaiting_trigger || overflow) return true;
        for (const auto & s : stacks) {
            if (s.empty()) return true;
        }
        return false;
    }

    // Check whether a candidate token (with its piece) is allowed at the current state.
    bool allows_token(int32_t tok, const std::string & piece, bool is_eog = false) const {
        if (!valid || awaiting_trigger || overflow) return true;
        if (is_eog) return allows_eog();
        if (piece.empty() && tok < 0) return false;

        const auto [cps, p8] = gspec_detail::decode_utf8_str(piece, partial_utf8);
        if (p8.n_remain < 0) return false;

        for (const auto & st : stacks) {
            if (st.empty()) continue;
            const gspec_detail::Elem * pos = st.back();
            if (pos->type == gspec_detail::ElemType::TOKEN) {
                if (static_cast<int32_t>(pos->value) == tok) return true;
                continue;
            }
            if (pos->type == gspec_detail::ElemType::TOKEN_NOT) {
                if (static_cast<int32_t>(pos->value) != tok) return true;
                continue;
            }
            if (piece.empty()) continue;

            gspec_detail::Stacks cur = {st};
            gspec_detail::Stacks nxt;
            bool ok = true;
            for (uint32_t cp : cps) {
                if (!gspec_detail::step_char_stacks(*rules, cur, cp, nxt, MAX_STACKS, MAX_ITERS)) {
                    // On stack budget overflow, fail-open to avoid false rejection
                    return true;
                }
                if (nxt.empty()) { ok = false; break; }
                cur.swap(nxt);
            }
            if (!ok) continue;
            if (p8.n_remain == 0) return true;
            for (const auto & rem : cur) {
                if (rem.empty()) continue;
                const gspec_detail::Elem * rp = rem.back();
                if (rp->type != gspec_detail::ElemType::TOKEN && rp->type != gspec_detail::ElemType::TOKEN_NOT &&
                    gspec_detail::match_partial_char(rp, p8)) {
                    return true;
                }
            }
        }
        return false;
    }

    bool accept_char(uint32_t cp) {
        if (!active()) return false;
        gspec_detail::Stacks nxt;
        if (!gspec_detail::step_char_stacks(*rules, stacks, cp, nxt, MAX_STACKS, MAX_ITERS)) {
            overflow = true;
            return false;
        }
        if (nxt.empty()) return false;
        stacks = std::move(nxt);
        std::string utf;
        gspec_detail::encode_utf8(cp, utf);
        ws.observe_bytes(utf);
        return true;
    }

    bool accept_str(const std::string & s) {
        if (!active()) return false;
        const auto [cps, p8] = gspec_detail::decode_utf8_str(s, partial_utf8);
        if (p8.n_remain < 0) return false;
        gspec_detail::Stacks cur = stacks;
        gspec_detail::Stacks nxt;
        for (uint32_t cp : cps) {
            if (!gspec_detail::step_char_stacks(*rules, cur, cp, nxt, MAX_STACKS, MAX_ITERS)) {
                overflow = true;
                return false;
            }
            if (nxt.empty()) return false;
            cur.swap(nxt);
        }
        stacks       = std::move(cur);
        partial_utf8 = p8;
        ws.observe_bytes(s);
        return true;
    }

    bool accept_token_active(int32_t tok, const std::string & piece) {
        const auto [cps, p8] = gspec_detail::decode_utf8_str(piece, partial_utf8);
        if (p8.n_remain < 0) return false;

        gspec_detail::Stacks stacks_new;
        stacks_new.reserve(stacks.size());

        for (const auto & st : stacks) {
            if (st.empty()) continue;
            const gspec_detail::Elem * pos = st.back();
            if (pos->type == gspec_detail::ElemType::TOKEN || pos->type == gspec_detail::ElemType::TOKEN_NOT) {
                const bool m = (pos->type == gspec_detail::ElemType::TOKEN)
                                   ? (static_cast<int32_t>(pos->value) == tok)
                                   : (static_cast<int32_t>(pos->value) != tok);
                if (m) {
                    gspec_detail::Stack ns(st.begin(), st.end() - 1);
                    if (!gspec_detail::is_end_of_seq(pos + 1)) ns.push_back(pos + 1);
                    if (!gspec_detail::advance_stack_bounded(*rules, ns, stacks_new, MAX_STACKS, MAX_ITERS)) {
                        overflow = true;
                        return false;
                    }
                }
            } else {
                gspec_detail::Stacks cur = {st};
                gspec_detail::Stacks nxt;
                for (uint32_t cp : cps) {
                    if (!gspec_detail::step_char_stacks(*rules, cur, cp, nxt, MAX_STACKS, MAX_ITERS)) {
                        overflow = true;
                        return false;
                    }
                    cur.swap(nxt);
                    if (cur.empty()) break;
                }
                for (auto & s : cur) {
                    if (std::find(stacks_new.begin(), stacks_new.end(), s) == stacks_new.end()) {
                        if (stacks_new.size() >= MAX_STACKS) { overflow = true; return false; }
                        stacks_new.emplace_back(std::move(s));
                    }
                }
            }
        }
        if (stacks_new.empty()) return false;
        stacks       = std::move(stacks_new);
        partial_utf8 = p8;
        ws.observe_bytes(piece);
        return true;
    }

    bool accept_token(int32_t tok, const std::string & piece, bool is_eog = false) {
        if (!valid || overflow) return false;

        if (awaiting_trigger) {
            if (std::find(trigger_tokens.begin(), trigger_tokens.end(), tok) != trigger_tokens.end()) {
                awaiting_trigger = false;
                trigger_buf.clear();
                trigger_buf_pos.clear();
                return accept_token_active(tok, piece);
            }
            const size_t p0 = trigger_buf.size();
            trigger_buf += piece;
            trigger_buf_pos.push_back({tok, {p0, trigger_buf.size()}});
            if (trigger_patterns) {
                for (const auto & tp : *trigger_patterns) {
                    const size_t start = tp.find(trigger_buf);
                    if (start != std::string::npos) {
                        awaiting_trigger = false;
                        bool ok = true;
                        for (const auto & entry : trigger_buf_pos) {
                            const size_t ts = entry.second.first;
                            const size_t te = entry.second.second;
                            if (te <= start) continue;
                            const size_t ps = (ts < start) ? start : ts;
                            const std::string sub = trigger_buf.substr(ps, te - ps);
                            if (!accept_token_active(entry.first, sub)) { ok = false; break; }
                        }
                        trigger_buf.clear();
                        trigger_buf_pos.clear();
                        return ok;
                    }
                }
            }
            return true;
        }

        if (is_eog) return allows_eog();
        return accept_token_active(tok, piece);
    }
};

// ---------------------------------------------------------------- Forced-Span Extractor

namespace gspec_detail {

inline ForcedSpan extract_forced_span_from_stacks(
        const Rules          & rules,
        const Stacks         & init_stacks,
        const WsStyleTracker & ws_tracker,
        int                    max_chars,
        bool                   allow_opt_ws) {
    ForcedSpan out;
    if (init_stacks.empty() || max_chars <= 0) return out;

    Stacks cur = init_stacks;
    Stacks nxt;
    WsStyleTracker local_ws = ws_tracker;
    bool crossed_ws = false;

    for (int step = 0; step < max_chars; ++step) {
        if (cur.empty()) break;

        // If EOG is allowed at this point, nothing further is forced.
        bool eog_ok = false;
        for (const auto & st : cur) {
            if (st.empty()) { eog_ok = true; break; }
        }
        if (eog_ok) break;

        // 1. Check if ALL active stacks require the exact same single TOKEN.
        bool all_same_tok = true;
        int32_t tok_id = -1;
        for (const auto & st : cur) {
            const Elem * pos = st.back();
            if (pos->type != ElemType::TOKEN) { all_same_tok = false; break; }
            const int32_t tid = static_cast<int32_t>(pos->value);
            if (tok_id < 0) tok_id = tid;
            else if (tok_id != tid) { all_same_tok = false; break; }
        }
        if (all_same_tok && tok_id >= 0) {
            if (out.steps == 0) {
                out.forced_token   = tok_id;
                out.strict_unique  = true;
                out.crossed_opt_ws = false;
                out.steps          = 1;
            }
            break;
        }

        // 2. Check if ALL active stacks require the exact same single literal CHAR.
        bool all_same_char = true;
        uint32_t forced_cp = 0;
        bool has_cp = false;
        for (const auto & st : cur) {
            uint32_t cp = 0;
            if (!elem_single_char(st.back(), cp)) { all_same_char = false; break; }
            if (!has_cp) { forced_cp = cp; has_cp = true; }
            else if (forced_cp != cp) { all_same_char = false; break; }
        }
        if (all_same_char && has_cp) {
            if (!step_char_stacks(rules, cur, forced_cp, nxt)) break;
            if (nxt.empty()) break;
            const size_t prev_sz = out.text.size();
            encode_utf8(forced_cp, out.text);
            local_ws.observe_bytes(out.text.substr(prev_sz));
            ++out.steps;
            cur.swap(nxt);
            continue;
        }

        // 3. Optional-whitespace bridge (speculative forced draft across nullable `space` / `ws` rules).
        //    Only bridges when:
        //      - at least one stack accepts ONLY ASCII whitespace, AND
        //      - at least one non-whitespace stack exists, AND
        //      - ALL non-whitespace stacks agree on the exact same single next literal character `cp`.
        if (!allow_opt_ws) break;

        bool has_ws_stack = false;
        bool has_non_ws   = false;
        bool non_ws_same  = true;
        uint32_t non_ws_cp = 0;
        for (const auto & st : cur) {
            const Elem * pos = st.back();
            if (elem_only_ascii_ws(pos)) {
                has_ws_stack = true;
            } else {
                uint32_t cp = 0;
                if (!elem_single_char(pos, cp)) { non_ws_same = false; break; }
                if (!has_non_ws) { non_ws_cp = cp; has_non_ws = true; }
                else if (non_ws_cp != cp) { non_ws_same = false; break; }
            }
        }
        if (!has_ws_stack || !has_non_ws || !non_ws_same) break;

        // Pick preferred whitespace after the last non-ws delimiter (unless already inside whitespace).
        const std::string & pref = local_ws.in_ws
            ? WsStyleTracker::empty_str()
            : local_ws.preferred_ws_after(local_ws.last_non_ws);

        bool bridged = false;
        if (!pref.empty()) {
            if (static_cast<int>(pref.size()) + 1 > max_chars - step) break;
            Stacks after_ws;
            if (step_str_stacks(rules, cur, pref, after_ws) && !after_ws.empty()) {
                Stacks after_cp;
                if (step_char_stacks(rules, after_ws, non_ws_cp, after_cp) && !after_cp.empty()) {
                    out.text += pref;
                    const size_t p0 = out.text.size();
                    encode_utf8(non_ws_cp, out.text);
                    local_ws.observe_bytes(pref);
                    local_ws.observe_bytes(out.text.substr(p0));
                    out.steps += static_cast<int>(pref.size()) + 1;
                    step      += static_cast<int>(pref.size());
                    crossed_ws = true;
                    cur.swap(after_cp);
                    bridged = true;
                }
            }
        }
        if (!bridged) {
            // Fall back to empty optional whitespace (direct transition on non_ws_cp).
            if (!step_char_stacks(rules, cur, non_ws_cp, nxt) || nxt.empty()) break;
            const size_t p0 = out.text.size();
            encode_utf8(non_ws_cp, out.text);
            local_ws.observe_bytes(out.text.substr(p0));
            ++out.steps;
            crossed_ws = true;
            cur.swap(nxt);
        }
    }

    out.crossed_opt_ws = crossed_ws;
    out.strict_unique  = (out.steps > 0) && !crossed_ws;
    return out;
}

} // namespace gspec_detail

// Extract the deterministic forced literal span (or forced single token) from a live GrammarStepper.
inline ForcedSpan grammar_forced_span(
        const GrammarStepper & st,
        int                    max_chars    = 64,
        bool                   allow_opt_ws = true) {
    if (!st.active() || st.partial_utf8.n_remain != 0 || !st.rules) return ForcedSpan{};
    return gspec_detail::extract_forced_span_from_stacks(*st.rules, st.stacks, st.ws, max_chars, allow_opt_ws);
}

// ---------------------------------------------------------------- Finite Branch Extractor (Token-Tree Injection)

namespace gspec_detail {

inline void collect_branches_rec(
        const Rules          & rules,
        const Stacks         & init_stacks,
        const WsStyleTracker & ws_tracker,
        const std::string    & prefix,
        int                    rem_chars,
        int                    max_branches,
        int                    split_depth,
        bool                   allow_opt_ws,
        std::vector<GrammarBranch> & out,
        bool                 & aborted) {
    if (aborted || static_cast<int>(out.size()) > max_branches) { aborted = true; return; }
    if (init_stacks.empty() || rem_chars <= 0) {
        if (!prefix.empty()) out.push_back(GrammarBranch{prefix, -1});
        return;
    }

    // Consume any deterministic prefix first.
    ForcedSpan fs = extract_forced_span_from_stacks(rules, init_stacks, ws_tracker, rem_chars, allow_opt_ws);
    if (fs.forced_token >= 0) {
        if (prefix.empty()) out.push_back(GrammarBranch{"", fs.forced_token});
        else out.push_back(GrammarBranch{prefix, -1});
        return;
    }

    Stacks cur = init_stacks;
    WsStyleTracker local_ws = ws_tracker;
    std::string cur_prefix = prefix;
    int left = rem_chars;
    if (!fs.text.empty()) {
        Stacks adv;
        if (!step_str_stacks(rules, cur, fs.text, adv) || adv.empty()) {
            out.push_back(GrammarBranch{cur_prefix + fs.text, -1});
            return;
        }
        cur_prefix += fs.text;
        local_ws.observe_bytes(fs.text);
        left -= fs.steps;
        cur.swap(adv);
    }

    if (left <= 0 || split_depth <= 0) {
        if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
        return;
    }

    // Check if we can inspect a small finite set of next alternatives at `cur`.
    // Partition optional-whitespace stacks if `allow_opt_ws` is set.
    std::vector<uint32_t> chars;
    std::vector<int32_t>  toks;
    bool has_ws_stack = false;
    bool has_non_ws   = false;
    bool finite_ok    = true;

    for (const auto & st : cur) {
        if (st.empty()) {
            // EOG is also allowed here: cannot treat as closed finite split at top level,
            // though sub-branches after a split can finish here.
            if (prefix.empty() && cur_prefix.empty()) { finite_ok = false; break; }
            continue;
        }
        const Elem * pos = st.back();
        if (allow_opt_ws && elem_only_ascii_ws(pos)) {
            has_ws_stack = true;
            continue;
        }
        has_non_ws = true;
        if (pos->type == ElemType::TOKEN) {
            const int32_t tid = static_cast<int32_t>(pos->value);
            if (std::find(toks.begin(), toks.end(), tid) == toks.end()) {
                toks.push_back(tid);
                if (static_cast<int>(toks.size()) > max_branches) { finite_ok = false; break; }
            }
        } else if (pos->type == ElemType::CHAR) {
            if (!elem_collect_chars(pos, chars, static_cast<size_t>(max_branches))) {
                finite_ok = false;
                break;
            }
        } else {
            finite_ok = false;
            break;
        }
    }

    if (!finite_ok || (!has_non_ws && !has_ws_stack)) {
        if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
        else aborted = true;
        return;
    }

    // Handle pure token-choice branches (e.g. <[10]> | <[11]>) when at the root with no char prefix.
    if (cur_prefix.empty() && chars.empty() && toks.size() >= 2 && static_cast<int>(toks.size()) <= max_branches) {
        for (int32_t tid : toks) out.push_back(GrammarBranch{"", tid});
        return;
    }
    if (!toks.empty() && !chars.empty()) {
        if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
        else aborted = true;
        return;
    }

    // If we only had whitespace stacks (no non-ws alternatives), collect their chars directly.
    if (!has_non_ws && has_ws_stack) {
        for (const auto & st : cur) {
            if (st.empty()) continue;
            if (!elem_collect_chars(st.back(), chars, static_cast<size_t>(max_branches))) {
                finite_ok = false;
                break;
            }
        }
        if (!finite_ok) {
            if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
            else aborted = true;
            return;
        }
    }

    if (chars.size() < 2 || static_cast<int>(chars.size()) > max_branches) {
        if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
        else aborted = true;
        return;
    }

    // If optional whitespace was present before a finite choice (e.g. `space ("true" | "false")`),
    // apply preferred whitespace if valid for all branches.
    if (has_ws_stack && has_non_ws && allow_opt_ws) {
        const std::string & pref = local_ws.in_ws
            ? WsStyleTracker::empty_str()
            : local_ws.preferred_ws_after(local_ws.last_non_ws);
        if (!pref.empty() && static_cast<int>(pref.size()) < left) {
            Stacks after_ws;
            if (step_str_stacks(rules, cur, pref, after_ws) && !after_ws.empty()) {
                // Verify every candidate char is still reachable after `pref`.
                bool all_reach = true;
                Stacks tmp;
                for (uint32_t cp : chars) {
                    if (!step_char_stacks(rules, after_ws, cp, tmp) || tmp.empty()) { all_reach = false; break; }
                }
                if (all_reach) {
                    cur.swap(after_ws);
                    cur_prefix += pref;
                    local_ws.observe_bytes(pref);
                    left -= static_cast<int>(pref.size());
                }
            }
        }
    }

    // Check if splitting here would exceed `max_branches` total leaves.
    if (static_cast<int>(out.size() + chars.size()) > max_branches) {
        if (!cur_prefix.empty()) out.push_back(GrammarBranch{cur_prefix, -1});
        else aborted = true;
        return;
    }

    for (size_t ci = 0; ci < chars.size(); ++ci) {
        const uint32_t cp = chars[ci];
        const int rem_siblings = static_cast<int>(chars.size() - 1 - ci);
        const int child_budget = max_branches - rem_siblings;
        Stacks nxt;
        if (!step_char_stacks(rules, cur, cp, nxt) || nxt.empty()) continue;
        std::string child_prefix = cur_prefix;
        const size_t p0 = child_prefix.size();
        encode_utf8(cp, child_prefix);
        WsStyleTracker child_ws = local_ws;
        child_ws.observe_bytes(child_prefix.substr(p0));

        // Expand child's forced span; allow sub-splitting if budget remains (e.g. "read_file" vs "read_dir").
        const size_t before_n = out.size();
        bool child_abort = false;
        collect_branches_rec(rules, nxt, child_ws, child_prefix, left - 1, child_budget, split_depth - 1, allow_opt_ws, out, child_abort);
        if (child_abort || static_cast<int>(out.size()) > child_budget) {
            // Roll back sub-split and keep the common forced prefix for this child.
            out.resize(before_n);
            ForcedSpan child_fs = extract_forced_span_from_stacks(rules, nxt, child_ws, left - 1, allow_opt_ws);
            out.push_back(GrammarBranch{child_prefix + child_fs.text, -1});
        }
    }
}

} // namespace gspec_detail

// Extract small finite grammar choice branches (e.g., tool names, JSON enums, booleans, required keys).
// Returns 0 branches if the state is unconstrained, single-path (use grammar_forced_span), or high-fanout.
inline std::vector<GrammarBranch> grammar_branch_extract(
        const GrammarStepper & st,
        int                    max_branches = 4,
        int                    max_chars    = 32,
        bool                   allow_opt_ws = true) {
    std::vector<GrammarBranch> out;
    if (!st.active() || st.partial_utf8.n_remain != 0 || !st.rules || max_branches < 2 || max_chars <= 0) {
        return out;
    }
    bool aborted = false;
    gspec_detail::collect_branches_rec(*st.rules, st.stacks, st.ws, "", max_chars, max_branches, 4, allow_opt_ws, out, aborted);
    if (aborted || out.size() < 2 || static_cast<int>(out.size()) > max_branches) {
        out.clear();
        return out;
    }
    // Deduplicate while preserving order.
    std::vector<GrammarBranch> uniq;
    uniq.reserve(out.size());
    for (auto & b : out) {
        const bool dup = std::any_of(uniq.begin(), uniq.end(), [&](const GrammarBranch & x) {
            return x.forced_token == b.forced_token && x.text == b.text;
        });
        if (!dup) uniq.push_back(std::move(b));
    }
    if (uniq.size() < 2) uniq.clear();
    return uniq;
}

// ---------------------------------------------------------------- Draft Filtering & Safe Tokenization Helpers

// Filters a draft token sequence `drafts[0..n-1]` against a cloned GrammarStepper.
// Returns the longest valid prefix length in [0, n].
template <typename PieceFn, typename EogFn>
inline int grammar_filter_drafts(
        const GrammarStepper & st,
        const int32_t        * drafts,
        int                    n,
        PieceFn             && piece_fn,
        EogFn               && eog_fn) {
    if (n <= 0 || !drafts) return 0;
    if (!st.active()) return n;

    GrammarStepper clone = st;
    int valid = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = drafts[i];
        if (tok < 0) break;
        const bool eog = eog_fn(tok);
        const std::string piece = piece_fn(tok);
        if (!clone.allows_token(tok, piece, eog)) break;
        if (!clone.accept_token(tok, piece, eog)) break;
        ++valid;
        if (eog) break;
    }
    return valid;
}

// Tokenize a forced literal string safely and validate every token against a piece/allow/accept oracle.
// Guards against SentencePiece leading-space injection by verifying exact byte-for-byte piece coverage of `text`.
template <typename TokFn, typename PieceFn, typename CheckAcceptFn>
inline int grammar_tokenize_verified_span(
        const std::string & text,
        int                 max_toks,
        TokFn            && tok_fn,
        PieceFn          && piece_fn,
        CheckAcceptFn    && check_and_accept_fn,
        std::vector<int32_t> & out) {
    out.clear();
    if (text.empty() || max_toks <= 0) return 0;

    std::vector<int32_t> raw = tok_fn(text);
    if (raw.empty()) return 0;

    // SentencePiece guard: if tokenizer injected a leading ' ' not present in `text`, retry with "\n" prefix and strip it.
    if (!raw.empty()) {
        const std::string p0 = piece_fn(raw[0]);
        if (!p0.empty() && p0[0] == ' ' && text[0] != ' ') {
            const std::vector<int32_t> nl = tok_fn("\n");
            const std::vector<int32_t> alt = tok_fn("\n" + text);
            if (!nl.empty() && alt.size() > nl.size() &&
                std::equal(nl.begin(), nl.end(), alt.begin())) {
                raw.assign(alt.begin() + static_cast<ptrdiff_t>(nl.size()), alt.end());
            }
        }
    }

    size_t byte_off = 0;
    for (int32_t tok : raw) {
        if (static_cast<int>(out.size()) >= max_toks) break;
        if (tok < 0) break;
        const std::string piece = piece_fn(tok);
        if (piece.empty()) break;
        if (byte_off + piece.size() > text.size()) break;
        if (text.compare(byte_off, piece.size(), piece) != 0) break;
        if (!check_and_accept_fn(tok)) break;
        out.push_back(tok);
        byte_off += piece.size();
    }
    return static_cast<int>(out.size());
}

// Filters `drafts[0..n-1]` and, when enabled and truncated (or empty), splices forced grammar tokens
// after the valid prefix (or extends if `drafts[0..valid-1]` is a strict prefix of the forced draft).
template <typename TokFn, typename PieceFn, typename EogFn>
inline int grammar_filter_and_splice(
        const GrammarStepper & st,
        int32_t              * drafts,
        int                    n,
        int                    max_out,
        bool                   do_filter,
        bool                   do_jump,
        TokFn               && tok_fn,
        PieceFn             && piece_fn,
        EogFn               && eog_fn,
        int                  * n_trimmed = nullptr,
        int                  * n_spliced = nullptr) {
    if (n_trimmed) *n_trimmed = 0;
    if (n_spliced) *n_spliced = 0;
    if (max_out <= 0 || !drafts) return 0;
    const int n_in = std::max(0, std::min(n, max_out));
    if (!st.active()) return n_in;

    GrammarStepper clone = st;
    int valid = 0;
    if (do_filter && n_in > 0) {
        for (int i = 0; i < n_in; ++i) {
            const int32_t tok = drafts[i];
            if (tok < 0) break;
            const bool eog = eog_fn(tok);
            const std::string piece = piece_fn(tok);
            if (!clone.allows_token(tok, piece, eog)) break;
            if (!clone.accept_token(tok, piece, eog)) break;
            ++valid;
            if (eog) break;
        }
        if (n_trimmed) *n_trimmed = n_in - valid;
    } else {
        valid = n_in;
        for (int i = 0; i < valid; ++i) {
            const int32_t tok = drafts[i];
            const bool eog = eog_fn(tok);
            const std::string piece = piece_fn(tok);
            if (!clone.accept_token(tok, piece, eog)) { valid = i; break; }
        }
    }

    if (!do_jump || valid >= max_out) return valid;

    // Only splice forced tokens when we have 0 valid drafts OR we truncated a disallowed tail (so we know
    // the drafter deviated from the grammar right here).
    const bool truncated = do_filter && (valid < n_in);
    if (valid == 0 || truncated) {
        const ForcedSpan span = grammar_forced_span(clone, std::min((max_out - valid) * 12, 96), true);
        if (span.forced_token >= 0) {
            const std::string p = piece_fn(span.forced_token);
            if (clone.allows_token(span.forced_token, p, false)) {
                drafts[valid++] = span.forced_token;
                if (n_spliced) *n_spliced = 1;
            }
        } else if (!span.text.empty()) {
            std::vector<int32_t> ftoks;
            GrammarStepper vclone = clone;
            const int k = grammar_tokenize_verified_span(
                span.text, max_out - valid, tok_fn, piece_fn,
                [&](int32_t tok) {
                    const bool eog = eog_fn(tok);
                    const std::string p = piece_fn(tok);
                    return vclone.allows_token(tok, p, eog) && vclone.accept_token(tok, p, eog);
                },
                ftoks);
            for (int i = 0; i < k; ++i) drafts[valid + i] = ftoks[static_cast<size_t>(i)];
            valid += k;
            if (n_spliced) *n_spliced = k;
        }
    }
    return valid;
}

} // namespace g9
