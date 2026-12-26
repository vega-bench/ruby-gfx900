// The cards of a run: the lists in G9_TSPLIT / G9_RSPLIT / G9_SPLIT / G9_CARDS, and which part of a tensor each rank of a
// split keeps (TensorSlice, used by Weights::load). Host only: no HIP, no ggml. The one place that says how many cards
// Ruby takes (G9_MAX_CARDS).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9 {

constexpr int G9_MAX_CARDS = 8;

// ---- card lists

// NAME=VALUE: why (an option: --name VALUE: why)
[[noreturn]] inline void cards_fail(const std::string & name, const std::string & val, const std::string & why) {
    throw std::runtime_error(name + (name.rfind("--", 0) == 0 ? " " : "=") + val + ": " + why);
}

// the comma-separated numbers of s (spaces around a number are fine, nothing else is); val: the whole value, for the message
inline std::vector<int> parse_int_list(const std::string & name, const std::string & val, const std::string & s, const char * what) {
    std::vector<int> r;
    for (size_t i = 0;;) {
        const size_t k = std::min(s.find(',', i), s.size());
        size_t a = i, b = k;
        while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
        const std::string w = s.substr(a, b - a);
        if (w.empty()) cards_fail(name, val, std::string("an empty ") + what + " (want numbers with commas between them, as 0,1)");
        if (w.size() > 6 || w.find_first_not_of("0123456789") != std::string::npos)
            cards_fail(name, val, "\"" + w + "\" is not a " + what);
        r.push_back(std::stoi(w));
        if (k == s.size()) return r;
        i = k + 1;
    }
}

// G9_ALLOW_DUP_DEVS=1 (testing): a card may be listed more than once, so 3, 4 or 8 ranks run on two cards
inline bool cards_dup_ok() {
    const char * e = getenv("G9_ALLOW_DUP_DEVS");
    return e && atoi(e) != 0;
}

// every card is there (n_dev 0: not checked) and listed once
inline void check_cards(const std::string & name, const std::string & val, const std::vector<int> & devs, int n_dev, bool allow_dup) {
    if ((int) devs.size() > G9_MAX_CARDS)
        cards_fail(name, val, std::to_string(devs.size()) + " cards, at most " + std::to_string(G9_MAX_CARDS));
    allow_dup = allow_dup || cards_dup_ok();
    for (size_t i = 0; i < devs.size(); ++i) {
        if (n_dev > 0 && devs[i] >= n_dev)
            cards_fail(name, val, "no card " + std::to_string(devs[i]) + " (" + std::to_string(n_dev) + " visible, numbered from 0)");
        if (!allow_dup && std::find(devs.begin(), devs.begin() + i, devs[i]) != devs.begin() + i)
            cards_fail(name, val, "card " + std::to_string(devs[i]) + " twice (G9_ALLOW_DUP_DEVS=1 allows it, for testing)");
    }
}

inline std::vector<int> parse_card_list_(const std::string & name, const std::string & val, const std::string & s, int n_dev, bool allow_dup) {
    const std::vector<int> devs = parse_int_list(name, val, s, "card number");
    if (devs.size() < 2) cards_fail(name, val, "one card, want 2 to " + std::to_string(G9_MAX_CARDS) + " (as 0,1)");
    check_cards(name, val, devs, n_dev, allow_dup);
    return devs;
}

// env_name=a,b[,c...]: 2 to G9_MAX_CARDS cards of the n_dev visible ones (0: not checked). Throws std::runtime_error
inline std::vector<int> parse_card_list(const char * env_name, const char * val, int n_dev, bool allow_dup = false) {
    const std::string v = val ? val : "";
    return parse_card_list_(env_name, v, v, n_dev, allow_dup);
}

// The layer split, G9_SPLIT=far,home[:K] or d0,d1,...,home[:K1,K2,...]. Card devs[i] holds layers [cuts[i - 1], cuts[i])
// (from 0 on the first card, to the last layer on the last one); devs.back() is home: the head and the MTP block.
struct SplitSpec {
    std::vector<int> devs;
    std::vector<int> cuts;   // devs.size() - 1 first layers, increasing; empty: the fit check picks them
};

// the caller checks cuts.back() against its layer count
inline SplitSpec parse_pipeline_spec(const char * val, int n_dev, bool allow_dup = false) {
    const std::string name = "G9_SPLIT", v = val ? val : "";
    const size_t colon = v.find(':');
    SplitSpec r;
    r.devs = parse_card_list_(name, v, v.substr(0, colon), n_dev, allow_dup);
    if (colon == std::string::npos) return r;
    r.cuts = parse_int_list(name, v, v.substr(colon + 1), "layer number");
    if (r.cuts.size() != r.devs.size() - 1)
        cards_fail(name, v, std::to_string(r.devs.size()) + " cards need " + std::to_string(r.devs.size() - 1) + " layer number(s) after the colon, not " +
                                std::to_string(r.cuts.size()) + " (each card's first layer, from the second card on)");
    for (size_t i = 0; i < r.cuts.size(); ++i)
        if (r.cuts[i] <= (i ? r.cuts[i - 1] : 0))
            cards_fail(name, v, "the layer numbers must start at 1 or more and increase, so that every card holds a layer");
    return r;
}

// --cards / G9_CARDS, the model replicas: a,b,c is a whole model on each card; with semicolons, each group between them
// is one replica over its cards (0,1;2,3: two replicas of two cards). One card alone is fine. Every group has a card.
inline std::vector<std::vector<int>> parse_replica_groups(const char * val, int n_dev) {
    const std::string name = "--cards", v = val ? val : "";
    std::vector<std::vector<int>> r;
    std::vector<int> all;
    if (v.find(';') == std::string::npos) {
        all = parse_int_list(name, v, v, "card number");
        for (int d : all) r.push_back({d});
    } else {
        for (size_t i = 0;;) {
            const size_t k = std::min(v.find(';', i), v.size());
            r.push_back(parse_int_list(name, v, v.substr(i, k - i), "card number"));
            all.insert(all.end(), r.back().begin(), r.back().end());
            if (k == v.size()) break;
            i = k + 1;
        }
    }
    check_cards(name, v, all, n_dev, false);
    return r;
}

// ---- a rank's part of a tensor

// the cut of a tensor for a split over n ranks: every `chunk` consecutive rows (dim 1) or row elements (dim 0) are cut in
// n equal parts and one is kept. dim -1: the whole tensor.
// same: sums in the whole matrix's order (V4Layout::cut); full: and in the whole matrix's layout.
// rep: that many neighbouring ranks keep the same part (n / rep parts): fewer KV heads than ranks.
struct TensorSlice { int dim = -1; int64_t chunk = 0; bool same = false, full = false; int rep = 1; };

struct SlicePart {
    int     parts = 1;   // parts a chunk is cut in (n_parts / rep)
    int     part = 0;    // the one kept
    int64_t step = 0;    // its rows or row elements
};

// what rank `part` of n_parts keeps of tensor `name` (ne, blck: elements a ggml block); throws when it does not divide
inline SlicePart slice_part(const TensorSlice & s, const int64_t * ne, int64_t blck, int part, int n_parts, const std::string & name) {
    if (n_parts < 2 || part < 0 || part >= n_parts)
        throw std::runtime_error("weights: no part " + std::to_string(part) + " of " + std::to_string(n_parts) + " (" + name + ")");
    const int64_t C = s.chunk;
    SlicePart p;
    bool ok = s.dim >= 0 && s.dim <= 1 && s.rep >= 1 && n_parts % s.rep == 0;
    if (ok) {
        p.parts = n_parts / s.rep;
        p.part = part / s.rep;
        ok = C >= p.parts && C % p.parts == 0 && ne[s.dim] % C == 0 && (s.dim || (C / p.parts) % blck == 0);
    }
    if (!ok) {
        if (n_parts == 2) throw std::runtime_error("weights: cannot halve " + name);
        throw std::runtime_error("weights: cannot cut " + name + " in " + std::to_string(n_parts) + " parts (dim " + std::to_string(s.dim) + ", chunk " +
                                 std::to_string(C) + ", rep " + std::to_string(s.rep) + ")");
    }
    p.step = C / p.parts;
    return p;
}

// copies the kept part of src (the whole tensor in the file's type: blocks of blck elements, bs bytes) to out; returns its end
inline uint8_t * slice_copy(const TensorSlice & s, const SlicePart & p, const int64_t * ne, int64_t blck, size_t bs, const uint8_t * src, uint8_t * out) {
    auto row = [&](int64_t n) { return (size_t) (n / blck) * bs; };
    const size_t rb = row(ne[0]);
    const int64_t nmat = ne[2] * ne[3], c1 = p.part * p.step;
    for (int64_t m = 0; m < nmat; ++m) {
        const uint8_t * mp = src + (size_t) (m * ne[1]) * rb;
        if (s.dim == 1) {
            const size_t n = (size_t) p.step * rb;
            for (int64_t c0 = 0; c0 < ne[1]; c0 += s.chunk, out += n) memcpy(out, mp + (size_t) (c0 + c1) * rb, n);
        } else {
            const size_t n = row(p.step);
            for (int64_t r = 0; r < ne[1]; ++r)
                for (int64_t c0 = 0; c0 < ne[0]; c0 += s.chunk, out += n) memcpy(out, mp + (size_t) r * rb + row(c0 + c1), n);
        }
    }
    return out;
}

} // namespace g9
