// g9-share.h: whose prompt prefix a request may take from another slot's cache, and from which slot (GlimmerEngine --slots N,
// G9_GL_PREFIX_SHARE, g9-server-glimmer.inc). No GPU, no model: tested on the CPU in tests/test_share.cpp.
//
// A copied prefix shows: the request is answered sooner, and its usage counts the tokens as cached. So a copy tells the
// client that somebody's chat starts with the same tokens as its prompt, and a client that may try prompts can find out
// what that chat says. The rule here is therefore about who may learn that, not about the copy:
//
//   Mode::off      (default) no request takes anything from another slot
//   Mode::session  only from a slot whose tokens belong to the request's own session key (the X-Ruby-Session header, see
//                  session_key() in g9-server.cpp). A request without a key has no session: it takes from nobody and
//                  nobody takes from it
//   Mode::all      from any slot, key or no key: the operator says that every client of this server may see the others'
//                  prompts (one person, or one team behind a gateway)
//
// A slot's owner is the key of the last request that took the slot: every token the slot then holds is of that request's
// prompt or of its reply (the engine cuts the slot back to what the two prompts share in the same turn it changes the owner).
// pick_donor() does not look at a slot the request may not take from: not at its tokens, not at its length, not at its
// checkpoints. So neither the choice nor the time it takes depends on another session's chat.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace g9share {

enum class Mode { off, session, all };

// G9_GL_PREFIX_SHARE's value. Unset, empty, "0", "off": off. "session": session. "all": all. Anything else is off too, and
// *known = false (the server says so): a typing error must not share.
inline Mode parse_mode(const char * v, bool * known = nullptr) {
    if (known) *known = true;
    if (!v || !*v || !strcmp(v, "0") || !strcmp(v, "off")) return Mode::off;
    if (!strcmp(v, "session")) return Mode::session;
    if (!strcmp(v, "all")) return Mode::all;
    if (known) *known = false;
    return Mode::off;
}
inline const char * mode_name(Mode m) { return m == Mode::all ? "all" : m == Mode::session ? "session" : "off"; }

// may a request with session key `key` take from a slot whose tokens belong to `owner`?
inline bool may_take(Mode m, const std::string & key, const std::string & owner) {
    if (m == Mode::all) return true;
    return m == Mode::session && !key.empty() && key == owner;
}

// the tokens of a prompt a copy may cover: text up to the first image row (a negative id), never the last token (it is
// read again for its logits)
inline size_t text_limit(const std::vector<int32_t> & T) {
    size_t lim = T.empty() ? 0 : T.size() - 1;
    for (size_t i = 0; i < lim; ++i) if (T[i] < 0) return i;
    return lim;
}

// another slot as a request sees it. ok: its state is what its tokens say (between two passes, not after an error) and it
// keeps checkpoints. min_rewind: the shortest prefix its sliding-window rings can still go back to (0: any)
struct DonorView {
    bool ok = false;
    const std::string * owner = nullptr;
    const std::vector<int32_t> * cur = nullptr;
    size_t min_rewind = 0;
};
// what to copy: n tokens from `slot` (-1: nothing); live: with the slot's rings as they are, else with its checkpoint at n
struct Pick { int slot = -1; size_t n = 0; bool live = false; };

// The slot a request takes its prefix from. T: its prompt, key: its session key, self: its own slot, have: the tokens its
// own slot (or the archive) already gives it, min_gain: a copy must give at least that many more.
// From a slot it may take from (may_take) the request can have
//   - the whole prefix c it shares with the slot's tokens (within text_limit), when the slot's rings can go back to c
//     (c is all the slot holds, or c >= min_rewind), or else
//   - the slot's longest checkpoint within c: ckpt(slot, c, above) returns its length (above < length <= c; 0: none).
// The longest wins, then the lower slot. ckpt is asked only about slots that passed may_take.
template <class Ckpt>
inline Pick pick_donor(Mode mode, const std::string & key, const std::vector<int32_t> & T, int self, size_t have, size_t min_gain,
                       const std::vector<DonorView> & v, Ckpt ckpt) {
    Pick best;
    if (mode == Mode::off) return best;
    const size_t lim = text_limit(T), least = have + (min_gain > 0 ? min_gain : 1);
    if (lim < least) return best;
    for (int s = 0; s < (int) v.size(); ++s) {
        const DonorView & d = v[(size_t) s];
        if (s == self || !d.ok || !d.owner || !d.cur) continue;
        if (!may_take(mode, key, *d.owner)) continue;   // before anything of the slot is read
        const std::vector<int32_t> & c = *d.cur;
        size_t n = 0;
        while (n < c.size() && n < lim && c[n] == T[n]) ++n;
        if (n < least || n <= best.n) continue;
        if (n == c.size() || n >= d.min_rewind) { best.slot = s; best.n = n; best.live = true; continue; }
        const size_t k = ckpt(s, n, (best.n > least - 1 ? best.n : least - 1));
        if (k > best.n && k >= least && k <= n) { best.slot = s; best.n = k; best.live = false; }
    }
    return best;
}

} // namespace g9share
