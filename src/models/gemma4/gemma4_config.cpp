#include "gemma4_config.h"
#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace g9 {

static void need(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("gemma4: " + what);
}

int Gemma4Config::max_q() const {
    int m = 0;
    for (int i = 0; i < n_layer; ++i) m = std::max(m, n_head * hd(i));
    return m;
}
int Gemma4Config::max_kv() const {
    int m = 0;
    for (int i = 0; i < n_layer; ++i) m = std::max(m, kv_width(i));
    return m;
}
size_t Gemma4Config::global_row_bytes() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i) if (!is_swa[i]) n += (size_t) kv_width(i) * 2 * 2;
    return n;
}
size_t Gemma4Config::sliding_row_bytes() const {
    size_t n = 0;
    for (int i = 0; i < n_layer; ++i) if (is_swa[i]) n += (size_t) kv_width(i) * 2 * 2;
    return n;
}

std::string Gemma4Config::summary() const {
    std::ostringstream o;
    const int glob = (int) std::count(is_swa.begin(), is_swa.end(), false);
    o << "gemma4: " << n_layer << " layers (" << n_layer - glob << " sliding-window " << n_swa << ", " << glob << " global), embd " << n_embd
      << ", vocab " << n_vocab << ", ctx " << n_ctx_train << "\n  attention: " << n_head << " q heads x " << head_dim_swa << " (sliding, RoPE base "
      << rope_base_swa << ") / x " << head_dim << " (global, base " << rope_base << ")\n  moe: " << n_expert << " experts, top " << n_expert_used
      << " (softmax, renormalised), expert ff " << expert_ff << ", beside a dense ff " << n_ff << "; softcap " << softcap << ", eps " << eps
      << "\n  f16 KV " << global_row_bytes() / 1024.0 << " KiB/token (global layers), " << sliding_row_bytes() / 1024.0
      << " KiB/token of window (sliding layers)\n  global layers:";
    for (int i = 0; i < n_layer; ++i) if (!is_swa[i]) o << " " << i;
    return o.str();
}

Gemma4Config load_gemma4_config(const GGUFFile & f) {
    Gemma4Config c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.head_dim = (int) f.get_int(".attention.key_length");
    c.head_dim_swa = (int) f.get_int(".attention.key_length_swa");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.softcap = (float) f.get_f(".final_logit_softcapping", 0.0);
    c.rope_base = (float) f.get_f(".rope.freq_base");
    c.rope_base_swa = (float) f.get_f(".rope.freq_base_swa", 10000.0);
    need(c.n_layer > 0 && c.n_layer <= 256 && c.n_embd > 0 && c.n_head > 0 && c.n_ctx_train > 0 && c.n_swa > 0, "zero shape");
    // the small (E2B, E4B) and dense (12B, 31B) models have other blocks
    need(f.get_int(".embedding_length_per_layer_input", 0) == 0, "per-layer embeddings (E2B, E4B) are not supported");
    need(f.get_int(".attention.shared_kv_layers", 0) == 0, "layers that share a KV cache are not supported");
    need(f.has(".expert_count") && f.get_int(".expert_count") > 0, "only the model with experts (26B-A4B) is supported");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    const auto ff = f.get_int_arr(".feed_forward_length", c.n_layer), kv = f.get_int_arr(".attention.head_count_kv", c.n_layer),
               sw = f.get_int_arr(".attention.sliding_window_pattern", c.n_layer);
    need((int) ff.size() == c.n_layer && (int) kv.size() == c.n_layer && (int) sw.size() == c.n_layer, "per-layer array length");
    c.n_ff = (int) ff[0];
    for (auto x : ff) need(x == c.n_ff, "feed_forward_length differs between layers");
    need(c.n_expert == 128 && c.n_expert_used == 8, "128 experts, top 8 only");   // the router and grouping kernels
    need(c.head_dim == 512 && c.head_dim_swa == 256, "global heads of 512 and sliding heads of 256 only");   // the attention kernels
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim && (int) f.get_int(".attention.value_length_swa", c.head_dim_swa) == c.head_dim_swa, "value_length != key_length");
    need((int) f.get_int(".rope.dimension_count", c.head_dim) == c.head_dim && (int) f.get_int(".rope.dimension_count_swa", c.head_dim_swa) == c.head_dim_swa, "partial RoPE");
    need((c.n_embd == 2816 || c.n_embd == 256) && c.n_ff % 64 == 0 && c.expert_ff % 64 == 0, "an embedding_length without kernels (26B-A4B: 2816), or a feed-forward width not a multiple of 64");
    for (int i = 0; i < c.n_layer; ++i) {
        c.is_swa.push_back(sw[i] != 0);
        c.n_head_kv.push_back((int) kv[i]);
        need(c.n_head == (sw[i] ? 2 : 8) * kv[i], "a sliding layer needs 2 q heads a kv head, a global one 8");
    }
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "token_embd shape");
    return c;
}

} // namespace g9
