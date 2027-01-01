#pragma once
#include "gguf_file.h"
#include <string>
#include <vector>

namespace g9 {

// Gemma 4 with experts (arch "gemma4", 26B-A4B). llama.cpp src/models/gemma4.cpp is the reference.
//   x = embd * sqrt(n_embd)
//   per layer: a = attn(rms(x) * attn_norm)      q / k: per-head rms * weight, then RoPE; v: per-head rms without a weight;
//                                                softmax(q k) v, no scale. Sliding layers: heads of head_dim_swa, a window of
//                                                n_swa keys. Global layers: heads of head_dim, RoPE divided by rope_freqs
//              r = x + rms(a) * post_attention_norm
//              d = down(gelu(gate . n) * (up . n)), n = rms(r) * ffn_norm
//              e = sum over the top n_expert_used of w_i * scale_i * expert_i(rms(r) * pre_ffw_norm_2)
//                  w: softmax(gate_inp . (rms(r) / sqrt(n_embd) * gate_inp_scale)), renormalised over the chosen
//              x = (r + rms(rms(d) * post_ffw_norm_1 + rms(e) * post_ffw_norm_2) * post_ffw_norm) * layer_output_scale
//   logits = softcap * tanh((embd . rms(x) * output_norm) / softcap)
struct Gemma4Config {
    int n_layer = 0, n_embd = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, head_dim = 0, head_dim_swa = 0, n_swa = 0;
    int n_ff = 0, n_expert = 0, n_expert_used = 0, expert_ff = 0;
    float eps = 0, softcap = 0, rope_base = 0, rope_base_swa = 0;
    std::vector<int> n_head_kv;     // per layer
    std::vector<bool> is_swa;       // per layer
    int hd(int i) const { return is_swa[i] ? head_dim_swa : head_dim; }
    int kv_width(int i) const { return n_head_kv[i] * hd(i); }   // the k (and v) values a token has in layer i
    int max_q() const;
    int max_kv() const;
    size_t global_row_bytes() const;    // fp16 K + V of a token, all global layers: the part that grows with the context
    size_t sliding_row_bytes() const;   // the same of the sliding layers, kept for a window only
    std::string summary() const;
};

Gemma4Config load_gemma4_config(const GGUFFile & f);   // throws on a shape the engine has no kernels for

} // namespace g9
