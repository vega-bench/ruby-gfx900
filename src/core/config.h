// Model configs, every shape read from GGUF metadata (nothing hard-coded).
#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include "gguf_file.h"
#include "gemma4_config.h"

namespace g9 {

enum class Arch { QWEN35, INKLING, GLIMMER, FLINT, NEMOCHONK, NEMOTRON, GEMMA4 };   // NEMOTRON: Nemotron-Labs-Cascade-3-30B-A3B

// Qwen3.8 dense hybrid (arch "qwen35"): gated-delta-net layers + full attention every N, optional MTP (nextn) blocks.
// Its MoE variant (arch "qwen35moe", Qwen3.6-35B-A3B): the same blocks, every FFN a routed MoE plus a shared expert.
struct QwenConfig {
    int n_layer_all = 0;       // block_count (trunk + nextn)
    int n_nextn = 0;           // nextn_predict_layers (MTP blocks after the trunk)
    int n_layer = 0;           // trunk layers
    int n_embd = 0, n_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;   // full attention; q projection is 2*head_dim per head (q + gate)
    float eps = 0;
    float rope_base = 0;
    int rope_dims = 0;         // rotated dims of head_dim
    int rope_sections[4] = {0, 0, 0, 0};
    int ssm_conv = 0;          // conv kernel
    int ssm_inner = 0;         // value dim (= n_v_heads * head_v_dim)
    int ssm_state = 0;         // head_k_dim = head_v_dim(state)
    int ssm_v_heads = 0;       // time_step_rank
    int ssm_k_heads = 0;       // group_count
    std::vector<bool> is_recr; // per block (n_layer_all); nextn blocks are attention
    bool has_mtp = false;      // the nextn block's tensors are present
    float attn_scale = 0;      // 1/sqrt(head_dim) unless attention.scale is given
    // qwen35moe (llama.cpp build_moe_ffn, softmax gating): the top n_expert_used of softmax(router . x), weights
    // renormalised over the chosen (x expert_weights_scale), SwiGLU experts of expert_ff; plus a SwiGLU shared expert
    // of shexp_ff scaled by sigmoid(w . x). n_ff is then shexp_ff (the dense FFN buffers serve the shared expert).
    bool moe = false;
    int n_expert = 0, n_expert_used = 0, expert_ff = 0, shexp_ff = 0;
    int n_shexp = 0;
    bool exp_weights_norm = false;
    float expert_weights_scale = 1.0f;
    bool gate_up_merged = false;   // ffn_gate_up_exps [E, 2 expert_ff, n_expert] (convert --fuse-gate-up-exps): gate rows first

    // qwen4exp (Qwen4-35B-A3B, llama.cpp src/models/qwen4exp.cpp): the qwen35moe blocks (moe = true) plus
    // - hyper-connections: the residual is hc streams of n_embd; a mixer (hc_*_norm, hc_*_down_inject, hc_*_up) makes
    //   each block's input, the block output is added back to every stream with weight 2 sigmoid(inject_s); the final
    //   mixer output_hc_* replaces output_norm; no attn_norm / post_attention_norm
    // - the GDN gated norm uses sigmoid(z) (qwen35: silu(z)); attn_qkv_gate = attn_qkv | attn_gate rows, ssm_beta_alpha
    //   = ssm_beta | ssm_alpha rows (row views at load)
    // - PLE: an n-gram embedding (per_layer_token_embd, file 2, host mmap) added into the residual before ple_layer's mixer
    // - QSA: the attention layers pick the top idx_topk / idx_pool blocks of idx_pool cells with a small indexer
    bool qwen4 = false;
    int hc = 1, hc_rank = 0;                  // streams, mixer low rank (down_inject rows = hc_rank + hc)
    int ple_layer = -1, ple_ngram = 0, ple_heads_per = 0, ple_conv = 0, ple_dim = 0;
    int ple_eos = -1, ple_img = -1;
    std::vector<uint64_t> ple_mult;           // ngram multipliers (uint64 wrapping products)
    std::vector<int64_t> ple_off, ple_vocab;  // per head: table row offset, rows
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_pool = 0;   // QSA indexer: heads, head dim, top-k cells, cells a block
    int ple_heads() const { return (ple_ngram - 1) * ple_heads_per; }
    int hcw() const { return hc * n_embd; }   // residual floats a token

    int head_v_dim() const { return ssm_inner / ssm_v_heads; }
    int key_dim() const { return ssm_state * ssm_k_heads; }
    int conv_dim() const { return 2 * key_dim() + ssm_inner; }
    int n_attn_layers() const;
    size_t gdn_state_bytes() const;   // one sequence, all recurrent layers: ssm (fp32) + conv
    size_t kv_bytes_per_token(int k_bytes_x2, int v_bytes_x2) const;   // per token, bytes x2 (to allow 8.5/32 types)
    size_t moe_row_bytes() const;     // MoE scratch a (token, expert) row (0 unless moe): q8_1 input, gate / up / h / down
    size_t moe_token_bytes() const;   // MoE scratch a token: router logits, ids / weights / shared gate, shared expert out
};

// Inkling 2 Mini, arch "inkling2" (num_loops/loop.core_*) or "inkling2_loop" (loop.count/start/end/varying).
// Blocks are stored once; blocks [loop_start, loop_end) run loop_count times. Per-block arrays are normalised to n_block.
struct InklingConfig {
    std::string arch_key;
    int n_block = 0;           // stored blocks (tensor table)
    int n_eval = 0;            // layer evaluations per token
    int loop_start = 0, loop_end = 0, loop_count = 1, gate_rank = 0;
    bool loop_varying = false;
    int n_embd = 0, n_ff = 0, n_vocab = 0, n_vocab_unpadded = 0, n_ctx_train = 0;
    int n_expert = 0, n_expert_used = 0, expert_ff = 0;
    std::vector<int> n_head, n_head_kv;   // per block
    std::vector<bool> is_swa;             // per block
    int head_dim = 0, head_dim_swa = 0;
    int n_swa = 0, l_cache = 0, attn_res_block = 0;
    int rel_length = 0, rel_extent = 0, log_scale_floor = 0;
    float eps = 0, expert_weights_scale = 0, situ_beta = 0, situ_linear_beta = 0, softcap = 0;
    float qk_clip = 0, rel_clip = 0, log_scale_alpha = 0;
    int rope_dims = 0;

    std::vector<int> eval_block() const;  // block index for each evaluation
};

// Muse Glimmer 1.5 (arch "muse-glimmer"; llama.cpp src/models/muse-glimmer.cpp): a dense GQA transformer.
//   x = rms(embd)                                   (no weight, eps)
//   per layer: a = attn(rms(x) * attn_norm)         (q / k: per-head rms * attn_q_norm / attn_k_norm; RoPE NORM only on
//                                                    SWA layers, the global ones are NoPE; out = softmax(q k / sqrt(hd)) v
//                                                    * sigmoid(attn_gate . xn), then attn_output)
//              x = x + rms(a, 1e-8) * post_attention_norm
//              f = down(silu(gate . xn2) * (up . xn2)), xn2 = rms(x) * ffn_norm
//              x = x + rms(f, 1e-8) * post_ffw_norm
//   logits = softcap * tanh(logit_scale * (output . rms(x) * output_norm) / softcap)
// is_swa (sliding_window_pattern): a layer sees keys p - n_swa + 1 .. p (llama.cpp LLAMA_SWA_TYPE_STANDARD) and is rotated;
// the others see 0 .. p, unrotated.
struct GlimmerConfig {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int n_swa = 0;                 // sliding window (keys a SWA layer sees, its own position included)
    std::vector<bool> is_swa;      // per layer
    float eps = 0;                 // attention.layer_norm_rms_epsilon (embd, attn, q / k, ffn, output norms)
    float post_eps = 1e-8f;        // post_attention_norm / post_ffw_norm (muse-glimmer.cpp: post_norm_eps)
    float rope_base = 0, rope_base_swa = 0;
    float logit_scale = 1.0f, softcap = 0.0f;   // softcap 0: none
    float attn_scale = 0;          // 1 / sqrt(head_dim)
    int n_global() const { int n = 0; for (bool s : is_swa) n += s ? 0 : 1; return n; }
    int n_swa_layers() const { return n_layer - n_global(); }
};

// Flint (arch "flint", RecursiveSI): attention + MoE. q / k RMS-normed per head, attention sinks, sliding-window
// layers (window n_swa keys) that also carry RoPE (NEOX, has_rope); the full-attention layers have no RoPE. The first
// n_dense_lead layers a dense SwiGLU FFN, the others a sigmoid-routed MoE (top n_expert_used, weights renormalised)
// plus an ungated shared expert. llama.cpp src/models/flint.cpp is the reference.
struct FlintConfig {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_swa = 0, n_dense_lead = 0;
    int n_expert = 0, n_expert_used = 0, expert_ff = 0, shexp_ff = 0, gating = 0;
    bool weights_norm = true;
    float weights_scale = 1.0f, eps = 1e-6f, rope_base = 10000.0f;
    std::vector<bool> is_swa, has_rope;   // per layer
    int n_full() const { int n = 0; for (bool b : is_swa) n += !b; return n; }
};

// Mistral 5 / NemoChonk (arch "nemochonk"; llama.cpp src/models/nemochonk.cpp):
//   3-stream wide residual (hc_mult = 3), interleaved Gated DeltaProduct (GDP, P = 3 Householder steps) and NoPE
//   Sparse-MQA + 4-head Lightning Indexer (top 2048), dense Clamped ReLU^2 FFNs (clamp 16.0) and Latent Shortcut MoE
//   (512 MXFP4 routed experts, top 10 sigmoid + bias, latent dim 768, 1 shared expert).
struct NemoChonkConfig {
    int n_layer = 0, n_layer_all = 0, n_nextn = 0;
    int n_embd = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, head_dim = 0;
    int idx_heads = 0, idx_dim = 0, idx_topk = 0;
    int ssm_conv = 4, ssm_inner = 0, ssm_state = 128, ssm_groups = 0, ssm_householder = 3;
    float ssm_decay_min = 0.0f;
    int hc_mult = 3;
    int moe_latent = 0, n_expert = 0, n_expert_used = 0, n_expert_shared = 1;
    float expert_weights_scale = 1.0f, relu_clamp = 16.0f;
    bool expert_weights_norm = true, router_bias_on_logits = false;
    float eps_rms = 1e-5f, eps_ln = 1e-6f;
    std::vector<int> head_count_kv;    // per layer: 0 = GDP, 1 = Sparse-MQA
    std::vector<int> ffn_dense;        // per layer: >0 = dense FFN hidden dim
    std::vector<int> ffn_exp;          // per layer: >0 = MoE expert hidden dim

    bool is_recr(int il) const { return head_count_kv[il] == 0; }
    int ssm_v_dim() const { return ssm_inner / ssm_groups; }
    int gdp_conv_dim() const { return ssm_groups * (ssm_state + ssm_householder * (ssm_state + ssm_v_dim())); }
    int n_attn_layers() const { int n = 0; for (int i = 0; i < n_layer; ++i) n += !is_recr(i); return n; }
    int n_moe_layers() const { int n = 0; for (int i = 0; i < n_layer; ++i) n += ffn_exp[i] > 0; return n; }
};

struct ModelConfig {
    Arch arch;
    QwenConfig qwen;
    InklingConfig ink;
    GlimmerConfig glim;
    FlintConfig flint;
    NemoChonkConfig nemo;
    Gemma4Config gemma;
    std::string summary() const;
};

ModelConfig load_clef_config(const GGUFFile & f);
ModelConfig load_config(const GGUFFile & f);   // throws on anything inconsistent

// the Qwen4 n-gram table t against the model: row width, and (G9_LOAD_CHECK) every row the heads can read is in the table
void check_ple_table(const QwenConfig & c, const TensorInfo & t, const std::string & where);

} // namespace g9
