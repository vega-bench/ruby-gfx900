#include "config.h"
#include <stdexcept>
#include <sstream>
#include <set>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <climits>

namespace g9 {

static void need(bool c, const std::string & what) {
    if (!c) throw std::runtime_error("config: " + what);
}
// a 2.1.3 check of a crafted or mismatched file (G9_LOAD_CHECK=0: skipped, as 2.1.2)
static void need2(bool c, const std::string & what) {
    if (load_checks()) need(c, what);
}

int QwenConfig::n_attn_layers() const {
    int n = 0;
    for (int i = 0; i < n_layer; ++i) n += !is_recr[i];
    return n;
}

size_t QwenConfig::gdn_state_bytes() const {
    size_t n_recr = 0;
    for (int i = 0; i < n_layer; ++i) n_recr += is_recr[i];
    const size_t ssm = (size_t) ssm_v_heads * head_v_dim() * ssm_state * 4;
    const size_t conv = (size_t) (ssm_conv - 1) * conv_dim() * 4;
    return n_recr * (ssm + conv);
}

size_t QwenConfig::kv_bytes_per_token(int kx2, int vx2) const {
    const size_t per = (size_t) n_head_kv * head_dim;
    return (size_t) n_attn_layers() * per * (kx2 + vx2) / 2;
}

size_t QwenConfig::moe_row_bytes() const {
    if (!moe) return 0;
    const size_t q8 = 36;   // a q8_1 block of 32
    return (size_t) n_embd / 32 * q8 + 2 * (size_t) expert_ff * 4 + (size_t) expert_ff / 32 * q8 + (size_t) n_embd * 4 + 8 * 4;
}

size_t QwenConfig::moe_token_bytes() const {
    return moe ? (size_t) n_expert * 4 + (size_t) n_expert_used * 8 + 4 + (size_t) n_embd * 4 : 0;
}

static int count_blocks(const GGUFFile & f) {
    std::set<int> b;
    for (auto & t : f.tensors())
        if (t.name.rfind("blk.", 0) == 0) {
            if (!load_checks()) { b.insert(std::stoi(t.name.substr(4))); continue; }
            const int i = blk_index(t.name);
            need(i >= 0 && i < 4096, "tensor " + t.name + ": not blk.<0 .. 4095>.<name>");
            b.insert(i);
        }
    int n = b.empty() ? 0 : *b.rbegin() + 1;
    need((int) b.size() == n, "block indices are not contiguous");
    return n;
}

static QwenConfig load_qwen(const GGUFFile & f) {
    QwenConfig c;
    c.qwen4 = f.arch() == "qwen4exp" || f.arch() == "clef2";
    c.moe = f.arch() == "qwen35moe" || c.qwen4;
    c.n_layer_all = (int) f.get_int(".block_count");
    c.n_nextn = (int) f.get_int(".nextn_predict_layers", 0);
    c.n_layer = c.n_layer_all - c.n_nextn;
    need2(c.n_layer_all >= 1 && c.n_layer_all <= 4096 && c.n_nextn >= 0 && c.n_layer >= 1, "block_count / nextn_predict_layers");
    c.n_embd = (int) f.get_int(".embedding_length");
    need2(c.n_embd > 0 && c.n_embd % 32 == 0, "embedding_length (a positive multiple of 32)");
    if (c.moe) {   // no feed_forward_length: the experts' and the shared expert's widths
        c.n_expert = (int) f.get_int(".expert_count");
        c.n_expert_used = (int) f.get_int(".expert_used_count");
        c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
        c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length");
        const double ws = f.get_f(".expert_weights_scale", 0.0);
        c.expert_weights_scale = ws != 0.0 ? (float) ws : 1.0f;   // llama.cpp applies it only when != 0 and != 1
        c.n_ff = c.shexp_ff;
        need(c.n_expert >= 1 && c.n_expert <= 256 && c.n_expert_used >= 1 && c.n_expert_used <= 32 && c.n_expert_used <= c.n_expert,
             "expert counts (the router kernel takes <= 256 experts, top <= 32)");
        need(c.expert_ff % 32 == 0 && c.shexp_ff % 32 == 0, "expert ff % 32");
    } else {
        c.n_ff = (int) f.get_int(".feed_forward_length");
    }
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    need2(c.n_head > 0 && c.n_head_kv > 0 && c.n_head % c.n_head_kv == 0, "attention head counts");
    c.head_dim = (int) f.get_int(".attention.key_length", c.n_embd / c.n_head);
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim, "key_length != value_length");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    c.rope_dims = (int) f.get_int(".rope.dimension_count", c.head_dim);
    if (f.has(".rope.dimension_sections")) {
        auto s = f.get_int_arr(".rope.dimension_sections");
        need(s.size() <= 4, "rope sections");
        for (size_t i = 0; i < s.size(); ++i) c.rope_sections[i] = (int) s[i];
    }
    const double sc = f.get_f(".attention.scale", 0.0);
    c.attn_scale = sc != 0.0 ? (float) sc : 1.0f / sqrtf((float) c.head_dim);
    c.ssm_conv = (int) f.get_int(".ssm.conv_kernel");
    c.ssm_inner = (int) f.get_int(".ssm.inner_size");
    c.ssm_state = (int) f.get_int(".ssm.state_size");
    c.ssm_v_heads = (int) f.get_int(".ssm.time_step_rank");
    c.ssm_k_heads = (int) f.get_int(".ssm.group_count");
    need2(c.ssm_v_heads > 0 && c.ssm_k_heads > 0 && c.ssm_state > 0 && c.ssm_conv >= 1, "ssm head counts / state / conv kernel");
    need(c.ssm_inner % c.ssm_v_heads == 0, "ssm inner % v heads");
    need(c.head_v_dim() == c.ssm_state, "head_v_dim != state size (ggml_gated_delta_net needs S_k == S_v)");
    need(c.ssm_v_heads % c.ssm_k_heads == 0, "v heads % k heads");
    c.is_recr.assign(c.n_layer_all, false);
    if (f.has(".attention.recurrent_layers")) {
        auto r = f.get_int_arr(".attention.recurrent_layers", c.n_layer_all);
        for (int i = 0; i < c.n_layer_all; ++i) c.is_recr[i] = r[i] != 0;
    } else {
        const int iv = (int) f.get_int(".full_attention_interval", 4);
        for (int i = 0; i < c.n_layer_all; ++i) c.is_recr[i] = i < c.n_layer && (i + 1) % iv != 0;
    }
    const TensorInfo & emb = f.at("token_embd.weight");
    need(emb.ne[0] == c.n_embd, "token_embd width");
    c.n_vocab = (int) emb.ne[1];
    if (const TensorInfo * o = f.find("output.weight"))   // the logits are n_vocab wide
        need2(o->ne[0] == c.n_embd && o->ne[1] == c.n_vocab && o->ne[2] == 1, "output.weight shape vs token_embd");
    need(count_blocks(f) == c.n_layer_all || count_blocks(f) == c.n_layer, "block count vs tensors");
    c.has_mtp = c.n_nextn > 0 && f.find("blk." + std::to_string(c.n_layer) + ".nextn.eh_proj.weight") != nullptr;
    auto ffn_check = [&](int il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!c.moe) { need(f.at(p + "ffn_up.weight").ne[1] == c.n_ff, p + "ffn_up shape"); return; }
        const TensorInfo & r = f.at(p + "ffn_gate_inp.weight");
        need(r.ne[0] == c.n_embd && r.ne[1] == c.n_expert, p + "ffn_gate_inp shape");
        // gate / up: separate, or merged into ffn_gate_up_exps (llama.cpp convert --fuse-gate-up-exps); one form a file
        const bool merged = f.find(p + "ffn_gate_up_exps.weight") != nullptr;
        if (il == 0) c.gate_up_merged = merged;
        need(merged == c.gate_up_merged, p + "gate / up experts: merged in some blocks, separate in others");
        if (merged) {
            const TensorInfo & t = f.at(p + "ffn_gate_up_exps.weight");
            need(t.ne[0] == c.n_embd && t.ne[1] == 2 * c.expert_ff && t.ne[2] == c.n_expert, p + "ffn_gate_up_exps shape");
        } else
            for (const char * n : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
                const TensorInfo & t = f.at(p + n);
                need(t.ne[0] == c.n_embd && t.ne[1] == c.expert_ff && t.ne[2] == c.n_expert, p + n + " shape");
            }
        const TensorInfo & d = f.at(p + "ffn_down_exps.weight");
        need(d.ne[0] == c.expert_ff && d.ne[1] == c.n_embd && d.ne[2] == c.n_expert, p + "ffn_down_exps shape");
        need(f.at(p + "ffn_gate_inp_shexp.weight").ne[0] == c.n_embd, p + "ffn_gate_inp_shexp shape");
        for (const char * n : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight"}) {
            const TensorInfo & t = f.at(p + n);
            need(t.ne[0] == c.n_embd && t.ne[1] == c.shexp_ff, p + n + " shape");
        }
        const TensorInfo & ds = f.at(p + "ffn_down_shexp.weight");
        need(ds.ne[0] == c.shexp_ff && ds.ne[1] == c.n_embd, p + "ffn_down_shexp shape");
    };
    // shape checks against the tensor table
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (c.is_recr[il] && c.qwen4) {   // merged qkv | z and beta | alpha (split into row views at load)
            const TensorInfo & qz = f.at(p + "attn_qkv_gate.weight");
            need(qz.ne[0] == c.n_embd && qz.ne[1] == c.conv_dim() + c.ssm_inner, p + "attn_qkv_gate shape");
            need(c.conv_dim() % 64 == 0, "conv_dim % 64 (attn_qkv_gate split at a v4 row group)");
            need(f.at(p + "ssm_beta_alpha.weight").ne[1] == 2 * c.ssm_v_heads, p + "ssm_beta_alpha shape");
            need(f.at(p + "ssm_conv1d.weight").ne[0] == c.ssm_conv, p + "conv kernel");
            need(f.at(p + "ssm_out.weight").ne[0] == c.ssm_inner, p + "ssm_out shape");
        } else if (c.is_recr[il]) {
            const TensorInfo & qkv = f.at(p + "attn_qkv.weight");
            need(qkv.ne[0] == c.n_embd && qkv.ne[1] == c.conv_dim(), p + "attn_qkv shape");
            need(f.at(p + "attn_gate.weight").ne[1] == c.ssm_inner, p + "attn_gate shape");
            need(f.at(p + "ssm_conv1d.weight").ne[0] == c.ssm_conv, p + "conv kernel");
            need(f.at(p + "ssm_out.weight").ne[0] == c.ssm_inner, p + "ssm_out shape");
        } else {
            need(f.at(p + "attn_q.weight").ne[1] == 2 * c.n_head * c.head_dim, p + "attn_q shape (q+gate)");
            need(f.at(p + "attn_k.weight").ne[1] == c.n_head_kv * c.head_dim, p + "attn_k shape");
            need(f.at(p + "attn_output.weight").ne[0] == c.n_head * c.head_dim, p + "attn_output shape");
        }
        ffn_check(il);
    }
    if (c.moe && c.has_mtp) ffn_check(c.n_layer);   // the MTP block has the MoE FFN too
    if (c.qwen4) {
        c.hc = (int) f.get_int(".hyper_connection.count");
        c.hc_rank = (int) f.get_int(".hyper_connection.low_rank");
        need(c.hc >= 1 && c.hc <= 8, "hyper_connection.count (the mixer kernels take <= 8 streams)");
        const TensorInfo & di = f.at("blk.0.hc_attn_down_inject.weight");
        need(di.ne[0] == (int64_t) c.hc * c.n_embd && di.ne[1] == c.hc_rank + c.hc, "hc_attn_down_inject shape");
        need(f.at("output_hc_up.weight").ne[1] == (int64_t) c.hc * c.n_embd, "output_hc_up shape");
        // PLE: the block holding ple_key (ple.layers may be a scalar or an array; the tensors decide)
        for (int il = 0; il < c.n_layer; ++il)
            if (f.find("blk." + std::to_string(il) + ".ple_key.weight")) { need(c.ple_layer < 0, "PLE in more than one block"); c.ple_layer = il; }
        if (c.ple_layer >= 0) {
            c.ple_ngram = (int) f.get_int(".ple.ngram_size");
            c.ple_heads_per = (int) f.get_int(".ple.heads_per_ngram");
            c.ple_conv = (int) f.get_int(".ple.conv_kernel");
            c.ple_dim = (int) f.get_int(".embedding_length_per_layer_input");
            c.ple_eos = (int) f.get_int(".ple.eos_token_id");
            c.ple_img = (int) f.get_int(".ple.image_token_id", c.ple_eos);   // upstream: EOS when the key is absent
            for (int64_t m : f.get_int_arr(".ple.layer_multipliers")) c.ple_mult.push_back((uint64_t) m);
            c.ple_off = f.get_int_arr(".ple.head_offsets");
            c.ple_vocab = f.get_int_arr(".ple.head_vocab_sizes");
            need(c.ple_ngram >= 2 && c.ple_ngram <= 4 && (int) c.ple_mult.size() >= c.ple_ngram, "ple ngram / multipliers");
            need((int) c.ple_off.size() == c.ple_heads() && (int) c.ple_vocab.size() == c.ple_heads(), "ple heads");
            need((int64_t) c.ple_heads() * c.ple_dim == c.n_embd, "ple heads x dim != n_embd (ple_key / ple_value input)");
            need(c.ple_conv >= 1 && c.ple_conv <= 8, "ple conv kernel");
            need2(c.ple_dim > 0 && c.ple_heads() <= 64, "ple heads (the gather takes <= 64 table rows a token)");
            for (int h = 0; h < c.ple_heads(); ++h)
                need2(c.ple_vocab[h] > 0 && c.ple_off[h] >= 0, "ple head " + std::to_string(h) + ": vocab size / offset");
        }
        // QSA indexer (compress_ratios: the pool size of the attention layers, 0 for GDN layers)
        if (f.has(".attention.indexer.head_count")) {
            c.idx_heads = (int) f.get_int(".attention.indexer.head_count");
            c.idx_dim = (int) f.get_int(".attention.indexer.key_length");
            c.idx_topk = (int) f.get_int(".attention.indexer.top_k");
            for (int64_t r : f.get_int_arr(".attention.compress_ratios")) if (r) { need(!c.idx_pool || c.idx_pool == r, "compress ratios differ"); c.idx_pool = (int) r; }
            need(c.idx_pool > 0 && c.idx_topk % c.idx_pool == 0, "indexer pool / top_k");
            need(c.idx_dim == 128 && c.idx_heads <= 8, "indexer kernels built for head dim 128, <= 8 heads");
        }
        need(c.n_head / c.n_head_kv <= 8 && c.head_dim == 256, "qwen4 attention: gqa <= 8, head_dim 256");
    }
    return c;
}

void check_ple_table(const QwenConfig & c, const TensorInfo & t, const std::string & where) {
    if (t.ne[0] != c.ple_dim) throw std::runtime_error("qwen4: n-gram table " + where + ": rows of " + std::to_string(t.ne[0]) +
                                                       ", the model wants " + std::to_string(c.ple_dim));
    if (!load_checks()) return;
    int64_t rows = 0;
    for (int h = 0; h < c.ple_heads(); ++h)   // load_qwen: offsets >= 0, sizes > 0
        rows = std::max<int64_t>(rows, c.ple_off[h] > INT64_MAX - c.ple_vocab[h] ? INT64_MAX : c.ple_off[h] + c.ple_vocab[h]);
    if (t.ne[1] < rows || t.ne[2] != 1 || t.ne[3] != 1)
        throw std::runtime_error("qwen4: n-gram table " + where + " has " + std::to_string(t.ne[1]) + " rows; this model reads up to row " +
                                 std::to_string(rows) + " (a table of another model or build?)");
}

std::vector<int> InklingConfig::eval_block() const {
    std::vector<int> r;
    for (int b = 0; b < loop_start; ++b) r.push_back(b);
    for (int l = 0; l < loop_count; ++l)
        for (int b = loop_start; b < loop_end; ++b) r.push_back(b);
    for (int b = loop_end; b < n_block; ++b) r.push_back(b);
    return r;
}

static InklingConfig load_inkling(const GGUFFile & f) {
    InklingConfig c;
    c.arch_key = f.arch();
    c.n_block = count_blocks(f);
    const int bc = (int) f.get_int(".block_count");
    if (f.arch() == "inkling2_loop") {
        c.loop_start = (int) f.get_int(".loop.start");
        c.loop_end = (int) f.get_int(".loop.end");
        c.loop_count = (int) f.get_int(".loop.count");
        c.loop_varying = f.get_int(".loop.varying", 0) != 0;
        c.gate_rank = (int) f.get_int(".loop.gate_rank", 0);
        need(bc == c.n_block, "inkling2_loop block_count != stored blocks");
    } else {
        c.loop_start = (int) f.get_int(".loop.core_start");
        c.loop_end = (int) f.get_int(".loop.core_end");
        c.loop_count = (int) f.get_int(".num_loops");
        c.gate_rank = (int) f.get_int(".loop.gate_rank", 0);
    }
    need(0 <= c.loop_start && c.loop_start < c.loop_end && c.loop_end <= c.n_block && c.loop_count >= 1, "loop range");
    need(!c.loop_varying, "loop.varying = true is not supported");
    c.n_eval = c.n_block + (c.loop_count - 1) * (c.loop_end - c.loop_start);
    // inkling2 (old) writes per-evaluation arrays (block_count = n_eval); inkling2_loop per block
    const int n_arr = (f.arch() == "inkling2_loop") ? c.n_block : bc;
    need(n_arr == c.n_block || n_arr == c.n_eval, "per-layer array length");
    const auto eb = c.eval_block();
    auto per_block = [&](const std::string & key) {
        auto a = f.get_int_arr(key, n_arr);
        if (n_arr == c.n_block) return a;
        std::vector<int64_t> r(c.n_block, -1);
        for (int e = 0; e < c.n_eval; ++e) {
            if (r[eb[e]] == -1) r[eb[e]] = a[e];
            need(r[eb[e]] == a[e], key + " differs between loop iterations");
        }
        return r;
    };
    auto nh = per_block(".attention.head_count"), nkv = per_block(".attention.head_count_kv"), swa = per_block(".attention.sliding_window_pattern");
    for (int b = 0; b < c.n_block; ++b) {
        c.n_head.push_back((int) nh[b]);
        c.n_head_kv.push_back((int) nkv[b]);
        c.is_swa.push_back(swa[b] != 0);
    }
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_vocab = (int) f.get_int(".vocab_size");
    c.n_vocab_unpadded = (int) f.get_int(".vocab_size_unpadded");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.head_dim = (int) f.get_int(".attention.key_length");
    c.head_dim_swa = (int) f.get_int(".attention.key_length_swa", c.head_dim);
    need(c.head_dim == c.head_dim_swa, "swa head dim differs (unsupported)");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    c.l_cache = (int) f.get_int(".shortconv.l_cache");
    c.attn_res_block = (int) f.get_int(".attn_res.block_size");
    c.rel_length = (int) f.get_int(".attention.relative_length");
    c.rel_extent = (int) f.get_int(".attention.relative_extent");
    c.log_scale_floor = (int) f.get_int(".attention.log_scale_floor");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.expert_weights_scale = (float) f.get_f(".expert_weights_scale");
    c.situ_beta = (float) f.get_f(".activation.situ_beta");
    c.situ_linear_beta = (float) f.get_f(".activation.situ_linear_beta");
    c.softcap = (float) f.get_f(".final_logit_softcapping");
    c.qk_clip = (float) f.get_f(".attention.qk_clip");
    c.rel_clip = (float) f.get_f(".attention.relative_clip");
    c.log_scale_alpha = (float) f.get_f(".attention.log_scale_alpha");
    c.rope_dims = (int) f.get_int(".rope.dimension_count", 0);
    need(c.rope_dims == 0, "inkling with RoPE is not supported");
    const TensorInfo & emb = f.at("token_embd.weight");
    need(emb.ne[0] == c.n_embd && emb.ne[1] == c.n_vocab, "token_embd shape");
    for (int b = 0; b < c.n_block; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        need(f.at(p + "attn_q.weight").ne[1] == c.n_head[b] * c.head_dim, p + "attn_q shape");
        const TensorInfo & gu = f.at(p + "ffn_gate_up_exps.weight");
        need(gu.ne[0] == c.n_embd && gu.ne[1] == 2 * c.expert_ff && gu.ne[2] == c.n_expert, p + "gate_up_exps shape");
    }
    return c;
}

static GlimmerConfig load_glimmer(const GGUFFile & f) {
    GlimmerConfig c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    c.head_dim = (int) f.get_int(".attention.key_length");
    need(c.n_layer > 0 && c.n_embd > 0 && c.n_ff > 0 && c.n_head > 0 && c.n_head_kv > 0, "glimmer: zero shape");
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim, "glimmer: value_length != key_length");
    need(c.head_dim == 128, "glimmer: head_dim " + std::to_string(c.head_dim) + " (the kernels are built for 128)");
    need(c.n_head % c.n_head_kv == 0, "glimmer: head_count % head_count_kv");
    need(c.n_head / c.n_head_kv <= 16, "glimmer: more than 16 q heads a kv head");
    need(c.n_embd % 256 == 0 && c.n_ff % 256 == 0, "glimmer: embd / ff not a multiple of 256");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base");
    c.rope_base_swa = (float) f.get_f(".rope.freq_base_swa", c.rope_base);   // llama.cpp: rope_freq_base_train_swa
    need((int) f.get_int(".rope.dimension_count", c.head_dim) == c.head_dim, "glimmer: partial RoPE is not supported");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    need(c.n_swa > 0, "glimmer: sliding_window");
    c.logit_scale = (float) f.get_f(".logit_scale");
    c.softcap = (float) f.get_f(".final_logit_softcapping", 0.0);
    c.attn_scale = 1.0f / sqrtf((float) c.head_dim);
    // llama.cpp load_swa_pattern(ml, 4): the array when present, else a pattern of 4 (il % 4 < 3 sliding)
    if (f.has(".attention.sliding_window_pattern")) {
        const auto v = f.get_int_arr(".attention.sliding_window_pattern", c.n_layer);
        need((int) v.size() == c.n_layer, "glimmer: sliding_window_pattern length");
        for (int i = 0; i < c.n_layer; ++i) c.is_swa.push_back(v[i] != 0);
    } else
        for (int i = 0; i < c.n_layer; ++i) c.is_swa.push_back(i % 4 < 3);
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "glimmer: token_embd shape");
    if (const TensorInfo * o = f.find("output.weight")) need(o->ne[0] == c.n_embd && o->ne[1] == c.n_vocab, "glimmer: output shape");
    const int64_t hq = (int64_t) c.n_head * c.head_dim, hk = (int64_t) c.n_head_kv * c.head_dim;
    for (int il = 0; il < c.n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto shp = [&](const char * n, int64_t a, int64_t b) {
            const TensorInfo & t = f.at(p + n);
            need(t.ne[0] == a && t.ne[1] == b, "glimmer: " + p + n + " shape");
        };
        shp("attn_q.weight", c.n_embd, hq); shp("attn_gate.weight", c.n_embd, hq);
        shp("attn_k.weight", c.n_embd, hk); shp("attn_v.weight", c.n_embd, hk);
        shp("attn_output.weight", hq, c.n_embd);
        shp("ffn_gate.weight", c.n_embd, c.n_ff); shp("ffn_up.weight", c.n_embd, c.n_ff); shp("ffn_down.weight", c.n_ff, c.n_embd);
        for (const char * n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"})
            need(f.at(p + n).ne[0] == c.n_embd, "glimmer: " + p + n);
        need(f.at(p + "attn_q_norm.weight").ne[0] == c.head_dim && f.at(p + "attn_k_norm.weight").ne[0] == c.head_dim, "glimmer: " + p + "q / k norm");
    }
    need(f.at("output_norm.weight").ne[0] == c.n_embd, "glimmer: output_norm");
    return c;
}

static FlintConfig load_flint(const GGUFFile & f) {
    FlintConfig c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    c.head_dim = (int) f.get_int(".attention.key_length");
    need(f.get_int(".attention.value_length") == c.head_dim, "flint: key_length != value_length");
    c.n_swa = (int) f.get_int(".attention.sliding_window");
    c.n_dense_lead = (int) f.get_int(".leading_dense_block_count");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length");
    c.gating = (int) f.get_int(".expert_gating_func");
    c.weights_norm = f.get_int(".expert_weights_norm", 0) != 0;
    c.weights_scale = (float) f.get_f(".expert_weights_scale", 1.0);
    if (c.weights_scale == 0.0f) c.weights_scale = 1.0f;
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    const auto sw = f.get_int_arr(".attention.sliding_window_pattern", c.n_layer), rp = f.get_int_arr(".attention.rope_pattern", c.n_layer);
    need((int) sw.size() == c.n_layer && (int) rp.size() == c.n_layer, "flint: per-layer pattern length");
    for (int i = 0; i < c.n_layer; ++i) { c.is_swa.push_back(sw[i] != 0); c.has_rope.push_back(rp[i] != 0); }
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "flint: token_embd shape");
    need(c.head_dim == 128, "flint: head_dim 128 only");
    need(c.n_head % c.n_head_kv == 0 && c.n_head / c.n_head_kv == 8, "flint: 8 q heads a kv head only");
    need(c.gating == 2, "flint: sigmoid expert gating only");
    need(c.n_expert <= 256 && c.n_expert_used <= 32, "flint: router sizes");
    need(!f.find("blk." + std::to_string(c.n_dense_lead) + ".exp_probs_b.bias"), "flint: expert bias not supported");
    for (int b = 0; b < c.n_layer; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        need(f.at(p + "attn_q.weight").ne[1] == c.n_head * c.head_dim, p + "attn_q shape");
        need(f.at(p + "attn_k.weight").ne[1] == c.n_head_kv * c.head_dim, p + "attn_k shape");
        if (b >= c.n_dense_lead) need(f.at(p + "ffn_gate_exps.weight").ne[2] == c.n_expert, p + "ffn_gate_exps shape");
    }
    return c;
}

static NemoChonkConfig load_nemochonk(const GGUFFile & f) {
    NemoChonkConfig c;
    c.n_layer_all = (int) f.get_int(".block_count");
    c.n_nextn = (int) f.get_int(".nextn_predict_layers", 0);
    c.n_layer = c.n_layer_all - c.n_nextn;
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_head = (int) f.get_int(".attention.head_count");
    c.head_dim = (int) f.get_int(".attention.key_length");
    need((int) f.get_int(".attention.value_length", c.head_dim) == c.head_dim, "nemochonk: value_length != key_length");
    c.eps_rms = (float) f.get_f(".attention.layer_norm_rms_epsilon", 1e-5);
    c.eps_ln = (float) f.get_f(".attention.layer_norm_epsilon", 1e-6);
    c.idx_heads = (int) f.get_int(".attention.indexer.head_count");
    c.idx_dim = (int) f.get_int(".attention.indexer.key_length");
    c.idx_topk = (int) f.get_int(".attention.indexer.top_k");
    c.ssm_conv = (int) f.get_int(".ssm.conv_kernel", 4);
    c.ssm_inner = (int) f.get_int(".ssm.inner_size");
    c.ssm_state = (int) f.get_int(".ssm.state_size", 128);
    c.ssm_groups = (int) f.get_int(".ssm.group_count");
    c.ssm_decay_min = (float) f.get_f(".ssm.decay_min", 0.0);
    c.ssm_householder = 3;
    c.hc_mult = (int) f.get_int(".hyper_connection.count", 3);
    c.moe_latent = (int) f.get_int(".moe_latent_size");
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.n_expert_shared = (int) f.get_int(".expert_shared_count", 1);
    c.expert_weights_scale = (float) f.get_f(".expert_weights_scale", 1.0);
    c.expert_weights_norm = f.get_int(".expert_weights_norm", 1) != 0;
    c.relu_clamp = (float) f.get_f(".activation.relu_sqr_clamp", 16.0);
    const std::string bias_sp = f.get_str(".router_bias_space", "score");
    need(bias_sp == "score" || bias_sp == "logit", "nemochonk: router_bias_space " + bias_sp);
    c.router_bias_on_logits = (bias_sp == "logit");
    need(c.n_layer > 0 && c.hc_mult == 3 && c.ssm_conv == 4 && c.ssm_state == 128, "nemochonk: unsupported shape");
    need(c.ssm_groups > 0 && c.ssm_inner == 64 * c.ssm_groups, "nemochonk: ssm_inner != 64 * ssm_groups");
    need(c.n_expert_shared == 1 && (int) f.get_int(".expert_gating_func", 2) == 2, "nemochonk: gating/shared");
    const auto hkv = f.get_int_arr(".attention.head_count_kv", c.n_layer_all);
    const auto ffd = f.get_int_arr(".feed_forward_length", c.n_layer_all);
    const auto ffe = f.get_int_arr(".expert_feed_forward_length", c.n_layer_all);
    need((int) hkv.size() == c.n_layer_all && (int) ffd.size() == c.n_layer_all && (int) ffe.size() == c.n_layer_all, "nemochonk: per-layer arrays");
    for (int i = 0; i < c.n_layer_all; ++i) {
        c.head_count_kv.push_back((int) hkv[i]);
        c.ffn_dense.push_back((int) ffd[i]);
        c.ffn_exp.push_back((int) ffe[i]);
    }
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "nemochonk: token_embd shape");
    need(f.at("output.weight").ne[0] == c.n_embd && f.at("output.weight").ne[1] == c.n_vocab, "nemochonk: output.weight shape");
    return c;
}

static QwenConfig load_nemotron_h_moe(const GGUFFile & f) {
    QwenConfig c;
    c.n_layer_all = (int) f.get_int(".block_count");
    c.n_nextn = (int) f.get_int(".nextn_predict_layers", 0);
    need(c.n_layer_all >= 1 && c.n_layer_all <= 4096 && c.n_nextn == 0, "nemotron_h_moe: block_count / nextn_predict_layers");
    c.n_layer = c.n_layer_all;
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ctx_train = (int) f.get_int(".context_length");
    c.n_vocab = (int) f.get_int(".vocab_size");
    need(c.n_embd >= 64 && c.n_embd <= (1 << 16) && c.n_vocab >= 2 && c.n_vocab <= (1 << 21) &&
         c.n_ctx_train >= 8 && c.n_ctx_train <= (1 << 30), "nemotron_h_moe: embedding_length / vocab_size / context_length");
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon", 1e-5);
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    auto hq = f.get_int_arr(".attention.head_count", (size_t) c.n_layer_all);
    auto hkv = f.get_int_arr(".attention.head_count_kv", (size_t) c.n_layer_all);
    c.head_dim = (int) f.get_int(".attention.key_length");
    need(c.head_dim >= 8 && c.head_dim <= 4096, "nemotron_h_moe: attention.key_length");
    c.n_head = (int) *std::max_element(hq.begin(), hq.end());
    c.n_head_kv = (int) *std::max_element(hkv.begin(), hkv.end());
    c.ssm_conv = (int) f.get_int(".ssm.conv_kernel");
    c.ssm_inner = (int) f.get_int(".ssm.inner_size");
    c.ssm_state = (int) f.get_int(".ssm.state_size");
    c.ssm_v_heads = (int) f.get_int(".ssm.time_step_rank");
    c.ssm_k_heads = (int) f.get_int(".ssm.group_count");
    need(c.ssm_conv >= 1 && c.ssm_conv <= 64 && c.ssm_state >= 1 && c.ssm_state <= 4096 &&
         c.ssm_inner >= 1 && c.ssm_inner <= (1 << 20) && c.ssm_v_heads >= 1 && c.ssm_v_heads <= (1 << 16) &&
         c.ssm_k_heads >= 1 && c.ssm_k_heads <= 4096, "nemotron_h_moe: ssm.* sizes");
    need(c.ssm_inner % c.ssm_v_heads == 0 && c.ssm_v_heads % c.ssm_k_heads == 0, "nemotron_h_moe: ssm divisibility");
    c.moe = true;
    c.n_expert = (int) f.get_int(".expert_count");
    c.n_expert_used = (int) f.get_int(".expert_used_count");
    c.expert_ff = (int) f.get_int(".expert_feed_forward_length");
    c.shexp_ff = (int) f.get_int(".expert_shared_feed_forward_length", 0);
    c.n_shexp = (int) f.get_int(".expert_shared_count", 0);
    c.exp_weights_norm = f.get_int(".expert_weights_norm", 0) != 0;
    c.expert_weights_scale = (float) f.get_f(".expert_weights_scale", 1.0);
    c.rope_dims = (int) f.get_int(".rope.dimension_count", c.head_dim);
    c.attn_scale = 1.0f / std::sqrt((float) c.head_dim);
    c.is_recr.resize(c.n_layer_all, false);
    for (int i = 0; i < c.n_layer_all; ++i)
        c.is_recr[i] = f.find("blk." + std::to_string(i) + ".ssm_in.weight") != nullptr;
    return c;
}

// Clef-2 is decision-only. Keep normal chat and generation entry points closed to it.
ModelConfig load_clef_config(const GGUFFile & f) {
    if (f.arch() != "clef2") throw std::runtime_error("expected Clef-2 GGUF");
    ModelConfig m;
    m.arch = Arch::QWEN35;
    m.qwen = load_qwen(f);
    if (m.qwen.n_embd != 2048 || f.get_int(".decision.routing_block_count") != 2 ||
        f.get_int(".decision.block_count") != 4 || f.get_int(".decision.head_count") != 16 ||
        float(f.get_f(".attention.layer_norm_epsilon")) != 1.e-5f)
        throw std::runtime_error("unsupported Clef decision architecture");
    return m;
}
ModelConfig load_config(const GGUFFile & f) {
    ModelConfig m;
    if (f.arch() == "qwen35" || f.arch() == "qwen35moe" || f.arch() == "qwen4exp") {   // qwen4exp: QwenConfig::qwen4
        m.arch = Arch::QWEN35;
        m.qwen = load_qwen(f);
    } else if (f.arch() == "muse-glimmer") {
        m.arch = Arch::GLIMMER;
        m.glim = load_glimmer(f);
    } else if (f.arch() == "inkling2" || f.arch() == "inkling2_loop") {
        m.arch = Arch::INKLING;
        m.ink = load_inkling(f);
    } else if (f.arch() == "flint") {
        m.arch = Arch::FLINT;
        m.flint = load_flint(f);
    } else if (f.arch() == "nemochonk") {
        m.arch = Arch::NEMOCHONK;
        m.nemo = load_nemochonk(f);
    } else if (f.arch() == "nemotron_h_moe") {
        m.arch = Arch::NEMOTRON;
        m.qwen = load_nemotron_h_moe(f);
    } else if (f.arch() == "gemma4") {
        m.arch = Arch::GEMMA4;
        m.gemma = load_gemma4_config(f);
    } else {
        throw std::runtime_error("config: unsupported architecture " + f.arch() +
                                 (f.arch() == "qwen3" ? " for chat (an embedding or reranker model? give it to --embed / --rerank)" : ""));
    }
    return m;
}

std::string ModelConfig::summary() const {
    std::ostringstream o;
    if (arch == Arch::GEMMA4) return gemma.summary();
    if (arch == Arch::QWEN35) {
        const auto & c = qwen;
        o << (c.qwen4 ? "qwen4exp: " : c.moe ? "qwen35moe: " : "qwen35: ") << c.n_layer << " layers (+" << c.n_nextn << " nextn, mtp " << (c.has_mtp ? "present" : "absent") << ")"
          << ", embd " << c.n_embd << ", ff " << c.n_ff << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train << "\n"
          << "  attention: " << c.n_attn_layers() << " layers, " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim
          << ", rope " << c.rope_dims << " dims base " << c.rope_base << " sections [" << c.rope_sections[0] << "," << c.rope_sections[1]
          << "," << c.rope_sections[2] << "," << c.rope_sections[3] << "], scale " << c.attn_scale << "\n"
          << "  gdn: " << (c.n_layer - c.n_attn_layers()) << " layers, " << c.ssm_v_heads << " v / " << c.ssm_k_heads << " k heads x "
          << c.ssm_state << ", conv " << c.ssm_conv << " x " << c.conv_dim() << "\n"
          << (c.moe ? "  moe: " + std::to_string(c.n_expert) + " experts, top " + std::to_string(c.n_expert_used) +
                      " (softmax, renormalised), expert ff " + std::to_string(c.expert_ff) + ", shared expert ff " +
                      std::to_string(c.shexp_ff) + " (sigmoid gate)\n" : std::string())
          << (c.qwen4 ? "  qwen4: " + std::to_string(c.hc) + " hc streams (rank " + std::to_string(c.hc_rank) + "), ple at blk." +
                        std::to_string(c.ple_layer) + " (" + std::to_string(c.ple_heads()) + " heads x " + std::to_string(c.ple_dim) +
                        "), indexer " + std::to_string(c.idx_heads) + " x " + std::to_string(c.idx_dim) + " top " +
                        std::to_string(c.idx_topk) + " pool " + std::to_string(c.idx_pool) + "\n" : std::string())
          << "  state per sequence " << c.gdn_state_bytes() / 1e6 << " MB, f16 KV " << c.kv_bytes_per_token(4, 4) / 1024.0 << " KiB/token"
          << ", eps " << c.eps << "\n  attention blocks:";
        for (int i = 0; i < c.n_layer_all; ++i) if (!c.is_recr[i]) o << " " << i;
    } else if (arch == Arch::GLIMMER) {
        const auto & c = glim;
        o << "muse-glimmer: " << c.n_layer << " layers (" << c.n_swa_layers() << " sliding-window " << c.n_swa << " + RoPE base " << c.rope_base_swa
          << ", " << c.n_global() << " global NoPE), embd " << c.n_embd << ", ff " << c.n_ff << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train << "\n"
          << "  attention: " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim << ", gated (sigmoid), q / k rms norm, scale "
          << c.attn_scale << "\n  logits: x " << c.logit_scale << ", softcap " << c.softcap << "; eps " << c.eps << ", post-norm eps " << c.post_eps
          << "; f16 KV " << (double) c.n_global() * 2 * c.n_head_kv * c.head_dim * 2 / 1024.0 << " KiB/token (global layers)\n  global layers:";
        for (int i = 0; i < c.n_layer; ++i) if (!c.is_swa[i]) o << " " << i;
    } else if (arch == Arch::FLINT) {
        const auto & c = flint;
        o << "flint: " << c.n_layer << " layers (" << c.n_dense_lead << " dense), embd " << c.n_embd << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train
          << "\n  attention: " << c.n_head << " q / " << c.n_head_kv << " kv heads x " << c.head_dim << ", window " << c.n_swa << " (" << c.n_layer - c.n_full()
          << " layers, RoPE base " << c.rope_base << "), " << c.n_full() << " full layers without RoPE, sinks"
          << "\n  moe: " << c.n_expert << " experts, top " << c.n_expert_used << " (sigmoid" << (c.weights_norm ? ", renormalised" : "") << ", scale "
          << c.weights_scale << "), expert ff " << c.expert_ff << ", shared ff " << c.shexp_ff << ", dense ff " << c.n_ff << ", eps " << c.eps;
    } else if (arch == Arch::NEMOTRON) {
        const auto & c = qwen;
        o << "nemotron_h_moe (Cascade-3): " << c.n_layer << " layers, embd " << c.n_embd << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train
          << "\n  attention: " << c.n_head << " q / " << c.n_head_kv << " kv x " << c.head_dim
          << "; mamba2: " << c.ssm_v_heads << " v / " << c.ssm_k_heads << " k x " << c.ssm_state << ", conv " << c.ssm_conv
          << "\n  moe: " << c.n_expert << " experts, top " << c.n_expert_used << " (scale " << c.expert_weights_scale
          << "), expert ff " << c.expert_ff << ", shared ff " << c.shexp_ff << ", eps " << c.eps;
    } else if (arch == Arch::NEMOCHONK) {
        const auto & c = nemo;
        o << "nemochonk: " << c.n_layer << " layers (" << c.n_attn_layers() << " Sparse-MQA, " << (c.n_layer - c.n_attn_layers())
          << " GDP, " << c.n_moe_layers() << " MoE), embd " << c.n_embd << ", vocab " << c.n_vocab << ", ctx " << c.n_ctx_train << "\n"
          << "  wide residual: " << c.hc_mult << " streams; attention: " << c.n_head << " q / 1 kv x " << c.head_dim
          << " (NoPE), indexer " << c.idx_heads << " x " << c.idx_dim << " top " << c.idx_topk << "\n"
          << "  gdp: " << c.ssm_groups << " heads x (" << c.ssm_state << " k, " << c.ssm_v_dim() << " v), P=" << c.ssm_householder
          << ", conv " << c.ssm_conv << " x " << c.gdp_conv_dim() << "\n"
          << "  moe: " << c.n_expert << " experts, top " << c.n_expert_used << " (sigmoid, scale " << c.expert_weights_scale
          << ", bias " << (c.router_bias_on_logits ? "logit" : "score") << "), latent " << c.moe_latent
          << ", clamped relu^2 (" << c.relu_clamp << "), eps " << c.eps_rms << " / " << c.eps_ln;
    } else {
        const auto & c = ink;
        o << c.arch_key << ": " << c.n_block << " blocks, " << c.n_eval << " evaluations (blocks " << c.loop_start << "-" << c.loop_end - 1
          << " x" << c.loop_count << ", gate rank " << c.gate_rank << "), embd " << c.n_embd << ", vocab " << c.n_vocab << " ("
          << c.n_vocab_unpadded << " used), ctx " << c.n_ctx_train << "\n"
          << "  moe: " << c.n_expert << " experts, top " << c.n_expert_used << ", expert ff " << c.expert_ff << ", weights scale "
          << c.expert_weights_scale << ", situ beta " << c.situ_beta << " / " << c.situ_linear_beta << "\n"
          << "  attention: heads " << c.n_head[0] << " q / " << c.n_head_kv[0] << " kv x " << c.head_dim << ", swa " << c.n_swa
          << ", rel " << c.rel_length << " x " << c.rel_extent << ", qk clip " << c.qk_clip << ", rel clip " << c.rel_clip
          << ", log scale floor " << c.log_scale_floor << " alpha " << c.log_scale_alpha << "\n"
          << "  shortconv " << c.l_cache << ", attn_res block " << c.attn_res_block << ", softcap " << c.softcap << ", eps " << c.eps
          << "\n  full-attention blocks:";
        for (int b = 0; b < c.n_block; ++b) if (!c.is_swa[b]) o << " " << b;
    }
    return o.str();
}

} // namespace g9
