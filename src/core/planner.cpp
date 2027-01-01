#include "../models/nemotron-cascade3/cascade.h"
#include "planner.h"
#include <sstream>
#include <stdexcept>
#include <algorithm>

namespace g9 {

const char * kv_type_name(KvType t) { return t == KvType::F16 ? "f16" : t == KvType::Q8_0 ? "q8_0" : "q4_0"; }
double kv_bytes_per_elem(KvType t) { return t == KvType::F16 ? 2.0 : t == KvType::Q8_0 ? 34.0 / 32 : 18.0 / 32; }

size_t MemPlan::total() const {
    return weights + (size_t) n_slots * (kv_per_token * (size_t) n_ctx + state_per_slot) + (size_t) n_ckpt_vram * ckpt_bytes + scratch;
}

std::string MemPlan::summary() const {
    std::ostringstream o;
    o.precision(3);
    o << "memory plan: weights " << weights / 1e9 << " GB, " << n_slots << " slot(s) x (ctx " << n_ctx << " x " << kv_per_token / 1024.0
      << " KiB " << kv_type_name(kv) << " KV = " << (double) kv_per_token * n_ctx / 1e9 << " GB, state " << state_per_slot / 1e6 << " MB), "
      << n_ckpt_vram << " checkpoints x " << ckpt_bytes / 1e6 << " MB, scratch " << scratch / 1e6 << " MB = " << total() / 1e9 << " GB";
    return o.str();
}

MemPlan plan_memory(const ModelConfig & mc, size_t weight_bytes, size_t free_bytes, int want_ctx, int n_slots, KvType kv, int n_ckpt,
                    size_t reserve) {
    MemPlan p;
    p.weights = weight_bytes; p.n_slots = n_slots; p.kv = kv; p.n_ckpt_vram = n_ckpt;
    const double eb = kv_bytes_per_elem(kv);
    int ctx_train;
    if (Cascade::matches(mc)) {
        if (kv != KvType::F16 || n_slots != 1 || n_ckpt) throw std::runtime_error("Cascade needs one F16 slot");
        p.kv_per_token = 6 * 512 * 2;
        p.state_per_slot = 23 * (4096 * 128 + 6144 * 3) * 4;
        p.scratch = Cascade::scratch_bytes;
        ctx_train = mc.qwen.n_ctx_train;
    } else if (mc.arch == Arch::NEMOTRON) {
        throw std::runtime_error("planner: unrecognized Nemotron geometry");
    } else if (mc.arch == Arch::GEMMA4) {
        throw std::runtime_error("planner: Gemma 4 plans its own memory (Gemma4::fit)");
    } else if (mc.arch == Arch::QWEN35) {
        const auto & c = mc.qwen;
        p.kv_per_token = (size_t) (c.n_attn_layers() * 2.0 * c.n_head_kv * c.head_dim * eb);
        p.state_per_slot = c.gdn_state_bytes();
        p.scratch = (size_t) c.n_vocab * 4 * 2 + (size_t) c.n_ff * 4 * 16 + (size_t) c.n_head * 4 * 65536;
        ctx_train = c.n_ctx_train;
    } else if (mc.arch == Arch::GLIMMER) {
        const auto & c = mc.glim;
        // global layers keep every position; sliding-window layers a window of n_swa + a pass (glimmer.hip)
        p.kv_per_token = (size_t) (c.n_global() * 2.0 * c.n_head_kv * c.head_dim * eb);
        p.state_per_slot = (size_t) (c.n_swa_layers() * 2.0 * c.n_head_kv * c.head_dim * eb * (c.n_swa + 1024));
        p.scratch = (size_t) c.n_vocab * 4 * 24 + (size_t) c.n_ff * 4 * 16 + (size_t) c.n_head * 4 * 65536;
        ctx_train = c.n_ctx_train;
    } else {
        const auto & c = mc.ink;
        size_t kvt = 0, st = 0;
        for (int b : c.eval_block()) {
            const size_t row = (size_t) c.n_head_kv[b] * c.head_dim;
            if (c.is_swa[b]) st += (size_t) (2.0 * row * eb * c.n_swa);   // ring buffer of n_swa positions
            else kvt += (size_t) (2.0 * row * eb);
            // short-conv states: k, v (kv width) and the two n_embd convs, l_cache - 1 positions each, fp32
            st += (size_t) (c.l_cache - 1) * (2 * row + 2 * c.n_embd) * 4;
        }
        p.kv_per_token = kvt;
        p.state_per_slot = st;
        p.scratch = (size_t) c.n_vocab * 4 * 2 + (size_t) c.n_expert * c.expert_ff * 8 * 4 + (size_t) 24 * 4 * 65536;
        ctx_train = c.n_ctx_train;
    }
    p.ckpt_bytes = p.state_per_slot;
    if (free_bytes < reserve) throw std::runtime_error("planner: no free VRAM");
    const size_t avail = free_bytes - reserve;
    p.n_ctx = 0;
    const size_t fixed = p.weights + (size_t) n_slots * p.state_per_slot + (size_t) n_ckpt * p.ckpt_bytes + p.scratch;
    if (fixed > avail) throw std::runtime_error("planner: weights + state do not fit (" + std::to_string(fixed / 1e9) + " GB > " +
                                                std::to_string(avail / 1e9) + " GB)");
    const int64_t max_ctx = (int64_t) ((avail - fixed) / std::max<size_t>(1, p.kv_per_token * n_slots));
    int64_t ctx = std::min<int64_t>(max_ctx, ctx_train);
    ctx -= ctx % 256;
    if (want_ctx > 0) {
        if (want_ctx > ctx) throw std::runtime_error("planner: context " + std::to_string(want_ctx) + " does not fit (max " + std::to_string(ctx) + ")");
        ctx = want_ctx;
    }
    if (ctx < 256) throw std::runtime_error("planner: less than 256 tokens of context fit");
    p.n_ctx = (int) ctx;
    return p;
}

} // namespace g9
