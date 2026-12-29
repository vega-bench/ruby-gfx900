#include "model.h"
#include "repack.h"
#include "gemm.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

static size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

V4Layout weight_layout(const TensorInfo & t) {
    V4Layout L = pick_layout(t.type, t.ne[0], t.ne[1], t.ne[2] * t.ne[3]);
    // GDN alpha / beta: raw bf16 / fp32 rows for the fused k_gdn_head (qwen35.hip; gdn_ab_raw in repack.h)
    const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3], t.f32);
    if (raw != GGML_TYPE_COUNT) L = row_layout(raw, t.ne[0], t.ne[1], 1);
    return L;
}

void Weights::load(const GGUFFile & f, const std::function<bool(const TensorInfo &)> & is_mat,
                   const std::function<bool(const TensorInfo &)> & skip, bool verbose,
                   const std::function<TensorSlice(const TensorInfo &)> & slice, int part, const std::set<std::string> & r11,
                   const std::function<V4Layout(const TensorInfo &)> & layout_fn,
                   int n_parts) {
    std::string gap_why;
    if (!kernels_match_device(gap_why)) throw std::runtime_error("load: " + gap_why);
    auto t0 = std::chrono::steady_clock::now();
    // pinned staging: a matrix goes up in pieces of about this much, not in one buffer as large as the largest (O5). G9_LOAD_STAGE_MB
    static const size_t STAGE = (size_t) std::max(1, getenv("G9_LOAD_STAGE_MB") ? atoi(getenv("G9_LOAD_STAGE_MB")) : 64) << 20;
    struct Item { const TensorInfo * t; bool mat; V4Layout L; size_t off, bytes; bool deq = false; TensorSlice cut; SlicePart keep; TensorInfo sh; };
    std::vector<Item> items;
    size_t total = 0, stage = 0, repacked = 0;
    for (auto & t : f.tensors()) {
        if (skip(t)) continue;
        Item it{&t, is_mat(t), {}, 0, 0};
        it.sh = t;
        if (slice) it.cut = slice(t);
        if (it.cut.dim >= 0) {
            it.keep = slice_part(it.cut, t.ne, ggml_blck_size(t.type), part, n_parts, t.name);
            it.sh.ne[it.cut.dim] = t.ne[it.cut.dim] / it.keep.parts;
        }
        {
        const TensorInfo & t = it.sh;
        if (it.mat) {
            it.L = layout_fn ? layout_fn(t) : weight_layout(t);
            if (!layout_fn && it.cut.dim == 1 && it.cut.full && t.ne[1] > 64) {   // the layout goes by the row count: the whole matrix's
                const V4Layout F = weight_layout(*it.t);
                const int64_t nm = t.ne[2] * t.ne[3];
                it.L = F.r4 ? row4_layout(t.type, t.ne[0], t.ne[1], nm) : F.row ? row_layout(t.type, t.ne[0], t.ne[1], nm) : v4_layout(t.type, t.ne[0], t.ne[1], nm);
            }
            if (it.cut.dim == 1 && it.cut.same) it.L.cut = it.keep.parts;   // n_parts, less when ranks share a part (rep)
            // fp32 rows of a GDN alpha / beta of another type (Q4_K, ...): dequantised by ggml at load (gdn_ab_raw)
            const ggml_type raw = gdn_ab_raw(t.type, t.name, t.ne[1], t.ne[2] * t.ne[3], t.f32);
            it.deq = raw != GGML_TYPE_COUNT && raw != t.type;
            it.bytes = it.L.bytes;
            if (!r11.empty() && r11.count(t.name)) {
                it.L.r11 = true;
                repacked += it.bytes;
            }
        } else {
            it.bytes = (size_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] * 4;
        }
        }
        it.off = total;
        total += align256(it.bytes) + 256;   // slack: kernels may read a full superblock past a partial one
        if (it.mat && !it.deq) for (const PackPiece & p : v4_pieces(it.L, STAGE)) stage = std::max(stage, p.L.bytes);
        else stage = std::max(stage, it.bytes);
        items.push_back(it);
    }
    arena_.alloc(total);
    void * host = nullptr;
    G9_CK(hipHostMalloc(&host, stage));
    uint8_t * h = (uint8_t *) host;
    std::vector<uint8_t> cutbuf;
    for (auto & it : items) {
        const TensorInfo & t = it.sh;
        const uint8_t * src = f.data(*it.t);
        if (it.cut.dim >= 0) {   // the kept part, in the file's own type
            const TensorInfo & full = *it.t;
            cutbuf.resize(ggml_row_size(t.type, t.ne[0]) * (size_t) t.nrows());
            slice_copy(it.cut, it.keep, full.ne, ggml_blck_size(full.type), ggml_type_size(full.type), src, cutbuf.data());
            src = cutbuf.data();
        }
        uint8_t * d = arena_.as<uint8_t>() + it.off;
        if (it.mat) {
            if (it.deq) ggml_get_type_traits(t.type)->to_float(src, (float *) h, t.ne[0] * t.ne[1]);
            else for (const PackPiece & p : v4_pieces(it.L, STAGE)) {
                v4_pack(p.L, src + p.src, h);
                G9_CK(hipMemcpy(d + p.dst, h, p.L.bytes, hipMemcpyHostToDevice));
            }
        } else {
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            if (t.type == GGML_TYPE_F32) memcpy(h, src, n * 4);
            else {
                const auto * tr = ggml_get_type_traits(t.type);
                if (!tr->to_float) throw std::runtime_error("weights: cannot convert " + t.name);
                tr->to_float(src, (float *) h, n);
            }
        }
        if (!it.mat || it.deq) G9_CK(hipMemcpy(d, h, it.bytes, hipMemcpyHostToDevice));
        if (it.mat) mats_[t.name] = DevMat{it.L, d};
        else vecs_[t.name] = (const float *) d;
    }
    G9_CK(hipHostFree(host));
    if (repacked) fprintf(stderr, "qwen4: G9_R11_PACK=1 active (%zu repacked bytes)\n", repacked);
    if (verbose) {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "weights: %zu matrices + %zu arrays, %.2f GB on the device, %.1f s\n", mats_.size(), vecs_.size(), total / 1e9, s);
    }
}

void Weights::add_row_view(const std::string & src, const std::string & name, int64_t r0, int64_t n) {
    const DevMat & m = mat(src);
    if (m.L.n_mat != 1 || r0 < 0 || n < 1 || r0 + n > m.L.N) throw std::runtime_error("weights: bad row view " + name + " of " + src);
    DevMat v = m;
    v.L.N = n;
    if (m.L.row) {
        v.d = m.d + (size_t) r0 * m.L.row_bytes;
        v.L.mat_bytes = (size_t) n * m.L.row_bytes;
    } else {
        if (r0 % 64) throw std::runtime_error("weights: row view " + name + " not on a 64-row group");
        v.d = m.d + (size_t) (r0 / 64) * m.L.rg_bytes;
        v.L.n_rg = (n + 63) / 64;
        v.L.mat_bytes = (size_t) v.L.n_rg * m.L.rg_bytes;
    }
    v.L.bytes = v.L.mat_bytes;
    mats_[name] = v;
}

const DevMat * Weights::find_mat(const std::string & n) const { auto it = mats_.find(n); return it == mats_.end() ? nullptr : &it->second; }
const float * Weights::find_vec(const std::string & n) const { auto it = vecs_.find(n); return it == vecs_.end() ? nullptr : it->second; }

const DevMat & Weights::mat(const std::string & n) const {
    const DevMat * m = find_mat(n);
    if (!m) throw std::runtime_error("weights: missing matrix " + n);
    return *m;
}

const float * Weights::vec(const std::string & n) const {
    const float * v = find_vec(n);
    if (!v) throw std::runtime_error("weights: missing array " + n);
    return v;
}

std::string matrix_kernel_gap(const TensorInfo & t) {
    const int64_t n_mat = t.ne[2] * t.ne[3];
    const std::string ty = ggml_type_name(t.type);
    if (!v4_supported(t.type)) return "no kernel for " + ty + " matrices";
    if (n_mat > 1) return ggml_blck_size(t.type) > 1 ? "" : "no grouped expert kernel for " + ty + " experts";
    if (t.name == "output.weight" || t.name == "token_embd.weight") return "";
    if (gdn_ab_raw(t.type, t.name, t.ne[1], n_mat, t.f32) != GGML_TYPE_COUNT) return "";
    if (t.type == GGML_TYPE_Q8_0 && t.ne[1] <= 64) return "";   // pick_layout: raw rows for the fused GDN kernel
    return dq_supported(t.type) ? "" : "decode only: the prefill has no kernel for " + ty + " matrices";
}

void embed_row(const GGUFFile & f, const TensorInfo & emb, int64_t token, float * out) {
    if (token < 0 || token >= emb.ne[1]) throw std::runtime_error("embed: token out of range");
    const size_t rb = ggml_row_size(emb.type, emb.ne[0]);
    const uint8_t * row = f.data(emb) + (size_t) token * rb;
    if (emb.type == GGML_TYPE_F32) { memcpy(out, row, emb.ne[0] * 4); return; }
    ggml_get_type_traits(emb.type)->to_float(row, out, emb.ne[0]);
}

} // namespace g9
