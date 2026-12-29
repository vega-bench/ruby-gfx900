// Qwen3 embedding / reranker forward pass (embed.h). Matmuls on Ruby's prefill GEMM (gemm.h: int8 MMQ for Q8_0, fp16
// rocBLAS otherwise), attention on Gemm::attn (causal, f16 K/V), one sequence at a time; the rest are the small kernels
// below. Every text of a pass shares the matmuls: tokens of all texts are stacked into one [T][n_embd] batch.
#include "embed.h"
#include "gemm.h"
#include "fit.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace g9 {

// ---------------------------------------------------------------- config

bool is_embed_arch(const GGUFFile & f) { return f.arch() == "qwen3"; }

static void need(bool c, const std::string & what) {
    if (!c) throw std::runtime_error("embed config: " + what);
}

EmbedConfig load_embed_config(const GGUFFile & f) {
    need(is_embed_arch(f), "architecture " + f.arch() + " is not supported for embeddings / reranking (Qwen3-Embedding "
                           "and Qwen3-Reranker GGUFs, arch qwen3, are)");
    EmbedConfig c;
    c.n_layer = (int) f.get_int(".block_count");
    c.n_embd = (int) f.get_int(".embedding_length");
    c.n_ff = (int) f.get_int(".feed_forward_length");
    c.n_ctx_train = (int) f.get_int(".context_length", 0);
    c.n_head = (int) f.get_int(".attention.head_count");
    c.n_head_kv = (int) f.get_int(".attention.head_count_kv", c.n_head);
    c.head_dim = (int) f.get_int(".attention.key_length", c.n_head ? c.n_embd / c.n_head : 0);
    c.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    c.rope_base = (float) f.get_f(".rope.freq_base", 10000.0);
    const TensorInfo & emb = f.at("token_embd.weight");
    c.n_vocab = (int) emb.ne[1];
    need(emb.ne[0] == c.n_embd, "token_embd width != embedding_length");
    const TensorInfo * cls = f.find("cls.output.weight");
    c.rerank = cls != nullptr;
    if (cls) {
        need(cls->ne[0] == c.n_embd && cls->ne[1] >= 1 && cls->n_dims <= 2, "cls.output.weight shape");
        c.n_cls_out = (int) cls->ne[1];
    }
    const int pt = (int) f.get_int(".pooling_type", -1);
    if (c.rerank) c.pooling = 4;
    else if (pt == 1 || pt == 2 || pt == 3) c.pooling = pt;
    else c.pooling = 3;   // Qwen3-Embedding: last token (its model card runs llama.cpp with --pooling last)
    need(c.n_layer > 0 && c.n_embd > 0 && c.n_ff > 0 && c.n_head > 0 && c.n_head_kv > 0, "shapes");
    need(c.n_head % c.n_head_kv == 0, "head_count % head_count_kv");
    need(c.head_dim % 64 == 0 && c.head_dim <= 1024, "head_dim must be a multiple of 64 (<= 1024)");
    need(c.eps > 0, "rms epsilon");
    if (c.rope_base <= 0) throw std::runtime_error("embed config: rope.freq_base");
    for (int il = 0; il < c.n_layer; ++il)
        for (const char * n : {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_norm",
                               "ffn_gate", "ffn_up", "ffn_down"})
            need(f.find("blk." + std::to_string(il) + "." + n + ".weight") != nullptr,
                 "missing blk." + std::to_string(il) + "." + n + " (not a plain Qwen3 dense model)");
    need(f.find("output_norm.weight") != nullptr, "missing output_norm");
    return c;
}

std::string EmbedConfig::summary() const {
    char b[256];
    snprintf(b, sizeof b, "%s: %d layers, n_embd %d, ff %d, heads %d/%d x %d, pooling %s", rerank ? "reranker" : "embedding",
             n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim,
             pooling == 1 ? "mean" : pooling == 2 ? "cls" : pooling == 4 ? "rank (last)" : "last");
    return b;
}

// ---------------------------------------------------------------- kernels

template <int BS>
static __device__ __forceinline__ float e_block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// y = x * rsqrt(mean(x^2) + eps) * w; one block a row (ggml rms_norm, then the weight)
__global__ void __launch_bounds__(256) k_e_rmsnorm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[4];
    const float * xr = x + (int64_t) blockIdx.x * n;
    float * yr = y + (int64_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = e_block_sum<256>(s, sh);
    const float scale = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = scale * xr[i] * w[i];
}

// block (head, token): q heads (b < n_head) normed + roped in place; k heads normed + roped -> f16 kh, v -> f16 vh.
// NEOX rope over the whole head (llama.cpp LLM_ARCH_QWEN3: LLAMA_ROPE_TYPE_NEOX): dims i and i + hd/2 rotate together
// by pos * base^(-2i/hd) (ggml rope: theta_scale^i). blockDim = hd (a multiple of 64).
__global__ void k_e_qk(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                       const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ kh, __half * __restrict__ vh,
                       const int * __restrict__ pos, int n_head, int n_head_kv, int hd, float eps, float theta_scale) {
    extern __shared__ float sh[];   // hd + 16
    const int b = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const bool isq = b < n_head;
    const int h = isq ? b : b - n_head;
    float * qr = q + ((int64_t) tk * n_head + h) * hd;
    const int64_t ko = ((int64_t) tk * n_head_kv + h) * hd;
    const float x = isq ? qr[t] : k[ko + t];
    float s = x * x;
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if (t % 64 == 0) sh[hd + t / 64] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < hd / 64; ++i) s += sh[hd + i];
    const float xn = rsqrtf(s / hd + eps) * x * (isq ? qn[t] : kn[t]);
    sh[t] = xn;
    __syncthreads();
    const int half = hd / 2, i = t < half ? t : t - half;
    const float theta = (float) pos[tk] * powf(theta_scale, (float) i);
    const float cs = cosf(theta), sn = sinf(theta);
    const float x0 = sh[i], x1 = sh[i + half];
    const float r = t < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    if (isq) qr[t] = r;
    else {
        kh[ko + t] = __float2half(r);
        vh[ko + t] = __float2half(v[ko + t]);
    }
}

// g = silu(g) * u (ggml swiglu)
__global__ void k_e_swiglu(float * __restrict__ g, const float * __restrict__ u, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) { const float a = g[i]; g[i] = a / (1.0f + expf(-a)) * u[i]; }
}

__global__ void k_e_add(float * __restrict__ x, const float * __restrict__ a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] += a[i];
}

// out[s] = x[idx[s]] (rows of n floats)
__global__ void k_e_gather(const float * __restrict__ x, const int * __restrict__ idx, float * __restrict__ out, int n) {
    const int s = blockIdx.x;
    const float * xr = x + (int64_t) idx[s] * n;
    for (int i = threadIdx.x; i < n; i += 256) out[(int64_t) s * n + i] = xr[i];
}

// ---------------------------------------------------------------- model

static std::string L(int il, const char * n) { return "blk." + std::to_string(il) + "." + n + ".weight"; }

EmbedModel::EmbedModel(const std::string & path, int max_tokens) : path_(path), max_t_(max_tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    f_.open(path);
    c_ = load_embed_config(f_);
    if (max_t_ < 1) throw std::runtime_error("embed: max tokens must be >= 1");
    if (c_.n_ctx_train > 0 && max_t_ > c_.n_ctx_train) max_t_ = c_.n_ctx_train;
    G9_CK(hipGetDevice(&dev_));
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    emb_ = &f_.at("token_embd.weight");
    auto host_only = [](const std::string & n) { return n == "token_embd.weight" || n == "output.weight" || n == "cls.output.weight"; };
    w_.load(f_,
        [&](const TensorInfo & t) { return t.n_dims >= 2 && t.name.find("norm") == std::string::npos && !host_only(t.name); },
        [&](const TensorInfo & t) { return host_only(t.name); }, false);
    if (c_.rerank) {   // the class head on the host: two rows (ggml's dequantiser)
        const TensorInfo & cls = f_.at("cls.output.weight");
        cls_.resize((size_t) c_.n_cls_out * c_.n_embd);
        for (int r = 0; r < c_.n_cls_out; ++r) embed_row(f_, cls, r, cls_.data() + (size_t) r * c_.n_embd);
    }
    gemm_ = std::make_unique<Gemm>(st_);
    run({std::vector<int32_t>((size_t) std::min(max_t_, 2048), 0)});   // a pass of ordinary size has its scratch before the chat model is fitted
    fprintf(stderr, "g9: %s: %s, weights %.0f MiB, up to %d tokens a text, loaded in %.1f s\n", path.c_str(), c_.summary().c_str(),
            w_.bytes() / 1048576.0, max_t_, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

EmbedModel::~EmbedModel() {
    (void) hipSetDevice(dev_);
    if (st_) (void) hipStreamSynchronize(st_);
    gemm_.reset();
    if (st_) (void) hipStreamDestroy(st_);
}

size_t EmbedModel::row_bytes() const {
    const EmbedConfig & c = c_;
    const size_t E = c.n_embd, Q = (size_t) c.n_head * c.head_dim, KV = (size_t) c.n_head_kv * c.head_dim;
    return 3 * E * 4 + std::max(2 * Q + 3 * KV, 2 * (size_t) c.n_ff) * 4 + 8;
}

// The chat model beside this one was given the rest of the card, and an allocation that fails ends the server. So a pass that needs
// more scratch than is free is not started: this buffer's growth, the matrix multiplies' own (fp16 rows), and 256 MB left over.
// What is free now can be the chat model's: part of its buffers come with its first long prompt. So growth also stays within what the
// memory check left over (fit_left); before 2.2.4 a long text could take that part, and the next long chat ended the server.
static std::atomic<size_t> grown{0};   // by all embedding models since that check

bool EmbedModel::room(int T) const {
    if (T <= cap_) return true;
    if (fit_left != SIZE_MAX && grown + (size_t) (T - cap_) * (row_bytes() + row_bytes() / 2) > fit_left) return false;
    size_t f = 0, t = 0;
    G9_CK(hipMemGetInfo(&f, &t));
    return f + (size_t) cap_ * row_bytes() >= (size_t) T * (row_bytes() + row_bytes() / 2) + ((size_t) 256 << 20);
}

void EmbedModel::ensure(int T) {
    if (T <= cap_) return;
    int n = std::max(T, std::min(max_t_, std::max(256, 2 * cap_)));   // grow in steps: fewer reallocations
    if (n > T && !room(n)) n = T;
    const EmbedConfig & c = c_;
    const int64_t E = c.n_embd, Q = (int64_t) c.n_head * c.head_dim, KV = (int64_t) c.n_head_kv * c.head_dim;
    const int64_t attn = 2 * Q + 2 * KV + KV, ffn = 2 * (int64_t) c.n_ff;   // q, ao, k, v, kh + vh (halves) | gate, up
    G9_CK(hipStreamSynchronize(st_));
    x_.alloc((size_t) n * E * 4);
    xn_.alloc((size_t) n * E * 4);
    a_.alloc((size_t) n * std::max(attn, ffn) * 4);
    pos_.alloc((size_t) n * 4);
    idx_.alloc((size_t) n * 4);
    pool_.alloc((size_t) n * E * 4);
    if (fit_left != SIZE_MAX) grown += (size_t) (n - cap_) * (row_bytes() + row_bytes() / 2);
    cap_ = n;
}

std::vector<std::vector<float>> EmbedModel::run(const std::vector<std::vector<int32_t>> & seqs) {
    std::lock_guard<std::mutex> lk(mu_);
    G9_CK(hipSetDevice(dev_));
    std::vector<std::vector<float>> out(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        if (seqs[i].empty()) throw std::runtime_error("embed: an empty input");
        if ((int) seqs[i].size() > max_t_)
            throw std::runtime_error("input " + std::to_string(i) + " is " + std::to_string(seqs[i].size()) + " tokens, more than the " +
                                     std::to_string(max_t_) + " this server takes (--embed-ctx)");
        for (int32_t t : seqs[i]) if (t < 0 || t >= c_.n_vocab) throw std::runtime_error("embed: token id out of range");
    }
    std::vector<const std::vector<int32_t> *> grp;
    size_t g0 = 0;
    int nt = 0;
    for (size_t i = 0; i <= seqs.size(); ++i) {
        if (i < seqs.size() && !room((int) seqs[i].size()))
            throw std::runtime_error("input " + std::to_string(i) + " is " + std::to_string(seqs[i].size()) + " tokens: the card has no memory left for a pass that long beside the chat model "
                                     "(a smaller --ctx leaves more)");
        if (i == seqs.size() || nt + (int) seqs[i].size() > max_t_ || !room(nt + (int) seqs[i].size())) {
            if (!grp.empty()) forward(grp, out.data() + g0);
            grp.clear(); g0 = i; nt = 0;
            if (i == seqs.size()) break;
        }
        grp.push_back(&seqs[i]);
        nt += (int) seqs[i].size();
    }
    return out;
}

void EmbedModel::forward(const std::vector<const std::vector<int32_t> *> & seqs, std::vector<float> * out) {
    const EmbedConfig & c = c_;
    const int E = c.n_embd, hd = c.head_dim, H = c.n_head, KVh = c.n_head_kv, F = c.n_ff, ns = (int) seqs.size();
    const int64_t Q = (int64_t) H * hd, KV = (int64_t) KVh * hd;
    std::vector<int> start(ns), pos, idx(ns);
    int T = 0;
    for (int s = 0; s < ns; ++s) { start[s] = T; T += (int) seqs[s]->size(); }
    ensure(T);
    pos.resize(T);
    hrow_.resize((size_t) T * E);
    for (int s = 0; s < ns; ++s) {
        const std::vector<int32_t> & v = *seqs[s];
        for (size_t j = 0; j < v.size(); ++j) {
            pos[start[s] + j] = (int) j;
            embed_row(f_, *emb_, v[j], hrow_.data() + (size_t) (start[s] + j) * E);
        }
        idx[s] = c.pooling == 2 ? start[s] : start[s] + (int) v.size() - 1;
    }
    float * x = x_.as<float>(), * xn = xn_.as<float>(), * a = a_.as<float>();
    float * q = a, * ao = q + (size_t) T * Q, * k = ao + (size_t) T * Q, * v = k + (size_t) T * KV;
    __half * kh = (__half *) (v + (size_t) T * KV), * vh = kh + (size_t) T * KV;
    float * g = a, * u = a + (size_t) T * F;
    G9_CK(hipMemcpyAsync(x, hrow_.data(), (size_t) T * E * 4, hipMemcpyHostToDevice, st_));
    G9_CK(hipMemcpyAsync(pos_.p, pos.data(), (size_t) T * 4, hipMemcpyHostToDevice, st_));
    G9_CK(hipMemcpyAsync(idx_.p, idx.data(), (size_t) ns * 4, hipMemcpyHostToDevice, st_));
    const int64_t nE = (int64_t) T * E, nF = (int64_t) T * F;
    const unsigned bE = (unsigned) ((nE + 255) / 256), bF = (unsigned) ((nF + 255) / 256);
    const float scale = 1.0f / sqrtf((float) hd), theta_scale = powf(c.rope_base, -2.0f / hd);
    gemm_->begin();
    for (int il = 0; il < c.n_layer; ++il) {
        k_e_rmsnorm<<<T, 256, 0, st_>>>(x, w_.vec(L(il, "attn_norm")), xn, E, c.eps);
        {
            const DevMat * W[3] = {&w_.mat(L(il, "attn_q")), &w_.mat(L(il, "attn_k")), &w_.mat(L(il, "attn_v"))};
            float * o[3] = {q, k, v};
            gemm_->run_multi(W, 3, xn, E, o, T);
        }
        k_e_qk<<<dim3(H + KVh, T), hd, (hd + 16) * 4, st_>>>(q, k, v, w_.vec(L(il, "attn_q_norm")), w_.vec(L(il, "attn_k_norm")), kh, vh,
                                                          pos_.as<int>(), H, KVh, hd, c.eps, theta_scale);
        for (int s = 0; s < ns; ++s)   // causal attention within each text (positions from 0)
            gemm_->attn(q + (size_t) start[s] * Q, kh + (size_t) start[s] * KV, vh + (size_t) start[s] * KV, nullptr,
                        ao + (size_t) start[s] * Q, (int) seqs[s]->size(), 0, H, KVh, hd, scale);
        gemm_->run(w_.mat(L(il, "attn_output")), ao, Q, xn, E, T);
        k_e_add<<<bE, 256, 0, st_>>>(x, xn, nE);
        k_e_rmsnorm<<<T, 256, 0, st_>>>(x, w_.vec(L(il, "ffn_norm")), xn, E, c.eps);
        {
            const DevMat * W[2] = {&w_.mat(L(il, "ffn_gate")), &w_.mat(L(il, "ffn_up"))};
            float * o[2] = {g, u};
            gemm_->run_multi(W, 2, xn, E, o, T);
        }
        k_e_swiglu<<<bF, 256, 0, st_>>>(g, u, nF);
        gemm_->run(w_.mat(L(il, "ffn_down")), g, F, xn, E, T);
        k_e_add<<<bE, 256, 0, st_>>>(x, xn, nE);
    }
    k_e_rmsnorm<<<T, 256, 0, st_>>>(x, w_.vec("output_norm.weight"), xn, E, c.eps);
    if (c.pooling == 1) {   // mean over each text's tokens
        G9_CK(hipMemcpyAsync(hrow_.data(), xn, (size_t) T * E * 4, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        for (int s = 0; s < ns; ++s) {
            std::vector<double> acc(E, 0.0);
            const int n = (int) seqs[s]->size();
            for (int j = 0; j < n; ++j) for (int e = 0; e < E; ++e) acc[e] += hrow_[(size_t) (start[s] + j) * E + e];
            out[s].resize(E);
            for (int e = 0; e < E; ++e) out[s][e] = (float) (acc[e] / n);
        }
        return;
    }
    k_e_gather<<<ns, 256, 0, st_>>>(xn, idx_.as<int>(), pool_.as<float>(), E);
    hpool_.resize((size_t) ns * E);
    G9_CK(hipMemcpyAsync(hpool_.data(), pool_.p, (size_t) ns * E * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int s = 0; s < ns; ++s) {
        const float * p = hpool_.data() + (size_t) s * E;
        if (!c.rerank) { out[s].assign(p, p + E); continue; }
        std::vector<double> lg(c.n_cls_out);   // class head, then softmax (llama.cpp: ggml_soft_max for QWEN3 rank pooling)
        double m = -INFINITY;
        for (int r = 0; r < c.n_cls_out; ++r) {
            double d = 0.0;
            const float * w = cls_.data() + (size_t) r * E;
            for (int e = 0; e < E; ++e) d += (double) w[e] * p[e];
            lg[r] = d; m = std::max(m, d);
        }
        double sum = 0.0;
        for (double & l : lg) { l = std::exp(l - m); sum += l; }
        out[s].resize(c.n_cls_out);
        for (int r = 0; r < c.n_cls_out; ++r) out[s][r] = (float) (lg[r] / sum);
    }
}

} // namespace g9
