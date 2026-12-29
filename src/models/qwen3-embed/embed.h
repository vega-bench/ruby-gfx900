// Embedding and reranker models (ruby RAG): Qwen3-Embedding and Qwen3-Reranker, GGUF arch "qwen3" (llama.cpp
// src/models/qwen3.cpp). A Qwen3 dense decoder run once over each text (causal attention, per-head q/k RMS norm, NEOX
// rope, SwiGLU), the final-norm hidden state pooled (the last token unless the GGUF says otherwise):
//   embedding: the pooled vector (the server L2-normalises it, as llama-server's embd_normalize 2)
//   reranker:  softmax(cls.output . pooled): cls.output is the lm_head rows of "yes" and "no" (llama.cpp's converter),
//              the score is the first ("yes") probability, as llama-server's /v1/rerank (build_pooling RANK, QWEN3)
// Nothing here is loaded, allocated or run unless g9-server is started with --embed / --rerank.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <cstdint>
#include <hip/hip_runtime.h>
#include "gguf_file.h"
#include "model.h"
#include "device.h"

namespace g9 {

class Gemm;

struct EmbedConfig {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    float eps = 0, rope_base = 0;
    int pooling = 3;          // llama_pooling_type: 1 mean, 2 cls (first token), 3 last, 4 rank (last token + class head)
    bool rerank = false;      // cls.output.weight present
    int n_cls_out = 0;        // its rows
    std::string summary() const;
};

// the GGUF is one of ours for --embed / --rerank: arch qwen3 (llama.cpp's Qwen3 dense, which Qwen3-Embedding and
// Qwen3-Reranker convert to)
bool is_embed_arch(const GGUFFile & f);
EmbedConfig load_embed_config(const GGUFFile & f);   // throws on anything else or inconsistent

class EmbedModel {
public:
    // max_tokens: the most tokens one text may have (and one forward pass takes); scratch grows up to it on demand
    EmbedModel(const std::string & path, int max_tokens);
    ~EmbedModel();
    EmbedModel(const EmbedModel &) = delete;
    EmbedModel & operator=(const EmbedModel &) = delete;

    const EmbedConfig & cfg() const { return c_; }
    const std::string & path() const { return path_; }
    const GGUFFile & file() const { return f_; }
    int max_tokens() const { return max_t_; }
    int out_dim() const { return c_.rerank ? c_.n_cls_out : c_.n_embd; }
    size_t weight_bytes() const { return w_.bytes(); }

    // one output a sequence (each 1 .. max_tokens tokens): the pooled hidden state (n_embd floats, not normalised), or
    // for a reranker the softmax of the class head (n_cls_out floats; [0] is the score). Texts are packed into passes of
    // up to max_tokens tokens. Thread safe (one pass at a time).
    std::vector<std::vector<float>> run(const std::vector<std::vector<int32_t>> & seqs);

private:
    void ensure(int T);
    bool room(int T) const;   // the card has the scratch for a pass of T tokens
    size_t row_bytes() const;
    void forward(const std::vector<const std::vector<int32_t> *> & seqs, std::vector<float> * out);   // out[s] for seqs[s]

    std::string path_;
    GGUFFile f_;
    EmbedConfig c_;
    int max_t_ = 0, dev_ = 0, cap_ = 0;
    hipStream_t st_ = nullptr;
    Weights w_;
    std::unique_ptr<Gemm> gemm_;
    const TensorInfo * emb_ = nullptr;
    std::vector<float> cls_;        // [n_cls_out][n_embd], host (dequantised class head)
    DevBuf x_, xn_, a_, pos_, idx_, pool_;
    std::vector<float> hrow_, hpool_;
    std::mutex mu_;
};

} // namespace g9
