#pragma once
#include "config.h"
#include "device.h"
#include "ckpt.h"
#include "fit.h"
#include <functional>
#include <memory>
namespace g9 {
class Cascade {
    struct Engine;
    std::unique_ptr<Engine> engine;
    DevBuf state, kv, work;
    std::vector<int32_t> history;
    int capacity;
    void forward(const int32_t *, int, bool);
    friend struct CascadeFixture;

  public:
    static constexpr int chunk = 128;
    // Includes padded expert tiles, Q8 activations and the dense projection buffers.
    static constexpr size_t scratch_bytes = 56ull << 20;
    static bool matches(const ModelConfig &m) {
        return m.arch == Arch::NEMOTRON && m.qwen.n_layer == 52 && m.qwen.n_embd == 2688 && m.qwen.n_expert == 128;
    }
    static size_t validate(const GGUFFile &, const ModelConfig &, std::vector<const TensorInfo *> &);
    Cascade(const GGUFFile &, int ctx);
    ~Cascade();
    void reset();
    void rewind(size_t pos);
    void decode(int32_t token);
    bool prefill(const std::vector<int32_t> &tokens, const std::function<bool()> &cancelled = {});
    void logits_to_host(float *);
    // For the server (tools/g9-server-solo.inc). read: at most `chunk` tokens, the last one's logits when asked for. The KV rows are
    // append-only and the rest is state_regions(): with those put back as they were after `seq`, resume(seq) goes on from there.
    void read(const int32_t *tokens, int n, bool logits);
    void resume(const int32_t *seq, size_t n) { history.assign(seq, seq + n); }
    int n_past() const { return (int)history.size(); }
    std::vector<StateRegion> state_regions() const { return {{state.p, state.n}}; }
    hipStream_t stream() const;
    static FitPlan fit(const GGUFFile &, const ModelConfig &, bool card = true);   // what the constructor allocates, and the card's free memory
    int n_vocab() const { return 131072; }
};
} // namespace g9
