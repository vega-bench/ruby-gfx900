// N-card collectives (2 .. 8 ranks, one card a rank): all-reduce, and point-to-point sends for a pipeline split. The two-card
// scheme of TsComm / GlTsComm (qwen3.8-27b/rs_p2p.inc, muse-glimmer/tsplit.inc) for any number of cards: one kernel a rank and call,
// whose blocks copy their share out, raise a flag each, spin for the peers' flags of the same block, and add.
//
// Where a mailbox lives. Each ordered pair (writer w -> reader r) has its own: in the READER's VRAM (uncached, else fine-grained)
// when w's card reaches r's card, else in pinned coherent host memory. Decided a pair and a direction at a time, so a box where
// only some cards reach each other (two sockets, OCuLink, a small BAR) uses P2P where it can and host memory for the rest.
//   p2p_mode 2 (G9_RS_P2P's default)  every direction that works
//            1                        one direction a pair (the higher rank writes over P2P when both could)
//            0                        host memory only
//
// The order of the sums, the same on every rank, so all ranks hold the same bits and a mirrored residual cannot drift:
//   N = 2, 4, 8     butterfly, log2(N) stages, partner rank ^ (1 << s): ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)).
//                   Both partners of a stage add the same two numbers, and a + b == b + a.
//   N = 3, 5, 6, 7  every rank reads every rank's vector and adds in rank order: (((x0 + x1) + x2) + ...)
// (NaN payloads are the exception: IEEE-754 does not say which operand's payload a sum keeps.)
//
// Sequence numbers. A call's number is seq, plus *d_seq when d_seq (a device int) is given. A decode graph freezes seq, so a recorded
// step gives its k-th collective seq = k and one shared d_seq, the count before the step, written before each replay (set_seq).
//   - All ranks give the same number to the same collective. The first is 1, and each next one is 1 more: the low bit is the mailbox
//     slot, the other slot may still be read by a peer. Numbers may wrap.
//   - The all-reduces of a CommN share one count. Each send channel (src -> dst) has its own, also from 1.
//   - A repeated or frozen number does not fail, it reads old data (docs/dev/decode-graphs.md, rule 7).
//
// Threads: the GPU path only launches, so one thread may launch for all ranks. Host-sync mode blocks: one thread a rank.
// The calling thread's current device must be devs[rank]. All of a rank's all-reduces go on one stream (a slot is free again
// because the rank's earlier all-reduce has finished), and so do all recvs of a channel, and all sends of a channel.
//
// Host-sync mode (devs holds a card twice, or G9_COMM_HOST_SYNC=1): for tests of N ranks on fewer cards. Two kernels that wait for each
// other on one card can starve each other, so here nothing spins on a card: the ranks' threads meet at a barrier, and the CPU adds in the
// same order. Same bits as the GPU path, much slower, and it cannot be recorded into a graph (graph_safe()).
//
// A rank that waits longer than G9_COMM_TIMEOUT_MS (30000) gives up and reports it; the results are then garbage. Look at check_err()
// after a pass.
#pragma once
#include "device.h"
#include <hip/hip_fp16.h>
#include <atomic>
#include <mutex>
#include <vector>

namespace g9 {

constexpr int G9_MAX_CARDS = 8;

class CommN {
public:
    // devs[r]: rank r's card. max_floats: the most elements a call may have; a mailbox is 2 slots of max_floats fp32
    // (N = 2, 4, 8: log2(N) mailboxes a rank, else N - 1). p2p_mode -1: G9_RS_P2P, else 2
    CommN(const std::vector<int> & devs, size_t max_floats, int p2p_mode = -1);
    ~CommN();   // the caller has drained the ranks' streams
    CommN(const CommN &) = delete;
    CommN & operator=(const CommN &) = delete;

    // x[0, n) = the sum over the ranks, in place. x: 16-byte aligned, on rank's card. n <= max_floats, the same on all ranks
    void allreduce_f32(int rank, hipStream_t st, float * x, int n, uint32_t seq, const int * d_seq = nullptr);
    // x_out[0, n) = the fp32 sum of the ranks' fp16 x_in (no fp16 rounding or overflow of a sum). x_in and x_out: 16-byte aligned, no overlap.
    // The inputs travel as fp16. The later stages of N = 4 and 8 send partial sums, which fp16 cannot hold, as fp32: the bytes
    // against allreduce_f32 are 1/2 for N = 2, 3, 5, 6, 7, 3/4 for N = 4 and 5/6 for N = 8
    void allreduce_f16(int rank, hipStream_t st, const __half * x_in, float * x_out, int n, uint32_t seq, const int * d_seq = nullptr);

    // x[0, n) of rank src to rank dst: src calls send_f32, dst calls recv_f32 with the same n and number. A send returns to the stream once
    // the data is in the mailbox, so up to 2 may be ahead of their recvs; a third waits on the card for the first one's recv.
    void send_f32(int src_rank, int dst_rank, hipStream_t st, const float * x, int n, uint32_t seq, const int * d_seq = nullptr);
    void recv_f32(int src_rank, int dst_rank, hipStream_t st, float * x, int n, uint32_t seq, const int * d_seq = nullptr);
    // allocates src -> dst's mailbox; the first send or recv does it too. Call it at start, before any collective is in flight: it clears
    // the mailbox on the card, and that cannot be recorded into a graph (a first use under stream capture throws)
    void open_channel(int src_rank, int dst_rank);

    // *d_seq = v, a tiny kernel ordered on st (not a copy: decode-graphs.md, rule 3)
    static void set_seq(hipStream_t st, int * d_seq, uint32_t v);

    // the number of a collective that timed out on some rank, 0: none. Host side, after the ranks' streams are synchronized
    int check_err() const;

    int size() const { return n_; }
    int dev(int rank) const { return devs_.at(rank); }
    bool host_sync() const { return host_sync_; }
    bool graph_safe() const { return !host_sync_; }
    // src's card writes dst's VRAM directly (as probed, p2p_mode applied; a refused allocation still falls back to host memory)
    bool can_peer(int src_rank, int dst_rank) const { return peer_[src_rank][dst_rank]; }

private:
    // a mailbox w -> r: 2 slots of data, then the flags of the 2 slots. The same memory as w's card and as r's card address it
    struct Box {
        void * mem = nullptr;   // as allocated
        int owner = -1;         // the card whose VRAM it is; -1: pinned host memory
        char * w = nullptr, * r = nullptr;
    };
    struct Channel {
        Box data;               // src -> dst
        Box ack;                // dst -> src: the last number dst has finished reading
        DevBuf cnt;             // on dst's card: blocks of the running recv that are done
        bool open = false;
    };
    Box make_box(int w, int r, size_t bytes);
    void free_box(Box & b);
    void clear(int dev, void * p, size_t bytes);
    void check_args(int rank, int peer, hipStream_t st, int n) const;
    Channel & channel(int src, int dst, hipStream_t st);

    // host-sync mode
    bool barrier(int rank, uint32_t seq);   // false: gave up
    void fail(int rank, uint32_t seq);
    void host_reduce(int rank, hipStream_t st, const void * in, bool f16, float * out, int n, uint32_t seq);
    bool host_wait(const int * flag, uint32_t seq, int rank, uint32_t err_seq);

    int n_ = 0;
    std::vector<int> devs_;
    size_t max_floats_ = 0, slot_bytes_ = 0;
    bool host_sync_ = false, butterfly_ = false;
    long long timeout_ms_ = 30000;
    bool peer_[G9_MAX_CARDS][G9_MAX_CARDS] = {};
    Box box_[G9_MAX_CARDS][G9_MAX_CARDS];      // [writer][reader], the pairs the all-reduce uses
    Channel chan_[G9_MAX_CARDS][G9_MAX_CARDS]; // [src][dst]
    std::mutex chan_m_;
    int * err_ = nullptr;                      // pinned host memory, a cache line a rank
    int * derr_[G9_MAX_CARDS] = {};            // rank's word as its card addresses it
    unsigned long long limit_[G9_MAX_CARDS] = {};

    float * hin_[G9_MAX_CARDS] = {};           // host-sync mode, pinned: each rank's input, and the sum
    float * hsum_ = nullptr;
    int hn_[G9_MAX_CARDS] = {};                // n and number each rank came with
    uint32_t hseq_[G9_MAX_CARDS] = {};
    std::atomic<int> bar_cnt_{0};
    std::atomic<uint32_t> bar_gen_{0};
    std::atomic<bool> broken_{false};
};

} // namespace g9
