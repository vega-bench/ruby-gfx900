// The MTP head a run uses (a separate head file, or none) and the draft settings that file recommends.
//   --mtp-file F     that file; it must match the model (architecture, n_embd, a blk.<n_layer> nextn block), else an error
//   --mtp-file none  no separate head (a built-in one is used if the model has it)
//   neither          auto-pickup: the one mtp-*.gguf next to the model that matches it; a mismatched file is skipped
//                    with a message, and several matching files load none of them (pass --mtp-file). Off under G9_TSPLIT.
// A head file may carry its recommended settings: ruby.mtp.depth, ruby.mtp.gap, ruby.mtp.draft_vocab (scripts/mtp-head.py).
#pragma once
#include <string>
#include "config.h"
#include "gguf_file.h"

namespace g9 {

struct MtpHead {
    std::string path;    // empty: no separate head
    bool autop = false;  // found next to the model
    int depth = 0;       // recommended draft depth (0: the file recommends none)
    bool depth_up = false;   // the file's depth 3 raised to 4 (Qwen4, resolve_mtp_head)
    float gap = 0;       // recommended G9_MTP_GAP
    int def_depth = 0;   // --mtp auto's depth when no head file gives one (Qwen4: 2, the speculation controller picks 1 or 2)
    float def_gap = 0;   // the model's default gap at depth >= 3 when nothing else sets one (Qwen3.8-27B: 2)
    int vocab = 0;       // recommended draft vocab
    std::string note;    // what was found or skipped, for the log (may be empty)
};

// throws std::runtime_error when an explicit --mtp-file does not match the model
MtpHead resolve_mtp_head(const std::string & model_path, const GGUFFile & f, const QwenConfig & c, const std::string & arg);

// NemoChonk's MTP block (mtp-NemoChonk-*.gguf, blk.<n_layer>): the same choice of --mtp-file F, none and auto-pickup, except that a
// model file never has a block of its own that is used without --mtp-file, and G9_TSPLIT means nothing. --mtp auto is depth 3
MtpHead resolve_nemo_mtp_head(const std::string & model_path, const NemoChonkConfig & c, const std::string & arg);

// the effective draft settings: explicit flag > environment > head file > the model's default > off. Returns the log line.
// spec: run the speculation controller where the model has one (Qwen4). Off when the depth is a head file's: its
// recorded depth / gap / draft vocab were tuned for that head (fixed depth 3 + gap 4 + vocab 65536 for the 12-07 Qwen4
// head beat the controller on code / edits / tool calls), so --mtp auto with a head file keeps 2.0's behaviour.
struct MtpSettings { int depth; float gap; int vocab; bool spec = true; };
std::string mtp_settings(const MtpHead & h, bool has_head, int depth_arg, float gap_arg, int vocab_arg, bool greedy_only,
                         bool greedy, MtpSettings & s);

} // namespace g9
