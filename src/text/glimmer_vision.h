// Muse Glimmer 1.5 image encoder: the ViT-G/14 vision tower + adapter MLP of
// mmproj-Muse-Glimmer-1.5-30B-BF16.gguf (clip.vision.projector_type = "muse-glimmer-1.5"), self-contained.
//
// The reference is llama.cpp tools/mtmd (models/muse-glimmer.cpp graph, mtmd-subcontext.cpp set_input,
// mtmd-image.cpp preprocessor, upstream #35153/#35170/#35195). This module reproduces that graph on the CPU
// with no ggml dependency: its own GGUF reader (the file is mmap'd, weights are read in place, nothing is
// copied or uploaded), FP32 math and FP32 accumulation over the BF16 weights.
//
// Pipeline (one still image, or one video frame pair):
//   RGB u8 --Lanczos (Pillow) stretch to a 28-px multiple--> [-1,1] planar
//   --patch 14x14 conv (Conv3d temporal kernel: w0*frame0 + w1*frame1; a still image is both frames)
//   + learned 32x32 position table, bilinearly resized to the patch grid
//   --gather into 32x32-patch windows--> pre-LN --50 pre-norm blocks (2D RoPE; 3 windowed layers, then 1 global)
//   --post-LN, un-gather--> (video: 2x2 average pool) --2x2 pixel shuffle (6144 = 1536 x 4, channel-major)
//   --mm.0 6144->4096, GELU(erf), mm.1 4096->4096, GELU(erf), mm.2 4096->6656--> rows for the decoder.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace g9 {

// The prompt markers mtmd uses for this projector (mtmd.cpp, PROJECTOR_TYPE_MUSE_GLIMMER_1_5). A still image:
// <|image_start|> rows <|image_end|>. A video: <|vid_start|> ... <|vid_end|> around the whole clip, frame pairs
// separated by <|vid_frame_separator|>, no image markers around the pairs.
inline constexpr const char * GLIMMER_IMG_BEGIN = "<|image_start|>";
inline constexpr const char * GLIMMER_IMG_END   = "<|image_end|>";
inline constexpr const char * GLIMMER_VID_BEGIN = "<|vid_start|>";
inline constexpr const char * GLIMMER_VID_END   = "<|vid_end|>";
inline constexpr const char * GLIMMER_VID_SEP   = "<|vid_frame_separator|>";

struct GlimmerVisionHParams {
    std::string projector_type;   // "muse-glimmer-1.5" (or "muse-glimmer": 1.0, no video pooling)
    int n_embd = 1536;            // clip.vision.embedding_length
    int n_ff = 8960;              // clip.vision.feed_forward_length
    int n_head = 16;              // clip.vision.attention.head_count (head dim 96)
    int n_layer = 50;             // clip.vision.block_count
    int patch_size = 14;          // clip.vision.patch_size
    int image_size = 896;         // clip.vision.image_size (informational; the input size is dynamic)
    int n_merge = 2;              // clip.vision.spatial_merge_size (2x2 pixel shuffle)
    int proj_dim = 6656;          // clip.vision.projection_dim = mm.2 output = the decoder's n_embd
    int pos_grid = 32;            // sqrt(rows of v.position_embd.weight); also the attention window, in patches
    int sparse_factor = 4;        // layers il with (il+1) % 4 == 0, and the last, attend globally
    int video_pool = 2;           // 1.5: 2x2 average pool of a video frame pair's patches before the shuffle
    int video_max_frame_tokens = 256;
    float eps = 1e-5f;            // clip.vision.attention.layer_norm_epsilon
    float rope_theta = 10000.0f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// The tower on a card (src/models/muse-glimmer/glimmer_vision_gpu.inc): what the encoder hands it, by pointers into the mmap.
struct GlimmerVisionGpuDesc {
    struct M { const void * data = nullptr; bool bf16 = true; int K = 0, N = 0; };   // [N][K]
    struct L { M q, k, v, o, up, down; const float * bq, * bk, * bv, * bo, * bup, * bdown, * ln1_w, * ln1_b, * ln2_w, * ln2_b; };
    int D = 0, F = 0, NH = 0, n_merge = 2, sparse_factor = 4, max_patches = 4096;
    int patch = 14;             // the patch embedding: 2 frames x 3 channels x patch x patch pixels -> D
    const float * patch_w = nullptr;   // [D][2 * 3 * patch * patch], as the CPU's product takes them (Options::f16_patch_embd)
    float eps = 1e-5f;
    bool bf16_act = true;       // Options::bf16_activations: the matmuls' inputs rounded to bf16
    std::vector<L> layers;
    M mm0, mm1, mm2;
    const float * pre_w = nullptr, * pre_b = nullptr, * post_w = nullptr, * post_b = nullptr;
};
struct GlimmerVisionGpuJob {
    int T = 0, gw = 0;                              // patches; of them a row of the picture
    const float * f0 = nullptr, * f1 = nullptr;     // the two frames' pixels [3][gh * patch][gw * patch], rounded as the CPU's; a still image: f1 = f0
    const int32_t * perm = nullptr;                 // [T]: window order -> raster patch
    const float * pos = nullptr;                    // [T][D] the resized position table, in window order: added to the patch embedding
    const int32_t * pos_w = nullptr, * pos_h = nullptr;
    const float * cs = nullptr;                     // [n_pos][head dim / 4][cos, sin]
    int n_pos = 0;
    std::vector<std::pair<int, int>> segs;          // the windows: offset, length
    int n_out = 0, n_pool = 1;                      // output rows; patches averaged into one before the shuffle
    const int32_t * src = nullptr;                  // [n_out][4][n_pool]: the patches (window order) of each output row
    float * out = nullptr;                          // [n_out][proj_dim]
    const std::function<void(const char *, const float *, int, int)> * debug = nullptr;   // Options::debug: layer_out-<il> (not the last)
};
class GlimmerVisionGpu {
public:
    virtual ~GlimmerVisionGpu() = default;
    virtual void run(const GlimmerVisionGpuJob & j) = 0;   // throws when it cannot (the caller encodes on the CPU)
    virtual int max_patches() const = 0;
    virtual std::string info() const = 0;
};
// patches of the largest picture an encoder takes: an image of max_tokens rows, or a video frame pair
inline int glimmer_vision_max_patches(const GlimmerVisionHParams & hp, int max_tokens) {
    return std::max(max_tokens, hp.video_max_frame_tokens * hp.video_pool * hp.video_pool) * hp.n_merge * hp.n_merge;
}
// Two cards (G9_VISION_DUAL): the first window of the second card, which takes windows [s, end) and the home card [0, s), so that the
// larger share is as small as it can be with at most cap1 patches on the second. 0: the home card alone (one window, or a picture
// so small that the exchanges would cost more than they save).
inline int glimmer_vision_split(const std::vector<std::pair<int, int>> & segs, int cap1) {
    int T = 0, best = 0, most = 0, t0 = 0;
    for (auto & s : segs) T += s.second;
    if (T < 1024) return 0;
    for (int s = 1; s < (int) segs.size(); ++s) {
        t0 += segs[s - 1].second;
        const int t1 = T - t0, m = std::max(t0, t1);
        if (t1 <= cap1 && (!best || m < most)) { best = s; most = m; }
    }
    return best;
}
// VRAM the tower of this mmproj takes on the home card, with what glimmer_vision_gpu_make wants free beside it: its buffers and
// the streamed weights' slots (G9_VISION_RESIDENT=1: all weights). For the fit check before the model is loaded (fit_extra).
// The same with a second card (G9_VISION_DUAL). That one needs less, and is left out when it has not even that.
// From the file's shapes only: no card needed. In g9core (glimmer_vision_gpu.inc). Throws when the file is no Glimmer projector.
size_t glimmer_vision_gpu_need_bytes(const std::string & mmproj_path, int max_tokens);
// G9_VISION_GPU without a card to ask (g9-info): 1 / auto yes, 0 no, unset or empty: in a gfx900 build (G9_GFX900). g9-server
// asks the card itself (GlimmerImages::want_gpu)
static inline bool glimmer_vision_gpu_wanted() {
    const char * e = getenv("G9_VISION_GPU");
    if (e && *e) return std::string(e) == "auto" || atoi(e) != 0;
#ifdef G9_GFX900
    return true;
#else
    return false;
#endif
}
// G9_GL_IMAGE_MAX_TOKENS, else G9_VISION_MAX_TOKENS: rows an image at most (Options::max_tokens), as GlimmerImages reads them
static inline int glimmer_image_max_tokens() {
    const char * e = getenv("G9_GL_IMAGE_MAX_TOKENS");
    if (!e || !*e) e = getenv("G9_VISION_MAX_TOKENS");
    return e && atoi(e) > 0 ? std::max(16, std::min(4096, atoi(e))) : 1024;
}
// On card dev, with dev1 (< 0: none) for half of the larger pictures when that one has the room (info() says if not).
// null with the reason in `why` when card dev has no room or the file another shape. Weak: a program without g9core has none.
__attribute__((weak)) std::unique_ptr<GlimmerVisionGpu> glimmer_vision_gpu_make(const GlimmerVisionGpuDesc & d, int dev, int dev1, std::string & why);

struct GlimmerVisionOutput {
    int nx = 0, ny = 0;           // output token grid (merged): rows are in raster order, nx a row
    int n_tokens = 0;             // nx * ny
    int n_embd = 0;               // proj_dim (6656)
    int in_w = 0, in_h = 0;       // the resized input the encoder saw, pixels
    std::vector<float> embd;      // n_tokens * n_embd, row-major
    double preprocess_ms = 0, encode_ms = 0;   // resize + normalize; the rest
    double gpu_ms = 0;            // of encode_ms: on the card, copies included (the rest is the CPU's position table and pixel rounding)
    bool gpu = false;             // encoded on the card
};

class GlimmerVisionEncoder {
public:
    struct Options {
        int n_threads = 0;        // OpenMP threads (0: the OpenMP default, all hardware threads)
        // Merged output tokens an image may have at most (mtmd: hparams.set_default_max_tokens(32*32), raised
        // by --image-max-tokens up to the model limit 4096). 1024 = a 64x64 patch grid = 896x896 px.
        int max_tokens = 1024;
        // Round each BF16 matmul's FP32 input to BF16 first, as ggml-cpu does (the BF16 vec_dot_type) and as the
        // Transformers model computes in bf16. Accumulation is FP32 either way. false: FP32 inputs (a little
        // more exact, further from the llama.cpp CPU reference).
        bool bf16_activations = true;
        // Round the patch-embedding inputs and weights to F16 as upstream ggml_conv_2d does (its im2col is F16
        // for an F32 kernel, and the F32 kernel then meets the F16 vec_dot_type): F16 x F16 products, FP32 sums.
        // Keeps the input bit-compatible with llama.cpp (rel 1.8e-4 off otherwise, amplified by the late layers'
        // massive activations). false: full FP32 patch embedding.
        bool f16_patch_embd = true;
        bool verbose = false;     // load/encode notes on stderr
        // Parity/debug tap, called with row-major [rows][cols] FP32 intermediates named as mtmd's graph callbacks
        // (cb_eval): patch_embd (raster order, before the position table), after_posemb, layer_inp_normed-0, Qcur_pos-0, attn_out-0, ffn_out-0,
        // layer_out-<il> (window order), encoder_out (pixel-shuffled), projected. Unset: no cost.
        std::function<void(const char * name, const float * data, int rows, int cols)> debug;
    };

    // Maps the mmproj and binds every tensor; throws std::runtime_error on a missing, extra, mistyped or
    // misshaped tensor, or a projector type other than muse-glimmer(-1.5).
    explicit GlimmerVisionEncoder(const std::string & mmproj_path);
    GlimmerVisionEncoder(const std::string & mmproj_path, const Options & opt);
    ~GlimmerVisionEncoder();
    GlimmerVisionEncoder(const GlimmerVisionEncoder &) = delete;
    GlimmerVisionEncoder & operator=(const GlimmerVisionEncoder &) = delete;

    // clip.vision.projector_type of a GGUF ("" if absent or unreadable), without loading it: lets a caller pick
    // this encoder over the mtmd path.
    static std::string probe_projector_type(const std::string & mmproj_path);

    const GlimmerVisionHParams & hparams() const;
    const Options & options() const;
    int n_embd_out() const;                 // 6656
    size_t n_tensors_file() const;          // tensors in the GGUF (810)
    size_t n_tensors_bound() const;         // of those, the ones the encoder uses (all 810, or the load threw)
    size_t weight_bytes() const;            // bytes of tensor data mapped

    // The size an image is stretched to before encoding (transformers get_aspect_ratio_preserving_size, as
    // mtmd's muse_glimmer_grid_size): a multiple of 28 px a side (56 for video frames), at most max_tokens
    // (video: video_max_frame_tokens) output tokens. width, height in pixels.
    static void grid_size(int img_w, int img_h, int patch_hw, int max_tokens, int & out_w, int & out_h);
    void target_size(int img_w, int img_h, bool video, int & out_w, int & out_h) const;
    int n_output_tokens(int img_w, int img_h, bool video = false) const;

    // Run the tower on card dev from now on, the patch embedding too (resizing the picture and the position table stays on the
    // CPU; G9_VISION_PROF=1 prints the time of both sides). False with the reason in
    // info when it cannot: then, and for any image the card fails on, the CPU encodes. Call it before the first encode.
    // With G9_TSPLIT=a,b and dev one of the two, the other card takes half of every larger picture (G9_VISION_DUAL=0: not).
    bool enable_gpu(int dev, std::string & info);
    // the same with the second card named: dev1 < 0 or G9_VISION_DUAL=0: card dev0 alone
    bool enable_gpu(int dev0, int dev1, std::string & info);
    bool on_gpu() const;

    // Encode one still image: packed RGB u8, w*h*3 bytes, row-major. Resizes (Lanczos, Pillow-exact),
    // normalizes, encodes. Thread-safe for concurrent calls (no shared mutable state), though each call
    // already uses every OpenMP thread.
    GlimmerVisionOutput encode_rgb(const uint8_t * rgb, int w, int h) const;
    // Encode one video frame pair (both w x h RGB u8). An odd last frame: pass it twice (mtmd repeats it).
    GlimmerVisionOutput encode_video_pair(const uint8_t * rgb0, const uint8_t * rgb1, int w, int h) const;

    // Lower level: already resized and normalized planar float input, [3][h][w] per frame (c-major, as mtmd's
    // inp_raw). w, h multiples of patch_size * n_merge (* video_pool for video). frame1 nullptr: a still image
    // (frame0 is used for both temporal taps). video: apply the 2x2 pool.
    GlimmerVisionOutput encode_planar(const float * frame0, const float * frame1, int w, int h, bool video) const;

    // Preprocessing only (exposed for tests and for parity checks against mtmd): Pillow Lanczos resize of
    // packed RGB u8, then (x/255 - mean)/std into planar [3][h][w].
    static std::vector<uint8_t> resize_lanczos(const uint8_t * rgb, int w, int h, int out_w, int out_h);
    std::vector<float> normalize_planar(const uint8_t * rgb, int w, int h) const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace g9
