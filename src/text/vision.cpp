#include "vision.h"
#include "text.h"
#include "prompt_runs.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "hash/hash.h"
#include "gguf.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <thread>

#include "vision_backend.inc"

namespace g9 {

Vision::Vision(const std::string & mmproj, const Text & tx, int n_threads) : Vision(mmproj, tx.model(), n_threads) {}

Vision::Vision(const std::string & mmproj, llama_model * model, int n_threads) {
    vocab_ = llama_model_get_vocab(model);
    mtmd_context_params mp = mtmd_context_params_default();
    encoder_backend_ = configure_vision_backend(mp, mmproj);
    mp.n_threads = n_threads > 0 ? n_threads : (int) std::max(1u, std::thread::hardware_concurrency());
    mp.print_timings = false;
    mp.warmup = false;
    // G9_VISION_MAX_TOKENS: at most this many image tokens an image (mtmd downscales larger ones; unset: the
    // projector's own limit, 4096 for Qwen4). Bounds the encoder's VRAM and time on large images.
    if (const char * e = std::getenv("G9_VISION_MAX_TOKENS"); e && std::atoi(e) > 0) mp.image_max_tokens = std::atoi(e);
    ctx_ = mtmd_init_from_file(mmproj.c_str(), model, mp);
    if (!ctx_) throw std::runtime_error("Vision: could not load " + mmproj);
    if (!mtmd_support_vision(ctx_)) throw std::runtime_error("Vision: " + mmproj + " has no vision encoder");
    video_ = video_supported(ctx_);
    // the projector's real output width, from its last projection tensor (what mtmd's encoder writes a row of:
    // mtmd-model.cpp n_mmproj_embd, inkling2v: mm.2.weight ne[1]); the header's projection_dim must agree if present
    gguf_init_params gp = {true, nullptr};
    if (gguf_context * g = gguf_init_from_file(mmproj.c_str(), gp)) {
        for (const char * key : {"clip.vision.projector_type", "clip.projector_type"}) {
            const int64_t k = gguf_find_key(g, key);
            if (k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING) { proj_type = gguf_get_val_str(g, k); break; }
        }
        if (proj_type == "inkling2v") {
            const int64_t w = gguf_find_tensor(g, "mm.2.weight"), b = gguf_find_tensor(g, "mm.2.bias");
            if (w >= 0) proj_width = (int) gguf_get_tensor_ne(g, w)[1];
            if (b >= 0 && gguf_get_tensor_ne(g, b)[0] != proj_width) proj_width = -1;
            const int64_t k = gguf_find_key(g, "clip.vision.projection_dim");
            if (k >= 0 && (int) gguf_get_val_u32(g, k) != proj_width) proj_width = -1;
        } else if (proj_type == "gemma4v") {   // mtmd-model.cpp n_mmproj_embd: mm.input_projection.weight ne[1]
            const int64_t w = gguf_find_tensor(g, "mm.input_projection.weight");
            if (w >= 0) proj_width = (int) gguf_get_tensor_ne(g, w)[1];
        }
        gguf_free(g);
    }
}

bool Vision::sequential() const { return !mtmd_decode_use_mrope(ctx_); }

Vision::~Vision() { if (ctx_) mtmd_free(ctx_); }

const char * Vision::marker() const { return mtmd_get_marker(ctx_); }

mtmd_input_chunks * Vision::chunks(const common_chat_params & p, const std::vector<std::string> & images) {
    std::vector<VisionMedia> m(images.size());
    for (size_t i = 0; i < images.size(); ++i) m[i].bytes = images[i];
    return chunks(p, m);
}

mtmd_input_chunks * Vision::chunks(const common_chat_params & p, const std::vector<VisionMedia> & media) {
    // bitmaps, in order; each media's items: a bitmap index, or -1 and a text (a video's timestamps)
    struct BmFree { void operator()(mtmd_bitmap * b) const { mtmd_bitmap_free(b); } };
    std::vector<std::unique_ptr<mtmd_bitmap, BmFree>> bms;
    std::vector<std::vector<std::pair<int, std::string>>> items(media.size());
    videos.clear();
    int left = video_budget;
    for (size_t i = 0; i < media.size(); ++i) {
        const VisionMedia & md = media[i];
        if (!md.video) {
            auto opt = mtmd_helper_init_opt_default();
            opt.allow_video = false;
            mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(ctx_,
                (const unsigned char *) md.bytes.data(), md.bytes.size(), false, opt);
            if (!w.bitmap) throw std::runtime_error("could not decode a still image; send videos using video_url");
            if (mtmd_bitmap_is_audio(w.bitmap)) { mtmd_bitmap_free(w.bitmap); throw std::runtime_error("audio input is not supported"); }
            items[i].push_back({(int) bms.size(), std::string()});
            bms.emplace_back(w.bitmap);
            continue;
        }
        if (!video_) throw std::runtime_error("video input is not available with this model's projector or without ffmpeg");
        VideoOpts vo = md.vo;
        if (video_budget > 0) {
            if (left <= 0) throw std::runtime_error("no room left in the context for another video");
            vo.max_tokens = vo.max_tokens > 0 ? std::min(vo.max_tokens, left) : left;
        }
        VideoInfo vi;
        std::vector<VideoPart> parts = decode_video(ctx_, md.bytes, hash_sha256_hex(md.bytes.data(), md.bytes.size()), vo, vi);
        for (auto & pt : parts) {
            if (pt.bm) { items[i].push_back({(int) bms.size(), std::string()}); bms.emplace_back(pt.bm); pt.bm = nullptr; }
            else items[i].push_back({-1, pt.text});
        }
        left -= vi.est_tokens;
        videos.push_back(vi);
    }
    const std::string mk = marker();
    std::vector<std::string> texts;
    std::vector<std::pair<int, bool>> plan;   // (text index or -1 - bitmap index, parse_special)
    size_t nb = 0;
    auto text = [&](const std::string & t, bool parse, const std::vector<int32_t> *) {
        texts.push_back(t);
        plan.push_back({(int) texts.size() - 1, parse});
    };
    prompt_runs(vocab_, p, &mk, text, [&]() {
        if (nb >= media.size()) throw std::runtime_error("more image markers than images");
        for (auto & it : items[nb++]) {
            if (it.first >= 0) plan.push_back({-1 - it.first, false});
            else text(it.second, false, nullptr);  // video timestamp
        }
    });
    if (nb != media.size()) throw std::runtime_error("more images than image markers");
    std::vector<mtmd_input_text> it(plan.size());
    std::vector<mtmd_input_part> parts(plan.size());
    std::vector<const mtmd_input_part *> pp(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        if (plan[i].first >= 0) {
            const std::string & t = texts[plan[i].first];
            it[i] = {t.c_str(), t.size(), false, plan[i].second};
            parts[i] = {&it[i], nullptr};
        } else parts[i] = {nullptr, bms[-1 - plan[i].first].get()};
        pp[i] = &parts[i];
    }
    mtmd_input_chunks * ch = mtmd_input_chunks_init();
    // add_special: BOS per the vocab, as Text::prompt_tokens (Qwen: none)
    if (mtmd_tokenize_from_parts(ctx_, ch, pp.data(), pp.size(), true) != 0) {
        mtmd_input_chunks_free(ch);
        throw std::runtime_error("could not tokenize the prompt with images");
    }
    return ch;
}

std::vector<VisionSeg> Vision::segments(const common_chat_params & p, const std::vector<std::string> & images, int n_embd) {
    std::vector<VisionMedia> m(images.size());
    for (size_t i = 0; i < images.size(); ++i) m[i].bytes = images[i];
    return segments(p, m, n_embd);
}

std::vector<VisionSeg> Vision::segments(const common_chat_params & p, const std::vector<VisionMedia> & media, int n_embd) {
    struct ChFree { void operator()(mtmd_input_chunks * c) const { mtmd_input_chunks_free(c); } };
    // sequential image rows (Inkling, Gemma 4): only the projectors whose layout is checked here (inkling2v: one row a 2x2
    // patch group, raster order, proj_width floats; gemma4v: one row a pooled patch), and only at the decoder's width; refused before anything is
    // encoded, cached or handed to the decoder
    if (sequential() && ((proj_type != "inkling2v" && proj_type != "gemma4v") || proj_width != n_embd))
        throw std::runtime_error("image input: projector " + (proj_type.empty() ? std::string("?") : proj_type) + " output width " +
                                 std::to_string(proj_width) + " does not fit this decoder (inkling2v or gemma4v, width " + std::to_string(n_embd) + ")");
    std::unique_ptr<mtmd_input_chunks, ChFree> ch(chunks(p, media));
    std::vector<VisionSeg> out;
    encode_ms = 0;
    cache_hits = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch.get()); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(ch.get(), i);
        const auto ty = mtmd_input_chunk_get_type(c);
        if (ty == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            if (!out.empty() && !out.back().image) out.back().toks.insert(out.back().toks.end(), t, t + n);
            else { VisionSeg s; s.toks.assign(t, t + n); out.push_back(std::move(s)); }
            continue;
        }
        if (ty != MTMD_INPUT_CHUNK_TYPE_IMAGE) throw std::runtime_error("only image media is supported");
        const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(c);
        const size_t n = mtmd_input_chunk_get_n_tokens(c);
        VisionSeg s;
        s.image = true;
        s.id = mtmd_input_chunk_get_id(c) ? mtmd_input_chunk_get_id(c) : "";
        if (sequential()) {
            // sequential positions (a decoder without M-RoPE, e.g. Inkling): row k at pos_0 + k in every dimension,
            // n_pos = rows. The decoder advances one ordinary position a row.
            bool ok = mtmd_image_tokens_get_n_pos(im) == (llama_pos) n && n > 0;
            for (size_t k = 0; ok && k < n; ++k) {
                const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
                ok = q.t == (llama_pos) k && q.x == (llama_pos) k && q.y == (llama_pos) k;
            }
            if (!ok) throw std::runtime_error("this mmproj's image positions are not sequential");
            s.seq = true; s.nx = (int) n; s.ny = 1;
        }
        for (size_t k = 0; !s.seq && k < n; ++k) {
            const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
            s.nx = std::max(s.nx, (int) q.x + 1); s.ny = std::max(s.ny, (int) q.y + 1);
        }
        bool ok = s.seq || ((size_t) s.nx * s.ny == n && mtmd_image_tokens_get_n_pos(im) == std::max(s.nx, s.ny));
        for (size_t k = 0; !s.seq && ok && k < n; ++k) {
            const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
            ok = q.t == 0 && q.x == (int) (k % s.nx) && q.y == (int) (k / s.nx) && q.z == 0;
        }
        if (!s.seq && !ok) throw std::runtime_error("this mmproj's image positions are not supported (M-RoPE grid only)");
        // the encoder cache: the id is the SHA-256 of the image file (mtmd), so a repeated image skips the encoder
        const size_t ne = n * (size_t) n_embd;
        auto hit = cache_.begin();
        while (hit != cache_.end() && (hit->first != s.id || hit->second.size() != ne)) ++hit;
        if (!s.id.empty() && hit != cache_.end()) {
            s.embd = hit->second;
            cache_.splice(cache_.begin(), cache_, hit);
            ++cache_hits;
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(ctx_, c) != 0) throw std::runtime_error("image encoding failed");
            encode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const float * e = mtmd_get_output_embd(ctx_);
            s.embd.assign(e, e + ne);
            if (s.seq) {   // the rows the decoder will take: finite, and an identity for prefix reuse
                for (float v : s.embd) if (!std::isfinite(v)) throw std::runtime_error("image encoding produced non-finite rows");
                if (s.id.empty()) throw std::runtime_error("internal: an image without its identity");
            }
            if (!s.id.empty() && ne * sizeof(float) <= cache_max) {
                cache_.emplace_front(s.id, s.embd);
                cache_bytes_ += ne * sizeof(float);
                while (cache_bytes_ > cache_max) { cache_bytes_ -= cache_.back().second.size() * sizeof(float); cache_.pop_back(); }
            }
        }
        out.push_back(std::move(s));
    }
    return out;
}

} // namespace g9
