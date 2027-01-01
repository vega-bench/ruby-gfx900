#pragma once
#include "weights.h"
#include "z_attention.h"
#include <utility>

#ifdef G9_Z_BLAS
extern "C" void sgemm_(const char*, const char*, const int*, const int*, const int*,
                       const float*, const float*, const int*, const float*, const int*,
                       const float*, float*, const int*);
#endif

namespace g9image::z {
namespace block_detail {
inline size_t checked_width(const Matrix &x) {
    require(!x.empty() && x.size() <= 4608, "Z token count");
    size_t d = x.front().size();
    require(d && d <= 10240, "Z feature width");
    for (const auto &row : x) {
        require(row.size() == d, "Z ragged input");
        if (!std::all_of(row.begin(), row.end(), [](float v){return std::isfinite(v);}))
            throw std::runtime_error("nonfinite Z activation");
    }
    return d;
}

inline Vector parameter(const Weights &w, const std::string &key, size_t size) {
    const auto &t = w.at(key);
    require(t.shape == Shape{size}, "Z parameter shape: " + key);
    return t.read(0, size);
}

inline void normalize(Matrix &x, const Vector &gain, float eps) {
    require(eps > 0 && std::isfinite(eps), "Z RMS epsilon");
    const size_t width = gain.size();
    for (auto &row : x) {
        require(width && row.size() % width == 0, "Z RMS group");
        for (size_t h = 0; h < row.size(); h += width) {
            double sum = 0;
            for (size_t j = 0; j < width; ++j)
                sum += double(row[h+j]) * row[h+j];
            float scale = 1.0 / std::sqrt(sum / width + eps);
            for (size_t j = 0; j < width; ++j)
                row[h+j] = (row[h+j] * scale) * gain[j];
        }
    }
}
} // namespace block_detail

inline Matrix rms(const Weights &w, const std::string &prefix, Matrix x, float eps = 1e-5f) {
    auto gain = block_detail::parameter(w, prefix + ".weight", block_detail::checked_width(x));
    block_detail::normalize(x, gain, eps);
    return x;
}

// Weight rows are contiguous outputs. Expand bounded panels once per sequence,
// including for the 10240-wide feed-forward branch.
inline Matrix linear(const Weights &w, const std::string &prefix, const Matrix &x, bool bias = false) {
    size_t d = block_detail::checked_width(x);
    const auto &t = w.at(prefix + ".weight");
    require(t.shape.size() == 2 && t.shape[1] == d && t.shape[0] && t.shape[0] <= 15360,
            "Z linear shape: " + prefix);
    size_t out = t.shape[0];
    Vector b = bias ? block_detail::parameter(w, prefix + ".bias", out) : Vector(out);
    Matrix y(x.size(), Vector(out));
#ifdef G9_Z_BLAS
    Vector input;
    input.reserve(x.size() * d);
    for (const auto &row : x) input.insert(input.end(), row.begin(), row.end());
#endif
    size_t tile = std::min<size_t>(1024, (1u << 22) / d);
    for (size_t start = 0; start < out; start += tile) {
        size_t count = std::min(tile, out - start);
        auto weights = t.read(start * d, count * d);
#ifdef G9_Z_BLAS
        // Column-major view of row-major buffers: Y^T = W X^T.
        int m = int(count), n = int(x.size()), k = int(d);
        float one = 1, zero = 0;
        Vector panel(count * x.size());
        sgemm_("T", "N", &m, &n, &k, &one, weights.data(), &k, input.data(), &k,
               &zero, panel.data(), &m);
#endif
        for (size_t i = 0; i < x.size(); ++i) {
            for (size_t j = 0; j < count; ++j) {
#ifdef G9_Z_BLAS
                float value = panel[i * count + j];
#else
                double value = 0;
                for (size_t k = 0; k < d; ++k)
                    value += double(x[i][k]) * weights[j*d+k];
#endif
                y[i][start+j] = value + b[start+j];
                if (!std::isfinite(y[i][start+j])) throw std::overflow_error("Z linear output");
            }
        }
    }
    return y;
}

// Single-image Turbo. Context refiners are unmodulated. Noise refiners and
// joint layers use a single global time embedding for the entire sequence.
inline Matrix block(const Weights &weights, const std::string &prefix, Matrix x,
                    const std::vector<Position> &pos, const Vector &temb = {}) {
    size_t d = block_detail::checked_width(x);
    require(d <= 3840 && d % 128 == 0 && pos.size() == x.size(), "Z block input");
    const std::string p = prefix + ".";
    const std::string ada = p + "adaLN_modulation.0";
    bool mod = weights.count(ada + ".weight") != 0;
    require(mod == bool(weights.count(ada + ".bias")) &&
            temb.size() == (mod ? std::min<size_t>(256, d) : 0), "Z modulation input");
    Vector factors(4*d, 1);
    if (mod) {
        auto params = linear(weights, ada, Matrix{temb}, true);
        factors = std::move(params.front());
        require(factors.size() == 4*d, "Z modulation width");
        for (size_t j = 0; j < factors.size(); ++j)
            factors[j] = (j / d) % 2 ? std::tanh(factors[j]) : 1 + factors[j];
    }
    auto norm = [&](const std::string &name, Matrix rows, size_t chunk) {
        rows = rms(weights, p + name, std::move(rows));
        for (auto &row : rows)
            for (size_t j = 0; j < d; ++j) row[j] *= factors[chunk*d+j];
        return rows;
    };
    auto residual = [&](const std::string &name, Matrix rows, size_t chunk) {
        require(rows.front().size() == d, "Z residual width");
        rows = norm(name, std::move(rows), chunk);
        for (size_t i = 0; i < rows.size(); ++i)
            for (size_t j = 0; j < d; ++j)
                x[i][j] += rows[i][j];
    };
    {
        Matrix a = norm("attention_norm1", x, 0);
        auto project = [&](const std::string &axis) {
            auto rows = linear(weights, p + "attention.to_" + axis, a);
            require(rows.front().size() == d, "Z attention projection");
            if (axis != "v") {
                auto gain = block_detail::parameter(weights, p + "attention.norm_" + axis + ".weight", 128);
                block_detail::normalize(rows, gain, 1e-5f);
            }
            return rows;
        };
        auto attended = attention(project("q"), project("k"), project("v"), pos);
        residual("attention_norm2", linear(weights, p + "attention.to_out.0", attended), 1);
    }
    Matrix f = norm("ffn_norm1", x, 2);
    Matrix hidden = linear(weights, p + "feed_forward.w1", f);
    {
        auto gate = linear(weights, p + "feed_forward.w3", f);
        require(hidden.front().size() == d*8/3 && gate.front().size() == d*8/3, "Z FFN width");
        for (size_t i = 0; i < hidden.size(); ++i)
            for (size_t j = 0; j < hidden[i].size(); ++j) {
                float v = hidden[i][j];
                hidden[i][j] = (v / (1 + std::exp(-v))) * gate[i][j];
            }
    }
    residual("ffn_norm2", linear(weights, p + "feed_forward.w2", hidden), 3);
    block_detail::checked_width(x);
    return x;
}
} // namespace g9image::z
