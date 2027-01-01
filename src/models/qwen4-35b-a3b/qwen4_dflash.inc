// the DFlash2 drafter's members of Qwen35 (Qwen4-35B-A3B on one card; row split: its body whole on both, the lm head's rows halved), included at the end of qwen35.hip (inside namespace g9)
Qwen35::SlotState::SlotState() = default;
Qwen35::SlotState::SlotState(SlotState &&) noexcept = default;
Qwen35::SlotState::~SlotState() = default;

void Qwen35::dfl_init(const DFlash2 * share) {
    const QwenConfig & c = c_;
    if (!c.qwen4 || split_ || (comm_ && !rs_)) throw std::runtime_error("dflash2: Qwen4-35B-A3B on one card or the row split only (not with G9_SPLIT / G9_TSPLIT)");
    if (c.n_embd != DFlash2::E || c.n_layer <= 36) throw std::runtime_error("dflash2: the drafter is for Qwen4-35B-A3B");
    dfl_ = std::make_unique<DFlash2>(o_.dflash_path, c.n_vocab, st_, share);
    dtap_.alloc((size_t) std::max<int>(std::max<int>(NMAX, BMAX), pm_) * DFlash2::TW * 4);
    dlog_.alloc((size_t) DFlash2::T * c.n_vocab * 4);
    G9_CK(hipHostMalloc((void **) &dtk_, (size_t) DFlash2::ZMAX * 1024 * 4, hipHostMallocDefault));
    dmask_.resize(c.n_embd);
    embed_row(f_, *emb_, dfl_->mask_token(), dmask_.data());
    dst_ = std::make_unique<DflState>();
    for (size_t s = 0; s < park_.size(); ++s) if ((int) s != slot_) park_[s].dst = std::make_unique<DflState>();
}

void Qwen35::dfl_tap(int il, int nt) {   // hres_ right after the attention mixer: the previous combine is in, this layer's is not
    if (!dfl_) return;
    const int k = dfl_->tap_index(il);
    static const bool mean = getenv("G9_DFL_TAP") && atoi(getenv("G9_DFL_TAP")) == 0;   // 0: the mean of the 4 streams, as llama.cpp
    if (k >= 0) dfl_->tap(mean ? hres_.as<float>() : xn_.as<float>(), mean ? c_.hc : 1, nt, k, dtap_.as<float>());   // the mixer output
}

void Qwen35::dfl_feed(int row, int n, int pos) {
    if (dfl_ && dst_) dfl_->feed(*dst_, dtap_.as<float>() + (size_t) row * DFlash2::TW, n, pos);
}

void Qwen35::dfl_feed_tree(const int * accepted_nodes, int n_acc, int pos) {
    if (!dfl_ || !dst_ || !accepted_nodes || n_acc < 1) return;
    float * base = dtap_.as<float>();
    for (int k = 0; k < n_acc; ++k) {
        const int src = accepted_nodes[k];
        if (src != k) {
            G9_CK(hipMemcpyAsync(base + (size_t) k * DFlash2::TW, base + (size_t) src * DFlash2::TW,
                                 (size_t) DFlash2::TW * sizeof(float), hipMemcpyDeviceToDevice, st_));
        }
    }
    dfl_->feed(*dst_, base, n_acc, pos);
}

bool Qwen35::dfl_ready(int s) {
    if (!dfl_) return false;
    const DflState * d = (s == slot_ ? dst_ : park_[s].dst).get();
    return d && d->hi > d->lo && d->hi == st_np(s);
}

int64_t Qwen35::dfl_graph_replays() const {
    return dfl_ ? dfl_->graph_replays() : 0;
}

void Qwen35::dfl_draft(const int * slots, const int32_t * last, int Z, int32_t * out, float * conf, int nv) {
    constexpr int P = DFlash2::P, K = DFlash2::TOP;
    if (!dfl_ || Z < 1 || Z > DFlash2::ZMAX) throw std::runtime_error("dflash2: draft");
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.dfl_top(slots, last, Z, nv); });
        float v[512]; int32_t id[512];
        for (int z = 0; z < Z; ++z) {
            float * t = dtk_ + (size_t) z * 1024;
            rs_merge(t, ts_->peer->dtk_ + (size_t) z * 1024, P, K, id, v);
            memcpy(t, v, (size_t) P * K * 4); memcpy(t + 512, id, (size_t) P * K * 4);
        }
    } else dfl_top(slots, last, Z, nv);
    for (int z = 0; z < Z; ++z)
        dfl_->walk(z, last[z], (const int32_t *) (dtk_ + (size_t) z * 1024 + 512), dtk_ + (size_t) z * 1024, out + z * P, conf + z * P);
}

void Qwen35::dfl_draft_tree(int slot, int32_t last, int K, int32_t * out_ids, float * out_probs, int nv) {
    constexpr int P = DFlash2::P, TOP = DFlash2::TOP;
    if (!dfl_ || K < 1 || K > TOP || !out_ids || !out_probs)
        throw std::runtime_error("dflash2: dfl_draft_tree invalid arguments");
    if (ts_fan()) {
        ts_run([=](Qwen35 & r) { r.dfl_top(&slot, &last, 1, nv); });
        float v[512]; int32_t id[512];
        rs_merge(dtk_, ts_->peer->dtk_, P, TOP, id, v);
        memcpy(dtk_, v, (size_t) P * TOP * 4);
        memcpy(dtk_ + 512, id, (size_t) P * TOP * 4);
    } else {
        dfl_top(&slot, &last, 1, nv);
    }
    q4_dfl_topk_probs((const int32_t *) (dtk_ + 512), dtk_, P, TOP, K, out_ids, out_probs);
}

void Qwen35::dfl_top(const int * slots, const int32_t * last, int Z, int nv) {
    constexpr int T = DFlash2::T, P = DFlash2::P, K = DFlash2::TOP, ZM = DFlash2::ZMAX;
    const int E = c_.n_embd;
    DflState * s[ZM]; int pos[ZM]; const float * er[ZM];
    for (int z = 0; z < Z; ++z) {
        s[z] = (slots[z] == slot_ ? dst_ : park_[slots[z]].dst).get();
        pos[z] = st_np(slots[z]);
        embed_row(f_, *emb_, last[z], hrow_.data() + (size_t) z * E);
        er[z] = hrow_.data() + (size_t) z * E;
    }
    dfl_->body(s, pos, er, dmask_.data(), Z);
    DevMat Wr = M(q4_lm(f_));
    if (rs_ && nv > 0) nv = (nv + 2 * RS_RUN - 1) / (2 * RS_RUN) * RS_RUN;   // this card's half of them
    if (nv > 0 && nv < Wr.L.N && Wr.L.n_mat == 1) {
        if (Wr.L.row) Wr.L.N = nv;
        else { Wr.L.N = std::min<int64_t>((nv + 63) / 64 * 64, Wr.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
    }
    const int64_t N = Wr.L.N;
    for (int z = 0; z < Z; ++z) {   // the stream orders block z's top-K before the next block's logits
        const block_q8_1 * hq = (const block_q8_1 *) dfl_->hq8() + (size_t) z * T * (E / 32);
#ifdef G9_GFX900
        if (lm9_) lm9(m9_, Wr.d, N / 64, hq, E / QK8, dlog_.as<float>(), N, T, st_);
        else if (mv9_q8_on(Wr, T)) { const Mv9Job j{&Wr, dlog_.as<float>(), N, 0}; mv9(m9_, &j, 1, hq, E / QK8, nullptr, 0, nullptr, 0, T, st_); }
        else
#endif
        mv_q8(Wr, 0, hq, E / QK8, dlog_.as<float>(), N, T, st_);
        topk_enqueue(dlog_.as<float>() + N, N, P, K, dtk_ + (size_t) z * 1024, (int) N);
    }
    G9_CK(hipStreamSynchronize(st_));
    wait_check();
}
