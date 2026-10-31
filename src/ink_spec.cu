// Speculative decoding driver for Inkling 2 Mini, see ink_spec.h.
#include "ink_spec.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace p100e {

#define SK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error( \
    std::string("ink_spec cuda: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace speck {

// snap[s][i] = cs[s][i], i < n (all visits' conv_state, one launch)
__global__ void snap_k(float * const * cs, float * snap, int n) {
    const int s = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) snap[(int64_t) s * n + i] = cs[s][i];
}

// conv_state after the first i rows of the verify: the last 3 of [snapshot (3, oldest first); input rows 0..i-1].
// Channel cg of a visit (K | V | attn_out | ffn_out, widths KD, KD, E, E): its input row t is in the window at
// win[s][part base + t * C + c].
__global__ void roll_k(float * const * cs, const float * snap, const float * win, int nch, int KD, int E, int i) {
    const int s = blockIdx.y, cg = blockIdx.x * blockDim.x + threadIdx.x;
    if (cg >= nch) return;
    int c, C; int64_t base;
    if (cg < KD) { c = cg; C = KD; base = 0; }
    else if (cg < 2 * KD) { c = cg - KD; C = KD; base = (int64_t) 8 * KD; }
    else if (cg < 2 * KD + E) { c = cg - 2 * KD; C = E; base = (int64_t) 16 * KD; }
    else { c = cg - 2 * KD - E; C = E; base = (int64_t) 16 * KD + (int64_t) 8 * E; }
    const float * sn = snap + (int64_t) s * nch * 3 + (int64_t) cg * 3;
    const float * w = win + (int64_t) s * 8 * nch + base + c;
    float * st = cs[s] + (int64_t) cg * 3;
    for (int j = 0; j < 3; j++) {
        const int m = i + j;   // index into [snap0, snap1, snap2, x0, x1, ...]
        st[j] = m < 3 ? sn[m] : w[(int64_t) (m - 3) * C];
    }
}

} // namespace speck

ink_spec::ink_spec(ink_model & m, ink_mtp & mtp, int k) : m_(m), mtp_(mtp), k_(k) {
    if (const char * e = getenv("INK_MTP_PMIN")) pmin = (float) atof(e);
    if (k == 0) { autok_ = true; k_ = k = std::min(4, std::min(m.max_t_, (int) ink_model::LOGITS_ROWS) - 1); }   // auto: k per step
    if (k < 1 || k > 7) throw std::runtime_error("ink_spec: k must be 0 (auto) or 1..7");
    if (m.max_t_ < k + 1) throw std::runtime_error("ink_spec: the model's max_t is below k + 1");
    if (k + 1 > ink_model::LOGITS_ROWS) throw std::runtime_error("ink_spec: k + 1 > LOGITS_ROWS");
    const auto & h = m.hp_;
    KD_ = h.n_head_kv * h.head_dim; E_ = h.n_embd; nch_ = 2 * KD_ + 2 * E_; nslot_ = (int) m.S_.size();
    SK(cudaSetDevice(0));
    SK(cudaMalloc(&snap_, (size_t) nslot_ * nch_ * 3 * 4));
    // the conv input window: the model's own (inkling2-mtp2: its fused T = 2..8 kernels write it, also inside the verify
    // graphs; the unfused launches report their inputs through conv_tap into the same layout)
    if (m.conv_win_) win_ = m.conv_win_;
    else { SK(cudaMalloc(&win_, (size_t) nslot_ * 8 * nch_ * 4)); own_win_ = true; }
    SK(cudaMalloc(&cs_, (size_t) nslot_ * sizeof(float *)));
    std::vector<float *> p(nslot_);
    for (int s = 0; s < nslot_; s++) p[s] = m.S_[s].conv_state;
    SK(cudaMemcpy(cs_, p.data(), p.size() * sizeof(float *), cudaMemcpyHostToDevice));
    logits_.resize(h.n_vocab_unpadded);
}

ink_spec::~ink_spec() {
    m_.conv_tap = nullptr;
    cudaSetDevice(0);
    cudaFree(snap_); if (own_win_) cudaFree(win_); cudaFree(cs_);
}

void ink_spec::start(int n, const std::vector<float> & logits) {
    pend_ = false;
    mtp_.rewind(n);
    if (mtp_.committed() != n) throw std::runtime_error("ink_spec: start: the MTP context does not reach the fed rows");
    fed_ = n;
    logits_ = logits;
}

void ink_spec::rollback(int i) {
    const unsigned nb = (unsigned) ((nch_ + 255) / 256);
    speck::roll_k<<<dim3(nb, (unsigned) nslot_), 256, 0, m_.s_>>>(cs_, snap_, win_, nch_, KD_, E_, i);
    SK(cudaGetLastError());
    SK(cudaStreamSynchronize(m_.s_));
}

void ink_spec::settle() {
    if (!pend_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int T = (int) batch_.size(), i = idx_;
    pend_ = false;
    SK(cudaSetDevice(0));
    mtp_.commit(p_, i, 0);   // the accepted rows' taps (causal: they do not depend on the rejected rows)
    if (i < T) rollback(i);
    st_.ms_roll += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// auto k (k = 0): per step the k (0 = plain decode) with the most expected tokens per ms, from running estimates of the
// acceptance at each draft depth (conditional on the depth before it) and of the verify (T = k + 1) and draft costs on
// this machine at this context. Every 8th plain step drafts one token so the acceptance estimate keeps tracking the
// text. Output is unaffected (any k gives the same tokens); only speed depends on it.
int ink_spec::pick_k() {
    if (cost_[1] <= 0) return 0;   // the first steps: measure T = 1
    int best = 0; double bv = 1.0 / cost_[1];
    double e = 1.0, pa = 1.0;
    for (int k = 1; k <= k_; k++) {
        pa *= acc_[k]; e += pa;
        if (cost_[k + 1] <= 0) {   // never measured: try it once
            if (k == 1 || best == k - 1) return k;
            break;
        }
        const double v = e / (cost_[k + 1] + dcost_[k]);
        if (v > bv) { bv = v; best = k; }
    }
    if (best == 0 && ++plain_ % 8 == 0) best = 1;
    return best;
}

void ink_spec::decode(int32_t tok) {
    if (autok_ && pend_ && idx_ < (int) batch_.size()) {   // acceptance estimate of depth idx_ (reached)
        double & a = acc_[idx_]; a = 0.9 * a + 0.1 * (batch_[idx_] == tok ? 1.0 : 0.0);
    }
    if (pend_ && idx_ < (int) batch_.size()) {
        st_.tried[idx_]++;
        if (batch_[idx_] == tok) {   // the verify already ran this row
            st_.hit[idx_]++; st_.accepted++;
            m_.logits_row(idx_, logits_.data());
            idx_++; fed_++;
            return;
        }
    }
    settle();
    if (fed_ >= m_.n_ctx_) throw std::runtime_error("ink_spec: context full");
    // drafts: k, cut so the batch fits the context, does not straddle the long-mode threshold, and the MTP can draft
    int kk = std::min(autok_ ? pick_k() : k_, m_.n_ctx_ - fed_ - 1);
    const int lc = m_.lc_thr_;
    if (fed_ < lc && fed_ + 1 + kk > lc) kk = lc - fed_ - 1;
    if (kk > 0 && !mtp_.can_draft(fed_, kk)) kk = 0;
    batch_.assign(1, tok);
    if (kk > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        ink_mtp_draft d = mtp_.draft(tok, fed_, kk);
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st_.ms_draft += dms;
        if (autok_) { double & c = dcost_[kk]; c = c > 0 ? 0.9 * c + 0.1 * dms : dms; }
        // confidence cut (pmin > 0, INK_MTP_PMIN): verify the drafts only up to the first one whose draft top-token
        // probability is below pmin (a cheaper verify for drafts that would likely be rejected)
        if (pmin > 0 && oracle.empty() && (int) d.ptop.size() >= kk)
            for (int j = 0; j < kk; j++) if (d.ptop[j] < pmin) { st_.cut++; kk = j; break; }
        for (int j = 0; j < kk; j++) {
            int32_t t = d.tokens[j];
            const size_t at = (size_t) fed_ + 1 + j;
            if (!oracle.empty() && at < oracle.size()) t = oracle[at];
            if (force_reject == j + 1) t = (t + 1) % m_.hp_.n_vocab_unpadded;
            batch_.push_back(t);
        }
    }
    const int T = (int) batch_.size();
    const auto t0 = std::chrono::steady_clock::now();
    SK(cudaSetDevice(0));
    if (T > 1) {
        const unsigned nb = (unsigned) ((nch_ * 3 + 255) / 256);
        speck::snap_k<<<dim3(nb, (unsigned) nslot_), 256, 0, m_.s_>>>(cs_, snap_, nch_ * 3);
        SK(cudaGetLastError());
        wT_ = 0;
        m_.conv_tap = [this](int slot, int part, const float * x, int C, int T) {
            const size_t off = part == 0 ? 0 : part == 1 ? (size_t) 8 * KD_ : part == 2 ? (size_t) 16 * KD_ : (size_t) 16 * KD_ + (size_t) 8 * E_;
            SK(cudaMemcpyAsync(win_ + (size_t) slot * 8 * nch_ + off, x, (size_t) T * C * 4, cudaMemcpyDeviceToDevice, m_.s_));
            wT_++;
        };
        m_.all_logits = true;
    }
    try {
        m_.forward(batch_, fed_, nullptr, false);
    } catch (...) {
        m_.conv_tap = nullptr; m_.all_logits = false;
        throw;
    }
    m_.conv_tap = nullptr;
    m_.all_logits = false;
    // (the fused verify path writes the window itself: every visit's four conv inputs, see ink_model::conv_win_)
    if (T > 1 && !m_.vt_cur_ && wT_ != 4 * nslot_) throw std::runtime_error("ink_spec: the verify forward did not report every conv input");
    if (T > 1) m_.logits_row(0, logits_.data());
    else logits_ = m_.logits();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st_.ms_fwd += ms;
    if (autok_ && nT_[T]++ > 0) { double & c = cost_[T]; c = c > 0 ? 0.9 * c + 0.1 * ms : ms; }   // (1st: graph capture)
    st_.steps++; st_.drafted += kk;
    pend_ = true; p_ = fed_; idx_ = 1; fed_++;
}

} // namespace p100e
