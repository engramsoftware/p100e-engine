// Prompt-lookup drafts for the Flash-Next engine (server/engine_fn.cpp; P100E_FN_LOOKUP=1 or
// --p100e-fn-lookup-max N). Host only, no VRAM.
//
// When the text being written repeats text already in the context (a file rewritten with one change, a CSV transformed
// row by row, a quote), the tokens that followed the earlier copy are a draft that can be much longer than the MTP
// chain. The trunk verifies every draft in one batch, so greedy output is unchanged; only speed changes.
//
// Index: every position p of the sequence (prompt + generated) is filed under the hash of its last NG tokens (a chain
// of earlier positions with the same key). A query ends at the token the next step starts with: the latest
// CAND candidates with the same key are compared backwards (cap MATCH_CAP) and the longest match wins; the proposal is
// the tokens after it. Truncating the sequence (rollback, cache resume, reset) unwinds the chain in LIFO order.
//
// Choice (per step): lookup with L drafts vs the MTP chain of k drafts, by expected tokens per second:
//   lookup  (1 + E(L)) / (t_d0 + t_v(L + 1)),   E(L) = p + p^2 + .. + p^L
//   MTP     (1 + a_m)  / (t_d0 + (k - 1) t_d + t_v(k + 1))
// p = per-draft acceptance learned online per bucket (match length class x whether the proposal's first token equals
// the MTP head's first draft), a_m = the MTP chain's mean accepted drafts, t_v(T) = measured verify time of T rows,
// t_d0 / t_d = the measured first (catch-up) and chained draft-block runs. Unmeasured T: the nearest measured one plus
// 10 % per extra row (optimistic, so a new length gets tried and measured).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace p100e {

class fn_lookup {
public:
    static constexpr int NG = 3;          // key length (tokens)
    static constexpr int CAND = 16;       // candidates compared per query
    static constexpr int MATCH_CAP = 64;  // backward match cap
    static constexpr int MAX_T = 16;      // verify rows tracked
    static constexpr int NB = 6;          // buckets: match class (< 8, 8..23, >= 24) x first token == MTP draft

    struct stats { int64_t steps_lk = 0, steps_mtp = 0, prop = 0, acc_lk = 0, drafted_mtp = 0, acc_mtp = 0, cand = 0; };

    // `seq` = the engine's fed tokens; `valid` = how many of them are unchanged since the last call (truncations seen)
    void sync(const std::vector<int32_t> & seq, size_t valid) {
        size_t keep = std::min(valid, h_.size());
        while (h_.size() > keep) unindex_last_();
        while (h_.size() < seq.size()) index_(seq[h_.size()]);
    }

    // proposal after `seq` (synced) + next: up to max_n tokens; m = match length (0: none)
    int propose(int32_t next, int max_n, std::vector<int32_t> & out, int & m) {
        out.clear(); m = 0;
        const int N = (int) h_.size();   // position of `next`
        if (N < NG || max_n <= 0 || next < 0) return 0;
        auto at = [&](int i) { return i == N ? next : h_[(size_t) i]; };
        uint64_t k = 0;
        for (int j = NG - 1; j >= 0; --j) { const int32_t t = at(N - j); if (t < 0) return 0; k = mix_(k, t); }
        auto it = head_.find(k);
        if (it == head_.end()) return 0;
        int best = -1, bm = 0;
        int n = 0;
        for (int c = it->second; c >= 0 && n < CAND; c = prev_[(size_t) c], ++n) {
            if (c >= N) continue;
            int mm = 0;
            while (mm < MATCH_CAP && c - mm >= 0 && at(c - mm) == at(N - mm) && at(c - mm) >= 0) ++mm;
            if (mm >= NG && mm > bm) { bm = mm; best = c; }
        }
        if (best < 0) return 0;
        for (int i = best + 1; i <= N && (int) out.size() < max_n; ++i) {
            const int32_t t = at(i);
            if (t < 0) break;
            out.push_back(t);
        }
        m = bm;
        st_.cand++;
        return (int) out.size();
    }

    // ---- choice ----
    static int bucket(int m, bool agree) { return (m < 8 ? 0 : m < 24 ? 1 : 2) * 2 + (agree ? 1 : 0); }
    // per-draft acceptance of bucket b: learned, with a prior worth one step that trusts long matches and proposals that
    // start with the MTP head's own first draft (a flat 1/2 prior never let lookup win against an MTP chain that keeps
    // 1.7-1.95 of 2 drafts, so it was never tried and never learned)
    double p_acc(int b) const {
        static const double prior[NB] = {0.30, 0.70, 0.60, 0.90, 0.80, 0.95};
        const double a0 = prior[b] / (1.0 - prior[b]);   // pseudo-counts: one rejection and a0 accepted drafts
        return (acc_[b] + a0) / (acc_[b] + a0 + rej_[b] + 1.0);
    }
    double t_verify(int T) const {
        T = std::max(1, std::min(T, MAX_T - 1));
        if (tv_n_[T] > 0) return tv_[T];
        for (int d = 1; d < MAX_T; ++d) {   // nearest measured, +10 % per extra row (optimistic: gets tried)
            if (T - d >= 1 && tv_n_[T - d] > 0) return tv_[T - d] * (1.0 + 0.10 * d);
            if (T + d < MAX_T && tv_n_[T + d] > 0) return tv_[T + d] / (1.0 + 0.10 * d);
        }
        return 0.05;
    }
    // best lookup length for bucket b (0: lookup loses to the MTP chain of k drafts, or no proposal)
    int choose(int b, int n_prop, int k_mtp) const {
        const double td0 = td0_n_ ? td0_ : 0.003, td = td_n_ ? td_ : td0;
        const double am = mtp_n_ ? mtp_acc_ : 0.5 * k_mtp;
        const double v_m = (1.0 + (k_mtp > 0 ? am : 0.0)) / (td0 + std::max(0, k_mtp - 1) * td + t_verify(k_mtp + 1));
        const double p = p_acc(b);
        double best = v_m, e = 0.0, pp = 1.0;
        int bl = 0;
        for (int L = 1; L <= n_prop; ++L) {
            pp *= p; e += pp;
            const double v = (1.0 + e) / (td0 + t_verify(L + 1));
            if (v > best) { best = v; bl = L; }
        }
        return bl;
    }

    // ---- learning ----
    void note_verify(int T, double s) {
        if (T < 1 || T >= MAX_T) return;
        tv_[T] = tv_n_[T] ? 0.9 * tv_[T] + 0.1 * s : s; tv_n_[T]++;
    }
    void note_d0(double s) { td0_ = td0_n_ ? 0.9 * td0_ + 0.1 * s : s; td0_n_++; }
    void note_d(double s) { td_ = td_n_ ? 0.9 * td_ + 0.1 * s : s; td_n_++; }
    // a verified step: `drafts` drafts of the given source, `acc` of them kept
    void note_step(bool lookup, int b, int drafts, int acc) {
        if (drafts <= 0) return;
        if (lookup) {
            st_.steps_lk++; st_.prop += drafts; st_.acc_lk += acc;
            acc_[b] = 0.98 * acc_[b] + acc; rej_[b] = 0.98 * rej_[b] + (acc < drafts ? 1.0 : 0.0);
        } else {
            st_.steps_mtp++; st_.drafted_mtp += drafts; st_.acc_mtp += acc;
            mtp_acc_ = mtp_n_ ? 0.95 * mtp_acc_ + 0.05 * acc : acc; mtp_n_++;
        }
    }
    const stats & st() const { return st_; }
    void print(FILE * f, const char * tag) const {
        fprintf(f, "fn lookup %s: %lld lookup steps (%lld drafts, %lld kept = %.2f per step), %lld MTP steps (%lld drafts, %lld kept = %.2f per step), %lld proposals\n",
                tag, (long long) st_.steps_lk, (long long) st_.prop, (long long) st_.acc_lk, st_.steps_lk ? (double) st_.acc_lk / st_.steps_lk : 0.0,
                (long long) st_.steps_mtp, (long long) st_.drafted_mtp, (long long) st_.acc_mtp, st_.steps_mtp ? (double) st_.acc_mtp / st_.steps_mtp : 0.0,
                (long long) st_.cand);
        fprintf(f, "fn lookup %s: verify ms by rows:", tag);
        for (int T = 1; T < MAX_T; ++T) if (tv_n_[T]) fprintf(f, " T%d=%.1f(%lld)", T, tv_[T] * 1e3, (long long) tv_n_[T]);
        fprintf(f, "; draft run ms first %.2f chained %.2f; p by bucket:", td0_ * 1e3, td_ * 1e3);
        for (int b = 0; b < NB; ++b) fprintf(f, " %.2f", p_acc(b));
        fprintf(f, "\n");
    }
    void reset_stats() { st_ = stats{}; }

private:
    static uint64_t mix_(uint64_t k, int32_t t) { return (k ^ (uint64_t) (uint32_t) t) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull; }
    uint64_t key_end_(int p) const {   // key of h_[p-NG+1 .. p]; ~0 when a token is not text
        uint64_t k = 0;
        for (int j = NG - 1; j >= 0; --j) { const int32_t t = h_[(size_t) (p - j)]; if (t < 0) return ~0ull; k = mix_(k, t); }
        return k;
    }
    void index_(int32_t t) {
        h_.push_back(t);
        const int p = (int) h_.size() - 1;
        int pv = -1;
        if (p >= NG - 1) {
            const uint64_t k = key_end_(p);
            if (k != ~0ull) { auto it = head_.find(k); if (it != head_.end()) pv = it->second; head_[k] = p; }
        }
        prev_.push_back(pv);
    }
    void unindex_last_() {
        const int p = (int) h_.size() - 1;
        if (p >= NG - 1) {
            const uint64_t k = key_end_(p);
            if (k != ~0ull) { if (prev_[(size_t) p] >= 0) head_[k] = prev_[(size_t) p]; else head_.erase(k); }
        }
        h_.pop_back(); prev_.pop_back();
    }

    std::vector<int32_t> h_;
    std::vector<int> prev_;
    std::unordered_map<uint64_t, int> head_;
    double acc_[NB] = {}, rej_[NB] = {};
    double mtp_acc_ = 0; int64_t mtp_n_ = 0;
    double tv_[MAX_T] = {}; int64_t tv_n_[MAX_T] = {};
    double td0_ = 0, td_ = 0; int64_t td0_n_ = 0, td_n_ = 0;
    stats st_;
};

} // namespace p100e
