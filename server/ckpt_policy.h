// Prompt-cache checkpoint policy helpers (no CUDA, no engine state): which checkpoint buffer to recycle when the
// checkpoint / host budget is full (value-aware eviction), and the --p100e-ckpt-tail value rules.
// Header-only so tests/ckpt_policy_test.cpp runs without a GPU or a model.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace p100e {
namespace ckpol {

// One checkpoint of one cache entry, as the eviction sees it.
struct cand {
    int entry = -1;        // engine entry (sequence) id
    size_t idx = 0;        // index in that entry's checkpoint list (ascending position: idx 0 = the entry's lowest)
    uint64_t lru = 0;      // last-used tick (smaller = older)
    bool lowest = false;   // the entry's PROTECTED checkpoint (keep_index): the one at the end of its system prompt, which
                           //   every new chat sharing that prefix resumes from, when the entry holds it; else its
                           //   lowest-position one. (The name is from when the two were assumed to be the same.)
    bool dup = false;      // another entry holds a checkpoint at the same position over identical rows (same state)
};

// The row of the second message start in a prompt's row keys = the end of the system message (tools included), where
// P100E_SYS_CKPT plans a checkpoint; -1 when there is none. Image rows (img_bit set) are skipped and the last row is
// not looked at (a checkpoint is never planned at the prompt's end by this rule).
inline int sys_pos(const std::vector<uint64_t> & keys, const std::vector<int32_t> & split_tokens, uint64_t img_bit) {
    if (split_tokens.empty()) return -1;
    int seen = 0;
    for (int i = 0; i < (int) keys.size() - 1; ++i) {
        if (keys[(size_t) i] & img_bit) continue;
        const int32_t tk = (int32_t) keys[(size_t) i];
        bool is_split = false;
        for (int32_t s : split_tokens) is_split = is_split || s == tk;
        if (is_split && ++seen == 2) return i;
    }
    return -1;
}

// Which of an entry's checkpoints (ascending positions) the eviction protects: the one at sys (sys_pos) when the entry
// holds it, else index 0; -1 when the entry has none. keep_sys = false: always index 0 (the rule before sys-ckpt-keep,
// which protected a periodic checkpoint INSIDE the system prompt once that prompt grew past P100E_CKPT_EVERY rows and
// let the real resume point be recycled:, 'entry has NO checkpoints', a new chat re-read 17,950 shared rows).
inline int keep_index(const std::vector<int> & ck_pos, int sys, bool keep_sys) {
    if (ck_pos.empty()) return -1;
    if (keep_sys && sys > 0)
        for (size_t i = 0; i < ck_pos.size(); ++i) if (ck_pos[i] == sys) return (int) i;
    return 0;
}

// The checkpoint to recycle, as an index into v, or -1 when v is empty.
// keep_lowest = false: plain least-recently-used .
// keep_lowest = true, three classes, the first non-empty one is searched, least recently used within it:
//   0  any checkpoint that is not its entry's protected one (the every-8192 periodic ones, old tail ones)
//   1  a protected checkpoint another entry also holds over identical rows (a redundant copy of the same state)
//   2  a protected checkpoint nobody else holds (the only copy of a system-prompt resume point): last resort
// A protected checkpoint is therefore only given up when nothing else is left to give, so the budget can still always
// be freed (no checkpoint is refused that today's oldest-first rule would have served). "protected" = cand::lowest.
inline int pick_victim(const std::vector<cand> & v, bool keep_lowest) {
    int best = -1, best_cls = 3;
    for (size_t i = 0; i < v.size(); ++i) {
        const int cls = !keep_lowest || !v[i].lowest ? 0 : v[i].dup ? 1 : 2;
        if (best < 0 || cls < best_cls || (cls == best_cls && v[i].lru < v[(size_t) best].lru)) { best = (int) i; best_cls = cls; }
    }
    return best;
}

// pick_victim chose an idle entry's checkpoint of class 2 (protected, sole copy)? Then the caller first looks for an
// unprotected checkpoint of an OPEN entry (P100E_CKPT_OPEN_FIRST): a long running chat's old periodic / tail
// checkpoints are worth less than the only resume point of a system prompt.
inline bool is_sole_protected(const cand & c, bool keep_lowest) { return keep_lowest && c.lowest && !c.dup; }

// --p100e-ckpt-tail / P100E_CKPT_TAIL: a non-negative integer (the number of checkpoints at the last message starts).
// false (out untouched) for anything else.
inline bool parse_ckpt_tail(const char * s, int & out) {
    if (!s || !*s) return false;
    char * end = nullptr;
    const long v = strtol(s, &end, 10);
    if (*end || v < 0 || v > 64) return false;
    out = (int) v;
    return true;
}

// the effective tail count: the environment (set by the flag or by hand) wins over the parameter
inline int resolve_ckpt_tail(int param, const char * env) {
    int v;
    return parse_ckpt_tail(env, v) ? v : param;
}

} // namespace ckpol
} // namespace p100e
