// Which slot's prompt runs the next chunk (server_context.cpp update_slots). Pure function, no server types, so
// tests/prompt_pick_test.cpp checks it without a model.
//
// Rule:
//   - srf = false (P100E_PROMPT_ORDER=first): the lowest slot, the plain order.
//   - a SHORT prompt (rows left <= short_max) goes first, the shortest of them (a tool result or a short turn is never
//     queued behind another chat's long read; live log task 6037: 73 rows waited 41.9 s behind a 20.9K prompt).
//   - only long prompts left: they take turns, one chunk each, in slot order after the slot that ran the last chunk
//     (round robin, like TensorRT-LLM's EQUAL_PROGRESS chunk policy), so a long read does not wait for another long
//     read to finish (shortest-first alone let a 30K read run to its end while a 40K read waited ~1 min).
//   - a long read whose rest drops to <= short_max counts as short from then on and finishes first, so the other
//     read waits at most ~short_max / ubatch chunks for it (2048 / 512: 4 chunks, ~4.5 s on the P100s) instead of the
//     whole read.
//   - short_max <= 0: every prompt counts as short = shortest-remaining-first for all.
// Only the ORDER of chunks changes, never a chunk's content, so every request's tokens stay the same.
//
// Priority (request field `priority` / header X-Priority; LOWER number = more urgent, default
// 0): only the candidates holding the most urgent priority present are considered, then the rule above runs inside
// that tier. With equal priorities everywhere nothing changes. prefill_decode_share() picks the decode share that
// follows a chunk, from the priorities of the prefilling slot and of the generating slots.
//
// Reading-speed pacing (request field `read_tps`, idea from Andes, arXiv 2404.16283): a person
// watching a reply only needs it a bit faster than they read, so while a prompt reads and EVERY generating slot is
// paced, pace_share() lowers the decode share to what keeps each slot near its target rate and the freed time goes to
// the prompt chunks. It never raises the share above what the normal / priority rule gives.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace p100e {

struct prompt_cand {
    int id;        // slot id
    int rows_left; // prompt rows not fed yet
    int prio = 0;  // request priority, lower = more urgent
};

// index into c of the prompt to run, -1 when c is empty; last_id = slot id of the previous chunk (-1: none)
inline int prompt_pick_tier(const std::vector<prompt_cand> & c, int last_id, int short_max, bool srf) {
    if (c.empty()) return -1;
    if (!srf) {
        int b = 0;
        for (int i = 1; i < (int) c.size(); ++i) if (c[i].id < c[b].id) b = i;
        return b;
    }
    // shortest short prompt (all prompts are short when short_max <= 0)
    int s = -1;
    for (int i = 0; i < (int) c.size(); ++i) {
        const bool is_short = short_max <= 0 || c[i].rows_left <= short_max;
        if (!is_short) continue;
        if (s < 0 || c[i].rows_left < c[s].rows_left || (c[i].rows_left == c[s].rows_left && c[i].id < c[s].id)) s = i;
    }
    if (s >= 0) return s;
    // long prompts only: the next slot id after last_id, wrapping to the lowest id
    int next = -1, low = 0;
    for (int i = 0; i < (int) c.size(); ++i) {
        if (c[i].id < c[low].id) low = i;
        if (c[i].id > last_id && (next < 0 || c[i].id < c[next].id)) next = i;
    }
    return next >= 0 ? next : low;
}

// prompt_pick_tier() inside the most urgent priority present
inline int prompt_pick(const std::vector<prompt_cand> & c, int last_id, int short_max, bool srf) {
    if (c.empty()) return -1;
    int best = c[0].prio;
    bool same = true;
    for (const auto & x : c) {
        if (x.prio != best) same = false;
        if (x.prio < best) best = x.prio;
    }
    if (same) return prompt_pick_tier(c, last_id, short_max, srf);
    std::vector<prompt_cand> f;
    std::vector<int> idx;
    for (int i = 0; i < (int) c.size(); ++i) {
        if (c[i].prio == best) { f.push_back(c[i]); idx.push_back(i); }
    }
    return idx[prompt_pick_tier(f, last_id, short_max, srf)];
}

// Which deferred task (oldest first in the vectors) takes the slot that just freed up, -1 if none. The most urgent
// priority wins, the oldest within it. A task pinned to another slot (id_slot >= 0, != slot_id) is skipped unless
// every task is pinned elsewhere (then the most urgent of them, as the fork's queue pops its front).
inline int deferred_pick(const std::vector<int> & prios, const std::vector<int> & id_slots, int slot_id) {
    int best = -1, any = -1;
    for (int i = 0; i < (int) prios.size(); ++i) {
        if (any < 0 || prios[i] < prios[any]) any = i;
        if (id_slots[i] >= 0 && id_slots[i] != slot_id) continue;
        if (best < 0 || prios[i] < prios[best]) best = i;
    }
    return best >= 0 ? best : any;
}

// Decode share for the chunk of a slot with priority prefill_prio, given the priorities of the generating slots:
// all of them more urgent (lower number) -> hi (an interactive chat keeps its speed while a background prompt reads),
// all of them less urgent -> lo (the urgent prompt reads fast), otherwise (mixed, equal, or none) -> normal.
inline double prefill_decode_share(int prefill_prio, const std::vector<int> & gen_prios, double normal, double hi, double lo) {
    if (gen_prios.empty()) return normal;
    bool all_more = true, all_less = true;
    for (int g : gen_prios) {
        if (!(g < prefill_prio)) all_more = false;
        if (!(g > prefill_prio)) all_less = false;
    }
    return all_more ? hi : all_less ? lo : normal;
}

// One generating slot as pace_share() sees it. rates are tokens/s; <= 0 = unknown.
struct pace_slot {
    double target;       // read_tps * margin; <= 0 = this slot is not paced
    double decode_rate;  // recent rate counting decode-step time only (the speed when it has the GPU)
    double actual_rate;  // recent rate over wall time (chunks included)
};

// Decode share to use after a prompt chunk. normal = what the normal / priority rule gives (the ceiling), min_share =
// the floor. Back to normal when: no generating slot, any slot unpaced, any rate unknown, or any slot's actual rate
// is under its target (it fell behind: give it the time back at once). Otherwise the share that gives the slowest-
// served slot target * headroom (headroom > 1 so the measured rate stays above the fall-behind line), clamped to
// [min_share, normal].
inline double pace_share(double normal, double min_share, const std::vector<pace_slot> & g, double headroom = 1.15) {
    if (g.empty() || min_share >= normal) return normal;
    double need = 0.0;
    for (const auto & x : g) {
        if (!(x.target > 0.0) || !(x.decode_rate > 0.0) || !(x.actual_rate > 0.0)) return normal;
        if (x.actual_rate < x.target) return normal;
        const double n = x.target * headroom / x.decode_rate;
        if (n > need) need = n;
    }
    if (need >= normal) return normal;
    return need < min_share ? min_share : need;
}

// ---------------------------------------------------------------------------------------------------------------
// Two-chat responsiveness. Pure helpers used by server_context.cpp update_slots; only the
// ORDER and SIZE of engine calls change, never what a call computes.
//
//  1. adaptive chunk: while another slot generates / has a prompt waiting, a prompt call is `chunk_rows` rows (default
//     512 = one ubatch) instead of n_prompt_call (2048): the other chat's text freezes ~1.1 s per call instead of
//     ~4.5 s. Always a multiple of the ubatch, so the engine's 512-row attention sub-blocks fall on the same rows.
//  2. short-prompt bypass: a short waiting prompt (<= bypass_rows left) runs now instead of first paying the owed
//     decode time; the debt it creates is ADDED to dec_owed (the long read pays it later); at most bypass_max
//     consecutive bypass chunks, then the normal debt rule applies again until a normal chunk ran.
//  3. live tuning: P100E_TWOCHAT_FILE=path, re-read at most once a second (key=value lines).
struct twochat_tune {
    bool   adapt = true;          // 1: adaptive chunk
    int    chunk_rows = 512;      // rows per prompt call while another slot is busy
    double recent_s = 0.0;        // >0: also small chunks for this many seconds after two slots were last busy together
    bool   bypass = true;         // 2: short prompts skip the owed decode time
    int    bypass_rows = 2048;    // "short" for the bypass: rows left
    int    bypass_max = 4;        // consecutive bypass chunks allowed
    double share = -1;            // >= 0: decode share override (live file); < 0 = the startup value
    double share_hi = -1;         //   same for P100E_DECODE_SHARE_HI / _LO
    double share_lo = -1;
};

// "key=value" lines ('#' starts a comment); unknown keys and bad numbers are ignored. Returns the number of keys applied.
inline int twochat_parse(const std::string & text, twochat_tune & t) {
    int n = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        std::string line = text.substr(pos, e - pos);
        pos = e + 1;
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        const size_t q = line.find('=');
        if (q == std::string::npos) continue;
        auto trim = [](std::string s) {
            const char * ws = " \t\r";
            s.erase(0, s.find_first_not_of(ws) == std::string::npos ? s.size() : s.find_first_not_of(ws));
            const size_t l = s.find_last_not_of(ws);
            s.erase(l == std::string::npos ? 0 : l + 1);
            return s;
        };
        const std::string k = trim(line.substr(0, q)), v = trim(line.substr(q + 1));
        if (v.empty()) continue;
        char * end = nullptr;
        const double d = std::strtod(v.c_str(), &end);
        if (end == v.c_str()) continue;
        if      (k == "adapt")        t.adapt = d != 0;
        else if (k == "chunk_rows")   t.chunk_rows = (int) d;
        else if (k == "recent_s")     t.recent_s = d;
        else if (k == "bypass")       t.bypass = d != 0;
        else if (k == "bypass_rows")  t.bypass_rows = (int) d;
        else if (k == "bypass_max")   t.bypass_max = (int) d;
        else if (k == "decode_share") t.share = std::min(0.95, std::max(0.0, d));
        else if (k == "decode_share_hi") t.share_hi = std::min(0.95, std::max(0.0, d));
        else if (k == "decode_share_lo") t.share_lo = std::min(0.95, std::max(0.0, d));
        else continue;
        ++n;
    }
    return n;
}

// Rows of the next prompt call. full = n_prompt_call (or n_ubatch), ubatch = the engine's attention/ubatch grid.
// busy = another slot generates or has a prompt waiting. Result: a multiple of ubatch, in [ubatch, full] when busy.
inline int prompt_call_rows(int full, int ubatch, const twochat_tune & t, bool busy) {
    if (!t.adapt || !busy || ubatch <= 0 || t.chunk_rows <= 0 || t.chunk_rows >= full) return full;
    const int r = std::max(1, t.chunk_rows / ubatch) * ubatch;
    return std::min(r, full);
}

enum class chunk_go { no, normal, bypass };

// May the picked prompt run its chunk now? generating = some slot generates; since = decode steps since the last
// chunk; owed = decode seconds still owed; rows_left of the picked prompt; continuing = it is the slot that ran the
// previous chunk; bypass_run = consecutive bypass chunks so far.
// - nobody generating: run. Normal rule: since > 0 and owed <= 0.
// - bypass (needs since > 0 so a decode step always lies between two chunks): the prompt is short (<= bypass_rows) and
//   either a different slot than the last chunk's (it just arrived or got its turn) or already inside a bypass run,
//   and the run is under the cap. A long read's own short TAIL (continuing, bypass_run == 0) is not a bypass.
inline chunk_go prompt_run_now(bool generating, int since, double owed, int rows_left, bool continuing, int bypass_run,
                               const twochat_tune & t) {
    if (!generating || (since > 0 && owed <= 0.0)) return chunk_go::normal;
    if (t.bypass && since > 0 && rows_left <= t.bypass_rows && bypass_run < t.bypass_max &&
        (!continuing || bypass_run > 0)) {
        return chunk_go::bypass;
    }
    return chunk_go::no;
}

} // namespace p100e
