// p100e-ckpt-policy-test: the prompt cache's checkpoint policy helpers (server/ckpt_policy.h), no GPU, no
// model. Prints PASS / FAIL lines; exit code 0 when all pass.
//   1. eviction order: plain LRU drops the oldest checkpoint (an entry's lowest = the end of the system prompt);
//      value-aware eviction keeps every entry's lowest checkpoint until nothing else is left, and gives up a redundant
//      lowest copy before a sole one.
//   2. --p100e-ckpt-tail / P100E_CKPT_TAIL parsing: 4 by default, 0..64 accepted, junk refused, the env wins.
#include "ckpt_policy.h"

#include <cstdio>

using namespace p100e::ckpol;

static int fails = 0;
static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++fails;
}

static cand mk(int entry, size_t idx, uint64_t lru, bool dup = false) {
    cand c;
    c.entry = entry; c.idx = idx; c.lru = lru; c.lowest = idx == 0; c.dup = dup;
    return c;
}

int main() {
    // entry 1: sys ckpt (lru 1, the oldest of all), periodic (lru 5), tail (lru 9); entry 2: sys ckpt (lru 2), tail (lru 8)
    std::vector<cand> v{mk(1, 0, 1), mk(1, 1, 5), mk(1, 2, 9), mk(2, 0, 2), mk(2, 1, 8)};
    int k = pick_victim(v, false);
    check(k == 0 && v[k].entry == 1 && v[k].idx == 0, "plain LRU evicts the oldest checkpoint (entry 1's lowest)");
    k = pick_victim(v, true);
    check(k == 1 && v[k].entry == 1 && v[k].idx == 1, "keep-lowest evicts the oldest NON-lowest checkpoint (entry 1 idx 1)");
    // only lowest checkpoints left: a redundant copy (dup) goes before a sole one even if it is newer
    std::vector<cand> w{mk(1, 0, 1, false), mk(2, 0, 7, true), mk(3, 0, 3, true)};
    k = pick_victim(w, true);
    check(k == 2 && w[k].entry == 3, "only lowest ones left: the oldest redundant copy goes first");
    w[1].dup = w[2].dup = false;
    k = pick_victim(w, true);
    check(k == 0, "only sole lowest ones left: still evicts (oldest first), the budget can always be freed");
    check(pick_victim({}, true) == -1 && pick_victim({}, false) == -1, "no candidates -> -1");

    // sys-ckpt-keep: the protected checkpoint is the one at the system prompt's end, not the lowest position.
    // sys_pos: the row of the second message start (split token 7); image rows and the last row are not looked at.
    const uint64_t IMG = 1ull << 63;
    const std::vector<int32_t> split{7};
    check(sys_pos({7, 1, 2, 3, 7, 4, 5}, split, IMG) == 4, "sys_pos: the second message start");
    check(sys_pos({7, 1, 2, 3, 4}, split, IMG) == -1, "sys_pos: one message only -> -1");
    check(sys_pos({7, 1, 2, 3, 7}, split, IMG) == -1, "sys_pos: a second start on the last row is not used (as plan_ckpts)");
    check(sys_pos({7, IMG | 7, 2, 7, 9}, split, IMG) == 3, "sys_pos: an image row whose low bits equal the split token is skipped");
    check(sys_pos({7, 1, 7, 2}, {}, IMG) == -1 && sys_pos({}, split, IMG) == -1, "sys_pos: no split tokens / empty -> -1");
    check(sys_pos({5, 1, 7, 2, 5, 3}, {5, 7}, IMG) == 2, "sys_pos: any of several split tokens counts");
    // keep_index: a real case, checkpoints at 8192 (periodic, inside the system prompt), 16384, 17937 (the
    // system prompt's end), 19775 (tail)
    const std::vector<int> pos{8192, 16384, 17937, 19775};
    check(keep_index(pos, 17937, true) == 2, "keep_index: the checkpoint at the system prompt's end, not the lowest");
    check(keep_index(pos, 17937, false) == 0, "keep_index: keep_sys off -> the lowest");
    check(keep_index(pos, 12000, true) == 0, "keep_index: no checkpoint at the system prompt's end -> the lowest");
    check(keep_index(pos, -1, true) == 0 && keep_index({}, 17937, true) == -1, "keep_index: no system end -> lowest; no checkpoints -> -1");
    // the eviction order of that entry (idle, lru = age order 16384 < 17937 < ... < 8192 as in a real log) with the
    // protected flag on index 2: everything else goes before 17937, the plain rule dropped it second
    auto live = [&](bool keep_sys) {
        std::vector<cand> c;
        const uint64_t lru[4] = {9, 1, 2, 5};
        const int keep = keep_index(pos, 17937, keep_sys);
        for (size_t i = 0; i < 4; ++i) { cand x; x.entry = 0; x.idx = i; x.lru = lru[i]; x.lowest = (int) i == keep; c.push_back(x); }
        std::vector<int> order;
        while (!c.empty()) { const int j = pick_victim(c, true); order.push_back(pos[c[(size_t) j].idx]); c.erase(c.begin() + j); }
        return order;
    };
    check(live(true) == std::vector<int>({16384, 19775, 8192, 17937}), "real case: 17937 (system prompt end) is the last one evicted");
    check(live(false) == std::vector<int>({16384, 17937, 19775, 8192}), "real case, keep_sys off: 17937 goes second, 8192 is kept");
    // is_sole_protected: only a protected checkpoint no other entry holds sends the caller to the open entries first
    check(is_sole_protected(mk(1, 0, 1, false), true) && !is_sole_protected(mk(1, 0, 1, true), true) &&
          !is_sole_protected(mk(1, 1, 1, false), true) && !is_sole_protected(mk(1, 0, 1, false), false),
          "is_sole_protected: protected + not a duplicate + keep-lowest on");

    int t = -1;
    check(parse_ckpt_tail("2", t) && t == 2, "parse_ckpt_tail 2");
    check(parse_ckpt_tail("0", t) && t == 0, "parse_ckpt_tail 0");
    t = 7;
    check(!parse_ckpt_tail("-1", t) && !parse_ckpt_tail("x", t) && !parse_ckpt_tail("3x", t) && !parse_ckpt_tail("", t) &&
          !parse_ckpt_tail(nullptr, t) && !parse_ckpt_tail("65", t) && t == 7, "parse_ckpt_tail refuses junk and leaves the value alone");
    check(resolve_ckpt_tail(4, nullptr) == 4 && resolve_ckpt_tail(4, "") == 4 && resolve_ckpt_tail(4, "2") == 2 &&
          resolve_ckpt_tail(4, "junk") == 4 && resolve_ckpt_tail(3, "0") == 0, "resolve_ckpt_tail: default 4, env wins");
    printf("CKPT POLICY TEST: %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}
