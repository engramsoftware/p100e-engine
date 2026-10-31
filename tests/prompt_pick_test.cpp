// tests for server/prompt_pick.h: short prompts first, long prompts take turns.
// Also simulates two long reads plus a late short one chunk by chunk and checks nobody waits for a whole read.
#include "prompt_pick.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using p100e::prompt_cand;
using p100e::prompt_pick;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    const int S = 2048;
    // empty
    CHECK(prompt_pick({}, -1, S, true) == -1);
    // one candidate
    CHECK(prompt_pick({{1, 90000}}, 1, S, true) == 0);
    // the plain order (srf off): lowest slot
    CHECK(prompt_pick({{1, 10}, {0, 90000}}, -1, S, false) == 1);
    // short beats long whatever the order
    CHECK(prompt_pick({{0, 90000}, {1, 73}}, 0, S, true) == 1);
    CHECK(prompt_pick({{0, 90000}, {1, 73}}, 1, S, true) == 1);
    // two short: the shorter; tie -> lower slot
    CHECK(prompt_pick({{0, 1500}, {1, 300}}, -1, S, true) == 1);
    CHECK(prompt_pick({{1, 300}, {0, 300}}, -1, S, true) == 1);
    // boundary: exactly short_max is short
    CHECK(prompt_pick({{0, 30000}, {1, 2048}}, 1, S, true) == 1);
    // two long: round robin after last
    CHECK(prompt_pick({{0, 30000}, {1, 40000}}, 0, S, true) == 1);
    CHECK(prompt_pick({{0, 30000}, {1, 40000}}, 1, S, true) == 0);   // wraps
    CHECK(prompt_pick({{0, 30000}, {1, 40000}}, -1, S, true) == 0);  // first chunk ever: lowest slot
    // short_max 0: old shortest-first for everyone
    CHECK(prompt_pick({{0, 30000}, {1, 40000}}, 0, 0, true) == 0);
    CHECK(prompt_pick({{0, 30000}, {1, 40000}}, 1, 0, true) == 0);

    // simulation: slot 0 reads 30K; slot 1's 40K read arrives at chunk 10; 512-row chunks
    {
        const int U = 512;
        int left[2] = {30000, 0};
        int last = -1, chunk = 0, max_gap1 = 0, gap1 = 0, started1 = -1;
        while (left[0] > 0 || left[1] > 0 || chunk <= 10) {
            if (chunk == 10) { left[1] = 40000; started1 = chunk; }
            std::vector<prompt_cand> c;
            for (int s = 0; s < 2; ++s) if (left[s] > 0) c.push_back({s, left[s]});
            const int i = prompt_pick(c, last, S, true);
            if (i < 0) { ++chunk; continue; }
            const int s = c[i].id;
            left[s] -= left[s] < U ? left[s] : U;
            last = s;
            if (started1 >= 0 && left[1] > 0 && s != 1) { if (++gap1 > max_gap1) max_gap1 = gap1; } else gap1 = 0;
            ++chunk;
        }
        // round robin while both are long (gap 1); once slot 0's tail is <= S rows it counts as short and finishes
        // first, so the longest wait is that tail: ceil(S / U) chunks (+1 for the turn in progress)
        CHECK(max_gap1 <= (S + U - 1) / U + 1);
        std::printf("sim: two long reads, slot 1 longest wait = %d chunk(s), total chunks %d\n", max_gap1, chunk);
    }
    // same simulation with the plain rule (short_max 0) shows the long wait srf avoids
    {
        const int U = 512;
        int left[2] = {30000, 40000};
        int last = -1, waited = 0;
        while (left[0] > 0) {
            std::vector<prompt_cand> c;
            for (int s = 0; s < 2; ++s) if (left[s] > 0) c.push_back({s, left[s]});
            const int s = c[prompt_pick(c, last, 0, true)].id;
            left[s] -= left[s] < U ? left[s] : U;
            last = s;
            if (s == 0) ++waited;
        }
        CHECK(waited >= 58);   // slot 1 sat through every one of slot 0's ~59 chunks
        std::printf("short_max 0: slot 1 waited %d chunks (~%.0f s at 1.1 s per 512-row chunk)\n", waited, waited * 1.1);
    }
    // priority (lower = more urgent): the most urgent tier alone is considered, then the usual rule inside it
    {
        using p100e::prefill_decode_share;
        using p100e::deferred_pick;
        // a long urgent prompt beats a short background one
        CHECK(prompt_pick({{0, 73, 5}, {1, 90000, 0}}, -1, S, true) == 1);
        CHECK(prompt_pick({{0, 73, 5}, {1, 90000, 0}}, -1, S, false) == 1);
        // a negative number is more urgent than 0
        CHECK(prompt_pick({{0, 100, 0}, {1, 90000, -1}}, 0, S, true) == 1);
        // inside the tier: short first (index 2 is the shorter of the two prio-0 prompts), background ignored
        CHECK(prompt_pick({{0, 10, 3}, {1, 1500, 0}, {2, 300, 0}}, -1, S, true) == 2);
        // inside the tier: long ones take turns, the background one never runs
        CHECK(prompt_pick({{0, 30000, 0}, {1, 80000, 7}, {2, 40000, 0}}, 0, S, true) == 2);
        CHECK(prompt_pick({{0, 30000, 0}, {1, 80000, 7}, {2, 40000, 0}}, 2, S, true) == 0);
        // the background prompt runs once the urgent one is gone
        CHECK(prompt_pick({{1, 80000, 7}}, 0, S, true) == 0);
        // equal priorities (even non-zero) behave the same
        CHECK(prompt_pick({{0, 90000, 4}, {1, 73, 4}}, 0, S, true) == 1);
        CHECK(prompt_pick({{0, 30000, 4}, {1, 40000, 4}}, 1, S, true) == 0);
        // simulation: a 60K background read and a late 30K urgent read; the urgent one is never skipped for the
        // background one while it has rows left
        {
            const int U = 512;
            int left[2] = {60000, 0}, prio[2] = {9, 0};
            int last = -1, chunk = 0, bg_during_urgent = 0;
            while (left[0] > 0 || left[1] > 0 || chunk <= 5) {
                if (chunk == 5) left[1] = 30000;
                std::vector<prompt_cand> c;
                for (int s = 0; s < 2; ++s) if (left[s] > 0) c.push_back({s, left[s], prio[s]});
                const int i = prompt_pick(c, last, S, true);
                if (i < 0) { ++chunk; continue; }
                const int s = c[i].id;
                if (s == 0 && left[1] > 0) ++bg_during_urgent;
                left[s] -= left[s] < U ? left[s] : U;
                last = s;
                ++chunk;
            }
            CHECK(bg_during_urgent == 0);
        }

        // decode share by priority
        const double N = 0.5, HI = 0.8, LO = 0.2;
        CHECK(prefill_decode_share(5, {}, N, HI, LO) == N);            // nobody generating
        CHECK(prefill_decode_share(5, {0}, N, HI, LO) == HI);          // the decoder is more urgent than the prefill
        CHECK(prefill_decode_share(5, {0, -2}, N, HI, LO) == HI);
        CHECK(prefill_decode_share(0, {5}, N, HI, LO) == LO);          // the decoder is background
        CHECK(prefill_decode_share(0, {5, 9}, N, HI, LO) == LO);
        CHECK(prefill_decode_share(0, {0}, N, HI, LO) == N);           // equal: the normal share
        CHECK(prefill_decode_share(3, {0, 9}, N, HI, LO) == N);        // mixed
        CHECK(prefill_decode_share(3, {0, 3}, N, HI, LO) == N);        // one equal: not "every" more urgent
        CHECK(prefill_decode_share(0, {0, 0}, N, HI, LO) == N);

        // reading-speed pacing: p100e::pace_share(normal, min, slots {target, decode_rate, actual_rate})
        {
            const double NR = 0.5, MN = 0.15;
            CHECK(p100e::pace_share(NR, MN, {}) == NR);                                         // nobody generating
            CHECK(p100e::pace_share(NR, MN, {{0, 57, 57}}) == NR);                              // one unpaced slot
            CHECK(p100e::pace_share(NR, MN, {{22.5, 57, 30}, {0, 57, 57}}) == NR);             // one unpaced among paced
            const double s1 = p100e::pace_share(NR, MN, {{22.5, 57, 30}});                      // 22.5 * 1.15 / 57 = 0.454
            CHECK(s1 > 0.44 && s1 < 0.47);
            CHECK(p100e::pace_share(0.9, MN, {{22.5, 57, 30}}) == s1);
            CHECK(p100e::pace_share(NR, MN, {{22.5, 480, 30}}) == MN);                          // 0.054 -> floor
            CHECK(p100e::pace_share(NR, MN, {{22.5, 57, 20}}) == NR);                           // fell behind: normal at once
            CHECK(p100e::pace_share(NR, MN, {{22.5, 0, 30}}) == NR);                            // decode rate unknown
            CHECK(p100e::pace_share(NR, MN, {{22.5, 57, 0}}) == NR);                            // actual rate unknown
            CHECK(p100e::pace_share(0.3, MN, {{22.5, 20, 30}}) == 0.3);                         // needs more than normal: never raised
            const double s2 = p100e::pace_share(0.95, MN, {{22.5, 57, 30}, {45, 57, 60}});    // the slower-served slot sets it
            CHECK(s2 > 0.90 && s2 < 0.92);
            CHECK(p100e::pace_share(0.8, MN, {{22.5, 57, 30}, {45, 57, 60}}) == 0.8);           // needs 0.908 > 0.8: normal
            CHECK(p100e::pace_share(0.1, MN, {{22.5, 57, 30}}) == 0.1);                         // normal under the floor: normal
            CHECK(p100e::pace_share(NR, MN, {{22.5, 57, 30}, {22.5, 57, 22}}) == NR);          // second one behind
        }

        // queue: the most urgent waiting task takes the freed slot, the oldest within a priority
        CHECK(deferred_pick({}, {}, 0) == -1);
        CHECK(deferred_pick({0, 0, 0}, {-1, -1, -1}, 0) == 0);          // equal: oldest
        CHECK(deferred_pick({5, 0, 0}, {-1, -1, -1}, 0) == 1);          // urgent jumps ahead of an older background task
        CHECK(deferred_pick({5, 5, -1, 0}, {-1, -1, -1, -1}, 1) == 2);
        CHECK(deferred_pick({0, 0}, {1, -1}, 0) == 1);                  // pinned to another slot: skipped
        CHECK(deferred_pick({0, 0}, {1, 1}, 0) == 0);                   // all pinned elsewhere: the front
        CHECK(deferred_pick({0, 5}, {0, -1}, 0) == 0);
    }
    // twochat rule 1: adaptive chunk size
    {
        using p100e::twochat_tune;
        using p100e::prompt_call_rows;
        twochat_tune t;
        CHECK(prompt_call_rows(2048, 512, t, false) == 2048);           // alone: the full call
        CHECK(prompt_call_rows(2048, 512, t, true) == 512);             // another slot busy: one ubatch
        t.chunk_rows = 700;
        CHECK(prompt_call_rows(2048, 512, t, true) == 512);             // rounds DOWN to the ubatch grid
        t.chunk_rows = 1100;
        CHECK(prompt_call_rows(2048, 512, t, true) == 1024);
        t.chunk_rows = 100;
        CHECK(prompt_call_rows(2048, 512, t, true) == 512);             // never below one ubatch
        t.chunk_rows = 4096;
        CHECK(prompt_call_rows(2048, 512, t, true) == 2048);            // never above the full call
        t.chunk_rows = 512; t.adapt = false;
        CHECK(prompt_call_rows(2048, 512, t, true) == 2048);            // switch off = today's behaviour
        t.adapt = true;
        CHECK(prompt_call_rows(512, 512, t, true) == 512);              // no PF_GEMM_ROWS: nothing to shrink
        // simulation: every call a multiple of the ubatch except the last, so the 512-row attention blocks of a
        // 10000-row prompt start at the same rows as with 2048-row calls
        {
            twochat_tune u;
            std::vector<int> starts_a, starts_b;
            for (int pass = 0; pass < 2; ++pass) {
                int done = 0, call = 0;
                while (done < 10000) {
                    const int cr = prompt_call_rows(2048, 512, u, pass == 1 && (call % 3 != 0));   // busy on and off
                    const int n = std::min(cr, 10000 - done);
                    CHECK(n == 10000 - done || n % 512 == 0);
                    for (int o = 0; o < n; o += 512) (pass ? starts_b : starts_a).push_back(done + o);
                    done += n; ++call;
                }
            }
            CHECK(starts_a == starts_b);
        }
    }
    // twochat rule 2: a short waiting prompt skips the owed decode time, capped
    {
        using p100e::twochat_tune;
        using p100e::prompt_run_now;
        using p100e::chunk_go;
        twochat_tune t;   // bypass_rows 2048, bypass_max 4
        // nobody generating: run
        CHECK(prompt_run_now(false, 0, 5.0, 90000, false, 0, t) == chunk_go::normal);
        // generating, debt paid, a decode step ran: normal
        CHECK(prompt_run_now(true, 3, -0.1, 90000, false, 0, t) == chunk_go::normal);
        // generating, debt owed, long prompt: waits
        CHECK(prompt_run_now(true, 3, 4.0, 90000, false, 0, t) == chunk_go::no);
        // generating, debt owed, SHORT prompt of another slot: bypass
        CHECK(prompt_run_now(true, 3, 4.0, 300, false, 0, t) == chunk_go::bypass);
        // a long read's own short tail is not a bypass
        CHECK(prompt_run_now(true, 3, 4.0, 300, true, 0, t) == chunk_go::no);
        // but a prompt already inside a bypass run continues
        CHECK(prompt_run_now(true, 3, 4.0, 300, true, 2, t) == chunk_go::bypass);
        // cap: after bypass_max chunks in a row the debt rule applies again
        CHECK(prompt_run_now(true, 3, 4.0, 300, true, 4, t) == chunk_go::no);
        CHECK(prompt_run_now(true, 3, 4.0, 300, false, 4, t) == chunk_go::no);
        // always a decode step between two chunks
        CHECK(prompt_run_now(true, 0, 4.0, 300, false, 0, t) == chunk_go::no);
        // boundary: exactly bypass_rows is short, one more is not
        CHECK(prompt_run_now(true, 1, 4.0, 2048, false, 0, t) == chunk_go::bypass);
        CHECK(prompt_run_now(true, 1, 4.0, 2049, false, 0, t) == chunk_go::no);
        // switch off = today's rule
        t.bypass = false;
        CHECK(prompt_run_now(true, 3, 4.0, 300, false, 0, t) == chunk_go::no);
        // simulation: writer decodes at 60 t/s; a 600-row tool round (2 chunks of 512 -> 1.1 s each) arrives while a
        // 1.1 s chunk of a long read just ran with share 0.5 (debt 1.1 s). Bypass: it starts at once, the debt grows.
        {
            twochat_tune u;
            double owed = 1.1;
            int run = 0, last = 0, since = 1, chunks = 0;
            int left = 600;
            double waited = 0.0;
            while (left > 0) {
                const chunk_go g = prompt_run_now(true, since, owed, left, last == 1, run, u);
                if (g == chunk_go::no) { owed -= 0.1; waited += 0.1; since++; continue; }   // a 0.1 s decode step
                left -= std::min(left, 512);
                last = 1; ++chunks; since = 0;
                if (g == chunk_go::bypass) { owed += 1.1; ++run; } else { owed = 1.1; run = 0; }
                owed -= 0.1; since++;   // the decode step that follows every chunk
            }
            CHECK(waited == 0.0 && chunks == 2);
            std::printf("sim: 600-row tool round with 1.1 s owed: waited %.1f s (short_max 0: ~1.1 s + the running chunk)\n", waited);
        }
    }
    // twochat rule 3: live tuning file
    {
        using p100e::twochat_tune;
        twochat_tune t;
        const int n = p100e::twochat_parse(std::string("# try 0.7") + "\r" + "\n" + "decode_share = 0.7" + "\n" + "chunk_rows=1024" + "\n" + "bypass=0 # off" + "\n" + "bogus=3" + "\n" + "bypass_max=x" + "\n" + "decode_share_hi=2" + "\n", t);
        CHECK(n == 4);
        CHECK(t.share == 0.7 && t.chunk_rows == 1024 && !t.bypass && t.share_hi == 0.95);
        CHECK(t.share_lo < 0 && t.bypass_max == 4);                     // untouched keys keep their value
        twochat_tune u;
        CHECK(p100e::twochat_parse("", u) == 0 && u.share < 0 && u.adapt);
    }
    std::printf(fails ? "prompt_pick_test: %d FAILED\n" : "prompt_pick_test: all passed\n", fails);
    return fails ? 1 : 0;
}
