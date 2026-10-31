// p100e-cut-fuse-test <model.gguf> [--devices 0]
// forward_subs with state snapshots at chunk boundaries (P100E_PF_CUT_FUSE's engine path) on a synthetic prompt whose
// chunks are 9..63 rows: run A with P100E_PF_GROUP_MIN=64 (one prefill forward per chunk, every snapshot a state_save
// after a forward), run B on a fresh sequence with P100E_PF_GROUP_MIN=9 (the chunks share forwards,
// the snapshots are taken inside forward_prefill between the mixer steps). PASS = the last-row logits, every snapshot
// and the final state are bit-identical between A and B. Needs P100E_PF_GEMM_ROWS (set here before the load).
#include "../src/tp_model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace p100e;

static void put(const char * kv) {
#ifdef _WIN32
    _putenv(kv);
#else
    putenv(const_cast<char *>(kv));
#endif
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: p100e-cut-fuse-test <model.gguf> [--devices 0]\n"); return 2; }
    std::vector<int> devices = {0};
    for (int i = 2; i < argc; ++i)
        if (!strcmp(argv[i], "--devices") && i + 1 < argc) { devices.clear(); for (const char * p = argv[++i]; *p;) { devices.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
    if (!getenv("P100E_PF_GEMM_ROWS")) put("P100E_PF_GEMM_ROWS=2048");
    if (!getenv("P100E_PF_GEMM_CAP")) put("P100E_PF_GEMM_CAP=2048");
    try {
        tp_model m(argv[1], devices, 2048, 512, false, fast::KV_Q8_0);
        const std::vector<int> subs = {20, 37, 12, 63, 9, 41};   // every chunk > 8 rows (no decode-path chunk)
        int T = 0;
        for (int c : subs) T += c;
        std::vector<int32_t> prompt(T);
        uint32_t s = 4242;
        for (auto & t : prompt) { s = s * 1664525u + 1013904223u; t = 1000 + (int32_t) ((s >> 8) % (uint32_t) (m.vocab() - 2000)); }
        const size_t sb = m.state_bytes();
        const int R = m.n_ranks();
        std::vector<int> pos;   // every inner boundary
        for (size_t j = 0, p = 0; j + 1 < subs.size(); ++j) { p += subs[j]; pos.push_back((int) p); }
        struct run { std::vector<float> L; std::vector<char *> bufs; char * fin = nullptr; int done = 0; };
        auto go = [&](const char * gmin) {
            run r;
            put(gmin);
            if (m.seq_active() >= 0) m.seq_free(m.seq_active());   // one slot: the load's default sequence goes first
            const int id = m.seq_create();
            m.seq_select(id);
            std::vector<tp_model::state_snap> sn;
            for (int p : pos) {
                char * b = nullptr;
                if (cudaMallocHost((void **) &b, (size_t) R * sb) != cudaSuccess) throw std::runtime_error("cudaMallocHost");
                memset(b, 0x5a, (size_t) R * sb);
                r.bufs.push_back(b);
                tp_model::state_snap q;
                q.pos = p;
                for (int k = 0; k < R; ++k) q.dst.push_back(b + (size_t) k * sb);
                sn.push_back(q);
            }
            r.L = m.forward_subs(prompt, subs, 1, nullptr, &sn);
            for (auto & q : sn) r.done += q.done;
            if (cudaMallocHost((void **) &r.fin, (size_t) R * sb) != cudaSuccess) throw std::runtime_error("cudaMallocHost");
            std::vector<char *> d;
            for (int k = 0; k < R; ++k) d.push_back(r.fin + (size_t) k * sb);
            m.state_save(id, d);
            return r;
        };
        run A = go("P100E_PF_GROUP_MIN=64");
        run B = go("P100E_PF_GROUP_MIN=9");
        int bad = 0;
        const bool lsame = A.L.size() == B.L.size() && !memcmp(A.L.data(), B.L.data(), A.L.size() * 4);
        printf("last-row logits: %s (%zu values)\n", lsame ? "identical" : "DIFFER", A.L.size());
        bad += !lsame;
        printf("snapshots taken: A %d, B %d of %zu\n", A.done, B.done, pos.size());
        bad += A.done != (int) pos.size() || B.done != (int) pos.size();
        for (size_t i = 0; i < pos.size(); ++i) {
            const bool same = !memcmp(A.bufs[i], B.bufs[i], (size_t) R * sb);
            printf("snapshot at %4d: %s (%zu bytes)\n", pos[i], same ? "identical" : "DIFFER", (size_t) R * sb);
            bad += !same;
        }
        const bool fs = !memcmp(A.fin, B.fin, (size_t) R * sb);
        printf("final state: %s\n", fs ? "identical" : "DIFFER");
        bad += !fs;
        printf("CUT FUSE TEST: %s\n", bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
