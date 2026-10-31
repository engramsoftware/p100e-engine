// p100e-disk-tier-test: the disk tier of engine_tp's prompt cache (server/disk_tier.h) on the CPU, no GPU:
//   header round trip and every refusal (fingerprint, numerics, sizes, checksum, torn file), the reuse point of a disk
//   entry (same rule as RAM entries), the LRU size cap, the background writer (byte-exact files, release callback,
//   wait / poll, a failed write leaves no file), the directory scan (valid files listed with the mtime order, refused
//   files reported, stale .tmp files deleted) and a whole entry file read back at its payload offsets.
//
//   p100e-disk-tier-test [scratch dir]   (default: ./disk_tier_test.d, removed at the end)
#include "disk_tier.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace p100e;
namespace fs = std::filesystem;

static int fails = 0, checks = 0;
#define EXPECT(c) do { ++checks; if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static dtier::ident make_ident() {
    dtier::ident id;
    id.numerics = 0x1234567890abcdefull;
    id.fp = {16056477664ull, 851, 5120, 64, 248320, 8, 8, 2, 1 << 20, 75 << 20, 17, 1, 11, 22, 33};
    id.n_embd = 64;      // small sizes: the payload layout is what matters
    id.ck_bytes = 1000;
    return id;
}

static std::vector<char> rnd_bytes(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<char> v(n);
    for (auto & c : v) c = (char) (g() & 0xff);
    return v;
}

static std::vector<char> slurp(const std::string & p) {
    std::vector<char> v;
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return v;
    char b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + n);
    fclose(f);
    return v;
}

static void spit(const std::string & p, const std::vector<char> & v) {
    FILE * f = fopen(p.c_str(), "wb");
    if (!f) return;
    if (!v.empty()) fwrite(v.data(), 1, v.size(), f);
    fclose(f);
}

// a whole entry file: header + carry + fake sequence blob + checkpoints
struct fake_entry {
    std::vector<uint64_t> keys;
    std::vector<dtier::ck_rec> cks;
    std::vector<char> hdr, carry, seq;
    std::vector<std::vector<char>> ck;
};
static fake_entry make_entry(const dtier::ident & id, int n_keys, std::vector<int> ck_pos, uint32_t seed) {
    fake_entry e;
    for (int i = 0; i < n_keys; ++i) e.keys.push_back((uint64_t) (uint32_t) (1000 + (i * 7919 + (int) seed) % 50000));
    for (int p : ck_pos) e.cks.push_back({p, p % 2});
    e.carry = rnd_bytes((size_t) id.n_embd * 4, seed + 1);
    e.seq = rnd_bytes(5000 + (size_t) n_keys * 3, seed + 2);
    for (size_t i = 0; i < ck_pos.size(); ++i) e.ck.push_back(rnd_bytes(id.ck_bytes, seed + 10 + (uint32_t) i));
    e.hdr = dtier::encode_header(id, e.keys, e.cks, true, true, e.seq.size(), 777777);
    return e;
}
static std::vector<dtier::seg> segs_of(const fake_entry & e) {
    std::vector<dtier::seg> s = {{e.hdr.data(), e.hdr.size()}, {e.carry.data(), e.carry.size()}, {e.seq.data(), e.seq.size()}};
    for (const auto & c : e.ck) s.push_back({c.data(), c.size()});
    return s;
}

static void test_header(const std::string & dir) {
    const dtier::ident id = make_ident();
    const fake_entry e = make_entry(id, 300, {12, 200, 299}, 5);
    const std::string p = dir + "/h" + dtier::EXT;
    std::string why;
    EXPECT(dtier::write_file(p, segs_of(e), why));
    const uint64_t sz = (uint64_t) fs::file_size(p);
    {
        FILE * f = fopen(p.c_str(), "rb");
        dtier::rec r;
        EXPECT(dtier::read_header(f, id, sz, r, why));
        fclose(f);
        EXPECT(r.keys == e.keys);
        EXPECT(r.cks.size() == 3 && r.cks[0].pos == 12 && r.cks[1].pos == 200 && r.cks[2].pos == 299);
        EXPECT(r.cks[0].carry == 0 && r.cks[1].carry == 0 && r.cks[2].carry == 1);
        EXPECT(r.draft_ok && r.has_carry);
        EXPECT(r.seq_bytes == e.seq.size() && r.host_need == 777777);
        EXPECT(r.hdr_bytes == e.hdr.size());
        EXPECT(r.bytes == sz);
        // payload offsets: carry, sequence blob, each checkpoint read back byte-exact
        const std::vector<char> all = slurp(p);
        EXPECT(std::equal(e.carry.begin(), e.carry.end(), all.begin() + (long) r.carry_off()));
        EXPECT(std::equal(e.seq.begin(), e.seq.end(), all.begin() + (long) r.seq_off(id.n_embd)));
        for (int i = 0; i < 3; ++i)
            EXPECT(std::equal(e.ck[i].begin(), e.ck[i].end(), all.begin() + (long) r.ck_off(id.n_embd, i, id.ck_bytes)));
        EXPECT(r.ck_off(id.n_embd, 3, id.ck_bytes) == sz);
    }
    auto refused = [&](const dtier::ident & want, uint64_t fsz, const char * expect_why) {
        FILE * f = fopen(p.c_str(), "rb");
        dtier::rec r;
        std::string w;
        const bool ok = dtier::read_header(f, want, fsz, r, w);
        fclose(f);
        if (ok || w.find(expect_why) == std::string::npos) printf("  (refusal: ok=%d why='%s', expected '%s')\n", ok, w.c_str(), expect_why);
        return !ok && w.find(expect_why) != std::string::npos;
    };
    { dtier::ident w = id; w.fp[0]++; EXPECT(refused(w, sz, "fingerprint")); }
    { dtier::ident w = id; w.fp.pop_back(); EXPECT(refused(w, sz, "fingerprint")); }
    { dtier::ident w = id; w.numerics ^= 1; EXPECT(refused(w, sz, "numerics")); }
    { dtier::ident w = id; w.ck_bytes++; EXPECT(refused(w, sz, "checkpoint size")); }
    { dtier::ident w = id; w.n_embd++; EXPECT(refused(w, sz, "embedding")); }
    EXPECT(refused(id, sz - 1, "torn"));
    EXPECT(refused(id, sz + 1, "torn"));
    // a flipped key byte: checksum
    {
        std::vector<char> all = slurp(p);
        all[e.hdr.size() - 20] ^= 0x40;   // inside the checkpoint list / keys, before the checksum
        const std::string q = dir + "/flip" + dtier::EXT;
        spit(q, all);
        FILE * f = fopen(q.c_str(), "rb");
        dtier::rec r;
        std::string w;
        EXPECT(!dtier::read_header(f, id, all.size(), r, w));
        fclose(f);
        EXPECT(w.find("checksum") != std::string::npos || w.find("checkpoint") != std::string::npos);
        fs::remove(q);
    }
    // not a disk-tier file, an empty file, a sequence file (seq_write magic)
    {
        const std::string q = dir + "/junk" + dtier::EXT;
        spit(q, {'P', '1', '0', '0', 'E', 'S', 'Q', '2', 0, 0, 0, 0});
        FILE * f = fopen(q.c_str(), "rb");
        dtier::rec r;
        std::string w;
        EXPECT(!dtier::read_header(f, id, 0, r, w) && w == "not a disk-tier file");
        fclose(f);
        spit(q, {});
        f = fopen(q.c_str(), "rb");
        EXPECT(!dtier::read_header(f, id, 0, r, w));
        fclose(f);
        fs::remove(q);
    }
    // a bad checkpoint list is refused at encode-read time (positions must ascend and lie inside the keys)
    {
        std::vector<dtier::ck_rec> bad = {{50, 0}, {40, 0}};
        const std::vector<char> h = dtier::encode_header(id, e.keys, bad, false, false, 10, 10);
        std::vector<char> all = h;
        all.resize(h.size() + 10);
        const std::string q = dir + "/badck" + dtier::EXT;
        spit(q, all);
        FILE * f = fopen(q.c_str(), "rb");
        dtier::rec r;
        std::string w;
        EXPECT(!dtier::read_header(f, id, all.size(), r, w) && w == "bad checkpoint list");
        fclose(f);
        fs::remove(q);
    }
    fs::remove(p);
}

// the RAM entries' rule (engine_tp::open_cached_), restated, against reuse_point on random cases
static dtier::hit ref_point(const std::vector<uint64_t> & ek, const std::vector<int> & cps, const std::vector<uint64_t> & keys) {
    dtier::hit h;
    const int len = (int) ek.size(), P = (int) keys.size();
    int l = 0;
    const int lim = std::min(len, P);
    while (l < lim && ek[l] == keys[l]) ++l;
    int c = 0, ck = -1;
    if (l == len && len <= P - 1) c = len;
    for (int i = (int) cps.size() - 1; i >= 0; --i)
        if (cps[i] <= std::min(l, P - 1) && cps[i] > c) { c = cps[i]; ck = i; break; }
    h.c = c; h.ck = ck; h.l = l;
    return h;
}

static void test_reuse_point() {
    std::vector<uint64_t> ek;
    for (int i = 0; i < 100; ++i) ek.push_back(i + 1);
    const std::vector<dtier::ck_rec> cks = {{10, 0}, {50, 1}, {90, 0}};
    auto prompt = [&](int share, int total) {
        std::vector<uint64_t> k(ek.begin(), ek.begin() + std::min(share, 100));
        while ((int) k.size() < total) k.push_back(100000 + k.size());
        return k;
    };
    // the conversation goes on: the entry's end
    { auto h = dtier::reuse_point(ek, cks, prompt(100, 140)); EXPECT(h.c == 100 && h.ck == -1 && h.l == 100); }
    // the same prompt exactly (P == len): at most P - 1, so the last checkpoint below it
    { auto h = dtier::reuse_point(ek, cks, prompt(100, 100)); EXPECT(h.c == 90 && h.ck == 2); }
    // diverges at 60: the checkpoint at 50
    { auto h = dtier::reuse_point(ek, cks, prompt(60, 200)); EXPECT(h.c == 50 && h.ck == 1 && h.l == 60); }
    // diverges at 50 exactly: the checkpoint at 50 is still usable (pos <= l)
    { auto h = dtier::reuse_point(ek, cks, prompt(50, 200)); EXPECT(h.c == 50 && h.ck == 1); }
    // diverges before the first checkpoint: nothing
    { auto h = dtier::reuse_point(ek, cks, prompt(9, 200)); EXPECT(h.c == 0 && h.ck == -1 && h.l == 9); }
    // a short prompt inside the entry: the checkpoint at 10 when P - 1 >= 10
    { auto h = dtier::reuse_point(ek, cks, prompt(11, 11)); EXPECT(h.c == 10 && h.ck == 0); }
    { auto h = dtier::reuse_point(ek, cks, prompt(10, 10)); EXPECT(h.c == 0); }
    // no checkpoints: only the end
    { auto h = dtier::reuse_point(ek, {}, prompt(60, 200)); EXPECT(h.c == 0); }
    // image keys never equal text keys: a different image row stops the prefix
    {
        std::vector<uint64_t> e2 = ek, k2 = prompt(100, 120);
        e2[30] = (1ull << 63) | 1234;
        k2[30] = (1ull << 63) | 1235;
        auto h = dtier::reuse_point(e2, cks, k2);
        EXPECT(h.l == 30 && h.c == 10);
    }
    // random cases vs the restated rule
    std::mt19937 g(7);
    int n = 0;
    for (int t = 0; t < 20000; ++t) {
        const int len = 1 + (int) (g() % 60);
        std::vector<uint64_t> e(len);
        for (auto & x : e) x = g() % 4;
        std::vector<int> cp;
        std::vector<dtier::ck_rec> cr;
        for (int p = 1; p <= len; ++p) if (g() % 5 == 0) { cp.push_back(p); cr.push_back({p, 0}); }
        const int P = 1 + (int) (g() % 80);
        std::vector<uint64_t> k(P);
        for (int i = 0; i < P; ++i) k[i] = i < len && g() % 8 ? e[i] : g() % 4;
        const dtier::hit a = dtier::reuse_point(e, cr, k), b = ref_point(e, cp, k);
        if (a.c != b.c || a.ck != b.ck || a.l != b.l) ++n;
        if (a.c >= P) ++n;   // reuse is always < the prompt length (the caller feeds at least one row)
    }
    EXPECT(n == 0);
}

static void test_cap() {
    std::vector<dtier::rec> v(5);
    for (int i = 0; i < 5; ++i) { v[i].bytes = 100; v[i].used = 10 + (uint64_t) i; }
    v[0].used = 50;   // the most recently used
    v[1].job = 9;     // being written: never deleted
    // 500 bytes, cap 500: nothing
    EXPECT(dtier::over_cap(v, 500, 0).empty());
    // cap 500 + a new 150-byte file: delete the two oldest that are not pending (v[2] used 12, v[3] used 13)
    {
        auto d = dtier::over_cap(v, 500, 150);
        EXPECT(d.size() == 2 && d[0] == 2 && d[1] == 3);
    }
    // cap 0: everything but the pending one
    {
        auto d = dtier::over_cap(v, 0, 0);
        EXPECT(d.size() == 4);
        for (size_t i : d) EXPECT(i != 1);
        EXPECT(d.back() == 0);   // the most recently used goes last
    }
    // empty list
    EXPECT(dtier::over_cap({}, 0, 1000).empty());
}

static void test_writer(const std::string & dir) {
    const dtier::ident id = make_ident();
    dtier::writer w;
    std::atomic<int> released{0};
    std::vector<fake_entry> es;
    for (int i = 0; i < 4; ++i) es.push_back(make_entry(id, 100 + 50 * i, {5, 60}, 100 + (uint32_t) i));
    std::vector<uint64_t> ids;
    // big enough that the queue holds several jobs at once
    std::vector<char> big = rnd_bytes(24u << 20, 99);
    for (int i = 0; i < 5; ++i) {   // job 1: a 24 MiB file that is not an entry (the queue holds the later jobs)
        dtier::writer::job j;
        j.path = i == 1 ? dir + "/big.bin" : dir + "/w" + std::to_string(i < 1 ? 0 : i - 1) + dtier::EXT;
        if (i == 1) j.segs = {{big.data(), big.size()}};
        else j.segs = segs_of(es[i < 1 ? 0 : i - 1]);
        j.release = [&released] { released++; };
        j.give_back = {nullptr, (char *) &released};
        j.bytes = 1;
        ids.push_back(w.submit(std::move(j)));
    }
    // waiting for job 2 returns at least jobs 0..2 finished
    std::vector<dtier::writer::done> d = w.wait(ids[2]);
    bool saw2 = false;
    for (auto & x : d) saw2 = saw2 || x.id == ids[2];
    EXPECT(saw2);
    auto rest = w.wait(0);
    d.insert(d.end(), rest.begin(), rest.end());
    EXPECT(d.size() == 5);
    EXPECT(released == 5);
    EXPECT(w.pending() == 0);
    for (auto & x : d) { EXPECT(x.ok); EXPECT(x.give_back.size() == 2 && x.give_back[1] == (char *) &released); }
    EXPECT(slurp(dir + "/big.bin") == big);
    fs::remove(dir + "/big.bin");
    for (int i = 0; i < 4; ++i) {
        std::vector<char> want;
        for (const auto & s : segs_of(es[i])) want.insert(want.end(), s.p, s.p + s.n);
        EXPECT(slurp(dir + "/w" + std::to_string(i) + dtier::EXT) == want);
        EXPECT(!fs::exists(dir + "/w" + std::to_string(i) + dtier::EXT + ".tmp"));
    }
    // a write that cannot succeed (no such directory): not ok, released anyway, nothing left behind
    {
        dtier::writer::job j;
        j.path = dir + "/no/such/dir/x" + dtier::EXT;
        j.segs = segs_of(es[0]);
        j.release = [&released] { released++; };
        const uint64_t jid = w.submit(std::move(j));
        auto r = w.wait(jid);
        EXPECT(r.size() == 1 && !r[0].ok && !r[0].why.empty());
        EXPECT(released == 6);
    }
    // poll after everything was returned: empty
    EXPECT(w.poll().empty());
    // stop with jobs queued: they are still written (every handed-over buffer released)
    {
        dtier::writer w2;
        for (int i = 0; i < 3; ++i) {
            dtier::writer::job j;
            j.path = dir + "/s" + std::to_string(i) + dtier::EXT;
            j.segs = {{big.data(), big.size()}};
            j.release = [&released] { released++; };
            w2.submit(std::move(j));
        }
        w2.stop();
        EXPECT(released == 9);
        auto p = w2.poll();
        EXPECT(p.size() == 3);
        for (int i = 0; i < 3; ++i) EXPECT(fs::file_size(dir + "/s" + std::to_string(i) + dtier::EXT) == big.size());
        for (int i = 0; i < 3; ++i) fs::remove(dir + "/s" + std::to_string(i) + dtier::EXT);
    }
}

static void test_scan(const std::string & dir) {
    const dtier::ident id = make_ident();
    // w0..w3 from test_writer are valid entries; add: a stale tmp, a file of another model, a torn file, a non-tier file
    spit(dir + "/pc-x" + dtier::EXT + ".tmp", {'a', 'b'});
    {
        dtier::ident other = id;
        other.fp[12] ^= 0xff;
        const fake_entry e = make_entry(other, 40, {}, 3);
        std::string why;
        EXPECT(dtier::write_file(dir + "/other" + dtier::EXT, segs_of(e), why));
    }
    {
        const fake_entry e = make_entry(id, 40, {7}, 4);
        std::vector<char> all;
        for (const auto & s : segs_of(e)) all.insert(all.end(), s.p, s.p + s.n);
        all.resize(all.size() - 3);
        spit(dir + "/torn" + dtier::EXT, all);
    }
    spit(dir + "/notes.txt", {'x'});
    // mtime order: w2 oldest, then w0, w3, w1 newest
    const auto now = fs::file_time_type::clock::now();
    const char * order[4] = {"w2", "w0", "w3", "w1"};
    for (int i = 0; i < 4; ++i) fs::last_write_time(dir + "/" + order[i] + dtier::EXT, now - std::chrono::hours(4 - i));
    std::vector<dtier::rec> ok;
    std::vector<std::pair<std::string, std::string>> bad;
    dtier::scan_dir(dir, id, ok, bad);
    EXPECT(ok.size() == 4);
    EXPECT(bad.size() == 2);
    if (ok.size() != 4 || bad.size() != 2) {
        for (auto & r : ok) printf("  ok  %s\n", r.path.c_str());
        for (auto & b : bad) printf("  bad %s: %s\n", b.first.c_str(), b.second.c_str());
    }
    EXPECT(!fs::exists(dir + "/pc-x" + dtier::EXT + ".tmp"));
    EXPECT(fs::exists(dir + "/other" + dtier::EXT));   // refused files stay
    bool other_fp = false, torn = false;
    for (auto & b : bad) {
        other_fp = other_fp || (b.first.find("other") != std::string::npos && b.second.find("fingerprint") != std::string::npos);
        torn = torn || (b.first.find("torn") != std::string::npos && b.second.find("torn") != std::string::npos);
    }
    EXPECT(other_fp && torn);
    // LRU by mtime: the cap deletes w2 first, then w0; mtimes map to the system clock (close to now_us)
    std::sort(ok.begin(), ok.end(), [](const dtier::rec & a, const dtier::rec & b) { return a.used < b.used; });
    EXPECT(ok.size() == 4 && fs::path(ok[0].path).stem() == "w2" && fs::path(ok[3].path).stem() == "w1");
    if (!ok.empty()) {
        const double age_h = ((double) dtier::now_us() - (double) ok[3].used) / 3.6e9;
        EXPECT(age_h > 0.9 && age_h < 1.1);   // w1 is one hour old
    }
    uint64_t tot = 0;
    for (auto & r : ok) tot += r.bytes;
    auto del = dtier::over_cap(ok, tot - ok[0].bytes, 0);
    EXPECT(del.size() == 1 && del[0] == 0);
    // touch makes a file the most recent
    dtier::touch(ok[0].path);
    std::vector<dtier::rec> ok2;
    bad.clear();
    dtier::scan_dir(dir, id, ok2, bad);
    std::sort(ok2.begin(), ok2.end(), [](const dtier::rec & a, const dtier::rec & b) { return a.used < b.used; });
    EXPECT(ok2.size() == 4 && fs::path(ok2[3].path).stem() == "w2");
    // a missing directory: nothing, no crash
    std::vector<dtier::rec> none;
    dtier::scan_dir(dir + "/missing", id, none, bad);
    EXPECT(none.empty());
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "disk_tier_test.d";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    test_header(dir);
    test_reuse_point();
    test_cap();
    test_writer(dir);
    test_scan(dir);
    fs::remove_all(dir, ec);
    printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
