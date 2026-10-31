// disk_tier.h: the disk tier of engine_tp's prompt cache, the parts that need no GPU
// (file header, directory scan, reuse point of a disk entry, LRU size cap, the background writer). engine_tp.cpp uses
// it; tests/disk_tier_test.cpp checks it on the CPU.
//
// An idle cache entry that would be DROPPED because the pinned host budget is full is written here instead (spill), its
// row keys stay in RAM so seq_open_cached can match it, and a hit reads it back (disk -> pinned host RAM -> GPU through
// the existing offload path). Files survive a restart: the constructor lists the directory (headers only) and refuses
// files of another model / KV layout (fingerprint) or other numerics (numerics hash).
//
// File (one entry): header | payload.
//   header: "P100EDT1" | u32 version (1) | u32 flags (1 draft_ok, 2 has_carry) | u64 numerics hash | u32 n_fp |
//           u64 fp[n_fp] | u32 n_embd | u64 ck_bytes | i32 n_keys | i32 n_ck | u64 seq_bytes | u64 host_need |
//           u64 keys[n_keys] | per checkpoint: i32 pos, i32 carry | u64 FNV-1a of every header byte before it
//   payload: carry f32[n_embd] (has_carry) | tp_model sequence file (seq_write format, seq_bytes; its own fingerprint
//            check in seq_read) | n_ck x ck_bytes (each [state GPU 0][state GPU 1][carry], engine_tp's checkpoint buffer)
// The file size must be exactly header + payload (a torn file never has its final name: tmp + fsync + rename).
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifndef _WIN32
#include <unistd.h>
#else
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min / max macros break std::min / std::max below (and in the including test)
#endif
#include <windows.h>
#endif

namespace p100e {
namespace dtier {

static constexpr char MAGIC[8] = {'P', '1', '0', '0', 'E', 'D', 'T', '1'};
static constexpr uint32_t VERSION = 1;
static constexpr const char * EXT = ".p100edt";

inline uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static constexpr uint64_t FNV0 = 14695981039346656037ull;

inline uint64_t now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

// what a file must match to be usable by this process
struct ident {
    uint64_t numerics = 0;
    std::vector<uint64_t> fp;
    uint32_t n_embd = 0;
    uint64_t ck_bytes = 0;
};

struct ck_rec { int32_t pos = 0; int32_t carry = 0; };

// one entry on disk (or being written)
struct rec {
    std::string path;
    std::vector<uint64_t> keys;   // row keys, size = the sequence's positions
    std::vector<ck_rec> cks;      // checkpoints in the file, ascending pos
    bool draft_ok = false, has_carry = false;
    uint64_t seq_bytes = 0, host_need = 0;
    uint64_t hdr_bytes = 0, bytes = 0;   // header size, whole file size
    uint64_t used = 0;            // last use (us since the epoch; from the mtime at a scan)
    uint64_t job = 0;             // != 0: the writer has not finished it yet
    uint64_t carry_off() const { return hdr_bytes; }
    uint64_t seq_off(uint32_t n_embd) const { return hdr_bytes + (has_carry ? (uint64_t) n_embd * 4 : 0); }
    uint64_t ck_off(uint32_t n_embd, int i, uint64_t ck_bytes) const {
        return seq_off(n_embd) + seq_bytes + (uint64_t) i * ck_bytes;
    }
};

inline uint64_t payload_bytes(const ident & id, bool has_carry, uint64_t seq_bytes, size_t n_ck) {
    return (has_carry ? (uint64_t) id.n_embd * 4 : 0) + seq_bytes + (uint64_t) n_ck * id.ck_bytes;
}

inline std::vector<char> encode_header(const ident & id, const std::vector<uint64_t> & keys, const std::vector<ck_rec> & cks,
                                       bool draft_ok, bool has_carry, uint64_t seq_bytes, uint64_t host_need) {
    std::vector<char> h;
    auto put = [&](const void * p, size_t n) { h.insert(h.end(), (const char *) p, (const char *) p + n); };
    const uint32_t ver = VERSION, flags = (draft_ok ? 1u : 0u) | (has_carry ? 2u : 0u), nfp = (uint32_t) id.fp.size();
    const int32_t nk = (int32_t) keys.size(), nc = (int32_t) cks.size();
    put(MAGIC, 8);
    put(&ver, 4);
    put(&flags, 4);
    put(&id.numerics, 8);
    put(&nfp, 4);
    put(id.fp.data(), id.fp.size() * 8);
    put(&id.n_embd, 4);
    put(&id.ck_bytes, 8);
    put(&nk, 4);
    put(&nc, 4);
    put(&seq_bytes, 8);
    put(&host_need, 8);
    put(keys.data(), keys.size() * 8);
    for (const ck_rec & c : cks) { put(&c.pos, 4); put(&c.carry, 4); }
    const uint64_t hh = fnv(FNV0, h.data(), h.size());
    put(&hh, 8);
    return h;
}

// reads and checks a header; false + why when the file is not usable here (another model / layout / numerics, torn,
// not a disk-tier file). file_bytes: the file's size (0: not checked)
inline bool read_header(FILE * f, const ident & want, uint64_t file_bytes, rec & r, std::string & why) {
    uint64_t h = FNV0, at = 0;
    auto rd = [&](void * p, size_t n) {
        if (n && fread(p, 1, n, f) != n) return false;
        h = fnv(h, p, n);
        at += n;
        return true;
    };
    char mg[8];
    uint32_t ver = 0, flags = 0, nfp = 0, n_embd = 0;
    uint64_t numerics = 0, ck_bytes = 0, seq_bytes = 0, host_need = 0;
    int32_t nk = 0, nc = 0;
    if (!rd(mg, 8) || memcmp(mg, MAGIC, 8)) { why = "not a disk-tier file"; return false; }
    if (!rd(&ver, 4) || ver != VERSION) { why = "unsupported version"; return false; }
    if (!rd(&flags, 4) || (flags & ~3u)) { why = "bad flags"; return false; }
    if (!rd(&numerics, 8) || !rd(&nfp, 4) || nfp > 64) { why = "short header"; return false; }
    std::vector<uint64_t> fp(nfp);
    if (!rd(fp.data(), fp.size() * 8)) { why = "short header"; return false; }
    if (!rd(&n_embd, 4) || !rd(&ck_bytes, 8) || !rd(&nk, 4) || !rd(&nc, 4) || !rd(&seq_bytes, 8) || !rd(&host_need, 8)) {
        why = "short header";
        return false;
    }
    if (fp != want.fp) { why = "another model / KV layout (fingerprint)"; return false; }
    if (numerics != want.numerics) { why = "other numerics (build, GPU or P100E_* switches)"; return false; }
    if (n_embd != want.n_embd || ck_bytes != want.ck_bytes) { why = "other embedding / checkpoint size"; return false; }
    if (nk < 1 || nk > (1 << 24) || nc < 0 || nc > 4096 || seq_bytes == 0) { why = "bad counts"; return false; }
    r.keys.resize((size_t) nk);
    if (!rd(r.keys.data(), r.keys.size() * 8)) { why = "short header"; return false; }
    r.cks.resize((size_t) nc);
    int prev = 0;
    for (ck_rec & c : r.cks) {
        if (!rd(&c.pos, 4) || !rd(&c.carry, 4)) { why = "short header"; return false; }
        if (c.pos <= prev || c.pos > nk || (c.carry & ~1)) { why = "bad checkpoint list"; return false; }
        prev = c.pos;
    }
    const uint64_t want_h = h;
    uint64_t got_h = 0;
    if (fread(&got_h, 1, 8, f) != 8 || got_h != want_h) { why = "header checksum"; return false; }
    at += 8;
    r.draft_ok = (flags & 1) != 0;
    r.has_carry = (flags & 2) != 0;
    r.seq_bytes = seq_bytes;
    r.host_need = host_need;
    r.hdr_bytes = at;
    r.bytes = at + payload_bytes(want, r.has_carry, seq_bytes, r.cks.size());
    if (file_bytes && file_bytes != r.bytes) { why = "file size does not match its header (torn?)"; return false; }
    return true;
}

// the reuse point of an entry for a prompt, as engine_tp's RAM entries: the longest common prefix l; the entry's end
// when the prompt continues it (l == len, len <= P - 1), else the largest checkpoint <= min(l, P - 1)
struct hit { int c = 0, ck = -1, l = 0; };
inline hit reuse_point(const std::vector<uint64_t> & ekeys, const std::vector<ck_rec> & cks,
                       const std::vector<uint64_t> & keys) {
    hit h;
    const int len = (int) ekeys.size(), P = (int) keys.size();
    const int lim = std::min(len, P);
    while (h.l < lim && ekeys[h.l] == keys[h.l]) ++h.l;
    if (h.l == len && len <= P - 1) h.c = len;
    for (int i = (int) cks.size() - 1; i >= 0; --i)
        if (cks[i].pos <= std::min(h.l, P - 1) && cks[i].pos > h.c) { h.c = cks[i].pos; h.ck = i; break; }
    return h;
}

// LRU size cap: indices of the files to delete (oldest first, never one being written) so that the rest plus `extra`
// bytes fit in cap
inline std::vector<size_t> over_cap(const std::vector<rec> & v, uint64_t cap, uint64_t extra) {
    uint64_t tot = extra;
    for (const rec & r : v) tot += r.bytes;
    std::vector<size_t> idx;
    for (size_t i = 0; i < v.size(); ++i) if (!v[i].job) idx.push_back(i);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a].used < v[b].used; });
    std::vector<size_t> out;
    for (size_t i : idx) {
        if (tot <= cap) break;
        tot -= v[i].bytes;
        out.push_back(i);
    }
    return out;
}

// lists dir: every usable file -> ok (used = its mtime), every other *.p100edt -> bad (path + why); stale *.tmp files
// of an interrupted write are deleted
inline void scan_dir(const std::string & dir, const ident & want, std::vector<rec> & ok,
                     std::vector<std::pair<std::string, std::string>> & bad) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        const std::string name = p.filename().string();
        std::error_code e2;
        if (!it->is_regular_file(e2)) continue;
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0 && name.find(EXT) != std::string::npos) {
            fs::remove(p, e2);
            continue;
        }
        if (p.extension().string() != EXT) continue;
        const uint64_t sz = (uint64_t) fs::file_size(p, e2);
        if (e2) continue;
        FILE * f = fopen(p.string().c_str(), "rb");
        if (!f) { bad.push_back({p.string(), "cannot open"}); continue; }
        rec r;
        std::string why;
        const bool good = read_header(f, want, sz, r, why);
        fclose(f);
        if (!good) { bad.push_back({p.string(), why}); continue; }
        r.path = p.string();
        const auto mt = fs::last_write_time(p, e2);
        if (!e2) {   // file clock -> system clock (C++17 has no clock_cast), the epoch now_us() uses
            const auto st = mt - fs::file_time_type::clock::now() + std::chrono::system_clock::now();
            const long long us = (long long) std::chrono::duration_cast<std::chrono::microseconds>(st.time_since_epoch()).count();
            r.used = us > 0 ? (uint64_t) us : 0;
        }
        ok.push_back(std::move(r));
    }
}

inline void touch(const std::string & path) {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

// writes `segs` to path + ".tmp", flushes it to the device, renames it to path. false + why on any failure (the tmp
// file is removed)
struct seg { const char * p = nullptr; size_t n = 0; };
inline bool write_file(const std::string & path, const std::vector<seg> & segs, std::string & why) {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) { why = "cannot create " + tmp; return false; }
    bool ok = true;
    for (const seg & s : segs) {
        size_t off = 0;
        while (ok && off < s.n) {   // 64 MiB at a time: a short write shows up early
            const size_t n = std::min(s.n - off, (size_t) 64 << 20);
            if (fwrite(s.p + off, 1, n, f) != n) { ok = false; why = "write failed (disk full?)"; }
            off += n;
        }
        if (!ok) break;
    }
    if (ok && fflush(f) != 0) { ok = false; why = "flush failed"; }
#ifdef _WIN32
    if (ok && _commit(_fileno(f)) != 0) { ok = false; why = "commit failed"; }
#else
    if (ok && fsync(fileno(f)) != 0) { ok = false; why = "fsync failed"; }
#endif
    if (fclose(f) != 0 && ok) { ok = false; why = "close failed"; }
    if (ok) {
#ifdef _WIN32
        if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) { ok = false; why = "rename failed"; }
#else
        if (rename(tmp.c_str(), path.c_str()) != 0) { ok = false; why = "rename failed"; }
#endif
    }
    if (!ok) remove(tmp.c_str());
    return ok;
}

// one background thread that writes spilled entries, so a spill does not stall the engine thread. A job owns its
// header bytes (own) and points at buffers the engine hands over (segs), which stay valid until the job is returned by
// poll() / wait(); release() (optional) runs on the writer thread after the write; give_back comes back with the
// finished job for the engine thread to recycle. engine_tp frees its pinned buffers on the engine thread (cudaFreeHost
// may synchronize the device, not allowed beside its CUDA graph captures). Low CPU and I/O priority on Linux.
class writer {
public:
    struct job {
        uint64_t id = 0;
        std::string path;
        std::vector<std::vector<char>> own;
        std::vector<seg> segs;
        std::function<void()> release;
        std::vector<char *> give_back;
        uint64_t bytes = 0;
    };
    struct done {
        uint64_t id = 0;
        bool ok = false;
        std::string why;
        double secs = 0;
        uint64_t bytes = 0;
        std::vector<char *> give_back;
    };

    ~writer() { stop(); }

    uint64_t submit(job j) {
        std::lock_guard<std::mutex> lk(mu_);
        j.id = ++next_;
        const uint64_t id = j.id;
        q_.push_back(std::move(j));
        if (!th_.joinable()) th_ = std::thread([this] { run(); });
        cv_.notify_all();
        return id;
    }
    // finished jobs since the last poll (engine thread)
    std::vector<done> poll() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<done> v;
        v.swap(done_);
        return v;
    }
    // blocks until job id (0: every job) is finished; the finished jobs are returned as poll() would
    std::vector<done> wait(uint64_t id) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] {
            if (id == 0) return q_.empty() && !busy_;
            if (busy_ == id) return false;
            for (const job & j : q_) if (j.id == id) return false;
            return true;
        });
        std::vector<done> v;
        v.swap(done_);
        return v;
    }
    size_t pending() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size() + (busy_ ? 1 : 0);
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    void run() {
#ifdef __linux__
        // best effort: nice 10 and I/O class best-effort level 7 for this thread only (decode stays ahead)
        const pid_t tid = (pid_t) syscall(SYS_gettid);
        setpriority(PRIO_PROCESS, (id_t) tid, 10);
        syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, (int) tid, (2 << 13) | 7 /* BE, level 7 */);
#endif
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
            if (q_.empty()) return;   // quit after the queue is empty: every handed-over buffer is written and released
            job j = std::move(q_.front());
            q_.pop_front();
            busy_ = j.id;
            lk.unlock();
            done d;
            d.id = j.id;
            d.bytes = j.bytes;
            const auto t0 = std::chrono::steady_clock::now();
            d.ok = write_file(j.path, j.segs, d.why);
            d.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (j.release) j.release();
            d.give_back = std::move(j.give_back);
            lk.lock();
            busy_ = 0;
            done_.push_back(std::move(d));
            cv_done_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_, cv_done_;
    std::deque<job> q_;
    std::vector<done> done_;
    std::thread th_;
    uint64_t next_ = 0, busy_ = 0;
    bool quit_ = false;
};

}  // namespace dtier
}  // namespace p100e
