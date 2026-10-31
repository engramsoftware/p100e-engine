// fn_host_arena: one pinned host-RAM pool for the Flash-Next conversation cache.
// Locked RAM is fine as long as it does not grow in use, so the whole budget is
// reserved ONCE at startup (cudaHostAlloc, every page touched) and cut into fixed 1 MiB blocks. A saved object (blk_buf)
// is a list of blocks, so there is no fragmentation: an object fits exactly when enough blocks are free. Blocks go back
// to the pool when the object dies, never to the OS: the process RSS is flat from the load on.
// blk_buf takes plain heap blocks (1 MiB each) when no pool is installed (switch off) or the pool runs dry (counted in
// misses(); the cache checks fits() first, so it should stay 0).
// A blk_buf is immutable once written and shared on copy (a pinned prefix entry copies a checkpoint), so no byte is
// copied twice and the last owner frees the blocks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include <cuda_runtime.h>

namespace p100e {

class fn_host_arena {
public:
    static constexpr size_t kBlk = (size_t) 1 << 20;

    // reserves `bytes` (rounded down to whole blocks, pinned) and touches every page; nullptr (and *err) when refused
    static fn_host_arena * create(size_t bytes, const char ** err) {
        void * p = nullptr;
        bytes = bytes / kBlk * kBlk;
        if (!bytes) { *err = "zero size"; return nullptr; }
        const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocPortable);
        if (e != cudaSuccess) { cudaGetLastError(); *err = cudaGetErrorString(e); return nullptr; }
        std::memset(p, 0, bytes);   // resident now, not on the first parked conversation
        auto * a = new fn_host_arena;
        a->base_ = (char *) p; a->size_ = bytes;
        a->free_.reserve(bytes / kBlk);
        for (size_t i = bytes / kBlk; i-- > 0;) a->free_.push_back(a->base_ + i * kBlk);   // pops from the low end first
        return a;
    }

    bool owns(const void * p) const { return (const char *) p >= base_ && (const char *) p < base_ + size_; }
    size_t size() const { return size_; }
    size_t free_bytes() const { std::lock_guard<std::mutex> g(mu_); return free_.size() * kBlk; }
    size_t misses() const { return misses_; }
    static size_t blocks_for(size_t n) { return (n + kBlk - 1) / kBlk; }
    // would objects of these sizes (bytes) all fit in the free blocks right now?
    bool fits(const std::vector<size_t> & sizes) const {
        size_t need = 0;
        for (size_t s : sizes) need += blocks_for(s);
        std::lock_guard<std::mutex> g(mu_);
        return need <= free_.size();
    }
    char * get() {   // nullptr when empty
        std::lock_guard<std::mutex> g(mu_);
        if (free_.empty()) return nullptr;
        char * p = free_.back(); free_.pop_back();
        return p;
    }
    void put(char * p) { std::lock_guard<std::mutex> g(mu_); free_.push_back(p); }
    void miss() { ++misses_; }

private:
    char * base_ = nullptr;
    size_t size_ = 0;
    std::vector<char *> free_;
    mutable std::mutex mu_;
    size_t misses_ = 0;
};

// the installed pool (nullptr = off); set once at startup, never freed (process lifetime)
inline fn_host_arena *& fn_arena() { static fn_host_arena * a = nullptr; return a; }

class blk_buf {
public:
    static constexpr size_t kBlk = fn_host_arena::kBlk;
    blk_buf() = default;
    size_t size() const { return r_ ? r_->n : 0; }
    size_t stored() const { return r_ ? r_->b.size() * kBlk : 0; }   // bytes of blocks held (what the budget counts)

    // takes blocks for n bytes (drops what it held)
    void alloc(size_t n) {
        r_.reset();
        if (!n) return;
        auto r = std::make_shared<rep>();
        r->n = n;
        const size_t nb = fn_host_arena::blocks_for(n);
        r->b.reserve(nb);
        for (size_t i = 0; i < nb; ++i) {
            char * p = nullptr;
            if (fn_host_arena * a = fn_arena()) { p = a->get(); if (!p) a->miss(); }
            if (!p) { p = (char *) std::malloc(kBlk); if (!p) throw std::bad_alloc(); }
            r->b.push_back(p);
        }
        r_ = std::move(r);
    }
    // copies n bytes at device pointer src into [off, off + n)
    cudaError_t from_device(size_t off, const void * src, size_t n) {
        char * s = (char *) src;
        while (n) {
            const size_t c = chunk_(off, n);
            const cudaError_t e = cudaMemcpy(r_->b[off / kBlk] + off % kBlk, s, c, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) return e;
            off += c; s += c; n -= c;
        }
        return cudaSuccess;
    }
    // copies [off, off + n) to device pointer dst
    cudaError_t to_device(void * dst, size_t off, size_t n) const {
        char * d = (char *) dst;
        while (n) {
            const size_t c = chunk_(off, n);
            const cudaError_t e = cudaMemcpy(d, r_->b[off / kBlk] + off % kBlk, c, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            off += c; d += c; n -= c;
        }
        return cudaSuccess;
    }
    // the same copies from / to plain host memory (KV streaming: the pinned host KV is the
    // authoritative copy of every cell, so parked rows come from and go back to it with a memcpy)
    void from_host(size_t off, const void * src, size_t n) {
        const char * s = (const char *) src;
        while (n) {
            const size_t c = chunk_(off, n);
            std::memcpy(r_->b[off / kBlk] + off % kBlk, s, c);
            off += c; s += c; n -= c;
        }
    }
    void to_host(void * dst, size_t off, size_t n) const {
        char * d = (char *) dst;
        while (n) {
            const size_t c = chunk_(off, n);
            std::memcpy(d, r_->b[off / kBlk] + off % kBlk, c);
            off += c; d += c; n -= c;
        }
    }

private:
    struct rep {
        std::vector<char *> b;
        size_t n = 0;
        ~rep() {
            fn_host_arena * a = fn_arena();
            for (char * p : b) { if (a && a->owns(p)) a->put(p); else std::free(p); }
        }
    };
    static size_t chunk_(size_t off, size_t n) { const size_t room = kBlk - off % kBlk; return n < room ? n : room; }
    std::shared_ptr<rep> r_;
};

} // namespace p100e
