// p100e-ink-server <-> Inkling 2 Mini (src/ink_model.h + src/ink_vision.h): the narrow interface the server calls.
//
// Plain C++ only (no CUDA, no ink_model / third_party ggml headers), so the server's translation units can include the
// llama.cpp b12600 headers without the two ggml.h copies meeting. One sequence (the server runs one request at a
// time). Thread safety: all calls from one thread (the server's worker).
//
// Prompt cache (append-only plus one snapshot, see prepare()):
//   - the engine remembers the row keys of everything fed (prompt rows and generated tokens), and the logits of the
//     last fed row;
//   - prepare(keys, snap_at) positions the state for a new prompt and returns how many leading rows are reused:
//       a) the prompt starts with every fed row: nothing is redone, only the rest is fed;
//       b) else the prompt starts with the rows of the snapshot (taken at the start of the previous request's
//          generation prompt, i.e. the end of the last message before the reply): the snapshot is loaded and the
//          rest is fed (some clients re-render the previous reply, so (a) rarely holds after a reply);
//       c) else the state is reset and the whole prompt is fed.
//   - feed() takes the snapshot when it passes snap_at (the caller's row index of the generation prompt start).
// A snapshot is the conv states of every visit + the SWA ring KV rows (ink_model::save_state, host RAM).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace p100e {

struct ink_engine_params {
    std::string model_path;
    std::string mmproj_path;    // empty: no image input
    int n_ctx = 65536;          // positions
    int n_ubatch = 512;         // prompt rows per forward
    int n_gpu = 2;              // ink_model's split (experts over GPUs 0 and 1)
    int expert_host = -1;       // ink_model expert_host (-1: host only when the device has no room)
    int vision_device = 1;      // GPU of the image encoder
    int image_max_tokens = 4096;
    // MTP speculative decoding (src/ink_spec.h): off when mtp_path is empty. Output is the same as without it (every
    // token is still sampled from the target's row for its real prefix); only the rows computed ahead change.
    std::string mtp_path;       // mtp.safetensors
    int mtp_k = 3;              // drafts per verify (1..7; 0 = auto per step)
    float mtp_pmin = 0.0f;      // draft confidence cut (0 = off)
    int mtp_device = -1;        // GPU of the draft head (-1: 1 with n_gpu 2, else 0)
};

// one piece of a prompt: text tokens, or an image's embedding rows
struct ink_piece {
    std::vector<int32_t> tokens;            // text (empty for an image)
    std::shared_ptr<std::vector<float>> embd;   // image rows [n][n_embd] (null for text)
    uint64_t key = 0;                       // image rows' cache key (bit 63 | hash of the image bytes)
    int n_rows() const;
};

struct ink_engine_stats {
    int64_t n_fed = 0;          // rows in the state
    int n_snapshot = -1;        // rows of the snapshot (-1: none)
    // MTP (cumulative since load): verify forwards, drafts verified / accepted, per depth (1-based) accepted / reached
    long mtp_steps = 0, mtp_drafted = 0, mtp_accepted = 0;
    long mtp_hit[8] = {}, mtp_tried[8] = {};
};

class ink_engine {
public:
    explicit ink_engine(const ink_engine_params & p);   // loads the model (and the encoder); throws
    ~ink_engine();
    ink_engine(const ink_engine &) = delete;
    ink_engine & operator=(const ink_engine &) = delete;

    int n_vocab() const;        // logits per row (n_vocab_unpadded)
    int n_embd() const;
    int n_ctx() const;
    bool has_vision() const;

    // decode + preprocess + encode one image (PNG / JPEG / ... bytes); returns the embedding rows
    std::shared_ptr<std::vector<float>> encode_image(const uint8_t * data, size_t n, int & n_rows, double & ms);

    // row keys of a prompt (text: the token id; image rows: the piece's key)
    static std::vector<uint64_t> row_keys(const std::vector<ink_piece> & pieces);

    // position the state for a prompt with these row keys (rules above); returns the reused row count (< keys.size()
    // unless the whole prompt was already fed, then == keys.size() and last_logits() holds its next-token row)
    int prepare(const std::vector<uint64_t> & keys);

    // feed the pieces' rows from row `from` (the value prepare() returned) in n_ubatch chunks; takes the snapshot after
    // row snap_at - 1 when from < snap_at <= total rows. progress(rows_done) runs after every chunk; returning false
    // cancels (the state then holds the rows fed so far). Throws on failure (the state is then reset).
    // sys_at (optional): the end of the system messages (the first user message's start); a checkpoint is kept there
    // that the newest-prompt-ends limit never drops, so a new chat with the same system prompt + tools reuses it.
    bool feed(const std::vector<ink_piece> & pieces, const std::vector<uint64_t> & keys, int from, int snap_at,
              const std::function<bool(int)> & progress, int sys_at = -1);

    // one generated token (fed at the next position); updates last_logits(). With MTP the token may already have
    // been verified ahead (no GPU work), else it starts a draft + verify step.
    void decode(int32_t token);
    // per request: false runs plain T = 1 decoding even when MTP is loaded (call before prepare())
    void set_mtp(bool on);
    bool has_mtp() const;

    const std::vector<float> & last_logits() const;
    ink_engine_stats stats() const;
    void reset();               // drop the state and the snapshot

    struct impl;
private:
    std::unique_ptr<impl> p_;
};

} // namespace p100e
