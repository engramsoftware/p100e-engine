// Inkling 2 Mini vision encoder (mmproj, clip projector "inkling2v") on one GPU: a port of llama.cpp b12600
// tools/mtmd (mtmd_image_preprocessor_inkling2v, models/inkling2v.cpp, mtmd_graph::build_vit). Notes and the
// architecture:
//
// Preprocessing (CPU, exact port): stb_image decode to RGB; if ALIGN40(w) x ALIGN40(h) > 4096 tokens x 1600 px the
// image is resized (calc_size_preserved_ratio, align 40, Pillow fixed-point bicubic); then it is padded bottom-right to
// multiples of 40 px with -1 (raw scale), and (x - 127.5) / 127.5. Output: planar f32 [3][ny][nx] (clip's inp_raw).
//
// Encoder: 20 x 20 patch conv (no bias) + bilinear-resized learned 32 x 32 position embeddings, a CLS token (class_embd
// + class_position_embd) in front, pre-LN, 23 pre-LN blocks (hidden 1024, 16 heads x 64, 2D RoPE theta 1e4 with the
// CLS at (0, 0) and patch (x, y) at (x + 1, y + 1), layer scale ls1 / ls2, GELU-erf MLP 4096), no post-LN; the CLS is
// dropped, 2 x 2 patches are concatenated (4096) and projected 4096 -> GELU-erf -> 2304 (no biases). One output row per
// 40 x 40 px of the padded image, raster order.
//
// Precision: f16 weights x f16-rounded activations with f32 accumulation (cuBLAS GemmEx, like ggml-cpu's f16 vec_dot),
// f32 attention (SGEMM + f32 softmax), f32 norms / residual stream.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace p100e::inkv {

// Inkling special tokens around an image (mtmd: img_beg "<|content_image|>", no img_end; the chat template wraps it
// in its own user message): <|message_user|> <|content_image|> [image rows] <|end_message|>
constexpr int tok_message_user = 200000;
constexpr int tok_content_image = 200005;
constexpr int tok_end_message = 200010;

struct image {                     // preprocessed: planar [3][ny][nx] f32
    int nx = 0, ny = 0;
    std::vector<float> data;
    int tx() const { return nx / 40; }   // output token grid
    int ty() const { return ny / 40; }
};

// stb_image decode (3 channels). false + err on failure.
bool load_rgb(const std::string & path, int & w, int & h, std::vector<uint8_t> & rgb, std::string * err = nullptr);
// the same from an encoded file in memory (p100e-ink-server: data-URI images)
bool load_rgb_mem(const uint8_t * data, size_t n, int & w, int & h, std::vector<uint8_t> & rgb, std::string * err = nullptr);
// mtmd_image_preprocessor_inkling2v::preprocess (max_tokens: image_max_pixels / 1600, llama default 4096)
image preprocess(const uint8_t * rgb, int w, int h, int max_tokens = 4096);

struct timing { double total_ms = 0; };

class encoder {
public:
    // device: CUDA device index. Throws std::runtime_error.
    encoder(const std::string & mmproj, int device = 0);
    ~encoder();
    encoder(const encoder &) = delete;
    encoder & operator=(const encoder &) = delete;

    int n_embd() const;            // 2304
    // out = [ty * tx][n_embd] f32 (token i at grid row i / tx, column i % tx). Synchronous.
    void encode(const image & img, std::vector<float> & out, timing * t = nullptr);

    // debug: host copies of intermediates, llama mtmd cb names: "embeddings" [N][1024] (CLS first), "pre_ln",
    // "layer_out-<il>", "pixel_shuffle" [n_tok][4096], "projected" [n_tok][2304]. ne0 = row length.
    std::function<void(const std::string & name, const float * data, int64_t ne0, int64_t ne1)> dump;

    struct impl;
private:
    std::unique_ptr<impl> p_;
};

// p100e-ink-run --image: load + preprocess + encode one image file on `device`, print the grid and time to stderr.
// dump_dir non-empty: writes inp_raw.bin ([nx][ny][3] planar), embd.bin ([2304][n_tok]) and the encoder intermediates
// (names above) there. Returns the [n_tok][2304] rows; the encoder is freed before returning.
std::vector<float> encode_file(const std::string & mmproj, const std::string & path, int device, const std::string & dump_dir,
                               int max_tokens = 4096);

// file layout of dumps (tools/ink_dump.cpp style): int64 ne[4], then f32 data
bool write_bin(const std::string & path, const float * data, int64_t ne0, int64_t ne1, int64_t ne2 = 1, int64_t ne3 = 1);

} // namespace p100e::inkv
