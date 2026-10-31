// p100e fast: q3x (P100E_MV_Q3_H16=2, matvec_dec_q3x.cuh): the in-place q3r <-> q3x group convert and the wrm
// instantiations of dec_q3x. Every T = 1..8 of a q3r weight runs through wrm_run_q3x while the switch is 2.
#include "matvec_wrm.cuh"
#include "matvec_dec_q3x.cuh"

namespace p100e::fast {

// one thread per 32-value group: the 12-byte record (A, B, H) at 12 t of each row
template <bool TO_X>
static __global__ void q3x_convert(char * d, const int ng, const size_t row_bytes, const int64_t total) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / ng;
    const int t = (int) (i - row*ng);
    uint32_t * g = (uint32_t *) (d + (size_t) row*row_bytes + 12*(size_t) t);
    uint8_t c[32];
    if constexpr (TO_X) {
        q3x_codes_from_q3r(g[0], g[1], g[2], c);
        uint32_t X[3];
        q3x_pack(c, X);
        g[0] = X[0]; g[1] = X[1]; g[2] = X[2];
    } else {
        const uint32_t X[3] = {g[0], g[1], g[2]};
        q3x_unpack(X, c);
        uint32_t A, B, H;
        q3r_from_codes(c, A, B, H);
        g[0] = A; g[1] = B; g[2] = H;
    }
}

bool q3x_repack(void * d, int64_t nrows, int64_t n_in, size_t row_bytes, bool to_x, cudaStream_t s) {
    if (!d || nrows <= 0 || n_in % 256 != 0 || row_bytes % 4 != 0 || row_bytes < (size_t) (n_in/256)*110) return false;
    const int ng = (int) (n_in/32);
    const int64_t total = nrows*ng;
    const unsigned grid = (unsigned) ((total + 255)/256);
    if (to_x) q3x_convert<true><<<grid, 256, 0, s>>>((char *) d, ng, row_bytes, total);
    else      q3x_convert<false><<<grid, 256, 0, s>>>((char *) d, ng, row_bytes, total);
    return cudaGetLastError() == cudaSuccess;
}

bool wrm_run_q3x(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    return wrm_t_any<dec_q3x<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
