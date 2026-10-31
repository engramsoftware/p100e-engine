// p100e fast: q5x (P100E_MV_Q5K_H16=2, matvec_dec_q5x.cuh): the in-place q5kr <-> q5x group convert and the wrm
// instantiations of dec_q5x. Every T = 1..8 of a q5kr weight runs through wrm_run_q5x while the switch is 2.
#include "matvec_wrm.cuh"
#include "matvec_dec_q5x.cuh"

namespace p100e::fast {

// one thread per 32-value group t of a row: qs words at 16 t, qh word at 128 nb + 4 t (nb = n_in / 256)
template <bool TO_X>
static __global__ void q5x_convert(char * d, const int ng, const size_t row_bytes, const int64_t total) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t row = i / ng;
    const int t = (int) (i - row*ng);
    char * xr = d + (size_t) row*row_bytes;
    uint32_t * q = (uint32_t *) (xr + 16*(size_t) t);
    uint32_t * h = (uint32_t *) (xr + 128*(size_t) (ng/8) + 4*(size_t) t);
    uint8_t c[32];
    if constexpr (TO_X) {
        const uint32_t Q[4] = {q[0], q[1], q[2], q[3]};
        q5x_codes_from_q5kr(Q, *h, c);
        uint32_t X[5];
        q5x_pack(c, X);
        q[0] = X[0]; q[1] = X[1]; q[2] = X[2]; q[3] = X[3]; *h = X[4];
    } else {
        const uint32_t X[5] = {q[0], q[1], q[2], q[3], *h};
        q5x_unpack(X, c);
        uint32_t Q[4], H;
        q5kr_from_codes(c, Q, H);
        q[0] = Q[0]; q[1] = Q[1]; q[2] = Q[2]; q[3] = Q[3]; *h = H;
    }
}

bool q5x_repack(void * d, int64_t nrows, int64_t n_in, size_t row_bytes, bool to_x, cudaStream_t s) {
    if (!d || nrows <= 0 || n_in % 256 != 0 || row_bytes % 4 != 0 || row_bytes < (size_t) (n_in/256)*176) return false;
    const int ng = (int) (n_in/32);
    const int64_t total = nrows*ng;
    const unsigned grid = (unsigned) ((total + 255)/256);
    if (to_x) q5x_convert<true><<<grid, 256, 0, s>>>((char *) d, ng, row_bytes, total);
    else      q5x_convert<false><<<grid, 256, 0, s>>>((char *) d, ng, row_bytes, total);
    return cudaGetLastError() == cudaSuccess;
}

bool wrm_run_q5x(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    return wrm_t_any<dec_q5x<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
