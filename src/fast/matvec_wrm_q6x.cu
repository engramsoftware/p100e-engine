// p100e fast: wrm instantiations for q6x-repacked Q6_K weights (dec_q6x = dec_q6h F = 2 with the q6x chunk decode,
// matvec_dec_q6x.cuh). Used instead of wrm_run_q6h2 when mv_tune.q6x is on; same geometries, same bits.
#include "matvec_wrm.cuh"
#include "matvec_dec_q6x.cuh"

namespace p100e::fast {

bool wrm_run_q6x(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (a.row_bytes % 16 == 0) return wrm_t_any<dec_q6x<0, 16>>(vx, a, ncols, geo, kpg, s);
    if (a.row_bytes % 8 == 0)  return wrm_t_any<dec_q6x<0, 8>>(vx, a, ncols, geo, kpg, s);
    return false;
}

} // namespace p100e::fast
