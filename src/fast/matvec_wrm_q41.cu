// p100e fast: wrm instantiations for raw Q4_1 rows (matvec_dec_q41.cuh, matvec_wrm.cuh).
#include "matvec_wrm.cuh"
#include "matvec_dec_q41.cuh"

namespace p100e::fast {

bool wrm_run_q41(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    // wrm_t_any: a geometry that refuses the shape falls back to K-phased, then unstaged - same bits
    return wrm_t_any<dec_q41<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
