// p100e fast: wrm instantiations for the q4r layout (Q4_0, dec_q4r, matvec_dec_q4r.cuh; P100E_MV_Q4R_WRM). The q4r
// weights have no wrcp kernel, so every geometry refusal falls back inside (wrm_t_any): a shape it accepts always runs.
#include "matvec_wrm.cuh"
#include "matvec_dec_q4r.cuh"

namespace p100e::fast {

bool wrm_run_q4r(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (a.ngroups % 8 != 0 || a.row_bytes % 16 != 0) return false;
    return wrm_t_any<dec_q4r<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
