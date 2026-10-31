// p100e fast: wrm instantiations for the q3r layout with the dec_q3h decoder (matvec_dec_kqh.cuh; switch P100E_MV_Q3_H16). Every
// T = 1..8 of the layout runs through here when the switch is on (matvec.cu), so the rows are T-invariant.
#include "matvec_wrm.cuh"
#include "matvec_dec_kqh.cuh"

namespace p100e::fast {

bool wrm_run_q3h(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    return wrm_t_any<dec_q3h<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast