// p100e fast: wrm instantiations for the q5kr layout with the dec_q5kh decoder (matvec_dec_kqh.cuh; switch P100E_MV_Q5K_H16). Every
// T = 1..8 of the layout runs through here when the switch is on (matvec.cu), so the rows are T-invariant.
#include "matvec_wrm.cuh"
#include "matvec_dec_kqh.cuh"

namespace p100e::fast {

bool wrm_run_q5kh(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    return wrm_t_any<dec_q5kh<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast