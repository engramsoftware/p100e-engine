// p100e fast: wrm instantiations for the q5kr layout (matvec_wrm.cuh).
#include "matvec_wrm.cuh"
#include "matvec_dec_q5x.cuh"

namespace p100e::fast {

bool wrm_run_q5kr(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (kqh_tune.q5k == 2) return wrm_run_q5x(vx, a, ncols, geo > 0 ? geo : kqh_tune.q5k_geo, kpg, s);   // q5x bytes
    if (kqh_tune.q5k) return wrm_run_q5kh(vx, a, ncols, geo > 0 ? geo : kqh_tune.q5k_geo, kpg, s);   // P100E_MV_Q5K_H16
    return wrm_t<dec_q5kr<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
