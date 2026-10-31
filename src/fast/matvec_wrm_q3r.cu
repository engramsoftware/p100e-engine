// p100e fast: wrm instantiations for the q3r layout (matvec_wrm.cuh).
#include "matvec_wrm.cuh"
#include "matvec_dec_q3x.cuh"

namespace p100e::fast {

bool wrm_run_q3r(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (kqh_tune.q3 == 2) return wrm_run_q3x(vx, a, ncols, geo > 0 ? geo : kqh_tune.q3_geo, kpg, s);   // q3x bytes
    if (kqh_tune.q3) return wrm_run_q3h(vx, a, ncols, geo > 0 ? geo : kqh_tune.q3_geo, kpg, s);   // P100E_MV_Q3_H16
    return wrm_t<dec_q3r<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
