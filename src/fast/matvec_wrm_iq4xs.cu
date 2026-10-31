// p100e fast: wrm instantiations for raw IQ4_XS rows (dec_iq4xs, matvec_dec_iq4xs.cuh; P100E_MV_IQ4XS_WRM).
#include "matvec_wrm.cuh"
#include "matvec_dec_iq4xs.cuh"

namespace p100e::fast {

bool wrm_run_iq4xs(const char * vx, const a16_args & a, int ncols, int geo, int kpg, cudaStream_t s) {
    if (a.ngroups % 8 != 0 || a.row_bytes % 8 != 0 || ((uintptr_t) vx) % 8 != 0) return false;
    // wrm_t_any: a geometry that refuses the shape falls back to K-phased, then unstaged - same bits
    return wrm_t_any<dec_iq4xs<0>>(vx, a, ncols, geo, kpg, s);
}

} // namespace p100e::fast
