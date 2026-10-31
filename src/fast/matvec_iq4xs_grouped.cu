// Raw IQ4_XS MoE groups. Each grid row selects one expert and NC consecutive
// activation columns. Share the dense decoder, half2 chains and reduction order.
#include "matvec_wrm.cuh"
#include "matvec_dec_iq4xs.cuh"
#include <stdexcept>

namespace p100e::fast {
namespace {
template<int NC, int NW, int RW>
__global__ void __launch_bounds__(32*NW, 1)
iq4xs_groups(const mv_group * tab, const half2 * aq, const half2 * ads, float * y,
             int ng, int rows, int rb) {
    const mv_group g = tab[blockIdx.y];
    const size_t b = (size_t) g.col * ng;
    mv_dst dst{};
    dst.np = 1;
    dst.y[0] = y + (size_t) g.out * rows;
    mv_wrm_body<dec_iq4xs<0>, NW, RW, NC, 0, 0, false>(
        static_cast<const char *>(g.w), aq + 16*b, ads + b, dst, ng, rows, rb, 0);
}

template<int NC>
void run_groups(const mv_group * tab, int G, const a16_args & a, cudaStream_t s) {
    constexpr int NW = 4, RW = NC <= 4 ? 4 : 2;
    constexpr int rows = NW*RW;
    const int blocks = (a.nrows + rows - 1)/rows;
    for (int i = 0; i < G; i += 65535) {
        iq4xs_groups<NC, NW, RW><<<dim3(blocks, std::min(65535, G-i)), dim3(32, NW), 0, s>>>(
            tab+i, a.aq, a.ads, a.dst, a.ngroups, a.nrows, a.row_bytes);
    }
}
} // namespace

void launch_iq4xs_grouped_nc(const mv_group * tab, int G, const a16_args & a, int nc, cudaStream_t s) {
    if (G <= 0) return;
    if (a.ngroups <= 0 || a.ngroups % 8 || a.row_bytes != 136*(a.ngroups/8))
        throw std::invalid_argument("IQ4_XS grouped: invalid row geometry");
    switch (nc) {
#define IQ_CASE(N) case N: run_groups<N>(tab, G, a, s); break
        IQ_CASE(1); IQ_CASE(2); IQ_CASE(3); IQ_CASE(4);
        IQ_CASE(5); IQ_CASE(6); IQ_CASE(7); IQ_CASE(8);
#undef IQ_CASE
        default: throw std::invalid_argument("IQ4_XS grouped: invalid column count");
    }
}
} // namespace p100e::fast
