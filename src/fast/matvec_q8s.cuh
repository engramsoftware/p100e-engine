// p100e fast: the inline-PTX helpers of the staged q8_0 kernels (q8_wrs in matvec_wrm.cu, q8_wrk in matvec_q8wrk.cu),
// moved here from matvec_wrm.cu unchanged.
#pragma once
#include "matvec_internal.cuh"
#include <cstdint>

namespace p100e::fast {

template <int OFF>
static __device__ __forceinline__ uint4 q8s_ld4(const char * p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4+%5];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "n"(OFF));
    return r;
}
template <int OFF>
static __device__ __forceinline__ uint32_t q8s_ldh(const char * p) {   // u16, zero-extended
    uint32_t r;
    asm volatile("ld.global.nc.u16 %0, [%1+%2];" : "=r"(r) : "l"(p), "n"(OFF));
    return r;
}
template <int N>
static __device__ __forceinline__ void q8s_bump(const char * & p) { asm("add.s64 %0, %0, %1;" : "+l"(p) : "n"(N)); }

// the 16 int8 weights of a chunk -> f32 (exact): f[4k + b] = byte b of word k
static __device__ __forceinline__ void q8s_cvt(const uint4 q, float (&f)[16]) {
    asm("{\n\t.reg .s32 t;\n\t"
        "bfe.s32 t, %16, 0, 8;\n\tcvt.rn.f32.s32 %0, t;\n\t"  "bfe.s32 t, %16, 8, 8;\n\tcvt.rn.f32.s32 %1, t;\n\t"
        "bfe.s32 t, %16, 16, 8;\n\tcvt.rn.f32.s32 %2, t;\n\t" "bfe.s32 t, %16, 24, 8;\n\tcvt.rn.f32.s32 %3, t;\n\t"
        "bfe.s32 t, %17, 0, 8;\n\tcvt.rn.f32.s32 %4, t;\n\t"  "bfe.s32 t, %17, 8, 8;\n\tcvt.rn.f32.s32 %5, t;\n\t"
        "bfe.s32 t, %17, 16, 8;\n\tcvt.rn.f32.s32 %6, t;\n\t" "bfe.s32 t, %17, 24, 8;\n\tcvt.rn.f32.s32 %7, t;\n\t"
        "bfe.s32 t, %18, 0, 8;\n\tcvt.rn.f32.s32 %8, t;\n\t"  "bfe.s32 t, %18, 8, 8;\n\tcvt.rn.f32.s32 %9, t;\n\t"
        "bfe.s32 t, %18, 16, 8;\n\tcvt.rn.f32.s32 %10, t;\n\t" "bfe.s32 t, %18, 24, 8;\n\tcvt.rn.f32.s32 %11, t;\n\t"
        "bfe.s32 t, %19, 0, 8;\n\tcvt.rn.f32.s32 %12, t;\n\t" "bfe.s32 t, %19, 8, 8;\n\tcvt.rn.f32.s32 %13, t;\n\t"
        "bfe.s32 t, %19, 16, 8;\n\tcvt.rn.f32.s32 %14, t;\n\t" "bfe.s32 t, %19, 24, 8;\n\tcvt.rn.f32.s32 %15, t;\n\t}"
        : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=f"(f[4]), "=f"(f[5]), "=f"(f[6]), "=f"(f[7]),
          "=f"(f[8]), "=f"(f[9]), "=f"(f[10]), "=f"(f[11]), "=f"(f[12]), "=f"(f[13]), "=f"(f[14]), "=f"(f[15])
        : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
}
static __device__ __forceinline__ float q8s_h2f(const uint32_t h) {   // the f16 scale (low 16 bits) -> f32, exact
    float r;
    asm("{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, %1;\n\tcvt.f32.f16 %0, h;\n\t}" : "=f"(r) : "r"(h));
    return r;
}
// x[4k + e] = component e of float4 k of the lane's chunk: planes at OFF, OFF + PSB, OFF + 2 PSB, OFF + 3 PSB
template <int OFF, int PSB>
static __device__ __forceinline__ void q8s_lx(const uint32_t sa, float (&x)[16]) {
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%16+%17];\n\t"
                 "ld.shared.v4.f32 {%4, %5, %6, %7}, [%16+%18];\n\t"
                 "ld.shared.v4.f32 {%8, %9, %10, %11}, [%16+%19];\n\t"
                 "ld.shared.v4.f32 {%12, %13, %14, %15}, [%16+%20];"
                 : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7]),
                   "=f"(x[8]), "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]), "=f"(x[14]), "=f"(x[15])
                 : "r"(sa), "n"(OFF), "n"(OFF + PSB), "n"(OFF + 2*PSB), "n"(OFF + 3*PSB) : "memory");
}
// acc = fma(d, chain, acc), chain = fma(f15, x15, ... fma(f1, x1, fma(f0, x0, +0)))   (q8m_chunk's order)
static __device__ __forceinline__ float q8s_dot(const float (&f)[16], const float (&x)[16], const float d, const float acc) {
    float s, r;
    asm("{\n\t"
        "fma.rn.f32 %0, %1, %9, 0f00000000;\n\t" "fma.rn.f32 %0, %2, %10, %0;\n\t"
        "fma.rn.f32 %0, %3, %11, %0;\n\t"        "fma.rn.f32 %0, %4, %12, %0;\n\t"
        "fma.rn.f32 %0, %5, %13, %0;\n\t"        "fma.rn.f32 %0, %6, %14, %0;\n\t"
        "fma.rn.f32 %0, %7, %15, %0;\n\t"        "fma.rn.f32 %0, %8, %16, %0;\n\t}"
        : "=&f"(s)
        : "f"(f[0]), "f"(f[1]), "f"(f[2]), "f"(f[3]), "f"(f[4]), "f"(f[5]), "f"(f[6]), "f"(f[7]),
          "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]), "f"(x[6]), "f"(x[7]));
    asm("{\n\t.reg .f32 s;\n\tmov.f32 s, %1;\n\t"
        "fma.rn.f32 s, %2, %10, s;\n\t" "fma.rn.f32 s, %3, %11, s;\n\t"
        "fma.rn.f32 s, %4, %12, s;\n\t" "fma.rn.f32 s, %5, %13, s;\n\t"
        "fma.rn.f32 s, %6, %14, s;\n\t" "fma.rn.f32 s, %7, %15, s;\n\t"
        "fma.rn.f32 s, %8, %16, s;\n\t" "fma.rn.f32 s, %9, %17, s;\n\t"
        "fma.rn.f32 %0, %18, s, %19;\n\t}"
        : "=f"(r)
        : "f"(s), "f"(f[8]), "f"(f[9]), "f"(f[10]), "f"(f[11]), "f"(f[12]), "f"(f[13]), "f"(f[14]), "f"(f[15]),
          "f"(x[8]), "f"(x[9]), "f"(x[10]), "f"(x[11]), "f"(x[12]), "f"(x[13]), "f"(x[14]), "f"(x[15]), "f"(d), "f"(acc));
    return r;
}

// q8_wrk (matvec_q8wrk.cu): the K-phased staged q8_0 kernel for T = 1..4 on shapes whose T columns do not fit in
// shared memory (n_in % 512 == 0); geo = a q8_wrk geometry id (61..65); false = not handled
bool launch_q8_wrk(int geo, const char * w, const float * x, const mv_dst & d, int T, int nb, int n_out, int rb, cudaStream_t s);
const char * q8k_geo_name(int g);
// the q8_wrk geometry at T columns (1..4) for the shards of more than 2048 rows: T = 1 in matvec() (P100E_MV_Q8_T1K),
// T = 2..4 in launch_q8_wrm (P100E_MV_Q8_WRK); read once, 0 = off (the kernel before); a reference so tests / benches
// can switch it
int & q8_wrk_geo(int T);

} // namespace p100e::fast
