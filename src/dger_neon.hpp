#ifndef RECLU_DGER_NEON_HPP
#define RECLU_DGER_NEON_HPP

// Register-tiled rank-1 update (BLAS DGER) micro-kernel, NEON-vectorized.
//
// The kernel is a header-only template so callers (and the micro-benchmark in
// benchmarks/bench_kernels.cpp) can instantiate arbitrary <MR, JBS> tiles and
// compare them. This is the NEON branch of the architecture-opaque dispatch in
// dger.hpp; dger_avx2.hpp is the x86-64 counterpart with the same daxpy_c /
// dger_kernel API. src/dger.cpp instantiates the one tile exported as the
// stable C ABI symbol `dger_c`.

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// daxpy: y += alpha * x
inline void daxpy_c(int n, double alpha,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    if (alpha == 0.0) return;
    int i = 0;

#ifdef __ARM_NEON
    float64x2_t v_alpha = vdupq_n_f64(alpha);

    for (; i + 3 < n; i += 4) {
        float64x2_t vx0 = vld1q_f64(&x[i]);
        float64x2_t vx1 = vld1q_f64(&x[i + 2]);
        float64x2_t vy0 = vld1q_f64(&y[i]);
        float64x2_t vy1 = vld1q_f64(&y[i + 2]);
        vy0 = vfmaq_f64(vy0, v_alpha, vx0);
        vy1 = vfmaq_f64(vy1, v_alpha, vx1);
        vst1q_f64(&y[i],     vy0);
        vst1q_f64(&y[i + 2], vy1);
    }
    if (i + 1 < n) {
        float64x2_t vx = vld1q_f64(&x[i]);
        float64x2_t vy = vld1q_f64(&y[i]);
        vy = vfmaq_f64(vy, v_alpha, vx);
        vst1q_f64(&y[i], vy);
        i += 2;
    }
#endif

    for (; i < n; i++)
        y[i] += alpha * x[i];
}

// Rank-1 update  A -= x * y^T, register-tiled. This is the LU trailing-submatrix
// update (LAPACK DGETF2 hard-wires alpha = -one in its DGER call), so the scale
// factor is fixed at -1 rather than a DGER-style alpha argument.
//
//   MR  number of 128-bit row vectors processed per pass (2*MR rows). Each x
//       vector is loaded once and reused across the JBS columns.
//   JBS number of trailing columns jammed per pass. The JBS row-k multipliers
//       stay in registers; MR*JBS independent FMAs per pass hide FMA latency.
//
// x is contiguous (length m, incx == 1): it feeds the vectorized column loads,
// so a non-unit stride there would need a gather and is not supported -- in an
// LU factorization x is the pivot column, which is contiguous. y (length n) is
// consumed only as broadcast scalars, so a non-unit stride incy is just an
// index scaling with no SIMD cost; the LU trailing update passes the pivot row
// with incy = lda to avoid copying it contiguous.
//
// Keep JBS + MR well under the 32 AArch64 vector registers so the ay[]/vx[]
// arrays stay register-resident (verify in the asm; a stack spill negates the
// tiling). MR == 1 reproduces the single-row-vector kernel.
template<int MR, int JBS>
inline void dger_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    constexpr int RB = 2 * MR;   // rows handled per main-loop pass
    int j = 0;

#ifdef __ARM_NEON
#define matA(i, j) A[(i) + (j) * lda]

    for (; j + (JBS - 1) < n; j += JBS) {
        float64x2_t ay[JBS];
        #pragma GCC unroll JBS
        for (int jj = 0; jj < JBS; jj++)
            ay[jj] = vdupq_n_f64(y[(j + jj) * incy]);

        int i = 0;

        // Main MR x JBS micro-tile (vfmsq: A -= y * x).
        for (; i + (RB - 1) < m; i += RB) {
            float64x2_t vx[MR];
            #pragma GCC unroll MR
            for (int ii = 0; ii < MR; ii++)
                vx[ii] = vld1q_f64(&x[i + 2 * ii]);

            #pragma GCC unroll JBS
            for (int jj = 0; jj < JBS; jj++) {
                #pragma GCC unroll MR
                for (int ii = 0; ii < MR; ii++) {
                    float64x2_t va = vld1q_f64(&matA(i + 2 * ii, j + jj));
                    va = vfmsq_f64(va, ay[jj], vx[ii]);
                    vst1q_f64(&matA(i + 2 * ii, j + jj), va);
                }
            }
        }

        // Row remainder: one 128-bit vector at a time, then a scalar tail.
        for (; i + 1 < m; i += 2) {
            float64x2_t vx = vld1q_f64(&x[i]);
            #pragma GCC unroll JBS
            for (int jj = 0; jj < JBS; jj++) {
                float64x2_t va = vld1q_f64(&matA(i, j + jj));
                va = vfmsq_f64(va, ay[jj], vx);
                vst1q_f64(&matA(i, j + jj), va);
            }
        }
        // Cold path: at most one row left (the i += 2 loop drains the rest), so
        // do not unroll it -- that would only replicate the JBS-wide body. Use
        // factor 1 (not 0): Clang rejects "unroll 0", both accept "unroll 1".
        #pragma GCC unroll 1
        for (; i < m; i++)
            #pragma GCC unroll JBS
            for (int jj = 0; jj < JBS; jj++)
                matA(i, j + jj) -= y[(j + jj) * incy] * x[i];
    }
#undef matA
#endif

    // Column remainder: < JBS trailing columns left, one axpy each. Also the
    // sole path on non-NEON targets (j is still 0 here).
    for (; j < n; j++)
        daxpy_c(m, -y[j * incy], x, &A[j * lda]);
}

#endif // RECLU_DGER_NEON_HPP
