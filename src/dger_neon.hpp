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
//
// Tail strategy. The rank-1 update is a read-modify-write (A -= x*y^T), so the
// AVX2 "overlapping store" trick is unavailable here: re-touching a row would
// subtract x*y twice. Every element must therefore be covered exactly once.
// Both tails are kept branch-light without duplicating the kernel body:
//
//   * Columns: full JBS-wide blocks go through dger_strip<MR, JBS>; the < JBS
//     leftover columns are drained by dger_strip<MR, 1> (a clean vectorized
//     single-column axpy), reusing the same row vectorization rather than a
//     separate daxpy with its own 4/2/1 row tiers.
//   * Rows: a NEON double vector holds 2 lanes, so after the 2-wide row loop at
//     most ONE row remains -- a single scalar iteration, not a multi-tier drain.

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// Full-unroll hint for the small, compile-time-bounded MR/NB loops. clang
// accepts a count-free full-unroll pragma directly; GCC's "#pragma GCC unroll N"
// rejects a dependent (template-parameter) count, so there we rely on -O3 fully
// unrolling these constant-trip loops. Keeps the kernel buildable on both.
#if defined(__clang__)
#  define RECLU_FULL_UNROLL _Pragma("clang loop unroll(full)")
#else
#  define RECLU_FULL_UNROLL
#endif

// daxpy: y += alpha * x. Retained for API parity with dger_avx2.hpp (the
// dispatch header dger.hpp documents a common daxpy_c / dger_kernel surface);
// the rank-1 kernel below no longer routes its column remainder through it.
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

#ifdef __ARM_NEON
// Rank-1 update of a fixed-width NB-column strip:  As -= x * ys^T, where As is
// the strip's first column (column stride lda) and ys is the strip's first
// pivot-row entry (stride incy). The row dimension is the long one and is the
// only one vectorized; NB is a compile-time width so the NB pivot-row broadcasts
// (yb[]) and, in the tiled body, the MR x-vectors (vx[]) stay register-resident.
//
//   MR  number of 128-bit row vectors (2*MR rows) per main-loop pass.
//   NB  number of jammed columns. Each vx[] load is reused across all NB
//       columns, so jamming amortizes the pivot-column load traffic -- the one
//       reuse a rank-1 update offers (A itself has none).
//
// Row coverage is exact and single-touch: the 2*MR-row tile drains into a 2-row
// loop, leaving at most one scalar row (a NEON double vector is 2 lanes wide).
template<int MR, int NB>
inline void dger_strip(int m,
    const double * __restrict__ x,
    const double * __restrict__ ys, int incy,
    double * __restrict__ As, int lda)
{
    constexpr int RB = 2 * MR;   // rows handled per main-loop pass

    // Broadcast the NB pivot-row entries once for the whole strip.
    float64x2_t yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; jj++)
        yb[jj] = vdupq_n_f64(ys[jj * incy]);

    int i = 0;

    // Main MR x NB tile: 2*MR rows per pass, all NB columns jammed (vfmsq:
    // A -= y * x). Each vx[] is loaded once and reused across the NB columns.
    for (; i + RB <= m; i += RB) {
        float64x2_t vx[MR];
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < MR; ii++)
            vx[ii] = vld1q_f64(&x[i + 2 * ii]);

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; jj++) {
            double * __restrict__ c = As + jj * lda;
            RECLU_FULL_UNROLL
            for (int ii = 0; ii < MR; ii++) {
                float64x2_t va = vld1q_f64(&c[i + 2 * ii]);
                va = vfmsq_f64(va, yb[jj], vx[ii]);
                vst1q_f64(&c[i + 2 * ii], va);
            }
        }
    }

    // Row drain: one 128-bit vector (2 rows) at a time. For MR == 1 this is the
    // same width as the main tile, which then simply does not trip.
    for (; i + 2 <= m; i += 2) {
        float64x2_t vx = vld1q_f64(&x[i]);
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; jj++) {
            double * __restrict__ c = As + jj * lda;
            float64x2_t va = vld1q_f64(&c[i]);
            va = vfmsq_f64(va, yb[jj], vx);
            vst1q_f64(&c[i], va);
        }
    }

    // Scalar tail: at most one row left (m odd).
    if (i < m) {
        const double xi = x[i];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; jj++)
            As[i + jj * lda] -= ys[jj * incy] * xi;
    }
}
#endif // __ARM_NEON

// Rank-1 update  A -= x * y^T, register-tiled. This is the LU trailing-submatrix
// update (LAPACK DGETF2 hard-wires alpha = -one in its DGER call), so the scale
// factor is fixed at -1 rather than a DGER-style alpha argument.
//
//   MR  number of 128-bit row vectors processed per pass (2*MR rows).
//   JBS number of trailing columns jammed per pass (the strip width). Larger
//       JBS amortizes more pivot-column (x) load traffic but widens the column
//       remainder; keep JBS + 2*MR under the 32 AArch64 vector registers so the
//       yb[]/vx[] arrays stay register-resident (verify in the asm).
//
// x is contiguous (length m, incx == 1): it feeds the vectorized column loads,
// so a non-unit stride there would need a gather and is not supported -- in an
// LU factorization x is the pivot column, which is contiguous. y (length n) is
// consumed only as broadcast scalars, so a non-unit stride incy is just an
// index scaling with no SIMD cost; the LU trailing update passes the pivot row
// with incy = lda to avoid copying it contiguous.
template<int MR, int JBS>
inline void dger_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
#ifdef __ARM_NEON
    int j = 0;

    // Full JBS-wide column blocks (register-tiled, columns jammed).
    for (; j + JBS <= n; j += JBS)
        dger_strip<MR, JBS>(m, x, &y[j * incy], incy, &A[j * lda], lda);

    // Column remainder: < JBS columns left, each a clean vectorized single-
    // column strip -- same row vectorization, no separate daxpy tail tiers.
    for (; j < n; j++)
        dger_strip<MR, 1>(m, x, &y[j * incy], incy, &A[j * lda], lda);
#else
    // Portable scalar fallback (ARM target without NEON): the textbook
    // column-major doubly-nested loop.
    for (int j = 0; j < n; j++) {
        const double yj = y[j * incy];
        double * __restrict__ c = &A[j * lda];
        for (int i = 0; i < m; i++)
            c[i] -= x[i] * yj;
    }
#endif
}

#endif // RECLU_DGER_NEON_HPP
