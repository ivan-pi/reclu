#ifndef RECLU_DGER_NEON_HPP
#define RECLU_DGER_NEON_HPP

// Register-tiled rank-1 update (BLAS DGER) micro-kernel, NEON-vectorized. Header
// only, so callers and benchmarks can instantiate arbitrary <RB, JBS> tiles.
// NEON branch of the architecture-opaque dispatch in dger.hpp (dger_avx2.hpp is
// the x86-64 counterpart); src/dger.cpp exports the production tile as the C ABI
// symbol dger_c.
//
// The update is a read-modify-write (A -= x*y^T) with no reuse of A, so every
// element is stored exactly once. The row dimension is the only one vectorized;
// columns are jammed so each x load is reused across them.

// Included only on a NEON target (dger.hpp guards it), so it depends on
// <arm_neon.h> unconditionally; non-NEON builds use dger.hpp's fallback instead.
#include <arm_neon.h>
#include <cstdint>   // std::uintptr_t (alignment peel in dger_aligned_sweep)

// Full-unroll hint for the small, compile-time-bounded tile loops. "#pragma GCC
// unroll N" is honored by both GCC and Clang; the count must be a literal (>=
// the largest tile dimension used), not a template parameter, hence a fixed 16.
#define RECLU_FULL_UNROLL _Pragma("GCC unroll 16")

// Rank-1 update of an NB-column strip: As -= x * ys^T, with As the strip's first
// column (stride lda) and ys its first pivot-row entry (stride incy).
//
//   RB  rows per main-loop pass; a multiple of 2 (RB/2 128-bit row vectors).
//   NB  jammed columns. Each x-vector load is reused across all NB columns --
//       the one reuse a rank-1 update offers (A itself has none).
//
// Row coverage is single-touch: the RB-row tile drains to a 2-row loop, leaving
// at most one scalar row.
template<int RB, int NB>
inline void dger_strip(int m,
    const double * __restrict__ x,
    const double * __restrict__ ys, int incy,
    double * __restrict__ As, int lda)
{
    constexpr int MR = RB / 2;   // 128-bit row vectors per pass (RB checked in
                                 // dger_neon_kernel)

    float64x2_t yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; jj++)
        yb[jj] = vdupq_n_f64(ys[jj * incy]);

    int i = 0;

    // Main RB-row x NB-col tile (vfmsq: A -= y * x); each vx[] is reused across
    // the NB columns.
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

    // Row drain: 2 rows at a time (a no-op when RB == 2).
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

// Process the columns in descending jam widths (W, W/2, ... 1): run every full
// W-wide strip, then recurse on the < W remainder. Entered at the tile width
// JBS, so the top level is the main jammed loop and the lower levels drain the
// remainder while keeping x reuse. Each column is covered exactly once.
template<int RB, int W>
inline void dger_cols_cascade(int &j, int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    for (; j + W <= n; j += W) {
        dger_strip<RB, W>(m, x, &y[j * incy], incy, &A[j * lda], lda);
    }
    if constexpr (W > 1)   // recursion terminator: stop at width 1, never width 0
        dger_cols_cascade<RB, W / 2>(j, m, n, x, y, incy, A, lda);
}

// One peeled, jammed sweep over n columns that share a 16-byte alignment (caller
// guarantees lda is even). NEON loads/stores are 16 bytes wide and pair into
// 32-byte ldp/stp, so an 8-byte-misaligned base straddles a 16-byte (and, one
// pass in four, a cache-line) boundary -- a large Apple-Silicon penalty. Peel
// one leading row (a double is 8 bytes, restoring 16-byte alignment); with lda
// even this aligns every column, and x peels in lockstep so it aligns too.
template<int RB, int JBS>
inline void dger_aligned_sweep(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    if (m > 0 && (reinterpret_cast<std::uintptr_t>(A) & 0xF) != 0) {
        const double x0 = x[0];
        for (int jj = 0; jj < n; jj++) {
            A[jj * lda] -= x0 * y[jj * incy];
        }
        ++x;
        ++A;
        --m;
    }

    int j = 0;
    dger_cols_cascade<RB, JBS>(j, m, n, x, y, incy, A, lda);
}

// Rank-1 update  A -= x * y^T, register-tiled -- the LU trailing-submatrix update
// (LAPACK DGETF2 hard-wires alpha = -one), so the scale is fixed at -1. This is
// the NEON path; dger.hpp selects it per target and holds the scalar reference
// (dger_fallback_kernel).
//
//   RB  rows per pass (a multiple of 2; RB/2 128-bit row vectors).
//   JBS trailing columns jammed per pass. Keep JBS + RB/2 under the 32 AArch64
//       vector registers so yb[]/vx[] stay register-resident.
//
// x is the contiguous pivot column (incx == 1; a strided x would need a gather).
// y is read only as broadcast scalars, so incy is a free index scaling (the LU
// update passes the pivot row with incy = lda).
template<int RB, int JBS>
inline void dger_neon_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    // Tile validity is checked once here (the public entry) rather than in every
    // helper: RB rows must fill whole 128-bit vectors, and at least one column
    // must be jammed.
    static_assert(RB >= 2 && RB % 2 == 0,
        "NEON tile row count must be a positive multiple of 2 (2 doubles/vector)");
    static_assert(JBS >= 1, "tile must jam at least one column");

    // Alignment dispatch. Strips run fastest with every column base 16-byte
    // aligned; whether one sweep achieves that depends on lda:
    //   * lda even -> all columns share one alignment class; one peeled sweep
    //     aligns the block (the odd-panel-size case in the LU layout).
    //   * lda odd  -> adjacent columns alternate alignment, so jamming would
    //     leave half of every strip misaligned. Split by column parity into two
    //     stride-2*lda sub-sweeps (2*lda is even), each peeled independently --
    //     full jamming, every store aligned, at the cost of streaming x twice.
    if ((lda & 1) == 0) {
        dger_aligned_sweep<RB, JBS>(m, n, x, y, incy, A, lda);
    } else {
        const int ne = (n + 1) / 2;   // columns 0, 2, 4, ...
        const int no = n / 2;         // columns 1, 3, 5, ...
        dger_aligned_sweep<RB, JBS>(m, ne, x, y, 2 * incy, A, 2 * lda);
        dger_aligned_sweep<RB, JBS>(m, no, x, y + incy, 2 * incy, A + lda, 2 * lda);
    }
}

#endif // RECLU_DGER_NEON_HPP
