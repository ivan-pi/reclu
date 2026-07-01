#ifndef RECLU_DGER_AVX2_HPP
#define RECLU_DGER_AVX2_HPP

// Register-tiled rank-1 update (BLAS DGER) micro-kernel, AVX2/FMA-vectorized --
// the x86-64-v3 counterpart of dger_neon.hpp, exposing dger_avx2_kernel<RB, JBS,
// vec_rem>. Same shape as the NEON kernel: a fixed-width column strip
// (dger_strip) sweeps the row dimension register-tiled, and dger_cols_cascade
// drains the < JBS column remainder in descending jam widths (JBS, JBS/2, ... 1)
// so each leftover column keeps its pivot-column (x) reuse. dger.hpp includes
// this only on an AVX2+FMA target and otherwise uses its own dger_fallback_kernel,
// so this file is purely the AVX2 path; src/dger.cpp exports the production tile
// as the stable C ABI symbol `dger_c`.
//
// Unlike the NEON path this does NOT do the 16-byte alignment peel / odd-lda
// column split: unaligned AVX2 loads/stores are cheap on x86-64-v3, and the
// benefit here is unmeasured.
//
// The `vec_rem` flag selects the < 4-row tail: true = one masked AVX2 pass
// (maskload/fnmadd/maskstore), false = a scalar cleanup loop. Compile-time
// `if constexpr`, so only the chosen tail is emitted.

// Included only on an AVX2+FMA target (dger.hpp guards it), so it depends on
// <immintrin.h> unconditionally; other targets use dger.hpp's fallback instead.
#include <immintrin.h>

// Full-unroll hint for the small, compile-time-bounded tile loops (same macro as
// dger_neon.hpp). "#pragma GCC unroll N" is honored by both GCC and Clang; the
// count must be a literal, so a fixed 16 (>= the largest tile dimension used).
#ifndef RECLU_FULL_UNROLL
#define RECLU_FULL_UNROLL _Pragma("GCC unroll 16")
#endif

// Rank-1 update of an NB-column strip: As -= x * ys^T, with As the strip's first
// column (stride lda) and ys its first pivot-row entry (stride incy).
//
//   RB  rows per main-loop pass; a multiple of 4 (RB/4 256-bit row vectors).
//   NB  jammed columns. Each x-vector load is reused across all NB columns --
//       the one reuse a rank-1 update offers (A itself has none).
//   vec_rem  < 4-row tail: true = one masked AVX2 pass, false = a scalar loop.
//
// Row coverage is single-touch: the RB-row tile drains to a 4-row loop, then the
// < 4-row tail.
template<int RB, int NB, bool vec_rem>
inline void dger_strip(int m,
    const double * __restrict__ x,
    const double * __restrict__ ys, int incy,
    double * __restrict__ As, int lda)
{
    constexpr int MR = RB / 4;   // 256-bit row vectors per pass (RB checked in
                                 // dger_avx2_kernel)

    __m256d yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; jj++)
        yb[jj] = _mm256_set1_pd(ys[jj * incy]);

    int i = 0;   // row index

    // Main RB-row x NB-col tile (fnmadd: A -= y * x); each vx[] is reused across
    // the NB columns.
    for (; i + RB <= m; i += RB) {
        __m256d vx[MR];
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < MR; ii++)
            vx[ii] = _mm256_loadu_pd(&x[i + 4 * ii]);

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; jj++) {
            double * __restrict__ c = As + jj * lda;
            RECLU_FULL_UNROLL
            for (int ii = 0; ii < MR; ii++) {
                __m256d va = _mm256_loadu_pd(&c[i + 4 * ii]);
                va = _mm256_fnmadd_pd(yb[jj], vx[ii], va);
                _mm256_storeu_pd(&c[i + 4 * ii], va);
            }
        }
    }

    // Row drain: one 256-bit vector (4 rows) at a time (a no-op when RB == 4).
    for (; i + 4 <= m; i += 4) {
        __m256d vx = _mm256_loadu_pd(&x[i]);
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; jj++) {
            double * __restrict__ c = As + jj * lda;
            __m256d va = _mm256_loadu_pd(&c[i]);
            va = _mm256_fnmadd_pd(yb[jj], vx, va);
            _mm256_storeu_pd(&c[i], va);
        }
    }

    // Row tail: < 4 rows left.
    if constexpr (vec_rem) {
        // One masked pass. The mask sets the first `rem` of 4 lanes -- e.g.
        // rem = 3 gives (3,2,1,0) > 0 = (T,T,T,F) -- so the load/FMA/store touch
        // only valid rows; maskstore leaves bytes beyond row m untouched.
        const int rem = m - i;
        if (rem > 0) {
            const __m256i mask = _mm256_cmpgt_epi64(
                _mm256_setr_epi64x(rem, rem - 1, rem - 2, rem - 3),
                _mm256_setzero_si256());
            const __m256d vx = _mm256_maskload_pd(&x[i], mask);
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; jj++) {
                double * __restrict__ c = As + jj * lda;
                __m256d va = _mm256_maskload_pd(&c[i], mask);
                va = _mm256_fnmadd_pd(yb[jj], vx, va);
                _mm256_maskstore_pd(&c[i], mask, va);
            }
        }
    } else {
        // Scalar tail: at most 3 rows.
        for (; i < m; i++) {
            const double xi = x[i];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; jj++)
                As[i + jj * lda] -= ys[jj * incy] * xi;
        }
    }
}

// Process the columns in descending jam widths (W, W/2, ... 1): run every full
// W-wide strip, then recurse on the < W remainder. Entered at the tile width JBS,
// so the top level is the main jammed loop and lower levels drain the remainder
// while keeping x reuse. Each column is covered exactly once.
template<int RB, int W, bool vec_rem>
inline void dger_cols_cascade(int &j, int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    for (; j + W <= n; j += W) {
        dger_strip<RB, W, vec_rem>(m, x, &y[j * incy], incy, &A[j * lda], lda);
    }
    if constexpr (W > 1)   // recursion terminator: stop at width 1, never width 0
        dger_cols_cascade<RB, W / 2, vec_rem>(j, m, n, x, y, incy, A, lda);
}

// Rank-1 update  A -= x * y^T, register-tiled -- the LU trailing-submatrix update
// (LAPACK DGETF2 hard-wires alpha = -one), so the scale is fixed at -1. This is
// the AVX2 path; dger.hpp selects it per target and holds the scalar reference
// (dger_fallback_kernel).
//
//   RB  rows per pass (a multiple of 4; RB/4 256-bit row vectors).
//   JBS trailing columns jammed per pass. Keep JBS + RB/4 under the 16 x86-64
//       vector registers so yb[]/vx[] stay register-resident.
//   vec_rem  < 4-row tail: true (default) = one masked AVX2 pass, false = a
//       scalar loop.
//
// x is the contiguous pivot column (incx == 1; a strided x would need a gather).
// y is read only as broadcast scalars, so incy is a free index scaling (the LU
// update passes the pivot row with incy = lda).
template<int RB, int JBS, bool vec_rem = true>
inline void dger_avx2_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    // Tile validity is checked once here (the public entry) rather than in every
    // helper: RB rows must fill whole 256-bit vectors, and at least one column
    // must be jammed.
    static_assert(RB >= 4 && RB % 4 == 0,
        "AVX2 tile row count must be a positive multiple of 4 (4 doubles/vector)");
    static_assert(JBS >= 1, "tile must jam at least one column");

    int j = 0;   // column block index (advanced by the cascade)
    dger_cols_cascade<RB, JBS, vec_rem>(j, m, n, x, y, incy, A, lda);
}

#endif // RECLU_DGER_AVX2_HPP
