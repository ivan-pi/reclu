#ifndef RECLU_DGER_AVX2_HPP
#define RECLU_DGER_AVX2_HPP

// Register-tiled rank-1 update (BLAS DGER) micro-kernel, AVX2/FMA-vectorized.
//
// x86-64 counterpart of dger_neon.hpp: it exposes the same header-only
// daxpy_c / dger_kernel API, so the architecture-opaque dispatch header
// dger.hpp and the bench_kernels micro-benchmark consume either header
// interchangeably. When AVX2+FMA are not available the SIMD bodies are compiled
// out and the kernel degrades to a portable scalar fallback (the same shape
// dger_neon.hpp takes off NEON), so this header also serves as the scalar path
// for non-NEON targets. src/dger.cpp instantiates the production tile and
// exports it as the stable C ABI symbol `dger_c`.
//
// The `vec_rem` template flag selects how the < 4-row tail of each column block
// is handled: when true, a single masked AVX2 pass (maskload/fnmadd/maskstore);
// when false, a scalar cleanup loop. It is a compile-time `if constexpr` switch
// so only the chosen tail is emitted, and it has no effect on the non-AVX2
// scalar fallback. NEON (dger_neon.hpp) has no such knob, so callers shared with
// the NEON path must rely on the default.

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define RECLU_DGER_AVX2 1
#endif

// daxpy: y += alpha * x. See dger_kernel for the `vec_rem` tail-handling flag.
template<bool vec_rem = false>
inline void daxpy_c(int n, double alpha,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    if (alpha == 0.0) return;
    int i = 0;

#ifdef RECLU_DGER_AVX2
    const __m256d v_alpha = _mm256_set1_pd(alpha);

    for (; i + 4 <= n; i += 4) {
        __m256d vx = _mm256_loadu_pd(&x[i]);
        __m256d vy = _mm256_loadu_pd(&y[i]);
        vy = _mm256_fmadd_pd(v_alpha, vx, vy);   // y += alpha * x
        _mm256_storeu_pd(&y[i], vy);
    }

    if constexpr (vec_rem) {
        // Masked remainder: the < 4 trailing elements in one masked pass.
        const int rem = n - i;
        if (rem > 0) {
            const __m256i mask = _mm256_cmpgt_epi64(
                _mm256_setr_epi64x(rem, rem - 1, rem - 2, rem - 3),
                _mm256_setzero_si256());
            __m256d vx = _mm256_maskload_pd(&x[i], mask);
            __m256d vy = _mm256_maskload_pd(&y[i], mask);
            vy = _mm256_fmadd_pd(v_alpha, vx, vy);
            _mm256_maskstore_pd(&y[i], mask, vy);
        }
        return;
    }
#endif

    // Scalar remainder (vec_rem == false, or the non-AVX2 fallback).
    for (; i < n; i++)
        y[i] += alpha * x[i];
}

// Rank-1 update  A -= x * y^T, register-tiled. This is the LU trailing-submatrix
// update (LAPACK DGETF2 hard-wires alpha = -one in its DGER call), so the scale
// factor is fixed at -1 rather than a DGER-style alpha argument.
//
//   RB  rows processed per pass. A multiple of 4, since a 256-bit AVX2 vector
//       holds 4 doubles; RB/4 row vectors are loaded per pass, each reused
//       across the JBS columns.
//   JBS number of trailing columns jammed per pass. The JBS row-k multipliers
//       stay in registers; (RB/4)*JBS independent FMAs per pass hide FMA latency.
//   vec_rem  when true, handle the < 4-row tail with a single masked pass
//       (maskload/fnmadd/maskstore); when false, with a scalar cleanup loop.
//       Compile-time `if constexpr`, so only one tail is emitted.
//
// x is contiguous (length m, incx == 1): it feeds the vectorized column loads,
// so a non-unit stride there would need a gather and is not supported -- in an
// LU factorization x is the pivot column, which is contiguous. y (length n) is
// consumed only as broadcast scalars, so a non-unit stride incy is just an
// index scaling with no SIMD cost; the LU trailing update passes the pivot row
// with incy = lda to avoid copying it contiguous.
//
// Keep JBS + RB/4 well under the 16 AVX2 (x86-64) vector registers so the ay[]/
// vx[] arrays stay register-resident (verify in the asm; a stack spill negates
// the tiling). RB == 4 reproduces the single-row-vector kernel.
template<int RB, int JBS, bool vec_rem = false>
inline void dger_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    static_assert(RB >= 4 && RB % 4 == 0,
        "AVX2 tile row count must be a positive multiple of 4 (4 doubles/vector)");
    constexpr int MR = RB / 4;   // 256-bit row vectors handled per main-loop pass
    int j = 0;

#ifdef RECLU_DGER_AVX2
#define matA(i, j) A[(i) + (j) * lda]

    for (; j + (JBS - 1) < n; j += JBS) {
        __m256d ay[JBS];
        for (int jj = 0; jj < JBS; jj++)
            ay[jj] = _mm256_set1_pd(y[(j + jj) * incy]);

        int i = 0;

        // Main MR x JBS micro-tile (fnmadd: A -= y * x).
        for (; i + (RB - 1) < m; i += RB) {
            __m256d vx[MR];
            for (int ii = 0; ii < MR; ii++)
                vx[ii] = _mm256_loadu_pd(&x[i + 4 * ii]);
            for (int jj = 0; jj < JBS; jj++) {
                for (int ii = 0; ii < MR; ii++) {
                    __m256d va = _mm256_loadu_pd(&matA(i + 4 * ii, j + jj));
                    va = _mm256_fnmadd_pd(ay[jj], vx[ii], va);   // A -= y * x
                    _mm256_storeu_pd(&matA(i + 4 * ii, j + jj), va);
                }
            }
        }

        // Row remainder: full 256-bit vectors (4 rows) at a time, draining down
        // to the last < 4 rows.
        for (; i + 4 <= m; i += 4) {
            __m256d vx = _mm256_loadu_pd(&x[i]);
            for (int jj = 0; jj < JBS; jj++) {
                __m256d va = _mm256_loadu_pd(&matA(i, j + jj));
                va = _mm256_fnmadd_pd(ay[jj], vx, va);
                _mm256_storeu_pd(&matA(i, j + jj), va);
            }
        }

        if constexpr (vec_rem) {
            // Masked tail: the < 4 trailing rows in one masked pass. The mask
            // sets the first `rem` of the 4 lanes -- e.g. rem = 3 gives
            // (3,2,1,0) > 0 = (T,T,T,F) -- so the load/FMA/store touch only
            // valid rows; maskstore leaves the bytes beyond row m untouched.
            const int rem = m - i;
            if (rem > 0) {
                const __m256i mask = _mm256_cmpgt_epi64(
                    _mm256_setr_epi64x(rem, rem - 1, rem - 2, rem - 3),
                    _mm256_setzero_si256());
                const __m256d vx = _mm256_maskload_pd(&x[i], mask);
                for (int jj = 0; jj < JBS; jj++) {
                    __m256d va = _mm256_maskload_pd(&matA(i, j + jj), mask);
                    va = _mm256_fnmadd_pd(ay[jj], vx, va);
                    _mm256_maskstore_pd(&matA(i, j + jj), mask, va);
                }
            }
        } else {
            // Scalar tail: the < 4 trailing rows.
            for (; i < m; i++)
                for (int jj = 0; jj < JBS; jj++)
                    matA(i, j + jj) -= y[(j + jj) * incy] * x[i];
        }
    }
#undef matA
#endif

    // Column remainder: < JBS trailing columns left, one axpy each. Also the
    // sole path on non-AVX2 targets (j is still 0 here).
    for (; j < n; j++)
        daxpy_c<vec_rem>(m, -y[j * incy], x, &A[j * lda]);
}

#endif // RECLU_DGER_AVX2_HPP
