#ifndef RECLU_DGER_NEON_HPP
#define RECLU_DGER_NEON_HPP

// Register-tiled rank-1 update (BLAS DGER) micro-kernel, NEON-vectorized.
//
// The kernel is a header-only template so callers (and the micro-benchmark in
// benchmarks/bench_kernels.cpp) can instantiate arbitrary <RB, JBS> tiles and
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
//   * Columns: dger_cols_cascade runs the columns in descending jam widths
//     (JBS, JBS/2, ... 1), so the < JBS leftover keeps as much pivot-column
//     reuse as possible instead of dropping straight to single columns; every
//     width reuses the same row vectorization (no separate daxpy row tiers).
//   * Rows: a NEON double vector holds 2 lanes, so after the 2-wide row loop at
//     most ONE row remains -- a single scalar iteration, not a multi-tier drain.

#include <cstdint>   // std::uintptr_t (alignment peel in dger_kernel)

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// Full-unroll hint for the small, compile-time-bounded RB/NB tile loops.
// "#pragma GCC unroll N" is honored by both GCC and Clang, so one literal count
// (>= the largest tile dimension instantiated) fully unrolls these constant-trip
// loops on either compiler. This keeps a single portable hint -- no per-compiler
// #if -- and, importantly, stops GCC from depending on the -O3 unroll heuristics
// for the tile (it previously had no hint at all here). The count must be a
// literal, not a template-parameter count, hence a fixed 16 rather than RB/NB.
#define RECLU_FULL_UNROLL _Pragma("GCC unroll 16")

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
// (yb[]) and, in the tiled body, the RB/2 x-vectors (vx[]) stay register-resident.
//
//   RB  rows processed per main-loop pass. A multiple of 2, since a NEON double
//       vector holds 2 lanes; RB/2 128-bit row vectors are held per pass.
//   NB  number of jammed columns. Each vx[] load is reused across all NB
//       columns, so jamming amortizes the pivot-column load traffic -- the one
//       reuse a rank-1 update offers (A itself has none).
//
// Row coverage is exact and single-touch: the RB-row tile drains into a 2-row
// loop, leaving at most one scalar row (a NEON double vector is 2 lanes wide).
template<int RB, int NB>
inline void dger_strip(int m,
    const double * __restrict__ x,
    const double * __restrict__ ys, int incy,
    double * __restrict__ As, int lda)
{
    static_assert(RB >= 2 && RB % 2 == 0,
        "NEON tile row count must be a positive multiple of 2 (2 doubles/vector)");
    constexpr int MR = RB / 2;   // 128-bit row vectors handled per main-loop pass

    // Broadcast the NB pivot-row entries once for the whole strip.
    float64x2_t yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; jj++)
        yb[jj] = vdupq_n_f64(ys[jj * incy]);

    int i = 0;

    // Main RB-row x NB-col tile: RB rows per pass, all NB columns jammed (vfmsq:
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

    // Row drain: one 128-bit vector (2 rows) at a time. For RB == 2 this is the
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

// Sweep the columns in descending power-of-two jam widths (W, W/2, ... 1): run
// every full W-wide register-tiled strip, then recurse on the < W remainder.
// Entered at the tile width JBS, so the first level is the main jammed loop and
// each lower level drains a strictly smaller remainder (after a W-wide pass the
// leftover is provably in [0, W)). Every surviving column still amortizes its
// pivot-column (x) loads across a 2..W-wide strip rather than falling to a bare
// single-column path. Recurses at compile time; j advances past every column
// exactly once, so coverage stays single-touch (required for a -= update).
template<int RB, int W>
inline void dger_cols_cascade(int &j, int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    static_assert(W >= 1, "jam width must be positive");
    for (; j + W <= n; j += W)
        dger_strip<RB, W>(m, x, &y[j * incy], incy, &A[j * lda], lda);
    if constexpr (W > 1)   // recursion terminator: stop at width 1, never width 0
        dger_cols_cascade<RB, W / 2>(j, m, n, x, y, incy, A, lda);
}

// One peeled, jammed sweep over n columns whose bases all share the same 16-byte
// alignment (the caller guarantees the column stride lda preserves alignment,
// i.e. lda is even). The NEON loads/stores are 16 bytes wide (and pair into
// 32-byte ldp/stp), so an 8-byte-misaligned base makes every one straddle a
// 16-byte (and, one pass in four, a 64-byte cache line) boundary -- a large
// penalty on Apple Silicon. Peel the single leading row -- doubles are 8 bytes,
// so one row shifts the base by 8 and restores 16-byte alignment -- then run the
// vectorized strips from there. With lda even this aligns every column at once;
// x (the contiguous pivot column) peels in lockstep, so it lands aligned too.
template<int RB, int JBS>
inline void dger_aligned_sweep(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    static_assert(JBS >= 1, "tile must jam at least one column");

    if (m > 0 && (reinterpret_cast<std::uintptr_t>(A) & 0xF) != 0) {
        const double x0 = x[0];
        for (int jj = 0; jj < n; jj++)
            A[jj * lda] -= x0 * y[jj * incy];
        ++x;
        ++A;
        --m;
    }

    // One cascade from the full tile width down to single columns: the JBS-wide
    // level is the main jammed loop, the lower levels drain the < JBS remainder.
    int j = 0;
    dger_cols_cascade<RB, JBS>(j, m, n, x, y, incy, A, lda);
}
#endif // __ARM_NEON

// Rank-1 update  A -= x * y^T, register-tiled. This is the LU trailing-submatrix
// update (LAPACK DGETF2 hard-wires alpha = -one in its DGER call), so the scale
// factor is fixed at -1 rather than a DGER-style alpha argument.
//
//   RB  rows processed per pass (a multiple of 2; RB/2 128-bit row vectors).
//   JBS number of trailing columns jammed per pass (the strip width). Larger
//       JBS amortizes more pivot-column (x) load traffic but widens the column
//       remainder; keep JBS + RB/2 under the 32 AArch64 vector registers so the
//       yb[]/vx[] arrays stay register-resident (verify in the asm).
//
// x is contiguous (length m, incx == 1): it feeds the vectorized column loads,
// so a non-unit stride there would need a gather and is not supported -- in an
// LU factorization x is the pivot column, which is contiguous. y (length n) is
// consumed only as broadcast scalars, so a non-unit stride incy is just an
// index scaling with no SIMD cost; the LU trailing update passes the pivot row
// with incy = lda to avoid copying it contiguous.
template<int RB, int JBS>
inline void dger_kernel(
    int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
#ifdef __ARM_NEON
    // Alignment dispatch. The vectorized strips run fastest when every column
    // base is 16-byte aligned (see dger_aligned_sweep). Whether that is
    // achievable in one sweep depends on the column stride lda:
    //
    //   * lda even -> all columns share one alignment class, so a single peeled
    //     sweep aligns the whole block. In the LU trailing layout this is the
    //     odd-panel-size case.
    //   * lda odd  -> adjacent columns alternate 16-byte alignment, so jamming
    //     them together would leave half of every strip misaligned (the residual
    //     even/odd-panel sawtooth). Split the columns by index parity into two
    //     stride-(2*lda) sub-sweeps: 2*lda is even, so each sub-sweep has a
    //     single alignment class and is peeled independently. This keeps full
    //     column jamming and aligns every store, at the cost of streaming the
    //     pivot column x twice (it is small and stays hot in L1).
    if ((lda & 1) == 0) {
        dger_aligned_sweep<RB, JBS>(m, n, x, y, incy, A, lda);
    } else {
        const int ne = (n + 1) / 2;   // columns 0, 2, 4, ...
        const int no = n / 2;         // columns 1, 3, 5, ...
        dger_aligned_sweep<RB, JBS>(m, ne, x, y, 2 * incy, A, 2 * lda);
        dger_aligned_sweep<RB, JBS>(m, no, x, y + incy, 2 * incy, A + lda, 2 * lda);
    }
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
