#ifndef RECLU_KERNELS_COMMON_HPP
#define RECLU_KERNELS_COMMON_HPP

// Common compile-time ISA detection, compiler hint macros, and shared
// strip-dispatch utilities for all C++ micro-kernels in src/kernels/.

#if defined(__ARM_NEON) && defined(__aarch64__)
#  define RECLU_ISA_NEON 1
#elif defined(__AVX2__) && defined(__FMA__)
#  define RECLU_ISA_AVX2 1
#else
#  define RECLU_ISA_SCALAR 1
#endif

// Full-unroll hint for small compile-time-bounded register-tile loops.
// "#pragma GCC unroll N" is honored by both GCC and Clang; N must be a literal.
#ifndef RECLU_FULL_UNROLL
#  if defined(__GNUC__) || defined(__clang__)
#    define RECLU_FULL_UNROLL _Pragma("GCC unroll 16")
#  else
#    define RECLU_FULL_UNROLL
#  endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define RECLU_LIKELY(x)       __builtin_expect(!!(x), 1)
#  define RECLU_UNLIKELY(x)     __builtin_expect(!!(x), 0)
#  define RECLU_RESTRICT        __restrict__
#  define RECLU_ALWAYS_INLINE   __attribute__((always_inline)) inline
#else
#  define RECLU_LIKELY(x)       (x)
#  define RECLU_UNLIKELY(x)     (x)
#  define RECLU_RESTRICT
#  define RECLU_ALWAYS_INLINE   inline
#endif

#include <cstddef>

// Compile-time strip width tag and 4 -> 2 -> 1 column-strip dispatcher shared
// across NEON and AVX2 rank-4 and LTRI micro-kernels. Marked always_inline so
// Clang/GCC never outline the lambda with a stack capture struct.
template <int W>
struct RecluStripW { static constexpr int value = W; };

template <typename Fn>
RECLU_ALWAYS_INLINE void for_each_strip_421(int n, Fn &&fn) {
    int j = 0;
    for (; j + 4 <= n; j += 4) fn(RecluStripW<4>{}, j);
    if (j + 2 <= n) { fn(RecluStripW<2>{}, j); j += 2; }
    if (j < n)      { fn(RecluStripW<1>{}, j); }
}

enum class LaswpDir { Forward, Reverse };

// Cache-blocked row interchanges (DLASWP-equivalent, JB = 32 columns).
template <LaswpDir Dir>
inline void laswp_inline(int np, const int * RECLU_RESTRICT ipiv,
                         double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (np <= 0 || ncol <= 0) return;

    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        auto swap_row = [&](int i) {
            const int ip = ipiv[i] - 1;
            if (ip == i) return;
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double tmp = c[i];
                c[i]  = c[ip];
                c[ip] = tmp;
            }
        };
        if constexpr (Dir == LaswpDir::Forward) {
            for (int i = 0; i < np; ++i) swap_row(i);
        } else {
            for (int i = np - 1; i >= 0; --i) swap_row(i);
        }
    }
}

// Register-only 4-row swap helper for panel_lu (0-based swap targets p0..p3).
// Taking p0..p3 by value avoids any address-taken stack array / stack canary
// and eliminates cross-TU calls to reclu_laswp inside the micro-panel loop.
inline void laswp_panel4_inline(int p0, int p1, int p2, int p3,
                                double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (ncol <= 0) return;
    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        if (p0 != 0) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[0]; c[0] = c[p0]; c[p0] = t;
            }
        }
        if (p1 != 1) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[1]; c[1] = c[p1]; c[p1] = t;
            }
        }
        if (p2 != 2) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[2]; c[2] = c[p2]; c[p2] = t;
            }
        }
        if (p3 != 3) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[3]; c[3] = c[p3]; c[p3] = t;
            }
        }
    }
}

// Register-only 1..3-row swap helper for the panel_lu remainder (jb < 4).
inline void laswp_panel_rem_inline(int jb, int p0, int p1, int p2,
                                   double * RECLU_RESTRICT A, std::ptrdiff_t lda, int ncol)
{
    if (ncol <= 0 || jb <= 0) return;
    constexpr int JB = 32;
    for (int j0 = 0; j0 < ncol; j0 += JB) {
        const int width = (ncol - j0 < JB) ? (ncol - j0) : JB;
        double *base = A + j0 * lda;
        if (p0 != 0) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[0]; c[0] = c[p0]; c[p0] = t;
            }
        }
        if (jb >= 2 && p1 != 1) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[1]; c[1] = c[p1]; c[p1] = t;
            }
        }
        if (jb >= 3 && p2 != 2) {
            for (int jj = 0; jj < width; ++jj) {
                double *c = base + jj * lda;
                const double t = c[2]; c[2] = c[p2]; c[p2] = t;
            }
        }
    }
}

#endif // RECLU_KERNELS_COMMON_HPP
