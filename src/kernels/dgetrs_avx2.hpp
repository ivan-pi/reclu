#ifndef RECLU_DGETRS_AVX2_HPP
#define RECLU_DGETRS_AVX2_HPP

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"

#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <limits>
#include <vector>

// x86-64 AVX2/FMA SIMD LU triangular solve (DGETRS):
//   * Upfront vectorized reciprocal diagonal inv[k] = 1.0 / U(k, k)
//   * TRANS='N': 4-pivot blocked solve_1 + RHS-in-SIMD-lanes (W = 8, 4)
//   * TRANS='T'/'C': contiguous-column AVX2 dot products jammed across W = 4, 2, 1 RHS.

inline bool dgetrs_diag_recip_avx2(int n, const double * RECLU_RESTRICT A, int lda,
                                   double * RECLU_RESTRICT inv)
{
    constexpr double sfmin = std::numeric_limits<double>::min();
    const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(lda) + 1;
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d vsf = _mm256_set1_pd(sfmin);
    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    int all_ok = 1;

    int k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256d v = _mm256_set_pd(
            A[static_cast<std::ptrdiff_t>(k + 3) * step],
            A[static_cast<std::ptrdiff_t>(k + 2) * step],
            A[static_cast<std::ptrdiff_t>(k + 1) * step],
            A[static_cast<std::ptrdiff_t>(k + 0) * step]);
        __m256d r = _mm256_div_pd(one, v);
        __m256d av = _mm256_andnot_pd(sign_bit, v);
        __m256d ar = _mm256_andnot_pd(sign_bit, r);
        __m256d ok = _mm256_and_pd(_mm256_cmp_pd(av, vsf, _CMP_GE_OQ),
                                   _mm256_cmp_pd(ar, vsf, _CMP_GE_OQ));
        if (RECLU_UNLIKELY(_mm256_movemask_pd(ok) != 0xF)) {
            all_ok = 0;
        }
        _mm256_storeu_pd(inv + k, r);
    }
    for (; k < n; ++k) {
        const double d = A[static_cast<std::ptrdiff_t>(k) * step];
        const double r = 1.0 / d;
        if (RECLU_UNLIKELY(!(std::fabs(d) >= sfmin && std::fabs(r) >= sfmin))) all_ok = 0;
        inv[k] = r;
    }
    return all_ok != 0;
}

inline void dgetrs_stream4_1rhs_avx2(double * RECLU_RESTRICT x,
                                     const double * RECLU_RESTRICT c0,
                                     const double * RECLU_RESTRICT c1,
                                     const double * RECLU_RESTRICT c2,
                                     const double * RECLU_RESTRICT c3,
                                     double x0, double x1, double x2, double x3,
                                     int r0, int r1)
{
    const __m256d u0 = _mm256_set1_pd(x0);
    const __m256d u1 = _mm256_set1_pd(x1);
    const __m256d u2 = _mm256_set1_pd(x2);
    const __m256d u3 = _mm256_set1_pd(x3);
    int i = r0;
    for (; i + 8 <= r1; i += 8) {
        __m256d a0 = _mm256_loadu_pd(x + i + 0);
        __m256d a1 = _mm256_loadu_pd(x + i + 4);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c0 + i + 0), u0, a0);
        a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(c0 + i + 4), u0, a1);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c1 + i + 0), u1, a0);
        a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(c1 + i + 4), u1, a1);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c2 + i + 0), u2, a0);
        a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(c2 + i + 4), u2, a1);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c3 + i + 0), u3, a0);
        a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(c3 + i + 4), u3, a1);
        _mm256_storeu_pd(x + i + 0, a0);
        _mm256_storeu_pd(x + i + 4, a1);
    }
    for (; i + 4 <= r1; i += 4) {
        __m256d a0 = _mm256_loadu_pd(x + i);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c0 + i), u0, a0);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c1 + i), u1, a0);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c2 + i), u2, a0);
        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(c3 + i), u3, a0);
        _mm256_storeu_pd(x + i, a0);
    }
    for (; i < r1; ++i) {
        x[i] -= c0[i] * x0 + c1[i] * x1 + c2[i] * x2 + c3[i] * x3;
    }
}

inline void dgetrs_solve_1_avx2(int n, const double * RECLU_RESTRICT A, int lda,
                                const int * RECLU_RESTRICT ipiv,
                                const double * RECLU_RESTRICT inv,
                                double * RECLU_RESTRICT x)
{
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    auto col = [&](int k) -> const double * { return A + static_cast<std::ptrdiff_t>(k) * ld; };

    for (int i = 0; i < n; ++i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) { const double t = x[i]; x[i] = x[ip]; x[ip] = t; }
    }

    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        const double x0 = x[kb + 0];
        const double x1 = x[kb + 1] - c0[kb + 1] * x0;
        const double x2 = x[kb + 2] - c0[kb + 2] * x0 - c1[kb + 2] * x1;
        const double x3 = x[kb + 3] - c0[kb + 3] * x0 - c1[kb + 3] * x1 - c2[kb + 3] * x2;
        x[kb + 1] = x1; x[kb + 2] = x2; x[kb + 3] = x3;
        if (kb + 4 < n) {
            dgetrs_stream4_1rhs_avx2(x, c0, c1, c2, c3, x0, x1, x2, x3, kb + 4, n);
        }
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        const double xk = x[k];
        for (int i = k + 1; i < n; ++i) x[i] -= ck[i] * xk;
    }

    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            const double xk = x[k] * inv[k];
            x[k] = xk;
            for (int i = 0; i < k; ++i) x[i] -= ck[i] * xk;
        }
        ktop = kb0;
    }

    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double *c0 = col(k0 + 0), *c1 = col(k0 + 1),
                     *c2 = col(k0 + 2), *c3 = col(k0 + 3);
        const double x3 = x[k0 + 3] * inv[k0 + 3];
        const double x2 = (x[k0 + 2] - c3[k0 + 2] * x3) * inv[k0 + 2];
        const double x1 = (x[k0 + 1] - c3[k0 + 1] * x3 - c2[k0 + 1] * x2) * inv[k0 + 1];
        const double x0 = (x[k0 + 0] - c3[k0 + 0] * x3 - c2[k0 + 0] * x2 - c1[k0 + 0] * x1) * inv[k0 + 0];
        x[k0 + 0] = x0; x[k0 + 1] = x1; x[k0 + 2] = x2; x[k0 + 3] = x3;
        if (k0 > 0) {
            dgetrs_stream4_1rhs_avx2(x, c0, c1, c2, c3, x0, x1, x2, x3, 0, k0);
        }
    }
}

template<int G>
inline void dgetrs_stream4_lanes_avx2(double * RECLU_RESTRICT X,
                                      const double * RECLU_RESTRICT c0,
                                      const double * RECLU_RESTRICT c1,
                                      const double * RECLU_RESTRICT c2,
                                      const double * RECLU_RESTRICT c3,
                                      const __m256d xk[4][G],
                                      int r0, int r1)
{
    constexpr int W = 4 * G;
    for (int i = r0; i < r1; ++i) {
        const __m256d f0 = _mm256_broadcast_sd(c0 + i);
        const __m256d f1 = _mm256_broadcast_sd(c1 + i);
        const __m256d f2 = _mm256_broadcast_sd(c2 + i);
        const __m256d f3 = _mm256_broadcast_sd(c3 + i);
        double * RECLU_RESTRICT xi = X + static_cast<std::ptrdiff_t>(i) * W;
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            __m256d v = _mm256_loadu_pd(xi + 4 * g);
            v = _mm256_fnmadd_pd(f0, xk[0][g], v);
            v = _mm256_fnmadd_pd(f1, xk[1][g], v);
            v = _mm256_fnmadd_pd(f2, xk[2][g], v);
            v = _mm256_fnmadd_pd(f3, xk[3][g], v);
            _mm256_storeu_pd(xi + 4 * g, v);
        }
    }
}

template<int G>
inline void dgetrs_solve_lanes_avx2(int n, const double * RECLU_RESTRICT A, int lda,
                                    const int * RECLU_RESTRICT ipiv,
                                    const double * RECLU_RESTRICT inv,
                                    double * RECLU_RESTRICT B, int ldb,
                                    double * RECLU_RESTRICT X)
{
    constexpr int W = 4 * G;
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    auto col = [&](int k) -> const double * { return A + static_cast<std::ptrdiff_t>(k) * ld; };
    auto row = [&](int i) -> double * { return X + static_cast<std::ptrdiff_t>(i) * W; };

    for (int i = 0; i < n; ++i) {
        double *dst = row(i);
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) dst[r] = B[i + static_cast<std::ptrdiff_t>(r) * ldb];
    }

    for (int i = 0; i < n; ++i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) {
            double *r1 = row(i), *r2 = row(ip);
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                __m256d a = _mm256_loadu_pd(r1 + 4 * g);
                __m256d b = _mm256_loadu_pd(r2 + 4 * g);
                _mm256_storeu_pd(r1 + 4 * g, b);
                _mm256_storeu_pd(r2 + 4 * g, a);
            }
        }
    }

    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        __m256d xk[4][G];
        const __m256d l10 = _mm256_broadcast_sd(c0 + kb + 1);
        const __m256d l20 = _mm256_broadcast_sd(c0 + kb + 2);
        const __m256d l21 = _mm256_broadcast_sd(c1 + kb + 2);
        const __m256d l30 = _mm256_broadcast_sd(c0 + kb + 3);
        const __m256d l31 = _mm256_broadcast_sd(c1 + kb + 3);
        const __m256d l32 = _mm256_broadcast_sd(c2 + kb + 3);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            __m256d v0 = _mm256_loadu_pd(row(kb + 0) + 4 * g);
            __m256d v1 = _mm256_loadu_pd(row(kb + 1) + 4 * g);
            __m256d v2 = _mm256_loadu_pd(row(kb + 2) + 4 * g);
            __m256d v3 = _mm256_loadu_pd(row(kb + 3) + 4 * g);

            v1 = _mm256_fnmadd_pd(l10, v0, v1);
            v2 = _mm256_fnmadd_pd(l20, v0, v2);
            v2 = _mm256_fnmadd_pd(l21, v1, v2);
            v3 = _mm256_fnmadd_pd(l30, v0, v3);
            v3 = _mm256_fnmadd_pd(l31, v1, v3);
            v3 = _mm256_fnmadd_pd(l32, v2, v3);

            _mm256_storeu_pd(row(kb + 1) + 4 * g, v1);
            _mm256_storeu_pd(row(kb + 2) + 4 * g, v2);
            _mm256_storeu_pd(row(kb + 3) + 4 * g, v3);
            xk[0][g] = v0; xk[1][g] = v1; xk[2][g] = v2; xk[3][g] = v3;
        }
        if (kb + 4 < n) {
            dgetrs_stream4_lanes_avx2<G>(X, c0, c1, c2, c3, xk, kb + 4, n);
        }
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        for (int i = k + 1; i < n; ++i) {
            const __m256d f = _mm256_broadcast_sd(ck + i);
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                __m256d vi = _mm256_loadu_pd(row(i) + 4 * g);
                __m256d vk = _mm256_loadu_pd(row(k) + 4 * g);
                _mm256_storeu_pd(row(i) + 4 * g, _mm256_fnmadd_pd(f, vk, vi));
            }
        }
    }

    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            const __m256d ik = _mm256_broadcast_sd(inv + k);
            __m256d vk[G];
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                vk[g] = _mm256_mul_pd(_mm256_loadu_pd(row(k) + 4 * g), ik);
                _mm256_storeu_pd(row(k) + 4 * g, vk[g]);
            }
            for (int i = 0; i < k; ++i) {
                const __m256d f = _mm256_broadcast_sd(ck + i);
                RECLU_FULL_UNROLL
                for (int g = 0; g < G; ++g) {
                    __m256d vi = _mm256_loadu_pd(row(i) + 4 * g);
                    _mm256_storeu_pd(row(i) + 4 * g, _mm256_fnmadd_pd(f, vk[g], vi));
                }
            }
        }
        ktop = kb0;
    }

    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double *c0 = col(k0 + 0), *c1 = col(k0 + 1),
                     *c2 = col(k0 + 2), *c3 = col(k0 + 3);
        __m256d xk[4][G];
        const __m256d i3 = _mm256_broadcast_sd(inv + k0 + 3);
        const __m256d i2 = _mm256_broadcast_sd(inv + k0 + 2);
        const __m256d i1 = _mm256_broadcast_sd(inv + k0 + 1);
        const __m256d i0 = _mm256_broadcast_sd(inv + k0 + 0);

        const __m256d u23 = _mm256_broadcast_sd(c3 + k0 + 2);
        const __m256d u13 = _mm256_broadcast_sd(c3 + k0 + 1);
        const __m256d u12 = _mm256_broadcast_sd(c2 + k0 + 1);
        const __m256d u03 = _mm256_broadcast_sd(c3 + k0 + 0);
        const __m256d u02 = _mm256_broadcast_sd(c2 + k0 + 0);
        const __m256d u01 = _mm256_broadcast_sd(c1 + k0 + 0);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            __m256d v3 = _mm256_mul_pd(_mm256_loadu_pd(row(k0 + 3) + 4 * g), i3);
            __m256d v2 = _mm256_mul_pd(_mm256_fnmadd_pd(u23, v3, _mm256_loadu_pd(row(k0 + 2) + 4 * g)), i2);
            __m256d v1 = _mm256_loadu_pd(row(k0 + 1) + 4 * g);
            v1 = _mm256_fnmadd_pd(u13, v3, v1);
            v1 = _mm256_fnmadd_pd(u12, v2, v1);
            v1 = _mm256_mul_pd(v1, i1);
            __m256d v0 = _mm256_loadu_pd(row(k0 + 0) + 4 * g);
            v0 = _mm256_fnmadd_pd(u03, v3, v0);
            v0 = _mm256_fnmadd_pd(u02, v2, v0);
            v0 = _mm256_fnmadd_pd(u01, v1, v0);
            v0 = _mm256_mul_pd(v0, i0);

            _mm256_storeu_pd(row(k0 + 0) + 4 * g, v0);
            _mm256_storeu_pd(row(k0 + 1) + 4 * g, v1);
            _mm256_storeu_pd(row(k0 + 2) + 4 * g, v2);
            _mm256_storeu_pd(row(k0 + 3) + 4 * g, v3);
            xk[0][g] = v0; xk[1][g] = v1; xk[2][g] = v2; xk[3][g] = v3;
        }
        if (k0 > 0) {
            dgetrs_stream4_lanes_avx2<G>(X, c0, c1, c2, c3, xk, 0, k0);
        }
    }

    for (int i = 0; i < n; ++i) {
        const double *src = row(i);
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) B[i + static_cast<std::ptrdiff_t>(r) * ldb] = src[r];
    }
}

__attribute__((noinline))
inline void dgetrs_avx2_n_multi(int n, int nrhs,
                                const double * RECLU_RESTRICT A, int lda,
                                const int * RECLU_RESTRICT ipiv,
                                const double * RECLU_RESTRICT inv,
                                double * RECLU_RESTRICT B, int ldb)
{
    constexpr int kStackMax = 256;
    alignas(32) double x_stack[kStackMax * 8];
    std::vector<double> x_heap;
    double *X = x_stack;
    if (n > kStackMax) {
        x_heap.resize(static_cast<std::size_t>(n) * 8);
        X = x_heap.data();
    }

    int r = 0;
    for (; r + 8 <= nrhs; r += 8)
        dgetrs_solve_lanes_avx2<2>(n, A, lda, ipiv, inv, B + static_cast<std::ptrdiff_t>(r) * ldb, ldb, X);
    for (; r + 4 <= nrhs; r += 4)
        dgetrs_solve_lanes_avx2<1>(n, A, lda, ipiv, inv, B + static_cast<std::ptrdiff_t>(r) * ldb, ldb, X);
    for (; r < nrhs; ++r)
        dgetrs_solve_1_avx2(n, A, lda, ipiv, inv, B + static_cast<std::ptrdiff_t>(r) * ldb);
}

inline void dgetrs_avx2_n(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    constexpr int kStackInv = 256;
    alignas(32) double inv_stack[kStackInv];
    std::vector<double> inv_heap;
    double *inv = inv_stack;
    if (n > kStackInv) { inv_heap.resize(n); inv = inv_heap.data(); }

    if (RECLU_UNLIKELY(!dgetrs_diag_recip_avx2(n, A, lda, inv))) {
        dgetrs_scalar_n(n, nrhs, A, lda, ipiv, B, ldb);
        return;
    }

    if (nrhs < 4) {
        for (int r = 0; r < nrhs; ++r)
            dgetrs_solve_1_avx2(n, A, lda, ipiv, inv, B + static_cast<std::ptrdiff_t>(r) * ldb);
    } else {
        dgetrs_avx2_n_multi(n, nrhs, A, lda, ipiv, inv, B, ldb);
    }
}

template<int W>
inline void dgetrs_avx2_t_strip(int n, const double * RECLU_RESTRICT A, int lda,
                                const double * RECLU_RESTRICT inv,
                                double * RECLU_RESTRICT B, int ldb)
{
    const std::ptrdiff_t ld = static_cast<std::ptrdiff_t>(lda);
    double *x[W];
    RECLU_FULL_UNROLL
    for (int r = 0; r < W; ++r) x[r] = B + static_cast<std::ptrdiff_t>(r) * ldb;

    auto dot_sub = [&](const double * RECLU_RESTRICT col, int r0, int r1, double out[W]) {
        __m256d s0[W];
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) s0[r] = _mm256_setzero_pd();
        int i = r0;
        for (; i + 4 <= r1; i += 4) {
            __m256d a0 = _mm256_loadu_pd(col + i);
            RECLU_FULL_UNROLL
            for (int r = 0; r < W; ++r) {
                s0[r] = _mm256_fmadd_pd(a0, _mm256_loadu_pd(x[r] + i), s0[r]);
            }
        }
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) {
            __m128d lo = _mm256_castpd256_pd128(s0[r]);
            __m128d hi = _mm256_extractf128_pd(s0[r], 1);
            __m128d s2 = _mm_add_pd(lo, hi);
            double acc = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            for (int j = i; j < r1; ++j) acc += col[j] * x[r][j];
            out[r] = acc;
        }
    };

    for (int k = 0; k < n; ++k) {
        const double *col = A + static_cast<std::ptrdiff_t>(k) * ld;
        double d[W];
        dot_sub(col, 0, k, d);
        const double ik = inv[k];
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) x[r][k] = (x[r][k] - d[r]) * ik;
    }

    for (int k = n - 1; k >= 0; --k) {
        const double *col = A + static_cast<std::ptrdiff_t>(k) * ld;
        double d[W];
        dot_sub(col, k + 1, n, d);
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) x[r][k] -= d[r];
    }
}

inline void dgetrs_avx2_t(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    constexpr int kStackInv = 256;
    alignas(32) double inv_stack[kStackInv];
    std::vector<double> inv_heap;
    double *inv = inv_stack;
    if (n > kStackInv) { inv_heap.resize(n); inv = inv_heap.data(); }

    if (RECLU_UNLIKELY(!dgetrs_diag_recip_avx2(n, A, lda, inv))) {
        dgetrs_scalar_t(n, nrhs, A, lda, ipiv, B, ldb);
        return;
    }

    int r = 0;
    for (; r + 4 <= nrhs; r += 4)
        dgetrs_avx2_t_strip<4>(n, A, lda, inv, B + static_cast<std::ptrdiff_t>(r) * ldb, ldb);
    for (; r + 2 <= nrhs; r += 2)
        dgetrs_avx2_t_strip<2>(n, A, lda, inv, B + static_cast<std::ptrdiff_t>(r) * ldb, ldb);
    if (r < nrhs)
        dgetrs_avx2_t_strip<1>(n, A, lda, inv, B + static_cast<std::ptrdiff_t>(r) * ldb, ldb);

    reclu_laswp_rev(n, ipiv, B, ldb, nrhs);
}

#endif // RECLU_DGETRS_AVX2_HPP
