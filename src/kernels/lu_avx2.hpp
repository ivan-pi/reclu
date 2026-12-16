#ifndef RECLU_LU_AVX2_HPP
#define RECLU_LU_AVX2_HPP

// x86-64 AVX2/FMA LU factorization micro-kernels:
//   1. Partial-pivot search (find_pivot_avx2)
//   2. Rank-1 / rank-4 updates & fused column-update + pivot search
//   3. Write-once register-blocked unit-lower TRSM & 4-col micro-panel solve

#include "isa.hpp"

// --- 1. Pivot search --------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <immintrin.h>

// x86-64 AVX2 partial-pivot search (BLAS IDAMAX): 4-way (16 doubles/iter)
// two-pass tree value-max with zero-horizontal hot-path check and
// movemask/ctz winning-block index recovery.

inline double hmax256_pd(__m256d v) {
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d m2 = _mm_max_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(m2, m2);
    return _mm_cvtsd_f64(_mm_max_sd(m2, sh));
}

inline int32_t find_pivot_avx2(const double* RECLU_RESTRICT a, int32_t n) {
    if (RECLU_UNLIKELY(n < 1)) return 0;

    if (n <= 12) {
        double  best_val = std::fabs(a[0]);
        int32_t best_idx = 0;
        for (int32_t i = 1; i < n; ++i) {
            const double av = std::fabs(a[i]);
            if (av > best_val) {
                best_val = av;
                best_idx = i;
            }
        }
        return best_idx + 1;
    }

    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    double  global_max = -1.0;
    __m256d vglobal    = _mm256_set1_pd(global_max);
    int32_t best_block = -1;
    int32_t best_idx   = 0;
    int32_t i          = 0;

    for (; i + 16 <= n; i += 16) {
        __m256d v0 = _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(a + i + 0));
        __m256d v1 = _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(a + i + 4));
        __m256d v2 = _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(a + i + 8));
        __m256d v3 = _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(a + i + 12));

        __m256d cmax = _mm256_max_pd(_mm256_max_pd(v0, v1), _mm256_max_pd(v2, v3));

        if (RECLU_UNLIKELY(_mm256_movemask_pd(_mm256_cmp_pd(cmax, vglobal, _CMP_GT_OQ)) != 0)) {
            global_max = hmax256_pd(cmax);
            vglobal    = _mm256_set1_pd(global_max);
            best_block = i;
        }
    }

    for (; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > global_max) {
            global_max = av;
            best_idx   = i;
            best_block = -1;
        }
    }

    if (best_block >= 0) {
        const __m256d vbest = _mm256_set1_pd(global_max);
        const double* blk   = a + best_block;
        int m0 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 0)), vbest, _CMP_EQ_OQ));
        int m1 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 4)), vbest, _CMP_EQ_OQ));
        int m2 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 8)), vbest, _CMP_EQ_OQ));
        int m3 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 12)), vbest, _CMP_EQ_OQ));
        unsigned mask = static_cast<unsigned>(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12));
        if (RECLU_LIKELY(mask != 0)) {
            best_idx = best_block + __builtin_ctz(mask);
        }
    }

    return best_idx + 1;
}

// --- 2. Trailing updates (DGER / DGER4 / fused update+pivot) ----------------
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <immintrin.h>

// x86-64 AVX2/FMA register-tiled rank-1 (DGER), rank-4 (DGER4), and fused
// column-update + pivot-search micro-kernels.
//
// Tail handling uses a fast 128-bit SSE2 pass (rem >= 2) + 1 scalar row (rem & 1)
// instead of microcoded vmaskmovpd, avoiding the maskstore stall on Intel/AMD.

template<int RB, int NB>
inline void dger_strip_avx2(int m,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT ys, int incy,
    double * RECLU_RESTRICT As, int lda)
{
    constexpr int MR = RB / 4;

    __m256d yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; ++jj)
        yb[jj] = _mm256_set1_pd(ys[static_cast<std::ptrdiff_t>(jj) * incy]);

    int i = 0;
    for (; i + RB <= m; i += RB) {
        __m256d vx[MR];
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < MR; ++ii)
            vx[ii] = _mm256_loadu_pd(x + i + 4 * ii);

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            RECLU_FULL_UNROLL
            for (int ii = 0; ii < MR; ++ii) {
                __m256d va = _mm256_loadu_pd(c + 4 * ii);
                va = _mm256_fnmadd_pd(yb[jj], vx[ii], va);
                _mm256_storeu_pd(c + 4 * ii, va);
            }
        }
    }

    for (; i + 4 <= m; i += 4) {
        __m256d vx = _mm256_loadu_pd(x + i);
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            __m256d va = _mm256_loadu_pd(c);
            va = _mm256_fnmadd_pd(yb[jj], vx, va);
            _mm256_storeu_pd(c, va);
        }
    }

    // Fast SSE2 + scalar tail (avoids slow vmaskmovpd on x86-64).
    if (i + 2 <= m) {
        __m128d vx = _mm_loadu_pd(x + i);
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            __m128d va = _mm_loadu_pd(c);
            va = _mm_fnmadd_pd(_mm256_castpd256_pd128(yb[jj]), vx, va);
            _mm_storeu_pd(c, va);
        }
        i += 2;
    }
    if (i < m) {
        const double xi = x[i];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj)
            As[i + static_cast<std::ptrdiff_t>(jj) * lda] -=
                ys[static_cast<std::ptrdiff_t>(jj) * incy] * xi;
    }
}

template<int RB, int W>
inline void dger_cols_cascade_avx2(int &j, int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
{
    for (; j + W <= n; j += W) {
        dger_strip_avx2<RB, W>(m, x,
            y + static_cast<std::ptrdiff_t>(j) * incy, incy,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    }
    if constexpr (W > 1)
        dger_cols_cascade_avx2<RB, W / 2>(j, m, n, x, y, incy, A, lda);
}

template<int RB, int JBS, bool /*vec_rem*/ = false>
inline void dger_avx2_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
{
    static_assert(RB >= 4 && RB % 4 == 0,
        "AVX2 tile row count must be a positive multiple of 4");
    static_assert(JBS >= 1, "tile must jam at least one column");

    if (m <= 0 || n <= 0) return;

    constexpr int MC = 256;
    for (int i0 = 0; i0 < m; i0 += MC) {
        const int mb = std::min(MC, m - i0);
        int j = 0;
        dger_cols_cascade_avx2<RB, JBS>(j, mb, n, x + i0, y, incy, A + i0, lda);
    }
}

// ============================================================================
// Rank-4 update:  A(0:m-1, 0:n-1) -= L(0:m-1, 0:3) * U(0:3, 0:n-1)
//
// Register budget for 8x4 tile (2 YMM rows x 4 cols):
//   8 accumulators + 2 L vectors + 4 U broadcasts = 14 / 16 YMM registers.
// ============================================================================

template<int K, int NB, bool TRACK_PIVOT = false>
inline int dgerk_strip_avx2(int m,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT As, int lda)
{
    static_assert(K == 2 || K == 4, "K must be 2 or 4");

    const double * RECLU_RESTRICT Lcol[K];
    RECLU_FULL_UNROLL
    for (int kk = 0; kk < K; ++kk)
        Lcol[kk] = L + static_cast<std::ptrdiff_t>(kk) * ldl;

    double u[K][NB];
    RECLU_FULL_UNROLL
    for (int kk = 0; kk < K; ++kk) {
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            u[kk][jj] = U[kk + static_cast<std::ptrdiff_t>(jj) * ldu];
        }
    }

    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    double global_max = -1.0;
    __m256d vglobal   = _mm256_set1_pd(global_max);
    int best_block    = -1;
    int best_idx      = 0;
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        __m256d c0[NB], c1[NB];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT cj = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            c0[jj] = _mm256_loadu_pd(cj + 0);
            c1[jj] = _mm256_loadu_pd(cj + 4);
        }

        RECLU_FULL_UNROLL
        for (int kk = 0; kk < K; ++kk) {
            __m256d l0 = _mm256_loadu_pd(Lcol[kk] + i + 0);
            __m256d l1 = _mm256_loadu_pd(Lcol[kk] + i + 4);
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                __m256d uv = _mm256_set1_pd(u[kk][jj]);
                c0[jj] = _mm256_fnmadd_pd(l0, uv, c0[jj]);
                c1[jj] = _mm256_fnmadd_pd(l1, uv, c1[jj]);
            }
        }

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT cj = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            _mm256_storeu_pd(cj + 0, c0[jj]);
            _mm256_storeu_pd(cj + 4, c1[jj]);
        }

        if constexpr (TRACK_PIVOT) {
            __m256d cmax = _mm256_max_pd(
                _mm256_andnot_pd(sign_bit, c0[0]),
                _mm256_andnot_pd(sign_bit, c1[0]));
            if (RECLU_UNLIKELY(_mm256_movemask_pd(_mm256_cmp_pd(cmax, vglobal, _CMP_GT_OQ)) != 0)) {
                __m128d hi = _mm256_extractf128_pd(cmax, 1);
                __m128d lo = _mm256_castpd256_pd128(cmax);
                __m128d m2 = _mm_max_pd(lo, hi);
                global_max = _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)));
                vglobal    = _mm256_set1_pd(global_max);
                best_block = i;
            }
        }
    }

    for (; i + 4 <= m; i += 4) {
        __m256d c0[NB];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj)
            c0[jj] = _mm256_loadu_pd(As + static_cast<std::ptrdiff_t>(jj) * lda + i);

        RECLU_FULL_UNROLL
        for (int kk = 0; kk < K; ++kk) {
            __m256d l0 = _mm256_loadu_pd(Lcol[kk] + i);
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                c0[jj] = _mm256_fnmadd_pd(l0, _mm256_set1_pd(u[kk][jj]), c0[jj]);
        }

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj)
            _mm256_storeu_pd(As + static_cast<std::ptrdiff_t>(jj) * lda + i, c0[jj]);

        if constexpr (TRACK_PIVOT) {
            for (int r = 0; r < 4; ++r) {
                const double av = std::fabs(As[i + r]);
                if (av > global_max) {
                    global_max = av;
                    best_idx   = i + r;
                    best_block = -1;
                }
            }
        }
    }

    for (; i < m; ++i) {
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double s = 0.0;
            RECLU_FULL_UNROLL
            for (int kk = 0; kk < K; ++kk) s += Lcol[kk][i] * u[kk][jj];
            As[i + static_cast<std::ptrdiff_t>(jj) * lda] -= s;
        }
        if constexpr (TRACK_PIVOT) {
            const double av = std::fabs(As[i]);
            if (av > global_max) {
                global_max = av;
                best_idx   = i;
                best_block = -1;
            }
        }
    }

    if constexpr (TRACK_PIVOT) {
        if (best_block >= 0) {
            const __m256d vbest = _mm256_set1_pd(global_max);
            const double *blk = As + best_block;
            int m0 = _mm256_movemask_pd(_mm256_cmp_pd(
                _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 0)), vbest, _CMP_EQ_OQ));
            int m1 = _mm256_movemask_pd(_mm256_cmp_pd(
                _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 4)), vbest, _CMP_EQ_OQ));
            unsigned mask = static_cast<unsigned>(m0 | (m1 << 4));
            if (RECLU_LIKELY(mask != 0)) {
                best_idx = best_block + __builtin_ctz(mask);
            }
        }
        if (m > 0 && !(std::fabs(As[best_idx]) > std::fabs(As[0]))) best_idx = 0;
        return best_idx;
    }
    return 0;
}

inline int dger4_first_strip_pivot_avx2(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda,
    int * RECLU_RESTRICT kp_out)
{
    if (n >= 4) {
        *kp_out = dgerk_strip_avx2<4, 4, true>(m, L, ldl, U, ldu, A, lda);
        return 4;
    }
    if (n >= 2) {
        *kp_out = dgerk_strip_avx2<4, 2, true>(m, L, ldl, U, ldu, A, lda);
        return 2;
    }
    *kp_out = dgerk_strip_avx2<4, 1, true>(m, L, ldl, U, ldu, A, lda);
    return 1;
}

template<int K>
inline void dgerk_block_avx2(int mb, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    int j = 0;
    for (; j + 4 <= n; j += 4)
        dgerk_strip_avx2<K, 4>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    if (j + 2 <= n) {
        dgerk_strip_avx2<K, 2>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
        j += 2;
    }
    if (j < n)
        dgerk_strip_avx2<K, 1>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
}

inline void dger4_avx2_kernel(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    if (m <= 0 || n <= 0) return;
    constexpr int MC = 256;
    for (int i0 = 0; i0 < m; i0 += MC)
        dgerk_block_avx2<4>(std::min(MC, m - i0), n, L + i0, ldl, U, ldu, A + i0, lda);
}

// ============================================================================
// Fused left-looking column update + pivot search (K = 1, 2, or 3)
// ============================================================================

template<int K>
inline int update_col_and_find_pivot_avx2(int len,
    double * RECLU_RESTRICT col,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT u)
{
    static_assert(K >= 1 && K <= 3, "K must be 1, 2, or 3");
    if (len <= 0) return 0;

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = (K >= 2) ? (L + ldl) : nullptr;
    const double * RECLU_RESTRICT L2 = (K >= 3) ? (L + static_cast<std::ptrdiff_t>(2) * ldl) : nullptr;

    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    const __m256d u0 = _mm256_set1_pd(u[0]);
    const __m256d u1 = _mm256_set1_pd((K >= 2) ? u[1] : 0.0);
    const __m256d u2 = _mm256_set1_pd((K >= 3) ? u[2] : 0.0);

    double global_max = -1.0;
    __m256d vglobal   = _mm256_set1_pd(global_max);
    int best_block    = -1;
    int best_idx      = 0;
    int i             = 0;

    for (; i + 8 <= len; i += 8) {
        __m256d a0 = _mm256_loadu_pd(col + i + 0);
        __m256d a1 = _mm256_loadu_pd(col + i + 4);

        a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(L0 + i + 0), u0, a0);
        a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(L0 + i + 4), u0, a1);
        if constexpr (K >= 2) {
            a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(L1 + i + 0), u1, a0);
            a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(L1 + i + 4), u1, a1);
        }
        if constexpr (K >= 3) {
            a0 = _mm256_fnmadd_pd(_mm256_loadu_pd(L2 + i + 0), u2, a0);
            a1 = _mm256_fnmadd_pd(_mm256_loadu_pd(L2 + i + 4), u2, a1);
        }

        _mm256_storeu_pd(col + i + 0, a0);
        _mm256_storeu_pd(col + i + 4, a1);

        __m256d cmax = _mm256_max_pd(
            _mm256_andnot_pd(sign_bit, a0),
            _mm256_andnot_pd(sign_bit, a1));

        if (RECLU_UNLIKELY(_mm256_movemask_pd(_mm256_cmp_pd(cmax, vglobal, _CMP_GT_OQ)) != 0)) {
            __m128d hi = _mm256_extractf128_pd(cmax, 1);
            __m128d lo = _mm256_castpd256_pd128(cmax);
            __m128d m2 = _mm_max_pd(lo, hi);
            global_max = _mm_cvtsd_f64(_mm_max_sd(m2, _mm_unpackhi_pd(m2, m2)));
            vglobal    = _mm256_set1_pd(global_max);
            best_block = i;
        }
    }

    for (; i < len; ++i) {
        double v = col[i] - L0[i] * u[0];
        if constexpr (K >= 2) v -= L1[i] * u[1];
        if constexpr (K >= 3) v -= L2[i] * u[2];
        col[i] = v;
        const double av = std::fabs(v);
        if (av > global_max) {
            global_max = av;
            best_idx   = i;
            best_block = -1;
        }
    }

    if (best_block >= 0) {
        const __m256d vbest = _mm256_set1_pd(global_max);
        const double *blk = col + best_block;
        int m0 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 0)), vbest, _CMP_EQ_OQ));
        int m1 = _mm256_movemask_pd(_mm256_cmp_pd(
            _mm256_andnot_pd(sign_bit, _mm256_loadu_pd(blk + 4)), vbest, _CMP_EQ_OQ));
        unsigned mask = static_cast<unsigned>(m0 | (m1 << 4));
        if (RECLU_LIKELY(mask != 0)) {
            best_idx = best_block + __builtin_ctz(mask);
        }
    }
    if (!(std::fabs(col[best_idx]) > std::fabs(col[0]))) best_idx = 0;

    return best_idx;
}

// --- 3. Unit-lower triangular solve (LTRI) ----------------------------------
#include <algorithm>
#include <cstddef>
#include <immintrin.h>

// x86-64 AVX2/FMA write-once left-looking register-blocked unit-lower
// triangular solve:  B := L^{-1} * B  in place (strictly lower A only).
//
// Register budget (RB=8 = 2 YMM rows, NB=4 cols):
//   8 accumulators + 2 L vectors + 4 U broadcasts = 14 / 16 YMM registers.

template<int NB>
inline void ltri_diag4_avx2(const double * RECLU_RESTRICT D, int lda,
                            double * RECLU_RESTRICT Bs, int ldb)
{
    __m256d c[NB];
    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j)
        c[j] = _mm256_loadu_pd(Bs + static_cast<std::ptrdiff_t>(j) * ldb);

    // kk = 0: {0, D(1,0), D(2,0), D(3,0)}
    {
        __m256d a = _mm256_setr_pd(0.0, D[1], D[2], D[3]);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            __m256d p = _mm256_permute4x64_pd(c[j], _MM_SHUFFLE(0, 0, 0, 0));
            c[j] = _mm256_fnmadd_pd(a, p, c[j]);
        }
    }
    // kk = 1: {0, 0, D(2,1), D(3,1)}
    {
        const double *D1 = D + lda;
        __m256d a = _mm256_setr_pd(0.0, 0.0, D1[2], D1[3]);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            __m256d p = _mm256_permute4x64_pd(c[j], _MM_SHUFFLE(1, 1, 1, 1));
            c[j] = _mm256_fnmadd_pd(a, p, c[j]);
        }
    }
    // kk = 2: {0, 0, 0, D(3,2)}
    {
        const double *D2 = D + static_cast<std::ptrdiff_t>(2) * lda;
        __m256d a = _mm256_setr_pd(0.0, 0.0, 0.0, D2[3]);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            __m256d p = _mm256_permute4x64_pd(c[j], _MM_SHUFFLE(2, 2, 2, 2));
            c[j] = _mm256_fnmadd_pd(a, p, c[j]);
        }
    }

    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j)
        _mm256_storeu_pd(Bs + static_cast<std::ptrdiff_t>(j) * ldb, c[j]);
}

inline void ltri_small_panel_avx2(int jb, int nrhs,
    const double * RECLU_RESTRICT L, int lda,
    double * RECLU_RESTRICT U, int ldb)
{
    if (jb <= 1 || nrhs <= 0) return;

    if (jb == 4) {
        int j = 0;
        for (; j + 4 <= nrhs; j += 4)
            ltri_diag4_avx2<4>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
        if (j + 2 <= nrhs) {
            ltri_diag4_avx2<2>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
            j += 2;
        }
        if (j < nrhs)
            ltri_diag4_avx2<1>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
        return;
    }

    for (int j = 0; j < nrhs; ++j) {
        double * RECLU_RESTRICT u = U + static_cast<std::ptrdiff_t>(j) * ldb;
        if (jb >= 2) u[1] -= L[1] * u[0];
        if (jb >= 3) u[2] -= L[2] * u[0] + L[lda + 2] * u[1];
    }
}

template<int NB>
inline void ltri_strip_avx2(int t,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT Bs, int ldb)
{
    int i0 = 0;

    for (; i0 + 8 <= t; i0 += 8) {
        __m256d c0[NB], c1[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            c0[j] = _mm256_loadu_pd(bj + 0);
            c1[j] = _mm256_loadu_pd(bj + 4);
        }

        // 1. Lazy left-looking dot phase: k = 0 .. i0-1
        for (int k = 0; k < i0; ++k) {
            const double * RECLU_RESTRICT lk = A + i0 + static_cast<std::ptrdiff_t>(k) * lda;
            __m256d l0 = _mm256_loadu_pd(lk + 0);
            __m256d l1 = _mm256_loadu_pd(lk + 4);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d u = _mm256_set1_pd(Bs[k + static_cast<std::ptrdiff_t>(j) * ldb]);
                c0[j] = _mm256_fnmadd_pd(l0, u, c0[j]);
                c1[j] = _mm256_fnmadd_pd(l1, u, c1[j]);
            }
        }

        // 2. In-register 8x8 strictly-lower diagonal solve
        const double * RECLU_RESTRICT D = A + i0 + static_cast<std::ptrdiff_t>(i0) * lda;

        // kk = 0..3 (pivot in c0)
        {
            __m256d a0 = _mm256_setr_pd(0.0, D[1], D[2], D[3]);
            __m256d a1 = _mm256_loadu_pd(D + 4);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(0, 0, 0, 0));
                c0[j] = _mm256_fnmadd_pd(a0, p, c0[j]);
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        {
            const double *D1 = D + lda;
            __m256d a0 = _mm256_setr_pd(0.0, 0.0, D1[2], D1[3]);
            __m256d a1 = _mm256_loadu_pd(D1 + 4);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(1, 1, 1, 1));
                c0[j] = _mm256_fnmadd_pd(a0, p, c0[j]);
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        {
            const double *D2 = D + static_cast<std::ptrdiff_t>(2) * lda;
            __m256d a0 = _mm256_setr_pd(0.0, 0.0, 0.0, D2[3]);
            __m256d a1 = _mm256_loadu_pd(D2 + 4);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(2, 2, 2, 2));
                c0[j] = _mm256_fnmadd_pd(a0, p, c0[j]);
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        {
            const double *D3 = D + static_cast<std::ptrdiff_t>(3) * lda;
            __m256d a1 = _mm256_loadu_pd(D3 + 4);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(3, 3, 3, 3));
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        // kk = 4..6 (pivot in c1)
        {
            const double *D4 = D + static_cast<std::ptrdiff_t>(4) * lda;
            __m256d a1 = _mm256_setr_pd(0.0, D4[5], D4[6], D4[7]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c1[j], _MM_SHUFFLE(0, 0, 0, 0));
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        {
            const double *D5 = D + static_cast<std::ptrdiff_t>(5) * lda;
            __m256d a1 = _mm256_setr_pd(0.0, 0.0, D5[6], D5[7]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c1[j], _MM_SHUFFLE(1, 1, 1, 1));
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }
        {
            const double *D6 = D + static_cast<std::ptrdiff_t>(6) * lda;
            __m256d a1 = _mm256_setr_pd(0.0, 0.0, 0.0, D6[7]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d p = _mm256_permute4x64_pd(c1[j], _MM_SHUFFLE(2, 2, 2, 2));
                c1[j] = _mm256_fnmadd_pd(a1, p, c1[j]);
            }
        }

        // 3. Store solved 8xNB block ONCE.
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            _mm256_storeu_pd(bj + 0, c0[j]);
            _mm256_storeu_pd(bj + 4, c1[j]);
        }
    }

    // 4-row drain
    if (i0 + 4 <= t) {
        __m256d c0[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            c0[j] = _mm256_loadu_pd(Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb);

        for (int k = 0; k < i0; ++k) {
            __m256d l0 = _mm256_loadu_pd(A + i0 + static_cast<std::ptrdiff_t>(k) * lda);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                __m256d u = _mm256_set1_pd(Bs[k + static_cast<std::ptrdiff_t>(j) * ldb]);
                c0[j] = _mm256_fnmadd_pd(l0, u, c0[j]);
            }
        }

        const double * RECLU_RESTRICT D = A + i0 + static_cast<std::ptrdiff_t>(i0) * lda;
        {
            __m256d a = _mm256_setr_pd(0.0, D[1], D[2], D[3]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c0[j] = _mm256_fnmadd_pd(a, _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(0,0,0,0)), c0[j]);
        }
        {
            const double *D1 = D + lda;
            __m256d a = _mm256_setr_pd(0.0, 0.0, D1[2], D1[3]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c0[j] = _mm256_fnmadd_pd(a, _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(1,1,1,1)), c0[j]);
        }
        {
            const double *D2 = D + static_cast<std::ptrdiff_t>(2) * lda;
            __m256d a = _mm256_setr_pd(0.0, 0.0, 0.0, D2[3]);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c0[j] = _mm256_fnmadd_pd(a, _mm256_permute4x64_pd(c0[j], _MM_SHUFFLE(2,2,2,2)), c0[j]);
        }

        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            _mm256_storeu_pd(Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb, c0[j]);
        i0 += 4;
    }

    // Exact ragged tail: 1..3 remaining rows
    const int rem = t - i0;
    if (rem > 0) {
        for (int ii = 0; ii < rem; ++ii) {
            const int row = i0 + ii;
            double s[NB];
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                s[j] = Bs[row + static_cast<std::ptrdiff_t>(j) * ldb];
            for (int k = 0; k < row; ++k) {
                const double lrk = A[row + static_cast<std::ptrdiff_t>(k) * lda];
                RECLU_FULL_UNROLL
                for (int j = 0; j < NB; ++j)
                    s[j] -= lrk * Bs[k + static_cast<std::ptrdiff_t>(j) * ldb];
            }
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                Bs[row + static_cast<std::ptrdiff_t>(j) * ldb] = s[j];
        }
    }
}

inline void ltri_base_avx2(int t, int r,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT B, int ldb)
{
    if (t <= 1 || r <= 0) return;

    constexpr int CBS = 64;
    for (int jb = 0; jb < r; jb += CBS) {
        const int cb = std::min(CBS, r - jb);
        int j = 0;
        for (; j + 4 <= cb; j += 4)
            ltri_strip_avx2<4>(t, A, lda, B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
        if (j + 2 <= cb) {
            ltri_strip_avx2<2>(t, A, lda, B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
            j += 2;
        }
        if (j < cb)
            ltri_strip_avx2<1>(t, A, lda, B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
    }
}

#endif // RECLU_LU_AVX2_HPP
