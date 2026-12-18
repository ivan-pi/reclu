#ifndef RECLU_DGETRS_NEON_HPP
#define RECLU_DGETRS_NEON_HPP

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"

#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

// AArch64 NEON SIMD LU triangular solve (DGETRS):
//   * Upfront vectorized reciprocal diagonal inv[k] = 1.0 / U(k, k) using
//     parallel vdivq_f64 (replaces serial FP divides with multiplies; falls back
//     to exact IEEE scalar division if any |U(k,k)| < sfmin).
//   * Both TRANS='N' and TRANS='T'/'C':
//       - nrhs = 1: 4-pivot blocked forward/back substitution (4x less x traffic).
//       - nrhs >= 2: 4-pivot blocked RHS-in-SIMD-lanes (row-major strips of
//         W = 8, 4, 2 RHS advancing in lockstep; zero horizontal reductions).

inline bool dgetrs_diag_recip_neon(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                   double * RECLU_RESTRICT inv)
{
    constexpr double sfmin = std::numeric_limits<double>::min();
    const std::ptrdiff_t step = lda + 1;
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t vsf = vdupq_n_f64(sfmin);
    uint64x2_t ok_acc = vdupq_n_u64(~0ULL);

    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const float64x2_t v0 = { A[(k + 0) * step],
                                 A[(k + 1) * step] };
        const float64x2_t v1 = { A[(k + 2) * step],
                                 A[(k + 3) * step] };
        const float64x2_t r0 = vdivq_f64(one, v0);
        const float64x2_t r1 = vdivq_f64(one, v1);
        ok_acc = vandq_u64(ok_acc, vcgeq_f64(vabsq_f64(v0), vsf));
        ok_acc = vandq_u64(ok_acc, vcgeq_f64(vabsq_f64(v1), vsf));
        ok_acc = vandq_u64(ok_acc, vcgeq_f64(vabsq_f64(r0), vsf));
        ok_acc = vandq_u64(ok_acc, vcgeq_f64(vabsq_f64(r1), vsf));
        vst1q_f64(inv + k + 0, r0);
        vst1q_f64(inv + k + 2, r1);
    }
    bool all_ok = (vgetq_lane_u64(ok_acc, 0) & vgetq_lane_u64(ok_acc, 1)) != 0;
    for (; k < n; ++k) {
        const double d = A[k * step];
        const double r = 1.0 / d;
        if (RECLU_UNLIKELY(!(std::fabs(d) >= sfmin && std::fabs(r) >= sfmin))) all_ok = false;
        inv[k] = r;
    }
    return all_ok;
}

template<int G>
inline void dgetrs_pack_lanes(int n, const double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                              double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = 2 * G;
    for (int i = 0; i < n; ++i) {
        double *dst = X + i * W;
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) dst[r] = B[i + r * ldb];
    }
}

template<int G>
inline void dgetrs_unpack_lanes(int n, const double * RECLU_RESTRICT X,
                                double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    constexpr std::ptrdiff_t W = 2 * G;
    for (int i = 0; i < n; ++i) {
        const double *src = X + i * W;
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) B[i + r * ldb] = src[r];
    }
}

template<int G, bool Reverse>
inline void dgetrs_swap_lanes(int n, const int * RECLU_RESTRICT ipiv, double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = 2 * G;
    auto swap_row = [&](int i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) {
            double *r1 = X + i * W;
            double *r2 = X + ip * W;
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                float64x2_t a = vld1q_f64(r1 + 2 * g);
                float64x2_t b = vld1q_f64(r2 + 2 * g);
                vst1q_f64(r1 + 2 * g, b);
                vst1q_f64(r2 + 2 * g, a);
            }
        }
    };
    if constexpr (!Reverse) {
        for (int i = 0; i < n; ++i) swap_row(i);
    } else {
        for (int i = n - 1; i >= 0; --i) swap_row(i);
    }
}

// ============================================================================
// TRANS = 'N': x := U^{-1} * L^{-1} * P * b
// ============================================================================

// 4-column fused AXPY for 1 RHS: x[r0..r1-1] -= sum_{q=0..3} c_q[r0..r1-1] * x_q.
inline void dgetrs_stream4_1rhs_neon(double * RECLU_RESTRICT x,
                                     const double * RECLU_RESTRICT c0,
                                     const double * RECLU_RESTRICT c1,
                                     const double * RECLU_RESTRICT c2,
                                     const double * RECLU_RESTRICT c3,
                                     double x0, double x1, double x2, double x3,
                                     int r0, int r1)
{
    const float64x2_t u01 = { x0, x1 };
    const float64x2_t u23 = { x2, x3 };
    int i = r0;
    for (; i + 8 <= r1; i += 8) {
        float64x2_t a0 = vld1q_f64(x + i + 0), a1 = vld1q_f64(x + i + 2);
        float64x2_t a2 = vld1q_f64(x + i + 4), a3 = vld1q_f64(x + i + 6);
        auto sub_col = [&](const double * RECLU_RESTRICT c, float64x2_t u, auto lane_fn) {
            a0 = lane_fn(a0, vld1q_f64(c + i + 0), u);
            a1 = lane_fn(a1, vld1q_f64(c + i + 2), u);
            a2 = lane_fn(a2, vld1q_f64(c + i + 4), u);
            a3 = lane_fn(a3, vld1q_f64(c + i + 6), u);
        };
        sub_col(c0, u01, [](float64x2_t a, float64x2_t l, float64x2_t u) { return vfmsq_laneq_f64(a, l, u, 0); });
        sub_col(c1, u01, [](float64x2_t a, float64x2_t l, float64x2_t u) { return vfmsq_laneq_f64(a, l, u, 1); });
        sub_col(c2, u23, [](float64x2_t a, float64x2_t l, float64x2_t u) { return vfmsq_laneq_f64(a, l, u, 0); });
        sub_col(c3, u23, [](float64x2_t a, float64x2_t l, float64x2_t u) { return vfmsq_laneq_f64(a, l, u, 1); });
        vst1q_f64(x + i + 0, a0); vst1q_f64(x + i + 2, a1);
        vst1q_f64(x + i + 4, a2); vst1q_f64(x + i + 6, a3);
    }
    for (; i + 2 <= r1; i += 2) {
        float64x2_t a0 = vld1q_f64(x + i);
        a0 = vfmsq_laneq_f64(a0, vld1q_f64(c0 + i), u01, 0);
        a0 = vfmsq_laneq_f64(a0, vld1q_f64(c1 + i), u01, 1);
        a0 = vfmsq_laneq_f64(a0, vld1q_f64(c2 + i), u23, 0);
        a0 = vfmsq_laneq_f64(a0, vld1q_f64(c3 + i), u23, 1);
        vst1q_f64(x + i, a0);
    }
    if (i < r1) x[i] -= c0[i] * x0 + c1[i] * x1 + c2[i] * x2 + c3[i] * x3;
}

inline void dgetrs_solve_1_neon(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                const int * RECLU_RESTRICT ipiv,
                                const double * RECLU_RESTRICT inv,
                                double * RECLU_RESTRICT x)
{
    const std::ptrdiff_t ld = lda;
    auto col = [&](int k) -> const double * { return A + k * ld; };

    for (int i = 0; i < n; ++i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) { const double t = x[i]; x[i] = x[ip]; x[ip] = t; }
    }

    // Forward substitution L * y = P * b (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        const double x0 = x[kb + 0];
        const double x1 = x[kb + 1] - c0[kb + 1] * x0;
        const double x2 = x[kb + 2] - c0[kb + 2] * x0 - c1[kb + 2] * x1;
        const double x3 = x[kb + 3] - c0[kb + 3] * x0 - c1[kb + 3] * x1 - c2[kb + 3] * x2;
        x[kb + 1] = x1; x[kb + 2] = x2; x[kb + 3] = x3;
        if (kb + 4 < n) dgetrs_stream4_1rhs_neon(x, c0, c1, c2, c3, x0, x1, x2, x3, kb + 4, n);
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        const double xk = x[k];
        for (int i = k + 1; i < n; ++i) x[i] -= ck[i] * xk;
    }

    // Back substitution U * x = y (4-pivot blocked, precomputed inv[k])
    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            const double xk = x[k] * inv[k];
            x[k] = xk;
            const float64x2_t vx = vdupq_n_f64(xk);
            int i = 0;
            for (; i + 8 <= k; i += 8) {
                vst1q_f64(x + i + 0, vfmsq_f64(vld1q_f64(x + i + 0), vld1q_f64(ck + i + 0), vx));
                vst1q_f64(x + i + 2, vfmsq_f64(vld1q_f64(x + i + 2), vld1q_f64(ck + i + 2), vx));
                vst1q_f64(x + i + 4, vfmsq_f64(vld1q_f64(x + i + 4), vld1q_f64(ck + i + 4), vx));
                vst1q_f64(x + i + 6, vfmsq_f64(vld1q_f64(x + i + 6), vld1q_f64(ck + i + 6), vx));
            }
            for (; i + 2 <= k; i += 2) {
                vst1q_f64(x + i, vfmsq_f64(vld1q_f64(x + i), vld1q_f64(ck + i), vx));
            }
            if (i < k) x[i] -= ck[i] * xk;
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
        if (k0 > 0) dgetrs_stream4_1rhs_neon(x, c0, c1, c2, c3, x0, x1, x2, x3, 0, k0);
    }
}

// 4-column fused AXPY for W = 2*G packed RHS: X[r0..r1-1, :] -= sum_{q=0..3} c_q * xk[q].
template<int G>
inline void dgetrs_stream4_lanes_neon(double * RECLU_RESTRICT X,
                                      const double * RECLU_RESTRICT c0,
                                      const double * RECLU_RESTRICT c1,
                                      const double * RECLU_RESTRICT c2,
                                      const double * RECLU_RESTRICT c3,
                                      const float64x2_t xk[4][G],
                                      int r0, int r1)
{
    constexpr std::ptrdiff_t W = 2 * G;
    int i = r0;
    for (; i + 2 <= r1; i += 2) {
        const float64x2_t l0 = vld1q_f64(c0 + i), l1 = vld1q_f64(c1 + i);
        const float64x2_t l2 = vld1q_f64(c2 + i), l3 = vld1q_f64(c3 + i);
        double * RECLU_RESTRICT xi0 = X + i * W;
        double * RECLU_RESTRICT xi1 = xi0 + W;

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t v0 = vld1q_f64(xi0 + 2 * g);
            float64x2_t v1 = vld1q_f64(xi1 + 2 * g);
            v0 = vfmsq_laneq_f64(v0, xk[0][g], l0, 0); v1 = vfmsq_laneq_f64(v1, xk[0][g], l0, 1);
            v0 = vfmsq_laneq_f64(v0, xk[1][g], l1, 0); v1 = vfmsq_laneq_f64(v1, xk[1][g], l1, 1);
            v0 = vfmsq_laneq_f64(v0, xk[2][g], l2, 0); v1 = vfmsq_laneq_f64(v1, xk[2][g], l2, 1);
            v0 = vfmsq_laneq_f64(v0, xk[3][g], l3, 0); v1 = vfmsq_laneq_f64(v1, xk[3][g], l3, 1);
            vst1q_f64(xi0 + 2 * g, v0);
            vst1q_f64(xi1 + 2 * g, v1);
        }
    }
    if (i < r1) {
        const float64x2_t f0 = vdupq_n_f64(c0[i]), f1 = vdupq_n_f64(c1[i]);
        const float64x2_t f2 = vdupq_n_f64(c2[i]), f3 = vdupq_n_f64(c3[i]);
        double * RECLU_RESTRICT xi = X + i * W;
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t v = vld1q_f64(xi + 2 * g);
            v = vfmsq_f64(v, xk[0][g], f0); v = vfmsq_f64(v, xk[1][g], f1);
            v = vfmsq_f64(v, xk[2][g], f2); v = vfmsq_f64(v, xk[3][g], f3);
            vst1q_f64(xi + 2 * g, v);
        }
    }
}

template<int G>
inline void dgetrs_solve_lanes_neon(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                    const int * RECLU_RESTRICT ipiv,
                                    const double * RECLU_RESTRICT inv,
                                    double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                                    double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = 2 * G;
    const std::ptrdiff_t ld = lda;
    auto col = [&](int k) -> const double * { return A + k * ld; };
    auto row = [&](int i) -> double * { return X + i * W; };

    dgetrs_pack_lanes<G>(n, B, ldb, X);
    dgetrs_swap_lanes<G, false>(n, ipiv, X);

    // Forward substitution L * Y = P * B
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        float64x2_t xk[4][G];
        const float64x2_t l10 = vdupq_n_f64(c0[kb + 1]);
        const float64x2_t l20 = vdupq_n_f64(c0[kb + 2]), l21 = vdupq_n_f64(c1[kb + 2]);
        const float64x2_t l30 = vdupq_n_f64(c0[kb + 3]), l31 = vdupq_n_f64(c1[kb + 3]),
                          l32 = vdupq_n_f64(c2[kb + 3]);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t v0 = vld1q_f64(row(kb + 0) + 2 * g);
            float64x2_t v1 = vfmsq_f64(vld1q_f64(row(kb + 1) + 2 * g), l10, v0);
            float64x2_t v2 = vfmsq_f64(vfmsq_f64(vld1q_f64(row(kb + 2) + 2 * g), l20, v0), l21, v1);
            float64x2_t v3 = vfmsq_f64(vfmsq_f64(vfmsq_f64(vld1q_f64(row(kb + 3) + 2 * g), l30, v0), l31, v1), l32, v2);
            vst1q_f64(row(kb + 1) + 2 * g, v1);
            vst1q_f64(row(kb + 2) + 2 * g, v2);
            vst1q_f64(row(kb + 3) + 2 * g, v3);
            xk[0][g] = v0; xk[1][g] = v1; xk[2][g] = v2; xk[3][g] = v3;
        }
        if (kb + 4 < n) dgetrs_stream4_lanes_neon<G>(X, c0, c1, c2, c3, xk, kb + 4, n);
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        float64x2_t vk[G];
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) vk[g] = vld1q_f64(row(k) + 2 * g);
        for (int i = k + 1; i < n; ++i) {
            const float64x2_t f = vdupq_n_f64(ck[i]);
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                vst1q_f64(row(i) + 2 * g,
                    vfmsq_f64(vld1q_f64(row(i) + 2 * g), f, vk[g]));
            }
        }
    }

    // Back substitution U * X = Y
    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            const float64x2_t ik = vdupq_n_f64(inv[k]);
            float64x2_t vk[G];
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) {
                vk[g] = vmulq_f64(vld1q_f64(row(k) + 2 * g), ik);
                vst1q_f64(row(k) + 2 * g, vk[g]);
            }
            for (int i = 0; i < k; ++i) {
                const float64x2_t f = vdupq_n_f64(ck[i]);
                RECLU_FULL_UNROLL
                for (int g = 0; g < G; ++g)
                    vst1q_f64(row(i) + 2 * g, vfmsq_f64(vld1q_f64(row(i) + 2 * g), f, vk[g]));
            }
        }
        ktop = kb0;
    }

    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double *c0 = col(k0 + 0), *c1 = col(k0 + 1),
                     *c2 = col(k0 + 2), *c3 = col(k0 + 3);
        float64x2_t xk[4][G];
        const float64x2_t i3 = vdupq_n_f64(inv[k0 + 3]), i2 = vdupq_n_f64(inv[k0 + 2]),
                          i1 = vdupq_n_f64(inv[k0 + 1]), i0 = vdupq_n_f64(inv[k0 + 0]);
        const float64x2_t u23 = vdupq_n_f64(c3[k0 + 2]);
        const float64x2_t u13 = vdupq_n_f64(c3[k0 + 1]), u12 = vdupq_n_f64(c2[k0 + 1]);
        const float64x2_t u03 = vdupq_n_f64(c3[k0 + 0]), u02 = vdupq_n_f64(c2[k0 + 0]),
                          u01 = vdupq_n_f64(c1[k0 + 0]);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t v3 = vmulq_f64(vld1q_f64(row(k0 + 3) + 2 * g), i3);
            float64x2_t v2 = vmulq_f64(vfmsq_f64(vld1q_f64(row(k0 + 2) + 2 * g), u23, v3), i2);
            float64x2_t v1 = vmulq_f64(vfmsq_f64(vfmsq_f64(vld1q_f64(row(k0 + 1) + 2 * g), u13, v3), u12, v2), i1);
            float64x2_t v0 = vmulq_f64(vfmsq_f64(vfmsq_f64(vfmsq_f64(vld1q_f64(row(k0 + 0) + 2 * g), u03, v3), u02, v2), u01, v1), i0);
            vst1q_f64(row(k0 + 0) + 2 * g, v0);
            vst1q_f64(row(k0 + 1) + 2 * g, v1);
            vst1q_f64(row(k0 + 2) + 2 * g, v2);
            vst1q_f64(row(k0 + 3) + 2 * g, v3);
            xk[0][g] = v0; xk[1][g] = v1; xk[2][g] = v2; xk[3][g] = v3;
        }
        if (k0 > 0) dgetrs_stream4_lanes_neon<G>(X, c0, c1, c2, c3, xk, 0, k0);
    }

    dgetrs_unpack_lanes<G>(n, X, B, ldb);
}

// ============================================================================
// TRANS = 'T'/'C': x := P^T * L^{-T} * U^{-T} * b
// ============================================================================

// 1-column dot product for 1 RHS (n % 4 remainder): sum_{i=r0..r1-1} c[i] * x[i].
inline double dgetrs_dot1_1rhs_neon(const double * RECLU_RESTRICT x,
                                    const double * RECLU_RESTRICT c,
                                    int r0, int r1)
{
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    int i = r0;
    for (; i + 8 <= r1; i += 8) {
        s0 = vfmaq_f64(s0, vld1q_f64(c + i + 0), vld1q_f64(x + i + 0));
        s1 = vfmaq_f64(s1, vld1q_f64(c + i + 2), vld1q_f64(x + i + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(c + i + 4), vld1q_f64(x + i + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(c + i + 6), vld1q_f64(x + i + 6));
    }
    for (; i + 2 <= r1; i += 2) {
        s0 = vfmaq_f64(s0, vld1q_f64(c + i), vld1q_f64(x + i));
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    if (i < r1) sum += c[i] * x[i];
    return sum;
}

// 4-column fused dot product for 1 RHS: d_q = sum_{i=r0..r1-1} c_q[i] * x[i] (q = 0..3).
inline void dgetrs_dot4_1rhs_neon(const double * RECLU_RESTRICT x,
                                  const double * RECLU_RESTRICT c0,
                                  const double * RECLU_RESTRICT c1,
                                  const double * RECLU_RESTRICT c2,
                                  const double * RECLU_RESTRICT c3,
                                  int r0, int r1,
                                  double &d0, double &d1, double &d2, double &d3)
{
    float64x2_t s0a = vdupq_n_f64(0.0), s0b = vdupq_n_f64(0.0);
    float64x2_t s1a = vdupq_n_f64(0.0), s1b = vdupq_n_f64(0.0);
    float64x2_t s2a = vdupq_n_f64(0.0), s2b = vdupq_n_f64(0.0);
    float64x2_t s3a = vdupq_n_f64(0.0), s3b = vdupq_n_f64(0.0);

    int i = r0;
    for (; i + 4 <= r1; i += 4) {
        const float64x2_t x0 = vld1q_f64(x + i + 0), x1 = vld1q_f64(x + i + 2);
        s0a = vfmaq_f64(s0a, vld1q_f64(c0 + i + 0), x0); s0b = vfmaq_f64(s0b, vld1q_f64(c0 + i + 2), x1);
        s1a = vfmaq_f64(s1a, vld1q_f64(c1 + i + 0), x0); s1b = vfmaq_f64(s1b, vld1q_f64(c1 + i + 2), x1);
        s2a = vfmaq_f64(s2a, vld1q_f64(c2 + i + 0), x0); s2b = vfmaq_f64(s2b, vld1q_f64(c2 + i + 2), x1);
        s3a = vfmaq_f64(s3a, vld1q_f64(c3 + i + 0), x0); s3b = vfmaq_f64(s3b, vld1q_f64(c3 + i + 2), x1);
    }
    for (; i + 2 <= r1; i += 2) {
        const float64x2_t x0 = vld1q_f64(x + i);
        s0a = vfmaq_f64(s0a, vld1q_f64(c0 + i), x0);
        s1a = vfmaq_f64(s1a, vld1q_f64(c1 + i), x0);
        s2a = vfmaq_f64(s2a, vld1q_f64(c2 + i), x0);
        s3a = vfmaq_f64(s3a, vld1q_f64(c3 + i), x0);
    }
    d0 = vaddvq_f64(vaddq_f64(s0a, s0b));
    d1 = vaddvq_f64(vaddq_f64(s1a, s1b));
    d2 = vaddvq_f64(vaddq_f64(s2a, s2b));
    d3 = vaddvq_f64(vaddq_f64(s3a, s3b));
    if (i < r1) {
        const double xi = x[i];
        d0 += c0[i] * xi; d1 += c1[i] * xi; d2 += c2[i] * xi; d3 += c3[i] * xi;
    }
}

inline void dgetrs_solve_1_t_neon(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                  const int * RECLU_RESTRICT ipiv,
                                  const double * RECLU_RESTRICT inv,
                                  double * RECLU_RESTRICT x)
{
    const std::ptrdiff_t ld = lda;
    auto col = [&](int k) -> const double * { return A + k * ld; };

    // 1. Forward substitution: U^T * y = b (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        if (kb > 0) dgetrs_dot4_1rhs_neon(x, c0, c1, c2, c3, 0, kb, d0, d1, d2, d3);
        const double y0 = (x[kb + 0] - d0) * inv[kb + 0];
        const double y1 = (x[kb + 1] - d1 - c1[kb + 0] * y0) * inv[kb + 1];
        const double y2 = (x[kb + 2] - d2 - c2[kb + 0] * y0 - c2[kb + 1] * y1) * inv[kb + 2];
        const double y3 = (x[kb + 3] - d3 - c3[kb + 0] * y0 - c3[kb + 1] * y1 - c3[kb + 2] * y2) * inv[kb + 3];
        x[kb + 0] = y0; x[kb + 1] = y1; x[kb + 2] = y2; x[kb + 3] = y3;
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        const double dot = (k > 0) ? dgetrs_dot1_1rhs_neon(x, ck, 0, k) : 0.0;
        x[k] = (x[k] - dot) * inv[k];
    }

    // 2. Back substitution: L^T * z = y (4-pivot blocked)
    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            double s = x[k];
            for (int i = k + 1; i < n; ++i) s -= ck[i] * x[i];
            x[k] = s;
        }
        ktop = kb0;
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double *c0 = col(k0 + 0), *c1 = col(k0 + 1),
                     *c2 = col(k0 + 2), *c3 = col(k0 + 3);
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        if (k0 + 4 < n) dgetrs_dot4_1rhs_neon(x, c0, c1, c2, c3, k0 + 4, n, d0, d1, d2, d3);
        const double z3 = x[k0 + 3] - d3;
        const double z2 = x[k0 + 2] - d2 - c2[k0 + 3] * z3;
        const double z1 = x[k0 + 1] - d1 - c1[k0 + 3] * z3 - c1[k0 + 2] * z2;
        const double z0 = x[k0 + 0] - d0 - c0[k0 + 3] * z3 - c0[k0 + 2] * z2 - c0[k0 + 1] * z1;
        x[k0 + 0] = z0; x[k0 + 1] = z1; x[k0 + 2] = z2; x[k0 + 3] = z3;
    }

    // 3. Reverse row interchanges: x := P^T * z
    for (int i = n - 1; i >= 0; --i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) { const double t = x[i]; x[i] = x[ip]; x[ip] = t; }
    }
}

// 4-column fused dot product for W = 2*G packed RHS: acc[q] = sum_{i=r0..r1-1} c_q[i] * X[i, :].
template<int G>
inline void dgetrs_dot4_lanes_neon(const double * RECLU_RESTRICT X,
                                   const double * RECLU_RESTRICT c0,
                                   const double * RECLU_RESTRICT c1,
                                   const double * RECLU_RESTRICT c2,
                                   const double * RECLU_RESTRICT c3,
                                   int r0, int r1,
                                   float64x2_t acc[4][G])
{
    constexpr std::ptrdiff_t W = 2 * G;
    RECLU_FULL_UNROLL
    for (int q = 0; q < 4; ++q)
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) acc[q][g] = vdupq_n_f64(0.0);

    int i = r0;
    for (; i + 2 <= r1; i += 2) {
        const float64x2_t l0 = vld1q_f64(c0 + i), l1 = vld1q_f64(c1 + i);
        const float64x2_t l2 = vld1q_f64(c2 + i), l3 = vld1q_f64(c3 + i);
        const double * RECLU_RESTRICT xi0 = X + i * W;
        const double * RECLU_RESTRICT xi1 = xi0 + W;

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            const float64x2_t x0 = vld1q_f64(xi0 + 2 * g);
            const float64x2_t x1 = vld1q_f64(xi1 + 2 * g);
            acc[0][g] = vfmaq_laneq_f64(vfmaq_laneq_f64(acc[0][g], x0, l0, 0), x1, l0, 1);
            acc[1][g] = vfmaq_laneq_f64(vfmaq_laneq_f64(acc[1][g], x0, l1, 0), x1, l1, 1);
            acc[2][g] = vfmaq_laneq_f64(vfmaq_laneq_f64(acc[2][g], x0, l2, 0), x1, l2, 1);
            acc[3][g] = vfmaq_laneq_f64(vfmaq_laneq_f64(acc[3][g], x0, l3, 0), x1, l3, 1);
        }
    }
    if (i < r1) {
        const float64x2_t f0 = vdupq_n_f64(c0[i]), f1 = vdupq_n_f64(c1[i]);
        const float64x2_t f2 = vdupq_n_f64(c2[i]), f3 = vdupq_n_f64(c3[i]);
        const double * RECLU_RESTRICT xi = X + i * W;
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            const float64x2_t x0 = vld1q_f64(xi + 2 * g);
            acc[0][g] = vfmaq_f64(acc[0][g], x0, f0); acc[1][g] = vfmaq_f64(acc[1][g], x0, f1);
            acc[2][g] = vfmaq_f64(acc[2][g], x0, f2); acc[3][g] = vfmaq_f64(acc[3][g], x0, f3);
        }
    }
}

template<int G>
inline void dgetrs_solve_lanes_t_neon(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                      const int * RECLU_RESTRICT ipiv,
                                      const double * RECLU_RESTRICT inv,
                                      double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                                      double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = 2 * G;
    const std::ptrdiff_t ld = lda;
    auto col = [&](int k) -> const double * { return A + k * ld; };
    auto row = [&](int i) -> double * { return X + i * W; };

    dgetrs_pack_lanes<G>(n, B, ldb, X);

    // 1. Forward substitution: U^T * Y = B (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double *c0 = col(kb + 0), *c1 = col(kb + 1),
                     *c2 = col(kb + 2), *c3 = col(kb + 3);
        float64x2_t acc[4][G];
        if (kb > 0) {
            dgetrs_dot4_lanes_neon<G>(X, c0, c1, c2, c3, 0, kb, acc);
        }

        const float64x2_t i0 = vdupq_n_f64(inv[kb + 0]), i1 = vdupq_n_f64(inv[kb + 1]),
                          i2 = vdupq_n_f64(inv[kb + 2]), i3 = vdupq_n_f64(inv[kb + 3]);
        const float64x2_t u01 = vdupq_n_f64(c1[kb + 0]);
        const float64x2_t u02 = vdupq_n_f64(c2[kb + 0]), u12 = vdupq_n_f64(c2[kb + 1]);
        const float64x2_t u03 = vdupq_n_f64(c3[kb + 0]), u13 = vdupq_n_f64(c3[kb + 1]),
                          u23 = vdupq_n_f64(c3[kb + 2]);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t b0 = vld1q_f64(row(kb + 0) + 2 * g);
            float64x2_t b1 = vld1q_f64(row(kb + 1) + 2 * g);
            float64x2_t b2 = vld1q_f64(row(kb + 2) + 2 * g);
            float64x2_t b3 = vld1q_f64(row(kb + 3) + 2 * g);
            if (kb > 0) {
                b0 = vsubq_f64(b0, acc[0][g]);
                b1 = vsubq_f64(b1, acc[1][g]);
                b2 = vsubq_f64(b2, acc[2][g]);
                b3 = vsubq_f64(b3, acc[3][g]);
            }
            float64x2_t y0 = vmulq_f64(b0, i0);
            float64x2_t y1 = vmulq_f64(vfmsq_f64(b1, u01, y0), i1);
            float64x2_t y2 = vmulq_f64(vfmsq_f64(vfmsq_f64(b2, u02, y0), u12, y1), i2);
            float64x2_t y3 = vmulq_f64(vfmsq_f64(vfmsq_f64(vfmsq_f64(b3, u03, y0), u13, y1), u23, y2), i3);
            vst1q_f64(row(kb + 0) + 2 * g, y0);
            vst1q_f64(row(kb + 1) + 2 * g, y1);
            vst1q_f64(row(kb + 2) + 2 * g, y2);
            vst1q_f64(row(kb + 3) + 2 * g, y3);
        }
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        const float64x2_t ik = vdupq_n_f64(inv[k]);
        float64x2_t s[G];
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) s[g] = vld1q_f64(row(k) + 2 * g);
        for (int i = 0; i < k; ++i) {
            const float64x2_t f = vdupq_n_f64(ck[i]);
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) s[g] = vfmsq_f64(s[g], f, vld1q_f64(row(i) + 2 * g));
        }
        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) vst1q_f64(row(k) + 2 * g, vmulq_f64(s[g], ik));
    }

    // 2. Back substitution: L^T * Z = Y (4-pivot blocked)
    int ktop = n;
    const int rem = n & 3;
    if (rem > 0) {
        const int kb0 = n - rem;
        for (int k = n - 1; k >= kb0; --k) {
            const double *ck = col(k);
            float64x2_t s[G];
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) s[g] = vld1q_f64(row(k) + 2 * g);
            for (int i = k + 1; i < n; ++i) {
                const float64x2_t f = vdupq_n_f64(ck[i]);
                RECLU_FULL_UNROLL
                for (int g = 0; g < G; ++g) s[g] = vfmsq_f64(s[g], f, vld1q_f64(row(i) + 2 * g));
            }
            RECLU_FULL_UNROLL
            for (int g = 0; g < G; ++g) vst1q_f64(row(k) + 2 * g, s[g]);
        }
        ktop = kb0;
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double *c0 = col(k0 + 0), *c1 = col(k0 + 1),
                     *c2 = col(k0 + 2), *c3 = col(k0 + 3);
        float64x2_t acc[4][G];
        if (k0 + 4 < n) {
            dgetrs_dot4_lanes_neon<G>(X, c0, c1, c2, c3, k0 + 4, n, acc);
        }

        const float64x2_t l32 = vdupq_n_f64(c2[k0 + 3]);
        const float64x2_t l31 = vdupq_n_f64(c1[k0 + 3]), l21 = vdupq_n_f64(c1[k0 + 2]);
        const float64x2_t l30 = vdupq_n_f64(c0[k0 + 3]), l20 = vdupq_n_f64(c0[k0 + 2]),
                          l10 = vdupq_n_f64(c0[k0 + 1]);

        RECLU_FULL_UNROLL
        for (int g = 0; g < G; ++g) {
            float64x2_t b0 = vld1q_f64(row(k0 + 0) + 2 * g);
            float64x2_t b1 = vld1q_f64(row(k0 + 1) + 2 * g);
            float64x2_t b2 = vld1q_f64(row(k0 + 2) + 2 * g);
            float64x2_t b3 = vld1q_f64(row(k0 + 3) + 2 * g);
            if (k0 + 4 < n) {
                b0 = vsubq_f64(b0, acc[0][g]);
                b1 = vsubq_f64(b1, acc[1][g]);
                b2 = vsubq_f64(b2, acc[2][g]);
                b3 = vsubq_f64(b3, acc[3][g]);
            }
            float64x2_t z3 = b3;
            float64x2_t z2 = vfmsq_f64(b2, l32, z3);
            float64x2_t z1 = vfmsq_f64(vfmsq_f64(b1, l31, z3), l21, z2);
            float64x2_t z0 = vfmsq_f64(vfmsq_f64(vfmsq_f64(b0, l30, z3), l20, z2), l10, z1);
            vst1q_f64(row(k0 + 0) + 2 * g, z0);
            vst1q_f64(row(k0 + 1) + 2 * g, z1);
            vst1q_f64(row(k0 + 2) + 2 * g, z2);
            vst1q_f64(row(k0 + 3) + 2 * g, z3);
        }
    }

    // 3. Reverse row interchanges directly in row-major X and unpack
    dgetrs_swap_lanes<G, true>(n, ipiv, X);
    dgetrs_unpack_lanes<G>(n, X, B, ldb);
}

// ============================================================================
// Unified multi-RHS and top-level dispatch (separate noinline frame keeps
// the 16 KB row-major scratch buffer off the nrhs == 1 hot path)
// ============================================================================

template<bool Trans>
__attribute__((noinline))
inline void dgetrs_neon_multi(int n, int nrhs,
                              const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                              const int * RECLU_RESTRICT ipiv,
                              const double * RECLU_RESTRICT inv,
                              double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    constexpr int kStackMax = 256;
    alignas(16) double x_stack[kStackMax * 8];
    std::vector<double> x_heap;
    double *X = x_stack;
    if (n > kStackMax) {
        x_heap.resize(static_cast<std::size_t>(n) * 8);
        X = x_heap.data();
    }

    auto run_lanes = [&](auto g_tag, int r) {
        constexpr int G = decltype(g_tag)::value;
        double *Br = B + r * ldb;
        if constexpr (!Trans) dgetrs_solve_lanes_neon<G>(n, A, lda, ipiv, inv, Br, ldb, X);
        else                  dgetrs_solve_lanes_t_neon<G>(n, A, lda, ipiv, inv, Br, ldb, X);
    };

    int r = 0;
    for (; r + 8 <= nrhs; r += 8) run_lanes(std::integral_constant<int, 4>{}, r);
    for (; r + 4 <= nrhs; r += 4) run_lanes(std::integral_constant<int, 2>{}, r);
    for (; r + 2 <= nrhs; r += 2) run_lanes(std::integral_constant<int, 1>{}, r);
    if (r < nrhs) {
        double *Br = B + r * ldb;
        if constexpr (!Trans) dgetrs_solve_1_neon(n, A, lda, ipiv, inv, Br);
        else                  dgetrs_solve_1_t_neon(n, A, lda, ipiv, inv, Br);
    }
}

template<bool Trans>
inline void dgetrs_neon_dispatch(int n, int nrhs,
                                 const double * RECLU_RESTRICT A, int lda,
                                 const int * RECLU_RESTRICT ipiv,
                                 double * RECLU_RESTRICT B, int ldb)
{
    constexpr int kStackInv = 256;
    alignas(16) double inv_stack[kStackInv];
    std::vector<double> inv_heap;
    double *inv = inv_stack;
    if (n > kStackInv) { inv_heap.resize(n); inv = inv_heap.data(); }

    if (RECLU_UNLIKELY(!dgetrs_diag_recip_neon(n, A, lda, inv))) {
        if constexpr (!Trans) dgetrs_scalar_n(n, nrhs, A, lda, ipiv, B, ldb);
        else                  dgetrs_scalar_t(n, nrhs, A, lda, ipiv, B, ldb);
        return;
    }

    if (nrhs == 1) {
        if constexpr (!Trans) dgetrs_solve_1_neon(n, A, lda, ipiv, inv, B);
        else                  dgetrs_solve_1_t_neon(n, A, lda, ipiv, inv, B);
    } else {
        dgetrs_neon_multi<Trans>(n, nrhs, A, lda, ipiv, inv, B, ldb);
    }
}

inline void dgetrs_neon_n(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    dgetrs_neon_dispatch<false>(n, nrhs, A, lda, ipiv, B, ldb);
}

inline void dgetrs_neon_t(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    dgetrs_neon_dispatch<true>(n, nrhs, A, lda, ipiv, B, ldb);
}

#endif // RECLU_DGETRS_NEON_HPP
