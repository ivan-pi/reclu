#ifndef RECLU_DGETRS_AVX2_HPP
#define RECLU_DGETRS_AVX2_HPP

// x86-64 AVX2/FMA LU triangular solve (DGETRS) built on reclu_simd.hpp:
//   * Upfront vectorized reciprocal diagonal inv[k] = 1.0 / U(k, k)
//   * Both TRANS='N' and TRANS='T'/'C':
//       - nrhs = 1: 4-pivot blocked forward/back substitution using sweep_rows
//                   (16-row AVX2 AXPY with alignment peeling; dual-acc 4-col DOT)
//       - nrhs >= 2: 4-pivot blocked row-major packed lanes (W = 8, 4, 2 RHS;
//                    zero horizontal reductions)

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"
#include "reclu_simd.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// --- 1. Upfront diagonal reciprocal check -----------------------------------

inline bool dgetrs_diag_recip_avx2(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                   double * RECLU_RESTRICT inv)
{
    constexpr double sfmin = std::numeric_limits<double>::min();
    const std::ptrdiff_t step = lda + 1;
    const Vec<4> one = Vec<4>::broadcast(1.0);
    const Vec<4> vsf = Vec<4>::broadcast(sfmin);
    int all_ok = 1;

    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const Vec<4> v = Vec<4>::gather(A + k * step, step);
        const Vec<4> r = one / v;
        if (RECLU_UNLIKELY((ge_mask(abs(v), vsf) & ge_mask(abs(r), vsf)) != 0xFu)) all_ok = 0;
        r.store(inv + k);
    }
    for (; k < n; ++k) {
        const double d = A[k * step], r = 1.0 / d;
        if (RECLU_UNLIKELY(!(std::fabs(d) >= sfmin && std::fabs(r) >= sfmin))) all_ok = 0;
        inv[k] = r;
    }
    return all_ok != 0;
}

// --- 2. Single-RHS column streaming primitives (AXPY & multi-column DOT) ----

// x[r0..r1-1] -= sum_{q=0..K-1} cols[q][r0..r1-1] * xs[q]
template <int K>
RECLU_ALWAYS_INLINE void dgetrs_stream_1rhs(double * RECLU_RESTRICT x,
                                            const double * RECLU_RESTRICT const cols[K],
                                            const double xs[K], int r0, int r1)
{
    const int len = r1 - r0;
    if (len <= 0) return;

    Vec<4> vu[K][1];
    RECLU_FULL_UNROLL
    for (int q = 0; q < K; ++q) vu[q][0] = Vec<4>::broadcast(xs[q]);

    sweep_rows<4, 2, 1, false>(len, nullptr, 0, [&](auto chunk, int i) {
        constexpr int CW = decltype(chunk)::width, CM = decltype(chunk)::mr;
        auto C = Tile<CW, CM, 1>::load(x + r0 + i, 0);
        RECLU_FULL_UNROLL
        for (int q = 0; q < K; ++q)
            C.fnmadd_outer(ColVec<CW, CM>::load(cols[q] + r0 + i), vu[q]);
        C.store(x + r0 + i, 0);
    });
}

// out[q] = sum_{i=r0..r1-1} cols[q][i] * x[i], q = 0..K-1
template <int K>
RECLU_ALWAYS_INLINE void dgetrs_dot_1rhs(const double * RECLU_RESTRICT x,
                                         const double * RECLU_RESTRICT const cols[K],
                                         int r0, int r1, double out[K])
{
    Vec<4> s0[K], s1[K];
    RECLU_FULL_UNROLL
    for (int q = 0; q < K; ++q) s0[q] = s1[q] = Vec<4>::zero();

    sweep_rows<4, 2, 1, false>(r1 - r0, nullptr, 0, [&](auto chunk, int i) {
        constexpr int CW = decltype(chunk)::width, CM = decltype(chunk)::mr;
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < CM; ++ii) {
            const int idx = r0 + i + CW * ii;
            const Vec<CW> xv = Vec<CW>::load(x + idx);
            Vec<4> (&acc)[K] = (ii == 0) ? s0 : s1;
            RECLU_FULL_UNROLL
            for (int q = 0; q < K; ++q) {
                const Vec<CW> cv = Vec<CW>::load(cols[q] + idx);
                if constexpr (CW == 4) acc[q] = fmadd(cv, xv, acc[q]);
                else                   acc[q] = acc[q] + Vec<4>::zext(cv * xv);
            }
        }
    });

    RECLU_FULL_UNROLL
    for (int q = 0; q < K; ++q) out[q] = hsum(s0[q] + s1[q]);
}

// --- 3. Packed row-major RHS-in-lanes primitives (W = V * G: 8, 4, or 2) ----

template <int V, int G>
struct RowVec {
    Vec<V> g[G];
    static constexpr int rhs_w = V * G;

    static RECLU_ALWAYS_INLINE RowVec zero() {
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = Vec<V>::zero();
        return r;
    }
    static RECLU_ALWAYS_INLINE RowVec load(const double * RECLU_RESTRICT p) {
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = Vec<V>::load(p + V * j);
        return r;
    }
    RECLU_ALWAYS_INLINE void store(double * RECLU_RESTRICT p) const {
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) g[j].store(p + V * j);
    }

    friend RECLU_ALWAYS_INLINE RowVec operator+(const RowVec& a, const RowVec& b) {
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = a.g[j] + b.g[j];
        return r;
    }
    friend RECLU_ALWAYS_INLINE RowVec operator-(const RowVec& a, const RowVec& b) {
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = a.g[j] - b.g[j];
        return r;
    }
    friend RECLU_ALWAYS_INLINE RowVec operator*(const RowVec& a, double s) {
        const Vec<V> vs = Vec<V>::broadcast(s);
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = a.g[j] * vs;
        return r;
    }
    friend RECLU_ALWAYS_INLINE RowVec fmadd(double a, const RowVec& x, const RowVec& c) {
        const Vec<V> va = Vec<V>::broadcast(a);
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = fmadd(va, x.g[j], c.g[j]);
        return r;
    }
    friend RECLU_ALWAYS_INLINE RowVec fnmadd(double a, const RowVec& x, const RowVec& c) {
        const Vec<V> va = Vec<V>::broadcast(a);
        RowVec r;
        RECLU_FULL_UNROLL
        for (int j = 0; j < G; ++j) r.g[j] = fnmadd(va, x.g[j], c.g[j]);
        return r;
    }
};

template <int V, int G>
inline void dgetrs_pack_lanes(int n, const double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                              double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = V * G;
    for (int i = 0; i < n; ++i) {
        double *dst = X + i * W;
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) dst[r] = B[i + r * ldb];
    }
}

template <int V, int G>
inline void dgetrs_unpack_lanes(int n, const double * RECLU_RESTRICT X,
                                double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    constexpr std::ptrdiff_t W = V * G;
    for (int i = 0; i < n; ++i) {
        const double *src = X + i * W;
        RECLU_FULL_UNROLL
        for (int r = 0; r < W; ++r) B[i + r * ldb] = src[r];
    }
}

template <int V, int G, bool Reverse>
inline void dgetrs_swap_lanes(int n, const int * RECLU_RESTRICT ipiv, double * RECLU_RESTRICT X)
{
    constexpr std::ptrdiff_t W = V * G;
    auto swap_row = [&](int i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) {
            auto a = RowVec<V, G>::load(X + i * W);
            auto b = RowVec<V, G>::load(X + ip * W);
            b.store(X + i * W);
            a.store(X + ip * W);
        }
    };
    if constexpr (!Reverse) { for (int i = 0; i < n; ++i) swap_row(i); }
    else                    { for (int i = n - 1; i >= 0; --i) swap_row(i); }
}

// X[r0..r1-1, :] -= sum_{q=0..3} cols[q][r0..r1-1] * xk[q]
template <int V, int G>
RECLU_ALWAYS_INLINE void dgetrs_stream4_lanes(double * RECLU_RESTRICT X,
                                              const double * RECLU_RESTRICT const cols[4],
                                              const RowVec<V, G> xk[4], int r0, int r1)
{
    using RV = RowVec<V, G>;
    constexpr std::ptrdiff_t W = RV::rhs_w;
    constexpr int R = (G == 1) ? 4 : 2; // break 4-cycle FMA dependency chain

    int i = r0;
    for (; i + R <= r1; i += R) {
        RV v[R];
        RECLU_FULL_UNROLL
        for (int rr = 0; rr < R; ++rr) v[rr] = RV::load(X + (i + rr) * W);
        RECLU_FULL_UNROLL
        for (int q = 0; q < 4; ++q)
            RECLU_FULL_UNROLL
            for (int rr = 0; rr < R; ++rr)
                v[rr] = fnmadd(cols[q][i + rr], xk[q], v[rr]);
        RECLU_FULL_UNROLL
        for (int rr = 0; rr < R; ++rr) v[rr].store(X + (i + rr) * W);
    }
    for (; i < r1; ++i) {
        RV v = RV::load(X + i * W);
        RECLU_FULL_UNROLL
        for (int q = 0; q < 4; ++q) v = fnmadd(cols[q][i], xk[q], v);
        v.store(X + i * W);
    }
}

// acc[q] = sum_{i=r0..r1-1} cols[q][i] * X[i, :] (q = 0..3; zero hsums)
template <int V, int G>
RECLU_ALWAYS_INLINE void dgetrs_dot4_lanes(const double * RECLU_RESTRICT X,
                                           const double * RECLU_RESTRICT const cols[4],
                                           int r0, int r1, RowVec<V, G> acc[4])
{
    using RV = RowVec<V, G>;
    constexpr std::ptrdiff_t W = RV::rhs_w;

    if constexpr (G == 1) {
        // Dual accumulator banks (8 total registers) saturate both FMA ports.
        RV a0[4], a1[4];
        RECLU_FULL_UNROLL
        for (int q = 0; q < 4; ++q) a0[q] = a1[q] = RV::zero();
        int i = r0;
        for (; i + 2 <= r1; i += 2) {
            const RV x0 = RV::load(X + i * W), x1 = RV::load(X + (i + 1) * W);
            RECLU_FULL_UNROLL
            for (int q = 0; q < 4; ++q) {
                a0[q] = fmadd(cols[q][i + 0], x0, a0[q]);
                a1[q] = fmadd(cols[q][i + 1], x1, a1[q]);
            }
        }
        if (i < r1) {
            const RV x0 = RV::load(X + i * W);
            RECLU_FULL_UNROLL
            for (int q = 0; q < 4; ++q) a0[q] = fmadd(cols[q][i], x0, a0[q]);
        }
        RECLU_FULL_UNROLL
        for (int q = 0; q < 4; ++q) acc[q] = a0[q] + a1[q];
    } else {
        // G == 2 already keeps 4 * 2 = 8 independent YMM accumulator chains.
        RECLU_FULL_UNROLL
        for (int q = 0; q < 4; ++q) acc[q] = RV::zero();
        for (int i = r0; i < r1; ++i) {
            const RV x0 = RV::load(X + i * W);
            RECLU_FULL_UNROLL
            for (int q = 0; q < 4; ++q) acc[q] = fmadd(cols[q][i], x0, acc[q]);
        }
    }
}

// --- 4. TRANS = 'N' solvers: x := U^{-1} * L^{-1} * P * b -------------------

inline void dgetrs_solve_1_n(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                             const int * RECLU_RESTRICT ipiv,
                             const double * RECLU_RESTRICT inv,
                             double * RECLU_RESTRICT x)
{
    auto col = [&](int k) -> const double * { return A + k * lda; };

    for (int i = 0; i < n; ++i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) { const double t = x[i]; x[i] = x[ip]; x[ip] = t; }
    }

    // Forward L * y = P * b (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double * RECLU_RESTRICT c[4] = { col(kb), col(kb + 1), col(kb + 2), col(kb + 3) };
        const double x0 = x[kb + 0];
        const double x1 = x[kb + 1] - c[0][kb + 1] * x0;
        const double x2 = x[kb + 2] - c[0][kb + 2] * x0 - c[1][kb + 2] * x1;
        const double x3 = x[kb + 3] - c[0][kb + 3] * x0 - c[1][kb + 3] * x1 - c[2][kb + 3] * x2;
        x[kb + 1] = x1; x[kb + 2] = x2; x[kb + 3] = x3;
        const double xs[4] = { x0, x1, x2, x3 };
        dgetrs_stream_1rhs<4>(x, c, xs, kb + 4, n);
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k), xk = x[k];
        for (int i = k + 1; i < n; ++i) x[i] -= ck[i] * xk;
    }

    // Back U * x = y (vectorized n & 3 remainder + 4-pivot blocked)
    const int ktop = n - (n & 3);
    for (int k = n - 1; k >= ktop; --k) {
        const double * RECLU_RESTRICT ck[1] = { col(k) };
        const double xk[1] = { x[k] * inv[k] };
        x[k] = xk[0];
        dgetrs_stream_1rhs<1>(x, ck, xk, 0, k);
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double * RECLU_RESTRICT c[4] = { col(k0), col(k0 + 1), col(k0 + 2), col(k0 + 3) };
        const double x3 = x[k0 + 3] * inv[k0 + 3];
        const double x2 = (x[k0 + 2] - c[3][k0 + 2] * x3) * inv[k0 + 2];
        const double x1 = (x[k0 + 1] - c[3][k0 + 1] * x3 - c[2][k0 + 1] * x2) * inv[k0 + 1];
        const double x0 = (x[k0 + 0] - c[3][k0 + 0] * x3 - c[2][k0 + 0] * x2 - c[1][k0 + 0] * x1) * inv[k0 + 0];
        x[k0 + 0] = x0; x[k0 + 1] = x1; x[k0 + 2] = x2; x[k0 + 3] = x3;
        const double xs[4] = { x0, x1, x2, x3 };
        dgetrs_stream_1rhs<4>(x, c, xs, 0, k0);
    }
}

template <int V, int G>
inline void dgetrs_solve_lanes_n(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                 const int * RECLU_RESTRICT ipiv,
                                 const double * RECLU_RESTRICT inv,
                                 double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                                 double * RECLU_RESTRICT X)
{
    using RV = RowVec<V, G>;
    constexpr std::ptrdiff_t W = RV::rhs_w;
    auto col = [&](int k) -> const double * { return A + k * lda; };
    auto row = [&](int i) -> double * { return X + i * W; };

    dgetrs_pack_lanes<V, G>(n, B, ldb, X);
    dgetrs_swap_lanes<V, G, false>(n, ipiv, X);

    // Forward L * Y = P * B
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double * RECLU_RESTRICT c[4] = { col(kb), col(kb + 1), col(kb + 2), col(kb + 3) };
        const RV v0 = RV::load(row(kb + 0));
        const RV v1 = fnmadd(c[0][kb + 1], v0, RV::load(row(kb + 1)));
        const RV v2 = fnmadd(c[1][kb + 2], v1, fnmadd(c[0][kb + 2], v0, RV::load(row(kb + 2))));
        const RV v3 = fnmadd(c[2][kb + 3], v2, fnmadd(c[1][kb + 3], v1, fnmadd(c[0][kb + 3], v0, RV::load(row(kb + 3)))));
        v1.store(row(kb + 1)); v2.store(row(kb + 2)); v3.store(row(kb + 3));
        const RV xk[4] = { v0, v1, v2, v3 };
        if (kb + 4 < n) dgetrs_stream4_lanes<V, G>(X, c, xk, kb + 4, n);
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        const RV vk = RV::load(row(k));
        for (int i = k + 1; i < n; ++i)
            fnmadd(ck[i], vk, RV::load(row(i))).store(row(i));
    }

    // Back U * X = Y
    const int ktop = n - (n & 3);
    for (int k = n - 1; k >= ktop; --k) {
        const double *ck = col(k);
        const RV vk = RV::load(row(k)) * inv[k];
        vk.store(row(k));
        for (int i = 0; i < k; ++i)
            fnmadd(ck[i], vk, RV::load(row(i))).store(row(i));
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double * RECLU_RESTRICT c[4] = { col(k0), col(k0 + 1), col(k0 + 2), col(k0 + 3) };
        const RV v3 = RV::load(row(k0 + 3)) * inv[k0 + 3];
        const RV v2 = fnmadd(c[3][k0 + 2], v3, RV::load(row(k0 + 2))) * inv[k0 + 2];
        const RV v1 = fnmadd(c[2][k0 + 1], v2, fnmadd(c[3][k0 + 1], v3, RV::load(row(k0 + 1)))) * inv[k0 + 1];
        const RV v0 = fnmadd(c[1][k0 + 0], v1, fnmadd(c[2][k0 + 0], v2, fnmadd(c[3][k0 + 0], v3, RV::load(row(k0 + 0))))) * inv[k0 + 0];
        v0.store(row(k0 + 0)); v1.store(row(k0 + 1)); v2.store(row(k0 + 2)); v3.store(row(k0 + 3));
        const RV xk[4] = { v0, v1, v2, v3 };
        if (k0 > 0) dgetrs_stream4_lanes<V, G>(X, c, xk, 0, k0);
    }

    dgetrs_unpack_lanes<V, G>(n, X, B, ldb);
}

// --- 5. TRANS = 'T'/'C' solvers: x := P^T * L^{-T} * U^{-T} * b ------------

inline void dgetrs_solve_1_t(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                             const int * RECLU_RESTRICT ipiv,
                             const double * RECLU_RESTRICT inv,
                             double * RECLU_RESTRICT x)
{
    auto col = [&](int k) -> const double * { return A + k * lda; };

    // Forward U^T * y = b (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double * RECLU_RESTRICT c[4] = { col(kb), col(kb + 1), col(kb + 2), col(kb + 3) };
        double d[4] = { 0.0, 0.0, 0.0, 0.0 };
        if (kb > 0) dgetrs_dot_1rhs<4>(x, c, 0, kb, d);
        const double y0 = (x[kb + 0] - d[0]) * inv[kb + 0];
        const double y1 = (x[kb + 1] - d[1] - c[1][kb + 0] * y0) * inv[kb + 1];
        const double y2 = (x[kb + 2] - d[2] - c[2][kb + 0] * y0 - c[2][kb + 1] * y1) * inv[kb + 2];
        const double y3 = (x[kb + 3] - d[3] - c[3][kb + 0] * y0 - c[3][kb + 1] * y1 - c[3][kb + 2] * y2) * inv[kb + 3];
        x[kb + 0] = y0; x[kb + 1] = y1; x[kb + 2] = y2; x[kb + 3] = y3;
    }
    for (int k = kb; k < n; ++k) {
        const double * RECLU_RESTRICT ck[1] = { col(k) };
        double d[1] = { 0.0 };
        if (k > 0) dgetrs_dot_1rhs<1>(x, ck, 0, k, d);
        x[k] = (x[k] - d[0]) * inv[k];
    }

    // Back L^T * z = y (4-pivot blocked)
    const int ktop = n - (n & 3);
    for (int k = n - 1; k >= ktop; --k) {
        const double *ck = col(k);
        double s = x[k];
        for (int i = k + 1; i < n; ++i) s -= ck[i] * x[i];
        x[k] = s;
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double * RECLU_RESTRICT c[4] = { col(k0), col(k0 + 1), col(k0 + 2), col(k0 + 3) };
        double d[4] = { 0.0, 0.0, 0.0, 0.0 };
        if (k0 + 4 < n) dgetrs_dot_1rhs<4>(x, c, k0 + 4, n, d);
        const double z3 = x[k0 + 3] - d[3];
        const double z2 = x[k0 + 2] - d[2] - c[2][k0 + 3] * z3;
        const double z1 = x[k0 + 1] - d[1] - c[1][k0 + 3] * z3 - c[1][k0 + 2] * z2;
        const double z0 = x[k0 + 0] - d[0] - c[0][k0 + 3] * z3 - c[0][k0 + 2] * z2 - c[0][k0 + 1] * z1;
        x[k0 + 0] = z0; x[k0 + 1] = z1; x[k0 + 2] = z2; x[k0 + 3] = z3;
    }

    for (int i = n - 1; i >= 0; --i) {
        const int ip = ipiv[i] - 1;
        if (ip != i) { const double t = x[i]; x[i] = x[ip]; x[ip] = t; }
    }
}

template <int V, int G>
inline void dgetrs_solve_lanes_t(int n, const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                 const int * RECLU_RESTRICT ipiv,
                                 const double * RECLU_RESTRICT inv,
                                 double * RECLU_RESTRICT B, std::ptrdiff_t ldb,
                                 double * RECLU_RESTRICT X)
{
    using RV = RowVec<V, G>;
    constexpr std::ptrdiff_t W = RV::rhs_w;
    auto col = [&](int k) -> const double * { return A + k * lda; };
    auto row = [&](int i) -> double * { return X + i * W; };

    dgetrs_pack_lanes<V, G>(n, B, ldb, X);

    // Forward U^T * Y = B (4-pivot blocked)
    int kb = 0;
    for (; kb + 4 <= n; kb += 4) {
        const double * RECLU_RESTRICT c[4] = { col(kb), col(kb + 1), col(kb + 2), col(kb + 3) };
        RV b0 = RV::load(row(kb + 0)), b1 = RV::load(row(kb + 1));
        RV b2 = RV::load(row(kb + 2)), b3 = RV::load(row(kb + 3));
        if (kb > 0) {
            RV acc[4];
            dgetrs_dot4_lanes<V, G>(X, c, 0, kb, acc);
            b0 = b0 - acc[0]; b1 = b1 - acc[1]; b2 = b2 - acc[2]; b3 = b3 - acc[3];
        }
        const RV y0 = b0 * inv[kb + 0];
        const RV y1 = fnmadd(c[1][kb + 0], y0, b1) * inv[kb + 1];
        const RV y2 = fnmadd(c[2][kb + 1], y1, fnmadd(c[2][kb + 0], y0, b2)) * inv[kb + 2];
        const RV y3 = fnmadd(c[3][kb + 2], y2, fnmadd(c[3][kb + 1], y1, fnmadd(c[3][kb + 0], y0, b3))) * inv[kb + 3];
        y0.store(row(kb + 0)); y1.store(row(kb + 1)); y2.store(row(kb + 2)); y3.store(row(kb + 3));
    }
    for (int k = kb; k < n; ++k) {
        const double *ck = col(k);
        RV s = RV::load(row(k));
        for (int i = 0; i < k; ++i) s = fnmadd(ck[i], RV::load(row(i)), s);
        (s * inv[k]).store(row(k));
    }

    // Back L^T * Z = Y (4-pivot blocked)
    const int ktop = n - (n & 3);
    for (int k = n - 1; k >= ktop; --k) {
        const double *ck = col(k);
        RV s = RV::load(row(k));
        for (int i = k + 1; i < n; ++i) s = fnmadd(ck[i], RV::load(row(i)), s);
        s.store(row(k));
    }
    for (int k0 = ktop - 4; k0 >= 0; k0 -= 4) {
        const double * RECLU_RESTRICT c[4] = { col(k0), col(k0 + 1), col(k0 + 2), col(k0 + 3) };
        RV b0 = RV::load(row(k0 + 0)), b1 = RV::load(row(k0 + 1));
        RV b2 = RV::load(row(k0 + 2)), b3 = RV::load(row(k0 + 3));
        if (k0 + 4 < n) {
            RV acc[4];
            dgetrs_dot4_lanes<V, G>(X, c, k0 + 4, n, acc);
            b0 = b0 - acc[0]; b1 = b1 - acc[1]; b2 = b2 - acc[2]; b3 = b3 - acc[3];
        }
        const RV z3 = b3;
        const RV z2 = fnmadd(c[2][k0 + 3], z3, b2);
        const RV z1 = fnmadd(c[1][k0 + 2], z2, fnmadd(c[1][k0 + 3], z3, b1));
        const RV z0 = fnmadd(c[0][k0 + 1], z1, fnmadd(c[0][k0 + 2], z2, fnmadd(c[0][k0 + 3], z3, b0)));
        z0.store(row(k0 + 0)); z1.store(row(k0 + 1)); z2.store(row(k0 + 2)); z3.store(row(k0 + 3));
    }

    dgetrs_swap_lanes<V, G, true>(n, ipiv, X);
    dgetrs_unpack_lanes<V, G>(n, X, B, ldb);
}

// --- 6. Unified multi-RHS and top-level dispatch ----------------------------

template <bool Trans>
RECLU_NOINLINE void dgetrs_avx2_multi(int n, int nrhs,
                                      const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
                                      const int * RECLU_RESTRICT ipiv,
                                      const double * RECLU_RESTRICT inv,
                                      double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    constexpr int kStackMax = 256;
    alignas(32) double x_stack[kStackMax * 8];
    std::vector<double> x_heap;
    double *X = x_stack;
    if (n > kStackMax) {
        x_heap.resize(static_cast<std::size_t>(n) * 8);
        X = x_heap.data();
    }

    auto run_lanes = [&](auto v_tag, auto g_tag, int r) {
        constexpr int V = decltype(v_tag)::value, G = decltype(g_tag)::value;
        double *Br = B + r * ldb;
        if constexpr (!Trans) dgetrs_solve_lanes_n<V, G>(n, A, lda, ipiv, inv, Br, ldb, X);
        else                  dgetrs_solve_lanes_t<V, G>(n, A, lda, ipiv, inv, Br, ldb, X);
    };

    int r = 0;
    for (; r + 8 <= nrhs; r += 8) run_lanes(RecluStripW<4>{}, RecluStripW<2>{}, r);
    for (; r + 4 <= nrhs; r += 4) run_lanes(RecluStripW<4>{}, RecluStripW<1>{}, r);
    for (; r + 2 <= nrhs; r += 2) run_lanes(RecluStripW<2>{}, RecluStripW<1>{}, r);
    if (r < nrhs) {
        double *Br = B + r * ldb;
        if constexpr (!Trans) dgetrs_solve_1_n(n, A, lda, ipiv, inv, Br);
        else                  dgetrs_solve_1_t(n, A, lda, ipiv, inv, Br);
    }
}

template <bool Trans>
inline void dgetrs_avx2_dispatch(int n, int nrhs,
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
        if constexpr (!Trans) dgetrs_scalar_n(n, nrhs, A, lda, ipiv, B, ldb);
        else                  dgetrs_scalar_t(n, nrhs, A, lda, ipiv, B, ldb);
        return;
    }

    if (nrhs == 1) {
        if constexpr (!Trans) dgetrs_solve_1_n(n, A, lda, ipiv, inv, B);
        else                  dgetrs_solve_1_t(n, A, lda, ipiv, inv, B);
    } else {
        dgetrs_avx2_multi<Trans>(n, nrhs, A, lda, ipiv, inv, B, ldb);
    }
}

inline void dgetrs_avx2_n(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    dgetrs_avx2_dispatch<false>(n, nrhs, A, lda, ipiv, B, ldb);
}

inline void dgetrs_avx2_t(int n, int nrhs,
                          const double * RECLU_RESTRICT A, int lda,
                          const int * RECLU_RESTRICT ipiv,
                          double * RECLU_RESTRICT B, int ldb)
{
    dgetrs_avx2_dispatch<true>(n, nrhs, A, lda, ipiv, B, ldb);
}

#endif // RECLU_DGETRS_AVX2_HPP
