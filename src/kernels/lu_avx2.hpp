#ifndef RECLU_LU_AVX2_HPP
#define RECLU_LU_AVX2_HPP

// x86-64 AVX2/FMA LU micro-kernels expressed on top of reclu_simd.hpp:
//   1. Partial-pivot search (find_pivot_avx2)
//   2. Unified rank-K update engine (dger, dger4, fused dger4+pivot,
//      fused left-looking column update+pivot)
//   3. Write-once unit-lower TRSM (ltri_small_panel_avx2, ltri_base_avx2)

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"
#include "reclu_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// --- 1. Pivot search & fused pivot-tracking policy --------------------------

template <int W, int BlkLen>
RECLU_ALWAYS_INLINE unsigned blk_eq_mask(const double* RECLU_RESTRICT blk, Vec<W> vbest) {
    static_assert(BlkLen % W == 0 && BlkLen <= 32, "BlkLen must be multiple of W and <= 32");
    unsigned mask = 0;
    RECLU_FULL_UNROLL
    for (int v = 0; v < BlkLen / W; ++v)
        mask |= eq_mask(abs(Vec<W>::load(blk + W * v)), vbest) << (W * v);
    return mask;
}

template <int W, bool Enabled>
struct PivotTracker {
    template <int CW, int CM> RECLU_ALWAYS_INLINE void observe(const ColVec<CW, CM>&, int) {}
    RECLU_ALWAYS_INLINE int finish(const double*, int) const { return 0; }
};

// NaN-safe fused pivot tracker (constant -1.0 seed guarantees non-NaN max).
template <int W>
struct PivotTracker<W, true> {
    Vec<W> neg1 = Vec<W>::broadcast(-1.0), vgmax = Vec<W>::broadcast(-1.0);
    double gmax = -1.0;
    int    best_blk = -1, best_idx = 0;

    template <int CW, int CM>
    RECLU_ALWAYS_INLINE void observe(const ColVec<CW, CM>& col, int row) {
        if constexpr (CW == 1 && CM == 1) {
            const double av = std::fabs(col.r[0].raw);
            if (av > gmax) { gmax = av; vgmax = Vec<W>::broadcast(av); best_idx = row; best_blk = -1; }
        } else if constexpr (CM == 1) {
            const Vec<CW> a0 = abs(col.r[0]), cmax = max(a0, neg1.template narrow<CW>());
            if (RECLU_UNLIKELY(gt_mask(cmax, vgmax.template narrow<CW>()) != 0)) {
                const Vec<CW> vmax = hmax_bcast(cmax);
                gmax = vmax.lane0(); vgmax = Vec<W>::broadcast(gmax);
                const unsigned m = eq_mask(a0, vmax);
                best_idx = row + (RECLU_LIKELY(m != 0) ? __builtin_ctz(m) : 0);
                best_blk = -1;
            }
        } else {
            static_assert(CW == W && CM % 2 == 0, "expected even MR for full-width chunk");
            RECLU_FULL_UNROLL
            for (int ii = 0; ii < CM; ii += 2) {
                const Vec<W> cmax = max(abs(col.r[ii + 1]), max(abs(col.r[ii]), neg1));
                if (RECLU_UNLIKELY(gt_mask(cmax, vgmax) != 0)) {
                    vgmax = hmax_bcast(cmax); gmax = vgmax.lane0(); best_blk = row + W * ii;
                }
            }
        }
    }

    RECLU_ALWAYS_INLINE int finish(const double* RECLU_RESTRICT col, int m) const {
        int idx = best_idx;
        if (best_blk >= 0) {
            const unsigned mask = blk_eq_mask<W, 2 * W>(col + best_blk, vgmax);
            idx = best_blk + (RECLU_LIKELY(mask != 0) ? __builtin_ctz(mask) : 0);
        }
        if (m > 0 && !(std::fabs(col[idx]) > std::fabs(col[0]))) idx = 0;
        return idx;
    }
};

template <int W, int BlkLen>
RECLU_ALWAYS_INLINE Vec<W> safe_max_blk(const double* RECLU_RESTRICT p, Vec<W> neg1) {
    constexpr int Acc = (BlkLen <= 4 * W) ? 2 : 4;
    Vec<W> m[Acc];
    RECLU_FULL_UNROLL
    for (int a = 0; a < Acc; ++a) m[a] = max(abs(Vec<W>::load(p + W * a)), neg1);
    RECLU_FULL_UNROLL
    for (int k = Acc * W; k < BlkLen; k += Acc * W)
        RECLU_FULL_UNROLL
        for (int a = 0; a < Acc; ++a) m[a] = max(abs(Vec<W>::load(p + k + W * a)), m[a]);
    if constexpr (Acc == 2) return max(m[0], m[1]);
    else                    return max(max(m[0], m[1]), max(m[2], m[3]));
}

template <int W, int Win>
RECLU_ALWAYS_INLINE int32_t find_pivot_overlap(const double* RECLU_RESTRICT a, int32_t n) {
    constexpr int NV = Win / W;
    const Vec<W> neg1 = Vec<W>::broadcast(-1.0);
    const int32_t t = n - Win;
    Vec<W> lo[NV], hi[NV], acc[NV];
    RECLU_FULL_UNROLL
    for (int v = 0; v < NV; ++v) {
        lo[v]  = abs(Vec<W>::load(a + W * v));
        hi[v]  = abs(Vec<W>::load(a + t + W * v));
        acc[v] = max(hi[v], max(lo[v], neg1));
    }
    Vec<W> vm = acc[0];
    RECLU_FULL_UNROLL
    for (int v = 1; v < NV; ++v) vm = max(vm, acc[v]);
    const Vec<W> vb = hmax_bcast(vm);

    unsigned m_lo = 0, m_hi = 0;
    RECLU_FULL_UNROLL
    for (int v = 0; v < NV; ++v) {
        m_lo |= eq_mask(lo[v], vb) << (W * v);
        m_hi |= eq_mask(hi[v], vb) << (W * v);
    }
    return (m_lo ? __builtin_ctz(m_lo) : (t + (m_hi ? __builtin_ctz(m_hi) : 0))) + 1;
}

template <int W, int BlkLen, bool Align64>
inline int32_t find_pivot_blocked(const double* RECLU_RESTRICT a, int32_t n) {
    const Vec<W> neg1 = Vec<W>::broadcast(-1.0);
    Vec<W> vglobal    = hmax_bcast(safe_max_blk<W, BlkLen>(a, neg1));
    int32_t best_blk  = 0;

    auto check = [&](int32_t pos) {
        const Vec<W> cmax = safe_max_blk<W, BlkLen>(a + pos, neg1);
        if (RECLU_UNLIKELY(gt_mask(cmax, vglobal) != 0)) {
            vglobal = hmax_bcast(cmax); best_blk = pos;
        }
    };

    int32_t i = BlkLen;
    if constexpr (Align64) {
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(a);
        if (RECLU_LIKELY((addr & 7u) == 0)) i = BlkLen - static_cast<int32_t>((addr >> 3) & 7u);
    }
    for (; i + BlkLen <= n; i += BlkLen) check(i);
    if (i < n) check(n - BlkLen);

    constexpr int Step = 4 * W;
    for (int32_t k = 0; k < BlkLen; k += Step) {
        const unsigned mask = blk_eq_mask<W, Step>(a + best_blk + k, vglobal);
        if (BlkLen == Step || mask != 0)
            return best_blk + k + (RECLU_LIKELY(mask != 0) ? __builtin_ctz(mask) : 0) + 1;
    }
    return best_blk + 1;
}

inline int32_t find_pivot_avx2(const double* RECLU_RESTRICT a, int32_t n) {
    if (RECLU_UNLIKELY(n < 1)) return 0;
    if (n < 4) return find_pivot_scalar(a, n);
    if (RECLU_UNLIKELY(!(a[0] == a[0]))) return 1;
    if (n < 8)   return find_pivot_overlap<4, 4>(a, n);
    if (n < 16)  return find_pivot_overlap<4, 8>(a, n);
    if (n < 512) return find_pivot_blocked<4, 16, false>(a, n);
    return find_pivot_blocked<4, 64, true>(a, n);
}

// --- 2. Unified rank-K update engine (DGER / DGER4 / fused update+pivot) ----

template <int W, int MR, int NB, int K, bool TrackPivot, bool Peel, bool NoUnroll = false>
RECLU_ALWAYS_INLINE int rank_k_strip(int m,
    const double * RECLU_RESTRICT const Lcol[K], const Vec<W> (&vu)[K][NB],
    double * RECLU_RESTRICT As, std::ptrdiff_t lda)
{
    PivotTracker<W, TrackPivot> piv;
    sweep_rows<W, MR, NB, Peel, NoUnroll>(m, As, lda, [&](auto chunk, int row) {
        constexpr int CW = decltype(chunk)::width, CM = decltype(chunk)::mr;
        auto C = Tile<CW, CM, NB>::load(As + row, lda);
        RECLU_FULL_UNROLL
        for (int k = 0; k < K; ++k)
            C.fnmadd_outer(ColVec<CW, CM>::load(Lcol[k] + row), vu[k]);
        C.store(As + row, lda);
        piv.observe(C.col0(), row);
    });
    return piv.finish(As, m);
}

template <int RB, int W, bool PeelAlign = false>
inline void dger_cols_cascade_avx2(int &j, int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, std::ptrdiff_t incy,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    for (; j + W <= n; j += W) {
        const double * RECLU_RESTRICT Lcol[1] = { x };
        Vec<4> vu[1][W];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < W; ++jj) vu[0][jj] = Vec<4>::broadcast(y[(j + jj) * incy]);
        rank_k_strip<4, RB / 4, W, 1, false, PeelAlign>(m, Lcol, vu, A + j * lda, lda);
    }
    if constexpr (W > 1)
        dger_cols_cascade_avx2<RB, W / 2, PeelAlign>(j, m, n, x, y, incy, A, lda);
}

template <int RB, int JBS>
inline void dger_avx2_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, std::ptrdiff_t incy,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    static_assert(RB >= 4 && RB % 4 == 0 && JBS >= 1, "invalid AVX2 DGER tile");
    if (m <= 0 || n <= 0) return;

    constexpr int MC = 2048; // 16 KiB of x in L1d
    for (int i0 = 0; i0 < m; i0 += MC) {
        const int mb = std::min(MC, m - i0);
        int j = 0;
        dispatch_bool(mb >= 32, [&](auto peel) {
            dger_cols_cascade_avx2<RB, JBS, peel.value>(j, mb, n, x + i0, y, incy, A + i0, lda);
        });
    }
}

// Marked RECLU_NOINLINE + NoUnroll=true so LLVM/icpx keeps a 0-byte stack frame.
template <int NB, bool TRACK_PIVOT = false, bool PeelAlign = false>
RECLU_NOINLINE int dger4_strip_avx2(int m,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT As, std::ptrdiff_t lda)
{
    const double * RECLU_RESTRICT Lcol[4] = { L, L + ldl, L + 2 * ldl, L + 3 * ldl };
    Vec<4> vu[4][NB];
    RECLU_FULL_UNROLL
    for (int k = 0; k < 4; ++k)
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) vu[k][j] = Vec<4>::broadcast(U[k + j * ldu]);
    return rank_k_strip<4, (NB == 4) ? 2 : 4, NB, 4, TRACK_PIVOT, PeelAlign, true>(
        m, Lcol, vu, As, lda);
}

inline int dger4_first_strip_pivot_avx2(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    int * RECLU_RESTRICT kp_out)
{
    const bool peel = (m >= 32) && ((reinterpret_cast<std::uintptr_t>(A) & 31u) != 0);
    auto run = [&](auto w) {
        constexpr int NB = decltype(w)::value;
        *kp_out = dispatch_bool(peel, [&](auto p) {
            return dger4_strip_avx2<NB, true, p.value>(m, L, ldl, U, ldu, A, lda);
        });
        return NB;
    };
    if (n >= 4) return run(RecluStripW<4>{});
    if (n >= 2) return run(RecluStripW<2>{});
    return run(RecluStripW<1>{});
}

inline void dger4_avx2_kernel(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    if (m <= 0 || n <= 0) return;
    constexpr int MC = 512; // 512 x 4 doubles = 16 KiB of L in L1d
    for (int i0 = 0; i0 < m; i0 += MC) {
        const int mb = std::min(MC, m - i0);
        const bool need_peel = (mb >= 32) &&
            (((reinterpret_cast<std::uintptr_t>(A + i0) & 31u) != 0) || ((lda & 3) != 0));
        dispatch_bool(need_peel, [&](auto p) {
            for_each_strip_421(n, [&](auto w, int j) {
                dger4_strip_avx2<decltype(w)::value, false, p.value>(
                    mb, L + i0, ldl, U + j * ldu, ldu, A + i0 + j * lda, lda);
            });
        });
    }
}

template <int K>
inline int update_col_and_find_pivot_avx2(int len,
    double * RECLU_RESTRICT col,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT u_in)
{
    static_assert(K >= 1 && K <= 3, "K must be 1, 2, or 3");
    if (len <= 0) return 0;
    const double * RECLU_RESTRICT Lcol[K];
    Vec<4> vu[K][1];
    RECLU_FULL_UNROLL
    for (int k = 0; k < K; ++k) { Lcol[k] = L + k * ldl; vu[k][0] = Vec<4>::broadcast(u_in[k]); }
    return rank_k_strip<4, 2, 1, K, true, false>(len, Lcol, vu, col, 0);
}

// --- 3. Unit-lower triangular solve (LTRI) ----------------------------------

template <int Lane, int NB>
RECLU_ALWAYS_INLINE void ltri_diag4_step(Vec<4> a, Vec<4> c[NB]) {
    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) c[j] = fnmadd(a, c[j].template broadcast_lane<Lane>(), c[j]);
}

template <int NB>
RECLU_ALWAYS_INLINE void solve_unit_lower_4(const double* RECLU_RESTRICT D,
                                            std::ptrdiff_t lda, Vec<4> c[NB])
{
    ltri_diag4_step<0, NB>(Vec<4>::set(0.0, D[1], D[2], D[3]), c);
    ltri_diag4_step<1, NB>(Vec<4>::set(0.0, 0.0, D[lda + 2], D[lda + 3]), c);
    ltri_diag4_step<2, NB>(Vec<4>::set(0.0, 0.0, 0.0, D[2 * lda + 3]), c);
}

template <int NB>
RECLU_ALWAYS_INLINE void solve_unit_lower_8(const double* RECLU_RESTRICT D,
                                            std::ptrdiff_t lda, Tile<4, 2, NB>& C)
{
    auto step = [&](auto lane, Vec<4> a0, Vec<4> a1) {
        constexpr int L = decltype(lane)::value;
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            const Vec<4> p = C.c[0][j].template broadcast_lane<L>();
            if constexpr (L < 3) C.c[0][j] = fnmadd(a0, p, C.c[0][j]);
            C.c[1][j] = fnmadd(a1, p, C.c[1][j]);
        }
    };
    step(RecluStripW<0>{}, Vec<4>::set(0.0, D[1], D[2], D[3]),             Vec<4>::load(D + 4));
    step(RecluStripW<1>{}, Vec<4>::set(0.0, 0.0, D[lda + 2], D[lda + 3]), Vec<4>::load(D + lda + 4));
    step(RecluStripW<2>{}, Vec<4>::set(0.0, 0.0, 0.0, D[2 * lda + 3]),    Vec<4>::load(D + 2 * lda + 4));
    step(RecluStripW<3>{}, Vec<4>::zero(),                                 Vec<4>::load(D + 3 * lda + 4));
    solve_unit_lower_4<NB>(D + 4 + 4 * lda, lda, C.c[1]);
}

inline void ltri_small_panel_avx2(int jb, int nrhs,
    const double * RECLU_RESTRICT L, std::ptrdiff_t lda,
    double * RECLU_RESTRICT U, std::ptrdiff_t ldb)
{
    if (jb <= 1 || nrhs <= 0) return;
    if (jb != 4) { ltri_small_panel_scalar(jb, nrhs, L, lda, U, ldb); return; }

    const Vec<4> a0 = Vec<4>::set(0.0, L[1], L[2], L[3]);
    const Vec<4> a1 = Vec<4>::set(0.0, 0.0, L[lda + 2], L[lda + 3]);
    const Vec<4> a2 = Vec<4>::set(0.0, 0.0, 0.0, L[2 * lda + 3]);
    for_each_strip_421(nrhs, [&](auto w, int j) {
        constexpr int NB = decltype(w)::value;
        auto C = Tile<4, 1, NB>::load(U + j * ldb, ldb);
        ltri_diag4_step<0, NB>(a0, C.c[0]);
        ltri_diag4_step<1, NB>(a1, C.c[0]);
        ltri_diag4_step<2, NB>(a2, C.c[0]);
        C.store(U + j * ldb, ldb);
    });
}

template <int NB>
inline void ltri_strip_avx2(int t,
    const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    double * RECLU_RESTRICT Bs, std::ptrdiff_t ldb)
{
    int i0 = 0;

    // 8-row blocks (i0 % 8 == 0)
    for (; i0 + 8 <= t; i0 += 8) {
        auto C = Tile<4, 2, NB>::load(Bs + i0, ldb);
        C.template sub_panel_dot<4 / NB>(i0, A + i0, lda, Bs, ldb);
        solve_unit_lower_8(A + i0 + i0 * lda, lda, C);
        C.store(Bs + i0, ldb);
    }
    // 4-row drain (i0 % 8 == 0)
    if (i0 + 4 <= t) {
        auto C = Tile<4, 1, NB>::load(Bs + i0, ldb);
        C.template sub_panel_dot<2>(i0, A + i0, lda, Bs, ldb);
        solve_unit_lower_4<NB>(A + i0 + i0 * lda, lda, C.c[0]);
        C.store(Bs + i0, ldb);
        i0 += 4;
    }
    // 2-row SSE2 drain (i0 % 4 == 0)
    if (i0 + 2 <= t) {
        auto C = Tile<2, 1, NB>::load(Bs + i0, ldb);
        C.template sub_panel_dot<2>(i0, A + i0, lda, Bs, ldb);
        const Vec<2> a0 = Vec<2>::set(0.0, A[i0 + 1 + i0 * lda]);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            C.c[0][j] = fnmadd(a0, C.c[0][j].template broadcast_lane<0>(), C.c[0][j]);
        C.store(Bs + i0, ldb);
        i0 += 2;
    }
    // 1-row drain (i0 is even; unit diagonal L(i0, i0) == 1 needs no solve)
    if (i0 < t)
        sub_strided_row_dot<4, NB>(i0, A + i0, lda, Bs, ldb, Bs + i0);
}

inline void ltri_base_avx2(int t, int r,
    const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    if (t <= 1 || r <= 0) return;
    constexpr int CBS = 64;
    for (int jb = 0; jb < r; jb += CBS) {
        for_each_strip_421(std::min(CBS, r - jb), [&](auto w, int j) {
            ltri_strip_avx2<decltype(w)::value>(t, A, lda, B + (jb + j) * ldb, ldb);
        });
    }
}

#endif // RECLU_LU_AVX2_HPP
