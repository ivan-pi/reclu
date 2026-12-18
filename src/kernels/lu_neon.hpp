#ifndef RECLU_LU_NEON_HPP
#define RECLU_LU_NEON_HPP

// AArch64 NEON LU factorization micro-kernels:
//   1. Partial-pivot search (find_pivot_neon)
//   2. Rank-1 / rank-4 updates & fused column-update + pivot search
//   3. Write-once register-blocked unit-lower TRSM & 4-col micro-panel solve

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

// --- 1. Pivot search --------------------------------------------------------

// In-register winning-lane recovery for 4-element (2 NEON vectors) and
// 8-element (4 NEON vectors) blocks whose elementwise fabs are already held in
// registers — eliminates Pass-2 memory reloads and store-to-load stalls.
inline int32_t find_lane4_neon(float64x2_t a0, float64x2_t a1, double global_max) {
    if (vgetq_lane_f64(a0, 0) == global_max) return 0;
    if (vgetq_lane_f64(a0, 1) == global_max) return 1;
    if (vgetq_lane_f64(a1, 0) == global_max) return 2;
    return 3;
}

inline int32_t find_lane8_neon(float64x2_t a0, float64x2_t a1,
                               float64x2_t a2, float64x2_t a3, double global_max) {
    if (vgetq_lane_f64(a0, 0) == global_max) return 0;
    if (vgetq_lane_f64(a0, 1) == global_max) return 1;
    if (vgetq_lane_f64(a1, 0) == global_max) return 2;
    if (vgetq_lane_f64(a1, 1) == global_max) return 3;
    if (vgetq_lane_f64(a2, 0) == global_max) return 4;
    if (vgetq_lane_f64(a2, 1) == global_max) return 5;
    if (vgetq_lane_f64(a3, 0) == global_max) return 6;
    return 7;
}

// Pass-2 O(1) winning-lane recovery within an 8-element block (already hot in
// L1D): checks the first 4 lanes in NEON, then resolves the winning 4-lane half.
inline int32_t find_idx8_neon(const double * RECLU_RESTRICT blk, double gmax) {
    const float64x2_t a0 = vabsq_f64(vld1q_f64(blk + 0));
    const float64x2_t a1 = vabsq_f64(vld1q_f64(blk + 2));
    if (vmaxnmvq_f64(vmaxnmq_f64(a0, a1)) == gmax) {
        return find_lane4_neon(a0, a1, gmax);
    }
    const float64x2_t a2 = vabsq_f64(vld1q_f64(blk + 4));
    const float64x2_t a3 = vabsq_f64(vld1q_f64(blk + 6));
    return 4 + find_lane4_neon(a2, a3, gmax);
}

// AArch64 NEON partial-pivot search (BLAS IDAMAX): returns the 1-based index
// of the largest-magnitude element in a[0..n-1] (earliest index on ties), or
// 0 when n < 1.
//
// Two-pass branchless NEON scan:
//   * n < 4   : scalar
//   * 4..7    : overlapping 4-element NEON scan
//   * 8..63   : branchless 8-element NEON loop + overlapping 8-element tail
//   * n >= 64 : branchless 16-element (128-byte cache-line) NEON loop +
//               8-element drain + overlapping 8-element tail
// Branchless fcsel/csel eliminates O(ln n) running-max mispredictions and
// avoids two taken branches per iteration on Apple Silicon.
inline int32_t find_pivot_neon(const double* RECLU_RESTRICT a, int32_t n) {
    if (RECLU_UNLIKELY(n < 1)) return 0;
    if (n < 4) return find_pivot_scalar(a, n);

    if (n < 8) {
        float64x2_t a0 = vabsq_f64(vld1q_f64(a + 0));
        float64x2_t a1 = vabsq_f64(vld1q_f64(a + 2));
        double gmax = vmaxnmvq_f64(vmaxnmq_f64(a0, a1));
        int32_t best_block = 0;
        if (n > 4) {
            const int32_t t = n - 4;
            float64x2_t b0 = vabsq_f64(vld1q_f64(a + t + 0));
            float64x2_t b1 = vabsq_f64(vld1q_f64(a + t + 2));
            const double bmax = vmaxnmvq_f64(vmaxnmq_f64(b0, b1));
            if (bmax > gmax) {
                gmax = bmax;
                best_block = t;
                a0 = b0; a1 = b1;
            }
        }
        if (!(gmax >= 0.0)) return 1; // all-NaN input -> index 1
        return best_block + find_lane4_neon(a0, a1, gmax) + 1;
    }

    auto max8 = [](const double * RECLU_RESTRICT p) -> double {
        const float64x2_t v0 = vabsq_f64(vld1q_f64(p + 0));
        const float64x2_t v1 = vabsq_f64(vld1q_f64(p + 2));
        const float64x2_t v2 = vabsq_f64(vld1q_f64(p + 4));
        const float64x2_t v3 = vabsq_f64(vld1q_f64(p + 6));
        return vmaxnmvq_f64(
            vmaxnmq_f64(vmaxnmq_f64(v0, v1), vmaxnmq_f64(v2, v3)));
    };

    double  global_max = -1.0;
    int32_t best_block = -1;

    if (n < 64) {
        const int32_t n8 = n & ~7;
        for (int32_t i = 0; i < n8; i += 8) {
            const double bmax = max8(a + i);
            const bool better = (bmax > global_max);
            global_max = better ? bmax : global_max;
            best_block = better ? i : best_block;
        }
        if (n8 < n) {
            const int32_t t = n - 8;
            const double bmax = max8(a + t);
            const bool better = (bmax > global_max);
            global_max = better ? bmax : global_max;
            best_block = better ? t : best_block;
        }
        if (RECLU_UNLIKELY(best_block < 0)) return 1;
        return best_block + find_idx8_neon(a + best_block, global_max) + 1;
    }

    int32_t i = 0;
    const int32_t n16 = n & ~15;
    for (; i < n16; i += 16) {
        const double * RECLU_RESTRICT p = a + i;
        const float64x2_t v0 = vabsq_f64(vld1q_f64(p + 0));
        const float64x2_t v1 = vabsq_f64(vld1q_f64(p + 2));
        const float64x2_t v2 = vabsq_f64(vld1q_f64(p + 4));
        const float64x2_t v3 = vabsq_f64(vld1q_f64(p + 6));
        const float64x2_t v4 = vabsq_f64(vld1q_f64(p + 8));
        const float64x2_t v5 = vabsq_f64(vld1q_f64(p + 10));
        const float64x2_t v6 = vabsq_f64(vld1q_f64(p + 12));
        const float64x2_t v7 = vabsq_f64(vld1q_f64(p + 14));

        const float64x2_t m01 = vmaxnmq_f64(vmaxnmq_f64(v0, v1), vmaxnmq_f64(v2, v3));
        const float64x2_t m23 = vmaxnmq_f64(vmaxnmq_f64(v4, v5), vmaxnmq_f64(v6, v7));
        const double bmax = vmaxnmvq_f64(vmaxnmq_f64(m01, m23));
        const bool better = (bmax > global_max);
        global_max = better ? bmax : global_max;
        best_block = better ? i : best_block;
    }

    if (i + 8 <= n) {
        const double bmax = max8(a + i);
        const bool better = (bmax > global_max);
        global_max = better ? bmax : global_max;
        best_block = better ? i : best_block;
        i += 8;
    }

    if (i < n) {
        const int32_t t = n - 8;
        const double bmax = max8(a + t);
        const bool better = (bmax > global_max);
        global_max = better ? bmax : global_max;
        best_block = better ? t : best_block;
    }

    if (RECLU_UNLIKELY(best_block < 0)) return 1; // all-NaN input -> index 1
    if (n - best_block >= 16 && !(max8(a + best_block) == global_max)) {
        best_block += 8;
    }
    return best_block + find_idx8_neon(a + best_block, global_max) + 1;
}

// --- 2. Trailing updates (DGER / DGER4 / fused update+pivot) ----------------

// AArch64 NEON register-tiled rank-1 (DGER), rank-4 (DGER4), and fused
// left-looking column-update + pivot-search micro-kernels.
//
// Designed for Apple Silicon (M1-M4, 32x128b NEON regs, 4 FMA pipes, 3 LD / 2 ST,
// zero-penalty unaligned 128-bit accesses) and Arm Neoverse (Grace):
//   * Uses vfmsq_laneq_f64 to pack two scalar multipliers per vector register
//     and eliminate separate broadcast instructions.
//   * L1 row blocking (MC = 256) keeps L / x resident in L1D for tall panels.
//   * No odd-lda column-parity split (which doubles x traffic and weakens
//     column jamming on small panels).

// ============================================================================
// Rank-1 update:  A(0:m-1, 0:n-1) -= x(0:m-1) * y(0:n-1; stride incy)^T
// ============================================================================

template<int RB, int NB>
inline void dger_strip_neon(int m,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT ys, std::ptrdiff_t incy,
    double * RECLU_RESTRICT As, std::ptrdiff_t lda)
{
    constexpr int MR = RB / 2;

    float64x2_t yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; ++jj)
        yb[jj] = vdupq_n_f64(ys[jj * incy]);

    // When As is 8-byte misaligned and lda is even (or NB == 1), every column
    // in this strip is 8-byte misaligned and crosses 128-byte cache-line
    // boundaries on 128-bit NEON loads/stores. Peel row 0 and advance As/x so
    // the main loop still starts at i = 0 with all columns 16-byte aligned.
    if (m > 0 && ((reinterpret_cast<std::uintptr_t>(As) & 8u) != 0) &&
        ((lda & 1) == 0 || NB == 1)) {
        const double x0 = x[0];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj)
            As[jj * lda] -= ys[jj * incy] * x0;
        ++As;
        ++x;
        --m;
    }

    int i = 0;
    for (; i + RB <= m; i += RB) {
        float64x2_t vx[MR];
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < MR; ++ii)
            vx[ii] = vld1q_f64(x + i + 2 * ii);

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + jj * lda + i;
            RECLU_FULL_UNROLL
            for (int ii = 0; ii < MR; ++ii) {
                float64x2_t va = vld1q_f64(c + 2 * ii);
                va = vfmsq_f64(va, yb[jj], vx[ii]);
                vst1q_f64(c + 2 * ii, va);
            }
        }
    }

    for (; i + 2 <= m; i += 2) {
        float64x2_t vx = vld1q_f64(x + i);
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + jj * lda + i;
            float64x2_t va = vld1q_f64(c);
            va = vfmsq_f64(va, yb[jj], vx);
            vst1q_f64(c, va);
        }
    }

    if (i < m) {
        const double xi = x[i];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj)
            As[i + jj * lda] -=
                ys[jj * incy] * xi;
    }
}

template<int RB, int W>
inline void dger_cols_cascade_neon(int &j, int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, std::ptrdiff_t incy,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    for (; j + W <= n; j += W) {
        dger_strip_neon<RB, W>(m, x,
            y + j * incy, incy,
            A + j * lda, lda);
    }
    if constexpr (W > 1)
        dger_cols_cascade_neon<RB, W / 2>(j, m, n, x, y, incy, A, lda);
}

template<int RB, int JBS>
inline void dger_neon_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, std::ptrdiff_t incy,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    static_assert(RB >= 2 && RB % 2 == 0,
        "NEON tile row count must be a positive multiple of 2");
    static_assert(JBS >= 1, "tile must jam at least one column");

    if (m <= 0 || n <= 0) return;

    constexpr int MC = 256;
    for (int i0 = 0; i0 < m; i0 += MC) {
        const int mb = std::min(MC, m - i0);
        int j = 0;
        dger_cols_cascade_neon<RB, JBS>(j, mb, n, x + i0, y, incy, A + i0, lda);
    }
}

// ============================================================================
// Rank-4 update:  A(0:m-1, 0:n-1) -= L(0:m-1, 0:3) * U(0:3, 0:n-1)
//
// Register budget for 4x4 tile (empirically fastest in bench_register_tiles):
//   8 accumulators (2 row vectors x 4 cols)
//  + 2 L column vectors
//  + 8 U-pair vectors (vfmsq_laneq_f64, permanently register-resident!)
//  = 18 / 32 NEON registers -> zero stack spills, zero U reloads inside the
//    row loop, and zero drain iterations on the panel_lu 4-row walk!
// For NB=2 remainder strips, 8x2 (8 C + 4 L + 4 U = 16 regs) is kept.
// ============================================================================

template<int NB, bool TRACK_PIVOT = false>
inline int dger4_strip_neon(int m,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT As, std::ptrdiff_t lda)
{
    double global_max = -1.0;
    double col0_abs   = 0.0;
    int best_block = -1;
    int best_idx   = 0;
    float64x2_t best_a0 = vdupq_n_f64(0.0), best_a1 = vdupq_n_f64(0.0);
    float64x2_t best_a2 = vdupq_n_f64(0.0), best_a3 = vdupq_n_f64(0.0);
    int i = 0;

    auto track4 = [&](float64x2_t v0, float64x2_t v1, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            float64x2_t a0 = vabsq_f64(v0), a1 = vabsq_f64(v1);
            if (row_idx == 0) col0_abs = vgetq_lane_f64(a0, 0);
            const double bmax = vmaxnmvq_f64(vmaxnmq_f64(a0, a1));
            if (RECLU_UNLIKELY(bmax > global_max)) {
                global_max = bmax;
                best_block = row_idx;
                best_a0 = a0; best_a1 = a1;
            }
        }
    };
    auto track8 = [&](float64x2_t v0, float64x2_t v1,
                      float64x2_t v2, float64x2_t v3, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            float64x2_t a0 = vabsq_f64(v0), a1 = vabsq_f64(v1);
            float64x2_t a2 = vabsq_f64(v2), a3 = vabsq_f64(v3);
            if (row_idx == 0) col0_abs = vgetq_lane_f64(a0, 0);
            const double bmax = vmaxnmvq_f64(
                vmaxnmq_f64(vmaxnmq_f64(a0, a1), vmaxnmq_f64(a2, a3)));
            if (RECLU_UNLIKELY(bmax > global_max)) {
                global_max = bmax;
                best_block = row_idx;
                best_a0 = a0; best_a1 = a1; best_a2 = a2; best_a3 = a3;
            }
        }
    };
    auto track2 = [&](float64x2_t v, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            const double a0 = std::fabs(vgetq_lane_f64(v, 0));
            if (row_idx == 0) col0_abs = a0;
            if (a0 > global_max) { global_max = a0; best_idx = row_idx;     best_block = -1; }
            const double a1 = std::fabs(vgetq_lane_f64(v, 1));
            if (a1 > global_max) { global_max = a1; best_idx = row_idx + 1; best_block = -1; }
        }
    };
    auto track1 = [&](double v, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            const double a0 = std::fabs(v);
            if (row_idx == 0) col0_abs = a0;
            if (a0 > global_max) { global_max = a0; best_idx = row_idx; best_block = -1; }
        }
    };

    // Peel row 0 when every column in this strip is 8-byte misaligned, then
    // advance L and As so the main loop starts at compile-time i = 0 with all
    // columns 16-byte aligned (keeps loop addressing clean with zero extra adds).
    int row_off = 0;
    if (m > 0 && ((reinterpret_cast<std::uintptr_t>(As) & 8u) != 0) &&
        ((lda & 1) == 0 || NB == 1)) {
        const double l0 = L[0], l1 = L[ldl], l2 = L[2 * ldl], l3 = L[3 * ldl];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT cj = As + jj * lda;
            const double vj = cj[0] - (l0*U[0 + jj*ldu] + l1*U[1 + jj*ldu] +
                                       l2*U[2 + jj*ldu] + l3*U[3 + jj*ldu]);
            cj[0] = vj;
            if (jj == 0) track1(vj, 0);
        }
        ++As;
        ++L;
        --m;
        row_off = 1;
    }

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + 2 * ldl;
    const double * RECLU_RESTRICT L3 = L + 3 * ldl;

    if constexpr (NB == 4) {
        double * RECLU_RESTRICT C0 = As;
        double * RECLU_RESTRICT C1 = As + lda;
        double * RECLU_RESTRICT C2 = As + 2 * lda;
        double * RECLU_RESTRICT C3 = As + 3 * lda;

        // Keep the entire 4x4 U block in 8 NEON vectors outside the row loop:
        // 8 (C) + 2 (L) + 8 (U) = 18 / 32 NEON regs -> zero spills, zero U reloads!
        const float64x2_t u0a = { U[0 + 0*ldu], U[0 + 1*ldu] };
        const float64x2_t u0b = { U[0 + 2*ldu], U[0 + 3*ldu] };
        const float64x2_t u1a = { U[1 + 0*ldu], U[1 + 1*ldu] };
        const float64x2_t u1b = { U[1 + 2*ldu], U[1 + 3*ldu] };
        const float64x2_t u2a = { U[2 + 0*ldu], U[2 + 1*ldu] };
        const float64x2_t u2b = { U[2 + 2*ldu], U[2 + 3*ldu] };
        const float64x2_t u3a = { U[3 + 0*ldu], U[3 + 1*ldu] };
        const float64x2_t u3b = { U[3 + 2*ldu], U[3 + 3*ldu] };

        // Main 4-row x 4-col tile (phase-locked to panel_lu's 4-row walk!).
        for (; i + 4 <= m; i += 4) {
            float64x2_t c00 = vld1q_f64(C0 + i + 0), c10 = vld1q_f64(C0 + i + 2);
            float64x2_t c01 = vld1q_f64(C1 + i + 0), c11 = vld1q_f64(C1 + i + 2);
            float64x2_t c02 = vld1q_f64(C2 + i + 0), c12 = vld1q_f64(C2 + i + 2);
            float64x2_t c03 = vld1q_f64(C3 + i + 0), c13 = vld1q_f64(C3 + i + 2);

            auto rank1_step = [&](const double * RECLU_RESTRICT lk,
                                  float64x2_t ua, float64x2_t ub) {
                float64x2_t l0 = vld1q_f64(lk + 0);
                float64x2_t l1 = vld1q_f64(lk + 2);

                c00 = vfmsq_laneq_f64(c00, l0, ua, 0); c10 = vfmsq_laneq_f64(c10, l1, ua, 0);
                c01 = vfmsq_laneq_f64(c01, l0, ua, 1); c11 = vfmsq_laneq_f64(c11, l1, ua, 1);
                c02 = vfmsq_laneq_f64(c02, l0, ub, 0); c12 = vfmsq_laneq_f64(c12, l1, ub, 0);
                c03 = vfmsq_laneq_f64(c03, l0, ub, 1); c13 = vfmsq_laneq_f64(c13, l1, ub, 1);
            };

            rank1_step(L0 + i, u0a, u0b);
            rank1_step(L1 + i, u1a, u1b);
            rank1_step(L2 + i, u2a, u2b);
            rank1_step(L3 + i, u3a, u3b);

            vst1q_f64(C0 + i + 0, c00); vst1q_f64(C0 + i + 2, c10);
            vst1q_f64(C1 + i + 0, c01); vst1q_f64(C1 + i + 2, c11);
            vst1q_f64(C2 + i + 0, c02); vst1q_f64(C2 + i + 2, c12);
            vst1q_f64(C3 + i + 0, c03); vst1q_f64(C3 + i + 2, c13);
            track4(c00, c10, i + row_off);
        }

        // 2-row drain (at most one iteration when m % 4 >= 2)
        if (i + 2 <= m) {
            float64x2_t c0 = vld1q_f64(C0 + i);
            float64x2_t c1 = vld1q_f64(C1 + i);
            float64x2_t c2 = vld1q_f64(C2 + i);
            float64x2_t c3 = vld1q_f64(C3 + i);

            auto step2 = [&](const double * RECLU_RESTRICT lk,
                             float64x2_t ua, float64x2_t ub) {
                float64x2_t lv = vld1q_f64(lk);
                c0 = vfmsq_laneq_f64(c0, lv, ua, 0);
                c1 = vfmsq_laneq_f64(c1, lv, ua, 1);
                c2 = vfmsq_laneq_f64(c2, lv, ub, 0);
                c3 = vfmsq_laneq_f64(c3, lv, ub, 1);
            };

            step2(L0 + i, u0a, u0b);
            step2(L1 + i, u1a, u1b);
            step2(L2 + i, u2a, u2b);
            step2(L3 + i, u3a, u3b);

            vst1q_f64(C0 + i, c0);
            vst1q_f64(C1 + i, c1);
            vst1q_f64(C2 + i, c2);
            vst1q_f64(C3 + i, c3);
            track2(c0, i + row_off);
            i += 2;
        }

        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            const double v0 = C0[i] - (l0*vgetq_lane_f64(u0a, 0) + l1*vgetq_lane_f64(u1a, 0) +
                                       l2*vgetq_lane_f64(u2a, 0) + l3*vgetq_lane_f64(u3a, 0));
            C0[i] = v0;
            C1[i] -= l0*vgetq_lane_f64(u0a, 1) + l1*vgetq_lane_f64(u1a, 1) +
                     l2*vgetq_lane_f64(u2a, 1) + l3*vgetq_lane_f64(u3a, 1);
            C2[i] -= l0*vgetq_lane_f64(u0b, 0) + l1*vgetq_lane_f64(u1b, 0) +
                     l2*vgetq_lane_f64(u2b, 0) + l3*vgetq_lane_f64(u3b, 0);
            C3[i] -= l0*vgetq_lane_f64(u0b, 1) + l1*vgetq_lane_f64(u1b, 1) +
                     l2*vgetq_lane_f64(u2b, 1) + l3*vgetq_lane_f64(u3b, 1);
            track1(v0, i + row_off);
        }
    } else { // Cold remainder strips: NB == 2 or NB == 1
        float64x2_t uv[4];
        RECLU_FULL_UNROLL
        for (int kk = 0; kk < 4; ++kk) {
            if constexpr (NB == 2) uv[kk] = float64x2_t{ U[kk], U[kk + ldu] };
            else                   uv[kk] = vdupq_n_f64(U[kk]);
        }
        const double * RECLU_RESTRICT Lcol[4] = { L0, L1, L2, L3 };

        for (; i + 8 <= m; i += 8) {
            float64x2_t c[NB][4];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                double * RECLU_RESTRICT cj = As + jj * lda + i;
                RECLU_FULL_UNROLL
                for (int r = 0; r < 4; ++r) c[jj][r] = vld1q_f64(cj + 2 * r);
            }
            RECLU_FULL_UNROLL
            for (int kk = 0; kk < 4; ++kk) {
                float64x2_t lv[4];
                RECLU_FULL_UNROLL
                for (int r = 0; r < 4; ++r) lv[r] = vld1q_f64(Lcol[kk] + i + 2 * r);
                RECLU_FULL_UNROLL
                for (int r = 0; r < 4; ++r) {
                    if constexpr (NB == 2) {
                        c[0][r] = vfmsq_laneq_f64(c[0][r], lv[r], uv[kk], 0);
                        c[1][r] = vfmsq_laneq_f64(c[1][r], lv[r], uv[kk], 1);
                    } else {
                        c[0][r] = vfmsq_f64(c[0][r], lv[r], uv[kk]);
                    }
                }
            }
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                double * RECLU_RESTRICT cj = As + jj * lda + i;
                RECLU_FULL_UNROLL
                for (int r = 0; r < 4; ++r) vst1q_f64(cj + 2 * r, c[jj][r]);
            }
            track8(c[0][0], c[0][1], c[0][2], c[0][3], i + row_off);
        }

        for (; i + 2 <= m; i += 2) {
            float64x2_t c[NB];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                c[jj] = vld1q_f64(As + jj * lda + i);
            RECLU_FULL_UNROLL
            for (int kk = 0; kk < 4; ++kk) {
                float64x2_t lv = vld1q_f64(Lcol[kk] + i);
                if constexpr (NB == 2) {
                    c[0] = vfmsq_laneq_f64(c[0], lv, uv[kk], 0);
                    c[1] = vfmsq_laneq_f64(c[1], lv, uv[kk], 1);
                } else {
                    c[0] = vfmsq_f64(c[0], lv, uv[kk]);
                }
            }
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                vst1q_f64(As + jj * lda + i, c[jj]);
            track2(c[0], i + row_off);
        }

        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                double * RECLU_RESTRICT cj = As + jj * lda;
                const double vj = cj[i] - (l0*U[0 + jj*ldu] + l1*U[1 + jj*ldu] +
                                           l2*U[2 + jj*ldu] + l3*U[3 + jj*ldu]);
                cj[i] = vj;
                if (jj == 0) track1(vj, i + row_off);
            }
        }
    }

    if constexpr (TRACK_PIVOT) {
        // Preserve LAPACK tie-breaking and NaN-diagonal behavior in registers
        // (zero memory reload of As[0] or As[best_block..]).
        if (m + row_off <= 0 || !(global_max > col0_abs)) {
            return 0;
        }
        if (best_block >= 0) {
            if constexpr (NB == 4) {
                best_idx = best_block + find_lane4_neon(best_a0, best_a1, global_max);
            } else {
                best_idx = best_block + find_lane8_neon(best_a0, best_a1, best_a2, best_a3, global_max);
            }
        }
        return best_idx;
    }
    return 0;
}

inline int dger4_first_strip_pivot_neon(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    int * RECLU_RESTRICT kp_out)
{
    if (n >= 4) {
        *kp_out = dger4_strip_neon<4, true>(m, L, ldl, U, ldu, A, lda);
        return 4;
    }
    if (n >= 2) {
        *kp_out = dger4_strip_neon<2, true>(m, L, ldl, U, ldu, A, lda);
        return 2;
    }
    *kp_out = dger4_strip_neon<1, true>(m, L, ldl, U, ldu, A, lda);
    return 1;
}

inline void dger4_block_neon(int mb, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    for_each_strip_421(n, [&](auto w, int j) {
        dger4_strip_neon<decltype(w)::value>(mb, L, ldl,
            U + j * ldu, ldu,
            A + j * lda, lda);
    });
}

inline void dger4_neon_kernel(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
    if (m <= 0 || n <= 0) return;

    constexpr int MC = 256;
    for (int i0 = 0; i0 < m; i0 += MC) {
        const int mb = std::min(MC, m - i0);
        dger4_block_neon(mb, n, L + i0, ldl, U, ldu, A + i0, lda);
    }
}

// ============================================================================
// Fused left-looking column update + pivot search (K = 1, 2, or 3):
//   col[i] -= sum_{kk=0}^{K-1} L[i + kk*ldl] * u[kk]   for i = 0..len-1
// Returns the 0-based index in [0, len-1] of largest |col[i]| (earliest on ties).
// Eliminates the separate memory pass of find_pivot during micro-panel LU!
// ============================================================================

template<int K>
inline int update_col_and_find_pivot_neon(int len,
    double * RECLU_RESTRICT col,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT u)
{
    static_assert(K >= 1 && K <= 3, "K must be 1, 2, or 3");
    if (len <= 0) return 0;

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = (K >= 2) ? (L + ldl) : nullptr;
    const double * RECLU_RESTRICT L2 = (K >= 3) ? (L + 2 * ldl) : nullptr;
    const double u0 = u[0];
    const double u1 = (K >= 2) ? u[1] : 0.0;
    const double u2 = (K >= 3) ? u[2] : 0.0;

    // Short-column fast path: avoids NEON setup, cross-lane vmaxnmvq latency,
    // and ragged scalar tails when len < 16.
    if (len < 16) {
        double v0 = col[0] - L0[0] * u0;
        if constexpr (K >= 2) v0 -= L1[0] * u1;
        if constexpr (K >= 3) v0 -= L2[0] * u2;
        col[0] = v0;
        double best_val = std::fabs(v0);
        int best_idx = 0;
        for (int i = 1; i < len; ++i) {
            double v = col[i] - L0[i] * u0;
            if constexpr (K >= 2) v -= L1[i] * u1;
            if constexpr (K >= 3) v -= L2[i] * u2;
            col[i] = v;
            const double av = std::fabs(v);
            if (av > best_val) {
                best_val = av;
                best_idx = i;
            }
        }
        return best_idx;
    }

    float64x2_t u01 = { u0, u1 };
    float64x2_t u2v = vdupq_n_f64(u2);

    double global_max = -1.0;
    double col0_abs   = 0.0;
    int best_block = -1;
    int best_idx   = 0;
    float64x2_t best_a0 = vdupq_n_f64(0.0), best_a1 = vdupq_n_f64(0.0);
    const int len4 = len & ~3;
    int i          = 0;

    // 4-wide (2-vector) NEON loop: halves live vector pressure vs 8-wide and
    // leaves at most 3 scalar tail elements on ragged lengths.
    for (; i < len4; i += 4) {
        float64x2_t c0 = vld1q_f64(col + i + 0);
        float64x2_t c1 = vld1q_f64(col + i + 2);

        c0 = vfmsq_laneq_f64(c0, vld1q_f64(L0 + i + 0), u01, 0);
        c1 = vfmsq_laneq_f64(c1, vld1q_f64(L0 + i + 2), u01, 0);

        if constexpr (K >= 2) {
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L1 + i + 0), u01, 1);
            c1 = vfmsq_laneq_f64(c1, vld1q_f64(L1 + i + 2), u01, 1);
        }
        if constexpr (K >= 3) {
            c0 = vfmsq_f64(c0, vld1q_f64(L2 + i + 0), u2v);
            c1 = vfmsq_f64(c1, vld1q_f64(L2 + i + 2), u2v);
        }

        vst1q_f64(col + i + 0, c0);
        vst1q_f64(col + i + 2, c1);

        float64x2_t a0 = vabsq_f64(c0), a1 = vabsq_f64(c1);
        if (i == 0) col0_abs = vgetq_lane_f64(a0, 0);
        const double bmax = vmaxnmvq_f64(vmaxnmq_f64(a0, a1));
        if (RECLU_UNLIKELY(bmax > global_max)) {
            global_max = bmax;
            best_block = i;
            best_a0 = a0; best_a1 = a1;
        }
    }

    for (; i < len; ++i) {
        double v = col[i] - L0[i] * u0;
        if constexpr (K >= 2) v -= L1[i] * u1;
        if constexpr (K >= 3) v -= L2[i] * u2;
        col[i] = v;
        const double av = std::fabs(v);
        if (av > global_max) {
            global_max = av;
            best_idx   = i;
            best_block = -1;
        }
    }

    if (!(global_max > col0_abs)) return 0;
    if (best_block >= 0) {
        best_idx = best_block + find_lane4_neon(best_a0, best_a1, global_max);
    }

    return best_idx;
}

// --- 3. Unit-lower triangular solve (LTRI) ----------------------------------

// AArch64 NEON write-once left-looking register-blocked unit-lower triangular
// solve:  B := L^{-1} * B  in place, where L is t-by-t unit-lower stored in
// the strictly lower triangle of A (diagonal and upper triangle are NEVER read)
// and B is t-by-r.
//
// Register budget (RB=8, NB=4):
//   16 accumulators (4 row vectors x 4 cols)
//  + 4 L column vectors
//  + 2 packed B-pair vectors (vfmsq_laneq_f64)
//  = 22 / 32 NEON registers -> zero stack spills, write-once B traffic!

// In-register 4x4 unit-lower solve on (c0[NB], c1[NB]), shared by
// ltri_diag4_neon and ltri_strip_neon (both 4-row drain and 8x8 bottom half).
template <int NB>
inline void ltri_diag4_inreg_neon(const double * RECLU_RESTRICT D, std::ptrdiff_t lda,
                                  float64x2_t c0[NB], float64x2_t c1[NB])
{
    {
        float64x2_t a0 = {0.0, D[1]};
        float64x2_t a1 = vld1q_f64(D + 2);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            c0[j] = vfmsq_laneq_f64(c0[j], a0, c0[j], 0);
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 0);
        }
    }
    {
        float64x2_t a1 = vld1q_f64(D + lda + 2);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 1);
    }
    {
        float64x2_t a1 = {0.0, D[2 * lda + 3]};
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c1[j], 0);
    }
}

template <int NB>
inline void ltri_diag4_neon(const double * RECLU_RESTRICT D, std::ptrdiff_t lda,
                            double * RECLU_RESTRICT Bs, std::ptrdiff_t ldb)
{
    static_assert(NB == 1 || NB == 2 || NB == 4, "NB must be 1, 2, or 4");

    float64x2_t c0[NB], c1[NB];
    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) {
        double * RECLU_RESTRICT bj = Bs + j * ldb;
        c0[j] = vld1q_f64(bj + 0);
        c1[j] = vld1q_f64(bj + 2);
    }

    ltri_diag4_inreg_neon<NB>(D, lda, c0, c1);

    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) {
        double * RECLU_RESTRICT bj = Bs + j * ldb;
        vst1q_f64(bj + 0, c0[j]);
        vst1q_f64(bj + 2, c1[j]);
    }
}

// Helper for panel_lu: solve jb x nrhs (jb <= 4) upper block in place.
// Hoists the 4x4 L11 vectors once outside the column loop for jb == 4.
inline void ltri_small_panel_neon(int jb, int nrhs,
    const double * RECLU_RESTRICT L, std::ptrdiff_t lda,
    double * RECLU_RESTRICT U, std::ptrdiff_t ldb)
{
    if (jb <= 1 || nrhs <= 0) return;

    if (jb == 4) {
        const float64x2_t a00 = {0.0, L[1]};
        const float64x2_t a10 = vld1q_f64(L + 2);
        const float64x2_t a11 = vld1q_f64(L + lda + 2);
        const float64x2_t a12 = {0.0, L[2 * lda + 3]};

        auto solve_strip = [&](auto w, int j0) {
            constexpr int NB = decltype(w)::value;
            float64x2_t c0[NB], c1[NB];
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                double * RECLU_RESTRICT bj = U + (j0 + j) * ldb;
                c0[j] = vld1q_f64(bj + 0);
                c1[j] = vld1q_f64(bj + 2);
            }
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c0[j] = vfmsq_laneq_f64(c0[j], a00, c0[j], 0);
                c1[j] = vfmsq_laneq_f64(c1[j], a10, c0[j], 0);
            }
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c1[j] = vfmsq_laneq_f64(c1[j], a11, c0[j], 1);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c1[j] = vfmsq_laneq_f64(c1[j], a12, c1[j], 0);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                double * RECLU_RESTRICT bj = U + (j0 + j) * ldb;
                vst1q_f64(bj + 0, c0[j]);
                vst1q_f64(bj + 2, c1[j]);
            }
        };
        for_each_strip_421(nrhs, solve_strip);
        return;
    }

    ltri_small_panel_scalar(jb, nrhs, L, lda, U, ldb);
}

template<int NB>
inline void ltri_strip_neon(int t,
    const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    double * RECLU_RESTRICT Bs, std::ptrdiff_t ldb)
{
    static_assert(NB == 1 || NB == 2 || NB == 4, "NB must be 1, 2, or 4");

    int i0 = 0;

    // --- Main 8-row write-once blocks ---------------------------------------
    for (; i0 + 8 <= t; i0 += 8) {
        float64x2_t c0[NB], c1[NB], c2[NB], c3[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + j * ldb;
            c0[j] = vld1q_f64(bj + 0);
            c1[j] = vld1q_f64(bj + 2);
            c2[j] = vld1q_f64(bj + 4);
            c3[j] = vld1q_f64(bj + 6);
        }

        // 1. Lazy left-looking dot phase: accumulate k = 0 .. i0-1 in registers.
        //    i0 is a multiple of 8, so unrolling k by 4 needs no remainder loop.
        //    For NB == 1 (4 banks) and NB == 2 (2 banks), use multiple
        //    independent accumulator banks to break the 4-cycle FMA dependency
        //    chain on narrow remainder strips (r % 4 != 0).
        if constexpr (NB == 4) {
            auto dot_k_step = [&](int k) {
                const double * RECLU_RESTRICT lk = A + i0 + k * lda;
                float64x2_t l0 = vld1q_f64(lk + 0);
                float64x2_t l1 = vld1q_f64(lk + 2);
                float64x2_t l2 = vld1q_f64(lk + 4);
                float64x2_t l3 = vld1q_f64(lk + 6);

                float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                float64x2_t u23 = { Bs[k + 2*ldb], Bs[k + 3*ldb] };
                c0[0] = vfmsq_laneq_f64(c0[0], l0, u01, 0);
                c1[0] = vfmsq_laneq_f64(c1[0], l1, u01, 0);
                c2[0] = vfmsq_laneq_f64(c2[0], l2, u01, 0);
                c3[0] = vfmsq_laneq_f64(c3[0], l3, u01, 0);

                c0[1] = vfmsq_laneq_f64(c0[1], l0, u01, 1);
                c1[1] = vfmsq_laneq_f64(c1[1], l1, u01, 1);
                c2[1] = vfmsq_laneq_f64(c2[1], l2, u01, 1);
                c3[1] = vfmsq_laneq_f64(c3[1], l3, u01, 1);

                c0[2] = vfmsq_laneq_f64(c0[2], l0, u23, 0);
                c1[2] = vfmsq_laneq_f64(c1[2], l1, u23, 0);
                c2[2] = vfmsq_laneq_f64(c2[2], l2, u23, 0);
                c3[2] = vfmsq_laneq_f64(c3[2], l3, u23, 0);

                c0[3] = vfmsq_laneq_f64(c0[3], l0, u23, 1);
                c1[3] = vfmsq_laneq_f64(c1[3], l1, u23, 1);
                c2[3] = vfmsq_laneq_f64(c2[3], l2, u23, 1);
                c3[3] = vfmsq_laneq_f64(c3[3], l3, u23, 1);
            };
            for (int k = 0; k < i0; k += 4) {
                dot_k_step(k + 0);
                dot_k_step(k + 1);
                dot_k_step(k + 2);
                dot_k_step(k + 3);
            }
        } else if constexpr (NB == 2) {
            float64x2_t d0[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
            float64x2_t d1[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
            float64x2_t d2[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
            float64x2_t d3[2] = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
            auto dot2 = [&](int k, float64x2_t (&a0)[2], float64x2_t (&a1)[2],
                            float64x2_t (&a2)[2], float64x2_t (&a3)[2]) {
                const double * RECLU_RESTRICT lk = A + i0 + k * lda;
                const float64x2_t l0 = vld1q_f64(lk + 0);
                const float64x2_t l1 = vld1q_f64(lk + 2);
                const float64x2_t l2 = vld1q_f64(lk + 4);
                const float64x2_t l3 = vld1q_f64(lk + 6);
                const float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                a0[0] = vfmsq_laneq_f64(a0[0], l0, u01, 0);
                a1[0] = vfmsq_laneq_f64(a1[0], l1, u01, 0);
                a2[0] = vfmsq_laneq_f64(a2[0], l2, u01, 0);
                a3[0] = vfmsq_laneq_f64(a3[0], l3, u01, 0);
                a0[1] = vfmsq_laneq_f64(a0[1], l0, u01, 1);
                a1[1] = vfmsq_laneq_f64(a1[1], l1, u01, 1);
                a2[1] = vfmsq_laneq_f64(a2[1], l2, u01, 1);
                a3[1] = vfmsq_laneq_f64(a3[1], l3, u01, 1);
            };
            for (int k = 0; k < i0; k += 4) {
                dot2(k + 0, c0, c1, c2, c3);
                dot2(k + 1, d0, d1, d2, d3);
                dot2(k + 2, c0, c1, c2, c3);
                dot2(k + 3, d0, d1, d2, d3);
            }
            RECLU_FULL_UNROLL
            for (int j = 0; j < 2; ++j) {
                c0[j] = vaddq_f64(c0[j], d0[j]);
                c1[j] = vaddq_f64(c1[j], d1[j]);
                c2[j] = vaddq_f64(c2[j], d2[j]);
                c3[j] = vaddq_f64(c3[j], d3[j]);
            }
        } else {
            float64x2_t d0a = vdupq_n_f64(0.0), d1a = vdupq_n_f64(0.0),
                        d2a = vdupq_n_f64(0.0), d3a = vdupq_n_f64(0.0);
            float64x2_t d0b = vdupq_n_f64(0.0), d1b = vdupq_n_f64(0.0),
                        d2b = vdupq_n_f64(0.0), d3b = vdupq_n_f64(0.0);
            float64x2_t d0c = vdupq_n_f64(0.0), d1c = vdupq_n_f64(0.0),
                        d2c = vdupq_n_f64(0.0), d3c = vdupq_n_f64(0.0);
            auto dot1 = [&](const double * RECLU_RESTRICT lk,
                            float64x2_t uv, auto lane_fn,
                            float64x2_t &a0, float64x2_t &a1,
                            float64x2_t &a2, float64x2_t &a3) {
                a0 = lane_fn(a0, vld1q_f64(lk + 0), uv);
                a1 = lane_fn(a1, vld1q_f64(lk + 2), uv);
                a2 = lane_fn(a2, vld1q_f64(lk + 4), uv);
                a3 = lane_fn(a3, vld1q_f64(lk + 6), uv);
            };
            auto lane0 = [](float64x2_t a, float64x2_t l, float64x2_t u) {
                return vfmsq_laneq_f64(a, l, u, 0);
            };
            auto lane1 = [](float64x2_t a, float64x2_t l, float64x2_t u) {
                return vfmsq_laneq_f64(a, l, u, 1);
            };
            for (int k = 0; k < i0; k += 4) {
                const float64x2_t u01 = vld1q_f64(Bs + k + 0);
                const float64x2_t u23 = vld1q_f64(Bs + k + 2);
                const double * RECLU_RESTRICT lk = A + i0 + k * lda;
                dot1(lk + 0 * lda, u01, lane0, c0[0], c1[0], c2[0], c3[0]);
                dot1(lk + 1 * lda, u01, lane1, d0a,   d1a,   d2a,   d3a);
                dot1(lk + 2 * lda, u23, lane0, d0b,   d1b,   d2b,   d3b);
                dot1(lk + 3 * lda, u23, lane1, d0c,   d1c,   d2c,   d3c);
            }
            c0[0] = vaddq_f64(vaddq_f64(c0[0], d0a), vaddq_f64(d0b, d0c));
            c1[0] = vaddq_f64(vaddq_f64(c1[0], d1a), vaddq_f64(d1b, d1c));
            c2[0] = vaddq_f64(vaddq_f64(c2[0], d2a), vaddq_f64(d2b, d2c));
            c3[0] = vaddq_f64(vaddq_f64(c3[0], d3a), vaddq_f64(d3b, d3c));
        }

        // 2. In-register 8x8 unit-lower diagonal solve (reads strictly lower A only).
        const double * RECLU_RESTRICT D = A + i0 + i0 * lda;

        // kk = 0
        {
            float64x2_t a0 = {0.0, D[1]};
            float64x2_t a1 = vld1q_f64(D + 2);
            float64x2_t a2 = vld1q_f64(D + 4);
            float64x2_t a3 = vld1q_f64(D + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c0[j] = vfmsq_laneq_f64(c0[j], a0, c0[j], 0);
                c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 0);
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c0[j], 0);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c0[j], 0);
            }
        }
        // kk = 1
        {
            const double *D1 = D + lda;
            float64x2_t a1 = vld1q_f64(D1 + 2);
            float64x2_t a2 = vld1q_f64(D1 + 4);
            float64x2_t a3 = vld1q_f64(D1 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 1);
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c0[j], 1);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c0[j], 1);
            }
        }
        // kk = 2
        {
            const double *D2 = D + 2 * lda;
            float64x2_t a1 = {0.0, D2[3]};
            float64x2_t a2 = vld1q_f64(D2 + 4);
            float64x2_t a3 = vld1q_f64(D2 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c1[j] = vfmsq_laneq_f64(c1[j], a1, c1[j], 0);
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c1[j], 0);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c1[j], 0);
            }
        }
        // kk = 3
        {
            const double *D3 = D + 3 * lda;
            float64x2_t a2 = vld1q_f64(D3 + 4);
            float64x2_t a3 = vld1q_f64(D3 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c1[j], 1);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c1[j], 1);
            }
        }
        // kk = 4..6: bottom 4x4 unit-lower block in registers
        ltri_diag4_inreg_neon<NB>(D + 4 + 4 * lda, lda, c2, c3);

        // 3. Store solved 8xNB block ONCE.
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + j * ldb;
            vst1q_f64(bj + 0, c0[j]);
            vst1q_f64(bj + 2, c1[j]);
            vst1q_f64(bj + 4, c2[j]);
            vst1q_f64(bj + 6, c3[j]);
        }
    }

    // --- 4-row drain block (i0 is a multiple of 8) --------------------------
    if (i0 + 4 <= t) {
        float64x2_t c0[NB], c1[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + j * ldb;
            c0[j] = vld1q_f64(bj + 0);
            c1[j] = vld1q_f64(bj + 2);
        }

        auto dot4_k_step = [&](int k) {
            const double * RECLU_RESTRICT lk = A + i0 + k * lda;
            const float64x2_t l0 = vld1q_f64(lk + 0);
            const float64x2_t l1 = vld1q_f64(lk + 2);
            if constexpr (NB == 4) {
                const float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                const float64x2_t u23 = { Bs[k + 2 * ldb], Bs[k + 3 * ldb] };
                c0[0] = vfmsq_laneq_f64(c0[0], l0, u01, 0);
                c1[0] = vfmsq_laneq_f64(c1[0], l1, u01, 0);
                c0[1] = vfmsq_laneq_f64(c0[1], l0, u01, 1);
                c1[1] = vfmsq_laneq_f64(c1[1], l1, u01, 1);
                c0[2] = vfmsq_laneq_f64(c0[2], l0, u23, 0);
                c1[2] = vfmsq_laneq_f64(c1[2], l1, u23, 0);
                c0[3] = vfmsq_laneq_f64(c0[3], l0, u23, 1);
                c1[3] = vfmsq_laneq_f64(c1[3], l1, u23, 1);
            } else if constexpr (NB == 2) {
                const float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                c0[0] = vfmsq_laneq_f64(c0[0], l0, u01, 0);
                c1[0] = vfmsq_laneq_f64(c1[0], l1, u01, 0);
                c0[1] = vfmsq_laneq_f64(c0[1], l0, u01, 1);
                c1[1] = vfmsq_laneq_f64(c1[1], l1, u01, 1);
            } else {
                const float64x2_t u0 = vdupq_n_f64(Bs[k]);
                c0[0] = vfmsq_f64(c0[0], l0, u0);
                c1[0] = vfmsq_f64(c1[0], l1, u0);
            }
        };

        for (int k = 0; k < i0; k += 4) {
            dot4_k_step(k + 0);
            dot4_k_step(k + 1);
            dot4_k_step(k + 2);
            dot4_k_step(k + 3);
        }

        ltri_diag4_inreg_neon<NB>(A + i0 + i0 * lda, lda, c0, c1);

        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + j * ldb;
            vst1q_f64(bj + 0, c0[j]);
            vst1q_f64(bj + 2, c1[j]);
        }
        i0 += 4;
    }

    // --- 2-row NEON drain block (i0 is a multiple of 4) ---------------------
    if (i0 + 2 <= t) {
        float64x2_t c0a[NB], c0b[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            c0a[j] = vld1q_f64(Bs + i0 + j * ldb);
            c0b[j] = vdupq_n_f64(0.0);
        }

        auto dot2_k_step = [&](int k, float64x2_t (&acc)[NB]) {
            const float64x2_t l0 = vld1q_f64(A + i0 + k * lda);
            if constexpr (NB == 4) {
                const float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                const float64x2_t u23 = { Bs[k + 2 * ldb], Bs[k + 3 * ldb] };
                acc[0] = vfmsq_laneq_f64(acc[0], l0, u01, 0);
                acc[1] = vfmsq_laneq_f64(acc[1], l0, u01, 1);
                acc[2] = vfmsq_laneq_f64(acc[2], l0, u23, 0);
                acc[3] = vfmsq_laneq_f64(acc[3], l0, u23, 1);
            } else if constexpr (NB == 2) {
                const float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                acc[0] = vfmsq_laneq_f64(acc[0], l0, u01, 0);
                acc[1] = vfmsq_laneq_f64(acc[1], l0, u01, 1);
            } else {
                acc[0] = vfmsq_f64(acc[0], l0, vdupq_n_f64(Bs[k]));
            }
        };

        for (int k = 0; k < i0; k += 4) {
            dot2_k_step(k + 0, c0a);
            dot2_k_step(k + 1, c0b);
            dot2_k_step(k + 2, c0a);
            dot2_k_step(k + 3, c0b);
        }

        const float64x2_t a0 = { 0.0, A[i0 + 1 + i0 * lda] };
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            float64x2_t cj = vaddq_f64(c0a[j], c0b[j]);
            cj = vfmsq_laneq_f64(cj, a0, cj, 0);
            vst1q_f64(Bs + i0 + j * ldb, cj);
        }
        i0 += 2;
    }

    // --- 1-row NEON drain (i0 is always even; contiguous 128-bit Bs loads) --
    if (i0 < t) {
        const double * RECLU_RESTRICT a_row = A + i0;
        float64x2_t s0[NB], s1[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            s0[j] = vdupq_n_f64(0.0);
            s1[j] = vdupq_n_f64(0.0);
        }

        int k = 0;
        for (; k + 4 <= i0; k += 4) {
            const float64x2_t l0 = { a_row[(k + 0) * lda], a_row[(k + 1) * lda] };
            const float64x2_t l1 = { a_row[(k + 2) * lda], a_row[(k + 3) * lda] };
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                const double * RECLU_RESTRICT bj = Bs + j * ldb + k;
                s0[j] = vfmaq_f64(s0[j], l0, vld1q_f64(bj + 0));
                s1[j] = vfmaq_f64(s1[j], l1, vld1q_f64(bj + 2));
            }
        }
        if (k + 2 <= i0) {
            const float64x2_t l0 = { a_row[(k + 0) * lda], a_row[(k + 1) * lda] };
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                const double * RECLU_RESTRICT bj = Bs + j * ldb + k;
                s0[j] = vfmaq_f64(s0[j], l0, vld1q_f64(bj + 0));
            }
        }
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            Bs[i0 + j * ldb] -= vaddvq_f64(vaddq_f64(s0[j], s1[j]));
        }
    }
}

inline void ltri_base_neon(int t, int r,
    const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
    if (t <= 1 || r <= 0) return;

    constexpr int CBS = 64;
    for (int jb = 0; jb < r; jb += CBS) {
        const int cb = std::min(CBS, r - jb);
        for_each_strip_421(cb, [&](auto w, int j) {
            ltri_strip_neon<decltype(w)::value>(t, A, lda,
                B + (jb + j) * ldb, ldb);
        });
    }
}

#endif // RECLU_LU_NEON_HPP
