#ifndef RECLU_LU_NEON_HPP
#define RECLU_LU_NEON_HPP

// AArch64 NEON LU factorization micro-kernels:
//   1. Partial-pivot search (find_pivot_neon)
//   2. Rank-1 / rank-4 updates & fused column-update + pivot search
//   3. Write-once register-blocked unit-lower TRSM & 4-col micro-panel solve

#include "isa.hpp"

// --- 1. Pivot search --------------------------------------------------------
#include <arm_neon.h>
#include <cmath>
#include <cstdint>

// AArch64 NEON partial-pivot search (BLAS IDAMAX): returns the 1-based index
// of the largest-magnitude element in a[0..n-1] (earliest index on ties), or
// 0 when n < 1.
//
// Two-pass 4-way (8 doubles/iter) binary-tree vmaxnmq_f64 + vmaxnmvq_f64 scan
// with a zero-constant-pool early-exit Pass-2 scan on the single winning block.
inline int32_t find_pivot_neon(const double* RECLU_RESTRICT a, int32_t n) {
    if (RECLU_UNLIKELY(n < 1)) return 0;

    if (n <= 8) {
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

    double  global_max = -1.0;
    int32_t best_block = -1;
    int32_t best_idx   = 0;
    int32_t i          = 0;

    for (; i + 8 <= n; i += 8) {
        float64x2_t v0 = vabsq_f64(vld1q_f64(a + i + 0));
        float64x2_t v1 = vabsq_f64(vld1q_f64(a + i + 2));
        float64x2_t v2 = vabsq_f64(vld1q_f64(a + i + 4));
        float64x2_t v3 = vabsq_f64(vld1q_f64(a + i + 6));

        const double bmax = vmaxnmvq_f64(
            vmaxnmq_f64(vmaxnmq_f64(v0, v1), vmaxnmq_f64(v2, v3)));
        if (RECLU_UNLIKELY(bmax > global_max)) {
            global_max = bmax;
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
        const double* RECLU_RESTRICT blk = a + best_block;
        #pragma GCC unroll 1
        for (int32_t k = 0; k < 8; ++k) {
            if (std::fabs(blk[k]) == global_max) {
                best_idx = best_block + k;
                break;
            }
        }
    }

    return best_idx + 1;
}

// --- 2. Trailing updates (DGER / DGER4 / fused update+pivot) ----------------
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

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
    const double * RECLU_RESTRICT ys, int incy,
    double * RECLU_RESTRICT As, int lda)
{
    constexpr int MR = RB / 2;

    float64x2_t yb[NB];
    RECLU_FULL_UNROLL
    for (int jj = 0; jj < NB; ++jj)
        yb[jj] = vdupq_n_f64(ys[static_cast<std::ptrdiff_t>(jj) * incy]);

    int i = 0;
    for (; i + RB <= m; i += RB) {
        float64x2_t vx[MR];
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < MR; ++ii)
            vx[ii] = vld1q_f64(x + i + 2 * ii);

        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            double * RECLU_RESTRICT c = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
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
            double * RECLU_RESTRICT c = As + static_cast<std::ptrdiff_t>(jj) * lda + i;
            float64x2_t va = vld1q_f64(c);
            va = vfmsq_f64(va, yb[jj], vx);
            vst1q_f64(c, va);
        }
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
inline void dger_cols_cascade_neon(int &j, int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
{
    for (; j + W <= n; j += W) {
        dger_strip_neon<RB, W>(m, x,
            y + static_cast<std::ptrdiff_t>(j) * incy, incy,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    }
    if constexpr (W > 1)
        dger_cols_cascade_neon<RB, W / 2>(j, m, n, x, y, incy, A, lda);
}

template<int RB, int JBS>
inline void dger_neon_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, int incy,
    double * RECLU_RESTRICT A, int lda)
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
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT As, int lda)
{
    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + static_cast<std::ptrdiff_t>(2) * ldl;
    const double * RECLU_RESTRICT L3 = L + static_cast<std::ptrdiff_t>(3) * ldl;

    // Preload 4xNB block of U into scalar/paired registers outside the row loop.
    // For NB=4: 8 NEON vectors (2 per kk). For NB=2: 4 vectors. For NB=1: 4 scalars.
    double u[4][NB];
    RECLU_FULL_UNROLL
    for (int kk = 0; kk < 4; ++kk) {
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            u[kk][jj] = U[kk + static_cast<std::ptrdiff_t>(jj) * ldu];
        }
    }

    double global_max = -1.0;
    int best_block = -1;
    int best_idx   = 0;
    int i = 0;

    auto track4 = [&](float64x2_t v0, float64x2_t v1, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            const double bmax = vmaxnmvq_f64(vmaxnmq_f64(vabsq_f64(v0), vabsq_f64(v1)));
            if (RECLU_UNLIKELY(bmax > global_max)) {
                global_max = bmax;
                best_block = row_idx;
            }
        }
    };
    auto track8 = [&](float64x2_t v0, float64x2_t v1,
                      float64x2_t v2, float64x2_t v3, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            float64x2_t m01 = vmaxnmq_f64(vabsq_f64(v0), vabsq_f64(v1));
            float64x2_t m23 = vmaxnmq_f64(vabsq_f64(v2), vabsq_f64(v3));
            const double bmax = vmaxnmvq_f64(vmaxnmq_f64(m01, m23));
            if (RECLU_UNLIKELY(bmax > global_max)) {
                global_max = bmax;
                best_block = row_idx;
            }
        }
    };
    auto track2 = [&](float64x2_t v, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            const double a0 = std::fabs(vgetq_lane_f64(v, 0));
            if (a0 > global_max) { global_max = a0; best_idx = row_idx;     best_block = -1; }
            const double a1 = std::fabs(vgetq_lane_f64(v, 1));
            if (a1 > global_max) { global_max = a1; best_idx = row_idx + 1; best_block = -1; }
        }
    };
    auto track1 = [&](double v, int row_idx) {
        if constexpr (TRACK_PIVOT) {
            const double a0 = std::fabs(v);
            if (a0 > global_max) { global_max = a0; best_idx = row_idx; best_block = -1; }
        }
    };

    if constexpr (NB == 4) {
        double * RECLU_RESTRICT C0 = As;
        double * RECLU_RESTRICT C1 = As + lda;
        double * RECLU_RESTRICT C2 = As + static_cast<std::ptrdiff_t>(2) * lda;
        double * RECLU_RESTRICT C3 = As + static_cast<std::ptrdiff_t>(3) * lda;

        // Keep the entire 4x4 U block in 8 NEON vectors outside the row loop:
        // 8 (C) + 2 (L) + 8 (U) = 18 / 32 NEON regs -> zero spills, zero U reloads!
        const float64x2_t u0a = { u[0][0], u[0][1] }, u0b = { u[0][2], u[0][3] };
        const float64x2_t u1a = { u[1][0], u[1][1] }, u1b = { u[1][2], u[1][3] };
        const float64x2_t u2a = { u[2][0], u[2][1] }, u2b = { u[2][2], u[2][3] };
        const float64x2_t u3a = { u[3][0], u[3][1] }, u3b = { u[3][2], u[3][3] };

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
            track4(c00, c10, i);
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
            track2(c0, i);
            i += 2;
        }

        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            const double v0 = C0[i] - (l0*u[0][0] + l1*u[1][0] + l2*u[2][0] + l3*u[3][0]);
            C0[i] = v0;
            C1[i] -= l0*u[0][1] + l1*u[1][1] + l2*u[2][1] + l3*u[3][1];
            C2[i] -= l0*u[0][2] + l1*u[1][2] + l2*u[2][2] + l3*u[3][2];
            C3[i] -= l0*u[0][3] + l1*u[1][3] + l2*u[2][3] + l3*u[3][3];
            track1(v0, i);
        }
    } else if constexpr (NB == 2) {
        double * RECLU_RESTRICT C0 = As;
        double * RECLU_RESTRICT C1 = As + lda;
        float64x2_t u0 = {u[0][0], u[0][1]};
        float64x2_t u1 = {u[1][0], u[1][1]};
        float64x2_t u2 = {u[2][0], u[2][1]};
        float64x2_t u3 = {u[3][0], u[3][1]};

        for (; i + 8 <= m; i += 8) {
            float64x2_t c00 = vld1q_f64(C0 + i + 0), c10 = vld1q_f64(C0 + i + 2),
                        c20 = vld1q_f64(C0 + i + 4), c30 = vld1q_f64(C0 + i + 6);
            float64x2_t c01 = vld1q_f64(C1 + i + 0), c11 = vld1q_f64(C1 + i + 2),
                        c21 = vld1q_f64(C1 + i + 4), c31 = vld1q_f64(C1 + i + 6);

            auto step = [&](const double * RECLU_RESTRICT lk, float64x2_t uv) {
                float64x2_t l0 = vld1q_f64(lk + 0), l1 = vld1q_f64(lk + 2),
                            l2 = vld1q_f64(lk + 4), l3 = vld1q_f64(lk + 6);
                c00 = vfmsq_laneq_f64(c00, l0, uv, 0); c10 = vfmsq_laneq_f64(c10, l1, uv, 0);
                c20 = vfmsq_laneq_f64(c20, l2, uv, 0); c30 = vfmsq_laneq_f64(c30, l3, uv, 0);
                c01 = vfmsq_laneq_f64(c01, l0, uv, 1); c11 = vfmsq_laneq_f64(c11, l1, uv, 1);
                c21 = vfmsq_laneq_f64(c21, l2, uv, 1); c31 = vfmsq_laneq_f64(c31, l3, uv, 1);
            };
            step(L0 + i, u0); step(L1 + i, u1); step(L2 + i, u2); step(L3 + i, u3);

            vst1q_f64(C0 + i + 0, c00); vst1q_f64(C0 + i + 2, c10);
            vst1q_f64(C0 + i + 4, c20); vst1q_f64(C0 + i + 6, c30);
            vst1q_f64(C1 + i + 0, c01); vst1q_f64(C1 + i + 2, c11);
            vst1q_f64(C1 + i + 4, c21); vst1q_f64(C1 + i + 6, c31);
            track8(c00, c10, c20, c30, i);
        }

        for (; i + 2 <= m; i += 2) {
            float64x2_t c0 = vld1q_f64(C0 + i), c1 = vld1q_f64(C1 + i);
            float64x2_t l0 = vld1q_f64(L0 + i), l1 = vld1q_f64(L1 + i),
                        l2 = vld1q_f64(L2 + i), l3 = vld1q_f64(L3 + i);
            c0 = vfmsq_laneq_f64(c0, l0, u0, 0); c1 = vfmsq_laneq_f64(c1, l0, u0, 1);
            c0 = vfmsq_laneq_f64(c0, l1, u1, 0); c1 = vfmsq_laneq_f64(c1, l1, u1, 1);
            c0 = vfmsq_laneq_f64(c0, l2, u2, 0); c1 = vfmsq_laneq_f64(c1, l2, u2, 1);
            c0 = vfmsq_laneq_f64(c0, l3, u3, 0); c1 = vfmsq_laneq_f64(c1, l3, u3, 1);
            vst1q_f64(C0 + i, c0); vst1q_f64(C1 + i, c1);
            track2(c0, i);
        }

        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            const double v0 = C0[i] - (l0*u[0][0] + l1*u[1][0] + l2*u[2][0] + l3*u[3][0]);
            C0[i] = v0;
            C1[i] -= l0*u[0][1] + l1*u[1][1] + l2*u[2][1] + l3*u[3][1];
            track1(v0, i);
        }
    } else { // NB == 1
        double * RECLU_RESTRICT C0 = As;
        float64x2_t u01 = {u[0][0], u[1][0]};
        float64x2_t u23 = {u[2][0], u[3][0]};

        for (; i + 8 <= m; i += 8) {
            float64x2_t c0 = vld1q_f64(C0 + i + 0), c1 = vld1q_f64(C0 + i + 2),
                        c2 = vld1q_f64(C0 + i + 4), c3 = vld1q_f64(C0 + i + 6);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L0 + i + 0), u01, 0);
            c1 = vfmsq_laneq_f64(c1, vld1q_f64(L0 + i + 2), u01, 0);
            c2 = vfmsq_laneq_f64(c2, vld1q_f64(L0 + i + 4), u01, 0);
            c3 = vfmsq_laneq_f64(c3, vld1q_f64(L0 + i + 6), u01, 0);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L1 + i + 0), u01, 1);
            c1 = vfmsq_laneq_f64(c1, vld1q_f64(L1 + i + 2), u01, 1);
            c2 = vfmsq_laneq_f64(c2, vld1q_f64(L1 + i + 4), u01, 1);
            c3 = vfmsq_laneq_f64(c3, vld1q_f64(L1 + i + 6), u01, 1);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L2 + i + 0), u23, 0);
            c1 = vfmsq_laneq_f64(c1, vld1q_f64(L2 + i + 2), u23, 0);
            c2 = vfmsq_laneq_f64(c2, vld1q_f64(L2 + i + 4), u23, 0);
            c3 = vfmsq_laneq_f64(c3, vld1q_f64(L2 + i + 6), u23, 0);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L3 + i + 0), u23, 1);
            c1 = vfmsq_laneq_f64(c1, vld1q_f64(L3 + i + 2), u23, 1);
            c2 = vfmsq_laneq_f64(c2, vld1q_f64(L3 + i + 4), u23, 1);
            c3 = vfmsq_laneq_f64(c3, vld1q_f64(L3 + i + 6), u23, 1);
            vst1q_f64(C0 + i + 0, c0); vst1q_f64(C0 + i + 2, c1);
            vst1q_f64(C0 + i + 4, c2); vst1q_f64(C0 + i + 6, c3);
            track8(c0, c1, c2, c3, i);
        }
        for (; i + 2 <= m; i += 2) {
            float64x2_t c0 = vld1q_f64(C0 + i);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L0 + i), u01, 0);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L1 + i), u01, 1);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L2 + i), u23, 0);
            c0 = vfmsq_laneq_f64(c0, vld1q_f64(L3 + i), u23, 1);
            vst1q_f64(C0 + i, c0);
            track2(c0, i);
        }
        if (i < m) {
            const double v0 = C0[i] - (L0[i]*u[0][0] + L1[i]*u[1][0] + L2[i]*u[2][0] + L3[i]*u[3][0]);
            C0[i] = v0;
            track1(v0, i);
        }
    }

    if constexpr (TRACK_PIVOT) {
        if (best_block >= 0) {
            constexpr int kBlkLen = (NB == 4) ? 4 : 8;
            const double *blk = As + best_block;
            #pragma GCC unroll 1
            for (int k = 0; k < kBlkLen; ++k) {
                if (std::fabs(blk[k]) == global_max) {
                    best_idx = best_block + k;
                    break;
                }
            }
        }
        // Preserve LAPACK tie-breaking and NaN-diagonal behavior: if As[0] is
        // NaN or ties As[best_idx], diagonal row 0 wins.
        if (m > 0 && !(std::fabs(As[best_idx]) > std::fabs(As[0]))) {
            best_idx = 0;
        }
        return best_idx;
    }
    return 0;
}

inline int dger4_first_strip_pivot_neon(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda,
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
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        dger4_strip_neon<4>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    }
    if (j + 2 <= n) {
        dger4_strip_neon<2>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
        j += 2;
    }
    if (j < n) {
        dger4_strip_neon<1>(mb, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    }
}

inline void dger4_neon_kernel(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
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
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT u)
{
    static_assert(K >= 1 && K <= 3, "K must be 1, 2, or 3");
    if (len <= 0) return 0;

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = (K >= 2) ? (L + ldl) : nullptr;
    const double * RECLU_RESTRICT L2 = (K >= 3) ? (L + static_cast<std::ptrdiff_t>(2) * ldl) : nullptr;

    float64x2_t u01 = { u[0], (K >= 2) ? u[1] : 0.0 };
    float64x2_t u2v = vdupq_n_f64((K >= 3) ? u[2] : 0.0);

    double global_max = -1.0;
    int best_block = -1;
    int best_idx   = 0;
    int i          = 0;

    for (; i + 8 <= len; i += 8) {
        float64x2_t a0 = vld1q_f64(col + i + 0);
        float64x2_t a1 = vld1q_f64(col + i + 2);
        float64x2_t a2 = vld1q_f64(col + i + 4);
        float64x2_t a3 = vld1q_f64(col + i + 6);

        a0 = vfmsq_laneq_f64(a0, vld1q_f64(L0 + i + 0), u01, 0);
        a1 = vfmsq_laneq_f64(a1, vld1q_f64(L0 + i + 2), u01, 0);
        a2 = vfmsq_laneq_f64(a2, vld1q_f64(L0 + i + 4), u01, 0);
        a3 = vfmsq_laneq_f64(a3, vld1q_f64(L0 + i + 6), u01, 0);

        if constexpr (K >= 2) {
            a0 = vfmsq_laneq_f64(a0, vld1q_f64(L1 + i + 0), u01, 1);
            a1 = vfmsq_laneq_f64(a1, vld1q_f64(L1 + i + 2), u01, 1);
            a2 = vfmsq_laneq_f64(a2, vld1q_f64(L1 + i + 4), u01, 1);
            a3 = vfmsq_laneq_f64(a3, vld1q_f64(L1 + i + 6), u01, 1);
        }
        if constexpr (K >= 3) {
            a0 = vfmsq_f64(a0, vld1q_f64(L2 + i + 0), u2v);
            a1 = vfmsq_f64(a1, vld1q_f64(L2 + i + 2), u2v);
            a2 = vfmsq_f64(a2, vld1q_f64(L2 + i + 4), u2v);
            a3 = vfmsq_f64(a3, vld1q_f64(L2 + i + 6), u2v);
        }

        vst1q_f64(col + i + 0, a0);
        vst1q_f64(col + i + 2, a1);
        vst1q_f64(col + i + 4, a2);
        vst1q_f64(col + i + 6, a3);

        float64x2_t m01  = vmaxnmq_f64(vabsq_f64(a0), vabsq_f64(a1));
        float64x2_t m23  = vmaxnmq_f64(vabsq_f64(a2), vabsq_f64(a3));
        const double bmax = vmaxnmvq_f64(vmaxnmq_f64(m01, m23));
        if (RECLU_UNLIKELY(bmax > global_max)) {
            global_max = bmax;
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
        const double *blk = col + best_block;
        #pragma GCC unroll 1
        for (int k = 0; k < 8; ++k) {
            if (std::fabs(blk[k]) == global_max) {
                best_idx = best_block + k;
                break;
            }
        }
    }
    if (!(std::fabs(col[best_idx]) > std::fabs(col[0]))) best_idx = 0;

    return best_idx;
}

// --- 3. Unit-lower triangular solve (LTRI) ----------------------------------
#include <algorithm>
#include <arm_neon.h>
#include <cstddef>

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

// Fast standalone 4x4 unit-lower solve against a 4xNB RHS block (used both for
// the 4-row drain and by panel_lu for the 4-col micro-panel upper block U12).
template<int NB>
inline void ltri_diag4_neon(const double * RECLU_RESTRICT D, int lda,
                            double * RECLU_RESTRICT Bs, int ldb)
{
    static_assert(NB == 1 || NB == 2 || NB == 4, "NB must be 1, 2, or 4");

    float64x2_t c0[NB], c1[NB];
    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) {
        double * RECLU_RESTRICT bj = Bs + static_cast<std::ptrdiff_t>(j) * ldb;
        c0[j] = vld1q_f64(bj + 0);
        c1[j] = vld1q_f64(bj + 2);
    }

    // kk = 0: strictly lower entries D(1,0), D(2,0), D(3,0)
    {
        float64x2_t a0 = {0.0, D[1]};
        float64x2_t a1 = vld1q_f64(D + 2);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            c0[j] = vfmsq_laneq_f64(c0[j], a0, c0[j], 0);
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 0);
        }
    }
    // kk = 1: strictly lower entries D(2,1), D(3,1)
    {
        float64x2_t a1 = vld1q_f64(D + lda + 2);
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c0[j], 1);
        }
    }
    // kk = 2: strictly lower entry D(3,2)
    {
        float64x2_t a1 = {0.0, D[static_cast<std::ptrdiff_t>(2) * lda + 3]};
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            c1[j] = vfmsq_laneq_f64(c1[j], a1, c1[j], 0);
        }
    }

    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) {
        double * RECLU_RESTRICT bj = Bs + static_cast<std::ptrdiff_t>(j) * ldb;
        vst1q_f64(bj + 0, c0[j]);
        vst1q_f64(bj + 2, c1[j]);
    }
}

// Helper for panel_lu: solve jb x nrhs (jb <= 4) upper block in place.
inline void ltri_small_panel_neon(int jb, int nrhs,
    const double * RECLU_RESTRICT L, int lda,
    double * RECLU_RESTRICT U, int ldb)
{
    if (jb <= 1 || nrhs <= 0) return;

    if (jb == 4) {
        int j = 0;
        for (; j + 4 <= nrhs; j += 4)
            ltri_diag4_neon<4>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
        if (j + 2 <= nrhs) {
            ltri_diag4_neon<2>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
            j += 2;
        }
        if (j < nrhs)
            ltri_diag4_neon<1>(L, lda, U + static_cast<std::ptrdiff_t>(j) * ldb, ldb);
        return;
    }

    // jb == 2 or 3 (only occurs on wide matrices where m % 4 != 0)
    for (int j = 0; j < nrhs; ++j) {
        double * RECLU_RESTRICT u = U + static_cast<std::ptrdiff_t>(j) * ldb;
        if (jb >= 2) u[1] -= L[1] * u[0];
        if (jb >= 3) {
            u[2] -= L[2] * u[0] + L[lda + 2] * u[1];
        }
    }
}

template<int NB>
inline void ltri_strip_neon(int t,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT Bs, int ldb)
{
    static_assert(NB == 1 || NB == 2 || NB == 4, "NB must be 1, 2, or 4");

    int i0 = 0;

    // --- Main 8-row write-once blocks ---------------------------------------
    for (; i0 + 8 <= t; i0 += 8) {
        float64x2_t c0[NB], c1[NB], c2[NB], c3[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            c0[j] = vld1q_f64(bj + 0);
            c1[j] = vld1q_f64(bj + 2);
            c2[j] = vld1q_f64(bj + 4);
            c3[j] = vld1q_f64(bj + 6);
        }

        // 1. Lazy left-looking dot phase: accumulate k = 0 .. i0-1 in registers.
        //    i0 is a multiple of 8, so unrolling k by 4 needs no remainder loop
        //    and exposes 4x load parallelism while keeping c[4][NB] in regs.
        auto dot_k_step = [&](int k) {
            const double * RECLU_RESTRICT lk = A + i0 + static_cast<std::ptrdiff_t>(k) * lda;
            float64x2_t l0 = vld1q_f64(lk + 0);
            float64x2_t l1 = vld1q_f64(lk + 2);
            float64x2_t l2 = vld1q_f64(lk + 4);
            float64x2_t l3 = vld1q_f64(lk + 6);

            if constexpr (NB == 4) {
                float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                float64x2_t u23 = { Bs[k + static_cast<std::ptrdiff_t>(2)*ldb],
                                    Bs[k + static_cast<std::ptrdiff_t>(3)*ldb] };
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
            } else if constexpr (NB == 2) {
                float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                c0[0] = vfmsq_laneq_f64(c0[0], l0, u01, 0);
                c1[0] = vfmsq_laneq_f64(c1[0], l1, u01, 0);
                c2[0] = vfmsq_laneq_f64(c2[0], l2, u01, 0);
                c3[0] = vfmsq_laneq_f64(c3[0], l3, u01, 0);

                c0[1] = vfmsq_laneq_f64(c0[1], l0, u01, 1);
                c1[1] = vfmsq_laneq_f64(c1[1], l1, u01, 1);
                c2[1] = vfmsq_laneq_f64(c2[1], l2, u01, 1);
                c3[1] = vfmsq_laneq_f64(c3[1], l3, u01, 1);
            } else {
                float64x2_t u0 = vdupq_n_f64(Bs[k]);
                c0[0] = vfmsq_f64(c0[0], l0, u0);
                c1[0] = vfmsq_f64(c1[0], l1, u0);
                c2[0] = vfmsq_f64(c2[0], l2, u0);
                c3[0] = vfmsq_f64(c3[0], l3, u0);
            }
        };

        for (int k = 0; k < i0; k += 4) {
            dot_k_step(k + 0);
            dot_k_step(k + 1);
            dot_k_step(k + 2);
            dot_k_step(k + 3);
        }

        // 2. In-register 8x8 unit-lower diagonal solve (reads strictly lower A only).
        const double * RECLU_RESTRICT D = A + i0 + static_cast<std::ptrdiff_t>(i0) * lda;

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
            const double *D2 = D + static_cast<std::ptrdiff_t>(2) * lda;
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
            const double *D3 = D + static_cast<std::ptrdiff_t>(3) * lda;
            float64x2_t a2 = vld1q_f64(D3 + 4);
            float64x2_t a3 = vld1q_f64(D3 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c1[j], 1);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c1[j], 1);
            }
        }
        // kk = 4
        {
            const double *D4 = D + static_cast<std::ptrdiff_t>(4) * lda;
            float64x2_t a2 = {0.0, D4[5]};
            float64x2_t a3 = vld1q_f64(D4 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c2[j] = vfmsq_laneq_f64(c2[j], a2, c2[j], 0);
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c2[j], 0);
            }
        }
        // kk = 5
        {
            const double *D5 = D + static_cast<std::ptrdiff_t>(5) * lda;
            float64x2_t a3 = vld1q_f64(D5 + 6);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c2[j], 1);
            }
        }
        // kk = 6
        {
            const double *D6 = D + static_cast<std::ptrdiff_t>(6) * lda;
            float64x2_t a3 = {0.0, D6[7]};
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                c3[j] = vfmsq_laneq_f64(c3[j], a3, c3[j], 0);
            }
        }

        // 3. Store solved 8xNB block ONCE.
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            vst1q_f64(bj + 0, c0[j]);
            vst1q_f64(bj + 2, c1[j]);
            vst1q_f64(bj + 4, c2[j]);
            vst1q_f64(bj + 6, c3[j]);
        }
    }

    // --- 4-row drain block --------------------------------------------------
    if (i0 + 4 <= t) {
        float64x2_t c0[NB], c1[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            c0[j] = vld1q_f64(bj + 0);
            c1[j] = vld1q_f64(bj + 2);
        }

        for (int k = 0; k < i0; ++k) {
            const double * RECLU_RESTRICT lk = A + i0 + static_cast<std::ptrdiff_t>(k) * lda;
            float64x2_t l0 = vld1q_f64(lk + 0);
            float64x2_t l1 = vld1q_f64(lk + 2);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                float64x2_t u = vdupq_n_f64(Bs[k + static_cast<std::ptrdiff_t>(j) * ldb]);
                c0[j] = vfmsq_f64(c0[j], l0, u);
                c1[j] = vfmsq_f64(c1[j], l1, u);
            }
        }

        const double * RECLU_RESTRICT D = A + i0 + static_cast<std::ptrdiff_t>(i0) * lda;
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
            float64x2_t a1 = {0.0, D[static_cast<std::ptrdiff_t>(2) * lda + 3]};
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j)
                c1[j] = vfmsq_laneq_f64(c1[j], a1, c1[j], 0);
        }

        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + static_cast<std::ptrdiff_t>(j) * ldb;
            vst1q_f64(bj + 0, c0[j]);
            vst1q_f64(bj + 2, c1[j]);
        }
        i0 += 4;
    }

    // --- Exact ragged tail: 1..3 remaining rows (zero OOB reads/writes) -----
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

inline void ltri_base_neon(int t, int r,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT B, int ldb)
{
    if (t <= 1 || r <= 0) return;

    constexpr int CBS = 64;
    for (int jb = 0; jb < r; jb += CBS) {
        const int cb = std::min(CBS, r - jb);
        int j = 0;
        for (; j + 4 <= cb; j += 4) {
            ltri_strip_neon<4>(t, A, lda,
                B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
        }
        if (j + 2 <= cb) {
            ltri_strip_neon<2>(t, A, lda,
                B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
            j += 2;
        }
        if (j < cb) {
            ltri_strip_neon<1>(t, A, lda,
                B + static_cast<std::ptrdiff_t>(jb + j) * ldb, ldb);
        }
    }
}

#endif // RECLU_LU_NEON_HPP
