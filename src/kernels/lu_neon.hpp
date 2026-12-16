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

// Pass-2 winning-block index recovery from memory (used by find_pivot_neon
// where `a` is read-only and already hot in L1D).
template <int BlkLen>
inline int32_t find_max_in_blk_neon(const double* RECLU_RESTRICT blk, double global_max) {
    #pragma GCC unroll 1
    for (int32_t k = 0; k < BlkLen; ++k) {
        if (std::fabs(blk[k]) == global_max) return k;
    }
    return 0;
}

// AArch64 NEON partial-pivot search (BLAS IDAMAX): returns the 1-based index
// of the largest-magnitude element in a[0..n-1] (earliest index on ties), or
// 0 when n < 1.
//
// Two-pass 4-way (8 doubles/iter) binary-tree vmaxnmq_f64 + vmaxnmvq_f64 scan
// with an overlapping final 8-element NEON block for ragged `n % 8 != 0`
// (zero scalar tail for any n >= 8; strict `>` preserves earliest-index ties).
// Uses an overlapping 4-element NEON scan for n = 4..7.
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

    double  global_max = -1.0;
    int32_t best_block = -1;
    const int32_t n8   = n & ~7;

    for (int32_t i = 0; i < n8; i += 8) {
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

    if (n8 < n) {
        const int32_t t = n - 8;
        float64x2_t v0 = vabsq_f64(vld1q_f64(a + t + 0));
        float64x2_t v1 = vabsq_f64(vld1q_f64(a + t + 2));
        float64x2_t v2 = vabsq_f64(vld1q_f64(a + t + 4));
        float64x2_t v3 = vabsq_f64(vld1q_f64(a + t + 6));

        const double bmax = vmaxnmvq_f64(
            vmaxnmq_f64(vmaxnmq_f64(v0, v1), vmaxnmq_f64(v2, v3)));
        if (bmax > global_max) {
            global_max = bmax;
            best_block = t;
        }
    }

    if (RECLU_UNLIKELY(best_block < 0)) return 1; // all-NaN input -> index 1
    return best_block + find_max_in_blk_neon<8>(a + best_block, global_max) + 1;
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
    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + 2 * ldl;
    const double * RECLU_RESTRICT L3 = L + 3 * ldl;

    // Preload 4xNB block of U into scalar/paired registers outside the row loop.
    // For NB=4: 8 NEON vectors (2 per kk). For NB=2: 4 vectors. For NB=1: 4 scalars.
    double u[4][NB];
    RECLU_FULL_UNROLL
    for (int kk = 0; kk < 4; ++kk) {
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) {
            u[kk][jj] = U[kk + jj * ldu];
        }
    }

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

    if constexpr (NB == 4) {
        double * RECLU_RESTRICT C0 = As;
        double * RECLU_RESTRICT C1 = As + lda;
        double * RECLU_RESTRICT C2 = As + 2 * lda;
        double * RECLU_RESTRICT C3 = As + 3 * lda;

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
    } else { // Cold remainder strips: NB == 2 or NB == 1
        float64x2_t uv[4];
        RECLU_FULL_UNROLL
        for (int kk = 0; kk < 4; ++kk) {
            if constexpr (NB == 2) uv[kk] = float64x2_t{ u[kk][0], u[kk][1] };
            else                   uv[kk] = vdupq_n_f64(u[kk][0]);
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
            track8(c[0][0], c[0][1], c[0][2], c[0][3], i);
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
            track2(c[0], i);
        }

        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                double * RECLU_RESTRICT cj = As + jj * lda;
                const double vj = cj[i] - (l0*u[0][jj] + l1*u[1][jj] + l2*u[2][jj] + l3*u[3][jj]);
                cj[i] = vj;
                if (jj == 0) track1(vj, i);
            }
        }
    }

    if constexpr (TRACK_PIVOT) {
        // Preserve LAPACK tie-breaking and NaN-diagonal behavior in registers
        // (zero memory reload of As[0] or As[best_block..]).
        if (m <= 0 || !(global_max > col0_abs)) {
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
        //    i0 is a multiple of 8, so unrolling k by 4 needs no remainder loop
        //    and exposes 4x load parallelism while keeping c[4][NB] in regs.
        auto dot_k_step = [&](int k) {
            const double * RECLU_RESTRICT lk = A + i0 + k * lda;
            float64x2_t l0 = vld1q_f64(lk + 0);
            float64x2_t l1 = vld1q_f64(lk + 2);
            float64x2_t l2 = vld1q_f64(lk + 4);
            float64x2_t l3 = vld1q_f64(lk + 6);

            if constexpr (NB == 4) {
                float64x2_t u01 = { Bs[k], Bs[k + ldb] };
                float64x2_t u23 = { Bs[k + 2*ldb],
                                    Bs[k + 3*ldb] };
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

    // --- 4-row drain block --------------------------------------------------
    if (i0 + 4 <= t) {
        float64x2_t c0[NB], c1[NB];
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            double * RECLU_RESTRICT bj = Bs + i0 + j * ldb;
            c0[j] = vld1q_f64(bj + 0);
            c1[j] = vld1q_f64(bj + 2);
        }

        for (int k = 0; k < i0; ++k) {
            const double * RECLU_RESTRICT lk = A + i0 + k * lda;
            float64x2_t l0 = vld1q_f64(lk + 0);
            float64x2_t l1 = vld1q_f64(lk + 2);
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                float64x2_t u = vdupq_n_f64(Bs[k + j * ldb]);
                c0[j] = vfmsq_f64(c0[j], l0, u);
                c1[j] = vfmsq_f64(c1[j], l1, u);
            }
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

    // --- Exact ragged tail: 1..3 remaining rows (zero OOB reads/writes) -----
    ltri_tail_scalar<NB>(t, i0, A, lda, Bs, ldb);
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
