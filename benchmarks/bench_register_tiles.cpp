// Register-tiling micro-benchmark sweeping (RB rows x NB cols) tiles over the
// exact shrinking LU walk at n = 40, 48, 120 (matching benchmarks/bench_kernels.cpp)
// for BOTH:
//   1. Rank-1 DGER  (dger_kernel<RB, NB>, same grid as bench_kernels.cpp)
//   2. Rank-4 DGER4 (production panel_lu update: templated RB x NB NEON/AVX2 tile)
//
// Proves the register-tile choice empirically (FMA latency hiding vs vector
// register pressure / stack spills) without requiring Google Benchmark.

#include "lu_kernels.hpp"

#if defined(__APPLE__)
#  define ACCELERATE_NEW_LAPACK
#  include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#if defined(RECLU_ISA_NEON)
// Generalized RB x NB rank-4 NEON micro-kernel for register-tile sweeps.
// Uses the same packed-U vfmsq_laneq_f64 strategy as production dger4_strip_neon
// (which corresponds to RB=8, NB=4 -> 16 C + 4 L + 2 U = 22 / 32 NEON regs).
template<int RB, int NB>
inline void dger4_tile_neon(int m, int n,
    const double * RECLU_RESTRICT L, int ldl,
    const double * RECLU_RESTRICT U, int ldu,
    double * RECLU_RESTRICT A, int lda)
{
    static_assert(RB % 2 == 0 && RB >= 2, "RB must be an even integer");
    static_assert(NB % 2 == 0 && NB >= 2 && NB <= 8, "NB must be even in [2, 8]");
    constexpr int MR = RB / 2;
    constexpr int UP = (NB + 1) / 2; // packed pairs per kk

    const double * RECLU_RESTRICT L0 = L;
    const double * RECLU_RESTRICT L1 = L + ldl;
    const double * RECLU_RESTRICT L2 = L + static_cast<std::ptrdiff_t>(2) * ldl;
    const double * RECLU_RESTRICT L3 = L + static_cast<std::ptrdiff_t>(3) * ldl;

    int j = 0;
    for (; j + NB <= n; j += NB) {
        alignas(16) double upack[4][UP * 2] = {};
        RECLU_FULL_UNROLL
        for (int kk = 0; kk < 4; ++kk) {
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) {
                upack[kk][jj] = U[kk + static_cast<std::ptrdiff_t>(j + jj) * ldu];
            }
        }

        double * RECLU_RESTRICT C[NB];
        RECLU_FULL_UNROLL
        for (int jj = 0; jj < NB; ++jj) C[jj] = A + static_cast<std::ptrdiff_t>(j + jj) * lda;

        int i = 0;
        for (; i + RB <= m; i += RB) {
            float64x2_t c[NB][MR];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                RECLU_FULL_UNROLL
                for (int ii = 0; ii < MR; ++ii)
                    c[jj][ii] = vld1q_f64(C[jj] + i + 2 * ii);

            auto step = [&](const double * RECLU_RESTRICT lk, const double * RECLU_RESTRICT uk) {
                float64x2_t lv[MR];
                RECLU_FULL_UNROLL
                for (int ii = 0; ii < MR; ++ii) lv[ii] = vld1q_f64(lk + 2 * ii);
                RECLU_FULL_UNROLL
                for (int p = 0; p < UP; ++p) {
                    float64x2_t uv = vld1q_f64(uk + 2 * p);
                    const int j0 = 2 * p;
                    const int j1 = 2 * p + 1;
                    RECLU_FULL_UNROLL
                    for (int ii = 0; ii < MR; ++ii)
                        c[j0][ii] = vfmsq_laneq_f64(c[j0][ii], lv[ii], uv, 0);
                    RECLU_FULL_UNROLL
                    for (int ii = 0; ii < MR; ++ii)
                        c[j1][ii] = vfmsq_laneq_f64(c[j1][ii], lv[ii], uv, 1);
                }
            };

            step(L0 + i, upack[0]);
            step(L1 + i, upack[1]);
            step(L2 + i, upack[2]);
            step(L3 + i, upack[3]);

            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                RECLU_FULL_UNROLL
                for (int ii = 0; ii < MR; ++ii)
                    vst1q_f64(C[jj] + i + 2 * ii, c[jj][ii]);
        }
        // Clean 2-row + 1-row drain
        for (; i + 2 <= m; i += 2) {
            float64x2_t c[NB];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) c[jj] = vld1q_f64(C[jj] + i);
            auto step2 = [&](const double * RECLU_RESTRICT lk, const double * RECLU_RESTRICT uk) {
                float64x2_t lv = vld1q_f64(lk);
                RECLU_FULL_UNROLL
                for (int p = 0; p < UP; ++p) {
                    float64x2_t uv = vld1q_f64(uk + 2 * p);
                    c[2 * p]     = vfmsq_laneq_f64(c[2 * p],     lv, uv, 0);
                    c[2 * p + 1] = vfmsq_laneq_f64(c[2 * p + 1], lv, uv, 1);
                }
            };
            step2(L0 + i, upack[0]); step2(L1 + i, upack[1]);
            step2(L2 + i, upack[2]); step2(L3 + i, upack[3]);
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj) vst1q_f64(C[jj] + i, c[jj]);
        }
        if (i < m) {
            const double l0 = L0[i], l1 = L1[i], l2 = L2[i], l3 = L3[i];
            RECLU_FULL_UNROLL
            for (int jj = 0; jj < NB; ++jj)
                C[jj][i] -= l0*upack[0][jj] + l1*upack[1][jj] + l2*upack[2][jj] + l3*upack[3][jj];
        }
    }
    if (j < n) {
        dger4_block_neon(m, n - j, L, ldl,
            U + static_cast<std::ptrdiff_t>(j) * ldu, ldu,
            A + static_cast<std::ptrdiff_t>(j) * lda, lda);
    }
}
#endif

template<typename Fn>
double measure_walk(double flops, double min_time, Fn &&fn) {
    fn();
    int reps = 1;
    double elapsed = 0.0;
    for (;;) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn();
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= min_time || reps >= (1 << 24)) break;
        double scale = (elapsed > 1e-9) ? (min_time / elapsed) * 1.25 : 16.0;
        reps = std::max(reps * 2, static_cast<int>(std::ceil(reps * std::min(scale, 32.0))));
    }
    return (flops * reps) / (elapsed * 1e9);
}

double walk_flops(int N, int step) {
    double f = 0.0;
    for (int k0 = 0; k0 + step < N; k0 += step) {
        const double m = static_cast<double>(N - k0 - step);
        f += 2.0 * step * m * m;
    }
    return f;
}

template<int RB, int NB>
double run_dger1_tile(int N, const std::vector<double> &A0, double min_time) {
    std::vector<double> A = A0;
    const double flops = walk_flops(N, 1);
    int ctr = 0;
    return measure_walk(flops, min_time, [&]() {
        for (int k = 0; k + 1 < N; ++k) {
            const int m = N - k - 1;
            dger_kernel<RB, NB>(m, m,
                &A[(k + 1) + static_cast<std::ptrdiff_t>(k) * N],
                &A[k + static_cast<std::ptrdiff_t>(k + 1) * N], N,
                &A[(k + 1) + static_cast<std::ptrdiff_t>(k + 1) * N], N);
        }
        if ((++ctr & 15) == 0) std::memcpy(A.data(), A0.data(), A0.size() * sizeof(double));
    });
}

#if defined(RECLU_ISA_NEON)
template<int RB, int NB>
double run_dger4_tile(int N, const std::vector<double> &A0, double min_time) {
    std::vector<double> A = A0;
    const double flops = walk_flops(N, 4);
    int ctr = 0;
    return measure_walk(flops, min_time, [&]() {
        for (int k0 = 0; k0 + 4 < N; k0 += 4) {
            const int m = N - k0 - 4;
            dger4_tile_neon<RB, NB>(m, m,
                &A[(k0 + 4) + static_cast<std::ptrdiff_t>(k0) * N], N,
                &A[k0 + static_cast<std::ptrdiff_t>(k0 + 4) * N], N,
                &A[(k0 + 4) + static_cast<std::ptrdiff_t>(k0 + 4) * N], N);
        }
        if ((++ctr & 15) == 0) std::memcpy(A.data(), A0.data(), A0.size() * sizeof(double));
    });
}
#endif

} // namespace

int main(int argc, char **argv) {
#if defined(__APPLE__)
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    double min_time = 0.08;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--min-time") == 0) min_time = std::atof(argv[i + 1]);

    const int sizes[] = {40, 48, 120};
    std::vector<std::vector<double>> mats(3);
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> U(-0.05, 0.05);
    for (int s = 0; s < 3; ++s) {
        mats[s].resize(static_cast<std::size_t>(sizes[s]) * sizes[s]);
        for (double &v : mats[s]) v = U(rng);
    }

    // 100ms warmup
    run_dger1_tile<8, 4>(120, mats[2], 0.10);

#if defined(RECLU_ISA_NEON)
    std::printf("=== SECTION: DGER1_TILES (GFLOP/s, LU walk) ===\n");
    std::printf("%-10s  %8s  %8s  %8s  %6s\n", "tile", "n=40", "n=48", "n=120", "regs");
    std::printf("--------------------------------------------------\n");
    auto emit1 = [&](const char *name, int regs, auto fn) {
        std::printf("%-10s  %8.2f  %8.2f  %8.2f  %6d\n",
            name, fn(40, mats[0]), fn(48, mats[1]), fn(120, mats[2]), regs);
    };
    emit1("2x4",  1+4,  [&](int n, const auto &a){ return run_dger1_tile<2, 4>(n, a, min_time); });
    emit1("2x6",  1+6,  [&](int n, const auto &a){ return run_dger1_tile<2, 6>(n, a, min_time); });
    emit1("4x4",  2+4,  [&](int n, const auto &a){ return run_dger1_tile<4, 4>(n, a, min_time); });
    emit1("4x6",  2+6,  [&](int n, const auto &a){ return run_dger1_tile<4, 6>(n, a, min_time); });
    emit1("4x8",  2+8,  [&](int n, const auto &a){ return run_dger1_tile<4, 8>(n, a, min_time); });
    emit1("6x4",  3+4,  [&](int n, const auto &a){ return run_dger1_tile<6, 4>(n, a, min_time); });
    emit1("8x4*", 4+4,  [&](int n, const auto &a){ return run_dger1_tile<8, 4>(n, a, min_time); });
    emit1("8x6",  4+6,  [&](int n, const auto &a){ return run_dger1_tile<8, 6>(n, a, min_time); });
    emit1("8x8",  4+8,  [&](int n, const auto &a){ return run_dger1_tile<8, 8>(n, a, min_time); });
    emit1("12x4", 6+4,  [&](int n, const auto &a){ return run_dger1_tile<12, 4>(n, a, min_time); });
    emit1("4x12", 2+12, [&](int n, const auto &a){ return run_dger1_tile<4, 12>(n, a, min_time); });
    std::printf("\n");

    std::printf("=== SECTION: DGER4_TILES (GFLOP/s, LU walk) ===\n");
    std::printf("%-10s  %8s  %8s  %8s  %6s\n", "tile", "n=40", "n=48", "n=120", "regs");
    std::printf("--------------------------------------------------\n");
    auto emit4 = [&](const char *name, int regs, auto fn) {
        std::printf("%-10s  %8.2f  %8.2f  %8.2f  %6d\n",
            name, fn(40, mats[0]), fn(48, mats[1]), fn(120, mats[2]), regs);
    };
    // Live NEON regs = (RB/2)*NB accumulators + (RB/2) L vectors + ceil(NB/2) U pairs
    emit4("4x2",  4+2+1,  [&](int n, const auto &a){ return run_dger4_tile<4, 2>(n, a, min_time); });
    emit4("4x4*", 8+2+8,  [&](int n, const auto &a){ return run_dger4_tile<4, 4>(n, a, min_time); });
    emit4("4x6",  12+2+3, [&](int n, const auto &a){ return run_dger4_tile<4, 6>(n, a, min_time); });
    emit4("6x4",  12+3+2, [&](int n, const auto &a){ return run_dger4_tile<6, 4>(n, a, min_time); });
    emit4("8x2",  8+4+1,  [&](int n, const auto &a){ return run_dger4_tile<8, 2>(n, a, min_time); });
    emit4("8x4",  16+4+2, [&](int n, const auto &a){ return run_dger4_tile<8, 4>(n, a, min_time); });
    emit4("8x6",  24+4+3, [&](int n, const auto &a){ return run_dger4_tile<8, 6>(n, a, min_time); });
    emit4("10x4", 20+5+2, [&](int n, const auto &a){ return run_dger4_tile<10, 4>(n, a, min_time); });
    emit4("12x2", 12+6+1, [&](int n, const auto &a){ return run_dger4_tile<12, 2>(n, a, min_time); });
    emit4("12x4", 24+6+2, [&](int n, const auto &a){ return run_dger4_tile<12, 4>(n, a, min_time); });
#endif
    return 0;
}
