// Direct C++ micro-benchmark covering EVERY step executed inside production
// reclu_rlu / dgetrf (src/kernels/rlu.cpp + panel_lu.cpp), using realistic LU
// matrix shapes and shrinking walks rather than flat synthetic arrays:
//
//   1. PIVOT_TRI   : Lower-triangle shrinking-column pivot & fused-update walk
//                    (lengths n, n-1, ..., 1 across n x n; Gelem/s)
//   2. LASWP       : Batched row interchanges (np=4 micro-panel & np=n/2 rlu)
//                    vs LAPACK DLASWP (effective memory bandwidth, GB/s)
//   3. UPDATE_WALK : Shrinking LU trailing-update walk (k0 = 0, 4, ...):
//                    dger4_fused_piv, dger4_c, dger_c vs BLAS (GFLOP/s)
//   4. LTRI        : Unit-lower triangular solve (reclu_ltri_solve, base,
//                    4-col micro-panel walk ltri_panel4_walk vs DTRSM; GFLOP/s)
//   5. PANEL       : Tall leaf panel LU (m x 24, exact reclu_rlu leaf shape):
//                    reclu_lu vs LAPACK dgetf2 & dgetrf (GFLOP/s)
//   6. SCHUR_GEMM  : Recursive LU Schur-complement DGEMM (n/2 x n/2 x n/2 and
//                    square n x n via reclu_dgemm_nn_f; GFLOP/s)
//   7. PARITY      : Even/odd dimension & 8-byte pointer alignment audit across
//                    all key production SIMD micro-kernels
//
// Usage: bench_microkernels [--min-time SECONDS]

#include "reclu.h"
#include "reclu_kernels.h"
#include "lu_kernels.hpp"

#if defined(__APPLE__)
#  define ACCELERATE_NEW_LAPACK
#  include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if !defined(__APPLE__)
extern "C" {
    int idamax_(const int *n, const double *dx, const int *incx);
    void dger_(const int *m, const int *n, const double *alpha,
               const double *x, const int *incx,
               const double *y, const int *incy,
               double *a, const int *lda);
    void dgemm_(const char *transa, const char *transb,
                const int *m, const int *n, const int *k,
                const double *alpha, const double *a, const int *lda,
                const double *b, const int *ldb,
                const double *beta, double *c, const int *ldc);
    void dtrsm_(const char *side, const char *uplo,
                const char *transa, const char *diag,
                const int *m, const int *n,
                const double *alpha, const double *a, const int *lda,
                double *b, const int *ldb);
#ifdef RECLU_BENCH_HAS_LAPACK
    void dlaswp_(const int *n, double *a, const int *lda,
                 const int *k1, const int *k2, const int *ipiv, const int *incx);
    void dgetf2_(const int *m, const int *n, double *a, const int *lda,
                 int *ipiv, int *info);
    void dgetrf_(const int *m, const int *n, double *a, const int *lda,
                 int *ipiv, int *info);
#endif
}
#endif

namespace {

volatile std::int64_t g_sink = 0;

template<typename Fn>
double measure_rate(double work_per_call, double min_time, Fn &&fn) {
    constexpr int kSamples = 5;
    const double sample_target = min_time / static_cast<double>(kSamples);
    fn();
    std::int64_t reps = 1;
    double elapsed = 0.0;
    for (;;) {
        auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t i = 0; i < reps; ++i) fn();
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= sample_target || reps >= (1LL << 30)) break;
        double scale = (elapsed > 1e-9) ? (sample_target / elapsed) * 1.25 : 16.0;
        std::int64_t next = static_cast<std::int64_t>(std::ceil(reps * std::min(scale, 32.0)));
        reps = std::max(reps * 2, next);
    }
    double samples[kSamples];
    samples[0] = elapsed / static_cast<double>(reps);
    for (int s = 1; s < kSamples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (std::int64_t i = 0; i < reps; ++i) fn();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        samples[s] = dt / static_cast<double>(reps);
    }
    std::sort(samples, samples + kSamples);
    const double med = samples[kSamples / 2];
    return (med > 0.0) ? (work_per_call / (med * 1e9)) : 0.0;
}

double lu_flops(int m, int n) {
    double f = 0.0;
    int minmn = std::min(m, n);
    for (int k = 1; k <= minmn; ++k) {
        double r = std::max(m - k, 0);
        double c = std::max(n - k, 0);
        f += 1.0 + r + 2.0 * r * c;
    }
    return f;
}

// ----------------------------------------------------------------------------
// 1. PIVOT_TRI: Lower-triangle shrinking-column pivot & fused update+pivot walk
//    Work = n*(n+1)/2 elements scanned per pass across A(k:n-1, k), k=0..n-1.
// ----------------------------------------------------------------------------
void bench_pivot_tri_section(double min_time) {
    std::printf("=== SECTION: PIVOT_TRI (Gelem/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "n", "kernel", "Gelem/s");
    std::printf("----------------------------------------\n");

    const int sizes[] = {10, 15, 20, 30, 50, 75, 100, 150, 200, 250};
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> U(-1.0, 1.0);

    for (int n : sizes) {
        const std::size_t sz = static_cast<std::size_t>(n) * n;
        std::vector<double> A0(sz), A(sz);
        for (double &v : A0) v = U(rng);
        const double tri_elems = 0.5 * static_cast<double>(n) * (n + 1);
        const double u[3] = {0.25, -0.15, 0.1};

        auto time_tri = [&](auto &&kern) {
            A = A0;
            std::int64_t acc = 0;
            double r = measure_rate(tri_elems, min_time, [&]() {
                for (int k = 0; k < n; ++k) {
                    acc += kern(A.data() + k + static_cast<std::ptrdiff_t>(k) * n, n - k);
                }
                int idx = static_cast<int>(static_cast<std::uint64_t>(acc) % static_cast<std::uint64_t>(n));
                A[idx] = A0[idx] + static_cast<double>(acc & 7) * 1e-13;
            });
            g_sink += acc;
            return r;
        };

        // Exact 4-column micro-panel column-update+pivot walk over lower triangle:
        // for each 4-col group k0: j=0 scans col, j=1/2/3 run fused update+pivot<1/2/3>.
        auto time_panel_fused_walk = [&]() {
            A = A0;
            std::int64_t acc = 0;
            int reset_ctr = 0;
            double r = measure_rate(tri_elems, min_time, [&]() {
                for (int k0 = 0; k0 < n; k0 += 4) {
                    const int jb = std::min(4, n - k0);
                    const int m_sub = n - k0;
                    double *panel = A.data() + k0 + static_cast<std::ptrdiff_t>(k0) * n;
                    acc += find_pivot_c(panel, m_sub);
                    if (jb > 1 && m_sub > 1)
                        acc += update_col_and_find_pivot<1>(m_sub - 1, panel + n + 1, panel + 1, n, u);
                    if (jb > 2 && m_sub > 2)
                        acc += update_col_and_find_pivot<2>(m_sub - 2, panel + 2 * n + 2, panel + 2, n, u);
                    if (jb > 3 && m_sub > 3)
                        acc += update_col_and_find_pivot<3>(m_sub - 3, panel + 3 * n + 3, panel + 3, n, u);
                }
                if ((++reset_ctr & 63) == 0) std::memcpy(A.data(), A0.data(), sz * sizeof(double));
            });
            g_sink += acc;
            return r;
        };

        std::printf("%6d  %-18s  %10.3f\n", n, "find_pivot_c",
            time_tri([](const double *p, int m) { return find_pivot_c(p, m); }));
        std::printf("%6d  %-18s  %10.3f\n", n, "idamax",
            time_tri([](const double *p, int m) { int inc = 1; return idamax_(&m, p, &inc); }));
        std::printf("%6d  %-18s  %10.3f\n", n, "fused_panel_walk",
            time_panel_fused_walk());
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 2. LASWP: Batched row interchanges (panel_lu np=4 & rlu np=n/2) vs DLASWP
//    Effective bandwidth (GB/s) = 32 bytes (2 loads + 2 stores) * swaps / s.
// ----------------------------------------------------------------------------
void bench_laswp_section(double min_time) {
    std::printf("=== SECTION: LASWP (GB/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "n", "kernel", "GB/s");
    std::printf("----------------------------------------\n");

    const int sizes[] = {15, 20, 30, 50, 75, 100, 150, 200, 300, 500};
    std::mt19937 rng(99);

    for (int n : sizes) {
        std::vector<double> A(static_cast<std::size_t>(n) * n, 1.0);
        const int np4 = 4;
        const int nph = n / 2;
        std::vector<int> ipiv4(np4), ipivh(nph);
        int active4 = 0, activeh = 0;
        for (int i = 0; i < np4; ++i) {
            int ip = i + 1 + static_cast<int>(rng() % static_cast<unsigned>(n - i));
            ipiv4[i] = ip;
            if (ip != i + 1) ++active4;
        }
        for (int i = 0; i < nph; ++i) {
            int ip = i + 1 + static_cast<int>(rng() % static_cast<unsigned>(n - i));
            ipivh[i] = ip;
            if (ip != i + 1) ++activeh;
        }

        // Each non-trivial swap touches 2 doubles read + 2 doubles written = 32 B.
        const double bytes4 = 32.0 * static_cast<double>(active4) * n;
        const double bytesh = 32.0 * static_cast<double>(activeh) * (n - nph);

        double r_p4 = measure_rate(bytes4, min_time, [&]() {
            reclu_laswp(np4, ipiv4.data(), A.data(), n, n);
        });
        double r_ph = measure_rate(bytesh, min_time, [&]() {
            reclu_laswp(nph, ipivh.data(), A.data(), n, n - nph);
        });
        std::printf("%6d  %-18s  %10.3f\n", n, "reclu_laswp_p4",   r_p4);
        std::printf("%6d  %-18s  %10.3f\n", n, "reclu_laswp_half", r_ph);
#ifdef RECLU_BENCH_HAS_LAPACK
        double r_lp4 = measure_rate(bytes4, min_time, [&]() {
            int k1 = 1, k2 = np4, incx = 1;
            dlaswp_(&n, A.data(), &n, &k1, &k2, ipiv4.data(), &incx);
        });
        double r_lph = measure_rate(bytesh, min_time, [&]() {
            int nc = n - nph, k1 = 1, k2 = nph, incx = 1;
            dlaswp_(&nc, A.data(), &n, &k1, &k2, ipivh.data(), &incx);
        });
        std::printf("%6d  %-18s  %10.3f\n", n, "dlaswp_p4",   r_lp4);
        std::printf("%6d  %-18s  %10.3f\n", n, "dlaswp_half", r_lph);
#endif
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 3. UPDATE_WALK: Shrinking LU trailing-update walk across an n x n matrix
//    Mirrors panel_lu_blocked4's exact shrinking blocks (n-4, n-8, ...).
// ----------------------------------------------------------------------------
void bench_update_walk_section(double min_time) {
    std::printf("=== SECTION: UPDATE_WALK (GFLOP/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "n", "kernel", "GFLOP/s");
    std::printf("----------------------------------------\n");

    const int sizes[] = {12, 15, 20, 30, 50, 75, 100, 150, 200, 250};
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> U(-0.05, 0.05);

    for (int n : sizes) {
        const std::size_t sz = static_cast<std::size_t>(n) * n;
        std::vector<double> A0(sz), A(sz);
        for (double &v : A0) v = U(rng);

        // Exact flop count of shrinking rank-k walk across n x n:
        auto walk_flops = [&](int step) {
            double f = 0.0;
            for (int k0 = 0; k0 + step < n; k0 += step) {
                const int m = n - (k0 + step);
                f += 2.0 * static_cast<double>(step) * m * m;
            }
            return f;
        };

        const double f4 = walk_flops(4);
        const double f1 = walk_flops(1);

        auto reset_if_needed = [&](int &ctr) {
            if ((++ctr & 15) == 0) std::memcpy(A.data(), A0.data(), sz * sizeof(double));
        };

        int ctr = 0;
        A = A0;
        double r_dger4 = measure_rate(f4, min_time, [&]() {
            for (int k0 = 0; k0 + 4 < n; k0 += 4) {
                const int m = n - (k0 + 4);
                const double *L = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0) * n;
                const double *Umat = A.data() + k0 + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                double *C = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                dger4_c(m, m, L, n, Umat, n, C, n);
            }
            reset_if_needed(ctr);
        });

        ctr = 0; A = A0; int kp = 0;
        double r_dger4_piv = measure_rate(f4, min_time, [&]() {
            for (int k0 = 0; k0 + 4 < n; k0 += 4) {
                const int m = n - (k0 + 4);
                const double *L = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0) * n;
                const double *Umat = A.data() + k0 + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                double *C = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                int w = dger4_first_strip_pivot_kernel(m, m, L, n, Umat, n, C, n, &kp);
                if (m > w) {
                    dger4_kernel(m, m - w, L, n,
                        Umat + static_cast<std::ptrdiff_t>(w) * n, n,
                        C + static_cast<std::ptrdiff_t>(w) * n, n);
                }
                g_sink += kp;
            }
            reset_if_needed(ctr);
        });

        ctr = 0; A = A0;
        double r_dger1 = measure_rate(f1, min_time, [&]() {
            for (int k0 = 0; k0 + 1 < n; ++k0) {
                const int m = n - (k0 + 1);
                const double *L = A.data() + (k0 + 1) + static_cast<std::ptrdiff_t>(k0) * n;
                const double *Umat = A.data() + k0 + static_cast<std::ptrdiff_t>(k0 + 1) * n;
                double *C = A.data() + (k0 + 1) + static_cast<std::ptrdiff_t>(k0 + 1) * n;
                dger_c(m, m, L, Umat, n, C, n);
            }
            reset_if_needed(ctr);
        });

        ctr = 0; A = A0;
        double r_dgemm4 = measure_rate(f4, min_time, [&]() {
            char tr = 'N'; int k = 4; double alpha = -1.0, beta = 1.0;
            for (int k0 = 0; k0 + 4 < n; k0 += 4) {
                const int m = n - (k0 + 4);
                const double *L = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0) * n;
                const double *Umat = A.data() + k0 + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                double *C = A.data() + (k0 + 4) + static_cast<std::ptrdiff_t>(k0 + 4) * n;
                dgemm_(&tr, &tr, &m, &m, &k, &alpha, L, &n, Umat, &n, &beta, C, &n);
            }
            reset_if_needed(ctr);
        });

        ctr = 0; A = A0;
        double r_dger_blas = measure_rate(f1, min_time, [&]() {
            int incx = 1; double alpha = -1.0;
            for (int k0 = 0; k0 + 1 < n; ++k0) {
                const int m = n - (k0 + 1);
                const double *L = A.data() + (k0 + 1) + static_cast<std::ptrdiff_t>(k0) * n;
                const double *Umat = A.data() + k0 + static_cast<std::ptrdiff_t>(k0 + 1) * n;
                double *C = A.data() + (k0 + 1) + static_cast<std::ptrdiff_t>(k0 + 1) * n;
                dger_(&m, &m, &alpha, L, &incx, Umat, &n, C, &n);
            }
            reset_if_needed(ctr);
        });

        std::printf("%6d  %-18s  %10.3f\n", n, "dger4_fused_piv", r_dger4_piv);
        std::printf("%6d  %-18s  %10.3f\n", n, "dger4_c",         r_dger4);
        std::printf("%6d  %-18s  %10.3f\n", n, "dger_c",          r_dger1);
        std::printf("%6d  %-18s  %10.3f\n", n, "dgemm_k4",        r_dgemm4);
        std::printf("%6d  %-18s  %10.3f\n", n, "dger_blas",       r_dger_blas);
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 4. LTRI: Unit-lower triangular solve (rlu.cpp TRSM + panel_lu 4xnr walk)
// ----------------------------------------------------------------------------
void bench_ltri_section(double min_time) {
    std::printf("=== SECTION: LTRI (GFLOP/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "n", "kernel", "GFLOP/s");
    std::printf("----------------------------------------\n");

    const int sizes[] = {10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125};
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> U(-1.0, 1.0);

    for (int n : sizes) {
        std::vector<double> L(static_cast<std::size_t>(n) * n);
        for (double &v : L) v = U(rng);
        const std::size_t b_sz = static_cast<std::size_t>(n) * n;
        const int ring = std::max(1, std::min(64, static_cast<int>((1024 * 1024) / (b_sz * sizeof(double)))));
        std::vector<double> B0(b_sz), Bpool(b_sz * ring);
        for (double &v : B0) v = U(rng);

        auto time_ltri = [&](double flops, auto &&kern) {
            for (int r = 0; r < ring; ++r) std::memcpy(Bpool.data() + r * b_sz, B0.data(), b_sz * sizeof(double));
            int idx = 0;
            return measure_rate(flops, min_time, [&]() {
                double *b = Bpool.data() + static_cast<std::size_t>(idx) * b_sz;
                kern(b);
                if (++idx == ring) idx = 0;
            });
        };

        const double trsm_flops = static_cast<double>(n) * n * (n - 1);
        double p4_walk_flops = 0.0;
        for (int k0 = 0; k0 + 4 < n; k0 += 4) p4_walk_flops += 12.0 * (n - k0 - 4);

        double r_rec   = time_ltri(trsm_flops, [&](double *b) { reclu_ltri_solve(n, n, L.data(), n, b, n); });
        double r_base  = time_ltri(trsm_flops, [&](double *b) { reclu_ltri_base_c(n, n, L.data(), n, b, n); });
        double r_dtrsm = time_ltri(trsm_flops, [&](double *b) {
            char side = 'L', uplo = 'L', tr = 'N', diag = 'U'; double one = 1.0;
            dtrsm_(&side, &uplo, &tr, &diag, &n, &n, &one, L.data(), &n, b, &n);
        });
        double r_p4walk = time_ltri(p4_walk_flops, [&](double *b) {
            for (int k0 = 0; k0 + 4 < n; k0 += 4) {
                const int nr = n - (k0 + 4);
                const double *Lblk = L.data() + k0 + static_cast<std::ptrdiff_t>(k0) * n;
                double *Ublk = b + k0 + static_cast<std::ptrdiff_t>(k0 + 4) * n;
#if defined(RECLU_ISA_NEON)
                ltri_small_panel_neon(4, nr, Lblk, n, Ublk, n);
#elif defined(RECLU_ISA_AVX2)
                ltri_small_panel_avx2(4, nr, Lblk, n, Ublk, n);
#else
                ltri_small_panel_scalar(4, nr, Lblk, n, Ublk, n);
#endif
            }
        });

        std::printf("%6d  %-18s  %10.3f\n", n, "ltri_solve",       r_rec);
        std::printf("%6d  %-18s  %10.3f\n", n, "ltri_solve_c",     r_base);
        std::printf("%6d  %-18s  %10.3f\n", n, "ltri_panel4_walk", r_p4walk);
        std::printf("%6d  %-18s  %10.3f\n", n, "dtrsm",            r_dtrsm);
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 5. PANEL: Tall leaf panel LU (m x 24, exact reclu_rlu leaf blocksize=24)
// ----------------------------------------------------------------------------
void bench_panel_section(double min_time) {
    std::printf("=== SECTION: PANEL (GFLOP/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "m", "kernel", "GFLOP/s");
    std::printf("----------------------------------------\n");

    const int n = 24;
    const int heights[] = {24, 30, 50, 75, 100, 150, 200, 300, 500};
    std::mt19937 rng(321);
    std::uniform_real_distribution<double> U(-1.0, 1.0);

    for (int m : heights) {
        const std::size_t sz = static_cast<std::size_t>(m) * n;
        const int ring = std::max(1, std::min(64, static_cast<int>((1024 * 1024) / (sz * sizeof(double)))));
        std::vector<double> A0(sz), Apool(sz * ring);
        for (double &v : A0) v = U(rng);
        for (int i = 0; i < std::min(m, n); ++i) A0[i + static_cast<std::size_t>(i) * m] += 2.0;
        std::vector<int> ipiv(n);
        const double flops = lu_flops(m, n);

        auto time_panel = [&](auto &&kern) {
            for (int r = 0; r < ring; ++r) std::memcpy(Apool.data() + r * sz, A0.data(), sz * sizeof(double));
            // Time batches of `ring` matrices, refilling outside timing
            int batches = 1;
            {
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < ring; ++r) kern(Apool.data() + r * sz);
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                batches = std::max(1, std::min(200, static_cast<int>(min_time / std::max(dt, 1e-7))));
            }
            double total_s = 0.0;
            for (int b = 0; b < batches; ++b) {
                for (int r = 0; r < ring; ++r) std::memcpy(Apool.data() + r * sz, A0.data(), sz * sizeof(double));
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < ring; ++r) kern(Apool.data() + r * sz);
                total_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            return (flops * batches * ring) / (total_s * 1e9);
        };

        int info = 0;
        double r_reclu = time_panel([&](double *a) {
            reclu_panel_lu_nocheck(m, n, a, m, ipiv.data(), &info);
        });
        std::printf("%6d  %-18s  %10.3f\n", m, "reclu_panel_24", r_reclu);
#ifdef RECLU_BENCH_HAS_LAPACK
        double r_f2 = time_panel([&](double *a) {
            dgetf2_(&m, &n, a, &m, ipiv.data(), &info);
        });
        double r_rf = time_panel([&](double *a) {
            dgetrf_(&m, &n, a, &m, ipiv.data(), &info);
        });
        std::printf("%6d  %-18s  %10.3f\n", m, "dgetf2", r_f2);
        std::printf("%6d  %-18s  %10.3f\n", m, "dgetrf", r_rf);
#endif
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 6. SCHUR_GEMM: Recursive LU Schur-complement DGEMM via reclu_dgemm_nn_f
//    Times top-level (n/2 x n/2 x n/2) and leaf-width (n x n x 24) shapes.
// ----------------------------------------------------------------------------
void bench_schur_gemm_section(double min_time) {
    std::printf("=== SECTION: SCHUR_GEMM (GFLOP/s) ===\n");
    std::printf("%6s  %-18s  %10s\n", "n", "kernel", "GFLOP/s");
    std::printf("----------------------------------------\n");

    const int sizes[] = {30, 50, 75, 100, 150, 200, 300, 400, 500};
    std::mt19937 rng(555);
    std::uniform_real_distribution<double> U(-0.05, 0.05);

    for (int n : sizes) {
        const int h = n / 2;
        const int kb = 24;
        std::vector<double> A(static_cast<std::size_t>(n) * n),
                            B(static_cast<std::size_t>(n) * n),
                            C(static_cast<std::size_t>(n) * n, 0.0);
        for (double &v : A) v = U(rng);
        for (double &v : B) v = U(rng);

        const double f_half = 2.0 * static_cast<double>(h) * h * h;
        const double f_k24  = 2.0 * static_cast<double>(n - kb) * (n - kb) * kb;

        double r_half = measure_rate(f_half, min_time, [&]() {
            reclu_dgemm_nn_f(h, h, h, -1.0, A.data(), n, B.data(), n, 1.0, C.data(), n);
        });
        double r_k24 = measure_rate(f_k24, min_time, [&]() {
            const int m = n - kb;
            reclu_dgemm_nn_f(m, m, kb, -1.0, A.data(), n, B.data(), n, 1.0, C.data(), n);
        });
        std::printf("%6d  %-18s  %10.3f\n", n, "dgemm_schur_half", r_half);
        std::printf("%6d  %-18s  %10.3f\n", n, "dgemm_schur_k24",  r_k24);
        std::printf("\n");
    }
}

// ----------------------------------------------------------------------------
// 7. PARITY: Even/odd dimension & 8-byte pointer alignment audit across all
//    key production SIMD micro-kernels.
//    Columns: kernel  even_aln  odd_size  even_mis8  odd_mis8
//      even_aln  : m = M,   lda = M,   ptr offset = 0 (16-byte aligned)
//      odd_size  : m = M+1, lda = M+1, ptr offset = 0 (odd dimension & stride)
//      even_mis8 : m = M,   lda = M+2, ptr offset = 1 (all cols 8B misaligned)
//      odd_mis8  : m = M+1, lda = M+2, ptr offset = 1 (odd size + 8B misaligned)
// ----------------------------------------------------------------------------
void bench_parity_section(double min_time) {
    std::printf("=== SECTION: PARITY (GFLOP/s or Gelem/s) ===\n");
    std::printf("%-16s  %10s  %10s  %10s  %10s\n",
        "kernel", "even_aln", "odd_size", "even_mis8", "odd_mis8");
    std::printf("----------------------------------------------------------------\n");

    std::mt19937 rng(777);
    std::uniform_real_distribution<double> U(-0.05, 0.05);

    struct Layout { int m; int lda; int off; };
    auto make_layouts = [](int base) {
        return std::array<Layout, 4>{{
            {base,     base,     0},
            {base + 1, base + 1, 0},
            {base,     base + 2, 1},
            {base + 1, base + 2, 1},
        }};
    };

    auto emit = [](const char *name, const double r[4]) {
        std::printf("%-16s  %10.3f  %10.3f  %10.3f  %10.3f\n",
            name, r[0], r[1], r[2], r[3]);
    };

    // dger_c (m x m, base = 120)
    {
        auto ls = make_layouts(120);
        double r[4];
        for (int i = 0; i < 4; ++i) {
            const auto &c = ls[i];
            std::vector<double> A(static_cast<std::size_t>(c.lda + 4) * (c.m + 4), 0.0);
            std::vector<double> x(c.m + 4), y(static_cast<std::size_t>(c.lda) * (c.m + 4));
            for (double &v : x) v = U(rng);
            for (double &v : y) v = U(rng);
            r[i] = measure_rate(2.0 * c.m * c.m, min_time, [&]() {
                dger_c(c.m, c.m, x.data() + c.off, y.data() + c.off, c.lda,
                       A.data() + c.off + c.lda, c.lda);
            });
        }
        emit("dger_c", r);
    }

    // dger4_c (m x m, base = 120)
    {
        auto ls = make_layouts(120);
        double r[4];
        for (int i = 0; i < 4; ++i) {
            const auto &c = ls[i];
            std::vector<double> L(static_cast<std::size_t>(c.lda + 4) * 8);
            std::vector<double> Umat(static_cast<std::size_t>(c.lda + 4) * (c.m + 4));
            std::vector<double> C(static_cast<std::size_t>(c.lda + 4) * (c.m + 4), 0.0);
            for (double &v : L) v = U(rng);
            for (double &v : Umat) v = U(rng);
            r[i] = measure_rate(8.0 * c.m * c.m, min_time, [&]() {
                dger4_c(c.m, c.m, L.data() + c.off, c.lda,
                        Umat.data() + c.off, c.lda, C.data() + c.off, c.lda);
            });
        }
        emit("dger4_c", r);
    }

    // ltri_base_c (t x t, base = 40)
    {
        auto ls = make_layouts(40);
        double r[4];
        for (int i = 0; i < 4; ++i) {
            const auto &c = ls[i];
            std::vector<double> L(static_cast<std::size_t>(c.lda + 4) * (c.m + 4));
            std::vector<double> B0(static_cast<std::size_t>(c.lda + 4) * (c.m + 4));
            std::vector<double> B(B0.size());
            for (double &v : L) v = U(rng) / c.m;
            for (double &v : B0) v = U(rng);
            const double flops = static_cast<double>(c.m) * (c.m - 1) * c.m;
            r[i] = measure_rate(flops, min_time, [&]() {
                std::memcpy(B.data(), B0.data(), B.size() * sizeof(double));
                reclu_ltri_base_c(c.m, c.m, L.data() + c.off, c.lda, B.data() + c.off, c.lda);
            });
        }
        emit("ltri_base", r);
    }

    // panel_lu (m x 24, base = 240)
    {
        auto ls = make_layouts(240);
        double r[4];
        const int n = 24;
        for (int i = 0; i < 4; ++i) {
            const auto &c = ls[i];
            std::vector<double> A0(static_cast<std::size_t>(c.lda + 4) * (n + 4));
            std::vector<double> A(A0.size());
            for (double &v : A0) v = U(rng);
            for (int k = 0; k < n; ++k) A0[c.off + k + static_cast<std::size_t>(k) * c.lda] += 2.0;
            std::vector<int> ipiv(n);
            int info = 0;
            const double flops = lu_flops(c.m, n);
            r[i] = measure_rate(flops, min_time, [&]() {
                std::memcpy(A.data(), A0.data(), A.size() * sizeof(double));
                reclu_panel_lu_nocheck(c.m, n, A.data() + c.off, c.lda, ipiv.data(), &info);
            });
        }
        emit("panel_lu_24", r);
    }

    // reclu_dgetrs (N/T, nrhs = 1 and 4, base = 120)
    struct SolveCase { const char *name; char tr; int nrhs; };
    const SolveCase scases[] = {
        {"dgetrs_N1", 'N', 1},
        {"dgetrs_T1", 'T', 1},
        {"dgetrs_N4", 'N', 4},
        {"dgetrs_T4", 'T', 4},
    };
    auto dls = make_layouts(120);
    for (const auto &sc : scases) {
        double r[4];
        for (int i = 0; i < 4; ++i) {
            const auto &c = dls[i];
            std::vector<double> A(static_cast<std::size_t>(c.lda + 4) * (c.m + 4));
            std::vector<double> B0(static_cast<std::size_t>(c.lda + 4) * (sc.nrhs + 4));
            std::vector<double> B(B0.size());
            for (double &v : A) v = U(rng);
            for (int k = 0; k < c.m; ++k) A[c.off + k + static_cast<std::size_t>(k) * c.lda] += 2.0;
            for (double &v : B0) v = U(rng);
            std::vector<int> ipiv(c.m);
            int info = 0;
            reclu_rlu(c.m, c.m, A.data() + c.off, c.lda, ipiv.data(), &info);
            const double flops = 2.0 * c.m * c.m * sc.nrhs;
            r[i] = measure_rate(flops, min_time, [&]() {
                std::memcpy(B.data(), B0.data(), B.size() * sizeof(double));
                reclu_dgetrs(sc.tr, c.m, sc.nrhs, A.data() + c.off, c.lda,
                             ipiv.data(), B.data() + c.off, c.lda, &info);
            });
        }
        emit(sc.name, r);
    }

    // find_pivot_c (n = 120/121, offset 0/1)
    {
        auto pls = make_layouts(120);
        double r[4];
        for (int i = 0; i < 4; ++i) {
            const auto &c = pls[i];
            std::vector<double> a(c.m + 8);
            for (double &v : a) v = U(rng);
            r[i] = measure_rate(static_cast<double>(c.m), min_time, [&]() {
                g_sink += find_pivot_c(a.data() + c.off, c.m);
            });
        }
        emit("find_pivot_c", r);
    }

    std::printf("\n");
}

} // namespace

int main(int argc, char **argv) {
#if defined(__APPLE__)
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#endif
    double min_time = 0.06;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--min-time") == 0) {
            min_time = std::atof(argv[i + 1]);
        }
    }

    // 100ms P-core warmup
    {
        std::vector<double> a(64 * 64, 1.0);
        for (int i = 0; i < 64; ++i) a[i + i * 64] = 10.0;
        std::vector<int> p(64); int info = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.1) {
            std::vector<double> tmp = a;
            reclu_lu(64, 64, tmp.data(), 64, p.data(), &info);
        }
    }

    bench_pivot_tri_section(min_time);
    bench_laswp_section(min_time);
    bench_update_walk_section(min_time);
    bench_ltri_section(min_time);
    bench_panel_section(min_time);
    bench_schur_gemm_section(min_time);
    bench_parity_section(min_time);
    return (g_sink == -123456789LL) ? 1 : 0;
}
