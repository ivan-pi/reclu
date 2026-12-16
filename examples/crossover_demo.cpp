// Crossover example driver (C++ API): compares unblocked micro-panel LU
// (`reclu_lu`) against recursively blocked LU (`reclu_rlu_tuned` with forced
// recursion) across square matrix sizes n = 8..160 to locate the exact
// crossover point where recursive blocking becomes profitable on this CPU/BLAS.

#include "reclu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace {

double lu_flops(int n) {
    const double dn = static_cast<double>(n);
    return (2.0 / 3.0) * dn * dn * dn - 0.5 * dn * dn + (5.0 / 6.0) * dn;
}

template <class Fn>
double measure_gflops(int n, const std::vector<double> &A0, Fn fn, double min_sec = 0.08) {
    constexpr int kTiles = 8;
    std::vector<double> work(static_cast<std::size_t>(n) * n);
    std::vector<int> ipiv(n);

    // Warmup
    work = A0;
    int info = 0;
    fn(n, n, work.data(), n, ipiv.data(), &info);

    int reps = 1;
    double elapsed = 0.0;
    for (;;) {
        std::vector<double> pool(static_cast<std::size_t>(reps) * n * n);
        for (int r = 0; r < reps; ++r)
            std::copy(A0.begin(), A0.end(), pool.begin() + static_cast<std::ptrdiff_t>(r) * n * n);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            fn(n, n, pool.data() + static_cast<std::ptrdiff_t>(r) * n * n, n, ipiv.data(), &info);
        }
        auto t1 = std::chrono::steady_clock::now();
        elapsed = std::chrono::duration<double>(t1 - t0).count();
        if (elapsed >= min_sec || reps >= (1 << 20)) break;
        const int next = static_cast<int>(reps * std::max(2.0, min_sec / std::max(elapsed, 1e-9)));
        reps = std::min(std::max(next, reps * 2), 1 << 20);
        (void)kTiles;
    }
    return lu_flops(n) * static_cast<double>(reps) / (elapsed * 1e9);
}

} // namespace

int main() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::printf("%6s  %12s  %12s  %10s  %s\n",
                "n", "reclu_lu", "reclu_rlu*", "speedup", "winner");
    std::printf("------------------------------------------------------------\n");

    constexpr int kBlockSize = 24;
    int crossover_n = -1;
    for (int n = 8; n <= 160; n += 8) {
        std::vector<double> A0(static_cast<std::size_t>(n) * n);
        for (double &v : A0) v = dist(rng);

        const double g_unb = measure_gflops(n, A0, reclu_lu);
        // Force recursion (threshold=0, blocksize=24) so the true crossover
        // between panel LU and recursive BLAS-3 LU is directly visible.
        const double g_rec = measure_gflops(n, A0,
            [](int m, int k, double *a, int lda, int *ip, int *inf) {
                reclu_rlu_tuned(m, k, a, lda, ip, inf, kBlockSize, 0);
            });
        const double ratio = g_rec / g_unb;
        const char *winner = (n <= kBlockSize) ? "leaf (same)"
                           : (ratio > 1.0      ? "recursive" : "unblocked");
        if (n > kBlockSize) {
            if (ratio > 1.0 && crossover_n < 0) crossover_n = n;
            else if (ratio <= 1.0) crossover_n = -1;
        }

        std::printf("%6d  %9.2f GF  %9.2f GF  %9.2fx  %s\n",
                    n, g_unb, g_rec, ratio, winner);
    }

    std::printf("\n* reclu_rlu* uses forced recursion (blocksize=24, threshold=0).\n");
    if (crossover_n > 0) {
        std::printf("Empirical crossover point: recursive blocking overtakes unblocked LU near n = %d.\n",
                    crossover_n);
    }
    return 0;
}
