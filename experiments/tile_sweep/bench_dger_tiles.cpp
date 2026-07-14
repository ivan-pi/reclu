// Runtime tile sweep for the register-tiled DGER kernel: times the LU trailing-
// update walk for every RB x JBS tile in tile_table.inc, so throughput (and,
// under perf, cache/branch behaviour) can be mapped over the tile grid.
//
// Methodology mirrors benchmarks/bench_kernels.cpp: instead of sweeping matrix
// sizes, each measurement replays the trailing-update sequence of an unblocked
// LU factorization over a fixed N x N panel (the "LU walk"). At step k the
// rank-1 update hits the shrinking trailing block A(k+1:N, k+1:N), reproducing
// the cache/stride regime the kernel sees inside DGETF2 -- the regime the
// register tile is tuned for. No Google Benchmark dependency, so the binary is
// trivial to wrap under `perf stat`.
//
// Two modes:
//   --grid            time every tile at each --sizes value; print CSV
//                     rb,jbs,size,gflops on stdout (one process; for the
//                     throughput heat-map).
//   --tile RB JBS     run ONLY that tile, a fixed workload (--size x --reps),
//                     then print one CSV line. Because the LU-walk flop count
//                     depends only on N, every tile run this way does identical
//                     work, so hardware counters collected by wrapping the
//                     process in `perf stat` are directly comparable across
//                     tiles (see sweep_perf.sh).
//
// Build (native, on the machine you measure):
//   c++ -O3 -march=native -std=c++17 -I<repo>/src bench_dger_tiles.cpp -o bench_dger_tiles

#include "dger.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// Sink to stop the compiler from eliding the walk (its result is otherwise
// unused). Written after every walk; never read by the program.
volatile double g_sink = 0.0;

// Replay the LU trailing-update walk over an N x N panel (column-major, leading
// dimension lda). Identical to bench_kernels.cpp's dger_lu_walk.
template<int RB, int JBS>
inline void lu_walk(int N, double* A, int lda) {
    for (int k = 0; k < N - 1; ++k) {
        const int len = N - 1 - k;
        dger_kernel<RB, JBS>(len, len,
            &A[(k + 1) + k * lda],                 // x: pivot column (incx = 1)
            &A[k + (k + 1) * lda], lda,            // y: pivot row    (incy = lda)
            &A[(k + 1) + (k + 1) * lda], lda);     // trailing block
    }
}

// Flops of the walk: sum_k 2*(N-1-k)^2 (one FMA = 2 flops per trailing entry).
double walk_flops(int N) {
    double f = 0.0;
    for (int k = 0; k < N - 1; ++k) {
        const double s = double(N - 1 - k);
        f += 2.0 * s * s;
    }
    return f;
}

// Run `reps` fresh LU walks at size N; return elapsed seconds. A0 holds the
// pristine panel, refreshed into A before every walk so each sees identical
// inputs (the O(N^2) refresh is negligible next to the O(N^3/3) walk for the
// sizes swept, and avoids value drift over repeated in-place updates).
template<int RB, int JBS>
double time_tile(int N, int reps, const std::vector<double>& A0,
                 std::vector<double>& A) {
    const int lda = N;
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    for (int r = 0; r < reps; ++r) {
        std::memcpy(A.data(), A0.data(), A0.size() * sizeof(double));
        lu_walk<RB, JBS>(N, A.data(), lda);
        asm volatile("" ::: "memory");        // barrier: keep the walk
        g_sink = A[0];
    }
    const auto t1 = clk::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

// GFLOP/s of a tile at size N, auto-choosing reps to fill a ~time_budget window.
template<int RB, int JBS>
double gflops_tile(int N, double time_budget) {
    const int lda = N;
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(0.5, 1.5);
    std::vector<double> A0(size_t(lda) * N), A(A0.size());
    for (double& v : A0) v = dist(rng);

    int reps = 4;                              // grow until we cover the budget
    for (;;) {
        const double s = time_tile<RB, JBS>(N, reps, A0, A);
        if (s >= time_budget || reps >= (1 << 20)) {
            return walk_flops(N) * reps / s * 1e-9;
        }
        reps *= 2;
    }
}

// Fixed-workload run for perf counting: exactly `reps` walks at size N.
template<int RB, int JBS>
double gflops_fixed(int N, int reps) {
    const int lda = N;
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(0.5, 1.5);
    std::vector<double> A0(size_t(lda) * N), A(A0.size());
    for (double& v : A0) v = dist(rng);
    const double s = time_tile<RB, JBS>(N, reps, A0, A);
    return walk_flops(N) * reps / s * 1e-9;
}

// Runtime dispatch table over the generated grid. Each entry carries the tile
// dimensions and pointers to the two specialized runners.
struct Tile {
    int rb, jbs;
    double (*gflops)(int, double);
    double (*fixed)(int, int);
};

const Tile kTiles[] = {
#define RECLU_TILE(RB, JBS) { RB, JBS, &gflops_tile<RB, JBS>, &gflops_fixed<RB, JBS> },
#include "tile_table.inc"
#undef RECLU_TILE
};
constexpr int kNTiles = int(sizeof(kTiles) / sizeof(kTiles[0]));

void run_grid(const std::vector<int>& sizes, double budget) {
    std::printf("rb,jbs,size,gflops\n");
    for (int size : sizes) {
        for (const Tile& t : kTiles) {
            const double g = t.gflops(size, budget);
            std::printf("%d,%d,%d,%.3f\n", t.rb, t.jbs, size, g);
            std::fflush(stdout);
        }
    }
}

int run_single(int rb, int jbs, int N, int reps) {
    for (const Tile& t : kTiles) {
        if (t.rb == rb && t.jbs == jbs) {
            const double g = t.fixed(N, reps);
            // stderr: human/summary; stdout: one clean CSV line for collection.
            std::fprintf(stderr, "tile %dx%d  N=%d reps=%d  %.2f GFLOP/s\n",
                         rb, jbs, N, reps, g);
            std::printf("rb,jbs,size,reps,gflops\n%d,%d,%d,%d,%.3f\n",
                        rb, jbs, N, reps, g);
            return 0;
        }
    }
    std::fprintf(stderr, "tile %dx%d not in table (regenerate tile_table.inc)\n",
                 rb, jbs);
    return 2;
}

std::vector<int> parse_sizes(const char* s) {
    std::vector<int> out;
    for (const char* p = s; *p;) {
        char* end;
        long v = std::strtol(p, &end, 10);
        if (end == p) break;
        if (v > 0) out.push_back(int(v));
        p = end;
        while (*p == ',' || *p == ' ') ++p;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes = {48, 120, 200};
    double budget = 0.25;      // seconds per (tile,size) in grid mode
    int N = 192, reps = 300;   // fixed workload for --tile / perf mode
    int mode_tile = 0, trb = 0, tjbs = 0;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--grid")) {
            mode_tile = 0;
        } else if (!std::strcmp(argv[i], "--tile") && i + 2 < argc) {
            mode_tile = 1; trb = std::atoi(argv[++i]); tjbs = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--sizes") && i + 1 < argc) {
            sizes = parse_sizes(argv[++i]);
        } else if (!std::strcmp(argv[i], "--size") && i + 1 < argc) {
            N = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) {
            reps = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--budget") && i + 1 < argc) {
            budget = std::atof(argv[++i]);
        } else if (!std::strcmp(argv[i], "--list")) {
            for (const Tile& t : kTiles) std::printf("%d %d\n", t.rb, t.jbs);
            return 0;
        } else {
            std::fprintf(stderr,
                "usage: %s [--grid --sizes \"48 120 200\" --budget 0.25]\n"
                "       %s  --tile RB JBS --size N --reps R\n"
                "       %s  --list\n", argv[0], argv[0], argv[0]);
            return 1;
        }
    }

    if (kNTiles == 0) {
        std::fprintf(stderr, "tile table is empty (no NEON/AVX2 tiles for this ISA?)\n");
        return 3;
    }
    if (mode_tile) return run_single(trb, tjbs, N, reps);
    run_grid(sizes, budget);
    return 0;
}
