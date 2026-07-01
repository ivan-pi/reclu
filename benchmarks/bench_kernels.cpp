// C++ micro-benchmarks for the reclu rank-1 update (DGER) kernel.
//
// Instead of sweeping matrix sizes, each benchmark replays the trailing-update
// sequence of an unblocked LU factorization over a fixed N x N panel (the "LU
// walk"): at step k the rank-1 update hits the shrinking trailing block
// A(k+1:N, k+1:N). This reproduces the cache/stride behaviour the kernel sees
// inside DGETF2 -- the regime worth tuning the MR x JBS register tile for.
//
// Each (MR, JBS) tile is injected as a template argument, so adding a variant is
// a single RECLU_BENCH_DGER(...) line. Two references run the same LU walk to
// bracket the kernels: a naive doubly-nested loop (DgerNaive, lower bound) and
// reference BLAS DGER (DgerBlas, upper bound).
//
// Build with the C++ benchmarks enabled (fetches Google Benchmark):
//
//     cmake -B build -DRECLU_BUILD_CXX_BENCH=ON -DCMAKE_BUILD_TYPE=Release
//     cmake --build build --target bench_kernels
//     ./build/bench_kernels

#include "dger.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

namespace {

// Callable wrapper so a kernel instantiation can be a template argument. The
// tile is <RB, JBS> = <rows, jammed columns>; RB is a multiple of the ISA vector
// width (2 for NEON, 4 for AVX2), so the valid tiles differ by target.
template<int RB, int JBS>
struct Dger {
    void operator()(int m, int n,
                    const double* x, const double* y, int incy,
                    double* A, int lda) const {
        dger_kernel<RB, JBS>(m, n, x, y, incy, A, lda);
    }
};

// Canonical rank-1 update: the textbook doubly-nested loop, A -= x * y^T over
// the column-major panel. No tiling, no intrinsics -- just the column-major
// traversal order. Serves as the naive lower bound the tuned kernels must beat
// (with BLAS as the upper-bound baseline below).
struct DgerNaive {
    void operator()(int m, int n,
                    const double* __restrict__ x, const double* __restrict__ y,
                    int incy, double* __restrict__ A, int lda) const {
        for (int j = 0; j < n; ++j) {
            double* __restrict__ col = &A[j * lda];
            for (int i = 0; i < m; ++i) {
                col[i] -= x[i] * y[j * incy];
            }
        }
    }
};

#ifdef RECLU_BENCH_HAS_BLAS
// Reference BLAS DGER, called through its raw Fortran interface (gfortran name
// mangling: lowercase + trailing underscore, all arguments by reference). No
// cblas dependency. Reference BLAS uses 32-bit INTEGER for the dimension/stride
// arguments, matching the kernel's int signature.
extern "C" void dger_(const int* m, const int* n, const double* alpha,
                      const double* x, const int* incx,
                      const double* y, const int* incy,
                      double* a, const int* lda);

// Same callable shape as Dger<MR, JBS> so it slots into the LU walk unchanged.
// The kernel computes A -= x * y^T, so DGER is invoked with alpha = -1 and the
// pivot column's unit stride (incx = 1).
struct DgerBlas {
    void operator()(int m, int n,
                    const double* x, const double* y, int incy,
                    double* A, int lda) const {
        const int incx = 1;
        const double alpha = -1.0;
        dger_(&m, &n, &alpha, x, &incx, y, &incy, A, &lda);
    }
};
#endif // RECLU_BENCH_HAS_BLAS

// Replay the LU trailing-update walk over an N x N panel held in A (column-major,
// leading dimension lda). At step k: x = pivot column A(k+1:N, k) (contiguous),
// y = pivot row A(k, k+1:N) (stride lda), trailing block A(k+1:N, k+1:N).
template<class Kernel>
inline void dger_lu_walk(int N, double* A, int lda, const Kernel& kern) {
    for (int k = 0; k < N - 1; ++k) {
        const int len = N - 1 - k;
        kern(len, len,
             &A[(k + 1) + k * lda],                // x: pivot column (incx = 1)
             &A[k + (k + 1) * lda], lda,           // y: pivot row    (incy = lda)
             &A[(k + 1) + (k + 1) * lda], lda);    // trailing block
    }
}

// Flops of the walk: sum_k 2*(N-1-k)^2 (one FMA = 2 flops per trailing entry).
inline double dger_walk_flops(int N) {
    double f = 0.0;
    for (int k = 0; k < N - 1; ++k) {
        const double s = static_cast<double>(N - 1 - k);
        f += 2.0 * s * s;
    }
    return f;
}

template<class Kernel>
void BM_Dger_LU_Walk(benchmark::State& state) {
    const int N = static_cast<int>(state.range(0));
    const int lda = N;

    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(0.5, 1.5);
    std::vector<double> A0(static_cast<std::size_t>(lda) * N), A(A0.size());
    for (double& v : A0) v = dist(rng);

    const Kernel kern;
    for (auto _ : state) {
        // Fresh data each iteration: the repeated rank-1 subtraction would
        // otherwise drift, and every walk should see identical inputs. The
        // O(N^2) copy is small next to the O(N^3/3) walk.
        std::copy(A0.begin(), A0.end(), A.begin());
        dger_lu_walk(N, A.data(), lda, kern);
        benchmark::DoNotOptimize(A.data());
        benchmark::ClobberMemory();
    }
    state.counters["GFLOP/s"] = benchmark::Counter(
        dger_walk_flops(N) * static_cast<double>(state.iterations()),
        benchmark::Counter::kIsRate, benchmark::Counter::OneK::kIs1000);
}

} // namespace

// Sweep RB (rows) x JBS (jammed columns) over panel sizes 40/48/120. (RB/vec)*JBS
// is the number of independent FMA chains -- aim to cover the FMA
// latency*throughput product while keeping JBS + RB/vec well under the target's
// vector register file (16 on x86-64 AVX2, 32 on AArch64 NEON) so the ay[]/vx[]
// arrays stay register-resident (watch for stack spills in the asm). RB is in
// rows, so the valid tiles differ by ISA vector width; the grids are split below.
#define RECLU_DGER_SIZES Arg(40)->Arg(48)->Arg(120)
#define RECLU_BENCH_DGER(RB, JBS) \
    BENCHMARK_TEMPLATE(BM_Dger_LU_Walk, Dger<RB, JBS>)->RECLU_DGER_SIZES

#if defined(__ARM_NEON)
// NEON: RB is a multiple of 2 (2 doubles per 128-bit vector).
RECLU_BENCH_DGER(2, 4);    // single row vector
RECLU_BENCH_DGER(2, 6);
RECLU_BENCH_DGER(4, 4);
RECLU_BENCH_DGER(4, 6);
RECLU_BENCH_DGER(4, 8);
RECLU_BENCH_DGER(6, 4);
RECLU_BENCH_DGER(8, 4);    // production tile on NEON (dger_c)
// Wide-JBS tiles: AArch64's 32 vector registers hold these spill-free. Once the
// kernel aligns every column store (dger_neon.hpp), these JBS=8 tiles edge out
// <8,4> on the LU walk -- ~6% at /120 on an M2 Pro -- since the extra column
// streams and deeper x reuse then become the binding factor. The win is small
// and size-dependent (they lose to <8,4> at tiny trailing blocks), so the
// production tile stays <8,4> pending an end-to-end bench_lu comparison.
RECLU_BENCH_DGER(8, 6);
RECLU_BENCH_DGER(8, 8);
RECLU_BENCH_DGER(12, 4);
RECLU_BENCH_DGER(4, 12);
#elif defined(__AVX2__) && defined(__FMA__)
// AVX2: RB is a multiple of 4 (4 doubles per 256-bit vector).
RECLU_BENCH_DGER(4, 4);    // single row vector
RECLU_BENCH_DGER(4, 6);
RECLU_BENCH_DGER(8, 4);    // production tile on AVX2 (dger_c)
RECLU_BENCH_DGER(8, 6);
RECLU_BENCH_DGER(8, 8);
RECLU_BENCH_DGER(12, 4);
RECLU_BENCH_DGER(4, 12);
#endif
// No sweep on the scalar fallback: dger_kernel<RB,JBS> is dger_fallback_kernel
// there regardless of tile, so every entry would measure the same plain loop
// (already covered by DgerNaive below).

// Naive doubly-nested loop over the same LU walk: the lower-bound reference the
// tuned kernels are expected to beat.
BENCHMARK_TEMPLATE(BM_Dger_LU_Walk, DgerNaive)->RECLU_DGER_SIZES;

#ifdef RECLU_BENCH_HAS_BLAS
// Reference BLAS DGER over the same LU walk, as an external baseline for the
// register-tiled kernels above.
BENCHMARK_TEMPLATE(BM_Dger_LU_Walk, DgerBlas)->RECLU_DGER_SIZES;
#endif

BENCHMARK_MAIN();
