// C++ micro-benchmarks for the partial-pivot search (LAPACK IDAMAX): the 1-based
// index of the largest-magnitude element of a contiguous column.
//
// Two workloads, in the spirit of bench_kernels.cpp:
//
//   * Scan       -- a fixed-length scan repeated, swept over small sizes
//                   (10..200), the regime that dominates an LU factorization
//                   (the recursion keeps the panel handed to the search small;
//                   see bench_idamax.F90). Reported as Gelem/s.
//   * LU walk    -- sum the search over columns of length N, N-1, ..., 1, the
//                   whole-factorization pivot-search cost in one number. Mirrors
//                   dger_lu_walk in bench_kernels.cpp and naturally weights the
//                   small lengths. Reported as Gelem/s over N*(N+1)/2 elements.
//
// Candidates compared as columns:
//   * find_pivot_c           -- the shipped dispatch kernel (AVX2/NEON/scalar),
//                               the in-tree baseline (linked from libreclu).
//   * Reference BLAS idamax  -- external baseline via the raw Fortran interface.
//   * PivotScalar            -- canonical scalar loop, the lower-bound reference.
//   * algo_a<U>, algo_b<U>   -- the NEON variants under evaluation, unroll 1..5.
//                               Compiled only on AArch64 NEON; absent elsewhere.
//
// Build with the C++ benchmarks enabled (fetches Google Benchmark):
//
//     cmake -B build -DRECLU_BUILD_CXX_BENCH=ON -DCMAKE_BUILD_TYPE=Release
//     cmake --build build --target bench_pivot
//     ./build/benchmarks/bench_pivot
//
// On x86-64 only the scalar / find_pivot_c (AVX2) / BLAS columns appear; build on
// AArch64 with -mcpu=native to light up the algo_a / algo_b NEON columns.

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define RECLU_BENCH_PIVOT_NEON 1
#endif

namespace {

// ---------------------------------------------------------------------------
// Candidate kernels. Each is a callable with the shape
//     int operator()(const double* a, int n) const;
// returning the 1-based pivot index, so it slots into the workloads unchanged.
// ---------------------------------------------------------------------------

// The shipped dispatch kernel, exposed with C linkage from libreclu (declared
// here rather than via a public header, matching how the Fortran side binds it).
extern "C" int32_t find_pivot_c(const double* a, int32_t n);

struct PivotFindC {
    int operator()(const double* a, int n) const { return find_pivot_c(a, n); }
};

// Reference BLAS IDAMAX through its raw Fortran interface (gfortran mangling:
// lowercase + trailing underscore, all arguments by reference), as in
// bench_kernels.cpp's use of dger_. Returns the 1-based index directly.
extern "C" int idamax_(const int* n, const double* dx, const int* incx);

struct PivotBlas {
    int operator()(const double* a, int n) const {
        const int incx = 1;
        return idamax_(&n, a, &incx);
    }
};

// Canonical scalar search: a single running-max pass, lowest index on ties. The
// lower-bound reference the vectorized variants are expected to beat, and the
// only non-trivial column present on targets without a NEON build.
struct PivotScalar {
    int operator()(const double* a, int n) const {
        if (n < 1) return 0;
        int    best_idx = 0;
        double best_val = std::fabs(a[0]);
        for (int i = 1; i < n; ++i) {
            const double av = std::fabs(a[i]);
            if (av > best_val) {
                best_val = av;
                best_idx = i;
            }
        }
        return best_idx + 1;
    }
};

#if defined(RECLU_BENCH_PIVOT_NEON)

// algo_a: Unroll independent (max-|value|, index) accumulator pairs scanning
// Unroll*2 doubles per pass via compare + bit-select, folded to a scalar. The
// inner pass over the register arrays is left to #pragma GCC unroll -- whether
// the arrays stay register-resident depends on the compiler fully unrolling and
// scalar-replacing them, which is exactly what this benchmark measures.
template <int Unroll>
int idamax_neon_algo_a(int n, const double* x) {
    if (n <= 0 || x == nullptr) return -1;

    float64x2_t vmax_val[Unroll];
    uint64x2_t  vmax_idx[Unroll];
    uint64x2_t  vcurr_idx[Unroll];

    uint64x2_t vinc = vdupq_n_u64(Unroll * 2);

    for (int k = 0; k < Unroll; ++k) {
        vmax_val[k] = vdupq_n_f64(-1.0);
        vmax_idx[k] = vdupq_n_u64(0);
        uint64_t init_idx[2] = {static_cast<uint64_t>(2 * k),
                                static_cast<uint64_t>(2 * k + 1)};
        vcurr_idx[k] = vld1q_u64(init_idx);
    }

    int i = 0;
    const int block_size = Unroll * 2;

    for (; i <= n - block_size; i += block_size) {
        #pragma GCC unroll 8
        for (int k = 0; k < Unroll; ++k) {
            float64x2_t val = vabsq_f64(vld1q_f64(&x[i + k * 2]));
            uint64x2_t  mask = vcgtq_f64(val, vmax_val[k]);
            vmax_val[k] = vbslq_f64(mask, val, vmax_val[k]);
            vmax_idx[k] = vbslq_u64(mask, vcurr_idx[k], vmax_idx[k]);
            vcurr_idx[k] = vaddq_u64(vcurr_idx[k], vinc);
        }
    }

    double best_val = -1.0;
    int    best_idx = 0;
    for (int k = 0; k < Unroll; ++k) {
        double   vals[2];
        uint64_t idxs[2];
        vst1q_f64(vals, vmax_val[k]);
        vst1q_u64(idxs, vmax_idx[k]);
        for (int j = 0; j < 2; ++j) {
            if (vals[j] > best_val) {
                best_val = vals[j];
                best_idx = static_cast<int>(idxs[j]);
            } else if (vals[j] == best_val && idxs[j] < static_cast<uint64_t>(best_idx)) {
                best_idx = static_cast<int>(idxs[j]);
            }
        }
    }

    for (; i < n; ++i) {
        double val = std::fabs(x[i]);
        if (val > best_val) {
            best_val = val;
            best_idx = i;
        }
    }

    return best_idx + 1;  // Fortran indexing
}

// algo_b: two-pass. Pass 1's hot loop is a pure value-only max-reduction (no
// index bookkeeping, vmaxnmq) that records which block holds the running max;
// pass 2 rescans only the winning block for the index. Assumes finite input.
template <int Unroll>
int idamax_neon_algo_b(int n, const double* x) {
    if (n <= 0 || x == nullptr) return -1;

    double global_best_val = -1.0;
    int    best_block_start = 0;
    int    best_block_len = 0;

    int i = 0;
    const int block_size = Unroll * 2;

    for (; i <= n - block_size; i += block_size) {
        float64x2_t block_max_v = vdupq_n_f64(-1.0);

        #pragma GCC unroll 8
        for (int k = 0; k < Unroll; ++k) {
            float64x2_t val = vabsq_f64(vld1q_f64(&x[i + k * 2]));
            block_max_v = vmaxnmq_f64(block_max_v, val);
        }

        double vals[2];
        vst1q_f64(vals, block_max_v);
        double block_max_scalar = vals[0] > vals[1] ? vals[0] : vals[1];

        if (block_max_scalar > global_best_val) {
            global_best_val = block_max_scalar;
            best_block_start = i;
            best_block_len = block_size;
        }
    }

    if (i < n) {
        double tail_max = -1.0;
        for (int j = i; j < n; ++j) {
            double val = std::fabs(x[j]);
            if (val > tail_max) tail_max = val;
        }
        if (tail_max > global_best_val) {
            best_block_start = i;
            best_block_len = n - i;
        }
    }

    int    final_best_idx = best_block_start;
    double final_max = std::fabs(x[best_block_start]);
    for (int j = 1; j < best_block_len; ++j) {
        int    current_idx = best_block_start + j;
        double val = std::fabs(x[current_idx]);
        if (val > final_max) {
            final_max = val;
            final_best_idx = current_idx;
        }
    }

    return final_best_idx + 1;  // Fortran indexing (the original dropped the +1)
}

template <int Unroll>
struct PivotAlgoA {
    int operator()(const double* a, int n) const {
        return idamax_neon_algo_a<Unroll>(n, a);
    }
};

template <int Unroll>
struct PivotAlgoB {
    int operator()(const double* a, int n) const {
        return idamax_neon_algo_b<Unroll>(n, a);
    }
};

#endif // RECLU_BENCH_PIVOT_NEON

// ---------------------------------------------------------------------------
// Workloads.
// ---------------------------------------------------------------------------

// Random data in [-1, 1) so abs() actually discriminates. Fixed seed for
// run-to-run comparability, like bench_kernels.cpp.
std::vector<double> make_data(int n) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(static_cast<std::size_t>(n));
    for (double& v : a) v = dist(rng);
    return a;
}

// Fixed-length scan, repeated. ClobberMemory before each call forces the kernel
// to re-read the (loop-invariant) column, so the pure search cannot be hoisted
// out of the timing loop.
template <class Kernel>
void BM_Pivot_Scan(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));
    std::vector<double> a = make_data(n);
    const Kernel kern;

    for (auto _ : state) {
        benchmark::DoNotOptimize(a.data());
        benchmark::ClobberMemory();
        int r = kern(a.data(), n);
        benchmark::DoNotOptimize(r);
    }
    state.counters["Gelem/s"] = benchmark::Counter(
        static_cast<double>(n) * static_cast<double>(state.iterations()),
        benchmark::Counter::kIsRate, benchmark::Counter::OneK::kIs1000);
}

// LU pivot walk: search columns of length N, N-1, ..., 1 (the lengths a full
// unblocked factorization feeds the pivot search). Total elements scanned per
// iteration is N*(N+1)/2.
template <class Kernel>
void BM_Pivot_LU_Walk(benchmark::State& state) {
    const int N = static_cast<int>(state.range(0));
    std::vector<double> a = make_data(N);
    const Kernel kern;

    for (auto _ : state) {
        benchmark::ClobberMemory();
        int acc = 0;
        for (int len = N; len >= 1; --len) {
            acc += kern(a.data(), len);
        }
        benchmark::DoNotOptimize(acc);
    }
    const double elems = 0.5 * static_cast<double>(N) * (static_cast<double>(N) + 1.0);
    state.counters["Gelem/s"] = benchmark::Counter(
        elems * static_cast<double>(state.iterations()),
        benchmark::Counter::kIsRate, benchmark::Counter::OneK::kIs1000);
}

} // namespace

// Scan sizes concentrate where the LU pivot search lives (cf. bench_idamax.F90's
// default list); walk sizes span a few panel widths, each weighting small
// lengths internally.
#define RECLU_PIVOT_SCAN_SIZES \
    Arg(10)->Arg(20)->Arg(40)->Arg(60)->Arg(80)->Arg(100)->Arg(200)
#define RECLU_PIVOT_WALK_SIZES Arg(64)->Arg(128)->Arg(256)->Arg(512)

#define RECLU_BENCH_PIVOT(Kern)                                       \
    BENCHMARK_TEMPLATE(BM_Pivot_Scan, Kern)->RECLU_PIVOT_SCAN_SIZES;  \
    BENCHMARK_TEMPLATE(BM_Pivot_LU_Walk, Kern)->RECLU_PIVOT_WALK_SIZES

RECLU_BENCH_PIVOT(PivotFindC);
RECLU_BENCH_PIVOT(PivotBlas);
RECLU_BENCH_PIVOT(PivotScalar);

#if defined(RECLU_BENCH_PIVOT_NEON)
RECLU_BENCH_PIVOT(PivotAlgoA<1>);
RECLU_BENCH_PIVOT(PivotAlgoA<2>);
RECLU_BENCH_PIVOT(PivotAlgoA<3>);
RECLU_BENCH_PIVOT(PivotAlgoA<4>);
RECLU_BENCH_PIVOT(PivotAlgoA<5>);
RECLU_BENCH_PIVOT(PivotAlgoB<1>);
RECLU_BENCH_PIVOT(PivotAlgoB<2>);
RECLU_BENCH_PIVOT(PivotAlgoB<3>);
RECLU_BENCH_PIVOT(PivotAlgoB<4>);
RECLU_BENCH_PIVOT(PivotAlgoB<5>);
#endif

BENCHMARK_MAIN();
