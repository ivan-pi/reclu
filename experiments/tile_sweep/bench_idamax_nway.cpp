// Runtime unroll-width sweep for the NEON IDAMAX (partial-pivot search): times
// idamax_nway<NW> over a range of unroll widths so throughput can be put next to
// the static register-pressure table for the same widths.
//
// IDAMAX streams a column once and does only a few cheap SIMD ops per element,
// so it is memory-bandwidth bound; the sweep reports GB/s (and Gelem/s) to make
// that ceiling visible. The expectation the experiment tests: past the width
// that hides the compare/select latency (4 on the shipped kernel), extra unroll
// buys no throughput while the static sweep shows it starts spilling into
// callee-saved registers -- so the throughput curve should flatten well before
// the register cost stops rising.
//
// NEON-only, mirroring probe_idamax.hpp. On any other ISA the binary prints a
// skip line and exits 0, so the Makefile stays portable.
//
// Build (native, on the AArch64 machine you measure):
//   c++ -O3 -march=native -std=c++17 bench_idamax_nway.cpp -o bench_idamax_nway

#include "probe_idamax.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__ARM_NEON) && defined(__aarch64__)

#include <chrono>
#include <random>
#include <vector>

namespace {

volatile int32_t g_sink = 0;

// Widths timed. Edit and rebuild to sweep a different set; the static register
// sweep (sweep_registers.sh, NW_LIST) covers arbitrary widths independently.
#define RECLU_NW_LIST(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8)

template<int NW>
double time_width(const std::vector<double>& a, int reps) {
    const int32_t n = int32_t(a.size());
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    for (int r = 0; r < reps; ++r) {
        g_sink = idamax_nway<NW>(a.data(), n);
        asm volatile("" ::: "memory");
    }
    const auto t1 = clk::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

template<int NW>
void run_width(int L, double budget) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(static_cast<std::size_t>(L), 0.0);
    for (double& v : a) v = dist(rng);

    int reps = 64;
    double s;
    for (;;) {
        s = time_width<NW>(a, reps);
        if (s >= budget || reps >= (1 << 24)) break;
        reps *= 2;
    }
    const double calls = double(reps);
    const double gelemps = double(L) * calls / s * 1e-9;
    const double gbps = double(L) * sizeof(double) * calls / s * 1e-9;
    std::printf("%d,%d,%.3f,%.3f\n", NW, L, gbps, gelemps);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    int sizes[] = {256, 4096, 65536};   // fits-in-L1, L2-ish, streams-from-memory
    double budget = 0.20;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--budget") && i + 1 < argc)
            budget = std::atof(argv[++i]);
    }
    std::printf("nw,size,gbps,gelemps\n");
    for (int L : sizes) {
#define RUN(NW) run_width<NW>(L, budget);
        RECLU_NW_LIST(RUN)
#undef RUN
    }
    return 0;
}

#else  // not NEON

int main() {
    std::fprintf(stderr,
        "bench_idamax_nway: skipped -- idamax_nway is NEON-only "
        "(build on an AArch64 host).\n");
    std::printf("nw,size,gbps,gelemps\n");   // empty table, so downstream tools succeed
    return 0;
}

#endif
