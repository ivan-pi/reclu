// Recursive unit-lower triangular solve (B := L^{-1} * B in place) with
// write-once register-blocked SIMD base-case kernels (NEON / AVX2 / scalar)
// and DGEMM off-diagonal updates via the portable Fortran BLAS bridge.

#include "reclu_kernels.h"
#include "lu_kernels.hpp"

#include <cstdlib>

#ifndef RECLU_LTRI_XOVER
#  if defined(__APPLE__)
#    define RECLU_LTRI_XOVER 32
#  else
#    define RECLU_LTRI_XOVER 0
#  endif
#endif

namespace {

// Triangle order at/below which the write-once register-blocked SIMD kernel
// handles the solve directly without recursion/DGEMM call overhead.
constexpr int kLtriBaseNB = 44;
// Minimum RHS count and (t * r) work product before delegating to vendor
// Level-3 BLAS DTRSM: below these thresholds, zero-packing SIMD ltri_base
// outperforms vendor DTRSM across both Apple Silicon and x86-64.
constexpr int       kLtriDtrsmMinR    = 16;
constexpr long long kLtriDtrsmMinWork = 768;

// Optional runtime override via RECLU_LTRI_XOVER (0 disables vendor DTRSM
// delegation so ltri_solve uses recursive ltri_base + DGEMM everywhere).
int read_ltri_xover() {
    if (const char *s = std::getenv("RECLU_LTRI_XOVER")) {
        char *end = nullptr;
        long val = std::strtol(s, &end, 10);
        if (end != s && *end == '\0' && val >= 0 && val <= 1000000) {
            return static_cast<int>(val);
        }
    }
    return RECLU_LTRI_XOVER;
}

inline int tsplit(int t) {
    constexpr int k  = 16;
    constexpr int k2 = k / 2;
    return (t >= k) ? (((t + k2) / k) * k2) : (t / 2);
}

void ltri_solve_rec(int t, int r,
    const double * RECLU_RESTRICT A, int lda,
    double * RECLU_RESTRICT B, int ldb,
    int xover)
{
    if (t <= 1 || r <= 0) return;

    if (xover > 0 && t >= xover && r >= kLtriDtrsmMinR
        && static_cast<long long>(t) * r >= kLtriDtrsmMinWork) {
        reclu_dtrsm_l_f(0, 0, 1, t, r, A, lda, B, ldb);
        return;
    }

    if (t <= kLtriBaseNB) {
        ltri_base_inline(t, r, A, lda, B, ldb);
        return;
    }

    const int t1 = tsplit(t);
    const int t2 = t - t1;

    const std::ptrdiff_t ld = lda;
    ltri_solve_rec(t1, r, A, lda, B, ldb, xover);
    reclu_dgemm_nn_f(t2, r, t1, -1.0,
        A + t1, lda,
        B, ldb,
        1.0, B + t1, ldb);
    ltri_solve_rec(t2, r,
        A + t1 + t1 * ld, lda,
        B + t1, ldb, xover);
}

} // namespace

extern "C" void reclu_ltri_base_c(int t, int r,
    const double *A, int lda, double *B, int ldb)
{
    ltri_base_inline(t, r, A, lda, B, ldb);
}

extern "C" void reclu_ltri_solve(int t, int r,
    const double *A, int lda, double *B, int ldb)
{
    static const int xover = read_ltri_xover();
    ltri_solve_rec(t, r, A, lda, B, ldb, xover);
}
