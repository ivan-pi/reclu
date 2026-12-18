// High-performance SIMD LU triangular solve (DGETRS):
//   trans = 'N'/'n'         :  A   * X = B   (P * L * U * X = B)
//   trans = 'T'/'t'/'C'/'c' :  A^T * X = B   (U^T * L^T * P^T * X = B)
//
// Uses upfront vectorized 1/U(k,k), 4-pivot blocking, and RHS-in-SIMD-lanes
// for small/medium problems and all nrhs < 8, dispatching to vendor BLAS DTRSM
// when nrhs >= 8 and n * nrhs >= 1536 (proven crossover against Apple
// Accelerate AMX DTRSM).

#include "reclu_kernels.h"
#include "kernels_common.hpp"
#include "kernels_scalar.hpp"

#include <cstddef>
#include <cstdlib>

#ifndef RECLU_DGETRS_BLAS_WORK
#  if defined(__APPLE__)
#    define RECLU_DGETRS_BLAS_WORK 1536
#  else
#    define RECLU_DGETRS_BLAS_WORK 0
#  endif
#endif

#if defined(RECLU_ISA_NEON)
#  include "dgetrs_neon.hpp"
#elif defined(RECLU_ISA_AVX2)
#  include "dgetrs_avx2.hpp"
#endif

namespace {

// Optional runtime override via RECLU_DGETRS_BLAS_WORK (0 disables vendor
// DTRSM delegation so reclu_dgetrs stays on its SIMD path for all sizes).
std::size_t read_dgetrs_blas_work() {
    if (const char *s = std::getenv("RECLU_DGETRS_BLAS_WORK")) {
        char *end = nullptr;
        long long val = std::strtoll(s, &end, 10);
        if (end != s && *end == '\0' && val >= 0) {
            return static_cast<std::size_t>(val);
        }
    }
    return static_cast<std::size_t>(RECLU_DGETRS_BLAS_WORK);
}

} // namespace

extern "C" void reclu_dgetrs(char trans, int n, int nrhs,
                             const double *A, int lda, const int *ipiv,
                             double *B, int ldb, int *info)
{
    *info = 0;
    const bool notran = (trans == 'N' || trans == 'n');
    const bool tran   = (trans == 'T' || trans == 't' || trans == 'C' || trans == 'c');

    if (!notran && !tran) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (nrhs < 0) {
        *info = -3;
    } else if (lda < (n < 1 ? 1 : n)) {
        *info = -5;
    } else if (ldb < (n < 1 ? 1 : n)) {
        *info = -8;
    }
    if (*info != 0) return;
    if (n == 0 || nrhs == 0) return;

    // For large multi-RHS solves, vendor Level-3 BLAS DTRSM (e.g., AMX on
    // Apple Silicon or packed AVX2/AVX-512 GEMM-backed TRSM) dominates once
    // n * nrhs exceeds the BLAS-specific crossover (tunable via tune_trsm.py).
    static const std::size_t blas_work = read_dgetrs_blas_work();
    if (blas_work > 0 && nrhs >= 8
        && static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs) >= blas_work) {
        if (notran) {
            reclu_laswp(n, ipiv, B, ldb, nrhs);
            reclu_dtrsm_l_f(0, 0, 1, n, nrhs, A, lda, B, ldb); // L * X = P^T * B
            reclu_dtrsm_l_f(1, 0, 0, n, nrhs, A, lda, B, ldb); // U * X = Y
        } else {
            reclu_dtrsm_l_f(1, 1, 0, n, nrhs, A, lda, B, ldb); // U^T * Y = B
            reclu_dtrsm_l_f(0, 1, 1, n, nrhs, A, lda, B, ldb); // L^T * Z = Y
            reclu_laswp_rev(n, ipiv, B, ldb, nrhs);            // X = P * Z
        }
        return;
    }

    if (notran) {
#if defined(RECLU_ISA_NEON)
        dgetrs_neon_n(n, nrhs, A, lda, ipiv, B, ldb);
#elif defined(RECLU_ISA_AVX2)
        dgetrs_avx2_n(n, nrhs, A, lda, ipiv, B, ldb);
#else
        dgetrs_scalar_n(n, nrhs, A, lda, ipiv, B, ldb);
#endif
    } else {
#if defined(RECLU_ISA_NEON)
        dgetrs_neon_t(n, nrhs, A, lda, ipiv, B, ldb);
#elif defined(RECLU_ISA_AVX2)
        dgetrs_avx2_t(n, nrhs, A, lda, ipiv, B, ldb);
#else
        dgetrs_scalar_t(n, nrhs, A, lda, ipiv, B, ldb);
#endif
    }
}
